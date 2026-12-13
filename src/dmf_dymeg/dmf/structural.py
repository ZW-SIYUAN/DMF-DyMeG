"""Graph-anchored CI, pairwise support and CMS utility from the executed protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import kruskal, levene, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from dmf_dymeg.common.tabular import feature_columns, parents_of

_DEFAULT_RUNTIME = {
    "default_estimators": 40,
    "residual_estimators": 30,
    "utility_estimators": 60,
    "max_depth": 7,
    "min_samples_leaf": 8,
    "n_jobs": -1,
    "max_independence_tests": 200,
    "stability_splits": 0,
}

_ACTIVE_RUNTIME: ContextVar[dict[str, int] | None] = ContextVar("metric_runtime", default=None)


def _runtime() -> dict[str, int]:
    active = _ACTIVE_RUNTIME.get()
    return _DEFAULT_RUNTIME if active is None else active


@contextmanager
def metric_runtime(overrides: Mapping[str, int] | None):
    """Scope the original metric settings to one evaluation."""
    overrides = dict(overrides or {})
    unknown = overrides.keys() - _DEFAULT_RUNTIME.keys()
    if unknown:
        raise ValueError(f"Unknown metric settings: {sorted(unknown)}")
    token = _ACTIVE_RUNTIME.set({**_DEFAULT_RUNTIME, **overrides})
    try:
        yield
    finally:
        _ACTIVE_RUNTIME.reset(token)


@dataclass(frozen=True)
class ShiftDetection:
    predicted_shifted: set[int]
    true_shifted: set[int]
    precision: float
    recall: float
    specificity: float
    f1: float
    fpr: float
    fnr: float
    balanced_accuracy: float


def descendants_of(adjacency: np.ndarray, node: int) -> set[int]:
    graph = nx.DiGraph()
    graph.add_nodes_from(range(adjacency.shape[0]))
    graph.add_edges_from(zip(*np.where(adjacency == 1), strict=True))
    return {int(v) for v in nx.descendants(graph, node)}


def _precision(tp: int, fp: int, true_count: int) -> float:
    if tp + fp:
        return float(tp / (tp + fp))
    return 1.0 if true_count == 0 else 0.0


def _f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return float(2 * precision * recall / denom) if denom else 0.0


def _regressor(seed: int, n_estimators: int | None = None) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=int(n_estimators or _runtime()["default_estimators"]),
        max_depth=int(_runtime()["max_depth"]),
        min_samples_leaf=int(_runtime()["min_samples_leaf"]),
        n_jobs=int(_runtime()["n_jobs"]),
        random_state=seed,
    )


def _residualize(y: np.ndarray, x_cond: np.ndarray | None, seed: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if x_cond is None or x_cond.shape[1] == 0:
        return y - np.mean(y)
    model = _regressor(seed, n_estimators=int(_runtime()["residual_estimators"]))
    model.fit(x_cond, y)
    return y - model.predict(x_cond)


def _partial_spearman_pvalue(
    df: pd.DataFrame,
    x_idx: int,
    y_idx: int,
    cond_idx: list[int],
    seed: int,
) -> float:
    cols = feature_columns(df)
    x = df[cols[x_idx]].to_numpy()
    y = df[cols[y_idx]].to_numpy()
    cond = df[[cols[i] for i in cond_idx]].to_numpy() if cond_idx else None
    rx = _residualize(x, cond, seed + 17 * (x_idx + 1))
    ry = _residualize(y, cond, seed + 31 * (y_idx + 1))
    stat = spearmanr(rx, ry)
    if np.isnan(stat.pvalue):
        return 1.0
    return float(stat.pvalue)


def _residual_shift_pvalue(groups: list[np.ndarray]) -> float:
    """Detect residual distribution shifts using rank/location and scale tests."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g) > 2]
    if len(groups) < 2:
        return 1.0
    pvalues = []
    try:
        pvalues.append(float(kruskal(*groups).pvalue))
    except ValueError:
        pass
    try:
        pvalues.append(float(levene(*groups, center="median").pvalue))
    except ValueError:
        pass
    pvalues = [p for p in pvalues if not np.isnan(p)]
    return min(pvalues) if pvalues else 1.0


def local_markov_ci_score(
    df: pd.DataFrame,
    adjacency: np.ndarray,
    *,
    alpha: float = 0.01,
    max_independence_tests: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Polynomial local-Markov structural score.

    Tests:
    - child independent of non-descendant non-parent given parents
    - child dependent on each parent given other parents
    """
    rng = np.random.default_rng(seed)
    max_independence_tests = int(max_independence_tests or _runtime()["max_independence_tests"])
    d = adjacency.shape[0]
    independence_tests = []
    dependence_tests = []
    for child in range(d):
        parents = parents_of(adjacency, child)
        descendants = descendants_of(adjacency, child)
        non_desc_non_parent = [
            k for k in range(d)
            if k != child and k not in parents and k not in descendants
        ]
        for other in non_desc_non_parent:
            independence_tests.append((child, other, parents))
        for parent in parents:
            cond = [p for p in parents if p != parent]
            dependence_tests.append((child, parent, cond))

    if len(independence_tests) > max_independence_tests:
        idx = rng.choice(len(independence_tests), size=max_independence_tests, replace=False)
        independence_tests = [independence_tests[int(i)] for i in idx]

    passed_ind = 0
    for child, other, cond in independence_tests:
        pvalue = _partial_spearman_pvalue(df, child, other, cond, seed)
        passed_ind += int(pvalue > alpha)

    passed_dep = 0
    for child, parent, cond in dependence_tests:
        pvalue = _partial_spearman_pvalue(df, child, parent, cond, seed)
        passed_dep += int(pvalue <= alpha)

    ind_score = passed_ind / len(independence_tests) if independence_tests else 1.0
    dep_score = passed_dep / len(dependence_tests) if dependence_tests else 1.0
    return {
        "ci_independence_score": float(ind_score),
        "ci_dependence_score": float(dep_score),
        "dgc_within": float(0.5 * (ind_score + dep_score)),
        "n_independence_tests": float(len(independence_tests)),
        "n_dependence_tests": float(len(dependence_tests)),
    }


def _score_shift_prediction(predicted: set[int], true: set[int], n_nodes: int) -> ShiftDetection:
    all_nodes = set(range(n_nodes))
    invariant = all_nodes - true
    tp = len(predicted & true)
    fn = len(true - predicted)
    fp = len(predicted & invariant)
    tn = len(invariant - predicted)
    precision = _precision(tp, fp, len(true))
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    specificity = tn / (tn + fp) if (tn + fp) else 1.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return ShiftDetection(
        predicted_shifted=predicted,
        true_shifted=true,
        precision=float(precision),
        recall=float(recall),
        specificity=float(specificity),
        f1=_f1(precision, recall),
        fpr=float(fpr),
        fnr=float(fnr),
        balanced_accuracy=float(0.5 * (recall + specificity)),
    )


def _detect_pairwise_shift_sets(
    df: pd.DataFrame,
    adjacency: np.ndarray,
    *,
    alpha: float = 0.01,
    seed: int = 0,
) -> list[tuple[int, set[int]]]:
    cols = feature_columns(df)
    envs = sorted(int(env) for env in df["E"].unique())
    if 0 not in envs or len(envs) <= 1:
        return []

    predictions = []
    for env in envs:
        if env == 0:
            continue
        pair_df = df[df["E"].isin([0, env])]
        predicted: set[int] = set()
        for node, col in enumerate(cols):
            parents = parents_of(adjacency, node)
            x_cond = pair_df[[cols[p] for p in parents]].to_numpy() if parents else None
            residual = _residualize(pair_df[col].to_numpy(), x_cond, seed + 1009 * (env + 1) + 101 * (node + 1))
            groups = [residual[pair_df["E"].to_numpy() == pair_env] for pair_env in [0, env]]
            pvalue = _residual_shift_pvalue(groups)
            if pvalue <= alpha:
                predicted.add(node)
        predictions.append((env, predicted))
    return predictions


def _prediction_jaccard(left: list[tuple[int, set[int]]], right: list[tuple[int, set[int]]]) -> float:
    left_items = {(env, node) for env, nodes in left for node in nodes}
    right_items = {(env, node) for env, nodes in right for node in nodes}
    union = left_items | right_items
    if not union:
        return 1.0
    return float(len(left_items & right_items) / len(union))


def shift_stability_across_resamples(
    df: pd.DataFrame,
    adjacency: np.ndarray,
    *,
    alpha: float = 0.01,
    seed: int = 0,
) -> float:
    """Non-oracle stability of pairwise shift detections under stratified half splits."""
    if int(_runtime()["stability_splits"]) <= 0:
        return np.nan
    rng = np.random.default_rng(seed + 9001)
    left_parts = []
    right_parts = []
    for _, env_df in df.groupby("E", sort=True):
        if len(env_df) < 8:
            return np.nan
        order = rng.permutation(env_df.index.to_numpy())
        midpoint = len(order) // 2
        left_parts.append(df.loc[order[:midpoint]])
        right_parts.append(df.loc[order[midpoint:]])
    left = pd.concat(left_parts, ignore_index=True)
    right = pd.concat(right_parts, ignore_index=True)
    left_pred = _detect_pairwise_shift_sets(left, adjacency, alpha=alpha, seed=seed + 1)
    right_pred = _detect_pairwise_shift_sets(right, adjacency, alpha=alpha, seed=seed + 2)
    return _prediction_jaccard(left_pred, right_pred)


def detect_pairwise_mechanism_shifts(
    df: pd.DataFrame,
    adjacency: np.ndarray,
    true_shifted_by_env: Sequence[Sequence[int]],
    *,
    alpha: float = 0.01,
    seed: int = 0,
) -> dict[str, float]:
    """Recover per-environment mechanism-shift targets against environment 0."""
    cols = feature_columns(df)
    envs = sorted(int(env) for env in df["E"].unique())
    if 0 not in envs or len(envs) <= 1:
        return {
            "dgc_shift_pairwise": 1.0,
            "shift_pairwise_precision": 1.0,
            "shift_pairwise_recall": 1.0,
            "shift_pairwise_specificity": 1.0,
            "shift_pairwise_f1": 1.0,
            "shift_pairwise_fpr": 0.0,
            "shift_pairwise_fnr": 0.0,
            "pms_precision": 1.0,
            "pmsr": 1.0,
            "pms_f1": 1.0,
            "shift_predicted_density": 0.0,
            "shift_true_density": 0.0,
            "shift_density_error": 0.0,
            "ssd": 1.0,
            "ssar": np.nan,
        }

    pair_predictions = _detect_pairwise_shift_sets(df, adjacency, alpha=alpha, seed=seed)
    pair_scores = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    total_predicted = 0
    total_true = 0
    total_slots = 0
    all_nodes = set(range(len(cols)))
    for env, predicted in pair_predictions:
        true = set(int(v) for v in true_shifted_by_env[env]) if env < len(true_shifted_by_env) else set()
        score = _score_shift_prediction(predicted, true, len(cols))
        pair_scores.append(score)

        invariant = all_nodes - true
        total_tp += len(predicted & true)
        total_fp += len(predicted & invariant)
        total_fn += len(true - predicted)
        total_tn += len(invariant - predicted)
        total_predicted += len(predicted)
        total_true += len(true)
        total_slots += len(cols)

    micro_precision = _precision(total_tp, total_fp, total_true)
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 1.0
    micro_specificity = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 1.0
    pred_density = total_predicted / total_slots if total_slots else 0.0
    true_density = total_true / total_slots if total_slots else 0.0

    return {
        "dgc_shift_pairwise": float(np.mean([s.balanced_accuracy for s in pair_scores])) if pair_scores else 1.0,
        "shift_pairwise_precision": float(np.mean([s.precision for s in pair_scores])) if pair_scores else 1.0,
        "shift_pairwise_recall": float(np.mean([s.recall for s in pair_scores])) if pair_scores else 1.0,
        "shift_pairwise_specificity": float(np.mean([s.specificity for s in pair_scores])) if pair_scores else 1.0,
        "shift_pairwise_f1": float(np.mean([s.f1 for s in pair_scores])) if pair_scores else 1.0,
        "shift_pairwise_fpr": float(np.mean([s.fpr for s in pair_scores])) if pair_scores else 0.0,
        "shift_pairwise_fnr": float(np.mean([s.fnr for s in pair_scores])) if pair_scores else 0.0,
        "pms_precision": float(micro_precision),
        "pmsr": float(micro_recall),
        "pms_f1": _f1(micro_precision, micro_recall),
        "pms_specificity": float(micro_specificity),
        "shift_predicted_density": float(pred_density),
        "shift_true_density": float(true_density),
        "shift_density_error": float(abs(pred_density - true_density)),
        "ssd": float(1.0 - pred_density),
        "ssar": shift_stability_across_resamples(df, adjacency, alpha=alpha, seed=seed),
    }


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _utility_for_frame(
    ref: pd.DataFrame,
    syn: pd.DataFrame,
    *,
    variables: list[str] | None = None,
    seed: int = 0,
    test_size: float = 0.35,
) -> dict[str, float]:
    cols = feature_columns(ref)
    variables = variables or cols
    if len(ref) < 20 or len(syn) < 20:
        return {var: np.nan for var in variables}

    utilities: dict[str, float] = {}
    train_ref, test_ref = train_test_split(ref[cols], test_size=test_size, random_state=seed)
    train_syn = syn[cols]
    for idx, target in enumerate(variables):
        x_cols = [c for c in cols if c != target]
        ref_model = _regressor(seed + idx, n_estimators=int(_runtime()["utility_estimators"]))
        syn_model = _regressor(seed + 1000 + idx, n_estimators=int(_runtime()["utility_estimators"]))
        ref_model.fit(train_ref[x_cols], train_ref[target])
        syn_model.fit(train_syn[x_cols], train_syn[target])
        ref_rmse = _rmse(test_ref[target], ref_model.predict(test_ref[x_cols]))
        syn_rmse = _rmse(test_ref[target], syn_model.predict(test_ref[x_cols]))
        utilities[target] = float(np.clip(ref_rmse / (syn_rmse + 1e-12), 0.0, 2.0))
    return utilities


def environment_conditioned_global_utility(
    ref: pd.DataFrame,
    syn: pd.DataFrame,
    *,
    seed: int = 0,
) -> dict[str, float]:
    env_scores: list[float] = []
    for env in sorted(ref["E"].unique()):
        ref_env = ref[ref["E"] == env]
        syn_env = syn[syn["E"] == env]
        utilities = _utility_for_frame(ref_env, syn_env, seed=seed + int(env))
        env_scores.extend(v for v in utilities.values() if not np.isnan(v))
    return {"ec_gu": float(np.mean(env_scores)) if env_scores else np.nan}
