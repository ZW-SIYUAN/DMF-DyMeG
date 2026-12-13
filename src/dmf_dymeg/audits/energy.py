"""Independent, reference-frozen GBDT and Energy-distance diagnostics.

Contexts, class coordinates and predictor types are learned from the reference.
Candidate signatures use their own cross-fits under the same frozen schema.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

EPS = 1e-12


def stable_seed(base_seed: int, *parts: object) -> int:
    """Use the same random stream for a case regardless of method or run order."""
    payload = "|".join(map(str, (base_seed, *parts)))
    return int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16)


def _category_token(value: Any) -> str:
    """Canonicalize numerically equivalent category labels identically."""
    if isinstance(value, bool | np.bool_):
        return "True" if bool(value) else "False"
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating) and np.isfinite(value):
        return format(float(value), ".17g")
    return str(value)


@dataclass(frozen=True)
class ColumnSchema:
    modeled_columns: tuple[str, ...]
    categorical_targets: frozenset[str]
    categorical_levels: tuple[tuple[str, tuple[str, ...]], ...]

    def level_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.categorical_levels)


@dataclass
class Signature:
    slots: list[tuple[str, Any, Any]]
    p_values: dict[tuple[str, Any, Any], float]
    z_profile: dict[tuple[str, Any, Any], float]
    shifted: set[tuple[str, Any, Any]]
    slot_rows: list[dict[str, Any]]
    invalid_slots: set[tuple[str, Any, Any]]


def infer_schema(
    reference: pd.DataFrame,
    *,
    environment_column: str,
    categorical_target_max_unique: int,
) -> ColumnSchema:
    columns = tuple(str(col) for col in reference.columns if col != environment_column)
    if len(columns) < 2:
        raise ValueError("At least two modeled columns are required")
    categorical = set()
    for col in columns:
        series = reference[col]
        if (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or int(series.nunique(dropna=True)) <= categorical_target_max_unique
        ):
            categorical.add(col)
    levels = tuple(
        (
            col,
            tuple(sorted(reference[col].dropna().map(_category_token).unique().tolist())),
        )
        for col in columns
        if col in categorical
    )
    return ColumnSchema(columns, frozenset(categorical), levels)


def _feature_types(schema: ColumnSchema, columns: Iterable[str]) -> tuple[list[str], list[str]]:
    categorical = [col for col in columns if col in schema.categorical_targets]
    numeric = [col for col in columns if col not in schema.categorical_targets]
    return numeric, categorical


def _prepare_predictors(
    frame: pd.DataFrame,
    columns: list[str],
    schema: ColumnSchema,
) -> pd.DataFrame:
    """Coerce predictor semantics using the reference-frozen schema.

    In particular, integer-coded categorical columns remain categorical for
    every candidate table, and arbitrary candidate dtypes cannot change the
    evaluator's preprocessing path.
    """
    out = frame[columns].copy()
    numeric, categorical = _feature_types(schema, columns)
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in categorical:
        out[col] = out[col].map(lambda value: _category_token(value) if pd.notna(value) else np.nan)
    return out


def _preprocessor(schema: ColumnSchema, columns: list[str]) -> ColumnTransformer:
    numeric, categorical = _feature_types(schema, columns)
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric:
        transformers.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                categories=[list(schema.level_map()[col]) for col in categorical],
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float64,
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("No predictor columns")
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def _pipeline(
    context: list[str],
    *,
    schema: ColumnSchema,
    categorical: bool,
    gbdt_config: dict[str, Any],
    seed: int,
) -> Pipeline:
    learner = HistGradientBoostingClassifier if categorical else HistGradientBoostingRegressor
    return Pipeline(
        [
            ("preprocess", _preprocessor(schema, context)),
            ("model", learner(**gbdt_config, random_state=seed)),
        ]
    )


def _valid_target(frame: pd.DataFrame, target: str, categorical: bool) -> tuple[pd.DataFrame, pd.Series]:
    if categorical:
        mask = frame[target].notna()
        return (
            frame.loc[mask].copy(),
            frame.loc[mask, target].map(_category_token),
        )
    values = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    mask = values.notna()
    return frame.loc[mask].copy(), values.loc[mask].astype(float)


def learn_contexts(
    reference: pd.DataFrame,
    schema: ColumnSchema,
    *,
    environment_column: str,
    context_config: dict[str, Any],
    gbdt_config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, list[str]], pd.DataFrame]:
    """Learn reference-only contexts using GBDT permutation importance."""
    d = len(schema.modeled_columns)
    k_cap = min(5, max(1, int(math.ceil(math.sqrt(d)))))
    contexts: dict[str, list[str]] = {}
    audit_rows: list[dict[str, Any]] = []
    for target_index, target in enumerate(schema.modeled_columns):
        candidates = [col for col in schema.modeled_columns if col != target]
        categorical = target in schema.categorical_targets
        clean, y = _valid_target(reference, target, categorical)
        if categorical and y.nunique() < 2:
            raise ValueError(f"Reference target {target!r} has fewer than two classes.")
        if len(clean) < 20:
            raise ValueError(f"Too few valid reference rows for context target {target!r}")
        model_seed = stable_seed(seed, "context", target_index, target)
        pipe = _pipeline(
            candidates,
            schema=schema,
            categorical=categorical,
            gbdt_config=gbdt_config,
            seed=model_seed,
        )
        predictors = _prepare_predictors(clean, candidates, schema)
        pipe.fit(predictors, y)
        importance = permutation_importance(
            pipe,
            predictors,
            y,
            n_repeats=int(context_config["permutation_repeats"]),
            random_state=model_seed,
            scoring=(
                context_config["classification_scoring"]
                if categorical
                else context_config["regression_scoring"]
            ),
            n_jobs=1,
        )
        ranked = sorted(
            zip(candidates, importance.importances_mean, importance.importances_std, strict=True),
            key=lambda item: (-float(item[1]), str(item[0])),
        )
        selected = [item[0] for item in ranked[: min(k_cap, len(ranked))]]
        contexts[target] = selected
        for rank, (candidate, mean, std) in enumerate(ranked, start=1):
            audit_rows.append(
                {
                    "target": target,
                    "candidate": candidate,
                    "rank": rank,
                    "importance_mean": float(mean),
                    "importance_std": float(std),
                    "selected": int(candidate in selected),
                    "context_cap": k_cap,
                    "target_type": "categorical" if categorical else "continuous",
                    "environment_excluded": int(environment_column not in candidates),
                }
            )
    return contexts, pd.DataFrame(audit_rows)


def _aligned_probability_residuals(
    pipe: Pipeline,
    x: pd.DataFrame,
    y: pd.Series,
    reference_classes: list[str],
) -> np.ndarray:
    model_classes = [str(value) for value in pipe.named_steps["model"].classes_]
    probabilities = np.asarray(pipe.predict_proba(x), dtype=float)
    aligned = np.zeros((len(x), len(reference_classes)), dtype=float)
    reference_index = {label: idx for idx, label in enumerate(reference_classes)}
    for model_idx, label in enumerate(model_classes):
        if label in reference_index:
            aligned[:, reference_index[label]] = probabilities[:, model_idx]
    observed = np.zeros_like(aligned)
    for row_idx, label in enumerate(y.astype(str).tolist()):
        observed[row_idx, reference_index[label]] = 1.0
    return observed - aligned


def _crossfit_pair_residuals(
    frame: pd.DataFrame,
    *,
    target: str,
    context: list[str],
    env_a: Any,
    env_b: Any,
    environment_column: str,
    categorical: bool,
    reference_classes: list[str] | None,
    schema: ColumnSchema,
    crossfit_config: dict[str, Any],
    gbdt_config: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    pair = frame.loc[frame[environment_column].isin([env_a, env_b])].copy()
    pair, y = _valid_target(pair, target, categorical)
    groups = pair[environment_column].to_numpy()
    counts = pd.Series(groups).value_counts()
    min_rows = int(crossfit_config["minimum_rows_per_environment"])
    if len(counts) != 2 or int(counts.min()) < min_rows:
        return np.empty((0, 1)), np.empty((0, 1)), "insufficient_rows"
    if categorical:
        assert reference_classes is not None
        unseen = sorted(set(y.astype(str).unique()) - set(reference_classes))
        if unseen:
            return (
                np.empty((0, len(reference_classes))),
                np.empty((0, len(reference_classes))),
                f"unseen_target_classes:{unseen}",
            )
    n_splits = min(int(crossfit_config["folds"]), int(counts.min()))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    width = len(reference_classes) if categorical and reference_classes else 1
    residuals = np.full((len(pair), width), np.nan, dtype=float)
    for fold_index, (train_index, test_index) in enumerate(splitter.split(pair, groups)):
        train = pair.iloc[train_index]
        test = pair.iloc[test_index]
        train_clean, y_train = _valid_target(train, target, categorical)
        test_clean, y_test = _valid_target(test, target, categorical)
        if len(train_clean) != len(train) or len(test_clean) != len(test):
            return np.empty((0, width)), np.empty((0, width)), "unexpected_target_filtering"
        if categorical and y_train.nunique() < 2:
            return np.empty((0, width)), np.empty((0, width)), "single_class_training_fold"
        pipe = _pipeline(
            context,
            schema=schema,
            categorical=categorical,
            gbdt_config=gbdt_config,
            seed=stable_seed(seed, "fold", fold_index),
        )
        train_predictors = _prepare_predictors(train_clean, context, schema)
        test_predictors = _prepare_predictors(test_clean, context, schema)
        pipe.fit(train_predictors, y_train)
        if categorical:
            fold_residuals = _aligned_probability_residuals(
                pipe, test_predictors, y_test, reference_classes or []
            )
        else:
            prediction = np.asarray(pipe.predict(test_predictors), dtype=float)
            fold_residuals = y_test.to_numpy(dtype=float)[:, None] - prediction[:, None]
        residuals[test_index] = fold_residuals
    if not np.isfinite(residuals).all():
        return np.empty((0, width)), np.empty((0, width)), "nonfinite_residual"
    return residuals[groups == env_a], residuals[groups == env_b], "ok"


def energy_distance(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Biased V-statistic energy distance for scalar or vector samples."""
    a = np.asarray(sample_a, dtype=float)
    b = np.asarray(sample_b, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if len(a) == 0 or len(b) == 0:
        return math.nan
    cross = cdist(a, b, metric="euclidean").mean()
    within_a = cdist(a, a, metric="euclidean").mean()
    within_b = cdist(b, b, metric="euclidean").mean()
    return float(max(0.0, 2.0 * cross - within_a - within_b))


def _cap_residuals(
    residuals: np.ndarray,
    cap: int,
    *,
    seed: int,
) -> np.ndarray:
    if cap <= 0 or len(residuals) <= cap:
        return residuals
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(residuals), size=cap, replace=False))
    return residuals[indices]


def permutation_energy_test(
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    *,
    permutations: int,
    cap_per_group: int,
    seed: int,
) -> tuple[float, float, int, int]:
    if permutations < 1 or cap_per_group < 1:
        raise ValueError("Permutation count and sample cap must be positive.")
    sample_a = np.asarray(sample_a, dtype=float)
    sample_b = np.asarray(sample_b, dtype=float)
    if sample_a.ndim == 1:
        sample_a = sample_a[:, None]
    if sample_b.ndim == 1:
        sample_b = sample_b[:, None]
    if not len(sample_a) or not len(sample_b):
        raise ValueError("An Energy test requires two nonempty groups.")
    a = _cap_residuals(sample_a, cap_per_group, seed=stable_seed(seed, "cap_a"))
    b = _cap_residuals(sample_b, cap_per_group, seed=stable_seed(seed, "cap_b"))
    observed = energy_distance(a, b)
    combined = np.vstack([a, b])
    n_a = len(a)
    rng = np.random.default_rng(seed)
    count_ge = 0
    for _ in range(permutations):
        order = rng.permutation(len(combined))
        statistic = energy_distance(combined[order[:n_a]], combined[order[n_a:]])
        count_ge += int(statistic >= observed - 1e-15)
    p_value = (1.0 + count_ge) / (1.0 + permutations)
    return observed, float(p_value), len(a), len(b)


def benjamini_hochberg(p_values: dict[Any, float], q: float) -> set[Any]:
    if not 0 < q <= 1:
        raise ValueError("BH q must be in (0, 1].")
    valid = sorted(
        [(key, float(value)) for key, value in p_values.items() if np.isfinite(value)],
        key=lambda item: (item[1], str(item[0])),
    )
    m = len(valid)
    cutoff_rank = 0
    for rank, (_, p_value) in enumerate(valid, start=1):
        if p_value <= q * rank / max(1, m):
            cutoff_rank = rank
    return {key for key, _ in valid[:cutoff_rank]}


def compute_signature(
    frame: pd.DataFrame,
    *,
    reference: pd.DataFrame,
    schema: ColumnSchema,
    contexts: dict[str, list[str]],
    config: dict[str, Any],
    seed: int,
) -> Signature:
    environment_column = config["schema"]["environment_column"]
    environments = sorted(reference[environment_column].dropna().unique().tolist())
    table_envs = sorted(frame[environment_column].dropna().unique().tolist())
    if environments != table_envs:
        raise ValueError(f"Environment mismatch: expected {environments}, found {table_envs}")
    slots = [
        (target, env_a, env_b)
        for target in schema.modeled_columns
        for env_a, env_b in combinations(environments, 2)
    ]
    p_values: dict[tuple[str, Any, Any], float] = {}
    z_profile: dict[tuple[str, Any, Any], float] = {}
    rows: list[dict[str, Any]] = []
    invalid: set[tuple[str, Any, Any]] = set()
    for slot_index, (target, env_a, env_b) in enumerate(slots):
        categorical = target in schema.categorical_targets
        reference_classes = list(schema.level_map()[target]) if categorical else None
        residual_a, residual_b, status = _crossfit_pair_residuals(
            frame,
            target=target,
            context=contexts[target],
            env_a=env_a,
            env_b=env_b,
            environment_column=environment_column,
            categorical=categorical,
            reference_classes=reference_classes,
            schema=schema,
            crossfit_config=config["crossfit"],
            gbdt_config=config["gbdt"],
            seed=stable_seed(seed, slot_index, target, env_a, env_b),
        )
        slot = (target, env_a, env_b)
        if status != "ok":
            invalid.add(slot)
            statistic = p_value = math.nan
            n_a = n_b = 0
        else:
            statistic, p_value, n_a, n_b = permutation_energy_test(
                residual_a,
                residual_b,
                permutations=int(config["energy_test"]["environment_label_permutations"]),
                cap_per_group=int(config["energy_test"]["deterministic_residual_cap_per_environment"]),
                seed=stable_seed(seed, "energy", slot_index),
            )
        p_values[slot] = p_value
        z_profile[slot] = float(-math.log10(p_value + EPS))
        rows.append(
            {
                "target": target,
                "env_a": env_a,
                "env_b": env_b,
                "target_type": "categorical" if categorical else "continuous",
                "context": "|".join(contexts[target]),
                "energy": statistic,
                "p_value": p_value,
                "z_score": z_profile[slot],
                "shifted": 0,
                "n_a": n_a,
                "n_b": n_b,
                "status": status,
            }
        )
    shifted = benjamini_hochberg(p_values, float(config["energy_test"]["q"]))
    for row in rows:
        slot = (row["target"], row["env_a"], row["env_b"])
        row["shifted"] = int(slot in shifted)
    return Signature(slots, p_values, z_profile, shifted, rows, invalid)


def _harmonic(a: float, b: float) -> float:
    return float(2.0 * a * b / (a + b + EPS))


def compare_signatures(reference: Signature, candidate: Signature) -> dict[str, float | int]:
    if reference.slots != candidate.slots:
        raise ValueError("Mismatched target and environment-pair slots.")
    common = [
        slot
        for slot in reference.slots
        if slot not in reference.invalid_slots and slot not in candidate.invalid_slots
    ]
    if not common:
        return {
            "alt_bps": math.nan,
            "alt_profile": math.nan,
            "alt_recall": math.nan,
            "alt_specificity": math.nan,
            "alt_reference_density": math.nan,
            "alt_candidate_density": math.nan,
            "alt_tp": 0,
            "alt_fp": 0,
            "alt_fn": 0,
            "alt_tn": 0,
            "alt_n_slots": 0,
            "alt_invalid_slots": len(reference.slots),
        }
    truth = np.asarray([slot in reference.shifted for slot in common], dtype=bool)
    prediction = np.asarray([slot in candidate.shifted for slot in common], dtype=bool)
    tp = int(np.sum(truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    tn = int(np.sum(~truth & ~prediction))
    fp = int(np.sum(~truth & prediction))
    recall = tp / (tp + fn) if tp + fn else 1.0
    specificity = tn / (tn + fp) if tn + fp else 1.0
    ref_z = np.asarray([reference.z_profile[slot] for slot in common], dtype=float)
    syn_z = np.asarray([candidate.z_profile[slot] for slot in common], dtype=float)
    if len(common) >= 3 and len(np.unique(ref_z)) > 1 and len(np.unique(syn_z)) > 1:
        profile = float(spearmanr(ref_z, syn_z).statistic)
    else:
        profile = math.nan
    return {
        "alt_bps": _harmonic(float(recall), float(specificity)),
        "alt_profile": profile,
        "alt_recall": float(recall),
        "alt_specificity": float(specificity),
        "alt_reference_density": float(np.mean(truth)),
        "alt_candidate_density": float(np.mean(prediction)),
        "alt_n_slots": len(common),
        "alt_invalid_slots": len(reference.slots) - len(common),
        "alt_tp": tp,
        "alt_fn": fn,
        "alt_tn": tn,
        "alt_fp": fp,
    }


def alternative_ecgu(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    schema: ColumnSchema,
    config: dict[str, Any],
    seed: int,
) -> tuple[float, pd.DataFrame]:
    """GBDT analogue of EC-GU with the paper's environment-wise 65/35 split."""
    environment_column = config["schema"]["environment_column"]
    rows: list[dict[str, Any]] = []
    utilities: list[float] = []
    for env_index, environment in enumerate(sorted(reference[environment_column].dropna().unique())):
        real_env = reference.loc[reference[environment_column] == environment].reset_index(drop=True)
        syn_env = candidate.loc[candidate[environment_column] == environment].reset_index(drop=True)
        real_fit, real_test = train_test_split(
            real_env,
            test_size=float(config["alternative_ecgu"]["real_test_fraction"]),
            random_state=stable_seed(seed, "ecgu_split", env_index),
        )
        for target_index, target in enumerate(schema.modeled_columns):
            predictors = [col for col in schema.modeled_columns if col != target]
            categorical = target in schema.categorical_targets
            ref_train, y_ref = _valid_target(real_fit, target, categorical)
            syn_train, y_syn = _valid_target(syn_env, target, categorical)
            test, y_test = _valid_target(real_test, target, categorical)
            status = "ok"
            if min(len(real_env), len(syn_env)) < 20 or min(len(ref_train), len(syn_train), len(test)) < 10:
                status = "insufficient_rows"
            if categorical:
                reference_classes = set(schema.level_map()[target])
                if set(y_syn.astype(str).unique()) - reference_classes:
                    status = "unseen_target_class"
                elif y_ref.nunique() < 2 or y_syn.nunique() < 2:
                    status = "single_class_training"
            reference_score = candidate_score = utility = math.nan
            if status == "ok":
                reference_model = _pipeline(
                    predictors,
                    schema=schema,
                    categorical=categorical,
                    gbdt_config=config["gbdt"],
                    seed=stable_seed(seed, "ecgu_ref", env_index, target_index),
                )
                candidate_model = _pipeline(
                    predictors,
                    schema=schema,
                    categorical=categorical,
                    gbdt_config=config["gbdt"],
                    seed=stable_seed(seed, "ecgu_syn", env_index, target_index),
                )
                ref_predictors = _prepare_predictors(ref_train, predictors, schema)
                syn_predictors = _prepare_predictors(syn_train, predictors, schema)
                test_predictors = _prepare_predictors(test, predictors, schema)
                reference_model.fit(ref_predictors, y_ref)
                candidate_model.fit(syn_predictors, y_syn)
                ref_prediction = reference_model.predict(test_predictors)
                syn_prediction = candidate_model.predict(test_predictors)
                if categorical:
                    reference_score = float(balanced_accuracy_score(y_test, ref_prediction))
                    candidate_score = float(balanced_accuracy_score(y_test, syn_prediction))
                    utility = float(np.clip(candidate_score / (reference_score + EPS), 0.0, 2.0))
                else:
                    reference_score = float(np.sqrt(mean_squared_error(y_test.to_numpy(float), ref_prediction)))
                    candidate_score = float(np.sqrt(mean_squared_error(y_test.to_numpy(float), syn_prediction)))
                    utility = float(np.clip(reference_score / (candidate_score + EPS), 0.0, 2.0))
                utilities.append(utility)
            rows.append(
                {
                    "environment": environment,
                    "target": target,
                    "target_type": "categorical" if categorical else "continuous",
                    "reference_score": reference_score,
                    "candidate_score": candidate_score,
                    "alt_ec_gu_cell": utility,
                    "reference_fit_n": len(ref_train),
                    "reference_test_n": len(test),
                    "candidate_fit_n": len(syn_train),
                    "status": status,
                }
            )
    return (float(np.mean(utilities)) if utilities else math.nan), pd.DataFrame(rows)


class IndependentEvaluator:
    """Fit the reference once, then score any number of case-matched tables."""

    def __init__(self, reference: pd.DataFrame, *, case_id: str, seed: int, settings: dict):
        self.reference = reference
        self.settings = settings
        self.schema = infer_schema(reference, **settings["schema"])
        self.environment = settings["schema"]["environment_column"]
        if reference[self.environment].isna().any() or reference[self.environment].nunique() < 2:
            raise ValueError("The reference needs at least two environments and no missing labels.")
        self.contexts, self.importance = learn_contexts(
            reference,
            self.schema,
            environment_column=self.environment,
            context_config=settings["context"],
            gbdt_config=settings["gbdt"],
            seed=stable_seed(seed, case_id),
        )
        self.signature = self._signature(reference, stable_seed(seed, case_id, "reference"))
        self.candidate_seed = stable_seed(seed, case_id, "candidate_signature")
        self.utility_seed = stable_seed(seed, case_id, "ecgu")

    def _signature(self, table: pd.DataFrame, seed: int) -> Signature:
        return compute_signature(
            table,
            reference=self.reference,
            schema=self.schema,
            contexts=self.contexts,
            config=self.settings,
            seed=seed,
        )

    def evaluate(self, candidate: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
        """Return case scores, slot tests and per-environment utility details."""
        if not candidate.columns.equals(self.reference.columns):
            raise ValueError("Reference and candidate need the same ordered columns.")
        labels = self.environment
        if (
            candidate[labels].isna().any()
            or candidate.groupby(labels).size().to_dict() != self.reference.groupby(labels).size().to_dict()
        ):
            raise ValueError("Candidate and reference row counts must match in every environment.")
        signature = self._signature(candidate, self.candidate_seed)
        scores = compare_signatures(self.signature, signature)
        scores["alt_ec_gu"], cells = alternative_ecgu(
            self.reference,
            candidate,
            schema=self.schema,
            config=self.settings,
            seed=self.utility_seed,
        )
        slots = pd.DataFrame(signature.slot_rows)
        scores["unseen_target_slots"] = int(slots.status.str.startswith("unseen_target_classes:").sum())
        scores["invalid_utility_cells"] = int((cells.status != "ok").sum())
        return scores, slots, cells
