"""Quality metrics routed by the observed-data regime."""

from __future__ import annotations

import hashlib
import math
from io import StringIO

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import balanced_accuracy_score, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from dmf_dymeg.data.real import RealData
from dmf_dymeg.dmf.evaluate import MetricScore, evaluate_dmf, practical_signatures
from dmf_dymeg.dmf.signature import DShiftConfig
from dmf_dymeg.dmf.structural import _utility_for_frame, metric_runtime
from dmf_dymeg.dmf.utility import mixed_type_utility


def _metric(value: float, reason: str = "insufficient_data") -> MetricScore:
    return MetricScore(float(value), "ok") if math.isfinite(value) else MetricScore(None, "undefined", reason)


def _real_signature_tables(train: pd.DataFrame, synthetic: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    real, candidate = {}, {}
    for name in train:
        left, right = train[name], synthetic[name]
        if name == "E":
            real[name], candidate[name] = left.astype(int), right.astype(int)
            continue
        left_numeric = pd.to_numeric(left, errors="coerce")
        right_numeric = pd.to_numeric(right, errors="coerce")
        if min(left_numeric.notna().mean(), right_numeric.notna().mean()) >= 0.98:
            fill = left_numeric.median()
            real[name], candidate[name] = left_numeric.fillna(fill).astype(float), right_numeric.fillna(fill).astype(float)
        else:
            left = left.astype("string").fillna("__NA__")
            right = right.astype("string").fillna("__NA__")
            labels = sorted(set(left) | set(right))
            codes = {value: float(index) for index, value in enumerate(labels)}
            real[name], candidate[name] = left.map(codes), right.map(codes)
    return pd.DataFrame(real), pd.DataFrame(candidate)


def shape_trend(train: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, MetricScore]:
    shape, left, right = [], {}, {}
    for name in train:
        real_values, generated = train[name], synthetic[name]
        if pd.api.types.is_numeric_dtype(real_values) and pd.api.types.is_numeric_dtype(generated):
            shape.append(1 - ks_2samp(real_values, generated).statistic)
            left[name], right[name] = real_values, generated
        else:
            categories = pd.Index(real_values.unique()).union(pd.Index(generated.unique()))
            a = real_values.value_counts(normalize=True).reindex(categories, fill_value=0)
            b = generated.value_counts(normalize=True).reindex(categories, fill_value=0)
            shape.append(1 - 0.5 * (a - b).abs().sum())
            left[name] = pd.factorize(real_values, sort=True)[0]
            right[name] = pd.factorize(generated, sort=True)[0]
    tri = np.triu_indices(len(left), k=1)
    a = pd.DataFrame(left).corr(method="spearman").fillna(0).to_numpy()
    b = pd.DataFrame(right).corr(method="spearman").fillna(0).to_numpy()
    trend = 1 - np.abs(a[tri] - b[tri]).mean() / 2 if len(tri[0]) else math.nan
    return {"Shape": _metric(float(np.mean(shape))), "Trend": _metric(float(trend))}


def stationary_utility(data: RealData, synthetic: pd.DataFrame, seed: int) -> dict[str, MetricScore]:
    def score(fit: pd.DataFrame, target: str, classification: bool, random_state: int):
        names = list(fit.columns.drop(target))
        if len(fit) < 10 or len(data.test) < 10 or not names:
            return math.nan, math.nan
        numeric = [col for col in names if pd.api.types.is_numeric_dtype(fit[col])]
        categorical = [col for col in names if col not in numeric]
        transform = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])
        settings = dict(n_estimators=80, min_samples_leaf=3, random_state=random_state, n_jobs=1)
        model = (RandomForestClassifier(max_depth=8, **settings) if classification else
                 RandomForestRegressor(max_depth=9, **settings))
        response = fit[target].astype(str if classification else float)
        truth = data.test[target].astype(str if classification else float)
        preds = make_pipeline(transform, model).fit(fit[names], response).predict(data.test[names])
        if classification:
            value = balanced_accuracy_score(truth, preds)
            return value, value
        return r2_score(truth, preds), math.sqrt(mean_squared_error(truth, preds))

    rng = np.random.default_rng(seed + 202)
    columns = data.train.columns.tolist()
    targets = columns if len(columns) <= 12 else rng.choice(columns, size=12, replace=False)
    global_scores = []
    for i, name in enumerate(targets):
        values = data.train[name]
        classification = not pd.api.types.is_numeric_dtype(values) or values.nunique() <= 20
        _, real = score(data.train[targets], name, classification, seed + 202 + i)
        _, syn = score(synthetic[targets], name, classification, seed + 1202 + i)
        numerator, denominator = (syn, real) if classification else (real, syn)
        if math.isfinite(numerator) and math.isfinite(denominator):
            global_scores.append(np.clip(numerator / max(denominator, 1e-8), 0, 2))
    result, _ = score(synthetic, data.target, data.task == "classification", seed + 101)
    return {
        "TSTR": _metric(result),
        "Global Utility": _metric(float(np.mean(global_scores)) if global_scores else math.nan),
    }


def _random_reference(real: pd.DataFrame, seed: int, regime: str) -> pd.DataFrame:
    """Replay the two paper samplers in their original RNG draw order."""
    rng = np.random.default_rng(seed)
    if regime == "cms":
        values = rng.uniform(real.min().to_numpy(), real.max().to_numpy(), size=real.shape)
        return pd.DataFrame(values, columns=real.columns)
    # The real-table sampler used the stored dtype even for a categorical target.
    columns = {}
    for name, series in real.items():
        if pd.api.types.is_integer_dtype(series):
            values = rng.integers(int(series.min()), int(series.max()) + 1, len(series))
        elif pd.api.types.is_float_dtype(series):
            values = rng.uniform(series.min(), series.max(), len(series))
        else:
            levels = series.dropna().unique()
            values = rng.choice(levels, len(series)) if len(levels) else np.full(len(series), np.nan)
        column = pd.Series(values)
        missing = series.isna().mean()
        if missing:
            column.loc[rng.random(len(series)) < missing] = np.nan
        columns[name] = column
    return pd.DataFrame(columns)


def _privacy_group(
    real: pd.DataFrame, synthetic: pd.DataFrame, target: str | None, task: str, seed: int, regime: str,
):
    numerical = [
        col for col in real
        if pd.api.types.is_numeric_dtype(real[col]) and not pd.api.types.is_bool_dtype(real[col])
        and not (col == target and task == "classification")
    ]
    null = _random_reference(real, seed, regime)
    representations = ([], [])
    for name in real:
        a, b = real[name], synthetic[name]
        if name in numerical:
            if name != target or task != "regression":
                fill = a.median()
                low, span = a.min(), a.max() - a.min()
                for features, values in zip(representations, (a, b), strict=True):
                    column = values.fillna(fill).to_numpy(dtype=float)
                    if regime != "cms" and target is not None:
                        # Real tasks with a target pre-scaled each column before the shared
                        # nearest-neighbour step. Target-free inputs use only the shared scaler.
                        column = (column - low) / (span if span > 0 else 1.0)
                    features.append(column.reshape(-1, 1))
        else:
            categories = sorted(a.astype("string").fillna("__MISSING__").unique())
            if name != target or task != "regression":
                for features, values in zip(representations, (a, b), strict=True):
                    features.append((values.astype("string").fillna("__MISSING__").to_numpy()[:, None] == categories).astype(float))

    def dcr(table):
        parts = []
        for start in range(0, len(table), 128):
            batch = table.iloc[start:start + 128]
            distance = np.zeros((len(batch), len(real)))
            for name in real:
                if name in numerical:
                    a = batch[name].to_numpy(dtype=float)[:, None]
                    b = real[name].to_numpy(dtype=float)[None, :]
                    span = real[name].max() - real[name].min()
                    diff = np.abs(a - b)
                    cost = np.minimum(diff / span, 1) if span else (diff > 0).astype(float)
                    cost = np.where(np.isnan(a) ^ np.isnan(b), 1.0, cost)
                    distance += np.where(np.isnan(a) & np.isnan(b), 0.0, cost)
                else:
                    a = batch[name].astype("string").fillna("__MISSING__").to_numpy()
                    b = real[name].astype("string").fillna("__MISSING__").to_numpy()
                    distance += a[:, None] != b[None, :]
            parts.append(distance.min(axis=1) / len(real.columns))
        return np.concatenate(parts)

    authenticity = None
    if representations[0] and min(len(real), len(synthetic)) >= 2 and len(real) == len(synthetic):
        a, b = (np.concatenate(components, axis=1) for components in representations)
        scaler = MinMaxScaler().fit(a)
        a, b = scaler.transform(a), scaler.transform(b)
        distances, indices = NearestNeighbors(n_neighbors=2, p=2).fit(a).kneighbors(a)
        nearest, _ = NearestNeighbors(n_neighbors=1, p=2).fit(b).kneighbors(a)
        authenticity = distances[:, 1][indices[:, 1]] < nearest[:, 0]
    return authenticity, dcr(synthetic), dcr(null)


def privacy(train, synthetic, *, regime: str, case_id: str, target: str | None, task: str) -> dict:
    auth, candidate_dcr, random_dcr = [], [], []
    groups = sorted(train["E"].unique()) if "E" in train else ["pooled"]
    for label in groups:
        if "E" in train:
            real = train[train["E"] == label].drop(columns="E")
            candidate = synthetic[synthetic["E"] == label].drop(columns="E")
        else:
            real, candidate = train, synthetic
        track = {"cms": "A", "rme": "C", "srt": "D"}[regime]
        # The original prefixes are part of the random reference sample's seed.
        key = f"tracka-dcr-v1|{case_id}|{label}" if regime == "cms" else f"real-track-dcr-v1|{track}|{case_id}|{label}"
        digest = hashlib.sha256(key.encode()).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**32 - 1)
        indicators, distances, null = _privacy_group(real, candidate, target, task, seed, regime)
        auth.append(indicators)
        candidate_dcr.append(distances)
        random_dcr.append(null)
    random_median = np.median(np.concatenate(random_dcr))
    ratio = min(np.median(np.concatenate(candidate_dcr)) / random_median, 1) if random_median > 0 else math.nan
    return {
        "Authenticity": _metric(
            np.mean(np.concatenate(auth)) if all(part is not None for part in auth) else math.nan,
            "authenticity_requires_matching_group_sizes",
        ),
        "DCR Score": _metric(ratio, "degenerate_random_reference_distance"),
    }


def score(
    regime: str, train: pd.DataFrame, synthetic: pd.DataFrame, *, oracle, real: RealData | None,
    config: dict, case_id: str, method_seed: int, signature_index: int,
    diagnostics: dict[str, MetricScore] | None = None,
) -> dict[str, MetricScore]:
    seed = config.get("seed", 11)
    policy = config.get("missing_policy", "preserve")
    signature = DShiftConfig(**{"seed": seed, **config.get("practical", {})})
    scores = {}
    if regime == "cms":
        structural_seed = config.get("structural_seed", method_seed + 41)
        scores = evaluate_dmf(
            train, synthetic, oracle=oracle, input_policy="legacy", seed=seed, structural_seed=structural_seed,
            alpha=config.get("alpha", 0.01), practical=signature, missing_policy=policy, runtime=config.get("runtime"),
            reference_seed_offset=config.get("reference_seed_offset", 10_000),
            synthetic_seed_offset=config.get("synthetic_seed_offset", 20_000 + signature_index),
            diagnostics=diagnostics, signature_source=config.get("signature_source", "memory"),
        )
        if config.get("pooled_utility"):
            with metric_runtime(config.get("runtime")):
                utilities = [value for value in _utility_for_frame(train, synthetic, seed=structural_seed).values()
                             if np.isfinite(value)]
            scores["Global Utility"] = _metric(float(np.mean(utilities)) if utilities else math.nan)
    elif regime == "rme":
        # The paper evaluated the saved CSV values and inferred dtypes.
        audited_train = pd.read_csv(StringIO(train.to_csv(index=False)))
        audited_sample = pd.read_csv(StringIO(synthetic.to_csv(index=False)))
        a, b = _real_signature_tables(audited_train, audited_sample)
        scores, _ = practical_signatures(
            a, b, signature, missing_policy=policy, diagnostics=diagnostics,
            reference_seed_offset=config.get("reference_seed_offset", 10_000),
            synthetic_seed_offset=config.get("synthetic_seed_offset", 20_000 + signature_index),
        )
        scores["P-EF"] = _metric(
            mixed_type_utility(audited_train, audited_sample, environment="E", holdout=None, seed=seed)
        )
    else:
        scores = {
            **shape_trend(train, synthetic), **stationary_utility(real, synthetic, seed=method_seed + 1009),
        }
    if config.get("privacy", False):
        if regime != "rme":
            audited_train = pd.read_csv(StringIO(train.to_csv(index=False)))
            audited_sample = pd.read_csv(StringIO(synthetic.to_csv(index=False)))
        scores.update(privacy(
            audited_train, audited_sample, regime=regime, case_id=case_id,
            target=real.target if real else None, task=real.task if real else "regression",
        ))
    if config.get("shape_trend", False) and regime != "srt":
        scores.update(shape_trend(train.drop(columns="E"), synthetic.drop(columns="E")))
    return scores
