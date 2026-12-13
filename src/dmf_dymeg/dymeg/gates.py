"""Residual MMD gates and the forest predictors used to estimate them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from dmf_dymeg.common.tabular import feature_columns

PredictorMode = Literal["prefix", "parents"]


@dataclass(frozen=True)
class ForestSamplerConfig:
    n_estimators: int = 40
    max_depth: int = 7
    min_samples_leaf: int = 8
    n_jobs: int = 1


def _fit_regressor(seed: int, config: ForestSamplerConfig) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        n_jobs=config.n_jobs,
        random_state=seed,
    )


def _predictor_columns(
    *,
    node: int,
    order_prefix: list[int],
    adjacency: np.ndarray | None,
    predictor_mode: PredictorMode,
) -> list[str]:
    if predictor_mode == "prefix":
        return [f"X{i}" for i in order_prefix]
    if predictor_mode == "parents":
        if adjacency is None:
            raise ValueError("adjacency is required when predictor_mode='parents'")
        return [f"X{i}" for i in np.where(adjacency[:, node] == 1)[0]]
    raise ValueError(f"Unknown predictor_mode={predictor_mode!r}")


def _fit_ar_entries(
    train: pd.DataFrame,
    *,
    order: list[int],
    adjacency: np.ndarray | None,
    predictor_mode: PredictorMode,
    include_env: bool,
    seed: int,
    config: ForestSamplerConfig,
) -> dict[int, dict[str, object]]:
    entries: dict[int, dict[str, object]] = {}
    prefix: list[int] = []
    for pos, node in enumerate(order):
        target = f"X{node}"
        predictors = _predictor_columns(
            node=node,
            order_prefix=prefix,
            adjacency=adjacency,
            predictor_mode=predictor_mode,
        )
        model_predictors = list(predictors)
        if include_env:
            model_predictors.append("E")
        if model_predictors:
            model = _fit_regressor(seed + 997 * (pos + 1), config)
            model.fit(train[model_predictors], train[target])
            residuals = train[target].to_numpy(dtype=float) - model.predict(train[model_predictors])
            entries[node] = {
                "model": model,
                "predictors": predictors,
                "include_env": include_env,
                "residuals": residuals,
                "values": train[target].to_numpy(dtype=float),
            }
        else:
            entries[node] = {
                "model": None,
                "predictors": [],
                "include_env": False,
                "residuals": np.array([], dtype=float),
                "values": train[target].to_numpy(dtype=float),
            }
        prefix.append(node)
    return entries


@dataclass(frozen=True)
class GateEstimate:
    """Pairwise residual-test gate estimate."""

    gates: np.ndarray
    pvalues: np.ndarray
    weights: np.ndarray


def _entry_residuals(entries: dict[int, dict[str, object]], df: pd.DataFrame, *, node: int) -> np.ndarray:
    entry = entries[int(node)]
    col = f"X{int(node)}"
    y = df[col].to_numpy(dtype=float)
    model = entry["model"]
    if model is None:
        values = np.asarray(entry["values"], dtype=float)
        return y - float(np.mean(values))
    predictors = list(entry["predictors"])
    x = df[predictors].copy(deep=True) if predictors else pd.DataFrame(index=df.index)
    if bool(entry["include_env"]):
        x["E"] = df["E"].to_numpy(dtype=int)
    return y - np.asarray(model.predict(x), dtype=float)


def _rbf_mmd2_1d(x: np.ndarray, y: np.ndarray, *, gamma: float) -> float:
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if len(x) == 0 or len(y) == 0:
        return 0.0
    xx = (x - x.T) ** 2
    yy = (y - y.T) ** 2
    xy = (x - y.T) ** 2
    return float(np.exp(-gamma * xx).mean() + np.exp(-gamma * yy).mean() - 2.0 * np.exp(-gamma * xy).mean())


def _median_gamma_1d(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return 1.0
    diff2 = (values.reshape(-1, 1) - values.reshape(1, -1)) ** 2
    tri = diff2[np.triu_indices_from(diff2, k=1)]
    tri = tri[np.isfinite(tri) & (tri > 0)]
    if len(tri) == 0:
        return 1.0
    median_dist2 = float(np.median(tri))
    return 1.0 / max(2.0 * median_dist2, 1e-12)


def _mmd_threshold_from_base(
    base: np.ndarray,
    *,
    rng: np.random.Generator,
    gamma: float,
    max_samples: int,
    n_splits: int,
    quantile: float,
    multiplier: float,
) -> float:
    base = np.asarray(base, dtype=float)
    if len(base) < 8:
        return float("inf")
    n = min(int(max_samples), len(base))
    half = max(4, n // 2)
    stats: list[float] = []
    for _ in range(max(1, int(n_splits))):
        idx = rng.choice(len(base), size=min(len(base), 2 * half), replace=len(base) < 2 * half)
        left = base[idx[:half]]
        right = base[idx[half : 2 * half]]
        stats.append(_rbf_mmd2_1d(left, right, gamma=gamma))
    threshold = float(np.quantile(stats, float(quantile)))
    return float(max(threshold * float(multiplier), 1e-12))


def estimate_mmd_residual_gates(
    reference: pd.DataFrame,
    *,
    order: list[int],
    adjacency: np.ndarray | None = None,
    predictor_mode: PredictorMode = "prefix",
    seed: int = 0,
    config: ForestSamplerConfig | None = None,
    max_samples: int = 80,
    null_splits: int = 24,
    threshold_quantile: float = 0.95,
    threshold_multiplier: float = 1.25,
    soft_temperature: float = 8.0,
    bandwidth_scale: float = 1.0,
) -> GateEstimate:
    """Estimate gates from an MMD residual-distribution shift score.

    This is intentionally independent of the Kruskal/Levene residual tests used
    by PMS-F1.  The threshold is calibrated from environment-0 residual splits
    for each mechanism, so the gate asks whether an environment's residual
    distribution is farther from the reference environment than reference
    self-variation.
    """

    if not np.isfinite(bandwidth_scale) or bandwidth_scale <= 0:
        raise ValueError("RBF bandwidth scale must be positive and finite.")
    forest_config = config or ForestSamplerConfig()
    cols = feature_columns(reference)
    env_values = reference["E"].to_numpy(dtype=int)
    envs = sorted(int(v) for v in np.unique(env_values))
    n_envs = max(envs) + 1 if envs else 0
    n_vars = len(cols)
    entries = _fit_ar_entries(
        reference.reset_index(drop=True),
        order=[int(v) for v in order],
        adjacency=adjacency,
        predictor_mode=predictor_mode,
        include_env=False,
        seed=int(seed),
        config=forest_config,
    )
    gates = np.zeros((n_envs, n_vars), dtype=float)
    pseudo_pvalues = np.ones((n_envs, n_vars), dtype=float)
    weights = np.zeros((n_envs, n_vars), dtype=float)
    if 0 not in envs:
        return GateEstimate(gates=gates, pvalues=pseudo_pvalues, weights=weights)

    rng = np.random.default_rng(int(seed) + 61_003)
    for node in range(n_vars):
        residual = _entry_residuals(entries, reference, node=node)
        base = residual[env_values == 0]
        pooled_for_gamma = base
        if len(pooled_for_gamma) > int(max_samples):
            pooled_for_gamma = rng.choice(pooled_for_gamma, size=int(max_samples), replace=False)
        gamma = _median_gamma_1d(pooled_for_gamma) / bandwidth_scale**2
        threshold = _mmd_threshold_from_base(
            base,
            rng=rng,
            gamma=gamma,
            max_samples=int(max_samples),
            n_splits=int(null_splits),
            quantile=float(threshold_quantile),
            multiplier=float(threshold_multiplier),
        )
        if not np.isfinite(threshold):
            continue
        base_sample = base
        if len(base_sample) > int(max_samples):
            base_sample = rng.choice(base_sample, size=int(max_samples), replace=False)
        for env in envs:
            if env == 0:
                continue
            other = residual[env_values == env]
            if len(other) > int(max_samples):
                other = rng.choice(other, size=int(max_samples), replace=False)
            stat = _rbf_mmd2_1d(base_sample, other, gamma=gamma)
            ratio = stat / max(threshold, 1e-12)
            gates[int(env), int(node)] = float(ratio > 1.0)
            weights[int(env), int(node)] = float(
                1.0 / (1.0 + np.exp(-np.clip(float(soft_temperature) * (ratio - 1.0), -50.0, 50.0)))
            )
            pseudo_pvalues[int(env), int(node)] = float(np.exp(-max(ratio, 0.0)))
    weights[0, :] = 0.0
    return GateEstimate(gates=gates, pvalues=pseudo_pvalues, weights=weights)
