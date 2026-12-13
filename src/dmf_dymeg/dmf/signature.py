"""Frozen conditional shift signature from the paper evaluation runs."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, ks_2samp, levene, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from dmf_dymeg.common.tabular import feature_columns

FORMULA_LOCK_VERSION = "formula_lock_v2_1"


@dataclass(frozen=True)
class DShiftConfig:
    k_fold: int = 5
    b_perm: int = 99
    q_fdr: float = 0.10
    rf_estimators: int = 24
    rf_max_depth: int = 7
    rf_min_leaf: int = 8
    eps: float = 1e-12
    seed: int = 0
    channels: tuple[str, ...] = ("loc", "scale", "marg")
    context_size: int | None = None
    n_importance_repeats: int = 3


@dataclass(frozen=True)
class Signature:
    slots: list[tuple[int, int, int]]
    high_shift: set[tuple[int, int, int]]
    z_profile: dict[tuple[int, int, int], float]
    p_values: dict[tuple[int, int, int], float]
    channel_observed: dict[tuple[int, int, int], dict[str, float]]


def _rf(seed: int, cfg: DShiftConfig) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=cfg.rf_estimators,
        max_depth=cfg.rf_max_depth,
        min_samples_leaf=cfg.rf_min_leaf,
        n_jobs=1,
        random_state=seed,
    )


def learn_frozen_contexts(real_df: pd.DataFrame, cfg: DShiftConfig) -> dict[str, list[str]]:
    """Learn formula-lock-v2 frozen real-derived contexts C_j."""
    feats = feature_columns(real_df)
    d = len(feats)
    m = cfg.context_size or min(5, max(1, math.ceil(math.sqrt(d))))
    contexts: dict[str, list[str]] = {}
    for j, target in enumerate(feats):
        others = [c for c in feats if c != target]
        if not others:
            contexts[target] = []
            continue
        x = real_df[others].to_numpy(dtype=float)
        y = real_df[target].to_numpy(dtype=float)
        model = _rf(cfg.seed + 101 * (j + 1), cfg)
        model.fit(x, y)
        try:
            imp = permutation_importance(
                model,
                x,
                y,
                scoring="neg_mean_squared_error",
                n_repeats=cfg.n_importance_repeats,
                random_state=cfg.seed + 701 * (j + 1),
                n_jobs=1,
            )
            mean_imp = np.asarray(imp.importances_mean, dtype=float)
            std_imp = np.asarray(imp.importances_std, dtype=float)
        except Exception:
            mean_imp = np.asarray(model.feature_importances_, dtype=float)
            std_imp = np.zeros_like(mean_imp)
        order = sorted(range(len(others)), key=lambda i: (-mean_imp[i], std_imp[i], i))
        contexts[target] = [others[i] for i in order[:m]]
    return contexts


def _effective_kfold(env: np.ndarray, requested: int) -> int:
    counts = np.bincount(pd.Series(env).rank(method="dense").astype(int).to_numpy() - 1)
    if len(counts) == 0:
        return 2
    return max(2, min(int(requested), int(counts.min())))


def crossfit_residuals(
    pair_df: pd.DataFrame,
    target: str,
    context: list[str],
    cfg: DShiftConfig,
    *,
    seed_offset: int = 0,
) -> np.ndarray:
    """Out-of-fold residuals for one table, variable, and environment pair."""
    y = pair_df[target].to_numpy(dtype=float)
    env = pair_df["E"].to_numpy(dtype=int)
    n = len(pair_df)
    residuals = np.empty(n, dtype=float)
    k = _effective_kfold(env, cfg.k_fold)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=cfg.seed + seed_offset)
    if not context:
        for train_idx, test_idx in skf.split(np.zeros(n), env):
            residuals[test_idx] = y[test_idx] - float(np.mean(y[train_idx]))
        return residuals
    x = pair_df[context].to_numpy(dtype=float)
    for fold, (train_idx, test_idx) in enumerate(skf.split(x, env)):
        model = _rf(cfg.seed + seed_offset + 9973 * (fold + 1), cfg)
        model.fit(x[train_idx], y[train_idx])
        residuals[test_idx] = y[test_idx] - model.predict(x[test_idx])
    return residuals


def _safe_stat(fn, a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    try:
        value = float(fn(a, b))
    except (ValueError, FloatingPointError):
        return 0.0
    return float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))


def _kruskal_stat(a: np.ndarray, b: np.ndarray) -> float:
    return _safe_stat(lambda u, v: kruskal(u, v).statistic, a, b)


def _levene_stat(a: np.ndarray, b: np.ndarray) -> float:
    return _safe_stat(lambda u, v: levene(u, v, center="median").statistic, a, b)


def _ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    return _safe_stat(lambda u, v: ks_2samp(u, v).statistic, a, b)


def _channel_raw_values(
    residuals: np.ndarray,
    values: np.ndarray,
    mask_a: np.ndarray,
    channels: Iterable[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for channel in channels:
        if channel == "loc":
            out[channel] = _kruskal_stat(residuals[mask_a], residuals[~mask_a])
        elif channel == "scale":
            out[channel] = _levene_stat(residuals[mask_a], residuals[~mask_a])
        elif channel == "marg":
            out[channel] = _ks_stat(values[mask_a], values[~mask_a])
        else:
            raise ValueError(f"Unknown channel={channel!r}")
    return out


def _within_pool_z(raw: np.ndarray, eps: float) -> np.ndarray:
    """Leave-one-out permutation z profile for a channel."""
    greater_equal = (raw[None, :] >= raw[:, None]).sum(axis=1) - 1
    p_values = (1.0 + greater_equal) / len(raw)
    return -np.log10(p_values + eps)


def slot_max_z_pvalue(
    residuals: np.ndarray,
    values: np.ndarray,
    observed_mask_a: np.ndarray,
    cfg: DShiftConfig,
    *,
    seed: int,
) -> tuple[float, dict[str, float]]:
    """Unified max-z permutation p-value for one (j,a,b) slot."""
    rng = np.random.default_rng(seed)
    n = len(values)
    n_a = int(observed_mask_a.sum())
    masks = [observed_mask_a.astype(bool)]
    for _ in range(cfg.b_perm):
        chosen = rng.choice(n, size=n_a, replace=False)
        mask = np.zeros(n, dtype=bool)
        mask[chosen] = True
        masks.append(mask)

    raw_by_channel = {channel: np.empty(len(masks), dtype=float) for channel in cfg.channels}
    for idx, mask in enumerate(masks):
        raw = _channel_raw_values(residuals, values, mask, cfg.channels)
        for channel, value in raw.items():
            raw_by_channel[channel][idx] = value

    z_by_channel = np.vstack([_within_pool_z(raw_by_channel[c], cfg.eps) for c in cfg.channels])
    combined = z_by_channel.max(axis=0)
    p_value = float((1 + np.sum(combined[1:] >= combined[0])) / len(combined))
    observed = {channel: float(raw_by_channel[channel][0]) for channel in cfg.channels}
    observed["combined_z"] = float(combined[0])
    return p_value, observed


def _bh_reject(p_values: np.ndarray, q: float) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    thresholds = q * (np.arange(1, m + 1) / max(m, 1))
    passed = p[order] <= thresholds
    reject = np.zeros(m, dtype=bool)
    if passed.any():
        cutoff = p[order][np.where(passed)[0].max()]
        reject = p <= cutoff
    return reject


def shift_signature(
    df: pd.DataFrame,
    contexts: dict[str, list[str]],
    cfg: DShiftConfig,
    *,
    seed_offset: int = 0,
) -> Signature:
    """Compute practical shift profiles using frozen contexts and BH-FDR decisions.

    The reference and candidate calls use separate offsets from the configured seed.
    Profile coordinates are -log10(p + eps), as in the appendix detector definition.
    """
    feats = feature_columns(df)
    envs = sorted(int(e) for e in df["E"].unique())
    pairs = list(combinations(envs, 2))
    slots: list[tuple[int, int, int]] = []
    pvals: list[float] = []
    observed_by_slot: dict[tuple[int, int, int], dict[str, float]] = {}
    for j, col in enumerate(feats):
        for a, b in pairs:
            pair_df = df[df["E"].isin([a, b])].reset_index(drop=True)
            if len(pair_df) < 20:
                p_value = 1.0
                observed = {channel: 0.0 for channel in cfg.channels}
                observed["combined_z"] = 0.0
            else:
                if any(channel in {"loc", "scale"} for channel in cfg.channels):
                    residuals = crossfit_residuals(
                        pair_df,
                        col,
                        contexts.get(col, []),
                        cfg,
                        seed_offset=seed_offset + 1009 * (j + 1) + 37 * a + b,
                    )
                else:
                    residuals = np.zeros(len(pair_df), dtype=float)
                values = pair_df[col].to_numpy(dtype=float)
                mask_a = pair_df["E"].to_numpy(dtype=int) == a
                p_value, observed = slot_max_z_pvalue(
                    residuals,
                    values,
                    mask_a,
                    cfg,
                    seed=cfg.seed + seed_offset + 7919 * (j + 1) + 137 * a + b,
                )
            slot = (j, a, b)
            slots.append(slot)
            pvals.append(p_value)
            observed_by_slot[slot] = observed
    p_arr = np.asarray(pvals, dtype=float)
    reject = _bh_reject(p_arr, cfg.q_fdr)
    high_shift = {slot for slot, flag in zip(slots, reject, strict=True) if bool(flag)}
    p_values = {slot: float(p) for slot, p in zip(slots, pvals, strict=True)}
    z_profile = {slot: float(-np.log10(p + cfg.eps)) for slot, p in zip(slots, pvals, strict=True)}
    return Signature(slots, high_shift, z_profile, p_values, observed_by_slot)


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if len(left) == 0:
        return np.nan
    if np.allclose(left, right, equal_nan=True):
        return 1.0
    if np.nanstd(left) < 1e-12 or np.nanstd(right) < 1e-12:
        return 0.0
    return float(np.nan_to_num(spearmanr(left, right).statistic, nan=0.0))


def _hmean(a: float, b: float, eps: float = 1e-12) -> float:
    return float(2.0 * a * b / (a + b + eps))


def signature_scores(real_sig: Signature, syn_sig: Signature, *, prefix: str = "") -> dict[str, float | str]:
    slots = real_sig.slots
    if slots != syn_sig.slots:
        raise ValueError("Real and synthetic signatures use different slots.")
    h_real = real_sig.high_shift
    h_syn = syn_sig.high_shift
    n_slots = len(slots)
    z_real = np.asarray([real_sig.z_profile[s] for s in slots], dtype=float)
    z_syn = np.asarray([syn_sig.z_profile[s] for s in slots], dtype=float)
    profile_corr = _safe_spearman(z_real, z_syn)
    out: dict[str, float | str] = {
        f"{prefix}real_shift_density": len(h_real) / max(n_slots, 1),
        f"{prefix}syn_shift_density": len(h_syn) / max(n_slots, 1),
        f"{prefix}profile_corr": profile_corr,
        f"{prefix}n_slots": float(n_slots),
        f"{prefix}bps_degenerate": False,
        f"{prefix}degeneracy_reason": "none",
    }
    if not h_real:
        density = len(h_syn) / max(n_slots, 1)
        out.update({
            f"{prefix}mode": "no_shift",
            f"{prefix}bps_degenerate": True,
            f"{prefix}degeneracy_reason": "real_signature_empty",
            f"{prefix}recall_prac": np.nan,
            f"{prefix}spec_prac": float(1.0 - density),
            f"{prefix}bps_prac": np.nan,
            f"{prefix}pairwise_fpr": float(density),
            f"{prefix}all_shift_coverage": np.nan,
        })
        k = 1
    elif len(h_real) == n_slots:
        coverage = len(h_syn) / max(n_slots, 1)
        out.update({
            f"{prefix}mode": "all_shift_degenerate",
            f"{prefix}bps_degenerate": True,
            f"{prefix}degeneracy_reason": "real_signature_all_slots",
            f"{prefix}recall_prac": np.nan,
            f"{prefix}spec_prac": np.nan,
            f"{prefix}bps_prac": np.nan,
            f"{prefix}pairwise_fpr": np.nan,
            f"{prefix}all_shift_coverage": float(coverage),
        })
        k = max(1, len(h_real))
    else:
        recall = len(h_real & h_syn) / len(h_real)
        invariant = [slot for slot in slots if slot not in h_real]
        specificity = sum(1 for slot in invariant if slot not in h_syn) / len(invariant)
        out.update({
            f"{prefix}mode": "positive",
            f"{prefix}recall_prac": float(recall),
            f"{prefix}spec_prac": float(specificity),
            f"{prefix}bps_prac": _hmean(recall, specificity),
            f"{prefix}all_shift_coverage": np.nan,
        })
        k = max(1, len(h_real))
    top_real = set(sorted(slots, key=lambda s: real_sig.z_profile[s], reverse=True)[:k])
    top_syn = set(sorted(slots, key=lambda s: syn_sig.z_profile[s], reverse=True)[:k])
    out[f"{prefix}topk_overlap"] = len(top_real & top_syn) / max(k, 1)
    return out
