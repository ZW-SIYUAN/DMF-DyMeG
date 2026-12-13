"""Oracle profiles for controlled metric validation.

These helpers implement the v2.3 controlled-SCM oracle side:

    M_star(j, a, b)
    oracle_shift_fidelity = Spearman(Z_synthetic, M_star)
    Profile_corr = Spearman(Z_synthetic, Z_real)

They intentionally do not estimate practical shift signatures.  Runners should
compute practical `Z` profiles separately, then call these frozen bridge
functions so the oracle definition cannot drift across experiments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from dmf_dymeg.data.scm import TRANSFORMS, NodeMechanism, SCMCase

ORACLE_BRIDGE_VERSION = "oracle_bridge_v2_3"


Slot = tuple[int, int, int]


@dataclass(frozen=True)
class MStarConfig:
    """Frozen normalization constants for the v2.3 mechanism oracle profile."""

    coefficient_weight: float = 0.25
    bias_weight: float = 0.15
    transform_weight: float = 0.20
    noise_weight: float = 0.20
    functional_weight: float = 0.20
    bias_scale: float = 1.0
    functional_scale: float = 1.0
    eps: float = 1e-12

    def to_dict(self) -> dict[str, float | str]:
        out: dict[str, float | str] = asdict(self)
        out["oracle_bridge_version"] = ORACLE_BRIDGE_VERSION
        return out


@dataclass(frozen=True)
class MechanismDistance:
    distance: float
    coefficient: float
    bias: float
    transform: float
    noise: float
    functional: float
    active_weight: float


@dataclass(frozen=True)
class OracleShiftProfile:
    slots: list[Slot]
    m_star: dict[Slot, float]
    y_star: dict[Slot, int]
    config: dict[str, float | str]

    def flatten_m_star(self) -> np.ndarray:
        return np.asarray([self.m_star[s] for s in self.slots], dtype=float)

    def flatten_y_star(self) -> np.ndarray:
        return np.asarray([self.y_star[s] for s in self.slots], dtype=int)


def _bounded_fraction(numerator: float, denominator: float, eps: float) -> float:
    num = float(abs(numerator))
    den = float(abs(denominator)) + float(eps)
    if num <= eps:
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


def _bounded_ratio(value: float) -> float:
    value = float(abs(value))
    if value <= 0.0:
        return 0.0
    return float(value / (1.0 + value))


def _aligned_weight_vectors(left: NodeMechanism, right: NodeMechanism) -> tuple[np.ndarray, np.ndarray]:
    parents = sorted(set(left.parents) | set(right.parents))
    left_by_parent = {p: w for p, w in zip(left.parents, left.weights, strict=True)}
    right_by_parent = {p: w for p, w in zip(right.parents, right.weights, strict=True)}
    a = np.asarray([left_by_parent.get(p, 0.0) for p in parents], dtype=float)
    b = np.asarray([right_by_parent.get(p, 0.0) for p in parents], dtype=float)
    return a, b


def _transform_distance(left: NodeMechanism, right: NodeMechanism) -> float:
    parents = sorted(set(left.parents) | set(right.parents))
    if not parents:
        return 0.0
    left_by_parent = {p: t for p, t in zip(left.parents, left.transforms, strict=True)}
    right_by_parent = {p: t for p, t in zip(right.parents, right.transforms, strict=True)}
    mismatches = [
        left_by_parent.get(p, "__missing__") != right_by_parent.get(p, "__missing__")
        for p in parents
    ]
    return float(np.mean(mismatches)) if mismatches else 0.0


def _deterministic_signal(mechanism: NodeMechanism, parent_inputs: np.ndarray, parent_order: Sequence[int]) -> np.ndarray:
    n = parent_inputs.shape[0]
    signal = np.full(n, float(mechanism.bias), dtype=float)
    parent_to_col = {int(parent): idx for idx, parent in enumerate(parent_order)}
    for parent, weight, transform_name in zip(
        mechanism.parents,
        mechanism.weights,
        mechanism.transforms,
        strict=True,
    ):
        if int(parent) not in parent_to_col:
            continue
        transform = TRANSFORMS[str(transform_name)]
        signal += float(weight) * transform(parent_inputs[:, parent_to_col[int(parent)]])
    return signal


def _reference_parent_inputs(
    reference_df: pd.DataFrame | None,
    parent_order: Sequence[int],
    env_a: int,
    env_b: int,
) -> np.ndarray | None:
    if reference_df is None or not parent_order:
        return None
    parent_cols = [f"X{int(p)}" for p in parent_order]
    if "E" not in reference_df.columns or any(col not in reference_df.columns for col in parent_cols):
        return None
    pair = reference_df[reference_df["E"].isin([env_a, env_b])]
    if len(pair) == 0:
        return None
    return pair[parent_cols].to_numpy(dtype=float)


def mechanism_distance(
    left: NodeMechanism,
    right: NodeMechanism,
    *,
    reference_df: pd.DataFrame | None = None,
    env_a: int = 0,
    env_b: int = 1,
    config: MStarConfig | None = None,
) -> MechanismDistance:
    """Return a frozen, bounded mechanism distance in [0, 1].

    The formula uses component-wise distances and a weighted average over
    components that are meaningful for the mechanism pair.  The constants are
    protocol constants, not tuned from generator results.
    """

    cfg = config or MStarConfig()
    weights_left, weights_right = _aligned_weight_vectors(left, right)
    if len(weights_left):
        weight_delta = float(np.linalg.norm(weights_left - weights_right))
        weight_scale = float(np.linalg.norm(weights_left) + np.linalg.norm(weights_right) + cfg.eps)
        coefficient = _bounded_fraction(weight_delta, weight_scale, cfg.eps)
    else:
        coefficient = 0.0

    bias_delta = abs(float(left.bias) - float(right.bias))
    bias_scale = abs(float(left.bias)) + abs(float(right.bias)) + float(cfg.bias_scale)
    bias = _bounded_fraction(bias_delta, bias_scale, cfg.eps)

    transform = _transform_distance(left, right)

    log_noise_delta = abs(math.log((float(left.noise_scale) + cfg.eps) / (float(right.noise_scale) + cfg.eps)))
    noise = _bounded_ratio(log_noise_delta)
    if bool(left.heteroskedastic) != bool(right.heteroskedastic):
        noise = max(noise, 1.0)

    parent_order = sorted(set(left.parents) | set(right.parents))
    functional = 0.0
    parent_inputs = _reference_parent_inputs(reference_df, parent_order, env_a, env_b)
    if parent_inputs is not None and len(parent_inputs):
        signal_left = _deterministic_signal(left, parent_inputs, parent_order)
        signal_right = _deterministic_signal(right, parent_inputs, parent_order)
        diff = float(np.mean(np.abs(signal_left - signal_right)))
        scale = float(np.std(signal_left) + np.std(signal_right) + cfg.functional_scale)
        functional = _bounded_fraction(diff, scale, cfg.eps)

    components: list[tuple[float, float]] = []
    if len(weights_left) or len(weights_right):
        components.append((cfg.coefficient_weight, coefficient))
    components.append((cfg.bias_weight, bias))
    if parent_order:
        components.append((cfg.transform_weight, transform))
    components.append((cfg.noise_weight, noise))
    if parent_inputs is not None and parent_order:
        components.append((cfg.functional_weight, functional))

    active_weight = float(sum(weight for weight, _ in components))
    distance = 0.0 if active_weight <= cfg.eps else float(sum(w * v for w, v in components) / active_weight)
    return MechanismDistance(
        distance=float(np.clip(distance, 0.0, 1.0)),
        coefficient=float(np.clip(coefficient, 0.0, 1.0)),
        bias=float(np.clip(bias, 0.0, 1.0)),
        transform=float(np.clip(transform, 0.0, 1.0)),
        noise=float(np.clip(noise, 0.0, 1.0)),
        functional=float(np.clip(functional, 0.0, 1.0)),
        active_weight=active_weight,
    )


def oracle_shift_profile(
    case: SCMCase,
    *,
    reference_df: pd.DataFrame | None = None,
    config: MStarConfig | None = None,
) -> OracleShiftProfile:
    """Compute exact SCM support labels and continuous mechanism distances."""

    cfg = config or MStarConfig()
    envs = list(range(case.n_envs))
    slots: list[Slot] = []
    m_star: dict[Slot, float] = {}
    y_star: dict[Slot, int] = {}
    for node in range(case.n_vars):
        for env_a, env_b in combinations(envs, 2):
            slot = (int(node), int(env_a), int(env_b))
            left = case.mechanisms_by_env[env_a][node]
            right = case.mechanisms_by_env[env_b][node]
            distance = mechanism_distance(
                left,
                right,
                reference_df=reference_df,
                env_a=env_a,
                env_b=env_b,
                config=cfg,
            ).distance
            slots.append(slot)
            m_star[slot] = distance
            y_star[slot] = int(left != right)
    return OracleShiftProfile(slots=slots, m_star=m_star, y_star=y_star, config=cfg.to_dict())


def flatten_profile(slots: Sequence[Slot], profile: Mapping[Slot, float]) -> np.ndarray:
    missing = [slot for slot in slots if slot not in profile]
    if missing:
        raise ValueError(f"profile is missing {len(missing)} slots; first missing slot={missing[0]!r}")
    return np.asarray([profile[slot] for slot in slots], dtype=float)


def safe_spearman(left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray) -> float:
    """Protocol v2.3 Spearman with explicit undefined-tie behavior."""

    left_arr = np.asarray(left, dtype=float)
    right_arr = np.asarray(right, dtype=float)
    finite = np.isfinite(left_arr) & np.isfinite(right_arr)
    left_arr = left_arr[finite]
    right_arr = right_arr[finite]
    if len(left_arr) < 2:
        return float("nan")
    if len(np.unique(left_arr)) < 2 or len(np.unique(right_arr)) < 2:
        return float("nan")
    stat = spearmanr(left_arr, right_arr).statistic
    return float(stat) if np.isfinite(stat) else float("nan")


def oracle_shift_fidelity(z_synthetic: Mapping[Slot, float], oracle: OracleShiftProfile) -> float:
    """Spearman(flatten(Z_synthetic), flatten(M_star))."""

    z_syn = flatten_profile(oracle.slots, z_synthetic)
    return safe_spearman(z_syn, oracle.flatten_m_star())


def profile_corr(z_synthetic: Mapping[Slot, float], z_real: Mapping[Slot, float], slots: Sequence[Slot]) -> float:
    """Spearman(flatten(Z_synthetic), flatten(Z_real))."""

    z_syn = flatten_profile(slots, z_synthetic)
    z_ref = flatten_profile(slots, z_real)
    return safe_spearman(z_syn, z_ref)


def support_ap_auprc(z_synthetic: Mapping[Slot, float], oracle: OracleShiftProfile) -> dict[str, float]:
    """Secondary support diagnostics against Y_star.

    Undefined support settings are returned as NaN rather than coerced to 0 or 1.
    """

    y_true = oracle.flatten_y_star()
    if len(np.unique(y_true)) < 2:
        return {
            "oracle_shift_ap": float("nan"),
            "oracle_shift_auprc": float("nan"),
            "support_defined": 0.0,
        }
    scores = flatten_profile(oracle.slots, z_synthetic)
    finite = np.isfinite(scores)
    y_true = y_true[finite]
    scores = scores[finite]
    if len(y_true) < 2 or len(np.unique(y_true)) < 2:
        return {
            "oracle_shift_ap": float("nan"),
            "oracle_shift_auprc": float("nan"),
            "support_defined": 0.0,
        }
    precision, recall, _ = precision_recall_curve(y_true, scores)
    return {
        "oracle_shift_ap": float(average_precision_score(y_true, scores)),
        "oracle_shift_auprc": float(auc(recall, precision)),
        "support_defined": 1.0,
    }
