"""Localize injected changes with DyMeG's training-only gate decisions."""

from __future__ import annotations

import math
import zlib

import numpy as np
import pandas as pd

from dmf_dymeg.data.scm import SCMCase
from dmf_dymeg.dymeg.plan import GenerationPlan

COUNTS = ["tp", "fp", "fn", "tn"]
LEARNED = "learned_mmd"


def exact_count(size: int, opened: int, seed: int) -> np.ndarray:
    """Uniformly move the open gates within one case, excluding the reference."""
    result = np.zeros(size, dtype=bool)
    if opened:
        result[np.random.default_rng(seed).choice(size, size=opened, replace=False)] = True
    return result


def audit_case(
    plan: GenerationPlan,
    truth: SCMCase,
    case: dict,
    *,
    index: int,
    seed: int,
    representative_seed: int,
    recorded: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compare an already fitted plan with truth. Never fit on SCM labels."""
    if (
        plan.gates.shape != (truth.n_envs, truth.n_vars)
        or truth.n_envs < 2
        or not np.isin(plan.gates, [0, 1]).all()
        or plan.gates[0].any()
        or sorted(plan.order) != list(range(truth.n_vars))
    ):
        raise ValueError("Expected binary gates, a closed reference and a full generation order.")
    learned = plan.gates[1:].astype(bool).ravel()
    digest = plan.route_digest()
    density = float(learned.mean())
    verification = "reconstructed"
    if recorded is not None:
        if recorded.get("route_policy") != "mmd" or not math.isclose(
            recorded["gate_density"], density, abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError("Reconstructed gate density differs from the supplied DyMeG run.")
        verification = "density"
        if "order_and_gate_sha256" in recorded:
            if recorded["order_and_gate_sha256"] != digest:
                raise ValueError("Reconstructed order or gate locations differ from the supplied DyMeG run.")
            verification = "order_and_gates"

    injected = np.zeros_like(plan.gates, dtype=bool)
    for env, targets in enumerate(truth.shift_targets_by_env):
        injected[env, list(targets)] = True
    if injected[0].any() or (case["shift_mode"] == "positive") != bool(injected.any()):
        raise ValueError("SCM shift labels contradict the declared case.")
    actual = injected[1:].sum(axis=1)
    labels = injected[1:].ravel()
    roots = truth.adjacency.sum(axis=0) == 0
    envs, targets = np.indices(injected[1:].shape).reshape(2, -1)
    common = {
        "case_id": case["case_id"],
        "case_index": index,
        "shift_mode": case["shift_mode"],
        "graph_family": truth.graph_family,
        "case_target_kind": case["shift_target_kind"],
        "shift_type": truth.shift_type if injected.any() else "no_shift",
        "shift_count": case["shift_count"],
    }
    slots = pd.DataFrame(
        {
            **common,
            "environment": envs + 1,
            "target": targets,
            "actual_shift_targets_per_env": actual[envs],
            "target_role": np.where(roots[targets], "root", "non_root"),
            "truth": labels.astype(int),
        }
    )
    controls = {
        LEARNED: learned,
        "all_closed": np.zeros_like(learned),
        "all_open": np.ones_like(learned),
        "density_matched_random_rep0": exact_count(
            len(labels), int(learned.sum()), representative_seed + index
        ),
    }
    rows = []
    for method, predicted in controls.items():
        outcome = np.where(labels, np.where(predicted, "tp", "fn"), np.where(predicted, "fp", "tn"))
        rows.append(slots.assign(method=method, prediction=predicted.astype(int), outcome=outcome))
    return pd.concat(rows, ignore_index=True), {
        **common,
        "nonreference_slots": len(labels),
        "true_gate_count": int(labels.sum()),
        "learned_gate_count": int(learned.sum()),
        "method_seed": seed,
        "mmd_seed": seed + 23,
        "order": plan.order,
        "order_and_gate_sha256": digest,
        "verification": verification,
        "recorded_gate_density": None if recorded is None else recorded["gate_density"],
        "reconstructed_gate_density": density,
    }


def _ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)


def measures(counts: np.ndarray) -> dict:
    """Compute metrics from (..., 4) counts in TP, FP, FN, TN order."""
    tp, fp, fn, tn = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    size = tp + fp + fn + tn
    recall = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": recall,
        "specificity": specificity,
        "fpr": _ratio(fp, tn + fp),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": _ratio(tp + tn, size),
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": _ratio(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))),
        "true_density": _ratio(tp + fn, size),
        "predicted_density": _ratio(tp + fp, size),
    }


def _case_counts(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["case_id", "outcome"]).size().unstack(fill_value=0).reindex(columns=COUNTS, fill_value=0)
    )


def _interval(values: np.ndarray) -> tuple:
    valid = values[np.isfinite(values)]
    return np.quantile(valid, (0.025, 0.975)) if len(valid) else (math.nan, math.nan)


def _aggregate(counts: np.ndarray, *, macro: bool, seed: int, repeats: int) -> dict:
    total = counts.sum(axis=0)
    row = {**dict(zip(COUNTS, total, strict=True)), "n_slots": total.sum(), "n_cases": len(counts)}
    indices = np.random.default_rng(seed).integers(len(counts), size=(repeats, len(counts)))
    point = measures(total)
    case_scores = measures(counts)
    if macro:
        draws = {}
        for name, values in case_scores.items():
            valid = np.isfinite(values)
            point[name] = values[valid].mean() if valid.any() else math.nan
            draws[name] = _ratio(np.nansum(values[indices], axis=1), valid[indices].sum(axis=1))
    else:
        draws = measures(counts[indices].sum(axis=1))
    for name, values in draws.items():
        low, high = _interval(values) if len(counts) > 1 else (math.nan, math.nan)
        row[name] = float(point[name])
        row[name + "_valid_cases"] = int(np.isfinite(case_scores[name]).sum())
        row[name + "_ci_low"], row[name + "_ci_high"] = low, high
    return row


def _groups(slots: pd.DataFrame):
    positive = slots.shift_mode == "positive"
    yield "pool", "positive", positive
    yield "pool", "no_shift", ~positive
    yield "pool", "all", np.ones(len(slots), dtype=bool)
    for field in (
        "shift_count",
        "actual_shift_targets_per_env",
        "shift_type",
        "case_target_kind",
        "graph_family",
        "target_role",
    ):
        for value in sorted(slots.loc[positive, field].unique()):
            yield field, str(value), positive & (slots[field] == value)
    for value in sorted(slots.loc[~positive, "graph_family"].unique()):
        yield "no_shift_graph_family", value, ~positive & (slots.graph_family == value)


def _random_null(slots: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Generate before slicing by target role. Per-subgroup matching would change the null.
    slots = slots.sort_values(["case_index", "environment", "target"]).reset_index(drop=True)
    repeats = config["random_repeats"]
    draws = np.zeros((repeats, len(slots)), dtype=bool)
    for index, frame in slots.groupby("case_index"):
        opened = int(frame.prediction.sum())
        if opened:
            seeds = config["random_seed"] + index + 1_000_003 * np.arange(repeats)
            draws[:, frame.index] = [exact_count(len(frame), opened, int(seed)) for seed in seeds]
    rows, summaries = [], []
    for dim, group, mask in _groups(slots):
        if dim not in {"pool", "shift_type", "graph_family", "target_role"} or not mask.any():
            continue
        truth = slots.truth.to_numpy(bool)
        tp = draws[:, mask & truth].sum(axis=1)
        fp = draws[:, mask & ~truth].sum(axis=1)
        counts = np.column_stack([tp, fp, (mask & truth).sum() - tp, (mask & ~truth).sum() - fp])
        stats = measures(counts)
        rows.append(
            pd.DataFrame(
                {
                    "dimension": dim,
                    "group": group,
                    "replicate": np.arange(repeats),
                    **dict(zip(COUNTS, counts.T, strict=True)),
                    **stats,
                }
            )
        )
        observed = measures(_case_counts(slots[mask]).to_numpy().sum(axis=0))
        for name, values in stats.items():
            valid = values[np.isfinite(values)]
            low, high = _interval(values)
            learned = float(observed[name])
            p = math.nan
            if len(valid) and math.isfinite(learned) and not name.endswith("density"):
                as_good = valid <= learned if name == "fpr" else valid >= learned
                p = (1 + as_good.sum()) / (1 + len(valid))
            summaries.append(
                {
                    "dimension": dim,
                    "group": group,
                    "metric": name,
                    "learned": learned,
                    "random_mean": valid.mean() if len(valid) else math.nan,
                    "random_q025": low,
                    "random_q975": high,
                    "valid_repeats": len(valid),
                    "p_as_good_or_better": p,
                }
            )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summaries)


def reports(slots: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    """Bootstrap cases as clusters. Retain undefined metrics and their valid counts."""
    keys = ["case_id", "method", "environment", "target"]
    if slots.duplicated(keys).any() or slots.environment.eq(0).any():
        raise ValueError("Duplicate gate decisions or reference-environment slots.")
    by_case, aggregate, subgroups = [], [], []
    for idx, (method, part) in enumerate(slots.groupby("method", sort=True)):
        part = part.sort_values(["case_index", "environment", "target"])
        counts = _case_counts(part)
        metadata = part.drop_duplicates("case_id").set_index("case_id")
        cases = metadata[
            [
                "case_index",
                "shift_mode",
                "shift_type",
                "shift_count",
                "actual_shift_targets_per_env",
                "case_target_kind",
                "graph_family",
            ]
        ].join(counts)
        by_case.append(
            cases.assign(
                method=method, n_slots=cases[COUNTS].sum(axis=1), **measures(cases[COUNTS].to_numpy())
            ).reset_index()
        )
        for pool_idx, (dim, group, mask) in enumerate(_groups(part)):
            if not mask.any():
                continue
            frame = part[mask]
            counts = _case_counts(frame)
            # Historical two-target IDs omitted "sc2". Preserve the original bootstrap order.
            counts = counts.sort_index(key=lambda ids: ids.str.replace("pos_sc2_", "pos_", regex=False))
            repeats = config["bootstrap_repeats"]
            if dim == "pool":
                seed = config["bootstrap_seed"] + 10_007 * idx + 101 * pool_idx
                for macro in (False, True):
                    matrix = counts.loc[frame.case_id.unique()] if macro else counts
                    aggregate.append(
                        {
                            "pool": group,
                            "method": method,
                            "aggregation": "case_macro" if macro else "micro",
                            **_aggregate(
                                matrix.to_numpy(), macro=macro, seed=seed + 100_003 * macro, repeats=repeats
                            ),
                        }
                    )
            else:
                label = f"{float(group)}" if dim == "actual_shift_targets_per_env" else group
                offset = zlib.crc32(f"{dim}|{label}|{method}".encode())
                subgroups.append(
                    {
                        "dimension": dim,
                        "group": group,
                        "method": method,
                        **_aggregate(
                            counts.to_numpy(),
                            macro=False,
                            seed=config["bootstrap_seed"] + 500_009 + offset,
                            repeats=repeats,
                        ),
                    }
                )
    replicates, summary = _random_null(slots[slots.method == LEARNED], config)
    return {
        "gate-slots.csv": slots,
        "case-metrics.csv": pd.concat(by_case, ignore_index=True),
        "aggregate-metrics.csv": pd.DataFrame(aggregate),
        "subgroup-metrics.csv": pd.DataFrame(subgroups),
        "random-replicates.csv": replicates,
        "random-summary.csv": summary,
    }
