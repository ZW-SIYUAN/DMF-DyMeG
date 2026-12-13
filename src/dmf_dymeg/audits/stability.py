"""Gate-only hyperparameter and construction-seed audits from the appendix."""

from dataclasses import asdict, replace
from io import StringIO

import numpy as np
import pandas as pd

from dmf_dymeg.dymeg.context import prepare_contexts
from dmf_dymeg.dymeg.gates import estimate_mmd_residual_gates
from dmf_dymeg.dymeg.plan import DyMeGConfig, GenerationPlan

from .gate import measures

SWEEPS = {"gate_sensitivity", "gate_seeds"}
KINDS = SWEEPS | {"categorical_residual"}


def settings(audit: dict) -> dict:
    """Expand one-factor perturbations or independent context and MMD seed offsets."""
    jobs = {"default": {}}
    if audit["kind"] == "gate_seeds":
        base = audit["nominal_seed"]
        for arm in audit["arms"]:
            if arm not in {"context_only", "mmd_only", "joint"}:
                raise ValueError(f"Unknown construction-seed arm {arm!r}.")
            for seed in audit["alternatives"]:
                key = f"{arm}_seed{seed}"
                if type(seed) is not int or seed == base or key in jobs:
                    raise ValueError("Use distinct integer seeds different from the nominal seed.")
                jobs[key] = {
                    "context_offset": 0 if arm == "mmd_only" else seed - base,
                    "mmd_offset": 0 if arm == "context_only" else seed - base,
                }
    else:
        for factor, values in audit["grid"].items():
            if factor not in {"context_k", "threshold_multiplier", "bandwidth_scale", "null_splits"}:
                raise ValueError(f"Unsupported gate parameter {factor!r}.")
            for value in values:
                key = f"{factor}_{value}".replace(".", "p")
                if (key in jobs or type(value) not in (float, int) or not np.isfinite(value)
                        or value < 0 or (value == 0 and factor != "context_k")
                        or (factor in {"context_k", "null_splits"} and type(value) is not int)):
                    raise ValueError(f"Invalid or repeated {factor} value {value!r}.")
                jobs[key] = {factor: value}
    if len(jobs) < 2:
        raise ValueError("At least one gate perturbation is required.")
    return jobs


def run_case(train, truth, case: dict, config: DyMeGConfig, seed: int, audit: dict):
    """Infer the order and all gates on training rows, then consult injected shifts."""
    train = pd.read_csv(StringIO(train.to_csv(index=False)))
    contexts, fitted = {}, {}
    for name, change in settings(audit).items():
        context_seed = seed + change.get("context_offset", 0)
        gate_seed = seed + 23 + change.get("mmd_offset", 0)
        k = change.get("context_k", config.context.max_context_size)
        key = (context_seed, k)
        if key not in contexts:
            contexts[key] = prepare_contexts(train, replace(config.context, max_context_size=k), seed=context_seed)
        graph, projection, order = contexts[key]
        params = {**asdict(config.gate), **{k: change[k] for k in (
            "null_splits", "threshold_multiplier", "bandwidth_scale"
        ) if k in change}}
        z = estimate_mmd_residual_gates(
            train, adjacency=graph, order=order, predictor_mode="prefix", seed=gate_seed,
            config=config.forest, **params,
        ).gates
        fitted[name] = GenerationPlan(graph, projection, order, z), context_seed, gate_seed

    default = fitted["default"][0]
    rows = []
    for name, (plan, cseed, gseed) in fitted.items():
        for env in range(1, truth.n_envs):
            for node in range(truth.n_vars):
                rows.append({
                    "case_id": case["case_id"], "configuration": name, "context_seed": cseed,
                    "mmd_seed": gseed, "shift_mode": "positive" if case["shift_count"] else "no_shift",
                    "environment": env, "target": node, "truth": int(node in truth.shift_targets_by_env[env]),
                    "prediction": int(plan.gates[env, node]), "baseline": int(default.gates[env, node]),
                    "order": " ".join(map(str, plan.order)),
                })
    return {"case_id": case["case_id"], "configurations": len(fitted),
            "default_order_and_gate_sha256": default.route_digest()}, pd.DataFrame(rows)


def _intervals(counts, seed, repeats):
    # Bootstrap entire cases. Every non-reference slot stays attached to its case.
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(counts), size=(repeats, len(counts)))
    estimates = measures(counts[samples].sum(axis=1))
    result = {}
    for metric, values in estimates.items():
        finite = values[np.isfinite(values)]
        low, high = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
        result[metric + "_low"], result[metric + "_high"] = low, high
    return result


def reports(slots: pd.DataFrame, audit: dict) -> dict:
    """Pool confusion counts and compare every variant to the same default slots."""
    y, z, ref = (slots[c].astype(bool) for c in ("truth", "prediction", "baseline"))
    cells = slots.assign(
        tp=y & z, fp=~y & z, fn=y & ~z, tn=~y & ~z, shared=z & ref, either=z | ref, flips=z != ref,
    )
    keys = ["configuration", "shift_mode", "case_id"]
    counts = ["tp", "fp", "fn", "tn"]
    cases = cells.groupby(keys)[[*counts, "shared", "either", "flips"]].sum().reset_index()
    cases["jaccard"] = (cases.shared / cases.either).fillna(1.)
    cases["flip_rate"] = cases.flips / cases[counts].sum(axis=1)
    rows = []
    for i, (name, group) in enumerate(cases.groupby("configuration", sort=True)):
        for j, pool in enumerate(("positive", "no_shift", "all")):
            part = group if pool == "all" else group[group.shift_mode == pool]
            if part.empty:
                continue
            # Preserve the SCM identifiers' historical sort order for bootstrap draws.
            part = part.sort_values("case_id", key=lambda x: x.str.replace("pos_sc2_", "pos_", regex=False))
            matrix = part[counts].to_numpy()
            total = matrix.sum(axis=0)
            union = part.either.sum()
            rows.append({
                "configuration": name, "pool": pool, "cases": len(part),
                **dict(zip(counts, total, strict=True)),
                **{k: float(v) for k, v in measures(total).items()},
                **_intervals(matrix, audit["bootstrap_seed"] + 10007 * i + 101 * j, audit["bootstrap_repeats"]),
                "jaccard": part.shared.sum() / union if union else 1., "flips": part.flips.sum(),
                "flip_rate": part.flips.sum() / total.sum(), "mean_case_jaccard": part.jaccard.mean(),
            })
    return {"gate-slots.csv": slots, "case-stability.csv": cases, "aggregate-metrics.csv": pd.DataFrame(rows)}
