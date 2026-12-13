"""Small deterministic CPU example with controlled mechanism truth."""

from __future__ import annotations

from dataclasses import asdict

from dmf_dymeg.data.scm import make_scm_case, sample_from_case

from .evaluate import DShiftConfig, evaluate_dmf


def run_demo(seed: int = 11) -> dict:
    case = make_scm_case(
        graph_family="motif",
        mechanism_family="nonlinear",
        shift_type="coefficient",
        n_vars=4,
        n_envs=4,
        shift_count=1,
        seed=seed,
    )
    reference = sample_from_case(case, samples_per_env=100, seed=seed + 100)
    synthetic = sample_from_case(case, samples_per_env=100, seed=seed + 200)
    scores = evaluate_dmf(
        reference,
        synthetic,
        oracle=case,
        seed=seed,
        alpha=0.05,
        practical=DShiftConfig(
            seed=seed,
            k_fold=3,
            b_perm=49,
            q_fdr=0.25,
            rf_estimators=12,
            rf_max_depth=6,
            rf_min_leaf=5,
            context_size=2,
            n_importance_repeats=2,
        ),
        runtime={
            "default_estimators": 16,
            "residual_estimators": 12,
            "utility_estimators": 16,
            "n_jobs": 1,
            "stability_splits": 0,
        },
    )
    return {"reference_rows": len(reference), "synthetic_rows": len(synthetic),
            "metrics": {name: asdict(score) for name, score in scores.items()}}
