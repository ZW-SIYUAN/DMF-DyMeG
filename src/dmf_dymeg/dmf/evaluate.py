"""Compute raw DMF scores with explicit applicability and missingness."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO
from typing import Literal

import numpy as np
import pandas as pd

from dmf_dymeg.data.scm import SCMCase
from dmf_dymeg.data.table import TableSchema

from .oracle import oracle_shift_fidelity, oracle_shift_profile, profile_corr
from .signature import (
    DShiftConfig,
    learn_frozen_contexts,
    shift_signature,
    signature_scores,
)
from .structural import (
    detect_pairwise_mechanism_shifts,
    environment_conditioned_global_utility,
    local_markov_ci_score,
    metric_runtime,
)
from .utility import mixed_type_utility

MissingPolicy = Literal["preserve", "legacy_zero_fill"]
InputPolicy = Literal["strict", "legacy"]


@dataclass(frozen=True)
class MetricScore:
    """A raw score and its validity, with a reason for missing or imputed values."""

    value: float | None
    status: Literal["ok", "undefined", "not_applicable", "imputed"]
    reason: str | None = None


def _score(value: float, reason: str) -> MetricScore:
    return (
        MetricScore(float(value), "ok")
        if math.isfinite(value)
        else MetricScore(None, "undefined", reason)
    )


def _validate_inputs(
    reference: pd.DataFrame,
    synthetic: pd.DataFrame,
    holdout: pd.DataFrame | None,
    schema: TableSchema | None,
    *,
    strict: bool,
) -> None:
    """Check table structure in both modes and raw cells before strict scoring."""
    tables = {"reference": reference, "synthetic": synthetic}
    if holdout is not None:
        tables["holdout"] = holdout
    environment = schema.environment if schema else "E"
    columns = schema.column_order if schema else list(reference)
    if environment not in columns:
        raise ValueError(f"reference is missing the environment column {environment!r}.")
    for source, frame in tables.items():
        if strict and frame.empty:
            raise ValueError(f"{source} must contain rows.")
        if not frame.columns.is_unique:
            repeated = frame.columns[frame.columns.duplicated()].unique().tolist()
            raise ValueError(f"{source} has duplicate columns {repeated}.")
        if set(frame.columns) != set(columns):
            missing_columns = [col for col in columns if col not in frame]
            extra = [col for col in frame if col not in columns]
            raise ValueError(f"{source} has mismatched columns. Missing {missing_columns}. Extra {extra}.")

    if not strict:
        return
    issues = []
    for col in columns:
        # A supplied schema can restrict the training vocabulary, never expand it.
        categorical = (
            col in schema.scalar.categorical_values
            if schema else not pd.api.types.is_numeric_dtype(reference[col])
        )
        if col == environment:
            allowed = set(reference[col].dropna())
            if schema:
                allowed.intersection_update(schema.labels)
        elif categorical:
            allowed = set(reference[col].dropna().astype(str))
            if schema:
                allowed.intersection_update(schema.scalar.categorical_values[col])

        for source, frame in tables.items():
            values = frame[col]
            missing = values.isna()
            if not pd.api.types.is_numeric_dtype(values):
                missing |= values.astype("string").str.strip().eq("").fillna(False)
            if missing.any():
                issues.append(f"{source}[{col!r}]: missing or blank (count={missing.sum()})")
            present = values[~missing]
            if col == environment:
                invalid = ~present.isin(allowed)
                reason = "unseen environment"
            elif categorical:
                invalid = ~present.astype(str).isin(allowed)
                reason = "unseen category"
            else:
                numbers = pd.to_numeric(present, errors="coerce")
                if pd.api.types.is_complex_dtype(numbers):
                    invalid = np.ones(len(numbers), dtype=bool)
                else:
                    invalid = ~np.isfinite(numbers.to_numpy(dtype=float, na_value=np.nan))
                reason = "invalid or non-finite numeric value"
            if invalid.any():
                issues.append(f"{source}[{col!r}]: {reason} (count={invalid.sum()})")
    if issues:
        raise ValueError("Strict input validation failed. Check these cells before scoring.\n" + "\n".join(issues))


def practical_support_score(scores: Mapping, policy: MissingPolicy) -> MetricScore:
    """Apply the fallback used by the original 14-variant Table 1 report."""
    if policy not in ("preserve", "legacy_zero_fill"):
        raise ValueError(f"Unknown missing policy: {policy!r}")
    value = float(scores["bps_prac"])
    reason = str(scores["degeneracy_reason"])
    if not math.isfinite(value) and policy == "legacy_zero_fill":
        recall = float(scores["recall_prac"])
        specificity = float(scores["spec_prac"])
        denominator = recall + specificity
        fallback = 2.0 * recall * specificity / (denominator + 1e-12) if denominator > 1e-12 else 0.0
        return MetricScore(fallback, "imputed", reason)
    return _score(value, reason)


def practical_signatures(
    real: pd.DataFrame, generated: pd.DataFrame, cfg: DShiftConfig, *,
    missing_policy: MissingPolicy, reference_seed_offset: int = 10_000,
    synthetic_seed_offset: int = 20_000,
    diagnostics: dict[str, MetricScore] | None = None,
):
    columns = [column for column in real if column != "E"]
    contexts = {columns[0]: []} if len(columns) == 1 else learn_frozen_contexts(real, cfg)
    reference = shift_signature(real, contexts, cfg, seed_offset=reference_seed_offset)
    synthetic = shift_signature(generated, contexts, cfg, seed_offset=synthetic_seed_offset)
    support = signature_scores(reference, synthetic)
    if diagnostics is not None:
        reason = str(support["degeneracy_reason"])
        diagnostics["Recall"] = _score(float(support["recall_prac"]), reason)
        diagnostics["Practical Specificity"] = _score(float(support["spec_prac"]), reason)
    return {
        "P-BS": practical_support_score(support, missing_policy),
        "P-PC": _score(
            profile_corr(synthetic.z_profile, reference.z_profile, reference.slots),
            "constant_or_insufficient_profile",
        ),
    }, synthetic


def evaluate_dmf(
    reference_train: pd.DataFrame,
    synthetic: pd.DataFrame,
    *,
    reference_holdout: pd.DataFrame | None = None,
    oracle: SCMCase | None = None,
    schema: TableSchema | None = None,
    input_policy: InputPolicy = "strict",
    missing_policy: MissingPolicy = "preserve",
    seed: int = 11,
    structural_seed: int | None = None,
    alpha: float = 0.01,
    practical: DShiftConfig | None = None,
    runtime: Mapping[str, int] | None = None,
    reference_seed_offset: int = 10_000,
    synthetic_seed_offset: int = 20_000,
    diagnostics: dict[str, MetricScore] | None = None,
    signature_source: Literal["memory", "paper_csv"] = "memory",
) -> dict[str, MetricScore]:
    """Evaluate the paper's six raw DMF axes before case-wise ADTM normalization.

    The default input_policy="strict" checks the reference, synthetic and optional
    holdout tables before scoring. Missing cells, unseen categories and invalid
    numbers raise ValueError with column counts. Use "legacy" to reuse the
    original scalar-code fallbacks. Both modes require matching environments.

    Pass an empty diagnostics dictionary to collect support components separately.
    The paper_csv option reproduces the CMS Holdout signature evaluator's
    CSV readback. Structural metrics always use the original in-memory values.

    Without SCM truth only the practical axes apply. Balanced support uses the
    harmonic mean of recall and specificity. P-BS retains undefined support
    unless legacy_zero_fill is requested for Table 1. The structural seed defaults
    to seed. The practical detector uses its own configuration and signature offsets.
    """
    if missing_policy not in ("preserve", "legacy_zero_fill"):
        raise ValueError(f"Unknown missing policy: {missing_policy!r}")
    if signature_source not in ("memory", "paper_csv"):
        raise ValueError(f"Unknown signature source: {signature_source!r}")
    if input_policy not in ("strict", "legacy"):
        raise ValueError(f"Unknown input policy: {input_policy!r}")
    _validate_inputs(reference_train, synthetic, reference_holdout, schema, strict=input_policy == "strict")
    schema = schema or TableSchema.fit(reference_train)
    real = schema.encode(reference_train)
    generated = schema.encode(synthetic)
    if oracle is not None and (oracle.n_envs != len(schema.labels) or oracle.n_vars != len(schema.scalar.columns)):
        raise ValueError("SCM truth must match the encoded environment and feature counts.")
    if set(real["E"]) != set(generated["E"]):
        raise ValueError("Reference and synthetic tables must cover the same environments.")
    holdout = schema.encode(reference_holdout) if reference_holdout is not None else None
    if holdout is not None and set(holdout["E"]) != set(real["E"]):
        raise ValueError("Holdout rows must cover the same environments as training.")
    structural_seed = seed if structural_seed is None else structural_seed
    with metric_runtime(runtime):
        if len(schema.scalar.columns) < 2:
            pef = math.nan
        elif reference_holdout is None and oracle is not None:
            pef = environment_conditioned_global_utility(
                real, generated, seed=structural_seed
            )["ec_gu"]
        else:
            pef = mixed_type_utility(
                reference_train,
                synthetic,
                environment=schema.environment,
                holdout=reference_holdout,
                seed=seed,
            )
        output = {"P-EF": _score(pef, "no_valid_environment_target_scores")}
        if oracle is not None:
            within = [
                local_markov_ci_score(
                    group, oracle.adjacency, alpha=alpha, seed=structural_seed + int(env)
                )["dgc_within"]
                for env, group in generated.groupby("E", sort=True)
            ]
            output["O-EF"] = _score(float(np.mean(within)), "no_valid_environments")
            if len(schema.labels) >= 2:
                support = detect_pairwise_mechanism_shifts(
                    generated, oracle.adjacency, oracle.shift_targets_by_env, alpha=alpha, seed=structural_seed,
                )
                recall, specificity = support["pmsr"], support["pms_specificity"]
                if diagnostics is not None:
                    diagnostics["PMSR"] = _score(recall, "no_oracle_positives")
                    diagnostics["Oracle Specificity"] = _score(specificity, "no_oracle_negatives")
                output.update({
                    "O-BS": _score(2 * recall * specificity / (recall + specificity + 1e-12),
                                   "undefined_oracle_support"),
                })
        else:
            for name in ("O-EF", "O-BS", "O-PC"):
                output[name] = MetricScore(None, "not_applicable", "no_scm_truth")

    if len(schema.labels) < 2:
        if diagnostics is not None:
            for name in ("Recall", "Practical Specificity"):
                diagnostics[name] = MetricScore(None, "not_applicable", "no_environment_pairs")
            if oracle is not None:
                for name in ("PMSR", "Oracle Specificity"):
                    diagnostics[name] = MetricScore(None, "not_applicable", "no_environment_pairs")
        for name in ("P-BS", "P-PC", "O-PC") if oracle is not None else ("P-BS", "P-PC"):
            output[name] = MetricScore(None, "not_applicable", "no_environment_pairs")
        if oracle is not None:
            output["O-BS"] = MetricScore(None, "not_applicable", "no_environment_pairs")
        return output

    if signature_source == "paper_csv":
        # The archived signature job read both CSVs with pandas' default parser.
        # This also determines the reference used for the oracle profile.
        real = pd.read_csv(StringIO(real.to_csv(index=False)))
        generated = pd.read_csv(StringIO(generated.to_csv(index=False)))
    cfg = DShiftConfig(seed=seed) if practical is None else practical
    practical_scores, synthetic_signature = practical_signatures(
        real, generated, cfg, missing_policy=missing_policy, reference_seed_offset=reference_seed_offset,
        synthetic_seed_offset=synthetic_seed_offset, diagnostics=diagnostics,
    )
    output.update(practical_scores)
    if oracle is not None:
        truth = oracle_shift_profile(oracle, reference_df=real)
        output["O-PC"] = _score(
            oracle_shift_fidelity(synthetic_signature.z_profile, truth),
            "constant_or_insufficient_profile",
        )
    return output
