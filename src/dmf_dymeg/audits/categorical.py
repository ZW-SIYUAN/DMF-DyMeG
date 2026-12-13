"""Appendix categorical residual controls at fixed order and fixed MMD draws."""

import hashlib
import itertools
import math
from dataclasses import asdict
from io import StringIO

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from dmf_dymeg.data.table import TableSchema
from dmf_dymeg.dymeg.context import prepare_contexts
from dmf_dymeg.dymeg.gates import estimate_mmd_residual_gates
from dmf_dymeg.dymeg.plan import DyMeGConfig

TARGET = "target_code_permutation"
SCHEMA = "all_code_permutation"
SCALAR = "canonical_scalar_code"
PROBABILITY = "probability_vector_canonical_predictors"
NOMINAL = "nominal_safe_probability_vector"


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "big")


def permutations(sizes, requested: int, seed: int) -> list:
    """Sample distinct bijections, excluding the joint identity, in frozen order."""
    identity = tuple(tuple(range(n)) for n in sizes)
    total = math.prod(math.factorial(n) for n in sizes)
    count = min(requested, total - 1)
    rng = np.random.default_rng(seed)
    if total <= 10_000:
        # Lexicographic product begins with the identity.
        choices = list(itertools.product(*(itertools.permutations(p) for p in identity)))[1:]
        return [choices[i] for i in sorted(rng.choice(len(choices), count, replace=False))]
    seen = set()
    while len(seen) < count:
        candidate = tuple(tuple(rng.permutation(n)) for n in sizes)
        if candidate != identity:
            seen.add(candidate)
    return sorted(seen)


def _sampling(environments, n_vars, seed, gate):
    """Draw gamma, reference nulls, reference sample and other environments once per target."""
    rng = np.random.default_rng(seed + 61_003)
    groups = [np.flatnonzero(environments == e) for e in np.unique(environments)]
    base = groups[0]
    cap = gate.max_samples

    def sample(rows):
        return rng.choice(rows, cap, replace=False) if len(rows) > cap else rows

    plans = []
    for _ in range(n_vars):
        gamma_rows = sample(base)
        splits = []
        if len(base) >= 8:
            half = max(4, min(cap, len(base)) // 2)
            for _ in range(gate.null_splits):
                indices = rng.choice(base, size=2 * half, replace=False)
                splits.append((indices[:half], indices[half:]))
        plans.append((gamma_rows, splits, [sample(group) for group in groups]))
    return plans


def _calls(residual, plan, gate):
    """Compare scalar or vector residuals with the same biased RBF MMD squared statistic."""
    gamma_rows, splits, groups = plan
    if not splits:
        return np.zeros(len(groups) - 1, dtype=int)
    values = residual[gamma_rows]
    pairs = cdist(values, values, "sqeuclidean")[np.triu_indices(len(values), k=1)]
    valid = pairs[np.isfinite(pairs) & (pairs > 0)]
    gamma = 1 / max(2 * np.median(valid), 1e-12) if len(valid) else 1.

    def kernel(i, j):
        return np.exp(-gamma * cdist(residual[i], residual[j], "sqeuclidean")).mean()

    def mmd(i, j):
        return kernel(i, i) + kernel(j, j) - 2 * kernel(i, j)

    null = [mmd(i, j) for i, j in splits]
    threshold = max(np.quantile(null, gate.threshold_quantile) * gate.threshold_multiplier, 1e-12)
    return np.array([int(mmd(groups[0], other) / threshold > 1) for other in groups[1:]])


def _residual(x, y, prefix, cardinality, seed, forest, *, probability=False, nominal=False):
    design = [
        np.eye(cardinality[node])[x[:, node].astype(int)]
        if nominal and node in cardinality else x[:, node, None] for node in prefix
    ]
    parameters = {**asdict(forest), "random_state": seed, "max_features": 1.0}
    if probability:
        codes = y.astype(int)
        observed = np.eye(len(np.unique(codes)))[codes]
        if not design:
            return observed - observed.mean(axis=0)
        features = np.column_stack(design)
        model = RandomForestClassifier(**parameters).fit(features, codes)
        predicted = model.predict_proba(features)
        if not np.allclose(predicted.sum(axis=1), 1, atol=1e-10, rtol=0):
            raise ValueError("Class probability rows must sum to one.")
        return observed - predicted
    if not design:
        return (y - y.mean())[:, None]
    features = np.column_stack(design)
    model = RandomForestRegressor(**parameters).fit(features, y)
    return (y - model.predict(features))[:, None]


def _variants(x, names, cardinality, key, audit):
    """Yield predictor and target arrays separately so a target-only edit cannot leak."""
    yield SCALAR, 0, x, x, range(len(names))
    for node, size in cardinality.items():
        seed = _seed(audit["seed"], key, "target", names[node])
        for i, (mapping,) in enumerate(permutations([size], audit["permutations"], seed)):
            targets = x.copy()
            targets[:, node] = np.asarray(mapping)[x[:, node].astype(int)]
            yield TARGET, i, x, targets, [node]
    seed = _seed(audit["seed"], key, "all_code")
    for i, mappings in enumerate(permutations(list(cardinality.values()), audit["permutations"], seed)):
        recoded = x.copy()
        for node, mapping in zip(cardinality, mappings, strict=True):
            recoded[:, node] = np.asarray(mapping)[x[:, node].astype(int)]
        yield SCHEMA, i, recoded, recoded, range(len(names))
    for arm in (PROBABILITY, NOMINAL):
        yield arm, 0, x, x, range(len(names))


def run_case(train, case, config: DyMeGConfig, seed: int, audit):
    """Reuse the fitted prefix order. Match the historical CSV-inferred residual schema."""
    ordered = TableSchema.fit(train, reference_environment=0).encode(train)
    graph, _, order = prepare_contexts(ordered, config.context, seed=seed)
    raw = pd.read_csv(StringIO(train.to_csv(index=False)))
    schema = TableSchema.fit(raw, reference_environment=0)
    encoded = schema.encode(raw)
    names = schema.scalar.columns
    levels = schema.scalar.categorical_values
    cardinality = {i: len(levels[c]) for i, c in enumerate(names) if c in levels}
    if not any(n > 1 for n in cardinality.values()):
        raise ValueError("The residual audit needs at least one nonconstant categorical target.")
    x = encoded.drop(columns="E").to_numpy(dtype=float)
    gseed = seed + 23
    plans = _sampling(encoded.E.to_numpy(), len(names), gseed, config.gate)
    canonical = estimate_mmd_residual_gates(
        encoded, order=order, adjacency=graph, predictor_mode="prefix", seed=gseed,
        config=config.forest, **asdict(config.gate),
    ).gates[1:].astype(int)
    split_seed = case.get("execution_seed", case.get("seed", 11))
    dataset = case["dataset_name"]
    # Preserve the seed key used for the categorical residual audit.
    key = f"trackC_{dataset}_seed{split_seed}"
    rows = []
    for arm, index, predictors, targets, nodes in _variants(x, names, cardinality, key, audit):
        for node in nodes:
            position = order.index(node)
            residual = _residual(
                predictors, targets[:, node], order[:position], cardinality,
                gseed + 997 * (position + 1), config.forest,
                probability=arm in (PROBABILITY, NOMINAL) and node in cardinality, nominal=arm == NOMINAL,
            )
            calls = _calls(residual, plans[node], config.gate)
            if arm == SCALAR and not np.array_equal(calls, canonical[:, node]):
                raise ValueError(f"Scalar reconstruction failed for target {names[node]}.")
            for env, value in enumerate(calls, start=1):
                rows.append({
                    "case_id": case["case_id"], "dataset": dataset, "seed": split_seed, "arm": arm,
                    "permutation": index, "target": names[node], "environment": env,
                    "baseline": canonical[env - 1, node], "prediction": value,
                })
    return {"case_id": case["case_id"], "order": " ".join(map(str, order)),
            "gate_density": canonical.mean(), "categorical_targets": len(cardinality)}, pd.DataFrame(rows)


def reports(slots, audit):
    """Average per-target agreement across permutations, then equally across targets and seeds."""
    frame = slots[slots.arm != SCALAR].copy()
    ref, cur = frame.baseline.astype(bool), frame.prediction.astype(bool)
    keys = ["arm", "case_id", "dataset", "seed"]
    cells = frame.assign(intersection=ref & cur, union=ref | cur, flip_rate=ref != cur)
    cells = cells.groupby([*keys, "permutation", "target"]).agg(
        shared=("intersection", "sum"), either=("union", "sum"), flip_rate=("flip_rate", "mean"),
        canonical_density=("baseline", "mean"), alternative_density=("prediction", "mean"),
    ).reset_index()
    cells["jaccard"] = (cells.shared / cells.either).fillna(1.)
    fields = ["flip_rate", "jaccard", "canonical_density", "alternative_density"]
    target = cells[cells.arm == TARGET].groupby([*keys, "target"])[fields].mean().reset_index()
    others = cells[cells.arm != TARGET].groupby([*keys, "permutation"])[fields].mean().reset_index()
    cases = pd.concat([target, others]).groupby(keys)[fields].mean().reset_index()
    datasets = cases.groupby(["arm", "dataset"])[fields].mean().reset_index()
    macro = datasets.groupby("arm")[fields].mean().reset_index().assign(dataset="DATASET_MACRO")
    return {"gate-slots.csv": slots, "case-stability.csv": cases,
            "dataset-summary.csv": pd.concat([datasets, macro], ignore_index=True)}
