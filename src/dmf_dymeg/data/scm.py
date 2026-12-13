"""Synthetic nonstationary SCMs for controlled metric validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

Transform = Callable[[np.ndarray], np.ndarray]


def _identity(x: np.ndarray) -> np.ndarray:
    return x


def _sin(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _square(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.square(np.clip(x, -3.0, 3.0))


TRANSFORMS: dict[str, Transform] = {
    "identity": _identity,
    "sin": _sin,
    "tanh": _tanh,
    "square": _square,
}


@dataclass(frozen=True)
class NodeMechanism:
    parents: tuple[int, ...]
    weights: tuple[float, ...]
    transforms: tuple[str, ...]
    bias: float
    noise_scale: float
    heteroskedastic: bool = False


@dataclass(frozen=True)
class SCMCase:
    adjacency: np.ndarray
    mechanisms_by_env: tuple[tuple[NodeMechanism, ...], ...]
    shift_targets_by_env: tuple[tuple[int, ...], ...]
    graph_family: str
    mechanism_family: str
    shift_type: str
    seed: int

    @property
    def n_vars(self) -> int:
        return int(self.adjacency.shape[0])

    @property
    def n_envs(self) -> int:
        return len(self.mechanisms_by_env)

    @property
    def shift_union(self) -> set[int]:
        out: set[int] = set()
        for targets in self.shift_targets_by_env:
            out.update(targets)
        return out


def generate_dag(
    graph_family: str,
    n_vars: int,
    rng: np.random.Generator,
    avg_degree: float = 2.0,
) -> np.ndarray:
    """Generate a DAG with topological order 0..d-1.

    Adjacency convention: adjacency[parent, child] = 1.
    """
    adj = np.zeros((n_vars, n_vars), dtype=int)
    if graph_family == "er":
        p = min(0.9, avg_degree / max(1, n_vars - 1))
        for parent in range(n_vars):
            for child in range(parent + 1, n_vars):
                if rng.random() < p:
                    adj[parent, child] = 1
    elif graph_family == "scale_free":
        degrees = np.ones(n_vars, dtype=float)
        max_parents = max(1, int(round(avg_degree)))
        for child in range(1, n_vars):
            k = min(child, max_parents)
            probs = degrees[:child] / degrees[:child].sum()
            parents = rng.choice(np.arange(child), size=k, replace=False, p=probs)
            adj[parents, child] = 1
            degrees[parents] += 1
            degrees[child] += k
    elif graph_family == "motif":
        for i in range(n_vars - 1):
            adj[i, i + 1] = 1
        for i in range(0, n_vars - 2, 4):
            adj[i, i + 2] = 1
        for i in range(1, n_vars - 2, 5):
            adj[i, i + 2] = 1
    else:
        raise ValueError(f"Unknown graph_family={graph_family!r}")

    # Avoid degenerate all-root graphs in small ER draws.
    for child in range(1, n_vars):
        if adj[:, child].sum() == 0 and rng.random() < 0.5:
            parent = int(rng.integers(0, child))
            adj[parent, child] = 1
    return adj


def _make_base_mechanisms(
    adjacency: np.ndarray,
    mechanism_family: str,
    rng: np.random.Generator,
) -> tuple[NodeMechanism, ...]:
    mechanisms = []
    transform_pool = ["identity"] if mechanism_family == "linear" else [
        "identity",
        "sin",
        "tanh",
        "square",
    ]
    heteroskedastic = mechanism_family == "heteroskedastic"

    for child in range(adjacency.shape[0]):
        parents = tuple(int(i) for i in np.where(adjacency[:, child] == 1)[0])
        n_parents = len(parents)
        weights = tuple(float(rng.uniform(0.5, 1.8) * rng.choice([-1.0, 1.0])) for _ in parents)
        transforms = tuple(str(rng.choice(transform_pool)) for _ in parents)
        mechanisms.append(
            NodeMechanism(
                parents=parents,
                weights=weights,
                transforms=transforms,
                bias=float(rng.normal(0.0, 0.5)),
                noise_scale=float(rng.uniform(0.4, 1.0)),
                heteroskedastic=heteroskedastic and n_parents > 0,
            )
        )
    return tuple(mechanisms)


def _shift_mechanism(
    mechanism: NodeMechanism,
    shift_type: str,
    env_index: int,
    rng: np.random.Generator,
) -> NodeMechanism:
    weights = np.array(mechanism.weights, dtype=float)
    transforms = list(mechanism.transforms)
    bias = mechanism.bias
    noise_scale = mechanism.noise_scale

    direction = -1.0 if env_index % 2 else 1.0
    if shift_type == "coefficient":
        if len(weights):
            weights = weights * float(rng.uniform(1.4, 2.2)) * direction
        else:
            bias += direction * float(rng.uniform(0.8, 1.5))
    elif shift_type == "nonlinear":
        if transforms:
            choices = list(TRANSFORMS.keys())
            transforms = [str(rng.choice([t for t in choices if t != old])) for old in transforms]
        bias += direction * float(rng.uniform(0.3, 0.8))
    elif shift_type == "noise":
        noise_scale *= float(rng.uniform(1.8, 3.0))
    elif shift_type == "sign":
        if len(weights):
            weights = -weights
        else:
            bias = -bias + direction * 0.5
    elif shift_type == "mixed":
        return _shift_mechanism(
            mechanism,
            str(rng.choice(["coefficient", "nonlinear", "noise", "sign"])),
            env_index,
            rng,
        )
    else:
        raise ValueError(f"Unknown shift_type={shift_type!r}")

    return NodeMechanism(
        parents=mechanism.parents,
        weights=tuple(float(w) for w in weights),
        transforms=tuple(transforms),
        bias=float(bias),
        noise_scale=float(noise_scale),
        heteroskedastic=mechanism.heteroskedastic,
    )


def make_scm_case(
    *,
    graph_family: str,
    mechanism_family: str,
    n_vars: int,
    n_envs: int,
    shift_count: int,
    shift_type: str,
    seed: int,
    avg_degree: float = 2.0,
    shift_target_kind: str = "any",
) -> SCMCase:
    rng = np.random.default_rng(seed)
    adjacency = generate_dag(graph_family, n_vars, rng, avg_degree=avg_degree)
    base = _make_base_mechanisms(adjacency, mechanism_family, rng)
    no_shift = int(shift_count) <= 0 or shift_target_kind == "none"
    if no_shift:
        target_candidates = np.array([], dtype=int)
    elif shift_target_kind == "any":
        target_candidates = np.arange(n_vars)
    elif shift_target_kind == "roots":
        target_candidates = np.array([j for j in range(n_vars) if adjacency[:, j].sum() == 0], dtype=int)
    elif shift_target_kind == "non_roots":
        target_candidates = np.array([j for j in range(n_vars) if adjacency[:, j].sum() > 0], dtype=int)
    else:
        raise ValueError(f"Unknown shift_target_kind={shift_target_kind!r}")
    if len(target_candidates) == 0 and not no_shift:
        target_candidates = np.arange(n_vars)

    mechanisms_by_env = []
    shift_targets_by_env = []
    for env in range(n_envs):
        env_mechanisms = list(base)
        if env == 0 or no_shift:
            targets: list[int] = []
        else:
            count = max(1, min(len(target_candidates), int(shift_count)))
            targets = [int(v) for v in rng.choice(target_candidates, size=count, replace=False)]
            for target in targets:
                env_mechanisms[target] = _shift_mechanism(base[target], shift_type, env, rng)
        mechanisms_by_env.append(tuple(env_mechanisms))
        shift_targets_by_env.append(tuple(sorted(targets)))

    return SCMCase(
        adjacency=adjacency,
        mechanisms_by_env=tuple(mechanisms_by_env),
        shift_targets_by_env=tuple(shift_targets_by_env),
        graph_family=graph_family,
        mechanism_family=mechanism_family,
        shift_type=shift_type,
        seed=seed,
    )


def _evaluate_node(mechanism: NodeMechanism, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    signal = np.full(n, mechanism.bias, dtype=float)
    for parent, weight, transform_name in zip(mechanism.parents, mechanism.weights, mechanism.transforms, strict=True):
        signal += weight * TRANSFORMS[transform_name](x[:, parent])
    if mechanism.heteroskedastic:
        local_scale = mechanism.noise_scale * (0.6 + 0.4 * np.tanh(np.abs(signal)))
    else:
        local_scale = mechanism.noise_scale
    values = signal + rng.normal(0.0, local_scale, size=n)
    return np.clip(values, -20.0, 20.0)


def sample_from_case(
    case: SCMCase,
    *,
    samples_per_env: int,
    seed: int,
    mechanisms_by_env: tuple[tuple[NodeMechanism, ...], ...] | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    mechanisms = mechanisms_by_env or case.mechanisms_by_env
    frames = []
    columns = [f"X{i}" for i in range(case.n_vars)]
    for env, env_mechanisms in enumerate(mechanisms):
        x = np.zeros((samples_per_env, case.n_vars), dtype=float)
        for node in range(case.n_vars):
            x[:, node] = _evaluate_node(env_mechanisms[node], x, rng)
        df = pd.DataFrame(x, columns=columns)
        df["E"] = env
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def pooled_average_mechanisms(case: SCMCase) -> tuple[tuple[NodeMechanism, ...], ...]:
    pooled = []
    for node in range(case.n_vars):
        mechanisms = [env_mechs[node] for env_mechs in case.mechanisms_by_env]
        weights = np.array([m.weights for m in mechanisms], dtype=float)
        pooled.append(
            NodeMechanism(
                parents=mechanisms[0].parents,
                weights=tuple(float(w) for w in weights.mean(axis=0)) if weights.size else tuple(),
                transforms=mechanisms[0].transforms,
                bias=float(np.mean([m.bias for m in mechanisms])),
                noise_scale=float(np.mean([m.noise_scale for m in mechanisms])),
                heteroskedastic=mechanisms[0].heteroskedastic,
            )
        )
    return tuple(tuple(pooled) for _ in range(case.n_envs))


def dense_shift_mechanisms(case: SCMCase, seed: int) -> tuple[tuple[NodeMechanism, ...], ...]:
    rng = np.random.default_rng(seed)
    shift_union = case.shift_union
    mechanisms_by_env = []
    for env, mechanisms in enumerate(case.mechanisms_by_env):
        env_mechanisms = list(mechanisms)
        if env > 0:
            invariant = [j for j in range(case.n_vars) if j not in shift_union]
            n_corrupt = max(1, len(invariant) // 2) if invariant else 0
            corrupt_nodes = rng.choice(invariant, size=n_corrupt, replace=False) if n_corrupt else []
            for node in corrupt_nodes:
                env_mechanisms[int(node)] = _shift_mechanism(env_mechanisms[int(node)], "mixed", env, rng)
        mechanisms_by_env.append(tuple(env_mechanisms))
    return tuple(mechanisms_by_env)


def wrong_parent_case(case: SCMCase, seed: int) -> SCMCase:
    rng = np.random.default_rng(seed)
    wrong_adj = np.zeros_like(case.adjacency)
    for child in range(1, case.n_vars):
        true_parent_count = int(case.adjacency[:, child].sum())
        count = max(1 if true_parent_count else 0, true_parent_count)
        candidates = np.arange(child)
        if count:
            parents = rng.choice(candidates, size=min(count, len(candidates)), replace=False)
            wrong_adj[parents, child] = 1
    base = _make_base_mechanisms(wrong_adj, case.mechanism_family, rng)
    mechanisms_by_env = []
    for env, targets in enumerate(case.shift_targets_by_env):
        env_mechanisms = list(base)
        for target in targets:
            env_mechanisms[target] = _shift_mechanism(base[target], case.shift_type, env, rng)
        mechanisms_by_env.append(tuple(env_mechanisms))
    return SCMCase(
        adjacency=wrong_adj,
        mechanisms_by_env=tuple(mechanisms_by_env),
        shift_targets_by_env=case.shift_targets_by_env,
        graph_family=f"{case.graph_family}_wrong_parent",
        mechanism_family=case.mechanism_family,
        shift_type=case.shift_type,
        seed=seed,
    )


def marginal_matching(reference: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out_frames = []
    feature_cols = [c for c in reference.columns if c != "E"]
    for env, env_df in reference.groupby("E", sort=True):
        data = {}
        for col in feature_cols:
            values = env_df[col].to_numpy()
            data[col] = rng.choice(values, size=len(values), replace=True)
        frame = pd.DataFrame(data)
        frame["E"] = env
        out_frames.append(frame)
    return pd.concat(out_frames, ignore_index=True)


def local_only_preserving(reference: pd.DataFrame, adjacency: np.ndarray, target: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out_frames = []
    feature_cols = [c for c in reference.columns if c != "E"]
    target_col = f"X{target}"
    parent_cols = {f"X{i}" for i in np.where(adjacency[:, target] == 1)[0]}
    preserve = parent_cols | {target_col}
    for _, env_df in reference.groupby("E", sort=True):
        frame = env_df.copy(deep=True).reset_index(drop=True)
        for col in feature_cols:
            if col not in preserve:
                frame[col] = rng.permutation(frame[col].to_numpy())
        out_frames.append(frame)
    return pd.concat(out_frames, ignore_index=True)


def environment_label_rotation(
    reference: pd.DataFrame,
    *,
    rotation_rate: float = 1.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Keep features fixed while rotating a controlled fraction of environment labels."""
    out = reference.copy(deep=True)
    envs = sorted(out["E"].unique())
    if len(envs) <= 1:
        return out
    rotation_rate = float(np.clip(rotation_rate, 0.0, 1.0))
    rotated = {env: envs[(idx + 1) % len(envs)] for idx, env in enumerate(envs)}
    original_env = out["E"].to_numpy(copy=True)
    new_env = original_env.copy()
    rng = np.random.default_rng(seed)
    for env in envs:
        env_idx = np.where(original_env == env)[0]
        n_rotate = int(round(rotation_rate * len(env_idx)))
        if n_rotate <= 0:
            continue
        selected = env_idx if n_rotate >= len(env_idx) else rng.choice(env_idx, size=n_rotate, replace=False)
        new_env[selected] = rotated[env]
    out["E"] = new_env
    return out


def pooled_row_mixing(reference: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Sample every environment from the pooled distribution while preserving E labels."""
    rng = np.random.default_rng(seed)
    out_frames = []
    feature_cols = [c for c in reference.columns if c != "E"]
    pooled = reference[feature_cols].reset_index(drop=True)
    for env, env_df in reference.groupby("E", sort=True):
        idx = rng.choice(np.arange(len(pooled)), size=len(env_df), replace=True)
        frame = pooled.iloc[idx].reset_index(drop=True).copy(deep=True)
        frame["E"] = env
        out_frames.append(frame)
    return pd.concat(out_frames, ignore_index=True)


def make_regime_datasets(
    case: SCMCase,
    *,
    samples_per_env: int,
    seed: int,
    target: int | None = None,
    regimes: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    reference = sample_from_case(case, samples_per_env=samples_per_env, seed=seed + 101)
    oracle = sample_from_case(case, samples_per_env=samples_per_env, seed=seed + 202)
    default_regimes = [
        "oracle",
        "pooled_average",
        "dense_shift_corruption",
        "wrong_parent_conditional",
        "marginal_matching",
        "local_only_preserving",
    ]
    selected = regimes or default_regimes
    datasets: dict[str, pd.DataFrame] = {}
    builders = {
        "oracle": lambda: oracle,
        "env_label_rotation": lambda: environment_label_rotation(oracle),
        "pooled_row_mixing": lambda: pooled_row_mixing(reference, seed + 808),
        "pooled_average": lambda: sample_from_case(
            case,
            samples_per_env=samples_per_env,
            seed=seed + 303,
            mechanisms_by_env=pooled_average_mechanisms(case),
        ),
        "dense_shift_corruption": lambda: sample_from_case(
            case,
            samples_per_env=samples_per_env,
            seed=seed + 404,
            mechanisms_by_env=dense_shift_mechanisms(case, seed + 405),
        ),
        "wrong_parent_conditional": lambda: sample_from_case(
            wrong_parent_case(case, seed + 505),
            samples_per_env=samples_per_env,
            seed=seed + 506,
        ),
        "marginal_matching": lambda: marginal_matching(reference, seed + 606),
        "local_only_preserving": lambda: local_only_preserving(
            reference,
            case.adjacency,
            target if target is not None else case.n_vars - 1,
            seed + 707,
        ),
    }
    for regime in selected:
        if regime not in builders:
            raise ValueError(f"Unknown regime={regime!r}")
        datasets[regime] = builders[regime]()
    return datasets
