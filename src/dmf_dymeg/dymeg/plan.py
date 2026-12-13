"""Compose the executed context projection and residual-MMD policy."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .context import ContextLearnerConfig, prepare_contexts
from .gates import ForestSamplerConfig, estimate_mmd_residual_gates

GPT2_MEDIUM = "openai-community/gpt2-medium"
GPT2_MEDIUM_REVISION = "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"


@dataclass(frozen=True)
class MMDConfig:
    max_samples: int = 80
    null_splits: int = 20
    threshold_quantile: float = 0.95
    threshold_multiplier: float = 1.25


@dataclass(frozen=True)
class GenerationPlan:
    """The projected prompt graph, both orders and per-environment route decisions."""

    adjacency: np.ndarray
    projection_order: list[int]
    order: list[int]
    gates: np.ndarray
    learned_gate_density: float | None = None

    def route_digest(self) -> str:
        """Fingerprint the effective order and gate locations without saving training data."""
        payload = self.gates.astype("<f8", copy=False).tobytes() + np.asarray(self.order, dtype="<i8").tobytes()
        return hashlib.sha256(payload).hexdigest()

    def routing_stats(self) -> dict[str, float]:
        """Return non-reference gate density and all-environment route fractions."""
        open_gates = self.gates >= 0.5
        shifted = float(open_gates.mean())
        return {
            "gate_density": float(open_gates[1:].mean() if len(open_gates) > 1 else shifted),
            "route_shifted_fraction": shifted,
            "route_shared_fraction": 1.0 - shifted,
        }


@dataclass(frozen=True)
class DyMeGConfig:
    """Training, routing and decoding options. Pass the run seed to fit separately."""

    context: ContextLearnerConfig = field(
        default_factory=lambda: ContextLearnerConfig(n_estimators=80, n_jobs=1)
    )
    forest: ForestSamplerConfig = field(
        default_factory=lambda: ForestSamplerConfig(n_estimators=100, n_jobs=1)
    )
    gate: MMDConfig = field(default_factory=MMDConfig)
    llm: dict = field(default_factory=dict)
    adapter_route: dict = field(
        default_factory=lambda: {"shared_max_steps": 18, "shifted_max_steps": 18}
    )
    generation: dict = field(
        default_factory=lambda: {
            "batch_size": 64,
            "max_prompt_length": 180,
            "max_new_tokens": 8,
            "temperature": 0.85,
            "top_p": 0.95,
            "fallback_mode": "pooled",
        }
    )
    float_precision: int = 4
    use_contexts: bool = True
    route_policy: str = "mmd"
    include_reference_env: bool = False
    context_scope: str = "local"

    @classmethod
    def paper(cls, regime: str, *, dataset: str | None = None) -> DyMeGConfig:
        """Return the main CMS, RME or SRT model recipe, including dataset overrides.

        The three model profiles are checked against the expanded protocols in CI.
        No checkout, training data or network access is needed by an installed wheel.
        """
        if regime not in {"cms", "rme", "srt"}:
            raise ValueError("Expected cms, rme or srt.")
        if dataset is not None:
            from dmf_dymeg.data.real import RME, SRT

            names = {"cms": set(), "rme": set(RME), "srt": set(SRT)}
            if dataset not in names[regime]:
                raise ValueError(f"Unknown {regime} dataset {dataset!r}.")
        llm = {
            "model_name": GPT2_MEDIUM, "revision": GPT2_MEDIUM_REVISION,
            "use_cuda": True, "precision": "bf16", "gradient_checkpointing": True,
            "max_length": 180, "batch_size": 2, "gradient_accumulation_steps": 2,
            "epochs": 1, "max_steps": 30, "lr": 0.0002, "weight_decay": 0.01, "clip_grad_norm": 1.0,
            "peft": {
                "method": "lora", "r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                "target_modules": ["c_attn", "c_proj", "c_fc"], "bias": "none",
            },
        }
        generation = cls().generation
        if regime == "rme":
            llm.update(batch_size=1, gradient_accumulation_steps=4, max_length=160)
            generation.update(batch_size=16, max_prompt_length=150)
            if dataset == "SpeedDating-waveblock":
                llm.update(max_length=144)
                generation.update(batch_size=8, max_prompt_length=128, max_new_tokens=6)
            elif dataset == "Covertype-wilderness":
                generation.update(batch_size=12, max_prompt_length=140)
        return cls(llm=llm, generation=generation)

    @classmethod
    def from_dict(cls, mapping: dict) -> DyMeGConfig:
        """Parse nested protocol settings into typed context, forest and MMD options."""
        settings = dict(mapping)
        constructors = {
            "context": ContextLearnerConfig,
            "forest": ForestSamplerConfig,
            "gate": MMDConfig,
        }
        for name, constructor in constructors.items():
            if name in settings:
                settings[name] = constructor(**settings[name])
        return cls(**settings)


def prepare_plan(reference: pd.DataFrame, config: DyMeGConfig, *, seed: int) -> GenerationPlan:
    """Implement the appendix context projection and residual gate construction.

    Recompute order after projection. Prefix predictors use seed + 23. Open the
    shifted route when residual MMD squared exceeds the scaled reference quantile.
    """
    adjacency, projection_order, order = prepare_contexts(
        reference, config.context, seed=seed, use_contexts=config.use_contexts
    )
    gate = config.gate
    gates = estimate_mmd_residual_gates(
        reference,
        order=order,
        adjacency=adjacency,
        predictor_mode="prefix",
        seed=seed + 23,
        config=config.forest,
        max_samples=gate.max_samples,
        null_splits=gate.null_splits,
        threshold_quantile=gate.threshold_quantile,
        threshold_multiplier=gate.threshold_multiplier,
    ).gates
    population = gates if config.include_reference_env or len(gates) == 1 else gates[1:]
    density = float((population >= 0.5).mean())
    if config.route_policy != "mmd":
        gates = apply_route_policy(
            gates, config.route_policy, seed=seed, include_reference_env=config.include_reference_env
        )
    if config.context_scope == "full_prefix":
        adjacency = np.zeros_like(adjacency)
        for position, node in enumerate(order):
            adjacency[order[:position], node] = 1
    elif config.context_scope != "local":
        raise ValueError(f"Unknown context scope {config.context_scope!r}.")
    return GenerationPlan(adjacency, projection_order, order, gates, density)


def apply_route_policy(
    gates: np.ndarray, policy: str, *, seed: int, include_reference_env: bool = False,
) -> np.ndarray:
    if policy == "mmd":
        return gates.copy()
    routed = np.zeros_like(gates)
    target = slice(None) if include_reference_env else slice(1, None)
    if policy == "all_shifted":
        routed[target] = 1
    elif policy == "random_density_matched":
        if routed[target].size:
            density = float((gates[target] >= 0.5).mean())
            rng = np.random.default_rng(seed + 77_177)
            routed[target] = rng.random(routed[target].shape) < density
    elif policy != "all_shared":
        raise ValueError(f"Unknown route policy {policy!r}.")
    return routed
