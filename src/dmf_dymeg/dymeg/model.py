"""Train, sample and restore the paper's two-adapter generator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from dmf_dymeg.data.table import TableSchema

from .adapters import train_adapter_routed_lm
from .config import DyMeGVariant
from .decoding import ReferencePools, batched_generate_numbers
from .language_model import set_seed
from .plan import (
    GPT2_MEDIUM,
    GPT2_MEDIUM_REVISION,
    DyMeGConfig,
    GenerationPlan,
    prepare_plan,
)
from .prompts import adapter_route_texts
from .sampling import sample_mechanism_local_table

_VARIANT = DyMeGVariant(
    name="dymeg",
    interface="adapter_routed",
    conditioning="mechanism_gate",
    gate_prior_kind="mmd",
)


@dataclass(frozen=True)
class GenerationResult:
    """A generated table and run statistics such as parse failures and route counts."""

    table: pd.DataFrame
    stats: dict[str, Any]


@dataclass
class _Fitted:
    schema: TableSchema
    plan: GenerationPlan
    pools: ReferencePools
    model: Any
    tokenizer: Any
    device: Any


class DyMeG:
    """Fit projected predictive contexts, prefix MMD gates and two LoRA adapters."""

    def __init__(self, config: DyMeGConfig | None = None, *, offline: bool = False):
        self.config = config or DyMeGConfig()
        self.offline = offline
        self._fitted: _Fitted | None = None
        self.training_stats: dict[str, Any] = {}

    def _language_settings(self) -> dict:
        settings = {
            "model_name": GPT2_MEDIUM,
            "use_cuda": True,
            "precision": "bf16",
            "gradient_checkpointing": True,
            "max_length": 180,
            "batch_size": 2,
            "gradient_accumulation_steps": 2,
            **self.config.llm,
        }
        if settings["model_name"] in {"gpt2-medium", GPT2_MEDIUM}:
            settings["model_name"] = GPT2_MEDIUM
            settings.setdefault("revision", GPT2_MEDIUM_REVISION)
        settings["local_files_only"] = self.offline
        return settings

    def fit(
        self,
        train: pd.DataFrame,
        *,
        schema: TableSchema | None = None,
        seed: int = 11,
        synchronize=None,
    ) -> DyMeG:
        """Fit train-only contexts and routed LoRA adapters with the supplied method seed.

        The appendix generation recipe uses this seed for context learning and seed + 23
        for residual gates. The paper runner passes the protocol seed explicitly.
        """
        schema = schema or TableSchema.fit(train)
        reference = schema.encode(train)
        setup_start = perf_counter()
        plan = prepare_plan(reference, self.config, seed=seed)
        pools = ReferencePools.fit(reference, mode=self.config.generation.get("fallback_mode", "pooled"))
        shared, shifted = adapter_route_texts(
            reference,
            adjacency=plan.adjacency,
            gates=plan.gates,
            precision=self.config.float_precision,
        )
        setup_sec = perf_counter() - setup_start
        if synchronize is not None:
            synchronize()
        fit_start = perf_counter()
        model, tokenizer, device, stats = train_adapter_routed_lm(
            shared, shifted, self._language_settings(), self.config.adapter_route, seed=seed
        )
        if synchronize is not None:
            synchronize()
        self._fitted = _Fitted(schema, plan, pools, model, tokenizer, device)
        self.training_stats = {
            **stats, **plan.routing_stats(), "learned_gate_density": plan.learned_gate_density,
            "route_policy": self.config.route_policy, "setup_sec": setup_sec,
            "fit_sec": perf_counter() - fit_start,
        }
        return self

    @property
    def plan(self) -> GenerationPlan:
        """Inspect the fitted projection, effective generation order and binary gates."""
        return self._require_fitted().plan

    def _require_fitted(self) -> _Fitted:
        if self._fitted is None:
            raise RuntimeError("Fit or load DyMeG before sampling or saving.")
        return self._fitted

    def sample_encoded(
        self, *, rows_per_env: int, seed: int = 11, restart_rng: bool = True,
        generation: dict | None = None, batch_observer=None,
    ) -> GenerationResult:
        """Sample equal quotas. Paper runners can continue the post-training LM RNG."""
        if rows_per_env < 1:
            raise ValueError("rows_per_env must be positive.")
        fitted = self._require_fitted()
        if restart_rng:
            set_seed(seed)
        encoded, stats = sample_mechanism_local_table(
            fitted.model,
            fitted.tokenizer,
            fitted.device,
            fitted.pools,
            adjacency=fitted.plan.adjacency,
            variant=_VARIANT,
            order=fitted.plan.order,
            gates=fitted.plan.gates,
            rows_per_env=rows_per_env,
            seed=seed,
            generation_config={**self.config.generation, **(generation or {})},
            precision=self.config.float_precision,
            generate_numbers=partial(batched_generate_numbers, batch_observer=batch_observer),
        )
        return GenerationResult(encoded, stats)

    def decode(self, encoded: pd.DataFrame) -> pd.DataFrame:
        """Restore training column names, category levels and environment labels."""
        return self._require_fitted().schema.decode(encoded)

    def sample(self, *, rows_per_env: int, seed: int = 11, restart_rng: bool = True) -> GenerationResult:
        """Draw equal environment quotas. Restart language-model sampling by default."""
        result = self.sample_encoded(rows_per_env=rows_per_env, seed=seed, restart_rng=restart_rng)
        return GenerationResult(self.decode(result.table), result.stats)

    def warmup(self, *, seed: int) -> None:
        """Run a short seeded decode before the paired runtime measurements in RQ8."""
        fitted = self._require_fitted()
        set_seed(seed)
        fitted.model.set_adapter("shared")
        fitted.model.eval()
        batched_generate_numbers(
            fitted.model, fitted.tokenizer, fitted.device, ["E is 0, X0 is"] * 2,
            {**self.config.generation, "batch_size": 2, "max_new_tokens": 1},
        )

    def trainable_parameters(self) -> dict[str, int]:
        """Return parameter counts by name, including both LoRA routes."""
        return {
            name: int(param.numel()) for name, param in self._require_fitted().model.named_parameters()
            if param.requires_grad or ".lora_" in name
        }

    def save(self, directory: str | Path) -> None:
        """Save the model locally. Numeric fallback pools contain training values."""
        fitted = self._require_fitted()
        destination = Path(directory)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".dymeg-", dir=destination.parent) as temporary:
            stage = Path(temporary) / "checkpoint"
            stage.mkdir()
            fitted.model.save_pretrained(
                stage / "adapters", selected_adapters=["shared", "shifted"], safe_serialization=True
            )
            fitted.tokenizer.save_pretrained(stage / "tokenizer")
            metadata = {
                "format": "dymeg-1",
                "config": asdict(self.config),
                "language": self._language_settings(),
                "schema": fitted.schema.to_dict(),
                "adjacency": fitted.plan.adjacency.tolist(),
                "projection_order": fitted.plan.projection_order,
                "order": fitted.plan.order,
                "gates": fitted.plan.gates.tolist(),
                "learned_gate_density": fitted.plan.learned_gate_density,
                "pools": asdict(fitted.pools),
            }
            (stage / "state.json").write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
            stage.rename(destination)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        offline: bool = False,
        device: str | None = None,
    ) -> DyMeG:
        """Restore adapters and sampling state using the recorded base revision."""
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(directory)
        metadata = json.loads((path / "state.json").read_text(encoding="utf-8"))
        if metadata["format"] != "dymeg-1":
            raise ValueError("Unsupported DyMeG checkpoint format.")
        language = metadata["language"]
        kwargs = {"local_files_only": offline}
        if language.get("revision") is not None:
            kwargs["revision"] = language["revision"]
        base = AutoModelForCausalLM.from_pretrained(language["model_name"], **kwargs)
        tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
        base.config.pad_token_id = tokenizer.pad_token_id
        base.config.use_cache = True
        model = PeftModel.from_pretrained(base, str(path / "adapters" / "shared"), adapter_name="shared")
        model.load_adapter(str(path / "adapters" / "shifted"), adapter_name="shifted")
        resolved_device = torch.device(
            device or ("cuda" if torch.cuda.is_available() and language["use_cuda"] else "cpu")
        )
        model.to(resolved_device)
        restored = cls(DyMeGConfig.from_dict(metadata["config"]), offline=offline)
        plan = GenerationPlan(
            np.asarray(metadata["adjacency"], dtype=int),
            metadata["projection_order"],
            metadata["order"],
            np.asarray(metadata["gates"], dtype=float),
            metadata.get("learned_gate_density"),
        )
        restored._fitted = _Fitted(
            TableSchema.from_dict(metadata["schema"]),
            plan,
            ReferencePools(**metadata["pools"]),
            model,
            tokenizer,
            resolved_device,
        )
        return restored
