"""DyMeG variant configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DyMeGVariant:
    name: str
    interface: str
    conditioning: str
    gate_prior_kind: str
    llm_overrides: dict[str, Any] = field(default_factory=dict)
    adapter_route_overrides: dict[str, Any] = field(default_factory=dict)
    generation_overrides: dict[str, Any] = field(default_factory=dict)
