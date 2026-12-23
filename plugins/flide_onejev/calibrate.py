"""Calibration: temperatures per (primitive, option count)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Calibration:
    """Temperature table. Keys are "kind" or "kind:K". Missing keys fall back to the primitive-level
    temperature, then to 1.0."""

    temperatures: dict[str, float] = field(default_factory=dict)
    source: str = "none"

    def temperature(self, kind: str, k: int) -> float:
        return self.temperatures.get(f"{kind}:{k}", self.temperatures.get(kind, 1.0))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        data = json.loads(Path(path).read_text())
        return cls(temperatures={k: float(v) for k, v in data.get("temperatures", {}).items()}, source=str(path))

# SPDX-License-Identifier: Apache-2.0
