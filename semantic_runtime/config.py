# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "semantic_runtime_config.json"

# ----
# Config central del runtime.
# Permite tocar pesos y umbrales
# sin reescribir el código.
# ----
@dataclass
class RuntimeConfig:
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "RuntimeConfig":
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        if p.exists():
            return cls(json.loads(p.read_text(encoding="utf-8")))
        return cls({})

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.raw.get(section, {}).get(key, default)

    def section(self, section: str) -> Dict[str, Any]:
        return dict(self.raw.get(section, {}))

    @property
    def weights(self) -> Dict[str, float]:
        return {k: float(v) for k, v in self.raw.get("weights", {}).items()}
