# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .normalizer import norm_text

SIN_TIPO_VALUES = {"", "sin tipo", "[sin tipo]", "none", "nan", "null"}


def is_sin_tipo(tipo: Any) -> bool:
    return norm_text(tipo) in SIN_TIPO_VALUES


def _split_label_pair(label: Any) -> Tuple[str, str]:
    raw = str(label or "").strip()
    if not raw:
        return "", ""
    # El catálogo usa "Categoría / Subcategoría". Partimos sólo en el primer separador.
    for sep in [" / ", "/"]:
        if sep in raw:
            cat, sub = raw.split(sep, 1)
            return cat.strip(), sub.strip()
    return "", raw


# ----
# Resolver directo por Tipo.
# Cuando una etiqueta operativa es inequívoca
# corta el pipeline y evita ruido.
# ----
@dataclass
class TipoDirectResolver:
    """Resolución directa desde reglas directas por Tipo.

    Regla de negocio V4.1:
    - Si Tipo no es [Sin Tipo] y existe en reglas directas por Tipo, devuelve categoría + subcategoría.
    - El pipeline debe hacer short-circuit y no consultar modelos/JSONs.
    """

    rules: Dict[str, Tuple[str, str]]

    @classmethod
    def from_csv(cls, path: str | Path | None) -> "TipoDirectResolver":
        if not path or not Path(path).exists():
            return cls({})
        df = pd.read_csv(path, dtype=str, encoding_errors="ignore")
        cols = {norm_text(c): c for c in df.columns}

        # Formatos soportados:
        # 1) reglas directas por Tipo actual: "Posibilidad de Etiquetas por Tipo" + "Etiqueta / No Determinante"
        # 2) formato normalizado viejo: tipo/categoria/subcategoria
        tipo_col = (
            cols.get("posibilidad de etiquetas por tipo")
            or cols.get("tipo")
            or cols.get("tipo normalizado")
            or cols.get("tipo_norm")
        )
        label_col = cols.get("etiqueta no determinante") or cols.get("etiqueta") or cols.get("label")
        cat_col = cols.get("categoria") or cols.get("categoria final") or cols.get("categoria_final")
        sub_col = cols.get("subcategoria") or cols.get("subcategoria final") or cols.get("subcategoria_final")

        rules: Dict[str, Tuple[str, str]] = {}
        prefix_candidates: Dict[str, set[Tuple[str, str]]] = {}

        if not tipo_col:
            return cls({})

        for _, r in df.iterrows():
            raw_tipo = str(r.get(tipo_col, "") or "").strip()
            key = norm_text(raw_tipo)
            if not key or key in SIN_TIPO_VALUES:
                continue

            if cat_col:
                cat = str(r.get(cat_col, "") or "").strip()
                sub = str(r.get(sub_col, "") or "").strip() if sub_col else ""
            else:
                cat, sub = _split_label_pair(r.get(label_col, "") if label_col else "")

            if not cat or not sub:
                continue

            # Regla exacta: el Tipo real suele venir completo: "Rodados -> Consulta...".
            rules[key] = (cat, sub)

            # Regla por prefijo sólo si es inequívoca en todo reglas directas por Tipo.
            # Ej: si algún día Tipo viene como "Rodados" y sólo tuviera una salida.
            if "->" in raw_tipo:
                prefix = norm_text(raw_tipo.split("->", 1)[0])
                if prefix and prefix not in SIN_TIPO_VALUES:
                    prefix_candidates.setdefault(prefix, set()).add((cat, sub))

        for prefix, pairs in prefix_candidates.items():
            if len(pairs) == 1 and prefix not in rules:
                rules[prefix] = next(iter(pairs))

        return cls(rules)

    def resolve(self, tipo: Any) -> Optional[Tuple[str, str, str]]:
        key = norm_text(tipo)
        if not key or key in SIN_TIPO_VALUES:
            return None
        if key in self.rules:
            cat, sub = self.rules[key]
            return cat, sub, f"tipo_direct:{key}"
        return None
