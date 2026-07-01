# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from .audit_schema import dumps
from .category_resolver import CategoryResolver
from .config import RuntimeConfig
from .context_index import ContextIndex
from .signal_extractor import StanzaCache, extract_signals
from .subcategory_resolver import SubcategoryResolver
from .taxonomy_service import TaxonomyService
from .tipo_direct_resolver import TipoDirectResolver

PROD_PREDICTION_COLUMNS = [
    "categoria_final",
    "subcategoria_final",
    "taxonomy_valid",
    "categoria_score",
    "subcategoria_score",
    "categoria_source",
    "subcategoria_source",
    "resolution_mode",
]


def build_compact_prod_output(input_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact production CSV without semantic traces or token caches.

    The audit CSV keeps candidates, signals, evidence hits and timing fields.
    Production output intentionally keeps only final labels and lightweight
    metadata so accidental publication does not expose normalized text, tokens,
    lemmas or internal scoring traces.
    """

    keep = [c for c in PROD_PREDICTION_COLUMNS if c in pred_df.columns]
    return pd.concat([input_df.reset_index(drop=True), pred_df[keep].reset_index(drop=True)], axis=1)


COLUMN_CANDIDATES = {
    "case_id": ["Caso: #", "Caso #", "Caso", "ID", "case_id"],
    "asunto": ["Asunto", "asunto", "Mensaje", "Texto", "Descripcion", "Descripción"],
    "flow": ["Caso: Etiquetas", "Etiquetas", "Flow", "flow", "labels"],
    "tipo": ["Tipo", "tipo"],
    "grupo": ["Grupo", "grupo"],
}


def pick_col(df: pd.DataFrame, key: str) -> str:
    for c in COLUMN_CANDIDATES[key]:
        if c in df.columns:
            return c
    return ""

class LabelingPipeline:
    def __init__(self, taxonomy_path: str | Path, models_dir: str | Path, tipo_direct_csv: str | Path | None = None, config_path: str | Path | None = None, context_dir: str | Path | None = None, stanza_cache_path: str | Path | None = None, use_stanza: bool = True):
        self.config = RuntimeConfig.load(config_path)
        self.taxonomy = TaxonomyService.load(taxonomy_path)
        self.models_dir = Path(models_dir)
        self.tipo_direct = TipoDirectResolver.from_csv(tipo_direct_csv)
        ctx_dir = Path(context_dir) if context_dir else self.models_dir / "subcategory_rework" / "data" / "context_json_seed"
        self.context_index = ContextIndex.from_dir(ctx_dir)
        self.category_resolver = CategoryResolver(self.taxonomy, self.tipo_direct, self.config)
        self.subcategory_resolver = SubcategoryResolver(self.taxonomy, self.context_index, self.config)
        cache_path = Path(stanza_cache_path) if stanza_cache_path else self.models_dir / "cache" / "stanza_cache.jsonl"
        self.cache = StanzaCache(cache_path)
        self.use_stanza = use_stanza

    def predict_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        asunto = row.get("Asunto", row.get("asunto", ""))
        flow = row.get("Caso: Etiquetas", row.get("flow", row.get("Etiquetas", "")))
        tipo = row.get("Tipo", row.get("tipo", ""))
        grupo = row.get("Grupo", row.get("grupo", ""))

        signals = extract_signals(asunto, use_stanza=self.use_stanza, cache=self.cache)
        cat = self.category_resolver.resolve(asunto, flow, tipo, grupo)
        sub = self.subcategory_resolver.resolve(cat.categoria, signals, tipo=str(tipo), grupo=str(grupo), flow=flow)
        valid = self.taxonomy.valid_pair(cat.categoria, sub.subcategoria)
        if not valid:
            sub.subcategoria = self.taxonomy.default_subcategory(cat.categoria)
            sub.flags.append("taxonomy_invalid_pair_forced_default")

        return {
            "categoria_final": cat.categoria,
            "categoria_score": cat.score,
            "categoria_source": cat.source,
            "categoria_candidates": dumps(cat.candidates),
            "categoria_conflict_flags": " | ".join(cat.flags),
            "categoria_resolution_mode": "category_v4_no_stanza",
            "subcategoria_final": sub.subcategoria,
            "subcategoria_score": sub.score,
            "subcategoria_source": sub.source,
            "subcategoria_candidates": dumps(sub.candidates),
            "subcategoria_conflict_flags": " | ".join(sub.flags),
            "taxonomy_valid": valid,
            "context_hits_positive": " | ".join(sub.positive_hits),
            "context_hits_negative": " | ".join(sub.negative_hits),
            "context_blocked": " | ".join(sub.blocked[:50]),
            "signals": dumps(signals.to_dict()),
            "resolution_mode": "v4_category_first_semantic_subcategory",
            "ollama_used": False,
            "ollama_reason": "disabled_runtime",
        }

    def predict_file(self, input_path: str | Path, prod_output: str | Path, audit_output: str | Path | None = None, *, limit: int | None = None) -> None:
        inp = Path(input_path)
        if inp.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(inp, dtype=str)
        else:
            df = pd.read_csv(inp, dtype=str, encoding_errors="ignore")
        if limit:
            df = df.head(limit).copy()
        # Normalizar nombres esperados sin perder columnas originales.
        rename = {}
        for key, canonical in [("asunto", "Asunto"), ("flow", "Caso: Etiquetas"), ("tipo", "Tipo"), ("grupo", "Grupo")]:
            c = pick_col(df, key)
            if c and c != canonical:
                rename[c] = canonical
        if rename:
            df = df.rename(columns=rename)
        rows = []
        for _, r in df.iterrows():
            pred = self.predict_row(r.to_dict())
            rows.append(pred)
        pred_df = pd.DataFrame(rows)
        audit_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)
        prod_df = build_compact_prod_output(df, pred_df)
        Path(prod_output).parent.mkdir(parents=True, exist_ok=True)
        prod_df.to_csv(prod_output, index=False, encoding="utf-8-sig")
        if audit_output:
            Path(audit_output).parent.mkdir(parents=True, exist_ok=True)
            audit_df.to_csv(audit_output, index=False, encoding="utf-8-sig")
