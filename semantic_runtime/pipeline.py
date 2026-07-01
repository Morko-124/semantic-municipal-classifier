# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - fallback for minimal envs
    tqdm = None

from .audit_schema import dumps
from .category_resolver import CategoryResolver
from .config import RuntimeConfig
from .context_index import ContextIndex
from .signal_extractor import StanzaCache, extract_signals
from .subcategory_resolver import SubcategoryResolver
from .taxonomy_service import TaxonomyService
from .tipo_direct_resolver import TipoDirectResolver
from .subject_memory import SubjectMemoryIndex
from .health_rules import detect_health_subject, detect_health_study_priority
from .system_bot_rules import detect_system_bot_subject
from .subject_entity_rules import detect_subject_entity_rule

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


def _fmt_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    if seconds < 60:
        return f"{seconds:0.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {sec:02d}s"


# ----
# Timer liviano por etapa.
# Sirve para auditar dónde se va
# el tiempo de ejecución.
# ----
class _StageTimer:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._last = time.perf_counter()
        self._global = self._last

    def mark(self, label: str) -> float:
        now = time.perf_counter()
        elapsed = now - self._last
        self._last = now
        if self.enabled:
            print(f"[TIMER] {label}: {_fmt_seconds(elapsed)}", flush=True)
        return elapsed

    def total(self, label: str = "total") -> float:
        elapsed = time.perf_counter() - self._global
        if self.enabled:
            print(f"[TIMER] {label}: {_fmt_seconds(elapsed)}", flush=True)
        return elapsed


# ----
# Orquestador completo.
# Une normalización, señales, categoría,
# subcategoría, validación y auditoría.
# ----
class LabelingPipeline:
    def __init__(self, taxonomy_path: str | Path, models_dir: str | Path, tipo_direct_csv: str | Path | None = None, config_path: str | Path | None = None, context_dir: str | Path | None = None, stanza_cache_path: str | Path | None = None, use_stanza: bool = True, subject_memory_path: str | Path | None = None):
        self.config = RuntimeConfig.load(config_path)
        self.taxonomy = TaxonomyService.load(taxonomy_path)
        self.models_dir = Path(models_dir)
        self.tipo_direct = TipoDirectResolver.from_csv(tipo_direct_csv)
        ctx_dir = Path(context_dir) if context_dir else self.models_dir / "subcategory_rework" / "data" / "context_json_seed"
        self.context_index = ContextIndex.from_dir(ctx_dir)
        sm_path = Path(subject_memory_path) if subject_memory_path else self.models_dir / "subject_memory" / "subject_memory_index.json"
        self.subject_memory = SubjectMemoryIndex.load(sm_path)
        self.category_resolver = CategoryResolver(self.taxonomy, self.tipo_direct, self.config, self.subject_memory)
        self.subcategory_resolver = SubcategoryResolver(self.taxonomy, self.context_index, self.config, self.subject_memory)
        cache_path = Path(stanza_cache_path) if stanza_cache_path else self.models_dir / "cache" / "stanza_cache.jsonl"
        self.cache = StanzaCache(cache_path)
        self.use_stanza = use_stanza

# ----
# Predicción fila por fila.
# Cada caso pasa por reglas duras,
# scoring semántico y validación final.
# ----
    def predict_row(self, row: Dict[str, Any], *, return_timings: bool = False) -> Dict[str, Any] | Tuple[Dict[str, Any], Dict[str, float]]:
        asunto = row.get("Asunto", row.get("asunto", ""))
        flow = row.get("Caso: Etiquetas", row.get("flow", row.get("Etiquetas", "")))
        tipo = row.get("Tipo", row.get("tipo", ""))
        grupo = row.get("Grupo", row.get("grupo", ""))

        t_row = time.perf_counter()

        t0 = time.perf_counter()
        signals = extract_signals(asunto, use_stanza=self.use_stanza, cache=self.cache)
        signals_ms = (time.perf_counter() - t0) * 1000.0

        # Short-circuit irrevocable por Tipo.
        # Regla de negocio: si Tipo != [Sin Tipo] y reglas directas por Tipo lo conoce, no se consulta categoría,
        # subcategoría, JSONs ni flow. Se devuelve el par directo.
        t0 = time.perf_counter()
        td = self.tipo_direct.resolve(tipo)
        category_ms = (time.perf_counter() - t0) * 1000.0
        if td:
            raw_cat, raw_sub, trace = td
            cat_final, sub_final = self.taxonomy.canonical_pair(raw_cat, raw_sub)
            t0 = time.perf_counter()
            valid = self.taxonomy.valid_pair(cat_final, sub_final)
            taxonomy_ms = (time.perf_counter() - t0) * 1000.0
            if not valid:
                inferred = self.taxonomy.find_category_for_subcategory_norm(sub_final)
                if inferred:
                    cat_final = inferred
                    sub_final = self.taxonomy.canonical_subcategory(cat_final, sub_final) or sub_final
                    valid = self.taxonomy.valid_pair(cat_final, sub_final)
            if not valid:
                sub_final = self.taxonomy.default_subcategory(cat_final)
            subcategory_ms = 0.0
            row_ms = (time.perf_counter() - t_row) * 1000.0
            pred = {
                "categoria_final": cat_final,
                "categoria_score": float(self.config.get("category", "tipo_direct_weight", 999.0)),
                "categoria_source": "tipo_direct_irrevocable_v4_1",
                "categoria_candidates": dumps([{"categoria": cat_final, "score": 999.0, "trace": [trace]}]),
                "categoria_conflict_flags": "category_no_stanza | tipo_direct_irrevocable | no_flow_subject_prediction",
                "categoria_resolution_mode": "category_v4_tipo_direct",
                "subcategoria_final": sub_final,
                "subcategoria_score": 999.0,
                "subcategoria_source": "tipo_direct_irrevocable_v4_1",
                "subcategoria_candidates": dumps([{"subcategoria": sub_final, "score": 999.0, "positive": [trace], "negative": [], "blocked": [], "context_file": "tipo_direct_resolver"}]),
                "subcategoria_conflict_flags": "tipo_direct_irrevocable | subcategory_short_circuit",
                "taxonomy_valid": valid,
                "context_hits_positive": trace,
                "context_hits_negative": "",
                "context_blocked": "" if valid else "taxonomy_invalid_pair_forced_default",
                "signals": dumps(signals.to_dict()),
                "resolution_mode": "v4_tipo_direct_short_circuit",
                "ollama_used": False,
                "ollama_reason": "disabled_runtime",
                "processing_ms": round(row_ms, 3),
                "signals_ms": round(signals_ms, 3),
                "category_ms": round(category_ms, 3),
                "subcategory_ms": round(subcategory_ms, 3),
                "taxonomy_ms": round(taxonomy_ms, 3),
            }
            if return_timings:
                return pred, {
                    "row_ms": row_ms,
                    "signals_ms": signals_ms,
                    "category_ms": category_ms,
                    "subcategory_ms": subcategory_ms,
                    "taxonomy_ms": taxonomy_ms,
                }
            return pred

        # Short-circuit técnico de Sistema/Bot por Asunto.
        # Mensajes tipo "test assistants" son pruebas del bot/AI, no reclamos reales.
        # Deben resolverse antes de SubjectMemory/PKL/flow para que no hereden etiquetas históricas incorrectas.
        t0 = time.perf_counter()
        sysbot_pre = detect_system_bot_subject(signals.asunto_norm, flow_text=flow)
        sysbot_ms = (time.perf_counter() - t0) * 1000.0
        category_ms += sysbot_ms
        if sysbot_pre:
            cat_final, sub_final = self.taxonomy.canonical_pair(sysbot_pre.categoria, sysbot_pre.subcategoria)
            t0 = time.perf_counter()
            valid = self.taxonomy.valid_pair(cat_final, sub_final)
            taxonomy_ms = (time.perf_counter() - t0) * 1000.0
            if valid:
                subcategory_ms = 0.0
                row_ms = (time.perf_counter() - t_row) * 1000.0
                pred = {
                    "categoria_final": cat_final,
                    "categoria_score": sysbot_pre.score,
                    "categoria_source": sysbot_pre.source,
                    "categoria_candidates": dumps([{"categoria": cat_final, "score": sysbot_pre.score, "trace": [sysbot_pre.trace, sysbot_pre.source]}]),
                    "categoria_conflict_flags": "category_no_stanza | system_bot_hardrule | pkl_not_needed",
                    "categoria_resolution_mode": "category_v4_3_3_system_bot_hardrule",
                    "subcategoria_final": sub_final,
                    "subcategoria_score": sysbot_pre.score,
                    "subcategoria_source": sysbot_pre.source,
                    "subcategoria_candidates": dumps([{"subcategoria": sub_final, "score": sysbot_pre.score, "positive": sysbot_pre.hits, "negative": [], "blocked": [], "context_file": "system_bot_rules.py"}]),
                    "subcategoria_conflict_flags": "system_bot_hardrule | subcategory_short_circuit",
                    "taxonomy_valid": valid,
                    "context_hits_positive": " | ".join(sysbot_pre.hits),
                    "context_hits_negative": "",
                    "context_blocked": "",
                    "signals": dumps(signals.to_dict()),
                    "resolution_mode": "v4_3_3_system_bot_short_circuit",
                    "ollama_used": False,
                    "ollama_reason": "disabled_runtime",
                    "processing_ms": round(row_ms, 3),
                    "signals_ms": round(signals_ms, 3),
                    "category_ms": round(category_ms, 3),
                    "subcategory_ms": round(subcategory_ms, 3),
                    "taxonomy_ms": round(taxonomy_ms, 3),
                }
                if return_timings:
                    return pred, {
                        "row_ms": row_ms,
                        "signals_ms": signals_ms,
                        "category_ms": category_ms,
                        "subcategory_ms": subcategory_ms,
                        "taxonomy_ms": taxonomy_ms,
                    }
                return pred

        # Short-circuit curado de entidades explícitas no cubiertas por Tipo/Sistema.
        # Corre antes de Salud y antes de CategoryResolver para que entidades del Asunto/Flow/Grupo
        # pisen defaults genéricos: Certificado de discapacidad, Zoonosis, Infracciones, Tributario, Educación, etc.
        t0 = time.perf_counter()
        entity_pre = detect_subject_entity_rule(signals.asunto_norm, flow_text=flow, tipo=tipo, grupo=grupo)
        entity_ms = (time.perf_counter() - t0) * 1000.0
        category_ms += entity_ms
        if entity_pre:
            cat_final, sub_final = self.taxonomy.canonical_pair(entity_pre.categoria, entity_pre.subcategoria)
            t0 = time.perf_counter()
            valid = self.taxonomy.valid_pair(cat_final, sub_final)
            taxonomy_ms = (time.perf_counter() - t0) * 1000.0
            if valid:
                subcategory_ms = 0.0
                row_ms = (time.perf_counter() - t_row) * 1000.0
                pred = {
                    "categoria_final": cat_final,
                    "categoria_score": entity_pre.score,
                    "categoria_source": entity_pre.source,
                    "categoria_candidates": dumps([{"categoria": cat_final, "score": entity_pre.score, "trace": [entity_pre.trace, entity_pre.source]}]),
                    "categoria_conflict_flags": "category_no_stanza | subject_entity_rule | pkl_not_needed | flow_default_not_needed",
                    "categoria_resolution_mode": "category_v4_3_12_subject_entity_rule",
                    "subcategoria_final": sub_final,
                    "subcategoria_score": entity_pre.score,
                    "subcategoria_source": entity_pre.source,
                    "subcategoria_candidates": dumps([{"subcategoria": sub_final, "score": entity_pre.score, "positive": entity_pre.hits, "negative": [], "blocked": [], "context_file": "subject_entity_rules.py"}]),
                    "subcategoria_conflict_flags": "subject_entity_rule | subcategory_short_circuit",
                    "taxonomy_valid": valid,
                    "context_hits_positive": " | ".join(entity_pre.hits),
                    "context_hits_negative": "",
                    "context_blocked": "",
                    "signals": dumps(signals.to_dict()),
                    "resolution_mode": "v4_3_12_subject_entity_short_circuit",
                    "ollama_used": False,
                    "ollama_reason": "disabled_runtime",
                    "processing_ms": round(row_ms, 3),
                    "signals_ms": round(signals_ms, 3),
                    "category_ms": round(category_ms, 3),
                    "subcategory_ms": round(subcategory_ms, 3),
                    "taxonomy_ms": round(taxonomy_ms, 3),
                }
                if return_timings:
                    return pred, {
                        "row_ms": row_ms,
                        "signals_ms": signals_ms,
                        "category_ms": category_ms,
                        "subcategory_ms": subcategory_ms,
                        "taxonomy_ms": taxonomy_ms,
                    }
                return pred

        # Short-circuit curado de Salud por Asunto.
        # Orden pedido para Salud:
        # 1) diccionarios propios por Asunto (objetos médicos/estudios/centros nombrados),
        # 2) si no resuelve, recién sigue CategoryResolver + SubcategoryResolver
        #    (PKL/minado/context_json_seed/flow/default).
        #
        # No dispara por "turno" solo. Ejemplos que SÍ dispara:
        # - "turno para pediatra" -> Salud / Turnos médicos
        # - "RX", "centellograma" -> Salud / Estudios médicos
        # - "Centro de Salud", "en el Centro de Salud Modelo", "Unidad de Atención Demo A" -> Salud / Centros de salud
        # Ejemplos que NO dispara Salud:
        # - "turnos" solo -> sigue a PKL/flow
        # - "turno Inspección vehicular" -> sigue pipeline normal, donde Inspección vehicular gana por regla de tránsito
        t0 = time.perf_counter()
        # Primero Estudios Médicos explícitos por Asunto/Grupo; debe ganarle a "Mesa centros de salud".
        health_pre = detect_health_study_priority(signals.asunto_norm, grupo=str(grupo), flow_text=flow)
        if not health_pre:
            health_pre = detect_health_subject(signals.asunto_norm, flow_text=flow)
        health_ms = (time.perf_counter() - t0) * 1000.0
        category_ms += health_ms
        if health_pre:
            cat_final, sub_final = self.taxonomy.canonical_pair(health_pre.categoria, health_pre.subcategoria)
            t0 = time.perf_counter()
            valid = self.taxonomy.valid_pair(cat_final, sub_final)
            taxonomy_ms = (time.perf_counter() - t0) * 1000.0
            if valid:
                subcategory_ms = 0.0
                row_ms = (time.perf_counter() - t_row) * 1000.0
                pred = {
                    "categoria_final": cat_final,
                    "categoria_score": health_pre.score,
                    "categoria_source": "health_dictionary_subject_short_circuit_v4_3",
                    "categoria_candidates": dumps([{"categoria": cat_final, "score": health_pre.score, "trace": [health_pre.trace, health_pre.source]}]),
                    "categoria_conflict_flags": "category_no_stanza | health_dictionary_first_pass | pkl_not_needed",
                    "categoria_resolution_mode": "category_v4_health_dictionary_first",
                    "subcategoria_final": sub_final,
                    "subcategoria_score": health_pre.score,
                    "subcategoria_source": health_pre.source,
                    "subcategoria_candidates": dumps([{"subcategoria": sub_final, "score": health_pre.score, "positive": health_pre.hits, "negative": [], "blocked": [], "context_file": "health_rules.py"}]),
                    "subcategoria_conflict_flags": "health_dictionary_first_pass | subcategory_short_circuit",
                    "taxonomy_valid": valid,
                    "context_hits_positive": " | ".join(health_pre.hits),
                    "context_hits_negative": "",
                    "context_blocked": "",
                    "signals": dumps(signals.to_dict()),
                    "resolution_mode": "v4_health_dictionary_subject_short_circuit",
                    "ollama_used": False,
                    "ollama_reason": "disabled_runtime",
                    "processing_ms": round(row_ms, 3),
                    "signals_ms": round(signals_ms, 3),
                    "category_ms": round(category_ms, 3),
                    "subcategory_ms": round(subcategory_ms, 3),
                    "taxonomy_ms": round(taxonomy_ms, 3),
                }
                if return_timings:
                    return pred, {
                        "row_ms": row_ms,
                        "signals_ms": signals_ms,
                        "category_ms": category_ms,
                        "subcategory_ms": subcategory_ms,
                        "taxonomy_ms": taxonomy_ms,
                    }
                return pred

        t0 = time.perf_counter()
        cat = self.category_resolver.resolve(asunto, flow, tipo, grupo)
        category_ms += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sub = self.subcategory_resolver.resolve(cat.categoria, signals, tipo=str(tipo), grupo=str(grupo), flow=flow)
        subcategory_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        valid = self.taxonomy.valid_pair(cat.categoria, sub.subcategoria)
        taxonomy_ms = (time.perf_counter() - t0) * 1000.0
        if not valid:
            sub.subcategoria = self.taxonomy.default_subcategory(cat.categoria)
            sub.flags.append("taxonomy_invalid_pair_forced_default")

        row_ms = (time.perf_counter() - t_row) * 1000.0

        pred = {
            "categoria_final": cat.categoria,
            "categoria_score": cat.score,
            "categoria_source": cat.source,
            "categoria_candidates": dumps(cat.candidates),
            "categoria_conflict_flags": " | ".join(cat.flags),
            "categoria_resolution_mode": "category_v4_no_stanza_subject_memory",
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
            "resolution_mode": "v4_category_first_semantic_subcategory_subject_memory",
            "ollama_used": False,
            "ollama_reason": "disabled_runtime",
            "processing_ms": round(row_ms, 3),
            "signals_ms": round(signals_ms, 3),
            "category_ms": round(category_ms, 3),
            "subcategory_ms": round(subcategory_ms, 3),
            "taxonomy_ms": round(taxonomy_ms, 3),
        }

        if return_timings:
            return pred, {
                "row_ms": row_ms,
                "signals_ms": signals_ms,
                "category_ms": category_ms,
                "subcategory_ms": subcategory_ms,
                "taxonomy_ms": taxonomy_ms,
            }
        return pred

# ----
# Predicción por archivo.
# Lee CSV/XLSX, normaliza columnas,
# procesa filas y exporta outputs.
# ----
    def predict_file(self, input_path: str | Path, prod_output: str | Path, audit_output: str | Path | None = None, *, limit: int | None = None, progress: bool = True, progress_every: int = 25) -> None:
        timer = _StageTimer(enabled=progress)
        inp = Path(input_path)

        if progress:
            print("[STAGE] Leyendo input...", flush=True)
        if inp.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(inp, dtype=str)
        else:
            df = pd.read_csv(inp, dtype=str, encoding_errors="ignore")
        timer.mark("lectura_input")

        original_rows = len(df)
        if limit:
            df = df.head(limit).copy()
        total_rows = len(df)

        # Normalizar nombres esperados sin perder columnas originales.
        rename = {}
        for key, canonical in [("asunto", "Asunto"), ("flow", "Caso: Etiquetas"), ("tipo", "Tipo"), ("grupo", "Grupo")]:
            c = pick_col(df, key)
            if c and c != canonical:
                rename[c] = canonical
        if rename:
            df = df.rename(columns=rename)
        timer.mark("normalizacion_columnas")

        if progress:
            print(
                f"[STAGE] Prediciendo categoría + subcategoría | filas={total_rows:,}"
                + (f" de {original_rows:,}" if limit else "")
                + f" | stanza={'on' if self.use_stanza else 'off'} | contextos={len(getattr(self.context_index, 'contexts', []) or [])} | subject_memory={self.subject_memory.metadata.get('exact_subcategory_rules', 0)} exact_sub",
                flush=True,
            )

        rows: List[Dict[str, Any]] = []
        stats = {
            "row_ms": 0.0,
            "signals_ms": 0.0,
            "category_ms": 0.0,
            "subcategory_ms": 0.0,
            "taxonomy_ms": 0.0,
        }
        started = time.perf_counter()
        progress_every = max(1, int(progress_every or 1))

        iterator = df.iterrows()
        if progress and tqdm is not None:
            pbar = tqdm(iterator, total=total_rows, desc="V4 categoria+subcat", unit="fila", smoothing=0.05)
        else:
            pbar = iterator

        for i, (_, r) in enumerate(pbar, start=1):
            pred, timing = self.predict_row(r.to_dict(), return_timings=True)
            rows.append(pred)
            for k in stats:
                stats[k] += float(timing.get(k, 0.0))

            if progress and (i == 1 or i % progress_every == 0 or i == total_rows):
                elapsed = time.perf_counter() - started
                avg = elapsed / max(i, 1)
                eta = avg * max(total_rows - i, 0)
                cat = str(pred.get("categoria_final", ""))[:28]
                sub = str(pred.get("subcategoria_final", ""))[:32]
                postfix = {
                    "cat": cat,
                    "sub": sub,
                    "row_ms": f"{timing['row_ms']:.0f}",
                    "cat_ms": f"{timing['category_ms']:.0f}",
                    "sub_ms": f"{timing['subcategory_ms']:.0f}",
                    "eta": _fmt_seconds(eta),
                }
                if tqdm is not None and hasattr(pbar, "set_postfix"):
                    pbar.set_postfix(postfix, refresh=False)
                elif progress:
                    print(
                        f"[PROGRESS] {i:,}/{total_rows:,} | cat={cat} | sub={sub} | "
                        f"row={timing['row_ms']:.0f}ms cat={timing['category_ms']:.0f}ms sub={timing['subcategory_ms']:.0f}ms | "
                        f"elapsed={_fmt_seconds(elapsed)} eta={_fmt_seconds(eta)}",
                        flush=True,
                    )

        pred_elapsed = timer.mark("prediccion_categoria_subcategoria")

        if progress and total_rows:
            print(
                "[SUMMARY] "
                f"filas={total_rows:,} | elapsed={_fmt_seconds(pred_elapsed)} | "
                f"avg_row={stats['row_ms']/total_rows:.1f}ms | "
                f"avg_signals={stats['signals_ms']/total_rows:.1f}ms | "
                f"avg_categoria={stats['category_ms']/total_rows:.1f}ms | "
                f"avg_subcategoria={stats['subcategory_ms']/total_rows:.1f}ms",
                flush=True,
            )

        pred_df = pd.DataFrame(rows)
        audit_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)
        prod_df = build_compact_prod_output(df, pred_df)
        timer.mark("ensamblado_dataframe")

        Path(prod_output).parent.mkdir(parents=True, exist_ok=True)
        prod_df.to_csv(prod_output, index=False, encoding="utf-8-sig")
        timer.mark("escritura_prod")

        if audit_output:
            Path(audit_output).parent.mkdir(parents=True, exist_ok=True)
            audit_df.to_csv(audit_output, index=False, encoding="utf-8-sig")
            timer.mark("escritura_audit")

        timer.total("run_predict_total")
