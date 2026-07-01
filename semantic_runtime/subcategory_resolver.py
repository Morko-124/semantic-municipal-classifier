# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

from .boundary_rules import apply_boundary_blocks
from .config import RuntimeConfig
from .context_index import ContextIndex
from .default_policy import should_default
from .evidence_scorer import EvidenceScorer, ScoreResult
from .flow_domain_rules import extract_specific_flow_subcategory
from .signal_extractor import SignalBundle
from .taxonomy_service import TaxonomyService
from .subject_memory import SubjectMemoryIndex
from .health_rules import detect_health_subject, detect_health_study_priority

@dataclass
class SubcategoryDecision:
    subcategoria: str
    score: float
    source: str
    candidates: List[Dict[str, Any]]
    flags: List[str]
    positive_hits: List[str]
    negative_hits: List[str]
    blocked: List[str]

    def to_dict(self):
        return asdict(self)

# ----
# Resolver de subcategoría.
# Trabaja sólo dentro de la categoría elegida
# para evitar cruces inválidos de taxonomía.
# ----
class SubcategoryResolver:
    def __init__(self, taxonomy: TaxonomyService, context_index: ContextIndex, config: RuntimeConfig | None = None, subject_memory: SubjectMemoryIndex | None = None):
        self.taxonomy = taxonomy
        self.context_index = context_index
        self.config = config or RuntimeConfig.load()
        self.subject_memory = subject_memory or SubjectMemoryIndex.empty()
        self.scorer = EvidenceScorer(self.config)

# ----
# Acá se decide la subcategoría.
# Primero reglas críticas, después JSONs hermanos,
# flow específico y subject memory.
# ----
    def resolve(self, category: str, signals: SignalBundle, *, tipo: str = "", grupo: str = "", flow: Any = "") -> SubcategoryDecision:
        default = self.taxonomy.default_subcategory(category)
        flags: List[str] = ["subcategory_stanza_allowed" if signals.engine.startswith("stanza") else f"subcategory_engine:{signals.engine}", "siblings_only"]
        results: List[ScoreResult] = []
        flow_text = " || ".join(flow) if isinstance(flow, list) else str(flow or "")

        # Reglas curadas Salud por objeto explícito.
        # Orden interno pedido:
        # 1) Estudios médicos explícitos por Asunto/Grupo ganan sobre flow de Centros de salud.
        #    Ej: "Agendar Estudio" + "Mesa centros de salud" => Estudios médicos.
        # 2) Luego diccionario general de Salud: RX, pediatra, Centro de Salud/Centro de Salud Modelo, farmacia, etc.
        # No dispara por "turno" solo, así no pisa Inspección vehicular/licencias/zoonosis.
        if category == "Salud":
            hd_priority = detect_health_study_priority(signals.asunto_norm, grupo=grupo, flow_text=flow_text)
            if hd_priority and self.taxonomy.valid_pair(category, hd_priority.subcategoria):
                flags.append("subcategory_health_study_priority_over_center_flow")
                return SubcategoryDecision(
                    hd_priority.subcategoria,
                    hd_priority.score,
                    hd_priority.source,
                    [{"subcategoria": hd_priority.subcategoria, "score": hd_priority.score, "positive": hd_priority.hits, "negative": [], "blocked": [], "context_file": "health_rules.py"}],
                    flags,
                    hd_priority.hits,
                    [],
                    [],
                )

            hd = detect_health_subject(signals.asunto_norm, flow_text=flow_text)
            if hd and self.taxonomy.valid_pair(category, hd.subcategoria):
                flags.append("subcategory_health_curated_dictionary_enabled")
                return SubcategoryDecision(
                    hd.subcategoria,
                    hd.score,
                    hd.source,
                    [{"subcategoria": hd.subcategoria, "score": hd.score, "positive": hd.hits, "negative": [], "blocked": [], "context_file": "health_rules.py"}],
                    flags,
                    hd.hits,
                    [],
                    [],
                )

        # Scoring contra JSONs hermanos.
        for ctx in self.context_index.siblings(category):
            r = self.scorer.score(signals, ctx, tipo=tipo, grupo=grupo, flow_text=flow_text)
            hard_blocks = apply_boundary_blocks(category, ctx.subcategoria, signals)
            if hard_blocks:
                r.blocked.extend(hard_blocks)
                r.score = min(r.score, -999.0)
            results.append(r)

        # Flow específico puede resolver subcategoría aun con Asunto ruido.
        # Ej: "Hola" + "Mesa Farmacias de Turno" => Salud/Farmacias.
        # No aplica a flows genéricos como Mesa Salud o Mesa Trámites.
        for sub, score, trace in extract_specific_flow_subcategory(flow, category):
            results.append(ScoreResult(sub, score, [trace], [], [], "flow_specific_runtime"))
            flags.append("direct_specific_flow_subcategory_enabled")

        # Memoria exacta/trigger por Asunto dentro de la categoría ya resuelta.
        # Esta es la capa que corrige casos como "Modificar datos" una vez que categoría=Administración.
        for vote in self.subject_memory.subcategory_votes(category, signals.asunto_norm, flow=flow, grupo=grupo):
            if self.taxonomy.valid_pair(category, vote.subcategory):
                results.append(ScoreResult(
                    vote.subcategory,
                    vote.score,
                    [f"{vote.source}:{vote.trace}"],
                    [],
                    [],
                    "subject_memory_runtime",
                ))
                flags.append("subcategory_subject_memory_enabled")

        use_default, reason = should_default(signals, results, category, self.taxonomy, self.config)
        if use_default:
            return SubcategoryDecision(default, 0.0, "abstention_default", [r.to_dict() for r in sorted(results, key=lambda x: x.score, reverse=True)[:20]], flags + [reason], [], [], [b for r in results for b in r.blocked])

        ranked = sorted([r for r in results if r.score > -900 and not r.blocked and r.positive], key=lambda x: (-x.score, x.subcategoria))
        top = ranked[0]
        if top.context_file == "flow_specific_runtime":
            source = "specific_flow_subcategory_v4"
        elif top.context_file == "subject_memory_runtime":
            source = "subject_memory_subcategory_v4_1"
        else:
            source = "semantic_context_scorer_v4"
        return SubcategoryDecision(
            top.subcategoria,
            top.score,
            source,
            [r.to_dict() for r in ranked[:20]],
            flags,
            top.positive,
            top.negative,
            [b for r in results for b in r.blocked],
        )
