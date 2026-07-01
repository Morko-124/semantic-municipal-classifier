# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List
from .config import RuntimeConfig
from .evidence_scorer import ScoreResult
from .signal_extractor import SignalBundle
from .taxonomy_service import TaxonomyService


def _has_direct_flow_specific(result: ScoreResult) -> bool:
    return any(str(p).startswith("flow_specific_direct:") for p in (result.positive or []))


def should_default(signals: SignalBundle, results: List[ScoreResult], category: str, taxonomy: TaxonomyService, config: RuntimeConfig) -> tuple[bool, str]:
    good = [r for r in results if r.score > -900 and not r.blocked and r.positive]
    ranked = sorted(good, key=lambda r: r.score, reverse=True)

    # Si el asunto es ruido pero el flow es específico real (Farmacias de Turno, Salud Resultados, Centros de Salud, etc.),
    # NO forzar default. Flow genérico no entra acá.
    if signals.is_noise or signals.is_navigation:
        if ranked and _has_direct_flow_specific(ranked[0]) and ranked[0].score >= float(config.get("subcategory", "min_direct_flow_score", 8.0)):
            return False, "specific_flow_overrides_noise_subject"
        # Muchas consultas reales empiezan con "consulta por...". Si hay evidencia fuerte requerida
        # del asunto (Centro de Salud, Cobertura demo, farmacia, estudio, etc.), no la mates por la palabra "consulta".
        min_score = float(config.get("subcategory", "min_score_to_escape_default", 4.0))
        if ranked and ranked[0].score >= min_score and any(str(p).startswith(("required_any:", "strong_phrase:")) for p in ranked[0].positive):
            return False, "strong_subject_evidence_overrides_navigation_word"
        return True, "navigation_or_noise_subject_default"

    if not ranked:
        return True, "no_positive_specific_evidence"

    min_score = float(config.get("subcategory", "min_score_to_escape_default", 4.0))
    if ranked[0].score < min_score:
        return True, f"top_score_below_threshold:{ranked[0].score:.2f}<{min_score:.2f}"
    if len(ranked) > 1:
        min_gap = float(config.get("subcategory", "min_gap_to_escape_default", 1.25))
        if (ranked[0].score - ranked[1].score) < min_gap:
            # Si los mejores candidatos apuntan a la MISMA subcategoría, no es empate real.
            # Esto pasa mucho cuando SubjectMemory aporta varias frases para la misma salida
            # ("para inspeccion vehicular", "turno para inspeccion vehicular", "inspeccion vehicular"). No debe caer al default por duplicidad positiva.
            same_top_sub = [r for r in ranked[:5] if r.subcategoria == ranked[0].subcategoria and r.positive and not r.blocked]
            if len(same_top_sub) >= 2:
                return False, "same_subcategory_multiple_evidence_wins_close_gap"
            # Si viene por flow específico directo, permitimos ganar aunque haya empate semántico.
            if _has_direct_flow_specific(ranked[0]):
                return False, "direct_flow_specific_wins_close_gap"
            return True, f"top_gap_below_threshold:{ranked[0].score-ranked[1].score:.2f}<{min_gap:.2f}"
    return False, "specific_evidence_ok"
