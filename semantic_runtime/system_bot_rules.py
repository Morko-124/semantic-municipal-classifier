# -*- coding: utf-8 -*-
from __future__ import annotations

"""Reglas determinísticas para mensajes técnicos del sistema/bot.

Estas reglas corren antes de SubjectMemory/PKL/flow para evitar que
mensajes de prueba queden aprendidos como reclamos reales.
"""

from dataclasses import dataclass
from typing import List, Optional

from .normalizer import contains_phrase, norm_text


@dataclass(frozen=True)
class SystemBotRuleDecision:
    categoria: str
    subcategoria: str
    score: float
    source: str
    hits: List[str]
    trace: str


SYSTEM_BOT_PRUEBA_AI_PATTERNS = [
    "test assistants",
    "test assistant",
    "test de assistants",
    "test de assistant",
    "prueba ai",
    "prueba de ai",
    "test ai",
    "test ia",
    "prueba ia",
    "prueba de ia",
]


def detect_system_bot_subject(asunto: object, flow_text: object = "") -> Optional[SystemBotRuleDecision]:
    subject = norm_text(asunto)
    flow = norm_text(flow_text)
    if not subject:
        return None

    hits = [p for p in SYSTEM_BOT_PRUEBA_AI_PATTERNS if contains_phrase(subject, p)]
    if not hits:
        return None

    return SystemBotRuleDecision(
        categoria="Sistema / Bot",
        subcategoria="Prueba AI",
        score=999.0,
        source="system_bot_prueba_ai_hardrule_v4_3_3",
        hits=hits[:5],
        trace=f"system_bot_prueba_ai:{'|'.join(hits[:5])}",
    )
