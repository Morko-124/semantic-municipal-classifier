# -*- coding: utf-8 -*-
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from .normalizer import norm_text, split_flow, is_generic_flow_step

# Categoría por rutas de dominio. Esto NO usa Stanza.
# Clave: un flow específico puede corregir un asunto vacío/ruidoso.
DOMAIN_FLOW_MAP = {
    # Salud / flows específicos de salud
    "mesa salud": "Salud",
    "salud resultados": "Salud",
    "mesa farmacias de turno": "Salud",
    "farmacias de turno": "Salud",
    "mesa centros de salud": "Salud",
    "centros de salud": "Salud",
    "estudios medicos": "Salud",
    "estudios médicos": "Salud",
    "medicina nuclear": "Salud",
    "quirofano": "Salud",
    "quirófano": "Salud",
    "oncologia": "Salud",
    "oncología": "Salud",
    "registro obra social": "Salud",
    "obra social": "Salud",
    "recibio link": "Salud",
    "recibió link": "Salud",
    "estudio rechazado": "Salud",

    # Administración / Mesa
    "mesa tramites": "Administración y Trámites",
    "mesa trámites": "Administración y Trámites",
    "mesa consultas generales": "Administración y Trámites",
    "mesa de entrada": "Mesa de Entradas",
    "mesa de entradas": "Mesa de Entradas",

    # Otros dominios
    "mesa deporte": "Deportes y Recreación",
    "mesa deportes": "Deportes y Recreación",
    "mesa educacion": "Educación",
    "mesa educación": "Educación",
    "mesa zoonosis": "Animales y Zoonosis",
    "zoonosis": "Animales y Zoonosis",
    "mesa poda": "Sostenible",
    "poda arbolado": "Sostenible",
    "arbolado": "Sostenible",
    "sostenible": "Sostenible",
    "mesa comercio": "Comercios",
    "habilitaciones comerciales": "Comercios",
    "mesa transito": "Tránsito y Seguridad Vial",
    "mesa tránsito": "Tránsito y Seguridad Vial",
    "infracciones": "Infracciones",
    "mesa infracciones": "Infracciones",
    "contravencional": "Infracciones",
    "mesa seguridad": "Seguridad y Control",
    "def al consumidor": "Seguridad y Control",
    "defensa consumidor": "Seguridad y Control",
    "mesa servicios publicos": "Servicios Públicos",
    "mesa servicios públicos": "Servicios Públicos",
    "mesa ambiente": "Sostenible",
    "mesa cultura": "Cultura y Eventos",
    "mesa empleo": "Empleo y Emprendedores",
    "mesa social": "Atención Social",
    "adultos mayores": "Atención Social",
    "discapacidad": "Atención Social",
    "certificado discapacidad": "Atención Social",
    "participacion ciudadana": "Participación Ciudadana",
    "registro civico": "Registro Cívico y Elecciones",
    "registro cívico": "Registro Cívico y Elecciones",
    "portal tributario": "Tributario",
}

# Sólo flows de intención fina. Estos sí pueden resolver subcategoría aunque el Asunto sea ruido.
# Flows genéricos como "Mesa Salud" o "Mesa Trámites" NO aparecen acá.
SPECIFIC_FLOW_TO_SUBCATEGORY = {
    "mesa farmacias de turno": ("Salud", "Farmacias"),
    "farmacia de turno": ("Salud", "Farmacias"),
    "farmacias de turno": ("Salud", "Farmacias"),
    "salud resultados": ("Salud", "Estudios médicos"),
    "recibio link": ("Salud", "Estudios médicos"),
    "recibió link": ("Salud", "Estudios médicos"),
    "estudio rechazado": ("Salud", "Estudios médicos"),
    "estudios medicos": ("Salud", "Estudios médicos"),
    "estudios médicos": ("Salud", "Estudios médicos"),
    "medicina nuclear": ("Salud", "Estudios médicos"),
    "mesa centros de salud": ("Salud", "Centros de salud"),
    "centros de salud": ("Salud", "Centros de salud"),
    "registro obra social": ("Salud", "Turnos médicos (obra social)"),
    "obra social": ("Salud", "Turnos médicos (obra social)"),
    "poda arbolado": ("Sostenible", "Poda correctiva"),
    "mesa poda": ("Sostenible", "Poda correctiva"),
    "portal de servicios": ("Administración y Trámites", "Portal de Servicios"),
    "contravencional": ("Infracciones", "Contravencional"),
    "portal tributario": ("Tributario", "Tributos municipales (general)"),
}

@dataclass
class FlowDomainResult:
    category: str
    score: float
    counts: Dict[str, float]
    trace: List[str]


def classify_flow_domains(flow: Any, *, last_step_bonus: float = 0.35) -> FlowDomainResult:
    steps = split_flow(flow)
    counts: Dict[str, float] = defaultdict(float)
    trace: List[str] = []
    for i, step in enumerate(steps):
        n = norm_text(step)
        if not n or is_generic_flow_step(n):
            continue
        matched_cats = set()
        for key, cat in DOMAIN_FLOW_MAP.items():
            kn = norm_text(key)
            if kn and kn in n:
                matched_cats.add(cat)
        for cat in matched_cats:
            # Mesa Trámites/Consultas Generales es dominio amplio: no recibe bonus por estar último
            # si el usuario venía desde otro mesa real. Evita Salud -> Trámites por navegación final.
            generic_admin = cat == "Administración y Trámites" and ("mesa tramites" in n or "mesa trámites" in n or "mesa consultas generales" in n)
            bonus = 0.0 if generic_admin else (last_step_bonus if i == len(steps) - 1 else 0.0)
            weight = 1.0 + bonus
            counts[cat] += weight
            trace.append(f"flow_domain:{step}->{cat}+{weight:.2f}")
    if not counts:
        return FlowDomainResult("", 0.0, {}, trace)
    # Tie-break: si Administración empata con un dominio mesa no administrativo, preferimos el dominio
    # más específico. Esto evita que "Mesa Salud - Mesa Tramites" caiga en trámites por navegación.
    def priority(cat: str) -> int:
        if cat == "Administración y Trámites":
            return 10
        if cat == "Salud":
            return 0
        return 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], priority(kv[0]), kv[0]))
    cat, score = ranked[0]
    return FlowDomainResult(cat, score, dict(counts), trace)


def extract_specific_flow_subcategory(flow: Any, category: str) -> List[Tuple[str, float, str]]:
    text = " ".join(norm_text(s) for s in split_flow(flow))
    out: List[Tuple[str, float, str]] = []
    for phrase, (cat, sub) in SPECIFIC_FLOW_TO_SUBCATEGORY.items():
        if cat == category and norm_text(phrase) in text:
            # Score alto: es flow específico, no navegación genérica.
            out.append((sub, 12.0, f"flow_specific_direct:{phrase}"))
    return out
