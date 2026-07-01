# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .normalizer import norm_text, unique_keep_order, GENERIC_WORDS
from .health_rules import (
    MEDICAL_APPOINTMENT_PHRASES,
    SOCIAL_INSURANCE_TERMS,
    HEALTH_CENTERS,
    MEDICAL_STUDIES,
    TELEMEDICINE_TERMS,
    HEALTH_PROGRAM_TERMS,
    VACCINATION_TERMS,
    PHARMACY_TERMS,
)

GENERIC_POSITIVE_TERMS = set(GENERIC_WORDS) | {
    "municipio", "del municipio", "bot", "bot ai", "asistente virtual", "asistente automático", "ruta automatizada base",
    "mesa", "mesa salud", "mesa tramites", "mesa trámites", "mesa consultas generales",
    "abandona", "abandona la conversacion", "abandona la conversación", "fuera de hora", "sin info",
    "sigo", "siguen", "lado", "cortando", "ruta principal", "ruta principal", "ingresar", "otro", "dni",
    "turno", "turnos", "centro", "centros", "salud", "tramites", "trámites", "estudio", "estudios",
    "resultado", "resultados", "especialidad", "especialidades", "consulta", "consultas"
}

GENERIC_REQUIRED_TERMS = {
    "turno", "turnos", "dni", "salud", "centro", "centros", "estudio", "estudios", "resultado", "resultados",
    "consulta", "consultas", "tramite", "trámite", "tramites", "trámites", "datos", "ingresar", "otro"
}

GENERIC_FLOW_CONTEXT = {
    "bot ai", "abandona la conversacion", "abandona la conversación", "ruta automatizada base", "asistente virtual",
    "sin info", "fuera de hora", "consulta", "consultas", "mesa salud", "mesa tramites", "mesa trámites",
    "mesa consultas generales", "mesa tramites", "mesa trámites"
}

# Overrides de evidencia obligatoria. Si existe un override para el par, se ignoran required_any crudos genéricos.
NAMED_REQUIRED = {
    ("Administración y Trámites", "Portal de Servicios"): ["portal de servicios", "portal_servicios", "portal de servicios", "app de servicios", "aplicacion de servicios"],
    ("Administración y Trámites", "Causas"): ["juzgado de faltas", "descargo", "acta", "multa", "contravencional", "infraccion", "infracción", "causas municipales"],
    ("Salud", "Centros de salud"): HEALTH_CENTERS,
    ("Salud", "Farmacias"): [x for x in PHARMACY_TERMS if norm_text(x) != "de turno"],
    ("Salud", "Estudios médicos"): MEDICAL_STUDIES,
    ("Salud", "Turnos médicos"): MEDICAL_APPOINTMENT_PHRASES,
    ("Salud", "Turnos médicos (obra social)"): ["turno obra social", "turno por obra social", "obra social", "cobertura demo", "cobertura demo", "registro obra social", "validacion obra social", "validación obra social"] + SOCIAL_INSURANCE_TERMS,
    ("Salud", "Telemedicina"): TELEMEDICINE_TERMS,
    ("Salud", "Programas de salud"): HEALTH_PROGRAM_TERMS,
    ("Salud", "Vacunación"): VACCINATION_TERMS,
    ("Animales y Zoonosis", "Vacunación animal"): ["antirrabica", "antirrábica", "vacuna rabia", "vacunacion antirrabica", "vacunación antirrábica", "perro", "gato", "mascota"],
    ("Sostenible", "Poda correctiva"): ["poda", "podar", "poda arbolado", "poda de árbol", "poda de árbol", "ramas", "rama peligrosa", "árbol caido", "árbol caído", "árbol inclinado", "árbol inclinado"],
}

CONFUSOR_OVERRIDES = {
    ("Administración y Trámites", "Portal de Servicios"): ["municipio demo", "soy de municipio demo", "en municipio demo", "municipio de municipio demo"],
    ("Administración y Trámites", "Causas"): ["porque", "por que", "causa de", "por la causa de"],
    ("Salud", "Centros de salud"): ["salud", "mesa salud", "centro", "elegir otro centro"],
    ("Salud", "Farmacias"): ["de turno"],
}

@dataclass
class SemanticContext:
    categoria: str
    subcategoria: str
    is_default: bool = False
    required_any: List[str] = field(default_factory=list)
    required_all: List[str] = field(default_factory=list)
    strong_phrases: List[str] = field(default_factory=list)
    support_phrases: List[str] = field(default_factory=list)
    support_tokens: List[str] = field(default_factory=list)
    positive_triggers: List[str] = field(default_factory=list)
    negative_phrases: List[str] = field(default_factory=list)
    negative_tokens: List[str] = field(default_factory=list)
    confusores: List[str] = field(default_factory=list)
    flow_specific: List[str] = field(default_factory=list)
    grupo_specific: List[str] = field(default_factory=list)
    source_file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _as_list(x: Any) -> List[str]:
    if not x:
        return []
    if isinstance(x, list):
        return [str(i) for i in x if str(i).strip()]
    if isinstance(x, dict):
        out: List[str] = []
        for v in x.values():
            out.extend(_as_list(v))
        return out
    return [str(x)]


def _clean_phrases(items: Iterable[str], *, allow_single_token: bool = False) -> List[str]:
    out: List[str] = []
    for item in items:
        n = norm_text(item)
        if not n:
            continue
        if n in GENERIC_POSITIVE_TERMS and n not in {"portal_servicios", "portal tributario", "inspeccion vehicular", "cobertura demo", "cobertura demo", "certificado discapacidad"}:
            continue
        if not allow_single_token and len(n.split()) < 2:
            continue
        out.append(n)
    return unique_keep_order(out)


def _clean_tokens(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        n = norm_text(item)
        if not n or " " in n:
            continue
        if n in GENERIC_POSITIVE_TERMS and n not in {"portal_servicios", "portal tributario", "inspeccion vehicular", "cobertura demo", "cobertura demo", "certificado discapacidad", "centro de salud", "unidad atencion"}:
            continue
        out.append(n)
    return unique_keep_order(out)


def _clean_required(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        n = norm_text(item)
        if not n:
            continue
        if n in GENERIC_REQUIRED_TERMS:
            continue
        # No required de singleton débil salvo entidades conocidas.
        if len(n.split()) == 1 and n not in {"portal_servicios", "portal tributario", "inspeccion vehicular", "cobertura demo", "cobertura demo", "certificado discapacidad", "centro de salud", "unidad atencion", "hospital", "salita", "farmacia", "farmacias", "poda", "podar", "oncologia", "oncología"}:
            continue
        out.append(n)
    return unique_keep_order(out)


# ----
# Normalización de contextos semánticos.
# Toma JSONs minados o escritos a mano
# y filtra términos demasiado genéricos.
# ----
def sanitize_context(raw: Dict[str, Any], source_file: str = "") -> SemanticContext:
    cat = str(raw.get("categoria") or "").strip()
    sub = str(raw.get("subcategoria") or "").strip()
    is_default = bool(raw.get("is_default_subcategory") or raw.get("default_policy", {}).get("fallback_only") or raw.get("defaults_policy", {}).get("is_default_subcategory"))

    sem_core = raw.get("semantic_core") or {}
    sem_support = raw.get("semantic_support") or {}
    neg = raw.get("negative_semantic") or {}
    hard = raw.get("hard_rules") or {}
    if isinstance(hard, list):
        merged = {"required_any": []}
        for item in hard:
            if isinstance(item, dict):
                merged["required_any"].extend(_as_list(item.get("requires_any")) + _as_list(item.get("required_any")))
        hard = merged

    core_phrases = _clean_phrases(_as_list(sem_core.get("phrases")) + _as_list(raw.get("strong_phrases")))
    core_tokens = _clean_tokens(_as_list(sem_core.get("tokens")))
    support_phrases = _clean_phrases(_as_list(sem_support.get("phrases")))
    support_tokens = _clean_tokens(_as_list(sem_support.get("tokens")))

    named = NAMED_REQUIRED.get((cat, sub), [])
    if named:
        # Lista curada por humano/código: permite singletons discriminativos como pediatra, centro de salud, cobertura demo, portal tributario, poda.
        required = unique_keep_order([norm_text(x) for x in named if norm_text(x)])
    else:
        required = _clean_required(_as_list(raw.get("required_any")) + _as_list(hard.get("required_any")))

    negative_phrases = _clean_phrases(_as_list(neg.get("phrases")) + _as_list(raw.get("negative_phrases")), allow_single_token=False)
    negative_tokens = _clean_tokens(_as_list(neg.get("tokens")) + _as_list(raw.get("negative_tokens")))
    confusores = unique_keep_order([norm_text(x) for x in _as_list(raw.get("confusores")) + CONFUSOR_OVERRIDES.get((cat, sub), []) if norm_text(x)])

    # Defaults no votan positivo: quedan como fallback.
    if is_default:
        required = []
        core_phrases = []
        core_tokens = []
        support_phrases = []
        support_tokens = []

    flow_ctx = raw.get("flow_context") or {}
    flow_specific = _clean_phrases(_as_list(flow_ctx.get("steps")) + _as_list(flow_ctx.get("last_labels")), allow_single_token=False)
    flow_specific = [f for f in flow_specific if f not in GENERIC_FLOW_CONTEXT and "mesa" not in f and "bot" not in f]

    grupo_specific = _clean_phrases(_as_list(raw.get("grupo_context")), allow_single_token=False)
    grupo_specific = [g for g in grupo_specific if "asistente automático" not in g and "consultas" not in g]

    return SemanticContext(
        categoria=cat,
        subcategoria=sub,
        is_default=is_default,
        required_any=required,
        strong_phrases=unique_keep_order(required + core_phrases),
        support_phrases=unique_keep_order(support_phrases),
        support_tokens=unique_keep_order(core_tokens + support_tokens),
        positive_triggers=unique_keep_order(_clean_phrases(_as_list(raw.get("triggers_positivos")), allow_single_token=True)),
        negative_phrases=negative_phrases,
        negative_tokens=negative_tokens,
        confusores=confusores,
        flow_specific=unique_keep_order(flow_specific),
        grupo_specific=unique_keep_order(grupo_specific),
        source_file=source_file,
    )

# ----
# Índice en memoria de contextos.
# Agrupa cada subcategoría por categoría
# para comparar sólo entre hermanos.
# ----
class ContextIndex:
    def __init__(self, contexts: List[SemanticContext]):
        self.contexts = contexts
        self.by_category: Dict[str, List[SemanticContext]] = {}
        for ctx in contexts:
            self.by_category.setdefault(ctx.categoria, []).append(ctx)

    @classmethod
    def from_dir(cls, context_dir: str | Path) -> "ContextIndex":
        path = Path(context_dir)
        contexts: List[SemanticContext] = []
        for p in sorted(path.glob("*.json")):
            if p.name.startswith("context_catalog"):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                ctx = sanitize_context(raw, p.name)
                if ctx.categoria and ctx.subcategoria:
                    contexts.append(ctx)
            except Exception:
                continue
        return cls(contexts)

    def siblings(self, category: str) -> List[SemanticContext]:
        return list(self.by_category.get(category, []))

    def export_sanitized(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for ctx in self.contexts:
            safe = ctx.source_file or (norm_text(ctx.categoria).replace(" ", "_") + "___" + norm_text(ctx.subcategoria).replace(" ", "_") + ".json")
            (out / safe).write_text(json.dumps(ctx.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "context_runtime_index.json").write_text(json.dumps([c.to_dict() for c in self.contexts], ensure_ascii=False, indent=2), encoding="utf-8")
