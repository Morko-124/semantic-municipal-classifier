# -*- coding: utf-8 -*-
"""Memoria semántica minada desde Asunto.

Objetivo V4.1:
- Usar el master histórico como memoria determinística, no como LLM runtime.
- Separar asunto exacto, triggers de categoría y triggers de subcategoría.
- Evitar que muletillas conversacionales se conviertan en evidencia.
- Permitir que un Asunto específico pise flows genéricos, sin romper Salud/No Específica.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from functools import lru_cache

from .normalizer import (
    GENERIC_WORDS,
    contains_phrase,
    is_pure_noise_text,
    ngrams,
    norm_text,
    tokenize,
    unique_keep_order,
)

try:  # pandas sólo se necesita para construir el índice, no para usarlo en runtime.
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None


DEFAULT_SUBCATEGORY_MARKERS = {
    "vacio", "vacio sin informacion", "vacio sin informacion", "consulta", "consultas",
    "consulta de tramites", "consulta general pp", "consultas generales de educacion",
    "consulta c e", "consulta d r", "consultas c", "consultas s", "consultas t s", "consultas s c",
}

MINING_STOPWORDS = set(GENERIC_WORDS) | {
    "de", "del", "desde", "hasta", "con", "sin", "sobre", "entre", "como", "cómo", "cuando", "cuándo",
    "donde", "dónde", "quien", "quién", "cual", "cuál", "cuales", "cuáles", "hacer", "hace", "hacen",
    "puedo", "podria", "podría", "quisiera", "quiero", "quiere", "queremos", "necesita", "necesitan",
    "tengo", "tenes", "tenés", "tiene", "tienen", "estoy", "esta", "está", "estan", "están", "ando",
    "tema", "info", "informacion", "información", "mail", "telefono", "teléfono", "horario", "atencion", "atención",
    "vecino", "vecina", "zona norte", "zona norte", "municipio demo", "zona este", "zona sur", "zona centro", "zona centro", "zona oeste",
    "municipalidad", "municipal", "municipio", "tramite", "trámite", "tramites", "trámites",
    "reclamo", "reclamar", "solicitud", "solicitar", "pedido", "pedir", "consulta", "consultar",
}

# Frases que describen cómo habla el vecino, no el dominio del reclamo.
BANNED_SUPPORT_PHRASES = {
    "tengo que", "el de", "la de", "los de", "las de", "del municipio", "de la municipalidad",
    "estoy con", "estoy viendo", "estoy tratando", "queria consultar", "quería consultar",
    "quiero consultar", "necesito saber", "saber que", "saber si", "como hago", "cómo hago",
    "como puedo", "cómo puedo", "se hace", "hay horario", "me sirve", "me pueden", "pueden orientar",
    "por favor", "buen dia", "buen día", "buenas tarde", "buenas tardes", "hola buen", "hola queria", "hola quería",
    "hablar de otro tema", "hablar de otro", "de otro tema", "otro tema",
}

# Singletons que pueden ser útiles, pero sólo con pureza fuerte o contexto.
CURATED_SINGLETONS = {
    "calle", "bacheo", "pozo", "pozos", "asfalto", "vereda", "veredas", "luminaria", "luminarias",
    "poste", "poda", "árbol", "árboles", "arbolado", "rama", "ramas", "farmacia", "farmacias",
    "centro de salud", "hospital", "salita", "cobertura demo", "cobertura demo", "certificado discapacidad", "portal tributario", "inspeccion vehicular", "tarjeta transporte", "patente", "patentes",
    "dominio", "inmueble", "inmuebles", "automotor", "rodado", "rodados", "vehiculo", "vehiculos",
}

AMBIGUOUS_SINGLETONS = {
    "turno", "turnos", "datos", "consulta", "consultas", "tramite", "tramites", "trámite", "trámites",
    "informacion", "información", "reclamo", "solicitud", "estado", "alta", "baja", "modificacion", "modificación",
}

# Reglas curadas de asunto: cubren huecos frecuentes del master y actúan con negativos.
CURATED_CATEGORY_RULES: List[Dict[str, Any]] = [
    {
        "category": "Espacio Público",
        "reason": "curated_subject_via_publica",
        "score": 34.0,
        "phrases": [
            "mejora de calle", "mejoras de calle", "mantenimiento de calle", "mantenimiento calles",
            "mantenimiento de calles", "calle de tierra", "calles de tierra", "arreglo de calle",
            "reparacion de calle", "reparación de calle", "bacheo", "bache", "pozo", "pozos",
            "asfalto", "asfaltar", "vereda", "veredas", "via publica", "vía pública", "circulacion",
            "circulación", "cordon cuneta", "cordón cuneta",
        ],
        "negative": ["vehiculo abandonado", "vehículo abandonado", "mal estacionado", "semaforo", "semáforo", "fotomulta", "multa"],
    },
    {
        "category": "Tránsito y Seguridad Vial",
        "reason": "curated_subject_vehicle_street_issue",
        "score": 34.0,
        "phrases": ["vehiculo abandonado", "vehículo abandonado", "auto abandonado", "moto abandonada", "mal estacionado", "vehiculo mal estacionado", "vehículo mal estacionado"],
        "negative": [],
    },
    {
        "category": "Administración y Trámites",
        "reason": "curated_admin_vehicle_by_tramites_flow",
        "score": 42.0,
        "phrases": ["vehiculo", "vehículo", "vehiculos", "vehículos", "rodado", "rodados", "automotor", "auto", "moto", "dominio"],
        "requires_admin_flow": True,
        "negative": ["abandonado", "mal estacionado", "choque", "accidente", "siniestro", "multa", "infraccion", "infracción", "inspeccion vehicular", "semaforo", "semáforo"],
    },
    {
        "category": "Administración y Trámites",
        "reason": "curated_admin_licencias_subject",
        "score": 38.0,
        "phrases": [
            "sacar licencia", "quiero sacar licencia", "necesito sacar licencia", "turno licencia",
            "turno para licencia", "turno para licencia de conducir", "licencia de conducir",
            "registro de conducir", "renovar licencia", "carnet de conducir", "cedula verde", "cédula verde",
            "cedula azul", "cédula azul",
        ],
        "negative": ["licencia medica", "licencia médica", "certificado medico", "certificado médico"],
    },
    {
        "category": "Tránsito y Seguridad Vial",
        "reason": "curated_transito_vtv_subject",
        "score": 38.0,
        "phrases": [
            "inspeccion vehicular", "turno inspeccion vehicular", "turno para inspeccion vehicular", "sacar turno para inspeccion vehicular",
            "inspeccion tecnica vehicular", "inspección técnica vehicular", "inspeccion tecnica", "inspección técnica",
        ],
        "negative": [],
    },
]

CURATED_SUBCATEGORY_RULES: List[Dict[str, Any]] = [
    {
        "category": "Administración y Trámites",
        "subcategory": "ABM (Alta / Baja / Modificación)",
        "reason": "curated_abm_datos",
        "score": 18.0,
        "phrases": [
            "modificar datos", "modificacion de datos", "modificación de datos", "cambio de datos",
            "actualizar datos", "editar datos", "corregir datos", "cambiar datos", "alta baja modificacion",
            "alta baja modificación", "dar de baja", "dar alta", "alta de persona", "baja de persona",
        ],
        "negative": ["turno medico", "turno médico", "obra social", "historia clinica", "historia clínica", "estudio medico", "estudio médico"],
    },
    {
        "category": "Administración y Trámites",
        "subcategory": "Patentes / Inmuebles",
        "reason": "curated_patentes_inmuebles_vehicle_admin",
        "score": 18.0,
        "phrases": [
            "vehiculo", "vehículo", "vehiculos", "vehículos", "rodado", "rodados", "automotor", "auto", "moto",
            "patente", "patentes", "dominio", "inmueble", "inmuebles", "escritura", "titularidad",
            "cambio de titularidad", "libre deuda automotor", "libre deuda inmueble",
        ],
        "negative": ["abandonado", "mal estacionado", "choque", "accidente", "siniestro", "multa", "infraccion", "infracción", "inspeccion vehicular", "semaforo", "semáforo"],
    },
    {
        "category": "Administración y Trámites",
        "subcategory": "Licencias / Cédulas",
        "reason": "curated_licencias_cedulas_subject",
        "score": 22.0,
        "phrases": [
            "sacar licencia", "quiero sacar licencia", "necesito sacar licencia", "turno licencia",
            "turno para licencia", "turno para licencia de conducir", "licencia de conducir",
            "registro de conducir", "renovar licencia", "carnet de conducir", "cedula verde", "cédula verde",
            "cedula azul", "cédula azul",
        ],
        "negative": ["licencia medica", "licencia médica", "certificado medico", "certificado médico"],
    },
    {
        "category": "Tránsito y Seguridad Vial",
        "subcategory": "Inspección vehicular",
        "reason": "curated_vtv_subject",
        "score": 24.0,
        "phrases": [
            "inspeccion vehicular", "turno inspeccion vehicular", "turno para inspeccion vehicular", "sacar turno para inspeccion vehicular",
            "inspeccion tecnica vehicular", "inspección técnica vehicular", "inspeccion tecnica", "inspección técnica",
        ],
        "negative": [],
    },
    {
        "category": "Tránsito y Seguridad Vial",
        "subcategory": "Vehículo abandonado en vía pública",
        "reason": "curated_transito_vehiculo_abandonado",
        "score": 20.0,
        "phrases": ["vehiculo abandonado", "vehículo abandonado", "auto abandonado", "moto abandonada"],
        "negative": ["patente", "patentes", "dominio", "deuda", "titularidad"],
    },
    {
        "category": "Tránsito y Seguridad Vial",
        "subcategory": "Vehículo mal estacionado",
        "reason": "curated_transito_vehiculo_mal_estacionado",
        "score": 20.0,
        "phrases": ["mal estacionado", "vehiculo mal estacionado", "vehículo mal estacionado", "auto mal estacionado", "moto mal estacionada"],
        "negative": ["patente", "patentes", "dominio", "deuda", "titularidad"],
    },
    {
        "category": "Espacio Público",
        "subcategory": "Vía pública (Circulación peatonal y vial)",
        "reason": "curated_via_publica_calle",
        "score": 18.0,
        "phrases": [
            "mejora de calle", "mejoras de calle", "mantenimiento de calle", "mantenimiento calles", "mantenimiento de calles",
            "calle de tierra", "calles de tierra", "arreglo de calle", "reparacion de calle", "reparación de calle",
            "bacheo", "bache", "pozo", "pozos", "asfalto", "asfaltar", "vereda", "veredas", "via publica", "vía pública",
            "circulacion", "circulación", "cordon cuneta", "cordón cuneta",
        ],
        "negative": ["luminaria", "luz", "poste", "árbol", "árbol", "poda", "rama", "basura", "microbasural"],
    },
]


def _is_admin_flow(flow: Any) -> bool:
    f = norm_text(flow)
    return any(x in f for x in ["mesa tramites", "mesa tramites", "mesa consultas generales", "mesa de entradas", "atencion ciudadana"])


def _defaultish_subcategory(sub: str) -> bool:
    n = norm_text(sub)
    if not n:
        return True
    return n in DEFAULT_SUBCATEGORY_MARKERS or "vacio" in n or n.startswith("consulta") or n.startswith("consultas")


def _term_is_bad_norm(n: str) -> bool:
    # n debe venir ya normalizado. Evita miles/millones de norm_text en minería.
    if not n:
        return True
    if n in BANNED_SUPPORT_PHRASES:
        return True
    toks = n.split()
    if not toks:
        return True
    if len(n) < 3:
        return True
    if all(t in MINING_STOPWORDS for t in toks):
        return True
    if len(toks) == 1:
        t = toks[0]
        if t in AMBIGUOUS_SINGLETONS:
            return True
        if t in MINING_STOPWORDS and t not in CURATED_SINGLETONS:
            return True
        if len(t) < 4 and t not in CURATED_SINGLETONS:
            return True
    if any(bp == n or bp in n for bp in BANNED_SUPPORT_PHRASES):
        if not any(t in CURATED_SINGLETONS for t in toks):
            return True
    return False


def _term_is_bad(term: str) -> bool:
    return _term_is_bad_norm(norm_text(term))




SYNTHETIC_ORIGIN_ALIASES = {
    "syntetic", "synthetic", "sintetic", "sintetico", "sintético", "synt", "synth",
    "syntetic_master", "synthetic_master", "sintetico_master",
}
REAL_ORIGIN_ALIASES = {"real", "reales", "real_master", "historico", "histórico", "prod", "productivo"}

GENERIC_EXACT_SUBJECTS = {
    "turno", "turnos", "turno medico", "turno médico", "turnos medicos", "turnos médicos",
    "sacar turno", "sacar un turno", "quiero un turno", "necesito turno", "necesito un turno",
    "agendar turno", "agendar un turno", "pedido de turno", "pedido de turnos", "solicitud de turno",
    "consulta", "consultas", "informacion", "información", "info", "ayuda", "necesito ayuda",
    "hola", "hla", "buen dia", "buen día", "buendia", "buenos dias", "buenos días",
    "buenas", "buenas tarde", "buenas tardes", "buenas noches", "gracias", "ok", "si", "sí", "no",
    "hablar de otro tema", "hablar de otro", "de otro tema", "otro tema", "test assistants", "test assistant", "test de assistants", "test de assistant",
    "menu", "menú", "inicio", "volver", "opciones",
}


# Estos patrones se resuelven por hard-rule de Sistema/Bot, no por subject_memory.
SYSTEM_BOT_RESERVED_SUBJECTS = {
    "test assistants", "test assistant", "test de assistants", "test de assistant",
    "prueba ai", "prueba de ai", "test ai", "test ia", "prueba ia", "prueba de ia",
}

SYNTHETIC_WRAPPER_PREFIXES = (
    "ando ", "viendo ", "sobre ", "mandame ", "mandame sobre ", "contestar ",
    "contestar sobre ", "habla ", "habla sobre ", "opinion sobre ", "opinión sobre ",
    "preciso sobre ", "informando ", "esperando ", "busco sobre ", "pregunto sobre ",
)
SYNTHETIC_WRAPPER_CONTAINS = (
    " arranca", " queda cerca", " pasan data", " me pasan data", " responde sobre ",
    " contestamos ", " informar sobre ", " quiero saber ", " necesito saber ",
)

DOMAIN_OBJECT_TERMS = set(CURATED_SINGLETONS) | {
    # Salud / turnos médicos
    "medico", "medica", "médico", "médica", "clinico", "clinica", "clínico", "clínica",
    "pediatra", "pediatria", "ginecologo", "ginecologa", "ginecólogo", "ginecóloga", "ginecologia",
    "obstetra", "traumatologo", "traumatologa", "traumatólogo", "traumatóloga", "traumatologia",
    "cardiologo", "cardiologa", "cardiólogo", "cardióloga", "cardiologia", "dermatologo", "dermatologa",
    "dermatólogo", "dermatóloga", "dermatologia", "neurologo", "neurologa", "neurólogo", "neuróloga",
    "neurologia", "oftalmologo", "oftalmologa", "oftalmólogo", "oftalmóloga", "odontologo", "odontologa",
    "odontólogo", "odontóloga", "otorrino", "nutricionista", "psicologo", "psicologa", "psicólogo",
    "psicóloga", "psiquiatra", "endocrinologo", "endocrinologa", "endocrinólogo", "endocrinóloga",
    "urologo", "urologa", "urólogo", "uróloga", "gastroenterologo", "gastroenteróloga",
    "reumatologo", "reumatologa", "hematologo", "hematologa", "nefrologo", "nefrologa",
    "neumologo", "neumologa", "infectologo", "infectologa", "oncologo", "oncologa",
    "kinesiologo", "kinesiologa", "fonoaudiologo", "fonoaudiologa",
    # Estudios médicos
    "laboratorio", "analisis", "análisis", "sangre", "orina", "radiografia", "radiografía", "rx",
    "rayos", "ecografia", "ecografía", "ecodoppler", "doppler", "tomografia", "tomografía",
    "resonancia", "mamografia", "mamografía", "electrocardiograma", "ecg", "ergometria", "ergometría",
    "endoscopia", "endoscopía", "colonoscopia", "colonoscopía", "papanicolau", "papanicolaou",
    "biopsia", "densitometria", "densitometría", "audiometria", "audiometría", "espirometria",
    "espirometría", "centellograma", "tac", "rmn",
    # Turnos no salud / exclusiones que igual son entidades específicas
    "licencia", "licencias", "registro", "cedula", "cédula", "dni", "inspeccion vehicular", "verificacion", "verificación",
    "castracion", "castración", "zoonosis", "perro", "gato", "mascota", "animal", "rabia", "antirrabica", "antirrábica",
}

GENERIC_ACTION_TRIGGER_TERMS = {
    "sacar", "para sacar", "quiero sacar", "necesito sacar", "hola quiero sacar",
    "sacar un", "sacar una", "sacar turno", "sacar un turno", "sacar una cita",
    "pedir", "pedir turno", "solicitar", "solicitar turno", "agendar", "agendar turno",
}

NON_HEALTH_OBJECT_PHRASES = {
    "inspeccion vehicular", "turno inspeccion vehicular", "turno para inspeccion vehicular", "inspeccion tecnica", "inspección técnica",
    "inspeccion tecnica vehicular", "inspección técnica vehicular",
    "licencia", "licencias", "licencia de conducir", "turno licencia", "turno para licencia",
    "registro de conducir", "renovar licencia", "carnet de conducir", "cedula", "cédula", "dni",
    "castracion", "castración", "turno castracion", "turno castración", "castrar",
    "zoonosis", "perro", "gato", "mascota", "animal", "rabia", "antirrabica", "antirrábica",
}

HEALTH_OBJECT_PHRASES = {
    "turno medico", "turno médico", "consulta medica", "consulta médica", "medico", "médico", "medica", "médica",
    "doctor", "doctora", "dr", "dra", "especialista",
    "pediatra", "ginecologo", "ginecólogo", "ginecologa", "ginecóloga", "clinico", "clínico",
    "traumatologo", "traumatólogo", "cardiologo", "cardiólogo", "dermatologo", "dermatólogo",
    "odontologo", "odontólogo", "otorrino", "nutricionista", "psicologo", "psicólogo", "psiquiatra",
    "laboratorio", "analisis", "análisis", "radiografia", "radiografía", "rx", "ecografia", "ecografía",
    "centellograma", "tomografia", "tomografía", "resonancia", "mamografia", "mamografía", "ecg",
    "centro de salud", "hospital", "salita", "centro de salud", "unidad atencion", "farmacia de turno", "farmacia",
}


@lru_cache(maxsize=250000)
def _contains_any_phrase_norm(n: str, phrases_tuple: tuple[str, ...]) -> bool:
    return any(p and contains_phrase(n, p) for p in phrases_tuple)


NON_HEALTH_OBJECT_PHRASES_T = tuple(sorted({norm_text(x) for x in NON_HEALTH_OBJECT_PHRASES if norm_text(x)}, key=len, reverse=True))
HEALTH_OBJECT_PHRASES_T = tuple(sorted({norm_text(x) for x in HEALTH_OBJECT_PHRASES if norm_text(x)}, key=len, reverse=True))
GENERIC_ACTION_TRIGGER_TERMS_T = tuple(sorted({norm_text(x) for x in GENERIC_ACTION_TRIGGER_TERMS if norm_text(x)}, key=len, reverse=True))


def _contains_non_health_object_norm(n: str) -> bool:
    return _contains_any_phrase_norm(n, NON_HEALTH_OBJECT_PHRASES_T)


def _contains_health_object_norm(n: str) -> bool:
    return _contains_any_phrase_norm(n, HEALTH_OBJECT_PHRASES_T)


def _is_generic_action_trigger_norm(term: str) -> bool:
    return term in GENERIC_ACTION_TRIGGER_TERMS_T


def _runtime_vote_conflicts_with_subject(category: str, subcategory: str, term: str, subject: str) -> bool:
    """Evita que triggers de acción genérica de SubjectMemory pisen entidades explícitas.

    Ej: "quiero sacar turno para Inspección vehicular" no puede quedar en Salud por el trigger "quiero sacar".
    Ej: "quiero sacar licencia" no puede quedar en Salud / Turnos médicos.
    """
    cat_n = norm_text(category)
    sub_n = norm_text(subcategory)
    term_n = norm_text(term)
    subj_n = norm_text(subject)
    if not subj_n:
        return False

    if cat_n == "salud":
        # Si el asunto trae objeto explícito no-salud y no trae objeto médico real,
        # cualquier voto minado a Salud se ignora.
        if _contains_non_health_object_norm(subj_n) and not _contains_health_object_norm(subj_n):
            return True

        # Los triggers de acción genérica no pueden activar Salud/Turnos Médicos sin objeto médico explícito.
        if _is_generic_action_trigger_norm(term_n) and not _contains_health_object_norm(subj_n):
            return True

        if sub_n == "turnos medicos" and _is_generic_action_trigger_norm(term_n) and not _contains_health_object_norm(subj_n):
            return True

    return False



def _origin_kind(raw: Any) -> str:
    n = norm_text(raw)
    if not n:
        return "real"
    if n in SYNTHETIC_ORIGIN_ALIASES or "synt" in n or "sintet" in n:
        return "synthetic"
    if n in REAL_ORIGIN_ALIASES or n.startswith("real"):
        return "real"
    # Si falta o viene raro, preferimos tratarlo como real para no descartar histórico por metadata mala.
    return "real"


@lru_cache(maxsize=250000)
def _contains_domain_object_norm(n: str) -> bool:
    toks = set(n.split())
    if toks & DOMAIN_OBJECT_TERMS:
        return True
    for rule in CURATED_CATEGORY_RULES + CURATED_SUBCATEGORY_RULES:
        for phrase in rule.get("phrases", []):
            pn = norm_text(phrase)
            if pn and contains_phrase(n, pn):
                return True
    return False


@lru_cache(maxsize=250000)
def _looks_like_synthetic_wrapper_norm(n: str) -> bool:
    if not n:
        return True
    if n.startswith(SYNTHETIC_WRAPPER_PREFIXES):
        return True
    return any(x in n for x in SYNTHETIC_WRAPPER_CONTAINS)


@lru_cache(maxsize=250000)
def _turno_without_specific_object_norm(n: str) -> bool:
    toks = set(n.split())
    if not ("turno" in toks or "turnos" in toks):
        return False
    # farmacia de turno, turno Inspección vehicular, turno licencia, turno castración, turno pediatra, etc.
    if _contains_domain_object_norm(n):
        return False
    return True


@lru_cache(maxsize=250000)
def _unsafe_exact_subject_norm(n: str) -> tuple[bool, str]:
    if not n:
        return True, "empty"
    if is_pure_noise_text(n):
        return True, "pure_noise"
    if n in SYSTEM_BOT_RESERVED_SUBJECTS:
        return True, "reserved_system_bot_hardrule"
    if n in GENERIC_EXACT_SUBJECTS:
        return True, "generic_exact_subject"
    if any(bp == n or bp in n for bp in BANNED_SUPPORT_PHRASES):
        if not _contains_domain_object_norm(n):
            return True, "conversational_phrase_without_domain_object"
    if _looks_like_synthetic_wrapper_norm(n) and not _contains_domain_object_norm(n):
        return True, "synthetic_wrapper_without_domain_object"
    if _turno_without_specific_object_norm(n):
        return True, "turno_without_specific_object"
    toks = n.split()
    if len(toks) <= 2 and all((t in MINING_STOPWORDS or t in AMBIGUOUS_SINGLETONS) for t in toks) and not _contains_domain_object_norm(n):
        return True, "short_generic_subject"
    return False, ""


@lru_cache(maxsize=250000)
def _unsafe_memory_term_norm(n: str) -> tuple[bool, str]:
    if _term_is_bad_norm(n):
        return True, "bad_term"
    if n in SYSTEM_BOT_RESERVED_SUBJECTS:
        return True, "reserved_system_bot_hardrule"
    if n in GENERIC_EXACT_SUBJECTS:
        return True, "generic_term"
    if _looks_like_synthetic_wrapper_norm(n) and not _contains_domain_object_norm(n):
        return True, "synthetic_wrapper_without_domain_object"
    if _turno_without_specific_object_norm(n):
        return True, "turno_without_specific_object"
    return False, ""


def extract_subject_terms(asunto: Any, *, max_ngram: int = 5) -> List[str]:
    toks = tokenize(asunto)
    terms: List[str] = []
    seen = set()
    for t in toks:
        unsafe, _reason = _unsafe_memory_term_norm(t)
        if not unsafe and t not in seen:
            seen.add(t)
            terms.append(t)
    n_tokens = len(toks)
    max_ngram = min(max_ngram, 4)
    for n in range(2, max_ngram + 1):
        for i in range(0, n_tokens - n + 1):
            g = " ".join(toks[i:i+n])
            unsafe, _reason = _unsafe_memory_term_norm(g)
            if not unsafe and g not in seen:
                seen.add(g)
                terms.append(g)
    return terms


def _top_two(counter: Counter) -> Tuple[Tuple[str, int], Tuple[str, int]]:
    items = counter.most_common(2)
    first = items[0] if items else ("", 0)
    second = items[1] if len(items) > 1 else ("", 0)
    return first, second


def _score_from_metrics(base: float, precision: float, count: int, n_tokens: int, gap: int) -> float:
    phrase_bonus = 8.0 if n_tokens >= 2 else 0.0
    count_bonus = min(8.0, math.log1p(max(count, 0)) * 2.0)
    gap_bonus = min(5.0, max(gap, 0) * 0.25)
    return round(base + phrase_bonus + count_bonus + gap_bonus + max(0.0, precision - 0.75) * 20.0, 3)


@dataclass
class SubjectMemoryVote:
    category: str
    subcategory: str = ""
    score: float = 0.0
    source: str = ""
    term: str = ""
    precision: float = 0.0
    count: int = 0
    trace: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----
# Memoria de asuntos.
# Guarda exactos y triggers aprendidos
# desde correcciones auditadas.
# ----
class SubjectMemoryIndex:
    def __init__(self, data: Optional[Dict[str, Any]] = None):
        data = data or {}
        self.version = data.get("version", "subject_memory_v1")
        self.exact_category = data.get("exact_category", {}) or {}
        self.exact_subcategory_by_category = data.get("exact_subcategory_by_category", {}) or {}
        self.category_triggers = data.get("category_triggers", {}) or {}
        self.subcategory_triggers_by_category = data.get("subcategory_triggers_by_category", {}) or {}
        self.metadata = data.get("metadata", {}) or {}

    @classmethod
    def empty(cls) -> "SubjectMemoryIndex":
        return cls({})

    @classmethod
    def load(cls, path: str | Path | None) -> "SubjectMemoryIndex":
        if not path:
            return cls.empty()
        p = Path(path)
        if not p.exists():
            return cls.empty()
        try:
            return cls(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return cls.empty()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "metadata": self.metadata,
            "exact_category": self.exact_category,
            "exact_subcategory_by_category": self.exact_subcategory_by_category,
            "category_triggers": self.category_triggers,
            "subcategory_triggers_by_category": self.subcategory_triggers_by_category,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def _curated_category_votes(self, asunto_norm: str, flow: Any = "") -> List[SubjectMemoryVote]:
        votes: List[SubjectMemoryVote] = []
        if not asunto_norm or is_pure_noise_text(asunto_norm):
            return votes
        for rule in CURATED_CATEGORY_RULES:
            if rule.get("requires_admin_flow") and not _is_admin_flow(flow):
                continue
            negatives = [norm_text(x) for x in rule.get("negative", [])]
            if any(contains_phrase(asunto_norm, n) for n in negatives if n):
                continue
            hits = [p for p in rule.get("phrases", []) if contains_phrase(asunto_norm, norm_text(p))]
            if hits:
                votes.append(SubjectMemoryVote(
                    category=rule["category"],
                    score=float(rule.get("score", 20.0)),
                    source="subject_memory_curated_category",
                    term="|".join(hits[:5]),
                    precision=1.0,
                    count=0,
                    trace=f"{rule.get('reason')}:{'|'.join(hits[:5])}",
                ))
        return votes

# ----
# Votos de categoría por asunto.
# Usa exact match, triggers minados
# y reglas curadas seguras.
# ----
    def category_votes(self, asunto: Any, flow: Any = "", grupo: Any = "") -> List[SubjectMemoryVote]:
        subj = norm_text(asunto)
        if not subj or is_pure_noise_text(subj):
            return []
        votes: List[SubjectMemoryVote] = []
        exact = self.exact_category.get(subj)
        if exact:
            exact_cat = exact.get("category", "")
            if not _runtime_vote_conflicts_with_subject(exact_cat, "", subj, subj):
                votes.append(SubjectMemoryVote(
                    category=exact_cat,
                    score=float(exact.get("score", 42.0)),
                    source="subject_memory_exact_category",
                    term=subj,
                    precision=float(exact.get("precision", 0.0)),
                    count=int(exact.get("count", 0)),
                    trace=f"exact_subject:{subj}:p={exact.get('precision',0):.3f}:n={exact.get('count',0)}",
                ))
        terms = extract_subject_terms(subj)
        for term in terms:
            rule = self.category_triggers.get(term)
            if not rule:
                continue
            # Singletons sólo si son curados o precisión altísima.
            if len(term.split()) == 1 and term not in CURATED_SINGLETONS and float(rule.get("precision", 0)) < 0.92:
                continue
            rule_cat = rule.get("category", "")
            if _runtime_vote_conflicts_with_subject(rule_cat, "", term, subj):
                continue
            votes.append(SubjectMemoryVote(
                category=rule_cat,
                score=float(rule.get("score", 0.0)),
                source="subject_memory_trigger_category",
                term=term,
                precision=float(rule.get("precision", 0.0)),
                count=int(rule.get("count", 0)),
                trace=f"trigger_category:{term}:p={rule.get('precision',0):.3f}:n={rule.get('count',0)}",
            ))
        votes.extend(self._curated_category_votes(subj, flow=flow))
        return [v for v in votes if v.category]

# ----
# Votos de subcategoría por asunto.
# Sólo vota dentro de la categoría resuelta
# para mantener consistencia.
# ----
    def subcategory_votes(self, category: str, asunto: Any, flow: Any = "", grupo: Any = "") -> List[SubjectMemoryVote]:
        subj = norm_text(asunto)
        if not subj or is_pure_noise_text(subj):
            return []
        votes: List[SubjectMemoryVote] = []
        by_subj = self.exact_subcategory_by_category.get(category, {}) or {}
        exact = by_subj.get(subj)
        if exact:
            exact_sub = exact.get("subcategory", "")
            if not _runtime_vote_conflicts_with_subject(category, exact_sub, subj, subj):
                votes.append(SubjectMemoryVote(
                    category=category,
                    subcategory=exact_sub,
                    score=float(exact.get("score", 45.0)),
                    source="subject_memory_exact_subcategory",
                    term=subj,
                    precision=float(exact.get("precision", 0.0)),
                    count=int(exact.get("count", 0)),
                    trace=f"exact_subject_subcategory:{subj}:p={exact.get('precision',0):.3f}:n={exact.get('count',0)}",
                ))
        cat_rules = self.subcategory_triggers_by_category.get(category, {}) or {}
        for term in extract_subject_terms(subj):
            rule = cat_rules.get(term)
            if not rule:
                continue
            if len(term.split()) == 1 and term not in CURATED_SINGLETONS and float(rule.get("precision", 0)) < 0.92:
                continue
            rule_sub = rule.get("subcategory", "")
            if _runtime_vote_conflicts_with_subject(category, rule_sub, term, subj):
                continue
            votes.append(SubjectMemoryVote(
                category=category,
                subcategory=rule_sub,
                score=float(rule.get("score", 0.0)),
                source="subject_memory_trigger_subcategory",
                term=term,
                precision=float(rule.get("precision", 0.0)),
                count=int(rule.get("count", 0)),
                trace=f"trigger_subcategory:{term}:p={rule.get('precision',0):.3f}:n={rule.get('count',0)}",
            ))
        # Reglas curadas por categoría: se aplican después del minado y con negativos.
        for rule in CURATED_SUBCATEGORY_RULES:
            if rule.get("category") != category:
                continue
            negatives = [norm_text(x) for x in rule.get("negative", [])]
            if any(contains_phrase(subj, n) for n in negatives if n):
                continue
            hits = [p for p in rule.get("phrases", []) if contains_phrase(subj, norm_text(p))]
            if hits:
                votes.append(SubjectMemoryVote(
                    category=category,
                    subcategory=rule["subcategory"],
                    score=float(rule.get("score", 18.0)),
                    source="subject_memory_curated_subcategory",
                    term="|".join(hits[:5]),
                    precision=1.0,
                    count=0,
                    trace=f"{rule.get('reason')}:{'|'.join(hits[:5])}",
                ))
        return [v for v in votes if v.category and v.subcategory]

    @classmethod
# ----
# Construcción desde master.
# Pensado para entorno privado:
# no publicar masters ni salidas reales.
# ----
    def build_from_master(
        cls,
        master_path: str | Path,
        *,
        min_exact_count: int = 30,
        min_real_exact_count: int = 30,
        min_exact_category_precision: float = 0.82,
        min_exact_subcategory_precision: float = 0.80,
        min_trigger_count: int = 12,
        min_real_trigger_count: int = 8,
        min_category_trigger_precision: float = 0.82,
        min_subcategory_trigger_precision: float = 0.78,
        min_gap: int = 3,
        min_synthetic_backoff_count: int = 40,
        synthetic_backoff_precision: float = 0.94,
    ) -> Tuple["SubjectMemoryIndex", Dict[str, List[Dict[str, Any]]]]:
        """Construye subject memory segura desde master.

        Política V4.3.2:
        - data_origin=real manda.
        - data_origin=syntetic/synthetic acompaña, pero no crea reglas ambiguas.
        - Exact rules genéricas quedan rechazadas para que las resuelva PKL/flow/default.
        - Reglas con poco real sólo entran si son específicas y no contradicen la evidencia real.
        """
        if pd is None:
            raise RuntimeError("pandas no está disponible para construir SubjectMemoryIndex")

        wanted_cols = {"Asunto", "categoria_final", "subcategoria_final", "data_origin"}
        df = pd.read_csv(master_path, dtype=str, encoding_errors="ignore", usecols=lambda c: c in wanted_cols)
        required = {"Asunto", "categoria_final", "subcategoria_final"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Faltan columnas en master para subject memory: {sorted(missing)}")
        if "data_origin" not in df.columns:
            df["data_origin"] = "real"

        exact_counts: Dict[str, Counter] = defaultdict(Counter)
        exact_counts_real: Dict[str, Counter] = defaultdict(Counter)
        exact_counts_synth: Dict[str, Counter] = defaultdict(Counter)
        exact_cat_sub_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        exact_cat_sub_counts_real: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        exact_cat_sub_counts_synth: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

        term_counts = Counter()
        term_counts_real = Counter()
        term_counts_synth = Counter()
        term_cat_counts: Dict[str, Counter] = defaultdict(Counter)
        term_cat_counts_real: Dict[str, Counter] = defaultdict(Counter)
        term_cat_counts_synth: Dict[str, Counter] = defaultdict(Counter)
        term_cat_sub_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        term_cat_sub_counts_real: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        term_cat_sub_counts_synth: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

        usable_rows = 0
        usable_real_rows = 0
        usable_synthetic_rows = 0
        term_cache: Dict[str, Tuple[bool, Tuple[str, ...]]] = {}
        grouped_rows: Counter = Counter()

        for asunto_raw, cat_raw, sub_raw, origin_raw in df[["Asunto", "categoria_final", "subcategoria_final", "data_origin"]].itertuples(index=False, name=None):
            asunto = norm_text(asunto_raw)
            cat = str(cat_raw or "").strip()
            sub = str(sub_raw or "").strip()
            origin = _origin_kind(origin_raw)
            if asunto and cat and sub:
                grouped_rows[(asunto, cat, sub, origin)] += 1

        for (asunto, cat, sub, origin), row_count in grouped_rows.items():
            cached = term_cache.get(asunto)
            if cached is None:
                is_noise = is_pure_noise_text(asunto)
                terms_tuple = tuple(extract_subject_terms(asunto, max_ngram=4)) if not is_noise else tuple()
                cached = (is_noise, terms_tuple)
                term_cache[asunto] = cached
            is_noise, terms_tuple = cached
            if is_noise:
                continue
            row_count = int(row_count)
            usable_rows += row_count
            if origin == "synthetic":
                usable_synthetic_rows += row_count
            else:
                usable_real_rows += row_count

            pair = f"{cat}|{sub}"
            exact_counts[asunto][pair] += row_count
            exact_cat_sub_counts[(asunto, cat)][sub] += row_count
            if origin == "synthetic":
                exact_counts_synth[asunto][pair] += row_count
                exact_cat_sub_counts_synth[(asunto, cat)][sub] += row_count
            else:
                exact_counts_real[asunto][pair] += row_count
                exact_cat_sub_counts_real[(asunto, cat)][sub] += row_count

            for term in terms_tuple:
                term_counts[term] += row_count
                term_cat_counts[term][cat] += row_count
                term_cat_sub_counts[(term, cat)][sub] += row_count
                if origin == "synthetic":
                    term_counts_synth[term] += row_count
                    term_cat_counts_synth[term][cat] += row_count
                    term_cat_sub_counts_synth[(term, cat)][sub] += row_count
                else:
                    term_counts_real[term] += row_count
                    term_cat_counts_real[term][cat] += row_count
                    term_cat_sub_counts_real[(term, cat)][sub] += row_count

        exact_category: Dict[str, Dict[str, Any]] = {}
        exact_subcategory_by_category: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        audit_exact: List[Dict[str, Any]] = []
        rejected_exact: List[Dict[str, Any]] = []

        def choose_counter_for_exact(subj: str, real_counter: Counter, all_counter: Counter) -> Tuple[Optional[Counter], str, str]:
            unsafe, reason = _unsafe_exact_subject_norm(subj)
            if unsafe:
                return None, "rejected", reason
            real_total = sum(real_counter.values())
            all_total = sum(all_counter.values())
            if real_total >= min_real_exact_count:
                return real_counter, "real_primary", ""
            if all_total < min_exact_count:
                return None, "rejected", "below_min_exact_count"
            # Backoff mixto: exige al menos alguna evidencia real y que no contradiga al sintético.
            if real_total > 0:
                (real_top, _real_top_cnt), _ = _top_two(real_counter)
                (all_top, _all_top_cnt), _ = _top_two(all_counter)
                if real_top and all_top and real_top == all_top:
                    return all_counter, "mixed_real_synthetic_backoff", ""
                return None, "rejected", "synthetic_conflicts_with_real"
            # Backoff sintético puro sólo para asuntos con entidad de dominio, no wrappers.
            if all_total >= min_synthetic_backoff_count and _contains_domain_object_norm(subj) and not _looks_like_synthetic_wrapper_norm(subj):
                return all_counter, "synthetic_backoff_domain_only", ""
            return None, "rejected", "no_real_support_for_exact"

        for subj, counts_all in exact_counts.items():
            counts_real = exact_counts_real.get(subj, Counter())
            counts_synth = exact_counts_synth.get(subj, Counter())
            chosen, mode, reject_reason = choose_counter_for_exact(subj, counts_real, counts_all)
            total_all = sum(counts_all.values())
            total_real = sum(counts_real.values())
            total_synth = sum(counts_synth.values())
            if chosen is None:
                rejected_exact.append({"subject": subj, "scope": "category", "reason": reject_reason, "count": total_all, "real_count": total_real, "synthetic_count": total_synth})
                continue
            chosen_total = sum(chosen.values())
            cat_counter = Counter()
            for pair, cnt in chosen.items():
                cat, _sub = pair.split("|", 1)
                cat_counter[cat] += cnt
            (top_cat, top_cat_cnt), (_second_cat, second_cat_cnt) = _top_two(cat_counter)
            cat_precision = top_cat_cnt / max(chosen_total, 1)
            required_precision = min_exact_category_precision if mode == "real_primary" else max(synthetic_backoff_precision, min_exact_category_precision)
            if chosen_total >= min_exact_count and cat_precision >= required_precision and (top_cat_cnt - second_cat_cnt) >= min_gap and top_cat != "No Específica":
                exact_category[subj] = {
                    "category": top_cat,
                    "count": total_all,
                    "real_count": total_real,
                    "synthetic_count": total_synth,
                    "top_count": top_cat_cnt,
                    "second_count": second_cat_cnt,
                    "precision": round(cat_precision, 6),
                    "origin_mode": mode,
                    "score": _score_from_metrics(32.0, cat_precision, top_cat_cnt, len(subj.split()), top_cat_cnt - second_cat_cnt),
                }
                audit_exact.append({"subject": subj, "scope": "category", "winner": top_cat, "count": total_all, "real_count": total_real, "synthetic_count": total_synth, "winner_count": top_cat_cnt, "second_count": second_cat_cnt, "precision": cat_precision, "origin_mode": mode})
            else:
                rejected_exact.append({"subject": subj, "scope": "category", "reason": "below_precision_or_gap", "winner": top_cat, "count": total_all, "real_count": total_real, "synthetic_count": total_synth, "winner_count": top_cat_cnt, "second_count": second_cat_cnt, "precision": cat_precision, "origin_mode": mode})

        for (subj, cat), counts_all in exact_cat_sub_counts.items():
            counts_real = exact_cat_sub_counts_real.get((subj, cat), Counter())
            counts_synth = exact_cat_sub_counts_synth.get((subj, cat), Counter())
            chosen, mode, reject_reason = choose_counter_for_exact(subj, counts_real, counts_all)
            total_all = sum(counts_all.values())
            total_real = sum(counts_real.values())
            total_synth = sum(counts_synth.values())
            if chosen is None:
                rejected_exact.append({"subject": subj, "scope": f"subcategory::{cat}", "reason": reject_reason, "count": total_all, "real_count": total_real, "synthetic_count": total_synth})
                continue
            chosen_total = sum(chosen.values())
            (top_sub, top_sub_cnt), (_second_sub, second_sub_cnt) = _top_two(chosen)
            precision = top_sub_cnt / max(chosen_total, 1)
            required_precision = min_exact_subcategory_precision if mode == "real_primary" else max(synthetic_backoff_precision, min_exact_subcategory_precision)
            if _defaultish_subcategory(top_sub):
                rejected_exact.append({"subject": subj, "scope": f"subcategory::{cat}", "reason": "defaultish_subcategory", "winner": top_sub, "count": total_all, "real_count": total_real, "synthetic_count": total_synth})
                continue
            if chosen_total >= min_exact_count and precision >= required_precision and (top_sub_cnt - second_sub_cnt) >= min_gap:
                exact_subcategory_by_category[cat][subj] = {
                    "subcategory": top_sub,
                    "count": total_all,
                    "real_count": total_real,
                    "synthetic_count": total_synth,
                    "top_count": top_sub_cnt,
                    "second_count": second_sub_cnt,
                    "precision": round(precision, 6),
                    "origin_mode": mode,
                    "score": _score_from_metrics(34.0, precision, top_sub_cnt, len(subj.split()), top_sub_cnt - second_sub_cnt),
                }
                audit_exact.append({"subject": subj, "scope": f"subcategory::{cat}", "winner": top_sub, "count": total_all, "real_count": total_real, "synthetic_count": total_synth, "winner_count": top_sub_cnt, "second_count": second_sub_cnt, "precision": precision, "origin_mode": mode})
            else:
                rejected_exact.append({"subject": subj, "scope": f"subcategory::{cat}", "reason": "below_precision_or_gap", "winner": top_sub, "count": total_all, "real_count": total_real, "synthetic_count": total_synth, "winner_count": top_sub_cnt, "second_count": second_sub_cnt, "precision": precision, "origin_mode": mode})

        category_triggers: Dict[str, Dict[str, Any]] = {}
        subcategory_triggers_by_category: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        audit_triggers: List[Dict[str, Any]] = []
        rejected_triggers: List[Dict[str, Any]] = []

        def choose_counter_for_trigger(term: str, real_total: int, all_total: int, real_counter: Counter, all_counter: Counter) -> Tuple[Optional[Counter], str, str]:
            unsafe, reason = _unsafe_memory_term_norm(term)
            if unsafe:
                return None, "rejected", reason
            if real_total >= min_real_trigger_count:
                return real_counter, "real_primary", ""
            if all_total < min_trigger_count:
                return None, "rejected", "below_min_trigger_count"
            if real_total > 0:
                (real_top, _), _s1 = _top_two(real_counter)
                (all_top, _), _s2 = _top_two(all_counter)
                if real_top and all_top and real_top == all_top:
                    return all_counter, "mixed_real_synthetic_backoff", ""
                return None, "rejected", "synthetic_conflicts_with_real"
            if all_total >= min_synthetic_backoff_count and len(term.split()) >= 2 and _contains_domain_object_norm(term) and not _looks_like_synthetic_wrapper_norm(term):
                return all_counter, "synthetic_backoff_domain_only", ""
            return None, "rejected", "no_real_support_for_trigger"

        for term, total_all in term_counts.items():
            total_real = int(term_counts_real.get(term, 0))
            total_synth = int(term_counts_synth.get(term, 0))
            chosen_cat_counter, mode, reject_reason = choose_counter_for_trigger(term, total_real, int(total_all), term_cat_counts_real.get(term, Counter()), term_cat_counts.get(term, Counter()))
            if chosen_cat_counter is None:
                rejected_triggers.append({"term": term, "scope": "category", "reason": reject_reason, "count": int(total_all), "real_count": total_real, "synthetic_count": total_synth})
            else:
                chosen_total = sum(chosen_cat_counter.values())
                (top_cat, top_cat_cnt), (_second_cat, second_cat_cnt) = _top_two(chosen_cat_counter)
                cat_precision = top_cat_cnt / max(chosen_total, 1)
                n_tokens = len(term.split())
                singleton_ok = n_tokens >= 2 or term in CURATED_SINGLETONS or cat_precision >= 0.95
                required_precision = min_category_trigger_precision if mode == "real_primary" else max(synthetic_backoff_precision, min_category_trigger_precision)
                if top_cat != "No Específica" and singleton_ok and cat_precision >= required_precision and (top_cat_cnt - second_cat_cnt) >= min_gap:
                    category_triggers[term] = {
                        "category": top_cat,
                        "count": int(total_all),
                        "real_count": total_real,
                        "synthetic_count": total_synth,
                        "top_count": top_cat_cnt,
                        "second_count": second_cat_cnt,
                        "precision": round(cat_precision, 6),
                        "origin_mode": mode,
                        "score": _score_from_metrics(14.0, cat_precision, top_cat_cnt, n_tokens, top_cat_cnt - second_cat_cnt),
                    }
                    audit_triggers.append({"term": term, "scope": "category", "winner": top_cat, "count": int(total_all), "real_count": total_real, "synthetic_count": total_synth, "winner_count": top_cat_cnt, "second_count": second_cat_cnt, "precision": cat_precision, "origin_mode": mode})
                else:
                    rejected_triggers.append({"term": term, "scope": "category", "reason": "below_precision_gap_or_singleton", "winner": top_cat, "count": int(total_all), "real_count": total_real, "synthetic_count": total_synth, "winner_count": top_cat_cnt, "second_count": second_cat_cnt, "precision": cat_precision, "origin_mode": mode})

            # Subcategoría por cada categoría: elección separada, siempre contrastando dentro de siblings.
            for cat, cat_term_count_all in term_cat_counts[term].items():
                cat_term_count_real = int(term_cat_counts_real.get(term, Counter()).get(cat, 0))
                sub_counter_real = term_cat_sub_counts_real.get((term, cat), Counter())
                sub_counter_all = term_cat_sub_counts.get((term, cat), Counter())
                chosen_sub_counter, sub_mode, sub_reject_reason = choose_counter_for_trigger(term, cat_term_count_real, int(cat_term_count_all), sub_counter_real, sub_counter_all)
                if chosen_sub_counter is None:
                    rejected_triggers.append({"term": term, "scope": f"subcategory::{cat}", "reason": sub_reject_reason, "count": int(cat_term_count_all), "real_count": cat_term_count_real, "synthetic_count": int(term_cat_counts_synth.get(term, Counter()).get(cat, 0))})
                    continue
                chosen_sub_total = sum(chosen_sub_counter.values())
                (top_sub, top_sub_cnt), (_second_sub, second_sub_cnt) = _top_two(chosen_sub_counter)
                precision = top_sub_cnt / max(chosen_sub_total, 1)
                n_tokens = len(term.split())
                singleton_ok = n_tokens >= 2 or term in CURATED_SINGLETONS or precision >= 0.95
                required_precision = min_subcategory_trigger_precision if sub_mode == "real_primary" else max(synthetic_backoff_precision, min_subcategory_trigger_precision)
                if _defaultish_subcategory(top_sub):
                    rejected_triggers.append({"term": term, "scope": f"subcategory::{cat}", "reason": "defaultish_subcategory", "winner": top_sub, "count": int(cat_term_count_all), "real_count": cat_term_count_real, "synthetic_count": int(term_cat_counts_synth.get(term, Counter()).get(cat, 0)), "precision": precision})
                    continue
                if singleton_ok and precision >= required_precision and (top_sub_cnt - second_sub_cnt) >= min_gap:
                    subcategory_triggers_by_category[cat][term] = {
                        "subcategory": top_sub,
                        "count": int(cat_term_count_all),
                        "real_count": cat_term_count_real,
                        "synthetic_count": int(term_cat_counts_synth.get(term, Counter()).get(cat, 0)),
                        "top_count": top_sub_cnt,
                        "second_count": second_sub_cnt,
                        "precision": round(precision, 6),
                        "origin_mode": sub_mode,
                        "score": _score_from_metrics(10.0, precision, top_sub_cnt, n_tokens, top_sub_cnt - second_sub_cnt),
                    }
                    audit_triggers.append({"term": term, "scope": f"subcategory::{cat}", "winner": top_sub, "count": int(cat_term_count_all), "real_count": cat_term_count_real, "synthetic_count": int(term_cat_counts_synth.get(term, Counter()).get(cat, 0)), "winner_count": top_sub_cnt, "second_count": second_sub_cnt, "precision": precision, "origin_mode": sub_mode})
                else:
                    rejected_triggers.append({"term": term, "scope": f"subcategory::{cat}", "reason": "below_precision_gap_or_singleton", "winner": top_sub, "count": int(cat_term_count_all), "real_count": cat_term_count_real, "synthetic_count": int(term_cat_counts_synth.get(term, Counter()).get(cat, 0)), "winner_count": top_sub_cnt, "second_count": second_sub_cnt, "precision": precision, "origin_mode": sub_mode})

        data = {
            "version": "subject_memory_v4_3_3_safe_real_primary",
            "metadata": {
                "source_master": str(master_path),
                "usable_rows": usable_rows,
                "usable_real_rows": usable_real_rows,
                "usable_synthetic_rows": usable_synthetic_rows,
                "exact_category_rules": len(exact_category),
                "exact_subcategory_rules": sum(len(v) for v in exact_subcategory_by_category.values()),
                "category_triggers": len(category_triggers),
                "subcategory_triggers": sum(len(v) for v in subcategory_triggers_by_category.values()),
                "min_exact_count": min_exact_count,
                "min_real_exact_count": min_real_exact_count,
                "min_trigger_count": min_trigger_count,
                "min_real_trigger_count": min_real_trigger_count,
                "min_synthetic_backoff_count": min_synthetic_backoff_count,
                "synthetic_backoff_precision": synthetic_backoff_precision,
                "policy": "real_primary_synthetic_backoff_ambiguous_safe_v4_3_3",
                "rejected_exact_rules": len(rejected_exact),
                "rejected_trigger_rules": len(rejected_triggers),
            },
            "exact_category": exact_category,
            "exact_subcategory_by_category": dict(exact_subcategory_by_category),
            "category_triggers": category_triggers,
            "subcategory_triggers_by_category": dict(subcategory_triggers_by_category),
        }
        audit = {"exact": audit_exact, "triggers": audit_triggers, "rejected_exact": rejected_exact, "rejected_triggers": rejected_triggers}
        return cls(data), audit
