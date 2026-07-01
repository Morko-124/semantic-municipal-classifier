# -*- coding: utf-8 -*-
"""Normalización común para el etiquetador V4.

Regla madre:
- No mezclar Asunto, Grupo, Tipo y Flow en un único texto para subcategoría.
- Cada fuente se normaliza y se pondera por separado.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, List, Sequence, Any

_WORD_RE = re.compile(r"[a-z0-9áéíóúñü]+", re.IGNORECASE)
_SPLIT_FLOW_RE = re.compile(r"\s+-\s+|\s+→\s+|\s*>\s*|\s*\|\|\s*|\s*/\s*>")

GENERIC_WORDS = {
    "a", "al", "algo", "aca", "acá", "ahi", "ahí", "buen", "buena", "buenas", "buenos", "dia", "día",
    "che", "consulta", "consultar", "duda", "el", "en", "es", "estoy", "esta", "está", "este", "esto",
    "favor", "asistente virtual", "gracias", "hola", "la", "las", "le", "les", "lo", "los", "me", "mejor", "mi", "municipio",
    "necesito", "no", "para", "perdon", "perdón", "por", "porque", "pueden", "que", "qué", "queria", "quería",
    "saber", "se", "sé", "si", "sin", "soy", "tengo", "tienen", "un", "una", "y", "ya"
}

PURE_NOISE_PHRASES = {
    "", "hola", "hola asistente virtual", "buen dia", "buen día", "buenas", "buenas tardes", "hola buen dia",
    "hola buen día", "hola que tal", "menu", "menú", "consulta", "consultas", "gracias", "ok", "dale",
    "ingresar otro dni", "otro dni", "ingresar dni", "dni", "intentar nuevamente"
}

NAVIGATION_TERMS = {
    "bot ai", "asistente automático", "ruta automatizada base", "abandona", "abandona la conversacion",
    "abandona la conversación", "asistente virtual sin info", "sin info", "fuera de hora", "menu", "menú",
    "consulta", "consultas", "mesa consultas generales", "atencion ciudadana", "atención ciudadana"
}

BOT_GENERIC_FLOW_TERMS = {
    "bot ai", "bot", "asistente virtual", "asistente automático", "ruta automatizada base", "abandona la conversacion",
    "abandona la conversación", "sin info", "asistente virtual sin info", "consulta", "consultas", "fuera de hora",
    "error ia", "atencion ciudadana", "atención ciudadana", "mesa consultas generales"
}


@lru_cache(maxsize=300000)
def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if value != value:  # NaN
            return ""
    except Exception:
        pass
    return str(value)


@lru_cache(maxsize=500000)
def _norm_text_cached(raw: str, keep_accents: bool = False) -> str:
    s = (raw or "").strip().lower()
    s = s.replace("🔹", " ").replace("•", " ").replace("_", " ")
    s = re.sub(r"https?://\S+", " url ", s)
    s = re.sub(r"\b\d{2,}\b", lambda m: f" {m.group(0)} ", s)
    if not keep_accents:
        s = strip_accents(s)
    s = re.sub(r"[^a-z0-9áéíóúñü]+", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_text(text: Any, *, keep_accents: bool = False) -> str:
    # Runtime hotspot: esta función se llama miles de veces por fila contra listas curadas/JSONs.
    # Cachear por string evita renormalizar diccionarios estáticos y asuntos repetidos del master.
    return _norm_text_cached(safe_str(text), bool(keep_accents))


def tokenize(text: Any) -> List[str]:
    return _WORD_RE.findall(norm_text(text, keep_accents=False))


def ngrams(tokens: Sequence[str], min_n: int = 2, max_n: int = 5) -> List[str]:
    out: List[str] = []
    n_tokens = len(tokens)
    for n in range(min_n, max_n + 1):
        for i in range(0, n_tokens - n + 1):
            gram = " ".join(tokens[i:i+n])
            out.append(gram)
    return out


def split_flow(flow: Any) -> List[str]:
    if isinstance(flow, (list, tuple)):
        raw = [safe_str(x) for x in flow]
    else:
        raw = _SPLIT_FLOW_RE.split(safe_str(flow))
    steps = []
    for step in raw:
        clean = re.sub(r"\s+", " ", safe_str(step)).strip()
        if clean:
            steps.append(clean)
    return steps


def normalized_flow_steps(flow: Any) -> List[str]:
    return [norm_text(x) for x in split_flow(flow) if norm_text(x)]


def is_generic_flow_step(step: Any) -> bool:
    s = norm_text(step)
    return not s or s in BOT_GENERIC_FLOW_TERMS or any(t in s for t in BOT_GENERIC_FLOW_TERMS)


def is_navigation_text(text: Any) -> bool:
    s = norm_text(text)
    if s in PURE_NOISE_PHRASES:
        return True
    # Matching con frontera: evita falsos positivos como "abandonado" por "abandona".
    for t in NAVIGATION_TERMS:
        tn = norm_text(t)
        if tn == s:
            return True
        if tn and re.search(rf"(?<![a-z0-9]){re.escape(tn)}(?![a-z0-9])", s):
            return True
    return False


def is_pure_noise_text(text: Any) -> bool:
    s = norm_text(text)
    if s in PURE_NOISE_PHRASES:
        return True
    toks = [t for t in tokenize(s) if t not in GENERIC_WORDS]
    # Un único token conversacional o navegación no alcanza para subcategorizar.
    return len(toks) == 0


def contains_phrase(text_norm: str, phrase_norm: str) -> bool:
    """Match de frase sobre texto ya normalizado.

    Antes compilaba un regex por llamada. En producción eso era el cuello de botella
    principal: decenas de miles de compilaciones regex por pocas filas. Como `norm_text`
    deja sólo tokens alfanuméricos separados por espacio, el matching con padding de
    espacios conserva frontera de palabra y evita falsos positivos como
    "abandona" dentro de "abandonado".
    """
    if not phrase_norm:
        return False
    text_norm = safe_str(text_norm).strip()
    phrase_norm = safe_str(phrase_norm).strip()
    if not text_norm or not phrase_norm:
        return False
    return f" {phrase_norm} " in f" {text_norm} "


def unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        item = safe_str(item).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out
