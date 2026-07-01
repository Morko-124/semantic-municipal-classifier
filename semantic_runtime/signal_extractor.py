# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .normalizer import norm_text, tokenize, ngrams, unique_keep_order, is_pure_noise_text, is_navigation_text
from .health_rules import MEDICAL_SPECIALTIES_STRONG, MEDICAL_STUDY_BASE, HEALTH_CENTER_NAME_TERMS

STANZA_CACHE_VERSION = "stanza_es_tokenize_pos_lemma_v4"

KNOWN_ENTITY_PHRASES = [
    "portal de servicios", "portal de servicios", "app de servicios",
    "farmacia de turno", "farmacias de turno", "guardia farmaceutica", "guardia farmacéutica",
    "centro de salud", "centros de salud", "unidad sanitaria", "medicina nuclear",
    "licencia de conducir", "registro de conducir", "registro obra social", "obra social",
    "poda arbolado", "poda de árbol", "poda de árbol", "vacuna antirrabica", "vacuna antirrábica",
    "vacunacion antirrabica", "vacunación antirrábica", "turno medico", "turno médico", "turnos medicos", "turnos médicos",
    "turno con especialista", "salud resultados", "recibio link", "recibió link", "estudio rechazado",
    "juzgado de faltas", "mesa de entrada", "mesa de entradas", "libreta sanitaria", "firma digital",
    "patente automotor", "libre deuda", "mi poli", "telemedicina", "tele medicina",
    "pediatra", "ginecologo", "ginecólogo", "traumatologo", "traumatólogo", "cardiologo", "cardiólogo",
    "odontologo", "odontólogo", "dermatologo", "dermatólogo", "oftalmologo", "oftalmólogo",
] + list(MEDICAL_SPECIALTIES_STRONG[:80]) + list(MEDICAL_STUDY_BASE[:80]) + list(HEALTH_CENTER_NAME_TERMS[:120])

@dataclass
class SignalBundle:
    asunto_raw: str
    asunto_norm: str
    tokens: List[str]
    lemmas: List[str]
    phrases: List[str]
    entities: List[str]
    is_noise: bool
    is_navigation: bool
    engine: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

# ----
# Cache opcional de NLP.
# Evita recalcular tokens y lemas
# cuando se repiten asuntos.
# ----
class StanzaCache:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.data: Dict[str, Tuple[List[str], List[str]]] = {}
        if self.path and self.path.exists():
            self.load()

    def key(self, text_norm: str) -> str:
        return f"{STANZA_CACHE_VERSION}::{text_norm}"

    def load(self) -> None:
        if not self.path:
            return
        for line in self.path.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                row = json.loads(line)
            except Exception:
                continue
            text_norm = row.get("text_norm") or ""
            if not text_norm:
                continue
            toks = row.get("tokens") or []
            lems = row.get("lemmas") or []
            if isinstance(toks, list) and isinstance(lems, list):
                self.data[self.key(text_norm)] = (toks, lems)

    def get(self, text_norm: str):
        return self.data.get(self.key(text_norm))

    def put(self, text_norm: str, tokens: List[str], lemmas: List[str]) -> None:
        if not self.path or not text_norm:
            return
        k = self.key(text_norm)
        if k in self.data:
            return
        self.data[k] = (tokens, lemmas)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"key": k, "text_norm": text_norm, "tokens": tokens, "lemmas": lemmas, "engine": "stanza_or_regex", "version": STANZA_CACHE_VERSION}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _stanza_tokens_lemmas(text_norm: str) -> Tuple[List[str], List[str], str]:
    # Import lazy para que el sistema funcione aunque Stanza no esté instalado.
    try:
        import stanza  # type: ignore
        # Pipeline simple. En Windows tarda al primer uso; por eso cacheamos.
        if not hasattr(_stanza_tokens_lemmas, "_nlp"):
            setattr(_stanza_tokens_lemmas, "_nlp", stanza.Pipeline("es", processors="tokenize,pos,lemma", verbose=False))
        nlp = getattr(_stanza_tokens_lemmas, "_nlp")
        doc = nlp(text_norm)
        toks, lems = [], []
        for sent in doc.sentences:
            for w in sent.words:
                toks.append(norm_text(w.text))
                lems.append(norm_text(w.lemma or w.text))
        toks = [t for t in toks if t]
        lems = [l for l in lems if l]
        return toks, lems, "stanza"
    except Exception:
        toks = tokenize(text_norm)
        return toks, toks, "regex_fallback"


# ----
# Extractor de señales.
# Convierte el asunto en tokens, lemas,
# ngrams y entidades conocidas.
# ----
def extract_signals(asunto: Any, *, use_stanza: bool = True, cache: StanzaCache | None = None) -> SignalBundle:
    raw = "" if asunto is None else str(asunto)
    text_norm = norm_text(raw)
    if not text_norm:
        return SignalBundle(raw, "", [], [], [], [], True, True, "empty")
    if cache:
        cached = cache.get(text_norm)
    else:
        cached = None
    if use_stanza and cached:
        tokens_, lemmas_ = cached
        engine = "stanza_cache"
    elif use_stanza:
        tokens_, lemmas_, engine = _stanza_tokens_lemmas(text_norm)
        if cache:
            cache.put(text_norm, tokens_, lemmas_)
    else:
        tokens_ = tokenize(text_norm)
        lemmas_ = list(tokens_)
        engine = "regex"
    phrase_source = unique_keep_order(ngrams(tokens_, 2, 5) + ngrams(lemmas_, 2, 5))
    entities = [p for p in KNOWN_ENTITY_PHRASES if norm_text(p) in text_norm]
    return SignalBundle(
        asunto_raw=raw,
        asunto_norm=text_norm,
        tokens=unique_keep_order(tokens_),
        lemmas=unique_keep_order(lemmas_),
        phrases=phrase_source,
        entities=entities,
        is_noise=is_pure_noise_text(text_norm),
        is_navigation=is_navigation_text(text_norm),
        engine=engine,
    )
