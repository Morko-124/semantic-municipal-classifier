# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List, Tuple
from .normalizer import contains_phrase, norm_text
from .signal_extractor import SignalBundle


def apply_boundary_blocks(category: str, subcategory: str, signals: SignalBundle) -> List[str]:
    """Bloqueos semánticos duros entre hermanas."""
    text = signals.asunto_norm
    blocks: List[str] = []

    if category == "Administración y Trámites" and subcategory == "Portal de Servicios":
        if "portal_servicios" not in signals.tokens and not contains_phrase(text, "portal de servicios"):
            blocks.append("portal_servicios_requires_named_portal")

    if category == "Administración y Trámites" and subcategory == "Causas":
        evidence = ["causa", "juzgado", "faltas", "descargo", "acta", "multa", "infraccion", "infracción", "contravencional"]
        if not any(e in signals.tokens or contains_phrase(text, e) for e in evidence):
            blocks.append("causas_requires_legal_or_faltas_evidence")

    if category == "Salud" and subcategory == "Centros de salud":
        evidence = ["centro de salud", "salita", "hospital", "clinica", "clínica", "centro de salud", "centros de salud", "unidad sanitaria", "unidad atencion"]
        if not any(e in signals.tokens or contains_phrase(text, norm_text(e)) for e in evidence):
            blocks.append("centros_salud_requires_center_evidence")

    if category == "Salud" and subcategory == "Farmacias":
        if "farmacia" not in signals.tokens and not contains_phrase(text, "farmacia de turno"):
            blocks.append("farmacias_requires_farmacia_evidence")

    if category == "Salud" and subcategory == "Vacunación":
        animal = {"perro", "gato", "mascota", "animal", "rabia", "antirrabica", "antirrábica", "zoonosis"}
        if any(t in animal for t in signals.tokens):
            blocks.append("human_vaccine_blocked_by_animal_context")

    if category == "Animales y Zoonosis" and "Vacunación" in subcategory:
        human = {"covid", "calendario", "antigripal", "embarazada", "niño", "nino", "adulto"}
        if any(t in human for t in signals.tokens):
            blocks.append("animal_vaccine_blocked_by_human_context")

    return blocks
