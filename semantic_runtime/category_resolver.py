# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

from .config import RuntimeConfig
from .flow_domain_rules import classify_flow_domains
from .health_rules import (
    MEDICAL_APPOINTMENT_PHRASES,
    SOCIAL_INSURANCE_TERMS,
    HEALTH_CENTERS,
    MEDICAL_STUDIES,
    TELEMEDICINE_TERMS,
    HEALTH_PROGRAM_TERMS,
    VACCINATION_TERMS,
    PHARMACY_TERMS,
    AMBIGUOUS_HEALTH_SINGLETONS,
    detect_health_subject,
)
from .normalizer import norm_text, tokenize, contains_phrase, is_pure_noise_text, is_navigation_text
from .taxonomy_service import TaxonomyService
from .tipo_direct_resolver import TipoDirectResolver
from .subject_memory import SubjectMemoryIndex

@dataclass
class CategoryDecision:
    categoria: str
    score: float
    source: str
    candidates: List[Dict[str, Any]]
    flags: List[str]

    def to_dict(self):
        return asdict(self)


def _norm_list(items: List[str]) -> List[str]:
    out = []
    seen = set()
    for item in items:
        n = norm_text(item)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _match_any_phrase(text_norm: str, phrases: List[str]) -> List[str]:
    hits = []
    for raw in phrases:
        p = norm_text(raw)
        if not p:
            continue
        # Palabra/frase con frontera. Evita que "causa" matchee cualquier cosa rara.
        if contains_phrase(text_norm, p):
            hits.append(raw)
    return hits


# Hard triggers de asunto: pueden ganarle al flow genérico.
# No son tokens genéricos: se exige objeto/contexto cuando corresponde.
SUBJECT_CATEGORY_RULES: List[Tuple[str, str, List[str]]] = [
    ("Salud", "subject_health_medical_appointment", MEDICAL_APPOINTMENT_PHRASES),
    ("Salud", "subject_health_social_insurance", SOCIAL_INSURANCE_TERMS),
    ("Salud", "subject_health_centers", HEALTH_CENTERS),
    ("Salud", "subject_health_studies", MEDICAL_STUDIES),
    ("Salud", "subject_health_telemedicine", TELEMEDICINE_TERMS),
    ("Salud", "subject_health_programs", HEALTH_PROGRAM_TERMS),
    ("Salud", "subject_health_vaccination", VACCINATION_TERMS),
    ("Salud", "subject_health_pharmacy", PHARMACY_TERMS),

    ("Animales y Zoonosis", "subject_zoonosis", [
        "vacuna antirrabica", "vacuna antirrábica", "vacunacion antirrabica", "vacunación antirrábica",
        "antirrabica", "antirrábica", "castracion", "castración", "castrar", "turno castracion", "turno castración",
        "perro", "perros", "gato", "gatos", "mascota", "mascotas", "zoonosis", "rabia",
    ]),
    ("Sostenible", "subject_sostenible_poda", [
        "poda", "podar", "poda arbolado", "poda de árbol", "poda de árbol", "árbol caido", "árbol caído",
        "árbol inclinado", "árbol inclinado", "rama peligrosa", "ramas", "arbolado", "solicitar poda",
    ]),
    ("Centro Territorial", "subject_ugc_poda_fallback", [
        "poda", "podar", "poda arbolado", "poda de árbol", "poda de árbol", "árbol caido", "árbol caído",
        "árbol inclinado", "árbol inclinado", "rama peligrosa", "ramas", "arbolado", "solicitar poda",
    ]),
    ("Administración y Trámites", "subject_admin_portalciudadano", ["portal de servicios", "portal de servicios", "app de servicios", "aplicacion de servicios", "aplicación de servicios"]),
    ("Administración y Trámites", "subject_admin_license", [
        "licencia de conducir", "registro de conducir", "renovar licencia", "turno licencia", "turno registro", "carnet de conducir",
        "turno para licencia", "turno para licencia de conducir", "sacar licencia", "quiero sacar licencia", "necesito sacar licencia",
        "cedula verde", "cédula verde", "cedula azul", "cédula azul",
    ]),
    ("Administración y Trámites", "subject_admin_civil", ["registro civil", "casamiento", "matrimonio", "union convivencial", "unión convivencial"]),
    ("Tributario", "subject_tributario", ["portal tributario", "impuesto", "impuestos", "tasa municipal", "patente automotor", "rodado", "rodados", "tasa urbana", "deuda tributaria"]),
    ("Infracciones", "subject_infracciones", ["infraccion", "infracción", "infracciones", "multa", "acta", "descargo", "contravencional", "juzgado de faltas"]),
    ("Mesa de Entradas", "subject_mesa_entradas", ["mesa de entrada", "mesa de entradas", "atencion ciudadana", "atención ciudadana", "atv"]),
    ("Atención Social", "subject_social_cud", ["certificado discapacidad", "certificado unico de discapacidad", "certificado único de discapacidad", "discapacidad"]),
    ("Seguridad y Control", "subject_omic", ["defensa al consumidor", "def consumidor", "defensa consumidor", "consumidor"]),
    ("Deportes y Recreación", "subject_deportes", ["mi poli", "polideportivo", "deportes", "actividad deportiva", "actividades deportivas", "colonia de verano", "colonia de invierno"]),
    ("Educación", "subject_educacion", ["curso", "cursos", "inscripcion curso", "inscripción curso", "taller", "talleres", "beca", "escuela"]),
    ("Comercios", "subject_comercios", ["habilitacion comercial", "habilitación comercial", "comercio", "local comercial", "inspeccion comercio", "inspección comercio"]),
    ("Tránsito y Seguridad Vial", "subject_transito", ["inspeccion vehicular", "inspeccion tecnica vehicular", "inspección técnica vehicular", "transito", "tránsito", "semaforo", "semáforo"]),
]

# Grupo como pista. Algunos son fuertes; otros son base y no votan.

ANIMAL_VACCINATION_SUBJECT_TERMS = [
    "vacunacion antirrabica", "vacunación antirrábica", "vacuna antirrabica", "vacuna antirrábica",
    "antirrabica", "antirrábica", "rabia", "perro", "gato", "mascota", "animal", "zoonosis",
]

GROUP_CATEGORY_RULES: List[Tuple[str, str, float, str]] = [
    ("portal tributario", "Tributario", 9.0, "group_portal tributario"),
    ("atv", "Mesa de Entradas", 7.0, "group_atv"),
    ("mesa de entrada", "Mesa de Entradas", 7.0, "group_mesa_entrada"),
    ("mesa de entradas", "Mesa de Entradas", 7.0, "group_mesa_entradas"),
    ("certificado discapacidad", "Atención Social", 9.0, "group_cud"),
    ("oncologia", "Salud", 9.0, "group_oncologia"),
    ("oncología", "Salud", 9.0, "group_oncologia"),
    ("medicina nuclear", "Salud", 10.0, "group_medicina_nuclear"),
    ("estudios medicos", "Salud", 10.0, "group_estudios_medicos"),
    ("estudios médicos", "Salud", 10.0, "group_estudios_medicos"),
    ("quirofano", "Salud", 7.0, "group_quirofano"),
    ("quirófano", "Salud", 7.0, "group_quirofano"),
    ("obra social", "Salud", 8.0, "group_obra_social_salud"),
    ("salud", "Salud", 7.0, "group_salud"),
    ("contravencional", "Infracciones", 10.0, "group_contravencional"),
    ("def al consumidor", "Seguridad y Control", 9.0, "group_omic"),
    ("defensa consumidor", "Seguridad y Control", 9.0, "group_omic"),
    ("consultas", "Mesa de Entradas", 2.0, "group_consultas_weak"),
]

BASE_GROUP_MARKERS = [
    "ruta automatizada base", "ruta automatizada base no usar", "ruta automatizada test anterior",
    "ruta automatizada test nueva", "ruta automatizada test anterior", "ruta automatizada base anterior", "sin asignar",
]

# ----
# Resolver de categoría.
# Combina Tipo, asunto, flow, grupo
# y memoria curada en un voto final.
# ----
class CategoryResolver:
    """Resolver de categoría sin Stanza ni Context Memory.

    Regla madre:
    - Tipo directo manda.
    - Asunto discriminativo puede pisar flow genérico.
    - Flow específico/dominio manda cuando el asunto es ruido o está vacío.
    - Grupo aporta pista si no es base/BOT genérico.
    - Si no hay señal real, No Específica; no default automático a Administración.
    """
    def __init__(self, taxonomy: TaxonomyService, tipo_direct: TipoDirectResolver | None = None, config: RuntimeConfig | None = None, subject_memory: SubjectMemoryIndex | None = None):
        self.taxonomy = taxonomy
        self.tipo_direct = tipo_direct or TipoDirectResolver({})
        self.config = config or RuntimeConfig.load()
        self.subject_memory = subject_memory or SubjectMemoryIndex.empty()

    def _cat_exists(self, cat: str) -> bool:
        return bool(cat and cat in self.taxonomy.taxonomy)

    def _preferred_cat(self, *cats: str) -> str:
        for cat in cats:
            if self._cat_exists(cat):
                return cat
        return ""

# ----
# Acá se decide la categoría.
# La prioridad es: Tipo directo, asunto fuerte,
# flow/grupo específico y fallback controlado.
# ----
    def resolve(self, asunto: Any, etiquetas_flow: Any, tipo: Any, grupo: Any) -> CategoryDecision:
        flags: List[str] = ["category_no_stanza", "category_no_context_memory"]
        candidates: Dict[str, Dict[str, Any]] = {}

        def add(cat: str, score: float, trace: str):
            # Poda: preferimos Sostenible, pero si no existe en taxonomía, fallback Centro Territorial/Espacio Público.
            if cat == "Sostenible" and not self._cat_exists("Sostenible"):
                cat = self._preferred_cat("Centro Territorial", "Espacio Público")
            if not cat or not self._cat_exists(cat):
                return
            item = candidates.setdefault(cat, {"categoria": cat, "score": 0.0, "trace": []})
            item["score"] += float(score)
            item["trace"].append(trace)

        # 1) Tipo directo irrevocable vía reglas directas por Tipo.
        td = self.tipo_direct.resolve(tipo)
        if td:
            cat, _sub, trace = td
            return CategoryDecision(
                cat,
                float(self.config.get("category", "tipo_direct_weight", 999.0)),
                trace,
                [{"categoria": cat, "score": 999.0, "trace": [trace]}],
                flags + ["tipo_direct_irrevocable"],
            )

        subj = norm_text(asunto)
        grupo_n = norm_text(grupo)
        flow_n = norm_text(etiquetas_flow)
        subj_is_noise = is_pure_noise_text(subj)
        subject_tokens = set(tokenize(subj))

        # 2.a) Reglas curadas de Salud por objeto explícito.
        # No clasifica por "turno" solo: exige estudio, especialidad o centro nombrado.
        # Además respeta objetos no-salud como Inspección vehicular/licencias/zoonosis.
        health_decision = detect_health_subject(subj, flow_text=etiquetas_flow)
        if health_decision:
            add(health_decision.categoria, health_decision.score, f"category_{health_decision.source}:{'|'.join(health_decision.hits[:8])}")
            flags.append("category_health_curated_dictionary_enabled")

        # 2) Asunto hard-trigger: sólo si NO es ruido puro.
        # No usamos is_navigation_text acá porque frases como "consulta por Centro de Salud" contienen "consulta"
        # pero traen un objeto fuerte de categoría.
        if subj and not subj_is_noise:
            hard_weight = float(self.config.get("category", "asunto_hard_trigger_weight", 30.0))
            soft_weight = float(self.config.get("category", "asunto_soft_hint_weight", 3.0))
            hard_singletons = {"poda", "podar", "centro de salud", "unidad atencion", "hospital", "salita", "farmacia", "farmacias", "cobertura demo", "cobertura demo", "certificado discapacidad", "portal tributario", "inspeccion vehicular"}
            for cat, reason, phrases in SUBJECT_CATEGORY_RULES:
                hits = _match_any_phrase(subj, phrases)
                if not hits:
                    continue
                # Vacunación animal/antirrábica debe ir a Animales y Zoonosis, no a Salud.
                if reason == "subject_health_vaccination" and any(contains_phrase(subj, norm_text(x)) for x in ANIMAL_VACCINATION_SUBJECT_TERMS):
                    flags.append("subject_health_vaccination_skipped_by_animal_context")
                    continue
                # No permitir que "turno", "dni", "salud", etc. clasifiquen solos.
                if len(subject_tokens) == 1 and next(iter(subject_tokens)) in AMBIGUOUS_HEALTH_SINGLETONS:
                    flags.append("subject_ambiguous_singleton_ignored")
                    continue
                # Es hard si hay frase multi-token o singleton curado. No dejar que singletons comunes ganen.
                any_hard_hit = any((len(norm_text(h).split()) >= 2) or (norm_text(h) in hard_singletons) for h in hits)
                score = hard_weight if any_hard_hit or reason.startswith("subject_health") else soft_weight
                add(cat, score, f"category_subject_hard:{reason}:{'|'.join(hits[:5])}")

        # 3) Memoria minada desde master: asunto exacto + triggers discriminativos.
        # Se consulta antes del flow para que un asunto fuerte (ej. "mejora de calle")
        # pueda pisar un flow genérico (ej. "Mesa Tramites").
        for vote in self.subject_memory.category_votes(asunto, flow=etiquetas_flow, grupo=grupo):
            add(vote.category, vote.score, f"{vote.source}:{vote.trace}")
            flags.append("category_subject_memory_enabled")

        # 4) Mayoría de rutas del flow. Se usa especialmente cuando asunto está vacío/ruido
        # o cuando sólo aporta dominio amplio. Si el asunto tiene memoria fuerte, el score lo subordina.
        fd = classify_flow_domains(etiquetas_flow)
        if fd.category:
            add(fd.category, float(self.config.get("category", "flow_domain_majority_weight", 5.0)) + fd.score, "category_domain_flow_majority:" + ";".join(fd.trace))

        # 5) Grupo específico si existe. BOT Ciudadano/base no cuenta.
        is_base_group = any(marker in grupo_n for marker in BASE_GROUP_MARKERS)
        if grupo_n and not is_base_group:
            for key, cat, score, reason in GROUP_CATEGORY_RULES:
                if key in grupo_n:
                    add(cat, score, f"category_grupo_specific:{reason}:{key}")

        # 6) Caso sin etiquetas/flow: si el asunto sólo dice "turno(s)" o similar, NO inventar.
        if not flow_n and not candidates:
            default_cat = "No Específica" if self._cat_exists("No Específica") else self.taxonomy.categories()[0]
            return CategoryDecision(default_cat, 0.0, "category_no_flow_no_strong_subject", [], flags + ["case_etiquetas_empty", "no_strong_subject_evidence"])

        if not candidates:
            # Antes caía por defecto en Administración si había BOT AI/Asistente Virtual/Abandona.
            # Eso rompía Salud Resultados/Farmacias con asunto ruido. Ahora sin señal real = No Específica.
            default_cat = "No Específica" if self._cat_exists("No Específica") else self.taxonomy.categories()[0]
            return CategoryDecision(default_cat, 0.0, "category_abstention_default", [], flags + ["no_category_evidence"])

        ranked = sorted(candidates.values(), key=lambda x: (-x["score"], x["categoria"]))
        top = ranked[0]
        if len(ranked) > 1 and (top["score"] - ranked[1]["score"]) <= float(self.config.get("category", "close_tie_margin", 0.25)):
            flags.append("category_close_tie")
        return CategoryDecision(top["categoria"], top["score"], "category_resolver_v4_hard_subject_flow", ranked, flags)
