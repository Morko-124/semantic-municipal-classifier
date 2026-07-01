# -*- coding: utf-8 -*-
from __future__ import annotations

"""Reglas y diccionarios determinísticos de Salud para runtime V4.3.16.

Regla madre:
- "turno" solo NO clasifica.
- "turno" + objeto médico sí clasifica.
- estudios médicos específicos clasifican aunque no digan "turno".
- centros de salud nombrados explícitamente clasifican como Salud / Centros de salud.
- entidades específicas ajenas (Inspección vehicular, licencia, farmacia de turno, castración, etc.) no se pisan por Salud.
"""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .normalizer import contains_phrase, norm_text


@dataclass(frozen=True)
class HealthRuleDecision:
    categoria: str
    subcategoria: str
    score: float
    source: str
    hits: List[str]
    trace: str


def _dedupe_norm(items: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        n = norm_text(item)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _expand_appointment_terms(base_terms: Sequence[str]) -> List[str]:
    """Genera variantes de consulta/turno sin permitir que 'turno' solo active."""
    prefixes = [
        "turno para", "turnos para", "turno con", "turnos con", "turno de", "turno en",
        "turno del", "turno de la", "turno para el", "turno para la", "turnos para el", "turnos para la",
        "sacar turno para", "sacar turno con", "pedir turno para", "pedir turno con",
        "solicitar turno para", "solicitar turno con", "agendar turno para", "agendar turno con",
        "necesito turno para", "necesito turno con", "quiero turno para", "quiero turno con",
        "consulta con", "consulta para", "consultar con", "especialidad de", "especialidades de",
    ]
    honorifics = ["dr", "dra", "doctor", "doctora", "medico", "medica", "médico", "médica"]
    variants: List[str] = []
    for term in base_terms:
        t = norm_text(term)
        if not t:
            continue
        variants.append(t)
        for p in prefixes:
            variants.append(f"{p} {t}")
        for h in honorifics:
            variants.append(f"{h} {t}")
            variants.append(f"{h} de {t}")
    return _dedupe_norm(variants)


def _expand_study_terms(base_terms: Sequence[str]) -> List[str]:
    prefixes = [
        "turno para", "turnos para", "turno de", "turno en", "turno por",
        "sacar turno para", "pedir turno para", "solicitar turno para", "agendar turno para",
        "orden para", "orden de", "resultado de", "resultados de", "hacer", "hacerme", "realizar", "realizarme",
        "necesito", "solicito", "consulta por", "consulta para",
    ]
    variants: List[str] = []
    for term in base_terms:
        t = norm_text(term)
        if not t:
            continue
        variants.append(t)
        for p in prefixes:
            variants.append(f"{p} {t}")
    return _dedupe_norm(variants)


def _expand_center_terms(base_terms: Sequence[str]) -> List[str]:
    prefixes = [
        "en", "en el", "en la", "del", "de la", "de", "para", "turno en", "turnos en",
        "turno para", "turnos para", "especialidades en", "especialidades del", "especialidades de",
        "que especialidades hay en", "hay turnos en", "atienden en", "atencion en", "atención en",
    ]
    variants: List[str] = []
    for term in base_terms:
        t = norm_text(term)
        if not t:
            continue
        variants.append(t)
        for p in prefixes:
            variants.append(f"{p} {t}")
    return _dedupe_norm(variants)


# =========================
# Turnos médicos
# =========================
# Evitamos que "médico/médica" solo sea un trigger fuerte, pero lo usamos combinado con turno/consulta.
MEDICAL_SPECIALTIES_STRONG = _dedupe_norm([
    "clínico", "clinico", "médico clínico", "medico clinico", "clínica médica", "clinica medica",
    "pediatra", "pediatría", "pediatria", "pediátrico", "pediatrico",
    "ginecólogo", "ginecologa", "ginecólogo", "ginecologo", "ginecóloga", "gineco", "ginecología", "ginecologia",
    "obstetra", "obstetricia",
    "traumatólogo", "traumatologo", "traumatóloga", "traumatologa", "trauma", "traumatología", "traumatologia",
    "cardiólogo", "cardiologo", "cardióloga", "cardiologa", "cardio", "cardiología", "cardiologia",
    "dermatólogo", "dermatologo", "dermatóloga", "dermatologa", "dermato", "dermatología", "dermatologia",
    "neurólogo", "neurologo", "neuróloga", "neurologa", "neuro", "neurología", "neurologia",
    "oftalmólogo", "oftalmologo", "oftalmóloga", "oftalmologa", "oftalmo", "oftalmología", "oftalmologia", "oculista",
    "odontólogo", "odontologo", "odontóloga", "odontologa", "odonto", "odontología", "odontologia", "dentista",
    "otorrino", "otorrinolaringólogo", "otorrinolaringologo", "otorrinolaringóloga", "otorrinolaringologa",
    "nutricionista", "nutrición", "nutricion", "nutri",
    "psicólogo", "psicologo", "psicóloga", "psicologa", "psicología", "psicologia", "psico",
    "psiquiatra", "psiquiatría", "psiquiatria",
    "endocrinólogo", "endocrinologo", "endocrinóloga", "endocrinologa", "endocrino", "endocrinología", "endocrinologia", "endo",
    "urólogo", "urologo", "uróloga", "urologa", "urología", "urologia",
    "gastroenterólogo", "gastroenterologo", "gastroenteróloga", "gastroenterologa", "gastro", "gastroenterología", "gastroenterologia",
    "reumatólogo", "reumatologo", "reumatóloga", "reumatologa", "reuma", "reumatología", "reumatologia",
    "hematólogo", "hematologo", "hematóloga", "hematologa", "hema", "hematología", "hematologia",
    "nefrólogo", "nefrologo", "nefróloga", "nefrologa", "nefro", "nefrología", "nefrologia",
    "neumonólogo", "neumonologo", "neumonóloga", "neumonologa", "neumo", "neumonología", "neumonologia",
    "infectólogo", "infectologo", "infectóloga", "infectologa", "infectología", "infectologia",
    "oncólogo", "oncologo", "oncóloga", "oncologa", "onco", "oncología", "oncologia",
    "kinesiólogo", "kinesiologo", "kinesióloga", "kinesiologa", "kine", "kinesiología", "kinesiologia", "kinesio",
    "fonoaudiólogo", "fonoaudiologo", "fonoaudióloga", "fonoaudiologa", "fono", "fonoaudiología", "fonoaudiologia",
    "alergista", "alergólogo", "alergologo", "alergóloga", "alergologa", "alergología", "alergologia",
    "diabetólogo", "diabetologo", "diabetóloga", "diabetologa", "diabetología", "diabetologia",
    "geriatra", "geriatría", "geriatria", "generalista", "medicina familiar", "medicina general",
    "cirujano", "cirujana", "cirugía", "cirugia",
    # Más especialidades y formas coloquiales frecuentes
    "tocoginecologo", "tocoginecólogo", "tocoginecologa", "tocoginecóloga",
    "proctologo", "proctólogo", "proctologa", "proctóloga", "proctologia", "proctología",
    "flebo", "flebologo", "flebólogo", "flebologa", "flebóloga", "flebologia", "flebología",
    "vascular", "cirujano vascular", "cirugia vascular", "cirugía vascular",
    "clinica", "clínica", "medicina clinica", "medicina clínica",
    "obesidad", "nutricion infantil", "nutrición infantil",
    "salud mental", "terapia", "terapeuta",
    "estimulación temprana", "estimulacion temprana",
    "fonoaudiologa", "fonoaudióloga", "fonoaudiologo", "fonoaudiólogo",
    "psicopedagogo", "psicopedagoga", "psicopedagogia", "psicopedagogía",
    "trabajo social", "trabajador social", "trabajadora social",
    "obstetricia", "partera", "partero",
    "alergia", "inmunologia", "inmunología", "inmunologo", "inmunólogo", "inmunologa", "inmunóloga",
    "hepatologia", "hepatología", "hepatologo", "hepatólogo",
    "mastologia", "mastología", "mastologo", "mastólogo",
    "patologia mamaria", "patología mamaria",
])

MEDICAL_GENERIC_TERMS = _dedupe_norm([
    "médico", "medico", "médica", "medica", "doctor", "doctora", "dr", "dra", "especialista", "especialidad médica", "especialidad medica", "especialidades médicas", "especialidades medicas",
])

MEDICAL_APPOINTMENT_INTENTS = _dedupe_norm([
    "turno", "turnos", "sacar turno", "pedir turno", "solicitar turno", "agendar turno",
    "consulta", "consultar", "atencion", "atención", "especialidad", "especialidades",
])

MEDICAL_APPOINTMENT_PHRASES = _dedupe_norm([
    "turno médico", "turno medico", "turnos médicos", "turnos medicos",
    "turno con especialista", "turno para especialista", "sacar turno médico", "sacar turno medico",
    "pedir turno médico", "pedir turno medico", "agendar turno médico", "agendar turno medico",
    "consulta médica", "consulta medica", "especialidades médicas", "especialidades medicas",
] + _expand_appointment_terms(MEDICAL_SPECIALTIES_STRONG + MEDICAL_GENERIC_TERMS))


# =========================
# Estudios médicos
# =========================
MEDICAL_STUDY_BASE = _dedupe_norm([
    "laboratorio", "lab", "análisis", "analisis", "análisis clínicos", "analisis clinicos",
    "análisis de sangre", "analisis de sangre", "sangre", "hemograma", "glucemia", "colesterol", "trigliceridos", "triglicéridos",
    "análisis de orina", "analisis de orina", "orina", "urocultivo", "cultivo", "hisopado", "exudado",
    "radiografía", "radiografia", "rayos x", "rayos", "rx", "placa", "placas", "placa radiográfica", "placa radiografica",
    "ecografía", "ecografia", "eco", "ecodoppler", "eco doppler", "doppler",
    "tomografía", "tomografia", "tac", "resonancia", "resonancia magnética", "resonancia magnetica", "rmn",
    "mamografía", "mamografia", "mamo",
    "electrocardiograma", "electro", "ecg", "ergometría", "ergometria", "holter", "mapa",
    "endoscopía", "endoscopia", "colonoscopía", "colonoscopia", "papanicolau", "papanicolaou", "pap",
    "biopsia", "densitometría", "densitometria", "audiometría", "audiometria", "espirometría", "espirometria",
    "centellograma", "centellografía", "centellografia", "medicina nuclear",
    "electroencefalograma", "eeg", "electromiograma", "emg",
    "test de embarazo", "embarazo", "control embarazo",
    # Más estudios/procedimientos y formas coloquiales
    "laboratorios", "analitica", "analítica", "extraccion de sangre", "extracción de sangre", "sacar sangre",
    "rutina", "prequirurgico", "prequirúrgico", "riesgo quirurgico", "riesgo quirúrgico",
    "screening", "test rapido", "test rápido", "covid", "hisopado covid", "pcr",
    "vacunatorio", "vacuna covid",
    "radiografia de torax", "radiografía de tórax", "rx torax", "rx tórax", "placa torax", "placa tórax",
    "ecografia mamaria", "ecografía mamaria", "eco mamaria", "eco transvaginal", "ecografia transvaginal", "ecografía transvaginal",
    "ecografia abdominal", "ecografía abdominal", "eco abdominal", "ecografia obstetrica", "ecografía obstétrica",
    "ecografia renal", "ecografía renal", "ecografia tiroidea", "ecografía tiroidea",
    "doppler venoso", "doppler arterial", "ecodoppler venoso", "ecodoppler arterial",
    "tomografia computada", "tomografía computada", "tac cerebral", "tac torax", "tac tórax",
    "resonancia nuclear", "resonancia nuclear magnetica", "resonancia nuclear magnética",
    "electrocardiograma", "electro cardiograma", "ecg", "holter cardiaco", "holter cardíaco", "presurometria", "presurometría",
    "pap", "colpo", "colposcopia", "papanicolau", "papanicolaou",
    "odontograma", "limpieza dental", "limpieza bucal", "limpieza odontologica", "limpieza odontológica",
    "certificado medico", "certificado médico", "apto fisico", "apto físico", "audiologia", "audiología",
    "polisomnografia", "polisomnografía", "polisonmografia", "polisonmografía", "polisomnograma", "estudio del sueño",
    "marcadores tumorales", "prueba de esfuerzo", "densitometria osea", "densitometría ósea",
    "espirometria", "espirometría", "audiometria", "audiometría", "electromiografia", "electromiografía",
    # La palabra "estudio" sola es ambigua, pero estas combinaciones sí son propias
    # del flujo/categoría Estudios Médicos. Se agregan acá para que ganen antes que
    # flows de Centros de salud cuando el Asunto dice explícitamente "Agendar Estudio".
    "agendar estudio", "agendar estudios", "agendar un estudio", "agendar una estudio",
    "cancelar estudio", "cancelar estudios", "consultar cancelar estudio", "reprogramar estudio",
    "resultado estudio", "resultados estudio", "resultado de estudio", "resultados de estudio",
    "estudio médico", "estudio medico", "estudios médicos", "estudios medicos", "orden médica", "orden medica",
    "resultado laboratorio", "resultados laboratorio",
    "turno para estudio", "turno para estudios", "turno estudio", "turno estudios", "necesito un estudio", "necesito estudios",
    "orden de estudio", "orden de estudios", "orden para estudio", "orden para estudios",
])

MEDICAL_STUDIES = _expand_study_terms(MEDICAL_STUDY_BASE)


# =========================
# Centros de salud
# =========================
CARE_UNIT_LOCATIONS = ["zona norte", "zona norte", "zona oeste", "zona este", "municipio demo", "zona sur"]
CARE_UNIT_TERMS = [f"unidad atencion {x}" for x in CARE_UNIT_LOCATIONS] + [f"unidad de diagnostico precoz {x}" for x in CARE_UNIT_LOCATIONS] + [f"unidad de diagnóstico precoz {x}" for x in CARE_UNIT_LOCATIONS]

HEALTH_CENTER_BASE = _dedupe_norm([
    "centro de salud", "centros de salud", "cap", "salita", "hospital", "hospitales",
    "clínica", "clinica", "clínicas", "clinicas", "unidad sanitaria", "unidades sanitarias", "unidad atencion", "upa",
    "sala de primeros auxilios", "centro sanitario",
    # Unidades de atención demo
    *CARE_UNIT_TERMS,
    # ----
    # Centros sanitarios demo.
    # En la versión pública no se dejan nombres reales de hospitales,
    # Centro de Salud, postas, médicos ni dependencias territoriales.
    # ----
    "Centro de Salud A", "Centro de Salud B", "Centro de Salud C", "Centro de Salud D",
    "Centro de Salud Modelo", "Centro Sanitario Norte", "Centro Sanitario Sur",
    "Centro de Salud Demo A", "Centro de Salud Demo B", "Centro de Salud Demo C", "Centro de Salud Demo D",
    "Posta Sanitaria Demo", "Unidad Sanitaria Demo", "Sala de Atención Primaria Demo",
    "Reference Clinic A", "Reference Clinic B", "Reference Clinic C",
    "Demo Rehabilitation Clinic", "Demo Rehabilitation Clinic",
    "Demo Dental Clinic", "Demo Dental Clinic",
    "Demo Mental Health Clinic", "Reference Care Center",
    "Demo Specialty Clinic", "Demo Specialty Clinic",
    "Demo Residential Center", "Demo Kinesiology Center", "Demo Kinesiology Center",
    "Demo Day Center", "Demo Day Center",
    "Reference Outpatient Clinic", "Reference Outpatient Clinic",
    "Centro de Desarrollo Infantil", "Junta Evaluadora",
])

HEALTH_CENTERS = _expand_center_terms(HEALTH_CENTER_BASE)
HEALTH_CENTER_NAME_TERMS = _dedupe_norm(HEALTH_CENTER_BASE)


# Otros catálogos de Salud existentes
SOCIAL_INSURANCE_TERMS = _dedupe_norm([
    "obra social", "cobertura demo", "cobertura demo", "osde", "swiss medical", "galeno", "medife", "sancor salud",
    "prepaga", "cobertura", "autorizacion obra social", "autorización obra social",
    "registro obra social", "validacion obra social", "validación obra social", "derivacion", "derivación",
])

TELEMEDICINE_TERMS = _dedupe_norm([
    "telemedicina", "tele medicina", "consulta online", "consulta on line", "asesoramiento online", "asesoramiento on line",
    "atencion virtual", "atención virtual", "consulta virtual", "video consulta", "videoconsulta", "videollamada medica", "videollamada médica",
])

HEALTH_PROGRAM_TERMS = _dedupe_norm([
    "programa de salud", "programas de salud", "operativo sanitario", "operativos sanitarios", "prevencion", "prevención",
    "campaña de salud", "campana de salud", "control pediatrico movil", "control pediátrico móvil",
    "salud comunitaria", "promocion de salud", "promoción de salud", "operativo de salud",
])

VACCINATION_TERMS = _dedupe_norm([
    "vacuna", "vacunas", "vacunacion", "vacunación", "vacunatorio", "calendario de vacunacion", "calendario de vacunación",
    "vacuna calendario", "antigripal", "gripe", "covid", "fiebre amarilla", "carnet de vacunacion", "carnet de vacunación",
    "bcg", "triple viral", "hepatitis", "neumococo", "meningococo", "sarampion", "sarampión",
])

PHARMACY_TERMS = _dedupe_norm([
    "farmacia de turno", "farmacias de turno", "mesa farmacias de turno", "guardia farmaceutica", "guardia farmacéutica",
    "farmacia", "farmacias", "remedio", "remedios", "medicamento", "medicamentos", "receta", "recetario",
])

# Términos demasiado ambiguos si aparecen solos.
AMBIGUOUS_HEALTH_SINGLETONS = {"turno", "turnos", "dni", "salud", "centro", "estudio", "estudios", "resultado", "resultados"}

# Señales explícitas de Estudios Médicos que deben ganarle a flows de Centros de salud.
# No incluye "estudio" solo para no aspirar textos administrativos/sociales.
MEDICAL_STUDY_EXPLICIT_SUBJECT_TERMS = _dedupe_norm([
    "agendar estudio", "agendar estudios", "agendar un estudio", "agendar estudios medicos", "agendar estudios médicos",
    "cancelar estudio", "cancelar estudios", "consultar cancelar estudio", "reprogramar estudio", "reprogramar estudios",
    "turno para estudio", "turno para estudios", "turno estudio", "turno estudios",
    "resultado estudio", "resultados estudio", "resultado de estudio", "resultados de estudio",
    "estudios medicos", "estudios médicos", "estudio medico", "estudio médico",
])

MEDICAL_STUDY_GROUP_TERMS = _dedupe_norm([
    "estudios medicos", "estudios médicos", "medicina nuclear", "salud resultados", "estudio rechazado",
])

# Entidades que deben ganarle a Salud si aparecen con "turno".
NON_HEALTH_TURN_OBJECTS = _dedupe_norm([
    "inspeccion vehicular", "inspeccion tecnica", "inspeccion tecnica vehicular", "inspección técnica", "inspección técnica vehicular",
    "licencia", "licencia de conducir", "registro de conducir", "cedula", "cédula", "dni", "pasaporte",
    "castracion", "castración", "zoonosis", "antirrabica", "antirrábica", "perro", "gato", "mascota",
])


# =========================
# V4.3.15 - ampliación curada de Salud
# =========================
MEDICAL_SPECIALTIES_STRONG = _dedupe_norm(MEDICAL_SPECIALTIES_STRONG + [
    "tocoginecologia", "tocoginecología", "tocoginecologo", "tocoginecólogo", "tocoginecologa", "tocoginecóloga",
    "ginecobstetra", "gineco obstetra", "obstetricia", "obstetrica", "obstétrica", "partera", "partero",
    "cardiopediatra", "cardiologo infantil", "cardiólogo infantil",
    "neuropediatra", "neuro pediatra", "odontopediatra", "odontopediatria", "odontopediatría",
    "salud mental", "psicopedagogo", "psicopedagoga", "psicopedagogia", "psicopedagogía",
    "estimulación temprana", "estimulacion temprana", "medico de cabecera", "médico de cabecera",
    "proctologo", "proctólogo", "mastologo", "mastólogo", "hepatologo", "hepatólogo",
    "flebologo", "flebólogo", "vascular", "inmunologo", "inmunólogo", "guardia medica", "guardia médica",
])
MEDICAL_STUDY_BASE = _dedupe_norm(MEDICAL_STUDY_BASE + [
    "analitica", "analítica", "extraccion", "extracción", "extraccion de sangre", "extracción de sangre",
    "sacar sangre", "laboratorio de sangre", "hepatograma", "coagulograma", "plaquetas", "tiroides", "tsh", "t3", "t4", "hba1c",
    "creatinina", "urea", "ionograma", "orina completa", "sedimento urinario", "coprocultivo", "parasitologico", "parasitológico",
    "marcadores tumorales", "psa", "vdrl", "hiv", "vih", "test rapido", "test rápido",
    "eco abdominal", "ecografia abdominal", "ecografía abdominal", "eco mamaria", "ecografia mamaria", "ecografía mamaria",
    "eco transvaginal", "ecografia transvaginal", "ecografía transvaginal", "eco obstetrica", "eco obstétrica",
    "ecografia renal", "ecografía renal", "ecografia ginecologica", "ecografía ginecológica",
    "doppler vascular", "doppler venoso", "doppler arterial", "ecodoppler venoso", "ecodoppler arterial",
    "radiografia de torax", "radiografía de tórax", "rx torax", "rx tórax", "rx columna", "rx rodilla", "rx pie", "rx mano",
    "tomografia computada", "tomografía computada", "tac con contraste", "tac sin contraste",
    "resonancia con contraste", "resonancia sin contraste", "rm", "rmi",
    "prueba de esfuerzo", "test de esfuerzo", "camara gamma", "cámara gamma",
    "polisomnografia", "polisomnografía", "polisonmografia", "polisomnograma", "estudio del sueño", "estudio de sueño",
    "colposcopia", "colposcopía", "pap y colpo", "mamografia bilateral", "mamografía bilateral",
    "densitometria osea", "densitometría ósea", "endoscopia digestiva", "endoscopía digestiva",
    "audiometria tonal", "audiometría tonal", "impedanciometria", "impedanciometría", "fondo de ojo", "campo visual",
    "orden de estudio", "orden para estudio", "turno de estudio", "turno para estudio",
    "link estudio", "link de estudio", "recibio link estudio", "recibió link estudio", "salud resultados",
    "resultados medicos", "resultados médicos", "resultado de laboratorio", "resultados de laboratorio",
])
MEDICAL_STUDY_EXPLICIT_SUBJECT_TERMS = _dedupe_norm(MEDICAL_STUDY_EXPLICIT_SUBJECT_TERMS + [
    "salud resultados", "recibio link estudio", "recibió link estudio", "link estudio", "link de estudio",
    "resultado medico", "resultado médico", "resultados medicos", "resultados médicos",
    "resultado de laboratorio", "resultados de laboratorio", "resultado de analisis", "resultado de análisis",
    "orden de estudio", "orden para estudio", "turno para laboratorio", "turno laboratorio",
])
MEDICAL_APPOINTMENT_PHRASES = _dedupe_norm(MEDICAL_APPOINTMENT_PHRASES + _expand_appointment_terms(MEDICAL_SPECIALTIES_STRONG + MEDICAL_GENERIC_TERMS))
MEDICAL_STUDIES = _expand_study_terms(MEDICAL_STUDY_BASE)

CENTER_QUERY_INTENTS = _dedupe_norm([
    "hay turnos", "tiene turnos", "dan turnos", "sacar turno", "pedir turno", "turno en", "turno para",
    "que especialidades", "qué especialidades", "especialidades", "atienden", "atencion", "atención", "horario", "direccion", "dirección",
])


def _hits(text_norm: str, terms: Sequence[str]) -> List[str]:
    return [t for t in terms if contains_phrase(text_norm, norm_text(t))]


def has_non_health_turn_object(text_norm: str) -> bool:
    return bool(_hits(text_norm, NON_HEALTH_TURN_OBJECTS))


# ----
# Prioridad interna de Salud.
# Si aparece un estudio explícito,
# gana sobre flows genéricos de centros.
# ----
def detect_health_study_priority(text_norm: str, *, grupo: str = "", flow_text: str = "") -> Optional[HealthRuleDecision]:
    """Prioridad interna de Salud para Estudios Médicos.

    Se usa antes del flow específico de Centros de salud. Regla: si el Asunto o el
    Grupo nombran explícitamente Estudios Médicos, eso gana sobre "Mesa centros
    de salud" salvo que el asunto nombre un centro de salud concreto.
    """
    text_norm = norm_text(text_norm)
    grupo_norm = norm_text(grupo)
    flow_norm = norm_text(flow_text)
    if not text_norm and not grupo_norm and not flow_norm:
        return None

    # Si se nombró un centro real, no pisar Centros de salud.
    if text_norm and _hits(text_norm, HEALTH_CENTER_NAME_TERMS):
        return None

    hits: List[str] = []
    if text_norm:
        hits.extend(_hits(text_norm, MEDICAL_STUDY_EXPLICIT_SUBJECT_TERMS))
        # Estudios concretos como RX/laboratorio/centellograma también ganan.
        hits.extend(_hits(text_norm, MEDICAL_STUDY_BASE))

    group_hits = _hits(grupo_norm, MEDICAL_STUDY_GROUP_TERMS) if grupo_norm else []

    if hits or group_hits:
        return HealthRuleDecision(
            "Salud",
            "Estudios médicos",
            59.0,
            "health_rule_medical_study_priority",
            (hits[:8] + group_hits[:4]) or ["grupo_estudios_medicos"],
            "medical_study_subject_or_group_over_center_flow",
        )
    return None


# ----
# Detector curado de Salud.
# No dispara por turno solo:
# exige objeto médico concreto.
# ----
def detect_health_subject(text_norm: str, *, flow_text: str = "") -> Optional[HealthRuleDecision]:
    """Devuelve una decisión Salud/subcategoría solo con evidencia explícita.

    No usa la palabra "turno" sola. Si hay objeto no-salud fuerte (Inspección vehicular/licencia/zoonosis), no activa Salud.
    """
    text_norm = norm_text(text_norm)
    flow_norm = norm_text(flow_text)
    if not text_norm:
        return None

    # Farmacia de turno debe ganar a Turnos médicos.
    pharm_hits = _hits(text_norm, ["farmacia de turno", "farmacias de turno", "guardia farmaceutica", "guardia farmacéutica"])
    if pharm_hits:
        return HealthRuleDecision("Salud", "Farmacias", 60.0, "health_rule_pharmacy_turn", pharm_hits, "farmacia_turno_explicit")

    # Centros nombrados explícitamente: centros de salud, unidades de atención, hospitales o clínicas demo.
    center_hits = _hits(text_norm, HEALTH_CENTER_NAME_TERMS)
    # Un centro de salud explícito es un activador fuerte dentro del dominio Salud.
    if center_hits:
        return HealthRuleDecision("Salud", "Centros de salud", 58.0, "health_rule_named_center", center_hits[:8], "named_health_center_or_caps")

    # Estudios médicos: RX/centellograma/laboratorio/etc. pueden clasificar sin "turno".
    study_hits = _hits(text_norm, MEDICAL_STUDY_BASE)
    if study_hits:
        return HealthRuleDecision("Salud", "Estudios médicos", 56.0, "health_rule_medical_study", study_hits[:8], "medical_study_object")

    # Turnos médicos: especialidad fuerte o generic doctor term con intención de turno/consulta.
    if has_non_health_turn_object(text_norm):
        # Ej: "turno Inspección vehicular", "turno licencia", "turno castración". No activar Salud.
        return None

    specialty_hits = _hits(text_norm, MEDICAL_SPECIALTIES_STRONG)
    if specialty_hits:
        return HealthRuleDecision("Salud", "Turnos médicos", 54.0, "health_rule_medical_specialty", specialty_hits[:8], "medical_specialty_object")

    generic_hits = _hits(text_norm, MEDICAL_GENERIC_TERMS)
    intent_hits = _hits(text_norm, MEDICAL_APPOINTMENT_INTENTS)
    if generic_hits and intent_hits:
        return HealthRuleDecision("Salud", "Turnos médicos", 50.0, "health_rule_medical_generic_with_intent", generic_hits[:5] + intent_hits[:5], "medical_generic_plus_turn_intent")

    # Si el flow ya llegó a Centros de Salud y el asunto pregunta turnos/especialidades/horarios, resolver centro.
    if flow_norm and any(contains_phrase(flow_norm, x) for x in ["centros de salud", "centro de salud", "unidad atencion"]):
        center_intent_hits = _hits(text_norm, CENTER_QUERY_INTENTS)
        if center_intent_hits or text_norm in {"turno", "turnos", "especialidades", "horarios", "horario"}:
            return HealthRuleDecision("Salud", "Centros de salud", 48.0, "health_rule_flow_center_intent", center_intent_hits or [text_norm], "flow_centers_health_with_center_query")

    return None
