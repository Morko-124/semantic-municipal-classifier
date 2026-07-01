# -*- coding: utf-8 -*-
from __future__ import annotations

"""Reglas curadas por entidad explícita de Asunto/Flow/Grupo.

Capa V4.3.12 + V4.3.15 + V4.3.16.

Objetivo:
- Resolver casos que el PKL/context_json/default deja en defaults genéricos.
- Mantener la regla madre: entidad explícita > flow mesa genérico > default.
- No convertir "Mesa X" en una regla irrevocable salvo flows muy específicos o asunto ruido.
"""

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional
import re

from .normalizer import contains_phrase, norm_text
from .health_rules import (
    MEDICAL_SPECIALTIES_STRONG, MEDICAL_STUDY_BASE,
    MEDICAL_STUDY_EXPLICIT_SUBJECT_TERMS, HEALTH_CENTER_NAME_TERMS,
    has_non_health_turn_object,
)


@dataclass(frozen=True)
class SubjectEntityRuleDecision:
    categoria: str
    subcategoria: str
    score: float
    source: str
    hits: List[str]
    trace: str


def _has(text: str, phrases: Iterable[str]) -> List[str]:
    hits: List[str] = []
    for p in phrases:
        pn = norm_text(p)
        if pn and contains_phrase(text, pn):
            hits.append(pn)
    return hits


def _has_any(text: str, phrases: Iterable[str]) -> bool:
    return bool(_has(text, phrases))


def _dec(cat: str, sub: str, source: str, hits: List[str], score: float = 998.0) -> SubjectEntityRuleDecision:
    hits = list(dict.fromkeys([h for h in hits if h]))[:12]
    return SubjectEntityRuleDecision(cat, sub, score, source, hits, f"{source}:{'|'.join(hits)}")


def _is_noise_subject(s: str) -> bool:
    if not s:
        return True
    noise_exact = {
        "hola", "buenas", "buenas tardes", "buen dia", "buenos dias", "ha enviado un audio",
        "usted esta chateando con ruta automatizada test nueva", "consulta", "asistente virtual sin info", "menu", "gracias",
        "si contas con informacion al respecto hacemelo saber muchas gracias",
    }
    if s in noise_exact:
        return True
    # Frases puramente conversacionales largas.
    content = [t for t in s.split() if t not in {"hola", "buenas", "buen", "dia", "dias", "tardes", "asistente virtual", "consulta", "gracias", "por", "favor", "me", "podes", "podrias", "saber", "quiero", "necesito"}]
    return len(content) == 0


# -------------------------
# Regex infracciones
# -------------------------
OLD_PLATE_RE = re.compile(r"(?<![a-z0-9])([a-z]{3})\s*([0-9]{3})(?![a-z0-9])", re.I)
MERCOSUR_PLATE_RE = re.compile(r"(?<![a-z0-9])(a[a-i])\s*([0-9]{3})\s*([a-z]{2})(?![a-z0-9])", re.I)
DNI_RE = re.compile(r"(?<!\d)(?:\d[\.\s]*){7,8}(?!\d)")


def _has_infra_flow(flow: str, grupo: str = "") -> bool:
    joined = f" {flow} {grupo} "
    return _has_any(joined, ["mesa infracciones", "infracciones", "contravencional"])


def _has_security_flow(flow: str) -> bool:
    return _has_any(flow, ["mesa seguridad", "seguridad"])


def _has_tramites_flow(flow: str) -> bool:
    return _has_any(flow, ["mesa tramites", "mesa trámites", "mesa consultas generales"])


def _has_education_flow(flow: str) -> bool:
    return _has_any(flow, ["mesa educacion", "mesa educación"])


def _has_emprendedores_flow(flow: str) -> bool:
    return _has_any(flow, ["mesa emprendedores", "mesa emprendedor", "mesa emprendimiento", "emprendedores"])


def _has_commerce_flow(flow: str) -> bool:
    return _has_any(flow, ["mesa comercios", "mesa comercio", "comercios", "comercio"])


def _has_plate(subject: str) -> bool:
    return bool(OLD_PLATE_RE.search(subject) or MERCOSUR_PLATE_RE.search(subject))


def _has_dni_number(subject: str) -> bool:
    # Se usa sólo dentro de Infracciones/Registro Cívico; fuera de eso no clasifica por sí solo.
    for m in DNI_RE.finditer(subject):
        digits = re.sub(r"\D+", "", m.group(0))
        if len(digits) in {7, 8}:
            return True
    return False


def detect_subject_entity_rule(asunto: Any, flow_text: Any = "", tipo: Any = "", grupo: Any = "") -> Optional[SubjectEntityRuleDecision]:
    subj = norm_text(asunto)
    flow = norm_text(flow_text)
    grp = norm_text(grupo)
    typ = norm_text(tipo)
    alltxt = f" {subj} {flow} {grp} "

    # ------------------------------------------------------------------
    # 0) Bloqueo de Registro Cívico por DNI/género sin intención electoral.
    #    Si no dice dónde voto / registro cívico / votar, un DNI solo no debe activar registro cívico.
    # ------------------------------------------------------------------
    if _has_dni_number(subj) and _has_any(subj, ["masculino", "femenino"]) and not _has_any(subj, ["donde voto", "dónde voto", "voto", "votar", "registro civico", "registro cívico"]):
        return _dec("No Específica", "Vacío / sin información", "subject_entity_block_plain_dni_gender_v4_3_12", ["dni_genero_sin_intencion_electoral"], 997.0)

    # ------------------------------------------------------------------
    # 1) Autorizaciones / Obra Social: debe correr antes que Salud.
    # ------------------------------------------------------------------
    auth_hits = _has(subj, [
        "validar requisitos", "validacion de requisitos", "validación de requisitos",
        "validar requisitos para turno medico", "validar requisitos para turno médico",
        "autorizacion obra social", "autorización obra social", "validacion obra social", "validación obra social",
        "requisitos obra social", "obra social para turno", "autorizar estudio", "autorizacion estudio", "autorización estudio",
    ])
    if auth_hits or (_has_any(subj, ["requisitos", "validar", "validacion", "validación", "autorizacion", "autorización"]) and _has_any(subj, ["obra social", "turno medico", "turno médico", "estudio medico", "estudio médico"])):
        return _dec("Autorizaciones y Obra Social", "Validaciones de obra social", "subject_entity_auth_obra_social_v4_3_12", auth_hits or ["validacion_requisitos_obra_social"])

    # ------------------------------------------------------------------
    # 2) Infracciones: mesa + señales de subclasificación fina.
    # ------------------------------------------------------------------
    infra_flow = _has_infra_flow(flow, grp)
    if infra_flow:
        # Pago gana sobre patente/DNI porque puede tener dominio + acta + plan de pago.
        pay_hits = _has(f" {subj} {flow} ", ["cupon de pago", "cupón de pago", "pago voluntario", "plan de pago", "pagar multa", "pago de multa", "pago multa", "descuento por pago", "pagó", "pago"])
        if pay_hits:
            return _dec("Infracciones", "Pago de multas", "subject_entity_infracciones_pago_v4_3_12", pay_hits)
        impug_hits = _has(f" {subj} {flow} ", ["descargo", "reclamo", "reclamar", "impugnacion", "impugnación", "impugnar", "acta impugnable", "acta erronea", "acta errónea", "dada de baja", "destruccion total", "destrucción total", "sentencia firme"])
        if impug_hits:
            return _dec("Infracciones", "Acta impugnable o presuntamente errónea", "subject_entity_infracciones_impugnable_v4_3_12", impug_hits)
        if _has_any(grp, ["contravencional"]):
            return _dec("Infracciones", "Contravencional", "subject_entity_infracciones_grupo_contravencional_v4_3_12", ["grupo_contravencional"])
        if _has_plate(subj):
            return _dec("Infracciones", "Consulta de infracciones", "subject_entity_infracciones_patente_v4_3_12", ["patente_detectada"])
        if _has_dni_number(subj):
            return _dec("Infracciones", "Consulta de infracciones", "subject_entity_infracciones_dni_v4_3_12", ["dni_7_8_detectado"])
        if _has_any(subj, ["multa", "multas", "infraccion", "infracción", "acta"]):
            return _dec("Infracciones", "Consulta de infracciones", "subject_entity_infracciones_consulta_v4_3_12", _has(subj, ["multa", "multas", "infraccion", "infracción", "acta"]))

    # ------------------------------------------------------------------
    # 3) Animales y Zoonosis. Rabia/castración/veterinaria deben ganar a Salud/Turnos.
    # ------------------------------------------------------------------
    animal_vax_hits = _has(subj, ["rabia", "contra la rabia", "vacuna rabia", "vacunan", "vacunar", "vacunacion animal", "vacunación animal", "vacuna animal", "vacunas animales", "antirrabica", "antirrábica", "antirrabico", "antirrábico", "campaña contra la rabia", "animalitos"])
    if animal_vax_hits and (_has_any(alltxt, ["mesa zoonosis", "zoonosis", "animal", "animalitos", "perro", "perros", "gato", "gatos", "gata", "mascota", "mascotas", "rabia", "antirrabica", "antirrábica"]) or _has_any(subj, ["rabia", "antirrabica", "antirrábica"])):
        return _dec("Animales y Zoonosis", "Vacunación animal", "subject_entity_zoonosis_vacunacion_v4_3_15", animal_vax_hits)
    castra_hits = _has(subj, [
        "castracion", "castración", "castraciones", "castrar", "castraria", "castraría", "castrarian", "castrarían", "castrariamos", "castraríamos", "castrarlo", "castrarla", "castrarlos", "castrarlas",
        "castren", "castrado", "castrada", "castrados", "castradas", "esterilizacion", "esterilización", "esterilizar",
        "esterilizarlo", "esterilizarla", "esterilizar mascotas", "esterilizar animales", "turno castracion", "turno castración",
        "turno para castrar", "sacar turno para castrar", "turnos castracion", "turnos castración", "castracion canina", "castración canina",
        "castracion felina", "castración felina", "operativo de castracion", "operativo de castración", "campaña de castracion", "campaña de castración",
        "gata a castrar", "gato a castrar", "perro a castrar", "perra a castrar", "quiero castrar", "necesito castrar", "puedo castrar",
    ])
    if castra_hits:
        return _dec("Animales y Zoonosis", "Castración / esterilización", "subject_entity_zoonosis_castracion_v4_3_15", castra_hits)
    vet_hits = _has(subj, [
        "veterinaria zoonosis", "veterinario zoonosis", "veterinarios zoonosis", "ma veterinaria", "municipal veterinaria",
        "veterinaria municipal", "veterinario municipal", "veterinarios municipales", "centro de zoonosis", "zoonosis de municipio demo",
        "veterinaria", "veterinario", "veterinarios", "veterinarias", "atencion veterinaria", "atención veterinaria",
        "centro veterinario", "atencion para mascotas", "atención para mascotas", "salud animal", "guardia veterinaria", "consulta veterinaria",
        "lugar para llevar mascota", "lugar para llevar a mi perro", "lugar para llevar a mi gato", "donde llevo a mi mascota", "donde atienden animales",
    ])
    if vet_hits:
        return _dec("Animales y Zoonosis", "Veterinarios / centros de atención", "subject_entity_zoonosis_veterinaria_v4_3_15", vet_hits)

    # ------------------------------------------------------------------
    # 4) Salud: puente fuerte por Flow Mesa Salud + Turnos/Confirmación.
    # ------------------------------------------------------------------
    # Esta capa reinyecta una regla estructural que no debe depender del default:
    # - especialidad médica explícita => Turnos médicos
    # - estudio/procedimiento médico explícito => Estudios médicos
    # - Mesa Salud + Confirmación/Cancelación de turno => Turnos médicos
    # - Salud Resultados / Recibió link estudio => Estudios médicos
    health_flow = _has_any(flow, ["mesa salud", "salud"])
    center_named_hits = _has(subj, HEALTH_CENTER_NAME_TERMS)
    study_hits_subject = _has(subj, list(MEDICAL_STUDY_EXPLICIT_SUBJECT_TERMS) + list(MEDICAL_STUDY_BASE))
    specialty_hits_subject = _has(subj, MEDICAL_SPECIALTIES_STRONG)
    flow_study_hits = _has(flow, [
        "recibio link estudio", "recibió link estudio", "recibio link de estudio", "recibió link de estudio", "recibio link estudios", "recibió link estudios", "link estudio", "link de estudio", "link estudios", "link de estudios",
        "resultado estudio", "resultados estudio", "resultado medico", "resultado médico", "resultados medicos", "resultados médicos",
    ])
    if health_flow:
        if flow_study_hits:
            return _dec("Salud", "Estudios médicos", "subject_entity_salud_flow_resultados_estudios_v4_3_15", flow_study_hits, 999.0)
        if not center_named_hits or study_hits_subject:
            if study_hits_subject:
                return _dec("Salud", "Estudios médicos", "subject_entity_salud_estudios_medicos_v4_3_15", study_hits_subject)
            if specialty_hits_subject and not has_non_health_turn_object(subj):
                return _dec("Salud", "Turnos médicos", "subject_entity_salud_especialidad_turnos_v4_3_15", specialty_hits_subject)
            flow_turn_hits = _has(flow, [
                "confirmacion de turno", "confirmación de turno", "bot confirmacion de turno", "bot confirmación de turno",
                "cancelacion de turno", "cancelación de turno", "bot cancelacion de turno", "bot cancelación de turno",
                "confirmacion turno", "confirmación turno", "cancelacion turno", "cancelación turno",
            ])
            subject_turn_hits = _has(subj, [
                "turno", "turnos", "sacar turno", "pedir turno", "solicitar turno", "agendar turno",
                "quiero sacar otro turno", "otro turno", "necesito turno", "quiero turno",
            ])
            if (flow_turn_hits or subject_turn_hits) and not has_non_health_turn_object(subj):
                return _dec("Salud", "Turnos médicos", "subject_entity_salud_flow_confirmacion_turnos_v4_3_15", flow_turn_hits + subject_turn_hits, 999.0)
    # Regla global: una especialidad o estudio médico explícito puede clasificar aunque el flow no diga Salud.
    # Corre después de Zoonosis/Auth/Infracciones para no aspirar Inspección vehicular/licencias/castración/etc.
    if study_hits_subject and not center_named_hits:
        return _dec("Salud", "Estudios médicos", "subject_entity_salud_estudios_global_v4_3_15", study_hits_subject, 995.0)
    if specialty_hits_subject and not has_non_health_turn_object(subj):
        return _dec("Salud", "Turnos médicos", "subject_entity_salud_especialidad_global_v4_3_15", specialty_hits_subject, 995.0)

    # ------------------------------------------------------------------
    # 5) Salud por flow muy específico cuando el asunto es ruido.
    # ------------------------------------------------------------------
    if _has_any(flow, ["mesa centros de salud", "centros de salud"]) and not _has_any(subj, ["centro cultural"]):
        if _is_noise_subject(subj) or not subj or _has_any(subj, ["informacion al respecto"]):
            return _dec("Salud", "Centros de salud", "subject_entity_salud_centros_flow_v4_3_12", _has(flow, ["mesa centros de salud", "centros de salud"]))

    # ------------------------------------------------------------------
    # 5) Atención Social por flow mesa específico, cuando el asunto es ruido o compatible.
    # ------------------------------------------------------------------
    cud_hits = _has(alltxt, ["mesa discapacidad", "certificado discapacidad", "certificado unico de discapacidad", "certificado único de discapacidad", "discapacidad"])
    if cud_hits:
        return _dec("Atención Social", "Certificado de discapacidad", "subject_entity_atencion_social_cud_v4_3_12", cud_hits)
    adultos_hits = _has(alltxt, ["mesa adultos mayores", "adultos mayores", "jubilacion", "jubilación", "jubilados", "pension", "pensión"])
    if adultos_hits:
        return _dec("Atención Social", "Jubilaciones / trámites", "subject_entity_atencion_social_adultos_mayores_v4_3_12", adultos_hits)
    ds_hits = _has(alltxt, ["desarrollo social", "mesa desarrollo social", "economia social", "economía social"])
    if ds_hits and not _has_any(subj, ["feria", "ferias", "vender", "vende", "venta", "puesto", "cocas", "cosas de coleccion", "cosas de colección"]):
        return _dec("Atención Social", "Economía social", "subject_entity_atencion_social_economia_social_v4_3_12", ds_hits)

    # ------------------------------------------------------------------
    # 6) Comercios / Educación colisiones.
    # ------------------------------------------------------------------
    # V4.3.15: subcategorías literales/entidades de Comercios antes del default genérico.
    # Orden interno: Libreta Sanitaria y Habilitación de obra ganan sobre Comercios general.
    libreta_hits = _has(subj, ["libreta sanitaria", "libreta de sanidad", "carnet sanitario", "carne sanitario", "carné sanitario", "curso manipulacion de alimentos", "curso manipulación de alimentos", "manipulador de alimentos", "manipuladora de alimentos"])
    if libreta_hits:
        return _dec("Administración y Trámites", "Libreta Sanitaria", "subject_entity_admin_libreta_sanitaria_v4_3_15", libreta_hits)

    habil_obra_hits = _has(subj, ["habilitacion de obra", "habilitación de obra", "habilitaciones de obra", "falta de habilitacion de obra", "falta de habilitación de obra", "obra sin habilitacion", "obra sin habilitación", "permiso de obra", "habilitar obra"])
    if habil_obra_hits or (_has_any(subj, ["habilitacion", "habilitación", "habilitaciones", "habilitar"]) and _has_any(subj, ["obra", "obras", "construccion", "construcción", "planos de obra", "obra particular"])):
        return _dec("Seguridad y Control", "Falta de habilitación de obra", "subject_entity_seguridad_habilitacion_obra_v4_3_15", habil_obra_hits or ["habilitacion+obra"])

    habil_com_hits = _has(subj, ["habilitacion comercial", "habilitación comercial", "habilitaciones comerciales", "habilitacion de comercio", "habilitación de comercio", "habilitacion para comercio", "habilitación para comercio", "habilitacion de local", "habilitación de local", "habilitar comercio", "habilitar local", "habilitar negocio", "permiso comercial", "permiso para local", "permiso para comercio", "alta comercial", "alta de comercio", "habilitacion", "habilitación", "habilitaciones", "habilitar"])
    if habil_com_hits and not _has_any(subj, ["obra", "obras", "construccion", "construcción"]):
        return _dec("Comercios", "Habilitaciones", "subject_entity_comercios_habilitaciones_v4_3_15", habil_com_hits)

    if _has_any(subj, ["seguridad e higiene"]):
        if _has_education_flow(flow) or _has_any(subj, ["estudia", "estudiar", "donde se estudia", "universidad", "carrera", "curso", "se dicta", "se dictan"]):
            return _dec("Educación", "Educación para adultos", "subject_entity_educacion_seguridad_higiene_estudio_v4_3_12", ["seguridad e higiene", "contexto_educativo"])
        return _dec("Comercios", "Seguridad e higiene", "subject_entity_comercios_seguridad_higiene_v4_3_15", ["seguridad e higiene"])

    comercio_general_hits = _has(subj, ["comercio", "comercios", "comerciante", "comerciantes", "local", "locales", "local comercial", "locales comerciales", "actividad comercial", "actividades comerciales", "rubro comercial", "rubro", "comercial", "negocio", "negocios", "local habilitado", "abrir local", "abrir comercio", "abrir negocio", "alta comercio", "alta de comercio"])
    if comercio_general_hits and not (_has_education_flow(flow) or _has_any(subj, ["curso", "carrera", "estudia", "estudiar", "universidad", "libreta sanitaria", "feria", "ferias"])):
        return _dec("Comercios", "Consultas (C)", "subject_entity_comercios_consultas_v4_3_15", comercio_general_hits)

    feria_hits = _has(subj, ["feria", "ferias", "vender", "vende", "venta", "puesto", "anotarme en las ferias", "cosas de coleccion", "cosas de colección"])
    if feria_hits:
        return _dec("Comercios", "Venta en eventos", "subject_entity_comercios_venta_eventos_v4_3_12", feria_hits)

    # ------------------------------------------------------------------
    # 7) Cultura y Eventos.
    # ------------------------------------------------------------------
    if _has_any(subj, ["centro cultural", "centro cultural municipal"]):
        return _dec("Cultura y Eventos", "Consulta (C/E)", "subject_entity_cultura_centro_cultural_v4_3_12", _has(subj, ["centro cultural", "centro cultural municipal"]))
    agenda_hits = _has(subj, ["eventos", "evento", "agenda", "que eventos hay", "qué eventos hay", "que hay para hacer", "qué hay para hacer", "hay para hacer hoy", "esta re aburrido", "está re aburrido"])
    if agenda_hits:
        return _dec("Cultura y Eventos", "Agenda / eventos", "subject_entity_cultura_agenda_eventos_v4_3_12", agenda_hits)
    entrada_hits = _has(subj, ["entrada", "entradas", "cuanto cuesta la entrada", "cuánto cuesta la entrada", "evento cultural", "museo municipal"])
    if entrada_hits:
        return _dec("Cultura y Eventos", "Inscripción / entradas", "subject_entity_cultura_entradas_v4_3_12", entrada_hits)

    # ------------------------------------------------------------------
    # 8) Deportes y Recreación.
    # ------------------------------------------------------------------
    mipoli_hits = _has(subj, ["carnet digital polideportivo", "carnet polideportivo", "mi poli", "mipoli"])
    if mipoli_hits:
        return _dec("Deportes y Recreación", "Mi Poli / gestión", "subject_entity_deportes_mipoli_v4_3_12", mipoli_hits)
    poli_hits = _has(subj, ["polideportivo", "polideportivos", "sede deportiva", "sedes deportivas"])
    if poli_hits or (_has_any(flow, ["mesa deporte", "mesa deportes"]) and _is_noise_subject(subj)):
        return _dec("Deportes y Recreación", "Polideportivos / sedes", "subject_entity_deportes_polideportivos_v4_3_12", poli_hits or _has(flow, ["mesa deporte", "mesa deportes"]))

    # ------------------------------------------------------------------
    # 9) Educación.
    # ------------------------------------------------------------------
    consejo_hits = _has(subj, ["consejo escolar", "consejo escolar municipal", "infraestructura escolar", "habitat y consejo escolar", "hábitat y consejo escolar"])
    if consejo_hits:
        return _dec("Educación", "Infraestructura escolar", "subject_entity_educacion_consejo_escolar_v4_3_12", consejo_hits)
    cursos_hits = _has(subj, ["fly tech", "flytech", "curso", "cursos", "inscribo curso", "inscripcion del curso", "inscripción del curso", "curso de mecanica", "curso de mecánica", "taller", "talleres", "cuando empieza el curso", "cuando comienzan", "cuando comienza"])
    if cursos_hits and (_has_education_flow(flow) or _has_any(subj, ["curso", "cursos", "fly tech", "flytech", "taller", "talleres", "mecanica automotor", "mecánica automotor"])):
        return _dec("Educación", "Capacitación, talleres y cursos", "subject_entity_educacion_cursos_v4_3_12", cursos_hits)
    carreras_hits = _has(subj, ["carreras", "carrera", "cereijo", "universidad", "universidad de campana", "se estudia", "se dictan", "se dicta"])
    if carreras_hits:
        return _dec("Educación", "Educación para adultos", "subject_entity_educacion_adultos_carreras_v4_3_12", carreras_hits)

    # ------------------------------------------------------------------
    # 10) Empleo y Emprendedores.
    # ------------------------------------------------------------------
    cv_hits = _has(subj, ["cv", "curriculum", "currículum", "dejar mi cv", "enviar cv", "mandar cv", "cargar cv", "dejar curriculum", "dejar currículum"])
    if cv_hits:
        return _dec("Empleo y Emprendedores", "Envío de CV / Curriculum Vitae", "subject_entity_empleo_cv_v4_3_12", cv_hits)
    pyme_hits = _has(subj, ["pyme", "pymes", "mipyme", "mi pyme"])
    if pyme_hits:
        return _dec("Empleo y Emprendedores", "Consulta Pymes", "subject_entity_empleo_pymes_v4_3_12", pyme_hits)
    emp_hits = _has(subj, ["emprendedor", "emprendedora", "emprendedores", "emprendedoras", "emprendimiento", "emprendimientos", "emprender", "emprendo", "emprendiendo", "microemprendimiento", "micro emprendimiento"])
    emp_flow_hits = _has(flow, ["mesa emprendedores", "mesa emprendedor", "mesa emprendimiento", "emprendedores"])
    if emp_hits or emp_flow_hits:
        return _dec("Empleo y Emprendedores", "Consulta Emprendedores", "subject_entity_empleo_emprendedores_v4_3_15", emp_hits + emp_flow_hits)
    if _has_any(flow, ["mesa empleo"]) and _is_noise_subject(subj):
        return _dec("Empleo y Emprendedores", "Consulta de vacantes laborales", "subject_entity_empleo_flow_default_v4_3_15", ["flow_empleo_asunto_ruido"], 996.0)

    # ------------------------------------------------------------------
    # 11) Registro Cívico y Elecciones: sólo intención explícita.
    # ------------------------------------------------------------------
    padron_hits = _has(subj, ["donde voto", "dónde voto", "donde votar", "dónde votar", "consulta registro civico", "consulta registro cívico", "registro civico electoral", "registro cívico electoral"])
    if padron_hits:
        return _dec("Registro Cívico y Elecciones", "Consulta registro cívico", "subject_entity_padron_consulta_explicit_v4_3_12", padron_hits)

    # ------------------------------------------------------------------
    # 12) Seguridad y Control y colisiones.
    # ------------------------------------------------------------------
    omic_hits = _has(alltxt, ["mesa defensa al consumidor", "defensa al consumidor", "def al consumidor", "defensa consumidor"])
    if omic_hits:
        return _dec("Seguridad y Control", "Defensa del consumidor", "subject_entity_seguridad_omic_v4_3_12", omic_hits)
    vehiculo_obstruye_hits = _has(subj, ["vehiculo obstruye", "vehículo obstruye", "obstruye la salida", "auto obstruye", "bloquea garage", "bloquea la salida", "obstruye mi garage"])
    if vehiculo_obstruye_hits:
        return _dec("Tránsito y Seguridad Vial", "Vehículo mal estacionado", "subject_entity_transito_vehiculo_obstruye_v4_3_12", vehiculo_obstruye_hits)
    alarma_hits = _has(subj, ["alarma vecinal", "alarma en el barrio", "instalar alarma", "se instale la alarma", "alarma comunitaria"])
    if alarma_hits:
        return _dec("Seguridad y Control", "Control preventivo", "subject_entity_seguridad_alarma_vecinal_v4_3_12", alarma_hits)
    denuncia_hits = _has(subj, ["denuncia", "denunciar", "denuncie", "denuncié", "lo denuncie", "lo denuncié"])
    if denuncia_hits and _has_security_flow(flow):
        return _dec("Seguridad y Control", "Denuncias", "subject_entity_seguridad_denuncias_v4_3_12", denuncia_hits)

    # ------------------------------------------------------------------
    # 13) Sostenible.
    # ------------------------------------------------------------------
    reciclaje_hits = _has(subj, ["punto de reciclaje", "puntos de reciclaje", "reciclaje", "reciclar", "pilas", "baterias", "baterías"])
    if reciclaje_hits:
        return _dec("Sostenible", "Puntos de reciclaje", "subject_entity_sostenible_puntos_reciclaje_v4_3_12", reciclaje_hits)
    contenedor_hits = _has(subj, ["contenedor", "contenedores", "contenedor de basura"])
    if contenedor_hits:
        return _dec("Sostenible", "Contenedores", "subject_entity_sostenible_contenedores_v4_3_12", contenedor_hits)
    # Limpieza es polisémica: puede ser barrido/limpieza urbana, pero también limpieza bucal/dental.
    # No debe ganarle a Mesa Salud + turno. Para Sostenible exigimos contexto de vía pública
    # o una frase urbana explícita, no la palabra "limpieza" aislada.
    limpieza_hits = _has(subj, [
        "barrido", "calle y limpieza", "limpieza de calle", "limpieza calle",
        "limpieza de vereda", "limpieza vereda", "limpieza de plaza", "limpieza plaza",
        "limpieza urbana", "limpieza de espacio publico", "limpieza de espacio público",
    ])
    if limpieza_hits:
        return _dec("Sostenible", "Barrido y limpieza", "subject_entity_sostenible_barrido_limpieza_v4_3_13", limpieza_hits)
    recoleccion_hits = _has(subj, ["recoleccion", "recolección", "no hacen la recoleccion", "no hacen la recolección", "ramas", "remas", "residuos", "basura", "cuando tiro", "cuando las buscan"])
    if recoleccion_hits:
        return _dec("Sostenible", "Recolección de ramas / residuos", "subject_entity_sostenible_recoleccion_v4_3_12", recoleccion_hits)

    # ------------------------------------------------------------------
    # 14) Servicios Públicos.
    # ------------------------------------------------------------------
    saneamiento_hits = _has(subj, ["desague", "desagüe", "destapar desague", "destapar desagüe", "sanja", "zanja", "sanjas", "zanjas", "zanjeo", "pluvial", "boca de tormenta", "sumidero", "alcantarilla", "caño tapado", "cano tapado", "desobstruccion", "desobstrucción", "cloaca", "cloacas", "saneamiento"])
    if saneamiento_hits:
        return _dec("Servicios Públicos", "Cloacas / Saneamiento", "subject_entity_servicios_saneamiento_v4_3_12", saneamiento_hits)

    # ------------------------------------------------------------------
    # 15) Administración / Catastro por partida inmobiliaria.
    #     No confundir con partida de nacimiento/matrimonio/defunción.
    # ------------------------------------------------------------------
    catastro_partida_hits = _has(subj, [
        "numero de partida", "número de partida", "nro de partida", "nro partida", "partida municipal",
        "partida inmobiliaria", "partida catastral", "partida de inmueble", "partida del inmueble",
        "partida de propiedad", "numero partida", "número partida",
    ])
    if catastro_partida_hits or (_has_any(subj, ["partida"]) and _has_any(subj, ["numero", "número", "nro", "inmueble", "propiedad", "catastral", "catastro"])):
        return _dec("Administración y Trámites", "Catastro", "subject_entity_admin_catastro_partida_v4_3_16", catastro_partida_hits or ["partida+catastro_contexto"])

    # ------------------------------------------------------------------
    # 15) Administración / Tributario. Orden: Patentes vehículo > Tributario genérico.
    # ------------------------------------------------------------------
    # Patente municipal/vehicular en trámite: no confundir con boleta tributaria genérica.
    patente_admin_hits = _has(subj, ["boleta de pago patente", "pago patente", "patente municipal", "patente", "dominio"])
    if patente_admin_hits and not infra_flow and not _has_any(subj, ["multa", "infraccion", "infracción", "acta", "fotomulta", "pago voluntario"]):
        return _dec("Administración y Trámites", "Patentes / Inmuebles", "subject_entity_admin_patentes_inmuebles_v4_3_12", patente_admin_hits)

    abl_hits = _has(subj, ["tasa urbana", "a b l", "alumbrado barrido y limpieza", "alumbrado barrido limpieza", "boleta tasa urbana", "factura tasa urbana", "deuda tasa urbana", "pagar tasa urbana", "pago tasa urbana", "cuenta tasa urbana"])
    if abl_hits:
        return _dec("Tributario", "Tasa de servicios urbanos", "subject_entity_tributario_abl_v4_3_15", abl_hits)
    trib_muni_hits = _has(subj, [
        "impuesto municipal", "deuda impuesto municipal", "deuda de impuesto municipal", "deuda municipal", "ver deuda municipal", "quiero ver deuda municipal", "consulta deuda municipal",
        "pagar impuesto municipal", "pago impuesto municipal", "boleta impuesto municipal", "boleta municipal", "factura municipal", "pagar municipio", "pago municipio", "pagar municipalidad",
        "tasa municipal", "tasas municipales", "tasas", "tasa", "tributo municipal", "tributos municipales", "deuda de tasas", "deuda tasas", "consulta de deuda municipal",
        "pago anual", "pago semestral", "pago trimestral", "pago bimestral", "pago mensual", "cuota anual", "cuota semestral",
        "anual municipal", "semestral municipal", "pago anual municipal", "pago semestral municipal", "pagar anual", "pagar semestral",
    ])
    if trib_muni_hits:
        return _dec("Tributario", "Impuesto municipal", "subject_entity_tributario_impuesto_municipal_v4_3_15", trib_muni_hits)
    cert_fiscal_hits = _has(subj, ["certificado fiscal", "condicion fiscal", "condición fiscal", "constancia fiscal", "libre deuda fiscal"])
    if cert_fiscal_hits:
        return _dec("Tributario", "Certificado fiscal", "subject_entity_tributario_certificado_fiscal_v4_3_15", cert_fiscal_hits)
    portal_provincial_hits = _has(subj, ["portal tributario local", "portal tributario local", "entrar a portal tributario local", "ingresar a portal tributario local", "deuda portal tributario local", "boleta portal tributario local", "pagar portal tributario local"])
    if portal_provincial_hits:
        return _dec("Tributario", "Portal tributario local", "subject_entity_tributario_portal_provincial_v4_3_15", portal_provincial_hits)
    trib_general_hits = _has(subj, ["tasas", "tasa", "impuestos", "pagar impuestos", "pago impuestos", "impuesto", "tributos", "tributo", "boleta de impuestos", "factura de impuestos"])
    if trib_general_hits and not patente_admin_hits:
        return _dec("Tributario", "Impuestos (general)", "subject_entity_tributario_impuestos_general_v4_3_15", trib_general_hits)

    regcivil_hits = _has(subj, ["partida de nacimiento", "partida nacimiento", "partida de matrimonio", "partida matrimonio", "partida de defuncion", "partida de defunción", "acta de nacimiento", "acta nacimiento", "certificado de nacimiento", "certificado nacimiento", "registro civil", "defuncion", "defunción", "matrimonio", "matrimonios", "casamiento", "casamientos", "concubinato", "union convivencial", "unión convivencial", "convivencia", "certificado de convivencia", "divorcio", "divorcios"])
    if regcivil_hits:
        return _dec("Administración y Trámites", "Registro civil", "subject_entity_admin_registro_civil_v4_3_12", regcivil_hits)
    lic_hits = _has(subj, ["licencias", "licencia", "licencia de conducir", "registro de conducir", "carnet de conducir", "cedula azul", "cédula azul", "cedula verde", "cédula verde", "examen practico", "examen práctico", "examen de manejo", "prueba de manejo", "prueba practica", "prueba práctica", "manejo", "principiante", "rendir examen", "renovar licencia", "renovar carnet"])
    lic_tramite_exam_hits = _has(subj, ["examen", "exámen", "prueba", "rendir", "practico", "práctico"]) if _has_tramites_flow(flow) else []
    if lic_hits or lic_tramite_exam_hits:
        return _dec("Administración y Trámites", "Licencias / Cédulas", "subject_entity_admin_licencias_cedulas_v4_3_16", lic_hits + lic_tramite_exam_hits)
    doc_hits = _has(subj, ["tramitar dni", "hacer dni", "sacar dni", "turno dni", "turnos dni", "dni", "documento", "pasaporte"])
    doc_negative = _has_any(subj, ["factura", "tasa urbana", "cuenta", "boleta", "deuda", "expediente", "portal de servicios", "contraseña", "acceso", "multa", "libre deuda", "impuesto"])
    if doc_hits and (_has_tramites_flow(flow) or not flow) and not doc_negative:
        return _dec("Administración y Trámites", "Documentos / Pasaportes", "subject_entity_admin_documentos_pasaportes_v4_3_12", doc_hits)
    causa_hits = _has(subj, ["judicial", "polo judicial", "oficio judicial", "causa judicial", "cedula judicial", "cédula judicial", "notificacion judicial", "notificación judicial", "juzgado", "tribunal", "fiscalia", "fiscalía", "expediente judicial", "denuncia judicial", "poder judicial"])
    if causa_hits:
        return _dec("Administración y Trámites", "Causas", "subject_entity_admin_causas_judicial_v4_3_12", causa_hits)

    return None
