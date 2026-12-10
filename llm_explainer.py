
import os

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
_client = None

NOMBRES = {"isq": "isquemia", "norm": "ECG sin isquemia", "n": "latidos normales (N)",
           "s": "latidos supraventriculares (S)", "v": "latidos ventriculares (V)",
           "f": "latidos de fusión (F)", "no_apta": "señal no apta para diagnóstico"}


def _get_client():
    global _client
    if _client is not None:
        return _client
    if not GEMINI_API_KEY:
        return None
    try:
        from google import genai
        _client = genai.Client(api_key=GEMINI_API_KEY)
        return _client
    except Exception as e:
        print(f"[LLM] No se pudo inicializar Gemini: {e}")
        return None


def _total_len(task, top_timesteps):
    if task in ("isc", "isquemia"):
        return 2500
    return max(list(top_timesteps) + [1]) + 1


AVISO_ST = ("El modelo reconoce sobre todo cambios de la onda T y ondas Q (infarto establecido o alteración ST-T) "
            "y es poco sensible a la elevación aguda del ST")


def _partes_txt(partes):
    """Texto corto con lo que más pesó en isquemia (explicación por partes del backend)."""
    if not partes or not partes.get("disponible"):
        return None
    top = partes.get("top") or []
    p0 = partes.get("p_original")
    sentido = partes.get("sentido", "sostiene_isquemia")
    if sentido == "normal_claro":
        return f"no se reconoció un patrón isquémico en ninguna parte del ECG (P(isquemia) = {p0:.2f})"
    if sentido == "acerca_a_isquemia":
        if not top:
            return (f"resultado normal cerca del umbral (P(isquemia) = {p0:.2f}); ninguna parte por sí sola "
                    "lo acerca claramente a isquemia")
        return (f"resultado normal cerca del umbral (P(isquemia) = {p0:.2f}); lo que más lo acerca a isquemia: "
                + "; ".join(f"{t['texto']} (si fuera normal, P(isquemia) bajaría a {t['p_si_normal']:.2f})"
                            for t in top[:2]))
    if not top:
        return "ninguna parte del ECG, por sí sola, cambia de forma clara el resultado"
    return "; ".join(f"{t['texto']} (si fuera normal, P(isquemia) pasaría de {p0:.2f} a {t['p_si_normal']:.2f})"
                     for t in top[:2])


def _conteo_txt(summary):
    if not summary or not summary.get("conteo"):
        return None
    c = summary["conteo"]
    return (f"{summary.get('latidos_analizados', sum(c.values()))} latidos analizados: "
            + ", ".join(f"{k} {v}" for k, v in c.items()))


def _build_rules_explanation(prediction, confidence, sqi, top_timesteps, task, partes=None, summary=None):
    pred = prediction.lower()
    fs = 250
    total = _total_len(task, top_timesteps)
    top_s = [round(t / fs, 2) for t in top_timesteps[:3]] or ["—"]

    if pred == "no_apta":
        return ("- **Hallazgo:** La calidad de la señal no permite un diagnóstico confiable.\n"
                "- **Confianza:** no aplica (el sistema se abstuvo).\n"
                "- **Segmento analizado:** ninguno.\n"
                "- **Sugerencia clínica:** Repetir la toma revisando electrodos, contacto y movimiento del paciente.\n\n"
                "*Esta es una interpretación asistida generada automáticamente; no constituye un diagnóstico clínico.*")
    pt = _partes_txt(partes)
    if pred == "isq":
        hallazgo = "Posible patrón isquémico (infarto establecido o alteración ST-T)"
        foco = pt or "onda T y complejo QRS"
        accion = ("Revisar en esas derivaciones la onda T (aplanada o invertida) y la presencia de ondas Q. "
                  "Correlacionar con la clínica y considerar troponinas.")
    elif pred == "norm":
        hallazgo, foco = "Sin patrón isquémico reconocido por el modelo", pt or "trazado completo"
        accion = (f"{AVISO_ST}: un resultado normal no descarta un infarto agudo con elevación del ST; "
                  "ante dolor torácico, revisar el ST manualmente y repetir el ECG.")
    elif pred == "v":
        hallazgo, foco = "Latidos ventriculares prematuros (V)", "complejo QRS ancho"
        accion = "Cuantificar la carga de latidos V; considerar Holter de 24 h si son frecuentes o sintomáticos."
    elif pred == "s":
        hallazgo, foco = "Latidos supraventriculares prematuros (S)", "onda P adelantada e intervalo RR corto"
        accion = "Suelen ser benignos; descartar desencadenantes (cafeína, estrés, electrolitos)."
    elif pred == "f":
        hallazgo, foco = "Posibles latidos de fusión (F)", "morfología intermedia del QRS"
        accion = "Clase poco fiable en este modelo: confirmar visualmente."
    elif pred == "n":
        hallazgo, foco = "Ritmo con latidos normales", "complejos QRS"
        accion = "Sin latidos anómalos detectados en el tramo analizado."
    else:
        hallazgo, foco = f"Clase '{prediction}'", "patrón general"
        accion = "Requiere revisión por especialista en cardiología."
    ct = _conteo_txt(summary)
    if ct and pred in ("v", "s", "f", "n"):
        foco = f"{foco}; {ct}"

    conf = (f"alta ({confidence:.1%})" if confidence >= 0.85 else
            f"moderada ({confidence:.1%})" if confidence >= 0.65 else
            f"baja ({confidence:.1%}) — interpretar con cautela")
    calidad = {"Good": "Good — señal de buena calidad",
               "Fair": "Fair — calidad intermedia, revisar posibles artefactos",
               "Poor": "Poor — baja calidad, considerar repetir la toma"}.get(sqi, sqi)

    return (f"- **Hallazgo:** {hallazgo}\n"
            f"- **Confianza:** {conf}\n"
            f"- **Segmento analizado:** {foco}" + ("" if pt else f" (t≈{', '.join(str(t) for t in top_s)} s)") + "\n"
            f"- **Calidad de señal (SQI):** {calidad}\n"
            f"- **Sugerencia clínica:** {accion}\n\n"
            f"*Esta es una interpretación asistida generada automáticamente; no constituye un diagnóstico clínico.*")


def _build_llm_prompt(prediction, confidence, sqi, top_timesteps, task, partes=None, summary=None):
    fs = 250
    top_s = [round(t / fs, 2) for t in top_timesteps[:5]]
    nombre = NOMBRES.get(prediction.lower(), prediction)
    extra = ""
    pt = _partes_txt(partes)
    if pt:
        extra += f"- Explicación por partes del ECG (prueba contrafactual con un latido normal): {pt}\n"
    if task in ("isc", "isquemia"):
        extra += f"- Limitación conocida del modelo: {AVISO_ST}.\n"
    ct = _conteo_txt(summary)
    if ct:
        extra += f"- Conteo de latidos: {ct}\n"
    p_isq = (partes or {}).get("p_original") if isinstance(partes, dict) else None
    if p_isq is not None:
        extra += f"- Probabilidad de isquemia P(isquemia): {float(p_isq):.2f}\n"
    linea_t = "" if pt else f"- Instantes con mayor peso en la explicación (segundos): {top_s}\n"
    return f"""Eres un cardiólogo asistente que ayuda a interpretar análisis automáticos de ECG.

Datos del análisis:
- Tarea: {task}
- Predicción del modelo: {nombre}
- Confianza = probabilidad que el modelo asigna a SU predicción ({nombre}): {confidence:.2%}
- Calidad de señal (SQI): {sqi}
{linea_t}{extra}
FORMATO DE SALIDA OBLIGATORIO: EXACTAMENTE 4 viñetas, sin párrafos:

- **Hallazgo:** [la predicción y su interpretación clínica breve]
- **Confianza:** [alta (≥85%), moderada (65-85%) o baja (<65%) + el porcentaje de confianza; es la probabilidad de la clase predicha, no de isquemia]
- **Segmento analizado:** [si hay explicación por partes, úsala tal cual y NO cites segundos; si no, qué parte del ECG sustenta la predicción]
- **Sugerencia clínica:** [qué revisar o correlacionar, 1-2 frases]

Reglas: no escribas párrafos, no inventes datos, no des diagnóstico definitivo. En isquemia, si el resultado es
normal, recuerda en la sugerencia que no descarta un infarto agudo con elevación del ST. No menciones umbrales
que no estén en los datos.
La última línea, separada por una línea en blanco, debe ser exactamente:
"*Esta es una interpretación asistida generada automáticamente; no constituye un diagnóstico clínico.*"
"""


def explain_result(prediction, confidence, sqi, top_timesteps, task="isquemia", partes=None, summary=None):
    if prediction.lower() != "no_apta":
        client = _get_client()
        if client is not None:
            try:
                resp = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=_build_llm_prompt(prediction, confidence, sqi, top_timesteps, task, partes, summary))
                texto = (resp.text or "").strip()
                if texto:
                    return {"explicacion": texto, "source": "llm"}
            except Exception as e:
                print(f"[LLM] Fallo Gemini, usando reglas: {e}")
    return {"explicacion": _build_rules_explanation(prediction, confidence, sqi, top_timesteps, task, partes, summary),
            "source": "rules"}
