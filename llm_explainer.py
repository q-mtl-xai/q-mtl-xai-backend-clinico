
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


def _build_rules_explanation(prediction, confidence, sqi, top_timesteps, task):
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
    if pred == "isq":
        hallazgo, foco = "Posible isquemia miocárdica (infarto o cambios ST-T)", "segmento ST y onda T"
        accion = ("Revisar derivaciones buscando elevación o depresión del ST e inversión de T. "
                  "Correlacionar con la clínica y considerar troponinas.")
    elif pred == "norm":
        hallazgo, foco = "Sin hallazgos isquémicos relevantes", "trazado basal"
        accion = "Correlacionar con síntomas; si la sospecha clínica es alta, repetir el ECG o ampliar estudios."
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

    conf = (f"alta ({confidence:.1%})" if confidence >= 0.85 else
            f"moderada ({confidence:.1%})" if confidence >= 0.65 else
            f"baja ({confidence:.1%}) — interpretar con cautela")
    calidad = {"Good": "Good — señal de buena calidad",
               "Fair": "Fair — calidad intermedia, revisar posibles artefactos",
               "Poor": "Poor — baja calidad, considerar repetir la toma"}.get(sqi, sqi)

    return (f"- **Hallazgo:** {hallazgo}\n"
            f"- **Confianza:** {conf}\n"
            f"- **Segmento analizado:** {foco} (t≈{', '.join(str(t) for t in top_s)} s)\n"
            f"- **Calidad de señal (SQI):** {calidad}\n"
            f"- **Sugerencia clínica:** {accion}\n\n"
            f"*Esta es una interpretación asistida generada automáticamente; no constituye un diagnóstico clínico.*")


def _build_llm_prompt(prediction, confidence, sqi, top_timesteps, task):
    fs = 250
    top_s = [round(t / fs, 2) for t in top_timesteps[:5]]
    nombre = NOMBRES.get(prediction.lower(), prediction)
    return f"""Eres un cardiólogo asistente que ayuda a interpretar análisis automáticos de ECG.

Datos del análisis:
- Tarea: {task}
- Predicción del modelo: {nombre}
- Confianza: {confidence:.2%}
- Calidad de señal (SQI): {sqi}
- Instantes con mayor peso en la explicación (segundos): {top_s}

FORMATO DE SALIDA OBLIGATORIO: EXACTAMENTE 4 viñetas, sin párrafos:

- **Hallazgo:** [la predicción y su interpretación clínica breve]
- **Confianza:** [alta/moderada/baja + porcentaje, con nota si es <65%]
- **Segmento analizado:** [qué parte del ECG sustenta la predicción: ST, onda T, QRS, onda P, intervalo RR]
- **Sugerencia clínica:** [qué revisar o correlacionar, 1-2 frases]

Reglas: no escribas párrafos, no inventes datos, no des diagnóstico definitivo.
La última línea, separada por una línea en blanco, debe ser exactamente:
"*Esta es una interpretación asistida generada automáticamente; no constituye un diagnóstico clínico.*"
"""


def explain_result(prediction, confidence, sqi, top_timesteps, task="isquemia"):
    if prediction.lower() != "no_apta":
        client = _get_client()
        if client is not None:
            try:
                resp = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=_build_llm_prompt(prediction, confidence, sqi, top_timesteps, task))
                texto = (resp.text or "").strip()
                if texto:
                    return {"explicacion": texto, "source": "llm"}
            except Exception as e:
                print(f"[LLM] Fallo Gemini, usando reglas: {e}")
    return {"explicacion": _build_rules_explanation(prediction, confidence, sqi, top_timesteps, task),
            "source": "rules"}
