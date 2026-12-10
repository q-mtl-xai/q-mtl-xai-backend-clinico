
import os
import io
import time
import uuid
import numpy as np
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client

from inference import run_inference, INFO
from llm_explainer import explain_result
from auth import hash_password, verify_password, create_access_token, get_current_doctor
from schemas import (
    DoctorRegister, DoctorLogin, TokenResponse,
    PatientCreate, PatientResponse,
    StudyAnalyzeRequest, StudyResponse,
    ExplainRequest, ExplainResponse,
    PredictRequest, PredictResponse,
    StudyUpdateRequest, StudyVoidRequest,
)

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

app = FastAPI(title="Q-MTL-XAI Clinical API", version="4.4.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_OUT_KEYS = ("task", "abstained", "prediction", "confidence", "probabilities", "sqi", "sqi_detail",
             "saliency", "top_timesteps", "summary", "beats", "explicacion_partes")


def _run_inference(signal, task, sampling_rate):
    try:
        return run_inference(signal, task, sampling_rate)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True, "device": "cpu",
            "llm_available": bool(os.getenv("GEMINI_API_KEY", "")), "models": INFO}


# ---------- AUTH ----------
@app.post("/auth/register", response_model=TokenResponse)
def register(req: DoctorRegister):
    existing = supabase.table("doctors").select("*").eq("email", req.email).execute()
    if existing.data:
        raise HTTPException(400, "Email ya registrado")
    payload = {"email": req.email, "password_hash": hash_password(req.password),
               "full_name": req.full_name or "Doctor", "medical_license": req.medical_license}
    doctor = supabase.table("doctors").insert(payload).execute().data[0]
    token = create_access_token({"sub": doctor["id"], "email": doctor["email"]})
    return TokenResponse(access_token=token, doctor_id=doctor["id"], full_name=doctor.get("full_name", "Doctor"))


@app.post("/auth/login", response_model=TokenResponse)
def login(req: DoctorLogin):
    try:
        res = supabase.table("doctors").select("*").eq("email", req.email).execute()
        if not res.data:
            raise HTTPException(401, "Credenciales inválidas")
        doctor = res.data[0]
        hashed = doctor.get("password_hash") or doctor.get("password")
        if not hashed or not verify_password(req.password, hashed):
            raise HTTPException(401, "Credenciales inválidas")
        token = create_access_token({"sub": doctor["id"], "email": doctor["email"]})
        return TokenResponse(access_token=token, doctor_id=doctor["id"], full_name=doctor.get("full_name", "Doctor"))
    except HTTPException:
        raise
    except Exception as e:
        print(f"[Auth Error] {e}")
        raise HTTPException(500, "Error interno del servidor")


# ---------- PACIENTES ----------
@app.post("/patients", response_model=PatientResponse)
def create_patient(req: PatientCreate, doctor=Depends(get_current_doctor)):
    if supabase.table("patients").select("*").eq("dni", req.dni).execute().data:
        raise HTTPException(400, "DNI ya registrado")
    payload = {"doctor_id": doctor["sub"], "dni": req.dni, "full_name": req.full_name,
               "birth_date": req.birth_date, "gender": req.gender}
    return PatientResponse(**supabase.table("patients").insert(payload).execute().data[0])


@app.get("/patients/by-dni/{dni}", response_model=PatientResponse)
def get_patient_by_dni(dni: str, doctor=Depends(get_current_doctor)):
    res = supabase.table("patients").select("*").eq("dni", dni).execute()
    if not res.data:
        raise HTTPException(404, "Paciente no encontrado")
    return PatientResponse(**res.data[0])


@app.get("/patients/{patient_id}/studies")
def list_studies(patient_id: str, doctor=Depends(get_current_doctor)):
    res = (supabase.table("studies").select("*").eq("patient_id", patient_id)
           .order("study_date", desc=True).execute())
    return {"studies": res.data}


# ---------- ANÁLISIS CON PERSISTENCIA ----------
@app.post("/studies/analyze", response_model=StudyResponse)
def analyze_study(req: StudyAnalyzeRequest, doctor=Depends(get_current_doctor)):
    t0 = time.time()
    result = _run_inference(req.signal, req.task, req.sampling_rate)
    latency_ms = (time.time() - t0) * 1000

    study_id = str(uuid.uuid4())
    buf = io.BytesIO()
    np.save(buf, result["processed"])
    storage_path = f"{req.patient_id}/{study_id}.npy"
    try:
        supabase.storage.from_("ecg-files").upload(
            storage_path, buf.getvalue(), {"content-type": "application/octet-stream", "upsert": "true"})
    except Exception as e:
        print(f"[warn] Storage upload falló: {e}")

    record = {
        "id": study_id, "patient_id": req.patient_id, "doctor_id": doctor["sub"],
        "signal_file_path": storage_path, "ai_prediction": result["prediction"],
        "ai_confidence": result["confidence"], "sqi_score": result["sqi"],
        "medical_validation": req.medical_validation, "medical_notes": req.medical_notes,
        "saliency_data": result["saliency"], "top_timesteps": result["top_timesteps"],
        "task": result["task"],
        "xai_partes": result.get("explicacion_partes"),
    }
    try:
        supabase.table("studies").insert(record).execute()
    except Exception as e:                       # la tabla aún no tiene la columna xai_partes: se guarda sin ella
        if "xai_partes" not in str(e):
            raise
        print("[warn] la tabla studies no tiene la columna xai_partes; se guarda el estudio sin ella")
        record.pop("xai_partes")
        supabase.table("studies").insert(record).execute()

    return StudyResponse(study_id=study_id, patient_id=req.patient_id,
                         latency_ms=round(latency_ms, 2), llm_explanation=None, llm_source=None,
                         **{k: result[k] for k in _OUT_KEYS})


# ---------- PREDICCIÓN SIN PERSISTENCIA ----------
@app.post("/predict", response_model=PredictResponse)
def predict_only(req: PredictRequest, doctor=Depends(get_current_doctor)):
    t0 = time.time()
    result = _run_inference(req.signal, req.task, req.sampling_rate)
    return PredictResponse(latency_ms=round((time.time() - t0) * 1000, 2), **{k: result[k] for k in _OUT_KEYS})


# ---------- DETALLE DE UN ESTUDIO ----------
@app.get("/studies/{study_id}")
def get_study(study_id: str, doctor=Depends(get_current_doctor)):
    res = supabase.table("studies").select("*").eq("id", study_id).execute()
    if not res.data:
        raise HTTPException(404, "Estudio no encontrado")
    return res.data[0]


@app.get("/studies/{study_id}/signal")
def get_study_signal(study_id: str, doctor=Depends(get_current_doctor)):
    res = supabase.table("studies").select("signal_file_path").eq("id", study_id).execute()
    if not res.data:
        raise HTTPException(404, "Estudio no encontrado")
    try:
        file_bytes = supabase.storage.from_("ecg-files").download(res.data[0]["signal_file_path"])
        return {"signal": np.load(io.BytesIO(file_bytes), allow_pickle=False).tolist()}
    except Exception as e:
        raise HTTPException(500, f"Error al descargar la señal: {str(e)}")


# ---------- EXPLICACIÓN ASISTIDA ----------
@app.post("/studies/explain", response_model=ExplainResponse)
def explain_study(req: ExplainRequest, doctor=Depends(get_current_doctor)):
    r = explain_result(prediction=req.prediction, confidence=req.confidence, sqi=req.sqi,
                       top_timesteps=req.top_timesteps, task=req.task, partes=req.explicacion_partes,
                       summary=req.summary)
    return ExplainResponse(explicacion=r["explicacion"], source=r["source"])


@app.post("/studies/{study_id}/explain", response_model=ExplainResponse)
def explain_study_by_id(study_id: str, doctor=Depends(get_current_doctor)):
    res = supabase.table("studies").select("*").eq("id", study_id).execute()
    if not res.data:
        raise HTTPException(404, "Estudio no encontrado")
    study = res.data[0]
    if study.get("llm_explanation"):
        return ExplainResponse(explicacion=study["llm_explanation"], source=study.get("llm_source", "llm"))
    r = explain_result(prediction=study["ai_prediction"], confidence=study.get("ai_confidence") or 0.0,
                       sqi=study.get("sqi_score") or "Fair", top_timesteps=study.get("top_timesteps") or [],
                       task=study.get("task") or "isquemia", partes=study.get("xai_partes"))
    supabase.table("studies").update({"llm_explanation": r["explicacion"], "llm_source": r["source"]}) \
        .eq("id", study_id).execute()
    return ExplainResponse(explicacion=r["explicacion"], source=r["source"])


# ---------- EDICIÓN Y ANULACIÓN ----------
@app.patch("/studies/{study_id}")
def update_study_validation(study_id: str, req: StudyUpdateRequest, doctor=Depends(get_current_doctor)):
    if not supabase.table("studies").select("id").eq("id", study_id).execute().data:
        raise HTTPException(404, "Estudio no encontrado")
    supabase.table("studies").update({"medical_validation": req.medical_validation,
                                      "medical_notes": req.medical_notes}).eq("id", study_id).execute()
    return {"status": "ok", "message": "Validación y notas actualizadas"}


@app.patch("/studies/{study_id}/void")
def void_study(study_id: str, req: StudyVoidRequest, doctor=Depends(get_current_doctor)):
    if not supabase.table("studies").select("id").eq("id", study_id).execute().data:
        raise HTTPException(404, "Estudio no encontrado")
    supabase.table("studies").update({"medical_validation": "Anulado", "void_reason": req.void_reason}) \
        .eq("id", study_id).execute()
    return {"status": "ok", "message": "Estudio anulado correctamente"}
