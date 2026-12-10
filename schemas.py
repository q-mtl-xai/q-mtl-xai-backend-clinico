
from pydantic import BaseModel
from typing import List, Union, Optional


class DoctorRegister(BaseModel):
    email: str
    password: str
    full_name: str
    medical_license: Optional[str] = None


class DoctorLogin(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    doctor_id: str
    full_name: str


class PatientCreate(BaseModel):
    dni: str
    full_name: str
    birth_date: Optional[str] = None
    gender: Optional[str] = None


class PatientResponse(BaseModel):
    id: str
    dni: str
    full_name: str
    birth_date: Optional[str]
    gender: Optional[str]
    doctor_id: str


class StudyAnalyzeRequest(BaseModel):
    patient_id: str
    signal: Union[List[float], List[List[float]]]
    task: str = "auto"              # auto: 1 derivación → arritmia, 12 → isquemia
    sampling_rate: int = 250
    medical_validation: Optional[str] = "Pendiente"
    medical_notes: Optional[str] = ""


class StudyResponse(BaseModel):
    study_id: str
    patient_id: str
    task: Optional[str] = None
    abstained: bool = False
    prediction: str
    confidence: float
    probabilities: dict
    sqi: str
    sqi_detail: Optional[dict] = None
    saliency: List[float]
    top_timesteps: List[int]
    summary: Optional[dict] = None
    beats: Optional[list] = None
    explicacion_partes: Optional[dict] = None
    latency_ms: float
    llm_explanation: Optional[str] = None
    llm_source: Optional[str] = None


class ExplainRequest(BaseModel):
    prediction: str
    confidence: float
    sqi: str
    top_timesteps: List[int]
    task: str = "isquemia"
    explicacion_partes: Optional[dict] = None      # isquemia: lo que más pesó (nb07 v3.1)
    summary: Optional[dict] = None                 # arritmias: conteo de latidos


class ExplainResponse(BaseModel):
    explicacion: str
    source: str


class PredictRequest(BaseModel):
    signal: Union[List[float], List[List[float]]]
    task: str = "auto"              # auto: 1 derivación → arritmia, 12 → isquemia
    sampling_rate: int = 250


class PredictResponse(BaseModel):
    task: Optional[str] = None
    abstained: bool = False
    prediction: str
    confidence: float
    probabilities: dict
    sqi: str
    sqi_detail: Optional[dict] = None
    saliency: List[float]
    top_timesteps: List[int]
    summary: Optional[dict] = None
    beats: Optional[list] = None
    explicacion_partes: Optional[dict] = None
    latency_ms: float


class StudyUpdateRequest(BaseModel):
    medical_validation: str
    medical_notes: Optional[str] = ""


class StudyVoidRequest(BaseModel):
    void_reason: str
