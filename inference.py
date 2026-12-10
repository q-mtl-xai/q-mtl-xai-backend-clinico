
import os
import gc
import glob
import json
import numpy as np
import torch
from models import IschemiaNet, ArrhythmiaNet, load_flex
from preprocessing import preprocess_isquemia, preprocess_arritmia, FS_T
import sqi
from sqi import _find
import xai_engine
from xai_engine import saliency_isquemia, saliency_arritmia, partes_isquemia

torch.set_num_threads(1)
_M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ARR_XAI_ENSAMBLE = os.getenv("ARR_XAI_ENSAMBLE", "1") != "0"      # saliency de arritmias con las 3 semillas
ISQ_XAI_PARTES = os.getenv("ISQ_XAI_PARTES", "1") != "0"          # explicación por partes de isquemia
try:
    CFG = json.load(open(os.path.join(_M, "config_final.json")))
except Exception:
    CFG = {}

TASK_ALIAS = {"isc": "isquemia", "isquemia": "isquemia",
              "latido": "arritmia", "arritmia": "arritmia", "arritmias": "arritmia"}
ARR_CLASSES = ["N", "S", "V", "F"]

# ---------- Isquemia E1 ----------
_ns = json.load(open(os.path.join(_M, "isquemia_norm_stats.json")))
ISQ_MEAN = np.asarray(_find(_ns, ["mean", "mu"]), np.float32).reshape(-1)
ISQ_STD = np.asarray(_find(_ns, ["std", "sd"]), np.float32).reshape(-1)
assert ISQ_MEAN.size == 12 and ISQ_STD.size == 12, "norm_stats debe tener 12 medias y 12 desviaciones"
ISQ_THR = float(_find(CFG.get("isquemia", {}), ["threshold", "umbral", "thr"], 0.56))
isq_model = IschemiaNet()
load_flex(isq_model, torch.load(os.path.join(_M, "isquemia_E1_s42.pt"), map_location="cpu",
                                weights_only=False), "isquemia E1").eval()

# ---------- Arritmias C1 (ensamble de semillas) ----------
RR = json.load(open(os.path.join(_M, "arritmias_rr_stats.json")))
RR_MU = np.asarray(_find(RR, ["mu", "mean"]), np.float32)
RR_SD = np.asarray(_find(RR, ["sd", "std"]), np.float32)
RR_CLIP = float(_find(RR, ["clip"], 6.0))
RR_NAN = float(_find(RR, ["nan", "nan_fill", "fill_nan"], 1.0))
RR_POS = float(_find(RR, ["posinf", "posinf_fill", "fill_posinf"], 5.0))
RR_NEG = float(_find(RR, ["neginf", "neginf_fill", "fill_neginf"], 0.0))
RR_CFG = dict(mu=RR_MU, sd=RR_SD, clip=RR_CLIP, nan=RR_NAN, posinf=RR_POS, neginf=RR_NEG)

arr_models = []
for w in sorted(glob.glob(os.path.join(_M, "arritmias_C1_s*.pt"))):
    m = ArrhythmiaNet(n_feat=len(RR_MU))
    load_flex(m, torch.load(w, map_location="cpu", weights_only=False), os.path.basename(w)).eval()
    arr_models.append(m)
assert arr_models, "No se encontraron arritmias_C1_s*.pt en models/"


def _n(m):
    return sum(p.numel() for p in m.parameters())


INFO = dict(version=CFG.get("version", "final"),
            params=dict(sqi=sqi.N_PARAMS, isquemia=_n(isq_model), arritmias_por_semilla=_n(arr_models[0])),
            isquemia_umbral=ISQ_THR, sqi_tau=sqi.TAU, arritmias_semillas=len(arr_models),
            rr=dict(clip=RR_CLIP, nan=RR_NAN, posinf=RR_POS, neginf=RR_NEG),
            xai=dict(arritmias="saliency del ensamble" if ARR_XAI_ENSAMBLE else "saliency semilla 42",
                     isquemia_partes=bool(ISQ_XAI_PARTES and xai_engine.TPL_OK),
                     plantilla=getattr(xai_engine, "TPL_VERSION", None)))
print(f"[inference] {INFO}")


def _abstain(processed, sqi_label, detail, task):
    return dict(task=task, abstained=True, processed=processed, prediction="NO_APTA", confidence=0.0,
                probabilities={}, sqi=sqi_label, sqi_detail=detail,
                saliency=[0.0] * int(processed.shape[-1]), top_timesteps=[], summary=None, beats=None,
                explicacion_partes=None)


def run_isquemia(signal, fs):
    mv, z = preprocess_isquemia(signal, fs, ISQ_MEAN, ISQ_STD)
    P = sqi.sqi_probs(mv)
    lv = sqi.labels(P)
    sev = float(sqi.severity(P).max())
    detail = dict(niveles_por_derivacion=lv, severidad=round(sev, 3), tau=sqi.TAU)
    if sev >= sqi.TAU:
        detail["mensaje"] = "Calidad insuficiente: repetir la toma."
        return _abstain(mv, sqi.worst(lv), detail, "isquemia")
    with torch.no_grad():
        p = float(torch.sigmoid(isq_model(torch.from_numpy(z)[None]))[0, 0])
    pred = "ISQ" if p >= ISQ_THR else "NORM"
    sal, top = saliency_isquemia(isq_model, z, positive=(pred == "ISQ"))
    partes = None
    if ISQ_XAI_PARTES:
        try:
            partes = partes_isquemia(isq_model, mv, ISQ_MEAN, ISQ_STD, p, ISQ_THR)
        except Exception as e:                                     # la explicación nunca debe tumbar el diagnóstico
            print(f"[xai] explicación por partes falló: {e}")
            partes = dict(disponible=False, mensaje="No se pudo calcular la explicación por partes.")
    gc.collect()
    if "Fair" in lv:
        detail["mensaje"] = "Hay derivaciones con calidad intermedia (Fair)."
    return dict(task="isquemia", abstained=False, processed=mv, prediction=pred,
                confidence=round(p if pred == "ISQ" else 1 - p, 4),
                probabilities={"NORM": round(1 - p, 4), "ISQ": round(p, 4)},
                sqi=sqi.worst(lv), sqi_detail=detail,
                saliency=[round(float(v), 4) for v in sal], top_timesteps=top, summary=None, beats=None,
                explicacion_partes=partes)


def run_arritmia(signal, fs):
    d = preprocess_arritmia(signal, fs, RR_CFG)
    n_w = len(d["filt"]) // 2500
    P = sqi.sqi_probs(d["filt"][:n_w * 2500].reshape(n_w, 2500))
    lv = sqi.labels(P)
    win = np.minimum(d["r250"] // 2500, n_w - 1)
    ok = np.array([lv[w] != "Poor" for w in win])
    detail = dict(niveles_por_ventana_10s=lv, ventanas_poor=lv.count("Poor"),
                  latidos_excluidos=int((~ok).sum()), recortada_a_5_min=bool(d["truncated"]))
    if not ok.any():
        detail["mensaje"] = "Calidad insuficiente en toda la señal: repetir la toma."
        return _abstain(d["s250"], "Poor", detail, "arritmia")

    X, F, r = d["X"][ok], d["F"][ok], d["r250"][ok]
    with torch.no_grad():
        probs = np.mean([torch.softmax(m(torch.from_numpy(X[:, None, :]), torch.from_numpy(F)), 1).numpy()
                         for m in arr_models], axis=0)
    cls = probs.argmax(1)
    counts = {c: int((cls == i).sum()) for i, c in enumerate(ARR_CLASSES)}
    abn = [i for i in (1, 2) if counts[ARR_CLASSES[i]] > 0]          # F no define el resultado principal
    k = max(abn, key=lambda i: counts[ARR_CLASSES[i]]) if abn else 0
    if counts["F"] > 0:
        detail["nota_F"] = (f"{counts['F']} latidos clasificados como F (fusión): clase de baja fiabilidad "
                            "en este modelo, confirmar visualmente.")
    conf = float(probs[cls == k, k].mean())

    sal = saliency_arritmia(arr_models if ARR_XAI_ENSAMBLE else [arr_models[0]], X, F, cls, r, len(d["s250"]))
    gc.collect()
    order = np.argsort(-probs[np.arange(len(cls)), cls])
    abn_beats = [int(r[j]) for j in order if cls[j] != 0][:20]
    top = abn_beats if abn_beats else np.argsort(sal)[-20:][::-1].tolist()
    beats = [dict(t=round(float(rj) / FS_T, 3), clase=ARR_CLASSES[c], conf=round(float(probs[j, c]), 3))
             for j, (rj, c) in enumerate(zip(r, cls))][:2000]
    if lv.count("Poor"):
        detail["mensaje"] = f"Se excluyeron {detail['latidos_excluidos']} latidos de ventanas Poor."
    elif "Fair" in lv:
        detail["mensaje"] = "Hay tramos con calidad intermedia (Fair)."
    return dict(task="arritmia", abstained=False, processed=d["s250"], prediction=ARR_CLASSES[k],
                confidence=round(conf, 4),
                probabilities={c: round(counts[c] / len(cls), 4) for c in ARR_CLASSES},
                sqi=sqi.worst([lv[w] for w in win[ok]]), sqi_detail=detail,
                saliency=[round(float(v), 4) for v in sal], top_timesteps=[int(t) for t in top],
                summary=dict(latidos_analizados=int(len(cls)), conteo=counts,
                             duracion_s=round(len(d["s250"]) / FS_T, 1)),
                beats=beats, explicacion_partes=None)


def detectar_tarea(signal):
    x = np.asarray(signal, dtype=np.float32)
    if x.ndim == 1 or 1 in x.shape:
        return "arritmia"
    if 12 in x.shape:
        return "isquemia"
    raise ValueError(f"Forma {x.shape} no reconocida: envíe 1 derivación (arritmia) o 12 derivaciones (isquemia).")


def run_inference(signal, task, fs):
    if str(task).lower() == "auto":
        t = detectar_tarea(signal)
    else:
        t = TASK_ALIAS.get(str(task).lower())
        if t is None:
            raise ValueError(f"Tarea inválida: {task}. Use 'auto', 'isquemia' o 'arritmia'.")
    out = run_isquemia(signal, fs) if t == "isquemia" else run_arritmia(signal, fs)
    out["task_auto"] = str(task).lower() == "auto"
    return out
