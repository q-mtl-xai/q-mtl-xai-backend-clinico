
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, find_peaks


def _grad_mode(model):
    """La LSTM necesita train() para propagar gradientes; dropout y BatchNorm quedan en eval."""
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.BatchNorm1d)):
            m.eval()


def _norm(a):
    m = float(a.max())
    return a / m if m > 0 else a


# =====================================================================================================
# 1. Saliency (mapa punto a punto)
# =====================================================================================================
def saliency_isquemia(model, z, positive, top_k=20):
    _grad_mode(model)
    x = torch.from_numpy(np.asarray(z, np.float32))[None].requires_grad_(True)
    logit = model(x)[0, 0]
    (logit if positive else -logit).backward()
    model.eval()
    s = _norm(x.grad.abs()[0].mean(0).numpy())
    del x, logit
    return s, np.argsort(s)[-top_k:][::-1].tolist()


def saliency_arritmia(models, X, F, cls, r250, length, half=125, chunk=32):
    """Saliency por latido sobre P(clase predicha) PROMEDIO de los modelos dados (ensamble = mapa más estable,
    nb07 Fig. 02). Se calcula en bloques de 'chunk' latidos para limitar memoria."""
    models = models if isinstance(models, (list, tuple)) else [models]
    G = np.zeros(X.shape, np.float32)
    for m in models:
        _grad_mode(m)
    for i in range(0, len(X), chunk):
        x = torch.from_numpy(X[i:i + chunk, None, :]).requires_grad_(True)
        f = torch.from_numpy(F[i:i + chunk])
        idx = torch.from_numpy(np.asarray(cls[i:i + chunk])).long()[:, None]
        p = sum(torch.softmax(m(x, f), 1).gather(1, idx) for m in models) / len(models)
        p.sum().backward()
        G[i:i + chunk] = x.grad.abs()[:, 0].numpy()
        del x, f, idx, p
    for m in models:
        m.eval()
    G = G / np.maximum(G.max(1, keepdims=True), 1e-12)
    sal = np.zeros(length, np.float32)
    for gi, r in zip(G, r250):
        sal[r - half:r + half] = np.maximum(sal[r - half:r + half], gi)
    return sal


# =====================================================================================================
# 2. Isquemia por partes del ECG (nb07 v3.1, celdas 3.1, 3.5 y 3.10)
#    Se "normaliza" cada parte (grupo de derivaciones × P/QRS/ST/T) reemplazándola por la misma parte de un latido
#    normal de referencia ajustado a los tiempos de ESTE ECG, y se mide cuánto baja la evidencia del modelo.
#    Resultado: "lo que más pesó" y "P(isquemia) si esa parte fuera normal" (explicación contrafactual).
# =====================================================================================================
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NOMBRE_SEG = {"P": "la onda P", "QRS": "el complejo QRS", "ST": "el segmento ST", "T": "la onda T"}
NOMBRE_GRUPO = {"inferior": "inferiores", "lateral": "laterales", "anterior": "anteriores", "aVR": "aVR"}
_DIR = os.path.dirname(os.path.abspath(__file__))
TPL_OK = False
for _p in (os.path.join(_DIR, "plantilla_normal_isq.npz"), os.path.join(_DIR, "models", "plantilla_normal_isq.npz")):
    if os.path.exists(_p):
        _d = np.load(_p, allow_pickle=False)
        TPL = _d["TPL"].astype(np.float32)
        REF_KN = _d["REF_KN"].astype(np.float64)
        _on, _j, _te = (int(v) for v in _d["FIJO"])
        FIJO = dict(on=_on, j=_j, tend=_te)
        FS, I0, ANTES, DESPUES = int(_d["FS"]), int(_d["I0"]), int(_d["ANTES"]), int(_d["DESPUES"])
        GM_ARR = _d["GM"].astype(np.float32)                         # (4, 12)
        GRUPOS = [str(g) for g in _d["GRUPOS"]]
        SEGS = [str(s) for s in _d["SEGS"]]
        MIN_LO = float(_d["MIN_LO"])
        TPL_VERSION = str(_d["version"])
        TPL_OK = True
        break
if TPL_OK:
    JUGADORES = [(g, k) for g in range(len(GRUPOS)) for k in range(len(SEGS))]       # 16 partes
    NOM_J = [f"{GRUPOS[g]} · {SEGS[k]}" for g, k in JUGADORES]
    print(f"[xai] latido normal de referencia cargado ({TPL_VERSION}) · {len(NOM_J)} partes")
else:
    print("[xai] ⚠️ falta plantilla_normal_isq.npz: la explicación por partes de isquemia queda desactivada")


ZONA_GRIS = 0.25        # resultado normal con P(isquemia) >= 0.25: se informa qué parte lo acerca a isquemia


def MS(ms):
    return int(round(ms * FS / 1000))


def _picos_r(ii):
    b, a = butter(2, [5 / (FS / 2), 15 / (FS / 2)], btype="band")
    e = filtfilt(b, a, ii) ** 2
    pk, _ = find_peaks(e, distance=int(0.3 * FS), height=0.25 * np.percentile(e, 99.5))
    w = int(0.04 * FS)
    return np.unique(np.array([max(p - w, 0) + int(np.argmax(np.abs(ii[max(p - w, 0):p + w]))) for p in pk], int))


def delinear(mv):
    """Inicio del QRS, punto J y fin de la T sobre el latido mediano (12 derivaciones). Igual que nb07 3.1."""
    mv = np.asarray(mv, np.float64)
    T = mv.shape[1]
    R = _picos_r(mv[1])
    if len(R) < 2:
        return None
    Rc = R[(R - ANTES >= 0) & (R + DESPUES <= T)]
    if len(Rc) < 2:
        return None
    med = np.median(np.stack([mv[:, r - ANTES:r + DESPUES] for r in Rc]), 0)
    d = np.convolve(np.abs(np.diff(med, axis=1)).sum(0), np.ones(3) / 3, "same")
    base = np.percentile(d, 10)
    a = I0 - MS(80) + int(np.argmax(d[I0 - MS(80):I0 + MS(20)]))
    b = I0 - MS(20) + int(np.argmax(d[I0 - MS(20):I0 + MS(100)]))
    top = max(d[a], d[b])
    thr = base + 0.10 * (top - base)

    def quieto(i, paso, n):
        return all(0 <= j < len(d) and d[j] <= thr for j in (i + paso * k for k in range(n)))
    on = min(a, b)
    while on > I0 - MS(160) and not quieto(on - 1, -1, MS(12)):
        on -= 1
    off = max(a, b)
    while off < I0 + MS(200) and not quieto(off, 1, MS(16)):
        off += 1
    bl = med[:, max(on - MS(40), 0):max(on - MS(10), 1)].mean(1, keepdims=True)
    rms = np.sqrt(((med - bl) ** 2).mean(0))
    a, b = off + MS(80), min(off + MS(450), med.shape[1] - 2)
    tend = I0 + FIJO["tend"]
    if b - a > 5:
        tp = a + int(np.argmax(rms[a:b]))
        sl = np.diff(rms[tp:b + 1])
        if len(sl) and sl.min() < 0:
            k = int(np.argmin(sl))
            nivel = np.median(rms[max(on - MS(60), 0):max(on - MS(10), 1)])
            tend = int(round(tp + k + (nivel - rms[tp + k]) / sl[k]))
            tend = int(np.clip(tend, tp + MS(20), b))
    qrs_ms, qt_ms = (off - on) * 1000 / FS, (tend - on) * 1000 / FS
    ok = 60 <= qrs_ms <= 200 and 260 <= qt_ms <= 560
    rel = dict(on=on - I0, j=off - I0, tend=tend - I0) if ok else dict(FIJO)
    return dict(R=R, rel=rel, ok=ok, qrs_ms=qrs_ms, qt_ms=qt_ms)


def _limites(info):
    on, j, te = info["rel"]["on"], info["rel"]["j"], info["rel"]["tend"]
    st_fin = min(j + MS(80), j + max((te - j) // 2, 1))
    return [(on - MS(200), on - MS(30)), (on, j), (j, st_fin), (st_fin, te)]


def _mascaras(info, T):
    W = np.zeros((4, T), np.float32)
    tp = MS(12)
    rampa = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, tp + 2)[1:-1])).astype(np.float32)
    for r in info["R"]:
        for k, (a, b) in enumerate(_limites(info)):
            a_, b_ = r + a, r + b
            lo, hi = max(a_, 0), min(b_, T)
            if hi > lo:
                W[k, lo:hi] = 1
            for idx, v in zip(range(a_ - tp, a_), rampa):
                if 0 <= idx < T:
                    W[k, idx] = max(W[k, idx], v)
            for idx, v in zip(range(b_, b_ + tp), rampa[::-1]):
                if 0 <= idx < T:
                    W[k, idx] = max(W[k, idx], v)
    return W


def _linea_base(mv, info):
    T, R, on = mv.shape[1], info["R"], info["rel"]["on"]
    base = np.stack([mv[:, max(r + on - MS(40), 0):max(r + on - MS(10), 1)].mean(1) for r in R], 1)
    idx = np.searchsorted((R[1:] + R[:-1]) / 2, np.arange(T))
    return base[:, idx].astype(np.float32)


def _nudos(rel):
    on, j, te = rel["on"], rel["j"], rel["tend"]
    st_fin = min(j + MS(80), j + max((te - j) // 2, 1))
    k = np.array([-ANTES, max(on - MS(200), -ANTES + 2), on, j, st_fin, te, DESPUES - 1], float)
    for i in range(1, len(k)):
        k[i] = max(k[i], k[i - 1] + 1)
    return k


def _plantilla(mv, info, Ri):
    T, R = mv.shape[1], info["R"]
    kn = _nudos(info["rel"])
    idx = np.searchsorted(R[1:] + info["rel"]["on"] - MS(220), np.arange(T), side="right")
    src = np.interp(np.arange(T) - R[idx], kn, REF_KN) + I0
    L = TPL.shape[1]
    return (Ri + np.stack([np.interp(src, np.arange(L), m) for m in TPL])).astype(np.float32)


def _evidencia(p, positiva):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    lo = np.log(p / (1 - p))
    return lo if positiva else -lo


def _nombre_parte(g, k):
    grupo, seg = GRUPOS[g], SEGS[k]
    der = [LEADS[i] for i in np.where(GM_ARR[g] > 0)[0]]
    if grupo == "aVR":
        return f"{NOMBRE_SEG[seg]} en aVR", der
    return f"{NOMBRE_SEG[seg]} en derivaciones {NOMBRE_GRUPO[grupo]} ({', '.join(der)})", der


@torch.no_grad()
def partes_isquemia(model, mv, mean, std, p0, umbral, k=3):
    """Explicación por partes del ECG para el modelo de isquemia. mv: (12, 2500) en mV (preprocesado);
    p0: P(isquemia) del ECG original. Devuelve un dict serializable o None si no se puede delimitar."""
    if not TPL_OK:
        return None
    mv = np.asarray(mv, np.float32)
    info = delinear(mv)
    if info is None:
        return dict(disponible=False, mensaje="No se detectaron latidos suficientes para explicar por partes.")
    W = _mascaras(info, mv.shape[1])
    Rt = _plantilla(mv, info, _linea_base(mv, info))
    var = np.stack([mv * (1 - GM_ARR[g][:, None] * W[s][None, :]) + Rt * (GM_ARR[g][:, None] * W[s][None, :])
                    for g, s in JUGADORES])
    z = ((var - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    pv = torch.sigmoid(model(torch.from_numpy(z))[:, 0]).numpy().astype(np.float64)
    positiva = p0 >= umbral
    ef = _evidencia(p0, positiva) - _evidencia(pv, positiva)                  # caída de la evidencia (log-odds)
    top = []
    if positiva:
        # Isquemia: ¿qué parte sostiene la decisión? (si fuera normal, P(isquemia) bajaría)
        orden = [j for j in np.argsort(-ef) if ef[j] >= MIN_LO][:k]
        sentido = "sostiene_isquemia"
    elif p0 >= ZONA_GRIS:
        # Normal pero cerca del umbral: ¿qué parte acerca el ECG a isquemia? (si fuera normal, P(isquemia) bajaría)
        orden = [j for j in np.argsort(ef) if -ef[j] >= MIN_LO][:k]
        sentido = "acerca_a_isquemia"
    else:
        orden, sentido = [], "normal_claro"
    for j in orden:
        g, s = JUGADORES[j]
        texto, der = _nombre_parte(g, s)
        top.append(dict(parte=NOM_J[j], grupo=GRUPOS[g], segmento=SEGS[s], derivaciones=der, texto=texto,
                        caida_logodds=round(float(abs(ef[j])), 3), p_si_normal=round(float(pv[j]), 4),
                        cambia_decision=bool((pv[j] >= umbral) != positiva)))
    if positiva and top:
        t0 = top[0]
        frase = (f"Lo que más sostiene el resultado de isquemia es {t0['texto']}: si esa parte fuera normal, "
                 f"P(isquemia) pasaría de {p0:.2f} a {t0['p_si_normal']:.2f}"
                 + (" y el resultado cambiaría." if t0["cambia_decision"] else "."))
    elif positiva:
        frase = ("Ninguna parte del ECG, por sí sola, cambia de forma clara el resultado de isquemia: "
                 "la evidencia está repartida.")
    else:
        frase = f"No se reconoció un patrón isquémico (P(isquemia) = {p0:.2f})."
        if sentido == "acerca_a_isquemia" and top:
            t0 = top[0]
            frase += (f" El resultado está cerca del umbral ({umbral:.2f}); lo que más acerca el ECG a isquemia es "
                      f"{t0['texto']}: si esa parte fuera normal, P(isquemia) bajaría a {t0['p_si_normal']:.2f}.")
        elif sentido == "acerca_a_isquemia":
            frase += f" Está cerca del umbral ({umbral:.2f}), pero ninguna parte por sí sola lo acerca claramente a isquemia."
    return dict(disponible=True, metodo="normalizar cada parte con un latido normal de referencia (nb07 v3.1)",
                unidad="log-odds de la clase predicha", p_original=round(float(p0), 4), sentido=sentido,
                top=top, frase=frase,
                efectos={NOM_J[j]: round(float(ef[j]), 3) for j in range(len(NOM_J))},
                p_si_normal={NOM_J[j]: round(float(pv[j]), 4) for j in range(len(NOM_J))},
                delimitacion=dict(ok=bool(info["ok"]), qrs_ms=round(float(info["qrs_ms"]), 1),
                                  qt_ms=round(float(info["qt_ms"]), 1),
                                  r_s=[round(float(r) / FS, 3) for r in info["R"]],
                                  segmentos_ms={SEGS[i]: [round(a * 1000 / FS), round(b * 1000 / FS)]
                                                for i, (a, b) in enumerate(_limites(info))}),
                aviso=("El modelo reconoce sobre todo cambios de la onda T y ondas Q (patrón de infarto establecido "
                       "o alteración ST-T); es poco sensible a la elevación aguda del ST."))
