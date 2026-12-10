
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch

FS_T = 250
N10 = 2500          # 10 s a 250 Hz
HALF = 125          # latido = 250 muestras centradas en R
MIN_S, MAX_S = 10, 300


def _check_mv(x):
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError("La señal contiene valores no numéricos (NaN o infinito).")
    if hi - lo < 0.05:
        raise ValueError("La señal es plana o casi plana: revise la conexión de los electrodos.")
    if lo >= -0.01 and hi <= 1.01:
        raise ValueError("La señal parece normalizada a [0, 1]. Envíe la señal original en mV.")


def _fit(x, n):
    """Recorta o completa (repitiendo el borde) el último eje a n muestras."""
    if x.shape[-1] >= n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad, mode="edge")


def filter_ecg(x, fs, axis=-1):
    """Notch 50 Hz + Butterworth 4.º orden 0.5-40 Hz, fase cero (notebooks 05 y 14)."""
    bn, an = iirnotch(50.0, 30.0, fs)
    b, a = butter(4, [0.5 / (fs / 2), 40.0 / (fs / 2)], btype="band")
    x = filtfilt(bn, an, x, axis=axis)
    return filtfilt(b, a, x, axis=axis)


def to_250(x, fs):
    """Remuestrea el último eje a 250 Hz."""
    if fs == FS_T:
        return x
    if fs == 500:                                   # como el notebook 14: diezmado simple
        return x[..., ::2]
    t_old = np.arange(x.shape[-1]) / fs
    t_new = np.arange(0, t_old[-1], 1 / FS_T)
    flat = x.reshape(-1, x.shape[-1])
    out = np.stack([np.interp(t_new, t_old, r) for r in flat])
    return out.reshape(x.shape[:-1] + (len(t_new),))


# ---------- Isquemia ----------
def preprocess_isquemia(signal, fs, mean, std):
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim == 1:
        if x.size % 12:
            raise ValueError("Isquemia requiere 12 derivaciones.")
        x = x.reshape(12, -1)
    if x.shape[0] != 12 and x.shape[1] == 12:
        x = x.T
    if x.shape[0] != 12:
        raise ValueError(f"Forma no válida {x.shape}: se esperan 12 derivaciones.")
    if x.shape[1] / fs < MIN_S - 0.05:
        raise ValueError("Isquemia requiere al menos 10 s de señal.")
    _check_mv(x)
    mv = _fit(to_250(filter_ecg(x, fs, axis=1), fs), N10).astype(np.float32)
    z = ((mv - mean[:, None]) / std[:, None]).astype(np.float32)
    return mv, z


# ---------- Arritmias ----------
def detect_r(x, fs):
    from wfdb import processing
    qrs = processing.xqrs_detect(sig=x, fs=fs, verbose=False)
    if len(qrs) == 0:
        return np.array([], int)
    qrs = processing.correct_peaks(x, qrs, search_radius=int(0.05 * fs),
                                   smooth_window_size=int(0.15 * fs), peak_dir="compare")
    return np.unique(qrs[(qrs >= 0) & (qrs < len(x))])


def rr_features(R):
    """16 rasgos RR por latido; R en segundos (rr_record2/beat_feats2 del notebook 16)."""
    pre = np.diff(R, prepend=np.nan)
    pre[0] = pre[1] if len(pre) > 1 else 0.8
    post = np.append(pre[1:], pre[-1])
    s = pd.Series(pre)
    local = s.rolling(10, min_periods=1).mean().values
    lstd = s.rolling(10, min_periods=2).std().fillna(0).values
    cs = np.concatenate([[0.0], np.cumsum(pre)])
    i_lo, i_hi = np.searchsorted(R, R - 150), np.searchsorted(R, R + 150, side="right")
    avg = (cs[i_hi] - cs[i_lo]) / np.maximum(i_hi - i_lo, 1)
    glob = np.full_like(pre, np.median(pre))
    prev = np.append(pre[0], pre[:-1])
    p, po, lo, ls, av, gl, pv = pre, post, local, lstd, avg, glob, prev
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([p, po, lo, av, p / lo, po / p, p / av, lo / av, p / gl, po / gl,
                         (p - lo) / (ls + 0.02), pv / lo, po / lo, (po - p) / av, ls / lo, av / gl], 1)


def preprocess_arritmia(signal, fs, rr):
    x = np.asarray(signal, dtype=np.float64).squeeze()
    if x.ndim != 1:
        raise ValueError("Arritmias requiere una sola derivación (MLII).")
    if len(x) / fs < MIN_S - 0.05:
        raise ValueError("Arritmias requiere al menos 10 s de señal (recomendado: 1 a 5 min).")
    _check_mv(x)
    truncated = len(x) / fs > MAX_S
    if truncated:
        x = x[:int(MAX_S * fs)]

    R = detect_r(x, fs)
    if len(R) < 3:
        raise ValueError("No se detectaron suficientes latidos en la señal.")

    # Latidos: señal sin filtrar, interpolación lineal a 250 Hz, min-max por latido (notebooks 03b y 16)
    t_old = np.arange(len(x)) / fs
    s250 = np.interp(np.arange(0, t_old[-1], 1 / FS_T), t_old, x)
    r250 = np.round(R * FS_T / fs).astype(int)
    ok = (r250 - HALF >= 0) & (r250 + HALF <= len(s250))
    if ok.sum() == 0:
        raise ValueError("Los latidos detectados están demasiado cerca de los bordes.")
    X = np.stack([s250[p - HALF:p + HALF] for p in r250[ok]])
    lo_, hi_ = X.min(1, keepdims=True), X.max(1, keepdims=True)
    X = ((X - lo_) / np.maximum(hi_ - lo_, 1e-8)).astype(np.float32)

    F = np.nan_to_num(rr_features(R / fs)[ok], nan=rr["nan"], posinf=rr["posinf"], neginf=rr["neginf"])
    F = np.clip((F - rr["mu"]) / rr["sd"], -rr["clip"], rr["clip"]).astype(np.float32)

    filt = to_250(filter_ecg(x, fs), fs)              # para el SQI (en mV)
    filt = _fit(filt, max(N10, len(filt))).astype(np.float32)
    return dict(s250=s250.astype(np.float32), filt=filt, X=X, F=F, r250=r250[ok], truncated=truncated)
