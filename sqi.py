
import os
import json
import numpy as np
import torch
from models import SQICNN, load_flex

_M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _find(d, keys, default=None):
    """Busca la primera clave de 'keys' en un dict anidado."""
    if isinstance(d, dict):
        for k in keys:
            if k in d:
                return d[k]
        for v in d.values():
            r = _find(v, keys, None)
            if r is not None:
                return r
    return default


_ck = torch.load(os.path.join(_M, "sqi_cnn_v2_1.pt"), map_location="cpu", weights_only=False)
SQI_CLASSES = [str(c) for c in _ck.get("classes", ["Good", "Fair", "Poor"])]
SQI_SCALE = float(_ck["scale"])
sqi_model = load_flex(SQICNN(), _ck, "SQI").eval()
N_PARAMS = sum(p.numel() for p in sqi_model.parameters())

with open(os.path.join(_M, "sqi_policy_v2_1.json")) as f:
    POLICY = json.load(f)
TAU = float(_find(POLICY, ["tau"], 1.0))
_IF, _IP = SQI_CLASSES.index("Fair"), SQI_CLASSES.index("Poor")
print(f"[sqi] clases {SQI_CLASSES} | escala {SQI_SCALE:.6f} | tau {TAU} | {N_PARAMS:,} parámetros")


@torch.no_grad()
def sqi_probs(windows):
    """windows: (n, 2500) en mV, filtradas, a 250 Hz -> probabilidades (n, 3)."""
    x = torch.from_numpy((np.asarray(windows, np.float32) / SQI_SCALE)[:, None, :])
    return torch.softmax(sqi_model(x), 1).numpy()


def labels(P):
    return [SQI_CLASSES[i] for i in P.argmax(1)]


def severity(P):
    return P[:, _IF] + 2 * P[:, _IP]


def worst(levels):
    for lv in ("Poor", "Fair", "Good"):
        if lv in levels:
            return lv
    return "Good"
