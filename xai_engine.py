
import numpy as np
import torch
import torch.nn as nn


def _grad_mode(model):
    """La LSTM necesita train() para propagar gradientes; dropout y BatchNorm quedan en eval."""
    model.train()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.BatchNorm1d)):
            m.eval()


def _norm(a):
    m = float(a.max())
    return a / m if m > 0 else a


def saliency_isquemia(model, z, positive, top_k=20):
    _grad_mode(model)
    x = torch.from_numpy(np.asarray(z, np.float32))[None].requires_grad_(True)
    logit = model(x)[0, 0]
    (logit if positive else -logit).backward()
    model.eval()
    s = _norm(x.grad.abs()[0].mean(0).numpy())
    return s, np.argsort(s)[-top_k:][::-1].tolist()


def saliency_arritmia(models, X, F, cls, r250, length, half=125):
    x = torch.from_numpy(X[:, None, :]).requires_grad_(True)
    f = torch.from_numpy(F)
    idx = torch.from_numpy(np.asarray(cls)).long()[:, None]
    total = 0
    for m in models:
        _grad_mode(m)
        total = total + torch.softmax(m(x, f), 1).gather(1, idx).sum()
    total.backward()
    for m in models:
        m.eval()
    g = x.grad.abs()[:, 0].numpy()
    g = g / np.maximum(g.max(1, keepdims=True), 1e-12)
    sal = np.zeros(length, np.float32)
    for gi, r in zip(g, r250):
        sal[r - half:r + half] = np.maximum(sal[r - half:r + half], gi)
    return sal
