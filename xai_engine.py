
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
    del x, logit
    return s, np.argsort(s)[-top_k:][::-1].tolist()


def saliency_arritmia(model, X, F, cls, r250, length, half=125, chunk=32):
    """Saliency por latido con UN modelo, en bloques de 'chunk' latidos para limitar memoria."""
    G = np.zeros(X.shape, np.float32)
    _grad_mode(model)
    for i in range(0, len(X), chunk):
        x = torch.from_numpy(X[i:i + chunk, None, :]).requires_grad_(True)
        f = torch.from_numpy(F[i:i + chunk])
        idx = torch.from_numpy(np.asarray(cls[i:i + chunk])).long()[:, None]
        torch.softmax(model(x, f), 1).gather(1, idx).sum().backward()
        G[i:i + chunk] = x.grad.abs()[:, 0].numpy()
        del x, f, idx
    model.eval()
    G = G / np.maximum(G.max(1, keepdims=True), 1e-12)
    sal = np.zeros(length, np.float32)
    for gi, r in zip(G, r250):
        sal[r - half:r + half] = np.maximum(sal[r - half:r + half], gi)
    return sal
