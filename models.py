
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        w = F.softmax(self.attention(x), dim=1)
        return (x * w).sum(dim=1), w


class SharedEncoder(nn.Module):
    """CNN (32-64-128, k=5) + BiLSTM 128 + atención + FC 128."""
    def __init__(self, in_channels=1, cnn_filters=(32, 64, 128), lstm_hidden=128, embed_dim=128):
        super().__init__()
        layers, prev = [], in_channels
        for nf in cnn_filters:
            layers += [nn.Conv1d(prev, nf, kernel_size=5, padding=2), nn.BatchNorm1d(nf),
                       nn.ReLU(), nn.MaxPool1d(2)]
            prev = nf
        self.cnn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(cnn_filters[-1], lstm_hidden, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.attention = AttentionPooling(lstm_hidden * 2)
        self.fc = nn.Linear(lstm_hidden * 2, embed_dim)

    def forward(self, x, return_attention=False):
        h = self.cnn(x).transpose(1, 2)
        h, _ = self.lstm(h)
        pooled, w = self.attention(h)
        z = self.fc(pooled)
        return (z, w) if return_attention else z


def make_head(in_dim=128, n=4):
    return nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n))


class ArrhythmiaNet(nn.Module):
    """Arritmias C1: latido (250 muestras) + 16 rasgos RR -> N, S, V, F. 361,541 parámetros."""
    def __init__(self, n_feat=16, embed_dim=128, rr_dim=32):
        super().__init__()
        self.shared_encoder = SharedEncoder(in_channels=1, embed_dim=embed_dim)
        self.rr = nn.ModuleDict({'latido': nn.Sequential(
            nn.Linear(n_feat, rr_dim), nn.ReLU(), nn.Linear(rr_dim, rr_dim), nn.ReLU())})
        self.heads = nn.ModuleDict({'latido': make_head(embed_dim + rr_dim, 4)})

    def forward(self, x, f):
        return self.heads['latido'](torch.cat([self.shared_encoder(x), self.rr['latido'](f)], 1))


class IschemiaNet(nn.Module):
    """Isquemia E1: 12 derivaciones x 2500 muestras -> logit de ISQ. 359,458 parámetros."""
    def __init__(self, embed_dim=128):
        super().__init__()
        self.isc_encoder = SharedEncoder(in_channels=12, embed_dim=embed_dim)
        self.head_isc = make_head(embed_dim, 1)

    def forward(self, x):
        return self.head_isc(self.isc_encoder(x))


class SQICNN(nn.Module):
    """SQI v2.1: 4 bloques conv (16-32-64-64, k=7, pool 4) + promedio y máximo globales. 47,619 parámetros."""
    def __init__(self):
        super().__init__()
        ch, layers = [1, 16, 32, 64, 64], []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv1d(a, b, 7, padding=3), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(4)]
        self.features = nn.Sequential(*layers)
        self.out = nn.Linear(128, 3)

    def forward(self, x):
        h = self.features(x)
        return self.out(torch.cat([h.mean(-1), h.amax(-1)], 1))


def load_flex(model, state_dict, name="modelo"):
    """Carga estricta; si solo difieren los nombres de las capas, asigna por orden y forma."""
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    try:
        model.load_state_dict(state_dict, strict=True)
        return model
    except RuntimeError as err:
        own = model.state_dict()
        src = list(state_dict.items())
        if len(src) == len(own) and all(v.shape == w.shape for (_, v), w in zip(src, own.values())):
            model.load_state_dict({k: v for k, (_, v) in zip(own.keys(), src)}, strict=True)
            print(f"[models] {name}: nombres distintos, pesos asignados por orden (formas idénticas)")
            return model
        raise RuntimeError(f"{name}: los pesos no coinciden con la arquitectura.\n{err}")
