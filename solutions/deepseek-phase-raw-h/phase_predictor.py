"""Frozen ten-fold raw_h_mlp ensemble; no fitting at submission time."""
from pathlib import Path
import numpy as np
import torch
from torch import nn


class Head(nn.Module):
    def __init__(self, width=32768, covwidth=14, compression=32, hidden=16):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(width, compression), nn.GELU())
        self.head = nn.Sequential(nn.Linear(compression + covwidth, hidden), nn.GELU(),
                                  nn.Dropout(.1), nn.Linear(hidden, 1))

    def forward(self, x, c):
        return self.head(torch.cat((self.project(x).mean(1), c), 1)).squeeze(-1)


def raw_features(n, mean, m2, prompt_tokens, generated_tokens):
    n = np.asarray(n, dtype=np.int64)
    mean = np.asarray(mean, dtype=np.float32).reshape(4, 36, 4096).copy()
    m2 = np.asarray(m2, dtype=np.float32).reshape(4, 36, 4096).copy()
    if n.shape != (4,) or np.any(n < 0) or not np.isfinite(mean).all() or not np.isfinite(m2).all():
        raise ValueError('invalid phase moments')
    if np.min(m2) < -1e-5:
        raise ValueError('negative M2')
    mean[n == 0] = np.nan
    m2[n == 0] = np.nan
    raw = np.concatenate([np.moveaxis(p, 0, 1).reshape(36, -1) for p in (mean, m2)], axis=1)
    logged = np.sign(raw) * np.log1p(np.abs(raw.astype(np.float64)))
    cov = np.r_[np.log1p([prompt_tokens, generated_tokens]), np.log1p(n), n == 0, n <= 1].astype(np.float64)
    return logged, cov


def transformed(logged, cov, state):
    z = (logged - state['mean']) / state['scale']
    x = np.clip(np.where(np.isfinite(z), z, 0), -20, 20).astype(np.float32)
    c = np.clip((cov - state['cov_mean']) / state['cov_scale'], -20, 20).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(c).all():
        raise ValueError('nonfinite transformed features')
    return torch.from_numpy(x[None]), torch.from_numpy(c[None])


class Ensemble:
    def __init__(self, directory=None):
        directory = Path(directory or Path(__file__).parent / 'artifacts')
        self.members = []
        for fold in range(1, 11):
            with np.load(directory / f'fold-{fold:02d}.npz', allow_pickle=False) as d:
                state = {k: d[k].copy() for k in ('mean', 'scale', 'cov_mean', 'cov_scale')}
                model = Head(width=len(state['mean']), covwidth=len(state['cov_mean']))
                model.load_state_dict({k[7:]: torch.from_numpy(d[k].copy()) for k in d.files if k.startswith('weight:')})
            model.eval()
            self.members.append((model, state))

    def probability(self, n, mean, m2, prompt_tokens, generated_tokens):
        logged, cov = raw_features(n, mean, m2, prompt_tokens, generated_tokens)
        probabilities = []
        with torch.no_grad():
            for model, state in self.members:
                x, c = transformed(logged, cov, state)
                probabilities.append(float(torch.sigmoid(model(x, c)).item()))
        return float(np.mean(probabilities))
