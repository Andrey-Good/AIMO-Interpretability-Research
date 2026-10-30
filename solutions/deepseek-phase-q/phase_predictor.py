"""Q mean/sample variance, exact historical phase_0_h depth GRU."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

CONSTANT_MASK = np.array([0, 0, 0, 1, 0, 0, 0, 1], dtype=np.float64)

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(8192, 32), nn.GELU())
        self.depth = nn.GRU(32, 16, batch_first=True)
        self.head = nn.Sequential(nn.Linear(24, 16), nn.GELU(), nn.Dropout(.1), nn.Linear(16, 1))

    def forward(self, x, c):
        _, h = self.depth(self.project(x))
        return self.head(torch.cat((h[-1], c), 1)).squeeze(-1)

def logged_features(n, mean, m2):
    mean = np.asarray(mean, dtype=np.float32).reshape(36, 4096).copy()
    m2 = np.asarray(m2, dtype=np.float32).reshape(36, 4096)
    if n < 1 or not np.isfinite(mean).all() or not np.isfinite(m2).all() or np.min(m2) < -1e-5:
        raise ValueError('invalid Q moments')
    # Historical arithmetic rounds sample variance to FP32 before signed log.
    variance = (m2.astype(np.float64) / max(n - 1, 1)).astype(np.float32)
    if n <= 1:
        variance[:] = np.nan
    raw = np.concatenate((mean, variance), axis=1)
    return np.sign(raw) * np.log1p(np.abs(raw.astype(np.float64)))

class Predictor:
    def __init__(self, directory=None):
        path = Path(directory or Path(__file__).parent / 'artifacts') / 'full-data.npz'
        with np.load(path, allow_pickle=False) as data:
            self.state = {k: data[k].copy() for k in ('mean', 'scale', 'cov_mean', 'cov_scale')}
            # Historic familyweights are normalized in FP32; their sum can
            # differ from1 by ~1e-8. Keep exact storedmean/SD for inference.
            if not np.allclose(self.state['cov_mean'], CONSTANT_MASK, rtol=0, atol=1e-6):
                raise ValueError('nonconstant training masks require a different serving protocol')
            self.model = Head()
            self.model.load_state_dict({k[7:]: torch.from_numpy(data[k].copy()) for k in data.files if k.startswith('weight:')})
        self.model.eval()

    def probability(self, n, mean, m2):
        if n <= 1:
            raise ValueError('Q with <=1 token lies outside prepared support')
        logged = logged_features(n, mean, m2)
        z = (logged - self.state['mean']) / self.state['scale']
        x = np.clip(np.where(np.isfinite(z), z, 0), -20, 20).astype(np.float32)
        # All eight masks are constant in all428 training cases. R/A/G masks
        # are unavailable before generation and are held at training constants.
        c = np.clip((CONSTANT_MASK - self.state['cov_mean']) / self.state['cov_scale'], -20, 20).astype(np.float32)[None]
        with torch.inference_mode():
            p = float(torch.sigmoid(self.model(torch.from_numpy(x[None]), torch.from_numpy(c))).item())
        if not np.isfinite(p):
            raise ValueError('nonfinite probability')
        return p
