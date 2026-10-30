"""One scalar: log1p of raw Unicode character count; no token/text semantics."""
import numpy as np

def lengths(problems, kind='characters'):
    if any(not isinstance(p, str) or not p.strip() for p in problems):
        raise ValueError('Every problem must be a nonempty string')
    if kind == 'characters':
        values = [len(p) for p in problems]
    elif kind == 'words':
        values = [len(p.split()) for p in problems]
    else:
        raise ValueError(kind)
    return np.log1p(np.asarray(values, dtype=np.float64)).reshape(-1, 1)

def fit_scale(x, weights):
    mean = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.average((x - mean)**2, axis=0, weights=weights))
    return mean, np.maximum(sd, 1e-6)

def apply_scale(x, mean, sd):
    z = (x - mean) / sd
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite scaled lengths')
    return z.astype(np.float32)
