"""Exactly one scalar: log1p of raw Unicode character length, including spaces."""
import numpy as np

def lengths(problems):
    if any(not isinstance(p,str) or not p.strip() for p in problems):
        raise ValueError('Problems must be nonempty strings')
    return np.log1p(np.asarray([len(p) for p in problems],dtype=np.float64)).reshape(-1,1)

def weights(groups):
    _,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/counts[inverse].astype(float)
    return w/w.sum()

def scale_train(x,w):
    mean=np.average(x,axis=0,weights=w)
    sd=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),1e-6)
    return mean,sd

def scale(x,mean,sd):
    z=(x-mean)/sd
    if not np.isfinite(z).all():raise ValueError('Nonfinite scalar')
    return z.astype(np.float32)
