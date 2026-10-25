# Does the slow component drift away at long lags? MSD of 64-token block means vs 2*variance (= uncorrelated level).
import sys
import numpy as np
import torch
sys.argv, recs = sys.argv[:1], sys.argv[1:]
import importlib.util, os
spec = importlib.util.spec_from_file_location("rsc", os.path.join(os.path.dirname(__file__), "real_slow_component.py"))
src = open(spec.origin, encoding="utf-8").read().split("for rec_name in sys.argv[1:]:")[0]
exec(src)
for rec_name in recs:
    tid, ids, X = load(rec_name)
    print(f"\n#### {tid}: {len(ids)} generated tokens")
    for l in LAYERS:
        x = X[l]; nrm = x.norm(dim=1); x = x[nrm <= 10 * nrm.median()]
        Z = (x - x.mean(0)) / (x.std(0) + 1e-6)
        for w in (64,):
            M = block_means(Z, w)
            ref = 2 * float(M.var(0).sum())
            lags = [s for s in (1, 2, 4, 8, 16, 32, 64, 128) if s < M.shape[0] // 2]
            r = [float((M[s:] - M[:-s]).pow(2).sum(1).mean()) / ref for s in lags]
            print(f"  layer {l}, w={w} ({M.shape[0]} blocks): MSD/(2 var) at lag " +
                  ", ".join(f"{s*w}tok={v:.2f}" for s, v in zip(lags, r)))
