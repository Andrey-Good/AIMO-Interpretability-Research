"""Exp 32, last check: do the two halves of the signal add up in leave-one-block-out?  Olmo's own top 3 (O-lens signed sum, chosen
inside every fold) plus the pooled logistic regression of the other three models on their top 50 (X-lens; Olmo labels never used,
so its scores do not change under the null). Score = sum of the two standardised LOO scores (and weights 1:2, 2:1). Null: Olmo
labels permuted inside source, the O-part re-chosen in every fold (200 copies).
usage: combo32.py <out_dir> [n_null] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
W = ((1, 1), (1, 2), (2, 1))


def o3(Mo, have, cgrp, y, src, dup):
    lab = np.flatnonzero(y >= 0); s = np.full(len(y), np.nan)
    for t in lab:
        z = L.fold_o(Mo, y, src, dup, t); top = P.top_list(np.abs(z), have, cgrp, 3); sg = np.sign(z[top]); sg[sg == 0] = 1
        s[t] = (Mo[top, t] * sg).sum() / np.sqrt(3)
    return s


def mix(a, b):
    z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    return np.array([(wa * z(a) + wb * z(b)) / np.hypot(wa, wb) for wa, wb in W] + [z(a), z(b)])


def null_one(Mo, have, cgrp, y, src, dup, xs, k):
    yp = P.permute_src(np.random.default_rng(90000 + k), y, src)       # the same permutations as loo32
    return L.metrics(mix(o3(Mo, have, cgrp, yp, src, dup), xs), yp, src)


def main(out, n_null=200, n_jobs=10):
    d, Mo, have, oth, names, cgrp = L.setup(out); y, src, dup = d["y"], d["src"], d["dup"]
    xs = np.load(os.path.join(out, "loo32_lr.npz"))["S"][L.LENSES.index("X"), L.KS_LR.index(50)]
    A, LL = L.metrics(mix(o3(Mo, have, cgrp, y, src, dup), xs), y, src)
    NL = Parallel(n_jobs=n_jobs)(delayed(null_one)(Mo, have, cgrp, y, src, dup, xs, k) for k in range(n_null))
    NA = np.array([n[0] for n in NL]); NLL = np.array([n[1] for n in NL]); res = {}
    labels = ["O3 + Xlr50 (%d:%d)" % w for w in W] + ["O3 alone", "Xlr50 alone"]
    for j, lb in enumerate(labels):
        pa = (1 + (NA[:, j] >= A[j]).sum()) / (1 + n_null); pl = (1 + (NLL[:, j] >= LL[j]).sum()) / (1 + n_null)
        res[lb] = dict(auc=float(A[j]), ll=float(LL[j]), null_auc=[float(np.median(NA[:, j])), float(np.percentile(NA[:, j], 95))], p_auc=float(pa),
                       null_ll=[float(np.median(NLL[:, j])), float(np.percentile(NLL[:, j], 95))], p_ll=float(pl))
        print("%-20s AUC %.3f (null %.3f / 95%% %.3f, p %.3f) | LL %+5.1f%% (null %+.1f%% / %+.1f%%, p %.3f)" % (
            lb, A[j], *res[lb]["null_auc"], pa, LL[j], *res[lb]["null_ll"], pl), flush=True)
    json.dump(res, open(os.path.join(out, "combo32.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 10)
