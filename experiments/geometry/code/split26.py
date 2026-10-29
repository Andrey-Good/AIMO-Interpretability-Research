"""Exp 26 (Andrey 29.10): the Qwen sets of exp 25 with a SMALL training part and a LARGE test part.
Organizer labels .10 (15 nonrobust) and .20 (7), ours (6) for reference; excluded / band tasks are left out of both parts.
One split: k nonrobust + m robust tasks at random -> training (no hyper-parameters: lr2 with C = 1 as in exp 22-25, so no
validation part is needed), all the other tasks -> test. 500 splits; per split the test AUC of the set.
Null of the same split: the set with its ADDED inputs permuted inside each source (base kept; for a single feature = pure
noise) -> does the addition rank the unseen test tasks better than noise? Reported: median test AUC [5%; 95%], null median,
share of splits where the set beats its null, and where it beats its base.
This guards against fitting the model on few tasks. It does NOT undo the earlier choice of the features on our labels: most
test positives were positives (nonrobust or band) when the features were picked (exps 19-22).
usage: split26.py <qwen_tab> <labels-qwen.csv (ours)> <labels-org dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import select22 as S
from qorg25 import SETS
from joblib import Parallel, delayed

N_SPLIT, M_NEG = 500, 35
PLANS = {"org 0.10": (3, 7), "org 0.20": (2, 3), "ours": (2, 3)}   # nonrobust tasks in training: small, larger


def one_set(X, nb, y, src, k, seed):
    """all splits of one set: test AUC of the set, of its base, and of the set with the added rows permuted inside source"""
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.full((N_SPLIT, 3), np.nan)
    for j in range(N_SPLIT):
        tr = np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, M_NEG, replace=False)]
        te = np.setdiff1d(np.r_[pos, neg], tr)
        pm = np.arange(len(y))
        for g in (0, 1):
            ix = np.flatnonzero(src == g); pm[ix] = rng.permutation(ix)
        Z = np.c_[X[:, :nb], X[pm, nb:]]
        for c, (A, cols) in enumerate(((X, slice(None)), (X, slice(0, nb)), (Z, slice(None)))):
            if c == 1 and nb == 0:
                continue
            a, b = H._prep(A[tr][:, cols], A[te][:, cols])
            p = S.lr2(a[None], y[tr].astype(float), np.ones(len(tr)), b[None])[0]
            out[j, c] = S.auc(p, y[te] == 1, y[te] == 0)[0]
    return out


def main(tab, ours, orgdir, out):
    S.low_priority(); t0 = time.time()
    d0 = M.load(tab, ours); src = d0["src"].astype(int); res = {"n_split": N_SPLIT, "m_neg_train": M_NEG, "labels": {}}
    for lname, ks in PLANS.items():
        d = M.load(tab, ours if lname == "ours" else os.path.join(orgdir, "labels-qwen-org%s.csv" % lname[4:]))
        y = np.where(d["W"] == 0, -1, d["hard"]) if lname != "ours" else d["hard"]      # -1 = band / excluded: in neither part
        r = dict(n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()), plans={})
        for k in ks:
            jobs = [(name, np.column_stack([M.feat(d, c) for c in b + a]), len(b)) for name, (b, a) in SETS.items()]
            outs = Parallel(n_jobs=6)(delayed(one_set)(X, nb, y, src, k, 26 + i) for i, (_, X, nb) in enumerate(jobs))
            pr = {}
            for (name, _, nb), o in zip(jobs, outs):
                q = lambda v: [round(float(np.nanpercentile(v, 5)), 3), round(float(np.nanpercentile(v, 95)), 3)]
                e = dict(auc=round(float(np.median(o[:, 0])), 3), ci90=q(o[:, 0]), null=round(float(np.median(o[:, 2])), 3),
                         beats_null=round(float(np.mean(o[:, 0] > o[:, 2])), 3))
                if nb:
                    e.update(base=round(float(np.median(o[:, 1])), 3), beats_base=round(float(np.mean(o[:, 0] > o[:, 1])), 3))
                pr[name] = e
            r["plans"]["train %d nonrobust + %d robust" % (k, M_NEG)] = pr
            print("%s: train %d nr + %d r, test %d nr + %d r (%.0fs)" % (lname, k, M_NEG, r["n_pos"] - k, r["n_neg"] - M_NEG, time.time() - t0), flush=True)
            for name, e in pr.items():
                print("  %-50s test AUC %.2f [%.2f; %.2f] null %.2f beats null %.2f%s" % (name[:50], e["auc"], e["ci90"][0], e["ci90"][1], e["null"],
                      e["beats_null"], "  base %.2f beats base %.2f" % (e["base"], e["beats_base"]) if "base" in e else ""), flush=True)
        res["labels"][lname] = r
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
