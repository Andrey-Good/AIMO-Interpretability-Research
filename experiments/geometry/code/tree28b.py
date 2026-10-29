"""Exp 28b (Andrey 29.10): the trees of exp 28 on a BALANCED split - half of the nonrobust and half of the robust tasks train,
the other half is the test (trees need more tasks than 2-3 nonrobust ones). All 31 subsets, boosting depth 1-4 (leaf 5) and one
tree of depth 2; on the same splits the logistic regression on the same subset and on [moment, memory path, cluster count]
(exp 27 recommendation). 300 splits.
usage: tree28b.py <qwen_tab> <labels-qwen.csv (ours)> <labels-org dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import select22 as S
from combo27 import FEATS, NAMES, SUBSETS, label
from tree28 import MODELS, REC
from joblib import Parallel, delayed

MODELS = dict(MODELS, **{"boost depth 4": ("gb", dict(max_depth=4, min_samples_leaf=5))})
N_SPLIT = 300


def run(X, y, c, model, kw, seed=28):
    warnings.filterwarnings("ignore"); Xc = X[:, list(c)]
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); T = np.zeros((N_SPLIT, 3))
    for j in range(N_SPLIT):
        tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
        te = np.setdiff1d(np.r_[pos, neg], tr); yt = y[tr].astype(float); one = np.ones(len(tr)); a = lambda p: S.auc(p, y[te] == 1, y[te] == 0)[0]
        T[j, 0] = a(H.fit_predict(model, Xc[tr], yt, one, Xc[te], kw))
        if model == "gb" and kw["max_depth"] == 1:          # LR baselines once per subset (same splits for every model)
            A, B = H._prep(Xc[tr], Xc[te]); T[j, 1] = a(S.lr2(A[None], yt, one, B[None])[0])
            A, B = H._prep(X[tr][:, list(REC)], X[te][:, list(REC)]); T[j, 2] = a(S.lr2(A[None], yt, one, B[None])[0])
    return T


def main(tab, ours, orgdir, out):
    S.low_priority(); t0 = time.time(); res = {"n_split": N_SPLIT, "labels": {}}
    for lname in ("ours", "org 0.10", "org 0.20"):
        d = M.load(tab, ours if lname == "ours" else os.path.join(orgdir, "labels-qwen-org%s.csv" % lname[4:]))
        y = np.where(d["W"] == 0, -1, d["hard"]) if lname != "ours" else d["hard"]
        X = np.column_stack([M.feat(d, FEATS[n]) for n in NAMES])
        jobs = [(mn, c) for mn in MODELS for c in SUBSETS]
        outs = dict(zip(jobs, Parallel(n_jobs=6)(delayed(run)(X, y, c, *MODELS[mn]) for mn, c in jobs)))
        lr = {c: outs[("stumps", c)][:, 1] for c in SUBSETS}; rec = outs[("stumps", SUBSETS[0])][:, 2]
        r = dict(n_train_pos=int((y == 1).sum()) // 2, n_test_pos=int((y == 1).sum()) - int((y == 1).sum()) // 2,
                 lr_rec_test_auc=round(float(np.median(rec)), 3), models={}, lr_same_subset={})
        for c in SUBSETS:
            r["lr_same_subset"][label(c)] = round(float(np.median(lr[c])), 3)
        for (mn, c), T in outs.items():
            r["models"].setdefault(mn, {})[label(c)] = dict(test_auc=round(float(np.median(T[:, 0])), 3),
                                                             beats_lr_same=round(float(np.mean(T[:, 0] > lr[c])), 3),
                                                             beats_lr_rec=round(float(np.mean(T[:, 0] > rec)), 3))
        res["labels"][lname] = r
        print("%s: train %d nonrobust, test %d; LR [moment, memory path, cluster count] test AUC %.3f (%.0fs)" % (lname, r["n_train_pos"],
              r["n_test_pos"], r["lr_rec_test_auc"], time.time() - t0), flush=True)
        for mn, sub in r["models"].items():
            for nm, e in sorted(sub.items(), key=lambda x: -x[1]["test_auc"])[:5]:
                print("  %-16s %-50s test auc %.3f (LR same %.3f) beats LR same %.2f beats LR rec %.2f" % (mn, nm, e["test_auc"],
                      r["lr_same_subset"][nm], e["beats_lr_same"], e["beats_lr_rec"]), flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
