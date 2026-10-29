"""Exp 28 (Andrey 29.10): exp 27 with trees instead of logistic regression.
The same 31 subsets of the five Qwen features, boosting (HistGB, 80 trees, lr 0.05, l2 1) of depth 1 (stumps), 2 and 3 with
leaf 5 (leaf 20 of the DeepSeek model cannot split on 6-15 nonrobust tasks), and one decision tree of depth 2 (leaf 5).
Same checks as exp 27: out of fold 5-fold x 20 (LL, AUC) and small train / big test (the same 500 splits as exp 27: same seed
and draw order); per split also the logistic regression on [moment, memory path, cluster count] (exp 27 recommendation) ->
share of splits where the tree model beats it.
usage: tree28.py <qwen_tab> <labels-qwen.csv (ours)> <labels-org dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import select22 as S
from combo27 import FEATS, NAMES, SUBSETS, PLANS, N_SPLIT, M_NEG, REPS, label
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

MODELS = {"stumps": ("gb", dict(max_depth=1, min_samples_leaf=5)), "boost depth 2": ("gb", dict(max_depth=2, min_samples_leaf=5)),
          "boost depth 3": ("gb", dict(max_depth=3, min_samples_leaf=5)), "one tree depth 2": ("tree", dict(max_depth=2, min_samples_leaf=5))}
REC = (0, 1, 2)                                     # LR [moment, memory path, cluster count]


def run(X, L, y, k, c, model, kw):
    warnings.filterwarnings("ignore"); Xc = X[:, list(c)]
    P = np.zeros(len(y))
    for r in range(REPS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Xc, L["strat"]):
            P[te] += H.fit_predict(model, Xc[tr], L["s"][tr], L["w"][tr], Xc[te], kw) / REPS
    rng = np.random.default_rng(27); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); T = np.zeros((N_SPLIT, 2))
    for j in range(N_SPLIT):
        tr = np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, M_NEG, replace=False)]; te = np.setdiff1d(np.r_[pos, neg], tr)
        yt = y[tr].astype(float); one = np.ones(len(tr))
        T[j, 0] = S.auc(H.fit_predict(model, Xc[tr], yt, one, Xc[te], kw), y[te] == 1, y[te] == 0)[0]
        A, B = H._prep(X[tr][:, list(REC)], X[te][:, list(REC)])
        T[j, 1] = S.auc(S.lr2(A[None], yt, one, B[None])[0], y[te] == 1, y[te] == 0)[0]
    return P, T


def main(tab, ours, orgdir, out):
    S.low_priority(); t0 = time.time(); res = {"features": FEATS, "models": {k: v[1] for k, v in MODELS.items()}, "labels": {}}
    for lname, k in PLANS.items():
        d = M.load(tab, ours if lname == "ours" else os.path.join(orgdir, "labels-qwen-org%s.csv" % lname[4:]))
        if lname != "ours":
            d["hard"] = np.where(d["W"] == 0, -1, d["hard"])
        L = dict(s=d["soft"], w=d["W"], hard=d["hard"], strat=d["strat"]); y = d["hard"]; pos, neg = y == 1, y == 0
        X = np.column_stack([M.feat(d, FEATS[n]) for n in NAMES])
        jobs = [(mn, c) for mn in MODELS for c in SUBSETS]
        outs = Parallel(n_jobs=6)(delayed(run)(X, L, y, k, c, *MODELS[mn]) for mn, c in jobs)
        r = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), train_nonrobust=k, models={})
        for (mn, c), (P, T) in zip(jobs, outs):
            r["models"].setdefault(mn, {})[label(c)] = dict(ll=round(float(S.ll(P, L)), 4), auc=round(float(S.auc(P, pos, neg)[0]), 3),
                                                             test_auc=round(float(np.median(T[:, 0])), 3), lr_rec_test_auc=round(float(np.median(T[:, 1])), 3),
                                                             beats_lr_rec=round(float(np.mean(T[:, 0] > T[:, 1])), 3))
        res["labels"][lname] = r
        print("%s: %d nonrobust / %d robust (%.0fs)" % (lname, pos.sum(), neg.sum(), time.time() - t0), flush=True)
        for mn, sub in r["models"].items():
            for nm, e in sorted(sub.items(), key=lambda x: x[1]["ll"])[:6]:
                print("  %-16s %-50s ll %.4f auc %.3f | test auc %.3f (LR rec %.3f) beats LR %.2f" % (mn, nm, e["ll"], e["auc"], e["test_auc"],
                      e["lr_rec_test_auc"], e["beats_lr_rec"]), flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
