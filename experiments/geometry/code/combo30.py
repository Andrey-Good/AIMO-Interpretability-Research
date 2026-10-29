"""Exp 30, part 4 (Andrey 29.10): Olmo, organizer labels .20 only (12 nonrobust).
1. The three features left by part 3 - SFA share (sfa_share_k1), cluster count (p8_st_hd_k), logit entropy (ent_p90) - in all 7
   subsets (3, 2, 1), lr2 (C = 1): out of fold AUC (5-fold x 20) and the test AUC on 500 small-train / big-test splits (2 and 3
   nonrobust + 35 robust in training) and on half / half splits. Null on the same split: all inputs of the subset permuted inside
   each source. Per split also: does the subset beat each of its members alone.
2. Is it only these three? For every one of the 2750 features the single-feature test AUC of screen30 (direction read on 3
   nonrobust + 35 robust, plain AUC on the rest, median over splits): how many features reach 0.65 / 0.70 / 0.75, against the
   same count on labels permuted inside each source (20 copies x 200 splits).
3. Andrey's idea: a feature that works at .20 and not at .10 tracks strong fragility. AUC (plain and inside src_ only) of each
   feature for the 'mild' tasks (nonrobust at .10, not at .20) and for the 'strong' ones (nonrobust at .20), each against the
   robust tasks.
usage: combo30.py <olmo_tab> <labels-olmo-org dir> <org-olmo.csv> <out_dir>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, itertools, json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import select22 as S
import screen30 as S30
from joblib import Parallel, delayed

FEATS = {"SFA share": "sfa_share_k1", "cluster count": "p8_st_hd_k", "entropy": "ent_p90"}
NAMES = list(FEATS)
SUBSETS = [c for m in (3, 2, 1) for c in itertools.combinations(range(3), m)]
N_SPLIT, M_NEG, REPS = 500, 35, 20
label = lambda c: " + ".join(NAMES[i] for i in c)


def splits(X, y, src, plan, seed):
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.full((N_SPLIT, len(SUBSETS), 2), np.nan)
    for j in range(N_SPLIT):
        if plan == "half":
            tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
        else:
            tr = np.r_[rng.choice(pos, plan, replace=False), rng.choice(neg, M_NEG, replace=False)]
        te = np.setdiff1d(np.r_[pos, neg], tr); pm = np.arange(len(y))
        for g in (0, 1):
            ix = np.flatnonzero(src == g); pm[ix] = rng.permutation(ix)
        for c, Z in enumerate((X, X[pm])):
            A, B = H._prep(Z[tr], Z[te]); yt = (y[tr] == 1).astype(float); one = np.ones(len(tr))
            for i, s in enumerate(SUBSETS):
                out[j, i, c] = S.auc(S.lr2(A[None][:, :, list(s)], yt, one, B[None][:, :, list(s)])[0], y[te] == 1, y[te] == 0)[0]
    return out


def null_counts(F, y, src, seed, n_split=200):
    rng = np.random.default_rng(seed); yy = y.copy()
    for g in (0, 1):
        ix = np.flatnonzero(src == g); yy[ix] = y[rng.permutation(ix)]
    med = np.median(S30.split_single(F, yy, 3, n_split, seed + 1), 0)
    return [int((med >= a).sum()) for a in (0.65, 0.70, 0.75)]


def main(tab, labdir, org_csv, out):
    S.low_priority(); t0 = time.time(); res = {"features": FEATS}
    d = M.load(tab, os.path.join(labdir, "labels-olmo-org0.20.csv")); y = np.where(d["W"] == 0, -1, d["hard"]); src = d["src"].astype(int)
    pos, neg = y == 1, y == 0; L = dict(s=d["soft"], w=d["W"], hard=y, strat=d["strat"])
    X = np.column_stack([M.feat(d, FEATS[n]) for n in NAMES])
    cva = S.auc(S.cv(X, SUBSETS, L, REPS), pos, neg)
    plans = (2, 3, "half")
    Q = Parallel(n_jobs=6)(delayed(splits)(X, y, src, p, 3000 + 7 * i + s) for i, p in enumerate(plans) for s in range(2))
    res["n_pos"], res["n_neg"], res["subsets"] = int(pos.sum()), int(neg.sum()), {}
    for i, s in enumerate(SUBSETS):
        e = dict(cv_auc=round(float(cva[i]), 3))
        for pi, p in enumerate(plans):
            o = np.concatenate([Q[2 * pi], Q[2 * pi + 1]])[:N_SPLIT]
            k = "train %s" % (("%d nonrobust" % p) if p != "half" else "half")
            ee = dict(test_auc=round(float(np.median(o[:, i, 0])), 3), ci90=[round(float(np.percentile(o[:, i, 0], q)), 3) for q in (5, 95)],
                      null=round(float(np.median(o[:, i, 1])), 3), beats_null=round(float(np.mean(o[:, i, 0] > o[:, i, 1])), 3))
            if len(s) > 1:
                ee["beats_alone"] = {NAMES[m]: round(float(np.mean(o[:, i, 0] > o[:, SUBSETS.index((m,)), 0])), 3) for m in s}
            e[k] = ee
        res["subsets"][label(s)] = e
        print("%-40s cv %.3f | %s" % (label(s), e["cv_auc"], " | ".join("%s: %.3f [%.2f;%.2f] null %.3f (%.2f)%s" % (k[6:], v["test_auc"], *v["ci90"], v["null"], v["beats_null"],
              " better than alone " + str(v["beats_alone"]) if "beats_alone" in v else "") for k, v in e.items() if k != "cv_auc")), flush=True)
    # 2. how many single features reach 0.65 / 0.70 / 0.75 on the small-train test, real vs permuted labels
    ids, cols, fam, data, Y, src2 = S30.load(tab, org_csv); y2 = Y["0.20"]; assert ids == d["ids"]
    F = np.vstack([np.where(np.isfinite(data[c]), data[c], np.nanmedian(data[c])) for c in cols])
    real = np.median(S30.split_single(F, y2, 3, 200, 77), 0)
    nc = np.array(Parallel(n_jobs=6)(delayed(null_counts)(F, y2, src2, 900 + 10 * k) for k in range(20)))
    res["single_counts"] = {"%.2f" % a: dict(real=int((real >= a).sum()), null_median=float(np.median(nc[:, i])), null_p95=float(np.percentile(nc[:, i], 95)),
                                              null_max=int(nc[:, i].max())) for i, a in enumerate((0.65, 0.70, 0.75))}
    order = np.argsort(-real); res["single_top"] = [[cols[i], fam[cols[i]], round(float(real[i]), 3)] for i in order[:25]]
    for k, v in res["single_counts"].items():
        print("single features with small-train test AUC >= %s: %d (permuted labels: median %.0f, 95%% %.0f, max %d)" % (k, v["real"], v["null_median"], v["null_p95"], v["null_max"]), flush=True)
    for nm in NAMES:
        print("  rank of %s: %d of %d (%.3f)" % (nm, int((real > real[cols.index(FEATS[nm])]).sum()) + 1, len(cols), real[cols.index(FEATS[nm])]), flush=True)
    print("  top 25:", res["single_top"], flush=True)
    # 3. mild (nonrobust at .10 only) vs strong (nonrobust at .20) fragile tasks
    y1 = Y["0.10"]; mild = (y1 == 1) & (y2 != 1); strong = y2 == 1; rob = y1 == 0
    res["mild_vs_strong"] = {"n_mild": int(mild.sum()), "n_strong": int(strong.sum()), "n_robust": int(rob.sum()), "features": {}}
    for nm in NAMES + ["moment", "RQA determinism"]:
        f = data[FEATS.get(nm, {"moment": "af_final_first_rel", "RQA determinism": "C36_DET_q0.1"}.get(nm))]; m = np.isfinite(f)
        r = {}
        for gname, gm in (("mild", mild), ("strong", strong)):
            r[gname] = round(float(S.auc(f[None], gm & m, rob & m)[0]), 3)
            r[gname + "_src_only"] = round(float(S.auc(f[None], gm & m & (src2 == 0), rob & m & (src2 == 0))[0]), 3)
        res["mild_vs_strong"]["features"][nm] = r
        print("  %-16s mild (nr .10 only, %d) vs robust: %.3f (src_ only %.3f) | strong (nr .20, %d): %.3f (src_ only %.3f)" % (nm, mild.sum(), r["mild"], r["mild_src_only"],
              strong.sum(), r["strong"], r["strong_src_only"]), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "combo30.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
