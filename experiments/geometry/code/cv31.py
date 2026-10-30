"""Exp 31, part 'cv': the learners of parts 'combo' and 'pool' with more training tasks than a half. 6-fold CV over the 132
labelled Olmo tasks (2 of the 12 nonrobust per test fold, stratified by label x source); EVERY choice is made inside the training
folds (pooled variants: all tasks except the Olmo test fold, other models' labels included). The out-of-fold scores of all 132
tasks give one AUC (plain and inside source); LL: each fold's scores become probabilities by a 1-D logistic regression fitted on
the other folds' out-of-fold scores, against the base rate of those folds, in %. 10 repeats.
Null: the Olmo labels permuted inside each source (other models kept), 100 copies x 2 repeats; p = share of copies whose mean
reaches the real mean. 'base+' starts from [entropy, SFA share], chosen on all Olmo labels in exp 30, so it is optimistic.
usage: cv31.py <olmo_tab> <org-olmo.csv> <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo31 as O
import pool31 as P
import select22 as S
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
REPS, K_NULL, REPS_NULL, FOLDS = 10, 100, 2, 6
POOLED = ("sum20", "lr20", "lr50")


def cv_once(d, oth, M, y, seed):
    src = d["src"]; lab = np.flatnonzero(y >= 0); yl = (y[lab] == 1).astype(int)
    Mo = dict(M); Mo["olmo"] = (M["olmo"][0], y, M["olmo"][2]); oof, fold = {}, np.full(len(y), -1)
    for f, (tr, te) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(lab, yl * 2 + src[lab])):
        T = np.zeros(len(y), bool); T[lab[te]] = True; D = (y >= 0) & ~T; fold[lab[te]] = f
        sc = O.learners(d, oth, y, D, T, seed + f)[0]
        for v in ("others", "all4"):
            s2 = P.scores(d, Mo, P.VARIANTS[v], ~T)[0]
            sc.update({"%s %s" % (v, k): s2[k] for k in POOLED})
        for k, s in sc.items():
            oof.setdefault(k, np.full(len(y), np.nan))[lab[te]] = s[lab[te]]
    out = {}
    for k, s in oof.items():
        a = float(S.auc(s[None], y == 1, y == 0)[0]); a_s = float(O.auc_direct(s[None], y == 1, y == 0, src)[0])
        gain, c_all = 0.0, 0.0
        for f in range(FOLDS):
            o = np.flatnonzero((fold >= 0) & (fold != f)); t = np.flatnonzero(fold == f); mu, sd = s[o].mean(), s[o].std() + 1e-9
            g, c = O.ll_one(((s[o] - mu) / sd)[None], (y[o] == 1).astype(float), ((s[t] - mu) / sd)[None], (y[t] == 1).astype(float))
            gain += g[0] * len(t); c_all += c * len(t)
        out[k] = (a, a_s, gain / c_all)
    return out


def null_copy(d, oth, M, k):
    rng = np.random.default_rng(9000 + k); y = d["y"].copy(); lab = y >= 0
    y[lab] = O.permute(rng, y[lab], d["src"][lab])
    R = [cv_once(d, oth, M, y, 9500 + 7 * k + r) for r in range(REPS_NULL)]
    return {x: [float(np.mean([r[x][i] for r in R])) for i in range(3)] for x in R[0]}


def main(tab, org_csv, out):
    S.low_priority(); t0 = time.time(); d, M = P.setup(tab, org_csv); oth = O.other_models(d["ids"], d["cols"])
    real = Parallel(n_jobs=6)(delayed(cv_once)(d, oth, M, d["y"], 700 + r) for r in range(REPS))
    print("real %d repeats (%.0fs)" % (len(real), time.time() - t0), flush=True)
    null = Parallel(n_jobs=6)(delayed(null_copy)(d, oth, M, k) for k in range(K_NULL))
    res = {"folds": FOLDS, "reps": REPS, "n_null": K_NULL, "learners": {}}
    for x in real[0]:
        v = np.array([r[x] for r in real]); nv = np.array([n[x] for n in null]); m = v.mean(0)
        e = dict(auc=round(float(m[0]), 3), auc_in_source=round(float(m[1]), 3), ll_gain_pct=round(float(100 * m[2]), 2),
                 auc_null=round(float(nv[:, 0].mean()), 3), auc_null_p95=round(float(np.percentile(nv[:, 0], 95)), 3), auc_p=round(float((1 + (nv[:, 0] >= m[0]).sum()) / (1 + K_NULL)), 3),
                 auc_in_source_null=round(float(nv[:, 1].mean()), 3), auc_in_source_null_p95=round(float(np.percentile(nv[:, 1], 95)), 3),
                 auc_in_source_p=round(float((1 + (nv[:, 1] >= m[1]).sum()) / (1 + K_NULL)), 3),
                 ll_null=round(float(100 * nv[:, 2].mean()), 2), ll_null_p95=round(float(100 * np.percentile(nv[:, 2], 95)), 2), ll_p=round(float((1 + (nv[:, 2] >= m[2]).sum()) / (1 + K_NULL)), 3))
        res["learners"][x] = e
        print("%-14s AUC %.3f null %.3f (95%% %.3f) p %.3f | inside source %.3f null %.3f (95%% %.3f) p %.3f | LL %+.1f%% null %+.1f%% (95%% %+.1f%%) p %.3f"
              % (x, e["auc"], e["auc_null"], e["auc_null_p95"], e["auc_p"], e["auc_in_source"], e["auc_in_source_null"], e["auc_in_source_null_p95"], e["auc_in_source_p"],
                 e["ll_gain_pct"], e["ll_null"], e["ll_null_p95"], e["ll_p"]), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "cv31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
