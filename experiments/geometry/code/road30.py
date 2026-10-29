"""Exp 30, part 2 (Andrey 29.10): on Olmo organizer labels .10 / .20, add features one by one by the largest AUC gain, then
every combination of the picked ones, and the honest check of that whole road.
Pool (per threshold): the 25 best single features of screen30 by source-controlled p, plus source, length, problem length and the
features found on the other models (moment, cluster count, RQA determinism, SFA share); near copies (|Spearman| >= 0.9) keep the
one with the smaller p.
1. Greedy: start empty; each step adds the pool feature that raises the out-of-fold AUC (lr2, C = 1, 5-fold x 10, excluded tasks
   weight 0) the most; 6 steps.
2. All subsets of the 6 picks (63): out-of-fold AUC, and the test AUC on small-train / big-test splits (k nonrobust + 35 robust
   in training) and on half / half splits, 300 each, the same splits for every subset.
3. Honest road: on 100 half / half splits the whole road runs on the training half only (pool = 25 best by source-controlled
   training AUC + the 8 fixed inputs, greedy with inner CV 5-fold x 2, up to 4 features) and the chosen set is scored on the test
   half. The same on labels permuted inside each source (100 copies). If the real road is not above the null, the picks of 1-2
   are luck of the search.
usage: road30.py <tab_dir> <org-olmo.csv> <out_dir> [thr ...]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, itertools, json, sys, time, numpy as np
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import select22 as S
from screen30 import load
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

FIXED = ["src", "loglen", "logprompt", "af_final_first_rel", "p8_st_hd_k", "C36_DET_q0.1", "sfa_share_k1"]
K_POOL, STEPS, REPS = 25, 6, 10
PLANS = {"0.10": 3, "0.20": 2}
N_SPLIT, N_ROAD, M_NEG = 300, 100, 35


def cv_auc(X, designs, y, reps, seed0=0):
    L = dict(s=(y == 1).astype(float), w=(y >= 0).astype(float), strat=y + 1)
    P = S.cv(X, designs, L, reps, seed0)
    return S.auc(P, y == 1, y == 0)


def greedy(X, y, pool, steps, reps, seed0=0):
    chosen, path = [], []
    for _ in range(steps):
        cand = [c for c in pool if c not in chosen]
        a = cv_auc(X, [tuple(chosen + [c]) for c in cand], y, reps, seed0)
        b = int(np.argmax(a)); chosen.append(cand[b]); path.append(float(a[b]))
    return chosen, path


def auc_s_rows(F, y, src):
    """source-controlled AUC of every row of F (features, tasks) for labels y (1 / 0 / -1 left out)"""
    num = np.zeros(len(F)); den = 0
    for g in (0, 1):
        m = (src == g) & (y >= 0); yy = y[m] == 1; n1 = yy.sum(); n0 = m.sum() - n1
        if n1 == 0 or n0 == 0:
            continue
        R = rankdata(F[:, m], axis=1); num += ((R[:, yy].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)) * n1 * n0; den += n1 * n0
    return num / den


def road_one(X, F, fixed_ix, y, src, seed, permute):
    rng = np.random.default_rng(seed); yy = y.copy()
    if permute:
        for g in (0, 1):
            ix = np.flatnonzero(src == g); yy[ix] = y[rng.permutation(ix)]
    pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
    tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
    te = np.setdiff1d(np.r_[pos, neg], tr); ytr = np.full(len(y), -1); ytr[tr] = yy[tr]
    a = auc_s_rows(F, ytr, src); pool = list(np.argsort(-np.abs(a - 0.5))[:K_POOL]) + [i for i in fixed_ix]
    pool = list(dict.fromkeys(int(i) for i in pool))
    sub = np.r_[tr]                                                    # greedy on the training half only
    chosen, path = greedy(X[sub], yy[sub], pool, 4, 2, seed)
    out = []
    for m in range(1, 5):
        A, B = H._prep(X[tr][:, chosen[:m]], X[te][:, chosen[:m]])
        p = S.lr2(A[None], (yy[tr] == 1).astype(float), np.ones(len(tr)), B[None])[0]
        out.append(float(S.auc(p, yy[te] == 1, yy[te] == 0)[0]))
    return out, chosen


def splits(X, y, subsets, k, seed):
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.full((2, N_SPLIT, len(subsets)), np.nan)
    for h in (0, 1):
        for j in range(N_SPLIT):
            if h == 0:
                tr = np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, M_NEG, replace=False)]
            else:
                tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
            te = np.setdiff1d(np.r_[pos, neg], tr); A, B = H._prep(X[tr], X[te]); yt = (y[tr] == 1).astype(float); one = np.ones(len(tr))
            for i, c in enumerate(subsets):
                out[h, j, i] = S.auc(S.lr2(A[None][:, :, list(c)], yt, one, B[None][:, :, list(c)])[0], y[te] == 1, y[te] == 0)[0]
    return out


def run(tab, org_csv, out, t):
    S.low_priority(); t0 = time.time()
    ids, cols, fam, data, Y, src = load(tab, org_csv); y = Y[t]; data["src"] = src.astype(float)
    scr = {r["feature"]: r for r in csv.DictReader(open(os.path.join(out, "screen30_features.csv"), encoding="utf-8"))}
    best = sorted(cols, key=lambda c: float(scr[c]["p_" + t]))
    cand = FIXED + best[:60]; pool = []
    for c in cand:                                                          # near copies: keep the earlier (fixed first, then by p)
        if len(pool) >= K_POOL + len(FIXED):
            break
        if c in pool:
            continue
        if all(abs(spearmanr(data[c], data[q], nan_policy="omit")[0]) < 0.9 for q in pool):
            pool.append(c)
    names = pool; X = np.column_stack([data[c] for c in names])
    a1 = cv_auc(X, [(i,) for i in range(len(names))], y, REPS)
    chosen, path = greedy(X, y, list(range(len(names))), STEPS, REPS)
    print("org %s: pool %d; greedy %s (%.0fs)" % (t, len(names), [(names[c], round(a, 3)) for c, a in zip(chosen, path)], time.time() - t0), flush=True)
    subsets = [c for m in range(1, len(chosen) + 1) for c in itertools.combinations(chosen, m)]
    aucs = cv_auc(X, subsets, y, REPS)
    Q = np.concatenate(Parallel(n_jobs=6)(delayed(splits)(X, y, subsets, PLANS[t], 300 + s) for s in range(6)), 1)  # 6 x N_SPLIT
    lab = lambda c: " + ".join(names[i] for i in c)
    res = dict(threshold=t, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()), pool={names[i]: round(float(a1[i]), 3) for i in range(len(names))},
               greedy=[[names[c], round(a, 4)] for c, a in zip(chosen, path)], subsets={})
    for i, c in enumerate(subsets):
        res["subsets"][lab(c)] = dict(n=len(c), cv_auc=round(float(aucs[i]), 3), small_test_auc=round(float(np.nanmedian(Q[0, :, i])), 3),
                                      half_test_auc=round(float(np.nanmedian(Q[1, :, i])), 3),
                                      half_ci90=[round(float(np.nanpercentile(Q[1, :, i], q)), 3) for q in (5, 95)])
    print("  subsets done (%.0fs)" % (time.time() - t0), flush=True)
    for nm, e in sorted(res["subsets"].items(), key=lambda x: -x[1]["half_test_auc"])[:15]:
        print("  %-80s cv %.3f small %.3f half %.3f %s" % (nm[:80], e["cv_auc"], e["small_test_auc"], e["half_test_auc"], e["half_ci90"]), flush=True)
    F = np.vstack([np.where(np.isfinite(data[c]), data[c], np.nanmedian(data[c])) for c in cols + ["src"]])
    Xall = np.column_stack([data[c] for c in cols + ["src"]]); fixed_ix = [(cols + ["src"]).index(c) for c in FIXED]
    jobs = [(s, p) for p in (False, True) for s in range(N_ROAD)]
    R = Parallel(n_jobs=6)(delayed(road_one)(Xall, F, fixed_ix, y, src, 5000 + s, p) for s, p in jobs)
    real = np.array([r[0] for (s, p), r in zip(jobs, R) if not p]); null = np.array([r[0] for (s, p), r in zip(jobs, R) if p])
    picks = {}
    for (s, p), r in zip(jobs, R):
        if not p:
            nm = (cols + ["src"])[r[1][0]]; picks[nm] = picks.get(nm, 0) + 1
    res["road"] = {"%d features" % (m + 1): dict(real=round(float(np.median(real[:, m])), 3), real_ci90=[round(float(np.percentile(real[:, m], q)), 3) for q in (5, 95)],
                                                null=round(float(np.median(null[:, m])), 3), null_p95=round(float(np.percentile(null[:, m], 95)), 3),
                                                p=round(float((1 + (null[:, m] >= np.median(real[:, m])).sum()) / (1 + len(null))), 3)) for m in range(4)}
    res["road"]["first_pick"] = dict(sorted(picks.items(), key=lambda x: -x[1])[:10])
    for k, e in res["road"].items():
        print("  road %s: %s" % (k, e), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "road30_%s.json" % t), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    for t in sys.argv[4:] or ["0.10", "0.20"]:
        run(*sys.argv[1:4], t)
