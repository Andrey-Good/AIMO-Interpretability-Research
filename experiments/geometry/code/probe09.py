"""Exp 09 (the other AI's idea 1): a contrastive direction in the full 4096-d standardised state (no random projection).
Mean state per task and layer (18/27/36) over: the first 256 generated tokens (problem restatement), the whole <think> part,
the text after </think>, the final \\boxed answer, the last 64 tokens.
Direction, learned inside each training fold:
  mm_zone  - mass-mean among risk-zone tasks (R8 > 2.19): weighted mean of (soft target - mean) * x  (alpha = 1, no inversion)
  lda_zone - shrinkage LDA (alpha = 0.5) on risk-zone tasks with hard labels
  mm_all   - mass-mean on all training tasks
Test tasks are scored by x . d. A logistic on [len, R8, score] (training scores from an inner 5-fold CV) is compared with [len, R8].
Null: the whole pipeline with labels permuted among risk-zone tasks; family-wise p uses the best variant of each permutation.
usage: probe09.py <geom_dir> <f209_plus.csv> <out.json> [--reps N] [--null N]"""
import os, sys, glob, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import soft_lr_raw
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

WIN = ("start256", "think", "after", "boxed", "last64")
LAY = (18, 27, 36)


def vectors(path):
    z = np.load(path); te = int(z["think_end_pos"]); sb = z["step_bounds"]; out = {}
    for l in LAY:
        S = z[f"steps{l}"].astype(np.float64); k = z[f"keep{l}"]; ck = np.r_[0, np.cumsum(k)]
        n_all = ck[sb[:, 1]] - ck[sb[:, 0]]; n_256 = ck[np.minimum(sb[:, 1], 256)] - ck[np.minimum(sb[:, 0], 256)]
        n_th = n_all * ((sb[:, 1] <= te) if te > 0 else 1)
        for nm, wt in (("start256", n_256), ("think", n_th)):
            out[(l, nm)] = (wt[:, None] * S).sum(0) / wt.sum() if wt.sum() > 0 else np.full(4096, np.nan)
        for nm, key in (("after", "after_think"), ("boxed", "boxed"), ("last64", "last64")):
            out[(l, nm)] = z[f"ans{l}_{key}"].astype(np.float64) if f"ans{l}_{key}" in z.files else np.full(4096, np.nan)
    return out


def d_mm(Z, s, w, h):
    return ((w * (s - np.average(s, weights=w)))[:, None] * Z).sum(0) / w.sum()


def d_lda(Z, s, w, h, a=0.5):
    ok = h >= 0; Z, h = Z[ok], h[ok]
    if min((h == 1).sum(), (h == 0).sum()) < 2:
        return np.zeros(Z.shape[1])
    m1, m0 = Z[h == 1].mean(0), Z[h == 0].mean(0); U = np.where((h == 1)[:, None], Z - m1, Z - m0); n = len(U)
    c = (1 - a) / (a * n); v = m1 - m0                         # (a I + (1-a) U'U/n)^-1 v by Woodbury
    return (v - c * U.T @ np.linalg.solve(np.eye(n) + c * U @ U.T, U @ v)) / a


DIRS = {"mm_zone": (d_mm, True), "lda_zone": (d_lda, True), "mm_all": (d_mm, False)}


def run(X, soft, W, hard, LN, R8, zone, strat, dirfn, zonly, reps):
    """outer CV -> (oof prob of len+R8+score logistic, per-rep risk-zone AUC of the score)"""
    P = np.zeros((reps, len(soft))); aucs = []; risk = zone & (hard >= 0)
    for r in range(reps):
        sc = np.zeros(len(soft))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, strat):
            mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-6
            Z = np.nan_to_num((X - mu) / sd)

            def direction(idx):
                idx = idx[zone[idx]] if zonly else idx
                return dirfn(Z[idx], soft[idx], W[idx], hard[idx])
            d = direction(tr); s_te = Z[te] @ d
            s_tr = np.zeros(len(tr))                             # inner OOF scores for the combiner
            for itr, ite in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(tr, strat[tr]):
                s_tr[ite] = Z[tr[ite]] @ direction(tr[itr])
            f = soft_lr_raw(np.c_[LN[tr], R8[tr], s_tr], soft[tr], W[tr])[2]
            P[r, te] = f(np.c_[LN[te], R8[te], s_te]); sc[te] = s_te / (s_tr.std() + 1e-12)
        aucs.append(roc_auc_score(hard[risk], sc[risk]))
    return P.mean(0), np.array(aucs)


if __name__ == "__main__":
    opt = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
    REPS, NULL = opt("--reps", 5), opt("--null", 0)
    L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X = E.load(sys.argv[2], L); hard, soft, W, _ = E.targets(ids, L)
    strat = np.where(hard == -1, 2, hard); LN = X[:, names.index("loglen")]; R8 = X[:, names.index("A36_R_w8")]; zone = R8 > 2.19
    idx = {r["task_id"]: r["i"] for r in json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json")))}
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(8) as pool:
        V = pool.map(vectors, [os.path.join(sys.argv[1], "g%03d.npz" % idx[t]) for t in ids])
    print("vectors %.0fs" % (time.time() - t0), flush=True)
    XV = {(l, w): np.array([v[(l, w)] for v in V]) for l in LAY for w in WIN}
    task_ll = lambda p: -W * (soft * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - soft) * np.log(np.clip(1 - p, 1e-4, 1)))
    from r8_anatomy import oof
    base, _ = oof(np.c_[LN, R8], soft, W, strat, lambda A, y, w: soft_lr_raw(A, y, w)[2], REPS); lb = task_ll(base)
    B = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    out = dict(base_lr_ll=round(lb.sum() / W.sum(), 4), n_zone=int(zone.sum()), n_zone_nr=int((zone & (hard == 1)).sum()),
               n_zone_r=int((zone & (hard == 0)).sum()), missing={f"{l}_{w}": int(np.isnan(XV[(l, w)][:, 0]).sum()) for l in LAY for w in WIN}, variants=[])
    for (l, w), Xv in XV.items():
        for dn, (fn, zo) in DIRS.items():
            p, au = run(Xv, soft, W, hard, LN, R8, zone, strat, fn, zo, REPS); d = task_ll(p) - lb; bs = d[B].sum(1) / W[B].sum(1)
            r = dict(layer=l, window=w, dir=dn, auc_risk=round(float(au.mean()), 3), auc_risk_sd=round(float(au.std()), 3),
                     dll=round(d.sum() / W.sum(), 4), ci=[round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)])
            out["variants"].append(r); print(r, "%.0fs" % (time.time() - t0), flush=True)
    if NULL:                                                      # labels permuted among zone tasks, same permutation for all variants
        rng = np.random.default_rng(1); zi = np.where(zone)[0]; best = []; per = {(v["layer"], v["window"], v["dir"]): [] for v in out["variants"]}
        for n in range(NULL):
            pm = zi[rng.permutation(len(zi))]; s2, w2, h2 = soft.copy(), W.copy(), hard.copy()
            s2[zi], w2[zi], h2[zi] = soft[pm], W[pm], hard[pm]
            st2 = np.where(h2 == -1, 2, h2); m = []
            for (l, w), Xv in XV.items():
                for dn, (fn, zo) in DIRS.items():
                    _, au = run(Xv, s2, w2, h2, LN, R8, zone, st2, fn, zo, 1); per[(l, w, dn)].append(au[0]); m.append(au[0])
            best.append(max(m))
            if n % 10 == 9:
                print("null", n + 1, "%.0fs" % (time.time() - t0), flush=True)
        for v in out["variants"]:
            v["null_p"] = round(float((np.array(per[(v["layer"], v["window"], v["dir"])]) >= v["auc_risk"]).mean()), 3)
        top = max(v["auc_risk"] for v in out["variants"])
        out["familywise"] = dict(best_real=top, p=round(float((np.array(best) >= top).mean()), 3), null_best_median=round(float(np.median(best)), 3),
                                 null_best_p95=round(float(np.percentile(best, 95)), 3))
        print(out["familywise"])
    json.dump(out, open(sys.argv[3], "w"), indent=1)
