"""Exp 31, part 'pool': learn Olmo's .20 fragility from all four models at once, split honestly by TASK.
Fragility is largely a property of the task (9 of the 12 Olmo-fragile tasks are fragile on another model at .20, only 3 of
the 120 Olmo-robust ones), so the other models' labels are extra examples of the same thing, while each model's features
come from its own activations (normal scores inside each model, label-free).
Each run halves the Olmo-labelled tasks (stratified by Olmo label x source) into A (training) and B (Olmo test); the 77
Olmo-excluded tasks are never Olmo test tasks, so they join A in both directions (with the other models' labels):
  variants - 'olmo'   : Olmo labels of A only (12 -> 6 nonrobust);
             'others' : DeepSeek + Qwen + Skywork labels of A only (the Olmo labels are never used);
             'all4'   : all four models' labels of A;
  choice   - per model AUC on A (pairs from the same source) -> z; Stouffer over the variant's models; the K best (one per
             Olmo group of near copies), sign from Z;
  learners - sum: unit-weighted sum of Olmo normal scores of the K features;
             lr : logistic regression (C = 0.1, balanced) fitted on the stacked A rows of the variant's models;
  test     - Olmo B: AUC, AUC inside source, and LL (1-D logistic calibration fitted on out-of-fold Olmo-A scores: the choice
             re-run on 2/3 of A, 3 folds) against the A base rate, in %.
Real: 50 halvings x 2 = 100 runs. Null: the Olmo labels permuted inside each source (other models kept), 60 copies x 40 runs;
p = share of copies whose mean test AUC (LL) reaches the real mean. The plain AUC of the null is not 0.5: the permutation keeps
the source of the tasks, and text_ tasks are more often fragile, so the AUC inside source is the main measure.
Part 'final': the choice of every variant on all tasks (top 20) for the model.
usage: pool31.py <olmo_tab> <org-olmo.csv> <out_dir> [run|final]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo31 as O
import select22 as S
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
KS = (5, 10, 20, 50)
VARIANTS = {"olmo": ("olmo",), "others": ("deepseek", "qwen", "skywork"), "all4": ("olmo", "deepseek", "qwen", "skywork")}
H_REAL, K_NULL, H_NULL = 50, 60, 20


def setup(tab, org_csv):
    d = O.prepare(tab, org_csv); oth = O.other_models(d["ids"], d["cols"])
    M = {"olmo": (d["fams"]["R"][1], d["y"], d["Z0"])}
    for m, (F, yo) in oth.items():
        M[m] = (F, yo, np.nan_to_num(np.vstack([O.nscore(v) for v in F])))
    return d, M


def choose(d, M, models, A, kmax):
    """Stouffer z over the models of the variant on the tasks A -> (indices of the kmax best, one per group; signs)"""
    src = d["src"]; Zs = 0; n = 0
    for m in models:
        F, y = M[m][0], M[m][1]; p, q = A & (y == 1), A & (y == 0)
        se = np.sqrt((p.sum() + q.sum() + 1) / (12.0 * max(p.sum(), 1) * max(q.sum(), 1)))
        z = (O.auc_direct(F, p, q, src) - 0.5) / se; ok = np.isfinite(z); Zs = Zs + np.where(ok, z, 0); n = n + ok
    Z = Zs / np.sqrt(np.maximum(n, 1)); Z[n == 0] = 0
    top = O.rank_dedup(0.5 + Z, d["grp"], kmax)
    return top, np.sign(Z[top])


def scores(d, M, models, A, ytr_olmo=None):
    """score vectors on all tasks for every learner and K, chosen / fitted on A"""
    top, sg = choose(d, M, models, A, max(KS)); Zo = M["olmo"][2]; out = {}
    for k in KS:
        out["sum%d" % k] = (sg[:k, None] * Zo[top[:k]]).mean(0)
        Xs, ys = [], []
        for m in models:
            y = M[m][1]; t = np.flatnonzero(A & (y >= 0)); Xs.append(M[m][2][top[:k]][:, t].T * sg[:k]); ys.append((y[t] == 1).astype(float))
        X, yv = np.vstack(Xs), np.concatenate(ys)
        out["lr%d" % k] = O.lr_batch(X[None], yv, (Zo[top[:k]].T * sg[:k])[None])[0]
    return out, top


def run_one(d, M, y_olmo, A, B, seed):
    """one (A, B) split for all variants: test AUC and LL on Olmo B"""
    Mo = dict(M); Mo["olmo"] = (M["olmo"][0], y_olmo, M["olmo"][2]); res = {}; picks = {}
    labA = np.flatnonzero(A & (y_olmo >= 0)); ylA = (y_olmo[labA] == 1).astype(int)
    tl = np.flatnonzero(B & (y_olmo >= 0)); yt = (y_olmo[tl] == 1).astype(float)
    for v, models in VARIANTS.items():
        sc, top = scores(d, Mo, models, A); picks[v] = top[:20]
        oof = {k: np.full(len(y_olmo), np.nan) for k in sc}
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(labA, ylA):
            Ak = np.zeros(len(y_olmo), bool); Ak[labA[tr]] = True
            # the inner fold drops the held-out third of A for every model (the same tasks)
            sk = scores(d, Mo, models, A & Ak | (A & ~np.isin(np.arange(len(A)), labA)))[0]
            for k in sc:
                oof[k][labA[te]] = sk[k][labA[te]]
        for k, s in sc.items():
            a = float(S.auc(s[None], B & (y_olmo == 1), B & (y_olmo == 0))[0]); a_s = float(O.auc_direct(s[None], B & (y_olmo == 1), B & (y_olmo == 0), d["src"])[0])
            o = oof[k][labA]; mu, sd = np.nanmean(o), np.nanstd(o) + 1e-9
            g, c = O.ll_one(((np.nan_to_num(o, nan=mu) - mu) / sd)[None], ylA.astype(float), ((s[tl] - mu) / sd)[None], yt)
            res["%s %s" % (v, k)] = (a, a_s, float(g[0] / c))
    return res, picks


def runs(d, M, y_olmo, seed, n_halv):
    rng = np.random.default_rng(seed); lab = y_olmo >= 0; out = []
    for h in range(n_halv):
        a = np.zeros(len(y_olmo), bool); a[np.flatnonzero(lab)] = O.halve(rng, y_olmo[lab], d["src"][lab])
        # the 77 Olmo-excluded tasks are never Olmo test tasks, so their other-model labels train both directions
        for A, B in ((a | ~lab, lab & ~a), ((lab & ~a) | ~lab, a & lab)):
            out.append(run_one(d, M, y_olmo, A, B, seed + h))
    return out


def null_copy(d, M, k):
    rng = np.random.default_rng(5000 + k); y = d["y"].copy(); lab = y >= 0
    y[lab] = O.permute(rng, y[lab], d["src"][lab])
    R = runs(d, M, y, 6000 + 31 * k, H_NULL)
    return {x: [float(np.mean([r[0][x][i] for r in R])) for i in range(3)] for x in R[0][0]}


def main(tab, org_csv, out, part="run"):
    S.low_priority(); t0 = time.time(); d, M = setup(tab, org_csv); cols = d["cols"]
    if part == "final":
        res = {}; allt = np.ones(len(d["y"]), bool)
        for v, models in VARIANTS.items():
            top, sg = choose(d, M, models, allt, 50)
            Xs, ys = [], []
            for m in models:
                y = M[m][1]; t = np.flatnonzero(y >= 0); Xs.append(M[m][2][top][:, t].T * sg); ys.append((y[t] == 1).astype(float))
            X, yv = np.vstack(Xs), np.concatenate(ys)
            # weights of lr50 on all tasks: one more Newton fit with the coefficients kept
            n, p = len(yv), len(top); n1 = yv.sum(); w = np.where(yv == 1, n / (2 * n1), n / (2 * (n - n1)))
            Xa = np.c_[np.ones(n), X]; b = np.zeros(p + 1); Rg = np.eye(p + 1) / 0.1; Rg[0, 0] = 0
            for _ in range(60):
                q = 1 / (1 + np.exp(-np.clip(Xa @ b, -30, 30))); g = Xa.T @ (w * (q - yv)) + Rg @ b
                st = np.linalg.solve((Xa.T * (w * q * (1 - q))) @ Xa + Rg, g); b -= st
                if np.abs(st).max() < 1e-9:
                    break
            per = {m: O.auc_direct(M[m][0][top], M[m][1] == 1, M[m][1] == 0, d["src"]) for m in ("olmo", "deepseek", "qwen", "skywork")}
            res[v] = [dict(feature=cols[i], table=d["fam"][cols[i]], sign=int(s), weight=round(float(b[1 + j] * s), 4),
                           **{"auc_" + m: round(float(per[m][j]), 3) for m in per}) for j, (i, s) in enumerate(zip(top, sg))]
            res[v + " intercept"] = round(float(b[0]), 4)
            print(v, [(r["feature"], r["weight"]) for r in sorted(res[v], key=lambda r: -abs(r["weight"]))[:20]], flush=True)
        json.dump(res, open(os.path.join(out, "pool31_final.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        return
    real = Parallel(n_jobs=6)(delayed(runs)(d, M, d["y"], 100 + j, H_REAL // 6 + (1 if j < H_REAL % 6 else 0)) for j in range(6))
    real = [r for part_ in real for r in part_]
    print("real runs %d (%.0fs)" % (len(real), time.time() - t0), flush=True)
    null = Parallel(n_jobs=6)(delayed(null_copy)(d, M, k) for k in range(K_NULL))
    res = {"n_real_runs": len(real), "n_null": K_NULL, "learners": {}}
    for x in real[0][0]:
        v = np.array([r[0][x] for r in real]); nv = np.array([n[x] for n in null]); m = v.mean(0)
        e = dict(auc=round(float(m[0]), 3), auc_in_source=round(float(m[1]), 3), ll_gain_pct=round(float(100 * m[2]), 2),
                 auc_ci90=[round(float(np.percentile(v[:, 0], q)), 3) for q in (5, 95)],
                 auc_null=round(float(nv[:, 0].mean()), 3), auc_null_p95=round(float(np.percentile(nv[:, 0], 95)), 3),
                 auc_p=round(float((1 + (nv[:, 0] >= m[0]).sum()) / (1 + len(nv))), 3),
                 auc_in_source_null=round(float(nv[:, 1].mean()), 3), auc_in_source_null_p95=round(float(np.percentile(nv[:, 1], 95)), 3),
                 auc_in_source_p=round(float((1 + (nv[:, 1] >= m[1]).sum()) / (1 + len(nv))), 3),
                 ll_null=round(float(100 * nv[:, 2].mean()), 2), ll_null_p95=round(float(100 * np.percentile(nv[:, 2], 95)), 2),
                 ll_p=round(float((1 + (nv[:, 2] >= m[2]).sum()) / (1 + len(nv))), 3))
        res["learners"][x] = e
        print("%-14s test AUC %.3f [%.2f; %.2f] null %.3f (95%% %.3f) p %.3f | inside source %.3f null %.3f (95%% %.3f) p %.3f | LL %+.1f%% null %+.1f%% (95%% %+.1f%%) p %.3f"
              % (x, e["auc"], *e["auc_ci90"], e["auc_null"], e["auc_null_p95"], e["auc_p"], e["auc_in_source"], e["auc_in_source_null"], e["auc_in_source_null_p95"],
                 e["auc_in_source_p"], e["ll_gain_pct"], e["ll_null"], e["ll_null_p95"], e["ll_p"]), flush=True)
    freq = {}
    for v in VARIANTS:
        cnt = {}
        for r in real:
            for i in r[1][v][:10]:
                cnt[cols[i]] = cnt.get(cols[i], 0) + 1
        freq[v] = sorted(([c, n] for c, n in cnt.items()), key=lambda x: -x[1])[:25]
        print(v, "most often in the top 10:", freq[v][:12], flush=True)
    res["picked_top10_how_often"] = freq; res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "pool31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
