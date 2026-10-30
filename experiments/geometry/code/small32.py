"""Exp 32, part 'small' (Andrey 30.10): Olmo-only regressions with few inputs. The 50-feature regression cannot be learned on
Olmo's 12 nonrobust tasks (own32); maybe it can after a hard cut of the inputs. Every choice - inputs, strength, number of
components, pairs - is made inside the training part, by inner cross-validation on it (5 folds x 2, whole copy blocks, pooled
out-of-fold AUC over same-source pairs); the test third / the left-out task is never seen. Same 200 splits 2/3 : 1/3 and
leave-one-block-out as own32; null: Olmo labels permuted inside source on the same splits, everything redone.
Methods (weights from Olmo's training tasks only, balanced classes):
  L1 X50       - L1 regression on the 50 inputs of L (lens X: other models' labels pick them), strength C inside;
  L1 top200    - the same on the 200 best single features of the training part (lens O);
  stab X50 / stab top200 - stability selection: L1 (C = 0.1) on 100 random halves, inputs kept in >= 60% (at least the 3 most
                 frequent), then a plain regression on them;
  PCA X50      - principal components of the 50 inputs of L over all 209 tasks (label-free), regression on the first k (k inside);
  PCA all      - the same over all candidates;
  sPCA         - supervised PCA: the m best single features of the training part, regression on their first k components (m, k
                 inside; the choice of the m features is redone inside every inner fold);
  PLS X50      - partial least squares on the 50 inputs of L, k components inside;
  pairs top10 / top30 - Andrey's search: the 10 (30) best single features of the training part, every pair scored by the inner
                 AUC of its signed sum, the best pair grown one feature at a time while the inner AUC rises >= 0.005 (at most 6);
                 the chosen features as a signed sum ('sum') and as a regression ('lr');
  L1 FT        - L's own weights plus a sparse Olmo correction (penalty lam |delta|_1), lam inside;
  L sparse     - L itself made sparse: L1 on the other models' rows, C chosen by cross-validation on those rows (task blocks);
                 Olmo labels unused.
References: L as is; the final sum T + P + L + 1/2 coh + 1/2 far (own32 'F5PL sum'), the same without L, and every method put in
place of L.
usage: small32.py <out_dir> [n_split] [n_null] [n_jobs] [n_loo_limit]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, warnings, numpy as np
from collections import Counter
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import own32 as W
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.cross_decomposition import PLSRegression

warnings.filterwarnings("ignore")
N_FOLD, N_REP = 5, 2
C_L1 = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
C_SPARSE = (0.003, 0.01, 0.03, 0.1)
K_PCA, K_PCA_ALL = (1, 2, 3, 5, 10), (1, 2, 3, 5, 10, 20)
SPCA = [(m, k) for m in (20, 50) for k in (1, 2, 3)]
K_PLS = (1, 2, 3)
LAM_FT = (0.003, 0.01, 0.03, 0.1)
N_STAB, STAB_C, STAB_MIN = 100, 0.1, 0.6
PAIR_GAIN, PAIR_MAX = 0.005, 6
METHODS = ("L1 X50", "L1 top200", "stab X50", "stab top200", "PCA X50", "PCA all", "sPCA", "PLS X50", "pairs top10 sum",
           "pairs top10 lr", "pairs top30 sum", "pairs top30 lr", "L1 FT", "L sparse")


def lr2(X, yv):
    """balanced L2 regression (penalty 1/2 |w|^2, as sklearn C = 1) -> w, b"""
    return W.lr_prior(X, yv.astype(float), np.zeros(X.shape[1]), 0.0, 1.0)


def lr1(X, yv, C):
    return LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=1000).fit(X, yv)


def pca_scores(F):
    """F: features x 209 -> principal component scores (209 x k), each with unit variance (label-free)"""
    A = F.T - F.T.mean(0); U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :min(50, U.shape[1])] * np.sqrt(len(A))


def inner_folds(dup, yv, D, rng):
    """N_REP fold labellings of D: whole copy blocks, blocks with a nonrobust task spread evenly"""
    b = dup[D]; ub = np.unique(b); pos = np.array([yv[D][b == u].max() for u in ub]); out = []
    for _ in range(N_REP):
        f = np.empty(len(ub), int); off = rng.integers(N_FOLD)
        for cl in (0, 1):
            ix = rng.permutation(np.flatnonzero(pos == cl)); f[ix] = (np.arange(len(ix)) + off) % N_FOLD
        out.append(f[np.searchsorted(ub, b)])
    return out


def inner_auc(c, yv, D, folds, fit_all, n_cfg):
    """pooled out-of-fold AUC over D for every config; fit_all(tr, te) -> (n_cfg, len(te)) scores (tr, te: task indices)"""
    A = np.zeros(n_cfg)
    for f in folds:
        oof = np.zeros((n_cfg, len(D)))
        for k in range(N_FOLD):
            te = f == k
            if te.any():
                oof[:, te] = fit_all(D[~te], D[te])
        A += P.auc_src(oof, np.arange(len(D)), yv[D], c["src"][D])
    return A / len(folds)


def m_l1(c, yv, D, folds, F):
    X = F.T
    fit_all = lambda tr, te: np.array([lr1(X[tr], yv[tr], C).decision_function(X[te]) for C in C_L1])
    j = int(np.argmax(inner_auc(c, yv, D, folds, fit_all, len(C_L1)))); m = lr1(X[D], yv[D], C_L1[j])
    return m.decision_function(X), dict(C=C_L1[j], n=int((m.coef_[0] != 0).sum()), sel=np.flatnonzero(m.coef_[0] != 0))


def m_stab(c, yv, D, F, rng):
    X = F.T; cnt = np.zeros(len(F))
    for _ in range(N_STAB):
        sub = D[P.split_frac(rng, yv[D], c["src"][D], 0.5)]; cnt += lr1(X[sub], yv[sub], STAB_C).coef_[0] != 0
    fr = cnt / N_STAB; keep = np.flatnonzero(fr >= STAB_MIN)
    if len(keep) < 3:
        keep = np.argsort(-fr)[:3]
    w, b = lr2(X[D][:, keep], yv[D])
    return X[:, keep] @ w + b, dict(n=len(keep), sel=keep)


def m_pcs(c, yv, D, folds, Z, ks):
    def fit_all(tr, te):
        out = []
        for k in ks:
            w, b = lr2(Z[tr, :k], yv[tr]); out.append(Z[te, :k] @ w + b)
        return np.array(out)
    j = int(np.argmax(inner_auc(c, yv, D, folds, fit_all, len(ks)))); k = ks[j]; w, b = lr2(Z[D, :k], yv[D])
    return Z[:, :k] @ w + b, dict(k=k)


def m_spca(c, yv, D, folds):
    Mo, src = c["Mo"], c["src"]

    def build(tr):
        top = P.top_list(np.abs(L.z_auc(Mo, tr, yv[tr], src[tr])), c["have"], c["cgrp"], 50)
        return {m: pca_scores(Mo[top[:m]]) for m in (20, 50)}

    def fit_all(tr, te):
        Zs = build(tr); out = []
        for m, k in SPCA:
            w, b = lr2(Zs[m][tr, :k], yv[tr]); out.append(Zs[m][te, :k] @ w + b)
        return np.array(out)
    j = int(np.argmax(inner_auc(c, yv, D, folds, fit_all, len(SPCA)))); m, k = SPCA[j]; Z = build(D)[m]; w, b = lr2(Z[D, :k], yv[D])
    return Z[:, :k] @ w + b, dict(m=m, k=k)


def m_pls(c, yv, D, folds, F):
    X = F.T
    fit_all = lambda tr, te: np.array([PLSRegression(n_components=k).fit(X[tr], yv[tr].astype(float)).predict(X[te]).ravel() for k in K_PLS])
    j = int(np.argmax(inner_auc(c, yv, D, folds, fit_all, len(K_PLS)))); k = K_PLS[j]
    return PLSRegression(n_components=k).fit(X[D], yv[D].astype(float)).predict(X).ravel(), dict(k=k)


def m_pairs(c, yv, D, folds, top_n, zD):
    """Andrey's search: best pair of the top_n single features, grown while the inner AUC rises"""
    Mo, src = c["Mo"], c["src"]; top = P.top_list(np.abs(zD), c["have"], c["cgrp"], top_n); V = []
    for f in folds:                                    # out-of-fold signed values: signs read on the inner training part
        v = np.zeros((len(top), len(D)))
        for k in range(N_FOLD):
            te = f == k; tr = D[~te]
            if te.any():
                s = np.where(P.auc_src(Mo[top], tr, yv[tr], src[tr]) >= 0.5, 1.0, -1.0); v[:, te] = Mo[top][:, D[te]] * s[:, None]
        V.append(v)

    def score(sets):
        return sum(P.auc_src(np.array([v[list(s)].sum(0) for s in sets]), np.arange(len(D)), yv[D], src[D]) for v in V) / len(V)
    pairs = list(combinations(range(len(top)), 2)); a = score(pairs); best = list(pairs[int(np.argmax(a))]); a0 = a.max()
    while len(best) < PAIR_MAX:
        rest = [i for i in range(len(top)) if i not in best]
        a = score([tuple(best + [i]) for i in rest]); j = int(np.argmax(a))
        if a[j] - a0 < PAIR_GAIN:
            break
        best.append(rest[j]); a0 = a[j]
    feats = top[best]; s = np.where(P.auc_src(Mo[feats], D, yv[D], src[D]) >= 0.5, 1.0, -1.0); Xs = (Mo[feats] * s[:, None]).T
    w, b = lr2(Xs[D], yv[D])
    return Xs.sum(1), Xs @ w + b, dict(n=len(feats), sel=feats)


def l1_ft(X, yv, w0, b0, lam, iters=300):
    """balanced mean log-loss of the weights w0 + delta (intercept free) + lam |delta|_1, FISTA from delta = 0"""
    sw = W.bal(yv) / len(yv); Xa = np.c_[X, np.ones(len(X))]
    Lc = 0.25 * np.linalg.eigvalsh(Xa.T @ (Xa * sw[:, None])).max() + 1e-9
    d = np.zeros(X.shape[1]); b = b0; yd, yb, t = d.copy(), b, 1.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ (w0 + yd) + yb, -30, 30))); r = sw * (p - yv)
        dn = yd - (X.T @ r) / Lc; dn = np.sign(dn) * np.maximum(np.abs(dn) - lam / Lc, 0); bn = yb - r.sum() / Lc
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2; yd = dn + (t - 1) / tn * (dn - d); yb = bn + (t - 1) / tn * (bn - b); d, b, t = dn, bn, tn
    return w0 + d, b, int((np.abs(d) > 1e-8).sum())


def m_l1ft(c, yv, D, folds, F, xp):
    X = F.T
    def fit_all(tr, te):
        out = []
        for lam in LAM_FT:
            w, b, _ = l1_ft(X[tr], yv[tr].astype(float), xp["w0"], xp["b0"], lam); out.append(X[te] @ w + b)
        return np.array(out)
    j = int(np.argmax(inner_auc(c, yv, D, folds, fit_all, len(LAM_FT)))); w, b, nch = l1_ft(X[D], yv[D].astype(float), xp["w0"], xp["b0"], LAM_FT[j])
    return X @ w + b, dict(lam=LAM_FT[j], n=nch)


def l_sparse(c, hidden, top):
    """L1 on the other models' rows (tasks outside 'hidden'), C by 5-fold cross-validation over task blocks on those rows"""
    rows, ys, tk = [], [], []
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~hidden); rows.append(Mm[top].T[T]); ys.append(yo[T]); tk.append(T)
    X, Y, tk = np.vstack(rows), np.concatenate(ys), np.concatenate(tk); ub = np.unique(c["dup"][tk])
    fold = np.random.default_rng(5).permutation(len(ub)) % N_FOLD; fr = fold[np.searchsorted(ub, c["dup"][tk])]; A = []
    for C in C_SPARSE:
        oof = np.zeros(len(Y))
        for k in range(N_FOLD):
            te = fr == k; oof[te] = lr1(X[~te], Y[~te], C).decision_function(X[te])
        A.append(P.auc_src(oof[None], np.arange(len(Y)), Y, np.zeros(len(Y), int))[0])
    C = C_SPARSE[int(np.argmax(A))]; m = lr1(X, Y, C)
    return m.decision_function(c["Mo"][top].T), dict(C=C, n=int((m.coef_[0] != 0).sum()))


def fold_job(c, yv, D, test, xp, Zall, lsp, seed):
    rng = np.random.default_rng(seed); folds = inner_folds(c["dup"], yv, D, rng); Mo, src, lab = c["Mo"], c["src"], c["lab"]
    zD = L.z_auc(Mo, D, yv[D], src[D]); X50 = Mo[xp["top"]]; top200 = P.top_list(np.abs(zD), c["have"], c["cgrp"], 200)
    out, dg = {}, {}
    out["L1 X50"], dg["L1 X50"] = m_l1(c, yv, D, folds, X50); dg["L1 X50"]["sel"] = xp["top"][dg["L1 X50"]["sel"]]
    out["L1 top200"], dg["L1 top200"] = m_l1(c, yv, D, folds, Mo[top200]); dg["L1 top200"]["sel"] = top200[dg["L1 top200"]["sel"]]
    out["stab X50"], dg["stab X50"] = m_stab(c, yv, D, X50, rng); dg["stab X50"]["sel"] = xp["top"][dg["stab X50"]["sel"]]
    out["stab top200"], dg["stab top200"] = m_stab(c, yv, D, Mo[top200], rng); dg["stab top200"]["sel"] = top200[dg["stab top200"]["sel"]]
    out["PCA X50"], dg["PCA X50"] = m_pcs(c, yv, D, folds, pca_scores(X50), K_PCA)
    out["PCA all"], dg["PCA all"] = m_pcs(c, yv, D, folds, Zall, K_PCA_ALL)
    out["sPCA"], dg["sPCA"] = m_spca(c, yv, D, folds)
    out["PLS X50"], dg["PLS X50"] = m_pls(c, yv, D, folds, X50)
    for n in (10, 30):
        a, b, g = m_pairs(c, yv, D, folds, n, zD); out["pairs top%d sum" % n], out["pairs top%d lr" % n] = a, b; dg["pairs top%d" % n] = g
    out["L1 FT"], dg["L1 FT"] = m_l1ft(c, yv, D, folds, X50, xp)
    out["L sparse"], dg["L sparse"] = lsp
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    sO = np.where(zD >= 0, 1.0, -1.0); tri = P.top_list(np.abs(zD), c["have"], c["cgrp"], 3)
    base = zl((Mo[tri] * sO[tri][:, None]).sum(0) / np.sqrt(3)) + zl(Mo[c["fix"]["P"]] * xp["sgn"]["P"]) \
        + 0.5 * zl(Mo[c["fix"]["coh"]] * xp["sgn"]["coh"]) + 0.5 * zl(Mo[c["fix"]["far"]] * xp["sgn"]["far"])
    ref = {"L as is": xp["Lsc"], "final with L": base + zl(xp["Lsc"]), "final without L": base}
    for m in METHODS:
        ref["final, %s instead of L" % m] = base + zl(out[m])
    return {k: v[test] for k, v in {**out, **ref}.items()}, dg


def split_job(c, yv, sp, xp, Zall, lsp, seed):
    H, Hb, D = sp; sc, dg = fold_job(c, yv, D, H, xp, Zall, lsp, seed)
    return {k: W.third_metrics(v, yv, c["src"], H) for k, v in sc.items()}, dg


def loo_job(c, yv, t, xp, Zall, lsp, seed):
    D = np.flatnonzero((yv >= 0) & (c["dup"] != c["dup"][t])); sc, dg = fold_job(c, yv, D, np.array([t]), xp, Zall, lsp, seed)
    return {k: float(v[0]) for k, v in sc.items()}, dg


def null_batch(c, splits, xps_s, xps_l, lsp_s, lsp_l, Zall, loo_t, ks):
    res = []
    for k in ks:
        yp = P.permute_src(np.random.default_rng(32500 + k), c["y"], c["src"])
        sp = [split_job(c, yp, s, x, Zall, l, 1000 * k + i)[0] for i, (s, x, l) in enumerate(zip(splits, xps_s, lsp_s))]
        lo = [loo_job(c, yp, t, x, Zall, l, 1000 * k + 500 + i)[0] for i, (t, x, l) in enumerate(zip(loo_t, xps_l, lsp_l))]
        S = {m: np.array([r[m] for r in lo]) for m in lo[0]}
        res.append(({m: float(np.mean([r[m][0] for r in sp])) for m in sp[0]}, W.loo_metrics(dict(c, lab=loo_t), S, yp)))
    return res


def run(out, n_split=200, n_null=40, n_jobs=8, loo_limit=0):
    t0 = time.time(); c = W.setup(out); y, lab = c["y"], c["lab"]
    loo_t = lab if not loo_limit else np.sort(lab[np.argsort(-y[lab], kind="stable")[:loo_limit]])   # a test: the nonrobust first
    log = open(os.path.join(out, "small32.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    Zall = pca_scores(c["Mo"][c["have"]])
    splits = W.make_splits(c, n_split)
    xps_s = Parallel(n_jobs=n_jobs)(delayed(W.x_part)(c, s[1]) for s in splits)
    xps_l = Parallel(n_jobs=n_jobs)(delayed(W.x_part)(c, c["dup"] == c["dup"][t]) for t in loo_t)
    lsp_s = Parallel(n_jobs=n_jobs)(delayed(l_sparse)(c, s[1], x["top"]) for s, x in zip(splits, xps_s))
    lsp_l = Parallel(n_jobs=n_jobs)(delayed(l_sparse)(c, c["dup"] == c["dup"][t], x["top"]) for t, x in zip(loo_t, xps_l))
    pr("setup %.0fs: %d splits, %d LOO folds; sparse L keeps %s of 50 inputs (median over LOO folds)" % (
        time.time() - t0, n_split, len(loo_t), np.median([g[1]["n"] for g in lsp_l])))
    SP = Parallel(n_jobs=n_jobs)(delayed(split_job)(c, y, s, x, Zall, l, i) for i, (s, x, l) in enumerate(zip(splits, xps_s, lsp_s)))
    LO = Parallel(n_jobs=n_jobs)(delayed(loo_job)(c, y, t, x, Zall, l, 500 + i) for i, (t, x, l) in enumerate(zip(loo_t, xps_l, lsp_l)))
    rows = list(SP[0][0]); cl = dict(c, lab=loo_t)
    sa = {m: np.array([r[0][m][0] for r in SP]) for m in rows}; sf = {m: np.array([r[0][m][1] for r in SP]) for m in rows}
    S = {m: np.array([r[0][m] for r in LO]) for m in rows}; lm = W.loo_metrics(cl, S, y)
    pr("real %.0fs" % (time.time() - t0))
    res = {"rows": {}, "diag": {}, "paired": {}}
    # what the methods chose (LOO folds and splits)
    for key in ("L1 X50", "L1 top200", "stab X50", "stab top200", "PCA X50", "PCA all", "sPCA", "PLS X50", "pairs top10", "pairs top30", "L1 FT", "L sparse"):
        gl = [r[1][key] for r in LO]; gs = [r[1][key] for r in SP]; d = {}
        for nm, g in (("loo", gl), ("splits", gs)):
            e = {}
            for f in ("n", "k", "C", "m", "lam"):
                if f in g[0]:
                    e[f] = float(np.median([x[f] for x in g]))
            if "sel" in g[0]:
                e["often"] = [(c["names"][i], n) for i, n in Counter(int(i) for x in g for i in x["sel"]).most_common(8)]
            d[nm] = e
        res["diag"][key] = d
        pr("%-12s LOO: %s | splits: %s" % (key, {k: v for k, v in d["loo"].items() if k != "often"}, {k: v for k, v in d["splits"].items() if k != "often"}))
        if "often" in d["loo"]:
            pr("             most often in LOO folds: %s" % d["loo"]["often"][:6])
    pr("\n%-40s | third (%d splits): AUC mean, share > 0.5, FA(3 of 4)/40 | LOO: AUC LL FA9 FA10" % ("model", n_split))
    for m in rows:
        r = dict(third_auc=float(sa[m].mean()), third_sd=float(sa[m].std()), third_win=float((sa[m] > 0.5).mean()), third_fa=float(np.nanmean(sf[m])), loo=list(lm[m]))
        res["rows"][m] = r
        pr("%-40s | %.3f %.2f %4.1f | LOO %.3f %+6.1f%% %3d %3d" % (m, r["third_auc"], r["third_win"], r["third_fa"], *r["loo"]))
    pr("\npaired on the splits: mean dAUC on the third, share of splits A better / worse")
    for a, b in [(m, "L as is") for m in METHODS] + [("final, %s instead of L" % m, "final with L") for m in METHODS] + [("final without L", "final with L")]:
        dd = sa[a] - sa[b]; res["paired"]["%s vs %s" % (a, b)] = [float(dd.mean()), float((dd > 0).mean()), float((dd < 0).mean())]
        pr("   %-38s vs %-14s %+.3f  better %.2f worse %.2f" % (a, b, dd.mean(), (dd > 0).mean(), (dd < 0).mean()))
    np.savez_compressed(os.path.join(out, "small32.npz"), rows=np.array(rows), third_auc=np.array([sa[m] for m in rows]),
                        third_fa=np.array([sf[m] for m in rows]), loo=np.array([S[m] for m in rows]), loo_t=loo_t, y=y)
    json.dump(res, open(os.path.join(out, "small32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("real part saved %.0fs" % (time.time() - t0))
    if not n_null:
        return
    batches = [list(range(i, n_null, n_jobs)) for i in range(min(n_jobs, n_null))]
    NB = Parallel(n_jobs=n_jobs)(delayed(null_batch)(c, splits, xps_s, xps_l, lsp_s, lsp_l, Zall, loo_t, b) for b in batches)
    NL = [r for b in NB for r in b]
    gA = np.array([max(n[0][m] for m in METHODS) for n in NL]); gL = np.array([max(n[1][m][0] for m in METHODS) for n in NL])
    pr("\nnull %.0fs (%d copies); best of the %d methods on a null copy: third AUC median %.3f / 95%% %.3f; LOO AUC %.3f / %.3f" % (
        time.time() - t0, len(NL), len(METHODS), np.median(gA), np.percentile(gA, 95), np.median(gL), np.percentile(gL, 95)))
    res["null_best_of_methods"] = dict(third=[float(np.median(gA)), float(np.percentile(gA, 95))], loo=[float(np.median(gL)), float(np.percentile(gL, 95))])
    pr("%-40s | third: null 95%%, p | LOO: null 95%% AUC, p AUC / LL | p over all methods: third / LOO AUC" % "model")
    for m in rows:
        r = res["rows"][m]; na = np.array([n[0][m] for n in NL]); la = np.array([n[1][m][0] for n in NL]); ll = np.array([n[1][m][1] for n in NL])
        p = lambda v, d: float((1 + (d >= v).sum()) / (1 + len(d)))
        r.update(null_third95=float(np.percentile(na, 95)), p_third=p(r["third_auc"], na), null_loo95=float(np.percentile(la, 95)),
                 p_loo=[p(r["loo"][0], la), p(r["loo"][1], ll)], p_glob=[p(r["third_auc"], gA), p(r["loo"][0], gL)])
        pr("%-40s | %.3f %.3f | %.3f, p %.3f / %.3f | %.3f / %.3f" % (m, r["null_third95"], r["p_third"], r["null_loo95"], *r["p_loo"], *r["p_glob"]))
    json.dump(res, open(os.path.join(out, "small32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 40, int(a[4]) if len(a) > 4 else 8, int(a[5]) if len(a) > 5 else 0)
