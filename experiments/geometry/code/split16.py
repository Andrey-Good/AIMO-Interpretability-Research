"""Exp 16 (Andrey 28.10 evening). No labels used.
(1) R8 split into clusters. Points = the 8-token block means of R8 itself (whole generation, keep36, layer 36, 256-d), at the
    8 block-border offsets. The points are clustered without time (all at once): k-means K = 2, 3, 4, 6, 8 (20 principal
    directions) and a diagonal Gaussian mixture with parts by BIC (10 directions). Then exactly (law of total variance)
        R8 = R8_in + R8_between,
        R8_in      = 8 sum_c (n_c / B) Var_c(points) / Var(tokens)       - how wide the clusters are,
        R8_between = 8 sum_c (n_c / B) |mu_c - mu|^2 / Var(tokens)        - how far the clusters lie from each other;
    per cluster: its width 8 Var_c(points) / Var(all tokens); its own R8 = 8 Var_c(points) / Var(its tokens) (the cluster's
    blocks glued into a new sequence, as Andrey said); distances between centres sqrt(8 |mu_a - mu_b|^2 / Var(tokens)).
    Per direction (my addition): how R8 spreads over the principal directions of the points.
(2) Transit numbers of exp 14 as shares of all moves - returns (same + old; new = 1 - returns), same, old - and paths per
    place, freed from length in two more ways: 'win' = counts pooled over fixed 2048-token windows of the <think> path;
    against 8 surrogates: '_sur' mean, '_dsur' real - mean, '_z' (real - mean) / sd. Residuals on length are taken in eval16.
usage: split16.py <geom_dir> <out.csv> [limit|0]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joblib import Parallel, delayed
from clusters14 import points, pca, labels_sp, visits, surrogate, TMIN

KS = (2, 3, 4, 6, 8)
WIN, N_SUR, GMM_FIT = 2048, 8, 4000
TR_REPS = ("p8", "p32", "sent")
ALGS = (("sp", 1.5), ("sp1", 1.0))


# ---------------- (1) R8 split ----------------
def blocks(X, w=8):
    B = len(X) // w; T = X[:B * w].reshape(B, w, -1)
    return T.mean(1), (T ** 2).sum((1, 2))          # block means; per block the sum of squared token norms


def clusterings(M, rng):
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    Y, _ = pca(M, 20); Y = Y / (np.sqrt((Y ** 2).sum(1).mean()) + 1e-12)
    out = {}
    for k in KS:
        if len(M) >= 5 * k:
            out["km%d" % k] = KMeans(k, n_init=4, random_state=0).fit_predict(Y)
    Z = Y[:, :10]; fit = Z[rng.choice(len(Z), GMM_FIT, replace=False)] if len(Z) > GMM_FIT else Z
    best = (np.inf, None)
    for k in range(1, int(min(8, len(fit) // 15)) + 1):
        g = GaussianMixture(k, covariance_type="diag", n_init=2, random_state=0, reg_covar=1e-4).fit(fit)
        b = g.bic(fit)
        if b < best[0]:
            best = (b, g)
    if best[1] is not None:
        out["gmm"] = best[1].predict(Z)
    return out


def split_feats(M, s2, tv, lab):
    f = {}; B = len(M); mu = M.mean(0); cl = np.unique(lab)
    n = np.array([(lab == c).sum() for c in cl], float); C = np.array([M[lab == c].mean(0) for c in cl])
    V = np.array([((M[lab == c] - C[k]) ** 2).sum(1).mean() for k, c in enumerate(cl)])
    tvc = np.array([s2[lab == c].sum() / (8 * n[k]) - (C[k] ** 2).sum() for k, c in enumerate(cl)])
    f["k"] = len(cl)
    f["in"] = 8 * (n / B * V).sum() / tv; f["between"] = 8 * (n / B * ((C - mu) ** 2).sum(1)).sum() / tv
    f["eta2"] = f["between"] / (f["in"] + f["between"])
    wid = 8 * V / tv
    f["wid_max"], f["wid_min"], f["wid_mean"] = wid.max(), wid.min(), wid.mean()
    f["wid_big"] = wid[n.argmax()]; f["wid_cv"] = wid.std() / wid.mean() if len(cl) > 1 else np.nan
    r8c = 8 * V / np.maximum(tvc, 1e-12)
    f["r8c_wmean"] = (n * r8c).sum() / n.sum(); f["r8c_max"], f["r8c_min"] = r8c.max(), r8c.min(); f["r8c_big"] = r8c[n.argmax()]
    if len(cl) > 1:
        D = np.sqrt(8 * ((C[:, None] - C[None]) ** 2).sum(2) / tv); iu = np.triu_indices(len(cl), 1)
        f["dist_mean"], f["dist_min"], f["dist_max"] = D[iu].mean(), D[iu].min(), D[iu].max()
        np.fill_diagonal(D, np.inf); f["dist_nn"] = D.min(1).mean()
        f["sep"] = f["dist_mean"] / np.sqrt(wid).mean()
    return f


def dir_feats(M, tv):
    lam = np.clip(np.linalg.eigvalsh(np.cov(M.T, bias=True))[::-1], 0, None)
    r = 8 * lam / tv; c = np.cumsum(r) / r.sum()
    return {"top1": c[0], "top3": c[2], "pr": r.sum() ** 2 / (r ** 2).sum(), "n50": int(np.searchsorted(c, 0.5) + 1), "r8_top1": r[0]}


# ---------------- (2) transit shares ----------------
def moves(lab):
    """moves between consecutive visits (exp 14): counts of all, same, old and the number of places"""
    vis = visits(lab, 0); same = old = 0; seen = set()
    for k, v in enumerate(vis):
        if k:
            if v[0] == vis[k - 1][0]:
                same += 1
            elif v[0] in seen:
                old += 1
        seen.add(v[0])
    return np.array([max(len(vis) - 1, 0), same, old, len(seen)], float)


def path_moves(P, pos, rep, mult, sb=None):
    X, _ = points(P, pos, rep, sb)
    if len(X) < 12:
        return np.full(4, np.nan)
    Y, _ = pca(X)
    return moves(labels_sp(Y, TMIN[rep], mult))


def shares(c):
    nt, same, old, npl = c
    ok = np.isfinite(nt) and nt > 0
    return {"ret": (same + old) / nt if ok else np.nan, "same": same / nt if ok else np.nan, "old": old / nt if ok else np.nan,
            "ppp": nt / npl if np.isfinite(npl) and npl > 0 else np.nan}


def task(gpath):
    try:
        return _task(gpath)
    except Exception as e:  # one odd task must not stop the run
        return {"i": int(os.path.basename(gpath)[1:4]), "error": repr(e)[:200], "seconds": 0.0}


def _task(gpath):
    warnings.filterwarnings("ignore")
    t0 = time.time(); i = int(os.path.basename(gpath)[1:4]); out = {"i": i}
    z = np.load(gpath); gid = z["ids"][z["roles"] == 1]; keep = z["keep36"]; Pall = z["proj36"]
    n = min(len(Pall), len(gid)); Pk = Pall[:n].astype(np.float64)[keep[:n]]
    rng = np.random.default_rng(i)
    for s in range(8):
        X = Pk[s:]; M, s2 = blocks(X); tv = X.var(0).sum()
        out["R8_o%d" % s] = 8 * M.var(0).sum() / tv
        if len(M) < 30:
            continue
        for k, v in dir_feats(M, tv).items():
            out["dir_%s_o%d" % (k, s)] = v
        for name, lab in clusterings(M, rng).items():
            for k, v in split_feats(M, s2, tv, lab).items():
                out["%s_%s_o%d" % (name, k, s)] = v
    # transit shares on the <think> path (as exp 14)
    te = int(z["think_end_pos"]); te = te if te >= 0 else len(keep)
    pos = np.where(keep[:te])[0]; P = Pall[:te].astype(np.float64)[pos]
    from text_units07 import units
    u = units(gid, "sent")[:te]
    s0 = np.r_[0, np.where(np.diff(u) != 0)[0] + 1]; e0 = np.r_[s0[1:], te]; ok = e0 - s0 >= 2
    sb = {"sent": np.c_[s0[ok], e0[ok]]}
    real = {(r, a): path_moves(P, pos, r, m, sb.get(r)) for r in TR_REPS for a, m in ALGS}
    rs = np.random.default_rng(1000 + i); sur = {k: [] for k in real}
    for _ in range(N_SUR):
        Q = surrogate(P, rs)
        for r in TR_REPS:
            for a, m in ALGS:
                sur[(r, a)].append(shares(path_moves(Q, pos, r, m, sb.get(r))))
    for (r, a), c in real.items():
        for q, v in shares(c).items():
            sv = np.array([d[q] for d in sur[(r, a)]], float); sv = sv[np.isfinite(sv)]
            out["%s_%s_%s" % (r, a, q)] = v
            mu = sv.mean() if len(sv) else np.nan; sd = sv.std(ddof=1) if len(sv) > 2 else np.nan
            out["%s_%s_%s_sur" % (r, a, q)] = mu
            out["%s_%s_%s_dsur" % (r, a, q)] = v - mu if np.isfinite(v) and np.isfinite(mu) else np.nan
            out["%s_%s_%s_z" % (r, a, q)] = (v - mu) / sd if np.isfinite(v) and np.isfinite(mu) and np.isfinite(sd) and sd > 0 else np.nan
    # the same counts pooled over fixed 2048-token windows (short paths: the whole path is one window)
    starts = range(0, len(P) - WIN + 1, WIN) if len(P) >= WIN else [0]
    for r in ("p8", "p32"):
        for a, m in ALGS:
            tot = np.zeros(4)
            for st in starts:
                c = path_moves(P[st:st + WIN], None, r, m)
                if np.isfinite(c).all():
                    tot += c
            for q, v in shares(tot).items():
                out["%s_%s_%s_win" % (r, a, q)] = v
    out["think_tok"] = te; out["n_win"] = len(starts); out["seconds"] = round(time.time() - t0, 1)
    return out


def main(gdir, out_csv, limit=None):
    t0 = time.time(); limit = None if limit in (None, "0") else int(limit)
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")), key=lambda f: -os.path.getsize(f))[:limit]
    rows = sorted(Parallel(n_jobs=int(os.environ.get("JOBS", "6")))(delayed(task)(f) for f in files), key=lambda r: r["i"])
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + keys)
        for r in rows:
            w.writerow([idx[r["i"]]] + [r.get(k, "") for k in keys])
    for r in rows:
        if "error" in r:
            print("task g%03d failed: %s" % (r["i"], r["error"]))
    print("%d tasks, %d columns -> %s  %.0fs (slowest task %.0fs)" % (len(rows), len(keys), out_csv, time.time() - t0,
                                                                     max(r["seconds"] for r in rows)))


if __name__ == "__main__":
    main(*sys.argv[1:])
