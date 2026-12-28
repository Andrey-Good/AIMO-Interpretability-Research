"""Exp 14d: clusters without time (Andrey 27.10, night): all points of the path are one cloud, as if everything happened at once;
clusters are found only from where the points are, so a region the model came back to many times for short moments is one
cluster too (stays in time make a 'staircase' of new places instead). No labels used.
Points: the same cuts as clusters14 (8 / 32 / 256 tokens, sentences, paragraphs = blank-line steps) of the <think> part,
layer 36; per task 10 principal directions.
Static features:
  gmm   Gaussian mixture (diagonal), number of parts by BIC (1..8): parts, BIC gain per point over one Gaussian, weights
        entropy, largest part; radius of a part / radius of the cloud; Calinski-Harabasz, Davies-Bouldin of that split
  km    k-means k = 2..6: best silhouette and its k
  nn    clumpiness: median nearest-neighbour distance / the same for a Gaussian cloud with the same mean and covariance
  bc    bimodality coefficient of the first 3 principal directions (max and mean)
  hd    HDBSCAN on 5 directions (clusters >= 128 tokens): clusters, noise share, mean membership
Bridge to time (my addition): with the static clusters fixed, how many separate visits a cluster gets, share of clusters
visited more than once, and the three kinds of moves (same / new / old) along time.
Surrogate as in clusters14 (2 per task): '_sur' and real minus surrogate '_dsur'.
usage: static14.py <geom_dir> <out.csv> [reps=p8,p32,p256,sent,st]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joblib import Parallel, delayed
from clusters14 import points, surrogate, visits

REPS = ("p8", "p32", "p256", "sent", "st")


def pca(X, k):
    mu = X.mean(0); _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return (X - mu) @ Vt[:min(k, len(X) - 1)].T


def bimod(x):
    from scipy.stats import skew, kurtosis
    n = len(x); g, k = skew(x), kurtosis(x)
    return float((g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def static_feats(X, tokc, rng):
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
    from sklearn.neighbors import NearestNeighbors
    f = {}; n = len(X)
    if n < 30:
        return f
    Y = pca(X, 10); Y = Y / (np.sqrt((Y ** 2).sum(1).mean()) + 1e-12)        # unit RMS radius: scale-free
    # Gaussian mixture, parts by BIC
    kmax = int(min(8, n // 15)); bic, models = [], []
    for k in range(1, kmax + 1):
        g = GaussianMixture(k, covariance_type="diag", n_init=2, random_state=0, reg_covar=1e-4).fit(Y)
        bic.append(g.bic(Y)); models.append(g)
    kb = int(np.argmin(bic)); g = models[kb]; lab = g.predict(Y); w = g.weights_
    f["gmm_k"] = kb + 1; f["gmm_bic_gain"] = float((bic[0] - bic[kb]) / n)
    f["gmm_w_entropy"] = float(-(w * np.log(w)).sum() / np.log(len(w))) if len(w) > 1 else 0.0; f["gmm_w_max"] = float(w.max())
    if len(set(lab)) > 1:
        rad = [np.sqrt(((Y[lab == c] - Y[lab == c].mean(0)) ** 2).sum(1).mean()) for c in set(lab)]
        f["gmm_radius_rel"] = float(np.mean(rad))                             # cloud radius is 1
        f["gmm_ch"] = float(calinski_harabasz_score(Y, lab) / n); f["gmm_db"] = float(davies_bouldin_score(Y, lab))
    # k-means silhouette
    sub = rng.choice(n, min(n, 1500), replace=False); best = (-1, 0)
    for k in range(2, 7):
        if n < 5 * k:
            break
        l = KMeans(k, n_init=3, random_state=0).fit_predict(Y)
        s = silhouette_score(Y[sub], l[sub]) if len(set(l[sub])) > 1 else -1
        best = max(best, (s, k))
    f["km_sil"], f["km_k"] = float(best[0]), best[1]
    # clumpiness against a Gaussian cloud with the same covariance
    nn = lambda A: np.median(NearestNeighbors(n_neighbors=2).fit(A).kneighbors(A)[0][:, 1])
    G = rng.multivariate_normal(Y.mean(0), np.cov(Y.T), n)
    f["nn_clump"] = float(nn(Y) / (nn(G) + 1e-12))
    bcs = [bimod(Y[:, j]) for j in range(min(3, Y.shape[1]))]; f["bc_max"] = max(bcs); f["bc_mean"] = float(np.mean(bcs))
    # HDBSCAN, clusters >= 128 tokens
    ms = max(5, int(round(128 / max(np.mean(tokc), 1))))
    if n >= 3 * ms:
        h = HDBSCAN(min_cluster_size=ms, min_samples=min(ms, 10)).fit(Y[:, :5]); hl = h.labels_
        f["hd_k"] = int(hl.max() + 1); f["hd_noise"] = float((hl < 0).mean())
        f["hd_prob"] = float(h.probabilities_[hl >= 0].mean()) if (hl >= 0).any() else 0.0
    # bridge to time: the static GMM parts, followed along time
    vis = visits(lab, 2)
    if len(vis) > 1:
        cnt = {}
        for v in vis:
            cnt[v[0]] = cnt.get(v[0], 0) + 1
        f["t_visits_per_cluster"] = float(np.mean(list(cnt.values()))); f["t_revisited_share"] = float(np.mean([c > 1 for c in cnt.values()]))
        seen = {vis[0][0]}; kinds = []
        for k in range(len(vis) - 1):
            p, q = vis[k][0], vis[k + 1][0]; kinds.append("same" if q == p else ("old" if q in seen else "new")); seen.add(q)
        for t in ("same", "new", "old"):
            f["t_%s_share" % t] = float(np.mean([x == t for x in kinds]))
        f["t_moves_per1k"] = len(kinds) / max(tokc.sum(), 1) * 1000
    return f


def one_path(P, pos, bounds, reps, rng):
    out = {}
    for rep in reps:
        X, rg = points(P, pos, rep, bounds.get(rep))
        for k, v in static_feats(X, rg[:, 1] - rg[:, 0], rng).items():
            out[f"{rep}_st_{k}"] = v
    return out


def task(gpath, reps):
    warnings.filterwarnings("ignore")
    i = int(os.path.basename(gpath)[1:4]); t0 = time.time()
    try:
        z = np.load(gpath); te = int(z["think_end_pos"]); keep = z["keep36"]; te = te if te >= 0 else len(keep)
        pos = np.where(keep[:te])[0]; P = z["proj36"][:te].astype(np.float64)[pos]
        sb = z["step_bounds"]; bounds = {"st": sb[sb[:, 1] <= te]}
        if "sent" in reps:
            from text_units07 import units
            u = units(z["ids"][z["roles"] == 1], "sent")[:te]
            s0 = np.r_[0, np.where(np.diff(u) != 0)[0] + 1]; e0 = np.r_[s0[1:], te]; ok = e0 - s0 >= 2
            bounds["sent"] = np.c_[s0[ok], e0[ok]]
        rng = np.random.default_rng(i)
        real = one_path(P, pos, bounds, reps, rng); sur = {}
        rs = np.random.default_rng(1000 + i)
        for s in range(2):
            for k, v in one_path(surrogate(P, rs), pos, bounds, reps, rng).items():
                sur.setdefault(k, []).append(v)
        out = {"i": i}
        for k, v in real.items():
            out[k] = v
            if k in sur:
                m = float(np.nanmean(sur[k])); out[k + "_sur"] = m
                out[k + "_dsur"] = v - m if np.isfinite(v) and np.isfinite(m) else np.nan
        out["seconds"] = round(time.time() - t0, 1)
        return out
    except Exception as e:
        return {"i": i, "error": repr(e)[:200], "seconds": 0.0}


def main(gdir, out_csv, reps=",".join(REPS)):
    reps = tuple(reps.split(",")); t0 = time.time()
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")), key=lambda f: -os.path.getsize(f))
    rows = sorted(Parallel(n_jobs=int(os.environ.get("JOBS", "6")))(delayed(task)(f, reps) for f in files), key=lambda r: r["i"])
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
    print("%d tasks, %d columns -> %s  %.0fs (slowest %.0fs)" % (len(rows), len(keys), out_csv, time.time() - t0, max(r["seconds"] for r in rows)))


if __name__ == "__main__":
    main(*sys.argv[1:])
