"""Exp 54, addition of 30.12.2026: permutation tests on the 550 preset features of DeepSeek, labels always permuted INSIDE the source.
(a) family-wise p of the best single feature: max over features of |AUC - 0.5| over all labelled tasks (statistic of families54.fam_wise);
(b) the noise threshold of Table 3 (code/search37.py screen, lens 'own') on these 550 features instead of the pool of 6587, which is no
    longer available: 200 random thirds (own32.make_splits, seed 3201, copies kept together), sign from the 2/3, AUC over same-source
    pairs on the third; statistics = the best mean third AUC, and how many of the 30 best features of the 2/3 (one per near-copy group)
    keep AUC >= 0.60 on the third. Every permutation repeats the whole procedure, the splits included.
Labels: organizer style O_0.20 v2 (16 fragile / 156 robust). Both statistics are reported whatever they show.
usage: perm550.py <f209_plus.csv | f209_real.csv> <out.json> [n_perm of (b)] [n_jobs]        needs numpy and scipy"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, re, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, norm

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
N_FW = 50000            # (a) is cheap; with 2000 permutations its p moves between 0.0005 and 0.001 with the seed
N_SPLIT, H_FRAC, TOP_N, PASS, DUP_J, RHO_GROUP = 200, 1 / 3, 30, 0.60, 0.7, 0.8
W = {}


def load(path):
    T = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}; ids = sorted(T)
    uni = [r["feature"] for r in csv.DictReader(open(os.path.join(REPO, "experiments/geometry/01-families/results209/univariate_ours.csv"), encoding="utf-8"))]
    num = lambda s: float(s) if s not in ("", "nan", None) else np.nan
    X = np.array([[num(T[t][k]) for k in uni] for t in ids])
    keep = [j for j in range(len(uni)) if np.isfinite(X[:, j]).mean() >= 0.7 and np.nanstd(X[:, j]) > 0]
    lab = {r["task_id"]: r["org_hard_0.20"] for r in csv.DictReader(open(os.path.join(REPO, "experiments/labels/02-regraded-20261031/org-style/org-deepseek.csv"), encoding="utf-8"))}
    y = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[lab[t]] for t in ids]); src = np.array([t.startswith("text_") for t in ids]).astype(int)
    return ids, [uni[j] for j in keep], X[:, keep], y, src


def dup_groups(ids):
    """olmo32.dup_groups: char-5-gram Jaccard of the problem texts > 0.7"""
    d = json.load(open(os.path.join(REPO, "data/team-task-paraphrases-209/209_tasks_836_paraphrases.json"), encoding="utf-8"))
    d = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list)); T = {r["task_id"]: r["original_text"] for r in d}; sh = []
    for i in ids:
        s = re.sub(r"\s+", " ", T[i].lower()); sh.append({s[k:k + 5] for k in range(max(1, len(s) - 4))})
    g = np.arange(len(ids))
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if len(sh[a] & sh[b]) / len(sh[a] | sh[b]) > DUP_J:
                g[g == g[a]] = g[b]
    return g


def nscore(v):
    out = np.zeros(len(v)); ok = np.isfinite(v); out[ok] = norm.ppf((rankdata(v[ok]) - 0.5) / ok.sum()); return out     # missing = 0


def split_frac(rng, yl, sl):
    """olmo32.split_frac"""
    out = np.zeros(len(yl), bool)
    for c in (0, 1):
        per = [rng.permutation(np.flatnonzero((yl == c) & (sl == g))) for g in (0, 1)]
        k = int(round(H_FRAC * sum(len(p) for p in per))); want = np.array([H_FRAC * len(p) for p in per]); take = np.floor(want).astype(int); rest = k - take.sum()
        if rest > 0:
            fr = want - take; pr = fr / fr.sum() if fr.sum() > 0 else np.ones(2) / 2
            for _ in range(rest):
                g = rng.choice(2, p=pr); take[g] += 1; pr[g] = 0; pr = pr / pr.sum() if pr.sum() > 0 else np.ones(2) / 2
        for g in (0, 1):
            out[per[g][:take[g]]] = True
    return out


def screen(y):
    """-> best mean third AUC, its feature, mean number of the top 30 with third AUC >= 0.60"""
    M, src, dup, grp = W["M"], W["src"], W["dup"], W["grp"]; lab = np.flatnonzero(y >= 0); rng = np.random.default_rng(3201)
    H = np.zeros((N_SPLIT, len(y)), bool)
    for s in range(N_SPLIT):
        H[s, lab[split_frac(rng, y[lab], src[lab])]] = True
    D = np.stack([~np.isin(dup, dup[h]) for h in H])
    pi, ni = [], []
    for g in (0, 1):
        p, n = np.flatnonzero((y == 1) & (src == g)), np.flatnonzero((y == 0) & (src == g)); pi.append(np.repeat(p, len(n))); ni.append(np.tile(n, len(p)))
    pi, ni = np.concatenate(pi), np.concatenate(ni); G = (M[:, pi] > M[:, ni]) + np.float32(0.5) * (M[:, pi] == M[:, ni])

    def auc(mask):
        pm = (mask[:, pi] & mask[:, ni]).astype(np.float32); c = pm.sum(1); A = (G @ pm.T) / np.maximum(c, 1); A[:, c == 0] = 0.5; return A
    aD, aH = auc(D), auc(H); sg = np.where(aD >= 0.5, 1.0, -1.0); a = 0.5 + sg * (aH - 0.5); m = a.mean(1); top = 0
    for s in range(N_SPLIT):
        o = np.argsort(-np.abs(aD[:, s] - 0.5), kind="stable"); _, first = np.unique(grp[o], return_index=True); t = o[np.sort(first)[:TOP_N]]
        top += int((a[t, s] >= PASS - 1e-9).sum())
    return float(m.max()), int(m.argmax()), top / N_SPLIT


def permute(y, seed):
    rng = np.random.default_rng(seed); out = y.copy()
    for g in (0, 1):
        ix = np.flatnonzero(W["src"] == g); out[ix] = y[ix[rng.permutation(len(ix))]]
    return out


def init(d):
    W.update(d)


def null_one(k):
    r = screen(permute(W["y"], 910000 + k)); return r[0], r[2]


def family_wise(X, y, src, n, seed=1):
    lab = np.flatnonzero(y >= 0); Xl, yl, sl = X[lab], y[lab].astype(float), src[lab]; R, F = np.zeros_like(Xl), np.isfinite(Xl).astype(float)
    for j in range(Xl.shape[1]):
        ok = np.isfinite(Xl[:, j]); R[ok, j] = rankdata(Xl[ok, j])
    nn = F.sum(0)[:, None]

    def auc(Y):
        n1 = F.T @ Y; return (R.T @ Y - n1 * (n1 + 1) / 2) / np.maximum(n1 * (nn - n1), 1)
    A = auc(yl[:, None])[:, 0]; obs = np.abs(A - 0.5).max(); rng = np.random.default_rng(seed); null = []
    for a in range(0, n, 500):
        Y = np.tile(yl[:, None], (1, min(500, n - a)))
        for g in (0, 1):
            Y[sl == g] = rng.permuted(Y[sl == g], axis=0)
        null.append(np.abs(auc(Y) - 0.5).max(0))
    null = np.concatenate(null); return A, obs, null


if __name__ == "__main__":
    t0 = time.time(); path, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000; nj = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    ids, names, X, y, src = load(path); M = np.vstack([nscore(X[:, j]) for j in range(X.shape[1])]); dup = dup_groups(ids)
    rho = np.corrcoef(M); D = np.clip(1 - np.abs((rho + rho.T) / 2), 0, None); np.fill_diagonal(D, 0)
    grp = fcluster(linkage(squareform(D, checks=False), "average"), 1 - RHO_GROUP, "distance")
    d = dict(M=M.astype(np.float32), src=src, dup=dup, grp=grp, y=y); W.update(d); q = lambda v, p: round(float(np.quantile(v, p)), 3)
    A, obs, nu = family_wise(X, y, src, N_FW); b = int(np.argmax(np.abs(A - 0.5)))
    best, j, top = screen(y)
    with ProcessPoolExecutor(nj, initializer=init, initargs=(d,)) as ex:
        nl = np.array(list(ex.map(null_one, range(n), chunksize=10)))
    p = lambda null, v: round(float((1 + (null >= v - 1e-12).sum()) / (1 + len(null))), 5)
    res = dict(table=os.path.basename(path), labels="O_0.20 v2", n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()), n_features=len(names), n_copy_blocks=int((np.bincount(dup) > 1).sum()),
               tasks_in_copy_blocks=int(sum(c for c in np.bincount(dup) if c > 1)), feature_groups=int(grp.max()), permutation="inside the source",
               familywise=dict(best_feature=names[b], best_auc=round(float(A[b]), 3), null_med=q(nu + 0.5, .5), null_95=q(nu + 0.5, .95), p=p(nu, obs), n_perm=N_FW, exceed=int((nu >= obs - 1e-12).sum()), seed=1),
               thirds=dict(best_feature=names[j], best=round(best, 3), best_null_med=q(nl[:, 0], .5), best_null_95=q(nl[:, 0], .95), best_null_max=q(nl[:, 0], 1), best_p=p(nl[:, 0], best),
                           top30=round(top, 1), top30_null_med=q(nl[:, 1], .5), top30_null_95=q(nl[:, 1], .95), top30_p=p(nl[:, 1], top), n_perm=n, n_split=N_SPLIT, seeds="splits 3201, permutations 910000 + k"))
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1); print(json.dumps(res, indent=1)); print("%.0f s" % (time.time() - t0))
