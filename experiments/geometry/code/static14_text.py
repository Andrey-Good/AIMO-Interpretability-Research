"""Exp 14d check: are the static clusters just 'formula vs prose'? For 30 random tasks (p32 points, <think>, layer 36):
GMM split as in static14, share of formula tokens (digits, operators, brackets, LaTeX, formula pieces) in every point,
and how much of that share the split explains (eta^2 = between-cluster variance / total). Same on the surrogate. No labels.
usage: static14_text.py"""
import glob, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from junk12 import vocab_kinds, KINDS
from clusters14 import points, surrogate
from static14 import pca
from sklearn.mixture import GaussianMixture

kinds, _ = vocab_kinds(); FORM = np.isin(kinds, [KINDS.index(k) for k in ("digit", "mathop", "bracket", "latex", "mixed")])
files = sorted(glob.glob(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom", "g*.npz"))); rng = np.random.default_rng(0)


def eta2(lab, x):
    m = x.mean(); return sum((lab == c).sum() * (x[lab == c].mean() - m) ** 2 for c in set(lab)) / (((x - m) ** 2).sum() + 1e-12)


rows = []
for f in rng.choice(files, 30, replace=False):
    z = np.load(f); te = int(z["think_end_pos"]); keep = z["keep36"]; te = te if te >= 0 else len(keep)
    gid = z["ids"][z["roles"] == 1][:te]; pos = np.where(keep[:te])[0]
    P = z["proj36"][:te].astype(np.float64)[pos]; fs = FORM[gid[pos]].astype(float)
    out = []
    for sur in (False, True):
        Q = surrogate(P, np.random.default_rng(1)) if sur else P
        X, rg = points(Q, pos, "p32", None)
        if len(X) < 60:
            break
        Y = pca(X, 10); Y /= np.sqrt((Y ** 2).sum(1).mean())
        bic = [GaussianMixture(k, covariance_type="diag", n_init=2, random_state=0, reg_covar=1e-4).fit(Y) for k in range(1, 9)]
        g = bic[int(np.argmin([m.bic(Y) for m in bic]))]; lab = g.predict(Y)
        share = np.array([fs[a:b].mean() for a, b in rg])
        pc1 = abs(np.corrcoef(Y[:, 0], share)[0, 1])
        out.append((len(set(lab)), eta2(lab, share), pc1))
    if len(out) == 2:
        rows.append((os.path.basename(f), *out[0], *out[1]))
        print("%s  real: k %d, eta2(formula share) %.2f, |r(PC1, share)| %.2f   surrogate: k %d, eta2 %.2f, |r| %.2f" % rows[-1], flush=True)
R = np.array([r[1:] for r in rows])
print("\nmedian over %d tasks: real k %.0f, eta2 %.2f, |r(PC1)| %.2f; surrogate k %.0f, eta2 %.2f, |r(PC1)| %.2f" % (len(R), *np.median(R, 0)))
