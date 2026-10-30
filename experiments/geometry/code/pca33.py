"""Exp 33, addendum (Andrey 30.10): how few principal components of its 50 inputs can L keep in the Olmo model? L on the first m
components (m = 5 ... 50, fitted on the other models' rows; m = 50 is the exp 32 L itself, an L2 regression does not change under a
rotation) inside the exp 32 sum T + P + L + 1/2 coh + 1/2 far. The same 200 splits and leave-one-out as cross33; paired bootstrap
of the leave-one-out AUC difference with the current L; and 'chosen': the m whose L ranks the training tasks best, chosen inside
every fold - what taking the best-looking m gives when it is checked honestly.
usage: pca33.py <out_dir> [n_split] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import own32 as O
import cross33 as X
from joblib import Parallel, delayed
from sklearn.decomposition import PCA

MS = tuple(range(1, 51))
N_BOOT = 2000


def fold(w, hid, test):
    c = w["c"]; src, cg = c["src"], c["cgrp"]; oth = [m for m in X.MODELS if m != "olmo"]
    Mt, ht = w["W"]["olmo"]; y = w["yt"]["0.20"]; lab = w["lab"]; D = np.flatnonzero((y >= 0) & ~hid)
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    T = {m: np.flatnonzero((w["Y"][m]["0.20"] >= 0) & ~hid) for m in oth}
    zX, n = X.stouffer([X.zs(w, m, T[m], w["Y"][m]["0.20"]) for m in oth]); top = P.top_list(np.abs(zX), ht & (n >= 2), cg, 50)
    Xo, Yo = X.stack([(w["W"][m][0], T[m], w["Y"][m]["0.20"][T[m]]) for m in oth], top); F = Mt[top].T
    Ls = {"L 50 inputs": X.lr(Xo, Yo).decision_function(F)}
    pca = PCA(50, random_state=0).fit(Xo); Zo, Zf = pca.transform(Xo), pca.transform(F)   # components are nested: the first m
    for k in MS:
        Ls["PCA %d" % k] = X.lr(Zo[:, :k], Yo).decision_function(Zf[:, :k])
    best = max(MS, key=lambda k: X.auc1(Ls["PCA %d" % k], D, y[D], src)); Ls["PCA chosen"] = Ls["PCA %d" % best]
    zO = L.z_auc(Mt, D, y[D], src[D]); sO = np.sign(zO); sO[sO == 0] = 1; tri = P.top_list(np.abs(zO), ht, cg, 3)
    fx = {k: zl(Mt[f] * (1.0 if zX[f] >= 0 else -1.0)) for k, f in c["fix"].items()}
    base = zl((Mt[tri] * sO[tri][:, None]).sum(0) / np.sqrt(3)) + fx["P"] + 0.5 * fx["coh"] + 0.5 * fx["far"]
    out = {"final without L": base}
    for k, s in Ls.items():
        out["L alone: " + k] = s; out["final + " + k] = base + zl(s)
    return {k: v[test] for k, v in out.items()}, best


def run(out, n_split=200, n_jobs=8):
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; y = w["yt"]["0.20"]; src = c["src"]
    log = open(os.path.join(out, "pca33.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    r, _ = fold(w, np.zeros(len(y), bool), np.arange(len(y)))
    pr("check: L on all 50 components = L on the 50 inputs, max |diff| %.1e" % np.abs(r["L alone: PCA 50"] - r["L alone: L 50 inputs"]).max())
    cs = dict(c); cs["y"] = y; cs["lab"] = w["lab"]; splits = O.make_splits(cs, n_split)
    SP = Parallel(n_jobs=n_jobs)(delayed(fold)(w, s[1], s[0]) for s in splits)
    LO = Parallel(n_jobs=n_jobs)(delayed(fold)(w, c["dup"] == c["dup"][i], np.array([i])) for i in w["loo"])
    names = list(SP[0][0]); pr("done %.0fs" % (time.time() - t0))
    sa = {k: np.array([O.third_metrics(r[0][k], y, src, s[0])[0] for r, s in zip(SP, splits)]) for k in names}
    sf = {k: np.array([O.third_metrics(r[0][k], y, src, s[0])[1] for r, s in zip(SP, splits)]) for k in names}
    full = np.full((len(names), len(y)), np.nan); full[:, w["loo"]] = np.array([[r[0][k][0] for r in LO] for k in names])
    A, LLg = L.metrics(full, y, src); fa = [X.fa70(full[i][y >= 0], y[y >= 0]) for i in range(len(names))]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); rng = np.random.default_rng(33)
    B = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(N_BOOT)]
    ref, res = names.index("final + L 50 inputs"), {}
    fab = lambda s, b: X.fa70(s[b], y[b]); cur = {}
    pr("\n%-28s | leave-one-out: AUC   LL     FA70 | dAUC vs L on 50 inputs [95%%] | dFA70 [95%%] | third: AUC  FA70/40  better / worse than L on 50" % "score")
    for i, k in enumerate(names):
        d = dfa = ""
        if k.startswith("final + ") and i != ref:
            bs = np.array([P.auc_src(full[[i, ref]], b, y[b], src[b]) @ np.array([1, -1]) for b in B])
            d = "%+.3f [%+.3f; %+.3f]" % (A[i] - A[ref], np.percentile(bs, 2.5), np.percentile(bs, 97.5))
            bf = np.array([fab(full[i], b) - fab(full[ref], b) for b in B])
            dfa = "%+d [%+.0f; %+.0f]" % (fa[i] - fa[ref], np.percentile(bf, 2.5), np.percentile(bf, 97.5))
            cur[k] = [A[i] - A[ref], *np.percentile(bs, [2.5, 97.5]), fa[i] - fa[ref], *np.percentile(bf, [2.5, 97.5]),
                      sa[k].mean() - sa["final + L 50 inputs"].mean(), A[i], np.nanmean(sf[k])]
        dd = sa[k] - sa["final + L 50 inputs"] if k.startswith("final + ") else None
        res[k] = dict(loo=[float(A[i]), float(LLg[i]), fa[i]], third=[float(sa[k].mean()), float(np.nanmean(sf[k]))], d=d, dfa=dfa,
                      paired=[float((dd > 0).mean()), float((dd < 0).mean())] if dd is not None else None)
        pr("%-28s | %.3f %+6.1f%% %4d | %-28s | %-12s | %.3f %4.1f  %s" % (k, A[i], LLg[i], fa[i], d, dfa, sa[k].mean(), np.nanmean(sf[k]),
                                                                       "%.2f / %.2f" % tuple(res[k]["paired"]) if dd is not None and i != ref else ""))
    ch = Counter(r[1] for r in SP), Counter(r[1] for r in LO)
    pr("\nchosen m: splits %s; leave-one-out %s" % (ch[0].most_common(), ch[1].most_common()))
    res["chosen"] = {"splits": dict(ch[0]), "loo": dict(ch[1])}
    C = np.array([cur["final + PCA %d" % k] for k in MS[:-1]])          # m = 50 is the current model itself
    np.savez(os.path.join(out, "pca33.npz"), m=np.array(MS[:-1]), d_auc=C[:, 0], d_auc_lo=C[:, 1], d_auc_hi=C[:, 2], d_fa=C[:, 3],
             d_fa_lo=C[:, 4], d_fa_hi=C[:, 5], d_third=C[:, 6], loo_auc=C[:, 7], third_fa=C[:, 8], ref_auc=A[ref], ref_fa=fa[ref],
             ref_third=sa["final + L 50 inputs"].mean(), ref_third_fa=np.nanmean(sf["final + L 50 inputs"]),
             chosen_d_auc=A[names.index("final + PCA chosen")] - A[ref], chosen_d_third=sa["final + PCA chosen"].mean() - sa["final + L 50 inputs"].mean())
    json.dump(res, open(os.path.join(out, "pca33.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 8)
