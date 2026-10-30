"""Exp 33, addendum 2 (Andrey 30.10): what the weights of L look like and why the number of principal components it keeps hardly
matters. L as in the Olmo main model, fitted on all tasks: rows of DeepSeek / Qwen / Skywork, top 50 of the lens, C = 0.1,
balanced. Its inputs are normal scores, so a weight times the input's sd is the change of the logit per standard deviation.
  weights     the 50 weights: spread, sign against the lens, how much L's scores of Olmo's tasks move when one input is dropped,
              how well every input is predicted by the other 49 (R^2);
  components  PCA of the 50 inputs on the training rows: share of the inputs' variance, L's weight along every component and its
              share of L's variance, the same weights without the penalty (C = 1e4), every component's own AUC on the training rows
              and on Olmo's tasks; L refitted on the first m components and the final model with it, against the current ones;
  complexity  effective number of weights of the penalised regression, tr(H (H + I/C)^-1) - 1, on the 50 inputs and on m components;
  stability   N_BOOT bootstrap resamples of the tasks (blocks of copies together, all three models' rows of a task together; lens,
              top 50, components and weights refitted): agreement of L's scores of Olmo's tasks between resamples and the spread of
              their AUC, for L on the 50 inputs, on m components and on the top k inputs only.
usage: weights33.py <out_dir> [n_boot] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import cross33 as X
import pca33 as Q
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

MS = (5, 8, 10, 12, 15, 20, 25, 30, 40, 50)
KS = (10, 25, 40)


def build(w, tasks):
    """tasks: indices (a bootstrap multiset) the other models' rows come from -> lens z, top 50, rows, sources of the rows"""
    c = w["c"]; T = {m: tasks[w["Y"][m]["0.20"][tasks] >= 0] for m in P.OTHERS}
    zX, n = X.stouffer([X.zs(w, m, T[m], w["Y"][m]["0.20"]) for m in P.OTHERS])
    top = P.top_list(np.abs(zX), w["W"]["olmo"][1] & (n >= 2), c["cgrp"], 50)
    Xo, Yo = X.stack([(w["W"][m][0], T[m], w["Y"][m]["0.20"][T[m]]) for m in P.OTHERS], top)
    return zX, top, Xo, Yo, np.concatenate([c["src"][T[m]] for m in P.OTHERS]), np.concatenate([[m] * len(T[m]) for m in P.OTHERS])


def df_eff(Xm, Y, C=0.1):
    """effective number of weights of the balanced L2 logistic regression (unpenalised intercept not counted)"""
    m = X.lr(Xm, Y, C=C, it=2000); p = 1 / (1 + np.exp(-m.decision_function(Xm)))
    cw = len(Y) / (2.0 * np.bincount(Y)); s = cw[Y] * p * (1 - p); Xa = np.c_[np.ones(len(Xm)), Xm]
    H = Xa.T @ (Xa * s[:, None]); Pn = np.eye(Xa.shape[1]) / C; Pn[0, 0] = 0
    return float(np.trace(np.linalg.solve(H + Pn, H))) - 1


def variants(Xo, Yo, F):
    """L on the 50 inputs, on the first m components, on the top k inputs -> scores of F"""
    out = {"50 inputs": X.lr(Xo, Yo).decision_function(F)}
    pca = PCA(50, random_state=0).fit(Xo); Zo, Zf = pca.transform(Xo), pca.transform(F)
    for m in MS[:-1]:
        out["%d components" % m] = X.lr(Zo[:, :m], Yo).decision_function(Zf[:, :m])
    for k in KS:
        out["top %d inputs" % k] = X.lr(Xo[:, :k], Yo).decision_function(F[:, :k])
    return out


def boot_one(w, seed, base):
    c = w["c"]; rng = np.random.default_rng(seed); bl = np.unique(c["dup"]); pick = rng.choice(bl, len(bl))
    members = {b: np.flatnonzero(c["dup"] == b) for b in bl}; tasks = np.concatenate([members[b] for b in pick])
    zX, top, Xo, Yo, _, _ = build(w, tasks); V = variants(Xo, Yo, w["W"]["olmo"][0][top].T)
    lab, y, src = w["lab"], w["yt"]["0.20"], c["src"]; zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    return {k: (v[lab], X.auc1(v, lab, y[lab], src), X.auc1(base + zl(v), lab, y[lab], src)) for k, v in V.items()}


def run(out, n_boot=200, n_jobs=8):
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; y = w["yt"]["0.20"]; src = c["src"]; lab = w["lab"]; names = c["names"]
    log = open(os.path.join(out, "weights33.log"), "w", encoding="utf-8"); res = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    zX, top, Xo, Yo, srow, mrow = build(w, np.arange(len(y))); F = w["W"]["olmo"][0][top].T
    pr("L on all tasks: %d training rows (%s), %d nonrobust; Olmo: %d labelled, %d nonrobust" % (
        len(Yo), ", ".join("%s %d" % (m, (mrow == m).sum()) for m in P.OTHERS), Yo.sum(), len(lab), (y[lab] == 1).sum()))

    # weights of the 50 inputs
    m50 = X.lr(Xo, Yo); wt = m50.coef_[0] * Xo.std(0); s50 = m50.decision_function(F); o = np.argsort(-np.abs(wt)); a = np.abs(wt[o])
    agree = np.sign(wt) == np.sign(zX[top]); Rc = np.corrcoef(Xo.T); r2 = 1 - 1 / np.diag(np.linalg.inv(Rc))
    off = ~np.eye(50, dtype=bool); rf = np.corrcoef(F[lab].T)
    drop = np.array([np.corrcoef(X.lr(np.delete(Xo, j, 1), Yo).decision_function(np.delete(F, j, 1))[lab], s50[lab])[0, 1] for j in range(50)])
    pr("\n== weights of the 50 inputs (logit per sd) ==")
    pr("|weight|: largest %.3f, median %.3f, smallest %.3f; largest / median %.1f; below 1/10 of the largest: %d" % (
        a[0], np.median(a), a[-1], a[0] / np.median(a), (a < a[0] / 10).sum()))
    pr("share of the sum of |weights|: top 5 %.0f%%, top 10 %.0f%%, top 25 %.0f%%; effective number of inputs (sum|w|)^2 / sum w^2 = %.1f of 50" % (
        *(100 * a[:k].sum() / a.sum() for k in (5, 10, 25)), a.sum() ** 2 / (a ** 2).sum()))
    pr("sign of the weight = sign of the lens: %d of 50; inputs against the lens: %s" % (agree.sum(), ", ".join(
        "%s %+.3f" % (names[top[j]], wt[j]) for j in np.flatnonzero(~agree)) or "none"))
    pr("inputs repeat each other: mean |r| between them %.2f on the training rows, %.2f on Olmo's tasks; R^2 of an input from the other 49: median %.2f, "
       "from %.2f to %.2f" % (np.abs(Rc[off]).mean(), np.abs(rf[off]).mean(), np.median(r2), r2.min(), r2.max()))
    pr("dropping one input: correlation of L's scores of Olmo's tasks with the current ones - median %.4f, lowest %.4f (%s)" % (
        np.median(drop), drop.min(), names[top[int(np.argmin(drop))]]))
    pr("\n%3s  %-58s %7s %7s %6s %5s" % ("#", "input", "weight", "lens z", "R^2", "drop r"))
    for i, j in enumerate(o):
        pr("%3d  %-58s %+7.3f %+7.2f %6.2f %.4f" % (i + 1, names[top[j]][:58], wt[j], zX[top[j]], r2[j], drop[j]))
    res["weights"] = dict(names=[names[top[j]] for j in o], weight=[float(wt[j]) for j in o], lens=[float(zX[top[j]]) for j in o],
                          r2=[float(r2[j]) for j in o], drop_r=[float(drop[j]) for j in o])

    # principal components
    pca = PCA(50, random_state=0).fit(Xo); lam = pca.explained_variance_; Zo, Zf = pca.transform(Xo), pca.transform(F)
    b = X.lr(Zo, Yo).coef_[0]; bfree = LogisticRegression(C=1e4, class_weight="balanced", max_iter=20000).fit(Zo, Yo).coef_[0]
    part = b ** 2 * lam / (b ** 2 * lam).sum(); part_free = bfree ** 2 * lam / (bfree ** 2 * lam).sum()
    a_tr = P.auc_src(Zo.T, np.arange(len(Yo)), Yo, srow); a_ol = P.auc_src(Zf.T, lab, y[lab], src[lab])
    sf = Zf @ b; tail = np.array([np.var(Zf[lab][:, m:] @ b[m:]) / np.var(sf[lab]) for m in range(51)])
    pr("\n== principal components of the 50 inputs (training rows) ==")
    pr("variance: first %.0f%%, first 5 %.0f%%, first 10 %.0f%%, first 25 %.0f%%; effective number of components (sum l)^2 / sum l^2 = %.1f" % (
        *(100 * lam[:k].sum() / lam.sum() for k in (1, 5, 10, 25)), lam.sum() ** 2 / (lam ** 2).sum()))
    pr("share of L's variance on the training rows: first 5 %.1f%%, first 10 %.1f%%, first 25 %.1f%%; without the penalty %.1f%% / %.1f%% / %.1f%%" % (
        *(100 * part[:k].sum() for k in (5, 10, 25)), *(100 * part_free[:k].sum() for k in (5, 10, 25))))
    pr("share of L's variance on Olmo's tasks from components after m: %s" % ", ".join("m=%d %.1f%%" % (m, 100 * tail[m]) for m in MS))
    pr("\n%3s %7s %7s %8s %8s %7s %7s %9s" % ("pc", "var %", "w", "w free", "L var %", "AUC tr", "AUC ol", "Olmo var"))
    for j in range(50):
        pr("%3d %7.2f %+7.3f %+8.3f %8.2f %7.3f %7.3f %9.2f" % (j + 1, 100 * lam[j] / lam.sum(), b[j], bfree[j], 100 * part[j], a_tr[j], a_ol[j], Zf[lab][:, j].var()))
    res["components"] = dict(var=(lam / lam.sum()).tolist(), w=b.tolist(), w_free=bfree.tolist(), L_var=part.tolist(), L_var_free=part_free.tolist(),
                             auc_train=a_tr.tolist(), auc_olmo=a_ol.tolist(), olmo_var=Zf[lab].var(0).tolist(), tail=tail.tolist())

    # refitted on m components, and the final model
    r, _ = Q.fold(w, np.zeros(len(y), bool), np.arange(len(y)))
    pr("\n== L on the first m components (refitted) against L on the 50 inputs, Olmo's labelled tasks ==")
    pr("%4s %8s %8s %8s %9s %8s" % ("m", "L: r", "rank r", "final r", "rank r", "eff. w"))
    res["refit"] = {}
    for m in MS:
        la, fa = r["L alone: PCA %d" % m][lab], r["final + PCA %d" % m][lab]; l0, f0 = r["L alone: L 50 inputs"][lab], r["final + L 50 inputs"][lab]
        d = [float(np.corrcoef(la, l0)[0, 1]), float(spearmanr(la, l0)[0]), float(np.corrcoef(fa, f0)[0, 1]), float(spearmanr(fa, f0)[0]), df_eff(Zo[:, :m], Yo)]
        res["refit"][m] = d; pr("%4d %8.4f %8.4f %8.4f %9.4f %8.1f" % (m, *d))
    res["df"] = {"50 inputs": df_eff(Xo, Yo), "50 inputs, no penalty": 50.0, **{"top %d inputs" % k: df_eff(Xo[:, :k], Yo) for k in KS}}
    pr("effective number of weights: 50 inputs %.1f (of 50); top 10 / 25 / 40 inputs %.1f / %.1f / %.1f" % (
        res["df"]["50 inputs"], *(res["df"]["top %d inputs" % k] for k in KS)))

    # stability over bootstrap resamples of the tasks
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9); base = r["final without L"]
    B = Parallel(n_jobs=n_jobs)(delayed(boot_one)(w, 3300 + i, base) for i in range(n_boot))
    pr("\n== stability: %d bootstrap resamples of the tasks (lens, top 50, components, weights refitted) ==" % n_boot)
    pr("%-15s %10s %10s %12s %16s" % ("L", "agreement", "with now", "AUC L alone", "AUC final (in)"))
    res["stability"] = {}; iu = np.triu_indices(n_boot, 1)
    for k in B[0]:
        Sc = np.array([bb[k][0] for bb in B]); rk = np.argsort(np.argsort(Sc, 1), 1); agr = np.corrcoef(rk)[iu].mean()
        now = np.mean([spearmanr(s, r["L alone: L 50 inputs"][lab])[0] for s in Sc])
        al, af = np.array([bb[k][1] for bb in B]), np.array([bb[k][2] for bb in B])
        res["stability"][k] = [float(agr), float(now), float(al.mean()), float(al.std()), float(af.mean()), float(af.std())]
        pr("%-15s %10.3f %10.3f %6.3f +- %.3f %8.3f +- %.3f" % (k, agr, now, al.mean(), al.std(), af.mean(), af.std()))
    json.dump(res, open(os.path.join(out, "weights33.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 8)
