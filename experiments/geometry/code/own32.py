"""Exp 32, part 'own' (Andrey 30.10): can a logistic regression be learned on Olmo alone; does fine-tuning the other models'
regression (L) on Olmo help; do trees / boosting beat the plain sum on the inputs of the final model.
Two checks; everything that looks at Olmo labels is redone on the training part only:
  splits - N_SPLIT random 2/3 : 1/3 splits of the 132 labelled tasks (stratified label x source, as olmo32); the test third and
           the copies of its tasks are hidden from every model; on the third: AUC over same-source pairs and false alarms among
           its 40 robust at 3 of its 4 nonrobust caught;
  loo    - leave-one-block-out, as loo32 / sets32: AUC, LL (LOO 1-D calibration), false alarms at 9 / 10 of 12.
Regressions (inputs: normal scores):
  X50     - L: lens X top 50 (other models' labels, test hidden), pooled rows of DeepSeek / Qwen / Skywork, C = 0.1, balanced;
  O-X50 C - the same 50 features, weights from Olmo's training tasks only;
  O-k C   - Olmo only: lens O top k of the training tasks (k in K_OWN), weights from Olmo;
  FT lam  - fine-tuning: start at X50's weights and refit on Olmo's training tasks with the penalty lam/2 |w - w_X50|^2
            (balanced weights; lam -> inf keeps X50, lam -> 0 is Olmo only);
  POOL w  - X50's pooled regression with Olmo's training rows added at weight w.
Final-model inputs: the trio (lens O top 3 of the training tasks, signed), coherence_ex, sent_rqa5_far_share_dsur (signs from
the other models); + places p32_sp1_n_places_dsur, + L. Learners: sum (the sets32 formula z(T) + z(L) + 1/2 z(coh) + 1/2 z(far)
+ z(P)), lr (Olmo-fitted, C = 1), hgb (the DeepSeek main-model boosting: depth 2, 80 steps, rate 0.05, leaf 20, l2 1), hgb10
(leaf 10), rf (300 trees, leaf 3), et (extra trees, 300, leaf 3); trees with balanced weights.
Null: Olmo labels permuted inside source on the same splits / folds; every Olmo-label step redone (trees left out: their
comparison with the sum is paired on the real labels).
usage: own32.py <out_dir> [n_split] [n_null] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, warnings, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier

warnings.filterwarnings("ignore")
C_GRID = (0.01, 0.1, 1.0)
K_OWN = (3, 10, 20, 50)
FT_LAM = (0.3, 1.0, 3.0, 10.0, 30.0)
W_POOL = (1.0, 3.0, 10.0)
FIXED = {"coh": "coherence_ex", "far": "sent_rqa5_far_share_dsur", "P": "p32_sp1_n_places_dsur"}
INSETS = {"F5": ("trio", "coh", "far"), "F5P": ("trio", "coh", "far", "P"), "F5L": ("trio", "coh", "far", "L"),
          "F5PL": ("trio", "coh", "far", "P", "L")}
TREES = ("hgb", "hgb10", "rf", "et")
HGB = dict(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def setup(out):
    d, Mo, have, oth, names, cgrp = L.setup(out); y = d["y"]
    return dict(Mo=Mo, have=have, oth=oth, names=names, cgrp=cgrp, y=y, src=d["src"], dup=d["dup"], lab=np.flatnonzero(y >= 0),
                ids=d["ids"], fix={k: names.index(v) for k, v in FIXED.items()})


def x_part(c, hidden):
    """the other models with the tasks in 'hidden' (test + copies) removed: lens X top 50, the pooled regression (as loo32
    'X lr k=50'), its scores for every task and the X signs of the fixed inputs"""
    zs, n = 0.0, 0
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~hidden)
        z = np.where(hm, L.z_auc(Mm, T, yo[T], c["src"][T]), np.nan); ok = np.isfinite(z); zs = zs + np.where(ok, z, 0); n = n + ok
    zX = np.where(n > 0, zs / np.sqrt(np.maximum(n, 1)), 0.0)
    top = P.top_list(np.abs(zX), c["have"] & (n >= 2), c["cgrp"], 50); rows, ys = [], []
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~hidden); rows.append(Mm[top].T[T]); ys.append(yo[T])
    Xo, Yo = np.vstack(rows), np.concatenate(ys)
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(Xo, Yo)
    return dict(top=top, w0=lr.coef_[0].copy(), b0=float(lr.intercept_[0]), Xo=Xo.astype(np.float32), Yo=Yo,
                Lsc=lr.decision_function(c["Mo"][top].T), sgn={k: (1.0 if zX[f] >= 0 else -1.0) for k, f in c["fix"].items()})


def bal(yv):
    return np.where(yv == 1, 0.5 / max((yv == 1).mean(), 1e-9), 0.5 / max((yv == 0).mean(), 1e-9))


def lr_prior(X, yv, w0, b0, lam, iters=60):
    """balanced logistic regression with the penalty lam/2 |w - w0|^2 (intercept free), Newton steps from (w0, b0)"""
    sw = bal(yv); w, b = w0.copy(), b0; k = len(w0)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30))); r = sw * (p - yv); h = sw * p * (1 - p)
        g = np.r_[X.T @ r + lam * (w - w0), r.sum()]
        H = np.empty((k + 1, k + 1)); H[:k, :k] = X.T @ (X * h[:, None]) + lam * np.eye(k); H[:k, k] = H[k, :k] = X.T @ h
        H[k, k] = h.sum() + 1e-9
        st = np.linalg.solve(H, g); w -= st[:k]; b -= st[k]
        if np.abs(st).max() < 1e-7:
            break
    return w, b


def make_tree(tn):
    if tn == "hgb":
        return HistGradientBoostingClassifier(**HGB)
    if tn == "hgb10":
        return HistGradientBoostingClassifier(**{**HGB, "min_samples_leaf": 10})
    if tn == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", random_state=0, n_jobs=1)
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", random_state=0, n_jobs=1)


def learn(c, yv, D, test, xp, trees=True):
    """D: Olmo training tasks, test: test tasks -> {model: scores of the test tasks}, the trio"""
    Mo, src, lab = c["Mo"], c["src"], c["lab"]; out = {"X50": xp["Lsc"][test]}; X50 = Mo[xp["top"]].T
    for C in C_GRID:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(X50[D], yv[D]); out["O-X50 C=%g" % C] = m.decision_function(X50[test])
    zO = L.z_auc(Mo, D, yv[D], src[D]); sO = np.sign(zO); sO[sO == 0] = 1
    topO = P.top_list(np.abs(zO), c["have"], c["cgrp"], max(K_OWN))
    for k in K_OWN:
        F = Mo[topO[:k]].T
        for C in C_GRID:
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(F[D], yv[D]); out["O-%d C=%g" % (k, C)] = m.decision_function(F[test])
    for lam in FT_LAM:
        w, b = lr_prior(X50[D], yv[D].astype(float), xp["w0"], xp["b0"], lam); out["FT %g" % lam] = X50[test] @ w + b
    for wt in W_POOL:
        sw = np.r_[np.ones(len(xp["Yo"])), np.full(len(D), wt)]
        m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(np.vstack([xp["Xo"], X50[D]]), np.r_[xp["Yo"], yv[D]], sample_weight=sw)
        out["POOL %g" % wt] = m.decision_function(X50[test])
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    tri = topO[:3]; xin = {"trio": Mo[tri] * sO[tri][:, None], "L": zl(xp["Lsc"])[None]}
    for k, f in c["fix"].items():
        xin[k] = (Mo[f] * xp["sgn"][k])[None]
    T = zl(xin["trio"].sum(0) / np.sqrt(3))
    for nm, parts in INSETS.items():
        s = T + sum((0.5 if p_ in ("coh", "far") else 1.0) * zl(xin[p_][0]) for p_ in parts[1:])
        out[nm + " sum"] = s[test]
        Xf = np.vstack([xin[p_] for p_ in parts]).T
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(Xf[D], yv[D]); out[nm + " lr"] = m.decision_function(Xf[test])
        if trees:
            for tn in TREES:
                mdl = make_tree(tn).fit(Xf[D], yv[D], sample_weight=bal(yv[D]))
                out[nm + " " + tn] = mdl.predict_proba(Xf[test])[:, 1]
    return out, tri


def make_splits(c, n_split, seed=3201):
    rng = np.random.default_rng(seed); y, src, lab = c["y"], c["src"], c["lab"]; out = []
    for _ in range(n_split):
        h = P.split_frac(rng, y[lab], src[lab], P.H_FRAC); H = np.zeros(len(y), bool); H[lab[h]] = True; Hb = P.block(H, c["dup"])
        out.append((np.flatnonzero(H), Hb, np.flatnonzero((y >= 0) & ~Hb)))
    return out


def third_metrics(sc, yv, src, H):
    """AUC (same-source pairs) and false alarms among the third's robust at ceil(70%) of its nonrobust caught"""
    a = float(P.auc_src(sc[None], np.arange(len(H)), yv[H], src[H])[0]); pos = sc[yv[H] == 1]
    if len(pos) == 0:
        return a, np.nan
    k = int(np.ceil(0.7 * len(pos))); thr = np.sort(pos)[::-1][k - 1]
    return a, float((sc[yv[H] == 0] >= thr).sum())


def split_job(c, yv, sp, xp, trees):
    H, Hb, D = sp; out, tri = learn(c, yv, D, H, xp, trees)
    return {k: third_metrics(v, yv, c["src"], H) for k, v in out.items()}, tri


def loo_job(c, yv, t, xp, trees):
    D = np.flatnonzero((yv >= 0) & (c["dup"] != c["dup"][t])); out, tri = learn(c, yv, D, np.array([t]), xp, trees)
    return {k: float(v[0]) for k, v in out.items()}, tri


def loo_metrics(c, S, yv):
    """S: {model: (132,) LOO scores} -> AUC, LL gain %, false alarms at 9 and 10 of 12"""
    names = list(S); lab = c["lab"]; R = np.array([S[k] for k in names]); full = np.full((len(R), len(yv)), np.nan); full[:, lab] = R
    A, LLg = L.metrics(full, yv, c["src"]); yl = yv[lab]; pos = np.sort(R[:, yl == 1], 1)[:, ::-1]
    FA = [(R[:, yl == 0] >= pos[:, k - 1][:, None]).sum(1) for k in (9, 10)]
    return {k: (float(A[i]), float(LLg[i]), int(FA[0][i]), int(FA[1][i])) for i, k in enumerate(names)}


def null_batch(c, splits, xps_s, xps_l, ks):
    res = []
    for k in ks:
        yp = P.permute_src(np.random.default_rng(32000 + k), c["y"], c["src"])
        sp = [split_job(c, yp, s, x, False)[0] for s, x in zip(splits, xps_s)]
        lo = [loo_job(c, yp, t, x, False)[0] for t, x in zip(c["lab"], xps_l)]
        S = {m: np.array([r[m] for r in lo]) for m in lo[0]}
        res.append(({m: float(np.mean([r[m][0] for r in sp])) for m in sp[0]}, loo_metrics(c, S, yp)))
    return res


def run(out, n_split=200, n_null=100, n_jobs=8):
    t0 = time.time(); c = setup(out); y, lab = c["y"], c["lab"]
    log = open(os.path.join(out, "own32.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    splits = make_splits(c, n_split)
    xps_s = Parallel(n_jobs=n_jobs)(delayed(x_part)(c, s[1]) for s in splits)
    xps_l = Parallel(n_jobs=n_jobs)(delayed(x_part)(c, c["dup"] == c["dup"][t]) for t in lab)
    pr("setup %.0fs: %d splits (test third %d nonrobust + %d robust), %d LOO folds" % (
        time.time() - t0, n_split, (y[splits[0][0]] == 1).sum(), (y[splits[0][0]] == 0).sum(), len(lab)))
    SP = Parallel(n_jobs=n_jobs)(delayed(split_job)(c, y, s, x, True) for s, x in zip(splits, xps_s))
    LO = Parallel(n_jobs=n_jobs)(delayed(loo_job)(c, y, t, x, True) for t, x in zip(lab, xps_l))
    models = list(SP[0][0])
    sa = {m: np.array([r[0][m][0] for r in SP]) for m in models}; sf = {m: np.array([r[0][m][1] for r in SP]) for m in models}
    S = {m: np.array([r[0][m] for r in LO]) for m in models}; lm = loo_metrics(c, S, y)
    tri_s = Counter(tuple(sorted(c["names"][i] for i in r[1])) for r in SP).most_common(3)
    pr("real %.0fs; trio on the splits' 2/3: %s" % (time.time() - t0, tri_s))
    pr("check: X50 LOO AUC %.3f (loo32 'X lr k=50' 0.814)" % lm["X50"][0])
    batches = [list(range(i, n_null, n_jobs)) for i in range(min(n_jobs, n_null))]
    NB = Parallel(n_jobs=n_jobs)(delayed(null_batch)(c, splits, xps_s, xps_l, b) for b in batches)
    NL = [r for b in NB for r in b]
    pr("null %.0fs (%d copies)" % (time.time() - t0, len(NL)))
    res = {"models": {}, "paired": {}}
    pr("\n%-16s | third (%d splits): AUC mean sd, share > 0.5, FA(3 of 4)/40 | null mean AUC 95%%, p | LOO: AUC LL FA9 FA10 | LOO null 95%% AUC / LL, p" % ("model", n_split))
    for m in models:
        r = dict(third_auc=[float(sa[m].mean()), float(sa[m].std())], third_win=float((sa[m] > 0.5).mean()),
                 third_fa=float(np.nanmean(sf[m])), loo=list(lm[m]))
        if m in NL[0][0]:
            na = np.array([n[0][m] for n in NL]); la = np.array([n[1][m][0] for n in NL]); ll = np.array([n[1][m][1] for n in NL])
            r.update(null_third=[float(np.median(na)), float(np.percentile(na, 95))], p_third=float((1 + (na >= sa[m].mean()).sum()) / (1 + len(na))),
                     null_loo=[float(np.percentile(la, 95)), float(np.percentile(ll, 95))],
                     p_loo=[float((1 + (la >= lm[m][0]).sum()) / (1 + len(la))), float((1 + (ll >= lm[m][1]).sum()) / (1 + len(ll)))])
        res["models"][m] = r
        nul = (" | %.3f %.3f | %.3f / %+5.1f%%, p %.3f / %.3f" % (r["null_third"][1], r["p_third"], *r["null_loo"], *r["p_loo"])) if "p_third" in r else ""
        pr("%-16s | %.3f %.3f %.2f %4.1f%s | LOO %.3f %+6.1f%% %3d %3d" % (m, *r["third_auc"], r["third_win"], r["third_fa"], nul, *r["loo"]))
    pairs = [("O-X50 C=0.1", "X50"), ("O-3 C=1", "X50"), ("O-10 C=0.1", "X50"), ("FT 3", "X50"), ("FT 10", "X50"), ("POOL 3", "X50")]
    for nm in INSETS:
        pairs += [(nm + " " + l2, nm + " sum") for l2 in ("lr",) + TREES]
    pairs += [("F5PL sum", "F5L sum"), ("F5L sum", "F5 sum"), ("F5P sum", "F5 sum")]
    pr("\npaired on the splits: mean dAUC on the third, share of splits A > B")
    for a, b in pairs:
        dd = sa[a] - sa[b]; res["paired"]["%s vs %s" % (a, b)] = [float(dd.mean()), float((dd > 0).mean()), float((dd < 0).mean())]
        pr("   %-14s vs %-12s  %+.3f  A better in %.2f, worse in %.2f" % (a, b, dd.mean(), (dd > 0).mean(), (dd < 0).mean()))
    np.savez_compressed(os.path.join(out, "own32.npz"), models=np.array(models), third_auc=np.array([sa[m] for m in models]),
                        third_fa=np.array([sf[m] for m in models]), loo=np.array([S[m] for m in models]), lab=lab, y=y)
    json.dump(res, open(os.path.join(out, "own32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 100, int(a[4]) if len(a) > 4 else 8)
