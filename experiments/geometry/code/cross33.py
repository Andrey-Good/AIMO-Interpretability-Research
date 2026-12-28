"""Exp 33 (Andrey 30.10): the other models' regression L of exp 32 for DeepSeek and Qwen as well as Olmo; fewer inputs; several
outputs instead of one number. For a target model t, L is built from the other three of Olmo / DeepSeek / Qwen / Skywork exactly
as for Olmo in exp 32: lens = Stouffer z of their source-controlled AUC at organizer .20 (the target's test tasks and their
copies hidden from every model), top k (one per group), pooled rows of the three, C = 0.1, balanced. The target's labels are not
used, unless the variant says so.
L variants:
  size     top k = 10 / 20 / 30 / 40 / 50 (= exp 32) / 100 by the lens; hard L1 on the top 50 with at most 10 / 20 / 30 / 40
           non-zero weights (largest C of a fixed path that stays within the number); principal components of the top 50 (fitted
           on the other models' rows) 5 / 10 / 20 / 30, then the same regression;
  chosen   'by other models': the size variant that ranks best when one other model is left out (L from the other two on half of
           the tasks, AUC on the left-out model's other half; all three models, both halves); 'by target': the size variant whose
           L ranks the target's training tasks best;
  target   'target in lens': the target's training labels join the lens (Stouffer z over four); 'target rows': its training rows
           join the regression (weight 1, as own32 POOL 1);
  outputs  several numbers instead of one: regressions on the other models' labels at .10 / .20 / .30 (same 50 inputs); on the
           text inputs (problem and answer) and on the rest; PLS with 2 / 3 components; one regression per other model (3).
           Alone they are combined by a logistic regression on the target's training tasks (C = 1, balanced).
Final models, retrained inside every fold on the target's training tasks:
  Olmo     exp 32: T + P + L + 1/2 coh + 1/2 far ('sum', each L variant in place of L) and a logistic regression on the parts
           (C = 1, balanced; several outputs enter as separate parts);
  Qwen     qwen_model.Model (LR C = 1 on memory path, moment, cluster count; normal scores) on org .20 / .30;
  DeepSeek main_model (8 offset boostings, depth 2, on R8 without operators + moment) on our soft labels / org .20 / org .30;
  with L:  'sum w' = z(logit p) + w z(L), w = 1/2 and 1 (nothing fitted); 'input' = L or its outputs as extra inputs.
           'z' = z(logit p) alone: in leave-one-out a fold that holds out a nonrobust task has a lower intercept, which a
           standardised score does not feel, so the sums are compared with 'z', the inputs with the raw model.
Checks: leave-one-block-out over the target's labelled tasks (org .20; DeepSeek / Qwen also org .30) and N_SPLIT random
2/3 -> 1/3 splits stratified on org .20 (own32.make_splits): AUC over same-source pairs, LL gain (leave-one-out calibration),
false alarms at 70% of the nonrobust caught; paired comparisons on the splits.
usage: cross33.py <out_dir> <olmo|deepseek|qwen> [n_split] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, re, time, warnings, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import own32 as O
import harness12 as H
import main_model as MM
import qwen_model as QM
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression

warnings.filterwarnings("ignore")
MODELS = ("olmo", "deepseek", "qwen", "skywork")
ORG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "01-multi-model-20261028", "org-style")
QTAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "qwen-model", "qwen_predictions.csv")
OUT32 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "32-olmo-holdout")
KS = (10, 20, 30, 40, 50, 100)
L1_NZ = (10, 20, 30, 40)
L1_PATH = np.logspace(-3, 0.5, 15)
PCS = (5, 10, 20, 30)
SIZE = ["k=%d" % k for k in KS] + ["L1 %d" % n for n in L1_NZ] + ["PCA %d" % m for m in PCS]
SINGLE = SIZE + ["chosen: other models", "chosen: target", "target in lens", "target rows"]
INPUT = ("k=50", "chosen: other models", "chosen: target", "target in lens", "target rows")
MULTI = ("thr .10/.20/.30", "text + rest", "PLS 2", "PLS 3", "per model")
TEXT = re.compile(r"prompt|^(U: )?T: ")
VERS = {"olmo": (), "qwen": ("0.20", "0.30"), "deepseek": ("ours", "0.20", "0.30")}


def world(target):
    c = O.setup(OUT32); ids = c["ids"]
    W = {"olmo": (c["Mo"], c["have"])}; W.update({m: c["oth"][m][:2] for m in P.OTHERS})
    Y = {}
    for m in MODELS:
        org = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(ORG, "org-%s.csv" % m), encoding="utf-8"))}
        Y[m] = {t: np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[org[i]["org_hard_" + t]] for i in ids]) for t in ("0.10", "0.20", "0.30")}
    assert (Y["olmo"]["0.20"] == c["y"]).all() and all((Y[m]["0.20"] == c["oth"][m][2]).all() for m in P.OTHERS)
    w = dict(c=c, W=W, Y=Y, text=np.array([bool(TEXT.search(n)) for n in c["names"]]), target=target)
    yt = {k: v.copy() for k, v in Y[target].items()}
    if target == "deepseek":
        B = H.base(); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B); j = np.array([B["ids"].index(t) for t in ids])
        w["X8"] = np.c_[np.column_stack([R["R8_noop_off%d" % s] for s in range(MM.OFFSETS)]), B["moment"]][j]
        w["ours"] = (B["soft"][j], B["W"][j])
    if target == "qwen":
        q = {r["task_id"]: r for r in csv.DictReader(open(QTAB, encoding="utf-8"))}
        w["X3"] = np.array([[float(q[t][k]) if t in q and q[t][k] not in ("", "nan") else np.nan for k in QM.INPUTS] for t in ids])
        for k in yt:                                          # tasks without the Qwen model's inputs are not Qwen test tasks
            yt[k][[t not in q for t in ids]] = -1
    w["yt"] = yt; w["lab"] = np.flatnonzero(yt["0.20"] >= 0)
    w["loo"] = np.flatnonzero((yt["0.20"] >= 0) | ((yt["0.30"] >= 0) if target != "olmo" else False))
    return w


def zs(w, m, T, y):
    M, have = w["W"][m]
    return np.where(have, L.z_auc(M, T, y[T], w["c"]["src"][T]), np.nan)


def stouffer(zl):
    ok = [np.isfinite(z) for z in zl]; n = sum(o.astype(int) for o in ok)
    return np.where(n > 0, sum(np.where(o, z, 0) for z, o in zip(zl, ok)) / np.sqrt(np.maximum(n, 1)), 0.0), n


class Const:
    """what a regression gives when its rows hold one class only (a fold can hide every nonrobust task of a model)"""
    coef_ = np.zeros((1, 0))

    def decision_function(self, X):
        return np.zeros(len(X))


def lr(X, y, C=0.1, it=300, sw=None):
    if np.unique(y).size < 2:
        return Const()
    return LogisticRegression(C=C, class_weight="balanced", max_iter=it).fit(X, y, sample_weight=sw)


def stack(rows, top):
    return np.vstack([M[top].T[T] for M, T, y in rows]), np.concatenate([y for M, T, y in rows])


def size_variants(Mf, order, rows):
    """rows [(M, T, y)] of the training models, Mf: features x tasks of the model to score -> {variant: scores of all tasks}"""
    out = {}
    for k in KS:
        X, Y = stack(rows, order[:k]); out["k=%d" % k] = lr(X, Y).decision_function(Mf[order[:k]].T)
    top = order[:50]; X, Y = stack(rows, top); F = Mf[top].T
    l1 = lambda C: LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced", intercept_scaling=10, max_iter=2000,
                                      random_state=0).fit(X, Y)
    path = [(int((m.coef_[0] != 0).sum()), m) for m in map(l1, L1_PATH)] if np.unique(Y).size > 1 else [(0, Const())]
    for nz in L1_NZ:
        ok = [p for p in path if p[0] <= nz]; nnz, m = max(ok, key=lambda p: p[0]) if ok else min(path, key=lambda p: p[0])
        out["L1 %d" % nz] = m.decision_function(F)
    for k in PCS:
        pca = PCA(k, random_state=0).fit(X); out["PCA %d" % k] = lr(pca.transform(X), Y).decision_function(pca.transform(F))
    return out


def auc1(s, idx, y, src):
    return float(P.auc_src(s[None], idx, y, src[idx])[0])


def lomo(w, oth, hid, seed):
    """the size variant chosen by the other models: one left out, L from the other two on half of the tasks, AUC on the
    left-out model's other half (all three, both halves)"""
    c = w["c"]; src = c["src"]; rng = np.random.default_rng(seed); blocks = np.unique(c["dup"][~hid])
    A = np.isin(c["dup"], rng.permutation(blocks)[:len(blocks) // 2]) & ~hid; B = ~A & ~hid; acc = {v: [] for v in SIZE}
    for h in oth:
        tm = [m for m in oth if m != h]; yh = w["Y"][h]["0.20"]
        for tr, te in ((A, B), (B, A)):
            T = {m: np.flatnonzero((w["Y"][m]["0.20"] >= 0) & tr) for m in tm}
            zX, n = stouffer([zs(w, m, T[m], w["Y"][m]["0.20"]) for m in tm])
            order = P.top_list(np.abs(zX), w["W"][h][1] & (n >= 2), c["cgrp"], max(KS))
            sc = size_variants(w["W"][h][0], order, [(w["W"][m][0], T[m], w["Y"][m]["0.20"][T[m]]) for m in tm])
            Te = np.flatnonzero((yh >= 0) & te)
            if (yh[Te] == 1).any() and (yh[Te] == 0).any():   # a half without nonrobust tasks of h says nothing
                for v in SIZE:
                    acc[v].append(auc1(sc[v], Te, yh[Te], src))
    mean = {v: float(np.mean(a)) if a else np.nan for v, a in acc.items()}
    return (max(SIZE, key=lambda v: mean[v]) if acc[SIZE[0]] else "k=50"), mean


def outputs(w, oth, hid, Mt, top, rows):
    """several numbers instead of one -> {name: (tasks, k)}"""
    F = Mt[top].T; X, Y = stack(rows, top); out = {}
    th = []
    for t in ("0.10", "0.20", "0.30"):
        rt = [(w["W"][m][0], T, w["Y"][m][t][T]) for m in oth for T in [np.flatnonzero((w["Y"][m][t] >= 0) & ~hid)]]
        Xt, Yt = stack(rt, top); th.append(lr(Xt, Yt).decision_function(F))
    out["thr .10/.20/.30"] = np.c_[tuple(th)]
    tx = np.array([w["text"][f] for f in top]); parts = []
    for sel in (tx, ~tx):
        parts.append(lr(X[:, sel], Y).decision_function(F[:, sel]) if sel.sum() else np.zeros(len(F)))
    out["text + rest"] = np.c_[tuple(parts)]
    for k in (2, 3):
        out["PLS %d" % k] = PLSRegression(k, scale=False).fit(X, Y.astype(float)).transform(F) if np.unique(Y).size > 1 else np.zeros((len(F), k))
    out["per model"] = np.c_[tuple(lr(M[top].T[T], y).decision_function(F) for M, T, y in rows)]
    return out


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def zstd(A):
    A = np.atleast_2d(A.T).T; return (A - A.mean(0)) / (A.std(0) + 1e-9)


def fold(w, hid, test, seed):
    """hid: tasks hidden from every model (test tasks + copies) -> {score: values on the test tasks}, chosen variants"""
    t = w["target"]; c = w["c"]; src, cg = c["src"], c["cgrp"]; oth = [m for m in MODELS if m != t]
    Mt, ht = w["W"][t]; y20 = w["yt"]["0.20"]; lab = w["lab"]; D = np.flatnonzero((y20 >= 0) & ~hid)
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    T = {m: np.flatnonzero((w["Y"][m]["0.20"] >= 0) & ~hid) for m in oth}; z = {m: zs(w, m, T[m], w["Y"][m]["0.20"]) for m in oth}
    zX, n = stouffer([z[m] for m in oth]); order = P.top_list(np.abs(zX), ht & (n >= 2), cg, max(KS))
    rows = [(w["W"][m][0], T[m], w["Y"][m]["0.20"][T[m]]) for m in oth]
    Ls = size_variants(Mt, order, rows)
    cho, _ = lomo(w, oth, hid, seed); aD = {v: auc1(Ls[v], D, y20[D], src) for v in SIZE}; cht = max(SIZE, key=lambda v: aD[v])
    Ls["chosen: other models"], Ls["chosen: target"] = Ls[cho], Ls[cht]
    z4, n4 = stouffer([z[m] for m in oth] + [zs(w, t, D, y20)]); top4 = P.top_list(np.abs(z4), ht & (n4 >= 2), cg, 50)
    X4, Y4 = stack(rows, top4); Ls["target in lens"] = lr(X4, Y4).decision_function(Mt[top4].T)
    top = order[:50]; X, Y = stack(rows, top)
    Ls["target rows"] = lr(np.vstack([X, Mt[top].T[D]]), np.r_[Y, y20[D]], it=500).decision_function(Mt[top].T)
    MU = outputs(w, oth, hid, Mt, top, rows)
    out = {"L " + v: s for v, s in Ls.items()}
    for v, A in MU.items():
        Z = zstd(A); out["L " + v] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(Z[D], y20[D]).decision_function(Z)
    if t == "olmo":
        Mo = Mt; zO = L.z_auc(Mo, D, y20[D], src[D]); sO = np.sign(zO); sO[sO == 0] = 1; tri = P.top_list(np.abs(zO), ht, cg, 3)
        fx = {k: zl(Mo[f] * (1.0 if zX[f] >= 0 else -1.0)) for k, f in c["fix"].items()}
        Tz = zl((Mo[tri] * sO[tri][:, None]).sum(0) / np.sqrt(3)); base = Tz + fx["P"] + 0.5 * fx["coh"] + 0.5 * fx["far"]
        out["final"] = base
        for v in SINGLE:
            out["final + L %s" % v] = base + zl(Ls[v])
        parts = [Tz, fx["P"], fx["coh"], fx["far"]]
        flr = lambda ps: LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(np.c_[tuple(ps)][D], y20[D]).decision_function(np.c_[tuple(ps)])
        out["final lr"] = flr(parts); out["final lr + L k=50"] = flr(parts + [zl(Ls["k=50"])])
        for v, A in MU.items():
            out["final lr + L " + v] = flr(parts + list(zstd(A).T))
    else:
        for ver in VERS[t]:
            if t == "qwen":
                yv = w["yt"][ver]; Dv = np.flatnonzero((yv >= 0) & ~hid); X3 = w["X3"]
                fit = lambda extra=None: logit(QM.Model().fit((X3 if extra is None else np.c_[X3, extra])[Dv], yv[Dv].astype(float))
                                               .predict(X3 if extra is None else np.c_[X3, extra]))
            else:
                if ver == "ours":
                    sv, wv = w["ours"]
                else:
                    yv = w["yt"][ver]; sv, wv = (yv == 1).astype(float), (yv >= 0).astype(float)
                Dv = np.flatnonzero((wv > 0) & ~hid); X8 = w["X8"]

                def fit(extra=None):
                    cols = lambda s: np.c_[X8[:, s], X8[:, MM.OFFSETS]] if extra is None else np.c_[X8[:, s], X8[:, MM.OFFSETS], extra]
                    ms = [MM.fit_main(cols(s)[Dv], sv[Dv], wv[Dv]) for s in range(MM.OFFSETS)]
                    return logit(np.mean([m.predict_proba(cols(s))[:, 1] for s, m in enumerate(ms)], 0))
            nm = "%s %s" % ({"qwen": "Qwen", "deepseek": "DeepSeek"}[t], ver); s0 = fit(); out[nm] = s0
            out[nm + " z"] = zl(s0)       # the same model standardised in its fold, the fair reference for the sums in leave-one-out
            for v in SINGLE:
                for wt in (0.5, 1.0):
                    out["%s + L %s sum %g" % (nm, v, wt)] = zl(s0) + wt * zl(Ls[v])
            for v in INPUT:
                out["%s + L %s input" % (nm, v)] = fit(Ls[v][:, None])
            for v, A in MU.items():
                out["%s + L %s input" % (nm, v)] = fit(A)
    return {k: v[test] for k, v in out.items()}, (cho, cht)


def describe(w, pr):
    """the top 50 of the lens on all tasks for every target, overlaps, and the target's strongest inputs"""
    c = w["c"]; tops = {}; none = np.zeros(len(c["ids"]), bool)
    for t in ("olmo", "deepseek", "qwen"):
        oth = [m for m in MODELS if m != t]; z = [zs(w, m, np.flatnonzero(w["Y"][m]["0.20"] >= 0), w["Y"][m]["0.20"]) for m in oth]
        zX, n = stouffer(z); tops[t] = (P.top_list(np.abs(zX), w["W"][t][1] & (n >= 2), c["cgrp"], 50), zX)
    pr("top 50 of the lens: shared features " + ", ".join("%s & %s %d" % (a, b, len(set(tops[a][0]) & set(tops[b][0])))
                                                          for a, b in (("olmo", "deepseek"), ("olmo", "qwen"), ("deepseek", "qwen"))))
    t = w["target"]; top, zX = tops[t]; oth = [m for m in MODELS if m != t]
    rows = [(w["W"][m][0], np.flatnonzero(w["Y"][m]["0.20"] >= 0), w["Y"][m]["0.20"][w["Y"][m]["0.20"] >= 0]) for m in oth]
    X, Y = stack(rows, top); cf = lr(X, Y).coef_[0]; o = np.argsort(-np.abs(cf))[:12]
    pr("L of %s on all tasks, largest weights: %s" % (t, "; ".join("%s %+.2f" % (c["names"][top[i]], cf[i]) for i in o)))
    pr("text inputs among its 50: %d" % w["text"][top].sum())
    return {k: [c["names"][i] for i in v[0]] for k, v in tops.items()}


def fa70(s, y):
    pos = np.sort(s[y == 1])[::-1]; k = int(np.ceil(0.7 * len(pos)))
    return int((s[y == 0] >= pos[k - 1]).sum()) if len(pos) else -1


def run(out, target, n_split=200, n_jobs=8):
    t0 = time.time(); w = world(target); c = w["c"]; y20 = w["yt"]["0.20"]
    log = open(os.path.join(out, "cross33_%s.log" % target), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    pr("target %s: org .20 %d nonrobust / %d robust; org .30 %d / %d; leave-one-out tasks %d" % (
        target, (y20 == 1).sum(), (y20 == 0).sum(), (w["yt"]["0.30"] == 1).sum(), (w["yt"]["0.30"] == 0).sum(), len(w["loo"])))
    tops = describe(w, pr)
    cs = dict(c); cs["y"] = y20; cs["lab"] = w["lab"]; splits = O.make_splits(cs, n_split)
    SP = Parallel(n_jobs=n_jobs)(delayed(fold)(w, s[1], s[0], 1000 + i) for i, s in enumerate(splits))
    LO = Parallel(n_jobs=n_jobs)(delayed(fold)(w, c["dup"] == c["dup"][i], np.array([i]), 5000 + i) for i in w["loo"])
    names = list(SP[0][0]); pr("done %.0fs: %d splits, %d leave-one-out folds" % (time.time() - t0, n_split, len(w["loo"])))
    sa = {k: np.array([O.third_metrics(r[0][k], y20, c["src"], s[0])[0] for r, s in zip(SP, splits)]) for k in names}
    sf = {k: np.array([O.third_metrics(r[0][k], y20, c["src"], s[0])[1] for r, s in zip(SP, splits)]) for k in names}
    full = np.full((len(names), len(y20)), np.nan); full[:, w["loo"]] = np.array([[r[0][k][0] for r in LO] for k in names])
    yards = ("0.20",) if target == "olmo" else ("0.20", "0.30"); lm = {}
    for yd in yards:
        yv = w["yt"][yd]; A, LLg = L.metrics(full, yv, c["src"]); lm[yd] = (A, LLg, [fa70(full[i][yv >= 0], yv[yv >= 0]) for i in range(len(names))])
    res = {"tops": tops, "models": {}, "paired": {}, "chosen": {}}
    pr("\n%-46s | third: AUC  sd   FA70 | %s" % ("score", " | ".join("leave-one-out %s: AUC  LL   FA70" % yd for yd in yards)))
    for i, k in enumerate(names):
        r = dict(third=[float(sa[k].mean()), float(sa[k].std()), float(np.nanmean(sf[k]))], loo={yd: [float(lm[yd][0][i]), float(lm[yd][1][i]), lm[yd][2][i]] for yd in yards})
        res["models"][k] = r
        pr("%-46s | %.3f %.3f %5.1f | %s" % (k, *r["third"], " | ".join("%.3f %+6.1f%% %4d" % tuple(r["loo"][yd]) for yd in yards)))
    if target == "olmo":
        pairs = [(k, "L k=50") for k in names if k.startswith("L ") and k != "L k=50"]
        pairs += [(k, "final + L k=50") for k in names if k.startswith("final + L") and k != "final + L k=50"] + [("final + L k=50", "final")]
        pairs += [(k, "final lr + L k=50") for k in names if k.startswith("final lr") and k != "final lr + L k=50"]
    else:
        pairs = [(k, "L k=50") for k in names if k.startswith("L ") and k != "L k=50"]
        for ver in VERS[target]:
            nm = "%s %s" % ({"qwen": "Qwen", "deepseek": "DeepSeek"}[target], ver)
            pairs += [(k, nm + " z" if " sum " in k else nm) for k in names if k.startswith(nm + " + ")] + [(nm + " z", nm)]
    pr("\npaired on the splits: mean dAUC on the third, share of splits A better / worse")
    for a, b in pairs:
        dd = sa[a] - sa[b]; res["paired"]["%s vs %s" % (a, b)] = [float(dd.mean()), float((dd > 0).mean()), float((dd < 0).mean())]
        pr("   %-46s vs %-22s %+.3f  better %.2f, worse %.2f" % (a, b, dd.mean(), (dd > 0).mean(), (dd < 0).mean()))
    for i, how in enumerate(("other models", "target")):
        a, b = Counter(r[1][i] for r in SP), Counter(r[1][i] for r in LO); res["chosen"][how] = {"splits": dict(a), "loo": dict(b)}
        pr("chosen by %s: splits %s; leave-one-out %s" % (how, a.most_common(), b.most_common()))
    np.savez_compressed(os.path.join(out, "cross33_%s.npz" % target), names=np.array(names), third_auc=np.array([sa[k] for k in names]),
                        third_fa=np.array([sf[k] for k in names]), loo=full, y20=y20, y30=w["yt"]["0.30"])
    json.dump(res, open(os.path.join(out, "cross33_%s.json" % target), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], a[2], int(a[3]) if len(a) > 3 else 200, int(a[4]) if len(a) > 4 else 8)
