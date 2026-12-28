"""Evaluate path-geometry feature families against the length baseline (labels_final.json, 209 tasks).

usage: eval_geom.py <feats_real.csv> [<feats_shuf.csv>] [--reps N] [--perm N] [--out dir]
Targets: soft cond = 1 - robust_score, weight 1 - p_band (as in logits/04). Positive class = nonrobust.
All selection (C, depth, iterations, single best feature) happens inside the outer training folds."""
import argparse, csv, json, os, re, sys, time
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

LAB = os.environ.get("LABELS", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels_final.json"))


def load(path, labels):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    rows = [r for r in rows if r["task_id"] in labels]
    names = [k for k in rows[0] if k not in ("i", "task_id")]
    X = np.array([[float(r[k]) if r[k] not in ("", "nan") else np.nan for k in names] for r in rows])
    return [r["task_id"] for r in rows], names, X


def targets(ids, labels):
    lab = [labels[t] for t in ids]
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[x["hard_label"]] for x in lab])
    soft = np.array([1 - x["robust_score"] for x in lab]); W = np.array([1 - x["p_band"] for x in lab])
    drop = np.array([x["max_drop"] for x in lab])
    return hard, soft, W, drop


class Prep:
    def __init__(self, Xtr):
        self.imp = SimpleImputer(strategy="median").fit(Xtr)
        self.qt = QuantileTransformer(n_quantiles=min(100, len(Xtr)), output_distribution="normal").fit(self.imp.transform(Xtr))

    def __call__(self, X):
        return np.clip(self.qt.transform(self.imp.transform(X)), -4, 4)


def dup(Z, y, w):
    return np.vstack([Z, Z]), np.r_[np.ones(len(Z)), np.zeros(len(Z))], np.r_[y * w, (1 - y) * w]


def fit_lr(Xtr, ytr, wtr, C):
    p = Prep(Xtr); Zd, yd, wd = dup(p(Xtr), ytr, wtr)
    m = LogisticRegression(C=C, max_iter=2000).fit(Zd, yd, sample_weight=wd)
    return lambda X: m.predict_proba(p(X))[:, 1]


def fit_gb(Xtr, ytr, wtr, depth, iters):
    p = Prep(Xtr); Zd, yd, wd = dup(p(Xtr), ytr, wtr)
    m = HistGradientBoostingClassifier(max_depth=depth, max_iter=iters, learning_rate=0.05, min_samples_leaf=15,
                                       l2_regularization=1.0, random_state=0).fit(Zd, yd, sample_weight=wd)
    return lambda X: m.predict_proba(p(X))[:, 1]


def wll(y, p, w):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)) * w


def inner_select(X, y, w, strat, cands, seed=0):
    """cands: list of (label, fitter(Xtr,ytr,wtr)->predict). Returns best fitter by inner 5-fold weighted LL."""
    best, bf = 1e9, None
    for lab, fit in cands:
        o = np.zeros(len(y))
        for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
            o[ite] = fit(X[itr], y[itr], w[itr])(X[ite])
        s = wll(y, o, w).sum() / w.sum()
        if s < best:
            best, bf = s, (lab, fit)
    return bf


def cv_eval(X, soft, W, hard, strat, cand_fn, reps=10, seed0=0):
    """cand_fn(Xtr) -> candidate list; nested selection inside each outer training fold."""
    oof = np.zeros((reps, len(soft))); chosen = []
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(X, strat):
            lab, fit = inner_select(X[tr], soft[tr], W[tr], strat[tr], cand_fn(X[tr]), seed=r)
            chosen.append(lab)
            oof[r, te] = fit(X[tr], soft[tr], W[tr])(X[te])
    m = hard >= 0
    res = dict(auc_hard=float(np.mean([roc_auc_score(hard[m], o[m]) for o in oof])),
               auc_band=float(np.mean([roc_auc_score(hard != 0, o) for o in oof])),
               rho=float(np.mean([spearmanr(o, soft).statistic for o in oof])),
               ll=float(np.mean([wll(soft, o, W).sum() / W.sum() for o in oof])))
    task_loss = np.mean([wll(soft, o, W) for o in oof], 0)
    return res, task_loss, chosen, oof.mean(0)


def boot_dll(loss_a, loss_b, W, n=2000, seed=0):
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(W), len(W))
        d.append((loss_a[i].sum() - loss_b[i].sum()) / W[i].sum())
    return np.percentile(d, [2.5, 97.5])


def partial_rank(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    bx = np.polyfit(rz, rx, 1); by = np.polyfit(rz, ry, 1)
    return spearmanr(rx - np.polyval(bx, rz), ry - np.polyval(by, rz)).statistic


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


FAMILIES = [  # (family, regex over feature names)
    ("A memory/spread", r"^A\d+_"), ("B cloud shape", r"^B\d+_"), ("C RQA full", r"^C\d+_"), ("C RQA proj", r"^Cp\d+_"),
    ("D approach full", r"^D\d+_"), ("D approach proj", r"^Dp\d+_"),
    ("E update size", r"^E_rel[AM]_"), ("E write direction", r"^E_wr[AM]_"), ("E consecutive updates", r"^E_cc_"),
    ("E tube width/outside", r"^E_(dev|outside)_"), ("E common direction", r"^E_cmd_"), ("E straightness", r"^E_straight_"),
    ("E logit lens", r"^E_(llm|llt|declayer)_"),
]
for l in (9, 18, 27, 36):
    FAMILIES += [(f"A layer {l}", rf"^A{l}_"), (f"B layer {l}", rf"^B{l}_"), (f"C layer {l}", rf"^C{l}_"), (f"D layer {l}", rf"^D{l}_")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("real"); ap.add_argument("shuf", nargs="?")
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--perm", type=int, default=0)
    ap.add_argument("--out", default="."); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    labels = {r["task_id"]: r for r in json.load(open(LAB, encoding="utf-8"))["rows"]}
    ids, names, X = load(a.real, labels)
    hard, soft, W, drop = targets(ids, labels)
    strat = np.where(hard == -1, 2, hard)
    L0 = names.index("loglen"); ln = X[:, L0]
    print(f"n={len(ids)} robust={np.sum(hard == 0)} band={np.sum(hard == -1)} nonrobust={np.sum(hard == 1)} features={len(names)}", flush=True)
    os.makedirs(a.out, exist_ok=True)

    # ---- univariate ----
    uni = []
    for j, k in enumerate(names):
        x = X[:, j]; ok = ~np.isnan(x)
        if ok.sum() < 0.7 * len(x) or np.nanstd(x) == 0:
            continue
        h1, h0 = x[(hard == 1) & ok], x[(hard == 0) & ok]
        auc = mannwhitneyu(h1, h0).statistic / (len(h1) * len(h0)); p = mannwhitneyu(h1, h0).pvalue
        aucb = roc_auc_score((hard != 0)[ok], x[ok])
        pr = partial_rank(x[ok], drop[ok], ln[ok])
        uni.append(dict(feature=k, auc_hard=auc, auc_band=aucb, p_mw=p, rho_soft=spearmanr(x[ok], soft[ok]).statistic,
                        prho_drop_given_len=pr, rho_len=spearmanr(x[ok], ln[ok]).statistic, n=int(ok.sum())))
    q = bh([u["p_mw"] for u in uni])
    for u, qq in zip(uni, q):
        u["q_bh"] = qq
    with open(os.path.join(a.out, "univariate.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(uni[0].keys())); wr.writeheader(); wr.writerows(uni)
    print("\n# univariate: top 25 by |AUC_hard - 0.5| (q = BH over all features)")
    for u in sorted(uni, key=lambda u: -abs(u["auc_hard"] - 0.5))[:25]:
        print(f"{u['feature']:34s} AUC {u['auc_hard']:.3f} (+band {u['auc_band']:.3f}) p {u['p_mw']:.3f} q {u['q_bh']:.2f} "
              f"partial rho|len {u['prho_drop_given_len']:+.3f} rho_len {u['rho_len']:+.2f}", flush=True)

    # ---- baselines ----
    Cs = (0.01, 0.03, 0.1, 0.3, 1.0)
    def lr_cands(cols):
        def mk(C):
            def fit(A, y, w):
                f = fit_lr(A[:, cols], y, w, C)
                return lambda B: f(B[:, cols])
            return fit
        return lambda Xtr: [(f"lr C={C}", mk(C)) for C in Cs]

    def gb_cands(cols):
        def mk(d, it):
            def fit(A, y, w):
                f = fit_gb(A[:, cols], y, w, d, it)
                return lambda B: f(B[:, cols])
            return fit
        return lambda Xtr: [(f"gb d={d} it={it}", mk(d, it)) for d in (2, 3) for it in (50, 150)]

    def best1_cands(fcols):
        def mk(j, C):
            def fit(A, y, w):
                f = fit_lr(A[:, [L0, j]], y, w, C)
                return lambda B: f(B[:, [L0, j]])
            return fit
        return lambda Xtr: [(f"len+{names[j]}", mk(j, 0.3)) for j in fcols]

    results = {}
    t0 = time.time()
    base, base_loss, _, base_oof = cv_eval(X, soft, W, hard, strat, lr_cands([L0]), reps=a.reps)
    print(f"\n# length only: {base}  ({time.time()-t0:.0f}s)", flush=True)
    results["length"] = dict(base, dll_ci=[0, 0])
    pm = np.average(soft, weights=W)
    ll0 = wll(soft, np.full(len(soft), pm), W).sum() / W.sum()
    print(f"constant LL {ll0:.4f}")

    def run_family(fam, cols, tag=""):
        out = {}
        for model, cf in (("lr", lr_cands([L0] + cols)), ("gb", gb_cands([L0] + cols)), ("best1", best1_cands(cols))):
            if model == "best1" and len(cols) > 60:
                cf = best1_cands(cols[:60])
            t = time.time()
            res, loss, chosen, _ = cv_eval(X, soft, W, hard, strat, cf, reps=max(2, a.reps // (2 if model != "lr" else 1)))
            ci = boot_dll(loss, base_loss[:len(loss)], W)
            vals, cnt = np.unique(chosen, return_counts=True)
            res.update(dll=res["ll"] - base["ll"], dll_ci=list(map(float, ci)), top_choice=str(vals[np.argmax(cnt)]),
                       top_share=float(cnt.max() / cnt.sum()), sec=round(time.time() - t))
            out[model] = res
            print(f"{tag}{fam:26s} {model:5s} AUC {res['auc_hard']:.3f} +band {res['auc_band']:.3f} LL {res['ll']:.4f} "
                  f"dLL {res['dll']:+.4f} CI [{ci[0]:+.4f};{ci[1]:+.4f}] pick {res['top_choice']} ({res['top_share']:.0%}) {res['sec']}s", flush=True)
        return out

    fams = [f for f in FAMILIES if a.only is None or re.search(a.only, f[0])]
    print("\n# families (nested): length + family vs length", flush=True)
    for fam, rx in fams:
        cols = [j for j, k in enumerate(names) if re.search(rx, k) and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
        if not cols:
            continue
        results[fam] = run_family(fam, cols)
        results[fam]["n_features"] = len(cols)
    json.dump(results, open(os.path.join(a.out, "families.json"), "w"), indent=1)

    # ---- shuffle control: same families on token-order-shuffled features ----
    if a.shuf:
        ids2, names2, X2 = load(a.shuf, labels)
        assert ids2 == ids
        Xs = X2; names_s = names2
        print("\n# shuffle control (features recomputed after permuting token order)", flush=True)
        ctrl = {}
        Xbak, nbak = X, names
        for fam, rx in fams:
            cols = [j for j, k in enumerate(names_s) if re.search(rx, k) and np.nanstd(Xs[:, j]) > 0 and np.mean(np.isnan(Xs[:, j])) < 0.3]
            if not cols or "loglen" not in names_s:
                continue
            L0s = names_s.index("loglen")
            def lr_c2(cols):
                def mk(C):
                    def fit(A, y, w):
                        f = fit_lr(A[:, cols], y, w, C)
                        return lambda B: f(B[:, cols])
                    return fit
                return lambda Xtr: [(f"lr C={C}", mk(C)) for C in Cs]
            res, loss, _, _ = cv_eval(Xs, soft, W, hard, strat, lr_c2([L0s] + cols), reps=a.reps)
            res["dll"] = res["ll"] - base["ll"]
            ctrl[fam] = res
            print(f"SHUF {fam:26s} lr    AUC {res['auc_hard']:.3f} +band {res['auc_band']:.3f} dLL {res['dll']:+.4f}", flush=True)
        json.dump(ctrl, open(os.path.join(a.out, "shuffle_control.json"), "w"), indent=1)

    # ---- positive controls: synthetic informative feature inside a family of noise features ----
    print("\n# positive control: 1 informative + 19 noise columns, same nested pipeline", flush=True)
    rng = np.random.default_rng(7)
    lg = np.log(np.clip(soft, 1e-3, 1 - 1e-3) / (1 - np.clip(soft, 1e-3, 1 - 1e-3)))
    lgz = (lg - lg.mean()) / lg.std()
    pc = {}
    Xorig, norig = X, names
    for s in (0.25, 0.5, 1.0):
        syn = np.c_[s * lgz + rng.standard_normal(len(lgz)), rng.standard_normal((len(lgz), 19))]
        Xp = np.c_[Xorig[:, [L0]], syn]
        h1, h0 = syn[hard == 1, 0], syn[hard == 0, 0]
        uauc = mannwhitneyu(h1, h0).statistic / (len(h1) * len(h0))
        def lrp(cols):
            def mk(C):
                def fit(A, y, w):
                    f = fit_lr(A[:, cols], y, w, C)
                    return lambda B: f(B[:, cols])
                return fit
            return lambda Xtr: [(f"lr C={C}", mk(C)) for C in Cs]
        res, loss, _, _ = cv_eval(Xp, soft, W, hard, strat, lrp(list(range(21))), reps=a.reps)
        ci = boot_dll(loss, base_loss, W)
        pc[s] = dict(res, univariate_auc=uauc, dll=res["ll"] - base["ll"], dll_ci=list(map(float, ci)))
        print(f"strength {s}: informative col AUC {uauc:.3f} -> family AUC {res['auc_hard']:.3f} dLL {res['ll']-base['ll']:+.4f} CI [{ci[0]:+.4f};{ci[1]:+.4f}]", flush=True)
    json.dump({str(k): v for k, v in pc.items()}, open(os.path.join(a.out, "positive_control.json"), "w"), indent=1)

    # ---- permutation test for the families: lr only, reps=2 ----
    if a.perm:
        print(f"\n# permutation test ({a.perm} label permutations, lr, reps=2)", flush=True)
        perm = {}
        for fam, rx in fams:
            cols = [j for j, k in enumerate(names) if re.search(rx, k) and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
            if not cols or fam not in results:
                continue
            obs = results[fam]["lr"]["auc_band"]
            null = []
            for b in range(a.perm):
                pi = np.random.default_rng(100 + b).permutation(len(soft))
                res, _, _, _ = cv_eval(X, soft[pi], W[pi], hard[pi], strat[pi], lr_cands([L0] + cols), reps=2)
                null.append(res["auc_band"])
            pv = (1 + np.sum(np.array(null) >= obs)) / (1 + len(null))
            perm[fam] = dict(obs=obs, null_mean=float(np.mean(null)), null_q95=float(np.quantile(null, .95)), p=float(pv))
            print(f"{fam:26s} AUC+band obs {obs:.3f} null mean {np.mean(null):.3f} q95 {np.quantile(null,.95):.3f} p {pv:.3f}", flush=True)
        json.dump(perm, open(os.path.join(a.out, "permutation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
