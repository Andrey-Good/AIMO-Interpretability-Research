"""Exp 30, part 6 (Andrey 29.10): is the weak Olmo result (test AUC ~0.70 at organizer .20) the fault of logistic regression with
C = 1? The same splits with other models and settings.
Sets: the three features (SFA share, cluster count, entropy) alone, in pairs and all three, and a 'wide' set of 8 inputs not
chosen by search on Olmo labels except entropy (+ RQA determinism, moment, length, problem length, source).
Models (fixed settings, all reported, none picked):
  lr C = 0.01 / 0.1 / 1 / 10 / 100 (L2, quantile-normal inputs as harness12._prep); lr with squares and products (degree 2, C = 1);
  kNN k = 5 / 15 (same inputs); SVM RBF C = 1; one tree depth 2 / 3 (leaf 3, balanced); boosting depth 1 / 2 / 3 (100 trees,
  lr 0.05, leaf 3, subsample 0.8); random forest (300 trees, leaf 1 / 3, balanced); extra trees (300, leaf 3, balanced).
Splits on .20 (excluded tasks out): 3 nonrobust + 35 robust in training (200 splits) and half / half (200), the same splits for
every model; test AUC.
Honest tuning: on 100 half / half splits each model + setting is scored by inner CV on the training half only (3-fold x 2), the
best one is refit on the training half and scored on the test half; the same on labels permuted inside each source (100 copies).
usage: model30.py <olmo_tab> <labels-olmo-org dir> <out_dir> [grid|tuned]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import select22 as S
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
F3 = {"SFA": "sfa_share_k1", "clusters": "p8_st_hd_k", "entropy": "ent_p90"}
WIDE = ["sfa_share_k1", "p8_st_hd_k", "ent_p90", "C36_DET_q0.1", "af_final_first_rel", "loglen", "logprompt", "src"]
SETS = {"entropy": ["ent_p90"], "SFA": ["sfa_share_k1"], "clusters": ["p8_st_hd_k"], "SFA + clusters": ["sfa_share_k1", "p8_st_hd_k"],
        "SFA + entropy": ["sfa_share_k1", "ent_p90"], "clusters + entropy": ["p8_st_hd_k", "ent_p90"],
        "all three": ["sfa_share_k1", "p8_st_hd_k", "ent_p90"], "wide 8": WIDE}
N_SPLIT, M_NEG, N_TUNED = 200, 35, 100


def poly_lr(C):
    class P:
        def fit(self, X, y):
            self.p = PolynomialFeatures(2, include_bias=False).fit(X); self.m = LogisticRegression(C=C, max_iter=2000).fit(self.p.transform(X), y); return self
        def predict_proba(self, X):
            return self.m.predict_proba(self.p.transform(X))
    return P()


MODELS = {  # name: (factory, uses quantile-normal inputs)
    "lr C=0.01": (lambda: LogisticRegression(C=0.01, max_iter=2000), True), "lr C=0.1": (lambda: LogisticRegression(C=0.1, max_iter=2000), True),
    "lr C=1": (lambda: LogisticRegression(C=1, max_iter=2000), True), "lr C=10": (lambda: LogisticRegression(C=10, max_iter=2000), True),
    "lr C=100": (lambda: LogisticRegression(C=100, max_iter=2000), True), "lr squares+products": (lambda: poly_lr(1.0), True),
    "kNN k=5": (lambda: KNeighborsClassifier(5), True), "kNN k=15": (lambda: KNeighborsClassifier(15), True),
    "SVM RBF": (lambda: SVC(C=1, probability=False), True),
    "tree depth 2": (lambda: DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, class_weight="balanced", random_state=0), False),
    "tree depth 3": (lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=0), False),
    "boost depth 1": (lambda: GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=1, min_samples_leaf=3, subsample=0.8, random_state=0), False),
    "boost depth 2": (lambda: GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=2, min_samples_leaf=3, subsample=0.8, random_state=0), False),
    "boost depth 3": (lambda: GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=3, subsample=0.8, random_state=0), False),
    "forest leaf 1": (lambda: RandomForestClassifier(300, min_samples_leaf=1, class_weight="balanced", random_state=0), False),
    "forest leaf 3": (lambda: RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0), False),
    "extra trees leaf 3": (lambda: ExtraTreesClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=0), False),
}


def score(name, Xtr, ytr, Xte):
    make, prep = MODELS[name]
    if prep:
        A, B = H._prep(Xtr, Xte)
    else:
        med = np.nanmedian(Xtr, 0); A = np.where(np.isfinite(Xtr), Xtr, med); B = np.where(np.isfinite(Xte), Xte, med)
    m = make().fit(A, ytr)
    return m.decision_function(B) if isinstance(m, SVC) else m.predict_proba(B)[:, 1]


def draw(rng, y, plan):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if plan == "half":
        tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
    else:
        tr = np.r_[rng.choice(pos, plan, replace=False), rng.choice(neg, M_NEG, replace=False)]
    return tr, np.setdiff1d(np.r_[pos, neg], tr)


def grid_one(Xs, y, plan, seed):
    rng = np.random.default_rng(seed); tr, te = draw(rng, y, plan); out = {}
    for s, X in Xs.items():
        for m in MODELS:
            p = score(m, X[tr], y[tr], X[te]); out[(s, m)] = float(S.auc(p[None], y[te] == 1, y[te] == 0)[0])
    return out


def tuned_one(Xs, y, src, seed, permute):
    rng = np.random.default_rng(seed); yy = y.copy()
    if permute:
        for g in (0, 1):
            ix = np.flatnonzero(src == g); yy[ix] = y[rng.permutation(ix)]
    tr, te = draw(rng, yy, "half"); out = {}
    for s, X in Xs.items():
        inner = {}
        for r in range(2):
            for a, b in StratifiedKFold(3, shuffle=True, random_state=seed + r).split(tr, yy[tr]):
                for m in MODELS:
                    p = score(m, X[tr[a]], yy[tr[a]], X[tr[b]])
                    inner[m] = inner.get(m, 0) + float(S.auc(p[None], yy[tr[b]] == 1, yy[tr[b]] == 0)[0]) / 6
        best = max(inner, key=inner.get); p = score(best, X[tr], yy[tr], X[te])
        out[s] = (best, float(S.auc(p[None], yy[te] == 1, yy[te] == 0)[0]), inner[best])
    return out


def main(tab, labdir, out, part="grid"):
    S.low_priority(); t0 = time.time()
    d = M.load(tab, os.path.join(labdir, "labels-olmo-org0.20.csv")); y = np.where(d["W"] == 0, -1, d["hard"]); src = d["src"].astype(int)
    Xs = {k: np.column_stack([M.feat(d, c) for c in v]) for k, v in SETS.items()}
    path = os.path.join(out, "model30.json"); res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if part == "grid":
        res["grid"] = {}
        for plan in (3, "half"):
            R = Parallel(n_jobs=6)(delayed(grid_one)(Xs, y, plan, 4000 + j) for j in range(N_SPLIT))
            g = {}
            for s in SETS:
                g[s] = {m: dict(auc=round(float(np.median([r[(s, m)] for r in R])), 3),
                                ci90=[round(float(np.percentile([r[(s, m)] for r in R], q)), 3) for q in (5, 95)]) for m in MODELS}
            k = "train %s" % ("3 nonrobust" if plan == 3 else "half"); res["grid"][k] = g
            print("== %s (%.0fs)" % (k, time.time() - t0))
            print("%-22s" % "model" + "".join("%15s" % s[:14] for s in SETS))
            for m in MODELS:
                print("%-22s" % m + "".join("%15.3f" % g[s][m]["auc"] for s in SETS), flush=True)
    else:
        sets = {k: Xs[k] for k in ("all three", "wide 8", "entropy", "SFA")}
        jobs = [(j, p) for p in (False, True) for j in range(N_TUNED)]
        R = Parallel(n_jobs=6)(delayed(tuned_one)(sets, y, src, 6000 + j, p) for j, p in jobs)
        res["tuned"] = {}
        for s in sets:
            real = np.array([r[s][1] for (j, p), r in zip(jobs, R) if not p]); null = np.array([r[s][1] for (j, p), r in zip(jobs, R) if p])
            picks = {}
            for (j, p), r in zip(jobs, R):
                if not p:
                    picks[r[s][0]] = picks.get(r[s][0], 0) + 1
            inner = np.median([r[s][2] for (j, p), r in zip(jobs, R) if not p])
            res["tuned"][s] = dict(test=round(float(np.median(real)), 3), ci90=[round(float(np.percentile(real, q)), 3) for q in (5, 95)],
                                   inner_cv_of_pick=round(float(inner), 3), null=round(float(np.median(null)), 3), null_p95=round(float(np.percentile(null, 95)), 3),
                                   picks=dict(sorted(picks.items(), key=lambda x: -x[1])))
            print("tuned %-10s test %.3f %s (inner CV of the pick %.3f) null %.3f (95%% %.3f) picks %s" % (s, *[res["tuned"][s][k] for k in ("test", "ci90", "inner_cv_of_pick", "null", "null_p95")],
                  res["tuned"][s]["picks"]), flush=True)
    res.setdefault("seconds", {})[part] = round(time.time() - t0)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
