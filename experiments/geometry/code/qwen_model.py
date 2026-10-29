"""Main model for Qwen3.5-4B (Andrey's decision 29.10, after exps 25-28): L2 logistic regression (C = 1) on three inputs
  memory path  A36_msd_lag128     (f209_real.csv: features.py on the last-layer g*.npz; smaller = more fragile)
  moment       af_final_first_rel (fx_text.csv: extra19.py, share of <think> before the final answer first appears)
  clusters     p8_st_hd_k         (f14_static.csv: static14.py, number of HDBSCAN clusters of 8-token points, time-free)
Inputs are median-imputed, quantile-normalised and clipped to +-4 on the training tasks (harness12._prep), as in exps 22-28.
Trained on the organizer-style labels (Andrey: threshold .20 = the main version, .30 = a second version for submission):
nonrobust = 1, robust = 0, excluded tasks left out.
fit also reports, out of fold (5-fold x 20), how a model trained on one label set ranks every other label set (AUC nonrobust vs
robust of the target), so the choice of training labels can be compared.
usage: qwen_model.py fit <qwen_tab> <labels-qwen.csv (ours)> <labels-org dir> <out_dir>
       qwen_model.py predict <model.pkl> <table.csv with task_id + the three columns>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, pickle, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

INPUTS = ("A36_msd_lag128", "af_final_first_rel", "p8_st_hd_k")
VERSIONS = ("0.20", "0.30")


class Model:
    """imputer + quantile normal scores + clip + L2 logistic regression (the objective of harness12 'lr' and select22.lr2)"""
    def fit(self, X, y, w=None):
        w = np.ones(len(y)) if w is None else w
        self.imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X)
        self.qt = QuantileTransformer(n_quantiles=min(100, len(X)), output_distribution="normal").fit(self.imp.transform(X))
        Z = self._z(X); n = len(Z)
        self.lr = LogisticRegression(C=1.0, max_iter=5000).fit(np.vstack([Z, Z]), np.r_[np.ones(n), np.zeros(n)], sample_weight=np.r_[y * w, (1 - y) * w])
        return self

    def _z(self, X):
        return np.clip(self.qt.transform(self.imp.transform(X)), -4, 4)

    def predict(self, X):
        return self.lr.predict_proba(self._z(np.atleast_2d(X)))[:, 1]


def auc(p, pos, neg):
    from sklearn.metrics import roc_auc_score
    m = pos | neg
    return float(roc_auc_score(pos[m], p[m]))


def fit_cmd(tab, ours, orgdir, out):
    import models19 as M
    from qwen_model import Model                                   # pickled as qwen_model.Model, not __main__.Model
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    paths = {"ours": ours, **{"org " + t: os.path.join(orgdir, "labels-qwen-org%s.csv" % t) for t in ("0.10", "0.20", "0.30")}}
    D = {k: M.load(tab, p) for k, p in paths.items()}; d0 = D["ours"]
    X = np.column_stack([M.feat(d0, c) for c in INPUTS])
    lab = {}
    for k, d in D.items():
        assert d["ids"] == d0["ids"]
        y = d["hard"] if k == "ours" else np.where(d["W"] == 0, -1, d["hard"])          # -1 = band (ours) / excluded (org)
        lab[k] = dict(y=y, s=(d["soft"] if k == "ours" else (y == 1).astype(float)), w=(d["W"] if k == "ours" else (y >= 0).astype(float)))
    res = dict(inputs=INPUTS, n_tasks=len(d0["ids"]), labels={k: dict(nonrobust=int((v["y"] == 1).sum()), robust=int((v["y"] == 0).sum()),
                                                                       left_out=int((v["y"] == -1).sum())) for k, v in lab.items()}, cross={})
    oof = {}
    for tk, L in lab.items():                                       # train on tk, out of fold
        strat = np.where(L["y"] == -1, 2, L["y"]); P = np.zeros(len(X)); R = 20
        for r in range(R):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, strat):
                tr = tr[L["w"][tr] > 0]
                P[te] += Model().fit(X[tr], L["s"][tr], L["w"][tr]).predict(X[te]) / R
        oof[tk] = P
        res["cross"]["train " + tk] = {"test " + ek: round(auc(P, E["y"] == 1, E["y"] == 0), 3) for ek, E in lab.items()}
        print("train %-9s -> AUC on %s" % (tk, res["cross"]["train " + tk]), flush=True)
    models = {}
    for v in VERSIONS:
        L = lab["org " + v]; keep = L["w"] > 0
        m = Model().fit(X[keep], L["s"][keep]); thr = float(L["s"][keep].mean())
        models[v] = m
        pickle.dump(dict(model=m, inputs=INPUTS, labels="organizer-style Qwen, threshold " + v, n_train=int(keep.sum()),
                         n_nonrobust=int(L["s"][keep].sum()), threshold=thr, trained=time.strftime("%Y-%m-%d %H:%M"),
                         coef=m.lr.coef_[0].tolist(), intercept=float(m.lr.intercept_[0])),
                    open(os.path.join(out, "qwen_model_org%s.pkl" % v.replace(".", "")), "wb"))
        res["version_" + v] = dict(n_train=int(keep.sum()), n_nonrobust=int(L["s"][keep].sum()), threshold=round(thr, 4),
                                   coef=dict(zip(INPUTS, [round(c, 3) for c in m.lr.coef_[0]])), intercept=round(float(m.lr.intercept_[0]), 3))
        print("version %s: %s" % (v, res["version_" + v]), flush=True)
    with open(os.path.join(out, "qwen_predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["task_id", "label_ours", "label_org010", "label_org020", "label_org030"] + list(INPUTS)
                   + ["p_oof_org020", "p_oof_org030", "p_fit_org020", "p_fit_org030"])
        nm = {1: "nonrobust", 0: "robust", -1: "band/excluded"}
        p20, p30 = models["0.20"].predict(X), models["0.30"].predict(X)
        for i, t in enumerate(d0["ids"]):
            w.writerow([t] + [nm[int(lab[k]["y"][i])] for k in lab] + ["" if np.isnan(x) else round(float(x), 5) for x in X[i]]
                       + [round(float(oof["org 0.20"][i]), 4), round(float(oof["org 0.30"][i]), 4), round(float(p20[i]), 4), round(float(p30[i]), 4)])
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "qwen_model.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved %s %.0fs" % (out, time.time() - t0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit_cmd(*sys.argv[2:6])
    elif sys.argv[1] == "predict":
        art = pickle.load(open(sys.argv[2], "rb"))
        for r in csv.DictReader(open(sys.argv[3], encoding="utf-8")):
            x = np.array([float(r[c]) if r.get(c) not in (None, "", "nan") else np.nan for c in art["inputs"]])
            p = art["model"].predict(x)[0]
            print("%s  P(nonrobust) %.3f  %s" % (r["task_id"], p, "ALARM" if p >= art["threshold"] else "ok"))
