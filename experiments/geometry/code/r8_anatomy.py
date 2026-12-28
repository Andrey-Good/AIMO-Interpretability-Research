"""Anatomy of the R_w8 models: weights, decision rules, out-of-fold errors and where they sit.
usage: r8_anatomy.py <table.csv> <out_dir>   (writes anatomy.json + per-task CSV)"""
import csv, json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E

LOGIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "logits", "code", "features_all.csv")


def soft_lr_raw(X, y, w, C=1.0):
    """Logistic regression on standardised raw features (interpretable weights)."""
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    m = LogisticRegression(C=C, max_iter=5000).fit(np.vstack([Z, Z]), np.r_[np.ones(len(Z)), np.zeros(len(Z))],
                                                     sample_weight=np.r_[y * w, (1 - y) * w])
    b = m.coef_[0] / sd; b0 = m.intercept_[0] - (m.coef_[0] * mu / sd).sum()
    return b0, b, lambda Xn: 1 / (1 + np.exp(-(b0 + Xn @ b)))


def stumps(X, y, w):
    m = HistGradientBoostingClassifier(max_depth=1, max_iter=80, learning_rate=0.05, min_samples_leaf=20,
                                       l2_regularization=1.0, random_state=0)
    m.fit(np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], sample_weight=np.r_[y * w, (1 - y) * w])
    return m


def oof(X, y, w, strat, fitfn, reps=20):
    P = np.zeros((reps, len(y)))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, strat):
            P[r, te] = fitfn(X[tr], y[tr], w[tr])(X[te])
    return P.mean(0), P.std(0)


def main():
    table, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    labels = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X, = E.load(table, labels)
    hard, soft, W, drop = E.targets(ids, labels)
    strat = np.where(hard == -1, 2, hard)
    g = lambda k: X[:, names.index(k)]
    R8, LN = g("A36_R_w8"), g("loglen")
    lg = {r["task_id"]: r for r in csv.DictReader(open(LOGIT, encoding="utf-8"))}
    ent = np.array([float(lg[t]["ent_mean"]) if t in lg else np.nan for t in ids])
    thr = float(np.average(soft, weights=W))  # decision threshold used for BA (= weighted share of nonrobust)

    res = dict(n=len(ids), thr=thr, n_r=int((hard == 0).sum()), n_band=int((hard == -1).sum()), n_nr=int((hard == 1).sum()))
    # 1) logistic on R8 only (raw scale)
    b0, b, f1 = soft_lr_raw(R8[:, None], soft, W)
    res["lr_r8"] = dict(b0=float(b0), b1=float(b[0]), r8_at_thr=float((np.log(thr / (1 - thr)) - b0) / b[0]),
                        r8_at_half=float(-b0 / b[0]))
    # 2) logistic on log len + R8
    b0, b, f2 = soft_lr_raw(np.c_[LN, R8], soft, W)
    res["lr_len_r8"] = dict(b0=float(b0), b_len=float(b[0]), b_r8=float(b[1]))
    # 3) stumps on (log len, R8): additive shape functions
    st = stumps(np.c_[LN, R8], soft, W)
    gl = np.linspace(LN.min(), LN.max(), 200); gr = np.linspace(R8.min(), R8.max(), 200)
    raw = lambda A: st._raw_predict(A).ravel() if hasattr(st, "_raw_predict") else np.log(st.predict_proba(A)[:, 1] / st.predict_proba(A)[:, 0])
    f_len = raw(np.c_[gl, np.full(200, np.median(R8))]); f_r8 = raw(np.c_[np.full(200, np.median(LN)), gr])
    base = raw(np.c_[[np.median(LN)], [np.median(R8)]])[0]
    res["stumps"] = dict(grid_len=gl.tolist(), f_len=(f_len - base).tolist(), grid_r8=gr.tolist(), f_r8=(f_r8 - base).tolist(), base=float(base))
    # probability surface for the plot
    LL, RR = np.meshgrid(np.linspace(LN.min() - .1, LN.max() + .1, 120), np.linspace(R8.min() - .05, R8.max() + .05, 120))
    res["surface"] = dict(len=LL[0].tolist(), r8=RR[:, 0].tolist(),
                          p_stumps=st.predict_proba(np.c_[LL.ravel(), RR.ravel()])[:, 1].reshape(LL.shape).tolist(),
                          p_lr=f2(np.c_[LL.ravel(), RR.ravel()]).reshape(LL.shape).tolist())
    # out-of-fold predictions
    def fit_st(A, y, w):
        m = stumps(A, y, w); return lambda B: m.predict_proba(B)[:, 1]
    def fit_lr1(A, y, w):
        _, _, f = soft_lr_raw(A[:, 1:2], y, w); return lambda B: f(B[:, 1:2])
    XX = np.c_[LN, R8]
    p_st, s_st = oof(XX, soft, W, strat, fit_st)
    p_lr, s_lr = oof(XX, soft, W, strat, fit_lr1)
    m = hard >= 0
    for nm, p in (("stumps", p_st), ("lr_r8", p_lr)):
        pr = p >= thr
        res[f"oof_{nm}"] = dict(auc=float(roc_auc_score(hard[m], p[m])),
                                tpr=float(np.mean(pr[hard == 1])), tnr=float(np.mean(~pr[hard == 0])),
                                band_flagged=float(np.mean(pr[hard == -1])),
                                fn=int(np.sum(~pr & (hard == 1))), fp=int(np.sum(pr & (hard == 0))))
    # per-task table
    rows = []
    for i, t in enumerate(ids):
        L = labels[t]
        rows.append(dict(task_id=t, label=L["hard_label"], robust_score=L["robust_score"], p_band=L["p_band"], max_drop=L["max_drop"],
                         base_acc=L.get("base_acc"), n_tokens=int(round(np.exp(LN[i]))), R8=round(float(R8[i]), 4),
                         R8_think=round(float(g("R8_think")[i]), 4), R8_last4096=round(float(g("R8_last4096")[i]), 4),
                         R4=round(float(g("A36_R_w4")[i]), 4), R64=round(float(g("A36_R_w64")[i]), 4), R512=round(float(g("A36_R_w512")[i]), 4),
                         Rwin8=round(float(g("A36_Rwin_w8")[i]), 4), entropy=round(float(ent[i]), 4),
                         p_stumps=round(float(p_st[i]), 4), p_stumps_sd=round(float(s_st[i]), 4), p_lr_r8=round(float(p_lr[i]), 4),
                         **{f"acc_{k}": L.get(f"acc_{k}") for k in ("typos", "rename", "rephrase", "distract", "domain")}))
    for r in rows:
        pr = r["p_stumps"] >= thr
        r["outcome"] = {("nonrobust", True): "TP", ("nonrobust", False): "FN", ("robust", True): "FP", ("robust", False): "TN",
                        ("band", True): "band→nr", ("band", False): "band→r"}[(r["label"], pr)]
    with open(os.path.join(out, "per_task.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    res["tasks"] = rows
    # R8 bins: label composition
    qs = np.quantile(R8, np.linspace(0, 1, 11))
    bins = []
    for a, bnd in zip(qs[:-1], qs[1:]):
        mm = (R8 >= a) & (R8 <= bnd)
        bins.append(dict(lo=float(a), hi=float(bnd), n=int(mm.sum()), r=int((mm & (hard == 0)).sum()), band=int((mm & (hard == -1)).sum()),
                         nr=int((mm & (hard == 1)).sum()), mean_len=float(np.exp(LN[mm].mean()))))
    res["bins"] = bins
    json.dump(res, open(os.path.join(out, "anatomy.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tasks", "surface", "stumps", "bins")}, indent=1))
    for b_ in bins:
        print(b_)


if __name__ == "__main__":
    main()
