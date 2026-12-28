"""Checks of the lead feature R_w8 (slow-variance ratio at 8 tokens, layer 36) on all tasks with geom npz files.
usage: confirm_r8.py <npz_dir> <out.json>
R_w = w * var(means of w consecutive tokens) / var(tokens), on standardised projected states; =1 if order does not matter."""
import csv, glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else ".")
from eval_geom import cv_eval, fit_lr, boot_dll
from features import tok_class

LAB = os.environ.get("LABELS", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels_final.json"))
LOGIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "logits", "code", "features_all.csv")


def R(P, w):
    B = len(P) // w
    if B < 2:
        return np.nan
    M = P[:B * w].reshape(B, w, -1).mean(1)
    return w * M.var(0).sum() / P.var(0).sum()


def main(d, out):
    lab = {r["task_id"]: r for r in json.load(open(LAB, encoding="utf-8"))["rows"]}
    lg = {r["task_id"]: r for r in csv.DictReader(open(LOGIT, encoding="utf-8"))}
    rows = []
    for p in sorted(glob.glob(d + "/g*.npz")):
        z = np.load(p); tid = json.loads(str(z["meta"]))["task_id"]
        g = z["roles"] == 1; ids = z["ids"][g]; c = tok_class(ids)
        r = dict(tid=tid, ln=np.log(g.sum()), digit=(c == 0).mean(), hes=(c == 3).mean(), ent=float(lg[tid]["ent_mean"]))
        for l in (9, 18, 27, 36):
            P = z[f"proj{l}"].astype(np.float32)[z[f"keep{l}"]]
            r[f"R8_L{l}"] = R(P, 8)
            if l == 36:
                r["R8_first2048"] = R(P[:2048], 8); r["R8_last2048"] = R(P[-2048:], 8)
                r["R8_first4096"] = R(P[:4096], 8); r["R8_last4096"] = R(P[-4096:], 8)
                te = int(z["think_end_pos"]); kid = np.cumsum(z["keep36"]) - 1
                if te > 0:
                    k = kid[te]
                    r["R8_think"] = R(P[:k], 8); r["R8_think_last2048"] = R(P[max(0, k - 2048):k], 8)
                else:
                    r["R8_think"] = r["R8_think_last2048"] = np.nan
        rows.append(r)
    L = [lab[r["tid"]] for r in rows]
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[x["hard_label"]] for x in L])
    soft = np.array([1 - x["robust_score"] for x in L]); W = np.array([1 - x["p_band"] for x in L])
    strat = np.where(hard == -1, 2, hard); m = hard >= 0
    A = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0] if k != "tid"}
    res = dict(n=len(rows), n_nonrobust=int((hard == 1).sum()), n_band=int((hard == -1).sum()), univariate={})
    for k, x in A.items():
        ok = m & ~np.isnan(x)
        res["univariate"][k] = dict(auc_hard=roc_auc_score(hard[ok], x[ok]), auc_band=roc_auc_score((hard != 0)[~np.isnan(x)], x[~np.isnan(x)]),
                                    rho_len=spearmanr(x[~np.isnan(x)], A["ln"][~np.isnan(x)]).statistic)
    # residual after length, entropy, digit share, hesitation rate
    Z = np.c_[np.ones(len(rows)), rankdata(A["ln"]), rankdata(A["ent"]), rankdata(A["digit"]), rankdata(A["hes"])]
    y = rankdata(A["R8_L36"]); resid = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    res["R8_L36_residual_auc_hard"] = roc_auc_score(hard[m], resid[m])
    # length-stratified permutation (labels shuffled within length quintiles), max over pre-listed variants
    var = ["R8_L36", "R8_first2048", "R8_last2048", "R8_first4096", "R8_last4096"]
    X = np.c_[[A[v] for v in var]].T[m]; h = hard[m]; q = np.digitize(A["ln"][m], np.quantile(A["ln"][m], [.2, .4, .6, .8]))
    mx = lambda yy: max(abs(roc_auc_score(yy, X[:, j]) - 0.5) for j in range(len(var)))
    obs = mx(h); rng = np.random.default_rng(1); null = []
    for _ in range(2000):
        yy = h.copy()
        for gq in range(5):
            i = np.where(q == gq)[0]; yy[i] = rng.permutation(yy[i])
        null.append(mx(yy))
    res["stratified_perm"] = dict(obs_max_dev=obs, p=(1 + np.sum(np.array(null) >= obs)) / 2001, null_q95=float(np.quantile(null, .95)))
    # nested CV: len vs len + R8 (and + entropy)
    V = np.c_[A["ln"], A["R8_L36"], A["ent"], A["R8_last4096"]]

    def cands(cs):
        def mk(C):
            def fit(Atr, yy, w):
                f = fit_lr(Atr[:, cs], yy, w, C); return lambda B: f(B[:, cs])
            return fit
        return lambda Xtr: [(f"{C}", mk(C)) for C in (0.03, 0.1, 0.3, 1.0)]
    base, bl, _, _ = cv_eval(V, soft, W, hard, strat, cands([0]), reps=20)
    res["cv"] = {"len": base}
    for lab_, cs in (("len+R8", [0, 1]), ("len+ent", [0, 2]), ("len+ent+R8", [0, 2, 1]), ("len+R8last4096", [0, 3]), ("R8", [1])):
        r_, l_, _, _ = cv_eval(V, soft, W, hard, strat, cands(cs), reps=20)
        r_["dll"] = r_["ll"] - base["ll"]; r_["dll_ci"] = list(map(float, boot_dll(l_, bl, W)))
        res["cv"][lab_] = r_
    json.dump(res, open(out, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
