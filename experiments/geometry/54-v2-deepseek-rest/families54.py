"""Exp 54, item 1: (a) family-wise p of the best of ~546 univariate features (label permutation, max |AUC-0.5|) and
(b) nested dLL of 'length + family' vs length for each family, on the CURRENT labels. Same code as eval_geom.py (exp 01):
cv_eval with inner selection (lr: C grid; gb: depth 2/3 x 50/150 trees; best1: length + best single feature of the family), reps 10
(gb and best1: 5), folds random_state = repetition, boot_dll seed 0 (2000). Features: f209_real.csv, 550 columns.
(b) uses ours-v2 soft labels (as the models of exp 53); (a) uses O_0.20 hard, ours-v2 hard and (check) ours-v1 hard.
NB: (a) permutes the labels over ALL labelled tasks. The paper uses the version with permutations inside the source: perm550.py.
usage: families54.py out.json [n_jobs]"""
import re, sys, json, warnings
from common54 import *
import eval_geom as E
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
FAM = [(f, rx) for f, rx in E.FAMILIES if f in ("A memory/spread", "B cloud shape", "C RQA full", "C RQA proj", "D approach full", "D approach proj",
       "E update size", "E write direction", "E consecutive updates", "E tube width/outside", "E common direction", "E straightness", "E logit lens",
       "A layer 36", "B layer 36", "C layer 36", "D layer 36", "B layer 9")]


def load_table(B0):
    rows = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(H.TAB, "f209_real.csv"), encoding="utf-8"))}
    names = [k for k in next(iter(rows.values())) if k not in ("i", "task_id")]
    X = np.array([[float(rows[t][k]) if rows[t][k] not in ("", "nan") else np.nan for k in names] for t in B0["ids"]])
    return names, X


def fam_wise(names, X, S, B0, nperm=2000, seed=1):
    keep = [j for j in range(len(names)) if (~np.isnan(X[:, j])).mean() >= 0.7 and np.nanstd(X[:, j]) > 0]
    out = {"n_features": len(keep)}
    for lname, L in S.items():
        h = L["hard"]; m = np.flatnonzero(h >= 0); y = (h[m] == 1).astype(float)
        R = np.zeros((len(m), len(keep))); M = np.zeros_like(R)
        for c, j in enumerate(keep):
            x = X[m, j]; ok = ~np.isnan(x); R[ok, c] = rankdata(x[ok]); M[ok, c] = 1
        n = M.sum(0)
        def mx(Y):                                       # Y: (len(m), P) 0/1 labels -> max over features of |AUC-0.5|, per column
            n1 = M.T @ Y; U = R.T @ Y - n1 * (n1 + 1) / 2
            A = U / np.maximum(n1 * (n[:, None] - n1), 1)
            return np.abs(A - 0.5).max(0), A
        obs, A = mx(y[:, None]); rng = np.random.default_rng(seed)
        Y = np.stack([rng.permutation(y) for _ in range(nperm)], 1)
        null = np.concatenate([mx(Y[:, i:i + 250])[0] for i in range(0, nperm, 250)])
        best = int(np.argmax(np.abs(A[:, 0] - 0.5)))
        order = np.argsort(-np.abs(A[:, 0] - 0.5))[:5]
        out[lname] = dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()), best_feature=names[keep[best]], best_auc=round(float(A[best, 0]), 3),
                          p_familywise=round(float((1 + (null >= obs[0]).sum()) / (nperm + 1)), 4), null_q95=round(float(np.quantile(null, .95)), 3),
                          top5=[(names[keep[o]], round(float(A[o, 0]), 3)) for o in order])
    return out


def run_family(fam, rx, names, X, L, tabs):
    soft, W, hard, strat = L["soft"], L["W"], L["hard"], L["strat"]
    L0 = names.index("loglen"); Cs = (0.01, 0.03, 0.1, 0.3, 1.0)
    def lr_c(cols):
        def mk(C):
            def fit(A, y, w):
                f = E.fit_lr(A[:, cols], y, w, C); return lambda B: f(B[:, cols])
            return fit
        return lambda Xtr: [("lr C=%s" % C, mk(C)) for C in Cs]
    def gb_c(cols):
        def mk(d, it):
            def fit(A, y, w):
                f = E.fit_gb(A[:, cols], y, w, d, it); return lambda B: f(B[:, cols])
            return fit
        return lambda Xtr: [("gb d=%d it=%d" % (d, it), mk(d, it)) for d in (2, 3) for it in (50, 150)]
    def b1_c(fc):
        def mk(j):
            def fit(A, y, w):
                f = E.fit_lr(A[:, [L0, j]], y, w, 0.3); return lambda B: f(B[:, [L0, j]])
            return fit
        return lambda Xtr: [("len+" + names[j], mk(j)) for j in fc]
    base, bl, _, _ = E.cv_eval(X, soft, W, hard, strat, lr_c([L0]), reps=10)
    cols = [j for j, k in enumerate(names) if re.search(rx, k) and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
    out = {"n_features": len(cols), "length_ll": base["ll"], "length_auc": base["auc_hard"]}
    for model, cf, reps in (("lr", lr_c([L0] + cols), 10), ("gb", gb_c([L0] + cols), 5), ("best1", b1_c(cols[:60] if len(cols) > 60 else cols), 5)):
        res, loss, ch, _ = E.cv_eval(X, soft, W, hard, strat, cf, reps=reps)
        ci = E.boot_dll(loss, bl[:len(loss)] if False else bl, W)
        vals, cnt = np.unique(ch, return_counts=True)
        out[model] = dict(auc_hard=round(res["auc_hard"], 3), auc_band=round(res["auc_band"], 3), ll=round(res["ll"], 4), dll=round(res["ll"] - base["ll"], 4),
                          dll_ci=[round(float(c), 4) for c in ci], top_choice=str(vals[np.argmax(cnt)]), top_share=round(float(cnt.max() / cnt.sum()), 2))
    return fam, out


if __name__ == "__main__":
    out = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    B0, S2, S1, R12 = setup(); names, X = load_table(B0)
    res = {"seeds": "fam-wise permutations default_rng(1) x2000; cv folds random_state=repetition; boot_dll seed 0, 2000"}
    res["familywise_p"] = {"O_0.20 v2": fam_wise(names, X, {"O_0.20": S2["O_0.20"]}, B0)["O_0.20"],
                           "ours v2 hard": fam_wise(names, X, {"o": S2["ours"]}, B0)["o"],
                           "ours v1 hard (check, 209 tasks)": fam_wise(names, X, {"o": S1["ours"]}, B0)["o"],
                           "O_0.20 v1": fam_wise(names, X, {"o": S1["O_0.20"]}, B0)["o"], "n_features": fam_wise(names, X, {"o": S2["ours"]}, B0)["n_features"]}
    log("familywise", json.dumps(res["familywise_p"])[:600])
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    for tag, S in (("ours v2", S2), ("ours v1", S1)) if "--v1" in sys.argv else (("ours v2", S2),):
        r = Parallel(n_jobs=nj)(delayed(run_family)(f, rx, names, X, S["ours"], None) for f, rx in FAM)
        res["families " + tag] = dict(r)
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
        for f, o in r:
            log(tag, f, {m: (o[m]["dll"], o[m]["dll_ci"]) for m in ("lr", "gb", "best1")})
