"""Exp 19, wave 1b: the models fixed in advance (PLAN-19-waves.md) on another model's labels.
Model types for every set (Andrey 28.10: some sets want stumps, some depth 2 or 3; logistic regression can matter too):
  gb1 / gb2 / gb3 - HistGradientBoosting depth 1 / 2 / 3, main_model.PARAMS but min_samples_leaf 5 (20 cannot learn from 6
                    nonrobust tasks, exp 18);
  lr2 - L2 logistic regression on quantile-normal inputs (harness12 'lr', C = 1);
  lr1 - L1 logistic regression (Andrey: useless inputs are set to zero), C chosen inside each training fold (inner 3-fold,
        weighted log-loss over C = 0.01 ... 3).
Sets:
  table  - rows of the main table (R8, main [R8, moment], candidates, length) and moment variants; sets with R8 / R8n / W are
           averaged over the 8 block offsets as in exp 18;
  l1_30  - the 30 features named before the run (chosen on DeepSeek); also 20 runs on permuted labels;
  vec_*  - Q-only (prompt mean + sd), the <think> part (mean + sd), states at the last prompt token / </think> / answer part /
           last token, all four states together: PCA (k = 10, fitted inside the fold) -> lr1 / lr2; lr1 also on permuted labels.
Protocol: soft target as two weighted copies, 5-fold CV x 20 stratified by r/band/nr; LL against the constant, against
length (lr2 on log length) and against source + length (lr2 on [text_ task, log length]; the task source alone separates much,
see screen19) with a 95% bootstrap CI; AUC nonrobust / nonrobust + band against robust; false alarms at k caught.
usage: models19.py <tab_dir> <labels.csv> <out.json> [reps=20] [parts=table,l1_30,vec]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, sys, time, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from eval16 import resid
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

OFF = 8
CS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
MODELS = ("gb1", "gb2", "gb3", "lr2", "lr1")
# the 30 features named before the run (PLAN-19-waves.md, appendix); left: plan name, right: column
L1_30 = {"R8 (mean of 8 offsets)": "R8_proj", "R8 without math signs": "R8_noop_ph", "R4": "A36_R_w4", "R32": "A36_R_w32",
         "R8 in 2048 windows": "A36_Rwin_w8", "autocorrelation lag 2": "acf2", "R8 of <think>": "R8_think", "R8 last 4096": "R8_last4096",
         "log answer length": "loglen", "log problem length": "prompt_tok_log", "answer moment": "af_final_first_rel",
         "answer candidate switches": "af_cand_switch", "Wait/Hmm per 1000": "hes_rate", "digit share": "share_digit",
         "answer in problem": "ans_in_prompt", "trace correct": "trace_correct", "entropy mean": "ent_mean", "entropy R8": "ent_R8",
         "surprise mean": "sur_mean", "surprise R8 (instead of wrong_taken)": "sur_R8", "participation ratio (B)": "B36_pr_med_w256",
         "RQA determinism (C)": "C36_DET_q0.1", "first close to the answer (D)": "D36_first_close", "straightness (05)": "straight",
         "jump kurtosis (08)": "jkurt_w8", "R8 of the first 256 tokens (08)": "R8_start36", "f1 old-cluster moves": "sent_sp_tr_old_per1k",
         "f2 same-cluster share": "sent_sp_tr_same_share", "f3 same-cluster returns - surrogate | length": "f3",
         "width of the biggest of 4 clusters": "W_mean"}


def load(tab, lab_csv):
    rows = {}
    for path in sorted(glob.glob(os.path.join(tab, "*.csv"))):
        if os.path.basename(path).startswith(("f209_shuf",)):
            continue
        for r in csv.DictReader(open(path, encoding="utf-8")):
            d = rows.setdefault(r["task_id"], {})
            for k, v in r.items():
                d.setdefault(k, v)
    L = {r["task_id"]: r for r in csv.DictReader(open(lab_csv, encoding="utf-8"))}
    ids = sorted(t for t in rows if t in L)
    num = lambda s: float(s) if s not in ("", "nan", "None", "inf", "-inf", None) else np.nan
    col = lambda k: np.array([num(rows[t].get(k)) for t in ids])
    d = dict(ids=ids, col=col, hard=np.array([{"robust": 0, "band": -1, "nonrobust": 1}[L[t]["hard_label"]] for t in ids]),
             soft=np.array([1 - float(L[t]["robust_score"]) for t in ids]), W=np.array([1 - float(L[t]["p_band"]) for t in ids]))
    d["strat"] = np.where(d["hard"] == -1, 2, d["hard"]); d["n"] = len(ids)
    d["R8o"] = np.stack([col("R8_off%d" % s) for s in range(OFF)], 1); d["R8no"] = np.stack([col("R8_noop_off%d" % s) for s in range(OFF)], 1)
    d["Wo"] = np.stack([col("km4_wid_big_o%d" % s) for s in range(OFF)], 1)
    d["loglen"] = col("loglen"); d["mom"] = col("af_final_first_rel")
    d["f1"], d["f2"] = col("sent_sp_tr_old_per1k"), col("sent_sp_tr_same_share"); d["f3"] = resid(col("p8_sp1_tr_same_dsur"), d["loglen"])
    d["W_mean"] = d["Wo"].mean(1); d["src"] = np.array([t.startswith("text_") for t in ids], dtype=float)
    return d


def feat(d, name):
    return d[name] if name in d and not callable(d[name]) else d["col"](name)


# ---------------- models ----------------
def fit_lr1(Xtr, ytr, wtr, Xte):
    A, B = H._prep(Xtr, Xte); yb = (ytr >= 0.5).astype(int)
    if yb.sum() < 3:
        yb = (ytr >= np.sort(ytr)[-3]).astype(int)
    X2 = lambda Z: np.vstack([Z, Z]); y2 = np.r_[np.ones(len(ytr)), np.zeros(len(ytr))]
    best, best_ll = CS[2], np.inf
    for C in CS:
        ll = 0.0
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=0).split(A, yb):
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
            m.fit(X2(A[tr]), np.r_[np.ones(len(tr)), np.zeros(len(tr))], sample_weight=np.r_[ytr[tr] * wtr[tr], (1 - ytr[tr]) * wtr[tr]])
            p = np.clip(m.predict_proba(A[va])[:, 1], 1e-4, 1 - 1e-4)
            ll += -(wtr[va] * (ytr[va] * np.log(p) + (1 - ytr[va]) * np.log(1 - p))).sum()
        if ll < best_ll:
            best, best_ll = C, ll
    m = LogisticRegression(penalty="l1", solver="liblinear", C=best, max_iter=2000)
    m.fit(X2(A), y2, sample_weight=np.r_[ytr * wtr, (1 - ytr) * wtr])
    return m.predict_proba(B)[:, 1], best, int((np.abs(m.coef_) > 1e-8).sum())


def fit(model, Xtr, ytr, wtr, Xte):
    if model == "lr1":
        return fit_lr1(Xtr, ytr, wtr, Xte)[0]
    if model == "lr2":
        return H.fit_predict("lr", Xtr, ytr, wtr, Xte, {"C": 1.0})
    if model == "gb2ds":                          # DeepSeek's main model as fitted there (main_model.PARAMS, leaf 20)
        return H.fit_predict("gb", Xtr, ytr, wtr, Xte, {})
    return H.fit_predict("gb", Xtr, ytr, wtr, Xte, {"max_depth": int(model[2]), "min_samples_leaf": 5})


def pca_in_fold(Xtr, Xte, k=10):
    from sklearn.decomposition import PCA
    mu = np.nanmean(Xtr, 0); mu = np.where(np.isfinite(mu), mu, 0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, mu); Xte = np.where(np.isfinite(Xte), Xte, mu)
    sd = Xtr.std(0) + 1e-6; p = PCA(k, random_state=0).fit((Xtr - mu) / sd)
    return p.transform((Xtr - mu) / sd), p.transform((Xte - mu) / sd)


def one_rep(d, designs, model, r, y=None, pca=False):
    """designs: list of X (one per block offset, or one); y: permuted soft target (null runs)"""
    warnings.filterwarnings("ignore")
    y = d["soft"] if y is None else y; W = d["W"]; p = np.zeros(d["n"])
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(designs[0], d["strat"]):
        ps = []
        for X in designs:
            A, B = (pca_in_fold(X[tr], X[te]) if pca else (X[tr], X[te]))
            ps.append(fit(model, A, y[tr], W[tr], B))
        p[te] = np.mean(ps, 0)
    return p


def slim(d):
    """only what one_rep needs: the workers must not receive the feature tables (d['col'] holds all of them)"""
    return {k: d[k] for k in ("soft", "W", "strat", "n")}


def oof(d, jobs):
    """jobs: dict name -> (designs, model, pca); returns name -> mean out-of-fold prediction over reps"""
    keys = list(jobs); reps = d["reps"]; jl = [(k, r) for k in keys for r in range(reps)]; ds = slim(d)
    res = Parallel(n_jobs=H.JOBS)(delayed(one_rep)(ds, jobs[k][0], jobs[k][1], r, None, jobs[k][2]) for k, r in jl)
    out = {k: np.zeros(d["n"]) for k in keys}
    for (k, r), p in zip(jl, res):
        out[k] += p / reps
    return out


def null_runs(d, designs, model, pca, n=20, reps=3):
    """the same model on permuted labels (soft, weight and strata move together): LL of each run"""
    rng = np.random.default_rng(7); lls = []
    for s in range(n):
        pm = rng.permutation(d["n"]); e = dict(d); e["soft"], e["W"], e["strat"], e["hard"] = d["soft"][pm], d["W"][pm], d["strat"][pm], d["hard"][pm]
        ps = Parallel(n_jobs=H.JOBS)(delayed(one_rep)(slim(e), designs, model, r, None, pca) for r in range(reps))
        lls.append(report(e, np.mean(ps, 0))["ll"])
    return lls


def task_ll(d, p):
    return -d["W"] * (d["soft"] * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - d["soft"]) * np.log(np.clip(1 - p, 1e-4, 1)))


def report(d, p, bases=None):
    h = d["hard"]; m = h >= 0; l = task_ll(d, p); n1 = int((h == 1).sum()); k = max(1, int(round(10 / 14 * n1)))
    pn = np.sort(p[h == 1])[::-1]
    r = dict(ll=round(float(l.sum() / d["W"].sum()), 4), auc_nr=round(roc_auc_score(h[m], p[m]), 3),
             auc_nrb=round(roc_auc_score((h != 0).astype(int), p), 3), fp_at_k=int((p[h == 0] >= pn[k - 1]).sum()), k=k)
    bt = np.random.default_rng(0).integers(0, d["n"], (2000, d["n"]))
    for name, pb in (bases or {}).items():
        dl = l - task_ll(d, pb); bs = dl[bt].sum(1) / d["W"][bt].sum(1)
        r["dll_" + name] = round(float(dl.sum() / d["W"].sum()), 4)
        r["ci_" + name] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    return r


def main(tab, lab_csv, out_json, reps="20", parts="table,l1_30,vec"):
    t0 = time.time(); d = load(tab, lab_csv); d["reps"] = int(reps); parts = parts.split(",")
    c = float(np.average(d["soft"], weights=d["W"])); res = {"const_ll": round(float(task_ll(d, np.full(d["n"], c)).sum() / d["W"].sum()), 4),
                                                             "n": d["n"], "nonrobust": int((d["hard"] == 1).sum()), "band": int((d["hard"] == -1).sum())}
    B0 = oof(d, {"length lr2": ([np.c_[d["loglen"]]], "lr2", False), "source + length lr2": ([np.c_[d["src"], d["loglen"]]], "lr2", False)})
    bases = {"const": np.full(d["n"], c), "len": B0["length lr2"], "srclen": B0["source + length lr2"]}
    for k in B0:
        res[k] = report(d, B0[k], {"const": bases["const"]}); print(k, res[k], flush=True)
    if "table" in parts:
        off = lambda names: [np.column_stack([d[n][:, s] if d[n].ndim == 2 else d[n] for n in names]) for s in range(OFF)]
        one_ = lambda names: [np.column_stack([d[n] for n in names])]
        sets = {"R8": off(["R8o"]), "main [R8, moment]": off(["R8o", "mom"]), "cand [R8n, moment]": off(["R8no", "mom"]),
                "cand + W": off(["R8no", "mom", "Wo"]), "cand + f1 f2 f3": off(["R8no", "mom", "f1", "f2", "f3"]),
                "length": one_(["loglen"]), "moment": one_(["mom"]), "moment + length": one_(["mom", "loglen"]),
                "length + problem length": [np.c_[d["loglen"], d["col"]("prompt_tok_log")]], "source": one_(["src"]),
                "main + source": off(["R8o", "mom", "src"]), "moment + source": one_(["mom", "src"])}
        P = oof(d, {f"{s} | {m}": (X, m, False) for s, X in sets.items() for m in MODELS})
        res["table"] = {}
        for k, p in P.items():
            res["table"][k] = r = report(d, p, bases); print("%-38s %s" % (k, r), flush=True)
    if "l1_30" in parts:
        X = np.column_stack([feat(d, c_) for c_ in L1_30.values()])
        res["l1_30_missing"] = {n: c_ for n, c_ in L1_30.items() if not np.isfinite(feat(d, c_)).any()}
        P = oof(d, {f"l1_30 | {m}": ([X], m, False) for m in ("lr1", "lr2", "gb1", "gb2")})
        res["l1_30"] = {k: report(d, p, bases) for k, p in P.items()}
        for k, r in res["l1_30"].items():
            print("%-38s %s" % (k, r), flush=True)
        A, _ = H._prep(X, X); _, C, nz = fit_lr1(X, d["soft"], d["W"], X)
        m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
        m.fit(np.vstack([A, A]), np.r_[np.ones(d["n"]), np.zeros(d["n"])], sample_weight=np.r_[d["soft"] * d["W"], (1 - d["soft"]) * d["W"]])
        res["l1_30_fit_all"] = dict(C=C, nonzero={n: round(float(w), 3) for n, w in zip(L1_30, m.coef_[0]) if abs(w) > 1e-8})
        res["l1_30_null_lr1"] = null_runs(d, [X], "lr1", False); print("l1_30 fit all:", res["l1_30_fit_all"], "null LL", res["l1_30_null_lr1"], flush=True)
    if "vec" in parts:
        V = np.load(os.path.join(tab, "vectors.npz")); vid = list(V["ids"]); ix = [vid.index(t) for t in d["ids"]]
        vs = {"Q-only (prompt mean + sd)": np.c_[V["prompt_mean"], V["prompt_sd"]], "<think> mean + sd": np.c_[V["think_mean"], V["think_sd"]],
              "last prompt token": V["last_prompt"], "</think> token": V["think_end"], "answer part mean": V["after_mean"],
              "last token": V["last_tok"], "four states together": np.c_[V["last_prompt"], V["think_end"], V["after_mean"], V["last_tok"]]}
        P = oof(d, {f"{k} | {m}": ([X[ix]], m, True) for k, X in vs.items() for m in ("lr1", "lr2")})
        res["vec"] = {}
        for k, p in P.items():
            res["vec"][k] = r = report(d, p, bases); print("%-38s %s" % (k, r), flush=True)
        res["vec_null_lr1"] = {k: null_runs(d, [X[ix]], "lr1", True, n=10) for k, X in vs.items() if k in ("Q-only (prompt mean + sd)", "four states together")}
        print("vec null:", res["vec_null_lr1"], flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved", out_json, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
