"""Exp 12-15 shared evaluation against the main model (depth-2 boosting on [R8, moment], main_model.PARAMS).
Same targets and folds as main_model.fit_cmd: soft targets as two weighted copies, 5-fold CV x reps, stratified by r/band/nr.
- single(): the feature alone (AUC, AUC in the risk zone R8 > 2.19, rank correlation with length / R8 / moment, AUC after length).
- screen(): fast pass (reps=5) for every feature of a block, [R8, moment, f]; family-wise null = rows of the whole block
  permuted jointly, max over the block of the improvement -> p_family for each feature.
- confirm(): full pass (reps=20) + bootstrap CI of dLL vs the main model + shuffled copies of the feature.
Models: gb (boosting, any depth), tree (one tree), lr (L2 logistic regression), mlp (1 hidden layer, dropout, 10 seeds).
usage: harness12.py check     (reproduces the main model numbers and times one fit)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, rankdata
from joblib import Parallel, delayed

TAB = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab")
GEOM = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom")
LOGITS = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20")
PARAMS = dict(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
ZONE = 2.19
JOBS = int(os.environ.get("JOBS", "11"))
_CACHE = {}


def base():
    """labels, R8, moment and length of the 209 tasks, in the order of f209_plus.csv (as main_model.fit_cmd)"""
    if "B" in _CACHE:
        return _CACHE["B"]
    import eval_geom as E
    L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X0 = E.load(os.path.join(TAB, "f209_plus.csv"), L)
    hard, soft, W, _ = E.targets(ids, L)
    F = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(TAB, "f10.csv"), encoding="utf-8"))}
    mo = np.array([float(F[t]["final_first_rel"]) if F[t]["final_first_rel"] not in ("", "nan") else np.nan for t in ids])
    idx = {r["task_id"]: r["i"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    B = dict(ids=ids, i=np.array([idx[t] for t in ids]), hard=hard, soft=soft, W=W, strat=np.where(hard == -1, 2, hard),
             R8=X0[:, names.index("A36_R_w8")], moment=mo, loglen=X0[:, names.index("loglen")],
             thr=float(np.average(soft, weights=W)))
    B["X"] = np.c_[B["R8"], B["moment"]]
    _CACHE["B"] = B
    return B


def read_feats(path, B=None):
    """csv with task_id + feature columns -> dict name -> array aligned to base() ids (nan where missing)"""
    B = B or base()
    rows = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    names = [k for k in next(iter(rows.values())) if k not in ("task_id", "i")]
    num = lambda s: float(s) if s not in ("", "nan", "None") else np.nan
    return {k: np.array([num(rows[t][k]) if t in rows else np.nan for t in B["ids"]]) for k in names}


# ---------------- models ----------------
def _dup(X, y, w):
    return np.vstack([X, X]), np.r_[np.ones(len(X)), np.zeros(len(X))], np.r_[y * w, (1 - y) * w]


def _prep(Xtr, Xte):
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import QuantileTransformer
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(Xtr)
    qt = QuantileTransformer(n_quantiles=min(100, len(Xtr)), output_distribution="normal").fit(imp.transform(Xtr))
    f = lambda A: np.clip(qt.transform(imp.transform(A)), -4, 4)
    return f(Xtr), f(Xte)


def _mlp(Xtr, ytr, wtr, Xte, hidden=8, dropout=0.3, wd=1e-2, epochs=300, seeds=10):
    import torch
    torch.set_num_threads(1)
    A, b = _prep(Xtr, Xte)
    A = torch.tensor(A, dtype=torch.float32); b = torch.tensor(b, dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.float32); w = torch.tensor(wtr / wtr.mean(), dtype=torch.float32)
    out = np.zeros(len(Xte))
    for s in range(seeds):
        torch.manual_seed(s)
        net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad()
            z = net(A)[:, 0]
            loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")).mean()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            out += torch.sigmoid(net(b)[:, 0]).numpy() / seeds
    return out


def fit_predict(model, Xtr, ytr, wtr, Xte, kw):
    if model == "gb":
        m = HistGradientBoostingClassifier(**{**PARAMS, **kw})
        m.fit(*_dup(Xtr, ytr, wtr)[:2], sample_weight=_dup(Xtr, ytr, wtr)[2])
        return m.predict_proba(Xte)[:, 1]
    if model == "tree":
        from sklearn.tree import DecisionTreeClassifier
        m = DecisionTreeClassifier(max_depth=kw.get("max_depth", 2), min_samples_leaf=kw.get("min_samples_leaf", 20), random_state=0)
        X2, y2, w2 = _dup(Xtr, ytr, wtr)
        m.fit(X2, y2, sample_weight=w2)
        return m.predict_proba(Xte)[:, 1]
    if model == "lr":
        from sklearn.linear_model import LogisticRegression
        A, b = _prep(Xtr, Xte)
        if kw.get("inter"):
            pr = lambda Z: np.c_[Z, np.stack([Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i + 1, Z.shape[1])], 1)] if Z.shape[1] > 1 else Z
            A, b = pr(A), pr(b)
        X2, y2, w2 = _dup(A, ytr, wtr)
        m = LogisticRegression(C=kw.get("C", 1.0), max_iter=2000).fit(X2, y2, sample_weight=w2)
        return m.predict_proba(b)[:, 1]
    if model == "mlp":
        return _mlp(Xtr, ytr, wtr, Xte, **kw)
    raise ValueError(model)


def _one_rep(model, X, soft, W, strat, r, kw):
    warnings.filterwarnings("ignore")
    p = np.zeros(len(soft))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, strat):
        p[te] = fit_predict(model, X[tr], soft[tr], W[tr], X[te], kw)
    return p


def oof_many(Xs, model="gb", reps=20, kw=None, jobs=JOBS):
    """list of design matrices -> list of out-of-fold predictions (mean over reps), all on the same folds"""
    B = base(); kw = kw or {}
    jl = [(k, r) for k in range(len(Xs)) for r in range(reps)]
    res = Parallel(n_jobs=jobs)(delayed(_one_rep)(model, Xs[k], B["soft"], B["W"], B["strat"], r, kw) for k, r in jl)
    out = [np.zeros(len(B["soft"])) for _ in Xs]
    for (k, r), p in zip(jl, res):
        out[k] += p / reps
    return out


def oof(X, model="gb", reps=20, kw=None, jobs=JOBS):
    return oof_many([X], model, reps, kw, jobs)[0]


def main_oof(reps):
    """the main model's own out-of-fold prediction on these folds (cached on disk)"""
    path = os.path.join(TAB, "main_oof_reps%d.npy" % reps)
    if os.path.exists(path):
        return np.load(path)
    p = oof(base()["X"], "gb", reps); np.save(path, p)
    return p


def main_oof_ens(reps, r8="R8_noop"):
    """the main model: mean of the 8 block-border-offset models, out of fold (cached). Since 29.10 (exp 24) R8 without math
    operators (R8_noop_off0..7 of f12b); r8="R8" gives the main model of 28.10 (all tokens, R8_off0..7)"""
    path = os.path.join(TAB, "main_oof_ens_reps%d.npy" % reps if r8 == "R8" else "main_oof_ens_%s_reps%d.npy" % (r8, reps))
    if os.path.exists(path):
        return np.load(path)
    B = base(); R = read_feats(os.path.join(TAB, "f12b.csv"), B)
    p = np.mean(oof_many([np.c_[R["%s_off%d" % (r8, s)], B["moment"]] for s in range(8)], "gb", reps), 0); np.save(path, p)
    return p


# ---------------- metrics ----------------
def task_ll(p):
    B = base(); W, s = B["W"], B["soft"]
    return -W * (s * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - s) * np.log(np.clip(1 - p, 1e-4, 1)))


_BOOT = np.random.default_rng(0).integers(0, 209, (2000, 209))


def report(p, p_base=None):
    B = base(); hard, W = B["hard"], B["W"]; m = hard >= 0; zone = B["R8"] > ZONE
    l = task_ll(p); a = p >= B["thr"]; pn = np.sort(p[hard == 1])[::-1]
    r = dict(ll=round(l.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], p[m]), 3),
             auc_zone=round(roc_auc_score(hard[zone & m], p[zone & m]), 3),
             TP=int((a & (hard == 1)).sum()), FP=int((a & (hard == 0)).sum()), FP_at_TP10=int((p[hard == 0] >= pn[9]).sum()))
    if p_base is not None:
        d = l - task_ll(p_base); bs = d[_BOOT].sum(1) / W[_BOOT].sum(1)
        r["dll"] = round(d.sum() / W.sum(), 4); r["ci"] = [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
    return r


def _auc(y, x):
    ok = ~np.isnan(x)
    if ok.sum() < 5 or len(set(y[ok])) < 2:
        return np.nan
    return roc_auc_score(y[ok], x[ok])


def single(f):
    """the feature alone; AUC > 0.5 means larger values = more nonrobust"""
    B = base(); h = B["hard"]; m = h >= 0; z = m & (B["R8"] > ZONE); ok = ~np.isnan(f)
    rho = lambda a: float(spearmanr(f[ok], a[ok], nan_policy="omit").statistic) if ok.sum() > 5 and np.nanstd(f) > 0 else np.nan
    # length-controlled: residual of rank(f) on rank(loglen)
    res = np.full(len(f), np.nan)
    if ok.sum() > 5 and np.nanstd(f) > 0:
        rf, rl = rankdata(f[ok]), rankdata(B["loglen"][ok]); c = np.polyfit(rl, rf, 1); res[ok] = rf - np.polyval(c, rl)
    return dict(auc=round(_auc(h[m], f[m]), 3), auc_zone=round(_auc(h[z], f[z]), 3), auc_len_removed=round(_auc(h[m], res[m]), 3),
                rho_len=round(rho(B["loglen"]), 2), rho_R8=round(rho(B["R8"]), 2), rho_moment=round(rho(B["moment"]), 2),
                n_nan=int((~ok).sum()))


def screen(F, reps=5, n_perm=30, mode="add", model="gb", kw=None, seed=0, log=print):
    """F: dict name -> array. mode 'add': [R8, moment, f]; 'replace': [f, moment] (for R8 variants).
    Returns dict name -> single stats + fast dLL / FP@TP10 / auc_zone + p_family (max-over-block permutation null)."""
    B = base(); names = list(F); t0 = time.time()
    design = (lambda f: np.c_[B["X"], f]) if mode == "add" else (lambda f: np.c_[f, B["moment"]])
    pb = main_oof(reps) if model == "gb" and not kw else oof(B["X"], model, reps, kw)
    lb = task_ll(pb); Wsum = B["W"].sum()
    P = oof_many([design(F[k]) for k in names], model, reps, kw)
    out = {}
    for k, p in zip(names, P):
        out[k] = dict(single(F[k]), **{"fast_" + a: b for a, b in report(p, pb).items() if a != "ci"})
    gain = np.array([(lb.sum() - task_ll(p).sum()) / Wsum for p in P])
    log("screen %d features: %.0fs" % (len(names), time.time() - t0))
    if n_perm:
        rng = np.random.default_rng(seed); mx = []
        for j in range(n_perm):
            t1 = time.time(); perm = rng.permutation(len(B["ids"]))
            Pp = oof_many([design(F[k][perm]) for k in names], model, reps, kw)
            mx.append(max((lb.sum() - task_ll(p).sum()) / Wsum for p in Pp))
            if j == 0:
                log("  null permutation: %.0fs each, %d of them" % (time.time() - t1, n_perm))
        mx = np.array(mx)
        for k, g in zip(names, gain):
            out[k]["fast_gain"] = round(float(g), 4)
            out[k]["p_family"] = round(float((1 + (mx >= g).sum()) / (1 + len(mx))), 3)
        out["_null_max_gain"] = dict(median=round(float(np.median(mx)), 4), p95=round(float(np.percentile(mx, 95)), 4), n=len(mx))
    return out


def confirm(f, name="", reps=20, n_shuffle=100, mode="add", model="gb", kw=None, seed=1, log=print):
    """full pass for one feature (or a matrix of features) + shuffled copies (rows of f permuted, whole CV redone)"""
    B = base(); t0 = time.time()
    f = f.reshape(len(B["ids"]), -1)
    design = (lambda g: np.c_[B["X"], g]) if mode == "add" else (lambda g: np.c_[g, B["moment"]])
    pb = main_oof(reps)
    p = oof(design(f), model, reps, kw); r = report(p, pb)
    if n_shuffle:
        rng = np.random.default_rng(seed)
        Ps = oof_many([design(f[rng.permutation(len(f))]) for _ in range(n_shuffle)], model, reps, kw)
        S = [report(q, pb) for q in Ps]
        for key, better in (("ll", -1), ("auc_zone", 1), ("FP_at_TP10", -1)):
            v = np.array([s[key] for s in S])
            r["shuf_" + key] = round(float(np.median(v)), 4)
            r["p_" + key] = round(float((1 + (better * v >= better * r[key]).sum()) / (1 + len(v))), 3)
    log("confirm %s: %s  (%.0fs)" % (name, r, time.time() - t0))
    return r, p


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    B = base(); t0 = time.time()
    fit_predict("gb", B["X"][:167], B["soft"][:167], B["W"][:167], B["X"][167:], {})
    print("one fit %.3fs" % (time.time() - t0))
    t0 = time.time(); p = oof(B["X"], "gb", 20)
    print("main model reps=20: %s (%.0fs)" % (report(p), time.time() - t0))
    np.save(os.path.join(TAB, "main_oof_reps20.npy"), p)
    p5 = oof(B["X"], "gb", 5); np.save(os.path.join(TAB, "main_oof_reps5.npy"), p5)
    print("main model reps=5: %s" % report(p5))
