"""Exp 18: the DeepSeek main model, the candidates and the main checks on another model's labels (Qwen3.5-4B first).
Feature definitions: lastlayer/feats_other.py (same code paths as for DeepSeek). Same protocol as exp 11-17: depth-2 boosting
(main_model.PARAMS), soft target as two weighted copies, 8 block-offset models averaged, 5-fold CV x 20 stratified by r/band/nr.
Three parts:
  A  within the other model: CV on its own 207 tasks; the rows of the main table + pairs [R8, f] / [R8, moment, f] + singles.
  B  transfer: models fitted on all 209 DeepSeek tasks, applied to the other model unchanged; raw inputs and per-model
     normal scores (rank -> normal quantile inside each model, no labels), because R8 has a different scale per model.
  C  pooled: DeepSeek + other model in one dataset (per-model normal scores; optional model flag), folds grouped by task
     (the same problem never sits in train and test), out-of-fold metrics per model.
Zone = R8 above the same quantile as DeepSeek's 2.19. 'caught k' = k = round(10/14 x number of nonrobust).
usage: eval18.py <other_feats.csv> <labels-other.csv> <out.json> [reps=20]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from eval16 import resid
from joblib import Parallel, delayed
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

OFF = 8


def deepseek():
    B = H.base(); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B); G = H.read_feats(os.path.join(H.TAB, "f16.csv"), B)
    S = H.read_feats(os.path.join(H.TAB, "f14_sent.csv"), B); L = H.read_feats(os.path.join(H.TAB, "f14_L36.csv"), B)
    F = H.read_feats(os.path.join(H.TAB, "f209_plus.csv"), B)
    d = dict(ids=list(B["ids"]), hard=B["hard"], soft=B["soft"], W=B["W"], mom=B["moment"], loglen=B["loglen"],
             R8=np.stack([R["R8_off%d" % s] for s in range(OFF)], 1), R8n=np.stack([R["R8_noop_off%d" % s] for s in range(OFF)], 1),
             Wd=np.stack([G["km4_wid_big_o%d" % s] for s in range(OFF)], 1),
             f1=S["sent_sp_tr_old_per1k"], f2=S["sent_sp_tr_same_share"], f3raw=L["p8_sp1_tr_same_dsur"])
    for w in (4, 16, 32, 64):
        d["R%d" % w] = F["A36_R_w%d" % w]
    return fin(d)


def other(feats_csv, labels_csv):
    rows = {r["task_id"]: r for r in csv.DictReader(open(feats_csv, encoding="utf-8"))}
    lab = {r["task_id"]: r for r in csv.DictReader(open(labels_csv, encoding="utf-8"))}
    ids = sorted(t for t in rows if t in lab)
    num = lambda s: float(s) if s not in ("", "nan", "None") else np.nan
    col = lambda k: np.array([num(rows[t][k]) for t in ids])
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[lab[t]["hard_label"]] for t in ids])
    d = dict(ids=ids, hard=hard, soft=np.array([1 - float(lab[t]["robust_score"]) for t in ids]),
             W=np.array([1 - float(lab[t]["p_band"]) for t in ids]), mom=col("moment"), loglen=col("loglen"),
             R8=np.stack([col("R8_off%d" % s) for s in range(OFF)], 1), R8n=np.stack([col("R8_noop_off%d" % s) for s in range(OFF)], 1),
             Wd=np.stack([col("km4_wid_big_o%d" % s) for s in range(OFF)], 1),
             f1=col("sent_sp_tr_old_per1k"), f2=col("sent_sp_tr_same_share"), f3raw=col("p8_sp1_tr_same_dsur"))
    for w in (4, 16, 32, 64):
        d["R%d" % w] = col("R%d" % w)
    return fin(d)


def fin(d):
    d["f3"] = resid(d["f3raw"], d["loglen"]); d["strat"] = np.where(d["hard"] == -1, 2, d["hard"])
    d["n"] = len(d["ids"]); d["thr"] = float(np.average(d["soft"], weights=d["W"]))
    return d


def nscore(x):
    """rank -> normal quantile inside one model; nan stays nan"""
    out = np.full(x.shape, np.nan); ok = np.isfinite(x)
    out[ok] = norm.ppf((rankdata(x[ok]) - 0.5) / ok.sum())
    return out


def standardised(d):
    """per-model normal scores of every input except the moment (already a share of the think part)"""
    e = dict(d)
    for k in ("R8", "R8n", "Wd"):
        e[k] = np.stack([nscore(d[k][:, s]) for s in range(OFF)], 1)
    for k in ("f1", "f2", "f3", "loglen"):
        e[k] = nscore(d[k])
    return e


# ---------------- designs: name -> list of 8 column lists (one per offset) ----------------
def cols(d, names, s):
    out = []
    for x in names:
        v = d[x]
        out.append(v[:, s] if v.ndim == 2 else v)
    return np.column_stack(out)


TABLE = {"R8": ["R8"], "main [R8, moment]": ["R8", "mom"], "cand [R8n, moment]": ["R8n", "mom"],
         "cand + W": ["R8n", "mom", "Wd"], "cand + f1 f2 f3": ["R8n", "mom", "f1", "f2", "f3"], "length": ["loglen"]}
EXTRA = ["R8n", "Wd", "f1", "f2", "f3", "loglen"]


def fitp(Xtr, ytr, wtr, Xte, kw=None):
    return H.fit_predict("gb", Xtr, ytr, wtr, Xte, kw or {})


def _rep(d, names, r, grouped=False):
    warnings.filterwarnings("ignore")
    p = np.zeros(d["n"])
    sp = (StratifiedGroupKFold(5, shuffle=True, random_state=r).split(d["R8"], d["strat"], d["group"]) if grouped
          else StratifiedKFold(5, shuffle=True, random_state=r).split(d["R8"], d["strat"]))
    for tr, te in sp:
        p[te] = np.mean([fitp(cols(d, names, s)[tr], d["soft"][tr], d["W"][tr], cols(d, names, s)[te]) for s in range(OFF)], 0)
    return p


def oof(d, sets, reps, grouped=False):
    keys = list(sets); jl = [(k, r) for k in keys for r in range(reps)]
    res = Parallel(n_jobs=H.JOBS)(delayed(_rep)(d, sets[k], r, grouped) for k, r in jl)
    out = {k: np.zeros(d["n"]) for k in keys}
    for (k, r), p in zip(jl, res):
        out[k] += p / reps
    return out


def task_ll(d, p):
    return -d["W"] * (d["soft"] * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - d["soft"]) * np.log(np.clip(1 - p, 1e-4, 1)))


def report(d, p, p_base=None, zone_q=None):
    h = d["hard"]; m = h >= 0; l = task_ll(d, p); n1 = int((h == 1).sum()); k = max(1, int(round(10 / 14 * n1)))
    pn = np.sort(p[h == 1])[::-1]; r8 = d["R8"][:, 0]
    r = dict(ll=round(l.sum() / d["W"].sum(), 4), auc=round(roc_auc_score(h[m], p[m]), 3),
             auc_nr_band=round(roc_auc_score((h != 0).astype(int), p), 3), caught_k=k, FP_at_k=int((p[h == 0] >= pn[k - 1]).sum()))
    if zone_q is not None:
        z = m & (r8 > np.quantile(r8, zone_q))
        r["auc_zone"] = round(roc_auc_score(h[z], p[z]), 3) if len(set(h[z])) == 2 else None
    if p_base is not None:
        dl = l - task_ll(d, p_base); bt = np.random.default_rng(0).integers(0, d["n"], (2000, d["n"]))
        bs = dl[bt].sum(1) / d["W"][bt].sum(1)
        r["dll"] = round(dl.sum() / d["W"].sum(), 4); r["ci"] = [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
    return r


def const_ll(d):
    c = d["thr"]
    return round(float(-(d["W"] * (d["soft"] * np.log(c) + (1 - d["soft"]) * np.log(1 - c))).sum() / d["W"].sum()), 4)


def single(d, f, zone_q):
    h = d["hard"]; m = (h >= 0) & np.isfinite(f); z = m & (d["R8"][:, 0] > np.quantile(d["R8"][:, 0], zone_q))
    a = lambda mm: round(roc_auc_score(h[mm], f[mm]), 3) if len(set(h[mm])) == 2 else None
    ok = np.isfinite(f)
    return dict(auc=a(m), auc_zone=a(z), rho_len=round(float(spearmanr(f[ok], d["loglen"][ok]).statistic), 2),
                rho_R8=round(float(spearmanr(f[ok], d["R8"][ok, 0]).statistic), 2))


def fit_all_predict(dtr, dte, names):
    return np.mean([fitp(cols(dtr, names, s), dtr["soft"], dtr["W"], cols(dte, names, s)) for s in range(OFF)], 0)


def pool(a, b, flag=False):
    c = {}
    for k in ("hard", "soft", "W", "mom", "loglen", "R8", "R8n", "Wd", "f1", "f2", "f3"):
        c[k] = np.concatenate([a[k], b[k]])
    c["ids"] = a["ids"] + b["ids"]; c["model"] = np.r_[np.zeros(a["n"]), np.ones(b["n"])]
    gid = {t: i for i, t in enumerate(sorted(set(c["ids"])))}; c["group"] = np.array([gid[t] for t in c["ids"]])
    c["strat"] = np.where(c["hard"] == -1, 2, c["hard"]) + 3 * c["model"].astype(int); c["n"] = len(c["ids"])
    return c


def part(c, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == c["n"] else v) for k, v in c.items()} | {
        "ids": [c["ids"][i] for i in idx], "n": len(idx), "thr": float(np.average(c["soft"][idx], weights=c["W"][idx]))}


def main(feats_csv, labels_csv, out_json, reps="20"):
    reps = int(reps); t0 = time.time(); D = deepseek(); Q = other(feats_csv, labels_csv)
    zq = float((D["R8"][:, 0] <= H.ZONE).mean())
    res = dict(n_other=Q["n"], other_counts={k: int((Q["hard"] == v).sum()) for k, v in (("robust", 0), ("nonrobust", 1), ("band", -1))},
               const_ll_other=const_ll(Q), const_ll_deepseek=const_ll(D), zone_quantile=round(zq, 3),
               moment_nan_other=int(np.isnan(Q["mom"]).sum()))
    print(json.dumps(res), flush=True)
    # ---- singles (both models, same definitions)
    res["singles"] = {}
    for nm, f in [("R8", lambda d: d["R8"][:, 0]), ("R8n", lambda d: d["R8n"][:, 0]), ("R4", lambda d: d["R4"]), ("R16", lambda d: d["R16"]),
                  ("R32", lambda d: d["R32"]), ("R64", lambda d: d["R64"]), ("moment", lambda d: d["mom"]), ("W", lambda d: d["Wd"][:, 0]),
                  ("f1", lambda d: d["f1"]), ("f2", lambda d: d["f2"]), ("f3", lambda d: d["f3"]), ("length", lambda d: d["loglen"])]:
        res["singles"][nm] = dict(deepseek=single(D, f(D), zq), other=single(Q, f(Q), zq))
        print("single %-7s deepseek %s | other %s" % (nm, res["singles"][nm]["deepseek"], res["singles"][nm]["other"]), flush=True)
    # ---- A: within the other model
    sets = dict(TABLE)
    for f in EXTRA:
        sets["R8 + " + f] = ["R8", f]; sets["R8 + moment + " + f] = ["R8", "mom", f]
    sets["R8 + moment + f1 f2 f3"] = ["R8", "mom", "f1", "f2", "f3"]
    P = oof(Q, sets, reps); res["A_within_other"] = {}
    for k in sets:
        base = P["R8"] if k in ("R8 + R8n", "R8 + Wd", "R8 + f1", "R8 + f2", "R8 + f3", "R8 + loglen", "main [R8, moment]") else \
            (P["main [R8, moment]"] if k.startswith("R8 + moment +") or k.startswith("cand") else None)
        res["A_within_other"][k] = r = report(Q, P[k], base, zq)
        print("A %-28s %s" % (k, r), flush=True)
    np.save(out_json.replace(".json", "_A_oof.npy"), np.stack([P[k] for k in sets]))
    # ---- B: transfer DeepSeek -> other, fitted on all 209
    res["B_transfer"] = {}
    for tag, dd, qq in (("raw", D, Q), ("normal scores", standardised(D), standardised(Q))):
        for k in ("R8", "main [R8, moment]", "cand [R8n, moment]", "cand + W", "cand + f1 f2 f3"):
            p = fit_all_predict(dd, qq, TABLE[k]); r = report(Q, p, None, zq)
            r["mean_p"] = round(float(p.mean()), 3)
            res["B_transfer"]["%s | %s" % (tag, k)] = r; print("B %-14s %-20s %s" % (tag, k, r), flush=True)
    # ---- C: pooled, per-model normal scores, folds grouped by task
    res["C_pooled"] = {}
    DS, QS = standardised(D), standardised(Q)
    for flag in (False, True):
        c = pool(DS, QS)
        st = {k: TABLE[k] + (["model"] if flag else []) for k in ("R8", "main [R8, moment]", "cand [R8n, moment]", "cand + W", "cand + f1 f2 f3")}
        PC = oof(c, st, reps, grouped=True)
        for k in st:
            for mi, (nm, d0) in enumerate((("deepseek", D), ("other", Q))):
                idx = np.where(c["model"] == mi)[0]; dsub = part(c, idx)
                r = report(dsub, PC[k][idx], None, zq); res["C_pooled"]["%s%s | %s" % (k, " + model flag" if flag else "", nm)] = r
                print("C %-34s %-8s %s" % (k + (" +flag" if flag else ""), nm, r), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved", out_json, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
