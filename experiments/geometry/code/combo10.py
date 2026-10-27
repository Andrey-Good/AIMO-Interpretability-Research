"""Exp 10, final check: do the new features (answer timing, the task's own slowest mode) improve the best model, and how many
false alarms do they remove? Out-of-fold, 5-fold x 20; dLL vs boosted stumps on len+R8 with a 95% bootstrap interval.
usage: combo10.py <f209_plus.csv> <f10.csv> <f10c.csv> <out.json> [N_null]"""
import csv, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof, soft_lr_raw
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index("loglen")]; R8 = X[:, names.index("A36_R_w8")]; zone = R8 > 2.19
T = {}
for p in sys.argv[2:4]:
    for r in csv.DictReader(open(p, encoding="utf-8")):
        T.setdefault(r["task_id"], {}).update(r)
col = lambda k: np.array([float(T[t][k]) if T[t][k] not in ("", "nan") else np.nan for t in ids])
FR, FF, SL = col("ffr_res"), col("final_first_rel"), col("own_slow_l1")
imp = lambda x: np.where(np.isnan(x), np.nanmedian(x), x)
fit_st = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
fit_lr = lambda A, y, w: soft_lr_raw(A, y, w)[2]
REPS = 20; thr = np.average(soft, weights=W); m = hard >= 0; risk = zone & m
task_ll = lambda p: -W * (soft * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - soft) * np.log(np.clip(1 - p, 1e-4, 1)))
B = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))


def zone_fix(base, A):
    zi = np.where(zone)[0]; q = np.clip(base[zi], 1e-4, 1 - 1e-4); Z = np.c_[np.log(q / (1 - q)), A[zi]]; P = np.zeros((REPS, len(zi)))
    for r in range(REPS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Z, strat[zi]):
            P[r, te] = fit_lr(Z[tr], soft[zi][tr], W[zi][tr])(Z[te])
    p = base.copy(); p[zi] = P.mean(0); return p


models = {"A  stumps len+R8 (base)": (np.c_[LN, R8], fit_st), "B  stumps len+R8+ffr_res": (np.c_[LN, R8, FR], fit_st),
          "C  stumps len+R8+final_first_rel": (np.c_[LN, R8, FF], fit_st), "D  stumps len+R8+own_slow_l1": (np.c_[LN, R8, SL], fit_st),
          "E  stumps len+R8+ffr_res+own_slow_l1": (np.c_[LN, R8, FR, SL], fit_st),
          "F  logistic len+R8+ffr_res+own_slow_l1": (np.c_[LN, R8, imp(FR), SL], fit_lr)}
P = {k: oof(A, soft, W, strat, f, REPS)[0] for k, (A, f) in models.items()}
P["G  base + zone fix [ffr_res, own_slow_l1]"] = zone_fix(P["A  stumps len+R8 (base)"], np.c_[imp(FR), SL])
P["H  base + zone fix [ffr_res]"] = zone_fix(P["A  stumps len+R8 (base)"], imp(FR)[:, None])
lb = task_ll(P["A  stumps len+R8 (base)"]); out = []
for k, p in P.items():
    l = task_ll(p); d = l - lb; bs = d[B].sum(1) / W[B].sum(1); a = p >= thr
    r = dict(model=k, ll=round(l.sum() / W.sum(), 4), dll=round(d.sum() / W.sum(), 4), ci=[round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)],
             auc=round(roc_auc_score(hard[m], p[m]), 3), auc_zone=round(roc_auc_score(hard[risk], p[risk]), 3),
             TP=int((a & (hard == 1)).sum()), FN=int((~a & (hard == 1)).sum()), FP=int((a & (hard == 0)).sum()), TN=int((~a & (hard == 0)).sum()))
    r["BA"] = round((r["TP"] / (r["TP"] + r["FN"]) + r["TN"] / (r["TN"] + r["FP"])) / 2, 3)
    pn = np.sort(p[hard == 1])[::-1]
    for n in (12, 10, 8):                                   # false alarms when the cut is set to catch n of the 14 nonrobust
        r[f"FP_at_TP{n}"] = int((p[hard == 0] >= pn[n - 1]).sum())
    out.append(r); print(r, flush=True)
# null: the same stumps models with the new columns replaced by shuffled copies
NULL = int(sys.argv[5]) if len(sys.argv) > 5 else 0
rng = np.random.default_rng(1)
for k, cols in (("C", [FF]), ("D", [SL]), ("E", [FR, SL])):
    res = []
    for _ in range(NULL):
        p = oof(np.c_[LN, R8, *[rng.permutation(c) for c in cols]], soft, W, strat, fit_st, REPS)[0]; pn = np.sort(p[hard == 1])[::-1]
        res.append((task_ll(p).sum() / W.sum(), roc_auc_score(hard[m], p[m]), roc_auc_score(hard[risk], p[risk]),
                    int((p[hard == 0] >= pn[9]).sum()), int((p[hard == 0] >= pn[7]).sum())))
    if NULL:
        res = np.array(res); real = next(r for r in out if r["model"].startswith(k + " "))
        nl = dict(model=real["model"], null_ll_median=round(float(np.median(res[:, 0])), 4), p_ll=round(float((res[:, 0] <= real["ll"]).mean()), 3),
                  null_auc_median=round(float(np.median(res[:, 1])), 3), p_auc=round(float((res[:, 1] >= real["auc"]).mean()), 3),
                  null_auc_zone_median=round(float(np.median(res[:, 2])), 3), p_auc_zone=round(float((res[:, 2] >= real["auc_zone"]).mean()), 3),
                  null_FP_at_TP10_median=float(np.median(res[:, 3])), p_FP10=round(float((res[:, 3] <= real["FP_at_TP10"]).mean()), 3),
                  null_FP_at_TP8_median=float(np.median(res[:, 4])), p_FP8=round(float((res[:, 4] <= real["FP_at_TP8"]).mean()), 3))
        out.append(nl); print(nl, flush=True)
json.dump(out, open(sys.argv[4], "w"), indent=1)
