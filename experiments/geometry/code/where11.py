"""Exp 11: where does the answer moment (final_first_rel: first appearance of the final answer in <think>) change the len+R8
forecast, and which model shape uses the pair R8 + answer moment best.
- models (out of fold, 5-fold x 20, same folds): stumps, boosting of depth 2/3, one small tree, logistic; with and without length;
  control: depth 2 without the answer moment (is the gain from depth itself?)
- where the log-loss gain comes from: risk zone nonrobust / band / robust, outside the zone
- which tasks move: at the standard threshold and at the cut that catches 10 of the 14 nonrobust
- null: the answer moment replaced by shuffled copies, whole pipeline
usage: where11.py <f209_plus.csv> <f10.csv> <out_dir> [N_null]"""
import csv, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import oof, soft_lr_raw
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score

L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index("loglen")]; R8 = X[:, names.index("A36_R_w8")]; zone = R8 > 2.19
F10 = {r["task_id"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
FF = np.array([float(F10[t]["final_first_rel"]) if F10[t]["final_first_rel"] not in ("", "nan") else np.nan for t in ids])
imp = lambda x: np.where(np.isnan(x), np.nanmedian(x), x)
OUT = sys.argv[3]; NULL = int(sys.argv[4]) if len(sys.argv) > 4 else 0
REPS = 20; thr = np.average(soft, weights=W); m = hard >= 0; risk = zone & m
task_ll = lambda p: -W * (soft * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - soft) * np.log(np.clip(1 - p, 1e-4, 1)))
B = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))


def twice(fitm):
    """soft target as two weighted copies of every task, as in r8_anatomy.stumps"""
    def fit(A, y, w):
        mdl = fitm().fit(np.vstack([A, A]), np.r_[np.ones(len(A)), np.zeros(len(A))], sample_weight=np.r_[y * w, (1 - y) * w])
        return lambda Bx: mdl.predict_proba(Bx)[:, 1]
    return fit


boost = lambda d: twice(lambda: HistGradientBoostingClassifier(max_depth=d, max_iter=80, learning_rate=0.05, min_samples_leaf=20,
                                                               l2_regularization=1.0, random_state=0))
tree = lambda d: twice(lambda: DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=0))   # 20 rows = 10 tasks
fit_lr = lambda A, y, w: soft_lr_raw(A, y, w)[2]
FFi = imp(FF)
MODELS = {
    "base: stumps [len, R8]": (lambda f: np.c_[LN, R8], boost(1), False),
    "control: depth-2 boosting [len, R8]": (lambda f: np.c_[LN, R8], boost(2), False),
    "stumps [len, R8, moment]": (lambda f: np.c_[LN, R8, f], boost(1), True),
    "depth-2 boosting [len, R8, moment]": (lambda f: np.c_[LN, R8, f], boost(2), True),
    "depth-3 boosting [len, R8, moment]": (lambda f: np.c_[LN, R8, f], boost(3), True),
    "one tree depth 2 [len, R8, moment]": (lambda f: np.c_[LN, R8, imp(f)], tree(2), True),
    "one tree depth 3 [len, R8, moment]": (lambda f: np.c_[LN, R8, imp(f)], tree(3), True),
    "stumps [R8, moment]": (lambda f: np.c_[R8, f], boost(1), True),
    "depth-2 boosting [R8, moment]": (lambda f: np.c_[R8, f], boost(2), True),
    "logistic [len, R8, moment]": (lambda f: np.c_[LN, R8, imp(f)], fit_lr, True),
}


def score(p, lb=None):
    l = task_ll(p); pn = np.sort(p[hard == 1])[::-1]; a = p >= thr
    r = dict(ll=round(l.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], p[m]), 3), auc_zone=round(roc_auc_score(hard[risk], p[risk]), 3),
             TP=int((a & (hard == 1)).sum()), FP=int((a & (hard == 0)).sum()),
             **{f"FP_at_TP{n}": int((p[hard == 0] >= pn[n - 1]).sum()) for n in (12, 10, 8)})
    if lb is not None:
        d = l - lb; bs = d[B].sum(1) / W[B].sum(1)
        r["dll"] = round(d.sum() / W.sum(), 4); r["ci"] = [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
    return r


P = {k: oof(mk(FF), soft, W, strat, fn, REPS)[0] for k, (mk, fn, _) in MODELS.items()}
lb = task_ll(P["base: stumps [len, R8]"]); res = {k: score(p, lb) for k, p in P.items()}
for k, r in res.items():
    print("%-40s" % k, r, flush=True)

# where the log-loss gain comes from
groups = {"zone nonrobust": zone & (hard == 1), "zone band": zone & (hard == -1), "zone robust": zone & (hard == 0),
          "outside zone": ~zone}
decomp = {}
for k in ("stumps [len, R8, moment]", "depth-2 boosting [len, R8, moment]", "one tree depth 2 [len, R8, moment]"):
    d = task_ll(P[k]) - lb
    decomp[k] = {g: dict(n=int(s.sum()), dll_share=round(d[s].sum() / W.sum(), 4), better=int((d[s] < -1e-4).sum()), worse=int((d[s] > 1e-4).sum()))
                 for g, s in groups.items()}
print(json.dumps(decomp, indent=1), flush=True)


def alarms(p, how):
    if how == "thr":
        return p >= thr
    pn = np.sort(p[hard == 1])[::-1]; return p >= pn[9]          # cut that catches 10 of the 14 nonrobust


moves = {}
for k in ("stumps [len, R8, moment]", "depth-2 boosting [len, R8, moment]", "one tree depth 2 [len, R8, moment]"):
    moves[k] = {}
    for how in ("thr", "catch10"):
        a0, a1 = alarms(P["base: stumps [len, R8]"], how), alarms(P[k], how); mv = {}
        for nm, lab in (("robust", 0), ("band", -1), ("nonrobust", 1)):
            for zn, zs in (("zone", zone), ("outside", ~zone)):
                s = (hard == lab) & zs
                mv[f"{nm}_{zn}"] = dict(n=int(s.sum()), alarm_before=int((a0 & s).sum()), alarm_after=int((a1 & s).sum()),
                                        removed=int((a0 & ~a1 & s).sum()), added=int((~a0 & a1 & s).sum()))
        moves[k][how] = mv
print(json.dumps(moves, indent=1), flush=True)

# shuffled answer moment: is the gain/reordering more than a random third column gives?
nulls = {}
if NULL:
    rng = np.random.default_rng(1)
    for k in ("stumps [len, R8, moment]", "depth-2 boosting [len, R8, moment]", "one tree depth 2 [len, R8, moment]", "depth-2 boosting [R8, moment]"):
        mk, fn, _ = MODELS[k]; rr = []
        for _ in range(NULL):
            p = oof(mk(rng.permutation(FF)), soft, W, strat, fn, REPS)[0]; s = score(p)
            rr.append((s["ll"], s["auc_zone"], s["FP_at_TP10"], s["FP_at_TP8"]))
        rr = np.array(rr); r = res[k]
        nulls[k] = dict(null_ll_median=round(float(np.median(rr[:, 0])), 4), p_ll=round(float((rr[:, 0] <= r["ll"]).mean()), 3),
                        null_auc_zone_median=round(float(np.median(rr[:, 1])), 3), p_auc_zone=round(float((rr[:, 1] >= r["auc_zone"]).mean()), 3),
                        null_FP10_median=float(np.median(rr[:, 2])), p_FP10=round(float((rr[:, 2] <= r["FP_at_TP10"]).mean()), 3),
                        null_FP8_median=float(np.median(rr[:, 3])), p_FP8=round(float((rr[:, 3] <= r["FP_at_TP8"]).mean()), 3))
        print(k, nulls[k], flush=True)

# per-task table for the risk zone and for every task that changed side at the standard threshold
rows = []
k1, k2 = "stumps [len, R8, moment]", "depth-2 boosting [len, R8, moment]"
for i, t in enumerate(ids):
    ch = (P["base: stumps [len, R8]"][i] >= thr) != (P[k2][i] >= thr)
    if zone[i] or ch:
        rows.append(dict(task=t, label={1: "nonrobust", 0: "robust", -1: "band"}[hard[i]], zone=bool(zone[i]), R8=round(float(R8[i]), 3),
                         tokens=int(round(np.exp(LN[i]))), moment=None if np.isnan(FF[i]) else round(float(FF[i]), 3),
                         p_base=round(float(P["base: stumps [len, R8]"][i]), 3), p_stumps_moment=round(float(P[k1][i]), 3),
                         p_depth2_moment=round(float(P[k2][i]), 3)))
# the depth-2 tree on all tasks, to read the rule
mk, fn, _ = MODELS["one tree depth 2 [len, R8, moment]"]
A = mk(FF); dt = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=0).fit(
    np.vstack([A, A]), np.r_[np.ones(len(A)), np.zeros(len(A))], sample_weight=np.r_[soft * W, (1 - soft) * W])
from sklearn.tree import export_text
rule = export_text(dt, feature_names=["log_len", "R8", "moment"], show_weights=True)
print(rule)
os.makedirs(OUT, exist_ok=True)
json.dump(dict(thr=thr, models=res, ll_decomposition=decomp, moves=moves, nulls=nulls, tree_rule=rule, zone_tasks=rows),
          open(os.path.join(OUT, "where11.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "where11_oof.npz"), ids=np.array(ids), hard=hard, soft=soft, W=W, R8=R8, LN=LN, FF=FF,
         **{f"p{j}": P[k] for j, k in enumerate(MODELS)}, names=np.array(list(MODELS)))
