"""Exp 12b evaluation: is 'R8 without math-operator tokens' better than R8 for real?
All in the main model with the variant instead of R8 ([variant, moment], 5-fold x 20, same folds):
  (a) block-border offsets: R8 and R8_noop at the 8 offsets, and their means over offsets;
  (b) random removal of as many tokens as the task has operators (10 seeds; also offset-averaged);
  (c) which operator group; other block sizes (4, 16); layer 27; operators and blank-line tokens removed together;
  (d) composition: the operator share as an extra input instead of removing the tokens;
  (e) honest estimate: the variant is chosen inside the training folds among all 31 variants of exp 12
      (inner 5-fold x 2 log-loss), then the main model with it is scored on the held-out fold (outer 5-fold x 10).
usage: eval12b.py <f12.csv> <f12b.csv> <out.json>"""
import json, sys, time, numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr
import harness12 as H

f12, f12b, out = sys.argv[1:4]
B = H.base(); A = H.read_feats(f12, B); F = H.read_feats(f12b, B); t0 = time.time(); res = {}
pb = H.main_oof(20); mo = B["moment"]
res["check"] = dict(R8_vs_table=float(np.nanmax(np.abs(F["R8"] - B["R8"]))), noop_vs_exp12=float(np.nanmax(np.abs(F["R8_noop"] - A["R8_without_mathop"]))))
print(res["check"], flush=True)


def run(names, extra=None):
    Xs = [np.c_[F[k], mo] for k in names]
    P = H.oof_many(Xs, "gb", 20)
    return {k: dict(H.single(F[k]), **H.report(p, pb)) for k, p in zip(names, P)}


# (a) offsets
off = run([f"R8_off{s}" for s in range(8)] + [f"R8_noop_off{s}" for s in range(8)] + ["R8_ph", "R8_noop_ph"])
res["offsets"] = off
for tag in ("R8_off", "R8_noop_off"):
    v = [off[f"{tag}{s}"]["ll"] for s in range(8)]
    print("%-12s LL by offset: %s  mean %.4f" % (tag, np.round(v, 4), np.mean(v)), flush=True)
print("offset-averaged: R8_ph %s\n                 noop_ph %s" % (off["R8_ph"], off["R8_noop_ph"]), flush=True)
# paired bootstrap between the two offset-averaged variants
P2 = H.oof_many([np.c_[F["R8_ph"], mo], np.c_[F["R8_noop_ph"], mo]], "gb", 20)
res["noop_ph_vs_R8_ph"] = H.report(P2[1], P2[0]); print("noop_ph vs R8_ph:", res["noop_ph_vs_R8_ph"], flush=True)
# (b) random removal of as many tokens as operators
rnd = run([f"rand{s}_noop" for s in range(10)] + [f"rand{s}_noop_ph" for s in range(10)] + ["R8_rand_noop", "R8_rand_noop_ph"])
res["random"] = rnd
for tag in ("rand%d_noop", "rand%d_noop_ph"):
    v = [rnd[tag % s]["ll"] for s in range(10)]
    print("random removal %-14s LL min %.4f median %.4f max %.4f" % (tag, min(v), np.median(v), max(v)), flush=True)
# (c) groups, scales, layer, with blank-line tokens
oth = run(["R8", "R8_noop"] + ["R8_no_" + g for g in ("eq", "pm", "muldiv", "powsub", "cmp", "other")] +
          ["R8_noop_noblank", "R4", "R4_noop", "R16", "R16_noop", "R8_L27", "R8_noop_L27"])
res["variants"] = oth
for k, v in oth.items():
    print("%-16s %s" % (k, {a: v[a] for a in ("auc", "auc_zone", "ll", "dll", "ci", "TP", "FP", "FP_at_TP10")}), flush=True)
# (d) composition instead of removal
Pc = H.oof_many([np.c_[B["X"], F["share_mathop"]], np.c_[B["X"], F["share_mathop"], F["share_op_eq"], F["share_op_muldiv"]],
                 np.c_[B["X"], F["R8_noop"] - F["R8"]]], "gb", 20)
res["composition"] = {"[R8, moment, share_mathop]": H.report(Pc[0], pb), "[R8, moment, op shares]": H.report(Pc[1], pb),
                      "[R8, moment, R8_noop - R8]": H.report(Pc[2], pb)}
res["describe"] = {k: dict(H.single(F[k]), median=round(float(np.nanmedian(F[k])), 4))
                   for k in ("share_mathop", "share_op_eq", "share_op_muldiv", "share_op_pm", "op_dev_ratio", "op_jump_ratio", "op_var_ratio")}
d = F["R8_noop"] - F["R8"]
res["describe"]["R8_noop_minus_R8"] = dict(H.single(d), median=round(float(np.median(d)), 4),
                                          rho_share_mathop=round(float(spearmanr(d, F["share_mathop"]).statistic), 3))
for k, v in list(res["composition"].items()) + list(res["describe"].items()):
    print(k, v, flush=True)

# (e) honest nested choice among the 31 variants of exp 12
VAR = [k for k in A if k.startswith("R8_") or k.startswith("R4_")]
VAR = [k for k in VAR if np.isfinite(A[k]).sum() >= 150 and not k.startswith("rand")]


def outer(r, k, tr, te):
    import warnings; warnings.filterwarnings("ignore")
    best, bl = None, np.inf
    for v in VAR:
        X = np.c_[A[v], mo]; l = 0.0
        for rr in range(2):
            for itr, ite in StratifiedKFold(5, shuffle=True, random_state=1000 + rr).split(X[tr], B["strat"][tr]):
                a, b = tr[itr], tr[ite]
                p = np.clip(H.fit_predict("gb", X[a], B["soft"][a], B["W"][a], X[b], {}), 1e-4, 1 - 1e-4)
                l += -(B["W"][b] * (B["soft"][b] * np.log(p) + (1 - B["soft"][b]) * np.log(1 - p))).sum()
        if l < bl:
            best, bl = v, l
    X = np.c_[A[best], mo]
    return r, te, H.fit_predict("gb", X[tr], B["soft"][tr], B["W"][tr], X[te], {}), best


jobs = [(r, k, tr, te) for r in range(10) for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=100 + r).split(B["X"], B["strat"]))]
outs = Parallel(n_jobs=H.JOBS)(delayed(outer)(*j) for j in jobs)
Pn = np.zeros((10, len(B["ids"]))); chosen = {}
for r, te, p, best in outs:
    Pn[r, te] = p; chosen[best] = chosen.get(best, 0) + 1
pn = Pn.mean(0)
# the main model on the same outer folds, for a fair paired comparison
Pm = np.zeros((10, len(B["ids"])))
for r in range(10):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(B["X"], B["strat"]):
        Pm[r, te] = H.fit_predict("gb", B["X"][tr], B["soft"][tr], B["W"][tr], B["X"][te], {})
res["honest_choice"] = dict(H.report(pn, Pm.mean(0)), chosen=chosen, n_variants=len(VAR), main_same_folds=H.report(Pm.mean(0)))
print("honest nested choice:", res["honest_choice"], flush=True)
res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1, default=float)
print("saved", out, res["seconds"], "s")
