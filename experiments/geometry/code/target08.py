"""Exp 08, target check (the other AI's section 1): does R8 detect difficulty rather than fragility?
Our label is a DROP from the base accuracy, so a task the model always fails is 'robust'. Here: accuracy profile of the len+R8 cells
(TP/FP/TN/FN, out of fold) and the AUC of R8 / of the len+R8 forecast for alternative targets built from the same measured accuracies.
usage: target08.py <f209_plus.csv> <out.json>"""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, mannwhitneyu

TYPES = ("typos", "rename", "rephrase", "distract", "domain")
L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, drop = E.targets(ids, L)
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index("loglen")]; R8 = X[:, names.index("A36_R_w8")]
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
p, _ = oof(np.c_[LN, R8], soft, W, strat, fit, reps=10); alarm = p >= np.average(soft, weights=W)
cell = np.where(hard == 1, np.where(alarm, "TP", "FN"), np.where(hard == 0, np.where(alarm, "FP", "TN"), np.where(alarm, "band_alarm", "band_ok")))
base = np.array([L[t]["base_acc"] for t in ids]); acc = np.array([[L[t][f"acc_{k}"] for k in TYPES] for t in ids])
pert = acc.mean(1); worst = acc.min(1); allacc = (base + acc.sum(1)) / 6
out = {"cells": {}}
for c in ("TP", "FN", "FP", "TN", "band_alarm", "band_ok"):
    s = cell == c
    out["cells"][c] = dict(n=int(s.sum()), base_acc_med=round(float(np.median(base[s])), 3), base_lt_half=int((base[s] < .5).sum()),
                           pert_acc_med=round(float(np.median(pert[s])), 3), always_wrong=int(((base[s] <= .25) & (pert[s] <= .25)).sum()),
                           any_error=int(((base[s] < 1) | (worst[s] < 1)).sum()), mean_all_acc=round(float(allacc[s].mean()), 3))
# alternative targets from the same accuracies
tg = {"ours: nonrobust (drop>=.25) vs robust": (hard == 1, hard == 0),
      "hard: base_acc < 1": (base < 1, base == 1),
      "any error (base or any type < 1)": ((base < 1) | (worst < 1), (base == 1) & (worst == 1)),
      "weak: mean acc over all conditions < 0.9": (allacc < .9, allacc >= .9),
      "always wrong (base<=.25 & pert<=.25)": ((base <= .25) & (pert <= .25), ~((base <= .25) & (pert <= .25))),
      "fragile among base-solved (base=1): worst type < .75": ((base == 1) & (worst < .75), (base == 1) & (worst >= .75))}
out["targets"] = {}
for nm, (pos, neg) in tg.items():
    s = pos | neg; y = pos[s].astype(int)
    out["targets"][nm] = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), auc_R8=round(roc_auc_score(y, R8[s]), 3),
                              auc_len=round(roc_auc_score(y, LN[s]), 3), auc_lenR8_forecast=round(roc_auc_score(y, p[s]), 3))
out["spearman_R8"] = dict(base_acc=round(spearmanr(R8, base)[0], 3), pert_acc=round(spearmanr(R8, pert)[0], 3),
                          max_drop=round(spearmanr(R8, drop)[0], 3), all_acc=round(spearmanr(R8, allacc)[0], 3))
# inside the risk zone: do false alarms differ from true alarms in measured accuracy?
fp, tp = cell == "FP", cell == "TP"
out["FP_vs_TP"] = dict(base_acc=[round(float(np.median(base[fp])), 3), round(float(np.median(base[tp])), 3), round(float(mannwhitneyu(base[fp], base[tp]).pvalue), 3)],
                       pert_acc=[round(float(np.median(pert[fp])), 3), round(float(np.median(pert[tp])), 3), round(float(mannwhitneyu(pert[fp], pert[tp]).pvalue), 3)])
# which perturbation types break the nonrobust tasks
nr = hard == 1
out["nonrobust_by_type"] = dict(base=round(float(base[nr].mean()), 3), **{k: round(float(acc[nr, j].mean()), 3) for j, k in enumerate(TYPES)},
                                worst_type_counts={k: int((acc[nr].argmin(1) == j).sum()) for j, k in enumerate(TYPES)})
json.dump(out, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
