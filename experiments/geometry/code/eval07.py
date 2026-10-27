"""Exp 07 eval: each text-unit feature instead of R8 (len+feat vs len+R8) and on top of it (len+R8+feat vs len+R8).
usage: eval07.py <f209_plus.csv> <f07.csv> <out.json>"""
import csv, json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
new = {r['task_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8'))}
fn = [k for k in next(iter(new.values())) if k not in ('i', 'task_id')]
F = np.array([[float(new[t][k]) for k in fn] for t in ids])
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index('loglen')]; R8 = X[:, names.index('A36_R_w8')]
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
def task_ll(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -W * (soft * np.log(p) + (1 - soft) * np.log(1 - p))
REPS = 20; t0 = time.time(); m = hard >= 0; risk = (R8 > 2.19) & m
rng = np.random.default_rng(0); B = rng.integers(0, len(ids), (2000, len(ids)))
def vs(lp, lb):
    d = lp - lb; bs = d[B].sum(1) / W[B].sum(1)
    return round(d.sum() / W.sum(), 4), [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
pl, _ = oof(LN[:, None], soft, W, strat, fit, REPS); ll_len = task_ll(pl)
base, _ = oof(np.c_[LN, R8], soft, W, strat, fit, REPS); lb = task_ll(base)
out = [dict(feat='len only', ll=round(ll_len.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], pl[m]), 3)),
       dict(feat='len+R8 (base)', ll=round(lb.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], base[m]), 3))]
print(out, flush=True)
for j, k in enumerate(fn):
    x = F[:, j]; a = roc_auc_score(hard[m], x[m]); ar = roc_auc_score(hard[risk], x[risk])
    p1, _ = oof(np.c_[LN, x], soft, W, strat, fit, REPS); l1 = task_ll(p1)
    p2, _ = oof(np.c_[LN, R8, x], soft, W, strat, fit, REPS); l2 = task_ll(p2)
    d1, c1 = vs(l1, lb); d2, c2 = vs(l2, lb); d0, c0 = vs(l1, ll_len)
    r = dict(feat=k, auc=round(max(a, 1 - a), 3), dir='+' if a >= .5 else '-', auc_risk=round(max(ar, 1 - ar), 3),
             rho_R8=round(spearmanr(x, R8)[0], 2), rho_len=round(spearmanr(x, LN)[0], 2),
             lenfeat_ll=round(l1.sum() / W.sum(), 4), lenfeat_auc=round(roc_auc_score(hard[m], p1[m]), 3),
             lenfeat_vs_len=d0, ci0=c0, lenfeat_vs_lenR8=d1, ci1=c1, plus_R8_dll=d2, ci2=c2)
    out.append(r); print(r, '%.0fs' % (time.time() - t0), flush=True)
json.dump(out, open(sys.argv[3], 'w'), indent=1)
