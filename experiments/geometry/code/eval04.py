"""Evaluate exp-04 features: univariate AUC (all / risk zone R8>2.19), Spearman with R8, and len+R8+feature stumps vs len+R8."""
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
F = np.array([[float(new[t][k]) if new[t][k] not in ('', 'nan') else np.nan for k in fn] for t in ids])
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index('loglen')]; R8 = X[:, names.index('A36_R_w8')]
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
def task_ll(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -W * (soft * np.log(p) + (1 - soft) * np.log(1 - p))
REPS = 20; t0 = time.time()
base, _ = oof(np.c_[LN, R8], soft, W, strat, fit, REPS); lb = task_ll(base)
m = hard >= 0; risk = (R8 > 2.19) & m
def auc(x, mm):
    ok = mm & ~np.isnan(x); a = roc_auc_score(hard[ok], x[ok]); return round(max(a, 1 - a), 3), '+' if a >= .5 else '-'
rng = np.random.default_rng(0); B = rng.integers(0, len(ids), (2000, len(ids)))
out = [dict(feat='len+R8 (base)', ll=round(lb.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], base[m]), 3))]
print(out[0], flush=True)
for j, k in enumerate(fn):
    x = F[:, j]
    a_all, s_all = auc(x, m); a_risk, s_risk = auc(x, risk); rho = spearmanr(x, R8, nan_policy='omit')[0]; rho_len = spearmanr(x, LN, nan_policy='omit')[0]
    p, _ = oof(np.c_[LN, R8, x], soft, W, strat, fit, REPS); lp = task_ll(p)
    d = (lp - lb); bs = d[B].sum(1) / W[B].sum(1)
    r = dict(feat=k, auc_all=a_all, dir=s_all, auc_risk=a_risk, dir_risk=s_risk, rho_R8=round(rho, 2), rho_len=round(rho_len, 2), n_missing=int(np.isnan(x).sum()),
             ll=round(lp.sum() / W.sum(), 4), dll=round(d.sum() / W.sum(), 4), ci=[round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)],
             auc=round(roc_auc_score(hard[m], p[m]), 3))
    out.append(r); print(r, '%.0fs' % (time.time() - t0), flush=True)
json.dump(out, open(sys.argv[3], 'w'), indent=1)
