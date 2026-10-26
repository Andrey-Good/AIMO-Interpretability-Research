"""Nulls for exp 04: (a) AUC of len+R8+shuffled feature; (b) max risk-zone AUC over all new features under label permutation."""
import csv, json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof
from sklearn.metrics import roc_auc_score
L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
new = {r['task_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8'))}
fn = [k for k in next(iter(new.values())) if k not in ('i', 'task_id')]
F = np.array([[float(new[t][k]) if new[t][k] not in ('', 'nan') else np.nan for k in fn] for t in ids])
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index('loglen')]; R8 = X[:, names.index('A36_R_w8')]
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
m = hard >= 0; rng = np.random.default_rng(1); t0 = time.time(); res = {}
for k in ('cl_switch', 'cl_dwell_ent', 'cl_revisit', 'R8_argmax', 'R8_slope'):
    x = F[:, fn.index(k)]; a = []
    for s in range(20):
        p, _ = oof(np.c_[LN, R8, rng.permutation(x)], soft, W, strat, fit, 20); a.append(roc_auc_score(hard[m], p[m]))
    res[k] = dict(null_mean=round(np.mean(a), 3), null_p95=round(np.percentile(a, 95), 3), null_max=round(max(a), 3))
    print(k, res[k], '%.0fs' % (time.time() - t0), flush=True)
risk = np.where((R8 > 2.19) & m)[0]; y = hard[risk]; mx = []
for s in range(2000):
    yy = rng.permutation(y); b = 0
    for j in range(len(fn)):
        x = F[risk, j]; ok = ~np.isnan(x)
        if len(set(yy[ok])) < 2: continue
        a = roc_auc_score(yy[ok], x[ok]); b = max(b, a, 1 - a)
    mx.append(b)
res['risk_max_auc_null'] = dict(mean=round(np.mean(mx), 3), p95=round(np.percentile(mx, 95), 3))
print(res['risk_max_auc_null'], len(risk), int(y.sum()))
json.dump(res, open(sys.argv[3], 'w'), indent=1)
