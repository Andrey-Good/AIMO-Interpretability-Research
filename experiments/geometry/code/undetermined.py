"""Do model errors sit on uncertain labels? Exclude low-confidence tasks (third class 'undetermined')."""
import json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof
from sklearn.metrics import roc_auc_score
L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, drop = E.targets(ids, L)
zc = np.array([L[t]['zone_confidence'] for t in ids]); strat = np.where(hard == -1, 2, hard)
XX = np.c_[X[:, names.index('loglen')], X[:, names.index('A36_R_w8')]]
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
def score(p, sel, thr):
    m = sel & (hard >= 0); pr = p >= thr
    return dict(auc=round(roc_auc_score(hard[m], p[m]), 3), ba=round((np.mean(pr[m & (hard == 1)]) + np.mean(~pr[m & (hard == 0)])) / 2, 3),
                TP=int(np.sum(pr & m & (hard == 1))), FN=int(np.sum(~pr & m & (hard == 1))), FP=int(np.sum(pr & m & (hard == 0))), TN=int(np.sum(~pr & m & (hard == 0))))
t0 = time.time(); thr = np.average(soft, weights=W)
p_all, _ = oof(XX, soft, W, strat, fit, reps=10); print('oof all done %.0fs' % (time.time() - t0), flush=True)
out = {}
for c in (0, 0.6, 0.7, 0.8, 0.85, 0.9):
    sel = zc >= c
    row = dict(n=int(sel.sum()), r=int((sel & (hard == 0)).sum()), band=int((sel & (hard == -1)).sum()), nr=int((sel & (hard == 1)).sum()),
               undetermined=int((~sel).sum()), A_train_all=score(p_all, sel, thr))
    if row['nr'] >= 5:
        idx = np.where(sel)[0]; ps, _ = oof(XX[idx], soft[idx], W[idx], strat[idx], fit, reps=10)
        p = np.full(len(ids), np.nan); p[idx] = ps
        row['B_train_conf'] = score(np.nan_to_num(p), sel, np.average(soft[idx], weights=W[idx]))
    out[c] = row; print(c, json.dumps(row, ensure_ascii=False), '%.0fs' % (time.time() - t0), flush=True)
json.dump(out, open('anatomy/undetermined.json', 'w'), indent=1)
