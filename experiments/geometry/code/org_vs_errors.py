"""Are len+R8 model errors (on our labels) tied to the organizers' labels? usage: org_vs_errors.py <f209_plus.csv> <labels_official.json> <out.json>"""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score
L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
O = {r['task_id']: r['hard_label'] for r in json.load(open(sys.argv[2], encoding='utf-8'))['rows']}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, drop = E.targets(ids, L)
strat = np.where(hard == -1, 2, hard); r8 = X[:, names.index('A36_R_w8')]
XX = np.c_[X[:, names.index('loglen')], r8]
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
p, _ = oof(XX, soft, W, strat, fit, reps=10); thr = np.average(soft, weights=W); alarm = p >= thr
ours = np.array(['nr' if h == 1 else 'r' if h == 0 else 'band' for h in hard])
cell = np.where(hard == 1, np.where(alarm, 'TP', 'FN'), np.where(hard == 0, np.where(alarm, 'FP', 'TN'), np.where(alarm, 'band_alarm', 'band_ok')))
org = np.array([O.get(t, '-') for t in ids]); has = org != '-'
out = dict(n=len(ids), n_org=int(has.sum()), thr=float(thr))
out['table'] = {c: dict(total=int((cell == c).sum()), with_org=int(((cell == c) & has).sum()),
                         org_nr=int(((cell == c) & (org == 'nonrobust')).sum()), org_r=int(((cell == c) & (org == 'robust')).sum()))
                for c in ('TP', 'FN', 'FP', 'TN', 'band_alarm', 'band_ok')}
# our robust tasks: are false alarms more often organizer-nonrobust than correct "safe"?
m = has & (hard == 0)
a = [[int((m & alarm & (org == 'nonrobust')).sum()), int((m & alarm & (org == 'robust')).sum())],
     [int((m & ~alarm & (org == 'nonrobust')).sum()), int((m & ~alarm & (org == 'robust')).sum())]]
out['our_robust_FP_vs_TN'] = dict(table_rows_FP_TN_cols_orgNR_orgR=a, fisher_p=float(fisher_exact(a)[1]), odds=float(fisher_exact(a)[0]))
# does model score / R8 rank organizer labels, overall and inside our-robust?
for nm, sel in (('all_with_org', has), ('our_robust', m), ('risk_zone_r8_gt_2.19', has & (r8 > 2.19))):
    y = (org[sel] == 'nonrobust').astype(int)
    if 0 < y.sum() < len(y):
        out['auc_' + nm] = dict(n=int(sel.sum()), n_org_nr=int(y.sum()), auc_p=round(roc_auc_score(y, p[sel]), 3),
                                auc_r8=round(roc_auc_score(y, r8[sel]), 3), auc_len=round(roc_auc_score(y, XX[sel, 0]), 3),
                                mw_p_r8=round(float(mannwhitneyu(r8[sel][y == 1], r8[sel][y == 0]).pvalue), 3))
# is a model error more likely where our label and organizers' disagree?
err = (cell == 'FP') | (cell == 'FN'); dis = has & (((hard == 1) & (org == 'robust')) | ((hard == 0) & (org == 'nonrobust')))
agr = has & (((hard == 1) & (org == 'nonrobust')) | ((hard == 0) & (org == 'robust')))
b = [[int((err & dis).sum()), int((~err & dis & (hard >= 0)).sum())], [int((err & agr).sum()), int((~err & agr).sum())]]
out['error_vs_disagreement'] = dict(rows_disagree_agree_cols_err_ok=b, fisher_p=float(fisher_exact(b)[1]))
out['tasks'] = [dict(task=t, ours=o, org=g, cell=c, p=round(float(q), 3), r8=round(float(v), 3)) for t, o, g, c, q, v in zip(ids, ours, org, cell, p, r8) if g != '-']
json.dump(out, open(sys.argv[3], 'w'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != 'tasks'}, indent=1, ensure_ascii=False))
