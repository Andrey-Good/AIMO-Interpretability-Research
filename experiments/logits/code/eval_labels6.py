"""Re-test aggregate logit features against own v3 labels (labels6_pass1.json from the 'Прогон задач' session).
Targets (positive = NONROBUST): hard = nonrobust vs robust (band dropped); hard+band = band counted as nonrobust;
soft = p_nonrobust (trained with soft-label logistic, scored by Spearman with p_nonrobust and soft log-loss).
TARGET=cond (env): soft = 1 - robust_score (labels_final.json), sample weight 1 - p_band."""
import os
import csv, json, sys
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

LAB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels6_pass1.json")
L = {r['task_id']: r for r in json.load(open(LAB, encoding='utf-8'))['rows']}
rows = [r for r in csv.DictReader(open('features_all.csv', encoding='utf-8')) if r['task_id'] in L]
names = [k for k in rows[0] if k not in ('task_id', 'official')]
X = np.array([[float(r[k]) for k in names] for r in rows])
lab = [L[r['task_id']] for r in rows]
hard = np.array([{'robust': 0, 'band': -1, 'nonrobust': 1}[x['hard_label']] for x in lab])
TGT = os.environ.get('TARGET', 'p')
soft = np.array([1 - x['robust_score'] if TGT == 'cond' else x['p_nonrobust'] for x in lab])
W = np.array([1 - x['p_band'] if TGT == 'cond' else 1.0 for x in lab]); drop = np.array([x['max_drop'] for x in lab])
print(f"target={TGT} n={len(rows)} robust={np.sum(hard==0)} band={np.sum(hard==-1)} nonrobust={np.sum(hard==1)}; p_nonrobust mean {soft.mean():.3f}")
off = [json.loads(r['official']) for r in rows]
ofl = np.array([np.mean(o) if o else np.nan for o in off])  # official is_robust

print('\n# univariate (Spearman with p_nonrobust / max_drop; AUC nonrobust vs robust)')
res = []
for j, k in enumerate(names):
    x = X[:, j]
    if np.std(x) == 0: continue
    rs = spearmanr(x, soft).statistic; rd = spearmanr(x, drop).statistic
    a, b = x[hard == 1], x[hard == 0]; auc = mannwhitneyu(a, b).statistic / (len(a) * len(b))
    res.append((abs(rs), k, rs, rd, auc))
for _, k, rs, rd, auc in sorted(res, reverse=True)[:12]:
    print(f'{k:24s} rho_soft {rs:+.3f} rho_drop {rd:+.3f} AUC_hard {auc:.3f}')
print(f'(|rho| > {1.96/np.sqrt(len(rows)-1):.2f} is p<0.05 for n={len(rows)} uncorrected; {len(names)} features tested)')

def soft_fit(Xtr, ytr, C=0.3, w=None):
    w = np.ones(len(ytr)) if w is None else w
    sc = StandardScaler().fit(Xtr); Z = sc.transform(Xtr)
    m = LogisticRegression(C=C).fit(np.vstack([Z, Z]), np.r_[np.ones(len(Z)), np.zeros(len(Z))], sample_weight=np.r_[ytr * w, (1 - ytr) * w])
    return lambda Xte: m.predict_proba(sc.transform(Xte))[:, 1]

strat = np.where(hard == -1, 2, hard)
def cv(idx, reps=20, select=None):
    oof = np.zeros((reps, len(soft)))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, strat):
            cols = idx if select is None else select(tr)
            oof[r, te] = soft_fit(X[tr][:, cols], soft[tr], w=W[tr])(X[te][:, cols])
    rho = np.mean([spearmanr(o, soft).statistic for o in oof])
    m = hard >= 0; auc = np.mean([roc_auc_score(hard[m], o[m]) for o in oof])
    auc_b = np.mean([roc_auc_score(hard != 0, o) for o in oof])
    ll = np.mean([-np.average(soft * np.log(np.clip(o, 1e-4, 1)) + (1 - soft) * np.log(np.clip(1 - o, 1e-4, 1)), weights=W) for o in oof])
    rd = np.mean([spearmanr(o, drop).statistic for o in oof])
    return rho, auc, auc_b, ll, rd
pm = np.average(soft, weights=W); ll0 = -np.average(soft * np.log(pm) + (1 - soft) * np.log(1 - pm), weights=W)
print(f'\n# CV soft-label logistic, 5-fold x20 (constant soft LL {ll0:.3f})')
I = lambda *c: [names.index(x) for x in c]
sets = {'len': I('loglen'), 'prompt len': I('logprompt'), 'both lens': I('loglen', 'logprompt'),
        'len+digit3': I('loglen', 'fork_per_digit', 'lowmargin_per_digit', 'mean_margin_digit'),
        'digit3': I('fork_per_digit', 'lowmargin_per_digit', 'mean_margin_digit'),
        'len+ent': I('loglen', 'ent_mean'), 'len+surprise': I('loglen', 'surprise_rate'),
        'len+box': I('loglen', 'box_min_margin', 'box_fork'), 'all': list(range(len(names)))}
for k, c in sets.items():
    q = cv(c); print(f'{k:14s} rho {q[0]:+.3f}  AUC hard {q[1]:.3f}  AUC hard+band {q[2]:.3f}  softLL {q[3]:.3f}  rho_drop {q[4]:+.3f}')

L0 = names.index('loglen'); cand = [j for j in range(len(names)) if j != L0 and np.std(X[:, j]) > 0]
def pick(tr):
    best, bj = -9, None
    for j in cand:
        o = np.zeros(len(tr))
        for itr, ite in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, strat[tr]):
            o[ite] = soft_fit(X[tr[itr]][:, [L0, j]], soft[tr[itr]], w=W[tr[itr]])(X[tr[ite]][:, [L0, j]])
        s = spearmanr(o, soft[tr]).statistic
        if s > best: best, bj = s, j
    return [L0, bj]
print('nested len+best1 rho %.3f AUC hard %.3f AUC hard+band %.3f softLL %.3f rho_drop %.3f' % cv(None, reps=5, select=pick))

m = ~np.isnan(ofl)
print(f'\n# official vs new on {m.sum()} tasks: Spearman(official robust, target) = {spearmanr(ofl[m], soft[m]).statistic:+.3f}')
