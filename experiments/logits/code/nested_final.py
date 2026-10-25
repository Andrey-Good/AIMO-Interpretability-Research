"""Nested 'len + best1' vs len alone on final labels: which feature is picked per fold, and a task-bootstrap CI for the gain.
Usage: TARGET=cond nested_final.py labels_final.json [reps]. Reuses eval_labels6 data/fit (imports it with its CV printouts suppressed)."""
import os, sys, io, contextlib, collections
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
sys.argv = sys.argv[:2]
with contextlib.redirect_stdout(io.StringIO()):
    src = open('eval_labels6.py', encoding='utf-8').read()
    src = src.replace('for k, c in sets.items():', 'for k, c in []:').replace("print('nested len+best1", "0 and print('")
    exec(src)
picks = collections.Counter(); oL = np.zeros((REPS, len(soft))); oN = np.zeros_like(oL)
for r in range(REPS):
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, strat):
        cols = pick(tr)
        picks[names[cols[1]]] += 1
        oN[r, te] = soft_fit(X[tr][:, cols], soft[tr], w=W[tr])(X[te][:, cols])
        oL[r, te] = soft_fit(X[tr][:, [L0]], soft[tr], w=W[tr])(X[te][:, [L0]])
print('picked:', picks.most_common(8))
ll_t = lambda o: -(soft * np.log(np.clip(o, 1e-4, 1)) + (1 - soft) * np.log(np.clip(1 - o, 1e-4, 1))) * W / W.mean()
d = ll_t(oN.mean(0)) - ll_t(oL.mean(0))
rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
print(f'LL len {ll_t(oL.mean(0)).mean():.4f} nested {ll_t(oN.mean(0)).mean():.4f} dLL {d.mean():+.4f} CI95 [{np.percentile(bs,2.5):+.4f}; {np.percentile(bs,97.5):+.4f}]')
print(f'rho len {spearmanr(oL.mean(0), soft).statistic:+.3f} nested {spearmanr(oN.mean(0), soft).statistic:+.3f}')
