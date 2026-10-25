"""Stack: logistic on [log len, logit(GRU OOF)] vs log len alone, CV 5x20 on final labels; task-bootstrap CI of dLL and partial rho | len.
Usage: TARGET=cond stack_final.py labels_final.json VARIANT [VARIANT ...]"""
import os, sys, io, contextlib
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
LAB, VS = sys.argv[1], sys.argv[2:]; sys.argv = sys.argv[:2]
with contextlib.redirect_stdout(io.StringIO()):
    src = open('eval_labels6.py', encoding='utf-8').read()
    exec(src.replace('for k, c in sets.items():', 'for k, c in []:').replace("print('nested len+best1", "0 and print('"))
import feats  # GRU OOF rows are in feats.load() order filtered to labelled tasks; map to features_all order
order = [t['meta']['task_id'] for t in feats.load(labelled=False) if t['meta']['task_id'] in L]
pos = {k: i for i, k in enumerate(order)}; ix = np.array([pos[r['task_id']] for r in rows])
TGT = os.environ.get('TARGET', 'p'); base = os.path.basename(LAB).split('.')[0]
ll_t = lambda o: -(soft * np.log(np.clip(o, 1e-4, 1)) + (1 - soft) * np.log(np.clip(1 - o, 1e-4, 1))) * W / W.mean()
def resid(a): r = rankdata(a); l = rankdata(X[:, L0]); return r - np.polyval(np.polyfit(l, r, 1), l)
for V in VS:
    g = np.load(f'oof_gru_{V}_digit_{base}_{TGT}.npy').mean(0)[ix]; lg = np.log(np.clip(g, 1e-4, 1 - 1e-4) / np.clip(1 - g, 1e-4, 1))
    Z = np.c_[X[:, L0], lg]; oS = np.zeros((20, len(soft))); oL = np.zeros_like(oS)
    for r in range(20):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Z, strat):
            oS[r, te] = soft_fit(Z[tr], soft[tr], w=W[tr])(Z[te]); oL[r, te] = soft_fit(Z[tr][:, :1], soft[tr], w=W[tr])(Z[te][:, :1])
    d = ll_t(oS.mean(0)) - ll_t(oL.mean(0)); rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]; m = hard >= 0
    print(f'{V}: GRU alone rho {spearmanr(g, soft).statistic:+.3f} AUC hard {roc_auc_score(hard[m], g[m]):.3f} | partial rho|len {spearmanr(resid(g), resid(soft)).statistic:+.3f}'
          f' | stack LL {ll_t(oS.mean(0)).mean():.4f} vs len {ll_t(oL.mean(0)).mean():.4f} dLL {d.mean():+.4f} CI95 [{np.percentile(bs,2.5):+.4f}; {np.percentile(bs,97.5):+.4f}]'
          f' | stack rho {spearmanr(oS.mean(0), soft).statistic:+.3f} AUC hard {roc_auc_score(hard[m], oS.mean(0)[m]):.3f} AUC hard+band {roc_auc_score(hard != 0, oS.mean(0)):.3f}')
