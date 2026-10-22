"""Honest estimate of 'len + best single extra feature' when the feature is selected inside each training fold."""
import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import feats, evalcv

X0 = np.load('agg_X.npy'); n0 = json.load(open('agg_names.json'))
X1 = np.load('hes_X.npy'); n1 = json.load(open('hes_names.json'))
X = np.hstack([X0, X1]); names = n0 + n1
y = np.array([t['y'] for t in feats.load()]); yb = (y > .5).astype(int)
L = names.index('loglen'); cand = [j for j in range(X.shape[1]) if j != L and np.std(X[:, j]) > 0]
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3))
reps = 20; oof = np.zeros((reps, len(y))); picks = {}
for r, tr, te in evalcv.splits(y, reps):
    # inner 5-fold CV on the training part only, choose feature with best inner log-loss
    best, bj = 9, None
    for j in cand:
        ll = []
        for _, itr, ite in evalcv.splits(y[tr], 1):
            m = mk().fit(X[tr][itr][:, [L, j]], yb[tr][itr])
            p = np.clip(m.predict_proba(X[tr][ite][:, [L, j]])[:, 1], 1e-4, 1 - 1e-4)
            ll.append(-np.mean(y[tr][ite] * np.log(p) + (1 - y[tr][ite]) * np.log(1 - p)))
        if np.mean(ll) < best:
            best, bj = np.mean(ll), j
    picks[names[bj]] = picks.get(names[bj], 0) + 1
    oof[r, te] = mk().fit(X[tr][:, [L, bj]], yb[tr]).predict_proba(X[te][:, [L, bj]])[:, 1]
print('nested len+best1: AUC %.3f±%.3f LL %.3f±%.3f' % evalcv.score(y, oof))
print(sorted(picks.items(), key=lambda kv: -kv[1])[:8])
