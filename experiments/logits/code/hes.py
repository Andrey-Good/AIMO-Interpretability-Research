"""Hesitation features: probability mass on rethink tokens (Wait/But/Hmm/Alternatively/...)."""
import json
import numpy as np
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import mannwhitneyu
import feats, evalcv, toktypes as tt

tk = Tokenizer.from_file(tt.TOK)
WORDS = ['Wait', 'But', 'Hmm', 'Alternatively', 'However', 'Actually', 'Let', 'So', 'Therefore', 'check', 'verify', 'mistake', 'wrong']
ids = {}
for w in WORDS:
    for v in (w, ' ' + w, w.lower(), ' ' + w.lower()):
        e = tk.encode(v, add_special_tokens=False).ids
        if len(e) == 1:
            ids.setdefault(w, set()).add(e[0])
print({w: sorted(s) for w, s in ids.items()})
tasks = feats.load()
X0 = np.load('agg_X.npy'); n0 = json.load(open('agg_names.json'))
rows, y = [], []
for t in tasks:
    f = feats.position_feats(t); n = len(f['fork'])
    r = {}
    for w, s in ids.items():
        hit = np.isin(t['ids'], list(s))
        mass = (f['p'] * hit).sum(1)
        r[f'{w}_mass'] = mass.mean()                    # avg prob put on w
        r[f'{w}_consider'] = 1000 * ((mass > 0.05) & ~np.isin(t['nxt'], list(s))).sum() / n   # considered but not taken
        r[f'{w}_taken'] = 1000 * np.isin(t['nxt'], list(s)).sum() / n
    rows.append(r); y.append(t['y'])
names = list(rows[0]); X = np.array([[r[k] for k in names] for r in rows]); y = np.array(y)
res = []
for j, k in enumerate(names):
    a, b = X[y > .5, j], X[y <= .5, j]
    res.append((mannwhitneyu(a, b).statistic / (len(a) * len(b)), k, a.mean(), b.mean()))
for auc, k, a, b in sorted(res, key=lambda r: -abs(r[0] - .5))[:15]:
    print(f'{k:24s} uniAUC {auc:.3f}  robust {a:.4f}  non {b:.4f}  r_len {np.corrcoef(X[:, names.index(k)], X0[:, 0])[0,1]:+.2f}')

def cv(M, reps=20, C=0.3):
    oof = np.zeros((reps, len(y)))
    for r, tr, te in evalcv.splits(y, reps):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C)).fit(M[tr], (y[tr] > .5).astype(int))
        oof[r, te] = m.predict_proba(M[te])[:, 1]
    return evalcv.score(y, oof)
L = X0[:, [0]]
for auc, k, *_ in sorted(res, key=lambda r: -abs(r[0] - .5))[:6]:
    print(f'len+{k:22s}', 'AUC %.3f±%.3f LL %.3f±%.3f' % cv(np.hstack([L, X[:, [names.index(k)]]])))
np.save('hes_X.npy', X); json.dump(names, open('hes_names.json', 'w'))
