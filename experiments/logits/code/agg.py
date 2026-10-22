"""Per-task aggregate logit features + logistic regression under repeated 5-fold CV."""
import json, sys
import numpy as np
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import feats, evalcv, toktypes as tt

tk = Tokenizer.from_file(tt.TOK)
tasks = feats.load()
rows, y = [], []
for t in tasks:
    f = feats.position_feats(t)
    n = len(f['fork']); d = f['top1d']
    ent = -(f['p'] * np.log(f['p'] + 1e-12)).sum(1)
    pieces = [tk.decode([int(i)]) for i in t['nxt']]
    starts = np.cumsum([0] + [len(s) for s in pieces])[:-1]
    txt = ''.join(pieces); b = txt.rfind(chr(92) + 'boxed{')
    inbox = (starts >= b) & (starts < b + 40) & d if b >= 0 else np.zeros(n, bool)
    sampled_not_top = t['nxt'] != t['ids'][:, 0]
    r = dict(
        loglen=np.log(n),
        digit_frac=d.mean(),
        fork_rate=1000 * (f['fork'] > 0).sum() / n,
        fork_per_digit=(f['fork'][d] > 0).mean(),
        lowmargin_per_digit=(f['margin'][d] < 2).mean(),
        mean_margin_digit=np.minimum(f['margin'][d], 20).mean(),
        dmass_nondigit_top=f['dmass'][~d].mean(),
        ent_mean=ent.mean(),
        ent_digit=ent[d].mean(),
        surprise_rate=sampled_not_top.mean(),
        surprise_digit=sampled_not_top[d].mean(),
        has_box=float(inbox.any()),
        box_min_margin=np.minimum(f['margin'][inbox], 20).min() if inbox.any() else 20.0,
        box_fork=float((f['fork'][inbox] > 0).any()) if inbox.any() else 0.0,
        tail_fork_rate=1000 * (f['fork'][-max(1, n // 10):] > 0).mean(),
    )
    rows.append(r); y.append(t['y'])
names = list(rows[0]); X = np.array([[r[k] for k in names] for r in rows]); y = np.array(y)
print('n', len(y), 'robust', (y > .5).sum(), 'label rows >1:', sum(len(t['meta']['labels']) > 1 for t in tasks))
from scipy.stats import mannwhitneyu
for j, k in enumerate(names):
    a, b_ = X[y > .5, j], X[y <= .5, j]
    auc = mannwhitneyu(a, b_).statistic / (len(a) * len(b_))
    print(f'{k:22s} robust {a.mean():8.3f}  nonrobust {b_.mean():8.3f}  uniAUC {auc:.3f}')

def cv(cols, C=0.3, reps=20):
    idx = [names.index(c) for c in cols]
    oof = np.zeros((reps, len(y)))
    for r, tr, te in evalcv.splits(y, reps):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C)).fit(X[tr][:, idx], (y[tr] > .5).astype(int))
        oof[r, te] = m.predict_proba(X[te][:, idx])[:, 1]
    return evalcv.score(y, oof)

sets = {'len': ['loglen'],
        'len+fork_per_digit': ['loglen', 'fork_per_digit'],
        'len+lowmargin': ['loglen', 'lowmargin_per_digit'],
        'len+surprise_digit': ['loglen', 'surprise_digit'],
        'len+box': ['loglen', 'box_min_margin', 'box_fork'],
        'digit3 (no len)': ['fork_per_digit', 'lowmargin_per_digit', 'mean_margin_digit'],
        'len+digit3': ['loglen', 'fork_per_digit', 'lowmargin_per_digit', 'mean_margin_digit'],
        'ent': ['ent_mean'], 'len+ent': ['loglen', 'ent_mean'], 'len+surprise': ['loglen', 'surprise_rate'],
        'all': names}
for k, cols in sets.items():
    a, sa, l, sl = cv(cols)
    print(f'{k:22s} AUC {a:.3f}±{sa:.3f}  LL {l:.3f}±{sl:.3f}')
np.save('agg_X.npy', X); json.dump(names, open('agg_names.json', 'w'))
