"""05: no model — count positions where several DIGITS have high probability at once; compare robust vs nonrobust (labels_final).
Per task, over generated positions (p = softmax over top-20): fork(tau) = at least 2 digits with p >= tau.
Normalisations: per 1000 tokens, per digit position (some digit p >= 0.5), and raw log count. Plus ratio p2/p1 of the two best digits."""
import csv, json, sys
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu, rankdata
import feats
LAB = sys.argv[1]
L = {r['task_id']: r for r in json.load(open(LAB, encoding='utf-8'))['rows']}
TAUS = [0.01, 0.05, 0.1, 0.2, 0.3]
rows = []
for t in feats.load(labelled=False):
    tid = t['meta']['task_id']
    if tid not in L: continue
    f = feats.position_feats(t); p, dig = f['p'], f['ty6'] == 0; n = len(p)
    pd = np.where(dig, p, 0); s = -np.sort(-pd, 1); p1, p2 = s[:, 0], s[:, 1]
    dpos = p1 >= 0.5; nd = max(1, dpos.sum())
    r = dict(task_id=tid, loglen=np.log(n), n_digitpos=int(dpos.sum()), digit_frac=dpos.mean())
    for tau in TAUS:
        k = p2 >= tau
        r[f'fork{tau}_per1k'] = 1000 * k.sum() / n
        r[f'fork{tau}_perdigit'] = (k & dpos).sum() / nd
        r[f'fork{tau}_logcount'] = np.log1p(k.sum())
    q = np.where(p1 > 0, p2 / np.maximum(p1, 1e-9), 0)
    r['tie0.5_perdigit'] = ((q >= 0.5) & dpos).sum() / nd
    r['mean_p2_digitpos'] = p2[dpos].mean() if dpos.any() else 0
    lab = L[tid]; r.update(hard=lab['hard_label'], score=1 - lab['robust_score'], w=1 - lab['p_band'], max_drop=lab['max_drop'])
    rows.append(r)
with open('digit_forks.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
names = [k for k in rows[0] if k not in ('task_id', 'hard', 'score', 'w', 'max_drop')]
X = {k: np.array([r[k] for r in rows], float) for k in names}
hard = np.array([r['hard'] for r in rows]); score = np.array([r['score'] for r in rows]); drop = np.array([r['max_drop'] for r in rows])
ll = rankdata(X['loglen'])
def partial(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - np.polyval(np.polyfit(ll, ra, 1), ll); rb = rb - np.polyval(np.polyfit(ll, rb, 1), ll)
    return spearmanr(ra, rb).statistic
nr, rb, bd = hard == 'nonrobust', hard == 'robust', hard == 'band'
print(f'n={len(rows)}: robust {rb.sum()}, band {bd.sum()}, nonrobust {nr.sum()}. Positive = NONROBUST.')
print(f"{'feature':24s} {'med robust':>10s} {'med nonrob':>10s} {'AUC hard':>8s} {'p':>6s} {'AUC +band':>9s} {'rho drop':>8s} {'partial|len':>11s}")
for k in names:
    x = X[k]; a = mannwhitneyu(x[nr], x[rb]); auc = a.statistic / (nr.sum() * rb.sum())
    ab = mannwhitneyu(x[nr | bd], x[rb]).statistic / ((nr | bd).sum() * rb.sum())
    print(f'{k:24s} {np.median(x[rb]):10.4f} {np.median(x[nr]):10.4f} {auc:8.3f} {a.pvalue:6.3f} {ab:9.3f} {spearmanr(x, drop).statistic:+8.3f} {(partial(x, drop) if k != 'loglen' else float('nan')):+11.3f}')
