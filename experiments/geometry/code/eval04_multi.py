"""Exp 04b: R8 by token type as 3 separate inputs (word, digit, other), with/without length and full R8; stumps and LR."""
import csv, json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof, soft_lr_raw
from sklearn.metrics import roc_auc_score
L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
new = {r['task_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8'))}
g = lambda k: np.array([float(new[t][k]) for t in ids])
strat = np.where(hard == -1, 2, hard); m = hard >= 0; thr = np.average(soft, weights=W)
R8 = X[:, names.index('A36_R_w8')]; fill = lambda v: np.where(np.isnan(v), R8, v)  # short answers: too few tokens of the type -> use full R8
for k in ('R8_word', 'R8_digit', 'R8_other'): print(k, 'missing', int(np.isnan(g(k)).sum()))
C = dict(len=X[:, names.index('loglen')], R8=R8, word=fill(g('R8_word')), digit=fill(g('R8_digit')), other=fill(g('R8_other')))
fit_st = lambda A, y, w: (lambda mm: (lambda B: mm.predict_proba(B)[:, 1]))(stumps(A, y, w))
fit_lr = lambda A, y, w: soft_lr_raw(A, y, w)[2]
def task_ll(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -W * (soft * np.log(p) + (1 - soft) * np.log(1 - p))
B = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
sets = [['len', 'R8'], ['R8'], ['word', 'digit', 'other'], ['len', 'word', 'digit', 'other'], ['len', 'R8', 'word', 'digit', 'other'], ['len', 'word'], ['len', 'word', 'digit']]
out = []; t0 = time.time()
for kind, fit in (('stumps', fit_st), ('lr', fit_lr)):
    base = None
    for s in sets:
        A = np.c_[tuple(C[k] for k in s)]
        p, _ = oof(A, soft, W, strat, fit, 20); ll = task_ll(p)
        if base is None: base = ll
        d = ll - base; bs = d[B].sum(1) / W[B].sum(1); pr = p >= thr
        r = dict(model=kind, inputs='+'.join(s), auc=round(roc_auc_score(hard[m], p[m]), 3),
                 ba=round((np.mean(pr[hard == 1]) + np.mean(~pr[hard == 0])) / 2, 3), FN=int(np.sum(~pr & (hard == 1))), FP=int(np.sum(pr & (hard == 0))),
                 ll=round(ll.sum() / W.sum(), 4), dll_vs_lenR8=round(d.sum() / W.sum(), 4), ci=[round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)])
        out.append(r); print(r, '%.0fs' % (time.time() - t0), flush=True)
    if kind == 'lr':
        b0, b, _ = soft_lr_raw(np.c_[C['len'], C['word'], C['digit'], C['other']], soft, W)
        print('LR weights len,word,digit,other:', round(b0, 2), np.round(b, 2))
json.dump(out, open(sys.argv[3], 'w'), indent=1)
