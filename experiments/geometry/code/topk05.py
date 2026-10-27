"""Exp 05c: combine the k best single raw shape numbers (k=1..11) on top of len+R8.
naive: order from the full-data single ranking (pairs05.json) -> optimistic;
honest: order re-ranked inside each outer training fold by inner 5-fold CV (stumps), so selection never sees test tasks.
Models: boosted stumps and logistic regression (C=0.1 and 1). usage: topk05.py <f209_plus.csv> <f05.csv> <pairs05.json> <out.json>"""
import json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import pairs05 as P

hard, soft, W, strat, F, BASE = P.hard, P.soft, P.W, P.strat, P.F, P.BASE
NUM = P.NUM; KS = list(range(1, len(NUM) + 1)); REPS = 10


def fit_st(A, y, w):
    m = stumps(A, y, w); return lambda B: m.predict_proba(B)[:, 1]


MODELS = {"stumps": fit_st, "LR C=0.1": lambda A, y, w: E.fit_lr(A, y, w, 0.1), "LR C=1": lambda A, y, w: E.fit_lr(A, y, w, 1.0)}


def wl(y, p, w):
    return E.wll(y, p, w)


def inner_rank(tr):
    """rank the 11 numbers by inner-CV weighted LL of len+R8+number (stumps)."""
    loss = np.zeros(len(NUM))
    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=0).split(tr, strat[tr]):
        a, b = tr[itr], tr[ite]
        for j in range(len(NUM)):
            A = np.c_[BASE, F[:, j]]
            loss[j] += wl(soft[b], fit_st(A[a], soft[a], W[a])(A[b]), W[b]).sum()
    return list(np.argsort(loss))


def one_rep(r):
    naive_order = ORDER
    out = {(mode, mn, k): np.zeros(len(soft)) for mode in ("naive", "honest") for mn in MODELS for k in [0] + KS}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(BASE, strat):
        orders = {"naive": naive_order, "honest": inner_rank(tr)}
        for mode, order in orders.items():
            for mn, fit in MODELS.items():
                for k in [0] + KS:
                    A = np.c_[BASE, F[:, order[:k]]] if k else BASE
                    out[(mode, mn, k)][te] = fit(A[tr], soft[tr], W[tr])(A[te])
    return out


ranking = [r for r in json.load(open(sys.argv[3], encoding='utf-8')) if r['with_base'] and r['k'] == 1]
ranking.sort(key=lambda r: r['ll'])
ORDER = [NUM.index(r['inputs'].split(' + ')[1]) for r in ranking]

if __name__ == "__main__":
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(min(REPS, 8)) as pool:
        reps = pool.map(one_rep, range(REPS))
    print('fits done %.0fs' % (time.time() - t0), flush=True)
    m = hard >= 0; thr = np.average(soft, weights=W); res = []
    I = np.random.default_rng(0).integers(0, len(W), (2000, len(W)))
    for key in reps[0]:
        p = np.mean([rp[key] for rp in reps], 0)
        loss = np.mean([wl(soft, rp[key], W) for rp in reps], 0)
        base = np.mean([wl(soft, rp[(key[0], key[1], 0)], W) for rp in reps], 0)
        d = loss - base; bs = d[I].sum(1) / W[I].sum(1); pr = p >= thr
        res.append(dict(mode=key[0], model=key[1], k=key[2], auc=round(roc_auc_score(hard[m], p[m]), 3),
                        ba=round((np.mean(pr[hard == 1]) + np.mean(~pr[hard == 0])) / 2, 3), ll=round(loss.sum() / W.sum(), 4),
                        dll=round(d.sum() / W.sum(), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]))
    json.dump(dict(naive_order=[NUM[i] for i in ORDER], rows=res), open(sys.argv[4], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('naive order:', [NUM[i] for i in ORDER])
    for mode in ("naive", "honest"):
        for mn in MODELS:
            print(f'\n{mode} | {mn}')
            for r in res:
                if r['mode'] == mode and r['model'] == mn:
                    print(f"  k={r['k']:2d} auc {r['auc']:.3f} ba {r['ba']:.3f} ll {r['ll']:.4f} dll {r['dll']:+.4f} {r['ci']}")
    print('done %.0fs' % (time.time() - t0))
