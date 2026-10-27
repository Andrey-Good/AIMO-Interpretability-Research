"""Exp 05b: raw shape numbers (no surrogate subtraction): every single, every pair, all 11; alone and on top of len+R8.
Boosted stumps, 10x5 CV out-of-fold. usage: pairs05.py <f209_plus.csv> <f05.csv> <out.json>"""
import csv, json, sys, os, time, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof
from sklearn.metrics import roc_auc_score

NUM = ("straight", "dims", "pc1", "turns", "coherence", "cumturns", "turn_deg", "vacf1", "vacf_min", "shrink", "lin_r2")


def setup():
    L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
    ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
    new = {r['task_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8'))}
    F = np.array([[float(new[t][k]) if new[t].get(k, '') not in ('', 'nan') else np.nan for k in NUM] for t in ids])
    base = np.c_[X[:, names.index('loglen')], X[:, names.index('A36_R_w8')]]
    return hard, soft, W, np.where(hard == -1, 2, hard), F, base


hard, soft, W, strat, F, BASE = setup()
fit = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))


def task_ll(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -W * (soft * np.log(p) + (1 - soft) * np.log(1 - p))


def run(job):
    combo, with_base = job
    A = F[:, list(combo)]
    if with_base: A = np.c_[BASE, A]
    p, _ = oof(A, soft, W, strat, fit, 10)
    return combo, with_base, p


if __name__ == "__main__":
    from multiprocessing import Pool
    combos = [(i,) for i in range(len(NUM))] + list(itertools.combinations(range(len(NUM)), 2)) + [tuple(range(len(NUM)))]
    jobs = [(c, b) for c in combos for b in (False, True)] + [((), True)]
    t0 = time.time(); res = {}
    with Pool(8) as pool:
        for n, (c, b, p) in enumerate(pool.imap_unordered(run, jobs)):
            res[(c, b)] = p
            if n % 30 == 0: print(n, len(jobs), '%.0fs' % (time.time() - t0), flush=True)
    m = hard >= 0; thr = np.average(soft, weights=W); lb = task_ll(res[((), True)])
    I = np.random.default_rng(0).integers(0, len(W), (2000, len(W))); out = []
    for (c, b), p in res.items():
        l = task_ll(p); d = l - lb; bs = d[I].sum(1) / W[I].sum(1); pr = p >= thr
        out.append(dict(inputs=('len+R8' + (' + ' if c else '') if b else '') + ' + '.join(NUM[i] for i in c), with_base=b, k=len(c),
                        auc=round(roc_auc_score(hard[m], p[m]), 3), ba=round((np.mean(pr[hard == 1]) + np.mean(~pr[hard == 0])) / 2, 3),
                        ll=round(l.sum() / W.sum(), 4), dll=round(d.sum() / W.sum(), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]))
    out.sort(key=lambda r: r['ll'])
    json.dump(out, open(sys.argv[3], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for b in (False, True):
        print('\n=== with len+R8' if b else '\n=== shape numbers only')
        for r in [r for r in out if r['with_base'] == b][:8]: print(r)
        for k in (1, 2, 11):
            rr = [r for r in out if r['with_base'] == b and r['k'] == k]
            print(f'k={k}: n={len(rr)} best ll {rr[0]["ll"]} auc {rr[0]["auc"]} | median ll {np.median([r["ll"] for r in rr]):.4f}')
    print('done %.0fs' % (time.time() - t0))
