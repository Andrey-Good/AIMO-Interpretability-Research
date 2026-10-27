"""Exp 05: multi-number shape inputs. Nested CV (C or boosting size chosen inside folds), compared with the same model on len+R8.
Also: risk-zone max-AUC null for the 38 single shape numbers, and a shuffled-shape-block control.
usage: eval05_multi.py <f209_plus.csv> <f05.csv> <f05_sig.npz> <out.json>"""
import csv, json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E, tune_top as T
from sklearn.metrics import roc_auc_score
L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
strat = np.where(hard == -1, 2, hard); m = hard >= 0; thr = np.average(soft, weights=W)
LN, R8 = X[:, names.index('loglen')], X[:, names.index('A36_R_w8')]
new = {r['task_id']: r for r in csv.DictReader(open(sys.argv[2], encoding='utf-8'))}
num = ("straight", "dims", "pc1", "turns", "coherence", "cumturns", "turn_deg", "vacf1", "vacf_min", "shrink", "lin_r2")
g = lambda k: np.array([float(new[t][k]) if new[t].get(k, '') not in ('', 'nan') else np.nan for t in ids])
SH = {k: g(k) for k in num}; SHX = {k: g(k + '_ex') for k in num}
z = np.load(sys.argv[3]); pos = {t: i for i, t in enumerate(z['ids'])}
def sigm(key):
    S = np.full((len(ids), z[key].shape[1]), np.nan)
    for j, t in enumerate(ids):
        if t in pos: S[j] = z[key][pos[t]]
    return S
SIG = sigm('sig'); SIGX = SIG - sigm('sig_sur')
lr_c = lambda Xtr: [(f'C{c}', (lambda c: lambda A, y, w: E.fit_lr(A, y, w, c))(c)) for c in (0.003, 0.01, 0.03, 0.1, 1.0)]
gb_c = lambda Xtr: [(f'gb{d}_{it}', (lambda d, it: lambda A, y, w: T.fit_gb(A, y, w, d, it, 1.0))(d, it)) for d in (1, 2) for it in (30, 80)]
base = np.c_[LN, R8]
sets = {'len+R8': base,
        'len+R8+оборот+сжатие (сверх суррогата)': np.c_[base, SHX['turns'], SHX['shrink']],
        'len+R8+11 чисел формы': np.c_[base, np.column_stack([SH[k] for k in num])],
        'len+R8+11 чисел формы сверх суррогата': np.c_[base, np.column_stack([SHX[k] for k in num])],
        'len+R8+сигнатура (39)': np.c_[base, SIG],
        'len+R8+сигнатура сверх суррогата (39)': np.c_[base, SIGX],
        'только сигнатура (39)': SIG,
        'только 11 чисел формы сверх суррогата': np.column_stack([SHX[k] for k in num])}
out = []; t0 = time.time(); losses = {}
for model, cf in (('LR', lr_c), ('boost', gb_c)):
    for nm, A in sets.items():
        res, tl, ch, p = E.cv_eval(A, soft, W, hard, strat, cf, reps=10)
        losses[(model, nm)] = tl
        b = losses[(model, 'len+R8')]; d = tl - b
        rng = np.random.default_rng(0); I = rng.integers(0, len(W), (2000, len(W))); bs = d[I].sum(1) / W[I].sum(1)
        pr = p >= thr
        r = dict(model=model, inputs=nm, auc=round(res['auc_hard'], 3), ll=round(res['ll'], 4), dll=round(d.sum() / W.sum(), 4),
                 ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                 ba=round((np.mean(pr[hard == 1]) + np.mean(~pr[hard == 0])) / 2, 3), FN=int(np.sum(~pr & (hard == 1))), FP=int(np.sum(pr & (hard == 0))),
                 chosen=max(set(ch), key=ch.count))
        out.append(r); print(r, '%.0fs' % (time.time() - t0), flush=True)
# null: max risk-zone AUC over the 38 single numbers under label permutation
F = np.column_stack([g(k + s) for k in num for s in ('', '_sur', '_ex')])
risk = np.where((R8 > 2.19) & m)[0]; y = hard[risk]; obs = 0
def maxauc(yy):
    b = 0
    for j in range(F.shape[1]):
        x = F[risk, j]; ok = ~np.isnan(x)
        if len(set(yy[ok])) < 2: continue
        a = roc_auc_score(yy[ok], x[ok]); b = max(b, a, 1 - a)
    return b
obs = maxauc(y); rng = np.random.default_rng(1); mx = [maxauc(rng.permutation(y)) for _ in range(1000)]
nul = dict(risk_n=len(risk), risk_nr=int(y.sum()), observed_max=round(obs, 3), null_mean=round(float(np.mean(mx)), 3), null_p95=round(float(np.percentile(mx, 95)), 3), p=round(float(np.mean(np.array(mx) >= obs)), 3))
print(nul)
json.dump(dict(models=out, risk_null=nul), open(sys.argv[4], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
