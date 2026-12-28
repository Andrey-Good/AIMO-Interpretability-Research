import os
import csv, json, glob, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
T = list(csv.DictReader(open('anatomy/per_task.csv', encoding='utf-8')))
A = json.load(open('anatomy/anatomy.json', encoding='utf-8'))
idx = {r['task_id']: i for i, r in enumerate(T)}
# split-half noise of R8: interleaved 512-token chunks (A = even chunks, B = odd chunks)
def R(P, w=8):
    B = len(P) // w
    if B < 2: return np.nan
    M = P[:B*w].reshape(B, w, -1).mean(1); return w * M.var(0).sum() / P.var(0).sum()
half = {}
for p in sorted(glob.glob(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom", "g*.npz"))):
    z = np.load(p); tid = json.loads(str(z['meta']))['task_id']
    P = z['proj36'].astype(np.float32)[z['keep36']]
    ch = [P[s:s+512] for s in range(0, len(P), 512)]
    a = np.concatenate(ch[0::2]); b = np.concatenate(ch[1::2]) if len(ch) > 1 else None
    half[tid] = (R(a), R(b) if b is not None and len(b) >= 64 else np.nan, len(P))
d = np.array([half[r['task_id']][0] - half[r['task_id']][1] for r in T]); n = np.array([half[r['task_id']][2] for r in T])
ok = ~np.isnan(d)
sd_full = np.std(d[ok]) / 2
print(f'split-half: sd(R8_A - R8_B) = {np.std(d[ok]):.4f} -> approx noise of full-trace R8: {sd_full:.4f}')
for lo, hi in ((0, 4000), (4000, 12000), (12000, 10**6)):
    m = ok & (n >= lo) & (n < hi); print(f'  length {lo}-{hi}: n={m.sum()} noise ~{np.std(d[m])/2:.4f}')
json.dump({r['task_id']: [float(half[r['task_id']][0]), float(half[r['task_id']][1])] for r in T}, open('anatomy/r8_halves.json', 'w'))
R8 = np.array([float(r['R8']) for r in T]); lab = np.array([r['label'] for r in T]); out = np.array([r['outcome'] for r in T])
thr_lr = A['lr_r8']['r8_at_thr']
print('LR-R8 boundary', round(thr_lr, 4))
for k in ('nonrobust', 'band', 'robust'):
    x = R8[lab == k] - thr_lr
    print(k, 'distance to boundary: min %.3f q25 %.3f median %.3f q75 %.3f max %.3f' % tuple(np.percentile(x, [0, 25, 50, 75, 100])))
edges = [-1, -0.10, -0.05, -0.02, 0, 0.02, 0.05, 0.10, 1]
print('bands of (R8 - boundary):', edges)
for k in ('robust', 'band', 'nonrobust'):
    print(k.ljust(10), np.histogram(R8[lab == k] - thr_lr, bins=edges)[0])
