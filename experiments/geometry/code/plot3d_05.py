"""Exp 05: 3D slow paths (top-3 slow directions, blocks of 256 tokens) of risk-zone true alarms vs R8-matched false alarms, each next to its phase surrogate."""
import csv, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = {r['task_id']: r for r in csv.DictReader(open('anatomy/per_task.csv', encoding='utf-8'))}
F = {r['task_id']: r for r in csv.DictReader(open('f05.csv', encoding='utf-8'))}
Z = np.load('f05_paths.npz')
has = lambda t: f"{t}__real" in Z.files
tp = sorted([t for t, r in T.items() if r['outcome'] == 'TP' and has(t)], key=lambda t: float(T[t]['R8']))
fp = [t for t, r in T.items() if r['outcome'] == 'FP' and has(t)]
pairs, used = [], set()
for t in tp:  # nearest-R8 false alarm not used yet
    c = min((f for f in fp if f not in used), key=lambda f: abs(float(T[f]['R8']) - float(T[t]['R8'])))
    used.add(c); pairs.append((t, c))
n = len(pairs)
fig = plt.figure(figsize=(16, 3.6 * n))
def draw(k, t, kind, col):
    ax = fig.add_subplot(n, 4, k, projection='3d'); P = Z[f"{t}__{kind}"]
    ax.plot(*P.T, color='#bbb', lw=.7); ax.scatter(*P.T, c=np.arange(len(P)), cmap='viridis', s=9, depthshade=False)
    ax.scatter(*P[0], marker='s', color='k', s=25); ax.scatter(*P[-1], marker='*', color='#d0443e', s=90)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    r, f = T[t], F[t]
    lab = {'nonrobust': 'НЕУСТОЙЧИВАЯ', 'robust': 'устойчивая'}[r['label']]
    if kind == 'real':
        ax.set_title(f"{lab}  {t[4:12]}\nR₈={float(r['R8']):.3f}  {int(r['n_tokens'])//1000}k ток.\nобороты {float(f['turns']):.1f} (сурр. {float(f['turns_sur']):.1f})  сжатие {float(f['shrink']):.2f} (сурр. {float(f['shrink_sur']):.2f})", fontsize=8, loc='left', color=col)
    else:
        ax.set_title("её суррогат (тот же R₈, форма разрушена)", fontsize=8, loc='left', color='#777')
for i, (a, b) in enumerate(pairs):
    draw(4 * i + 1, a, 'real', '#d0443e'); draw(4 * i + 2, a, 'sur', None)
    draw(4 * i + 3, b, 'real', '#3b7dd8'); draw(4 * i + 4, b, 'sur', None)
fig.suptitle("Зона риска: слева верные тревоги (неустойчивые), справа ложные тревоги (устойчивые) с таким же R₈.\n"
             "Медленный путь = средние по 256 токенов, 3 главных направления; квадрат — начало, звезда — конец, цвет — время.", fontsize=12, x=.02, ha='left', y=1.0)
fig.tight_layout(rect=(0, 0, 1, .985)); fig.savefig(sys.argv[1], dpi=90); print(n, 'pairs; saved')
