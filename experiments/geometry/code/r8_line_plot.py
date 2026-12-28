import os
import csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
T = list(csv.DictReader(open('anatomy/per_task.csv', encoding='utf-8')))
A = json.load(open('anatomy/anatomy.json', encoding='utf-8'))
R8 = np.array([float(r['R8']) for r in T]); lab = np.array([r['label'] for r in T]); out = np.array([r['outcome'] for r in T])
N = np.array([int(r['n_tokens']) for r in T]); p = np.array([float(r['p_stumps']) for r in T]); thr = A['thr']; b = A['lr_r8']['r8_at_thr']
noise = np.where(N < 4000, 0.067, np.where(N < 12000, 0.025, 0.015))
COL = {"robust": "#3b7dd8", "band": "#e0a030", "nonrobust": "#d0443e"}; NAME = {"robust": "устойчивые", "band": "пограничные", "nonrobust": "неустойчивые"}
rows = {"nonrobust": 2, "band": 1, "robust": 0}
rng = np.random.default_rng(3)

def line(ax, x, xlabel, bnd, extra=None, err=None, xlim=None):
    for k, y0 in rows.items():
        m = lab == k
        y = y0 + rng.uniform(-.28, .28, m.sum())
        if err is not None:
            ax.errorbar(x[m], y, xerr=err[m], fmt='none', ecolor=COL[k], alpha=.12 if k == 'robust' else .35, lw=1)
        ax.scatter(x[m], y, s=26, color=COL[k], edgecolor='white', lw=.4, zorder=3)
        o = out[m]
        for tag, mk in (("FN", "X"), ("FP", "o")):
            mm = o == tag
            if mm.any():
                ax.scatter(x[m][mm], y[mm], s=90 if tag == "FN" else 60, facecolor='none' if tag == "FP" else 'k', edgecolor='k', marker=mk, lw=1.2 if tag == "FP" else 0, zorder=4)
    ax.axvline(bnd, color='k', lw=2); 
    if extra:
        for v, txt in extra:
            ax.axvline(v, color='k', lw=1, ls='--'); ax.text(v + .002, 2.55, txt, ha='left', fontsize=9)
    ax.axvspan(bnd, (xlim or (x.min(), x.max()))[1] + 1, color='#d0443e', alpha=.06)
    ax.set_yticks([0, 1, 2], [f"{NAME[k]} ({(lab == k).sum()})" for k in ("robust", "band", "nonrobust")])
    ax.set_xlabel(xlabel); ax.set_ylim(-.5, 2.8)
    if xlim: ax.set_xlim(*xlim)
    ax.tick_params(axis='y', length=0); ax.grid(axis='x', color='#eee')

fig, axs = plt.subplots(3, 1, figsize=(13, 11.5), gridspec_kw=dict(hspace=.55))
line(axs[0], R8, "R₈", b, [(2.17, "2.17"), (2.21, "2.21")], xlim=(1.68, 2.42))
axs[0].set_title(f"Вся прямая R₈. Сплошная линия — граница логистической регрессии на одном R₈ ({b:.3f}); пунктир — ступени бустинга (2.17 и 2.21).\n"
                 "Крестики и кружки — ошибки лучшей модели (бустинг на длине + R₈): она отмечает «R₈ выше ~2.2 ИЛИ ответ длиннее ~45 тыс. токенов».", fontsize=11, loc='left')
line(axs[1], R8, "R₈ (увеличено около границы; горизонтальные усики — погрешность измерения R₈ для задачи такой длины)", b,
     [(2.17, "2.17"), (2.21, "2.21")], err=noise, xlim=(2.0, 2.36))
axs[1].set_title("Около границы", fontsize=11, loc='left')
lo = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))) - np.log(thr / (1 - thr))
line(axs[2], lo, "запас до порога в лог-шансах лучшей модели (бустинг на пнях: длина + R₈), на отложенных задачах; 0 — порог", 0.0, xlim=(lo.min() - .2, lo.max() + .2))
axs[2].set_title("Та же картина по выходу лучшей модели (учитывает и длину)", fontsize=11, loc='left')
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='X', color='k', ls='', ms=9, label='пропуск (неустойчивая, модель сказала «устойчивая»)'),
     Line2D([], [], marker='o', mfc='none', mec='k', ls='', ms=8, label='ложная тревога (устойчивая, модель сказала «неустойчивая»)')]
axs[0].legend(handles=h, loc='upper left', fontsize=9, frameon=False, bbox_to_anchor=(0, 1.42), ncol=2)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "03-r8-anatomy", "r8_number_line.png"), dpi=140, bbox_inches='tight')
print('ok')
# distance bands table
edges = [-1, -0.10, -0.05, -0.02, 0, 0.02, 0.05, 0.10, 1]
tab = {k: np.histogram(R8[lab == k] - b, bins=edges)[0].tolist() for k in ("robust", "band", "nonrobust")}
json.dump(dict(edges=edges, counts=tab, boundary=b, noise_by_len={"<4k": .067, "4-12k": .025, ">12k": .015}), open('anatomy/r8_bands.json', 'w'))
# FN details for text
for r in T:
    if r['outcome'] == 'FN': print('FN', r['task_id'], r['R8'], 'len', r['n_tokens'], 'dist', round(float(r['R8']) - b, 3))
fp = R8[out == 'FP'] - b; print('FP distances: min %.3f median %.3f max %.3f; FP below LR boundary %d' % (fp.min(), np.median(fp), fp.max(), (fp < 0).sum()))
tp = R8[out == 'TP'] - b; print('TP distances: min %.3f median %.3f' % (tp.min(), np.median(tp)))
