"""Exp 11 picture: every task as a point, R8 (x) against the answer moment (y: share of <think> before the final answer
first appears). Vertical line = the R8 split of len+R8 (2.19); horizontal line = the moment split a depth-2 tree finds inside
the risk zone (fit on all tasks, for reading only).
usage: plot11.py <where11_oof.npz> <out.png>"""
import sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

z = np.load(sys.argv[1]); hard, soft, W, R8, FF = z["hard"], z["soft"], z["W"], z["R8"], z["FF"]
zone = R8 > 2.19; ok = ~np.isnan(FF)
# the moment split inside the zone, as a depth-1 tree on zone tasks (soft target, two weighted copies)
zi = zone & ok; A = FF[zi][:, None]
t = DecisionTreeClassifier(max_depth=1, min_samples_leaf=20).fit(np.vstack([A, A]), np.r_[np.ones(zi.sum()), np.zeros(zi.sum())],
                                                                 sample_weight=np.r_[soft[zi] * W[zi], (1 - soft[zi]) * W[zi]])
cut = float(t.tree_.threshold[0])
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
f = lambda y: np.sqrt(np.clip(y, 0, 1))                        # spread the many early answers near 0
fig = plt.figure(figsize=(11.5, 6.4), dpi=200); fig.patch.set_facecolor(SURF)
ax = fig.add_axes([0.08, 0.11, 0.6, 0.78]); ax.set_facecolor(SURF); side = fig.add_axes([0.71, 0.11, 0.28, 0.78]); side.axis("off")
for lab, nm, col, mk, s, zo in ((0, "устойчивая", "#a3a29c", "o", 26, 2), (-1, "пограничная", "#eb6834", "s", 44, 3),
                                (1, "неустойчивая", "#2a78d6", "D", 48, 4)):
    sel = (hard == lab) & ok
    ax.scatter(R8[sel], f(FF[sel]), s=s, c=col, marker=mk, edgecolors=SURF, linewidths=1.0, zorder=zo, label=f"{nm} ({sel.sum()})")
ax.axvline(2.19, color=INK2, lw=1.2, zorder=1); ax.axhline(f(cut), color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
ticks = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
ax.set_yticks(f(np.array(ticks))); ax.set_yticklabels([f"{int(v * 100)}%" for v in ticks])
ax.set_xlabel("R₈ — доля медленного дрейфа последнего слоя", color=INK, fontsize=11)
ax.set_ylabel("когда впервые появился финальный ответ\n(доля рассуждения, шкала растянута у нуля)", color=INK, fontsize=10)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color(GRID)
ax.tick_params(colors=INK2, labelsize=9); ax.grid(True, color=GRID, lw=0.6, zorder=0)
x0, x1 = np.nanmin(R8) - 0.02, np.nanmax(R8) + 0.02; ax.set_xlim(x0, x1); ax.set_ylim(-0.02, 1.03)
ax.text(2.19, 1.012, "R₈ = 2.19 → зона риска", fontsize=9, color=INK2, ha="center", va="bottom", transform=ax.get_xaxis_transform(), clip_on=False)
ax.text(x1, f(cut) - 0.012, f"{cut * 100:.0f}% ", fontsize=9, color=INK2, ha="right", va="top")


def count(sel):
    return f"неуст. {int(((hard == 1) & sel).sum())} · погран. {int(((hard == -1) & sel).sum())} · уст. {int(((hard == 0) & sel).sum())}"


late, early = ok & (FF > cut), ok & (FF <= cut)
h, lb = ax.get_legend_handles_labels(); side.legend(h, lb, loc="upper left", frameon=False, fontsize=10, labelcolor=INK)
lines = [("Зона риска (справа от линии)", True), ("ответ появился поздно (выше пунктира):", False), ("   " + count(zone & late), False),
         ("ответ появился рано (ниже пунктира):", False), ("   " + count(zone & early), False), ("", False),
         ("Вне зоны риска (слева)", True), ("   " + count(~zone & ok), False), ("", False),
         (f"Без момента ответа: {int((~ok).sum())} задач", False), ("Пунктир — порог, найденный деревом", False), ("внутри зоны (для чтения картинки).", False)]
y = 0.70
for txt, bold in lines:
    side.text(0.0, y, txt, fontsize=10, color=INK if bold or txt.startswith("   ") else INK2, fontweight="bold" if bold else "normal",
              transform=side.transAxes, va="top"); y -= 0.058
fig.text(0.08, 0.955, "R₈ и момент появления ответа: каждая точка — задача", color=INK, fontsize=13, ha="left", va="center")
fig.savefig(sys.argv[2], facecolor=SURF)
print("cut", round(cut, 3), "zone late:", count(zone & late), "| zone early:", count(zone & early), "| outside:", count(~zone & ok),
      "| no moment:", int((~ok).sum()))
