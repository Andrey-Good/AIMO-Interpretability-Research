"""Exp 33, addendum 2: chart of the noise check (bump33.npz -> bump33.png).
Top: AUC difference with the current model against m (blue) and null curves - the same difference after every task's two scores
(with m components and now) are swapped at random (grey): what the curve looks like when m does not matter.
Middle: the same difference in pairs of a nonrobust and a robust task of the same source, split into the one nonrobust task that
gains most at 12 ... 25 and the other 11.
Bottom: false alarms against now at k of the 12 nonrobust caught, k = 6 ... 12 (the chart of pca33 shows k = 9); clipped at +-5.
Palette: dataviz reference slots 1-2, diverging blue - grey - orange, surface #fcfcfb (as plot_pca33).
usage: plot_bump33.py <out_dir>"""
import os, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm

SURF, INK, INK2, GRID, NULL = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#b4b3ad"
BLUE, ORANGE = "#2a78d6", "#eb6834"
N_NULL = 15


def style(a):
    a.set_facecolor(SURF); a.grid(True, color=GRID, lw=1, ls="-"); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)


def main(out):
    z = np.load(os.path.join(out, "bump33.npz")); m = z["m"]; G = z["gain"]; den = int(z["den"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 10.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 2.2, 1.7], hspace=0.32), facecolor=SURF)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.06)
    for a in (a1, a2):
        style(a); a.axhline(0, color=INK2, lw=1, zorder=2); a.axvspan(11.5, 25.5, color=GRID, alpha=0.35, lw=0, zorder=0)

    for k in range(N_NULL):
        a1.plot(m, z["null_auc"][k], color=NULL, lw=1, zorder=1, label="шум: у каждой задачи оценки двух моделей\nслучайно поменяны местами (%d из 2000)" % N_NULL if k == 0 else None)
    a1.plot(m, z["d_auc"], color=BLUE, lw=2.2, zorder=3, label="наша кривая (leave-one-out)")
    a1.set_ylim(-0.06, 0.06); a1.set_ylabel("Δ AUC против нынешней")
    a1.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    a1.set_title("Кривые шума такие же гладкие и так же долго держатся по одну сторону нуля", loc="left", fontsize=11, color=INK)
    a1.text(18.5, 0.051, "12–25", color=INK2, fontsize=9, ha="center")

    q = int(np.argmax(G[11:25].sum(0))); one, rest = G[:, q], G.sum(1) - G[:, q]
    a2.step(m, rest, where="mid", color=BLUE, lw=2, zorder=3, label="остальные 11 хрупких задач вместе")
    a2.step(m, one, where="mid", color=ORANGE, lw=2, zorder=4, label="одна хрупкая задача (сейчас %d-я по оценке)" % int(z["rank_now"][q]))
    a2.set_ylabel("пар «хрупкая выше устойчивой»\nпротив нынешней (из %d)" % den); a2.set_ylim(-10, 12)
    a2.text(49.5, -9.3, "при 1–9 компонентах остальные задачи теряют до %d пар — за краем" % int(-rest[:9].min()), color=INK2, fontsize=8.5, ha="right")
    a2.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    a2.set_title("Из чего сложен подъём: одна задача обходит 3–4 устойчивые, остальные перетасовываются", loc="left", fontsize=11, color=INK)

    F = z["fa_levels"].T; cm = LinearSegmentedColormap.from_list("div", [BLUE, "#e9e8e4", ORANGE]); lv = np.arange(-5.5, 6.5, 1)
    im = a3.pcolormesh(np.r_[m - 0.5, m[-1] + 0.5], np.arange(5.5, 13.5), np.clip(F, -5, 5), cmap=cm, norm=BoundaryNorm(lv, cm.N), edgecolors=SURF, linewidth=0.6)
    a3.set_yticks(range(6, 13)); a3.set_yticklabels(["%d из 12" % k for k in range(6, 13)], fontsize=8.5); a3.invert_yaxis()
    a3.spines[["top", "right", "left", "bottom"]].set_visible(False); a3.tick_params(length=0)
    a3.set_title("Ложные тревоги против нынешней при k из 12 пойманных: «минус» и «плюс» гуляют по порогам и m", loc="left", fontsize=11, color=INK)
    cb = fig.colorbar(im, ax=a3, pad=0.01, fraction=0.03, ticks=[-5, -3, -1, 0, 1, 3, 5]); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK2, length=0); cb.set_label("меньше — лучше", color=INK2, fontsize=8.5)
    a3.set_xlim(0.5, 50.5); a3.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    a3.set_xlabel("главных компонент в логрегрессии других моделей (из 50 её входов)")
    for a in (a1, a2):                         # keep the line panels as wide as the heat map with its colour bar
        p, p3 = a.get_position(), a3.get_position(); a.set_position([p.x0, p.y0, p3.width, p.height])

    fig.suptitle("Olmo: подъём на 12–25 компонентах — закономерность или шум", x=0.075, ha="left", y=0.985, fontsize=13, color=INK)
    fig.savefig(os.path.join(out, "bump33.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main(sys.argv[1])
