"""Exp 33, addendum 2: chart of L's weights (weights33.json -> weights33.png).
Top: the 50 weights of L (logit per sd of the input), sorted by size; colour - whether the weight has the sign of the lens.
Bottom left: what is dropped when L keeps the first m components - share of the inputs' variance, of L on the other models' rows
and of L on Olmo's tasks. Bottom right: effective number of weights of L on m components against m (no penalty = m).
Palette: dataviz reference slots 1-2, surface #fcfcfb (as plot_pca33).
usage: plot_weights33.py <out_dir>"""
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def style(a):
    a.set_facecolor(SURF); a.grid(True, color=GRID, lw=1, ls="-"); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)


def main(out):
    r = json.load(open(os.path.join(out, "weights33.json"), encoding="utf-8")); W, C = r["weights"], r["components"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(10, 8.4), facecolor=SURF); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.42, wspace=0.28)
    a1, a2, a3 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for a in (a1, a2, a3):
        style(a)

    w, lens = np.array(W["weight"]), np.array(W["lens"]); k = np.arange(1, 51); agree = np.sign(w) == np.sign(lens)
    a1.axhline(0, color=INK2, lw=1, zorder=2)
    a1.bar(k[agree], w[agree], width=0.72, color=BLUE, zorder=3, label="знак как у линзы (%d)" % agree.sum())
    a1.bar(k[~agree], w[~agree], width=0.72, color=ORANGE, zorder=3, label="знак против линзы — поправка (%d)" % (~agree).sum())
    a = np.abs(w); top10 = a[:10].sum() / a.sum()
    a1.axvspan(0.5, 10.5, color=GRID, alpha=0.45, lw=0, zorder=0)
    a1.text(8.2, -0.93, "первые 10 входов —\n%.0f%% суммарного веса" % (100 * top10), ha="center", va="bottom", color=INK2, fontsize=9)
    small = int((a < a[0] / 10).sum())
    a1.text(50.4, 0.72, "%d входов весят меньше 1/10 наибольшего;\nбез любого одного входа L коррелирует с нынешней не ниже %.2f" % (
        small, min(W["drop_r"])), ha="right", va="top", color=INK2, fontsize=9)
    a1.set_xlim(0.3, 50.7); a1.set_xticks([1, 10, 20, 30, 40, 50]); a1.set_ylim(-1.0, 0.8)
    a1.set_xlabel("вход L, по убыванию |веса|"); a1.set_ylabel("вес: логит на одно\nстандартное отклонение")
    a1.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    a1.set_title("50 входов L: веса неравные, но ни один вход не главный", loc="left", fontsize=11, color=INK)

    m = np.arange(0, 51); var = np.r_[0, np.cumsum(C["var"])]; lv = np.r_[0, np.cumsum(C["L_var"])]
    a2.plot(m, 100 * (1 - var), color=INK2, lw=1.5, ls="--", zorder=3, label="разброс самих 50 входов")
    a2.plot(m, 100 * (1 - lv), color=BLUE, lw=2, zorder=3, label="L на строках других моделей")
    a2.plot(m, 100 * np.array(C["tail"]), color=ORANGE, lw=2, zorder=3, label="L на задачах Olmo")
    for mm in (15, 25):
        a2.axvline(mm, color=GRID, lw=1.5, zorder=1)
        a2.text(mm + 0.6, 92, "%d" % mm, color=INK2, fontsize=9)
    a2.set_xlim(0, 50); a2.set_ylim(0, 100); a2.set_xticks([0, 10, 20, 30, 40, 50])
    a2.set_xlabel("сколько первых компонент оставить (m)"); a2.set_ylabel("что выбрасывается, %")
    a2.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK, bbox_to_anchor=(1.0, 0.86))
    a2.set_title("L живёт в первых компонентах", loc="left", fontsize=11, color=INK)

    rf = r["refit"]; ms = np.array(sorted(int(x) for x in rf)); df = np.array([rf[str(x)][4] for x in ms])
    a3.plot([0, 50], [0, 50], color=INK2, lw=1.5, ls="--", zorder=2)
    a3.text(23, 30, "без штрафа: m весов", color=INK2, fontsize=9, rotation=39, rotation_mode="anchor")
    a3.plot(ms, df, "o-", color=BLUE, lw=2, ms=6, mec=SURF, mew=1.5, zorder=3, label="L на m компонентах, C = 0.1")
    ks = np.array([10, 25, 40]); dk = np.array([r["df"]["top %d inputs" % x] for x in ks])
    a3.plot(ks, dk, "s", color=ORANGE, ms=7, mec=SURF, mew=1.5, zorder=4, label="L на первых k входах")
    a3.annotate("сейчас: %.0f" % df[-1], (50, df[-1]), (41, 13), color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    a3.set_xlim(0, 52); a3.set_ylim(0, 52); a3.set_xticks([0, 10, 20, 30, 40, 50])
    a3.set_xlabel("компонент (m) или входов (k)"); a3.set_ylabel("эффективное число весов")
    a3.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
    a3.set_title("Штраф делает из 50 входов ~%.0f весов" % df[-1], loc="left", fontsize=11, color=INK)

    fig.suptitle("Olmo: логрегрессия других моделей (L) — веса и главные компоненты", x=0.075, ha="left", y=0.985, fontsize=13, color=INK)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.07)
    fig.savefig(os.path.join(out, "weights33.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main(sys.argv[1])
