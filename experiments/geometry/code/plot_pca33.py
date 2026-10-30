"""Exp 33, addendum: chart of the Olmo model against the number of principal components kept in L (pca33.npz -> pca33.png).
Top: change of AUC against the current model (L on 50 inputs = 50 components), leave-one-out with the 95% paired bootstrap band,
and the mean over the 200 splits on the third. Bottom: change of false alarms at 9 of 12 caught, leave-one-out, same band.
Palette: dataviz reference slots 1-2 (validated light: CVD dE 24.7, normal 33.6), surface #fcfcfb.
usage: plot_pca33.py <out_dir>"""
import os, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
LOO, THIRD = "#2a78d6", "#eb6834"


def main(out):
    z = np.load(os.path.join(out, "pca33.npz")); m = np.r_[z["m"], 50]
    da, lo, hi = np.r_[z["d_auc"], 0], np.r_[z["d_auc_lo"], 0], np.r_[z["d_auc_hi"], 0]
    dt = np.r_[z["d_third"], 0]; df, flo, fhi = np.r_[z["d_fa"], 0], np.r_[z["d_fa_lo"], 0], np.r_[z["d_fa_hi"], 0]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 2], hspace=0.12), facecolor=SURF)
    for a in (a1, a2):
        a.set_facecolor(SURF); a.grid(True, color=GRID, lw=1, ls="-"); a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False); a.axhline(0, color=INK2, lw=1, zorder=2)
        a.axvspan(11.5, 45.5, color=GRID, alpha=0.35, lw=0, zorder=0)
    a1.fill_between(m, lo, hi, color=LOO, alpha=0.14, lw=0, zorder=1)
    a1.plot(m, da, color=LOO, lw=2, zorder=3, label="leave-one-out (полоса — 95% бутстрэпа)")
    a1.plot(m, dt, color=THIRD, lw=2, zorder=3, label="на трети, среднее 200 разбиений")
    a1.plot([50], [0], "o", ms=8, color=INK, mec=SURF, mew=2, zorder=4)
    a1.annotate("сейчас: 50 входов", (50, 0), (47.5, -0.03), color=INK, fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    a1.text(28.5, 0.043, "плато 12–45: в пределах шума", color=INK2, fontsize=9, ha="center")
    a1.set_ylabel("Δ AUC итоговой модели\n(против нынешней)"); a1.set_ylim(-0.15, 0.07)
    a1.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    a2.fill_between(m, flo, fhi, color=LOO, alpha=0.14, lw=0, zorder=1, step="mid")
    a2.step(m, df, where="mid", color=LOO, lw=2, zorder=3)
    a2.plot([50], [0], "o", ms=8, color=INK, mec=SURF, mew=2, zorder=4)
    a2.set_ylabel("Δ ложных тревог из 120\nпри 9 из 12 пойманных"); a2.set_ylim(-9, 25)
    a2.set_xlabel("главных компонент в логрегрессии других моделей (из 50 её входов)")
    a2.set_xlim(0.5, 50.8); a2.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    fig.suptitle("Olmo: сколько главных компонент оставить в логрегрессии других моделей", x=0.075, ha="left", y=0.975,
                 fontsize=13, color=INK)
    fig.text(0.075, 0.905, "Ноль — нынешняя итоговая модель (50 входов = все 50 компонент).\nЧестный выбор числа компонент "
             "внутри каждого шага: leave-one-out %+.3f, на трети %+.3f." % (float(z["chosen_d_auc"]), float(z["chosen_d_third"])),
             color=INK2, fontsize=9, ha="left", linespacing=1.5)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.09)
    fig.savefig(os.path.join(out, "pca33.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main(sys.argv[1])
