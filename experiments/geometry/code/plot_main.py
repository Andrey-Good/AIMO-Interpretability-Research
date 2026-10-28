"""Map of the main model for 00-ГЛАВНОЕ.md: x = R8, y = answer moment, dots = the 209 tasks by label, background = alarm
probability of the main model (depth-2 boosting, fitted on all tasks, averaged over the 8 block-border offsets), line = alarm
threshold; next to it the same for logistic regression (a straight border) for comparison.
usage: plot_main.py <out.png>"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt


def main(out):
    B = H.base(); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B)
    mom = B["moment"]; h = B["hard"]; R8 = B["R8"]; thr = B["thr"]
    gx, gy = np.meshgrid(np.linspace(1.6, 2.45, 220), np.linspace(-0.02, 1.02, 220)); G = np.c_[gx.ravel(), gy.ravel()]
    pg = np.mean([H.fit_predict("gb", np.c_[R["R8_off%d" % s], mom], B["soft"], B["W"], G, {}) for s in range(8)], 0).reshape(gx.shape)
    ok = np.isfinite(mom)
    pl = H.fit_predict("lr", np.c_[R8, mom][ok], B["soft"][ok], B["W"][ok], G, {}).reshape(gx.shape)
    col = {0: "#26456e", -1: "#8a8a8a", 1: "#b8322a"}; name = {0: "устойчивые", -1: "пограничные", 1: "неустойчивые"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, P, ttl in ((axes[0], pg, "Основная модель: бустинг глубины 2 (среднее по 8 сдвигам)"),
                       (axes[1], pl, "Для сравнения: логистическая регрессия\n(прямая в шкале рангов, здесь изогнута; хуже: LL 0.218)")):
        im = ax.pcolormesh(gx, gy, P, cmap="Oranges", vmin=0, vmax=0.5, shading="auto", alpha=0.85)
        cs = ax.contour(gx, gy, P, levels=[thr], colors="#7a2a00", linewidths=1.6)
        ax.clabel(cs, fmt={thr: "порог тревоги"}, fontsize=8)
        ax.axvline(H.ZONE, color="#555555", lw=0.8, ls=":"); ax.text(H.ZONE + 0.005, 1.0, "зона риска →", fontsize=8, color="#555555", va="top")
        for lab in (0, -1, 1):
            v = (h == lab) & ok; kw = dict(s=24 if lab else 18, label="%s (%d)" % (name[lab], v.sum()), zorder=3)
            kw.update(facecolors="none", edgecolors=col[lab], linewidths=0.9) if lab == 0 else kw.update(color=col[lab], edgecolors="white", linewidths=0.6)
            ax.scatter(np.clip(R8[v], 1.6, 2.45), mom[v], **kw)
        ax.set_xlim(1.6, 2.45); ax.set_ylim(-0.02, 1.02); ax.set_xlabel("R₈ — насколько далеко блуждает рассуждение")
        ax.set_title(ttl, fontsize=10, loc="left"); ax.tick_params(labelsize=8)
    axes[0].set_ylabel("момент ответа — доля рассуждения до первого появления ответа")
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02); cb.set_label("вероятность неустойчивости", fontsize=8); cb.ax.tick_params(labelsize=7)
    h_, l_ = axes[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "Без момента ответа (%d задач) не показаны; R₈ < 1.6 прижаты к левому краю." % (~ok).sum(), fontsize=7.5, color="#666666")
    fig.subplots_adjust(left=0.06, right=0.86, bottom=0.17, top=0.9, wspace=0.05)
    fig.savefig(out, dpi=110, facecolor="white"); print("saved", out, "thr %.3f" % thr)


if __name__ == "__main__":
    main(sys.argv[1])
