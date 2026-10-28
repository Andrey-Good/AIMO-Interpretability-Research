"""Exp 16, descriptive part (labels used only to describe): how R8 splits into 'inside the clusters' and 'between the clusters',
medians by label, links with length and R8; figure: R8_in vs R8_between (Gaussian-mixture clusters, mean over the 8 offsets).
usage: desc16.py <f16.csv> <out.json> <out.png>"""
import json, sys, numpy as np
import harness12 as H
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SPLIT = ("k", "in", "between", "eta2", "wid_max", "wid_min", "wid_big", "r8c_wmean", "r8c_max", "r8c_min", "dist_mean", "dist_min", "sep")
TR = ["p8_%s_%s%s" % (a, q, m) for a in ("sp", "sp1") for q in ("ret", "same", "old", "ppp") for m in ("", "_win", "_z", "_sur")]


def main(f16, out, png):
    B = H.base(); F = H.read_feats(f16, B); h = B["hard"]; L = B["loglen"]; z = (B["R8"] > H.ZONE) & (h >= 0)
    grp = {"robust": h == 0, "band": h == -1, "nonrobust": h == 1}
    mean_off = lambda stem: np.nanmean(np.stack([F["%s_o%d" % (stem, s)] for s in range(8)]), 0)
    rows = {}
    def describe(name, x):
        ok = np.isfinite(x); m = ok & (h >= 0); mz = ok & z
        rows[name] = dict({g: round(float(np.nanmedian(x[v])), 3) for g, v in grp.items()},
                          rho_len=round(float(spearmanr(x[ok], L[ok]).statistic), 2), rho_R8=round(float(spearmanr(x[ok], B["R8"][ok]).statistic), 2),
                          auc=round(float(roc_auc_score(h[m], x[m])), 3), auc_zone=round(float(roc_auc_score(h[mz], x[mz])), 3), n=int(ok.sum()))
    describe("R8", B["R8"])
    for c in ("gmm", "km2", "km4", "km8"):
        for k in SPLIT:
            if "%s_%s_o0" % (c, k) in F:
                describe("%s_%s" % (c, k), mean_off("%s_%s" % (c, k)))
    for k in ("top1", "top3", "pr", "n50"):
        describe("dir_" + k, mean_off("dir_" + k))
    for k in TR:
        if k in F:
            describe(k, F[k])
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("%-22s %8s %8s %9s %6s %6s %6s %6s" % ("feature", "robust", "band", "nonrob", "r_len", "r_R8", "auc", "auc_z"))
    for k, r in rows.items():
        print("%-22s %8.3f %8.3f %9.3f %6.2f %6.2f %6.3f %6.3f" % (k, r["robust"], r["band"], r["nonrobust"], r["rho_len"], r["rho_R8"], r["auc"], r["auc_zone"]))
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    x, y, e2, rc = mean_off("gmm_in"), mean_off("gmm_between"), mean_off("gmm_eta2"), mean_off("gmm_r8c_wmean")
    col = {"robust": "#26456e", "band": "#8a8a8a", "nonrobust": "#b8322a"}
    name = {"robust": "устойчивые", "band": "пограничные", "nonrobust": "неустойчивые"}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.4))
    for g in ("robust", "band", "nonrobust"):
        v = grp[g]; kw = dict(s=26, alpha=0.85, label="%s (%d)" % (name[g], v.sum()))
        if g == "robust":
            kw.update(facecolors="none", edgecolors=col[g], linewidths=0.9)
        else:
            kw.update(color=col[g], edgecolors="white", linewidths=0.5, zorder=3)
        ax[0].scatter(x[v], y[v], **kw); ax[1].scatter(B["R8"][v], e2[v], **kw)
    x0, x1 = np.nanmin(x) - 0.03, np.nanmax(x) + 0.03; ytop = np.nanmax(y) * 1.1
    xs = np.linspace(x0, x1, 50)
    for r in (1.8, 2.0, H.ZONE, 2.4):
        zone = r == H.ZONE; c = "#c47a1c" if zone else "#b0b0b0"
        ax[0].plot(xs, r - xs, ls="-" if zone else "--", lw=0.9 if zone else 0.7, color=c, zorder=0)
        xt = r - ytop                                   # where the line enters through the top edge
        if x0 < xt < x1:
            ax[0].text(xt, ytop, ("R₈ = %.2f (зона риска)" if zone else "R₈ = %.1f") % r, fontsize=7.5, color=c if zone else "#888888",
                       rotation=-38, ha="left", va="top")
    ax[0].set_xlim(x0, x1); ax[0].set_ylim(-0.02, ytop)
    ax[0].set_xlabel("R₈ внутри кучек — ширина кучек"); ax[0].set_ylabel("R₈ между кучками — разнесённость центров")
    ax[0].set_title("R₈ = внутри + между", fontsize=10.5, loc="left")
    ax[1].axvline(H.ZONE, color="#c47a1c", lw=0.9); ax[1].text(H.ZONE + 0.01, -0.01, "зона риска →", fontsize=7.5, color="#c47a1c", va="bottom")
    ax[1].set_xlabel("R₈"); ax[1].set_ylabel("доля R₈ между кучками")
    ax[1].set_title("Доля блуждания, приходящаяся на «между кучками»", fontsize=10.5, loc="left")
    for a in ax:
        a.grid(alpha=0.25, lw=0.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8)
    h_, l_ = ax[1].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=9, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("Кучки — смесь гауссиан по BIC без учёта времени; среднее по 8 сдвигам границ блоков", fontsize=9, color="#555555", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95)); fig.savefig(png, dpi=110, facecolor="white"); print("saved", png)


if __name__ == "__main__":
    main(*sys.argv[1:4])
