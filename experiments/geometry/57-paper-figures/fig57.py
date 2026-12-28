"""Exp 57: two figures for the paper on the current labels (v2, O_0.20). CPU, cached features only.

Fig. 1 (section 4): DeepSeek, every task a point, R8 (A36_R_w8, x) against the answer moment (final_first_rel, y, square-root
scale). Lines R8 = 2.19 and moment = 0.09, both chosen earlier on all tasks (exp 11 / 53); the picture illustrates, not estimates.
Counts per region are printed and saved so the caption can quote them (must match exp 53, column O_0.20 v2).

Fig. C (appendix C): spectrum of the slow-variance ratio, AUC of R_w (layer 36) against w for DeepSeek and Qwen, one measure for both:
AUC over same-source pairs on O_0.20 (screen19.Screen.auc_s, as exp 55), with the 2.5-97.5% band of 5000 label permutations inside
each source (seed 0). Reproduces exp 55 at w = 4/16/32/64. Also the length-free version (rank of R_w freed from a linear fit on
rank(log length), as screen19 *_sl), because at large w R_w follows length (Spearman up to 0.9) and length alone predicts Qwen.

usage: fig57.py [out_dir]"""
import os, sys, csv, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
import harness12 as H, screen19 as S19
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches
from scipy.stats import rankdata, spearmanr

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LAB = os.path.join(REPO, "experiments", "labels", "02-regraded-20261031", "org-style")
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
ZONE, MOM, NPERM = 2.19, 0.09, 5000
WS = [4, 8, 16, 32, 64, 128, 256, 512]
TAB = {"deepseek": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab"), "qwen": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "qwen-tab")}

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#a3a29c"


def org20(net, ids):
    O = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LAB, "org-%s.csv" % net), encoding="utf-8"))}
    return np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_0.20"]] for t in ids])


def auc(y, x):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x))


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.5, zorder=0)


# ------------------------------------------------------------------ figure 1
def fig1(res):
    B = H.base(); ids = B["ids"]; R8, mo = B["R8"], B["moment"]; y = org20("deepseek", ids)
    zone, ok = R8 > ZONE, np.isfinite(mo); late = ok & (mo > MOM); early = ok & (mo <= MOM)
    cnt = lambda s: dict(fragile=int(((y == 1) & s).sum()), excluded=int(((y == -1) & s).sum()), robust=int(((y == 0) & s).sum()))
    zm = zone & ok & (y >= 0)
    r = dict(n=len(ids), n_fragile=int((y == 1).sum()), n_robust=int((y == 0).sum()), n_excluded=int((y == -1).sum()),
             zone=cnt(zone), outside=cnt(~zone), zone_late=cnt(zone & late), zone_early=cnt(zone & early),
             outside_with_moment=cnt(~zone & ok), no_moment=cnt(~ok),
             auc_in_zone_R8=auc(y[zm] == 1, R8[zm]), auc_in_zone_moment=auc(y[zm] == 1, mo[zm]),
             median_moment_zone_false_alarms=float(np.median(mo[zone & ok & (y == 0)])),
             median_moment_zone_fragile=float(np.median(mo[zone & ok & (y == 1)])))
    res["fig1"] = r; print("fig1", json.dumps(r, ensure_ascii=False), flush=True)

    f = lambda v: np.sqrt(np.clip(v, 0, 1))
    fig, ax = plt.subplots(figsize=(5.5, 2.15)); fig.subplots_adjust(left=0.105, right=0.985, bottom=0.19, top=0.82)
    x0, x1 = np.nanmin(R8) - 0.01, np.nanmax(R8) + 0.01
    ax.axvspan(ZONE, x1 + 1, color="#f1f0ec", lw=0, zorder=0.5)
    for lab, nm, col, mk, s, zo, fc in ((0, "устойчивые", GRAY, "o", 9, 2, GRAY), (-1, "исключённые", ORANGE, "s", 11, 3, "none"),
                                        (1, "хрупкие", BLUE, "D", 20, 4, BLUE)):
        sel = (y == lab) & ok
        ax.scatter(R8[sel], f(mo[sel]), s=s, marker=mk, facecolors=fc, edgecolors=col if fc == "none" else "white",
                   linewidths=0.8 if fc == "none" else 0.4, zorder=zo, label="%s (%d)" % (nm, sel.sum()))
    ax.axvline(ZONE, color=INK2, lw=0.8, zorder=1); ax.plot([ZONE, ax.get_xlim()[1] + 1], [f(MOM)] * 2, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ticks = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    ax.set_yticks(f(np.array(ticks))); ax.set_yticklabels(["%g" % (v * 100) + r"%" for v in ticks])
    ax.set_xlim(x0, x1); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$R_8$", color=INK, fontsize=9, labelpad=1); ax.set_ylabel("момент ответа", color=INK, fontsize=9)
    style(ax)
    ax.text(ZONE + 0.004, 1.035, r"зона риска, $R_8 > 2.19$", fontsize=8, color=INK2, ha="left", va="bottom", clip_on=False)
    ax.text(x1 - 0.003, f(MOM) + 0.012, r"9%", fontsize=8, color=INK2, ha="right", va="bottom")
    h, lb = ax.get_legend_handles_labels()
    fig.legend(h[::-1], lb[::-1], loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.53, 1.0),
               handletextpad=0.3, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "fig1_r8_moment." + ext))
    plt.close(fig)


# ------------------------------------------------------------------ figure C: spectrum
def figC(res):
    out = {}
    for net in ("deepseek", "qwen"):
        ids, cols, fam, data = S19.load_tables(TAB[net]); ids = list(ids); y = org20(net, ids)
        src = np.array([i.startswith("text_") for i in ids]).astype(int)
        sc = S19.Screen(np.zeros(len(ids), int), np.zeros(len(ids)), y, np.zeros(len(ids)), NPERM, src, seed=0)
        pos, neg = y == 1, y == 0; d = {"n": len(ids), "n_fragile": int(pos.sum()), "n_robust": int(neg.sum()), "w": {}}
        ln = data["loglen"]; d["auc_length"] = round(float(sc.auc_s(ln, pos, neg)[0]), 3)
        for w in WS:
            f = data["A36_R_w%d" % w]; ok = np.isfinite(f)
            # length-free version: rank of R_w minus its linear fit on rank(length) (as screen19 *_sl and recheck53)
            Z = np.c_[np.ones(ok.sum()), rankdata(ln[ok])]; rr = rankdata(f[ok]); lf = np.full(len(f), np.nan)
            lf[ok] = rr - Z @ np.linalg.lstsq(Z, rr, rcond=None)[0]
            d["w"][w] = {"rho_length": round(float(spearmanr(f[ok], ln[ok]).statistic), 3), "nan": int((~ok).sum())}
            for tag, v in (("raw", f), ("length_free", lf)):
                a = sc.auc_s(v, pos, neg); real = float(a[0]); null = a[1:][np.isfinite(a[1:])]
                d["w"][w][tag] = dict(auc=round(real, 3), null_q025=round(float(np.percentile(null, 2.5)), 3),
                                      null_q975=round(float(np.percentile(null, 97.5)), 3),
                                      p_high=round(float((1 + (null >= real).sum()) / (1 + len(null))), 4),
                                      p_low=round(float((1 + (null <= real).sum()) / (1 + len(null))), 4))
        out[net] = d; print("spectrum", net, json.dumps(d), flush=True)
    res["figC"] = out

    fig, ax = plt.subplots(figsize=(4.6, 2.5)); fig.subplots_adjust(left=0.12, right=0.98, bottom=0.17, top=0.86)
    xs = np.array(WS, float)
    for net, nm, col, mk, ly in (("deepseek", "DeepSeek", BLUE, "o", 0.93), ("qwen", "Qwen", ORANGE, "s", 0.24)):
        d = out[net]["w"]; g = lambda tag, k: np.array([d[w][tag][k] for w in WS])
        ax.fill_between(xs, g("length_free", "null_q025"), g("length_free", "null_q975"), color=col, alpha=0.12, lw=0, zorder=1)
        ax.plot(xs, g("raw", "auc"), color=col, lw=0.9, ls=(0, (3, 2)), zorder=2)
        ax.plot(xs, g("length_free", "auc"), color=col, lw=1.6, marker=mk, ms=4, mec="white", mew=0.5, zorder=3)
        ax.text(3.75, ly, "%s, %d хрупких" % (nm, out[net]["n_fragile"]), color=INK, fontsize=8, va="center", ha="left")
    ax.axhline(0.5, color=INK2, lw=0.6, zorder=2)
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(w) for w in WS]); ax.minorticks_off()
    ax.set_xlim(3.4, 600); ax.set_ylim(0.15, 1.0)
    ax.set_xlabel(r"окно $w$, токенов", color=INK, fontsize=9, labelpad=1); ax.set_ylabel(r"AUC $R_w$", color=INK, fontsize=9)
    style(ax)
    hl = [Line2D([], [], color=INK2, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.5), Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2))),
          matplotlib.patches.Patch(color=INK2, alpha=0.2, lw=0)]
    fig.legend(hl, ["без вклада длины", "как есть", "95% перестановок"], loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.55, 1.0), handlelength=2.2, handletextpad=0.4, columnspacing=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "figC_rw_spectrum." + ext), bbox_inches=None)
    plt.close(fig)


if __name__ == "__main__":
    res = {"labels": LAB, "label_rule": "O_0.20 v2", "zone": ZONE, "moment_cut": MOM, "nperm": NPERM, "seed": 0}
    fig1(res); figC(res)
    json.dump(res, open(os.path.join(OUT, "fig57.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
