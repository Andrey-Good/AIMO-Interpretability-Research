"""Exp 58: draft figures for the paper, for Andrey to look at and decide which to keep. CPU, no activations needed.

Sources (all already in the repo):
  A  noise ceiling   : best single feature vs best on permuted labels, and "of 30 best" (exp 37, 39, 40, 42 reports;
                       the same numbers as Table 3 of the paper)
  B  label noise     : exact binomial probability that a task with NO fragility (same accuracy p on the original and on
                       all 5 types) gets the hard label O_0.20, for fixed budgets n0/nk (no adaptive top-up)
  C  overlap matrix  : O_0.20 labels of the 4 models on the 24 tasks fragile for at least one model (org-style CSVs)
  D  K-fold curves   : Olmo, numbers from exp 41 README (T.20, T.10, L.10)
  1  fig. 1 redrawn  : R8 and moment per task from main-model/main_predictions.csv (same values as exp 57), classes recoloured
  C' fig. C redrawn  : from exp 57 fig57.json, band caption fixed, length AUC marked

usage: fig58.py [out_dir]"""
import os, sys, csv, json, numpy as np
from math import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

HERE = os.path.dirname(os.path.abspath(__file__))
GEO = os.path.join(HERE, "..")
REPO = os.path.abspath(os.path.join(GEO, "..", ".."))
LAB = os.path.join(REPO, "experiments", "labels", "02-regraded-20261031", "org-style")
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY, LGRAY = "#2a78d6", "#eb6834", "#6f6e69", "#c9c8c2"
RES = {}
LANG, SUF = "ru", ""
EN = {"AUC лучшего одиночного признака на трети": "AUC of the best single feature on the third",
      r"из 30 лучших держат AUC $\geq$ 0.60": r"of top 30, keeping AUC $\geq$ 0.60",
      "данные, выше шума": "data, above noise", "данные, в шуме": "data, within noise", "шум, медиана": "noise, median",
      "шум, медиана–95%": "noise, median to 95%",
      "исключённые": "excluded", "устойчивые": "robust", "хрупкие": "fragile", "момент ответа": "answer moment",
      r"зона риска, $R_8 > 2.19$": r"risk zone, $R_8 > 2.19$",
      "выше 9%%:\nхрупких %d\nустойчивых %d": "above 9%%:\nfragile %d\nrobust %d",
      "ниже 9%%:\nхрупких %d\nустойчивых %d": "below 9%%:\nfragile %d\nrobust %d",
      "%s, %d хрупких": "%s, %d fragile", r"окно $w$, токенов": r"window $w$, tokens", "без вклада длины": "length removed",
      "как есть": "raw", "уровень случайности": "chance level",
      "для сравнения, AUC одного признака «длина рассуждения»: DeepSeek %.2f, Qwen %.2f":
          "for comparison, AUC of reasoning length alone: DeepSeek %.2f, Qwen %.2f",
      "хрупкая\nу сетей:": "fragile for\nmodels:", "хрупкая": "fragile", "исключена": "excluded", "устойчивая": "robust",
      "каждый столбец — одна задача; показаны все 24 из 209, хрупкие хотя бы у одной сети":
          "each column is one problem; shown are all 24 of 209 problems fragile for at least one model"}


def tr(s):
    return EN[s] if LANG == "en" else s


def style(ax, grid=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid:
        ax.grid(True, color=GRID, lw=0.5, zorder=0)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, name + "." + ext))
    plt.close(fig)


def jload(p):
    return json.loads(open(os.path.join(GEO, p), encoding="utf-8").read().replace("NaN", "null"))


def org(net):
    return {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LAB, "org-%s.csv" % net), encoding="utf-8"))}


# ------------------------------------------------------------------ A: noise ceiling
def figA():
    rows = []  # (name, n_fragile, best_real, null_median, null_95, top30_real, top30_null_median, top30_p)
    for nm, nf, f, key in (("Qwen", 5, "39-qwen-rework/report_qwen.json", None), ("Olmo", 8, "37-olmo-rebuild/report_olmo.json", None),
                           ("Skywork", 10, "42-skywork-singles/sky42.json", "0.20 own"),
                           ("DeepSeek", 16, "40-deepseek-combos/report_deepseek.json", None),
                           (r"Skywork, $\mathrm{O}_{0.10}$", 27, "42-skywork-singles/sky42.json", "0.10 own")):
        d = jload(f)
        if key is None:
            s = d["screen"]["own"]; t30, t30n, t30p = s["top30"][1], s["top30_null_med"][1], s["top30_p"][1]
            best = None
        else:
            s = d["screen"][key]; r10 = [r for r in s["rows"] if r["pp"] == 10][0]
            t30, t30n, t30p, best = r10["top30"], r10["top30_null_med"], r10["top30_p"], s["best"]
        rows.append([nm, nf, best, s["best_null"][0], s["best_null"][1], t30, t30n, t30p])
    # best real for exp 37/39/40 is not stored under "best" in the reports; take it from the paper table (same experiments)
    paper_best = {"Qwen": 0.957, "Olmo": 0.892, "DeepSeek": 0.917}
    for r in rows:
        if r[2] is None:
            r[2] = paper_best[r[0]]
    RES["A"] = [dict(zip(["net", "n_fragile", "best", "null_med", "null_95", "top30", "top30_null_med", "top30_p"], r)) for r in rows]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 1.95), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.22))
    fig.subplots_adjust(left=0.2, right=0.9, bottom=0.21, top=0.82)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        sig = r[2] > r[4]
        a1.plot([r[3], r[4]], [y, y], color=LGRAY, lw=5, solid_capstyle="butt", zorder=2)
        a1.plot([r[3]], [y], marker="|", color=GRAY, ms=9, mew=1.2, zorder=3)
        a1.plot([r[2]], [y], marker="o", ms=5.5, color=BLUE if sig else INK2, mec="white", mew=0.5, zorder=4)
        a2.plot([r[6]], [y], marker="|", color=GRAY, ms=9, mew=1.2, zorder=3)
        a2.plot([r[6], r[5]], [y, y], color=LGRAY, lw=0.8, zorder=2)
        a2.plot([r[5]], [y], marker="o", ms=5.5, color=BLUE if r[7] <= 0.05 else INK2, mec="white", mew=0.5, zorder=4)
        a2.text(26, y, ("p = %.3f" if 0.045 <= r[7] < 0.05 else "p = %.2f") % r[7], fontsize=7.5, color=INK2, va="center", ha="left", clip_on=False)
    a1.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    a1.set_xlim(0.47, 1.0); a1.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a1.set_yticks(ys); a1.set_yticklabels(["%s (%d)" % (r[0], r[1]) for r in rows], fontsize=8)
    a1.set_xlabel(tr("AUC лучшего одиночного признака на трети"), fontsize=8.5, labelpad=1)
    a2.set_xlim(0, 25); a2.set_xticks([0, 5, 10, 15, 20])
    a2.set_xlabel(tr(r"из 30 лучших держат AUC $\geq$ 0.60"), fontsize=8.5, labelpad=1)
    for a in (a1, a2):
        style(a); a.tick_params(axis="y", length=0); a.set_ylim(-0.6, len(rows) - 0.4)
    h = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=5.5), Line2D([], [], marker="o", ls="", color=INK2, mec="white", ms=5.5),
         Line2D([], [], marker="|", ls="", color=GRAY, ms=9, mew=1.2), mpatches.Patch(color=LGRAY, lw=0)]
    fig.legend(h, [tr(s) for s in ("данные, выше шума", "данные, в шуме", "шум, медиана", "шум, медиана–95%")], loc="upper center", ncol=4,
               frameon=False, fontsize=8, bbox_to_anchor=(0.55, 1.01), handletextpad=0.3, columnspacing=1.0)
    save(fig, "figA_noise_ceiling" + SUF)


# ------------------------------------------------------------------ B: binomial false fragility
def p_false_fragile(p, n0, nk, K=5, t=0.20):
    pb = lambda n, s: comb(n, s) * p ** s * (1 - p) ** (n - s)
    tot = 0.0
    for s0 in range(n0 + 1):
        a0 = s0 / n0
        q = sum(pb(nk, sk) for sk in range(nk + 1) if a0 - sk / nk >= t - 1e-12)
        tot += pb(n0, s0) * (1 - (1 - q) ** K)
    return tot


def figB():
    budgets = [(4, 5, "4 и 5 (первый шаг)", INK), (16, 10, "16 и 10", BLUE), (32, 30, "32 и 30 (максимум добора)", ORANGE)]
    ps = np.linspace(0.70, 0.999, 200)
    RES["B"] = {"%d/%d" % (n0, nk): {"%.2f" % p: round(p_false_fragile(p, n0, nk), 4) for p in (0.80, 0.90, 0.95, 0.99)} for n0, nk, _, _ in budgets}
    fig, ax = plt.subplots(figsize=(4.6, 2.75)); fig.subplots_adjust(left=0.17, right=0.97, bottom=0.2, top=0.76)
    for n0, nk, nm, col in budgets:
        ax.plot(ps, 100 * np.array([p_false_fragile(p, n0, nk) for p in ps]), color=col, lw=1.5, label=nm)
    ax.set_xlim(0.70, 1.0); ax.set_ylim(0, 100)
    ax.set_xticks([0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]); ax.set_xticklabels(["70%", "75%", "80%", "85%", "90%", "95%", "100%"])
    ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xlabel("как часто сеть решает задачу верно\n(одинаково на оригинале и на всех переформулировках)", fontsize=8.5, labelpad=2)
    ax.set_ylabel("как часто такая задача\nполучит метку «хрупкая»", fontsize=8.5)
    style(ax)
    fig.text(0.55, 0.985, "Задача на самом деле не хрупкая. Как часто её пометят хрупкой?",
             fontsize=8.5, ha="center", va="top", color=INK)
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.57, 0.93), handlelength=1.6,
               title="сколько ответов собрано на оригинал и на каждый тип переформулировки", title_fontsize=8)
    save(fig, "figB_false_fragile")


# ------------------------------------------------------------------ C: overlap matrix
def figC_matrix():
    nets = ["deepseek", "skywork", "olmo", "qwen"]; names = ["DeepSeek", "Skywork", "Olmo", "Qwen"]
    L = {n: org(n) for n in nets}
    ids = sorted(L["deepseek"])
    lab = {t: [L[n][t]["org_hard_0.20"] for n in nets] for t in ids}
    frag = [t for t in ids if "nonrobust" in lab[t]]
    cnt = {t: lab[t].count("nonrobust") for t in frag}
    order = sorted(frag, key=lambda t: (-cnt[t], [0 if v == "nonrobust" else 1 for v in lab[t]], t))
    qwen_in_ds = all(lab[t][0] == "nonrobust" for t in frag if lab[t][3] == "nonrobust")
    RES["C"] = dict(n_any=len(frag), n_2plus=sum(c >= 2 for c in cnt.values()), n_all4=sum(c == 4 for c in cnt.values()),
                    qwen_subset_of_deepseek=qwen_in_ds, n_text_source=sum(t.startswith("text_") for t in frag))
    fig, ax = plt.subplots(figsize=(5.5, 1.55)); fig.subplots_adjust(left=0.13, right=0.99, bottom=0.12, top=0.68)
    for j, t in enumerate(order):
        for i, v in enumerate(lab[t]):
            y = len(nets) - 1 - i
            if v == "nonrobust":
                ax.scatter(j, y, s=42, marker="s", color=BLUE, lw=0, zorder=3)
            elif v == "excluded":
                ax.scatter(j, y, s=30, marker="s", facecolors="none", edgecolors=GRAY, lw=0.7, zorder=3)
            else:
                ax.scatter(j, y, s=5, marker="o", color=LGRAY, lw=0, zorder=3)
    b = 0
    for c in (4, 3, 2, 1):
        k = sum(1 for t in order if cnt[t] == c)
        if k:
            ax.text(b + (k - 1) / 2, len(nets) - 0.25, str(c), fontsize=8, color=INK, ha="center", va="bottom")
            if b:
                ax.axvline(b - 0.5, color=GRID, lw=0.8, zorder=1)
        b += k
    ax.text(-0.9, len(nets) - 0.25, tr("хрупкая\nу сетей:"), fontsize=8, color=INK, ha="right", va="bottom", linespacing=0.95)
    ax.text((len(order) - 1) / 2, -0.75, tr("каждый столбец — одна задача; показаны все 24 из 209, хрупкие хотя бы у одной сети"),
            fontsize=7.8, color=INK2, ha="center", va="top")
    ax.set_yticks(range(len(nets))); ax.set_yticklabels(names[::-1], fontsize=8)
    ax.set_xticks([]); ax.set_xlim(-0.7, len(order) - 0.3); ax.set_ylim(-0.6, len(nets) + 0.3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="y", length=0, colors=INK2)
    h = [Line2D([], [], marker="s", ls="", color=BLUE, ms=6), Line2D([], [], marker="s", ls="", mfc="none", mec=GRAY, ms=5.5),
         Line2D([], [], marker="o", ls="", color=LGRAY, ms=3)]
    fig.legend(h, [tr(s) for s in ("хрупкая", "исключена", "устойчивая")], loc="upper right", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.99, 1.02), handletextpad=0.2, columnspacing=1.0)
    save(fig, "figC_overlap_matrix" + SUF)


# ------------------------------------------------------------------ D: K-fold curves (Olmo)
def figD():
    xs = [2, 3, 5, 10, 128]
    curves = [("тройка признаков, веса на $\\mathrm{O}_{0.20}$ (сигнала нет)", [0.552, 0.459, 0.364, 0.280, 0.323], INK2, "-"),
              ("тройка, отобранная на всех задачах, $\\mathrm{O}_{0.10}$ (трети: 0.546)", [0.487, 0.555, 0.633, 0.664, 0.806], ORANGE, "-"),
              ("перенос L из других сетей", [0.678, 0.739, 0.762, 0.807, 0.800], BLUE, "-")]
    RES["D"] = {c[0]: c[1] for c in curves}
    fig, ax = plt.subplots(figsize=(4.4, 2.35)); fig.subplots_adjust(left=0.12, right=0.98, bottom=0.17, top=0.76)
    for nm, v, col, ls in curves:
        ax.plot(range(5), v, color=col, lw=1.5, marker="o", ms=4, mec="white", mew=0.5, label=nm)
    ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks(range(5)); ax.set_xticklabels(["K = 2", "3", "5", "10", "LOO"])
    ax.set_ylim(0.2, 0.9); ax.set_ylabel("AUC, Olmo (8 хрупких)", fontsize=8.5)
    ax.set_xlabel("больше задач в обучающей части →", fontsize=8.5, labelpad=1)
    style(ax)
    fig.legend(loc="upper center", ncol=1, frameon=False, fontsize=7.8, bbox_to_anchor=(0.55, 1.01), handlelength=1.6)
    save(fig, "figD_kfold_curves")


# ------------------------------------------------------------------ 1: fig. 1 redrawn
def fig1():
    ZONE, MOM = 2.19, 0.09
    P = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(GEO, "main-model", "main_predictions.csv"), encoding="utf-8"))}
    O = org("deepseek"); ids = sorted(P)
    R8 = np.array([float(P[t]["R8"]) for t in ids])
    mo = np.array([float(P[t]["moment"]) if P[t]["moment"] not in ("", "nan", "NaN") else np.nan for t in ids])
    y = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_0.20"]] for t in ids])
    ok = np.isfinite(mo); zone = R8 > ZONE; late = ok & (mo > MOM); early = ok & (mo <= MOM)
    c = lambda s: dict(fragile=int(((y == 1) & s).sum()), robust=int(((y == 0) & s).sum()), excluded=int(((y == -1) & s).sum()))
    RES["fig1"] = dict(zone_late=c(zone & late), zone_early=c(zone & early), zone=c(zone), outside=c(~zone), no_moment=c(~ok))
    f = lambda v: np.sqrt(np.clip(v, 0, 1))
    fig, ax = plt.subplots(figsize=(5.5, 2.3)); fig.subplots_adjust(left=0.105, right=0.84, bottom=0.18, top=0.83)
    x0, x1 = np.nanmin(R8) - 0.01, np.nanmax(R8) + 0.01
    ax.axvspan(ZONE, x1 + 1, color="#f4f3ef", lw=0, zorder=0.5)
    for lab, nm, kw, zo in ((-1, "исключённые", dict(s=10, marker="o", facecolors="none", edgecolors=LGRAY, linewidths=0.6), 2),
                            (0, "устойчивые", dict(s=11, marker="o", facecolors=GRAY, edgecolors="white", linewidths=0.3), 3),
                            (1, "хрупкие", dict(s=22, marker="D", facecolors=BLUE, edgecolors="white", linewidths=0.4), 4)):
        sel = (y == lab) & ok
        ax.scatter(R8[sel], f(mo[sel]), zorder=zo, label="%s (%d)" % (tr(nm), sel.sum()), **kw)
    ax.axvline(ZONE, color=INK2, lw=0.8, zorder=1)
    ax.plot([ZONE, x1 + 1], [f(MOM)] * 2, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ticks = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
    ax.set_yticks(f(np.array(ticks))); ax.set_yticklabels(["%g" % (v * 100) + r"%" for v in ticks])
    ax.set_xlim(x0, x1); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$R_8$", fontsize=9, labelpad=1); ax.set_ylabel(tr("момент ответа"), fontsize=9)
    style(ax)
    zl, ze = RES["fig1"]["zone_late"], RES["fig1"]["zone_early"]
    bx = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    ax.text(x1 + 0.006, (1 + f(MOM)) / 2, tr("выше 9%%:\nхрупких %d\nустойчивых %d") % (zl["fragile"], zl["robust"]), fontsize=7.8,
            color=INK, ha="left", va="center", clip_on=False)
    ax.text(x1 + 0.006, f(MOM) / 2, tr("ниже 9%%:\nхрупких %d\nустойчивых %d") % (ze["fragile"], ze["robust"]), fontsize=7.8,
            color=INK, ha="left", va="center", clip_on=False)
    ax.text(ZONE + 0.004, 1.035, tr(r"зона риска, $R_8 > 2.19$"), fontsize=7.8, color=INK2, ha="left", va="bottom", clip_on=False)
    h, lb = ax.get_legend_handles_labels()
    fig.legend(h[::-1], lb[::-1], loc="upper left", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.09, 1.0),
               handletextpad=0.3, columnspacing=1.4)
    save(fig, "fig1_r8_moment_v2" + SUF)


# ------------------------------------------------------------------ C': spectrum redrawn
def figC_spectrum():
    out = jload("57-paper-figures/fig57.json")["figC"]; WS = [4, 8, 16, 32, 64, 128, 256, 512]
    fig, ax = plt.subplots(figsize=(4.8, 2.75)); fig.subplots_adjust(left=0.115, right=0.98, bottom=0.155, top=0.78)
    xs = np.array(WS, float)
    for net, nm, col, mk, ly in (("deepseek", "DeepSeek", BLUE, "o", 0.95), ("qwen", "Qwen", ORANGE, "s", 0.22)):
        d = out[net]["w"]; g = lambda tag, k: np.array([d[str(w)][tag][k] for w in WS])
        ax.fill_between(xs, g("length_free", "null_q025"), g("length_free", "null_q975"), color=col, alpha=0.12, lw=0, zorder=1)
        ax.plot(xs, g("raw", "auc"), color=col, lw=0.9, ls=(0, (3, 2)), zorder=2)
        ax.plot(xs, g("length_free", "auc"), color=col, lw=1.6, marker=mk, ms=4, mec="white", mew=0.5, zorder=3)
        ax.text(3.75, ly, tr("%s, %d хрупких") % (nm, out[net]["n_fragile"]), color=INK, fontsize=8, va="center", ha="left")
    ax.axhline(0.5, color=INK2, lw=0.6, zorder=2)
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(w) for w in WS]); ax.minorticks_off()
    ax.set_xlim(3.4, 600); ax.set_ylim(0.15, 1.0)
    ax.set_xlabel(tr(r"окно $w$, токенов"), fontsize=9, labelpad=1); ax.set_ylabel(r"AUC $R_w$", fontsize=9)
    style(ax)
    hl = [Line2D([], [], color=INK2, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.5), Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 2))),
          mpatches.Patch(color=INK2, alpha=0.2, lw=0)]
    fig.legend(hl, [tr("без вклада длины"), tr("как есть"), tr("уровень случайности")], loc="upper center", ncol=3, frameon=False,
               fontsize=8, bbox_to_anchor=(0.54, 1.0), handlelength=2.2, handletextpad=0.4, columnspacing=1.4)
    fig.text(0.54, 0.875, tr("для сравнения, AUC одного признака «длина рассуждения»: DeepSeek %.2f, Qwen %.2f")
             % (out["deepseek"]["auc_length"], out["qwen"]["auc_length"]), fontsize=8, color=INK2, ha="center", va="center")
    save(fig, "figC_rw_spectrum_v2" + SUF)


if __name__ == "__main__":
    figA(); figB(); figC_matrix(); figD(); fig1(); figC_spectrum()
    LANG, SUF = "en", "_en"   # English versions of the two figures that went into the paper
    figA(); fig1(); figC_spectrum(); figC_matrix()
    json.dump(RES, open(os.path.join(OUT, "fig58.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(RES, ensure_ascii=False, indent=1))
