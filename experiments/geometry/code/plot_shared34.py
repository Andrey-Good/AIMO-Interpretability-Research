"""Exp 34: one chart of the main checks (shared34.json, shared34_clean.json -> shared34.png).
Left: T2 - L of every target read on its own states, on each other network's states of the same problem and on their mean, next to
the 'label copy' B (mean max_drop of the other three networks); under every row own - others with the 3 tasks whose variants change
the answer excluded everywhere. Middle: T4 - L trained without the other networks' nonrobust rows on the target's nonrobust problems
(A1) against two controls: as many random rows dropped, or all rows of random problems. Right: the Olmo model refitted with the tasks
of broken variants excluded in every network, from training and evaluation, against every other triple (random sixes) of Olmo's 12
nonrobust tasks excluded the same way.
Palette: dataviz reference slots 1-2, surface #fcfcfb (as plot_pca33).
usage: plot_shared34.py <out_dir>"""
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, GRID, NULL = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#b4b3ad"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NETS = ("olmo", "deepseek", "qwen", "skywork")
NAME = {"olmo": "Olmo", "deepseek": "DeepSeek", "qwen": "Qwen", "skywork": "Skywork"}
TXT = lambda s: s.replace("-", "−")


def style(a):
    a.set_facecolor(SURF); a.grid(True, axis="x", color=GRID, lw=1); a.set_axisbelow(True); a.spines[["top", "right", "left"]].set_visible(False)
    a.tick_params(axis="y", length=0)


def main(out):
    r = json.load(open(os.path.join(out, "shared34.json"), encoding="utf-8")); v = json.load(open(os.path.join(out, "shared34_clean.json"), encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 7.2), gridspec_kw=dict(width_ratios=[1.15, 1.05, 1.15], wspace=0.34), facecolor=SURF)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.84, bottom=0.3)
    for a in (a1, a2, a3):
        style(a)
    ys = np.arange(len(NETS))[::-1]

    # T2
    for y, t in zip(ys, NETS):
        d = r["T2"][t]; nm, au = d["names"], d["auc"]; g = lambda k: au[nm.index(k)]
        oth = [m for m in NETS if m != t]; one = [g("on %s" % m) for m in oth]
        a1.plot([min(one + [g("own")]), max(one + [g("own")])], [y, y], color=GRID, lw=2, zorder=1)
        a1.scatter(one, [y] * 3, s=26, color=NULL, zorder=2, label="L на состояниях одной из других сетей" if y == ys[0] else None)
        a1.scatter([g("on others (mean)")], [y], s=70, facecolor=SURF, edgecolor=BLUE, lw=2, zorder=3, label="L на состояниях других (среднее)" if y == ys[0] else None)
        a1.scatter([g("own")], [y], s=70, color=BLUE, zorder=4, label="L на своих состояниях" if y == ys[0] else None)
        a1.scatter([r["B"][t]["mean max_drop"][0]], [y], marker="D", s=46, color=ORANGE, zorder=4, label="как другие сети справились с этой задачей (B)" if y == ys[0] else None)
        a1.text(0.205, y + 0.26, TXT("своё − чужое %+.3f [%+.3f; %+.3f]" % tuple(d["d"]["oth"])), fontsize=8, color=INK2)
        a1.text(0.205, y - 0.36, TXT("без 3 битых задач: %+.3f [%+.3f; %+.3f]" % tuple(v["S1"][t]["d"]["oth"])), fontsize=8, color=INK2)
    a1.set_yticks(ys); a1.set_yticklabels([NAME[t] for t in NETS]); a1.set_xlim(0.2, 1.0); a1.set_ylim(-0.6, len(NETS) - 0.35)
    a1.set_xlabel("AUC на метках сети-цели (leave-one-out)")
    a1.set_title("T2. L по своим состояниям сети или по чужим", loc="left", fontsize=11, color=INK)
    a1.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.5, labelcolor=INK, ncol=1)

    # T4
    for y, t in zip(ys, NETS):
        d = r["T4"][t]
        for off, k, col, lbl in ((0.13, "C1", NULL, "выброшено столько же случайных строк (5–95%)"), (-0.13, "C1t", INK2, "выброшены случайные задачи целиком (5–95%)")):
            lo, hi = np.percentile(d[k], [5, 95]); a2.plot([lo, hi], [y + off, y + off], color=col, lw=5, solid_capstyle="butt", alpha=0.75, zorder=2,
                                                          label=lbl if y == ys[0] else None)
        a2.plot([d["A0"]] * 2, [y - 0.3, y + 0.3], color=INK, lw=1.5, zorder=3, label="как сейчас" if y == ys[0] else None)
        a2.scatter([d["A1"]], [y], s=70, color=BLUE, zorder=4, label="без хрупких строк на хрупких задачах цели" if y == ys[0] else None)
    a2.set_yticks(ys); a2.set_yticklabels([NAME[t] for t in NETS]); a2.set_xlim(0.4, 1.0); a2.set_ylim(-0.6, len(NETS) - 0.35)
    a2.set_xlabel("AUC L на метках сети-цели (leave-one-out)")
    a2.set_title("T4. L без общих хрупких задач (почти без мощности)", loc="left", fontsize=11, color=INK)
    a2.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.5, labelcolor=INK, ncol=1)

    # the Olmo model without the tasks of broken variants, against other triples / sixes
    C = v["control"]; base = v["all tasks"]["olmo"]; bnm = base["names"]; rng = np.random.default_rng(0)
    rows = (("S1", "triple", "L", "L без 3 задач"), ("S1", "triple", "final", "итоговая\nбез 3 задач"), ("S2", "six", "L", "L без 6 задач"),
            ("S2", "six", "final", "итоговая\nбез 6 задач"))
    yy = np.arange(len(rows))[::-1]
    for y, (sn, kind, s, lbl) in zip(yy, rows):
        x = np.array([d[s] for d in C if d["kind"] == kind]); ref = [d for d in C if d["kind"] == sn][0][s]
        a3.scatter(x, y + rng.uniform(-0.22, 0.22, len(x)), s=10, color=NULL, alpha=0.8, lw=0, zorder=2,
                   label="исключена другая тройка (шестёрка) хрупких задач Olmo" if y == yy[0] else None)
        a3.plot([base["auc"][bnm.index("own" if s == "L" else "final")]] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.5, zorder=3,
                label="все задачи" if y == yy[0] else None)
        a3.scatter([ref], [y], s=80, color=BLUE if s == "L" else INK, marker="D", zorder=4,
                   label="исключены задачи с битыми вариантами" if y == yy[0] else None)
        a3.text(ref, y + 0.3, "%.2f, доля ниже %.0f%%" % (ref, 100 * np.mean(x < ref)), fontsize=8, color=INK2, ha="center")
    a3.set_yticks(yy); a3.set_yticklabels([q[3] for q in rows], fontsize=9); a3.set_xlim(0.2, 1.0); a3.set_ylim(-0.6, len(rows) - 0.3)
    a3.set_xlabel("AUC на оставшихся метках Olmo (leave-one-out)")
    a3.set_title("Olmo: задачи убраны из обучения и оценки", loc="left", fontsize=11, color=INK)
    a3.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.5, labelcolor=INK, ncol=1)

    fig.suptitle("Эксп. 34: хрупкие задачи у четырёх сетей почти одни и те же — что из этого следует", x=0.065, ha="left", y=0.975, fontsize=13, color=INK)
    fig.savefig(os.path.join(out, "shared34.png"), dpi=150, facecolor=SURF)


def relabel_chart(out):
    """shared34_relabel.json, shared34_clean.json -> shared34_relabel.png. Left: the Olmo model on the labels of the files and on the
    labels without the broken variants (A, B), with 95% intervals. Right: every triple of Olmo's nonrobust tasks excluded from training
    and evaluation - on the labels of the files (219 triples of 12) and under A (56 of 8); the triples with b84d marked"""
    r = json.load(open(os.path.join(out, "shared34_relabel.json"), encoding="utf-8")); v = json.load(open(os.path.join(out, "shared34_clean.json"), encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.42), facecolor=SURF)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.82, bottom=0.3)
    for a in (a1, a2):
        style(a)
    ver = (("label files", "метки файлов", NULL), ("A", "без битых вариантов (A)", BLUE), ("B", "и без спорных (B)", ORANGE))
    parts = (("own", "L"), ("final", "итоговая"), ("final without L", "итоговая без L")); yy = np.arange(len(parts))[::-1]
    for y, (k, lbl) in zip(yy, parts):
        for j, (vn, vl, col) in enumerate(ver):
            o = r["models"][vn]["olmo"]; i = o["names"].index(k); yj = y + (1 - j) * 0.22
            a1.plot(o["auc_ci"][i], [yj, yj], color=col, lw=2, zorder=2)
            a1.scatter([o["auc"][i]], [yj], s=55, color=col, zorder=3, label=vl if y == yy[0] else None)
    a1.set_yticks(yy); a1.set_yticklabels([p[1] for p in parts]); a1.set_xlim(0.2, 1.0); a1.set_ylim(-0.6, len(parts) - 0.4)
    a1.set_xlabel("AUC на метках Olmo (leave-one-out), 95%")
    a1.set_title("Модель Olmo на пересчитанных метках", loc="left", fontsize=11, color=INK)
    a1.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.5, labelcolor=INK, ncol=1)
    rng = np.random.default_rng(0); C = [d for d in v["control"] if d["kind"] == "triple"]; T = r["triples_A"]
    base = {("files", "L"): v["all tasks"]["olmo"]["auc"][0], ("files", "final"): v["all tasks"]["olmo"]["auc"][v["all tasks"]["olmo"]["names"].index("final")],
            ("A", "L"): r["models"]["A"]["olmo"]["metrics"]["own"][0], ("A", "final"): r["models"]["A"]["olmo"]["metrics"]["final"][0]}
    rows = ((C, "files", "L", "L, метки файлов:\n219 троек из 12"), (T, "A", "L", "L, версия A:\n56 троек из 8"),
            (C, "files", "final", "итоговая,\nметки файлов"), (T, "A", "final", "итоговая,\nверсия A"))
    yy = np.arange(len(rows))[::-1]
    for y, (D, vn, s, lbl) in zip(yy, rows):
        hb = np.array(["src_b84d9dc7" in d["tasks"] for d in D]); x = np.array([d[s] for d in D]); jit = y + rng.uniform(-0.25, 0.25, len(D))
        a2.scatter(x[~hb], jit[~hb], s=11, color=NULL, alpha=0.85, lw=0, zorder=2, label="тройка без b84d" if y == yy[0] else None)
        a2.scatter(x[hb], jit[hb], s=13, color=BLUE, alpha=0.85, lw=0, zorder=3, label="тройка с b84d" if y == yy[0] else None)
        a2.plot([base[(vn, s)]] * 2, [y - 0.33, y + 0.33], color=INK, lw=1.5, zorder=4, label="все задачи" if y == yy[0] else None)
    a2.set_yticks(yy); a2.set_yticklabels([q[3] for q in rows], fontsize=9); a2.set_xlim(0.2, 1.0); a2.set_ylim(-0.6, len(rows) - 0.4)
    a2.set_xlabel("AUC на оставшихся метках Olmo (leave-one-out)")
    a2.set_title("Тройка хрупких задач Olmo убрана из обучения и оценки", loc="left", fontsize=11, color=INK)
    a2.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.14), frameon=False, fontsize=8.5, labelcolor=INK, ncol=1)
    fig.suptitle("Эксп. 34, дополнение: метки без битых вариантов", x=0.13, ha="left", y=0.965, fontsize=13, color=INK)
    fig.savefig(os.path.join(out, "shared34_relabel.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main(sys.argv[1])
    if os.path.exists(os.path.join(sys.argv[1], "shared34_relabel.json")):
        relabel_chart(sys.argv[1])
