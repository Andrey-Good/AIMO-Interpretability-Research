"""Exp 14 figure: clusters ('кучки', strict stay points sp1) and the three kinds of transits on the path of a few tasks,
each next to its surrogate (same spectrum and linear correlations, clusters destroyed). Points = means of 256 (or 32)
tokens of the <think> part, layer 36; drawn in the first 3 of the task's 20 principal directions (clusters are found in
all 20).
usage: plot14.py <out.png> <scale p256|p32> <i> [<i> ...]"""
import os
import csv, json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import clusters14 as C

COL = {"same": "#2a78d6", "new": "#1baf7a", "old": "#eb6834"}
NAME = {"same": "обратно в ту же кучку", "new": "в новую кучку", "old": "в старую кучку"}
LAB = {r["task_id"]: r["hard_label"] for r in json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels_final.json"), encoding="utf-8"))["rows"]}
IDX = {r["i"]: r["task_id"] for r in json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json")))}
PRED = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "main-model", "main_predictions.csv"), encoding="utf-8"))}


def path_of(i, sur, rep):
    z = np.load(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom", "g%03d.npz") % i); te = int(z["think_end_pos"]); keep = z["keep36"]
    te = te if te >= 0 else len(keep)
    pos = np.where(keep[:te])[0]; P = z["proj36"][:te].astype(np.float64)[pos]
    if sur:
        P = C.surrogate(P, np.random.default_rng(1000 + i))
    X, rg = C.points(P, pos, rep, None)
    Y, _ = C.pca(X); lab = C.labels_sp(Y, C.TMIN[rep], 1.0)
    return Y, lab, C.visits(lab, 0)


def draw(ax, Y, lab, vis, title, tcol):
    ax.plot(*Y[:, :3].T, color="#c9c9c9", lw=0.6, zorder=1)
    inn = lab >= 0
    ax.scatter(*Y[inn, :3].T, c=np.arange(len(Y))[inn], cmap="viridis", s=7, depthshade=False, zorder=2)
    ax.scatter(*Y[~inn, :3].T, color="#555555", marker="x", s=6, lw=0.6, depthshade=False, zorder=2)
    seen = {vis[0][0]} if vis else set(); cnt = {"same": 0, "new": 0, "old": 0}
    for k in range(len(vis) - 1):
        p, q = vis[k][0], vis[k + 1][0]; typ = "same" if q == p else ("old" if q in seen else "new"); seen.add(q); cnt[typ] += 1
        seg = Y[vis[k][2] - 1:vis[k + 1][1] + 1, :3]
        ax.plot(*seg.T, color=COL[typ], lw=1.8, zorder=3)
    ax.scatter(*Y[0, :3], marker="s", color="#222222", s=28, zorder=4); ax.scatter(*Y[-1, :3], marker="*", color="#222222", s=80, zorder=4)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title("%s\nкучек %d, в кучках %.0f%% времени\nпереходы: в ту же %d, в новую %d, в старую %d" % (
        title, len({v[0] for v in vis}), 100 * inn.mean(), cnt["same"], cnt["new"], cnt["old"]), fontsize=8.5, loc="left", color=tcol)


def main(out, rep, *ii):
    ii = [int(x) for x in ii]; n = len(ii)
    fig = plt.figure(figsize=(11, 4.2 * n))
    for r, i in enumerate(ii):
        t = IDX[i]; lab = LAB[t]; p = PRED[t]
        name = {"nonrobust": "НЕУСТОЙЧИВАЯ", "robust": "устойчивая", "band": "пограничная"}[lab]
        col = {"nonrobust": "#b8322a", "robust": "#26456e", "band": "#6b6b6b"}[lab]
        Y, l, v = path_of(i, False, rep)
        draw(fig.add_subplot(n, 2, 2 * r + 1, projection="3d"), Y, l, v, "%s g%03d  R₈ %.2f, ответ на %s рассуждения, %d точек" % (
            name, i, float(p["R8"]), ("%.0f%%" % (100 * float(p["moment"]))) if p["moment"] else "—", len(Y)), col)
        Y, l, v = path_of(i, True, rep)
        draw(fig.add_subplot(n, 2, 2 * r + 2, projection="3d"), Y, l, v, "её суррогат (тот же R₈ и те же связи координат, кучки разрушены)", "#6b6b6b")
    hand = [plt.Line2D([], [], color=COL[k], lw=2.2, label=NAME[k]) for k in ("same", "new", "old")] + [
        plt.Line2D([], [], color="#555555", marker="x", ls="", label="точка пути (вне кучки)"),
        plt.Line2D([], [], color="#3b8b6e", marker="o", ls="", label="точка в кучке (цвет — время)")]
    head = 1.3 / (4.2 * n)
    fig.suptitle("Кучки (строгие стоянки) и переходы между ними. Точка — среднее по %s токенам, слой 36; квадрат — начало, звезда — конец <think>.\n"
                 "Кучки ищутся по 20 главным направлениям, рисунок — по первым трём, поэтому часть кучек на рисунке перекрывается." % rep[1:],
                 fontsize=10, y=0.998, va="top")
    fig.legend(handles=hand, loc="upper center", ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1 - 0.55 / (4.2 * n)))
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - head, bottom=0.01, wspace=0.02, hspace=0.22)
    fig.savefig(out, dpi=110, facecolor="white"); print("saved", out)
    timeline(out.replace(".png", "_timeline.png"), rep, ii)


def strip(ax, lab, vis, title, tcol):
    """time on x, the place (numbered by first visit) on y; transits coloured by kind"""
    order = {}
    for v in vis:
        order.setdefault(v[0], len(order))
    seen = set()
    for k, (p, a, b) in enumerate(vis):
        ax.plot([a, b - 1], [order[p]] * 2, color="#3b3b3b", lw=3.2, solid_capstyle="butt")
        if k + 1 < len(vis):
            q, a2 = vis[k + 1][0], vis[k + 1][1]; seen.add(p)
            typ = "same" if q == p else ("old" if q in seen else "new")
            ax.plot([b - 1, a2], [order[p], order[q]], color=COL[typ], lw=1.6)
    ax.set_xlim(0, len(lab)); ax.set_ylim(-0.8, max(len(order), 1) - 0.2)
    ax.set_xlabel("время (точки по порядку)", fontsize=8, color="#555555"); ax.set_ylabel("номер кучки", fontsize=8, color="#555555")
    ax.tick_params(labelsize=7, colors="#666666")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=8.5, loc="left", color=tcol)


def timeline(out, rep, ii):
    n = len(ii); fig, axes = plt.subplots(n, 2, figsize=(12, 2.3 * n + 0.9), squeeze=False)
    for r, i in enumerate(ii):
        t = IDX[i]; lab = LAB[t]; p = PRED[t]
        name = {"nonrobust": "НЕУСТОЙЧИВАЯ", "robust": "устойчивая", "band": "пограничная"}[lab]
        col = {"nonrobust": "#b8322a", "robust": "#26456e", "band": "#6b6b6b"}[lab]
        for c, sur in enumerate((False, True)):
            Y, l, v = path_of(i, sur, rep)
            ttl = ("%s g%03d  R₈ %.2f, ответ на %s рассуждения" % (name, i, float(p["R8"]), ("%.0f%%" % (100 * float(p["moment"]))) if p["moment"] else "—")
                   if not sur else "её суррогат")
            strip(axes[r, c], l, v, ttl, col if not sur else "#6b6b6b")
    hand = [plt.Line2D([], [], color=COL[k], lw=2, label=NAME[k]) for k in ("same", "new", "old")] + [plt.Line2D([], [], color="#3b3b3b", lw=3.2, label="пребывание в кучке")]
    fig.suptitle("Лента времени: в какой кучке находится модель (кучки пронумерованы по первому посещению; точка — %s токенов).\n"
                 "Ступенька вверх — новая кучка, вниз — возврат в старую, тот же уровень — возврат в ту же." % rep[1:], fontsize=10, y=0.998, va="top")
    fig.legend(handles=hand, loc="upper center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1 - 0.5 / (2.3 * n + 0.9)))
    fig.subplots_adjust(left=0.05, right=0.99, top=1 - 0.95 / (2.3 * n + 0.9), bottom=0.05, wspace=0.12, hspace=0.75)
    fig.savefig(out, dpi=110, facecolor="white"); print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
