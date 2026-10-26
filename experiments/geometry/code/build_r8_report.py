"""HTML report: anatomy of the R_w8 models (weights, decision rules, errors, raw per-task data).
usage: build_r8_report.py <tab_dir> <out.html>"""
import base64, csv, io, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

tab, out_html = sys.argv[1], sys.argv[2]
A = json.load(open(os.path.join(tab, "anatomy", "anatomy.json"), encoding="utf-8"))
T = list(csv.DictReader(open(os.path.join(tab, "anatomy", "per_task.csv"), encoding="utf-8")))
G = json.load(open(os.path.join(tab, "x7k_trace_grades.json"), encoding="utf-8"))
f = lambda r, k: float(r[k]) if r[k] not in ("", "None") else np.nan
R8 = np.array([f(r, "R8") for r in T]); N = np.array([f(r, "n_tokens") for r in T]); LN = np.log(N)
lab = np.array([r["label"] for r in T]); soft = np.array([1 - f(r, "robust_score") for r in T]); W = np.array([1 - f(r, "p_band") for r in T])
pst = np.array([f(r, "p_stumps") for r in T]); plr = np.array([f(r, "p_lr_r8") for r in T]); thr = A["thr"]
ba = np.array([f(r, "base_acc") for r in T]); wrong = np.array([G[r["task_id"]]["verdict"] != "correct" for r in T])
COL = {"robust": "#3b7dd8", "band": "#e0a030", "nonrobust": "#d0443e"}
NAME = {"robust": "устойчивая", "band": "пограничная", "nonrobust": "неустойчивая"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130, bbox_inches="tight"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


rng = np.random.default_rng(0)
order = ["robust", "band", "nonrobust"]

# 1. logistic curve p(R8) with tasks
b0, b1 = A["lr_r8"]["b0"], A["lr_r8"]["b1"]
fig, ax = plt.subplots(figsize=(9, 4.2))
g = np.linspace(R8.min() - .03, R8.max() + .03, 300)
ax.plot(g, 1 / (1 + np.exp(-(b0 + b1 * g))), color="#222", lw=2, label="модель: p = σ(b₀ + b₁·R₈)")
ax.axhline(thr, color="#888", ls="--", lw=1); ax.text(R8.min(), thr + .02, f"порог решения p = {thr:.3f} (доля неустойчивых)", color="#555", fontsize=9)
ax.axvline(A["lr_r8"]["r8_at_thr"], color="#888", ls=":", lw=1)
for k, yy in zip(order, (-.06, -.10, -.14)):
    m = lab == k
    ax.scatter(R8[m], np.full(m.sum(), yy) + rng.uniform(-.012, .012, m.sum()), s=14, color=COL[k], label=f"{NAME[k]} ({m.sum()})", alpha=.85)
ax.set_xlabel("R₈ (гладкость последнего слоя)"); ax.set_ylabel("вероятность «неустойчивая»"); ax.set_ylim(-.18, 1.0)
ax.legend(loc="upper left", fontsize=9, frameon=False)
img_curve = png(fig)

# 2. scatter len vs R8 with stumps surface
S = A["surface"]; LLg = np.array(S["len"]); RRg = np.array(S["r8"]); P = np.array(S["p_stumps"]); PL = np.array(S["p_lr"])
fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, PP, ttl in ((axs[0], P, "Бустинг на пнях (длина + R₈)"), (axs[1], PL, "Логистическая регрессия (длина + R₈)")):
    cs = ax.contourf(np.exp(LLg), RRg, PP, levels=[0, thr / 2, thr, .15, .3, .5, 1], colors=["#eef4fb", "#dce9f7", "#fbe3c8", "#f6c9a6", "#ef9b86", "#d0443e"], alpha=.75)
    ax.contour(np.exp(LLg), RRg, PP, levels=[thr], colors="k", linewidths=1.5)
    for k in order:
        m = lab == k
        ax.scatter(N[m], R8[m], s=22 if k != "robust" else 12, color=COL[k], edgecolor="white" if k != "robust" else "none", lw=.5, label=NAME[k], zorder=3)
    ax.set_xscale("log"); ax.set_xlabel("длина ответа, токенов (лог. шкала)"); ax.set_title(ttl, fontsize=12)
axs[0].set_ylabel("R₈"); axs[0].legend(loc="lower right", fontsize=9)
cb = fig.colorbar(cs, ax=axs, shrink=.8); cb.set_label("вероятность «неустойчивая»")
img_surface = png(fig)

# 3. stumps shape functions
st = A["stumps"]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].plot(np.exp(st["grid_len"]), st["f_len"], color="#555", lw=2); axs[0].set_xscale("log")
axs[0].set_xlabel("длина ответа, токенов"); axs[0].set_ylabel("вклад в лог-шансы"); axs[0].set_title("вклад длины", fontsize=11)
axs[1].plot(st["grid_r8"], st["f_r8"], color="#d0443e", lw=2); axs[1].set_xlabel("R₈"); axs[1].set_title("вклад R₈", fontsize=11)
for ax in axs:
    ax.axhline(0, color="#aaa", lw=.8)
img_shapes = png(fig)

# 4. decile composition
bins = A["bins"]
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(bins)); bott = np.zeros(len(bins))
for k, key in (("robust", "r"), ("band", "band"), ("nonrobust", "nr")):
    v = np.array([b[key] for b in bins]); ax.bar(x, v, bottom=bott, color=COL[k], label=NAME[k]); bott += v
ax.set_xticks(x, [f"{b['lo']:.2f}–{b['hi']:.2f}" for b in bins], rotation=35, fontsize=9)
ax.set_xlabel("десятые доли задач по R₈ (по 21 задаче)"); ax.set_ylabel("задач"); ax.legend(frameon=False, fontsize=9)
for i, b in enumerate(bins):
    ax.text(i, b["n"] + .3, f"~{b['mean_len']/1000:.0f}k", ha="center", fontsize=8, color="#555")
ax.set_title("Состав по R₈ (сверху — средняя длина ответа)", fontsize=11)
img_bins = png(fig)

# 5. OOF probabilities by label
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, k in enumerate(order):
    m = lab == k
    ax.scatter(pst[m], np.full(m.sum(), i) + rng.uniform(-.18, .18, m.sum()), s=16, color=COL[k], alpha=.85)
ax.axvline(thr, color="k", ls="--", lw=1); ax.text(thr, 2.45, " порог", fontsize=9)
ax.set_yticks(range(3), [NAME[k] for k in order]); ax.set_xlabel("вероятность «неустойчивая» на отложенных задачах (бустинг, 20 повторов 5-fold)")
img_oof = png(fig)

# 6. base accuracy vs R8
fig, ax = plt.subplots(figsize=(9, 4))
for k in order:
    m = lab == k
    ax.scatter(R8[m], ba[m] + rng.uniform(-.008, .008, m.sum()), s=18, color=COL[k], label=NAME[k], alpha=.85)
ax.scatter(R8[wrong], ba[wrong], s=70, facecolor="none", edgecolor="k", lw=1, label="этот ответ x7k неверный")
ax.axvline(2.19, color="#888", ls=":", lw=1)
ax.set_xlabel("R₈"); ax.set_ylabel("точность на исходной задаче (base_acc)"); ax.legend(fontsize=9, frameon=False, loc="lower left")
img_base = png(fig)

# 7. what-if grid from the fitted stumps model
X2 = np.c_[LN, R8]
mst = HistGradientBoostingClassifier(max_depth=1, max_iter=80, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=0)
mst.fit(np.vstack([X2, X2]), np.r_[np.ones(len(X2)), np.zeros(len(X2))], sample_weight=np.r_[soft * W, (1 - soft) * W])
lens = [2000, 4000, 8000, 16000, 32000, 64000]; r8s = [1.90, 2.00, 2.10, 2.15, 2.20, 2.25, 2.30, 2.40]
grid = [[float(mst.predict_proba([[np.log(L_), r]])[0, 1]) for L_ in lens] for r in r8s]
b0l, bl, br = A["lr_len_r8"]["b0"], A["lr_len_r8"]["b_len"], A["lr_len_r8"]["b_r8"]
grid_lr = [[1 / (1 + np.exp(-(b0l + bl * np.log(L_) + br * r))) for L_ in lens] for r in r8s]


def heat(gr):
    cells = []
    for r, row in zip(r8s, gr):
        tds = "".join(f'<td style="background:{"#d0443e" if v >= .5 else "#ef9b86" if v >= .3 else "#f6c9a6" if v >= .15 else "#fbe3c8" if v >= thr else "#e8f0fa"}">{v:.2f}</td>' for v in row)
        cells.append(f"<tr><th>R₈ = {r:.2f}</th>{tds}</tr>")
    return "<table class='heat'><tr><th></th>" + "".join(f"<th>{L_//1000}k ток.</th>" for L_ in lens) + "</tr>" + "".join(cells) + "</table>"


# confusion
cnt = {}
for r in T:
    cnt[r["outcome"]] = cnt.get(r["outcome"], 0) + 1
fn_rows = [r for r in T if r["outcome"] == "FN"]
fp_rows = sorted([r for r in T if r["outcome"] == "FP"], key=lambda r: -f(r, "p_stumps"))

# raw table
cols = ["task_id", "label", "outcome", "robust_score", "max_drop", "base_acc", "acc_typos", "acc_rename", "acc_rephrase", "acc_distract", "acc_domain",
        "n_tokens", "R8", "R8_think", "R8_last4096", "R4", "R64", "R512", "Rwin8", "entropy", "trace", "p_stumps", "p_lr_r8"]
hdr = {"task_id": "задача", "label": "метка", "outcome": "итог", "robust_score": "robust_score", "max_drop": "max_drop", "base_acc": "base_acc",
       "acc_typos": "опечатки", "acc_rename": "переим.", "acc_rephrase": "перефраз", "acc_distract": "отвлеч.", "acc_domain": "домен", "n_tokens": "токенов",
       "R8": "R₈", "R8_think": "R₈ размышл.", "R8_last4096": "R₈ посл.4096", "R4": "R₄", "R64": "R₆₄", "R512": "R₅₁₂", "Rwin8": "R₈ в окнах 2048",
       "entropy": "энтропия", "trace": "ответ x7k", "p_stumps": "p бустинг", "p_lr_r8": "p лог.регр."}
for r in T:
    r["trace"] = {"correct": "верный", "incorrect": "неверный", "no_answer": "нет ответа", "needs_llm": "неверный"}[G[r["task_id"]]["verdict"]]
def fmt(k, v):
    if v in ("", "None"):
        return ""
    if k in ("task_id", "label", "outcome", "trace", "n_tokens"):
        return v
    return f"{float(v):.3f}"
rows_html = "".join("<tr class='o-%s'>" % r["outcome"].replace("→", "_") + "".join(f"<td>{fmt(k, r[k])}</td>" for k in cols) + "</tr>" for r in sorted(T, key=lambda r: -f(r, "R8")))
table_html = "<table id='raw' class='raw'><thead><tr>" + "".join(f"<th onclick='sortT({i})'>{hdr[k]}</th>" for i, k in enumerate(cols)) + "</tr></thead><tbody>" + rows_html + "</tbody></table>"

fn_html = "".join(f"<li><code>{r['task_id']}</code>: R₈ = {f(r,'R8'):.3f}, {int(f(r,'n_tokens'))} токенов, max_drop = {f(r,'max_drop'):.2f}, base_acc = {f(r,'base_acc'):.2f}; точность по типам: опечатки {f(r,'acc_typos'):.2f}, переименование {f(r,'acc_rename'):.2f}, перефраз {f(r,'acc_rephrase'):.2f}, отвлечение {f(r,'acc_distract'):.2f}, домен {f(r,'acc_domain'):.2f}</li>" for r in fn_rows)

html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r8_report_template.html"), encoding="utf-8").read()
line_png = os.path.join(os.path.dirname(out_html), "r8_number_line.png")
img_line = "data:image/png;base64," + base64.b64encode(open(line_png, "rb").read()).decode() if os.path.exists(line_png) else ""
rep = dict(IMG_LINE=img_line, IMG_CURVE=img_curve, IMG_SURFACE=img_surface, IMG_SHAPES=img_shapes, IMG_BINS=img_bins, IMG_OOF=img_oof, IMG_BASE=img_base,
           HEAT_ST=heat(grid), HEAT_LR=heat(grid_lr), RAW_TABLE=table_html, FN_LIST=fn_html,
           B0=f"{b0:.2f}", B1=f"{b1:.2f}", R8THR=f"{A['lr_r8']['r8_at_thr']:.3f}", R8HALF=f"{A['lr_r8']['r8_at_half']:.3f}", THR=f"{thr:.3f}",
           B0L=f"{b0l:.2f}", BL=f"{bl:.3f}", BR=f"{br:.2f}",
           TP=str(cnt.get("TP", 0)), FN=str(cnt.get("FN", 0)), FP=str(cnt.get("FP", 0)), TN=str(cnt.get("TN", 0)), BNR=str(cnt.get("band→nr", 0)), BR_=str(cnt.get("band→r", 0)),
           NFP_HI=str(len(fp_rows)))
for k, v in rep.items():
    html = html.replace("{{" + k + "}}", v)
open(out_html, "w", encoding="utf-8").write(html)
print("written", out_html, len(html) // 1024, "KB")
