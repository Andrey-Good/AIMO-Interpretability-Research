"""Exp 56a (Andrey 05.11): why do our hard labels not predict the official train-main-v2 labels (AUC ~0.52) while the final
models trained on our labels do (~0.82)? Check: our CONTINUOUS label scores (soft label, org-style score, max_drop) against the
official labels, on the same rows as the hard labels and on all rows.
Rows: $AIMO_DATA/official-labels/train_main_v2_mapped.csv (ids and labels only), the four Small networks, task among our 209
tasks of that network. Coding as exp 49: strict = is_robust "False" -> 1 (nonrobust), "True" -> 0, grey (empty) dropped;
sensitivity grey -> nonrobust (49 rows).
Our labels: experiments/labels/02-regraded-20261031 (current version): ours/labels-<net>.csv (soft: 1 - robust_score, p_nonrobust),
org-style/org-<net>.csv (hard O_0.10 / O_0.20, 1 - org_score_0.20, max_drop).
Reference: exp 41 final models, final-models/final_predictions.csv p_nonrobust_in_sample (the version used in exp 49).
Score of a row: the raw score (all scores here are on one scale across the networks) and, as exp 49, the percentile rank among the
network's own 209 tasks. AUC over all row pairs; 95% interval by bootstrap over problems (task_id), 2000 draws.
usage: agree56.py"""
import csv, json, os
import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TM = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "official-labels", "train_main_v2_mapped.csv")
LAB = os.path.join(ROOT, "experiments", "labels", "02-regraded-20261031")
FP = os.path.join(ROOT, "experiments", "geometry", "final-models", "final_predictions.csv")
NETS = ("qwen", "skywork", "olmo", "deepseek")
MID = {"Qwen/Qwen3.5-4B": "qwen", "Skywork/Skywork-OR1-Math-7B": "skywork", "allenai/Olmo-3-7B-Think": "olmo",
       "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "deepseek"}
VER = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10", "skywork": "L3 .20"}
HARD = {"robust": 0.0, "nonrobust": 1.0}


def read(path):
    return {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}


def auc(x, y):
    p, n = x[y == 1], x[y == 0]
    if not len(p) or not len(n):
        return float("nan")
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def boot(x, y, prob, n=2000, seed=56):
    rng = np.random.default_rng(seed); u = np.unique(prob); idx = {p: np.flatnonzero(prob == p) for p in u}; out = []
    for _ in range(n):
        take = np.concatenate([idx[p] for p in rng.choice(u, len(u))]); a = auc(x[take], y[take])
        if a == a:
            out.append(a)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    ours = {m: read(os.path.join(LAB, "ours", "labels-%s.csv" % m)) for m in NETS}
    org = {m: read(os.path.join(LAB, "org-style", "org-%s.csv" % m)) for m in NETS}
    pred = {}
    for r in csv.DictReader(open(FP, encoding="utf-8")):
        if r["version"] == VER[r["network"]]:
            pred[(r["network"], r["task_id"])] = float(r["p_nonrobust_in_sample"])
    rows = []
    for r in csv.DictReader(open(TM, encoding="utf-8")):
        m = MID.get(r["model_id"])
        if m is None or r["task_id"] not in ours[m]:
            continue
        rows.append(dict(net=m, task=r["task_id"], off={"True": 0, "False": 1, "": -1}[r["is_robust"]]))
    net = np.array([r["net"] for r in rows]); prob = np.array([r["task"] for r in rows]); off = np.array([r["off"] for r in rows])
    # raw scores, higher = nonrobust
    raw = {
        "hard O_0.10": [HARD.get(org[r["net"]][r["task"]]["org_hard_0.10"], np.nan) for r in rows],
        "hard O_0.20": [HARD.get(org[r["net"]][r["task"]]["org_hard_0.20"], np.nan) for r in rows],
        "soft 1-robust_score": [1 - float(ours[r["net"]][r["task"]]["robust_score"]) for r in rows],
        "soft p_nonrobust": [float(ours[r["net"]][r["task"]]["p_nonrobust"]) for r in rows],
        "org 1-score_0.20": [1 - float(org[r["net"]][r["task"]]["org_score_0.20"]) for r in rows],
        "max_drop": [float(org[r["net"]][r["task"]]["max_drop"]) for r in rows],
        "exp41 p_in_sample": [pred.get((r["net"], r["task"]), np.nan) for r in rows],
    }
    raw = {k: np.array(v, float) for k, v in raw.items()}
    # percentile rank among the network's own tasks (as exp 49), for the continuous scores
    pop = {}
    for k, src in (("soft 1-robust_score", lambda m: [1 - float(v["robust_score"]) for v in ours[m].values()]),
                   ("org 1-score_0.20", lambda m: [1 - float(v["org_score_0.20"]) for v in org[m].values()]),
                   ("max_drop", lambda m: [float(v["max_drop"]) for v in org[m].values()]),
                   ("exp41 p_in_sample", lambda m: [p for (n_, t), p in pred.items() if n_ == m])):
        pc = np.full(len(rows), np.nan)
        for m in NETS:
            allv = np.sort(np.array(src(m), float)); sel = net == m
            pc[sel] = (np.searchsorted(allv, raw[k][sel], "left") + np.searchsorted(allv, raw[k][sel], "right")) / (2 * len(allv))
        pop[k + " (pct in net)"] = pc
    scores = {**raw, **pop}
    codings = {"strict43": off.astype(float), "grey_N49": np.where(off < 0, 1, off).astype(float)}
    subsets = {"rows with O_0.20": np.isfinite(raw["hard O_0.20"]), "rows with O_0.10": np.isfinite(raw["hard O_0.10"]),
               "all rows": np.ones(len(rows), bool)}
    out = dict(rows=dict(total=len(rows), strict=int((off >= 0).sum()), nonrobust=int((off == 1).sum()), grey=int((off < 0).sum()),
                         by_net={m: int((net == m).sum()) for m in NETS}), results={})
    print(out["rows"])
    for cn, y in codings.items():
        for sn, s in subsets.items():
            key = "%s | %s" % (cn, sn); res = {}
            for k, x in scores.items():
                m = s & (y >= 0) & np.isfinite(x)
                if m.sum() < 5 or len(np.unique(y[m])) < 2:
                    continue
                res[k] = dict(n=int(m.sum()), N=int((y[m] == 1).sum()), auc=auc(x[m], y[m]), ci95=boot(x[m], y[m], prob[m]))
            out["results"][key] = res
            print("\n" + key)
            for k, v in res.items():
                print("  %-36s n %2d N %2d  AUC %.3f [%.2f; %.2f]" % (k, v["n"], v["N"], v["auc"], *v["ci95"]))
    # paired bootstrap over problems: AUC(exp 41, pct in net) - AUC(our soft label, pct in net), strict rows
    y = codings["strict43"]; m = y >= 0; a, b = scores["exp41 p_in_sample (pct in net)"], scores["soft 1-robust_score (pct in net)"]
    rng = np.random.default_rng(57); u = np.unique(prob[m]); idx = {p: np.flatnonzero(m & (prob == p)) for p in u}; d = []
    for _ in range(2000):
        t = np.concatenate([idx[p] for p in rng.choice(u, len(u))]); v = auc(a[t], y[t]) - auc(b[t], y[t])
        if v == v:
            d.append(v)
    out["diff_exp41_minus_soft_strict43"] = dict(diff=auc(a[m], y[m]) - auc(b[m], y[m]), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    print("\nexp 41 minus soft label (pct in net), strict 43 rows:", out["diff_exp41_minus_soft_strict43"])
    # cross-tables: official (strict robust / strict nonrobust / nonrobust with grey) x our hard label (robust / nonrobust / excluded)
    out["crosstab"] = {}
    for h in ("hard O_0.10", "hard O_0.20"):
        o = raw[h]; ct = {}
        for nm, mm in (("official robust", off == 0), ("official nonrobust", off == 1), ("official nonrobust or grey", off != 0)):
            ct[nm] = dict(n=int(mm.sum()), robust=int((o[mm] == 0).sum()), nonrobust=int((o[mm] == 1).sum()), excluded=int(np.isnan(o[mm]).sum()))
        out["crosstab"][h] = ct; print("cross-table", h, ct)
    json.dump(out, open(os.path.join(HERE, "agree56.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
