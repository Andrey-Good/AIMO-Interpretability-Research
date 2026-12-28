"""Extra organizer-style labels for all four models: export_org.py -> org-style-labels/org-<model>.csv + README.md

Organizer rule (recovered from aimo-interp/baselines data/math-robust-*.csv and HF aimo-interp/val-sample):
robust = no errors at all (base and every perturbed answer correct); nonrobust = some type's absolute drop >= threshold;
everything in between is excluded. The organizers use threshold .50; here .10 / .20 / .30.

Per threshold: org_hard_<thr> in {robust, nonrobust, excluded} from the observed answers, and org_score_<thr> =
P(drop < thr) under the same Empirical-Bayes posterior as our labels (labels.py, kappa from labels-<model>.json).
Our own labels (labels-<model>.csv, DeepSeek labels_final.csv) are not touched.
"""
import collections
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
OUT = f"{HERE}/org-style-labels"
TY = ("typos", "rename", "rephrase", "distract", "domain")
THR = (.10, .20, .30)


def counts_multi(model):
    C = {c["condition_id"]: c for c in json.load(open(f"{HERE}/conditions.json", encoding="utf-8"))}
    obs = collections.defaultdict(list)
    for cid, ok, _, _ in json.load(open(f"{HERE}/grades-{model}.json")).values():
        c = C[cid]
        obs[(c["task_id"], "orig" if c["is_original"] else c["perturbation_type"])].append(ok)
    rows = []
    for t in sorted({k[0] for k in obs}):
        if obs[(t, "orig")] and all(obs[(t, ty)] for ty in TY):
            rows.append((t, sum(obs[(t, "orig")]), len(obs[(t, "orig")]),
                         {ty: sum(obs[(t, ty)]) for ty in TY}, {ty: len(obs[(t, ty)]) for ty in TY}))
    return rows, json.load(open(f"{HERE}/labels-{model}.json"))["kappa"]


def counts_deepseek():
    src = json.load(open(f"{R}/v2-runs-20261021/labels6_pass3.json", encoding="utf-8"))["rows"]
    rows = [(r["task_id"], round(r["base_acc"] * r["base_n"]), r["base_n"],
             {t: round(r["type_acc"][t] * r["type_n"][t]) for t in TY}, dict(r["type_n"])) for r in src]
    return rows, 5  # kappa of labels_final (labels_eb.py on labels6_pass3.json)


os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
summary = []
for model in ("deepseek", "qwen", "skywork", "olmo"):
    rows, kappa = counts_deepseek() if model == "deepseek" else counts_multi(model)
    out = []
    for t, kb, nb, k, n in rows:
        pb = rng.beta(.5 + kb, .5 + nb - kb, 4000).clip(1e-4, 1 - 1e-4)
        m = np.min(np.stack([rng.beta(kappa * pb + k[ty], kappa * (1 - pb) + n[ty] - k[ty]) for ty in TY]), 0)
        drop = pb - m
        obs_drop = kb / nb - min(k[ty] / n[ty] for ty in TY)
        no_errors = kb == nb and all(k[ty] == n[ty] for ty in TY)
        row = {"task_id": t, "max_drop": round(obs_drop, 4), "no_errors": int(no_errors), "base_n": nb, "min_type_n": min(n.values())}
        for thr in THR:
            row[f"org_hard_{thr:.2f}"] = "robust" if no_errors else "nonrobust" if obs_drop >= thr - 1e-9 else "excluded"
            row[f"org_score_{thr:.2f}"] = round(float((drop < thr).mean()), 4)
        out.append(row)
    with open(f"{OUT}/org-{model}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    c = {thr: collections.Counter(r[f"org_hard_{thr:.2f}"] for r in out) for thr in THR}
    summary.append((model, len(out), c))
    print(model, len(out), {f"{thr:.2f}": dict(v) for thr, v in c.items()})

with open(f"{OUT}/README.md", "w", encoding="utf-8") as f:
    f.write(__doc__.split("\n", 2)[2] + "\nColumns: task_id, max_drop (observed base - worst type), no_errors, base_n, min_type_n, "
            "org_hard_<thr>, org_score_<thr> (soft P(robust) at that threshold; meaningful mainly for non-excluded tasks).\n\n"
            "| model | tasks | " + " | ".join(f"{t:.2f} robust / nonrobust / excluded" for t in THR) + " |\n|---|---|---|---|---|\n")
    for model, n, c in summary:
        f.write(f"| {model} | {n} | " + " | ".join(f"{c[t]['robust']} / {c[t]['nonrobust']} / {c[t]['excluded']}" for t in THR) + " |\n")
