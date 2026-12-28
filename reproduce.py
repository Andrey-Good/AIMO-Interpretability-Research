"""Recompute the paper's numbers that need only the tables in this repository.

No GPU, activations or network access. Requires numpy:  python reproduce.py
Lines marked "recomputed" are derived here from per-problem tables. Lines marked
"stored" are read from the result file of a run whose inputs are not in the
repository. Exit code 1 if any number differs from the paper after rounding.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "experiments/labels/02-regraded-20261031"
GEO = ROOT / "experiments/geometry"
NETS = ("deepseek", "qwen", "skywork", "olmo")
failed = 0


def rows(path):
    with open(path, encoding="utf-8") as f:
        return {r["task_id"]: r for r in csv.DictReader(f)}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def num(x):
    return float(x) if x not in ("", None) else np.nan


def auc(pos, neg):
    """P(pos > neg) + P(tie) / 2."""
    d = np.asarray(pos)[:, None] - np.asarray(neg)[None, :]
    return float((d > 0).mean() + (d == 0).mean() / 2)


def check(name, value, paper, digits, kind="recomputed"):
    global failed
    ok = abs(value - paper) <= 0.5 * 10 ** -digits + 1e-9
    failed += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {kind:10s} {name:58s} {value:<9.4g} paper {paper:g}")


org = {n: rows(LAB / f"org-style/org-{n}.csv") for n in NETS}
frag = {n: {t for t, r in org[n].items() if r["org_hard_0.20"] == "nonrobust"} for n in NETS}
robust = {n: {t for t, r in org[n].items() if r["org_hard_0.20"] == "robust"} for n in NETS}

print("Labels (Section 2, Table 1, Fig. 3)")
for n, counts in zip(NETS, ((30, 16, 8), (16, 5, 3), (27, 10, 2), (43, 8, 3))):
    for t, c in zip(("0.10", "0.20", "0.30"), counts):
        check(f"{n}: fragile problems, threshold {t}", sum(r[f"org_hard_{t}"] == "nonrobust" for r in org[n].values()), c, 0)
times = [sum(t in frag[n] for n in NETS) for t in org["deepseek"]]
for k, c in ((1, 24), (2, 9), (4, 2)):
    check(f"problems fragile for at least {k} model(s)", sum(x >= k for x in times), c, 0)
for n, c in (("qwen", 5), ("olmo", 5), ("skywork", 5)):
    check(f"fragile for {n} and for DeepSeek", len(frag[n] & frag["deepseek"]), c, 0)

print("\nDeepSeek: R8 and the answer moment (Section 3, App. B)")
feats = rows(GEO / "54-v2-deepseek-rest/feats54.csv")
main = rows(GEO / "main-model/main_predictions.csv")
r8 = {t: num(r["R_w8"]) for t, r in feats.items()}
moment = {t: num(r["moment"]) for t, r in main.items()}
F, R = frag["deepseek"], robust["deepseek"]
for w, a in ((8, 0.897), (12, 0.90), (64, 0.83)):
    check(f"AUC of R_{w}", auc([num(feats[t][f"R_w{w}"]) for t in F], [num(feats[t][f"R_w{w}"]) for t in R]), a, 3 if w == 8 else 2)
ours = rows(LAB / "ours/labels-deepseek.csv")
worst = {t: min(num(r[k]) for k in r if k.startswith("acc_")) for t, r in ours.items()}
solved = [t for t in ours if num(ours[t]["base_acc"]) == 1]
check("problems always solved in the original wording", len(solved), 178, 0)
check("  AUC of R_8 among them", auc([r8[t] for t in solved if worst[t] < 0.75], [r8[t] for t in solved if worst[t] >= 0.75]), 0.92, 2)
zf, zr = [t for t in F if r8[t] > 2.19], [t for t in R if r8[t] > 2.19]
check("risk zone: fragile", len(zf), 14, 0)
check("risk zone: robust", len(zr), 31, 0)
mf, mr = [moment[t] for t in zf if np.isfinite(moment[t])], [moment[t] for t in zr if np.isfinite(moment[t])]
check("risk zone: fragile with a defined answer moment", len(mf), 13, 0)
check("AUC of the answer moment in the zone (44 problems)", auc(mf, mr), 0.87, 2)
check("  missing problem ranked worst", auc(mf + [-1], mr), 0.81, 2)
check("  missing problem ranked best", auc(mf + [2], mr), 0.88, 2)
check("AUC of R_8 in the zone (45 problems)", auc([r8[t] for t in zf], [r8[t] for t in zr]), 0.61, 2)
fam = load(GEO / "54-v2-deepseek-rest/families54.json")["familywise_p"]
check("p of R_8 corrected for the search over 550 features", fam["O_0.20 v2"]["p_familywise"], 0.0005, 4, "stored")
nest = load(GEO / "40-deepseek-combos/report_deepseek.json")["models"]["chosen in the fold"]
check("LOO AUC with selection repeated in every step", nest["auc"], 0.842, 3, "stored")

print("\nAnswer moment on other models (Section 4, App. C)")
qw = rows(GEO / "55-v2-labels-transfer/qwen_fit_v2/qwen_predictions.csv")
m = {t: num(r["af_final_first_rel"]) for t, r in qw.items()}
src = {t: t.split("_")[0] for t in m}


def auc_by_source(pos, neg):
    """AUC over pairs of problems from the same source."""
    a = w = 0
    for s in ("src", "text"):
        p, q = [m[t] for t in pos if src[t] == s], [m[t] for t in neg if src[t] == s]
        if p and q:
            a, w = a + auc(p, q) * len(p) * len(q), w + len(p) * len(q)
    return a / w


pos = [t for t in m if t in frag["qwen"] and np.isfinite(m[t])]
neg = [t for t in m if t in robust["qwen"] and np.isfinite(m[t])]
check("Qwen: AUC of the answer moment", auc_by_source(pos, neg), 0.83, 2)
own = load(GEO / "55-v2-labels-transfer/result.json")["items45"]["v2"]["on_own"]
p = {n: own[n]["features"]["moment"]["O20"] for n in ("qwen", "olmo", "skywork")}
check("Olmo: AUC of the answer moment", p["olmo"]["auc"], 0.73, 2, "stored")
check("Skywork: AUC of the answer moment", p["skywork"]["auc"], 0.68, 2, "stored")
prev = 0
for i, (n, paper) in enumerate((("qwen", 0.055), ("olmo", 0.058), ("skywork", 0.10))):
    prev = max(prev, (3 - i) * p[n]["p_high"])
    check(f"{n}: Holm-corrected p (from the stored p)", prev, paper, 3 if n != "skywork" else 2)

print("\nFinal models, LOO AUC (Table 5)")
final = load(GEO / "41-final-models/final41.json")
for n, key, paper in (("deepseek", "DeepSeek ours v2", 0.928), ("qwen", "Qwen .20", 0.946), ("olmo", "fix + L.10", 0.908)):
    hit = [k for k in final[n]["LOO"] if k == key]
    if hit:
        check(f"{n}: {key}", final[n]["LOO"][key]["pooled"], paper, 3, "stored")
    else:
        failed += 1
        print("DIFF missing key", key, list(final[n]["LOO"]))

print(f"\n{'All numbers match the paper.' if not failed else str(failed) + ' number(s) differ.'}")
sys.exit(bool(failed))
