"""Robustness labels for one model, same method as the DeepSeek labels (labels6.py + labels_eb.py + export_labels.py):

  labels.py <model>   -> labels-<model>.json / labels-<model>.csv (+ grade cache grades-<model>.json)

Per task: base accuracy (originals), accuracy per perturbation type (5 v3 variants each), max_drop = base - min type.
Empirical-Bayes soft labels: p_base ~ Beta(.5+k, .5+n-k); p_type | p_base ~ Beta(kappa*p_base + k_t, kappa*(1-p_base) + n_t - k_t),
kappa by marginal likelihood; P(robust) = P(drop <= .10), P(nonrobust) = P(drop >= .25); robust_score = P_r / (P_r + P_n).
Grading: last ANSWER: line after </think>, else last \\boxed{} (check_solutions.grade), EOS markers stripped.
"""
import collections
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.special import betaln

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, R + "/gold-answers-20261019")
from check_solutions import grade, last_boxed  # noqa: E402

TY = ("typos", "rename", "rephrase", "distract", "domain")
ANS = re.compile(r"ANSWER:\s*\**\s*(.+?)\s*\**\s*$", re.M)
EOS_TEXT = ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>")
model = sys.argv[1]
gold = {g["task_id"]: g["answer"] for g in json.load(open(R + "/gold-answers-20261019/gold_answers_209.json", encoding="utf-8"))["answers"]}
C = {c["condition_id"]: c for c in json.load(open(f"{HERE}/conditions.json", encoding="utf-8"))}


def ext(t):
    for e in EOS_TEXT:
        t = t.replace(e, "")
    tail = t.split("</think>")[-1]
    m = ANS.findall(tail)
    return m[-1].strip().strip("$").strip() if m else last_boxed(tail)


cache_p = f"{HERE}/grades-{model}.json"
cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
for f in glob.glob(f"{HERE}/answers/{model}/*/*.answer.json"):
    lid = os.path.basename(f)[:-12]
    if lid in cache:
        continue
    a = json.load(open(f, encoding="utf-8"))
    c = C[a["job"]["condition_id"]]
    x = ext(a["output_text"])
    cache[lid] = [a["job"]["condition_id"], int(grade(x, gold[c["task_id"]]) == "correct"), a["stop_reason"], a["n_generated_tokens"]]
json.dump(cache, open(cache_p, "w"))
obs = collections.defaultdict(list)
for cid, ok, stop, n in cache.values():
    c = C[cid]
    obs[(c["task_id"], "orig" if c["is_original"] else c["perturbation_type"])].append(ok)
stops = collections.Counter(v[2] for v in cache.values())
print(f"{model}: {len(cache)} answers, stops {dict(stops)}, mean tokens {np.mean([v[3] for v in cache.values()]):.0f}")

raw = []
for t in sorted({c["task_id"] for c in C.values()}):
    base, types = obs[(t, "orig")], {ty: obs[(t, ty)] for ty in TY}
    if not base or not all(types.values()):
        continue
    acc = {ty: float(np.mean(v)) for ty, v in types.items()}
    raw.append(dict(task_id=t, kb=sum(base), nb=len(base), k={ty: sum(v) for ty, v in types.items()},
                    n={ty: len(v) for ty, v in types.items()}, acc=acc, max_drop=float(np.mean(base)) - min(acc.values())))
print("tasks labelled", len(raw), "of 209")
rng = np.random.default_rng(0)
cells = [(r["kb"], r["nb"], r["k"][t], r["n"][t]) for r in raw for t in TY]


def marg_ll(kappa):
    ll = 0.0
    for kb, nb, k, n in cells:
        pb = rng.beta(.5 + kb, .5 + nb - kb, 400).clip(1e-4, 1 - 1e-4)
        a, b = kappa * pb, kappa * (1 - pb)
        ll += np.log(np.mean(np.exp(betaln(a + k, b + n - k) - betaln(a, b))))
    return ll


grid = [5, 10, 20, 40, 80, 160, 320, 640]
lls = [marg_ll(k) for k in grid]
kappa = grid[int(np.argmax(lls))]
print("kappa", kappa, dict(zip(grid, [round(x, 1) for x in lls])))
rows = []
for r in raw:
    pb = rng.beta(.5 + r["kb"], .5 + r["nb"] - r["kb"], 4000).clip(1e-4, 1 - 1e-4)
    m = np.min(np.stack([rng.beta(kappa * pb + r["k"][t], kappa * (1 - pb) + r["n"][t] - r["k"][t]) for t in TY]), 0)
    d = pb - m
    pr, pn = float((d <= .10).mean()), float((d >= .25).mean())
    md = r["max_drop"]
    rows.append({"task_id": r["task_id"], "robust_score": round(pr / (pr + pn), 4) if pr + pn > 0 else 0.5,
                 "p_robust": round(pr, 4), "p_nonrobust": round(pn, 4), "p_band": round(1 - pr - pn, 4),
                 "zone_confidence": round(max(pr, pn, 1 - pr - pn), 4), "max_drop": round(md, 4),
                 "hard_label": "robust" if md <= .10 else "nonrobust" if md >= .25 else "band",
                 "base_acc": round(r["kb"] / r["nb"], 4), "base_n": r["nb"], "min_type_n": min(r["n"].values()),
                 **{f"acc_{t}": round(v, 4) for t, v in r["acc"].items()}})
print("hard", dict(collections.Counter(r["hard_label"] for r in rows)), "| robust_score>=.5:", sum(r["robust_score"] >= .5 for r in rows))
for q in (.8, .9, .95):
    print(f"zone confidence >= {q}: {sum(r['zone_confidence'] >= q for r in rows)}")
print("min_type_n", dict(collections.Counter(r["min_type_n"] for r in rows)))
json.dump({"model": model, "kappa": kappa, "n_tasks": len(rows), "rows": rows}, open(f"{HERE}/labels-{model}.json", "w"), indent=1)
with open(f"{HERE}/labels-{model}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
