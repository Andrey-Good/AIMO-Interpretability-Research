"""Build problems.json: per task the original, gold answer (+ provenance), all perturbation variants and our labels."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
G = {g["task_id"]: g for g in json.load(open(R + "/gold-answers-20261019/gold_answers_209.json", encoding="utf-8"))["answers"]}
M = json.load(open(R + "/molab/organizer-style-five-final-20261013/209_tasks_five_variants_master_candidate.json", encoding="utf-8"))["tasks"]
V3 = json.load(open(R + "/paraphrase-v3/perturbations_v3_by_task.json", encoding="utf-8"))
L = {r["task_id"]: r for r in json.load(open(R + "/v2-runs-20261021/labels_final.json", encoding="utf-8"))["rows"]}
v2 = {}
for p in json.load(open(R + "/paraphrase-v2/perturbations_v2.json", encoding="utf-8")):
    v2.setdefault(p["task_id"], {}).setdefault(p["type"], []).append(p["variant"])


def parse(x):
    return eval(x) if isinstance(x, str) else (x or {})  # noqa: S307 (own file, python-repr dicts)


out = []
for t in M:
    tid = t["task_id"]
    g = G[tid]
    para, meta = parse(t["paraphrases"]), parse(t["paraphrase_metadata"])
    lab = {k: v for k, v in L[tid].items() if k != "task_id"}
    out.append({
        "task_id": tid, "split_group_id": t.get("split_group_id"), "original_text": t["original_text"],
        "gold_answer": g["answer"], "gold_origin": g.get("origin"), "gold_source": g.get("source"),
        "deepseek_original_majority_no_sysprompt": g.get("deepseek_original_majority"),
        "variants_master": [{"key": k, "variant_id": (meta.get(k) or {}).get("variant_id"), "type": (meta.get(k) or {}).get("type"),
                             "origin": (meta.get(k) or {}).get("origin"), "text": v} for k, v in para.items()],
        "variants_v2": v2.get(tid, {}),
        "variants_v3": V3.get(tid, {}).get("variants", {}),
        "labels": lab,
    })
json.dump(out, open(f"{OUT}/problems.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
shutil.copy(R + "/v2-runs-20261021/organizer_solve_prompt.txt", f"{OUT}/system_prompt_organizers.txt")
shutil.copy(R + "/v2-runs-20261021/share/deepseek_robustness_labels.csv", f"{OUT}/labels.csv")
shutil.copy(R + "/paraphrase-v3/RULES_v3.md", f"{OUT}/perturbation_rules_v3.md")
print(len(out), "tasks;", sum(len(o["variants_master"]) for o in out), "master,",
      sum(len(x) for o in out for x in o["variants_v2"].values()), "v2,", sum(len(x) for o in out for x in o["variants_v3"].values()), "v3 variants")
