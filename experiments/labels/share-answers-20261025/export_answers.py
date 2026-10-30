"""Export every DeepSeek answer we collected into shareable gzipped JSONL files (one row per generation).

Usage: export_answers.py  (writes next to this script, in ./out)
Token ids are dropped (re-tokenizable from the text); full answer text incl. <think> is kept.
"""
import collections
import glob
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, R + "/gold-answers-20261019")
from check_solutions import grade, last_boxed  # noqa: E402

V2 = R + "/v2-runs-20261021"
REPEAT20 = os.path.expanduser("~/.codex/worktrees/molab-collection/AIMO-Interpretability-Challenge-2026/.runtime/molab/deepseek-repeat20-20261015/relay/payloads")
gold = {g["task_id"]: g["answer"] for g in json.load(open(R + "/gold-answers-20261019/gold_answers_209.json", encoding="utf-8"))["answers"]}
M = json.load(open(R + "/molab/organizer-style-five-final-20261013/209_tasks_five_variants_master_candidate.json", encoding="utf-8"))["tasks"]
vtype = {}  # variant_id -> perturbation type for the master (repeat20) variants
for t in M:
    meta = t["paraphrase_metadata"]
    meta = json.loads(meta) if isinstance(meta, str) and meta.startswith("{\"") else (eval(meta) if isinstance(meta, str) else meta)  # noqa: S307 (own file)
    for m in (meta or {}).values():
        if not m:
            continue
        vtype[m["variant_id"]] = m.get("type")
ANS = re.compile(r"ANSWER:\s*\**\s*(.+?)\s*\**\s*$", re.M)


def ext(t):
    tail = t.split("</think>")[-1]
    m = ANS.findall(tail)
    return m[-1].strip().strip("$").strip() if m else last_boxed(tail)


def conds(*pkgs):
    """pkgs: (path, default variant_set) pairs; first one wins for shared condition ids."""
    C = {}
    for p, default in pkgs:
        for c in json.load(open(f"{p}/conditions.json", encoding="utf-8")):
            C.setdefault(c["condition_id"], dict(c, variant_set=c.get("variant_set") or default))
    return C


def row(series, system_prompt, c, a):
    text = a.get("answer_text") or a.get("output_text") or ""
    x = ext(text)
    vid = c.get("variant_id")
    typ = c.get("perturbation_type") or vtype.get(vid)
    return {"series": series, "system_prompt": system_prompt, "task_id": c["task_id"], "is_original": bool(c["is_original"]),
            "variant_set": None if c["is_original"] else (c.get("variant_set") or ("master" if series.startswith("repeat") else "v2")),
            "perturbation_type": typ, "variant_id": vid, "prompt_text": c["text"],
            "seed": a["job"].get("seed"), "repeat_index": a["job"].get("repeat_index"),
            "stop_reason": a.get("stop_reason"), "n_generated_tokens": len(a.get("generated_token_ids") or []),
            "answer_text": text, "extracted_answer": x, "gold_answer": gold[c["task_id"]],
            "correct": grade(x, gold[c["task_id"]]) == "correct"}


def dump(name, it):
    n = 0
    stats = collections.Counter()
    with gzip.open(f"{OUT}/{name}.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as f:
        for r in it:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
            stats["correct" if r["correct"] else "wrong"] += 1
    print(name, n, dict(stats), flush=True)
    return {"rows": n, **stats}


def from_dirs(series, system_prompt, dirs, C):
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*/*.answer.json")):
            a = json.load(open(f, encoding="utf-8"))
            c = C.get(a["job"]["condition_id"])
            if c is not None:
                yield row(series, system_prompt, c, a)


summary = {}
summary["repeat20_nosys"] = dump("repeat20_nosys", (row("repeat20", False, a["case"], a) for a in
                                 (json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(REPEAT20 + "/*.json")))))
Cx = conds((R + "/extra-r40-20261020/pkg", "master"))
summary["extra_r40_nosys"] = dump("extra_r40_nosys", from_dirs("repeat_extra", False, [R + "/extra-r40-20261020/answers"], Cx))
summary["v2_nosys"] = dump("v2_nosys", from_dirs("v2_nosys", False, [V2 + "/answers"], conds((V2 + "/pkg", "v2"))))
Csys = conds((V2 + "/pkg6", "v3"), (V2 + "/pkg5", None), (V2 + "/pkg4", "org"), (V2 + "/pkg3", "v2"))
summary["sys_org_v2_v3_pilots"] = dump("sys_pilots_v3_v4_v5", from_dirs("pilots", True, [V2 + "/answers_v3", V2 + "/answers_v4", V2 + "/answers_v5"], Csys))
summary["sys_v3_all"] = dump("sys_v3_all_passes", from_dirs("v3_adaptive", True, [V2 + "/answers_v6", V2 + "/answers_v7", V2 + "/answers_v8"], Csys))
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
