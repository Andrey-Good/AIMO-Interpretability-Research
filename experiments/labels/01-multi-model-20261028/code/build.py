"""Conditions, per-model protocols and job queues for robustness labels of Qwen3.5-4B / Olmo-3-7B-Think / Skywork-OR1-Math-7B.

Usage:
  build.py init                                  conditions.json + protocol-<model>.json
  build.py add <model> <v_target> <orig_target> [tasks.json]
      top up jobs-<model>.json so every v3 variant of the listed tasks (default: all 209) has v_target jobs
      and every original has orig_target jobs (jobs already queued count, whether answered or not).
Same prompts as the DeepSeek v3 labels (pkg6 conditions: originals + 5 types x 5 v3 variants, organizer system prompt).
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "v2-runs-20261021"
LENS = json.load(open(HERE.parent / "gold-answers-20261019/gen_lengths.json"))
MODELS = {
    "qwen": dict(model_id="Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", max_model_len=104000, concurrency=128),
    "olmo": dict(model_id="allenai/Olmo-3-7B-Think", revision="d97e442d7cc678210054dbcc9b440894d62c89a4", max_model_len=65536, concurrency=48),
    "skywork": dict(model_id="Skywork/Skywork-OR1-Math-7B", revision="fcef970f1d10682f13c182b280146a194ed57d1e", max_model_len=104000, concurrency=128),
}
SEED0 = {"qwen": 3100000000, "olmo": 3200000000, "skywork": 3300000000}


def canonical(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def init():
    keep = ("condition_id", "task_id", "is_original", "perturbation_type", "variant_id", "variant_set", "text")
    conds = [{k: c.get(k) for k in keep} for c in json.load(open(V2 / "pkg6/conditions.json", encoding="utf-8"))]
    (HERE / "conditions.json").write_bytes(canonical(conds))
    system = (V2 / "organizer_solve_prompt.txt").read_text(encoding="utf-8").strip()
    for key, m in MODELS.items():
        p = dict(m, model_key=key, system_prompt=system, enable_thinking=True, dtype="bfloat16", vllm="0.31.0",
                 render="hf apply_chat_template([system, user], add_generation_prompt=True, enable_thinking=True); ids without extra special tokens",
                 sampling=dict(temperature=1.0, top_k=40, top_p=0.95, min_p=0.0, repetition_penalty=1.0,
                               presence_penalty=0.0, frequency_penalty=0.0),
                 max_new_tokens=100000, stop="union of config / generation_config / tokenizer EOS ids",
                 grading="last ANSWER: line after </think>, else last \\boxed{} after </think>")
        (HERE / f"protocol-{key}.json").write_bytes(canonical(p))
    print(len(conds), "conditions;", ", ".join(f"{k}: {sha((HERE / f'protocol-{k}.json').read_bytes())[:12]}" for k in MODELS))


def add(key, vt, ot, tasks_file=None):
    conds = json.load(open(HERE / "conditions.json", encoding="utf-8"))
    tasks = set(json.load(open(tasks_file))) if tasks_file else {c["task_id"] for c in conds}
    psha = sha((HERE / f"protocol-{key}.json").read_bytes())
    jp = HERE / f"jobs-{key}.json"
    jobs = json.load(open(jp)) if jp.exists() else []
    have = collections.Counter(j["condition_id"] for j in jobs)
    mean_len = {t: (lambda L: sum(L) / len(L))(LENS["toks"].get(f"{t}|orig", [10000])) for t in tasks}
    new = []
    for c in conds:
        if c["task_id"] not in tasks:
            continue
        for r in range(have[c["condition_id"]], ot if c["is_original"] else vt):
            new.append((c, r))
    new.sort(key=lambda x: (x[1], -mean_len[x[0]["task_id"]]))  # earlier repeats first, long tasks first within a repeat
    for c, r in new:
        j = {"model": key, "condition_id": c["condition_id"], "repeat_index": r, "seed": SEED0[key] + len(jobs), "protocol_sha256": psha}
        j["logical_id"] = sha(canonical(j))
        jobs.append(j)
    assert len({j["seed"] for j in jobs}) == len(jobs) and len({j["logical_id"] for j in jobs}) == len(jobs)
    tmp = jp.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs))
    tmp.replace(jp)
    print(f"{key}: +{len(new)} jobs, total {len(jobs)}")


if __name__ == "__main__":
    if sys.argv[1] == "init":
        init()
    else:
        add(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None)
