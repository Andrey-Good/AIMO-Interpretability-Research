"""Plan for extract_last.py: Olmo / Skywork chunks of the 209 originals from the user's own Molab run (Drive folder
AIMO-molab-20261007-125356). One complete main attempt per (model, task), its chunks in order with Drive id, sha256, size.
usage: make_molab_plan.py <molab_dir> <out.json>"""
import glob, json, os, re, sys

src, out = sys.argv[1], sys.argv[2]
SHORT = {"allenai/Olmo-3-7B-Think": "olmo", "Skywork/Skywork-OR1-Math-7B": "skywork"}
plan = {m: {} for m in SHORT.values()}
dups = []
for f in sorted(glob.glob(os.path.join(src, "case-final*.json"))):
    d = json.load(open(f, encoding="utf-8")); c = d["case"]
    m = SHORT.get(c["model_id"])
    if m is None or d["caller_settings"]["max_new_tokens"] <= 256 or not d["attempt_complete"] or d["status"] != "EOS":
        continue
    assert all(x["status"] == "committed" and x["shard"]["status"] == "remote_verified" for x in d["commits"]), f
    ch = sorted(d["commits"], key=lambda x: int(re.search(r"chunk-(\d+)", x["shard"]["name"]).group(1)))
    idx = [int(re.search(r"chunk-(\d+)", x["shard"]["name"]).group(1)) for x in ch]
    assert idx == list(range(len(ch))) and len(ch) == d["chunks_written"], f
    e = dict(task_id=c["task_id"], model_id=c["model_id"], attempt_id=d["attempt_id"], tokens=d["tokens_written"],
             prompt_tokens=d["prompt_token_count"], generated=d["generated_tokens_sampled"], status=d["status"],
             family_id=c["family_id"], split_group_id=c["split_group_id"],
             chunks=[[x["shard"]["remote_id"], x["shard"]["sha256"], x["shard"]["size"]] for x in ch])
    if c["task_id"] in plan[m]:
        dups.append((m, c["task_id"], plan[m][c["task_id"]]["tokens"], e["tokens"]))
        continue                                    # repeated attempts have identical length (same seed); keep the first
    plan[m][c["task_id"]] = e
for m, v in plan.items():
    print(m, len(v), "tasks", sum(e["tokens"] for e in v.values()), "tokens",
          "%.0f GB" % (sum(c[2] for e in v.values() for c in e["chunks"]) / 1e9))
print("duplicates skipped", dups)
json.dump(plan, open(out, "w", encoding="utf-8"))
