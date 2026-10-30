"""Adaptive passes without supervision (same schedule as the DeepSeek labels): auto.py

Every 5 min, for each model: once every queued job of the model is answered, compute labels and queue the next pass.
  pass 1 -> 2: tasks with any wrong answer (original or variant) -> 2 runs per variant (10/type), 16 originals
  pass 2 -> 3: tasks with zone confidence < 0.8                  -> 4 per variant (20/type), 24 originals
  pass 3 -> 4: tasks with zone confidence < 0.8                  -> 6 per variant (30/type), 32 originals
After pass 4 the model is final. State: auto-state.json; log: auto.log.
"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
MODELS = ["qwen", "skywork", "olmo"]
NEXT = {1: (2, 16), 2: (4, 24), 3: (6, 32)}
SP = f"{HERE}/auto-state.json"


def log(m):
    with open(f"{HERE}/auto.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + m + "\n")


state = json.load(open(SP)) if os.path.exists(SP) else {m: 1 for m in MODELS}
while True:
    for m in MODELS:
        if state[m] > 4:
            continue
        ids = {j["logical_id"] for j in json.load(open(f"{HERE}/jobs-{m}.json"))}
        done = {os.path.basename(f)[:-12] for f in glob.glob(f"{HERE}/answers/{m}/*/*.answer.json")}
        if not ids <= done:
            continue
        r = subprocess.run([PY, "-X", "utf8", f"{HERE}/labels.py", m], capture_output=True, text=True)
        log(f"{m} pass {state[m]} complete ({len(done)} answers)\n" + r.stdout[-1500:] + r.stderr[-800:])
        rows = json.load(open(f"{HERE}/labels-{m}.json"))["rows"]
        p = state[m]
        if p == 4:
            state[m] = 5
            log(f"{m}: FINAL")
        else:
            if p == 1:
                tasks = [x["task_id"] for x in rows if x["base_acc"] < 1 or min(x[f"acc_{t}"] for t in ("typos", "rename", "rephrase", "distract", "domain")) < 1]
            else:
                tasks = [x["task_id"] for x in rows if x["zone_confidence"] < 0.8]
            if tasks:
                tf = f"{HERE}/tasks-{m}-pass{p + 1}.json"
                json.dump(tasks, open(tf, "w"))
                v, o = NEXT[p]
                r = subprocess.run([PY, f"{HERE}/build.py", "add", m, str(v), str(o), tf], capture_output=True, text=True)
                log(f"{m}: pass {p + 1} for {len(tasks)} tasks: {r.stdout.strip()} {r.stderr[-500:]}")
                state[m] = p + 1
            else:
                state[m] = 5
                log(f"{m}: FINAL (no uncertain tasks)")
        json.dump(state, open(SP, "w"))
    if all(v > 4 for v in state.values()):
        log("ALL FINAL")
        break
    time.sleep(300)
