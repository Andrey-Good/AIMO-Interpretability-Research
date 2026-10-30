"""Wait until something needs attention, then print a summary: watch.py <max_minutes> [ignored,workers]

Exits early when a worker's status is older than 10 min (session died), a runner failed, or a model's queue is empty.
"""
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
end = time.time() + 60 * float(sys.argv[1])
IGNORE = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()


def summary():
    out, alarm = [], []
    for f in sorted(glob.glob(f"{HERE}/status/*.json")):
        try:
            d = json.load(open(f))
        except ValueError:  # file caught mid-write
            continue
        w, age, r = os.path.basename(f)[:-5], time.time() - d["_received_unix"], d.get("run") or {}
        out.append(f"{w} {d.get('phase')} {d.get('model')} age={age:.0f}s done={r.get('completed')} active={r.get('active')} "
                   f"posted={d.get('posted')} err={(d.get('error') or d.get('upload_error') or '')[:120]}")
        if w in IGNORE:
            continue
        if age > 600:
            alarm.append(f"{w} silent {age / 60:.0f} min")
        if d.get("phase") in ("runner_failed", "failed"):
            alarm.append(f"{w} {d.get('phase')}: {(d.get('log_tail') or d.get('error') or '')[-600:]}")
    rem = {}
    for line in open(f"{HERE}/receiver.log", encoding="utf-8").readlines()[-400:]:
        m = re.search(r"LEASE \S+ (\S+) \d+ remaining=(\d+)", line)
        if m:
            rem[m.group(1)] = int(m.group(2))
    acc = {}
    for line in open(f"{HERE}/receiver.log", encoding="utf-8"):
        m = re.search(r"ACCEPT \S+ (\S+) ", line)
        if m:
            acc[m.group(1)] = acc.get(m.group(1), 0) + 1
    out.append(f"accepted {acc} remaining {rem}")
    if any(v == 0 for v in rem.values()):
        alarm.append("a model queue is empty")
    return out, alarm


while True:
    out, alarm = summary()
    if alarm or time.time() > end:
        print("\n".join(alarm or ["deadline"]))
        print("\n".join(out))
        break
    time.sleep(60)
