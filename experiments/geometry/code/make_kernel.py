"""Write a Kaggle kernel folder that runs geom_lib.process_task on given tasks.
usage: make_kernel.py <out_dir> <slug> <task_i,...> [--no-gpu]"""
import json, os, sys

INDEX = os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))
out_dir, slug, tasks = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
gpu = "--no-gpu" not in sys.argv
ix = {e["i"]: e for e in json.load(open(INDEX, encoding="utf-8"))}
parts = sorted({ix[i]["part"] for i in tasks})
os.makedirs(out_dir, exist_ok=True)

code = r'''
import glob, json, os, sys, time, traceback
t0 = time.time()
TASKS = __TASKS__
aux_path = glob.glob("/kaggle/input/**/aux.npz", recursive=True)[0]
sys.path.insert(0, os.path.dirname(aux_path))
import numpy as np, torch
from safetensors import safe_open
from geom_lib import Aux, process_task
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
paths = {}
for d, _, fs in os.walk("/kaggle/input"):
    for f in fs:
        paths.setdefault(f, os.path.join(d, f))
ix = {e["i"]: e for e in json.load(open(paths["index.json"]))}
print("files", len(paths), "setup", round(time.time() - t0), "s", flush=True)
lm = nw = None
try:
    from huggingface_hub import hf_hub_download
    rep, rev = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "6e8885a6ff5c1dc5201574c8fd700323f23c25fa"
    wm = json.load(open(hf_hub_download(rep, "model.safetensors.index.json", revision=rev)))["weight_map"]
    t1 = time.time()
    with safe_open(hf_hub_download(rep, wm["lm_head.weight"], revision=rev), "pt") as f:
        lm = f.get_tensor("lm_head.weight").to(dev)
        if dev == "cpu":
            lm = lm.float()
    with safe_open(hf_hub_download(rep, wm["model.norm.weight"], revision=rev), "pt") as f:
        nw = f.get_tensor("model.norm.weight").float().to(dev)
    print("lm_head", tuple(lm.shape), lm.dtype, "download", round(time.time() - t1), "s", flush=True)
except Exception:
    traceback.print_exc()
aux = Aux(aux_path, dev, lm_head=lm, norm_w=nw)
os.makedirs("/kaggle/working/out", exist_ok=True)
log = []
import threading, queue
ALL = [paths[s["file"]] for i in TASKS for s in ix[i]["shards"]]
ready = {}; sem = threading.Semaphore(4)
def prefetch():
    for p in ALL:
        sem.acquire()
        ev = ready.setdefault(p, threading.Event())
        with open(p, "rb") as fh:
            while fh.read(64 << 20):
                pass
        ev.set()
threading.Thread(target=prefetch, daemon=True).start()
def stream(sp):
    for p in sp:
        t_w = time.time()
        while p not in ready and time.time() - t_w < 120:
            time.sleep(0.05)
        if p in ready:
            ready[p].wait(timeout=120)
        yield p
        sem.release()
for i in TASKS:
    e = ix[i]
    sp = [paths[s["file"]] for s in e["shards"]]
    read_mb_s = -1
    tt = time.time()
    try:
        out = process_task(stream(sp), aux, dev)
        meta = dict(i=i, task_id=e["task_id"], n_shards=len(sp))
        np.savez_compressed(f"/kaggle/working/out/g{i:03d}.npz", meta=json.dumps(meta), **out)
        st = "ok"
    except Exception as ex:
        traceback.print_exc(); st = repr(ex)
    rec = dict(i=i, shards=len(sp), sec=round(time.time() - tt, 1), first_shard_read_MBps=round(read_mb_s), status=st)
    log.append(rec); print(rec, "elapsed", round(time.time() - t0), flush=True)
    json.dump(log, open("/kaggle/working/out/log.json", "w"))
print("DONE", round(time.time() - t0), flush=True)
'''.replace("__TASKS__", json.dumps(tasks))
open(os.path.join(out_dir, "kernel.py"), "w", encoding="utf-8").write(code)
meta = {
    "id": f"urakovandrey/{slug}", "title": slug, "code_file": "kernel.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": gpu, "enable_internet": True,
    "dataset_sources": ["urakovandrey/x7k-geom-aux"] + [f"urakovandrey/{p}" for p in parts],
    "competition_sources": [], "kernel_sources": [],
}
json.dump(meta, open(os.path.join(out_dir, "kernel-metadata.json"), "w"), indent=1)
print(slug, "parts", parts, "tasks", len(tasks), "shards", sum(len(ix[i]["shards"]) for i in tasks))
