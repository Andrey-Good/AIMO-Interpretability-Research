"""Extract all fully local tasks to A:/Datasets/AIMO/x7k-geom-local (pipeline dry run, no logit lens)."""
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_lib import Aux, process_task
ROOT = r"A:\Datasets\AIMO\deepseek-normal-tokenizer-62-20261016\accepted"
OUT = r"A:\Datasets\AIMO\x7k-geom-local"; os.makedirs(OUT, exist_ok=True)
aux = Aux(r"A:\Datasets\AIMO\x7k-geom-aux\aux.npz", "cuda")
for rp in sorted(glob.glob(os.path.join(ROOT, "*", "*-record.json"))):
    r = json.load(open(rp, encoding="utf-8")); d = os.path.dirname(rp)
    sp = [os.path.join(d, s["key"]) for s in r["shards"]]
    if not all(os.path.exists(p) for p in sp) or os.path.exists(os.path.join(OUT, r["task_id"] + ".npz")):
        continue
    t = time.time(); out = process_task(sp, aux)
    np.savez_compressed(os.path.join(OUT, r["task_id"] + ".npz"), meta=json.dumps(dict(task_id=r["task_id"])), **out)
    print(r["task_id"], len(sp), "shards", f"{time.time()-t:.0f}s", flush=True)
