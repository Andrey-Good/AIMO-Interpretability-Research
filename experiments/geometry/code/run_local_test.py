import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom_lib import Aux, process_task
root = r"A:\Datasets\AIMO\deepseek-normal-tokenizer-62-20261016\accepted\deepseek-normal-tokenizer-20261015-v1-w0"
aux = Aux(r"A:\Datasets\AIMO\x7k-geom-aux\aux.npz", "cuda")
for rn in sys.argv[1:]:
    r = json.load(open(os.path.join(root, rn), encoding="utf-8"))
    t = time.time()
    out = process_task([os.path.join(root, s["key"]) for s in r["shards"]], aux)
    np.savez_compressed(os.path.join(os.environ.get("TMP", "."), "geomtest_" + r["task_id"] + ".npz"), **out)
    sz = sum(v.nbytes for v in out.values())
    print(r["task_id"], len(out["ids"]), "tokens", f"{time.time()-t:.1f}s", f"{sz/1e6:.0f} MB raw", {k: v.shape for k, v in out.items()})
