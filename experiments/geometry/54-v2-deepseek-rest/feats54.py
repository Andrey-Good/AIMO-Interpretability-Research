"""Exp 54: features that are not in the caches, recomputed from proj36[keep36] of the g*.npz files (CPU, labels are not used).
 R_w for w = 4,6,8,12,16,20,24,32,48,64 (exp 07 scan), R8 inside 256-token windows (median over windows; and in each tenth of the answer).
usage: feats54.py out.csv"""
import os, sys, glob, json, csv
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from features import _slow_ratio
WS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64)


def win_med(P, size, w=8):
    win = [P[s:s + size] for s in range(0, max(len(P) - size, 0) + 1, size)]
    v = [_slow_ratio(x, w) for x in win]
    return float(np.nanmedian(v)) if len(v) else np.nan


def work(p):
    z = np.load(p); P = z["proj36"].astype(np.float64)[z["keep36"]]
    r = {"i": int(os.path.basename(p)[1:4])}
    for w in WS:
        r["R_w%d" % w] = _slow_ratio(P, w)
    r["Rwin256_w8"] = win_med(P, 256)
    n = len(P)
    for d in range(10):
        r["Rwin256_dec%d" % d] = win_med(P[d * n // 10:(d + 1) * n // 10], 256)
    return r


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom", "g*.npz")))
    with Pool(8) as pool:
        rows = pool.map(work, files)
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json")))}
    for r in rows:
        r["task_id"] = idx[r["i"]]
    keys = ["task_id", "i"] + [k for k in rows[0] if k not in ("task_id", "i")]
    with open(sys.argv[1], "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
