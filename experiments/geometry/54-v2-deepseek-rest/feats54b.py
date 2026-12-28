"""Exp 54: R8 of the first 2048 / 4096 tokens (exp 01 confirm_r8 'chunks'), same code; cached last2048/last4096/think are re-checked against f209_plus."""
import os, sys, glob, json, csv
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from features import _slow_ratio

def work(p):
    z = np.load(p); P = z["proj36"].astype(np.float64)[z["keep36"]]
    return dict(i=int(os.path.basename(p)[1:4]), R8_first2048=_slow_ratio(P[:2048], 8), R8_first4096=_slow_ratio(P[:4096], 8),
                R8_last2048=_slow_ratio(P[-2048:], 8), R8_last4096=_slow_ratio(P[-4096:], 8), R8=_slow_ratio(P, 8))

if __name__ == "__main__":
    with Pool(6) as pool:
        rows = pool.map(work, sorted(glob.glob(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom", "g*.npz"))))
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json")))}
    for r in rows:
        r["task_id"] = idx[r["i"]]
    keys = ["task_id", "i"] + [k for k in rows[0] if k not in ("task_id", "i")]
    with open("feats54b.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
