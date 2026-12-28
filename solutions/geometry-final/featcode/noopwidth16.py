"""Exp 16 addition (Andrey 28.10): the R8 split with k-means K = 4 on the tokens WITHOUT math signs (+ - * / = ^ _ < >, as
R8_noop of 12b), at the 8 block-border offsets, so that 'without signs' can be tried for the cluster widths too. No labels used.
usage: noopwidth16.py <geom_dir> <out.csv>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joblib import Parallel, delayed
from junk12 import KINDS
from mathop12 import vocab
from split16 import blocks, split_feats
from clusters14 import pca


def task(path, kinds):
    warnings.filterwarnings("ignore")
    from sklearn.cluster import KMeans
    t0 = time.time(); z = np.load(path); gid = z["ids"][z["roles"] == 1]; out = {"i": int(os.path.basename(path)[1:4])}
    try:
        keep = z["keep36"]; P = z["proj36"].astype(np.float64); n = min(len(P), len(gid))
        op = kinds[gid[:n]] == KINDS.index("mathop"); Pk = P[:n][keep[:n] & ~op]
        for s in range(8):
            X = Pk[s:]; M, s2 = blocks(X); tv = X.var(0).sum()
            out["R8n_o%d" % s] = 8 * M.var(0).sum() / tv
            if len(M) < 30:
                continue
            Y, _ = pca(M, 20); Y = Y / (np.sqrt((Y ** 2).sum(1).mean()) + 1e-12)
            lab = KMeans(4, n_init=4, random_state=0).fit_predict(Y)
            for k, v in split_feats(M, s2, tv, lab).items():
                out["km4n_%s_o%d" % (k, s)] = v
    except Exception as e:
        out["error"] = repr(e)[:200]
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(gdir, out_csv):
    t0 = time.time(); kinds, _, _ = vocab()
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")), key=lambda f: -os.path.getsize(f))
    rows = sorted(Parallel(n_jobs=int(os.environ.get("JOBS", "6")))(delayed(task)(f, kinds) for f in files), key=lambda r: r["i"])
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + keys)
        for r in rows:
            w.writerow([idx[r["i"]]] + [r.get(k, "") for k in keys])
    for r in rows:
        if "error" in r:
            print("task g%03d failed: %s" % (r["i"], r["error"]))
    print("%d tasks, %d columns -> %s  %.0fs" % (len(rows), len(keys), out_csv, time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:3])
