"""Build feature tables from per-task npz files.
usage: build_table.py <npz_dir> <out_prefix> [--workers N] [--shuffle-seeds K]
Writes <out_prefix>_real.csv, <out_prefix>_shuf.csv (seed 0) and calib.json (RQA thresholds, tube q95)."""
import argparse, csv, glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F


def task_id_of(p):
    z = np.load(p)
    return json.loads(str(z["meta"]))["task_id"]


def calib_one(p):
    q = F.step_dist_quantiles(p)
    z = np.load(p)
    gen = z["roles"] == 1
    if "lay_dev" not in z.files:                      # other models: no per-layer arrays
        return {f"{k[0]}|{k[1]}": v.tolist() for k, v in q.items()}, np.zeros((0, 36), np.float32)
    D = z["lay_dev"][gen].astype(np.float32)[:, 1:]
    rng = np.random.default_rng(0)
    take = D[rng.choice(len(D), min(len(D), 2000), replace=False)]
    return {f"{k[0]}|{k[1]}": v.tolist() for k, v in q.items()}, take


def feat_one(args):
    p, calib, shuffle, seed = args
    eps = {}
    for key, qs in calib["eps"].items():
        l, tag = key.split("|")
        eps[(int(l), tag)] = {0.05: qs[0], 0.1: qs[1], 0.2: qs[2]}
    f = F.task_features(p, eps, np.array(calib["dev_q95"]), shuffle=shuffle, seed=seed)
    f["task_id"] = task_id_of(p)
    return f


def write(rows, path):
    keys = ["task_id"] + sorted({k for r in rows for k in r if k != "task_id"})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--shuffle-seeds", type=int, default=1)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "*.npz")))
    print(len(files), "tasks", flush=True)
    if os.environ.get("AIMO_CALIB_JSON"):             # new tasks (submission): the RQA thresholds of the training corpus
        calib = json.load(open(os.environ["AIMO_CALIB_JSON"]))
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            cal = list(ex.map(calib_one, files))
        eps = {}
        for q, _ in cal:
            for k, v in q.items():
                eps.setdefault(k, []).append(v)
        eps = {k: np.median(np.array(v), 0).tolist() for k, v in eps.items()}
        allD = np.concatenate([t for _, t in cal]); dev_q95 = np.quantile(allD, 0.95, axis=0).tolist() if len(allD) else []
        calib = dict(eps=eps, dev_q95=dev_q95)
    json.dump(calib, open(a.out + "_calib.json", "w"), indent=1)
    print("calibrated", {k: np.round(v, 3).tolist() for k, v in calib["eps"].items()}, flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        real = list(ex.map(feat_one, [(p, calib, False, 0) for p in files]))
    write(real, a.out + "_real.csv"); print("real done", flush=True)
    for s in range(a.shuffle_seeds):
        with ProcessPoolExecutor(a.workers) as ex:
            sh = list(ex.map(feat_one, [(p, calib, True, s) for p in files]))
        write(sh, a.out + f"_shuf{s}.csv"); print("shuffle", s, "done", flush=True)


if __name__ == "__main__":
    main()
