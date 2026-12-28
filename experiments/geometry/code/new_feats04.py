"""Exp 04 features on layer-36 projected path: R8 by token class, R8 time profile, slow-path clusters/switching.
usage: new_feats04.py <npz_dir> <out.csv> [--limit N]"""
import os, sys, glob, csv, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import tok_class, _slow_ratio
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def clusters(P, w=256, seed=0):
    B = len(P) // w
    f = {}
    if B < 8:
        return {k: np.nan for k in ("cl_k", "cl_switch", "cl_dwell_ent", "cl_revisit", "cl_sil", "cl3_switch", "cl3_revisit", "cl3_dwell_ent")}
    M = P[:B * w].reshape(B, w, -1).mean(1)
    M = (M - M.mean(0)) / (M.std(0) + 1e-6)
    best = (-1, None, None)
    for k in range(2, 7):
        lab = KMeans(k, n_init=4, random_state=seed).fit_predict(M)
        s = silhouette_score(M, lab)
        if s > best[0]:
            best = (s, k, lab)
        if k == 3:
            lab3 = lab
    def stats(lab):
        sw = np.flatnonzero(lab[1:] != lab[:-1])
        runs = np.diff(np.r_[0, sw + 1, len(lab)])
        pr = runs / runs.sum(); seen, rev = {lab[0]}, 0
        for i in sw + 1:
            rev += lab[i] in seen; seen.add(lab[i])
        return len(sw) / (len(lab) - 1), float(-(pr * np.log(pr)).sum() / np.log(len(lab))), rev / (len(lab) - 1)
    s, k, lab = best
    f["cl_k"], f["cl_sil"] = k, s
    f["cl_switch"], f["cl_dwell_ent"], f["cl_revisit"] = stats(lab)
    f["cl3_switch"], f["cl3_dwell_ent"], f["cl3_revisit"] = stats(lab3)
    return f


def one(path):
    z = np.load(path)
    roles = z["roles"]; ids = z["ids"]; gen = np.where(roles == 1)[0]
    keep = z["keep36"]; P = z["proj36"].astype(np.float32)[keep]
    cls = tok_class(ids[gen])[keep]
    f = {"task_id": None}
    # 1) R8 by token class (path restricted to that class, consecutive in time)
    for c, nm in ((0, "digit"), (1, "word"), (2, "other")):
        Q = P[cls == c]
        f[f"R8_{nm}"] = _slow_ratio(Q, 8) if len(Q) >= 256 else np.nan
        f[f"share_{nm}"] = float(np.mean(cls == c))
    Q = P[cls != 0]; f["R8_nodigit"] = _slow_ratio(Q, 8)
    # 2) time profile: R8 in 10 equal parts, normalised by whole-path variance so parts are comparable
    tot = P.var(0).sum(); dec = []
    for part in np.array_split(P, 10):
        B = len(part) // 8
        M = part[:B * 8].reshape(B, 8, -1).mean(1)
        dec.append(8 * M.var(0).sum() / part.var(0).sum() if B >= 4 else np.nan)
    dec = np.array(dec)
    f.update({f"R8_dec{i}": v for i, v in enumerate(dec)})
    f["R8_first3"], f["R8_mid3"], f["R8_last3"] = np.nanmean(dec[:3]), np.nanmean(dec[3:7]), np.nanmean(dec[7:])
    ok = ~np.isnan(dec)
    f["R8_slope"] = np.polyfit(np.arange(10)[ok], dec[ok], 1)[0] if ok.sum() >= 4 else np.nan
    f["R8_dec_sd"], f["R8_dec_max"] = np.nanstd(dec), np.nanmax(dec)
    f["R8_argmax"] = float(np.nanargmax(dec)) if ok.any() else np.nan
    # 3) slow-path clusters and switching
    f.update(clusters(P))
    return f


def work(path):
    i = int(os.path.basename(path)[1:4]); f = one(path); f["i"] = i; return f


if __name__ == "__main__":
    import json
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(sys.argv[1], "g*.npz")))
    if "--limit" in sys.argv:
        files = files[:int(sys.argv[sys.argv.index("--limit") + 1])]
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    t0 = time.time(); rows = []
    with Pool(8) as pool:
        for n, f in enumerate(pool.imap_unordered(work, files)):
            f["task_id"] = idx[f["i"]]; rows.append(f)
            if n % 20 == 0:
                print(n, "%.0fs" % (time.time() - t0), flush=True)
    rows.sort(key=lambda r: r["i"])
    keys = ["i", "task_id"] + [k for k in rows[0] if k not in ("i", "task_id")]
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("done", len(rows), "%.0fs" % (time.time() - t0))
