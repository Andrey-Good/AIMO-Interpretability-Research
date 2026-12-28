"""Exp 05: shape numbers of the layer-36 slow path (blocks of W tokens) for every task, the same numbers on phase surrogates
(same per-coordinate spectrum -> same R8), and a depth-3 path signature on the top-3 slow directions.
usage: shape05.py <npz_dir> <out_prefix> [--W 256] [--nsur 5] [--limit N]"""
import os, sys, glob, csv, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio

K = 8          # slow directions kept for shape numbers
KS = 3         # directions for the signature
NUM = ("straight", "dims", "pc1", "turns", "coherence", "cumturns", "turn_deg", "vacf1", "vacf_min", "vacf_zero", "shrink", "lin_r2")


def phase_surrogate(P, rng):
    F = np.fft.rfft(P - P.mean(0), axis=0)
    ph = np.exp(2j * np.pi * rng.uniform(size=F.shape)); ph[0] = 1
    return np.fft.irfft(F * ph, n=len(P), axis=0) + P.mean(0)


def slow_path(P, W):
    B = len(P) // W
    S = P[:B * W].reshape(B, W, -1).mean(1)
    return S - S.mean(0)


def sig3(Z):
    """Signature levels 1..3 of the piecewise-linear path Z (n x d), via Chen's identity."""
    d = Z.shape[1]; s1 = np.zeros(d); s2 = np.zeros((d, d)); s3 = np.zeros((d, d, d))
    for a in np.diff(Z, axis=0):
        aa = np.outer(a, a)
        s3 = s3 + np.einsum("ij,k->ijk", s2, a) + np.einsum("i,jk->ijk", s1, aa / 2) + np.einsum("ij,k->ijk", aa, a) / 6
        s2 = s2 + np.outer(s1, a) + aa / 2
        s1 = s1 + a
    return np.r_[s1, s2.ravel(), s3.ravel()]


def describe(S):
    f = {}
    _, s, Vt = np.linalg.svd(S, full_matrices=False); ev = s ** 2
    f["pc1"] = ev[0] / ev.sum(); f["dims"] = ev.sum() ** 2 / (ev ** 2).sum()
    Z = S @ Vt[:K].T
    d = np.diff(Z, axis=0); L = np.linalg.norm(d, axis=1) + 1e-12
    f["straight"] = np.linalg.norm(Z[-1] - Z[0]) / L.sum()
    t = np.linspace(-1, 1, len(Z)); f["lin_r2"] = float(((t @ Z) ** 2).sum() / (t @ t) / (Z ** 2).sum())  # share of slow variance on a straight line in time
    X0 = Z[:-1] - Z[0]; A = 0.5 * (X0.T @ d - d.T @ X0)
    ua, sa, _ = np.linalg.svd(A)
    f["turns"] = sa[0] / (np.pi * Z.var(0).sum())
    p2 = d @ ua[:, :2]; dth = np.diff(np.unwrap(np.arctan2(p2[:, 1], p2[:, 0])))
    f["coherence"] = abs(dth.sum()) / (np.abs(dth).sum() + 1e-12); f["cumturns"] = abs(dth.sum()) / (2 * np.pi) / len(dth)  # per block
    c = np.sum(d[1:] * d[:-1], 1) / (L[1:] * L[:-1]); f["turn_deg"] = float(np.degrees(np.mean(np.arccos(np.clip(c, -1, 1)))))
    vac = np.array([np.mean(np.sum(d[l:] * d[:-l], 1) / (L[l:] * L[:-l])) for l in range(1, min(16, len(d) - 2))])
    f["vacf1"] = vac[0]; f["vacf_min"] = vac.min(); f["vacf_zero"] = float(np.argmax(vac < 0) + 1) if (vac < 0).any() else float(len(vac) + 1)
    n3 = len(Z) // 3; f["shrink"] = float(np.sqrt(Z[-n3:].var(0).sum() / Z[:n3].var(0).sum()))
    # signature on top-3 directions: scale-free, signs fixed so that each direction ends higher than it starts
    Z3 = S @ Vt[:KS].T; Z3 = Z3 / np.sqrt((Z3 ** 2).sum(1).mean()); Z3 = Z3 * np.sign(Z3[-1] - Z3[0] + 1e-12)
    return f, sig3(Z3), Z3


def work(args):
    path, W, nsur = args
    i = int(os.path.basename(path)[1:4]); rng = np.random.default_rng(i)
    z = np.load(path); P = z["proj36"].astype(np.float32)[z["keep36"]]
    if len(P) // W < 10:
        return dict(i=i, nblocks=len(P) // W), None, None, None
    fr, sr, Zr = describe(slow_path(P, W))
    fs, ss = [], []
    for _ in range(nsur):
        f, s, Zs = describe(slow_path(phase_surrogate(P, rng), W)); fs.append(f); ss.append(s)
    row = dict(i=i, nblocks=len(P) // W, R8=_slow_ratio(P, 8))
    for k in NUM:
        m = float(np.mean([f[k] for f in fs]))
        row[k] = fr[k]; row[k + "_sur"] = m; row[k + "_ex"] = fr[k] - m
    return row, sr, np.mean(ss, 0), (Zr, Zs)


if __name__ == "__main__":
    from multiprocessing import Pool
    a = sys.argv; W = int(a[a.index("--W") + 1]) if "--W" in a else 256; nsur = int(a[a.index("--nsur") + 1]) if "--nsur" in a else 5
    files = sorted(glob.glob(os.path.join(a[1], "g*.npz")))
    if "--limit" in a: files = files[:int(a[a.index("--limit") + 1])]
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    t0 = time.time(); rows, sig, sigs, paths = [], {}, {}, {}
    with Pool(8) as pool:
        for n, (row, sr, ss, zz) in enumerate(pool.imap_unordered(work, [(f, W, nsur) for f in files])):
            row["task_id"] = idx[row["i"]]; rows.append(row)
            if sr is not None:
                sig[row["task_id"]] = sr; sigs[row["task_id"]] = ss; paths[row["task_id"]] = zz
            if n % 40 == 0: print(n, "%.0fs" % (time.time() - t0), flush=True)
    rows.sort(key=lambda r: r["i"]); keys = list(max(rows, key=len))
    keys = ["i", "task_id"] + [k for k in keys if k not in ("i", "task_id")]
    with open(a[2] + ".csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    t = sorted(sig); np.savez(a[2] + "_sig.npz", ids=np.array(t), sig=np.array([sig[k] for k in t]), sig_sur=np.array([sigs[k] for k in t]))
    np.savez(a[2] + "_paths.npz", **{f"{k}__real": paths[k][0] for k in t}, **{f"{k}__sur": paths[k][1] for k in t})
    print("done", len(rows), "with shape", len(t), "%.0fs" % (time.time() - t0))
