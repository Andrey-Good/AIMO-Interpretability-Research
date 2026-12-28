"""Exp 07: R on text units (sentences, paragraphs) instead of fixed 8-token blocks, layer-36 projected path.
Each unit (any length) is averaged into one point. Controls: same unit sizes cut at random places; fixed block = median unit size.
usage: text_units07.py <npz_dir> <out.csv> [--limit N] [--show]"""
import os, sys, glob, csv, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import TOK_JSON, _slow_ratio

_v = json.load(open(TOK_JSON, encoding="utf-8"))["model"]["vocab"]
S = {i: s for s, i in _v.items()}
S.update({a["id"]: a["content"] for a in json.load(open(TOK_JSON, encoding="utf-8"))["added_tokens"]})
NV = max(S) + 1
NL = np.zeros(NV, bool); BL = np.zeros(NV, bool); END = np.zeros(NV, bool); SPC = np.zeros(NV, bool)
for i, s in S.items():
    NL[i] = "Ċ" in s; BL[i] = "ĊĊ" in s
    END[i] = s.rstrip("Ġ").endswith((".", "?", "!", ".)", ".**", ".$", ".\\]"))
    SPC[i] = s.startswith(("Ġ", "Ċ"))


def units(gid, kind):
    """Unit id per generated token. A boundary token closes its unit."""
    g = np.clip(gid, 0, NV - 1)
    if kind == "par":
        end = BL[g]
    else:  # sentence: newline, or .?! followed by a space/newline token
        nxt = np.r_[SPC[g[1:]] | NL[g[1:]], True]
        end = NL[g] | (END[g] & nxt)
    return np.r_[0, np.cumsum(end[:-1])]


def anova_r(P, lab):
    """between-unit mean square / token mean square; iid tokens -> 1, slow drift -> grows with unit size."""
    mu = P.mean(0); tot = ((P - mu) ** 2).sum() / (len(P) - 1)
    u, inv, n = np.unique(lab, return_inverse=True, return_counts=True)
    M = np.zeros((len(u), P.shape[1])); np.add.at(M, inv, P); M /= n[:, None]
    btw = (n * ((M - mu) ** 2).sum(1)).sum() / (len(u) - 1)
    eq = n.mean() * M.var(0).sum() / P.var(0).sum()   # every unit one equal point (user's literal version)
    return btw / tot, eq, n


def one(path, rng):
    z = np.load(path)
    roles = z["roles"]; gid = z["ids"][roles == 1]; keep = z["keep36"]
    P = z["proj36"].astype(np.float64)[keep]
    f = {"R8": _slow_ratio(P, 8)}
    for kind in ("sent", "par"):
        lab = units(gid, kind)[keep]
        r, eq, n = anova_r(P, lab)
        f[f"R_{kind}"], f[f"Req_{kind}"] = r, eq
        f[f"n_{kind}"], f[f"size_{kind}"], f[f"sizecv_{kind}"] = len(n), float(np.median(n)), float(n.std() / n.mean())
        rr = []
        for _ in range(3):                                   # same sizes, random order -> cuts not at real boundaries
            nn = rng.permutation(n); rr.append(anova_r(P, np.repeat(np.arange(len(nn)), nn))[0])
        f[f"R_{kind}_rand"] = float(np.mean(rr)); f[f"R_{kind}_align"] = r / np.mean(rr)
        f[f"R_{kind}_wmed"] = _slow_ratio(P, max(2, int(round(np.mean(n)))))
        # R grows with unit size, and unit size differs between tasks -> map to the 8-token scale: R ~ 1 + (n0-1)*slow share
        n0 = (n.sum() - (n ** 2).sum() / n.sum()) / (len(n) - 1)   # ANOVA effective group size for unequal groups
        f[f"Rn_{kind}"] = 1 + 7 * (r - 1) / (n0 - 1); f[f"Rn_{kind}_rand"] = 1 + 7 * (np.mean(rr) - 1) / (n0 - 1)
    return f


def work(path):
    i = int(os.path.basename(path)[1:4]); f = one(path, np.random.default_rng(i)); f["i"] = i; return f


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(sys.argv[1], "g*.npz")))
    if "--show" in sys.argv:          # print the first units of one task to check the splitting
        z = np.load(files[0]); gid = z["ids"][z["roles"] == 1]
        for kind in ("sent", "par"):
            lab = units(gid, kind); print("==", kind, lab.max() + 1, "units for", len(gid), "tokens")
            for u in range(40, 46):
                print(repr("".join(S[t] for t in gid[lab == u]).replace("Ġ", " ").replace("Ċ", "\n")[:160]))
        sys.exit()
    if "--limit" in sys.argv:
        files = files[:int(sys.argv[sys.argv.index("--limit") + 1])]
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(8) as pool:
        rows = pool.map(work, files)
    for r in rows:
        r["task_id"] = idx[r["i"]]
    keys = ["i", "task_id"] + [k for k in rows[0] if k not in ("i", "task_id")]
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print("done %d tasks %.0fs" % (len(rows), time.time() - t0))
