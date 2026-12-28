"""Exp 08: the other AI's proposals as per-task features (layer paths from g*.npz, top-20 logits from t*.npz).
- lexical-mode test of R8: R8 of the token-type sequence, of the predicted type mix, of token identity; R8 of layer 36 after removing type means
- R8 anatomy: autocorrelation by lag, R_w ~ 1 + 2 * sum_k (1 - k/w) rho(k)
- idea 2: kurtosis of jumps between consecutive w-token block means, real vs phase surrogate (shared phases keep cross-spectra)
- idea 3: </think> contrast: R8 before/after, cosine distance and norm shift, last 256 think tokens vs the after-think text
- idea 4: absolute start window (first 256 tokens) vs the whole trace, layers 18/27/36
usage: feats08.py <geom_dir> <logits_dir> <out.csv> [--limit N]"""
import os, sys, glob, csv, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio, T6, WAIT

T7 = T6.astype(np.int64); T7[list(WAIT)] = 6          # 6 token types + hesitation words (Wait/Hmm/But/Alternatively)
CODE = np.random.default_rng(7).standard_normal((len(T6), 64)).astype(np.float32)   # random code per token id
LAGS = (1, 2, 3, 4, 5, 6, 7, 8, 16, 64)


def bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def acf(P, lags):
    X = P - P.mean(0); v = (X * X).sum() / len(X)
    return [float((X[k:] * X[:-k]).sum() / (len(X) - k) / v) for k in lags]


def jumps(P, w):
    """kurtosis of squared jump lengths between consecutive block means, and the share of the top 1% jumps"""
    B = len(P) // w
    if B < 16:
        return np.nan, np.nan
    M = P[:B * w].reshape(B, w, -1).mean(1); n2 = ((M[1:] - M[:-1]) ** 2).sum(1)
    return float((n2 ** 2).mean() / n2.mean() ** 2), float(np.sort(n2)[-max(1, len(n2) // 100):].sum() / n2.sum())


def surrogate(P, rng):
    """random phases shared by all coordinates: same spectra and cross-spectra, timing of jumps destroyed"""
    F = np.fft.rfft(P - P.mean(0), axis=0); ph = np.exp(2j * np.pi * rng.uniform(size=len(F))); ph[0] = 1
    return np.fft.irfft(F * ph[:, None], n=len(P), axis=0) + P.mean(0)


def minus_group_means(P, grp):
    R = P.copy()
    for k in np.unique(grp):
        R[grp == k] -= R[grp == k].mean(0)
    return R


def one(gpath, tpath, rng):
    z = np.load(gpath); roles = z["roles"]; gid = z["ids"][roles == 1]; te = int(z["think_end_pos"])
    keep = z["keep36"]; pos = np.where(keep)[0]; P = z["proj36"].astype(np.float64)[keep]; g = gid[keep]
    f = {"R8": _slow_ratio(P, 8)}
    # --- lexical mode: does R8 just measure how long the model stays in one token type?
    c = T7[g]
    f["R8_type"] = _slow_ratio(np.eye(7)[c], 8)
    f["R8_tokid"] = _slow_ratio(CODE[g].astype(np.float64), 8)
    R = minus_group_means(P, c)
    f["R8_minus_type"] = _slow_ratio(R, 8); f["type_var_share"] = 1 - R.var(0).sum() / P.var(0).sum()
    c2 = c[:-1] * 7 + c[1:]                        # current x next token type (layer 36 predicts the next token)
    R = minus_group_means(P[:-1], c2)
    f["R8_minus_type2"] = _slow_ratio(R, 8); f["type2_var_share"] = 1 - R.var(0).sum() / P[:-1].var(0).sum()
    t = np.load(tpath, allow_pickle=True); gen = t["token_roles"] == 1
    lid = t["top20_token_ids"][gen][keep]; lg = bf16(t["top20_logits"][gen][keep])
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    mix = np.zeros((len(P), 7)); np.add.at(mix, (np.repeat(np.arange(len(P)), lid.shape[1]), T7[lid].ravel()), p.ravel())
    f["R8_predtype"] = _slow_ratio(mix, 8)
    math = np.isin(T6[gid], (0, 4))                # digit or LaTeX token
    runs = np.diff(np.r_[-1, np.where(math)[0], len(gid)]) - 1   # lengths of stretches without any math token
    f["verbal_run_share100"] = runs[runs >= 100].sum() / len(gid); f["verbal_run_max_share"] = runs.max() / len(gid)
    f["math_switch_rate"] = float((math[1:] != math[:-1]).mean()); f["hes_rate"] = 1000 * float(np.isin(gid, list(WAIT)).mean())
    # --- anatomy: autocorrelation by lag
    a = acf(P, LAGS)
    for k, v in zip(LAGS, a):
        f[f"acf{k}"] = v
    f["R8_from_acf"] = 1 + 2 * sum((1 - k / 8) * v for k, v in zip(LAGS[:7], a[:7]))
    # --- idea 2: jumps between block means, real vs surrogate
    S = [surrogate(P, rng) for _ in range(2)]
    for w in (1, 8, 16):
        f[f"jkurt_w{w}"], f[f"jtop_w{w}"] = jumps(P, w)
        js = np.array([jumps(s, w) for s in S])
        f[f"jkurt_w{w}_x"] = f[f"jkurt_w{w}"] / js[:, 0].mean(); f[f"jtop_w{w}_x"] = f[f"jtop_w{w}"] / js[:, 1].mean()
    # --- idea 3: draft (<think>) vs clean copy (after </think>)
    nan = dict.fromkeys(["after_len", "R8_think", "R8_after", "R8_ta_ratio", "R8_ta_diff", "cos_ta27", "cos_ta36", "nrm_ta27", "nrm_ta36"], np.nan)
    f.update(nan)
    if te > 0:
        th, af = pos < te, pos > te
        f["after_len"] = float(np.log1p(af.sum())); f["R8_think"] = _slow_ratio(P[th], 8)
        if af.sum() >= 64:
            f["R8_after"] = _slow_ratio(P[af], 8); f["R8_ta_ratio"] = f["R8_think"] / f["R8_after"]; f["R8_ta_diff"] = f["R8_think"] - f["R8_after"]
        for l in [l for l in (27, 36) if f"proj{l}" in z.files]:
            kl = z[f"keep{l}"]; idx = np.arange(len(kl)); Pl = z[f"proj{l}"]
            A, B = kl & (idx < te), kl & (idx > te)
            if B.sum() >= 16:
                u = Pl[np.where(A)[0][-256:]].astype(np.float64).mean(0); v = Pl[B].astype(np.float64).mean(0)
                f[f"cos_ta{l}"] = 1 - u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
                if "lay_nrm" not in z.files:
                    continue
                nr = z["lay_nrm"][roles == 1, l].astype(np.float64)
                f[f"nrm_ta{l}"] = nr[B].mean() / nr[np.where(A)[0][-256:]].mean()
    # --- idea 4: absolute start window (problem restatement) vs the whole trace
    for l in [l for l in (18, 27, 36) if f"proj{l}" in z.files]:
        Pl = P if l == 36 else z[f"proj{l}"].astype(np.float64)[z[f"keep{l}"]]
        tot = Pl.var(0).sum(); S0 = Pl[:256]; st = np.linalg.norm(np.diff(Pl, axis=0), axis=1)
        f[f"start_var{l}"] = S0.var(0).sum() / tot; f[f"start_step{l}"] = st[:255].mean() / st.mean()
        f[f"start_dist{l}"] = np.linalg.norm(S0.mean(0) - Pl.mean(0)) / np.sqrt(tot); f[f"R8_start{l}"] = _slow_ratio(S0, 8)
    f["R8_start512_36"] = _slow_ratio(P[:512], 8)
    return f


def work(a):
    gpath, tdir = a; i = int(os.path.basename(gpath)[1:4])
    f = one(gpath, os.path.join(tdir, "t%03d.npz" % i), np.random.default_rng(i)); f["i"] = i
    return f


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(sys.argv[1], "g*.npz")))
    if "--limit" in sys.argv:
        files = files[:int(sys.argv[sys.argv.index("--limit") + 1])]
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(8) as pool:
        rows = pool.map(work, [(p, sys.argv[2]) for p in files])
    for r in rows:
        r["task_id"] = idx[r["i"]]
    keys = ["i", "task_id"] + [k for k in rows[0] if k not in ("i", "task_id")]
    with open(sys.argv[3], "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print("done %d tasks %.0fs" % (len(rows), time.time() - t0))
