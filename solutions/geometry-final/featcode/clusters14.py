"""Exp 14: clusters ('кучки') and the transits between them on the reasoning path (Andrey 27.10, plus my variants).
Path = the <think> part of the token path of one layer (proj{layer}, 256-d, keep mask). No labels used.
Points (scales): means of 8 / 32 / 256 consecutive kept tokens (p8 = the points of R8, p32, p256) and blank-line steps (st).
Per task the points are reduced to 20 principal directions; distances are taken there.
Clusters, two algorithms:
  sp  stay points ('stops and moves' from GPS trajectory mining): a stay = the path keeps within radius D of its running
      centre for >= T points; stays whose centres are closer than D form one place ('кучка'); points outside stays = transits.
      D = 1.5 (sp) or 1.0 (sp1, stricter) x the typical RMS spread of T consecutive points of the task (scale-free).
  hd  HDBSCAN on the first 5 principal directions (space only, smallest cluster >= 256 tokens); noise = transits; noise gaps <= 2 points = jitter.
Transits are typed (Andrey): back to the same place / to a new place / to an old place (visited before, not the last one).
Answer: the place nearest to the final \\boxed state (ans{layer}_boxed), and the place where the path was at the text moment.
Surrogate: multivariate phase randomisation of the token path (one random phase per frequency, shared by all coordinates)
keeps the spectrum and all linear correlations - R8 and the PCA shape of a Gaussian walk stay - and destroys only
non-Gaussian structure such as real metastable clusters and jumps. Every feature: real, mean of n_sur surrogates ('_sur'),
real minus surrogate ('_dsur').
RQA (recurrence map, eps = 5% / 10% quantile of the task's distances) on p32 and steps; steps also in full 4096-d (cosine).
Sentences ('sent', as in exp 07) can be added as one more way to cut the path: reps=sent.
usage: clusters14.py <geom_dir> <f13.csv> <out.csv> [layer=36] [n_sur=2] [limit|0] [reps=p8,p32,p256,st]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, math, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import linkage, fcluster

NPC, GAP_HD = 20, 2
W = {"p8": 8, "p32": 32, "p256": 256}
TMIN = {"p8": 8, "p32": 4, "p256": 3, "st": 4, "sent": 8}
REPS = ("p8", "p32", "p256", "st")
_R = {}


def rproj(H=4096):
    """the projection of geom_lib / project_last.py: randn(H, 256, seed 12345) / 16 (H = hidden size of the model)"""
    if H not in _R:
        import torch
        g = torch.Generator().manual_seed(12345)
        _R[H] = (torch.randn(H, 256, generator=g) / math.sqrt(256)).numpy().astype(np.float64)
    return _R[H]


def surrogate(P, rng):
    mu = P.mean(0); F = np.fft.rfft(P - mu, axis=0)
    ph = np.exp(2j * np.pi * rng.random(F.shape[0])); ph[0] = 1
    if len(P) % 2 == 0:
        ph[-1] = 1
    return np.fft.irfft(F * ph[:, None], n=len(P), axis=0) + mu


def points(P, pos, rep, sb):
    """P: kept think tokens glued (n x d), pos: their original positions -> points X and their glued token ranges"""
    if rep in W:
        w = W[rep]; B = len(P) // w
        if B == 0:
            return np.zeros((0, P.shape[1])), np.zeros((0, 2), int)
        return P[:B * w].reshape(B, w, -1).mean(1), np.c_[np.arange(B) * w, np.arange(1, B + 1) * w]
    lo = np.searchsorted(pos, sb[:, 0]); hi = np.searchsorted(pos, sb[:, 1]); ok = hi > lo; lo, hi = lo[ok], hi[ok]
    cs = np.r_[np.zeros((1, P.shape[1])), np.cumsum(P, 0)]
    return (cs[hi] - cs[lo]) / (hi - lo)[:, None], np.c_[lo, hi]


def pca(X, k=NPC):
    mu = X.mean(0); _, _, Vt = np.linalg.svd(X - mu, full_matrices=False); V = Vt[:min(k, len(X) - 1)]
    return (X - mu) @ V.T, (lambda a: (a - mu) @ V.T)


def labels_sp(Y, T, mult=1.5):
    """a stay starts where T consecutive points all lie within D of their own centre and goes on while the next point is
    within D of the running centre; D = mult x the typical (median) RMS spread of T consecutive points of this task"""
    n = len(Y); st = []
    if n < 2 * T:
        return -np.ones(n, int)
    cs = np.r_[np.zeros((1, Y.shape[1])), np.cumsum(Y, 0)]
    win = np.lib.stride_tricks.sliding_window_view(Y, T, axis=0).transpose(0, 2, 1)       # (n-T+1, T, d)
    cen = (cs[T:] - cs[:-T]) / T
    dd = np.sqrt(((win - cen[:, None]) ** 2).sum(2))
    D = mult * np.median(np.sqrt((dd ** 2).mean(1))); seed = dd.max(1) <= D
    i = 0
    while i <= n - T:
        if not seed[i]:
            i += 1; continue
        s = cs[i + T] - cs[i]; c = T; j = i + T
        while j < n and np.sqrt(((Y[j] - s / c) ** 2).sum()) <= D:
            s = s + Y[j]; c += 1; j += 1
        st.append((i, j)); i = j
    lab = -np.ones(n, int)
    if st:
        C = np.array([Y[a:b].mean(0) for a, b in st])
        pl = fcluster(linkage(C, "average"), D, "distance") - 1 if len(st) > 1 else np.zeros(1, int)
        for (a, b), p in zip(st, pl):
            lab[a:b] = p
    return lab


def labels_hd(Y, min_size):
    """HDBSCAN; the smallest cluster holds >= 256 tokens (min_size points), so the count can grow with length like sp"""
    from sklearn.cluster import HDBSCAN
    n = len(Y)
    if n < 3 * min_size:
        return -np.ones(n, int)
    return HDBSCAN(min_cluster_size=min_size, min_samples=min(min_size, 10)).fit_predict(Y)


def visits(lab, gap):
    vis = []; n = len(lab); i = 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        if lab[i] >= 0:
            if vis and vis[-1][0] == lab[i] and i - vis[-1][2] <= gap:
                vis[-1][2] = j
            else:
                vis.append([int(lab[i]), i, j])
        i = j
    return vis


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def seq_feats(Y, lab, gap, rg, pos, te, Pk, ans_y, mom_pt):
    f = {}; n = len(Y); vis = visits(lab, gap); ntok = max(te, 1)
    tokc = rg[:, 1] - rg[:, 0]
    grad = np.sqrt(((Y - Y.mean(0)) ** 2).sum(1).mean()) + 1e-12
    lag = np.sqrt(((Y[1:] - Y[:-1]) ** 2).sum(1)); medlag = np.median(lag) + 1e-12
    vp = -np.ones(n, int)
    for l, a, b in vis:
        vp[a:b] = l
    places = sorted({v[0] for v in vis})
    f["n_places"] = len(places); f["n_visits"] = len(vis)
    f["places_per1k"] = len(places) / ntok * 1000; f["visits_per1k"] = len(vis) / ntok * 1000
    f["time_in_places"] = float((vp >= 0).mean())
    if not vis:
        return f
    f["visit_len"] = float(np.mean([b - a for _, a, b in vis])); f["visit_tok"] = float(np.mean([tokc[a:b].sum() for _, a, b in vis]))
    sh = np.array([(vp == p).sum() for p in places], float); sh /= sh.sum()
    f["max_place_share"] = float(sh.max()); f["place_entropy"] = float(-(sh * np.log(sh)).sum() / np.log(len(sh))) if len(sh) > 1 else 0.0
    seen = {vis[0][0]}; tr = []
    for k in range(len(vis) - 1):
        p, q = vis[k][0], vis[k + 1][0]
        tr.append(("same" if q == p else ("old" if q in seen else "new"), vis[k][2], vis[k + 1][1], k)); seen.add(q)
    f["n_transits"] = len(tr); f["transits_per1k"] = len(tr) / ntok * 1000
    for typ in ("same", "new", "old"):
        c = sum(t[0] == typ for t in tr)
        f["tr_" + typ] = c; f["tr_%s_per1k" % typ] = c / ntok * 1000; f["tr_%s_share" % typ] = c / len(tr) if tr else np.nan
    cent = {p: Y[vp == p].mean(0) for p in places}
    rp = [np.sqrt(((Y[vp == p] - cent[p]) ** 2).sum(1).mean()) for p in places]
    rv = [np.sqrt(((Y[a:b] - Y[a:b].mean(0)) ** 2).sum(1).mean()) for _, a, b in vis]
    f["radius_place_rel"] = float(np.mean(rp) / grad); f["radius_visit_rel"] = float(np.mean(rv) / grad)
    inside = (vp[:-1] >= 0) & (vp[1:] == vp[:-1])
    f["jitter_in_rel"] = float(lag[inside].mean() / medlag) if inside.any() else np.nan
    f["jitter_in_over_tr"] = float(lag[inside].mean() / lag[~inside].mean()) if inside.any() and (~inside).any() else np.nan
    if tr:
        f["tr_len"] = float(np.mean([b - a for _, a, b, _ in tr]))
        f["tr_tok"] = float(np.mean([tokc[a:b].sum() for _, a, b, _ in tr]))
        stt, spd, ch, ex = [], [], [], []
        for typ, a, b, k in tr:
            c = Y[b] - Y[a - 1]; chord = np.linalg.norm(c); path = lag[a - 1:b].sum()
            stt.append(chord / (path + 1e-12)); spd.append(chord / (b - a + 1) / medlag); ch.append(c)
            ex.append(_cos(Y[a - 1] - Y[vis[k][1]:vis[k][2]].mean(0), c))
        f["tr_straight"] = float(np.mean(stt)); f["tr_speed"] = float(np.mean(spd)); f["exit_cos"] = float(np.mean(ex))
        f["tr_turn_cos"] = float(np.mean([_cos(ch[k], ch[k + 1]) for k in range(len(ch) - 1)])) if len(ch) > 1 else np.nan
        sep = [np.linalg.norm(cent[vis[k + 1][0]] - cent[vis[k][0]]) for typ, a, b, k in tr if typ != "same"]
        f["separation"] = float(np.mean(sep) / (np.mean(rp) + 1e-12)) if sep else np.nan
    tin = np.zeros(len(Pk), bool); cov = np.zeros(len(Pk), bool)
    for i in range(n):
        cov[rg[i, 0]:rg[i, 1]] = True
        if vp[i] >= 0:
            tin[rg[i, 0]:rg[i, 1]] = True
    f["R8_in"] = float(_slow_ratio(Pk[tin], 8)) if tin.sum() >= 128 else np.nan
    f["R8_tr"] = float(_slow_ratio(Pk[cov & ~tin], 8)) if (cov & ~tin).sum() >= 128 else np.nan
    f["R8_in_over_tr"] = f["R8_in"] / f["R8_tr"] if np.isfinite(f["R8_in"] * f["R8_tr"]) else np.nan
    if ans_y is not None:
        d = {p: np.linalg.norm(cent[p] - ans_y) for p in places}; ap = min(d, key=d.get)
        first = next(k for k, v in enumerate(vis) if v[0] == ap); later = vis[first:]
        nv = sum(v[0] == ap for v in later)
        f["ans_gap_rel"] = float(d[ap] / grad); f["ans_first_rel"] = float(pos[rg[vis[first][1], 0]] / ntok)
        f["ans_visits"] = nv; f["ans_exits"] = nv - (1 if vis[-1][0] == ap else 0)
        f["ans_time_after"] = float((vp[vis[first][1]:] == ap).mean()); f["ans_others_after"] = len({v[0] for v in later if v[0] != ap})
    if mom_pt is not None and 0 <= mom_pt < n:
        prev = [v for v in vis if v[1] <= mom_pt]
        if prev:
            mp = prev[-1][0]; after = [v for v in vis if v[2] > mom_pt]; before = {v[0] for v in vis if v[1] < mom_pt}
            f["mom_time_after"] = float((vp[mom_pt:] == mp).mean())
            f["mom_places_after"] = len({v[0] for v in after}); f["mom_new_after"] = len({v[0] for v in after if v[0] not in before})
            f["mom_returns"] = sum(1 for k in range(1, len(after)) if after[k][0] == mp and after[k - 1][0] != mp)
            ta = tr and [t for t in tr if t[1] > mom_pt]
            tok_after = max(te - pos[rg[mom_pt, 0]], 1)
            f["mom_tr_per1k"] = len(ta) / tok_after * 1000 if tr else 0.0
            for typ in ("same", "new", "old"):
                f["mom_tr_%s_share" % typ] = sum(t[0] == typ for t in ta) / len(ta) if ta else np.nan
    return f


def _runs(v):
    dv = np.diff(np.r_[0, v.astype(np.int8), 0]); return np.where(dv == -1)[0] - np.where(dv == 1)[0]


def rqa(D, q, far=20):
    n = len(D)
    if n < 20:
        return {}
    iu = np.triu_indices(n, 2); eps = np.quantile(D[iu], q)
    Rm = D <= eps; ii = np.arange(n); Rm[np.abs(ii[:, None] - ii[None, :]) < 2] = False
    dl = np.concatenate([_runs(np.diagonal(Rm, d)) for d in range(2, n)] or [np.zeros(0, int)])
    vl = np.concatenate([_runs(Rm[:, j]) for j in range(n)])
    f = {}
    f["DET"] = float(dl[dl >= 2].sum() / max(dl.sum(), 1)); f["L"] = float(dl[dl >= 2].mean()) if (dl >= 2).any() else 0.0
    f["Lmax_rel"] = float(dl.max() / n) if len(dl) else 0.0
    if (dl >= 2).any():
        _, c = np.unique(dl[dl >= 2], return_counts=True); p = c / c.sum(); f["ENTR"] = float(-(p * np.log(p)).sum())
    else:
        f["ENTR"] = 0.0
    f["LAM"] = float(vl[vl >= 2].sum() / max(vl.sum(), 1)); f["TT"] = float(vl[vl >= 2].mean()) if (vl >= 2).any() else 0.0
    up = np.triu(Rm, 2)
    f["far_share"] = float(np.triu(Rm, far + 1).sum() / max(up.sum(), 1))
    nxt = np.where(up.any(1), up.argmax(1) - ii, -1); nxt = nxt[nxt > 0]
    f["rec_time_med_rel"] = float(np.median(nxt) / n) if len(nxt) else np.nan
    return f


def _dist(Y):
    G = Y @ Y.T; s = np.diag(G); return np.sqrt(np.maximum(s[:, None] + s[None, :] - 2 * G, 0))


def one_path(P, pos, te, bounds, ans256, mom_tok, reps=REPS):
    """all features of one path (real or surrogate); bounds: unit borders (original positions) for 'st' and 'sent'"""
    out = {}
    for rep in reps:
        X, rg = points(P, pos, rep, bounds.get(rep))
        if len(X) < 12:
            continue
        Y, tf = pca(X); ans_y = tf(ans256) if ans256 is not None else None
        mom_pt = None
        if mom_tok is not None:
            gi = int(np.searchsorted(pos, mom_tok)); mom_pt = int(np.searchsorted(rg[:, 0], gi, "right") - 1)
        min_size = max(5, int(round(256 / max(np.mean(rg[:, 1] - rg[:, 0]), 1))))
        for alg, lab, gap in (("sp", labels_sp(Y, TMIN[rep], 1.5), 0), ("sp1", labels_sp(Y, TMIN[rep], 1.0), 0),
                              ("hd", labels_hd(Y[:, :5], min_size), GAP_HD)):
            for k, v in seq_feats(Y, lab, gap, rg, pos, te, P, ans_y, mom_pt).items():
                out[f"{rep}_{alg}_{k}"] = v
        if rep in ("p32", "st", "sent"):
            Dm = _dist(Y)
            for q in (0.05, 0.10):
                for k, v in rqa(Dm, q).items():
                    out[f"{rep}_rqa{int(q * 100)}_{k}"] = v
    return out


def task(gpath, mom, layer, n_sur, reps=REPS):
    try:
        return _task(gpath, mom, layer, n_sur, reps)
    except Exception as e:  # one odd task must not stop the run
        return {"i": int(os.path.basename(gpath)[1:4]), "error": repr(e)[:200], "seconds": 0.0}


def _task(gpath, mom, layer, n_sur, reps=REPS):
    warnings.filterwarnings("ignore")
    t0 = time.time(); i = int(os.path.basename(gpath)[1:4])
    z = np.load(gpath); te = int(z["think_end_pos"]); keep = z[f"keep{layer}"]; n = len(keep)
    if te < 0:
        te = n
    pos = np.where(keep[:te])[0]; P = z[f"proj{layer}"][:te].astype(np.float64)[pos]
    sb = z["step_bounds"]; sb = sb[sb[:, 1] <= te]
    ans = z[f"ans{layer}_boxed"].astype(np.float64) @ rproj(z[f"ans{layer}_boxed"].shape[0]) if f"ans{layer}_boxed" in z.files else None
    bounds = {"st": sb}
    if "sent" in reps:   # sentences as in exp 07: a newline, or . ? ! followed by a space / newline token
        from text_units07 import units
        u = units(z["ids"][z["roles"] == 1], "sent")[:te]
        st0 = np.r_[0, np.where(np.diff(u) != 0)[0] + 1]; en0 = np.r_[st0[1:], te]; ok = en0 - st0 >= 2
        bounds["sent"] = np.c_[st0[ok], en0[ok]]
    real = one_path(P, pos, te, bounds, ans, mom, reps)
    rng = np.random.default_rng(1000 + i); sur = {}
    for s in range(n_sur):
        for k, v in one_path(surrogate(P, rng), pos, te, bounds, ans, mom, reps).items():
            sur.setdefault(k, []).append(v)
    out = {"i": i, "think_tok": te}
    for k, v in real.items():
        out[k] = v
        if k in sur:
            m = float(np.nanmean(sur[k])) if np.isfinite(sur[k]).any() else np.nan
            out[k + "_sur"] = m; out[k + "_dsur"] = v - m if np.isfinite(v) and np.isfinite(m) else np.nan
    # steps in full 4096-d, cosine on task-centred steps (as the recurrence figure), real only
    S = z[f"steps{layer}"].astype(np.float64)[:len(sb)]
    if len(S) >= 20 and "st" in reps:
        S = S - S.mean(0); S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
        for q in (0.05, 0.10):
            for k, v in rqa(1 - S @ S.T, q).items():
                out[f"st4096_rqa{int(q * 100)}_{k}"] = v
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(gdir, f13, out_csv, layer="36", n_sur="2", limit=None, reps=",".join(REPS)):
    layer, n_sur = int(layer), int(n_sur); t0 = time.time(); reps = tuple(reps.split(",")); limit = None if limit in (None, "0") else limit
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    F13 = {r["task_id"]: r for r in csv.DictReader(open(f13, encoding="utf-8"))}
    def mom_of(i):
        r = F13.get(idx[i], {})
        if r.get("found") not in ("1", "1.0"):
            return None
        return int(round(float(r["moment_tok"]) * float(r["think_tok"])))
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")))
    files = sorted(files, key=lambda f: -os.path.getsize(f))[:int(limit)] if limit else sorted(files, key=lambda f: -os.path.getsize(f))
    rows = Parallel(n_jobs=int(os.environ.get("JOBS", "8")))(delayed(task)(f, mom_of(int(os.path.basename(f)[1:4])), layer, n_sur, reps) for f in files)
    rows.sort(key=lambda r: r["i"])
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
    print("%d tasks, %d columns -> %s  %.0fs (slowest task %.0fs)" % (len(rows), len(keys), out_csv, time.time() - t0,
                                                                     max(r["seconds"] for r in rows)))


if __name__ == "__main__":
    main(*sys.argv[1:])
