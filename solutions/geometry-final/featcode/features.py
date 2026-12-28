"""Families A-E of path-geometry features from one g{i}.npz (output of geom_lib.process_task).
Every function returns a flat dict name -> float. `shuffle=True` permutes token order first (control)."""
import json, os
import numpy as np
from scipy.stats import spearmanr

HL = tuple(int(x) for x in os.environ.get("AIMO_LAYERS", "9,18,27,36").split(","))   # other models: last layer only, as 36
T6 = np.load(os.environ.get("AIMO_T6", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20", "types6.npy")))
TOK_JSON = os.environ.get("AIMO_TOK_JSON") or os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-0528-Qwen3-8B/snapshots/6e8885a6ff5c1dc5201574c8fd700323f23c25fa/tokenizer.json")
_v = json.load(open(TOK_JSON, encoding="utf-8"))["model"]["vocab"]
WAIT = {i for s, i in _v.items() if s.strip("Ġ") in ("Wait", "wait", "Hmm", "But", "Alternatively")}


def tok_class(ids):
    """0 digit, 1 word, 2 other, 3 hesitation word (Wait/Hmm/But/Alternatively)."""
    t = np.array([0, 1, 1, 2, 2, 2])[T6[ids]]
    t[np.isin(ids, list(WAIT))] = 3
    return t


# ---------------- A: memory / spread on the token path ----------------
def _slow_ratio(P, w):
    B = len(P) // w
    if B < 2:
        return np.nan
    M = P[:B * w].reshape(B, w, -1).mean(1)
    return w * M.var(0).sum() / P.var(0).sum()


def _msd_ratio(P, w, lag_tok):
    B = len(P) // w
    s = lag_tok // w
    if B < 2 * s + 2 or s < 1:
        return np.nan
    M = P[:B * w].reshape(B, w, -1).mean(1)
    ref = 2 * M.var(0).sum()
    return ((M[s:] - M[:-s]) ** 2).sum(1).mean() / ref


def fam_A(P, rng=None):
    f = {}
    for w in (4, 8, 16, 32, 64, 128, 256, 512):
        f[f"R_w{w}"] = _slow_ratio(P, w)
        # same inside fixed 2048-token windows (less length dependent)
        win = [P[s:s + 2048] for s in range(0, max(len(P) - 2048, 0) + 1, 2048)]
        f[f"Rwin_w{w}"] = np.nanmedian([_slow_ratio(x, w) for x in win]) if w <= 512 else np.nan
    lags = (64, 128, 256, 512, 1024, 2048)
    r = [_msd_ratio(P, 16, l) for l in lags]
    for l, v in zip(lags, r):
        f[f"msd_lag{l}"] = v
    for q in (0.8, 0.9):
        tau = np.nan
        for l, v in zip(lags, r):
            if not np.isnan(v) and v >= q:
                tau = np.log2(l); break
        f[f"mem_q{int(q*100)}"] = tau if not np.isnan(tau) else np.log2(4096)
    # lag-1 / lag-16 token cosine of consecutive displacements
    for s in (1, 16):
        a = P[2 * s:] - P[s:-s]; b = P[s:-s] - P[:-2 * s]
        f[f"stepcos_s{s}"] = float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))
    return f


# ---------------- B: cloud shape in fixed windows ----------------
def fam_B(specs):
    f = {}
    for w, S in specs.items():
        if len(S) == 0:
            for k in ("pr_med", "pr_iqr", "slope_med", "d90_med", "top1_med"):
                f[f"{k}_w{w}"] = np.nan
            continue
        S = np.clip(S, 1e-12, None)
        pr = S.sum(1) ** 2 / (S ** 2).sum(1)
        k = np.arange(2, min(50, S.shape[1]) + 1)
        sl = [np.polyfit(np.log(k), np.log(s[k - 1]), 1)[0] for s in S]
        c = np.cumsum(S, 1) / S.sum(1, keepdims=True)
        d90 = (c < 0.9).sum(1) + 1
        f[f"pr_med_w{w}"] = np.median(pr); f[f"pr_iqr_w{w}"] = np.subtract(*np.percentile(pr, [75, 25]))
        f[f"slope_med_w{w}"] = np.median(sl); f[f"d90_med_w{w}"] = np.median(d90)
        f[f"top1_med_w{w}"] = np.median(S[:, 0] / S.sum(1))
    return f


# ---------------- C: recurrence quantification on step means ----------------
def _lines(Rm, axis_diag):
    """Recurrent points in diagonal (axis_diag=True) or vertical lines of length >= 2; also mean line length."""
    K = Rm.shape[0]
    tot_in, lens = 0, []
    if axis_diag:
        for d in range(2, K):
            v = np.diagonal(Rm, d).astype(np.int8)
            if v.sum() < 2:
                continue
            dv = np.diff(np.r_[0, v, 0]); st = np.where(dv == 1)[0]; en = np.where(dv == -1)[0]
            L = en - st; L = L[L >= 2]; tot_in += 2 * L.sum(); lens += list(L)
    else:
        for j in range(K):
            v = Rm[:, j].astype(np.int8)
            if v.sum() < 2:
                continue
            dv = np.diff(np.r_[0, v, 0]); st = np.where(dv == 1)[0]; en = np.where(dv == -1)[0]
            L = en - st; L = L[L >= 2]; tot_in += L.sum(); lens += list(L)
    return tot_in, (np.mean(lens) if lens else 0.0)


def rqa(S, eps):
    Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
    D = 1 - Sn @ Sn.T
    K = len(S)
    Rm = D <= eps
    for d in (-1, 0, 1):
        idx = np.arange(max(0, -d), min(K, K - d))
        Rm[idx, idx + d] = False
    nrec = Rm.sum()
    if nrec == 0:
        return dict(RR=0.0, DET=0.0, LAM=0.0, TT=0.0, Ldiag=0.0)
    din, ld = _lines(Rm, True)
    vin, tt = _lines(Rm, False)
    return dict(RR=nrec / (K * (K - 3)), DET=din / nrec, LAM=vin / nrec, TT=tt, Ldiag=ld)


def fam_C(S, eps_by_q):
    f = {}
    K = len(S)
    for q, eps in eps_by_q.items():
        if K < 8:
            for k in ("RR", "DET", "LAM", "TT", "Ldiag"):
                f[f"{k}_q{q}"] = np.nan
            f[f"DET_trend_q{q}"] = f[f"LAM_trend_q{q}"] = f[f"winDET_std_q{q}"] = np.nan
            continue
        g = rqa(S, eps)
        for k, v in g.items():
            f[f"{k}_q{q}"] = v
        a, b = rqa(S[: K // 3], eps), rqa(S[-K // 3:], eps)
        f[f"DET_trend_q{q}"] = b["DET"] - a["DET"]; f[f"LAM_trend_q{q}"] = b["LAM"] - a["LAM"]
        win = [rqa(S[s:s + 64], eps)["DET"] for s in range(0, max(K - 64, 0) + 1, 32)]
        f[f"winDET_std_q{q}"] = float(np.std(win)) if len(win) > 1 else 0.0
    return f


# ---------------- D: approach to the answer ----------------
def fam_D(S, a):
    f = {}
    if a is None or len(S) < 8:
        return {k: np.nan for k in ("rho_time", "first_close", "departures", "auc", "q1", "q2", "q3", "min_pos")}
    Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9); an = a / (np.linalg.norm(a) + 1e-9)
    d = 1 - Sn @ an
    K = len(d); tau = np.arange(K) / (K - 1)
    end = np.median(d[-max(3, K // 10):])
    thr = end + 0.5 * (np.median(d) - end)
    close = d <= thr
    f["rho_time"] = spearmanr(tau, d).statistic
    f["first_close"] = tau[np.argmax(close)] if close.any() else 1.0
    f["departures"] = int(np.sum(np.diff(close.astype(int)) == -1)) / np.sqrt(K)
    rng = (d.max() - d.min()) + 1e-9
    f["auc"] = float(np.mean((d - d.min()) / rng))
    for j, (lo, hi) in enumerate(((0, .25), (.25, .5), (.5, .75)), 1):
        m = (tau >= lo) & (tau < hi)
        f[f"q{j}"] = float(np.mean(d[m]) - end) if m.any() else np.nan
    f["min_pos"] = float(tau[np.argmin(d[: int(0.9 * K)])]) if K > 10 else np.nan
    return f


# ---------------- E: layer path ----------------
BANDS = {"early": slice(0, 12), "mid": slice(12, 24), "late": slice(24, 36)}


def fam_E(z, gen, cls, dev_q95=None):
    f = {}
    for name, key in (("relA", "lay_rel_a"), ("relM", "lay_rel_m"), ("wrA", "lay_wr_a"), ("wrM", "lay_wr_m"),
                      ("cc", "lay_cc"), ("dev", "lay_dev"), ("cmd", "lay_cmd"), ("llm", "lay_ll_margin"), ("llt", "lay_ll_top1")):
        if key not in z:  # z is a dict
            continue
        X = z[key][gen].astype(np.float32)
        if X.shape[1] == 37:
            X = X[:, 1:]
        for cname, cm in (("all", np.ones(len(cls), bool)), ("digit", cls == 0), ("word", cls == 1), ("hes", cls == 3)):
            if cm.sum() < 5:
                for b in BANDS:
                    f[f"E_{name}_{b}_{cname}"] = np.nan
                continue
            mu = X[cm].mean(0)
            for b, sl in BANDS.items():
                f[f"E_{name}_{b}_{cname}"] = float(np.nanmean(mu[sl]))
    st = z["straight"][gen].astype(np.float32)
    for cname, cm in (("all", np.ones(len(cls), bool)), ("digit", cls == 0), ("word", cls == 1)):
        if cm.sum() < 5:
            f[f"E_straight_q50_{cname}"] = f[f"E_straight_iqr_{cname}"] = np.nan; continue
        q = np.percentile(st[cm], [25, 50, 75])
        f[f"E_straight_q50_{cname}"] = q[1]; f[f"E_straight_iqr_{cname}"] = q[2] - q[0]
    if dev_q95 is not None:
        D = z["lay_dev"][gen].astype(np.float32)[:, 1:]
        out = (D > dev_q95[None, :])
        for b, sl in BANDS.items():
            f[f"E_outside_{b}"] = float(out[:, sl].mean())
            f[f"E_outside_{b}_digit"] = float(out[cls == 0][:, sl].mean()) if (cls == 0).sum() >= 5 else np.nan
    if "lay_ll_top1" in z:
        T1 = z["lay_ll_top1"][gen].astype(bool)           # [n, 36] final top-1 is argmax among top-20 at layer l
        stay = np.flip(np.cumprod(np.flip(T1, 1), 1), 1).astype(bool)  # from l to the end it stays argmax
        dec = np.where(stay.any(1), stay.argmax(1), 36).astype(np.float32)
        for cname, cm in (("all", np.ones(len(cls), bool)), ("digit", cls == 0), ("word", cls == 1), ("hes", cls == 3)):
            if cm.sum() < 5:
                f[f"E_declayer_mean_{cname}"] = f[f"E_declayer_late_{cname}"] = np.nan; continue
            f[f"E_declayer_mean_{cname}"] = float(dec[cm].mean())
            f[f"E_declayer_late_{cname}"] = float((dec[cm] >= 30).mean())
    return f


def step_means_proj(P, keep, sb):
    kid = np.cumsum(keep) - 1
    out = []
    for a, b in sb:
        ka, kb = kid[a] + (0 if keep[a] else 1), kid[b - 1] + 1
        if kb - ka >= 1:
            out.append(P[ka:kb].mean(0))
    return np.array(out) if out else np.zeros((0, P.shape[1]), np.float32)


def task_features(path, eps_by_layer=None, dev_q95=None, shuffle=False, seed=0):
    """eps_by_layer[(l, 'full'|'p')] = {q: eps}. Real run gives A,B,C,D (full-dim steps), Cp,Dp (projected steps), E.
    shuffle=True gives A, Cp, Dp on token-order-shuffled data (same definitions as the real Cp/Dp)."""
    z = dict(np.load(path, allow_pickle=False))
    roles = z["roles"]; ids = z["ids"]; gen = np.where(roles == 1)[0]
    cls = tok_class(ids[gen])
    feats = {"loglen": float(np.log(len(gen))), "logprompt": float(np.log(max((roles == 0).sum(), 1)))}
    rng = np.random.default_rng(seed)
    eb = eps_by_layer or {}
    for l in HL:
        keep = z[f"keep{l}"]
        P = z[f"proj{l}"].astype(np.float32)[keep]
        if shuffle:
            P = P[rng.permutation(len(P))]
        for k, v in fam_A(P).items():
            feats[f"A{l}_{k}"] = v
        sb = z["step_bounds"]
        # projected-space steps: same keep mask and step bounds; after shuffling the bounds cut random tokens
        Sp = step_means_proj(P, keep, sb)   # shuffled: same step sizes, random tokens
        ap = P[-64:].mean(0)
        for k, v in fam_C(Sp, eb.get((l, "p"), {0.1: 0.3})).items():
            feats[f"Cp{l}_{k}"] = v
        for k, v in fam_D(Sp[:-1] if len(Sp) > 8 else Sp, ap).items():
            feats[f"Dp{l}_{k}"] = v
        if shuffle:
            continue
        specs = {w: z[f"spec{l}_w{w}"] for w in (256, 512, 1024)}
        for k, v in fam_B(specs).items():
            feats[f"B{l}_{k}"] = v
        S = z[f"steps{l}"].astype(np.float32)
        for k, v in fam_C(S, eb.get((l, "full"), {0.1: 0.3})).items():
            feats[f"C{l}_{k}"] = v
        a = None
        for key in (f"ans{l}_boxed", f"ans{l}_after_think", f"ans{l}_last64"):
            if key in z:
                a = z[key].astype(np.float32); break
        for k, v in fam_D(S[:-1] if len(S) > 8 else S, a).items():
            feats[f"D{l}_{k}"] = v
    if not shuffle and "lay_rel_a" in z:          # per-layer arrays exist only for DeepSeek
        feats.update(fam_E(z, gen, cls, dev_q95))
    return feats


def step_dist_quantiles(path, qs=(0.05, 0.1, 0.2)):
    """Per-task quantiles of off-diagonal cosine distances between step means (full and projected), per layer."""
    z = dict(np.load(path, allow_pickle=False))
    out = {}
    for l in HL:
        keep = z[f"keep{l}"]
        P = z[f"proj{l}"].astype(np.float32)[keep]
        for tag, S in (("full", z[f"steps{l}"].astype(np.float32)), ("p", step_means_proj(P, keep, z["step_bounds"]))):
            if len(S) < 8:
                continue
            Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
            D = 1 - Sn @ Sn.T
            iu = np.triu_indices(len(S), 2)
            out[(l, tag)] = np.quantile(D[iu], qs)
    return out
