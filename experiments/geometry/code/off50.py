"""Exp 50: the STANDARD feature-search cycle on the organizers' labels (train-main-v2, 4 small networks), honestly nested.
Scope (user, 02.11): only a fixed number of generated tokens the server can reach.
  config A: K = qwen 12288, skywork 12288, olmo 8192, deepseek 8192;  config B: as A, deepseek 12288.
Pool: exp 46 prefix tables at those K (server-reproducible columns: regex EXCL of off49 and exclude46_<net>_k<K>.json removed; columns
  shared by the four networks). Pool (a) (full trace) dropped; the other p47_* columns are not in the pool.
Tracks: A "without tm": the cycle on the prefix features only.  B "with tm": the teammate's score (-p47_tm_k512, normal score within
  the network) is an input of EVERY candidate (the screen scores tm + feature; sums, pairs, additions and LR always contain tm).
Rows: 43 decisive (12 nonrobust) = is_robust False/True; grey variants (49 rows) observed only (pooled model). Group = problem.
Feature of a row = normal score of the column's raw value among ALL tasks of the row's network (label-free, nan -> 0), pooled over nets.
Cycle (function cycle), on the training rows of the outer fold:
  inner CV = repeated problem-grouped stratified 4-fold; signed fold AUC (sign from the fold's train part; AUC = pairs inside networks
  pooled); stable: signed fold AUC > .5 in >= 70% of the splits and mean >= .57; ranked by the mean signed AUC.
  Candidates: S1,S2,S3,S5,S8 z-sums strongest first; P best pair of the top 15; G greedy from P (top 40, gain >= .005, <= 8 terms);
  L3,L5,L8 LR (C .3, balanced) on the top m; D20, D50 LR (C .05) on the top 20 / 50 of the screen; DL2 / DL1 LR (L2 C .005 / L1 C .15)
  on the whole pool; X cross-network transfer (LR C .1 on the top-50 features with the same sign side in the other networks, fitted on the
  OTHER networks' rows, applied to this network); each LR as a model and as one derived feature (unit, z-scored inside the network) in
  sums (D20+S2, X+S2, X+D20; track B: tm+D*, tm+X, tm+X+D*). Track B: the LR inputs include tm.
  Choice: highest inner CV mean AUC; within .005 the fewer terms (D20 20, D50 50, DL* 1000, X 50, tm 1). Signs/weights refitted on all
  training rows of the outer fold.
Modes: "pooled" = one model over the networks; "net" = a model per network fitted on that network's own rows (10-15 rows, 2-4 nonrobust),
  the transfer unit is fitted on the other networks' rows without the inner-test problems.
Outer = leave one problem out: the whole cycle is rerun on the other problems; the held-out row gets the percentile of its task among the
  network's tasks under the fitted model. Null: labels permuted within network, the whole nested pipeline (both modes) rerun.
usage: off50.py main [n_perm=30] [n_jobs=11] [nrep=3] [nrep_net=2] [only=A:A,A:B] [n_perm_b=20]   (-> 50-official-cycle/off50.json, off50.log)"""
import os, sys, re, json, pickle, time, itertools, warnings, csv
from collections import Counter
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import off49 as O
S = O.S
NETS = O.NETS
EXP = os.path.join(ROOT, "experiments", "geometry", "50-official-cycle")
CFG = {"A": {"qwen": 12288, "skywork": 12288, "olmo": 8192, "deepseek": 8192},
       "B": {"qwen": 12288, "skywork": 12288, "olmo": 8192, "deepseek": 12288}}
SEED = 50
UNIT_TERMS = {"D20": 20, "D50": 50, "DL2": 1000, "DL1": 1000, "X": 50}


# ---------------- features ----------------
def prefix_pool(cfg):
    out = {}
    for n in NETS:
        K = cfg[n]; raw, _ = S.load(n, K)
        ex = set(json.load(open(os.path.join(S.EXP, "exclude46_%s_k%d.json" % (n, K)))))
        out[n] = {c: v for c, v in raw.items() if not O.EXCL.search(c) and c not in ex}
    return out


def build_aug(cfg):
    names, Zp = O.shared_matrix(prefix_pool(cfg)); pert = {n: O.read_pert(n) for n in NETS}
    Z = {n: np.hstack([Zp[n], S.nscore(-pert[n]["p47_tm_k512"])[:, None]]) for n in NETS}      # last column = tm (higher = nonrobust)
    return names, Z


# ---------------- AUC helpers ----------------
def wpairs(score, y, net):
    a = b = 0.0
    for g in range(4):
        k = net == g; s = score[k]; yy = y[k]; p = s[yy == 1]; q = s[yy == 0]
        if len(p) and len(q):
            a += (p[:, None] > q[None]).sum() + 0.5 * (p[:, None] == q[None]).sum(); b += len(p) * len(q)
    return a, b


def wauc(score, y, net):
    a, b = wpairs(score, y, net)
    return a / b if b else np.nan


def col_auc(X, y, net):
    """within-network-pair AUC of every column of X"""
    U = 0.0; N = 0.0
    for g in range(4):
        k = net == g; yy = y[k]; n1 = int((yy == 1).sum()); n0 = int((yy == 0).sum())
        if n1 and n0:
            R = rankdata(X[k], axis=0); U = U + (R[yy == 1].sum(0) - n1 * (n1 + 1) / 2); N += n1 * n0
    return U / N if N else np.full(X.shape[1], np.nan)


def make_splits(prob, y, rng, nrep, nfold=4):
    P = np.unique(prob); out = []
    nn = {p: int((y[prob == p] == 1).sum()) for p in P}
    for _ in range(nrep):
        order = list(rng.permutation(P)); order.sort(key=lambda p: -nn[p]); fold = {}
        for j, p in enumerate(order):
            r = j % (2 * nfold); fold[p] = r if r < nfold else 2 * nfold - 1 - r
        f = np.array([fold[p] for p in prob])
        for k in range(nfold):
            te = np.flatnonzero(f == k); tr = np.flatnonzero(f != k)
            if len(te) and (y[te] == 1).any() and (y[te] == 0).any():
                out.append((tr, te))
    return out


# ---------------- the cycle ----------------
def lr_fit(X, y, C=0.3, pen="l2"):
    if len(np.unique(y)) < 2: return np.zeros(X.shape[1])
    if pen == "l1":
        m = LogisticRegression(C=C, penalty="l1", solver="liblinear", class_weight="balanced", max_iter=200).fit(X, y)
    else:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=200).fit(X, y)
    return m.coef_[0]


def zper(v, nA):
    out = np.zeros(len(v))
    for g in range(4):
        k = nA == g
        if k.sum() > 1:
            sd = v[k].std()
            if sd > 1e-12: out[k] = (v[k] - v[k].mean()) / sd
    return out


def xfer_scores(Xs, ys, ns, A, nA):
    """transfer: for every target network of A an LR on the top-50 features (same sign side in every source network) fitted on the
    source rows of the OTHER networks"""
    out = np.zeros(len(A))
    for g in sorted(set(nA)):
        src = ns != g; M = []
        for h in sorted(set(ns[src])):
            k = src & (ns == h)
            if (ys[k] == 1).any() and (ys[k] == 0).any(): M.append(col_auc(Xs[k], ys[k], np.zeros(k.sum(), int)))
        if not M: continue
        M = np.vstack(M); ok = (M > 0.5).all(0) | (M < 0.5).all(0); sc = np.abs(M.mean(0) - 0.5) * ok
        top = np.argsort(-sc)[:50]; top = top[sc[top] > 0]
        if len(top) == 0 or len(np.unique(ys[src])) < 2: continue
        w = lr_fit(Xs[src][:, top], ys[src], 0.1); k = nA == g; out[k] = A[k][:, top] @ w
    return zper(out, nA)


def derived(Xo, yo, Xsrc, ysrc, nsrc, A, nA, order, F, tmc, track):
    inc = [tmc] if track == "B" else []; u = {}
    for m, key in ((20, "D20"), (50, "D50")):
        cols = list(order[:m]) + inc; u[key] = zper(A[:, cols] @ lr_fit(Xo[:, cols], yo, 0.05), nA)
    cols = list(range(F)) + inc
    u["DL2"] = zper(A[:, cols] @ lr_fit(Xo[:, cols], yo, 0.005), nA)
    u["DL1"] = zper(A[:, cols] @ lr_fit(Xo[:, cols], yo, 0.15, "l1"), nA)
    u["X"] = xfer_scores(Xsrc[:, :F], ysrc, nsrc, A[:, :F], nA)
    return u


def pair_aucs(Xf, base, y, net):
    return col_auc(base[:, None] + Xf, y, net), col_auc(base[:, None] - Xf, y, net)


def cycle(X, y, net, prob, rng, nrep, track, F, extra=None):
    """X: (rows, F+1) training rows, last column = tm. extra = (Xe, ye, ne, pe): other networks' rows for the transfer unit (mode net).
    The FORM of the model is chosen by an honest inner CV (in every inner split the columns are picked on the split's train part only);
    the COLUMNS of the chosen form come from the stability screen on all training rows (test-fold AUCs of the splits)."""
    spl = make_splits(prob, y, rng, nrep); tmc = F; t = X[:, tmc]; B = track == "B"
    base = t if B else np.zeros(len(t)); Xf = X[:, :F]
    sg = np.zeros((len(spl), F)); sa = np.zeros((len(spl), F)); otr = []
    for i, (tr, te) in enumerate(spl):
        ap, an = pair_aucs(Xf[tr], base[tr], y[tr], net[tr]); s = np.where(ap >= an, 1.0, -1.0); sg[i] = s
        dev = np.nan_to_num(np.maximum(ap, an), nan=0.5); otr.append(np.argsort(-dev, kind="stable")[:60])
        bp, bn = pair_aucs(Xf[te], base[te], y[te], net[te]); sa[i] = np.where(s > 0, bp, bn)
    sa = np.nan_to_num(sa, nan=0.5); mean = sa.mean(0); frac = (sa > 0.5).mean(0)
    order = np.argsort(-mean); stable = np.array([c for c in order[:400] if frac[c] >= 0.7 and mean[c] >= 0.57], int)
    nst = int(((frac >= 0.7) & (mean >= 0.57)).sum()); ns_ = len(stable)
    info = dict(n_splits=len(spl), n_stable=nst, order=[int(c) for c in order[:50]])
    U = []
    for i, (tr, te) in enumerate(spl):
        if extra is None: Xsrc, ysrc, nsrc = X[tr], y[tr], net[tr]
        else:
            Xe, ye, ne, pe = extra; kk = ~np.isin(pe, np.unique(prob[te])); Xsrc, ysrc, nsrc = Xe[kk], ye[kk], ne[kk]
        U.append(derived(X[tr], y[tr], Xsrc, ysrc, nsrc, X, net, otr[i][:50], F, tmc, track))

    def sc_cols(i, rows, cols, units):
        s = np.zeros(len(rows))
        if B: s = s + t[rows]
        if len(cols): s = s + Xf[rows][:, cols] @ sg[i, cols]
        for u in units: s = s + U[i][u][rows]
        return s

    def pick_P(i, tr):
        top = otr[i][:15]; best = None
        for a_, b_ in itertools.combinations(top, 2):
            v = wauc(sc_cols(i, tr, [a_, b_], []), y[tr], net[tr])
            if best is None or v > best[0]: best = (v, [a_, b_])
        return best

    def pick_G(i, tr):
        v0, cols = pick_P(i, tr); cols = list(cols); cur = v0
        while len(cols) < 8:
            g_ = None
            for c in otr[i][:40]:
                if c in cols: continue
                v = wauc(sc_cols(i, tr, cols + [int(c)], []), y[tr], net[tr])
                if g_ is None or v > g_[0]: g_ = (v, int(c))
            if g_ is None or g_[0] < cur + 0.005: break
            cols.append(g_[1]); cur = g_[0]
        return cols

    def cv(kind, m=None, units=()):
        v = []; sizes = []
        for i, (tr, te) in enumerate(spl):
            if kind == "S": s = sc_cols(i, te, list(otr[i][:m]), units)
            elif kind == "P": s = sc_cols(i, te, pick_P(i, tr)[1], units)
            elif kind == "G": cols = pick_G(i, tr); sizes.append(len(cols)); s = sc_cols(i, te, cols, units)
            elif kind == "L":
                cc = list(otr[i][:m]) + ([tmc] if B else []); s = X[te][:, cc] @ lr_fit(X[tr][:, cc], y[tr], 0.3)
            a = wauc(s, y[te], net[te])
            if a == a: v.append(a)
        return (float(np.mean(v)) if v else 0.5), (int(round(np.mean(sizes))) if sizes else None)

    cands = []     # (cv, nterms, name, kind, m, units, lr, gsize)
    tmt = 1 if B else 0
    def add(name, kind, m, units=(), nterm=None):
        v, gs = cv(kind, m, units); cands.append((v, (nterm if nterm is not None else (m or 0)) + sum(UNIT_TERMS[u] for u in units) + tmt, name, kind, m, list(units), kind == "L", gs))
    if B: add("T0", "S", 0)
    for m in (1, 2, 3, 5, 8):
        if ns_ >= m: add("S%d" % m, "S", m)
    if ns_ >= 2:
        add("P", "P", 2, nterm=2); add("G", "G", None, nterm=4)
    for m in (3, 5, 8):
        if ns_ >= m: add("L%d" % m, "L", m)
    for u in ("D20", "D50", "DL2", "DL1", "X"): add(("tm+" if B else "") + u, "S", 0, [u])
    if B:
        for u in ("D20", "DL2"): add("tm+X+" + u, "S", 0, ["X", u])
    else: add("X+D20", "S", 0, ["X", "D20"])
    if ns_ >= 2:
        for u in ("D20", "X"): add(u + "+S2", "S", 2, [u])
    cv_best = max(c[0] for c in cands); ok = [c for c in cands if c[0] >= cv_best - 0.005]; ch = min(ok, key=lambda c: (c[1], -c[0]))
    _, _, name, kind, m, units, lr, gs = ch
    # columns of the chosen form from all training rows
    allr = np.arange(len(y)); signs_all = None
    if kind == "S": cols = [int(c) for c in stable[:m]] if m else []
    elif kind == "L": cols = [int(c) for c in stable[:m]]
    else:
        ap, an = pair_aucs(Xf, base, y, net); sgn = np.where(ap >= an, 1.0, -1.0)
        def ins(cs): return wauc((base + Xf[:, cs] @ sgn[cs]), y, net)
        top = list(stable[:15]); best = max(itertools.combinations(top, 2), key=lambda p: ins(list(p))); cols = [int(c) for c in best]
        if kind == "G":
            while len(cols) < (gs or 2):
                cand = [int(c) for c in stable[:40] if int(c) not in cols]
                if not cand: break
                cols.append(max(cand, key=lambda c: ins(cols + [c])))
    return dict(kind=name, cols=cols, units=units, lr=lr, cv=float(ch[0]), nterms=ch[1], cand_cv={c[2]: round(c[0], 3) for c in cands}, **info)


def apply_model(mod, X, y, net, A, nA, F, track, extra=None):
    tmc = F; B = track == "B"; cols = mod["cols"]; units = mod["units"]
    if mod["lr"]:
        cc = cols + ([tmc] if B else []); return A[:, cc] @ lr_fit(X[:, cc], y, 0.3)
    s = np.zeros(len(A))
    if B: s = s + A[:, tmc]
    if cols:
        base = X[:, tmc] if B else np.zeros(len(X)); ap, an = pair_aucs(X[:, :F][:, cols], base, y, net)
        s = s + A[:, cols] @ np.where(ap >= an, 1.0, -1.0)
    if units:
        Xsrc, ysrc, nsrc = (X, y, net) if extra is None else (extra[0], extra[1], extra[2])
        u = derived(X, y, Xsrc, ysrc, nsrc, A, nA, np.array(mod["order"]), F, tmc, track)
        for k in units: s = s + u[k]
    return s


def outer(Zfull, XR, y, R, seed, nrep, track, F, mode):
    oof = np.full(len(y), np.nan); models = []; use = y >= 0
    for g in range(R.n_prob):
        te = R.prob == g
        if not (te & use).any(): continue
        tr = use & ~te; rng = np.random.default_rng(seed * 1000 + g)
        if mode == "pooled":
            mod = cycle(XR[tr], y[tr], R.net[tr], R.prob[tr], rng, nrep, track, F); models.append((g, -1, mod))
            nets = sorted(set(R.net[te & use]))
            A = np.vstack([Zfull[NETS[n]] for n in nets]); nA = np.concatenate([[n] * len(Zfull[NETS[n]]) for n in nets])
            sc = apply_model(mod, XR[tr], y[tr], R.net[tr], A, nA, F, track)
            for n in nets:
                p = O.pr(sc[nA == n]); k = np.flatnonzero(te & (R.net == n)); oof[k] = p[R.i[k]]
        else:
            for n in sorted(set(R.net[te & use])):
                trn = tr & (R.net == n); oth = tr & (R.net != n)
                ex = (XR[oth], y[oth], R.net[oth], R.prob[oth])
                mod = cycle(XR[trn], y[trn], R.net[trn], R.prob[trn], rng, nrep, track, F, extra=ex); models.append((g, n, mod))
                A = Zfull[NETS[n]]; nA = np.full(len(A), n)
                sc = apply_model(mod, XR[trn], y[trn], R.net[trn], A, nA, F, track, extra=(XR[oth], y[oth], R.net[oth]))
                p = O.pr(sc); k = np.flatnonzero(te & (R.net == n)); oof[k] = p[R.i[k]]
    return oof, models


def stats(oof, y, R):
    e = O.evaluate(oof, y, R.net); return [e["pooled_auc"]] + [e["per_net"][n] for n in NETS], e


def perm_job(b, Zfull, XR, y, R, nrep, nrep_net, track, F):
    yp = O.permute_within(y, R.net, np.random.default_rng(SEED * 7919 + b))
    o1, _ = outer(Zfull, XR, yp, R, SEED + 100 + b, nrep, track, F, "pooled")
    o2, _ = outer(Zfull, XR, yp, R, SEED + 100 + b, nrep_net, track, F, "net")
    return stats(o1, yp, R)[0] + stats(o2, yp, R)[0]


def run_config(tag, cfg, track, n_perm, n_jobs, nrep, nrep_net, pt, rows, R, Y, t0):
    from joblib import Parallel, delayed
    names, Zfull = build_aug(cfg); F = len(names); label = "%s/%s" % (tag, track)
    XR = np.stack([Zfull[NETS[g]][i] for g, i in zip(R.net, R.i)]); y = Y["strict43"]; res = {}
    pt("[%s] features %d (+tm)" % (label, F))
    for mode, nr in (("pooled", nrep), ("net", nrep_net)):
        oof, models = outer(Zfull, XR, y, R, SEED, nr, track, F, mode)
        st, ev = stats(oof, y, R); r = dict(eval=ev, stats=st, oof=oof.tolist())
        kinds = Counter(); ch = Counter()
        for g, n, mod in models:
            kinds[mod["kind"]] += 1
            for c in mod["cols"]: ch[names[c]] += 1
            for u in mod["units"]: ch["<unit %s>" % u] += 1
        r["kinds"] = dict(kinds); r["chosen_columns"] = ch.most_common(15); r["mean_inner_cv"] = float(np.mean([m["cv"] for _, _, m in models]))
        if mode == "pooled":
            for cn in ("grey_N49", "grey_R49"):
                o2, _ = outer(Zfull, XR, Y[cn], R, SEED, nr, track, F, mode); r[cn] = O.evaluate(o2, Y[cn], R.net)
        res[mode] = r
        pt("[%s] OUTER %s: pooled AUC %.3f per net %s | acc half %.2f %s | inner CV mean %.3f | kinds %s (%.0fs)" % (
            label, mode, ev["pooled_auc"], {k: round(v, 2) for k, v in ev["per_net"].items()}, ev["acc_half"],
            {k: round(v, 2) for k, v in ev["acc_half_net"].items()}, r["mean_inner_cv"], dict(kinds), time.time() - t0))
        pt("      most chosen:", r["chosen_columns"][:8])
        if mode == "pooled":
            pt("      grey_N49 %.3f, grey_R49 %.3f" % (r["grey_N49"]["pooled_auc"], r["grey_R49"]["pooled_auc"]))
    m = y >= 0; fin = {}
    mod = cycle(XR[m], y[m], R.net[m], R.prob[m], np.random.default_rng(SEED), nrep, track, F)
    fin["pooled"] = dict(kind=mod["kind"], cv=mod["cv"], columns=[names[c] for c in mod["cols"]], units=mod["units"], lr=mod["lr"], cand_cv=mod["cand_cv"])
    for n in range(4):
        trn = m & (R.net == n); oth = m & (R.net != n)
        mod = cycle(XR[trn], y[trn], R.net[trn], R.prob[trn], np.random.default_rng(SEED), nrep_net, track, F,
                    extra=(XR[oth], y[oth], R.net[oth], R.prob[oth]))
        fin[NETS[n]] = dict(kind=mod["kind"], cv=mod["cv"], columns=[names[c] for c in mod["cols"]], units=mod["units"], lr=mod["lr"])
    res["final_refit"] = fin
    for k, v in fin.items():
        pt("[%s] final refit %-8s %s inner CV %.3f columns %s units %s lr %s" % (label, k, v["kind"], v["cv"], v["columns"], v["units"], v["lr"]))
    if n_perm:
        t1 = time.time()
        V = np.array(Parallel(n_jobs=n_jobs)(delayed(perm_job)(b, Zfull, XR, y, R, nrep, nrep_net, track, F) for b in range(n_perm)))
        obs = res["pooled"]["stats"] + res["net"]["stats"]
        lab = ["pooled-model pooled"] + ["pooled-model " + n for n in NETS] + ["net-models pooled"] + ["net-model " + n for n in NETS]
        res["null"] = {lab[j]: dict(obs=float(obs[j]), mean=float(np.nanmean(V[:, j])), sd=float(np.nanstd(V[:, j])),
                                    p95=float(np.nanpercentile(V[:, j], 95)), p=float((np.sum(V[:, j] >= obs[j]) + 1) / (len(V) + 1)))
                       for j in range(len(lab))}
        for k, v in res["null"].items():
            pt("[%s] NULL %-24s obs %.3f | null %.3f +- %.3f (95%% %.3f) p = %.3f" % (label, k, v["obs"], v["mean"], v["sd"], v["p95"], v["p"]))
        res["null_n_perm"] = n_perm
        pt("[%s] null: %d permutations of the whole nested pipeline (%.0fs)" % (label, n_perm, time.time() - t1))
    return res


def fixed_scores(R, cfg):
    """fixed comparators: exp 46 prefix model at the config's K (p_in_sample), tm512, tm2048, z-means"""
    pert = {n: O.read_pert(n) for n in NETS}; sc = {}
    p46 = {}
    for n in NETS:
        rec = pickle.load(open(os.path.join(O.FM, "prefix", "final_%s_k%d.pkl" % (n, cfg[n])), "rb"))["record"]
        m = dict(zip(rec["p_in_sample_task_ids"], rec["p_in_sample"])); p46[n] = np.array([m.get(t, np.nan) for t in O.IDS[n]])
    base = {"e46": p46, "tm512": {n: -pert[n]["p47_tm_k512"] for n in NETS}, "tm2048": {n: -pert[n]["p47_tm_k2048"] for n in NETS}}
    z = {k: {n: O.nz(v[n]) for n in NETS} for k, v in base.items()}
    for k in base: sc[k] = R.values({n: O.pr(base[k][n]) for n in NETS})
    for t in ("tm512", "tm2048"):
        zz = {n: np.nanmean(np.vstack([z["e46"][n], z[t][n]]), 0) for n in NETS}
        sc["e46+" + t] = R.values({n: O.pr(zz[n]) for n in NETS})
    return {k: np.where(np.isfinite(v), v, 0.5) for k, v in sc.items()}


def main(n_perm=30, n_jobs=11, nrep=3, nrep_net=2, only=None, n_perm_b=None):
    n_perm = int(n_perm); n_jobs = int(n_jobs); nrep = int(nrep); nrep_net = int(nrep_net); t0 = time.time()
    os.makedirs(EXP, exist_ok=True)
    log = open(os.path.join(EXP, "off50.log"), "a", encoding="utf-8")
    def pt(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    rows = O.official_rows(); R = O.Rows(rows); Y = O.codings(rows); y = Y["strict43"]
    pt("rows %d, strict %d (N %d), problems %d; n_perm %d nrep %d/%d" % (len(rows), (y >= 0).sum(), (y == 1).sum(), R.n_prob, n_perm, nrep, nrep_net))
    jf = os.path.join(EXP, "off50.json"); out = json.load(open(jf)) if os.path.exists(jf) else {}
    jobs = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")] if only is None else [tuple(j.split(":")) for j in only.split(",")]
    for tag, track in jobs:
        npm = n_perm if (tag == "A" or n_perm_b is None) else int(n_perm_b)
        out["%s_%s" % (tag, track)] = run_config(tag, CFG[tag], track, npm, n_jobs, nrep, nrep_net, pt, rows, R, Y, t0)
        json.dump(out, open(jf, "w"), indent=1, default=float)
    rng = np.random.default_rng(SEED)
    for tag in ("A", "B"):
        fx = fixed_scores(R, CFG[tag])
        names = list(fx); X = np.column_stack([fx[k] for k in names])
        for tr_ in ("A", "B"):
            key = "%s_%s" % (tag, tr_)
            if key in out:
                for md in ("pooled", "net"):
                    o_ = np.array(out[key][md]["oof"], float); X = np.column_stack([np.where(np.isfinite(o_), o_, 0.5), X]); names = ["cyc%s_%s" % (tr_, md)] + names
        fev = {k: O.evaluate(X[:, j], y, R.net) for j, k in enumerate(names)}
        bt = O.boot(X, y, R, names, 2000, rng, "tm512")
        out["fixed_" + tag] = dict(eval=fev, boot=bt)
        for k in names:
            e = fev[k]; b = bt.get(k)
            pt("[config %s] %-14s AUC %.3f per net %s acc %.2f | CI %.2f-%.2f vs tm512 %+.3f [%+.2f, %+.2f]" % (
                tag, k, e["pooled_auc"], {a: round(c, 2) for a, c in e["per_net"].items()}, e["acc_half"], b["ci"][0], b["ci"][1],
                b["diff_ref_mean"], b["diff_ref_ci"][0], b["diff_ref_ci"][1]))
    json.dump(out, open(jf, "w"), indent=1, default=float)
    pt("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    kw = dict(s.split("=", 1) for s in sys.argv[2:])
    main(**kw)
