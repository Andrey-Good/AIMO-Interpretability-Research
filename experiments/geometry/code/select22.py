"""Exp 22 (Andrey 28.10, night): on Qwen, which of the best single additions to [source, length] (beyond20: AUC nonrobust +
band >= 7 p.p. above it, or LL >= 5% better) copy each other, what L1 sets to zero, and which combination of them is best.
1. Copies: Spearman between the pool, the wave-2 start (MSD lag 128, moment), source and length; exact copies (|rho| > 0.999,
   e.g. the same length counted in steps and in tokens) are merged, near copies (|rho| >= 0.9) listed.
2. L1 logistic regression on all of them (harness12._prep inputs, soft target as two weighted copies, liblinear as lr1): the C
   at which each input leaves zero, CV log-loss over C (5-fold x 10), the inputs left at the best C, how often each one
   survives over 200 bootstrap fits at that C.
3. Andrey's search: start = the wave-2 base [MSD lag 128, moment]; each candidate (pool + source + length) added alone; those
   that lower the CV log-loss (near copies with |rho| >= 0.95 dropped, at most 8) are combined: every subset of 1..4 of them on
   top of the start. lr2, 5-fold x 10, the same folds for every set.
4. Confirmation (models19.oof, 5-fold x 20): the 3 best subsets (the best with every model type), the start, the best wave-2
   sets, all inputs with lr1 (C inside each fold) and lr2, the L1 survivors.
5. Honest checks:
   a) nested CV: the search of step 3 inside each outer training fold (outer 5-fold x 4), the chosen set predicts the outer fold;
   b) the whole road on labels permuted inside each source (part 'null'): backbone = the R / path-memory feature with the
      largest |source-controlled AUC - 0.5| (the wave-2 rule without its family gate, so a bit greedier; on the real labels it
      gives MSD lag 128), pool = top 12 by AUC gain over [source, length] + top 11 by LL gain (beyond20 on the permuted labels),
      then the search of step 3 and lr1 on the pool. Copy 0 = the real labels through the same code. p = share of permuted
      copies whose best CV log-loss is at least as good as copy 0 (part 'merge', which also gives the AUC and false alarms of
      every copy's best set on its own labels).
lr2 here is a batched Newton solver for the objective of harness12 'lr' (C = 1, intercept free) on harness12._prep inputs;
checked against models19.oof in part 'real'.
usage: select22.py <tab_dir> <labels.csv> <wave1_dir> <beyond20.json> <out_dir> real
       select22.py <tab_dir> <labels.csv> <wave1_dir> <beyond20.json> <out_dir> null <k0> <k1> [n_perm=100]
       select22.py <tab_dir> <labels.csv> <wave1_dir> <beyond20.json> <out_dir> merge [n_perm=100]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, itertools, json, sys, time, warnings
import numpy as np
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import screen19 as S19
from wave2_20 import R_FAMILIES
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
START = ["A36_msd_lag128", "af_final_first_rel"]
BASE = ["src", "loglen"]
K_AUC, K_LL = 12, 11           # the real pool: AUC nonrobust + band >= 7 p.p. above [source, length] (12), LL >= 5% better (11)
MAX_IMP, MAX_ADD, REPS = 8, 4, 10
NR_ONLY = os.environ.get("AIMO_POS") == "nr"   # organizer-style labels (exp 23): 'band' = excluded (weight 0), positives = nonrobust only
CGRID = np.logspace(-2.5, 1, 36)
WAVE2 = {"wave 2: [MSD128, transit length]": ["A36_msd_lag128", "p8_sp_tr_len"],
         "wave 2: [MSD128, moment, transit length - surrogate]": ["A36_msd_lag128", "af_final_first_rel", "p8_sp_tr_len_dsur"],
         "wave 2: [MSD128, moment, old-cluster transits]": ["A36_msd_lag128", "af_final_first_rel", "p8_sp1_tr_old_dsur"]}


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def lr2(A, s, w, B, iters=60):
    """batched harness12 'lr' (C = 1): minimise sum w * soft log-loss + |beta|^2 / 2, intercept free, by Newton steps.
    A: (D, n, p), B: (D, m, p) prepared inputs; s, w: (n,) -> (D, m) probabilities"""
    D, n, p = A.shape
    X = np.concatenate([np.ones((D, n, 1)), A], 2); b = np.zeros((D, p + 1)); R = np.eye(p + 1); R[0, 0] = 0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-np.clip(np.einsum("dnp,dp->dn", X, b), -30, 30)))
        g = np.einsum("dnp,dn->dp", X, w * (q - s)) + b @ R
        Hs = np.matmul(X.transpose(0, 2, 1) * (w * q * (1 - q))[:, None, :], X) + R
        st = np.linalg.solve(Hs, g[..., None])[..., 0]; b -= st
        if np.abs(st).max() < 1e-9:
            break
    Xb = np.concatenate([np.ones((D, B.shape[1], 1)), B], 2)
    return 1 / (1 + np.exp(-np.einsum("dmp,dp->dm", Xb, b)))


def cv(X, designs, L, reps, seed0=0, pre=False):
    """out-of-fold lr2 prediction of every design (tuple of column indices of X), mean over reps; the folds of models19.one_rep.
    pre: X is already prepared on all tasks (label-free; used only for the 2700-feature screen of the null road, real copy included)"""
    n = len(L["s"]); P = np.zeros((len(designs), n)); by = {}
    for i, dz in enumerate(designs):
        by.setdefault(len(dz), []).append(i)
    used = sorted({c for dz in designs for c in dz}); pos = {c: j for j, c in enumerate(used)}; Xu = X[:, used]
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(Xu, L["strat"]):
            A, B = (Xu[tr], Xu[te]) if pre else H._prep(Xu[tr], Xu[te])
            for idx in by.values():
                cols = np.array([[pos[c] for c in designs[i]] for i in idx], dtype=int)
                P[np.ix_(idx, te)] += lr2(A[:, cols].transpose(1, 0, 2), L["s"][tr], L["w"][tr], B[:, cols].transpose(1, 0, 2)) / reps
    return P


def ll(P, L):
    return -(L["w"] * (L["s"] * np.log(np.clip(P, 1e-4, 1 - 1e-4)) + (1 - L["s"]) * np.log(np.clip(1 - P, 1e-4, 1)))).sum(-1) / L["w"].sum()


def auc(P, pos, neg):
    P = np.atleast_2d(P); sub = pos | neg; y = pos[sub]; R = rankdata(P[:, sub], axis=1); n1 = y.sum(); n0 = len(y) - n1
    return (R[:, y].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def spear(X):
    k = X.shape[1]; Rm = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            m = np.isfinite(X[:, i]) & np.isfinite(X[:, j])
            Rm[i, j] = Rm[j, i] = spearmanr(X[m, i], X[m, j])[0] if m.sum() > 10 else 0.0
    return np.nan_to_num(Rm)


def merge_copies(names, rho):
    """keep a column unless |rho| > 0.999 with an earlier kept one -> kept indices, {copy: kept name}"""
    kept, copy_of = [], {}
    for i in range(len(names)):
        j = next((k for k in kept if abs(rho[i, k]) > 0.999), None)
        if j is None:
            kept.append(i)
        else:
            copy_of[names[i]] = names[j]
    return kept, copy_of


def search(X, start, cands, L, rho, reps=REPS):
    """Andrey's search: start + each candidate alone; the improvers (no near copies, at most MAX_IMP) in every subset of 1..MAX_ADD"""
    d1 = [tuple(start)] + [tuple(start) + (c,) for c in cands]
    l1 = ll(cv(X, d1, L, reps), L); base = float(l1[0]); gain = {c: float(v - base) for c, v in zip(cands, l1[1:])}
    imp = []
    for c in sorted(cands, key=gain.get):
        if gain[c] >= 0 or len(imp) == MAX_IMP:
            break
        if all(abs(rho[c, k]) < 0.95 for k in imp):
            imp.append(c)
    subs = [S for m in range(1, min(MAX_ADD, len(imp)) + 1) for S in itertools.combinations(imp, m)]
    l2 = ll(cv(X, [tuple(start) + S for S in subs], L, reps), L) if subs else []
    sets = sorted([(base, ())] + [(float(v), S) for v, S in zip(l2, subs)])
    return dict(base=base, gain=gain, imp=imp, sets=sets, best=sets[0])


def l1_fit(A, s, w, C):
    n = len(s); m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000)
    return m.fit(np.vstack([A, A]), np.r_[np.ones(n), np.zeros(n)], sample_weight=np.r_[s * w, (1 - s) * w])


def l1_part(X, names, L, reps=REPS):
    n = len(L["s"]); A = H._prep(X, X)[0]; nz = lambda c: np.abs(c) > 1e-8
    coefs = np.array([l1_fit(A, L["s"], L["w"], C).coef_[0] for C in CGRID])
    enter = {names[j]: (float(CGRID[np.argmax(nz(coefs[:, j]))]) if nz(coefs[:, j]).any() else None) for j in range(len(names))}
    P = np.zeros((len(CGRID), n))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, L["strat"]):
            a, b = H._prep(X[tr], X[te])
            for i, C in enumerate(CGRID):
                P[i, te] += l1_fit(a, L["s"][tr], L["w"][tr], C).predict_proba(b)[:, 1] / reps
    lls = ll(P, L); ib = int(np.argmin(lls)); Cb = float(CGRID[ib]); cb = l1_fit(A, L["s"], L["w"], Cb).coef_[0]
    rng = np.random.default_rng(1); freq = np.zeros(len(names))
    for _ in range(200):
        ix = rng.integers(0, n, n); a = H._prep(X[ix], X[ix])[0]
        freq += nz(l1_fit(a, L["s"][ix], L["w"][ix], Cb).coef_[0])
    order = sorted(names, key=lambda c: (enter[c] is None, enter[c] or 0))
    return dict(order_of_entry=[(c, enter[c]) for c in order], C_best=Cb, ll_best_C=round(float(lls[ib]), 4),
                ll_by_C={round(float(C), 4): round(float(v), 4) for C, v in zip(CGRID, lls)},
                coef_best={names[j]: round(float(cb[j]), 3) for j in range(len(names)) if nz(cb[j])},
                survive_share={names[j]: round(float(freq[j] / 200), 2) for j in np.argsort(-freq)})


def nested(X, start, cands, L, rho, outer_reps=4):
    n = len(L["s"]); out = {k: np.zeros(n) for k in ("search", "start", "source + length")}; picks = []
    for r in range(outer_reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, L["strat"]):
            Lt = {k: v[tr] for k, v in L.items()}; s = search(X[tr], start, cands, Lt, rho)
            S = list(start) + list(s["best"][1]); picks.append(S)
            for k, cols in (("search", S), ("start", list(start)), ("source + length", [2, 3])):
                a, b = H._prep(X[tr][:, cols], X[te][:, cols])
                out[k][te] += lr2(a[None], Lt["s"], Lt["w"], b[None])[0] / outer_reps
            print("  nested r%d fold done, picked %s" % (r, S), flush=True)
    return out, picks


def real(tab, lab, w1, b20, out):
    low_priority(); t0 = time.time(); d = M.load(tab, lab); d["reps"] = 20; H.JOBS = int(os.environ.get("JOBS", "2"))
    L = dict(s=d["soft"], w=d["W"], hard=d["hard"], strat=d["strat"]); res = {}
    B = json.load(open(b20, encoding="utf-8"))["features"]
    by_auc = [f for f, v in sorted(B.items(), key=lambda kv: -kv[1]["d_auc_nrb"]) if v["d_auc_nrb"] >= 7]
    by_ll = [f for f, v in sorted(B.items(), key=lambda kv: kv[1]["d_ll_pct"]) if v["d_ll_pct"] <= -5]
    pool = by_auc + [f for f in by_ll if f not in by_auc]
    res["pool"] = {f: dict(d_auc_nrb=B[f]["d_auc_nrb"], d_auc_nr=B[f]["d_auc_nr"], d_ll_pct=B[f]["d_ll_pct"], family=B[f]["family"]) for f in pool}
    names = START + BASE + pool; X = np.column_stack([M.feat(d, c) for c in names]); rho = spear(X)
    kept, copy_of = merge_copies(names, rho); kn = [names[i] for i in kept]
    res["exact_copies"] = copy_of
    res["near_copies"] = [(names[i], names[j], round(float(rho[i, j]), 3)) for i in kept for j in kept if i < j and abs(rho[i, j]) >= 0.9]
    res["rho_kept"] = {a: {b: round(float(rho[i, j]), 2) for b, j in zip(kn, kept)} for a, i in zip(kn, kept)}
    print("pool %d, kept %d; exact copies %s\nnear copies %s" % (len(pool), len(kept), copy_of, res["near_copies"]), flush=True)
    # the fast lr2 against models19.oof (wave 2 confirm: start 0.1529, + transit length - surrogate 0.1413)
    chk = [tuple(range(2)), (0, 1, names.index("p8_sp_tr_len_dsur"))]
    Pf = cv(X, chk, L, 20)
    Po = M.oof(d, {i: ([X[:, list(dz)]], "lr2", False) for i, dz in enumerate(chk)})
    res["check_fast_lr2"] = [dict(fast=round(float(ll(Pf[i][None], L)[0]), 5), sklearn=round(float(M.report(d, Po[i])["ll"]), 5),
                                  max_abs_diff_p=float(np.abs(Pf[i] - Po[i]).max())) for i in range(len(chk))]
    print("fast lr2 check:", res["check_fast_lr2"], "%.0fs" % (time.time() - t0), flush=True)
    # L1
    res["l1"] = l1_part(X[:, kept], kn, L); print("L1:", {k: res["l1"][k] for k in ("order_of_entry", "C_best", "ll_best_C", "coef_best", "survive_share")}, "%.0fs" % (time.time() - t0), flush=True)
    # Andrey's search
    cands = [i for i in kept if i >= 2]; s = search(X, [0, 1], cands, L, rho)
    nm = lambda S: [names[i] for i in S]
    res["search"] = dict(start_ll=round(s["base"], 4), step1={names[c]: round(g, 4) for c, g in sorted(s["gain"].items(), key=lambda kv: kv[1])},
                         improvers=nm(s["imp"]), best_sets=[(round(v, 4), nm(S)) for v, S in s["sets"][:15]], n_sets=len(s["sets"]))
    print("search: start %.4f, improvers %s\n best %s  %.0fs" % (s["base"], nm(s["imp"]), res["search"]["best_sets"][:5], time.time() - t0), flush=True)
    # confirmation, 5-fold x 20
    col = lambda cols: [np.column_stack([M.feat(d, c) for c in cols])]
    jobs = {"start [MSD128, moment] | lr2": (col(START), "lr2", False), "[source, length] | lr2": (col(BASE), "lr2", False)}
    for r_, (v, S) in enumerate([x for x in s["sets"] if x[1]][:3]):
        key = "search #%d: start + %s" % (r_ + 1, " + ".join(nm(S)))
        for m in (M.MODELS if r_ == 0 else ("lr2",)):
            jobs[f"{key} | {m}"] = (col(START + nm(S)), m, False)
    for k, cols in WAVE2.items():
        jobs[f"{k} | lr2"] = (col(cols), "lr2", False)
    jobs["all %d inputs | lr1 (C inside)" % len(kept)] = ([X[:, kept]], "lr1", False)
    jobs["all %d inputs | lr2" % len(kept)] = ([X[:, kept]], "lr2", False)
    if res["l1"]["coef_best"]:
        jobs["L1 survivors at the best C | lr2"] = (col(list(res["l1"]["coef_best"])), "lr2", False)
    P = M.oof(d, jobs); c = float(np.average(d["soft"], weights=d["W"])); const = np.full(d["n"], c)
    bases = {"const": const, "srclen": P["[source, length] | lr2"], "start": P["start [MSD128, moment] | lr2"]}
    res["const_ll"] = round(float(M.task_ll(d, const).sum() / d["W"].sum()), 4); res["confirm"] = {}
    for k, p in P.items():
        res["confirm"][k] = r = M.report(d, p, bases); print("%-75s %s" % (k, r), flush=True)
    # nested CV of the search
    Pn, picks = nested(X, [0, 1], cands, L, rho)
    res["nested"] = {k: M.report(d, p, {"const": const, "srclen": Pn["source + length"], "start": Pn["start"]}) for k, p in Pn.items()}
    cnt = {}
    for S in picks:
        for c_ in S[2:]:
            cnt[names[c_]] = cnt.get(names[c_], 0) + 1
    res["nested_picks"] = dict(sorted(cnt.items(), key=lambda kv: -kv[1])); res["nested_n_folds"] = len(picks)
    print("nested:", res["nested"], res["nested_picks"], flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "select22.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


def null(tab, lab, w1, out, k0, k1, n_perm, mode="null"):
    """mode 'null': labels permuted inside each source, the whole road redone. Mode 'fnull': real labels and the real start
    [MSD lag 128, moment]; the rows of all other features permuted jointly (correlations between them kept) -> what the screen,
    pool and search add on top of the real start when the features carry nothing"""
    low_priority(); t0 = time.time(); d = M.load(tab, lab); L0 = dict(s=d["soft"], w=d["W"], hard=d["hard"], strat=d["strat"])
    rows = list(csv.DictReader(open(os.path.join(w1, "screen19_features.csv"), encoding="utf-8")))
    feats = [r["feature"] for r in rows if r["feature"] not in BASE]; ix = {f: 2 + j for j, f in enumerate(feats)}
    Xall = np.column_stack([d["src"], d["loglen"]] + [M.feat(d, f) for f in feats]); Gall = H._prep(Xall, Xall)[0]
    rfe =[r["feature"] for r in rows if r["family"] in R_FAMILIES and float(r["nan_share"]) <= 0.10 and r["auc_nrb_s"] not in ("", "nan")]
    h = d["hard"]; sc = S19.Screen(h, d["soft"], np.zeros(d["n"]), d["loglen"], n_perm, d["src"].astype(int), seed=22)
    pos = (h == 1) if NR_ONLY else (h == 1) | (h == -1)
    Abb = np.vstack([sc.auc_s(Xall[:, ix[f]], pos, h == 0) for f in rfe])
    print("backbone AUCs done %.0fs; real backbone %s" % (time.time() - t0, rfe[int(np.nanargmax(np.abs(Abb[:, 0] - 0.5)))]), flush=True)
    path = os.path.join(out, "%s22_%03d_%03d.json" % (mode, k0, k1)); recs = []
    rng = np.random.default_rng(33); fperm = [np.arange(d["n"])] + [rng.permutation(d["n"]) for _ in range(n_perm)]
    X0 = Xall
    for k in range(k0, k1):
        t1 = time.time()
        if mode == "null":
            pm = sc.P[k]; Lk = {kk: v[pm] for kk, v in L0.items()}; G = Gall
            bb = rfe[int(np.nanargmax(np.abs(Abb[:, k] - 0.5)))]
        else:
            Lk = L0; bb = START[0]; pf = fperm[k]
            G = Gall.copy(); G[:, 2:] = Gall[pf, 2:]; Xall = X0.copy(); Xall[:, 2:] = X0[pf, 2:]
            Xall[:, ix[START[0]]], Xall[:, ix[START[1]]] = X0[:, ix[START[0]]], X0[:, ix[START[1]]]
        P = cv(G, [(0, 1)] + [(0, 1, ix[f]) for f in feats], Lk, 3, pre=True)
        l = ll(P, Lk); a = auc(P, (Lk["hard"] == 1) if NR_ONLY else (Lk["hard"] != 0), Lk["hard"] == 0); dauc = 100 * (a[1:] - a[0]); dll = 100 * (l[1:] - l[0]) / l[0]
        excl = {bb, "af_final_first_rel"}
        o_auc = [feats[j] for j in np.argsort(-dauc, kind="stable") if feats[j] not in excl][:K_AUC]
        o_ll = [feats[j] for j in np.argsort(dll, kind="stable") if feats[j] not in excl][:K_LL]
        pool = o_auc + [f for f in o_ll if f not in o_auc]
        names = [bb, "af_final_first_rel"] + BASE + pool
        X = np.column_stack([Xall[:, ix[bb]], Xall[:, ix["af_final_first_rel"]], Xall[:, 0], Xall[:, 1]] + [Xall[:, ix[f]] for f in pool])
        rho = spear(X); kept, _ = merge_copies(names, rho)
        s = search(X, [0, 1], [i for i in kept if i >= 2], Lk, rho)
        e = {"soft": Lk["s"], "W": Lk["w"], "strat": Lk["strat"], "n": d["n"]}
        p1 = np.mean([M.one_rep(e, [X[:, kept]], "lr1", r) for r in range(REPS)], 0)
        recs.append(dict(k=k, backbone=bb, pool=pool, n_kept=len(kept), ll_srclen=round(float(l[0]), 4), ll_start=round(s["base"], 4),
                         improvers=[names[i] for i in s["imp"]], best=[names[i] for i in s["best"][1]], ll_best=round(s["best"][0], 4),
                         ll_lr1_pool=round(float(ll(p1[None], Lk)[0]), 4), seconds=round(time.time() - t1)))
        print(recs[-1], flush=True)
        json.dump(recs, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %s %.0fs" % (path, time.time() - t0), flush=True)


def merge(tab, lab, out, n_perm):
    recs = sorted((r for p in glob.glob(os.path.join(out, "null22_[0-9]*.json")) for r in json.load(open(p, encoding="utf-8"))), key=lambda r: r["k"])
    d = M.load(tab, lab); h = d["hard"]; L0 = dict(s=d["soft"], w=d["W"], hard=h, strat=d["strat"])
    sc = S19.Screen(h, d["soft"], np.zeros(d["n"]), d["loglen"], n_perm, d["src"].astype(int), seed=22)
    for r in recs:                       # AUC and false alarms of each copy's best set on its own (permuted) labels
        Lk = {kk: v[sc.P[r["k"]]] for kk, v in L0.items()}; cols = [r["backbone"], "af_final_first_rel"] + r["best"]
        p = cv(np.column_stack([M.feat(d, c) for c in cols]), [tuple(range(len(cols)))], Lk, REPS)[0]
        pn = np.sort(p[Lk["hard"] == 1])[::-1]
        r.update(ll_best_check=round(float(ll(p[None], Lk)[0]), 4), auc_nr_best=round(float(auc(p, Lk["hard"] == 1, Lk["hard"] == 0)[0]), 3),
                 auc_nrb_best=round(float(auc(p, Lk["hard"] != 0, Lk["hard"] == 0)[0]), 3), fp_best=int((p[Lk["hard"] == 0] >= pn[3]).sum()))
    r0 = next(r for r in recs if r["k"] == 0); nl = [r for r in recs if r["k"] > 0]; res = {"real_road": r0, "n_perm": len(nl)}
    for m in ("auc_nr_best", "auc_nrb_best"):
        v = np.array([r[m] for r in nl])
        res[m] = dict(real=r0[m], p=float((1 + (v >= r0[m]).sum()) / (1 + len(v))), null_q05_50_95=[round(float(np.percentile(v, q)), 3) for q in (5, 50, 95)])
    v = np.array([r["fp_best"] for r in nl])
    res["fp_best"] = dict(real=r0["fp_best"], p=float((1 + (v <= r0["fp_best"]).sum()) / (1 + len(v))), null_q05_50_95=[float(np.percentile(v, q)) for q in (5, 50, 95)])
    for m in ("ll_best", "ll_lr1_pool", "ll_start"):
        v = np.array([r[m] for r in nl])
        res[m] = dict(real=r0[m], p=float((1 + (v <= r0[m]).sum()) / (1 + len(v))), null_q05_50_95=[round(float(np.percentile(v, q)), 4) for q in (5, 50, 95)])
    res["null_best_gain_vs_srclen"] = [round(float(np.percentile([r["ll_best"] - r["ll_srclen"] for r in nl], q)), 4) for q in (5, 50, 95)]
    res["real_best_gain_vs_srclen"] = round(r0["ll_best"] - r0["ll_srclen"], 4)
    res["copies"] = [{k: r[k] for k in ("k", "backbone", "best", "ll_best", "ll_best_check", "auc_nr_best", "auc_nrb_best", "fp_best", "ll_lr1_pool")} for r in recs]
    json.dump(res, open(os.path.join(out, "null22.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "copies"}, ensure_ascii=False, indent=1, default=float))


def fmerge(out):
    recs = sorted((r for p in glob.glob(os.path.join(out, "fnull22_[0-9]*.json")) for r in json.load(open(p, encoding="utf-8"))), key=lambda r: r["k"])
    r0 = next(r for r in recs if r["k"] == 0); nl = [r for r in recs if r["k"] > 0]; res = {"real_road": r0, "n_perm": len(nl)}
    for m in ("ll_best", "ll_lr1_pool"):
        v = np.array([r[m] for r in nl])
        res[m] = dict(real=r0[m], p=float((1 + (v <= r0[m]).sum()) / (1 + len(v))), null_q05_50_95=[round(float(np.percentile(v, q)), 4) for q in (5, 50, 95)])
    res["gain_over_start"] = dict(real=round(r0["ll_best"] - r0["ll_start"], 4),
                                  null_q05_50_95=[round(float(np.percentile([r["ll_best"] - r["ll_start"] for r in nl], q)), 4) for q in (5, 50, 95)])
    res["copies"] = [{k: r[k] for k in ("k", "best", "ll_best", "ll_lr1_pool")} for r in recs]
    json.dump(res, open(os.path.join(out, "fnull22.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "copies"}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    tab, lab, w1, b20, out, part = sys.argv[1:7]; os.makedirs(out, exist_ok=True)
    if part == "real":
        real(tab, lab, w1, b20, out)
    elif part in ("null", "fnull"):
        null(tab, lab, w1, out, int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]) if len(sys.argv) > 9 else 100, part)
    elif part == "fmerge":
        fmerge(out)
    else:
        merge(tab, lab, out, int(sys.argv[7]) if len(sys.argv) > 7 else 100)
