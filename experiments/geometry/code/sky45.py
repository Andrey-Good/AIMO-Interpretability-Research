"""Exp 45 (Andrey 01.11, evening): Skywork - is sum3 = zl(DeepSeek model) + zl(Qwen model) + zl(Olmo fix) really the best of the
other networks' models, or do one or two of its parts do better? Two pre-named ways to raise it.
Nothing is fitted on Skywork's labels. Everything of exp 42 part (B) is reused: the world, the partitions (sky42.partition, KS), the
AUC over same-source pairs (check37.pairs_auc), the bootstrap; the test blocks (and their copies) are hidden from every network's
fit. The slim models() below skips L3, struct and T-own of exp 42 (expensive, not needed here); `check` shows that the parts and
sum3 equal sky42.models exactly.
Variants (every part standardised over Skywork's labelled tasks, label-free, equal weights):
  a. all 7 subsets of {DS = DeepSeek model, Qwen = Qwen model, Olmo fix}: 3 singles, 3 pairs, sum3;
  b. 'sum3 f.10' = the DeepSeek and Qwen models fitted on their own networks' org .10 labels (Olmo fix unchanged);
     'Qwen f.10 + Olmo fix';
  c. 'joint15 .20' / 'joint15 .10' = one LogisticRegression (C = 0.1, balanced) on the DS_COLS + QW_COLS + FIX columns together
     (9 + 3 + 3 = 15 distinct columns; the brief said 14), inputs standardised, fitted on the pooled labelled rows of DeepSeek,
     Qwen and Olmo with their org .20 / .10 labels, then applied to Skywork's rows.
Checks on Skywork's labels .20 and .10 (v2): leave-one-block-out and repeated K-fold over blocks (K = 2, 3, 5) - as exp 42 - and, on .20,
the True/False answer by the 'platt' rule of final41.fold_eval (balanced accuracy on the test folds).
The decision rule is in the README of exp 45, written before the run; `report` evaluates it.
usage: sky45.py check  |  sky45.py run <out> [n_jobs]  |  sky45.py report <out>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, pickle, time, itertools, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final41 as F
import check37 as K
import main_model as MM
import sky42 as S
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
T = "skywork"; THRS = S.THRS; KS = S.KS
FIXC = [c for c, _ in S.FIX]
JOINT = S.DS_COLS + S.QW_COLS + FIXC                          # 15 distinct columns
SRC_NETS = ("deepseek", "qwen", "olmo")
PARTS = ("DS", "Qwen", "Olmo fix")
LONG = {"DS": "DeepSeek model", "Qwen": "Qwen model", "Olmo fix": "Olmo fix"}
SUBSETS = [c for k in (1, 2, 3) for c in itertools.combinations(PARTS, k)]
REF = "sum3"
CAND = ["DeepSeek model", "Qwen model", "Olmo fix", "DS + Qwen", "DS + Olmo fix", "Qwen + Olmo fix",
        "sum3 f.10", "Qwen f.10 + Olmo fix", "joint15 .20", "joint15 .10"]


def sub_name(c):
    return REF if len(c) == 3 else LONG[c[0]] if len(c) == 1 else " + ".join(c)


# ---------------- the slim models ----------------
def inputs(w):
    """only what the models need (small, cheap to send to the workers)"""
    names = w["c"]["names"]; Ms = w["W"][T][0]
    return dict(sky_ds=S.rows(w, T, S.DS_COLS), sky_qw=S.rows(w, T, S.QW_COLS), sky_all=S.rows(w, T, JOINT),
                net={m: S.rows(w, m, JOINT) for m in SRC_NETS}, Y={m: {t: w["Y"][m][t] for t in THRS} for m in SRC_NETS},
                fix=[(wt, Ms[names.index(c)].astype(np.float64)) for c, wt in S.FIX], lab=w["lab"])


def models(I, hid):
    lab = I["lab"]; zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9); TR = ~hid
    nd, nq = len(I["sky_ds"]), len(I["sky_qw"]); col = lambda cols: [JOINT.index(c) for c in cols]; cd, cq = col(S.DS_COLS), col(S.QW_COLS)

    def ds_fit(X, y, D):                                   # the same as sky42.models
        if np.unique(y[D]).size < 2:
            return np.zeros(nd)
        ms = [MM.fit_main(np.c_[X[D, s], X[D, 8]], y[D].astype(float), np.ones(len(D))) for s in range(8)]
        p = np.mean([m.predict_proba(np.c_[I["sky_ds"][:, s], I["sky_ds"][:, 8]])[:, 1] for s, m in enumerate(ms)], 0)
        return np.log(np.clip(p, 1e-6, 1) / np.clip(1 - p, 1e-6, 1))

    def lr(X, y, D):
        return LogisticRegression(C=1.0, max_iter=2000).fit(X[D], y[D]).decision_function(I["sky_qw"]) if np.unique(y[D]).size > 1 else np.zeros(nq)
    part = {}
    for thr in THRS:
        y = I["Y"]["deepseek"][thr]; part["DS", thr] = ds_fit(I["net"]["deepseek"][:, cd], y, np.flatnonzero((y >= 0) & TR))
        y = I["Y"]["qwen"][thr]; part["Qwen", thr] = lr(I["net"]["qwen"][:, cq], y, np.flatnonzero((y >= 0) & TR))
    part["Olmo fix", "0.20"] = sum(wt * zl(v) for wt, v in I["fix"])
    out = {}
    for c in SUBSETS:                                      # a. the 7 subsets, the parts on .20 labels
        out[sub_name(c)] = sum(zl(part[p, "0.20"]) for p in c) if len(c) > 1 else part[c[0], "0.20"]
    # b. the same sums with DeepSeek and Qwen fitted on .10
    out["sum3 f.10"] = zl(part["DS", "0.10"]) + zl(part["Qwen", "0.10"]) + zl(part["Olmo fix", "0.20"])
    out["Qwen f.10 + Olmo fix"] = zl(part["Qwen", "0.10"]) + zl(part["Olmo fix", "0.20"])
    # c. one regression on all the columns together, pooled rows of the three networks
    for thr in THRS:
        Xs, Ys = [], []
        for m in SRC_NETS:
            y = I["Y"][m][thr]; D = np.flatnonzero((y >= 0) & TR); Xs.append(I["net"][m][D]); Ys.append(y[D])
        X, y = np.vstack(Xs), np.concatenate(Ys); sc = StandardScaler().fit(X)
        out["joint15 " + F.SH[thr]] = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(sc.transform(X), y).decision_function(sc.transform(I["sky_all"]))
    return out


def job(I, hid):
    return {k: v.astype(np.float32) for k, v in models(I, hid).items()}


def check():
    """the parts and sum3 of the slim models equal sky42.models on a leave-one-out fold and on a K = 5 fold (identical scores)"""
    import search37 as Q
    w = F.world(T); LZ = Q.build_lenses(w); I = inputs(w); dup = w["c"]["dup"]; y = w["yt"]["0.20"]
    b = [int(x) for x in np.unique(dup[y >= 0])][7]; fold = S.partition(w, "0.20", 5, 0)
    for hid in (dup == b, np.isin(dup, [x for x, f in fold.items() if f == 0])):
        a = job(I, hid); r = S.job(w, LZ, hid)
        for k1, k2 in (("DeepSeek model", "DeepSeek model"), ("Qwen model", "Qwen model"), ("Olmo fix", "Olmo fix"), ("sum3", "sum3")):
            print("%-16s max |diff| %.2e" % (k1, np.abs(a[k1].astype(float) - r[k2].astype(float)).max()))


# ---------------- the checks ----------------
def run(out, n_jobs=8):
    t0 = time.time(); w = F.world(T); I = inputs(w); dup = w["c"]["dup"]; src = w["c"]["src"]; lab = w["lab"]; res = {}
    f64 = lambda r: {k: v.astype(float) for k, v in r.items()}
    for thr in THRS:
        y = w["yt"][thr]; blocks = [int(b) for b in np.unique(dup[y >= 0])]; hids = [dup == b for b in blocks]
        R = Parallel(n_jobs=n_jobs)(delayed(job)(I, h) for h in hids)
        names = list(R[0]); te = np.concatenate([np.flatnonzero(h & (y >= 0)) for h in hids])
        Z = {k: np.concatenate([((r[k] - r[k][lab].mean()) / (r[k][lab].std() + 1e-9))[np.flatnonzero(h & (y >= 0))] for r, h in zip(R, hids)]) for k in names}
        res[thr] = dict(loo_te=te, loo=Z, K={}, names=names)
        if thr == "0.20":                                  # the True/False answer, 'platt', on .20 labels
            ba = dict(LOO=F.summarise(w, F.collect(w, [F.fold_eval(w, f64(r), h) for r, h in zip(R, hids)])), K5=[])
        for Kn, nrep in KS.items():
            parts = []
            for rep in range(nrep):
                fold = S.partition(w, thr, Kn, rep); hs = [np.isin(dup, [b for b, f in fold.items() if f == j]) for j in range(Kn)]
                RR = Parallel(n_jobs=n_jobs)(delayed(job)(I, h) for h in hs); a = {}
                for k in names:
                    num = den = 0.0
                    for r, h in zip(RR, hs):
                        idx = np.flatnonzero(h & (y >= 0)); n_, d_ = K.pairs_auc(r[k].astype(float), idx, y, src); num += n_; den += d_
                    a[k] = num / den
                parts.append(a)
                if thr == "0.20" and Kn == 5:
                    ba["K5"].append(F.summarise(w, F.collect(w, [F.fold_eval(w, f64(r), h) for r, h in zip(RR, hs)])))
            res[thr]["K"][Kn] = parts
        if thr == "0.20":
            res[thr]["ba"] = ba
        print("%s %.0fs" % (thr, time.time() - t0), flush=True)
    res["seconds"] = time.time() - t0
    pickle.dump(res, open(os.path.join(out, "sky45.pkl"), "wb"))
    print("done %.0fs" % (time.time() - t0), flush=True)


# ---------------- report ----------------
def boot_diff(za, zb, idx, y, src, n=2000, seed=45):
    """paired bootstrap of AUC(a) - AUC(b) over the tasks, strata label x source: 5% and 95%"""
    rng = np.random.default_rng(seed); yt, st = y[idx], src[idx]
    strata = [np.flatnonzero((yt == l) & (st == g)) for l in (0, 1) for g in (0, 1)]; bs = []
    ar = lambda j, z: (lambda nd: nd[0] / nd[1])(K.pairs_auc(z[j], np.arange(len(j)), yt[j], st[j]))
    for _ in range(n):
        j = np.concatenate([s[rng.integers(len(s), size=len(s))] for s in strata if len(s)]); bs.append(ar(j, za) - ar(j, zb))
    return [float(v) for v in np.percentile(bs, [5, 95])]


def report(out):
    w = F.world(T); src = w["c"]["src"]; R = pickle.load(open(os.path.join(out, "sky45.pkl"), "rb"))
    log = open(os.path.join(out, "sky45.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    js = {"auc": {}, "diff": {}, "ba": {}, "rule": {}}; names = R["0.20"]["names"]
    # reproduction of exp 42
    j42 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(out)), "42-skywork-singles", "sky42.json"), encoding="utf-8"))["transfer"]
    mx = 0.0
    for thr in THRS:
        for k in ("DeepSeek model", "Qwen model", "Olmo fix", "sum3"):
            o = j42["%s %s" % (thr, k)]; y = w["yt"][thr]; te = R[thr]["loo_te"]
            d = [abs(S.auc_of(R[thr]["loo"][k], te, y, src) - o["loo"])] + [abs(np.mean([p[k] for p in R[thr]["K"][Kn]]) - o["K"][str(Kn)]) for Kn in KS]
            mx = max(mx, max(d))
    pr("reproduction of exp 42 (DeepSeek model, Qwen model, Olmo fix, sum3; LOO and K = 2/3/5; both labelings): max |diff| = %.2e %s" % (mx, "OK" if mx < 5e-4 else "DIFFERS"))
    for thr in THRS:
        y = w["yt"][thr]; r = R[thr]; te = r["loo_te"]; nk = {Kn: len(r["K"][Kn]) for Kn in KS}
        pr("\n== Skywork %s: %d nonrobust / %d robust (LOO test tasks) ==" % (thr, (y[te] == 1).sum(), (y[te] == 0).sum()))
        pr("AUC: LOO [95%] | K=2 / K=3 / K=5 (within the test fold, mean over partitions)")
        for k in names:
            a = S.auc_of(r["loo"][k], te, y, src); ci = S.boot(r["loo"][k], te, y, src); kk = [np.mean([p[k] for p in r["K"][Kn]]) for Kn in KS]
            pr("  %-22s %.3f [%.3f; %.3f] | %s" % (k, a, ci[0], ci[1], " / ".join("%.3f" % v for v in kk)))
            js["auc"]["%s %s" % (thr, k)] = dict(loo=a, ci=[float(v) for v in ci], K={str(Kn): float(v) for Kn, v in zip(KS, kk)},
                                                 K5_per_partition=[float(p[k]) for p in r["K"][5]])
        pr("paired difference vs %s: LOO [90%% bootstrap] | K-fold: mean difference (partitions where better)" % REF)
        for k in names:
            if k == REF:
                continue
            d = S.auc_of(r["loo"][k], te, y, src) - S.auc_of(r["loo"][REF], te, y, src); lo, hi = boot_diff(r["loo"][k], r["loo"][REF], te, y, src)
            kd = {Kn: np.array([p[k] - p[REF] for p in r["K"][Kn]]) for Kn in KS}
            pr("  %-22s %+.3f [%+.3f; %+.3f] | %s" % (k, d, lo, hi, ", ".join("K=%d %+.3f (%d/%d)" % (Kn, v.mean(), (v > 0).sum(), len(v)) for Kn, v in kd.items())))
            js["diff"]["%s %s" % (thr, k)] = dict(loo=float(d), ci90=[lo, hi], K={str(Kn): dict(mean=float(v.mean()), wins=int((v > 0).sum()), n=len(v)) for Kn, v in kd.items()})
    # balanced accuracy, platt, on .20 labels
    ba = R["0.20"]["ba"]
    pr("\n== True/False answer, rule 'platt' (calibrated p > share of .20 nonrobust in the training fold), Skywork .20 labels ==")
    pr("balanced accuracy: LOO | K=5 mean [min; max] over %d partitions | d vs %s K=5 (better in) | share flagged K=5; AUC and LL gain (K=5 mean)" % (len(ba["K5"]), REF))
    for k in names:
        b5 = np.array([p[k]["ba"]["platt"] for p in ba["K5"]]); bs = np.array([p[REF]["ba"]["platt"] for p in ba["K5"]]); d = b5 - bs
        fl = np.mean([p[k]["flagged"]["platt"] for p in ba["K5"]]); ll = np.mean([p[k]["ll"] for p in ba["K5"]]); au = np.mean([p[k]["within"] for p in ba["K5"]])
        pr("  %-22s %.3f | %.3f [%.3f; %.3f] | %+.3f (%d/%d) | %.0f%% flagged; AUC %.3f, LL %+.1f%%" % (
            k, ba["LOO"][k]["ba"]["platt"], b5.mean(), b5.min(), b5.max(), d.mean(), (d > 0).sum(), len(d), 100 * fl, au, 100 * ll))
        js["ba"][k] = dict(loo=float(ba["LOO"][k]["ba"]["platt"]), K5=float(b5.mean()), K5_min=float(b5.min()), K5_max=float(b5.max()),
                           d_vs_sum3=float(d.mean()), wins=int((d > 0).sum()), n=len(d), flagged=float(fl), ll=float(ll))
    # the pre-registered rule
    pr("\n== decision rule (README, written before the run): a variant replaces %s only if ALL hold ==" % REF)
    pr("  (1) K=5 mean AUC above %s on both labelings; (2) better than %s in >= 80%% of the K=5 partitions on .10; (3) LOO difference vs %s > 0 on both labelings" % (REF, REF, REF))
    winners = []
    for k in CAND:
        c1 = all(np.mean([p[k] for p in R[t]["K"][5]]) > np.mean([p[REF] for p in R[t]["K"][5]]) for t in THRS)
        v = np.array([p[k] - p[REF] for p in R["0.10"]["K"][5]]); c2 = (v > 0).sum() >= int(np.ceil(0.8 * len(v) - 1e-9))
        c3 = all(js["diff"]["%s %s" % (t, k)]["loo"] > 0 for t in THRS); ok = c1 and c2 and c3
        pr("  %-22s (1) %s  (2) %s [%d/%d]  (3) %s   -> %s" % (k, "yes" if c1 else "no ", "yes" if c2 else "no ", (v > 0).sum(), len(v), "yes" if c3 else "no ", "REPLACES" if ok else "no"))
        js["rule"][k] = dict(c1=bool(c1), c2=bool(c2), c2_wins=int((v > 0).sum()), c3=bool(c3), replaces=bool(ok)); winners.append(k) if ok else None
    pr("  -> %s" % (("replaces %s: %s" % (REF, ", ".join(winners))) if winners else "no variant passes: %s stays" % REF))
    js["winners"] = winners; js["seconds"] = R["seconds"]; js["repro_max_diff"] = float(mx)
    json.dump(js, open(os.path.join(out, "sky45.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "check":
        check()
    elif a[1] == "run":
        run(a[2], int(a[3]) if len(a) > 3 else 8)
    elif a[1] == "report":
        report(a[2])
