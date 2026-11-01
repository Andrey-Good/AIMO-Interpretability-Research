"""Exp 42 (Andrey 01.11, night): Skywork - (A) how many single features give how much growth on held-out tasks, against permuted
labels; (B) how the other networks' models rank Skywork's tasks from Skywork's own activations.
(A) the 'table of Andrey' of exp 38 again, with 100 permutations instead of 20 and on two labelings: org .20 v2 (10 nonrobust / 151
    robust) and org .10 v2 (27 / 151). 200 random thirds of the labelled tasks (stratified by label and source, copies kept with their
    task); a feature's sign is read on the 2/3 (lens: Skywork alone, or Stouffer over the four networks), its AUC (same-source pairs) on
    the third; growth = mean AUC on the thirds - 0.5, in percentage points. Null: every network's labels permuted inside the source,
    the whole computation repeated. Also: of the 30 best features on the 2/3, how many reach the growth on the third.
(B) models on the pool matrices (normal scores of each network's own tasks, the same columns for all networks):
    foreign, nothing fitted on Skywork's labels:
      DeepSeek  8 boostings of depth 2 (main_model) on [R8 without operators at offset s, moment], fitted on DeepSeek's org .20 labels;
      Qwen      logistic regression (C = 1) on [memory path MSD128, moment, cluster count], fitted on Qwen's org .20 labels;
      Olmo fix  - P + 1/2 coh + 1/2 far with the signs of the Olmo model (no fit at all);
      sum3      the three standardised and added;
    the same structures with weights fitted on Skywork's own training labels ('DeepSeek struct', 'Qwen struct');
    reference: L3 .20 / .10 (the current Skywork model: the other three networks' rows, lens top 50).
    Checks on Skywork's labels .20 and .10: leave-one-block-out and repeated K-fold over blocks (K = 2, 3, 5); the test tasks and their
    copies hidden from every network (the networks share tasks, exp 34). AUC over same-source pairs (within the test fold for K-fold).
usage: sky42.py screen <out> [n_null] [n_jobs]  |  sky42.py transfer <out> [n_jobs]  |  sky42.py report <out>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, pickle, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import final41 as F
import own32 as O
import olmo32 as P
import main_model as MM
import check37 as K
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
NETS = Q.NETS; T = "skywork"
PP = (5, 10, 15, 20, 25, 30, 35, 40)
THRS = ("0.20", "0.10")
KS = {2: 20, 3: 20, 5: 8}
DS_COLS = ["R8_noop_off%d" % s for s in range(8)] + ["final_first_rel"]
QW_COLS = ["A36_msd_lag128", "af_final_first_rel", "p8_st_hd_k"]
FIX = (("p32_sp1_n_places_dsur", -1.0), ("coherence_ex", 0.5), ("sent_rqa5_far_share_dsur", 0.5))


# ---------------- (A) single features ----------------
def splits(w, thr, n, seed=3201):
    c = dict(w["c"]); c["y"] = w["yt"][thr]; c["lab"] = np.flatnonzero(w["yt"][thr] >= 0)
    rng = np.random.default_rng(seed); y, src, lab = c["y"], c["src"], c["lab"]; out = []
    for _ in range(n):
        h = P.split_frac(rng, y[lab], src[lab], P.H_FRAC); H = np.zeros(len(y), bool); H[lab[h]] = True; Hb = P.block(H, c["dup"])
        out.append((np.flatnonzero(H), Hb))
    return out


def screen(w, LZ, sp, thr):
    """per lens: mean AUC of every feature on the thirds; of the 30 best on the 2/3 how many reach +q pp on the third"""
    c = w["c"]; y = w["yt"][thr]; Mt, ht = w["W"][T]; G = LZ[(T, thr)]; res = {}
    for k in ("own", "all"):
        acc = np.zeros(len(Mt)); top30 = np.zeros(len(PP))
        for H, Hb in sp:
            z, nn = Q.stouffer([LZ[(m, thr)].z((~Hb)[None])[:, 0] for m in ([T] if k == "own" else NETS)])
            sg = np.sign(z); sg[sg == 0] = 1; Hm = np.zeros(len(y), bool); Hm[H] = True
            n1, n0 = (y[H] == 1).sum(), (y[H] == 0).sum(); aH = 0.5 + G.z(Hm[None])[:, 0] * np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))
            a = np.where(ht, 0.5 + sg * (aH - 0.5), 0.5); acc += a
            top = P.top_list(np.abs(z), ht & (nn >= (2 if k == "all" else 1)), c["cgrp"], 30)
            top30 += [(a[top] - 0.5 >= q / 100 - 1e-9).sum() for q in PP]
        res[k] = dict(mean=acc / len(sp), top30=top30 / len(sp))
    return res


def summary(r):
    return {k: dict(counts=[int((v["mean"] - 0.5 >= q / 100 - 1e-9).sum()) for q in PP], top30=v["top30"].tolist(), best=float(v["mean"].max()))
            for k, v in r.items()}


def null_job(w0, thr, k, n_split):
    w = Q.permuted(w0, 420000 + k); LZ = Q.build_lenses(w, (thr,))
    return summary(screen(w, LZ, splits(w, thr, n_split), thr))


def run_screen(out, n_null=100, n_jobs=10, n_split=200):
    t0 = time.time(); w = F.world(T); res = {}
    for thr in THRS:
        LZ = Q.build_lenses(w, (thr,)); real = screen(w, LZ, splits(w, thr, n_split), thr)
        NL = Parallel(n_jobs=n_jobs)(delayed(null_job)(w, thr, k, n_split) for k in range(n_null))
        res[thr] = dict(real=summary(real), null=NL, mean={k: v["mean"].astype(np.float32) for k, v in real.items()})
        print("screen %s %.0fs" % (thr, time.time() - t0), flush=True)
    pickle.dump(res, open(os.path.join(out, "screen42.pkl"), "wb"))


# ---------------- (B) the other networks' models on Skywork ----------------
def rows(w, m, cols):
    names = w["c"]["names"]; return w["W"][m][0][[names.index(c) for c in cols]].T.astype(np.float64)


def models(w, LZ, hid):
    lab = w["lab"]; zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9); TR = ~hid; out = {}
    Xs_ds, Xs_qw = rows(w, T, DS_COLS), rows(w, T, QW_COLS)

    def ds_fit(X, y, D):
        if np.unique(y[D]).size < 2:                  # a fold can hide every nonrobust task of a network: no model, score 0
            return np.zeros(len(Xs_ds))
        ms = [MM.fit_main(np.c_[X[D, s], X[D, 8]], y[D].astype(float), np.ones(len(D))) for s in range(8)]
        p = np.mean([m.predict_proba(np.c_[Xs_ds[:, s], Xs_ds[:, 8]])[:, 1] for s, m in enumerate(ms)], 0)
        return np.log(np.clip(p, 1e-6, 1) / np.clip(1 - p, 1e-6, 1))
    y = w["Y"]["deepseek"]["0.20"]; out["DeepSeek model"] = ds_fit(rows(w, "deepseek", DS_COLS), y, np.flatnonzero((y >= 0) & TR))
    def lr(X, y, D):
        return LogisticRegression(C=1.0, max_iter=2000).fit(X[D], y[D]).decision_function(Xs_qw) if np.unique(y[D]).size > 1 else np.zeros(len(Xs_qw))
    y = w["Y"]["qwen"]["0.20"]; out["Qwen model"] = lr(rows(w, "qwen", QW_COLS), y, np.flatnonzero((y >= 0) & TR))
    Ms = w["W"][T][0]; names = w["c"]["names"]
    out["Olmo fix"] = sum(wt * zl(Ms[names.index(c)].astype(np.float64)) for c, wt in FIX)
    out["sum3"] = zl(out["DeepSeek model"]) + zl(out["Qwen model"]) + zl(out["Olmo fix"])
    for thr in THRS:
        y = w["yt"][thr]; D = np.flatnonzero((y >= 0) & TR); s = F.SH[thr]
        out["DeepSeek struct " + s] = ds_fit(Xs_ds, y, D)
        out["Qwen struct " + s] = lr(Xs_qw, y, D)
        out["L3 " + s] = F.fit_L3(w, LZ, TR, thr)[0]
    # added after part (A) showed the signal at .10: the top k of Skywork's own .10 lens (one per group, signed unit sum), chosen in
    # the fold, and its sum with the foreign sum3
    z, nn = Q.stouffer([LZ[(T, "0.10")].z(TR[None])[:, 0]]); sg = np.sign(z); sg[sg == 0] = 1; ht = w["W"][T][1]
    order = P.top_list(np.abs(z), ht, w["c"]["cgrp"], 20)
    for k in (5, 10, 20):
        out["T%d own .10" % k] = (Ms[order[:k]] * sg[order[:k], None]).sum(0) / np.sqrt(k)
    out["sum3 + T10 own .10"] = out["sum3"] + zl(out["T10 own .10"])
    return out


def partition(w, thr, Kn, rep):
    y = w["yt"][thr]; src, dup = w["c"]["src"], w["c"]["dup"]; blocks = [int(b) for b in np.unique(dup[y >= 0])]
    rng = np.random.default_rng(42000 + 1000 * Kn + rep); by = {b: (int(y[(dup == b) & (y >= 0)].max()), int(src[dup == b][0])) for b in blocks}; fold = {}
    for key in sorted(set(by.values())):
        bb = list(rng.permutation([b for b in blocks if by[b] == key])); off = int(rng.integers(Kn))
        for j, b in enumerate(bb):
            fold[b] = (j + off) % Kn
    return fold


def job(w, LZ, hid):
    return {k: v.astype(np.float32) for k, v in models(w, LZ, hid).items()}


def run_transfer(out, n_jobs=10):
    t0 = time.time(); w = F.world(T); LZ = Q.build_lenses(w); dup = w["c"]["dup"]; src = w["c"]["src"]; lab = w["lab"]; res = {}
    for thr in THRS:
        y = w["yt"][thr]; blocks = [int(b) for b in np.unique(dup[y >= 0])]
        hids = [dup == b for b in blocks]
        R = Parallel(n_jobs=n_jobs)(delayed(job)(w, LZ, h) for h in hids)
        names = list(R[0]); te = np.concatenate([np.flatnonzero(h & (y >= 0)) for h in hids])
        Z = {k: np.concatenate([((r[k] - r[k][lab].mean()) / (r[k][lab].std() + 1e-9))[np.flatnonzero(h & (y >= 0))] for r, h in zip(R, hids)]) for k in names}
        loo = {k: Z[k] for k in names}; res[thr] = dict(loo_te=te, loo=loo, K={})
        for Kn, nrep in KS.items():
            parts = []
            for rep in range(nrep):
                fold = partition(w, thr, Kn, rep); hs = [np.isin(dup, [b for b, f in fold.items() if f == j]) for j in range(Kn)]
                RR = Parallel(n_jobs=n_jobs)(delayed(job)(w, LZ, h) for h in hs); a = {}
                for k in names:
                    num = den = 0.0
                    for r, h in zip(RR, hs):
                        idx = np.flatnonzero(h & (y >= 0)); n_, d_ = K.pairs_auc(r[k].astype(float), idx, y, src); num += n_; den += d_
                    a[k] = num / den
                parts.append(a)
            res[thr]["K"][Kn] = parts
        print("transfer %s %.0fs" % (thr, time.time() - t0), flush=True)
    pickle.dump(res, open(os.path.join(out, "transfer42.pkl"), "wb"))


# ---------------- report ----------------
def auc_of(z, idx, y, src):
    n_, d_ = K.pairs_auc(z, np.arange(len(idx)), y[idx], src[idx]); return n_ / d_


def boot(z, idx, y, src, n=2000, seed=42):
    rng = np.random.default_rng(seed); yt, st = y[idx], src[idx]
    strata = [np.flatnonzero((yt == l) & (st == g)) for l in (0, 1) for g in (0, 1)]; bs = []
    for _ in range(n):
        j = np.concatenate([s[rng.integers(len(s), size=len(s))] for s in strata if len(s)])
        n_, d_ = K.pairs_auc(z[j], np.arange(len(j)), yt[j], st[j]); bs.append(n_ / d_)
    return np.percentile(bs, [2.5, 97.5])


def report(out):
    w = F.world(T); src = w["c"]["src"]; names = w["c"]["names"]
    log = open(os.path.join(out, "sky42.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    js = {}
    f = os.path.join(out, "screen42.pkl")
    if os.path.exists(f):
        S = pickle.load(open(f, "rb")); js["screen"] = {}
        for thr in THRS:
            y = w["yt"][thr]; r = S[thr]; nl = r["null"]
            pr("\n== (A) single features, Skywork %s: %d nonrobust / %d robust; 200 thirds, %d permutations ==" % (thr, (y == 1).sum(), (y == 0).sum(), len(nl)))
            for k, nm in (("own", "sign by Skywork"), ("all", "sign by the four networks")):
                rc = r["real"][k]["counts"]; nc = np.array([n[k]["counts"] for n in nl]); rt = r["real"][k]["top30"]; nt = np.array([n[k]["top30"] for n in nl])
                nb = np.array([n[k]["best"] for n in nl])
                pr("  %s: growth on the third | features: real / noise median / noise 95%% / p | of the top 30 on the 2/3: real / noise median / p" % nm)
                rowsj = []
                for j, q in enumerate(PP):
                    p = (1 + (nc[:, j] >= rc[j]).sum()) / (1 + len(nc)); pt = (1 + (nt[:, j] >= rt[j]).sum()) / (1 + len(nt))
                    pr("    >= +%2d pp  %5d / %7.0f / %7.0f / %.2f   |  %5.1f / %5.1f / %.2f" % (q, rc[j], np.median(nc[:, j]), np.percentile(nc[:, j], 95), p, rt[j], np.median(nt[:, j]), pt))
                    rowsj.append(dict(pp=q, real=rc[j], null_med=float(np.median(nc[:, j])), null_95=float(np.percentile(nc[:, j], 95)), p=p,
                                      top30=rt[j], top30_null_med=float(np.median(nt[:, j])), top30_p=pt))
                mean = r["mean"][k]; o = np.argsort(-mean)[:10]
                pr("    best single feature on the thirds %.3f; on noise the best: median %.3f, 95%% %.3f" % (mean.max(), np.median(nb), np.percentile(nb, 95)))
                pr("    top 10: " + ", ".join("%s %.3f" % (names[i], mean[i]) for i in o))
                js["screen"]["%s %s" % (thr, k)] = dict(rows=rowsj, best=float(mean.max()), best_null=[float(np.median(nb)), float(np.percentile(nb, 95))],
                                                        top=[(names[i], float(mean[i])) for i in o])
    f = os.path.join(out, "transfer42.pkl")
    if os.path.exists(f):
        R = pickle.load(open(f, "rb")); js["transfer"] = {}
        for thr in THRS:
            y = w["yt"][thr]; r = R[thr]; te = r["loo_te"]
            pr("\n== (B) models on Skywork's activations, Skywork %s: %d nonrobust / %d robust ==" % (thr, (y[te] == 1).sum(), (y[te] == 0).sum()))
            pr("  model                    LOO AUC [95%%]          | K=2 / K=3 / K=5 (within the test fold, mean over partitions)")
            for k in r["loo"]:
                a = auc_of(r["loo"][k], te, y, src); ci = boot(r["loo"][k], te, y, src); kk = [np.mean([p[k] for p in r["K"][Kn]]) for Kn in KS]
                pr("  %-24s %.3f [%.3f; %.3f] | %s" % (k, a, ci[0], ci[1], " / ".join("%.3f" % v for v in kk)))
                js["transfer"]["%s %s" % (thr, k)] = dict(loo=a, ci=ci.tolist(), K=dict(zip([str(x) for x in KS], kk)))
    json.dump(js, open(os.path.join(out, "sky42.json"), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "screen":
        run_screen(a[2], int(a[3]) if len(a) > 3 else 100, int(a[4]) if len(a) > 4 else 10)
    elif a[1] == "transfer":
        run_transfer(a[2], int(a[3]) if len(a) > 3 else 10)
    elif a[1] == "report":
        report(a[2])
