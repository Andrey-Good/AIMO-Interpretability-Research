"""Exp 44 (Andrey 01.11, evening): Skywork - combinations of its own features by growth levels (Andrey's procedure), with the
selection checked on held-out tasks at two levels. Labels: Skywork org .10 v2 (27 nonrobust / 151 robust; exp 43: the signal is there).
Outer: repeated K-fold over blocks of copies (K = 5, 4 partitions); the test fold is hidden from every choice and every lens.
Inside the outer training part: a stratified quarter is the validation part V; the rest A is the search part.
  levels: on A, the growth of every feature = mean AUC on N_IN inner thirds of A (sign read on the inner 2/3) - 0.5;
          L40 = growth >= +40 pp, L35 = [+35, +40), L30, L25, L20 (same steps);
  search (criterion = mean AUC of the signed unit sum on the inner thirds of A, signs of every inner 2/3):
    1. all combinations of L40 (up to 3) -> the best is the start (none if L40 is empty); all combinations of L35 (pairs) are reported;
    2. for L35, L30, L25, L20 in turn, repeatedly: the gain of every single of the level; pairs of the TOP_M best singles; triples = the
       TOP_P best pairs + one of the TOP_M singles; the best of them is added if the criterion grows by > EPS; else the next level;
  the path (start, then every addition) is checked on V (signs from all of A, AUC of the signed sum on V); the step with the best V
  AUC is kept (the earliest on ties). That set, signs from A, is checked on the outer test fold - with the end of the path (no stop)
  and the start for comparison, and with sum3 of exp 42 (no Skywork labels) and 'chosen + sum3' (equal weights).
AUC on the test folds: same-source pairs inside one test fold, summed over the folds; on Skywork's labels .10 and .20.
usage: sky44.py run <out> [n_jobs]  |  sky44.py loo <out> [n_jobs]  |  sky44.py final <out>  |  sky44.py report <out>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, pickle, time, itertools, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import final41 as F
import olmo32 as P
import check37 as K
import sky42 as S
import sky43 as S3
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
T = "skywork"; THR = "0.10"
LEVELS = (40, 35, 30, 25, 20)
N_IN, TOP_M, TOP_P, EPS, MAX_ADD = 50, 10, 5, 0.002, 6
K_OUT, REP_OUT = 5, 10


# ---------------- the search on part A ----------------
class Search:
    def __init__(self, w, LZ, A, rng):
        c = w["c"]; y = w["yt"][THR]; src, dup = c["src"], c["dup"]; lab = np.flatnonzero(y >= 0)
        self.M, self.ht = w["W"][T][0].astype(np.float32), w["W"][T][1]; nf = len(self.M); G = LZ[(T, THR)]
        self.SG = np.zeros((nf, N_IN), np.float32); acc = np.zeros(nf); self.pairs = []
        for r in range(N_IN):
            Hi, Hbi = S3.third(rng, y, src, lab, dup, A); tr = A & ~Hbi
            z = LZ[(T, THR)].z(tr[None])[:, 0]; z = np.where(np.isfinite(z), z, 0.0); sg = np.sign(z); sg[sg == 0] = 1; self.SG[:, r] = sg
            n1, n0 = (y[Hi] == 1).sum(), (y[Hi] == 0).sum(); aH = 0.5 + G.z(Hi[None])[:, 0] * np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))
            acc += np.where(self.ht, 0.5 + sg * (aH - 0.5), 0.5)
            pi, ni = Q.pairs_of(y, src, Hi); self.pairs.append((pi, ni))
        self.growth = acc / N_IN - 0.5
        self.level = {L: np.flatnonzero(self.ht & (self.growth >= L / 100 - 1e-9) & (self.growth < (L + 5) / 100 - 1e-9 if L < 40 else True)) for L in LEVELS}
        self.n_eval = 0

    def base(self, sel):
        """per inner split: the signed sum of the set"""
        if not sel:
            return np.zeros((N_IN, self.M.shape[1]), np.float32)
        return (self.SG[sel].T[:, :, None] * self.M[sel][None]).sum(1)

    def crit(self, sel, adds):
        """criterion of sel + each tuple of adds -> array (tuples grouped by length, vectorised)"""
        b = self.base(sel); out = np.zeros(len(adds)); self.n_eval += len(adds)
        by = {}
        for j, t in enumerate(adds):
            by.setdefault(len(t), []).append(j)
        for k, js in by.items():
            idx = np.array([adds[j] for j in js], int).reshape(len(js), k)
            for a0 in range(0, len(js), 512):
                ii = idx[a0:a0 + 512]; Mi = self.M[ii]                       # (n, k, tasks)
                for r, (pi, ni) in enumerate(self.pairs):
                    X = b[r][None] + (self.SG[ii, r][:, :, None] * Mi).sum(1)
                    D = X[:, pi] - X[:, ni]; out[np.array(js[a0:a0 + 512])] += ((D > 0) + 0.5 * (D == 0)).mean(1)
        return out / N_IN

    def run(self):
        path = []; L40 = list(self.level[40]); best, cur = [], 0.5
        if L40:
            combos = [c for k in range(1, min(3, len(L40)) + 1) for c in itertools.combinations(L40, k)]
            cr = self.crit([], combos); j = int(np.argmax(cr)); best, cur = list(combos[j]), float(cr[j])
        path.append(dict(set=list(best), crit=cur, how="L40 best combination"))
        L35 = list(self.level[35]); info = {}
        if len(L35) >= 2:
            combos = list(itertools.combinations(L35, 2)); cr = self.crit([], combos); j = int(np.argmax(cr))
            info["L35 best pair alone"] = (list(combos[j]), float(cr[j]))
        for L in LEVELS[1:]:
            for _ in range(MAX_ADD):
                cand = [f for f in self.level[L] if f not in best]
                if not cand:
                    break
                cs = self.crit(best, [(f,) for f in cand]); o = np.argsort(-cs)[:TOP_M]; top = [cand[i] for i in o]
                pairs = list(itertools.combinations(top, 2)); cp = self.crit(best, pairs) if pairs else np.zeros(0)
                op = np.argsort(-cp)[:TOP_P]; triples = [pairs[i] + (f,) for i in op for f in top if f not in pairs[i]]
                ct = self.crit(best, triples) if triples else np.zeros(0)
                opts = [((cand[o[0]],), cs[o[0]], "single")] + ([(pairs[op[0]], cp[op[0]], "pair")] if len(cp) else []) + \
                       ([(triples[int(np.argmax(ct))], ct.max(), "triple")] if len(ct) else [])
                t, v, how = max(opts, key=lambda x: x[1])
                if v <= cur + EPS:
                    break
                best = best + list(t); cur = float(v); path.append(dict(set=list(best), crit=cur, how="L%d %s" % (L, how)))
        return path, info


def signed_sum(w, LZ, mask, sel):
    if not sel:
        return np.zeros(w["W"][T][0].shape[1])
    z = LZ[(T, THR)].z(mask[None])[:, 0]; z = np.where(np.isfinite(z), z, 0.0); sg = np.sign(z); sg[sg == 0] = 1
    M = w["W"][T][0]; return (M[sel] * sg[sel, None]).sum(0) / np.sqrt(len(sel))


def auc_on(score, H, y, src):
    n_, d_ = K.pairs_auc(score, np.flatnonzero(H & (y >= 0)), y, src); return n_, d_


def outer_job(w, LZ, test_blocks, seed):
    c = w["c"]; y = w["yt"][THR]; src, dup = c["src"], c["dup"]; lab = np.flatnonzero(y >= 0); rng = np.random.default_rng(seed)
    hid = np.isin(dup, test_blocks); TR = ~hid
    trl = np.zeros(len(y), bool); trl[lab] = True; trl &= TR
    V, Vb = S3.third(np.random.default_rng(seed + 7), y, src, lab, dup, trl)          # a third of the training part ...
    Vm = np.zeros(len(y), bool); Vm[np.flatnonzero(V)[:int(round(0.75 * V.sum()))]] = True; Vb = P.block(Vm, dup) & TR   # ... cut to a quarter
    A = TR & ~Vb
    s = Search(w, LZ, A, rng); path, info = s.run()
    vs = [auc_on(signed_sum(w, LZ, A, p["set"]), Vm, y, src) for p in path]; va = [a / d if d else 0.5 for a, d in vs]
    k = int(np.argmax(va)); chosen = path[k]["set"]
    sc = {"chosen": signed_sum(w, LZ, A, chosen), "end of path": signed_sum(w, LZ, A, path[-1]["set"]), "start": signed_sum(w, LZ, A, path[0]["set"])}
    m = S.models(w, LZ, hid); lab_ = w["lab"]; zl = lambda v: (v - v[lab_].mean()) / (v[lab_].std() + 1e-9)
    sc["sum3"] = m["sum3"]; sc["L3 .20"] = m["L3 .20"]; sc["T20 own .10"] = None
    z = LZ[(T, THR)].z(TR[None])[:, 0]; z = np.where(np.isfinite(z), z, 0.0); sg = np.sign(z); sg[sg == 0] = 1
    top = P.top_list(np.abs(z), w["W"][T][1], c["cgrp"], 20); sc["T20 own .10"] = (w["W"][T][0][top] * sg[top, None]).sum(0) / np.sqrt(20)
    sc["chosen + sum3"] = zl(sc["chosen"]) + zl(sc["sum3"]) if chosen else sc["sum3"]
    res = {}
    for thr in ("0.10", "0.20"):
        yy = w["yt"][thr]; res[thr] = {k_: auc_on(v, hid, yy, src) for k_, v in sc.items()}
    lab_ = w["lab"]; te = np.flatnonzero(hid)            # z of the test tasks (label-free standardisation), for leave-one-out
    res["z"] = {k_: ((v - v[lab_].mean()) / (v[lab_].std() + 1e-9))[te] for k_, v in sc.items()}; res["te"] = te
    return dict(path=[dict(p, val=float(v)) for p, v in zip(path, va)], chosen_step=k, chosen=chosen, info=info, auc=res,
                levels={L: len(s.level[L]) for L in LEVELS}, n_eval=s.n_eval)


def run(out, n_jobs=10):
    t0 = time.time(); w = F.world(T); LZ = Q.build_lenses(w); jobs = []
    for rep in range(REP_OUT):
        fold = S.partition(w, THR, K_OUT, 100 + rep)
        for f in range(K_OUT):
            jobs.append((rep, f, [b for b, x in fold.items() if x == f]))
    R = Parallel(n_jobs=n_jobs)(delayed(outer_job)(w, LZ, tb, 44000 + 10 * rep + f) for rep, f, tb in jobs)
    pickle.dump(dict(jobs=[(r, f) for r, f, _ in jobs], res=R), open(os.path.join(out, "outer44.pkl"), "wb"))
    print("outer %d runs %.0fs" % (len(R), time.time() - t0), flush=True)


def run_loo(out, n_jobs=10):
    t0 = time.time(); w = F.world(T); LZ = Q.build_lenses(w); y = w["yt"][THR]; dup = w["c"]["dup"]
    blocks = [int(b) for b in np.unique(dup[y >= 0])]
    R = Parallel(n_jobs=n_jobs)(delayed(outer_job)(w, LZ, [b], 45000 + b) for b in blocks)
    pickle.dump(dict(blocks=blocks, res=R), open(os.path.join(out, "loo44.pkl"), "wb"))
    print("leave-one-out %d blocks %.0fs" % (len(R), time.time() - t0), flush=True)


def final(out):
    """the procedure on all labelled tasks (V = a quarter of them) -> the set for a model"""
    w = F.world(T); LZ = Q.build_lenses(w); r = outer_job(w, LZ, [], 44999)
    names = w["c"]["names"]; r["names"] = [names[i] for i in r["chosen"]]
    pickle.dump(r, open(os.path.join(out, "final44.pkl"), "wb"))
    print("final: levels %s; chosen step %d of %d; %s" % (r["levels"], r["chosen_step"], len(r["path"]) - 1, r["names"]))


def report(out):
    w = F.world(T); names = w["c"]["names"]; D = pickle.load(open(os.path.join(out, "outer44.pkl"), "rb")); R = D["res"]
    log = open(os.path.join(out, "sky44.log"), "w", encoding="utf-8"); js = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    pr("Exp 44: %d outer runs (K = %d x %d), labels of the search .10; levels on part A (features): %s" % (
        len(R), K_OUT, REP_OUT, {L: float(np.mean([r["levels"][L] for r in R])) for L in LEVELS}))
    pr("path: mean criterion on A / AUC on V by step (runs that reached the step)")
    mx = max(len(r["path"]) for r in R)
    for k in range(mx):
        rr = [r["path"][k] for r in R if len(r["path"]) > k]
        pr("  step %d (%2d runs): criterion %.3f, V %.3f, set size %.1f; %s" % (k, len(rr), np.mean([p["crit"] for p in rr]), np.mean([p["val"] for p in rr]),
           np.mean([len(p["set"]) for p in rr]), dict(__import__("collections").Counter(p["how"] for p in rr).most_common(3))))
    pr("chosen step: %s; chosen set size %.1f" % (dict(__import__("collections").Counter(r["chosen_step"] for r in R)), np.mean([len(r["chosen"]) for r in R])))
    for thr in ("0.10", "0.20"):
        pr("\nouter test folds, Skywork labels %s: AUC (pairs inside a test fold, summed over the K folds), mean over %d partitions [min; max]" % (thr, REP_OUT))
        keys = list(R[0]["auc"][thr]); A = {}
        for k_ in keys:
            per = []
            for rep in range(REP_OUT):
                nd = np.array([R[i]["auc"][thr][k_] for i, (r_, f_) in enumerate(D["jobs"]) if r_ == rep]); per.append(nd[:, 0].sum() / nd[:, 1].sum())
            A[k_] = per; pr("  %-14s %.3f [%.3f; %.3f]" % (k_, np.mean(per), min(per), max(per)))
        for a_, b_ in (("chosen", "sum3"), ("chosen", "T20 own .10"), ("chosen + sum3", "sum3"), ("chosen", "end of path")):
            d = np.array(A[a_]) - np.array(A[b_]); pr("  %-14s - %-12s %+.3f (better in %d/%d)" % (a_, b_, d.mean(), (d > 0).sum(), len(d)))
        js[thr] = {k_: v for k_, v in A.items()}
    from collections import Counter
    pr("\nfeatures most often chosen: " + ", ".join("%s %d" % (names[f], c) for f, c in Counter(f for r in R for f in r["chosen"]).most_common(15)))
    f = os.path.join(out, "loo44.pkl")
    if os.path.exists(f):
        L = pickle.load(open(f, "rb"))["res"]; src = w["c"]["src"]
        for thr in ("0.10", "0.20"):
            y = w["yt"][thr]; te = np.concatenate([r["auc"]["te"] for r in L]); ok = y[te] >= 0
            pr("\nleave-one-block-out (%d blocks), Skywork labels %s: pooled AUC of the z scores [95%%]" % (len(L), thr))
            for k_ in L[0]["auc"]["z"]:
                z = np.concatenate([r["auc"]["z"][k_] for r in L]); idx = te[ok]; zz = z[ok]
                a = S.auc_of(zz, idx, y, src); ci = S.boot(zz, idx, y, src); pr("  %-14s %.3f [%.3f; %.3f]" % (k_, a, ci[0], ci[1]))
                js.setdefault("loo " + thr, {})[k_] = [a] + ci.tolist()
    f = os.path.join(out, "final44.pkl")
    if os.path.exists(f):
        r = pickle.load(open(f, "rb")); pr("\nfinal (all tasks): levels %s; path:" % r["levels"])
        for k, p in enumerate(r["path"]):
            pr("  step %d %-16s criterion %.3f V %.3f  %s" % (k, p["how"], p["crit"], p["val"], [names[i] for i in p["set"]]))
        pr("  chosen step %d: %s" % (r["chosen_step"], r["names"]))
    json.dump(js, open(os.path.join(out, "sky44.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[2], int(a[3]) if len(a) > 3 else 10)
    elif a[1] == "loo":
        run_loo(a[2], int(a[3]) if len(a) > 3 else 10)
    elif a[1] == "final":
        final(a[2])
    elif a[1] == "report":
        report(a[2])
