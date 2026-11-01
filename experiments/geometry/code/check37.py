"""Exps 37-40, the 01.11 corrections: repeated K-fold over blocks of copies for the decisive comparisons (next to leave-one-out and the
thirds). K = 5 and 10, 8 random partitions each, blocks of the target's labelled tasks assigned to folds stratified by (label, source); the
fold's tasks and their copies hidden from every network, the whole pipeline refitted (search37.fold). Two AUCs per partition:
  within  - over the same-source nonrobust/robust pairs that lie in the same test fold (every pair scored by one model), summed over folds;
  pooled  - over all pairs, each score standardised in its fold (z over the labelled tasks, label-free), as leave-one-out does.
Reported: the mean over the 8 partitions and the paired difference to the reference (mean, min..max over the partitions).
usage: check37.py kfold <net> <out> [n_jobs]"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
from joblib import Parallel, delayed

PIPES = {"olmo": ["cur final", "cur final .10", "fix all .20", "A all .20 + L4 .20", "Ai all .20 + L4 .20", "R4 10", "L4 .20"],
         "skywork": ["L3 .20", "R4 10", "srclen z", "Ai own .10c20"],
         "qwen": ["cur Qwen .20 z", "T3 own .10 + A all .20", "T3 own .10 + Ai all .20", "R4 10"],
         "deepseek": ["cur DeepSeek ours z", "cur DeepSeek .20 z", "T10 own .20", "cur DeepSeek .20 + R4 10", "R4 10"]}
REF = {"olmo": "cur final .10", "skywork": "L3 .20", "qwen": "cur Qwen .20 z", "deepseek": "cur DeepSeek ours z"}
KS, NREP = (5, 10), 8


def partition(w, K, rep):
    y = w["yt"]["0.20"]; src, dup = w["c"]["src"], w["c"]["dup"]; blocks = Q.blocks_of(w); rng = np.random.default_rng(1000 * K + rep)
    by = {b: (int(y[(dup == b) & (y >= 0)].max()), int(src[dup == b][0])) for b in blocks}; fold = {}
    for key in sorted(set(by.values())):
        bb = list(rng.permutation([b for b in blocks if by[b] == key])); off = int(rng.integers(K))
        for j, b in enumerate(bb):
            fold[b] = (j + off) % K
    return fold


def job(w, LZ, K, rep, k, pipes):
    fold = partition(w, K, rep); tb = [b for b, f in fold.items() if f == k]; hid = np.isin(w["c"]["dup"], tb)
    r, _ = Q.fold(w, LZ, hid, pipes, 41000 + 97 * K + 7 * rep + k, keep_info=False)
    return K, rep, k, {p: v.astype(float) for p, v in r.items()}, hid


def pairs_auc(sc, idx, y, src):
    num = den = 0.0
    for g in (0, 1):
        pos = idx[(y[idx] == 1) & (src[idx] == g)]; neg = idx[(y[idx] == 0) & (src[idx] == g)]
        if len(pos) and len(neg):
            a, b = sc[pos][:, None], sc[neg][None, :]; num += (a > b).sum() + 0.5 * (a == b).sum(); den += len(pos) * len(neg)
    return num, den


def run_kfold(t, out, n_jobs=10):
    t0 = time.time(); w = Q.world(t); LZ = Q.build_lenses(w); pipes = PIPES[t]; y = w["yt"]["0.20"]; src = w["c"]["src"]; lab = w["lab"]
    R = Parallel(n_jobs=n_jobs)(delayed(job)(w, LZ, K, rep, k, pipes) for K in KS for rep in range(NREP) for k in range(K))
    res = {"pipes": pipes, "ref": REF[t], "K": {}}
    for K in KS:
        A = {p: {"within": [], "pooled": []} for p in pipes}
        for rep in range(NREP):
            parts = [x for x in R if x[0] == K and x[1] == rep]; zfull = {p: np.full(len(y), np.nan) for p in pipes}; nd = {p: [0.0, 0.0] for p in pipes}
            for _, _, k, r, hid in parts:
                te = np.flatnonzero(hid & (y >= 0))
                for p in pipes:
                    s = r[p]; z = (s - s[lab].mean()) / (s[lab].std() + 1e-9); zfull[p][te] = z[te]
                    a, b = pairs_auc(s, te, y, src); nd[p][0] += a; nd[p][1] += b
            for p in pipes:
                A[p]["within"].append(nd[p][0] / nd[p][1]); n_, d_ = pairs_auc(zfull[p], lab, y, src); A[p]["pooled"].append(n_ / d_)
        res["K"][K] = A
    log = open(os.path.join(out, "kfold_%s.log" % t), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    pr("%s: repeated K-fold over blocks, %d partitions per K; AUC within the test fold / pooled (z in the fold); d = paired difference to %s "
       "(mean, min..max over the partitions); %.0fs" % (t, NREP, REF[t], time.time() - t0))
    for K in KS:
        A = res["K"][K]
        for p in pipes:
            dw = np.array(A[p]["within"]) - np.array(A[REF[t]]["within"]); dp = np.array(A[p]["pooled"]) - np.array(A[REF[t]]["pooled"])
            pr("  K=%-2d %-26s within %.3f (d %+.3f, %+.3f..%+.3f) | pooled %.3f (d %+.3f, %+.3f..%+.3f)" % (
                K, p, np.mean(A[p]["within"]), dw.mean(), dw.min(), dw.max(), np.mean(A[p]["pooled"]), dp.mean(), dp.min(), dp.max()))
    json.dump(res, open(os.path.join(out, "kfold_%s.json" % t), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "kfold":
        run_kfold(a[2], a[3], int(a[4]) if len(a) > 4 else 10)
