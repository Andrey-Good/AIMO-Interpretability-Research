"""Exp 32, part 'loo': leave-one-block-out. Each labelled Olmo task t (12 nonrobust + 120 robust) is scored by a model built
without t and its copies (dup blocks of olmo32) for ALL four models' labels, so every prediction uses 11-12 Olmo-nonrobust tasks
(8 in the 2/3 : 1/3 splits) and the test is all 132 tasks at once. Everything that looks at labels - ranking, signs, weights -
is redone inside every fold.
Lenses as olmo32: O - Olmo labels of the other labelled tasks; X - DeepSeek / Qwen / Skywork organizer .20 labels of every other
task (Olmo labels unused); M - Stouffer of both. Candidates: olmo32 (6718) plus the 21 problem / answer features of text32.
Learners on the lens's top k (one per near-copy group):
  sum   - signed unit-weighted sum of Olmo normal scores, k = 1, 3, 5, 10, 20, 50, 100, 200;
  zsum  - the same weighted by |z| of the lens;
  lr    - pooled logistic regression (C = 0.1, balanced) on the other tasks' rows of all four models (Olmo rows only for O / M),
          k = 10, 20, 50, 100 (part 'lr', slower);
  combos- the two halves of the signal together: standardised O-sum of the top 3 (or 5) plus X- or M-sum of the top 50 (or 100).
Scores -> AUC over pairs from the same source; LL: 1-D logistic calibration fitted on the other 131 tasks' scores (natural class
balance), against the constant, in %. Null: Olmo labels permuted inside source, the whole fold loop re-run (X-lens scores do not
depend on Olmo labels, only the test labels change).
usage: loo32.py <out_dir> sum [n_null] [n_jobs]
       loo32.py <out_dir> lr [n_null] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import olmo31 as O
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
KS_SUM = (1, 3, 5, 10, 20, 50, 100, 200)
KS_LR = (10, 20, 50, 100)
LENSES = ("O", "X", "M")


def text_rows(out, ids, model):
    R = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(out, "text32_%s.csv" % model), encoding="utf-8"))}
    keys = [k for k in next(iter(R.values())) if k != "task_id"]
    M = np.array([[float(R[i][k]) if i in R and R[i][k] not in ("", "nan") else np.nan for i in ids] for k in keys])
    return keys, M


def setup(out):
    d = P.prepare(); Mo, have = P.candidates(d["Rraw"], d["groups"]); others = P.other_rows(d)
    keys, To = text_rows(out, d["ids"], "olmo")
    Tz = np.nan_to_num(np.vstack([O.nscore(v) for v in To])).astype(np.float32)
    names = d["names"] + ["T: " + k for k in keys]; cgrp = np.r_[d["cgrp"], d["cgrp"].max() + 1 + np.arange(len(keys))]
    Mo = np.vstack([Mo, Tz]); have = np.r_[have, np.isfinite(To).mean(1) >= 0.5]
    oth = {}
    for m in P.OTHERS:
        Mm, hm, yo = others[m]; _, Tm = text_rows(out, d["ids"], m)
        oth[m] = (np.vstack([Mm, np.nan_to_num(np.vstack([O.nscore(v) for v in Tm])).astype(np.float32)]), np.r_[hm, np.isfinite(Tm).mean(1) >= 0.5], yo)
    return d, Mo, have, oth, names, cgrp


def z_auc(M, idx, yv, sv):
    a = P.auc_src(M, idx, yv, sv); return (a - 0.5) / P.se_auc((yv == 1).sum(), (yv == 0).sum())


def fold_x(oth, src, dup, t):
    """the other models' Stouffer z without the block of task t"""
    tr = dup != dup[t]; zs, n = 0.0, 0
    for m in P.OTHERS:
        Mm, hm, yo = oth[m]; T = np.flatnonzero((yo >= 0) & tr)
        z = np.where(hm, z_auc(Mm, T, yo[T], src[T]), np.nan); ok = np.isfinite(z); zs = zs + np.where(ok, z, 0); n = n + ok
    return np.where(n > 0, zs / np.sqrt(np.maximum(n, 1)), 0.0), n


def fold_o(Mo, y, src, dup, t):
    lab = (y >= 0) & (dup != dup[t]); I = np.flatnonzero(lab)
    return z_auc(Mo, I, y[I], src[I])


def lens_z(zO, zX, nX, have):
    out = {"O": (zO, have), "X": (zX, have & (nX >= 2)), "M": ((zX * np.sqrt(np.maximum(nX, 1)) + zO) / np.sqrt(nX + 1), have)}
    return out


def score_sum(Mo, cgrp, z, elig, t):
    top = P.top_list(np.abs(z), elig, cgrp, max(KS_SUM)); s = np.sign(z[top]); s[s == 0] = 1
    v = Mo[top, t] * s; w = np.abs(z[top])
    return np.array([v[:k].sum() / np.sqrt(k) for k in KS_SUM]), np.array([(v[:k] * w[:k]).sum() / np.sqrt((w[:k] ** 2).sum()) for k in KS_SUM]), top[:20]


def loo_sum(Mo, have, cgrp, y, src, dup, ZX):
    """ZX: list over labelled tasks of (zX, nX) (label-free for Olmo) -> scores (lens, learner, k, task)"""
    lab = np.flatnonzero(y >= 0); S = np.full((len(LENSES), 2, len(KS_SUM), len(y)), np.nan); tops = {L: [] for L in LENSES}
    for j, t in enumerate(lab):
        zO = fold_o(Mo, y, src, dup, t); zX, nX = ZX[j]
        for li, (L, (z, el)) in enumerate(lens_z(zO, zX, nX, have).items()):
            a, b, tp = score_sum(Mo, cgrp, z, el, t); S[li, 0, :, t] = a; S[li, 1, :, t] = b; tops[L].append(tp)
    return S, tops


def metrics(S, y, src):
    """S (..., tasks) LOO scores -> AUC (same source pairs) and LL gain % (LOO 1-D calibration)"""
    lab = np.flatnonzero(y >= 0); yl = y[lab]; sl = src[lab]; flat = S.reshape(-1, S.shape[-1])[:, lab]
    a = P.auc_src(flat, np.arange(len(lab)), yl, sl)
    Zs = (flat - flat.mean(1, keepdims=True)) / (flat.std(1, keepdims=True) + 1e-9); ll = np.zeros(len(flat)); llc = 0.0
    for i in range(len(lab)):
        tr = np.ones(len(lab), bool); tr[i] = False
        g, c = O.ll_one(Zs[:, tr], yl[tr].astype(float), Zs[:, [i]], yl[[i]].astype(float)); ll += g; llc += c
    return a.reshape(S.shape[:-1]), (100 * ll / llc).reshape(S.shape[:-1])


COMBOS = (("O", 3, "X", 50), ("O", 3, "M", 50), ("O", 5, "X", 50), ("O", 3, "X", 100))


def with_combos(S):
    """S (lens, learner, k, tasks) -> rows: every (lens, learner, k) plus the sums of two standardised scores of COMBOS (unit sums)"""
    rows = list(S.reshape(-1, S.shape[-1]))
    for la, ka, lb, kb in COMBOS:
        a, b = S[LENSES.index(la), 0, KS_SUM.index(ka)], S[LENSES.index(lb), 0, KS_SUM.index(kb)]
        z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
        rows.append((z(a) + z(b)) / np.sqrt(2))
    return np.array(rows)


def null_sum(Mo, have, cgrp, y, src, dup, ZX, k):
    yp = P.permute_src(np.random.default_rng(90000 + k), y, src)
    S, _ = loo_sum(Mo, have, cgrp, yp, src, dup, ZX)
    return metrics(with_combos(S), yp, src)


def lr_fold(Mo, oth, cgrp, y, src, dup, t, z, el, with_olmo):
    top = P.top_list(np.abs(z), el, cgrp, max(KS_LR)); out = []
    tr = dup != dup[t]
    for k in KS_LR:
        tp = top[:k]; X, Y = [], []
        if with_olmo:
            I = np.flatnonzero((y >= 0) & tr); X.append(Mo[tp].T[I]); Y.append(y[I])
        for m in P.OTHERS:
            Mm, hm, yo = oth[m]; T = np.flatnonzero((yo >= 0) & tr); X.append(Mm[tp].T[T]); Y.append(yo[T])
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(np.vstack(X), np.concatenate(Y))
        out.append(float(lr.decision_function(Mo[tp, t][None])[0]))
    return out


def loo_lr(Mo, have, oth, cgrp, y, src, dup, ZX):
    lab = np.flatnonzero(y >= 0); S = np.full((len(LENSES), len(KS_LR), len(y)), np.nan)
    for j, t in enumerate(lab):
        zO = fold_o(Mo, y, src, dup, t); zX, nX = ZX[j]
        for li, (L, (z, el)) in enumerate(lens_z(zO, zX, nX, have).items()):
            S[li, :, t] = lr_fold(Mo, oth, cgrp, y, src, dup, t, z, el, L != "X")
    return S


def null_lr(Mo, have, oth, cgrp, y, src, dup, ZX, k):
    yp = P.permute_src(np.random.default_rng(90000 + k), y, src)
    return metrics(loo_lr(Mo, have, oth, cgrp, yp, src, dup, ZX), yp, src)


def run(out, part, n_null=200, n_jobs=2):
    t0 = time.time(); d, Mo, have, oth, names, cgrp = setup(out); y, src, dup = d["y"], d["src"], d["dup"]
    lab = np.flatnonzero(y >= 0)
    ZX = Parallel(n_jobs=n_jobs)(delayed(fold_x)(oth, src, dup, t) for t in lab)
    print("setup %.0fs, %d candidates (%d new text)" % (time.time() - t0, len(Mo), len(names) - len(d["names"])), flush=True)
    res = {}
    if part == "sum":
        S, tops = loo_sum(Mo, have, cgrp, y, src, dup, ZX); A, LL = metrics(with_combos(S), y, src)
        labels = ["%s %s k=%d" % (L, b, k) for L in LENSES for b in ("sum", "zsum") for k in KS_SUM] + ["%s%d + %s%d" % c for c in COMBOS]
        print("real %.0fs" % (time.time() - t0), flush=True)
        NL = Parallel(n_jobs=n_jobs)(delayed(null_sum)(Mo, have, cgrp, y, src, dup, ZX, k) for k in range(n_null))
        NA = np.array([n[0] for n in NL]); NLL = np.array([n[1] for n in NL])
        for j, lb in enumerate(labels):
            a, l = A[j], LL[j]; na, nl = NA[:, j], NLL[:, j]
            res[lb] = dict(auc=float(a), ll=float(l), null_auc=[float(np.median(na)), float(np.percentile(na, 95))],
                           p_auc=float((1 + (na >= a).sum()) / (1 + len(na))), null_ll=[float(np.median(nl)), float(np.percentile(nl, 95))],
                           p_ll=float((1 + (nl >= l).sum()) / (1 + len(nl))))
            r = res[lb]
            print("%-18s AUC %.3f (null %.3f / 95%% %.3f, p %.3f) | LL %+5.1f%% (null %+.1f%% / %+.1f%%, p %.3f)" % (
                lb, a, *r["null_auc"], r["p_auc"], l, *r["null_ll"], r["p_ll"]), flush=True)
        from collections import Counter
        res["top_freq"] = {L: Counter(names[i] for tp in tops[L] for i in tp[:10]).most_common(25) for L in LENSES}
        for L in LENSES:
            print(L, "most often in the fold's top 10:", res["top_freq"][L][:12], flush=True)
        np.savez_compressed(os.path.join(out, "loo32_sum.npz"), S=S, y=y, src=src)
    else:
        S = loo_lr(Mo, have, oth, cgrp, y, src, dup, ZX); A, LL = metrics(S, y, src)
        print("real %.0fs" % (time.time() - t0), flush=True)
        for li, L in enumerate(LENSES):
            for ki, k in enumerate(KS_LR):
                print("%s lr k=%-3d AUC %.3f | LL %+5.1f%%" % (L, k, A[li, ki], LL[li, ki]), flush=True)
        NL = Parallel(n_jobs=n_jobs)(delayed(null_lr)(Mo, have, oth, cgrp, y, src, dup, ZX, k) for k in range(n_null))
        NA = np.array([n[0] for n in NL]); NLL = np.array([n[1] for n in NL])
        for li, L in enumerate(LENSES):
            for ki, k in enumerate(KS_LR):
                a, l = A[li, ki], LL[li, ki]; na, nl = NA[:, li, ki], NLL[:, li, ki]
                res["%s_lr_k%d" % (L, k)] = dict(auc=float(a), ll=float(l), null_auc=[float(np.median(na)), float(np.percentile(na, 95))],
                                                 p_auc=float((1 + (na >= a).sum()) / (1 + len(na))), null_ll=[float(np.median(nl)), float(np.percentile(nl, 95))],
                                                 p_ll=float((1 + (nl >= l).sum()) / (1 + len(nl))))
                r = res["%s_lr_k%d" % (L, k)]
                print("%s lr k=%-3d AUC %.3f (null %.3f / 95%% %.3f, p %.3f) | LL %+5.1f%% (null %+.1f%% / %+.1f%%, p %.3f)" % (
                    L, k, a, *r["null_auc"], r["p_auc"], l, *r["null_ll"], r["p_ll"]), flush=True)
        np.savez_compressed(os.path.join(out, "loo32_lr.npz"), S=S, y=y, src=src)
    json.dump(res, open(os.path.join(out, "loo32_%s.json" % part), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("done %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200, int(sys.argv[4]) if len(sys.argv) > 4 else 2)
