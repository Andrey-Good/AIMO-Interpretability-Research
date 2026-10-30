"""Exp 33, addendum 2 (Andrey 30.10): is the gain of the Olmo model at 12-25 principal components of L a pattern or noise?
The leave-one-out folds of pca33: L on the first m components inside T + P + L + 1/2 coh + 1/2 far, m = 1 ... 50, against the
current model (L on the 50 inputs).
  tasks    the AUC difference split exactly over the 12 nonrobust tasks (AUC counts pairs of a nonrobust and a robust task of the
           same source, 1152 pairs): how many robust tasks each nonrobust one passes or falls behind; false alarms at 6 ... 12 of
           the 12 caught, not only at 9, and which nonrobust task sets the threshold at 9;
  curve    paired bootstrap of the tasks (2000, as pca33): correlation of the differences at different m, how many independent
           points the curve holds, the mean difference over the range; null curves - every task's two scores (with m components
           and now) swapped at random, the same swaps for every m (2000), what the curve looks like when m does not matter: how
           often such a curve is above zero at 12 ... 25 as often as the observed one, has as long a run above zero anywhere, or
           averages at least the observed gain there; the same for false alarms at 10 ... 25. (The bootstrap differences minus
           the observed ones are no null for false alarms: one task makes their difference, and a resample without it has none.)
  honest   nested leave-one-out: for every task the chart is redrawn by leave-one-out over the other 131 tasks (both tasks and their
           copies hidden in every inner fold), m is chosen from it by a rule, and the task is scored with that m. The leave-one-out
           of these scores is what choosing m from the chart gives on a task the chart has not seen.
usage: bump33.py <out_dir> [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools, json, time, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import cross33 as X
import pca33 as Q
from joblib import Parallel, delayed

MS = np.array(Q.MS)
N_BOOT = 2000
RA, RF = (12, 25), (10, 25)        # where the chart shows the AUC above zero and fewer false alarms
RULES = ("best AUC", "best AUC, smoothed +-3", "fewest false alarms, smoothed +-3", "both: rank sum", "smallest m within 0.005 of the best")
SHOW = (10, 12, 15, 20, 22, 25, 30, 40)


def curve(fo):
    return np.array([fo["final + PCA %d" % m] for m in MS])


def pair_job(w, i, j):
    dup = w["c"]["dup"]; r, _ = Q.fold(w, (dup == dup[i]) | (dup == dup[j]), np.array([i, j])); return curve(r)


def smooth(v, h=3):
    return np.array([v[max(0, k - h):k + h + 1].mean() for k in range(len(v))])


def fa_at(s, y, k):
    pos = np.sort(s[y == 1])[::-1]; return int((s[y == 0] >= pos[k - 1]).sum())


def choose(S, y, src, idx):
    """S (50, tasks) leave-one-out scores of the chart's tasks idx -> m chosen by every rule"""
    A = P.auc_src(S, idx, y[idx], src[idx]); F = np.array([X.fa70(s[idx], y[idx]) for s in S], float); As, Fs = smooth(A), smooth(F)
    rk = np.argsort(np.argsort(-As)) + np.argsort(np.argsort(Fs))
    return dict(zip(RULES, (MS[np.argmax(A)], MS[np.argmax(As)], MS[np.lexsort((-As, Fs))[0]], MS[np.lexsort((-As, rk))[0]],
                            MS[np.flatnonzero(As >= As.max() - 0.005)[0]])))


def longest(v):
    best = cur = 0
    for x in v:
        cur = cur + 1 if x else 0; best = max(best, cur)
    return best


def run(out, n_jobs=8):
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; y = w["yt"]["0.20"]; src, dup, ids = c["src"], c["dup"], c["ids"]; lab = w["lab"]
    n = len(y); log = open(os.path.join(out, "bump33.log"), "w", encoding="utf-8"); res = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    LO = Parallel(n_jobs=n_jobs)(delayed(Q.fold)(w, dup == dup[i], np.array([i])) for i in lab)
    S = np.full((50, n), np.nan); S[:, lab] = np.array([curve(r[0])[:, 0] for r in LO]).T
    R = np.full(n, np.nan); R[lab] = [r[0]["final + L 50 inputs"][0] for r in LO]
    Sl = np.vstack([S, R[None]]); A = P.auc_src(Sl[:, lab], np.arange(len(lab)), y[lab], src[lab]); dA = A[:50] - A[50]
    F = np.array([X.fa70(s[lab], y[lab]) for s in Sl]); dF = F[:50] - F[50]
    pr("leave-one-out done %.0fs; now: AUC %.3f, false alarms at 9 of 12: %d" % (time.time() - t0, A[50], F[50]))

    # tasks
    pos = lab[y[lab] == 1]; neg = {g: lab[(y[lab] == 0) & (src[lab] == g)] for g in (0, 1)}
    passed = lambda s: np.array([(s[p] > s[neg[src[p]]]).sum() + 0.5 * (s[p] == s[neg[src[p]]]).sum() for p in pos])
    den = sum(len(neg[src[p]]) for p in pos); G = np.array([passed(S[k]) for k in range(50)]) - passed(R)
    assert np.allclose(G.sum(1) / den, dA)
    rk0 = {p: 1 + int((R[lab] > R[p]).sum()) for p in pos}
    pr("\n== the AUC difference by nonrobust task: robust tasks of its source it passes (+) or falls behind (-) against now; %d pairs ==" % den)
    pr("%-34s %4s %5s | %s" % ("nonrobust task", "src", "rank", " ".join("m=%-3d" % m for m in SHOW)))
    for q, p in sorted(enumerate(pos), key=lambda t: rk0[t[1]]):
        pr("%-34s %4d %5d | %s" % (ids[p][:34], src[p], rk0[p], " ".join("%+5.1f" % G[m - 1, q] for m in SHOW)))
    pr("%-34s %4s %5s | %s" % ("sum = dAUC x %d" % den, "", "", " ".join("%+5.1f" % G[m - 1].sum() for m in SHOW)))
    pr("%-34s %4s %5s | %s" % ("dAUC", "", "", " ".join("%+.3f" % dA[m - 1] for m in SHOW)))
    top1 = np.abs(G[RA[0] - 1:RA[1]]).max(1) / np.maximum(np.abs(G[RA[0] - 1:RA[1]]).sum(1), 1e-9)
    pr("at m = %d ... %d the largest single nonrobust task makes %.0f%% ... %.0f%% of the |changes|" % (*RA, 100 * top1.min(), 100 * top1.max()))
    res["tasks"] = dict(ids=[ids[p] for p in pos], gain=G.tolist(), den=den, rank_now=[rk0[p] for p in pos])
    FK = np.array([[fa_at(s[lab], y[lab], k) for k in range(6, 13)] for s in Sl]); dFK = FK[:50] - FK[50]
    pr("\nfalse alarms of 120 at k of 12 nonrobust caught, against now (now: %s)" % ", ".join("%d of 12: %d" % (k, v) for k, v in zip(range(6, 13), FK[50])))
    pr("%4s | %s" % ("m", " ".join("%5d" % k for k in range(6, 13))))
    for m in SHOW:
        pr("%4d | %s" % (m, " ".join("%+5d" % v for v in dFK[m - 1])))
    thr = lambda s: pos[np.argsort(-s[pos])[8]]
    pr("the 9th nonrobust task (sets the threshold at 9 of 12): now %s; at m = %s: %s" % (ids[thr(R)], ", ".join(map(str, SHOW)),
                                                                                         ", ".join(ids[thr(S[m - 1])] for m in SHOW)))
    res["fa_levels"] = dict(k=list(range(6, 13)), now=FK[50].tolist(), diff=dFK.tolist())

    # curve: bootstrap correlations; null curves by swapping the two scores of every task at random
    yp, yn = np.flatnonzero(y == 1), np.flatnonzero(y == 0); rng = np.random.default_rng(33)
    B = [np.r_[rng.choice(yp, len(yp)), rng.choice(yn, len(yn))] for _ in range(N_BOOT)]
    DA = np.array([(lambda a: a[:50] - a[50])(P.auc_src(Sl, b, y[b], src[b])) for b in B])
    DF = np.array([(lambda f: f[:50] - f[50])(np.array([X.fa70(s[b], y[b]) for s in Sl])) for b in B])
    a0, a1, f0, f1 = RA[0] - 1, RA[1], RF[0] - 1, RF[1]
    pr("\n== the curve: %d paired bootstrap resamples of the tasks ==" % N_BOOT)
    for nm, D in (("AUC", DA), ("false alarms", DF)):
        Cm = np.corrcoef(D[:, 11:45].T); ev = np.clip(np.linalg.eigvalsh(np.nan_to_num(Cm)), 0, None)
        pr("%s: correlation of the differences at m = 15 and 16 %.2f, 15 and 20 %.2f, 15 and 25 %.2f, 15 and 35 %.2f, 15 and 45 %.2f; "
           "m = 12 ... 45 hold %.1f independent points of 34" % (nm, *(np.corrcoef(D[:, 14], D[:, k - 1])[0, 1] for k in (16, 20, 25, 35, 45)),
                                                               ev.sum() ** 2 / (ev ** 2).sum()))
    ci = lambda v: "%+.4f [%+.4f; %+.4f]" % (v.mean(), *np.percentile(v, [2.5, 97.5]))
    pr("mean difference over the range, 95%% bootstrap: AUC at %d ... %d %s; false alarms at %d ... %d %+.2f [%+.1f; %+.1f]" % (
        *RA, ci(DA[:, a0:a1].mean(1)), *RF, DF[:, f0:f1].mean(1).mean(), *np.percentile(DF[:, f0:f1].mean(1), [2.5, 97.5])))
    rs = np.random.default_rng(34); NA, NF = np.zeros((N_BOOT, 50)), np.zeros((N_BOOT, 50))
    for t in range(N_BOOT):
        sw = rs.random(n) < 0.5; Sw = np.vstack([np.where(sw, R, S), np.where(sw, S, R)])
        a = P.auc_src(Sw[:, lab], np.arange(len(lab)), y[lab], src[lab]); NA[t] = a[:50] - a[50:]
        f = np.array([X.fa70(s[lab], y[lab]) for s in Sw]); NF[t] = f[:50] - f[50:]
    na, nf = (dA[a0:a1] > 0).sum(), (dF[f0:f1] < 0).sum(); la, lf = longest(dA[:49] > 0), longest(dF[:49] < 0)
    p = dict(auc_count=float(((NA[:, a0:a1] > 0).sum(1) >= na).mean()), auc_run=float((np.array([longest(v[:49] > 0) for v in NA]) >= la).mean()),
             auc_mean=float((NA[:, a0:a1].mean(1) >= dA[a0:a1].mean()).mean()), fa_count=float(((NF[:, f0:f1] < 0).sum(1) >= nf).mean()),
             fa_run=float((np.array([longest(v[:49] < 0) for v in NF]) >= lf).mean()), fa_mean=float((NF[:, f0:f1].mean(1) <= dF[f0:f1].mean()).mean()))
    p["both_mean"] = float(((NA[:, a0:a1].mean(1) >= dA[a0:a1].mean()) & (NF[:, f0:f1].mean(1) <= dF[f0:f1].mean())).mean())
    pr("observed: AUC above now at %d of the %d m in %d ... %d (mean %+.4f), longest run above now %d; false alarms below now at %d of %d in "
       "%d ... %d (mean %+.2f), longest run below %d" % (na, a1 - a0, *RA, dA[a0:a1].mean(), la, nf, f1 - f0, *RF, dF[f0:f1].mean(), lf))
    pr("null curves (the two scores of every task swapped at random, %d) that do as well: AUC - as many m above zero %.2f, as long a run anywhere "
       "%.2f, as high a mean %.2f; false alarms - %.2f / %.2f / %.2f; both means at once %.2f" % (
           N_BOOT, p["auc_count"], p["auc_run"], p["auc_mean"], p["fa_count"], p["fa_run"], p["fa_mean"], p["both_mean"]))
    pr("null curves: mean |difference| at m = 15 - AUC %.4f, false alarms %.2f; null correlation of m = 15 and 25: AUC %.2f, false alarms %.2f" % (
        np.abs(NA[:, 14]).mean(), np.abs(NF[:, 14]).mean(), np.corrcoef(NA[:, 14], NA[:, 24])[0, 1], np.corrcoef(NF[:, 14], NF[:, 24])[0, 1]))
    res["curve"] = dict(p=p, observed=dict(auc_above=int(na), auc_run=la, fa_below=int(nf), fa_run=lf))

    # honest: nested leave-one-out
    pairs = list(itertools.combinations(lab, 2))
    PR = Parallel(n_jobs=n_jobs)(delayed(pair_job)(w, i, j) for i, j in pairs)
    IN = {i: np.full((50, n), np.nan) for i in lab}
    for (i, j), v in zip(pairs, PR):
        IN[i][:, j] = v[:, 1]; IN[j][:, i] = v[:, 0]
    H = {r: np.full(n, np.nan) for r in RULES}; ch = {r: [] for r in RULES}
    for i in lab:
        cm = choose(IN[i], y, src, lab[lab != i])
        for r in RULES:
            H[r][i] = S[cm[r] - 1, i]; ch[r].append(int(cm[r]))
    now = choose(S, y, src, lab)
    pr("\n== honest: m chosen from the chart without the task (nested leave-one-out, %d inner folds, %.0fs) ==" % (len(pairs), time.time() - t0))
    rows = [("now: L on 50 inputs", R)] + [(r, H[r]) for r in RULES] + [("fixed %d (chosen after seeing the chart)" % m, S[m - 1]) for m in (15, 25)]
    M = np.array([v for _, v in rows]); Ah, LLh = L.metrics(M, y, src); Fh = [X.fa70(v[lab], y[lab]) for v in M]
    pr("%-44s | AUC    LL      FA70 | dAUC vs now [95%%]        | dFA70 [95%%] | m on the full chart | m chosen without the task" % "")
    res["honest"] = {}
    for k, (nm, v) in enumerate(rows):
        d = dfa = ""
        if k:
            bs = np.array([P.auc_src(M[[k, 0]], b, y[b], src[b]) @ np.array([1, -1]) for b in B])
            bf = np.array([X.fa70(M[k][b], y[b]) - X.fa70(M[0][b], y[b]) for b in B])
            d = "%+.3f [%+.3f; %+.3f]" % (Ah[k] - Ah[0], *np.percentile(bs, [2.5, 97.5])); dfa = "%+d [%+.0f; %+.0f]" % (Fh[k] - Fh[0], *np.percentile(bf, [2.5, 97.5]))
        cc = Counter(ch[nm]).most_common(4) if nm in ch else []
        pr("%-44s | %.3f %+6.1f%% %4d | %-24s | %-11s | %-19s | %s" % (nm, Ah[k], LLh[k], Fh[k], d, dfa, now.get(nm, ""), ", ".join("%d x%d" % t for t in cc)))
        res["honest"][nm] = dict(auc=float(Ah[k]), ll=float(LLh[k]), fa70=int(Fh[k]), d=d, dfa=dfa, m_full=int(now[nm]) if nm in now else None,
                                 chosen=dict(Counter(ch[nm])) if nm in ch else None)
    np.savez_compressed(os.path.join(out, "bump33.npz"), m=MS, d_auc=dA, d_fa=dF, null_auc=NA[:40], null_fa=NF[:40], gain=G, den=den,
                        fa_levels=dFK, ids=np.array([ids[p] for p in pos]), rank_now=np.array([rk0[p] for p in pos]), loo=S[:, lab], loo_now=R[lab],
                        y=y[lab], src=src[lab], honest=np.array([H[r][lab] for r in RULES]))
    json.dump(res, open(os.path.join(out, "bump33.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]) if len(a) > 2 else 8)
