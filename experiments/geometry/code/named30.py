"""Exp 30, part 3 (Andrey 29.10): features found on the OTHER models, checked on the Olmo organizer labels .10 / .20 with the
Qwen protocol (exps 25-26), so the Olmo labels choose nothing here:
  moment (DeepSeek), cluster count p8_st_hd_k (Qwen + Skywork, confirmed on Olmo's own labels in exp 21), RQA determinism and
  SFA share (top of the three-model meta, exp 21), the Qwen main model [memory path, moment, cluster count]; for reference the
  entropy ent_p90 (the most frequent first pick of the Olmo road, so chosen on these labels) and [source, length].
Out of fold lr2 5-fold x 20 with the within-source null of the added inputs (qorg25.run_set, 100 copies), and the test AUC on
500 small-train / big-test splits with its null (split26.one_set), plus half / half splits.
usage: named30.py <olmo_tab> <labels-olmo-org dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models19 as M
import select22 as S
import qorg25 as Q
import split26 as P26
from joblib import Parallel, delayed

MOM, CL, DET, SFA, MSD, ENT = "af_final_first_rel", "p8_st_hd_k", "C36_DET_q0.1", "sfa_share_k1", "A36_msd_lag128", "ent_p90"
SETS = {"moment": ([], [MOM]), "cluster count": ([], [CL]), "RQA determinism": ([], [DET]), "SFA share": ([], [SFA]),
        "[cluster count] + moment": ([CL], [MOM]), "[cluster count] + determinism + SFA": ([CL], [DET, SFA]),
        "[cluster count, moment] + determinism + SFA": ([CL, MOM], [DET, SFA]),
        "Qwen model [MSD128, moment, cluster count]": ([], [MSD, MOM, CL]),
        "entropy ent_p90 (chosen on these labels)": ([], [ENT]), "[cluster count] + entropy": ([CL], [ENT]),
        "[source, length]": ([], ["src", "loglen"])}
PLANS = {"0.10": (3, "half"), "0.20": (2, "half")}


def half_set(X, nb, y, src, seed, n=300):
    """as split26.one_set but half of each class in training"""
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); out = np.full((n, 2), np.nan)
    import harness12 as H
    for j in range(n):
        tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]; te = np.setdiff1d(np.r_[pos, neg], tr)
        pm = np.arange(len(y))
        for g in (0, 1):
            ix = np.flatnonzero(src == g); pm[ix] = rng.permutation(ix)
        for c, A in enumerate((X, np.c_[X[:, :nb], X[pm, nb:]])):
            a, b = H._prep(A[tr], A[te]); p = S.lr2(a[None], y[tr].astype(float), np.ones(len(tr)), b[None])[0]
            out[j, c] = S.auc(p, y[te] == 1, y[te] == 0)[0]
    return out


def main(tab, labdir, out):
    S.low_priority(); t0 = time.time(); res = {"labels": {}}
    for t, (k, _) in PLANS.items():
        d = M.load(tab, os.path.join(labdir, "labels-olmo-org%s.csv" % t)); d["hard"] = np.where(d["W"] == 0, -1, d["hard"])
        src = d["src"].astype(int); y = d["hard"]; pos, neg = y == 1, y == 0
        L = dict(s=d["soft"], w=d["W"], hard=y, strat=d["strat"])
        rng = np.random.default_rng(30); perms = [np.arange(d["n"])]
        for _ in range(Q.N_NULL):
            pm = np.arange(d["n"])
            for g in (0, 1):
                ix = np.flatnonzero(src == g); pm[ix] = rng.permutation(ix)
            perms.append(pm)
        jobs = [(nm, np.column_stack([M.feat(d, c) for c in b + a]), len(b)) for nm, (b, a) in SETS.items()]
        cvo = Parallel(n_jobs=6)(delayed(Q.run_set)(X, nb, L, perms) for _, X, nb in jobs)
        spo = Parallel(n_jobs=6)(delayed(P26.one_set)(X, nb, y, src, k, 30 + i) for i, (_, X, nb) in enumerate(jobs))
        hfo = Parallel(n_jobs=6)(delayed(half_set)(X, nb, y, src, 60 + i) for i, (_, X, nb) in enumerate(jobs))
        r = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), train_small=k, sets={})
        for (nm, _, nb), Ps, o, h in zip(jobs, cvo, spo, hfo):
            A = np.array([S.auc(P[1], pos, neg)[0] for P in Ps]); A0 = float(S.auc(Ps[0][0], pos, neg)[0]) if nb else 0.5
            e = dict(cv_auc=round(float(A[0]), 3), cv_auc_base=round(A0, 3), cv_null=round(float(np.median(A[1:])), 3),
                     p=round(float((1 + (A[1:] >= A[0]).sum()) / (1 + Q.N_NULL)), 3),
                     small_test=round(float(np.median(o[:, 0])), 3), small_null=round(float(np.median(o[:, 2])), 3), small_beats_null=round(float(np.mean(o[:, 0] > o[:, 2])), 3),
                     half_test=round(float(np.median(h[:, 0])), 3), half_ci90=[round(float(np.percentile(h[:, 0], q)), 3) for q in (5, 95)],
                     half_null=round(float(np.median(h[:, 1])), 3), half_beats_null=round(float(np.mean(h[:, 0] > h[:, 1])), 3))
            r["sets"][nm] = e
            print("org %s %-48s cv %.3f (base %.3f, null %.3f, p %.3f) | small %.3f null %.3f (%.2f) | half %.3f %s null %.3f (%.2f)" % (t, nm[:48], e["cv_auc"], e["cv_auc_base"],
                  e["cv_null"], e["p"], e["small_test"], e["small_null"], e["small_beats_null"], e["half_test"], e["half_ci90"], e["half_null"], e["half_beats_null"]), flush=True)
        res["labels"]["org " + t] = r
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
