"""Exp 25 (Andrey 29.10): which of the Qwen candidates hold on the organizer-style Qwen labels (thresholds .10/.20/.30)?
As exp 24 for DeepSeek: sets named in advance (exps 19-22), no new selection. Each set = base + added inputs, lr2 (L2 logistic
regression, C = 1, as select22), out of fold 5-fold x 20; excluded tasks stay in the folds with weight 0.
Null for every set: the rows of the ADDED inputs permuted inside each source (text_ / src_), the base kept, 100 copies ->
p = share of copies whose LL gain over the base (or AUC) is at least the real one. A set whose added inputs beat noise on
several thresholds holds; otherwise it was luck of the search.
Metrics: LL, gain over the base, AUC nonrobust vs robust, AUC of the 'new' positives (organizer nonrobust that are not our
Qwen nonrobust) vs robust; references: constant and [source, length].
usage: qorg25.py <qwen_tab> <labels-qwen.csv (ours)> <labels-org dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models19 as M
import select22 as S
from joblib import Parallel, delayed

REPS, N_NULL = 20, 100
MSD, MOM, LEN = "A36_msd_lag128", "af_final_first_rel", "loglen"
SETS = {  # name: (base, added), all named before this run (exps 19-22)
    "moment": ([], [MOM]),
    "memory path MSD128": ([], [MSD]),
    "[length] + moment (exp 19 best named model)": ([LEN], [MOM]),
    "[moment] + MSD128 (start of exp 22)": ([MOM], [MSD]),
    "[MSD128] + transit length (wave 2)": ([MSD], ["p8_sp_tr_len"]),
    "[MSD128, moment] + old-cluster transits (wave 2)": ([MSD, MOM], ["p8_sp1_tr_old_dsur"]),
    "[MSD128, moment] + exp 22 best 4": ([MSD, MOM], ["p8_sp1_tr_old_dsur", "p8_sp_tr_len_dsur", "p8_sp1_visit_len", "st4096_rqa5_Lmax_rel"]),
    "cluster count p8_st_hd_k (confirmed on Olmo)": ([], ["p8_st_hd_k"]),
    "[MSD128, moment] + cluster count": ([MSD, MOM], ["p8_st_hd_k"]),
    "jumps jtop_w16_x": ([], ["jtop_w16_x"]),
    "'Wait' hes_wait": ([], ["hes_wait"]),
}


def run_set(X, nb, L, perms):
    """X: base columns first (nb of them), then the added ones; perms: row orders of the added columns (identity first)"""
    out = []
    for pm in perms:
        Z = np.c_[X[:, :nb], X[pm, nb:]]
        P = S.cv(Z, [tuple(range(nb)), tuple(range(Z.shape[1]))], L, REPS)
        out.append(P)
    return out


def main(tab, ours, orgdir, out):
    S.low_priority(); t0 = time.time()
    labs = {"ours": ours}
    labs.update({"org " + t: os.path.join(orgdir, "labels-qwen-org%s.csv" % t) for t in ("0.10", "0.20", "0.30")})
    d0 = M.load(tab, ours); our_nr = d0["hard"] == 1; src = d0["src"].astype(int)
    rng = np.random.default_rng(25); perms = [np.arange(d0["n"])]
    for _ in range(N_NULL):
        pm = np.arange(d0["n"])
        for g in (0, 1):
            ix = np.flatnonzero(src == g); pm[ix] = rng.permutation(ix)
        perms.append(pm)
    res = {"n_null": N_NULL, "reps": REPS, "labels": {}}
    for lname, path in labs.items():
        d = M.load(tab, path); assert d["ids"] == d0["ids"]
        if lname != "ours":                                     # organizer: 'band' rows are the excluded ones (p_band 1)
            d["hard"] = np.where(d["W"] == 0, -1, d["hard"])
        L = dict(s=d["soft"], w=d["W"], hard=d["hard"], strat=d["strat"])
        pos, neg = d["hard"] == 1, d["hard"] == 0; new = pos & ~our_nr
        ref = S.cv(np.c_[d["src"], d["loglen"]], [(), (0, 1)], L, REPS)
        r = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), n_excl=int((d["hard"] == -1).sum()), n_new_pos=int(new.sum()),
                 ll_const=round(float(S.ll(ref[0], L)), 4), ll_src_len=round(float(S.ll(ref[1], L)), 4), sets={})
        jobs = [(k, np.column_stack([M.feat(d, c) for c in b + a]), len(b)) for k, (b, a) in SETS.items()]
        outs = Parallel(n_jobs=6)(delayed(run_set)(X, nb, L, perms) for _, X, nb in jobs)
        for (k, _, _), Ps in zip(jobs, outs):
            g = np.array([S.ll(P[0], L) - S.ll(P[1], L) for P in Ps])            # LL gain of the added inputs over the base
            A = np.array([S.auc(P[1], pos, neg)[0] for P in Ps])
            e = dict(ll=round(float(S.ll(Ps[0][1], L)), 4), ll_base=round(float(S.ll(Ps[0][0], L)), 4), gain=round(float(g[0]), 4),
                     null_gain_median=round(float(np.median(g[1:])), 4), p_gain=round(float((1 + (g[1:] >= g[0]).sum()) / (1 + N_NULL)), 3),
                     auc=round(float(A[0]), 3), null_auc_median=round(float(np.median(A[1:])), 3),
                     p_auc=round(float((1 + (A[1:] >= A[0]).sum()) / (1 + N_NULL)), 3))
            if new.sum() >= 3:
                An = np.array([S.auc(P[1], new, neg)[0] for P in Ps])
                e.update(auc_new=round(float(An[0]), 3), p_auc_new=round(float((1 + (An[1:] >= An[0]).sum()) / (1 + N_NULL)), 3))
            r["sets"][k] = e
        res["labels"][lname] = r
        print("%s: pos %d (new %d) neg %d excl %d | const %.4f src+len %.4f  (%.0fs)" % (lname, r["n_pos"], r["n_new_pos"], r["n_neg"], r["n_excl"],
              r["ll_const"], r["ll_src_len"], time.time() - t0), flush=True)
        for k, e in r["sets"].items():
            print("  %-52s ll %.4f gain %+.4f (null %+.4f, p %.2f) auc %.2f (null %.2f, p %.2f)%s" % (k[:52], e["ll"], e["gain"], e["null_gain_median"],
                  e["p_gain"], e["auc"], e["null_auc_median"], e["p_auc"], " new %.2f p %.2f" % (e["auc_new"], e["p_auc_new"]) if "auc_new" in e else ""), flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
