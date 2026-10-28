"""Exp 23b (Andrey 29.10: 'try it on other models' labels too'): do the Qwen sets of exp 22, trained only on our Qwen labels,
rank the tasks that are fragile for another model (or by the organizer rule) but were NOT fragile in our Qwen labels?
Nonrobustness is largely a task property, so a set that captures it should rank them; they were never positives for the Qwen
model (Qwen nonrobust and band tasks are dropped from every target).
Risk = out-of-fold lr2 prediction (5-fold x 20 on our Qwen labels). Targets: our labels of DeepSeek / Skywork / Olmo and the
organizer-style labels (thresholds 0.10 / 0.20 / 0.30) of all four models: nonrobust vs robust (band / excluded dropped).
Nulls for the best exp-22 set: (a) the 100 sets the whole road picked on permuted labels, each trained on its own permuted labels;
(b) the 50 sets picked with the real start and noise features (rows permuted), trained on the real labels -> does the cluster
set rank the new tasks better than 'start + selected noise'?
usage: transfer23.py <qwen_tab> <labels_dir> <exp22_dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models19 as M
import screen19 as S19
import select22 as S

SETS = {"length": ["loglen"], "moment": ["af_final_first_rel"], "memory path (MSD128)": ["A36_msd_lag128"],
        "cluster count (p8_st_hd_k)": ["p8_st_hd_k"], "start [MSD128, moment]": S.START,
        "wave 2 [MSD128, transit length]": ["A36_msd_lag128", "p8_sp_tr_len"],
        "wave 2 [MSD128, moment, old-cluster transits]": ["A36_msd_lag128", "af_final_first_rel", "p8_sp1_tr_old_dsur"],
        "exp 22 best: start + old transits + transit length + visit length + RQA": S.START + ["p8_sp1_tr_old_dsur", "p8_sp_tr_len_dsur", "p8_sp1_visit_len", "st4096_rqa5_Lmax_rel"]}
BEST = "exp 22 best: start + old transits + transit length + visit length + RQA"


def risk(d, cols, L, reps):
    return S.cv(np.column_stack([M.feat(d, c) for c in cols]), [tuple(range(len(cols)))], L, reps)[0]


def main(tab, labdir, e22, out):
    S.low_priority(); t0 = time.time(); d = M.load(tab, os.path.join(labdir, "ours", "labels-qwen.csv")); ids = d["ids"]; h = d["hard"]
    L0 = dict(s=d["soft"], w=d["W"], hard=h, strat=d["strat"])
    R = {k: risk(d, c, L0, 20) for k, c in SETS.items()}; print("real risks %.0fs" % (time.time() - t0), flush=True)
    # null (a): the road on permuted labels
    nl = json.load(open(os.path.join(e22, "null22.json"), encoding="utf-8"))["copies"]
    sc = S19.Screen(h, d["soft"], np.zeros(d["n"]), d["loglen"], 100, d["src"].astype(int), seed=22)
    Na = [risk(d, [c["backbone"], "af_final_first_rel"] + c["best"], {k: v[sc.P[c["k"]]] for k, v in L0.items()}, S.REPS) for c in nl if c["k"] > 0]
    # null (b): real start + noise features (same row permutations as select22 fnull, rng 33, 50 copies)
    fl = json.load(open(os.path.join(e22, "fnull22.json"), encoding="utf-8"))["copies"]
    rng = np.random.default_rng(33); fperm = [np.arange(d["n"])] + [rng.permutation(d["n"]) for _ in range(50)]
    Nb = []
    for c in fl:
        if c["k"] == 0:
            continue
        X = np.column_stack([M.feat(d, x) for x in S.START] + [M.feat(d, x)[fperm[c["k"]]] for x in c["best"]])
        Nb.append(S.cv(X, [tuple(range(X.shape[1]))], L0, S.REPS)[0])
    print("null risks %.0fs" % (time.time() - t0), flush=True)
    qwen_pos = h != 0                                          # our Qwen nonrobust + band: never new positives
    targets = {}
    for m in ("deepseek", "skywork", "olmo"):
        T = {r["task_id"]: r["hard_label"] for r in csv.DictReader(open(os.path.join(labdir, "ours", "labels-%s.csv" % m), encoding="utf-8"))}
        targets["%s, our labels" % m] = np.array([{"nonrobust": 1, "robust": 0}.get(T[t], -1) for t in ids])
    for m in ("qwen", "deepseek", "skywork", "olmo"):
        O = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(labdir, "org-style", "org-%s.csv" % m), encoding="utf-8"))}
        for thr in ("0.10", "0.20", "0.30"):
            targets["%s, organizer %s" % (m, thr)] = np.array([{"nonrobust": 1, "robust": 0}.get(O[t]["org_hard_" + thr], -1) for t in ids])
    res = {"n_null_labels": len(Na), "n_null_noise": len(Nb), "targets": {}}
    for name, y in targets.items():
        pos, neg = (y == 1) & ~qwen_pos, (y == 0) & ~qwen_pos
        if pos.sum() < 3:
            continue
        a = {k: round(float(S.auc(p, pos, neg)[0]), 3) for k, p in R.items()}
        na = np.array([S.auc(p, pos, neg)[0] for p in Na]); nb = np.array([S.auc(p, pos, neg)[0] for p in Nb]); b = a[BEST]
        res["targets"][name] = dict(n_new_pos=int(pos.sum()), n_neg=int(neg.sum()), auc=a,
                                    best_vs_label_null=dict(median=round(float(np.median(na)), 3), p=round(float((1 + (na >= b).sum()) / (1 + len(na))), 3)),
                                    best_vs_noise_null=dict(median=round(float(np.median(nb)), 3), q95=round(float(np.percentile(nb, 95)), 3),
                                                            p=round(float((1 + (nb >= b).sum()) / (1 + len(nb))), 3)))
        r = res["targets"][name]
        print("%-26s new pos %2d | len %.2f mom %.2f msd %.2f start %.2f best %.2f | label-null med %.2f p %.2f | noise-null med %.2f p %.2f"
              % (name, r["n_new_pos"], a["length"], a["moment"], a["memory path (MSD128)"], a["start [MSD128, moment]"], b,
                 r["best_vs_label_null"]["median"], r["best_vs_label_null"]["p"], r["best_vs_noise_null"]["median"], r["best_vs_noise_null"]["p"]), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
