"""Exp 17 recount: original pairs17.json (28.10) vs the same code on v1 labels (reproduction) and on v2 labels -> result17.json.
Only feature names, task counts and numbers.
usage: summary17.py"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.abspath(os.path.join(HERE, "..", "..", "17-pairs-with-r8", "pairs17.json"))
MOM, LEN = "f10:final_first_rel", "f209_plus:loglen"
LAB = {"v1": dict(dir="experiments/labels/01-multi-model-20261028/ours/labels-deepseek.csv", nonrobust=14, band=17, robust=178),
       "v2": dict(dir="experiments/labels/02-regraded-20261031/ours/labels-deepseek.csv", nonrobust=12, band=16, robust=181)}


def brief(d):
    S, N = d["screen"], d["screen_nulls"]["all"]; order = sorted(S, key=lambda k: -S[k]["gain"])
    best = N["best"]; rank = {k: i + 1 for i, k in enumerate(order)}
    one = lambda k: dict(gain=S[k]["gain"], ll=S[k]["ll"], p_all=S[k]["p_all"], p_group=S[k]["p_group"], group=S[k]["group"],
                         rank=rank[k], moment_like=S[k]["moment_like"], auc_zone=S[k]["auc_zone"], FP_at_TP10=S[k]["FP_at_TP10"])
    pmin = min(S[k]["p_all"] for k in S)
    o = dict(n_features=N["n"], null_max_median=N["null_max_median"], null_max_p95=N["null_max_p95"],
             best=best, best_stats=one(best), moment=one(MOM), length=one(LEN),
             best_moment_like=next(k for k in order if S[k]["moment_like"]),
             n_gain_above_null_median=int(sum(S[k]["gain"] > N["null_max_median"] for k in S)),
             n_p_all_below_1=int(sum(S[k]["p_all"] < 1 for k in S)), min_p_all=pmin,
             n_at_min_p_all=int(sum(S[k]["p_all"] == pmin for k in S)),
             top10=[dict(name=k, **one(k)) for k in order[:10]],
             groups={g: v for g, v in d["screen_nulls"].items() if g != "all"},
             R8_alone_offsets=d["R8_alone_offsets"], moment_next_to_R8_offsets=d["main_offsets"],
             confirm={k: dict(pair_vs_R8={a: v["pair_vs_R8"][a] for a in ("ll", "dll", "ci", "auc_zone", "FP_at_TP10", "shuf_ll", "p_ll")},
                              triple_vs_main={a: v["triple_vs_main"][a] for a in ("ll", "dll", "ci")},
                              pair_vs_main={a: v["pair_vs_main"][a] for a in ("ll", "dll", "ci")}) for k, v in d["confirm"].items()},
             seconds=d["seconds"])
    return o, order


def compare(a, b):
    """reproduction: same features, gains, p and confirm numbers"""
    Sa, Sb = a["screen"], b["screen"]; common = sorted(set(Sa) & set(Sb))
    dg = np.array([abs(Sa[k]["gain"] - Sb[k]["gain"]) for k in common])
    keys = ("ll", "auc", "auc_zone", "FP_at_TP10", "gain", "p_all", "p_group")
    mism = sum(any(Sa[k][x] != Sb[k][x] for x in keys) for k in common)
    conf = {k: max(abs(a["confirm"][k][s][x] - b["confirm"][k][s][x]) for s in ("pair_vs_R8", "triple_vs_main", "pair_vs_main")
                   for x in ("ll", "dll")) for k in set(a["confirm"]) & set(b["confirm"])}
    return dict(n_only_orig=len(set(Sa) - set(Sb)), n_only_rerun=len(set(Sb) - set(Sa)), n_common=len(common),
                max_abs_gain_diff=float(dg.max()), n_features_any_screen_number_differs=int(mism),
                null_all_orig=a["screen_nulls"]["all"], null_all_rerun=b["screen_nulls"]["all"],
                null_groups_identical=a["screen_nulls"] == b["screen_nulls"],
                confirm_same_features=sorted(a["confirm"]) == sorted(b["confirm"]),
                confirm_max_abs_diff_ll_dll=max(conf.values()) if conf else None,
                offsets_identical=(a["R8_alone_offsets"] == b["R8_alone_offsets"] and a["main_offsets"] == b["main_offsets"]))


if __name__ == "__main__":
    D = {"orig": json.load(open(ORIG, encoding="utf-8"))}
    for v in ("v1", "v2"):
        p = os.path.join(HERE, "pairs17_%s.json" % v)
        if os.path.exists(p):
            D[v] = json.load(open(p, encoding="utf-8"))
    R = {"what": "exp 17 recount: [R8, f] vs [R8] for 3641 features, DeepSeek, soft 'ours' labels; orig = experiments/geometry/"
                 "17-pairs-with-r8/pairs17.json (28.10, labels_final.json == v1), v1/v2 = the same code (pairs17_lab.py, copy of "
                 "code/pairs17.py with the label file as argument) on labels v1 / v2",
         "labels": LAB,
         "protocol": dict(screen="[R8 (A36_R_w8, offset 0), f] vs [R8]; HistGradientBoosting depth 2 (harness12.PARAMS, random_state 0); "
                                 "soft targets as two weighted copies; StratifiedKFold(5, shuffle, random_state=rep), reps 0..2; "
                                 "gain = (LL[R8] - LL[R8, f]) summed with weights W / sum W",
                          null="10 joint row permutations of all features (np.random.default_rng(0).permutation(209) x 10), R8 and "
                               "labels fixed; null max = best gain over all 3641 permuted features; p_all = (1 + #{null max >= gain}) / 11; "
                               "p_group = same with max inside the feature's group",
                          confirm="12 picks (10 best not moment-like, 2 best moment-like) + moment + length; 8 block-border offsets "
                                  "(R8_o0..7 of f16) x 20 reps (random_state 0..19), mean over offsets; bootstrap CI default_rng(0) "
                                  "2000 x 209; 20 shuffled copies default_rng(1)",
                          code="pairs17_lab.py; harness12.py, eval16.py, eval_geom.py from experiments/geometry/code unchanged; "
                               "features A:/Datasets/AIMO/x7k-geom-tab (f16.csv etc., cached 26-28.10)",
                          python="C:/Dev/AIMO-Interpretability-Challenge-2026/.venv (sklearn 1.8.0, numpy 2.5.1), JOBS 9")}
    order = {}
    for k in D:
        R[k], order[k] = brief(D[k])
    if "v1" in D:
        R["reproduction_v1_vs_orig"] = compare(D["orig"], D["v1"])
    if "v2" in D:
        S2 = D["v2"]["screen"]; ref = "v1" if "v1" in D else "orig"
        R["v2_ranks_of_v1_top10"] = {k: {"v1_rank": i + 1, "v2_rank": order["v2"].index(k) + 1, "v2_gain": S2[k]["gain"],
                                         "v2_p_all": S2[k]["p_all"]} for i, k in enumerate(order[ref][:10])}
    json.dump(R, open(os.path.join(HERE, "result17.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    for k in ("orig", "v1", "v2"):
        if k in R:
            r = R[k]
            print("%-4s null max median %.4f (p95 %.4f) | best %s gain %.4f p_all %.3f p_group %.3f | moment gain %.4f rank %d p_all %.3f p_group %.3f"
                  % (k, r["null_max_median"], r["null_max_p95"], r["best"], r["best_stats"]["gain"], r["best_stats"]["p_all"],
                     r["best_stats"]["p_group"], r["moment"]["gain"], r["moment"]["rank"], r["moment"]["p_all"], r["moment"]["p_group"]))
    if "reproduction_v1_vs_orig" in R:
        print("reproduction:", R["reproduction_v1_vs_orig"])
