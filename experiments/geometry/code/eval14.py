"""Exp 14 evaluation: cluster / transit / RQA / reasoning-graph features vs the main model [R8, moment].
Every feature f (real values and real-minus-surrogate '_dsur'; the surrogate values themselves are skipped):
  single stats; fast gain of [R8, moment, f] over the main model (5-fold x 3); the same on 10 joint row permutations of
  the whole table -> p_family (max over the feature's family: scale x algorithm x real/dsur) and p_global (max over all).
Confirm (5-fold x 20, bootstrap CI, 100 shuffled copies): primary features named in PLAN-12-15.md + the best of the screen.
Descriptive: primary features by label and against the surrogate.
usage: eval14.py <out.json> <f14.csv> [<f14_graph.csv> ...]"""
import json, os, re, sys, time, numpy as np
import harness12 as H

out = sys.argv[1]; B = H.base(); t0 = time.time()
F = {}
for p in sys.argv[2:]:
    F.update(H.read_feats(p, B))
SUR = {k: v for k, v in F.items() if k.endswith("_sur")}
names = [k for k, v in F.items() if not k.endswith("_sur") and k not in ("think_tok", "seconds", "n_steps", "mode_at_moment")
         and np.isfinite(v).sum() >= 100 and np.nanstd(v) > 0]


def family(k):
    d = "_dsur" if k.endswith("_dsur") else ""
    m = re.match(r"(p8|p32|p256|sent|st)_st_", k)       # static (time-free) clusters, static14
    if m:
        return m.group(1) + "_static" + d
    m = re.match(r"(p8|p32|p256|st4096|st|sent)_(sp1|sp|hd|rqa\d+)_", k)
    if m:
        return m.group(1) + "_" + (m.group(2) if not m.group(2).startswith("rqa") else "rqa") + d
    m = re.match(r"(K\d+)_", k)
    if m:
        return m.group(1) + d
    return "modes"


fams = sorted({family(k) for k in names})
print("%d features in %d families: %s" % (len(names), len(fams), fams), flush=True)
REPS, NPERM = int(os.environ.get("SCREEN_REPS", "3")), int(os.environ.get("NPERM", "10"))
pb = H.main_oof(REPS); lb = H.task_ll(pb).sum(); Ws = B["W"].sum()
gain = lambda P: np.array([(lb - H.task_ll(p).sum()) / Ws for p in P])
P = H.oof_many([np.c_[B["X"], F[k]] for k in names], "gb", REPS)
g_real = gain(P)
rep = {k: dict(H.single(F[k]), family=family(k), fast_gain=round(float(g), 4), **{"fast_" + a: b for a, b in H.report(p, pb).items()})
       for k, g, p in zip(names, g_real, P)}
print("real screen %.0fs" % (time.time() - t0), flush=True)
rng = np.random.default_rng(14); G = []
for j in range(NPERM):
    perm = rng.permutation(len(B["ids"]))
    G.append(gain(H.oof_many([np.c_[B["X"], F[k][perm]] for k in names], "gb", REPS)))
    if j == 0:
        print("one permutation %.0fs" % (time.time() - t0), flush=True)
G = np.array(G); fam_of = np.array([family(k) for k in names])
for a, k in enumerate(names):
    m = fam_of == fam_of[a]
    rep[k]["p_family"] = round(float((1 + (G[:, m].max(1) >= g_real[a]).sum()) / (1 + NPERM)), 3)
    rep[k]["p_global"] = round(float((1 + (G.max(1) >= g_real[a]).sum()) / (1 + NPERM)), 3)
res = {"n_features": len(names), "families": {f: int((fam_of == f).sum()) for f in fams},
       "null_max_gain_global": dict(median=round(float(np.median(G.max(1))), 4), p95=round(float(np.percentile(G.max(1), 95)), 4)),
       "null_max_gain_family_median": {f: round(float(np.median(G[:, fam_of == f].max(1))), 4) for f in fams}}
best = sorted(names, key=lambda k: -rep[k]["fast_gain"])
print("best of the screen:", [(k, rep[k]["fast_gain"], rep[k]["p_family"], rep[k]["p_global"]) for k in best[:15]], flush=True)
PRIMARY = [k for k in ("p8_sp1_tr_same_share", "p8_sp1_tr_new_share", "p8_sp1_tr_old_share", "p8_sp1_radius_place_rel",
                       "p8_sp1_ans_exits", "p32_sp1_tr_same_share", "p32_sp1_tr_new_share", "p32_sp1_tr_old_share",
                       "p32_sp1_radius_place_rel", "p32_sp1_ans_exits") if k in F]
res["confirm"] = {}
for k in PRIMARY + [k for k in best[:10] if k not in PRIMARY]:
    res["confirm"][k] = H.confirm(F[k], k, reps=20, n_shuffle=100)[0]
# the user's three kinds of transits together, at each scale and algorithm
for rp in ("p8", "p32", "st", "p256"):
    for al in ("sp1", "sp", "hd"):
        ks = ["%s_%s_tr_%s_share" % (rp, al, t) for t in ("same", "new", "old")]
        if all(k in F for k in ks):
            res["confirm"]["three_" + rp + "_" + al] = H.confirm(np.c_[tuple(F[k] for k in ks)], "three " + rp + " " + al, reps=20, n_shuffle=50)[0]
# descriptive: primary features by label and real vs surrogate
h = B["hard"]; res["describe"] = {}
for k in PRIMARY:
    d = {lab: round(float(np.nanmedian(F[k][h == v])), 3) for lab, v in (("robust", 0), ("band", -1), ("nonrobust", 1))}
    if k + "_sur" in SUR:
        d["surrogate_all"] = round(float(np.nanmedian(SUR[k + "_sur"])), 3); d["real_all"] = round(float(np.nanmedian(F[k])), 3)
    res["describe"][k] = d
res["features"] = rep; res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1, default=float)
print("saved", out, res["seconds"], "s")
