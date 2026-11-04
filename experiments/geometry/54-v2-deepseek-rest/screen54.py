"""Exp 54: 'best of N' screens as third input to the main pair [R8, moment] (depth-2 boosting, offset 0, as exp 13 / 14):
 gain = (LL[R8, moment] - LL[R8, moment, f]) / sum W  on the CURRENT soft labels (ours v2), out of fold, 5-fold x REPS (REPS-fold repetitions, folds random_state = repetition);
 null = the whole feature block with its rows permuted jointly (NPERM copies, default_rng(seed)); p = (1 + #(null max gain >= observed best gain)) / (1 + NPERM).
 blocks: f13 (39 features around the answer moment, REPS 20, NPERM 30, seed 0 - exp 13 H.screen),
         graph (113 features of the reasoning graph, f14_graph, REPS 3, NPERM 10, seed 14 - exp 14),
         clusters (clusters/transits: f14_L36 + f14_sent without *_sur, REPS 3, NPERM 10, seed 14 - exp 14).
usage: screen54.py <block> out.json [reps nperm]"""
from common54 import *

block, out = sys.argv[1:3]
B0, S2, S1, R12 = setup(); L = S2["ours"]; use(B0, L); mo = B0["moment"]; R8 = B0["R8"]; t0 = time.time()
if block == "f13":
    F = H.read_feats(os.path.join(H.TAB, "f13.csv"), B0); skip = {"n_tok", "think_tok", "moment_char", "found"}
    reps, nperm, seed = 20, 30, 0
else:
    paths = ["f14_graph.csv"] if block == "graph" else ["f14_L36.csv", "f14_sent.csv"]
    F = {}
    for p in paths:
        F.update(H.read_feats(os.path.join(H.TAB, p), B0))
    skip = {"think_tok", "seconds", "n_steps", "mode_at_moment"}; reps, nperm, seed = 3, 10, 14
if len(sys.argv) > 4:
    reps, nperm = int(sys.argv[3]), int(sys.argv[4])
names = [k for k, v in F.items() if k not in skip and not k.endswith("_sur") and np.isfinite(v).sum() >= 100 and np.nanstd(v) > 0]
log(block, len(names), "features; reps", reps, "nperm", nperm)
X0 = np.c_[R8, mo]
pb = H.oof_many([X0], "gb", reps)[0]; lb = task_loss(pb, L).sum(); Ws = L["W"].sum()
gain = lambda P: np.array([(lb - task_loss(p, L).sum()) / Ws for p in P])
P = H.oof_many([np.c_[X0, F[k]] for k in names], "gb", reps); g = gain(P)
log("real screen done; baseline LL %.4f" % (lb / Ws))
rng = np.random.default_rng(seed); G = []
for j in range(nperm):
    perm = rng.permutation(len(mo))
    G.append(gain(H.oof_many([np.c_[X0, F[k][perm]] for k in names], "gb", reps)))
    if j == 0:
        log("one permutation done")
G = np.array(G); mx = G.max(1)
order = np.argsort(-g)
res = dict(block=block, n_features=len(names), reps=reps, nperm=nperm, baseline_ll=round(float(lb / Ws), 4), labels="ours v2 soft",
           best=[(names[i], round(float(g[i]), 4)) for i in order[:8]], best_gain=round(float(g[order[0]]), 4),
           null_max_gain_median=round(float(np.median(mx)), 4), null_max_gain_p95=round(float(np.percentile(mx, 95)), 4),
           p_best_of_N=round(float((1 + (mx >= g[order[0]]).sum()) / (1 + nperm)), 3), n_positive_gain=int((g > 0).sum()), seconds=round(time.time() - t0))
# the best feature, full pass (as exp 13/14 confirm): 20 reps, dLL with bootstrap CI against [R8, moment]
bf = names[order[0]]
pbase = H.oof_many([X0], "gb", 20)[0]; pbest = H.oof_many([np.c_[X0, F[bf]]], "gb", 20)[0]
res["best_confirm_20reps"] = dict(feature=bf, dll=boot_dll(pbest, pbase, L), **alarms70(pbest, L, R8 > H.ZONE), ll=round(ll_of(pbest, L), 4), ll_base=round(ll_of(pbase, L), 4))
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
log(json.dumps(res, ensure_ascii=False)[:800])
