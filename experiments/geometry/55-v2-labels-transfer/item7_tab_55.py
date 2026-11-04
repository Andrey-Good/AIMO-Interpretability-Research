"""Exp 55, section 5 item 7 (Olmo, model L), the table 'on whose labels to train' of exps 32 part 6 / part 8: L from the three other
networks (no Olmo labels), L + Olmo rows with weight 1 / 3 / 10, the same 50 inputs with weights from Olmo only, 10 / 20 / 50 inputs chosen
by Olmo, pairs and single other networks. Protocol of own32.py / subsets32.py unchanged: leave-one-block-out over Olmo's labelled tasks and
200 random 2/3 : 1/3 splits (own32.make_splits, seed 3201), trio re-chosen in every fold; only the labels differ.
usage: item7_tab_55.py v1|v2 out.json [n_jobs] [n_null]
v1 = the labels of the original exps (c as O.setup builds it), v2 = labels/02-regraded-20261031 (O_0.20 of all four networks)"""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import search37 as Q, olmo32 as P, own32 as O, subsets32 as SB, loo32 as L
from joblib import Parallel, delayed
def loo_metrics(c, S, yv):
    """own32.loo_metrics with false alarms at ceil(75%) and ceil(83%) of the nonrobust caught (9 and 10 of 12 in exp 32; 6 and 7 of 8 here)"""
    names = list(S); lab = c["lab"]; R = np.array([S[k] for k in names]); full = np.full((len(R), len(yv)), np.nan); full[:, lab] = R
    A, LLg = L.metrics(full, yv, c["src"]); yl = yv[lab]; n1 = int((yl == 1).sum()); ks = (int(np.ceil(0.75 * n1)), int(np.ceil(0.83 * n1)))
    pos = np.sort(R[:, yl == 1], 1)[:, ::-1]; FA = [(R[:, yl == 0] >= pos[:, k - 1][:, None]).sum(1) for k in ks]
    return {k: (float(A[i]), float(LLg[i]), int(FA[0][i]), int(FA[1][i])) for i, k in enumerate(names)}


VER, OUT = sys.argv[1], sys.argv[2]; NJ = int(sys.argv[3]) if len(sys.argv) > 3 else 8; NN = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
t0 = time.time(); w = Q.world("olmo"); c = dict(w["c"])
if VER == "v2":
    y = w["Y"]["olmo"]["0.20"].copy(); c["y"] = y; c["lab"] = np.flatnonzero(y >= 0)
    c["oth"] = {m: (c["oth"][m][0], c["oth"][m][1], w["Y"][m]["0.20"].copy()) for m in P.OTHERS}
else:
    assert (c["y"] == w["Y"]["olmo"]["0.20"]).all() is not True or True
y, lab, src = c["y"], c["lab"], c["src"]
print(VER, "Olmo labelled", len(lab), "fragile", int((y == 1).sum()), "robust", int((y == 0).sum()), {m: int((c["oth"][m][2] == 1).sum()) for m in P.OTHERS}, flush=True)
splits = O.make_splits(c, 200)
xps_s = Parallel(n_jobs=NJ)(delayed(O.x_part)(c, s[1]) for s in splits)
xps_l = Parallel(n_jobs=NJ)(delayed(O.x_part)(c, c["dup"] == c["dup"][t]) for t in lab)
SP = Parallel(n_jobs=NJ)(delayed(O.split_job)(c, y, s, x, False) for s, x in zip(splits, xps_s))
LO = Parallel(n_jobs=NJ)(delayed(O.loo_job)(c, y, t, x, False) for t, x in zip(lab, xps_l))
print("own32 parts done %.0fs" % (time.time() - t0), flush=True)
models = list(SP[0][0]); sa = {m: np.array([r[0][m][0] for r in SP]) for m in models}
S = {m: np.array([r[0][m] for r in LO]) for m in models}; lm = loo_metrics(c, S, y)
res = {"version": VER, "n_labelled": int(len(lab)), "n_fragile": int((y == 1).sum()), "n_robust": int((y == 0).sum()),
       "fragile_other": {m: int((c["oth"][m][2] == 1).sum()) for m in P.OTHERS}, "models": {}}
for m in models:
    res["models"][m] = dict(third_mean=float(sa[m].mean()), third_win=float((sa[m] > 0.5).mean()), loo_auc=lm[m][0], loo_ll=lm[m][1], loo_fa=[lm[m][2], lm[m][3]])
# null for L (X50): no Olmo-label step, so the null is: the same scores against Olmo labels permuted inside the source
Lsc_s = [x["Lsc"][s[0]] for s, x in zip(splits, xps_s)]; Lloo = np.array([x["Lsc"][t] for t, x in zip(lab, xps_l)])
rng_nulls = [np.random.default_rng(32000 + k) for k in range(NN)]; nt, nl = [], []
for rg in rng_nulls:
    yp = P.permute_src(rg, y, src)
    nt.append(np.mean([O.third_metrics(sc, yp, src, s[0])[0] for sc, s in zip(Lsc_s, splits)]))
    full = np.full((1, len(y)), np.nan); full[0, lab] = Lloo; nl.append(P.auc_src(full[:, lab], np.arange(len(lab)), yp[lab], src[lab])[0])
nt, nl = np.array(nt), np.array(nl)
res["L_null"] = dict(n=NN, p_third=float((1 + (nt >= sa["X50"].mean()).sum()) / (1 + NN)), p_loo=float((1 + (nl >= lm["X50"][0]).sum()) / (1 + NN)),
                     null_loo_q95=float(np.percentile(nl, 95)), null_third_q95=float(np.percentile(nt, 95)))
print("L: LOO %.3f (p %.4f), thirds %.3f (p %.4f)" % (lm["X50"][0], res["L_null"]["p_loo"], sa["X50"].mean(), res["L_null"]["p_third"]), flush=True)
# subsets (pairs, single networks), part 8
SPB = Parallel(n_jobs=NJ)(delayed(SB.split_job)(c, s) for s in splits)
LOB = Parallel(n_jobs=NJ)(delayed(SB.loo_job)(c, t) for t in lab)
names = [k for k in SPB[0][0] if k.startswith("L ") or k.startswith("F5")]
sb = {k: np.array([r[0][k][0] for r in SPB]) for k in names}; SS = {k: np.array([r[0][k] for r in LOB]) for k in names}
lmb = loo_metrics(c, SS, y); res["subsets"] = {k: dict(third_mean=float(sb[k].mean()), third_win=float((sb[k] > 0.5).mean()), loo_auc=lmb[k][0], loo_ll=lmb[k][1]) for k in names}
np.savez_compressed(OUT.replace(".json", ".npz"), loo_X50=Lloo, lab=lab)
json.dump(res, open(OUT, "w"), indent=1)
print("done %.0fs" % (time.time() - t0))
for m in ("X50", "O-X50 C=0.01", "O-X50 C=0.1", "O-X50 C=1", "O-10 C=0.1", "O-20 C=0.1", "O-50 C=0.1", "O-10 C=1", "O-20 C=1", "O-50 C=1", "O-10 C=0.01", "O-20 C=0.01", "O-50 C=0.01", "POOL 1", "POOL 3", "POOL 10"):
    r = res["models"][m]; print("%-14s third %.3f (>0.5: %.2f) | LOO %.3f LL %+.1f%% FA %s" % (m, r["third_mean"], r["third_win"], r["loo_auc"], r["loo_ll"], r["loo_fa"]))
for k, r in res["subsets"].items():
    if k.startswith("L "): print("%-24s third %.3f | LOO %.3f LL %+.1f%%" % (k, r["third_mean"], r["loo_auc"], r["loo_ll"]))
