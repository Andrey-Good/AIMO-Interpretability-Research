"""Exp 55, section 5 item 7 (Olmo, L read on own / other networks' states; exp 34 T1-T3), on v1 (self-check against exp 34) or v2 labels.
Pieces of shared34.run: leave-one-block-out folds of L for every target (block_job), the final Olmo model (final_job), T2 pooled
'own - others' with a block bootstrap (rng 35), no-text and common-input readings, T3 partial Spearman of L with the target's
1 - org_score given the others' mean. Then the same with the tasks of a set excluded in every network (shared34.without): 'S1' (the
three tasks 3b6d / b84d / eab8 of exp 34) and 'G3' (Olmo's nonrobust tasks that are nonrobust in >= 3 networks), and the control over
every triple of Olmo's nonrobust tasks (ctrl_job).
usage: item7_shared_55.py v1|v2 out.json [n_jobs] [n_boot]"""
import os, sys, json, time, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import search37 as Q, shared34 as S, cross33 as X, olmo32 as P, loo32 as L
from joblib import Parallel, delayed
from collections import defaultdict
VER, OUT = sys.argv[1], sys.argv[2]; NJ = int(sys.argv[3]) if len(sys.argv) > 3 else 8; NB = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
NETS = S.NETS; t0 = time.time()
if VER == "v2":
    S.LABD = Q.LAB2; w = Q.world("olmo")
else:
    w = X.world("olmo")
c = w["c"]; ids, src, dup = c["ids"], c["src"], c["dup"]; n = len(ids)
Y = {m: w["Y"][m]["0.20"] for m in NETS}; Tb = S.tables(ids); lab = {m: np.flatnonzero(Y[m] >= 0) for m in NETS}
A = lambda R, y, idx: P.auc_src(np.atleast_2d(R), idx, y[idx], src[idx])
res = {"version": VER, "n_fragile": {m: int((Y[m] == 1).sum()) for m in NETS}, "n_robust": {m: int((Y[m] == 0).sum()) for m in NETS}}
blocks = np.unique(dup); mem = [np.flatnonzero(dup == b) for b in blocks]
rngb = np.random.default_rng(35); BB = [np.concatenate([mem[p] for p in rngb.integers(0, len(blocks), len(blocks))]) for _ in range(NB)]
kN = np.sum([Y[m] == 1 for m in NETS], 0); fo = np.flatnonzero(Y["olmo"] == 1)
res["olmo_fragile"] = [ids[i][:12] for i in fo]; res["olmo_fragile_nets"] = {ids[i][:12]: int(kN[i]) for i in fo}
G3 = tuple(ids[i] for i in fo if kN[i] >= 3); S1 = S.S1; res["G3"] = [t[:12] for t in G3]; res["S1"] = [t[:12] for t in S1]
print(VER, "fragile", res["n_fragile"], "G3", res["G3"], flush=True)


def evaluate(v, header):
    BJ = dict(Parallel(n_jobs=NJ)(delayed(S.block_job)(v, b) for b in blocks)); FF = dict(Parallel(n_jobs=NJ)(delayed(S.final_job)(v, b) for b in blocks))
    Yv = {m: v["Y"][m]["0.20"] for m in NETS}; labv = {m: np.flatnonzero(Yv[m] >= 0) for m in NETS}
    BT = {m: S.strata(2 * Yv[m] + src, labv[m], NB, 33) for m in NETS}
    fin = lambda k: np.array([FF[dup[i]][k][i] for i in range(n)]); r = {"header": header, "n_fragile": {m: int((Yv[m] == 1).sum()) for m in NETS}}
    rows = {}
    for t in NETS:
        oth = [m for m in NETS if m != t]; rr = S.t2_rows(BJ, t, dup, labv[t])
        if t == "olmo":
            rr += [("final", fin("final")), ("final without L", fin("final without L"))]
        rows[t] = rr; R = np.vstack([s for _, s in rr]); nm = [k for k, _ in rr]; a = A(R, Yv[t], labv[t]); bs = np.array([A(R, Yv[t], b) for b in BT[t]])
        DD = S.t2_diffs(nm, oth); pt = {k: f(a) for k, f in DD.items()}; db = {k: np.array([f(x) for x in bs]) for k, f in DD.items()}
        r[t] = dict(auc={k: float(a[j]) for j, k in enumerate(nm) if k in ("own", "on others (mean)", "final", "final without L")},
                    d={k: [float(pt[k]), *map(float, S.ci(db[k]))] for k in DD})
    PB = {k: [] for k in S.T2L}
    for b in BB:
        acc_ = defaultdict(list)
        for t in NETS:
            it = b[Yv[t][b] >= 0]; a = A(np.vstack([s for _, s in rows[t]]), Yv[t], it)
            for k, f in S.t2_diffs([k for k, _ in rows[t]], [m for m in NETS if m != t]).items():
                acc_[k].append(f(a))
        for k in PB:
            PB[k].append(np.mean(acc_[k]))
    r["pooled"] = {k: [float(np.mean([r[t]["d"][k][0] for t in NETS])), *map(float, S.ci(PB[k]))] for k in PB}
    return r, BJ, FF


r, BJ, FF = evaluate(w, "all tasks"); res["all"] = r
fl = lambda k: np.array([FF[dup[i]][k][i] for i in range(n)])
a = A(np.vstack([fl("L"), fl("final"), fl("final without L")]), Y["olmo"], lab["olmo"])
res["olmo_L_final_finalnoL"] = a.tolist(); print("Olmo L / final / final without L:", a, "%.0fs" % (time.time() - t0), flush=True)
print("pooled own - others:", r["pooled"]["oth"], "no text", r["pooled"]["nt"], "common", r["pooled"]["cm"], flush=True)
for t in NETS:
    print(t, "own - others", r[t]["d"]["oth"], "AUC", r[t]["auc"], flush=True)
loo = lambda D_, k: np.array([D_[dup[i]][k][i] for i in range(n)]); res["T3_graded"] = {}
for t in NETS:
    oth = [m for m in NETS if m != t]; f = Tb[t]["frag"]; fo_ = np.mean([Tb[m]["frag"] for m in oth], 0); own = loo(BJ, ("three", t, "all", t)); so = loo(BJ, ("three", t, "all", "oth"))
    pt = [S.spear(own, f), S.pspear(own, f, fo_), S.spear(so, f), S.pspear(so, f, fo_), S.spear(fo_, f)]
    bs = np.array([[S.spear(own[b], f[b]), S.pspear(own[b], f[b], fo_[b]), S.spear(so[b], f[b]), S.pspear(so[b], f[b], fo_[b]), S.spear(fo_[b], f[b])] for b in BB])
    lb = ("L own", "L own | others' f", "L others", "L others | others' f", "others' f")
    res["T3_graded"][t] = {lb[j]: [float(pt[j]), *map(float, S.ci(bs[:, j]))] for j in range(5)}
    print(t, "T3 graded", {k: [round(x, 3) for x in v] for k, v in res["T3_graded"][t].items()}, flush=True)
res["L_auc_per_target"] = {t: float(A(loo(BJ, ("three", t, "all", t)), Y[t], lab[t])[0]) for t in NETS}
json.dump(res, open(OUT, "w"), indent=1, default=float)
for name, Sx in (("S1", S1), ("G3", G3)):
    if not Sx:
        continue
    v, e = S.without(w, Sx); rr, _, _ = evaluate(v, "%s excluded (%d tasks with copies)" % (name, e.sum())); res[name + "_excl"] = rr
    print(name, "excluded", e.sum(), "pooled own - others", rr["pooled"]["oth"], "Olmo own", rr["olmo"]["auc"], "n_fragile", rr["n_fragile"], "%.0fs" % (time.time() - t0), flush=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)
N8 = [ids[i] for i in fo]; tri = list(itertools.combinations(N8, 3)); ctrl = []
R_ = Parallel(n_jobs=NJ)(delayed(S.ctrl_job)(w, T) for T in tri)
for T, s in zip(tri, R_):
    e = P.block(np.isin(ids, list(T)), dup); y = np.where(e, -1, Y["olmo"]); idx = np.flatnonzero(y >= 0)
    ctrl.append(dict(tasks=[t[:12] for t in T], L=float(A(s["L"], y, idx)[0]), final=float(A(s["final"], y, idx)[0]), rows_out=int(sum((Y[m][e] == 1).sum() for m in NETS[1:]))))
res["control"] = ctrl
for name, Sx in (("S1", S1), ("G3", G3)):
    if len(Sx) == 3:
        e = P.block(np.isin(ids, list(Sx)), dup); s = S.ctrl_job(w, Sx); y = np.where(e, -1, Y["olmo"]); idx = np.flatnonzero(y >= 0)
        d = dict(tasks=[t[:12] for t in Sx], L=float(A(s["L"], y, idx)[0]), final=float(A(s["final"], y, idx)[0]), n_fragile_left=int((y == 1).sum()))
        for k in ("L", "final"):
            x = np.array([q[k] for q in ctrl]); d[k + "_median_triples"] = float(np.median(x)); d[k + "_share_triples_leq"] = float((x <= d[k]).mean()); d[k + "_ntriples"] = len(x)
        res["ctrl_" + name] = d; print("control", name, d, flush=True)
json.dump(res, open(OUT, "w"), indent=1, default=float)
print("done %.0fs" % (time.time() - t0))
