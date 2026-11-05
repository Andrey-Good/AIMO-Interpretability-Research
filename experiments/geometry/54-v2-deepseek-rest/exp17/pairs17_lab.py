"""Exp 17 (Andrey 28.10): every feature of the earlier experiments as the SECOND input next to R8 alone - [R8, f] against [R8] -
and not only as a third input next to the main model [R8, moment]. A weak feature may carry information that overlaps with the
answer moment, or its gain may be eaten by over-fitting of a third input; next to R8 alone it shows.
Features: every column of the earlier tables (surrogate-only columns and the 7 extra block offsets of f16 left out), plus the
length-free versions of exp 16: residuals of the length-tied features (|rho| >= 0.5), Andrey's transit shares as residuals and
his 'divide by the average of similar length'.
Screen: [R8, f] vs [R8], offset 0, 5-fold x 3; null = rows of all features permuted jointly: max over all -> p_all, max inside
the feature's group (table, or 'len-free') -> p_group.
Confirm the best (10 not moment-like, 2 moment-like, the moment and length as yardsticks): offset ensemble (8 offsets) x 20 reps,
CI of dLL vs [R8], 20 shuffled copies; the same feature as [R8, moment, f] vs [R8, moment]; and [R8, f] vs [R8, moment].
usage: pairs17.py <f16.csv> <out.json>
COPY of experiments/geometry/code/pairs17.py (exp 54 recount, 05.11). Only change: the label file is the 3rd argument; it is put
into LABELS before harness12/eval_geom are imported, so base() takes hard/soft/W/strat/thr from it; the code dir is on sys.path.
usage: pairs17_lab.py <f16.csv> <out.json> <labels.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, re, sys, time, warnings, numpy as np
os.environ["LABELS"] = os.path.abspath(sys.argv[3])                                  # label substitution (read by eval_geom.LAB)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code")))
from scipy.stats import spearmanr
import harness12 as H
import eval16 as E

TABLES = ("f209_plus.csv", "f04.csv", "f05.csv", "f07.csv", "f08.csv", "f10.csv", "f10b.csv", "f10c.csv", "f12.csv", "f12b.csv",
          "f13.csv", "f14_L36.csv", "f14_sent.csv", "f14_static.csv", "f14_graph.csv")
SKIP = re.compile(r"^(i|seconds|n_win|found|A36_R_w8|R8|R8_off0|R8_o0)$|_sur$|_o[1-7]$")
MOMENT = re.compile(r"final_first|ffr_|moment|mom_|cand_first|ans_first")
REFS = ("f10:final_first_rel", "f209_plus:loglen")
QUICK = os.environ.get("QUICK") == "1"


def collect(f16, B):
    L = B["loglen"]; F, grp = {}, {}
    def add(name, v, g):
        if np.isfinite(v).sum() >= 100 and np.nanstd(v) > 0:
            F[name] = v; grp[name] = g
    for t in TABLES:
        for k, v in H.read_feats(os.path.join(H.TAB, t), B).items():
            if SKIP.search(k):
                continue
            add("%s:%s" % (t[:-4], k), v, t[:-4]); ok = np.isfinite(v)
            if ok.sum() >= 100 and np.nanstd(v) > 0 and abs(spearmanr(v[ok], L[ok]).statistic) >= 0.5:
                add("%s:%s|r" % (t[:-4], k), E.resid(v, L), "len-free")
    G = H.read_feats(f16, B)
    for k, v in G.items():
        if not SKIP.search(k):
            add("f16:" + k, v, "f16")
    for a in ("sp", "sp1"):
        for q in E.QS:
            add("f16:p8_%s_%s|r" % (a, q), E.resid(G["p8_%s_%s" % (a, q)], L), "len-free")
    T = H.read_feats(os.path.join(H.TAB, "f14_L36.csv"), B)
    for a in ("sp", "sp1"):
        c = {q: T["p8_%s_%s" % (a, q)] for q in ("tr_same", "tr_old", "tr_new", "n_transits", "n_places")}
        c["tr_ret"] = c["tr_same"] + c["tr_old"]; c["ppp"] = c["n_transits"] / np.where(c["n_places"] > 0, c["n_places"], np.nan)
        for q in ("tr_same", "tr_old", "tr_new", "tr_ret", "n_transits", "ppp"):
            add("f14_L36:p8_%s_%s|m" % (a, q), E.per_len(c[q], L), "len-free")
    return F, grp, G


def screen(F, grp, reps, n_perm, seed=0):
    B = H.base(); R8 = B["R8"]; Wsum = B["W"].sum(); names = list(F); t0 = time.time()
    pb = H.oof(R8[:, None], "gb", reps); lb = H.task_ll(pb).sum()

    def run(perm):
        P = H.oof_many([np.c_[R8, F[k] if perm is None else F[k][perm]] for k in names], "gb", reps)
        return P, np.array([(lb - H.task_ll(p).sum()) / Wsum for p in P])

    P, g = run(None)
    print("screen: %d features x %d reps, real pass %.0fs; [R8] alone %s" % (len(names), reps, time.time() - t0, H.report(pb)), flush=True)
    out = {}
    for k, p, gg in zip(names, P, g):
        r = H.report(p, pb); r.pop("ci", None); r.pop("dll", None)
        r.update(gain=round(float(gg), 4), group=grp[k], moment_like=bool(MOMENT.search(k)))
        r.update({"single_" + a: b for a, b in H.single(F[k]).items()})
        out[k] = r
    rng = np.random.default_rng(seed); G = []
    for j in range(n_perm):
        G.append(run(rng.permutation(len(R8)))[1])
        print("  null %d/%d  %.0fs" % (j + 1, n_perm, time.time() - t0), flush=True)
    G = np.array(G); groups = sorted({grp[k] for k in names}); idx = {gn: np.array([grp[k] == gn for k in names]) for gn in groups}
    mx = G.max(1); mxg = {gn: G[:, idx[gn]].max(1) for gn in groups}
    for j, k in enumerate(names):
        out[k]["p_all"] = round(float((1 + (mx >= g[j]).sum()) / (1 + n_perm)), 3)
        out[k]["p_group"] = round(float((1 + (mxg[grp[k]] >= g[j]).sum()) / (1 + n_perm)), 3)
    nulls = {"all": dict(n=len(names), null_max_median=round(float(np.median(mx)), 4), null_max_p95=round(float(np.percentile(mx, 95)), 4),
                         best=names[int(g.argmax())], best_gain=round(float(g.max()), 4))}
    for gn in groups:
        jj = np.where(idx[gn])[0]; b = jj[int(g[jj].argmax())]
        nulls[gn] = dict(n=int(len(jj)), null_max_median=round(float(np.median(mxg[gn])), 4), best=names[b], best_gain=round(float(g[b]), 4),
                         p_group=out[names[b]]["p_group"])
    return out, nulls


_C = {}


def ens(key, Xs, reps):
    if key not in _C:
        _C[key] = np.mean(H.oof_many(Xs, "gb", reps), 0)
    return _C[key]


def confirm(name, f, R8s, mom, reps=20, n_shuffle=20, seed=1):
    t0 = time.time(); m = len(R8s); x = lambda s: f[s] if f.ndim == 2 else f
    p_r8 = ens(("r8", reps), [R8s[s][:, None] for s in range(m)], reps)
    p_rm = ens(("r8m", reps), [np.c_[R8s[s], mom] for s in range(m)], reps)
    p2 = np.mean(H.oof_many([np.c_[R8s[s], x(s)] for s in range(m)], "gb", reps), 0)
    p3 = np.mean(H.oof_many([np.c_[R8s[s], mom, x(s)] for s in range(m)], "gb", reps), 0)
    r = {"pair_vs_R8": H.report(p2, p_r8), "triple_vs_main": H.report(p3, p_rm), "pair_vs_main": H.report(p2, p_rm)}
    rng = np.random.default_rng(seed); X = []
    for _ in range(n_shuffle):
        pm = rng.permutation(len(mom)); X += [np.c_[R8s[s], x(s)[pm]] for s in range(m)]
    Q = H.oof_many(X, "gb", reps); S = [H.report(np.mean(Q[j * m:(j + 1) * m], 0), p_r8) for j in range(n_shuffle)]
    for key, better in (("ll", -1), ("auc_zone", 1), ("FP_at_TP10", -1)):
        v = np.array([s[key] for s in S]); r["pair_vs_R8"]["shuf_" + key] = round(float(np.median(v)), 4)
        r["pair_vs_R8"]["p_" + key] = round(float((1 + (better * v >= better * r["pair_vs_R8"][key]).sum()) / (1 + n_shuffle)), 3)
    print("confirm %s (%.0fs)\n   pair vs R8: %s\n   triple vs main: %s\n   pair vs main: %s" % (
        name, time.time() - t0, r["pair_vs_R8"], r["triple_vs_main"], r["pair_vs_main"]), flush=True)
    return r


def main(f16, out):
    warnings.filterwarnings("ignore")
    B = H.base(); t0 = time.time(); F, grp, G = collect(f16, B)
    import eval_geom
    print("labels %s: %d tasks, nonrobust/band/robust %d/%d/%d, thr %.4f; harness %s, JOBS %d" % (eval_geom.LAB, len(B["ids"]),
          (B["hard"] == 1).sum(), (B["hard"] == -1).sum(), (B["hard"] == 0).sum(), B["thr"], H.__file__, H.JOBS), flush=True)
    if QUICK:
        keep = list(F)[:60] + [k for k in REFS if k in F]; F = {k: F[k] for k in keep}
    print("%d features; groups: %s" % (len(F), {g: sum(1 for v in grp.values() if v == g) for g in sorted(set(grp.values()))}), flush=True)
    reps, n_perm, n_shuf, rc = (1, 1, 2, 1) if QUICK else (3, 10, 20, 20)
    res, nulls = screen(F, grp, reps, n_perm)
    R8s = [G["R8_o%d" % s] for s in range(8)]; mom = B["moment"]
    o = {"screen_nulls": nulls, "screen": res}
    o["R8_alone_offsets"] = H.report(ens(("r8", rc), [R8s[s][:, None] for s in range(8)], rc))
    o["main_offsets"] = H.report(ens(("r8m", rc), [np.c_[R8s[s], mom] for s in range(8)], rc), ens(("r8", rc), [R8s[s][:, None] for s in range(8)], rc))
    print("[R8] alone, offsets: %s\n[R8, moment] vs [R8], offsets: %s" % (o["R8_alone_offsets"], o["main_offsets"]), flush=True)
    order = sorted(res, key=lambda k: -res[k]["gain"])
    print("top 40 by gain over [R8]:", flush=True)
    for k in order[:40]:
        r = res[k]
        print("  %-60s %-9s gain %.4f ll %.4f zone %.3f FP10 %d p_all %.2f p_group %.2f%s" % (k[:60], r["group"], r["gain"], r["ll"],
              r["auc_zone"], r["FP_at_TP10"], r["p_all"], r["p_group"], "  (moment-like)" if r["moment_like"] else ""), flush=True)
    pick = [k for k in order if not res[k]["moment_like"]][:10] + [k for k in order if res[k]["moment_like"]][:2]
    pick += [k for k in REFS if k in F and k not in pick]
    o["confirm"] = {}
    for k in pick:
        f = F[k]
        if k.startswith("f16:") and k.endswith("_o0") and k[4:-3] + "_o1" in G:          # the R8 split: same offset as R8
            f = np.stack([G["%s_o%d" % (k[4:-3], s)] for s in range(8)])
        o["confirm"][k] = confirm(k, f, R8s, mom, rc, n_shuf)
    o["seconds"] = round(time.time() - t0)
    json.dump(o, open(out, "w"), indent=1, default=float)
    print("saved", out, o["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
