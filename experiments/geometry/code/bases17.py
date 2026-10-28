"""Exp 17b (Andrey 28.10): the same features as an extra input to three bases, after the pair screen [R8, f]:
  main   [R8, moment]                    (the main model)
  noop   [R8_noop, moment]               (candidate 12b)
  noopW  [R8_noop, moment, W]            (+ width of the biggest of 4 clusters, exp 16)
Pruning (Andrey: cut what plainly does not work): only features with gain > 0 in the pair screen go on. This uses the labels,
so the family null below is somewhat optimistic; the best ones are checked against shuffled copies of themselves.
Screen: offset 0, 5-fold x 3; null = 10 joint row permutations (max over the pruned set -> p_all).
Confirm the 8 best per base: offset ensemble (8 offsets) x 20 reps, CI of dLL vs the base, 20 shuffled copies.
usage: bases17.py <f16.csv> <f16_noop.csv> <pairs17.json> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from pairs17 import collect, MOMENT

BASES = {"main": ["R8", "mom"], "noop": ["R8n", "mom"], "noopW": ["R8n", "mom", "W"]}


def screen(F, names, base0, reps, n_perm, seed=0):
    B = H.base(); Wsum = B["W"].sum(); t0 = time.time()
    pb = H.oof(base0, "gb", reps); lb = H.task_ll(pb).sum()
    def run(perm):
        P = H.oof_many([np.c_[base0, F[k] if perm is None else F[k][perm]] for k in names], "gb", reps)
        return P, np.array([(lb - H.task_ll(p).sum()) / Wsum for p in P])
    P, g = run(None); out = {}
    for k, p, gg in zip(names, P, g):
        r = H.report(p, pb); r.pop("ci", None); r.pop("dll", None); r["gain"] = round(float(gg), 4); out[k] = r
    print("  real pass %.0fs; base %s" % (time.time() - t0, H.report(pb)), flush=True)
    rng = np.random.default_rng(seed); G = []
    for j in range(n_perm):
        G.append(run(rng.permutation(len(base0)))[1]); print("  null %d/%d %.0fs" % (j + 1, n_perm, time.time() - t0), flush=True)
    mx = np.array(G).max(1)
    for j, k in enumerate(names):
        out[k]["p_all"] = round(float((1 + (mx >= g[j]).sum()) / (1 + n_perm)), 3)
    return out, dict(n=len(names), null_max_median=round(float(np.median(mx)), 4), best=names[int(g.argmax())], best_gain=round(float(g.max()), 4))


def confirm(f, cols, bname, mom, reps=20, n_shuffle=20, seed=1):
    m = 8; x = lambda s: f[s] if f.ndim == 2 else f
    bx = lambda s: np.column_stack([cols[c][s] for c in BASES[bname]])
    pb = np.mean(H.oof_many([bx(s) for s in range(m)], "gb", reps), 0)
    p = np.mean(H.oof_many([np.c_[bx(s), x(s)] for s in range(m)], "gb", reps), 0)
    r = H.report(p, pb); rng = np.random.default_rng(seed); X = []
    for _ in range(n_shuffle):
        pm = rng.permutation(len(mom)); X += [np.c_[bx(s), x(s)[pm]] for s in range(m)]
    Q = H.oof_many(X, "gb", reps); S = [H.report(np.mean(Q[j * m:(j + 1) * m], 0), pb) for j in range(n_shuffle)]
    for key, better in (("ll", -1), ("auc_zone", 1), ("FP_at_TP10", -1)):
        v = np.array([s[key] for s in S]); r["shuf_" + key] = round(float(np.median(v)), 4)
        r["p_" + key] = round(float((1 + (better * v >= better * r[key]).sum()) / (1 + n_shuffle)), 3)
    r["base"] = H.report(pb)
    return r


def main(f16, f16n, pairs_json, out):
    warnings.filterwarnings("ignore")
    B = H.base(); t0 = time.time(); F, grp, G = collect(f16, B)
    N = H.read_feats(f16n, B); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B); mom = B["moment"]
    cols = {"R8": [R["R8_off%d" % s] for s in range(8)], "R8n": [R["R8_noop_off%d" % s] for s in range(8)],
            "W": [G["km4_wid_big_o%d" % s] for s in range(8)], "mom": [mom] * 8}
    pr = json.load(open(pairs_json))["screen"]
    names = [k for k in F if k in pr and pr[k]["gain"] > 0]
    print("%d of %d features kept (gain > 0 in the pair screen)" % (len(names), len(F)), flush=True)
    res = {"kept": len(names), "bases": {}}
    for bname, bc in BASES.items():
        print("base %s = %s" % (bname, bc), flush=True)
        base0 = np.column_stack([cols[c][0] for c in bc])
        sc, nl = screen(F, names, base0, 3, 10)
        order = sorted(sc, key=lambda k: -sc[k]["gain"])
        for k in order[:15]:
            r = sc[k]; print("  %-58s gain %.4f ll %.4f zone %.3f FP10 %d p_all %.2f%s" % (k[:58], r["gain"], r["ll"], r["auc_zone"],
                  r["FP_at_TP10"], r["p_all"], " (moment-like)" if MOMENT.search(k) else ""), flush=True)
        conf = {}
        for k in [k for k in order if not MOMENT.search(k)][:8]:
            f = F[k]
            if k.startswith("f16:") and k.endswith("_o0") and k[4:-3] + "_o1" in G:
                f = np.stack([G["%s_o%d" % (k[4:-3], s)] for s in range(8)])
            conf[k] = confirm(f, cols, bname, mom); c = conf[k]
            print("  confirm %-50s ll %.4f dll %+.4f [%+.4f; %+.4f] zone %.3f FP10 %d p_ll %.3f p_zone %.3f" % (k[:50], c["ll"], c["dll"],
                  c["ci"][0], c["ci"][1], c["auc_zone"], c["FP_at_TP10"], c["p_ll"], c["p_auc_zone"]), flush=True)
        res["bases"][bname] = {"null": nl, "top": {k: sc[k] for k in order[:40]}, "confirm": conf}
        json.dump(res, open(out, "w"), indent=1, default=float)
    res["seconds"] = round(time.time() - t0); json.dump(res, open(out, "w"), indent=1, default=float)
    print("saved", out, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
