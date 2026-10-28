"""Exp 20 (Andrey's question 28.10: 'does anything beat source + length by a few percentage points?'): every single feature of the
wave-1 screen as a third input to the logistic regression [task source, log length] (lr2, the best model type on Qwen),
5-fold CV x 3. For each feature: gain in AUC (percentage points; nonrobust vs robust and nonrobust + band vs robust) and change
in LL against [source, length] alone. Null: the rows of all features permuted jointly (3 copies; correlations between features
kept) -> how many features pass each threshold by chance.
usage: beyond20.py <tab_dir> <labels.csv> <screen_features.csv> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models19 as M

PP = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)         # AUC gain thresholds, percentage points


def run(d, feats, perm=None, reps=3):
    e = dict(d); e["reps"] = reps; B = np.c_[d["src"], d["loglen"]]
    jobs = {"base": ([B], "lr2", False)}
    for f in feats:
        x = M.feat(d, f); x = x[perm] if perm is not None else x
        jobs[f] = ([np.c_[B, x]], "lr2", False)
    P = M.oof(e, jobs); R = {k: M.report(d, p) for k, p in P.items()}; b = R["base"]
    return {f: dict(d_auc_nr=100 * (R[f]["auc_nr"] - b["auc_nr"]), d_auc_nrb=100 * (R[f]["auc_nrb"] - b["auc_nrb"]),
                    d_ll_pct=100 * (R[f]["ll"] - b["ll"]) / b["ll"], auc_nr=R[f]["auc_nr"], auc_nrb=R[f]["auc_nrb"]) for f in feats}, b


def main(tab, lab, scr, out):
    t0 = time.time(); d = M.load(tab, lab)
    rows = list(csv.DictReader(open(scr, encoding="utf-8")))
    feats = [r["feature"] for r in rows if float(r["nan_share"]) <= 0.3 and np.isfinite(M.feat(d, r["feature"])).mean() >= 0.7]
    fam = {r["feature"]: r["family"] for r in rows}
    real, base = run(d, feats); print("real done: %d features, base [source, length]: %s  %.0fs" % (len(feats), base, time.time() - t0), flush=True)
    rng = np.random.default_rng(5); nulls = []
    for k in range(3):
        g, _ = run(d, feats, rng.permutation(d["n"])); nulls.append(g); print("null %d done %.0fs" % (k, time.time() - t0), flush=True)
    res = {"base": base, "n_features": len(feats), "counts": {}}
    for m in ("d_auc_nr", "d_auc_nrb"):
        res["counts"][m] = {pp: dict(real=sum(v[m] >= pp for v in real.values()), null=[sum(v[m] >= pp for v in g.values()) for g in nulls]) for pp in PP}
    res["counts"]["d_ll_pct"] = {pp: dict(real=sum(v["d_ll_pct"] <= -pp for v in real.values()), null=[sum(v["d_ll_pct"] <= -pp for v in g.values()) for g in nulls])
                                 for pp in (1, 2, 3, 4, 5, 7, 10)}
    for m in ("d_auc_nr", "d_auc_nrb"):
        res["best_" + m] = [(f, round(v[m], 1), round(v["d_auc_nrb" if m == "d_auc_nr" else "d_auc_nr"], 1), round(v["d_ll_pct"], 1), fam.get(f, ""))
                            for f, v in sorted(real.items(), key=lambda kv: -kv[1][m])[:15]]
    res["features"] = {f: {k: round(x, 3) for k, x in v.items()} | {"family": fam.get(f, "")} for f, v in real.items()}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("\nbase [source, length] AUC nr %.3f, nr+band %.3f, LL %.4f" % (base["auc_nr"], base["auc_nrb"], base["ll"]))
    for m, name in (("d_auc_nr", "AUC nonrobust vs robust"), ("d_auc_nrb", "AUC nonrobust+band vs robust")):
        print("\n%s: features with gain >= X p.p. (real | 3 permuted copies)" % name)
        for pp in PP:
            c = res["counts"][m][pp]; print("  >= %2d p.p.: %4d | %s" % (pp, c["real"], c["null"]))
        print("  best:", res["best_" + m][:5])
    print("\nLL better by >= X%% (real | permuted):", {pp: (c["real"], c["null"]) for pp, c in res["counts"]["d_ll_pct"].items()})
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
