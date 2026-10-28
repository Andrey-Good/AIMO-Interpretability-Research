"""Exp 20 (Andrey 28.10: 'how many features beat the baseline by 1, 2, ... percentage points?'), single features, fast version.
For every feature of the wave-1 screen: its source-controlled AUC (screen19.Screen.auc_s; direction-free: max(AUC, 1 - AUC)),
minus the source-controlled AUC of the answer length, in percentage points; for nonrobust vs robust and nonrobust + band vs
robust. Counts of features at >= 1, 2, ... p.p. for the real labels and for labels permuted inside each source (200 copies:
median and 95th percentile of the count) -> how fast the count falls and how much of it chance gives.
usage: pp20.py <tab_dir> <labels.csv> <org.csv> <out.json> [n_perm=200]"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen19 as S19

PP = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20)


def main(tab, lab, org, out, n_perm="200"):
    t0 = time.time(); ids, cols, fam, data = S19.load_tables(tab); hard, soft, orgl = S19.labels(lab, org, ids)
    fam = dict(zip(cols, fam)); cols = [c for c in cols if np.isfinite(data[c]).mean() >= 0.7 and np.nanstd(data[c]) > 0]
    src = np.array([t.startswith("text_") for t in ids]).astype(int)
    sc = S19.Screen(hard, soft, orgl, data["loglen"], int(n_perm), src)
    nr, rb, bd = hard == 1, hard == 0, hard == -1
    res = {"n_features": len(cols), "n_perm": int(n_perm)}
    for name, pos in (("nr", nr), ("nrb", nr | bd)):
        base = sc.auc_s(data["loglen"], pos, rb)                      # length's own AUC in every permutation
        A = np.vstack([sc.auc_s(data[c], pos, rb) for c in cols])      # features x (1 + n_perm)
        A = np.maximum(A, 1 - A); gain = 100 * (A - base[0])               # p.p. over the REAL length AUC (also for permuted labels)
        counts = {}
        for pp in PP:
            k = (gain >= pp).sum(0); counts[pp] = dict(real=int(k[0]), perm_median=float(np.median(k[1:])), perm_p95=float(np.percentile(k[1:], 95)))
        order = np.argsort(-gain[:, 0])
        res[name] = dict(length_auc=round(float(base[0]), 3), counts=counts,
                         top=[(cols[j], round(float(A[j, 0]), 3), round(float(gain[j, 0]), 1), fam[cols[j]]) for j in order[:15]])
        print("\n%s vs robust (length AUC %.3f): features with AUC >= length + X p.p.  real | chance median / 95%%" % (name, base[0]))
        for pp in PP:
            c = counts[pp]; print("  +%2d p.p.: %5d | %6.0f / %6.0f" % (pp, c["real"], c["perm_median"], c["perm_p95"]))
        print("  top 5:", res[name]["top"][:5], flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:])
