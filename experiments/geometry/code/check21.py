"""Exp 21: the check named before the run (21-skywork-olmo/README.md) on one more model's labels. Nothing is chosen here.
Features (expected side): moment (> 0.5), MSD at lag 128 (< 0.5), length of transits between clusters minus surrogate (> 0.5),
R8 (> 0.5), R8 without math signs (> 0.5). Source-controlled AUC (screen19.Screen.auc_s; nonrobust + band and nonrobust only)
with a one-sided p from 5000 label permutations inside each source.
Models (lr2 = logistic regression L2; 5-fold CV x 20): A [MSD lag 128, transit length], B [MSD lag 128, moment, transit length],
C [moment, length], D DeepSeek's main model [R8, moment] as fitted there (boosting depth 2, leaf 20, 8 block offsets) and lr2.
Against the constant and against lr2 on [source, length], 95% bootstrap CI.
usage: check21.py <tab_dir> <labels.csv> <org.csv> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models19 as M
import screen19 as S19

FEATS = [("moment", "af_final_first_rel", +1), ("MSD lag 128", "A36_msd_lag128", -1), ("transit length - surrogate", "p8_sp_tr_len_dsur", +1),
         ("R8", "A36_R_w8", +1), ("R8 without math signs", "R8_noop_ph", +1),
         # named 28.10 22:50 from the Qwen + Skywork meta-screen, for Olmo only (on Qwen / Skywork they are not a test)
         ("cluster count, 8-token points, time-free", "p8_st_hd_k", +1), ("cluster visits, 32-token points", "p32_hd_n_visits", +1),
         ("R8 inside clusters / on transits", "p8_sp1_R8_in_over_tr", +1)]


def main(tab, lab, org, out):
    t0 = time.time(); d = M.load(tab, lab); d["reps"] = 20
    ids, cols, fam, data = S19.load_tables(tab); assert ids == d["ids"]
    hard, soft, orgl = S19.labels(lab, org, ids); src = np.array([t.startswith("text_") for t in ids]).astype(int)
    sc = S19.Screen(hard, soft, orgl, data["loglen"], 5000, src); nr, rb, bd = hard == 1, hard == 0, hard == -1
    res = {"n": len(ids), "nonrobust": int(nr.sum()), "band": int(bd.sum()), "features": {}}
    for name, col, side in FEATS:
        f = M.feat(d, col); r = {}
        for tag, pos in (("nr+band", nr | bd), ("nr", nr)):
            a = sc.auc_s(f, pos, rb); real = a[0]; null = a[1:][np.isfinite(a[1:])]
            p = float((1 + (side * (null - 0.5) >= side * (real - 0.5)).sum()) / (1 + len(null)))
            r[tag] = dict(auc=round(float(real), 3), p_one_sided=round(p, 4), z=round(float(norm.isf(p)), 3))
        res["features"][name] = r; print("%-28s %s" % (name, r), flush=True)
    c = float(np.average(d["soft"], weights=d["W"])); const = np.full(d["n"], c)
    off = lambda names: [np.column_stack([d[n][:, s] if d[n].ndim == 2 else d[n] for n in names]) for s in range(8)]
    col = lambda *names: [np.column_stack([M.feat(d, n) for n in names])]
    jobs = {"source + length | lr2": (col("src", "loglen"), "lr2", False),
            "A [MSD128, transit] | lr2": (col("A36_msd_lag128", "p8_sp_tr_len_dsur"), "lr2", False),
            "B [MSD128, moment, transit] | lr2": (col("A36_msd_lag128", "af_final_first_rel", "p8_sp_tr_len_dsur"), "lr2", False),
            "C [moment, length] | lr2": (col("af_final_first_rel", "loglen"), "lr2", False),
            "D [R8, moment] | DeepSeek boosting": (off(["R8o", "mom"]), "gb2ds", False),
            "D [R8, moment] | lr2": (off(["R8o", "mom"]), "lr2", False)}
    P = M.oof(d, jobs); res["models"] = {}
    for k, p in P.items():
        res["models"][k] = r = M.report(d, p, {"const": const, "srclen": P["source + length | lr2"]})
        print("%-40s %s" % (k, r), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved", out, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
