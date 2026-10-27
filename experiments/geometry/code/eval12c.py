"""Exp 12c: the main model jumps when the 8-token block borders move by 1-7 tokens (R8 changes by ~0.3%, LL 0.192-0.215).
A model that does not depend on the arbitrary border offset: the main model is fitted with R8 of every offset s = 0..7 and
the 8 out-of-fold probabilities are averaged ('offset ensemble'). Same for R8 without operator tokens. Same folds as always.
Also: how much the metrics of the main model move between offsets (the noise floor for comparing R8 variants).
usage: eval12c.py <f12b.csv> <out.json>"""
import json, sys, numpy as np
import harness12 as H

f12b, out = sys.argv[1:3]
B = H.base(); F = H.read_feats(f12b, B); mo = B["moment"]; pb = H.main_oof(20); res = {}
for tag in ("R8", "R8_noop"):
    P = H.oof_many([np.c_[F["%s_off%d" % (tag, s)], mo] for s in range(8)], "gb", 20)
    rep = [H.report(p, pb) for p in P]
    res[tag + "_by_offset"] = {m: [r[m] for r in rep] for m in ("ll", "auc", "auc_zone", "TP", "FP", "FP_at_TP10")}
    pe = np.mean(P, 0); res[tag + "_offset_ensemble"] = H.report(pe, pb); res["_p_" + tag] = pe
    print(tag, "by offset:", res[tag + "_by_offset"], "\n  ensemble:", res[tag + "_offset_ensemble"], flush=True)
res["noop_ens_vs_R8_ens"] = H.report(res["_p_R8_noop"], res["_p_R8"])
print("noop ensemble vs R8 ensemble:", res["noop_ens_vs_R8_ens"], flush=True)
np.save(out.replace(".json", "_oof.npy"), np.vstack([res.pop("_p_R8"), res.pop("_p_R8_noop")]))
json.dump(res, open(out, "w"), indent=1, default=float)
print("saved", out)
