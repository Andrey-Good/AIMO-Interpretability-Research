"""Exp 12 evaluation: R8 variants without / only on junk tokens vs the main model [R8, moment].
- replace: the variant instead of R8 in the main model, [variant, moment], 5-fold x 20, dLL vs main with bootstrap CI;
- add: [R8, moment, variant] screen with the family-wise null, then confirm for the two primary variants;
- control: the same replace run for each of the 10 random removals of as many tokens as the task has junk.
usage: eval12.py <f12.csv> <out.json>"""
import json, sys, time, numpy as np
import harness12 as H

f12, out = sys.argv[1:3]
B = H.base(); F = H.read_feats(f12, B); t0 = time.time()
res = {"check_R8_all_vs_table_max_abs": float(np.nanmax(np.abs(F["R8_all"] - B["R8"])))}
print("R8_all vs table:", res["check_R8_all_vs_table_max_abs"], flush=True)
pb = H.main_oof(20)

VAR = ["R8_all", "R8_all_pos", "R8_nojunk_glue", "R8_nojunk_pos", "R8_junk_glue", "R8_junk_pos", "R8_rand_glue", "R8_rand_pos",
       "R8_blank_tok", "R4_blank_tok", "R8_noblank_glue"] + ["R8_without_" + k for k in ("word", "digit", "mathop", "bracket", "mixed", "punct", "space")] \
      + ["R8_only_" + k for k in ("word", "digit", "mathop", "bracket", "mixed", "punct", "space")]
L27 = ["R8_all_L27", "R8_nojunk_glue_L27", "R8_nojunk_pos_L27", "R8_junk_glue_L27", "R8_rand_glue_L27", "R8_rand_pos_L27"]

# 1) replace R8 by the variant (full reps): the direct comparison asked for
P = H.oof_many([np.c_[F[k], B["moment"]] for k in VAR + L27], "gb", 20)
res["replace"] = {}
for k, p in zip(VAR + L27, P):
    res["replace"][k] = dict(H.single(F[k]), **H.report(p, pb))
    print("%-22s %s" % (k, res["replace"][k]), flush=True)

# 2) random-removal control: each of the 10 seeds separately, glue and pos, layers 36 and 27
res["random"] = {}
for kind, L in (("glue", ""), ("pos", ""), ("glue", "_L27"), ("pos", "_L27")):
    ks = ["rand%d_%s%s" % (s, kind, L) for s in range(10)]
    Pr = H.oof_many([np.c_[F[k], B["moment"]] for k in ks], "gb", 20)
    reps = [dict(H.single(F[k]), **H.report(p, pb)) for k, p in zip(ks, Pr)]
    tgt = res["replace"]["R8_nojunk_%s%s" % (kind, L)]
    summ = {m: dict(min=float(np.nanmin([r[m] for r in reps])), median=float(np.nanmedian([r[m] for r in reps])),
                    max=float(np.nanmax([r[m] for r in reps])), nojunk=tgt[m]) for m in ("auc", "auc_zone", "ll", "FP_at_TP10", "dll")}
    res["random"][kind + L] = summ
    print("random %s%s: %s" % (kind, L, summ), flush=True)

# 3) add the variant as a third input: screen with the family-wise null, then confirm the two primary ones
ADD = [k for k in VAR if k != "R8_all"]
res["add_screen"] = H.screen({k: F[k] for k in ADD}, reps=20, n_perm=30)
for k in ("R8_nojunk_glue", "R8_nojunk_pos"):
    res["add_confirm_" + k] = H.confirm(F[k], k, reps=20, n_shuffle=100)[0]
res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1, default=float)
print("saved", out, res["seconds"], "s")
