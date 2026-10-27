"""Exp 13 evaluation: features around the first appearance of the answer vs the main model [R8, moment].
- checks: the token moment against the char moment of f10;
- add: [R8, moment, f] for every feature, screen with the family-wise null, confirm for the primary ones (R8 of the check
  phase, length of the check phase) and the three best of the screen;
- replace: R8 of a phase instead of R8, the token moment or the two phase lengths instead of the moment.
usage: eval13.py <f13.csv> <out.json>"""
import json, sys, time, numpy as np
from scipy.stats import spearmanr
import harness12 as H

f13, out = sys.argv[1:3]
B = H.base(); F = H.read_feats(f13, B); t0 = time.time(); res = {}
ok = np.isfinite(F["moment_char"]) & np.isfinite(B["moment"])
res["check"] = dict(moment_char_vs_f10_max_abs=float(np.max(np.abs(F["moment_char"][ok] - B["moment"][ok]))),
                    n_moment=int(ok.sum()), rho_moment_tok=float(spearmanr(F["moment_tok"][ok], B["moment"][ok]).statistic),
                    found_share=float(np.nanmean(F["found"])))
print(res["check"], flush=True)
skip = {"n_tok", "think_tok", "moment_char", "found"}
feats = {k: v for k, v in F.items() if k not in skip and np.isfinite(v).sum() >= 100 and np.nanstd(v) > 0}
print("features:", len(feats), sorted(feats), flush=True)
res["screen"] = H.screen(feats, reps=20, n_perm=30)
top = sorted([k for k in feats], key=lambda k: -res["screen"][k]["fast_gain"])[:3]
res["confirm"] = {}
for k in ["R8_check", "log_check"] + [t for t in top if t not in ("R8_check", "log_check")]:
    res["confirm"][k] = H.confirm(feats[k], k, reps=20, n_shuffle=100)[0]
pb = H.main_oof(20); res["replace"] = {}
designs = {"[R8_think, moment]": np.c_[F["R8_think"], B["moment"]], "[R8_check, moment]": np.c_[F["R8_check"], B["moment"]],
           "[R8_search, moment]": np.c_[F["R8_search"], B["moment"]], "[R8, moment_tok]": np.c_[B["R8"], F["moment_tok"]],
           "[R8, log_search, log_check]": np.c_[B["R8"], F["log_search"], F["log_check"]],
           "[R8_search, R8_check, moment]": np.c_[F["R8_search"], F["R8_check"], B["moment"]],
           "[R8, moment, R8_after_matched_minus_search]": np.c_[B["X"], F["R8_after_matched_minus_search"]]}
P = H.oof_many(list(designs.values()), "gb", 20)
for k, p in zip(designs, P):
    res["replace"][k] = H.report(p, pb); print(k, res["replace"][k], flush=True)
res["seconds"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1, default=float)
print("saved", out, res["seconds"], "s")
