"""Exp 17c (Andrey 28.10): candidate [R8_noop, moment] + the three best 'returns' features together, offset ensemble.
f1 = moves to an old cluster per 1000 tokens (sentences, stays sp); f2 = share of moves back into the same cluster (sentences, sp);
f3 = moves back into the same cluster, 8-token points, strict stays, real - surrogate, residual on length.
All three were picked from the 811-feature search of 17b, so the numbers are optimistic; the shuffle null permutes all three rows jointly.
usage: returns17.py <out.json>"""
import os, sys, json, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from eval16 import resid

B = H.base(); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B); S = H.read_feats(os.path.join(H.TAB, "f14_sent.csv"), B)
L = H.read_feats(os.path.join(H.TAB, "f14_L36.csv"), B); mom = B["moment"]
F = {"f1 old/1k sent": S["sent_sp_tr_old_per1k"], "f2 same share sent": S["sent_sp_tr_same_share"],
     "f3 same p8 dsur|r": resid(L["p8_sp1_tr_same_dsur"], B["loglen"])}
Rn = [R["R8_noop_off%d" % s] for s in range(8)]; Rm = [R["R8_off%d" % s] for s in range(8)]
ens = lambda Xs, reps=20, kw=None: np.mean(H.oof_many(Xs, "gb", reps, kw), 0)
p_main = H.main_oof_ens(20, r8="R8"); p_cand = ens([np.c_[Rn[s], mom] for s in range(8)])
out = {"main": H.report(p_main), "candidate": H.report(p_cand, p_main)}
names = list(F); sets = [list(c) for k in (1, 2, 3) for c in itertools.combinations(names, k)]
for c in sets:
    X = lambda s, perm=None: np.c_[Rn[s], mom] if not c else np.column_stack([Rn[s], mom] + [F[k] if perm is None else F[k][perm] for k in c])
    p = ens([X(s) for s in range(8)]); r = H.report(p, p_main); r["vs_candidate"] = H.report(p, p_cand)["dll"]
    out[" + ".join(c)] = r
    print("%-60s ll %.4f dll_main %+.4f [%+.4f; %+.4f] vs_cand %+.4f auc %.3f zone %.3f TP %d FP %d FP10 %d" % (" + ".join(c), r["ll"], r["dll"],
          r["ci"][0], r["ci"][1], r["vs_candidate"], r["auc"], r["auc_zone"], r["TP"], r["FP"], r["FP_at_TP10"]), flush=True)
for depth in (3,):
    p = ens([np.column_stack([Rn[s], mom] + [F[k] for k in names]) for s in range(8)], kw={"max_depth": depth})
    out["all three, depth %d" % depth] = r = H.report(p, p_main); print("all three depth 3:", r, flush=True)
rng = np.random.default_rng(1); Q = []
for _ in range(20):
    pm = rng.permutation(len(mom)); Q.append(ens([np.column_stack([Rn[s], mom] + [F[k][pm] for k in names]) for s in range(8)]))
q = [H.report(x, p_main) for x in Q]; full = out[" + ".join(names)]
out["shuffle_all_three"] = {k: dict(median=float(np.median([x[k] for x in q])), p=float((1 + sum((b * x[k] >= b * full[k]) for x in q)) / 21))
                            for k, b in (("ll", -1), ("auc_zone", 1), ("FP_at_TP10", -1))}
print("shuffled all three:", out["shuffle_all_three"], flush=True)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
