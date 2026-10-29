"""Exp 24 (Andrey 29.10): do the DeepSeek candidates beat the main model on the organizer-style labels (thresholds .10/.20/.30)?
Variants, named in advance (no new selection), each = mean of the 8 block-border-offset models, depth-2 boosting (main_model.PARAMS):
  main [R8, moment] | c1 [R8 without math signs, moment] | c2 c1 + W (width of the biggest of 4 clusters) | c3 c1 + f1 f2 f3 (returns, exp 17)
Label sets: ours (soft, as always) and org .10/.20/.30: nonrobust = 1, robust = 0 (weight 1), excluded = weight 0 (kept in the folds).
Out of fold, 5-fold x 20, folds stratified by robust / nonrobust / excluded. Metrics on the non-excluded tasks: LL, AUC,
FP at catching 70% of the nonrobust, AUC of only the 'new' positives (our band tasks) against robust, dLL vs main with bootstrap CI.
Nulls: c2 / c3 with the added features' rows permuted jointly (50 copies) -> is the gain over c1 more than noise inputs give?
Per offset: on how many of the 8 offsets c1 beats main.
usage: org24.py <org-deepseek.csv> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from eval16 import resid
from select22 import low_priority
from sklearn.metrics import roc_auc_score

N_SHUF = 50; REPS = 20


def label_sets(org_csv, B):
    O = {r["task_id"]: r for r in csv.DictReader(open(org_csv, encoding="utf-8"))}
    sets = {"ours": dict(soft=B["soft"], W=B["W"], hard=B["hard"], strat=B["strat"])}
    for thr in ("0.10", "0.20", "0.30"):
        y = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_" + thr]] for t in B["ids"]])
        sets["org " + thr] = dict(soft=(y == 1).astype(float), W=(y >= 0).astype(float), hard=y, strat=np.where(y == -1, 2, y))
    return sets


def metrics(p, L, B, p_main=None):
    h, W = L["hard"], L["W"]; m = h >= 0; pos = h == 1; neg = h == 0
    l = -W * (L["soft"] * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - L["soft"]) * np.log(np.clip(1 - p, 1e-4, 1)))
    k = int(np.ceil(0.7 * pos.sum())); pk = np.sort(p[pos])[::-1][k - 1]
    new = pos & (B["hard"] == -1)                              # positives that are band in our labels
    r = dict(ll=round(l.sum() / W.sum(), 4), auc=round(roc_auc_score(h[m], p[m]), 3), k70=k, FP_at_70=int((p[neg] >= pk).sum()))
    if new.sum() >= 3:
        r["auc_new_pos"] = round(roc_auc_score(np.r_[np.ones(new.sum()), np.zeros(neg.sum())], np.r_[p[new], p[neg]]), 3)
    if p_main is not None:
        lm = -W * (L["soft"] * np.log(np.clip(p_main, 1e-4, 1 - 1e-4)) + (1 - L["soft"]) * np.log(np.clip(1 - p_main, 1e-4, 1)))
        d = l - lm; idx = np.flatnonzero(W > 0); bt = np.random.default_rng(0).choice(idx, (2000, len(idx)))
        bs = d[bt].sum(1) / W[bt].sum(1)
        r["dll_main"] = round(d.sum() / W.sum(), 4); r["ci"] = [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
    return r


def main(org_csv, out):
    low_priority(); t0 = time.time(); B = H.base(); B0 = dict(B)
    R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B); G = H.read_feats(os.path.join(H.TAB, "f16.csv"), B)
    S = H.read_feats(os.path.join(H.TAB, "f14_sent.csv"), B); T = H.read_feats(os.path.join(H.TAB, "f14_L36.csv"), B); mom = B["moment"]
    F = np.c_[S["sent_sp_tr_old_per1k"], S["sent_sp_tr_same_share"], resid(T["p8_sp1_tr_same_dsur"], B["loglen"])]
    X = {"main": lambda s, pm=None: np.c_[R["R8_off%d" % s], mom],
         "c1": lambda s, pm=None: np.c_[R["R8_noop_off%d" % s], mom],
         "c2": lambda s, pm=None: np.c_[R["R8_noop_off%d" % s], mom, G["km4_wid_big_o%d" % s] if pm is None else G["km4_wid_big_o%d" % s][pm]],
         "c3": lambda s, pm=None: np.c_[R["R8_noop_off%d" % s], mom, F if pm is None else F[pm]]}
    res = {"seconds": None, "labels": {}}
    for lname, L in label_sets(org_csv, B0).items():
        H._CACHE["B"] = dict(B0, **L)                         # oof_many trains on base() soft / W / strat
        P = H.oof_many([X[v](s) for v in X for s in range(8)], "gb", REPS)
        per = {v: P[i * 8:(i + 1) * 8] for i, v in enumerate(X)}; ens = {v: np.mean(per[v], 0) for v in X}
        r = {v: metrics(ens[v], L, B0, None if v == "main" else ens["main"]) for v in X}
        r["c1"]["offsets_c1_beats_main"] = int(sum(metrics(a, L, B0)["ll"] < metrics(b, L, B0)["ll"] for a, b in zip(per["c1"], per["main"])))
        rng = np.random.default_rng(1)
        for v in (("c2", "c3") if lname != "ours" else ()):          # ours: shuffles done in exp 17
            perms = [rng.permutation(len(mom)) for _ in range(N_SHUF)]
            Q = H.oof_many([X[v](s, pm) for pm in perms for s in range(8)], "gb", REPS)
            q = [metrics(np.mean(Q[j * 8:(j + 1) * 8], 0), L, B0) for j in range(N_SHUF)]
            for key, b in (("ll", -1), ("auc", 1), ("FP_at_70", -1), ("auc_new_pos", 1)):
                if key in r[v]:
                    vals = np.array([x[key] for x in q])
                    r[v]["shuf_" + key] = round(float(np.median(vals)), 4)
                    r[v]["p_" + key] = round(float((1 + (b * vals >= b * r[v][key]).sum()) / (1 + N_SHUF)), 3)
        h = L["hard"]
        res["labels"][lname] = dict(n_pos=int((h == 1).sum()), n_neg=int((h == 0).sum()), n_excl=int((h == -1).sum()), variants=r)
        print("%s: pos %d neg %d excl %d (%.0fs)" % (lname, (h == 1).sum(), (h == 0).sum(), (h == -1).sum(), time.time() - t0), flush=True)
        for v in X:
            print("  %-4s %s" % (v, r[v]), flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
