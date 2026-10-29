"""Exp 27 (Andrey 29.10): which combination of the five Qwen features that passed exps 25-26 is best.
Features: moment, memory path (MSD lag 128), cluster count (p8_st_hd_k), 'Wait' (hes_wait), jumps (jtop_w16_x).
1. All 31 subsets (5, 4, 3, 2, 1), lr2 (L2, C = 1 as in exps 22-26):
   a) out of fold 5-fold x 20 on our labels, organizer .10 and .20 (excluded = weight 0): LL and AUC nonrobust vs robust;
   b) small train / big test (exp 26): k nonrobust + 35 robust in training, the rest is the test, 500 splits; median test AUC
      and the share of splits where the subset beats the start [MSD, moment] on the same split.
2. L1 on all five at C = 0.01 ... 10 (liblinear, as select22.l1_fit): which inputs drop out (fit on all tasks), and the same
   CV / split numbers as above.
3. Nested choice (honesty of 'best of 31'): inside each outer training fold the subset with the best inner CV log-loss
   (5-fold x 2) is picked and predicts the outer fold; outer 5-fold x 10.
usage: combo27.py <qwen_tab> <labels-qwen.csv (ours)> <labels-org dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import models19 as M
import select22 as S
from sklearn.model_selection import StratifiedKFold

FEATS = {"moment": "af_final_first_rel", "memory path": "A36_msd_lag128", "cluster count": "p8_st_hd_k", "Wait": "hes_wait", "jumps": "jtop_w16_x"}
NAMES = list(FEATS)
SUBSETS = [c for m in range(1, 6) for c in itertools.combinations(range(5), m)]
START = (0, 1)
CS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
N_SPLIT, M_NEG, REPS = 500, 35, 20
PLANS = {"ours": 2, "org 0.10": 3, "org 0.20": 2}
label = lambda c: " + ".join(NAMES[i] for i in c)


def l1_pred(A, s, w, B, C):
    m = S.l1_fit(A, s, w, C)
    return m.predict_proba(B)[:, 1], m.coef_[0]


def cv_l1(X, L, C, reps):
    P = np.zeros(len(L["s"]))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, L["strat"]):
            A, B = H._prep(X[tr], X[te]); P[te] += l1_pred(A, L["s"][tr], L["w"][tr], B, C)[0] / reps
    return P


def splits(X, y, k, seed):
    """test AUC of every subset and every L1 C on N_SPLIT small-train / big-test splits"""
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.full((N_SPLIT, len(SUBSETS) + len(CS)), np.nan)
    for j in range(N_SPLIT):
        tr = np.r_[rng.choice(pos, k, replace=False), rng.choice(neg, M_NEG, replace=False)]; te = np.setdiff1d(np.r_[pos, neg], tr)
        A, B = H._prep(X[tr], X[te]); yt = y[tr].astype(float); one = np.ones(len(tr))
        for i, c in enumerate(SUBSETS):
            out[j, i] = S.auc(S.lr2(A[None][:, :, list(c)], yt, one, B[None][:, :, list(c)])[0], y[te] == 1, y[te] == 0)[0]
        for i, C in enumerate(CS):
            out[j, len(SUBSETS) + i] = S.auc(l1_pred(A, yt, one, B, C)[0], y[te] == 1, y[te] == 0)[0]
    return out


def nested(X, L, outer_reps=10):
    P = np.zeros(len(L["s"])); picks = {}
    for r in range(outer_reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(X, L["strat"]):
            Li = {k: v[tr] for k, v in L.items()}
            best = SUBSETS[int(np.argmin(S.ll(S.cv(X[tr], SUBSETS, Li, 2), Li)))]
            picks[label(best)] = picks.get(label(best), 0) + 1
            A, B = H._prep(X[tr][:, list(best)], X[te][:, list(best)])
            P[te] += S.lr2(A[None], L["s"][tr], L["w"][tr], B[None])[0] / outer_reps
    return P, dict(sorted(picks.items(), key=lambda x: -x[1]))


def main(tab, ours, orgdir, out):
    S.low_priority(); t0 = time.time(); res = {"features": FEATS, "labels": {}}
    for lname, k in PLANS.items():
        d = M.load(tab, ours if lname == "ours" else os.path.join(orgdir, "labels-qwen-org%s.csv" % lname[4:]))
        if lname != "ours":
            d["hard"] = np.where(d["W"] == 0, -1, d["hard"])
        L = dict(s=d["soft"], w=d["W"], hard=d["hard"], strat=d["strat"]); y = d["hard"]; pos, neg = y == 1, y == 0
        X = np.column_stack([M.feat(d, FEATS[n]) for n in NAMES])
        P = S.cv(X, SUBSETS, L, REPS); lls = S.ll(P, L); aucs = S.auc(P, pos, neg)
        Pl = [cv_l1(X, L, C, REPS) for C in CS]
        A0, _ = H._prep(X, X); coefs = {str(C): [round(float(v), 3) for v in S.l1_fit(A0, L["s"], L["w"], C).coef_[0]] for C in CS}
        Q = splits(X, y, k, 27); si = SUBSETS.index(START)
        r = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()), train_nonrobust=k, subsets={}, l1={})
        for i, c in enumerate(SUBSETS):
            r["subsets"][label(c)] = dict(n=len(c), ll=round(float(lls[i]), 4), auc=round(float(aucs[i]), 3),
                                          test_auc=round(float(np.nanmedian(Q[:, i])), 3), beats_start=round(float(np.nanmean(Q[:, i] > Q[:, si])), 3))
        for i, C in enumerate(CS):
            q = Q[:, len(SUBSETS) + i]
            r["l1"][str(C)] = dict(ll=round(float(S.ll(Pl[i], L)), 4), auc=round(float(S.auc(Pl[i], pos, neg)[0]), 3), coef=dict(zip(NAMES, coefs[str(C)])),
                                   test_auc=round(float(np.nanmedian(q)), 3), beats_start=round(float(np.nanmean(q > Q[:, si])), 3))
        Pn, picks = nested(X, L)
        r["nested"] = dict(ll=round(float(S.ll(Pn, L)), 4), auc=round(float(S.auc(Pn, pos, neg)[0]), 3), picks=picks)
        res["labels"][lname] = r
        print("%s: %d nonrobust / %d robust (%.0fs)" % (lname, pos.sum(), neg.sum(), time.time() - t0), flush=True)
        for nm, e in sorted(r["subsets"].items(), key=lambda x: x[1]["ll"]):
            print("  %-50s ll %.4f auc %.3f | test auc %.3f beats start %.2f" % (nm, e["ll"], e["auc"], e["test_auc"], e["beats_start"]), flush=True)
        for C, e in r["l1"].items():
            print("  L1 C=%-5s ll %.4f auc %.3f | test auc %.3f beats start %.2f | %s" % (C, e["ll"], e["auc"], e["test_auc"], e["beats_start"], e["coef"]), flush=True)
        print("  nested choice: ll %.4f auc %.3f picks %s" % (r["nested"]["ll"], r["nested"]["auc"], picks), flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
