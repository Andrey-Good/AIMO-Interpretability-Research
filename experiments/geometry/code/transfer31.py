"""Exp 31, part 'transfer' (FIRST TRY, OPTIMISTIC - replaced by pool31.py): features ranked by DeepSeek + Qwen + Skywork only
(their organizer .20 labels, Stouffer Z of meta31.csv without Olmo; all three models must have the feature), scored on Olmo.
The Olmo labels choose nothing, but the other models' labels of THE SAME tasks do, and fragility is largely a property of the
task (9 of the 12 Olmo-fragile tasks are fragile on another model), so this peeks at the Olmo test tasks. pool31.py splits
by task instead.
The top K (one per Olmo group of near copies, sign from the three models) are scored on all 132 labelled Olmo tasks:
  sum   - unit-weighted sum of normal scores: AUC (plain and inside source), p by permuting the Olmo labels inside each source
          (10000 copies), LL of a 1-D logistic regression out of fold (5-fold x 20) against the constant, in %;
  lr    - logistic regression on the K features (C = 0.1, balanced, as exp 31), out of fold 5-fold x 20: AUC and LL
          (probabilities from a 1-D logistic regression on the out-of-fold scores, fitted inside each training part);
  base+ - [entropy, SFA share] + the K features, the same way (the base was chosen on Olmo labels in exp 30: optimistic).
usage: transfer31.py <olmo_tab> <org-olmo.csv> <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo31 as O
import select22 as S
from sklearn.model_selection import StratifiedKFold

KS = (1, 3, 5, 10, 20, 50)
N_PERM, REPS = 10000, 20


def oof(X, y, src, reps, C=0.1):
    """out-of-fold logits of lr_batch and out-of-fold probabilities (1-D calibration inside each training part)"""
    lab = np.flatnonzero(y >= 0); yl = (y[lab] == 1).astype(float); P = np.zeros(len(lab)); Q = np.zeros(len(lab))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(lab, yl * 2 + src[lab]):
            A, B = X[lab[tr]], X[lab[te]]
            s_tr = O.lr_batch(A[None], yl[tr], A[None], C)[0]; s_te = O.lr_batch(A[None], yl[tr], B[None], C)[0]
            mu, sd = s_tr.mean(), s_tr.std() + 1e-9
            b = fit1(((s_tr - mu) / sd), yl[tr])
            Q[te] += 1 / (1 + np.exp(-(b[0] + b[1] * (s_te - mu) / sd))) / reps; P[te] += s_te / reps
    return P, Q, yl


def fit1(x, yv, C=1.0, iters=25):
    pr = np.clip(yv.mean(), 1e-3, 1 - 1e-3); b0, b1 = np.log(pr / (1 - pr)), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(b0 + b1 * x, -30, 30))); r = p - yv; w = p * (1 - p)
        g0, g1 = r.sum(), (r * x).sum() + b1 / C; h00, h01, h11 = w.sum() + 1e-9, (w * x).sum(), (w * x * x).sum() + 1 / C
        det = h00 * h11 - h01 ** 2; b0 -= (h11 * g0 - h01 * g1) / det; b1 -= (h00 * g1 - h01 * g0) / det
    return b0, b1


def ll(p, yv):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -float((yv * np.log(p) + (1 - yv) * np.log(1 - p)).mean())


def const_oof(y, src, reps):
    lab = np.flatnonzero(y >= 0); yl = (y[lab] == 1).astype(float); Q = np.zeros(len(lab))
    for r in range(reps):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(lab, yl * 2 + src[lab]):
            Q[te] += yl[tr].mean() / reps
    return ll(Q, yl)


def main(tab, org_csv, out):
    S.low_priority(); t0 = time.time(); d = O.prepare(tab, org_csv); y, src, Z0, grp, cols = d["y"], d["src"], d["Z0"], d["grp"], d["cols"]
    lab = y >= 0; pos, neg = lab & (y == 1), lab & (y == 0); idx = {c: i for i, c in enumerate(cols)}
    rows = list(csv.DictReader(open(os.path.join(out, "meta31.csv"), encoding="utf-8")))
    z3 = {}
    for r in rows:
        zs = [float(r["z_" + m]) for m in ("deepseek", "qwen", "skywork") if r["z_" + m] != ""]
        if len(zs) == 3:
            z3[r["feature"]] = sum(zs) / np.sqrt(3)
    order, seen = [], set()
    for c in sorted(z3, key=lambda c: -abs(z3[c])):
        if c in idx and grp[idx[c]] not in seen:
            seen.add(grp[idx[c]]); order.append(c)
    llc = const_oof(y, src, REPS); res = {"ll_const": round(llc, 4), "ranked_by_other_models": [[c, round(z3[c], 2)] for c in order[:50]], "K": {}}
    rng = np.random.default_rng(31); labi = np.flatnonzero(lab); perms = []
    for _ in range(N_PERM):
        yy = y.copy()
        for g in (0, 1):
            ix = labi[src[labi] == g]; yy[ix] = y[rng.permutation(ix)]
        perms.append(yy)
    PY = np.array(perms)
    base = [idx[c] for c in O.BASE]
    for k in KS:
        sel = [idx[c] for c in order[:k]]; sg = np.sign([z3[c] for c in order[:k]])
        s = (sg[:, None] * Z0[sel]).mean(0)
        a = float(S.auc(s[None], pos, neg)[0]); a_s = float(O.auc_direct(s[None], pos, neg, src)[0])
        pn = np.array([O.auc_direct(s[None], (PY[j] == 1) & lab, (PY[j] == 0) & lab, src)[0] for j in range(N_PERM)])
        p_perm = float((1 + (pn >= a_s).sum()) / (1 + N_PERM))
        # LL of the fixed sum: 1-D logistic out of fold
        X1 = s[:, None]; _, Q1, yl = oof(X1, y, src, REPS, C=10.0)
        _, Ql, _ = oof(Z0[sel].T, y, src, REPS); Pl, _, _ = oof(Z0[sel].T, y, src, REPS)
        Pb, Qb, _ = oof(Z0[base + sel].T, y, src, REPS)
        e = dict(features=[[c, round(z3[c], 2)] for c in order[:k]],
                 sum_auc=round(a, 3), sum_auc_in_source=round(a_s, 3), sum_p_perm=round(p_perm, 4), sum_ll_gain_pct=round(100 * (llc - ll(Q1, yl)) / llc, 1),
                 lr_auc=round(float(S.auc(Pl[None], yl == 1, yl == 0)[0]), 3), lr_ll_gain_pct=round(100 * (llc - ll(Ql, yl)) / llc, 1),
                 base_plus_auc=round(float(S.auc(Pb[None], yl == 1, yl == 0)[0]), 3), base_plus_ll_gain_pct=round(100 * (llc - ll(Qb, yl)) / llc, 1))
        res["K"][str(k)] = e
        print("K=%-3d sum: AUC %.3f (inside source %.3f, p %.4f) LL %+.1f%% | lr: AUC %.3f LL %+.1f%% | base+: AUC %.3f LL %+.1f%% | %s" % (k, e["sum_auc"], e["sum_auc_in_source"],
              e["sum_p_perm"], e["sum_ll_gain_pct"], e["lr_auc"], e["lr_ll_gain_pct"], e["base_plus_auc"], e["base_plus_ll_gain_pct"], [c for c, _ in e["features"][:5]]), flush=True)
    Pb, Qb, yl = oof(Z0[base].T, y, src, REPS)
    res["base_alone"] = dict(auc=round(float(S.auc(Pb[None], yl == 1, yl == 0)[0]), 3), ll_gain_pct=round(100 * (llc - ll(Qb, yl)) / llc, 1))
    print("base alone [entropy, SFA]: AUC %.3f LL %+.1f%% (const LL %.4f)" % (res["base_alone"]["auc"], res["base_alone"]["ll_gain_pct"], llc))
    json.dump(res, open(os.path.join(out, "transfer31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
