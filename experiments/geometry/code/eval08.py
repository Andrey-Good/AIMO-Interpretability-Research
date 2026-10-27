"""Exp 08-10 eval: every new feature instead of R8 (len+feat) and on top of len+R8, three ways:
- boosted stumps (as in 04-07): len+R8+feat vs len+R8;
- low-capacity logistic regression on standardised [len, R8, feat] vs [len, R8] (the other AI's suggestion);
- correction only inside the risk zone R8 > 2.19: logistic on [logit of the len+R8 stumps forecast, feat] vs the same without feat.
usage: eval08.py <f209_plus.csv> <out.json> <feats.csv> [<feats.csv> ...] [--reps N] [--only a,b] [--null N]
--null N: for each feature also N shuffled copies (whole pipeline) -> p = share of shuffles with dLL <= real (lr and zone)."""
import csv, json, sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from r8_anatomy import stumps, oof, soft_lr_raw
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr

opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
pos = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and not sys.argv[i - 1].startswith("--")]
REPS, ONLY, NULL = int(opt("--reps", 10)), opt("--only", None), int(opt("--null", 0))
L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
ids, names, X = E.load(pos[0], L); hard, soft, W, _ = E.targets(ids, L)
strat = np.where(hard == -1, 2, hard); LN = X[:, names.index("loglen")]; R8 = X[:, names.index("A36_R_w8")]
feats = {"R8_36m27": R8 - X[:, names.index("A27_R_w8")], "R8_36d27": R8 / X[:, names.index("A27_R_w8")]}
for path in pos[2:]:
    T = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    for k in next(iter(T.values())):
        if k not in ("i", "task_id", "R8"):
            feats[k] = np.array([float(T[t][k]) if T[t][k] not in ("", "nan") else np.nan for t in ids])
if ONLY:
    feats = {k: v for k, v in feats.items() if k in ONLY.split(",")}
fit_st = lambda A, y, w: (lambda m: (lambda B: m.predict_proba(B)[:, 1]))(stumps(A, y, w))
fit_lr = lambda A, y, w: soft_lr_raw(A, y, w)[2]


def task_ll(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -W * (soft * np.log(p) + (1 - soft) * np.log(1 - p))


m = hard >= 0; zone = R8 > 2.19; risk = zone & m
B = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))


def vs(lp, lb):
    d = lp - lb; bs = d[B].sum(1) / W[B].sum(1)
    return round(d.sum() / W.sum(), 4), [round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]


def zone_oof(A, base):
    """refit inside the zone only: logistic on [logit(base forecast), extra columns]; outside the zone keep base"""
    zi = np.where(zone)[0]; q = np.clip(base[zi], 1e-4, 1 - 1e-4); lq = np.log(q / (1 - q))
    Z = np.c_[lq, A[zi]] if A is not None else lq[:, None]
    P = np.zeros((REPS, len(zi)))
    for r in range(REPS):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(Z, strat[zi]):
            P[r, te] = fit_lr(Z[tr], soft[zi][tr], W[zi][tr])(Z[te])
    p = base.copy(); p[zi] = P.mean(0); return p


t0 = time.time()
pl, _ = oof(LN[:, None], soft, W, strat, fit_st, REPS); ll_len = task_ll(pl)
base, _ = oof(np.c_[LN, R8], soft, W, strat, fit_st, REPS); lb = task_ll(base)
blr, _ = oof(np.c_[LN, R8], soft, W, strat, fit_lr, REPS); lblr = task_ll(blr)
bz = zone_oof(None, base); lbz = task_ll(bz)
out = [dict(feat="len only (stumps)", ll=round(ll_len.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], pl[m]), 3)),
       dict(feat="len+R8 stumps (base)", ll=round(lb.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], base[m]), 3)),
       dict(feat="len+R8 logistic", ll=round(lblr.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], blr[m]), 3)),
       dict(feat="len+R8 stumps + zone recalibration", ll=round(lbz.sum() / W.sum(), 4), auc=round(roc_auc_score(hard[m], bz[m]), 3))]
print(out, flush=True)


def evaluate(x, with_stumps=True):
    xi = np.where(np.isnan(x), np.nanmedian(x), x)
    p2 = oof(np.c_[LN, R8, x], soft, W, strat, fit_st, REPS)[0] if with_stumps else None
    p3, _ = oof(np.c_[LN, R8, xi], soft, W, strat, fit_lr, REPS)
    p4 = zone_oof(xi[:, None], base)
    return p2, p3, p4


for k, x in feats.items():
    ok = ~np.isnan(x)
    if ok.sum() < 150 or np.nanstd(x) == 0:
        print("skip", k, int(ok.sum())); continue
    a = roc_auc_score(hard[m & ok], x[m & ok]); ar = roc_auc_score(hard[risk & ok], x[risk & ok])
    p1, _ = oof(np.c_[LN, x], soft, W, strat, fit_st, REPS); l1 = task_ll(p1)
    p2, p3, p4 = evaluate(x); l2, l3, l4 = task_ll(p2), task_ll(p3), task_ll(p4)
    (d1, c1), (d2, c2), (d3, c3), (d4, c4) = vs(l1, lb), vs(l2, lb), vs(l3, lblr), vs(l4, lbz)
    r = dict(feat=k, n=int(ok.sum()), auc=round(max(a, 1 - a), 3), dir="+" if a >= .5 else "-", auc_risk=round(max(ar, 1 - ar), 3),
             dir_risk="+" if ar >= .5 else "-", rho_R8=round(spearmanr(x[ok], R8[ok])[0], 2), rho_len=round(spearmanr(x[ok], LN[ok])[0], 2),
             lenfeat_ll=round(l1.sum() / W.sum(), 4), lenfeat_vs_lenR8=d1, ci1=c1,
             st_dll=d2, st_ci=c2, lr_dll=d3, lr_ci=c3, zone_dll=d4, zone_ci=c4,
             zone_auc_risk=round(roc_auc_score(hard[risk], p4[risk]), 3))
    if NULL:
        rng = np.random.default_rng(1); nl = []
        for _ in range(NULL):
            xs = rng.permutation(x); _, q3, q4 = evaluate(xs, False)
            nl.append((vs(task_ll(q3), lblr)[0], vs(task_ll(q4), lbz)[0]))
        nl = np.array(nl); r["null_p_lr"] = round(float((nl[:, 0] <= d3).mean()), 3); r["null_p_zone"] = round(float((nl[:, 1] <= d4).mean()), 3)
    out.append(r); print(r, "%.0fs" % (time.time() - t0), flush=True)
json.dump(out, open(pos[1], "w"), indent=1)
rows = sorted(out[4:], key=lambda r: min(r["st_dll"], r["lr_dll"], r["zone_dll"]))
print("\n%-24s %5s %6s %6s %6s | %8s %8s %8s" % ("feat", "auc", "aucRZ", "rhoR8", "rhoL", "st_dLL", "lr_dLL", "zone_dLL"))
for r in rows:
    sig = lambda c: "*" if c[1] < 0 else " "
    print("%-24s %5.3f %6.3f %6.2f %6.2f | %+.4f%s %+.4f%s %+.4f%s" % (r["feat"], r["auc"], r["auc_risk"], r["rho_R8"], r["rho_len"],
          r["st_dll"], sig(r["st_ci"]), r["lr_dll"], sig(r["lr_ci"]), r["zone_dll"], sig(r["zone_ci"])))
