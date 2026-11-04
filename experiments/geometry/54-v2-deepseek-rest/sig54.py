"""Exp 54, item 9 (parts that need no activations) and the cheap part of item 10:
 (a) path signature (exp 05): nested boosting 'len+R8' vs 'len+R8+signature(39)' vs '+signature over surrogate', dLL with bootstrap CI; ours-v2 soft labels, cv_eval reps 10
     (eval05_multi.py protocol; boosting candidates depth 1/2 x 30/80 trees, min_samples_leaf 20, l2 1, as tune_top.fit_gb);
 (b) risk-zone max-AUC null for the 38 single shape numbers (05): 1000 label permutations among zone tasks, default_rng(1);
 (c) R by sentences / paragraphs (07): AUC of f07 columns;
 (d) GRU over logits (logits/04): AUC of the stored out-of-fold predictions (trained on the OLD labels, torch is not installed so no retraining) against current labels;
 (e) item 10: dLL of the moment next to R8 ([R8, moment] vs [R8], 8 offsets, 20 reps, ours v2 soft).
usage: sig54.py out.json"""
import warnings
from common54 import *
import eval_geom as E
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
out = sys.argv[1]
B0, S2, S1, R12 = setup(); R8 = B0["R8"]; LN = B0["loglen"]; mo = B0["moment"]; zone = R8 > H.ZONE; ids = B0["ids"]
res = {}


def fit_gb(Xtr, ytr, wtr, d, it, l2):
    p = E.Prep(Xtr); Zd, yd, wd = E.dup(p(Xtr), ytr, wtr)
    m = HistGradientBoostingClassifier(max_depth=d, max_iter=it, learning_rate=0.05, min_samples_leaf=20, l2_regularization=l2, random_state=0).fit(Zd, yd, sample_weight=wd)
    return lambda X: m.predict_proba(p(X))[:, 1]


gb_c = lambda Xtr: [("gb%d_%d" % (d, it), (lambda d, it: lambda A, y, w: fit_gb(A, y, w, d, it, 1.0))(d, it)) for d in (1, 2) for it in (30, 80)]

# ---- (a), (b)
tab = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(H.TAB, "f05.csv"), encoding="utf-8"))}
num = ("straight", "dims", "pc1", "turns", "coherence", "cumturns", "turn_deg", "vacf1", "vacf_min", "shrink", "lin_r2")
g = lambda k: np.array([float(tab[t][k]) if tab[t].get(k, "") not in ("", "nan") else np.nan for t in ids])
z = np.load(os.path.join(H.TAB, "f05_sig.npz")); pos = {t: i for i, t in enumerate(z["ids"])}
def sigm(key):
    S = np.full((len(ids), z[key].shape[1]), np.nan)
    for j, t in enumerate(ids):
        if t in pos:
            S[j] = z[key][pos[t]]
    return S
SIG = sigm("sig"); SIGX = SIG - sigm("sig_sur")
base = np.c_[LN, R8]
sets = {"len+R8": base, "len+R8+signature (39)": np.c_[base, SIG], "len+R8+signature over surrogate (39)": np.c_[base, SIGX]}
for lab, S in (("ours v2", S2), ("ours v1", S1)):
    L = S["ours"]; thr = float(np.average(L["soft"], weights=L["W"])); rows = {}; losses = {}
    for nm, A in sets.items():
        r, tl, ch, p = E.cv_eval(A, L["soft"], L["W"], L["hard"], L["strat"], gb_c, reps=10)
        losses[nm] = tl; d = tl - losses["len+R8"]; rng = np.random.default_rng(0); I = rng.integers(0, len(L["W"]), (2000, len(L["W"]))); bs = d[I].sum(1) / L["W"][I].sum(1)
        rows[nm] = dict(auc=round(r["auc_hard"], 3), ll=round(r["ll"], 4), dll=round(float(d.sum() / L["W"].sum()), 4), ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)])
        log("signature", lab, nm, rows[nm])
    res["signature boosting " + lab] = rows
    F = np.column_stack([g(k + s) for k in num for s in ("", "_sur", "_ex")]); h = L["hard"]
    risk = np.where(zone & (h >= 0))[0]; y = h[risk]
    def maxauc(yy):
        b = 0
        for j in range(F.shape[1]):
            x = F[risk, j]; ok = ~np.isnan(x)
            if len(set(yy[ok])) < 2:
                continue
            a = roc_auc_score(yy[ok], x[ok]); b = max(b, a, 1 - a)
        return b
    obs = maxauc(y); rng = np.random.default_rng(1); mx = [maxauc(rng.permutation(y)) for _ in range(1000)]
    res["shape numbers risk-zone null " + lab] = dict(risk_n=len(risk), risk_nr=int(y.sum()), observed_max=round(obs, 3), null_mean=round(float(np.mean(mx)), 3),
                                                      null_p95=round(float(np.percentile(mx, 95)), 3), p=round(float(np.mean(np.array(mx) >= obs)), 3), n_numbers=F.shape[1])
    log("null", lab, res["shape numbers risk-zone null " + lab])
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)

# ---- (c) f07
F07 = H.read_feats(os.path.join(H.TAB, "f07.csv"), B0)
c = {}
for k in ("R_sent", "Req_sent", "Rn_sent", "R_sent_rand", "Rn_sent_rand", "R_par", "Req_par", "Rn_par", "R_par_rand", "Rn_par_rand"):
    c[k] = {lk: round(auc(L["hard"][L["hard"] >= 0] == 1, F07[k][L["hard"] >= 0]), 3) for lk, L in (("O_0.20 v2", S2["O_0.20"]), ("ours v2 hard", S2["ours"]), ("ours v1 hard", S1["ours"]))}
res["R by sentences / paragraphs (AUC)"] = c

# ---- (d) GRU
LD = os.path.join(REPO, "experiments", "logits", "code"); gr = {}
for V in ("B", "A", "D3", "C"):
    a = np.load(os.path.join(LD, "oof_gru_%s_digit_labels_final_cond.npy" % V))
    gr[V] = {lk: round(float(np.mean([auc(L["hard"][L["hard"] >= 0] == 1, a[r][L["hard"] >= 0]) for r in range(a.shape[0])])), 3)
             for lk, L in (("O_0.20 v2", S2["O_0.20"]), ("ours v2 hard", S2["ours"]), ("ours v1 hard", S1["ours"]))}
res["GRU over logits: mean AUC of stored OOF predictions (trained on v1 soft labels, not retrained)"] = gr

# ---- (e) moment next to R8
for lab, S in (("ours v2", S2), ("ours v1", S1)):
    L = S["ours"]; use(B0, L)
    P = H.oof_many([R12["R8_off%d" % s][:, None] for s in range(8)] + [np.c_[R12["R8_off%d" % s], mo] for s in range(8)] + [np.c_[R12["R8_off%d" % s], LN] for s in range(8)], "gb", 20)
    pr, pm, pl = np.mean(P[:8], 0), np.mean(P[8:16], 0), np.mean(P[16:], 0)
    res["moment next to R8 (item 10) " + lab] = dict(R8_only=dict(ll=round(ll_of(pr, L), 4), **alarms70(pr, L, zone)), R8_moment=dict(ll=round(ll_of(pm, L), 4), **alarms70(pm, L, zone)),
                                                     R8_length=dict(ll=round(ll_of(pl, L), 4), **alarms70(pl, L, zone)),
                                                     dll_moment_pair_vs_R8=boot_dll(pm, pr, L), dll_length_pair_vs_R8=boot_dll(pl, pr, L))
    log("moment pair", lab, res["moment next to R8 (item 10) " + lab]["dll_moment_pair_vs_R8"])
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
log("done")
