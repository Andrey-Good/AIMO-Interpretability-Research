"""Exp 53: recount the key numbers of the R8 discovery and of the answer moment (DeepSeek, 209 tasks) on the re-graded labels v2.
CPU only, no activations rebuilt: everything is read from the feature caches (A:/Datasets/AIMO/x7k-geom-tab/*.csv); only the
token classes (digit share, hesitation words) are counted again from the ids/roles arrays of the g*.npz files, as confirm_r8.py did.

Label sets (all with the same 209 tasks, same features):
  ours v1 / ours v2   soft labels (robust_score, p_band), hard = robust / band / nonrobust (14/17/178 -> 12/16/181)
  O.20 v1 / O.20 v2   organizer style, threshold 0.20: nonrobust 1, robust 0, excluded weight 0 (18/155 -> 16/156)
Same code as the original experiments: harness12.oof_many (5-fold x 20 reps, folds random_state = rep, boosting depth 2,
main_model.PARAMS, 8 block offsets), eval_geom.cv_eval + boot_dll (02-tune-top), confirm_r8-style permutation inside length quintiles.
Seeds: CV folds random_state = rep number; boosting random_state 0; permutations default_rng(1) (2000); bootstrap default_rng(0)
(2000 resamples) in H.report-style / boot_dll(seed 0).
usage: recheck53.py [out.json]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("JOBS", "10")
import csv, json, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CODE = os.path.join(REPO, "experiments", "geometry", "code")
sys.path.insert(0, CODE)
import harness12 as H
import eval_geom as E
from features import tok_class
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

LAB1 = os.path.join(REPO, "experiments", "labels", "01-multi-model-20261028")
LAB2 = os.path.join(REPO, "experiments", "labels", "02-regraded-20261031")
GRADES = os.path.join(REPO, "experiments", "geometry", "03-r8-anatomy", "x7k_trace_grades.json")
LOGITF = os.path.join(REPO, "experiments", "logits", "code", "features_all.csv")
ZONE = 2.19; MOM = 0.09; NPERM = 2000
t00 = time.time()


def log(*a):
    print("[%4.0fs]" % (time.time() - t00), *a, flush=True)


# ---------------------------------------------------------------- labels
def ours_set(path, B):
    L = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[L[t]["hard_label"]] for t in B["ids"]])
    return dict(soft=np.array([1 - float(L[t]["robust_score"]) for t in B["ids"]]), W=np.array([1 - float(L[t]["p_band"]) for t in B["ids"]]),
                hard=hard, strat=np.where(hard == -1, 2, hard), base_acc=np.array([float(L[t]["base_acc"]) for t in B["ids"]]))


def org_set(path, thr, B):
    O = {r["task_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    y = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[t]["org_hard_" + thr]] for t in B["ids"]])
    return dict(soft=(y == 1).astype(float), W=(y >= 0).astype(float), hard=y, strat=np.where(y == -1, 2, y))


# ---------------------------------------------------------------- feature table
def build_feats(B):
    ids = B["ids"]; F = {}
    F["R8"] = B["R8"]; F["loglen"] = B["loglen"]; F["moment"] = B["moment"]
    R12 = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B)
    F["R8noop_off0"] = R12["R8_noop_off0"]; F["R8noop_mean"] = np.mean([R12["R8_noop_off%d" % s] for s in range(8)], 0)
    P = H.read_feats(os.path.join(H.TAB, "f209_plus.csv"), B)
    for k in ("R8_last4096", "R8_last2048", "R8_think"):
        F[k] = P[k]
    lg = {r["task_id"]: r for r in csv.DictReader(open(LOGITF, encoding="utf-8"))}
    F["ent"] = np.array([float(lg[t]["ent_mean"]) for t in ids])
    dig, hes = [], []
    for i in B["i"]:
        z = np.load(os.path.join(H.GEOM, "g%03d.npz" % i)); c = tok_class(z["ids"][z["roles"] == 1])
        dig.append((c == 0).mean()); hes.append((c == 3).mean())
    F["digit"] = np.array(dig); F["hes"] = np.array(hes)
    F["src"] = np.array([0 if t.startswith("src_") else 1 for t in ids])      # 0 = src_, 1 = text_
    G = json.load(open(GRADES, encoding="utf-8"))
    F["wrong"] = np.array([0 if G[t]["verdict"] == "correct" else 1 for t in ids])
    return F


def auc(y, x):
    ok = ~np.isnan(x)
    return float(roc_auc_score(y[ok], x[ok])) if len(set(y[ok])) == 2 and ok.sum() > 4 else float("nan")


# ---------------------------------------------------------------- parts 1-4
def perm_p(h, X, groups, rng, n=NPERM):
    """labels shuffled inside groups; statistic = max over columns of |AUC - 0.5|"""
    mx = lambda yy: max(abs(roc_auc_score(yy, X[:, j]) - 0.5) for j in range(X.shape[1]))
    obs = mx(h); null = []
    idx = [np.where(groups == g)[0] for g in np.unique(groups)]
    for _ in range(n):
        yy = h.copy()
        for i in idx:
            yy[i] = rng.permutation(yy[i])
        null.append(mx(yy))
    return dict(obs=float(obs), p=float((1 + np.sum(np.array(null) >= obs)) / (n + 1)), null_q95=float(np.quantile(null, .95)))


def analyse(L, F, base_acc):
    h = L["hard"]; m = h >= 0; R8 = F["R8"]; ln = F["loglen"]; mo = F["moment"]; zone = R8 > ZONE
    out = dict(n=int(len(h)), n_nonrobust=int((h == 1).sum()), n_robust=int((h == 0).sum()), n_excluded_or_band=int((h == -1).sum()))
    r = {}
    r["auc_R8"] = auc(h[m], R8[m]); r["auc_len"] = auc(h[m], ln[m]); r["auc_R8_noop_off0"] = auc(h[m], F["R8noop_off0"][m])
    r["auc_R8_noop_mean8"] = auc(h[m], F["R8noop_mean"][m])
    # permutation inside length quintiles / inside source / inside both (statistic: R8 alone; and max over R8 variants available in the cache)
    q = np.digitize(ln[m], np.quantile(ln[m], [.2, .4, .6, .8])); s = F["src"][m]; hm = h[m]
    var = np.c_[F["R8"], F["R8_last4096"], F["R8_last2048"], F["R8_think"]][m]
    ok = ~np.isnan(var).any(1)
    for name, X in (("R8", R8[m][:, None]), ("max4variants", var)):
        rng = np.random.default_rng(1)
        r["perm_len_quintiles_" + name] = perm_p(hm, X, q, np.random.default_rng(1))
        r["perm_source_" + name] = perm_p(hm, X, s, np.random.default_rng(1))
        r["perm_source_x_quintile_" + name] = perm_p(hm, X, q * 2 + s, np.random.default_rng(1))
    r["auc_R8_within_source"] = {nm: auc(h[m & (F["src"] == k)], R8[m & (F["src"] == k)]) for k, nm in ((0, "src_"), (1, "text_"))}
    r["source_counts"] = {nm: dict(n=int((m & (F["src"] == k)).sum()), nonrobust=int(((h == 1) & (F["src"] == k)).sum())) for k, nm in ((0, "src_"), (1, "text_"))}
    r["auc_len_within_source"] = {nm: auc(h[m & (F["src"] == k)], ln[m & (F["src"] == k)]) for k, nm in ((0, "src_"), (1, "text_"))}
    # residual of rank(R8) after rank regression on length, entropy, digit share, hesitation share (confirm_r8)
    Z = np.c_[np.ones(len(h)), rankdata(ln), rankdata(F["ent"]), rankdata(F["digit"]), rankdata(F["hes"])]
    y = rankdata(R8); res = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r["auc_R8_residual"] = auc(h[m], res[m])
    r["auc_source_only"] = auc(h[m], F["src"][m].astype(float))
    out["part1"] = r
    # 2. zones
    cls = lambda mask: dict(n=int(mask.sum()), nonrobust=int((mask & (h == 1)).sum()), band_or_excluded=int((mask & (h == -1)).sum()), robust=int((mask & (h == 0)).sum()))
    out["part2_zones"] = dict(zone_R8_gt_2_19=cls(zone), outside=cls(~zone))
    # 3. fragility not difficulty
    t = {}
    for nm, y_, mk in (("wrong_answer", F["wrong"], np.ones(len(h), bool)), ("base_acc_lt_1", (base_acc < 1).astype(int), np.ones(len(h), bool)), ("fragile", h, m)):
        t[nm] = dict(auc_R8=auc(y_[mk], R8[mk]), auc_len=auc(y_[mk], ln[mk]), n=int(mk.sum()), n_pos=int((y_[mk] == 1).sum()))
    cor = m & (F["wrong"] == 0)
    t["fragile_among_correct_runs"] = dict(auc_R8=auc(h[cor], R8[cor]), auc_len=auc(h[cor], ln[cor]), n=int(cor.sum()), n_pos=int((h[cor] == 1).sum()))
    out["part3_fragility_not_difficulty"] = t
    # 4. answer moment
    a = {}
    ok = ~np.isnan(mo)
    a["rho_R8_moment"] = float(spearmanr(R8[ok], mo[ok]).statistic); a["n_no_moment"] = int((~ok).sum())
    zm = zone & m
    a["auc_in_zone_R8"] = auc(h[zm], R8[zm]); a["auc_in_zone_moment"] = auc(h[zm], mo[zm]); a["n_in_zone_labelled"] = int(zm.sum()); a["n_in_zone_nonrobust"] = int((zone & (h == 1)).sum())
    med = lambda mk: (None if (mk & ok).sum() == 0 else float(np.median(mo[mk & ok])))
    a["median_moment_in_zone"] = dict(false_alarms_robust=med(zone & (h == 0)), nonrobust=med(zone & (h == 1)), band_or_excluded=med(zone & (h == -1)),
                                     n=dict(robust=int((zone & (h == 0) & ok).sum()), nonrobust=int((zone & (h == 1) & ok).sum()), band_or_excluded=int((zone & (h == -1) & ok).sum())))
    late = ok & (mo > MOM); early = ok & (mo <= MOM)
    a["rule_table"] = {"zone + late (moment > %.2f)" % MOM: cls(zone & late), "zone + early": cls(zone & early), "outside zone": cls(~zone & ok),
                       "no moment (any zone)": cls(~ok), "no moment, in zone": cls(~ok & zone)}
    out["part4_moment"] = a
    return out


# ---------------------------------------------------------------- part 5
def alarm_stats(p, L):
    h = L["hard"]; pos, neg = h == 1, h == 0; m = pos | neg; zone = H.base()["R8"] > ZONE
    k = int(np.ceil(0.7 * pos.sum())); pk = np.sort(p[pos])[::-1][k - 1]
    return dict(auc=round(float(roc_auc_score(pos[m], p[m])), 3), auc_zone=round(auc(pos[zone & m], p[zone & m]), 3),
                k70=k, caught_at_thr=int((p[pos] >= pk).sum()), n_nonrobust=int(pos.sum()), FP_at_thr=int((p[neg] >= pk).sum()), n_robust=int(neg.sum()))


def ll_of(p, L):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float((-(L["W"] * (L["soft"] * np.log(p) + (1 - L["soft"]) * np.log(1 - p)))).sum() / L["W"].sum())


def models_table(L, B0, R12):
    H._CACHE["B"] = dict(B0, **L); mo = B0["moment"]; ln = B0["loglen"]
    designs = {}
    designs["R8noop+moment"] = [np.c_[R12["R8_noop_off%d" % s], mo] for s in range(8)]
    designs["R8+moment"] = [np.c_[R12["R8_off%d" % s], mo] for s in range(8)]
    designs["R8 only"] = [R12["R8_off%d" % s][:, None] for s in range(8)]
    designs["R8noop only"] = [R12["R8_noop_off%d" % s][:, None] for s in range(8)]
    designs["length only"] = [ln[:, None]]
    flat = [X for v in designs.values() for X in v]
    P = H.oof_many(flat, "gb", 20)
    res = {}; i = 0; pred = {}
    for k, v in designs.items():
        p = np.mean(P[i:i + len(v)], 0); i += len(v); pred[k] = p
        res[k] = dict(ll=round(ll_of(p, L), 4), **alarm_stats(p, L))
    const = float(np.average(L["soft"], weights=L["W"]))
    res["constant"] = dict(ll=round(ll_of(np.full(len(L["soft"]), const), L), 4), auc=0.5, auc_zone=0.5, note="no ranking: false alarms undefined")
    # paired bootstrap of the LL difference main vs others (same resamples as H.report)
    task = lambda p: -L["W"] * (L["soft"] * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - L["soft"]) * np.log(np.clip(1 - p, 1e-4, 1)))
    idx = np.flatnonzero(L["W"] > 0); bt = np.random.default_rng(0).choice(idx, (2000, len(idx)))
    for k in pred:
        if k == "R8noop+moment":
            continue
        d = task(pred["R8noop+moment"]) - task(pred[k]); bs = d[bt].sum(1) / L["W"][bt].sum(1)
        res[k]["dll_main_minus_this"] = [round(float(d.sum() / L["W"].sum()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    return res, pred


# 02-tune-top candidates (gb: depth 1-2, 30/80 trees, l2 1/5; lr: C grid) copied from tune_top.cands, which imports torch
def _fit_gb(Xtr, ytr, wtr, d, it, l2):
    p = E.Prep(Xtr); Zd, yd, wd = E.dup(p(Xtr), ytr, wtr)
    m = HistGradientBoostingClassifier(max_depth=d, max_iter=it, learning_rate=0.05, min_samples_leaf=20, l2_regularization=l2, random_state=0).fit(Zd, yd, sample_weight=wd)
    return lambda X: m.predict_proba(p(X))[:, 1]


def _cands(kind, cols):
    def wrap(f):
        def fit(A, y, w):
            g = f(A[:, cols], y, w); return lambda B: g(B[:, cols])
        return fit
    if kind == "lr":
        return [("lr C=%s" % C, wrap(lambda A, y, w, C=C: E.fit_lr(A, y, w, C))) for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
    if kind == "gb":
        return [("gb d=%d it=%d l2=%s" % (d, it, l2), wrap(lambda A, y, w, d=d, it=it, l2=l2: _fit_gb(A, y, w, d, it, l2))) for d in (1, 2) for it in (30, 80) for l2 in (1.0, 5.0)]
    if kind == "stump":
        return [("stump it=80", wrap(lambda A, y, w: _fit_gb(A, y, w, 1, 80, 1.0)))]


def tune_delta(L, F, reps=10):
    X = np.c_[F["loglen"], F["R8"]]; out = {}
    cv = lambda cols, kind: E.cv_eval(X, L["soft"], L["W"], L["hard"], L["strat"], lambda Xtr: _cands(kind, cols), reps=reps)
    base_lr, bl_lr, _, _ = cv([0], "lr")
    base_st, bl_st, _, _ = cv([0], "stump")
    rows = {"length, logistic (baseline of 02-tune-top)": (base_lr, bl_lr, None), "length, stumps": (base_st, bl_st, None)}
    for nm, kind, bl, bname in (("length + R8, boosting nested (02-tune-top best config)", "gb", bl_lr, "length lr"),
                                ("length + R8, stumps 80 trees", "stump", bl_st, "length stumps")):
        r, l, ch, _ = cv([0, 1], kind)
        ci = E.boot_dll(l, bl, L["W"]); r = dict(r, dll=float(r["ll"] - (base_lr["ll"] if bname == "length lr" else base_st["ll"])), dll_ci=list(map(float, ci)), vs=bname)
        if kind == "gb":
            vals, cnt = np.unique(ch, return_counts=True); r["top_choice"] = "%s (%d of %d folds)" % (vals[np.argmax(cnt)], cnt.max(), len(ch))
        rows[nm] = (r, l, None)
    # also: length+R8 nested boosting against length stumps / length+R8 stumps against length logistic (cross comparisons are reported for transparency)
    ci = E.boot_dll(rows["length + R8, stumps 80 trees"][1], bl_lr, L["W"])
    rows["length + R8, stumps 80 trees"][0]["dll_vs_length_lr"] = [float(rows["length + R8, stumps 80 trees"][0]["ll"] - base_lr["ll"]), *map(float, ci)]
    return {k: v[0] for k, v in rows.items()}


# ---------------------------------------------------------------- main
def main(out):
    B0 = dict(H.base()); R12 = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B0)
    for s in range(8):
        assert np.isfinite(R12["R8_off%d" % s]).all()
    F = build_feats(B0)
    # sanity: the v1 label file equals 01/ours, and the cached R8 equals the 03 table
    v1 = ours_set(os.path.join(LAB1, "ours", "labels-deepseek.csv"), B0)
    assert (v1["hard"] == B0["hard"]).all() and np.allclose(v1["soft"], B0["soft"], atol=1e-6) and np.allclose(v1["W"], B0["W"], atol=1e-6)
    sets = {"ours v1": v1, "ours v2": ours_set(os.path.join(LAB2, "ours", "labels-deepseek.csv"), B0),
            "O.20 v1": org_set(os.path.join(LAB1, "org-style", "org-deepseek.csv"), "0.20", B0),
            "O.20 v2": org_set(os.path.join(LAB2, "org-style", "org-deepseek.csv"), "0.20", B0)}
    base_acc = {k: v1["base_acc"] for k in sets}                      # base_acc differs per labelling only where a base variant was re-read
    base_acc["ours v2"] = sets["ours v2"]["base_acc"]; base_acc["O.20 v2"] = sets["ours v2"]["base_acc"]; base_acc["O.20 v1"] = v1["base_acc"]
    res = dict(seeds=dict(cv_folds="random_state = repetition number (0..19; 0..9 for tune_delta)", boosting="random_state 0", permutations="default_rng(1), %d" % NPERM,
                          bootstrap="default_rng(0), 2000"), zone=ZONE, moment_cut=MOM, labels_changed={})
    for nm in ("ours", "O.20"):
        a, b = sets[nm + " v1"], sets[nm + " v2"]; ch = [(B0["ids"][i], int(a["hard"][i]), int(b["hard"][i])) for i in np.where(a["hard"] != b["hard"])[0]]
        res["labels_changed"][nm] = ch
    res["base_acc_changed"] = [(B0["ids"][i], float(v1["base_acc"][i]), float(sets["ours v2"]["base_acc"][i])) for i in np.where(v1["base_acc"] != sets["ours v2"]["base_acc"])[0]]
    res["features_check"] = dict(n_nan_moment=int(np.isnan(F["moment"]).sum()), rho_loglen_R8=float(spearmanr(F["loglen"], F["R8"]).statistic))
    res["analysis"] = {}; res["models"] = {}; res["tune_delta"] = {}
    for nm, L in sets.items():
        log("analysis", nm); res["analysis"][nm] = analyse(L, F, base_acc[nm])
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    for nm, L in sets.items():
        log("models", nm); res["models"][nm], _ = models_table(L, B0, R12)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    for nm, L in sets.items():
        log("tune delta", nm); res["tune_delta"][nm] = tune_delta(L, F)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "result.json"))
