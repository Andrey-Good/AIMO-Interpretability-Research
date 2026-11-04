"""Exp 54, items 2-5 (single features, cached tables + feats54*.csv): R8 by layer/part, spectrum, fragility-not-difficulty, answer-moment controls.
Single features: AUC fragile vs robust on O_0.20 v2 (main), ours-v2 hard, and (check of the old protocol) ours-v1 hard and O_0.20 v1.
Protocols copied from: 01/confirm_r8.py, 07/scan_w07.py, 08/target08.py + eval08, 10/feats10+answer10+first10, 04/undetermined.py.
usage: analysis54.py out.json"""
import re, warnings
from common54 import *
from scipy.stats import spearmanr, fisher_exact, mannwhitneyu
import r8_anatomy as RA
warnings.filterwarnings("ignore")

out_path = sys.argv[1]
B0, S2, S1, R12 = setup()
ids = B0["ids"]; R8 = B0["R8"]; LN = B0["loglen"]; mo = B0["moment"]; zone = R8 > H.ZONE
P = H.read_feats(os.path.join(H.TAB, "f209_plus.csv"), B0)
F04 = H.read_feats(os.path.join(H.TAB, "f04.csv"), B0); F08 = H.read_feats(os.path.join(H.TAB, "f08.csv"), B0)
F10 = H.read_feats(os.path.join(H.TAB, "f10.csv"), B0); F10b = H.read_feats(os.path.join(H.TAB, "f10b.csv"), B0); F10c = H.read_feats(os.path.join(H.TAB, "f10c.csv"), B0)
X54 = H.read_feats(os.path.join(HERE, "feats54.csv"), B0); X54b = H.read_feats(os.path.join(HERE, "feats54b.csv"), B0)
LS = {"O_0.20 v2": S2["O_0.20"], "ours v2 hard": S2["ours"], "ours v1 hard": S1["ours"], "O_0.20 v1": S1["O_0.20"]}
res = {"labels": {k: dict(nonrobust=int((L["hard"] == 1).sum()), robust=int((L["hard"] == 0).sum()), excl_band=int((L["hard"] == -1).sum())) for k, L in LS.items()}}


def au(name, x, with_rho=True):
    x = np.asarray(x, float)
    r = {k: round(auc(L["hard"][L["hard"] >= 0] == 1, x[L["hard"] >= 0]), 3) for k, L in LS.items()}
    if with_rho:
        ok = ~np.isnan(x); r["rho_len"] = round(float(spearmanr(x[ok], LN[ok]).statistic), 2)
    r["n_nan"] = int(np.isnan(x).sum())
    return r


# ---------------------------------------------------------------- 2. R8 by layer / part
p2 = {}
res["checks"] = {"R8 vs R_w8 recomputed": float(np.nanmax(np.abs(R8 - X54["R_w8"]))), "last4096 cached vs recomputed": float(np.nanmax(np.abs(P["R8_last4096"] - X54b["R8_last4096"]))),
                 "last2048": float(np.nanmax(np.abs(P["R8_last2048"] - X54b["R8_last2048"]))), "R8 vs feats54b": float(np.nanmax(np.abs(R8 - X54b["R8"])))}
for nm, x in (("R8 layer 36 (all tokens)", R8), ("R8 layer 27", P["A27_R_w8"]), ("R8 layer 18", P["A18_R_w8"]), ("R8 layer 9", P["A9_R_w8"]),
              ("R8 reasoning only (to </think>)", P["R8_think"]), ("R8 last 4096 tokens", P["R8_last4096"]), ("R8 last 2048 tokens", X54b["R8_last2048"]),
              ("R8 first 2048 tokens", X54b["R8_first2048"]), ("R8 first 4096 tokens", X54b["R8_first4096"]),
              ("R8 inside 2048-token windows (median)", P["A36_Rwin_w8"]), ("R8 inside 256-token windows (median)", X54["Rwin256_w8"])):
    p2[nm] = au(nm, x)
dec = np.array([X54["Rwin256_dec%d" % d] for d in range(10)])
p2["R8 inside 256-token windows, by tenth of the answer"] = {k: [round(auc(L["hard"][L["hard"] >= 0] == 1, dec[d][L["hard"] >= 0]), 3) for d in range(10)] for k, L in LS.items()}
p2["R8 by tenth (f04, whole tenth)"] = {k: [round(auc(L["hard"][L["hard"] >= 0] == 1, F04["R8_dec%d" % d][L["hard"] >= 0]), 3) for d in range(10)] for k, L in LS.items()}
res["part2_R8_parts"] = p2

# ---------------------------------------------------------------- 3. spectrum
p3 = {"acf_lag": {}, "R_w": {}, "other": {}}
for k in (1, 2, 3, 4, 6, 8, 16, 64):
    key = "acf%d" % k
    if key in F08:
        p3["acf_lag"][str(k)] = au(key, F08[key])
p3["acf_lag_missing_in_cache"] = [k for k in (1, 2, 3, 4, 6, 8, 16, 64) if "acf%d" % k not in F08]
for w in (4, 6, 8, 12, 16, 20, 24, 32, 48, 64):
    p3["R_w"][str(w)] = au("R_w%d" % w, X54["R_w%d" % w])
p3["R_w_check_cached_vs_recomputed"] = {str(w): float(np.nanmax(np.abs(P["A36_R_w%d" % w] - X54["R_w%d" % w]))) for w in (4, 8, 16, 32, 64)}
p3["R8_from_acf_corr_with_R8"] = float(np.corrcoef(F08["R8_from_acf"], R8)[0, 1])
for nm, k in (("R8 along the slowest axis", "sfa_R8_k1"), ("R8 along 3 slowest axes", "sfa_R8_k3"), ("R8 along 10 slowest", "sfa_R8_k10"), ("R8 along 30 slowest", "sfa_R8_k30"),
              ("R8 without the 10 slowest axes", "sfa_R8_rest10"), ("R8 without the 30 slowest axes", "sfa_R8_rest30")):
    p3["other"][nm] = au(nm, F10[k])
for nm, k in (("R8 after subtracting token-type means", "R8_minus_type"), ("R8 after subtracting (type x next type) means", "R8_minus_type2"),
              ("R8 of the token-type sequence", "R8_type"), ("R8 of predicted types", "R8_predtype"), ("R8 of token ids", "R8_tokid"),
              ("share of variance explained by token type", "type_var_share")):
    p3["other"][nm] = au(nm, F08[k])
p3["other"]["type_var_share_median_10_90"] = [float(np.nanmedian(F08["type_var_share"])), *map(float, np.nanpercentile(F08["type_var_share"], [10, 90]))]
p3["other"]["R8_median_before_after_subtracting_type"] = [float(np.nanmedian(F08["R8"])), float(np.nanmedian(F08["R8_minus_type"]))]
res["part3_spectrum"] = p3

# ---------------------------------------------------------------- 4. fragility, not difficulty
G = json.load(open(os.path.join(REPO, "experiments", "geometry", "03-r8-anatomy", "x7k_trace_grades.json"), encoding="utf-8"))
wrong = np.array([0 if G[t]["verdict"] == "correct" else 1 for t in ids])
p4 = {"n_wrong_runs": int(wrong.sum())}
base = S2["ours"]["base_acc"]; acc = S2["ours"]["acc"]; worst = acc.min(1); allacc = (base + acc.sum(1)) / 6
t4 = {}
for tag, S in (("v2", S2), ("v1", S1)):
    b_, a_ = S["ours"]["base_acc"], S["ours"]["acc"]; w_ = a_.min(1)
    pos = (b_ == 1) & (w_ < .75); neg = (b_ == 1) & (w_ >= .75); s = pos | neg
    t4["fragile among always-solved (base_acc=1): worst type < .75 [%s accuracy files]" % tag] = dict(
        n_always_solved=int(s.sum()), n_pos=int(pos.sum()), auc_R8=round(auc(pos[s], R8[s]), 3), auc_len=round(auc(pos[s], LN[s]), 3))
res["part4_fragile_among_always_solved"] = t4
for nm, y in (("wrong run answer (x7k grade)", wrong), ("difficulty: base_acc < 1", (base < 1).astype(int))):
    p4[nm] = dict(n_pos=int(y.sum()), auc_R8=round(auc(y, R8), 3), auc_len=round(auc(y, LN), 3))
for lk, L in LS.items():
    h = L["hard"]; m = h >= 0; r = {}
    ba = (S2 if "v2" in lk else S1)["ours"]["base_acc"]
    r["fragile: AUC R8 / len"] = [round(auc(h[m], R8[m]), 3), round(auc(h[m], LN[m]), 3)]
    c = m & (wrong == 0); r["fragile among correct runs: AUC R8 / len, n, n_pos"] = [round(auc(h[c], R8[c]), 3), round(auc(h[c], LN[c]), 3), int(c.sum()), int((h[c] == 1).sum())]
    r["AUC of 'the run is wrong' for fragility"] = round(auc(h[m], wrong[m].astype(float)), 3)
    Z = np.c_[np.ones(len(h)), rankdata(ba), rankdata(LN)]; y_ = rankdata(R8); res_ = y_ - Z @ np.linalg.lstsq(Z, y_, rcond=None)[0]
    r["residual of rank(R8) after base_acc and length: AUC"] = round(auc(h[m], res_[m]), 3)
    p4["by labels: " + lk] = r
fit = lambda A, y, w: (lambda m: (lambda Bm: m.predict_proba(Bm)[:, 1]))(RA.stumps(A, y, w))
XX = np.c_[LN, R8]
for tag, S in (("v2", S2), ("v1", S1)):
    L = S["ours"]; b_, a_ = L["base_acc"], L["acc"]; thr = float(np.average(L["soft"], weights=L["W"]))
    pall, _ = RA.oof(XX, L["soft"], L["W"], L["strat"], fit, reps=10); h = L["hard"]
    pr = pall >= thr; pw = a_.mean(1); alw = (b_ <= .25) & (pw <= .25); fa = pr & (h == 0)
    r = dict(thr=round(thr, 4), TP=int((pr & (h == 1)).sum()), FN=int((~pr & (h == 1)).sum()), FP=int(fa.sum()), TN=int((~pr & (h == 0)).sum()),
             FP_never_solved=int((fa & alw).sum()), FP_no_error_anywhere=int((fa & (b_ == 1) & (a_.min(1) == 1)).sum()), FP_base_lt_half=int((fa & (b_ < .5)).sum()),
             FP_median_base=float(np.median(b_[fa])), FP_median_pert=float(np.median(pw[fa])), AUC=round(auc(h[h >= 0] == 1, pall[h >= 0]), 3))
    zc = L["zone_conf"]; rows = {}
    for c in (0, 0.6, 0.7, 0.8):
        sel = zc >= c; mm = sel & (h >= 0)
        rows[str(c)] = dict(kept=int(sel.sum()), robust=int((sel & (h == 0)).sum()), band=int((sel & (h == -1)).sum()), nonrobust=int((sel & (h == 1)).sum()), undetermined=int((~sel).sum()),
                            TP=int((pr & mm & (h == 1)).sum()), FN=int((~pr & mm & (h == 1)).sum()), FP=int((pr & mm & (h == 0)).sum()), TN=int((~pr & mm & (h == 0)).sum()),
                            auc=round(auc(h[mm] == 1, pall[mm]), 3) if (h[mm] == 1).sum() > 1 else None)
    r["uncertain_labels_dropped"] = rows
    p4["model len+R8 (stumps, 5-fold x10) on ours-%s soft labels" % tag] = r
res["part4_fragility_not_difficulty"] = p4

# ---------------------------------------------------------------- 5. answer moment controls
p5 = {}
nd = F10b["ans_digits"]; strata = np.where(np.isnan(nd), -1, np.minimum(nd, 4)); ffr = mo
inp = F10c["ans_in_prompt"] == 1; ffr_res = F10c["ffr_res"]


def digit_perm(y, x, st, n=5000, seed=0):
    rng = np.random.default_rng(seed); real = roc_auc_score(y, x); null = []
    for _ in range(n):
        xp = x.copy()
        for k in np.unique(st):
            j = np.where(st == k)[0]; xp[j] = x[rng.permutation(j)]
        null.append(roc_auc_score(y, xp))
    return dict(auc=round(real, 3), null_mean=round(float(np.mean(null)), 3), p=round(float((np.array(null) >= real).mean()), 4))


def aucd(y, x, sel):
    s = sel & ~np.isnan(x); y_, x_ = y[s], x[s]
    if y_.min() == y_.max():
        return None
    return dict(n=int(s.sum()), pos=int(y_.sum()), auc=round(roc_auc_score(y_, x_), 3), mw_p=round(float(mannwhitneyu(x_[y_ == 1], x_[y_ == 0]).pvalue), 4))


for lk, L in LS.items():
    h = L["hard"]; m = h >= 0; r = {}
    for nm, sel in (("all", m), ("zone", m & zone)):
        s = sel & ~np.isnan(ffr) & ~np.isnan(nd); r["moment_within_digit_strata_" + nm] = digit_perm((h == 1)[s], ffr[s], strata[s])
    r["moment AUC all / zone"] = [aucd(h == 1, ffr, m), aucd(h == 1, ffr, m & zone)]
    r["answer digits AUC all"] = aucd(h == 1, nd, m)
    r["n_answer_in_prompt"] = int(inp.sum()); r["answer_in_prompt_counts"] = dict(nonrobust=int((inp & (h == 1)).sum()), excl_or_band=int((inp & (h == -1)).sum()), robust=int((inp & (h == 0)).sum()))
    for nm, sel in (("not_in_prompt", m & ~inp), ("zone_not_in_prompt", m & zone & ~inp)):
        d = {"ffr (moment)": aucd(h == 1, ffr, sel), "ffr_res": aucd(h == 1, ffr_res, sel)}
        s = sel & ~np.isnan(ffr_res) & ~np.isnan(nd)
        if 0 < (h[s] == 1).sum() < s.sum():
            d["ffr_res_within_digits"] = digit_perm((h == 1)[s], ffr_res[s], np.minimum(nd[s], 4))
            s2 = sel & ~np.isnan(ffr) & ~np.isnan(nd)
            d["moment_within_digits"] = digit_perm((h == 1)[s2], ffr[s2], np.minimum(nd[s2], 4))
        r[nm] = d
    r["candidates (all tasks)"] = {k: aucd(h == 1, F10[k], m) for k in ("cand_n", "cand_distinct", "cand_agree", "cand_switch", "cand_first_final_rel")}
    r["candidates (zone)"] = {k: aucd(h == 1, F10[k], m & zone) for k in ("cand_n", "cand_distinct", "cand_switch")}
    ok = ~np.isnan(mo); late = zone & ok & (mo > 0.09) & (h == 0); early = zone & ok & (mo <= 0.09) & (h == 0)
    b_ = (S2 if "v2" in lk else S1)["ours"]["base_acc"]; a_ = (S2 if "v2" in lk else S1)["ours"]["acc"]
    err = (b_ < 1) | (a_.min(1) < 1)
    tab = [[int((late & err).sum()), int((late & ~err).sum())], [int((early & err).sum()), int((early & ~err).sum())]]
    r["AND-rule false alarms (robust in zone)"] = dict(remaining_n=int(late.sum()), remaining_with_errors=tab[0][0], removed_n=int(early.sum()), removed_with_errors=tab[1][0],
                                                      fisher_p=round(float(fisher_exact(tab)[1]), 4),
                                                      mean_acc_remaining=round(float(((b_ + a_.sum(1)) / 6)[late].mean()), 3) if late.sum() else None,
                                                      mean_acc_removed=round(float(((b_ + a_.sum(1)) / 6)[early].mean()), 3) if early.sum() else None)
    p5[lk] = r
res["part5_moment_controls"] = p5
json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
log("done")
