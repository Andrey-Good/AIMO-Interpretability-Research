"""Exp 32: tables from the saved arrays of olmo32.py (run32.npz, summ32.npz, null32.npz, meta32.json) plus the new problem /
answer features of text32.py, on the same D/H splits.
  funnel  - per lens: candidates passing in D; mean H AUC / LL of its top-30 and top-5; null median, 95%, p;
  pp      - Andrey's table: how many of the lens's top-30 gain >= x p.p. of AUC over the constant (0.5) on H, resp. >= y % of LL,
            average over the splits, against the same average on the null copies (median / 95%);
  combos  - signed sum, pooled logistic regression (all four models' non-H rows), Olmo-only logistic regression on the top k;
  features- per lens: features most often in the top-30, mean H AUC / LL when selected, share of splits confirmed (H AUC >= 0.60
            and H LL > 0), global p: share of null copies in which SOME feature reaches that mean H AUC (selected >= MIN_SEL splits);
  sealed  - split 0 alone, Andrey's scheme literally (one D, one H): top-10 of lens O and X, and how many of the top-30 reach
            >= 0.60 on H against 2000 permutations of the H labels inside source;
  text    - the 21 new features (text32): direction from Olmo D or from the other models (non-H tasks), H AUC / LL over the splits;
            null: Olmo labels permuted inside source, 200 copies through the same splits.
usage: report32.py <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import csv, json, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import olmo31 as O

warnings.filterwarnings("ignore")
CONF_AUC, MIN_SEL = 0.60, 10


def load(out):
    meta = json.load(open(os.path.join(out, "meta32.json"), encoding="utf-8"))
    run = dict(np.load(os.path.join(out, "run32.npz"))); summ = dict(np.load(os.path.join(out, "summ32.npz")))
    null = dict(np.load(os.path.join(out, "null32.npz"))) if os.path.exists(os.path.join(out, "null32.npz")) else None
    return meta, run, summ, null


def pstat(real, null, larger=True):
    null = np.asarray(null, float); null = null[np.isfinite(null)]
    if len(null) == 0:
        return np.nan
    return (1 + ((null >= real) if larger else (null <= real)).sum()) / (1 + len(null))


def counts(aH, llH):
    """per split counts of the top-30 by thresholds -> mean over splits"""
    ca = np.array([(aH - 0.5 >= x / 100 - 1e-9).sum(1).mean() for x in P.AUC_PP])
    cl = np.array([(llH >= y - 1e-9).sum(1).mean() for y in P.LL_PP])
    return ca, cl


def feature_stats(top, aH, llH, n_cand):
    """top/aH/llH: (S, 30) -> per candidate: selected splits, mean H AUC and LL when selected, confirmed share"""
    sel = np.zeros(n_cand); sa = np.zeros(n_cand); sl = np.zeros(n_cand); cf = np.zeros(n_cand)
    for s in range(len(top)):
        t = top[s]; sel[t] += 1; sa[t] += aH[s]; sl[t] += llH[s]; cf[t] += (aH[s] >= CONF_AUC) & (llH[s] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sel, sa / sel, sl / sel, cf / len(top)


def main(out):
    meta, run, summ, null = load(out); names = meta["names"]; n_cand = len(names); S = run["aH"].shape[0]
    K = null["O_aH"].shape[0] if null is not None else 0
    y = np.array(meta["y"]); src = np.array(meta["src"]); lab = y >= 0
    res = {"S": S, "K_null": K}; lines = []

    def pr(s=""):
        print(s, flush=True); lines.append(s)
    pr("exp 32: %d real D/H splits (D = 2/3: 8 nonrobust + 80 robust; H = 1/3: 4 + 40), %d null copies x %d splits" % (S, K, S))
    # ---- baselines on H
    ln = names.index("loglen"); sD = np.where(run["aD"][:, ln] >= 0.5, 1, -1)
    aL = np.where(sD > 0, run["aH"][:, ln], 1 - run["aH"][:, ln])
    pr("baselines on H: constant AUC 0.500, LL +0.0%%; length (loglen, direction from D) AUC %.3f, LL %+.1f%%; plain AUC of length %.3f"
       % (aL.mean(), run["llH"][:, ln].mean(), run["aH"][:, ln].mean()))
    res["baseline"] = dict(length_auc=float(aL.mean()), length_ll=float(run["llH"][:, ln].mean()), length_plain_auc=float(run["aH"][:, ln].mean()))
    # ---- funnel
    pr("\n## funnel: what passes in D and how it does on H (mean over splits)")
    res["funnel"] = {}
    for L in P.LENSES:
        a30, a5 = summ[L + "_aH"].mean(), summ[L + "_aH"][:, :5].mean(); l30, l5 = summ[L + "_llH"].mean(), summ[L + "_llH"][:, :5].mean()
        row = dict(n_pass=float(summ[L + "_npass"].mean()), top30_auc=float(a30), top5_auc=float(a5), top30_ll=float(l30), top5_ll=float(l5))
        if K:
            n30 = null[L + "_aH"].mean((1, 2)); n5 = null[L + "_aH"][:, :, :5].mean((1, 2)); m30 = null[L + "_llH"].mean((1, 2)); m5 = null[L + "_llH"][:, :, :5].mean((1, 2))
            row.update(null_top30_auc=[float(np.median(n30)), float(np.percentile(n30, 95))], p_top30_auc=float(pstat(a30, n30)),
                       null_top5_auc=[float(np.median(n5)), float(np.percentile(n5, 95))], p_top5_auc=float(pstat(a5, n5)),
                       null_top30_ll=[float(np.median(m30)), float(np.percentile(m30, 95))], p_top30_ll=float(pstat(l30, m30)),
                       null_top5_ll=[float(np.median(m5)), float(np.percentile(m5, 95))], p_top5_ll=float(pstat(l5, m5)),
                       null_n_pass=float(null[L + "_npass"].mean()))
        res["funnel"][L] = row
        pr("%-3s passed %6.0f%s | top-30 H AUC %.3f%s LL %+.1f%%%s | top-5 H AUC %.3f%s LL %+.1f%%%s" % (
            L, row["n_pass"], " (null %.0f)" % row["null_n_pass"] if K else "", a30,
            " (null %.3f, 95%% %.3f, p %.3f)" % (*row["null_top30_auc"], row["p_top30_auc"]) if K else "", l30,
            " (null %+.1f%%, p %.3f)" % (row["null_top30_ll"][0], row["p_top30_ll"]) if K else "", a5,
            " (null %.3f, 95%% %.3f, p %.3f)" % (*row["null_top5_auc"], row["p_top5_auc"]) if K else "", l5,
            " (null %+.1f%%, p %.3f)" % (row["null_top5_ll"][0], row["p_top5_ll"]) if K else ""))
    # ---- Andrey's p.p. table
    pr("\n## p.p. table: of the top-30 chosen in D, how many gain on H (mean count per split; null median / 95%)")
    res["pp"] = {}
    for L in P.LENSES:
        ca, cl = counts(summ[L + "_aH"], summ[L + "_llH"]); row = dict(auc=ca.tolist(), ll=cl.tolist())
        if K:
            NA = np.array([counts(null[L + "_aH"][k], null[L + "_llH"][k])[0] for k in range(K)])
            NL = np.array([counts(null[L + "_aH"][k], null[L + "_llH"][k])[1] for k in range(K)])
            row.update(null_auc=[np.median(NA, 0).tolist(), np.percentile(NA, 95, 0).tolist()], p_auc=[float(pstat(ca[i], NA[:, i])) for i in range(len(ca))],
                       null_ll=[np.median(NL, 0).tolist(), np.percentile(NL, 95, 0).tolist()], p_ll=[float(pstat(cl[i], NL[:, i])) for i in range(len(cl))])
        res["pp"][L] = row
        pr("lens %s" % L)
        for i, x in enumerate(P.AUC_PP):
            pr("   AUC >= +%2d p.p.: %5.1f%s" % (x, ca[i], "   (null %.1f / %.1f, p %.3f)" % (row["null_auc"][0][i], row["null_auc"][1][i], row["p_auc"][i]) if K else ""))
        for i, x in enumerate(P.LL_PP):
            pr("   LL  >= +%2d %%  : %5.1f%s" % (x, cl[i], "   (null %.1f / %.1f, p %.3f)" % (row["null_ll"][0][i], row["null_ll"][1][i], row["p_ll"][i]) if K else ""))
    # ---- combos
    pr("\n## combinations of the lens's top k (H AUC / LL, mean over splits; null mean, 95%, p)")
    res["combos"] = {}
    for L in P.LENSES:
        cb = summ[L + "_combo"]; res["combos"][L] = {}
        for j, k in enumerate(P.KS):
            for li, lname in enumerate(("sum", "pooled_lr", "olmo_lr")):
                a, l = np.nanmean(cb[:, j, li, 0]), np.nanmean(cb[:, j, li, 1])
                if not np.isfinite(a):
                    continue
                row = dict(auc=float(a), ll=float(l))
                if K:
                    na, nl = np.nanmean(null[L + "_combo"][:, :, j, li, 0], 1), np.nanmean(null[L + "_combo"][:, :, j, li, 1], 1)
                    row.update(null_auc=[float(np.nanmean(na)), float(np.nanpercentile(na, 95))], p_auc=float(pstat(a, na)),
                               null_ll=[float(np.nanmean(nl)), float(np.nanpercentile(nl, 95))], p_ll=float(pstat(l, nl)))
                res["combos"][L]["%s_k%d" % (lname, k)] = row
                pr("%-3s %-9s k=%-3d AUC %.3f%s | LL %+5.1f%%%s" % (L, lname, k, a, " (null %.3f, 95%% %.3f, p %.3f)" % (*row["null_auc"], row["p_auc"]) if K else "",
                                                                   l, " (null %+.1f%%, 95%% %+.1f%%, p %.3f)" % (*row["null_ll"], row["p_ll"]) if K else ""))
    # ---- per feature
    pr("\n## features most often in a lens's top-30: mean H AUC / LL when selected; confirmed = H AUC >= %.2f and LL > 0" % CONF_AUC)
    res["features"] = {}
    for L in ("O", "X", "M"):
        sel, ma, ml, cf = feature_stats(summ[L + "_top"], summ[L + "_aH"], summ[L + "_llH"], n_cand)
        ok = sel >= MIN_SEL
        nmax_a, nmax_c = [], []
        for k in range(K):
            s2, a2, l2, c2 = feature_stats(null[L + "_top"][k], null[L + "_aH"][k], null[L + "_llH"][k], n_cand)
            o2 = s2 >= MIN_SEL; nmax_a.append(np.nanmax(np.where(o2, a2, np.nan)) if o2.any() else np.nan); nmax_c.append(np.nanmax(c2))
        nmax_a, nmax_c = np.array(nmax_a), np.array(nmax_c)
        order = np.argsort(-np.where(ok, ma, -np.inf))[:25]; rows = []
        for i in order:
            if not ok[i]:
                break
            rows.append(dict(name=names[i], table=meta["table"][i], kind=meta["kind"][i], selected=int(sel[i]), h_auc=round(float(ma[i]), 3),
                             h_ll=round(float(ml[i]), 1), confirmed=round(float(cf[i]), 3),
                             p_global_auc=round(float(pstat(ma[i], nmax_a)), 3) if K else None, p_global_conf=round(float(pstat(cf[i], nmax_c)), 3) if K else None))
        res["features"][L] = dict(rows=rows, null_max_auc=[float(np.nanmedian(nmax_a)), float(np.nanpercentile(nmax_a, 95))] if K else None,
                                  null_max_conf=[float(np.median(nmax_c)), float(np.percentile(nmax_c, 95))] if K else None)
        pr("lens %s (selected in >= %d of %d splits; null: best feature's mean H AUC median %.3f / 95%% %.3f, best confirmed share %.2f / %.2f)"
           % (L, MIN_SEL, S, *(res["features"][L]["null_max_auc"] or [np.nan, np.nan]), *(res["features"][L]["null_max_conf"] or [np.nan, np.nan])))
        for r in rows[:15]:
            pr("   %-55s sel %3d  H AUC %.3f  LL %+5.1f%%  conf %.2f  p_glob %s / %s" % (r["name"][:55], r["selected"], r["h_auc"], r["h_ll"], r["confirmed"],
                                                                                    r["p_global_auc"], r["p_global_conf"]))
    json.dump(res, open(os.path.join(out, "report32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    open(os.path.join(out, "report32.log"), "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
