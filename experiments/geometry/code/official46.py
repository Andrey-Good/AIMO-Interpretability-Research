"""Exp 46, side question: the organizers' official labels on our tasks ($AIMO_DATA/official-labels/official_mapped.csv).
source = agg: network qwen3-8b:low (not one of ours), task-level; nonrobust = not model_is_robust; a task listed twice with the same
label keeps it, with different labels it is excluded. (source = val: 8 tasks, other networks - only counted, not used.)
For each of our four networks, with its FULL (uncut) feature tables:
  agreement  official vs our v2 org-style labels (.10 / .20): share of equal answers among tasks labelled in both, AUC of our
             1 - org_score_0.10 / 0.20 for the official nonrobust
  singles    every feature against the official labels: repeated stratified 4-fold x 10 CV (seed 46) over the labelled tasks, sign on the
             fold's train part (as select46); stable = signed fold AUC > .5 in >= 70% of folds and mean >= .57; the same CV on our .10
             labels (all labelled tasks of the network) -> features strong on both
  exp 41     AUC of the in-sample P of the final models (final_predictions.csv, main version) for the official labels
usage: official46.py   -> 46-prefix-features/official46.json, official46.log"""
import os, sys, csv, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S
import screen19 as S19

OFF = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "official-labels", "official_mapped.csv")
TAB = {"deepseek": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab"), "qwen": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "qwen-tab"), "olmo": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "olmo-tab"),
       "skywork": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "skywork-tab")}
MAIN = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10", "skywork": "L3 .20"}


def official():
    rows = list(csv.DictReader(open(OFF, encoding="utf-8"))); lab = {}
    for r in rows:
        if r["source"] == "agg":
            lab.setdefault(r["task_id"], set()).add(r["model_is_robust"] == "False")
    val = sorted({r["task_id"] for r in rows if r["source"] == "val"})
    return {t: int(next(iter(v))) for t, v in lab.items() if len(v) == 1}, sum(len(v) > 1 for v in lab.values()), val


def cv_single(Z, y, rows):
    F = S.folds(y, rows); fa = []
    for tr, va in F:
        s = np.sign(S.auc_cols(Z[tr], y[tr]) - 0.5); s[s == 0] = 1
        fa.append((S.auc_cols(Z[va], y[va]) - 0.5) * s + 0.5)
    fa = np.array(fa); lab = rows[y[rows] >= 0]; sg = np.sign(S.auc_cols(Z[lab], y[lab]) - 0.5)
    return fa.mean(0), (fa > 0.5).mean(0), sg


def main():
    lab, conflicts, val = official(); out = {"n_official_agg_tasks": len(lab), "conflicting_excluded": conflicts, "val_tasks": len(val), "nets": {}}
    logf = open(os.path.join(S.EXP, "official46.log"), "w", encoding="utf-8")
    def pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n")
    pr("official agg: %d tasks (%d nonrobust), %d conflicting excluded; val: %d tasks (not used)" % (len(lab), sum(lab.values()), conflicts, len(val)))
    fp = list(csv.DictReader(open(os.path.join(S.ROOT, "experiments", "geometry", "final-models", "final_predictions.csv"), encoding="utf-8")))
    for net in S.NETS:
        ids, y10, y20 = S.labels(net); yo = np.array([lab.get(t, -1) for t in ids])
        orgr = {r["task_id"]: r for r in csv.DictReader(open(S.LAB % net, encoding="utf-8"))}
        r = {"n": int((yo >= 0).sum()), "nonrobust": int((yo == 1).sum())}
        for th, y in ((".10", y10), (".20", y20)):
            m = (yo >= 0) & (y >= 0)
            r["agree" + th] = dict(n=int(m.sum()), equal=round(float((yo[m] == y[m]).mean()), 3),
                                   table=[[int(((yo == a) & (y == b) & m).sum()) for b in (0, 1)] for a in (0, 1)])
            sc = np.array([1 - float(orgr[t]["org_score_0" + th]) for t in ids]); r["auc_our_score" + th] = round(S.auc(sc, yo), 3)
        P = {x["task_id"]: float(x["p_nonrobust_in_sample"]) for x in fp if x["network"] == net and x["version"] == MAIN[net]}
        r["exp41_auc_official"] = round(S.auc(np.array([P.get(t, np.nan) for t in ids]), yo), 3)
        _, cols, fam, data = S19.load_tables(TAB[net], ids)
        cols = [c for c in cols if np.isfinite(data[c]).mean() >= 0.5 and len(np.unique(data[c][np.isfinite(data[c])])) >= 5]
        Z = np.column_stack([S.nscore(data[c]) for c in cols]); allr = np.arange(len(ids))
        mo, so, sgo = cv_single(Z, yo, allr); m10, s10, sg10 = cv_single(Z, y10, allr)
        st_o = (so >= 0.7) & (mo >= 0.57); st_10 = (s10 >= 0.7) & (m10 >= 0.57); both = st_o & st_10 & (sgo == sg10)
        r.update(n_features=len(cols), stable_official=int(st_o.sum()), stable_our10=int(st_10.sum()), stable_both_same_sign=int(both.sum()))
        # null: how many stable on the official labels by chance (labels permuted 20 times)
        rng = np.random.default_rng(46); null = []
        for _ in range(20):
            yp = yo.copy(); ix = np.flatnonzero(yo >= 0); yp[ix] = yo[ix][rng.permutation(len(ix))]
            mp, sp_, _ = cv_single(Z, yp, allr); null.append(int(((sp_ >= 0.7) & (mp >= 0.57)).sum()))
        r["stable_official_null_mean"] = float(np.mean(null)); r["stable_official_null_p95"] = float(np.percentile(null, 95))
        o = np.argsort(-mo)
        r["top_official"] = [dict(name=cols[j], cv_off=round(float(mo[j]), 3), share=round(float(so[j]), 2), sign_off=int(sgo[j]),
                                  cv_our10=round(float(m10[j]), 3), sign_our10=int(sg10[j])) for j in o[:20]]
        ob = [j for j in o if both[j]]
        r["strong_on_both"] = [dict(name=cols[j], cv_off=round(float(mo[j]), 3), cv_our10=round(float(m10[j]), 3), sign=int(sgo[j])) for j in ob[:20]]
        out["nets"][net] = r
        pr("\n== %s: %d official-labelled tasks (%d nonrobust); agreement .10 %s .20 %s; AUC of our 1-org_score .10 %.3f .20 %.3f; exp 41 P -> official AUC %.3f" % (
            net, r["n"], r["nonrobust"], r["agree.10"], r["agree.20"], r["auc_our_score.10"], r["auc_our_score.20"], r["exp41_auc_official"]))
        pr("   features %d: stable on official %d (null mean %.1f, p95 %.0f), on our .10 %d, on both (same sign) %d" % (
            len(cols), st_o.sum(), r["stable_official_null_mean"], r["stable_official_null_p95"], st_10.sum(), both.sum()))
        for x in r["top_official"][:10]:
            pr("   off %-40s %.3f (%.2f) %+d | our .10 %.3f %+d" % (x["name"][:40], x["cv_off"], x["share"], x["sign_off"], x["cv_our10"], x["sign_our10"]))
        for x in r["strong_on_both"][:10]:
            pr("   BOTH %-40s off %.3f our .10 %.3f sign %+d" % (x["name"][:40], x["cv_off"], x["cv_our10"], x["sign"]))
    json.dump(out, open(os.path.join(S.EXP, "official46.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
