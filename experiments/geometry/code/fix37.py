"""Exps 37-40, the 01.11 corrections after the independent critic -> <out>/fix_<net>.log / .json and loo_scores_<net>.csv:
  sources  nonrobust / labelled tasks by source (text_ / src_);
  A/F/C    the stepwise criterion was not held out (its pool came from the outer lens of all training tasks, the held-out third
           included): the same methods with pool and order from the inner 2/3 of every split ('Ai', 'Fi', 'Ci'), was -> became;
  decisive leave-one-out next to the 200 thirds and the repeated K-fold (check37), LL with the source in the calibration (the score's
           standardised value + the source indicator, logistic C = 1, leave-one-task-out, against the source-only model - the
           'incremental' LL), the null from the most permutations available (cheap pipelines 200 / 100, the fixed A 40, the grid 20 -
           resolution 1/21) and the rule read with that LL;
  cross    the pipeline chosen by the other networks, now in every test block without that block's tasks in the other networks' AUC.
usage: fix37.py <net> <out>      fix37.py cross <out_dir_for_the_summary>"""
import os, sys, csv, json, glob, pickle, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import report37 as R
import loo32 as L
import olmo32 as P
import own32 as O
import cross33 as X
import shared34 as S
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIRS = {"olmo": "37-olmo-rebuild", "skywork": "38-skywork-model", "qwen": "39-qwen-rework", "deepseek": "40-deepseek-combos"}
REF = {"olmo": ["cur final .10", "cur final"], "skywork": ["L3 .20", "srclen z"], "qwen": ["cur Qwen .20 z", "cur Qwen .30 z"],
       "deepseek": ["cur DeepSeek ours z", "cur DeepSeek .20 z", "cur DeepSeek .30 z"]}
KEY = {"olmo": ["cur final .10", "cur final", "fix all .20", "cur L", "L4 .20", "A all .20 + L4 .20", "Ai all .20 + L4 .20", "R4 10", "R4 10 + L4 .20",
                "T3 own .10", "T3 own .10 + A all .20 + L4 .20 + L4 .10", "L4 .20 + L4 .10", "srclen z"],
       "skywork": ["L3 .20", "srclen z", "R4 10", "L4 .20", "A all .20 + L4 .20", "Ai all .20 + L4 .20", "A own .10c20", "Ai own .10c20",
                   "F own .10c20", "Fi own .10c20", "T3 all .10", "R4 10 + L3 .20", "R4 10 + srclen", "A own .10c20 + R4 10", "F own .10c20 + R4 10"],
       "qwen": ["cur Qwen .20 z", "cur Qwen .30 z", "T3 own .10 + A all .20", "T3 own .10 + Ai all .20", "A all .20 + L4 .20", "Ai all .20 + L4 .20",
                "R4 10", "cur Qwen .20 + R4 10", "srclen z"],
       "deepseek": ["cur DeepSeek ours z", "cur DeepSeek .20 z", "cur DeepSeek .30 z", "T10 own .20", "A own .10c20", "Ai own .10c20", "F own .10c20",
                    "Fi own .10c20", "A all .20 + L4 .20", "Ai all .20 + L4 .20", "R4 10", "cur DeepSeek .20 + R4 10", "srclen z"]}
FIXED = [("A all .20", "Ai all .20"), ("F all .20", "Fi all .20"), ("C all .20", "Ci all .20"), ("A own .10c20", "Ai own .10c20"),
         ("F own .10c20", "Fi own .10c20"), ("A all .20 + L4 .20", "Ai all .20 + L4 .20"), ("A own .10c20 + L4 .20", "Ai own .10c20 + L4 .20")]


def ll_src(s, y, src):
    """LL gain (%) of score + source over the source-only model, leave-one-task-out (C = 1 on both, as the critic's ll_src.py)"""
    lab = np.flatnonzero(y >= 0); z = (s[lab] - s[lab].mean()) / (s[lab].std() + 1e-12); yl = y[lab].astype(float); sr = src[lab].astype(float)
    tot = tot0 = 0.0; Xs = np.c_[z, sr]
    for i in range(len(lab)):
        tr = np.ones(len(lab), bool); tr[i] = False
        p = LogisticRegression(C=1.0, tol=1e-9, max_iter=1000).fit(Xs[tr], yl[tr]).predict_proba(Xs[[i]])[0, 1]
        p0 = LogisticRegression(C=1.0, tol=1e-9, max_iter=1000).fit(sr[tr, None], yl[tr]).predict_proba(sr[[i], None])[0, 1]
        p, p0 = np.clip(p, 1e-4, 1 - 1e-4), np.clip(p0, 1e-4, 1 - 1e-4)
        tot -= yl[i] * np.log(p) + (1 - yl[i]) * np.log(1 - p); tot0 -= yl[i] * np.log(p0) + (1 - yl[i]) * np.log(1 - p0)
    return 100 * (tot0 - tot) / tot0


def src_only_ll(y, src):
    """LL gain (%) of the source-only model over the constant, leave-one-task-out"""
    lab = np.flatnonzero(y >= 0); yl = y[lab].astype(float); sr = src[lab].astype(float); a = c = 0.0
    for i in range(len(lab)):
        tr = np.ones(len(lab), bool); tr[i] = False; pr = np.clip(yl[tr].mean(), 1e-4, 1 - 1e-4)
        p0 = np.clip(LogisticRegression(C=1.0, tol=1e-9, max_iter=1000).fit(sr[tr, None], yl[tr]).predict_proba(sr[[i], None])[0, 1], 1e-4, 1 - 1e-4)
        a -= yl[i] * np.log(p0) + (1 - yl[i]) * np.log(1 - p0); c -= yl[i] * np.log(pr) + (1 - yl[i]) * np.log(1 - pr)
    return 100 * (c - a) / c


def nulls(out, w):
    """{pipe: (AUC array over the permutations, 'merged')} from every null cache of the network; permutation k has the same seed in every
    cache (search37.permuted, 900000 + k), so the caches are merged by k"""
    acc = {}
    for d in sorted(glob.glob(os.path.join(out, "cache", "%s_v2_null*" % w["target"]))):
        for f in sorted(glob.glob(os.path.join(d, "p*.pkl"))):
            k = int(os.path.basename(f)[1:4]); n = pickle.load(open(f, "rb"))
            for j, p in enumerate(n["pipes"]):
                acc.setdefault(p, {})[k] = float(n["auc"][j])
    return {p: (np.array([v[k] for k in sorted(v)]), "merged") for p, v in acc.items()}


def thirds(out, w, t):
    """{pipe: (200,) third AUC} from the main thirds cache and the fix one"""
    y = w["yt"]["0.20"]; src = w["c"]["src"]; sp = Q.splits_of(w, 200); TH = {}
    dirs = [Q.cdir(out, w, "thirds_%d" % len(Q.all_pipes(t)))] + sorted(glob.glob(os.path.join(out, "*", "cache", "%s_v2_thirds_*" % t))) + [Q.cdir(out, w, "thirds_fix")]
    for d in dirs:
        fs = sorted(glob.glob(os.path.join(d, "s*.pkl")))
        if len(fs) != 200:
            continue
        th = [pickle.load(open(f, "rb")) for f in fs]
        for k in [k for k in th[0] if not k.startswith("_")]:
            TH[k] = np.array([O.third_metrics(r[k], y, src, s[0])[0] for r, s in zip(th, sp)])
    return TH


def run(t, out):
    w = Q.world(t); c = w["c"]; y = w["yt"]["0.20"]; src = c["src"]; lab = np.flatnonzero(y >= 0); ids = c["ids"]
    pn, full, inf = Q.loo_scores(w, Q.cdir(out, w, "loo")); A, LLg = L.metrics(full, y, src); BA, BT = R.boot(full, y, src, lab)
    NL = nulls(out, w); TH = thirds(out, w, t); kf = json.load(open(os.path.join(out, "kfold_%s.json" % t))) if os.path.exists(os.path.join(out, "kfold_%s.json" % t)) else None
    log = open(os.path.join(out, "fix_%s.log" % t), "w", encoding="utf-8"); res = {"net": t}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    so = src_only_ll(y, src); res["src_only_ll"] = so
    res["sources"] = {g: [int(((y == 1) & (src == i)).sum()), int(((y >= 0) & (src == i)).sum())] for g, i in (("src_", 0), ("text_", 1))}
    pr("%s, .20 v2: nonrobust / labelled by source: src_ %d / %d, text_ %d / %d; the source alone (leave-one-task-out logistic) gives LL %+.1f%% "
       "over the constant" % (t, *res["sources"]["src_"], *res["sources"]["text_"], so))
    # was -> became for the stepwise methods
    pr("\nA/F/C: pool from the outer lens (was) -> pool and order from the inner 2/3 of every split (became): leave-one-out AUC | thirds | null")
    res["fixed"] = {}
    for a, b in FIXED:
        if a in pn and b in pn:
            r = dict(was=float(A[pn.index(a)]), became=float(A[pn.index(b)]), was_third=float(TH[a].mean()) if a in TH else None,
                     became_third=float(TH[b].mean()) if b in TH else None)
            res["fixed"][a] = r
            pr("  %-24s %.3f -> %.3f | thirds %s -> %s" % (a, r["was"], r["became"], "%.3f" % r["was_third"] if r["was_third"] else "-",
                                                         "%.3f" % r["became_third"] if r["became_third"] else "-"))
    # decisive table
    refs = [r_ for r_ in REF[t] if r_ in pn]; ref = refs[0]; ir = pn.index(ref); keys = [k for k in KEY[t] if k in pn]
    LS = {k: ll_src(full[pn.index(k)], y, src) for k in keys}
    pr("\ndecisive, reference %s: LOO AUC [95%%] | dAUC [90%%] | LL (vs constant) | LL with the source (vs the source-only model), dLL | FA70 | "
       "thirds (share better than the reference) | K-fold within: K=5, K=10 (d) | null: n, 95%%, p" % ref)
    res["decisive"] = {}
    for k in keys:
        i = pn.index(k); d = BA[:, i] - BA[:, ir]; lo, hi = np.percentile(d, [5, 95]); fa = X.fa70(full[i][lab], y[lab])
        r = dict(auc=float(A[i]), ci=list(map(float, S.ci(BA[:, i]))), d=float(A[i] - A[ir]), d90=[float(lo), float(hi)], ll=float(LLg[i]),
                 ll_src=float(LS[k]), d_ll_src=float(LS[k] - LS[ref]), fa70=int(fa))
        if k in TH:
            r["third"] = float(TH[k].mean())
            if ref in TH:
                r["third_better"] = float((TH[k] > TH[ref]).mean())
        if kf and k in kf["pipes"]:
            r["kfold"] = {K: [float(np.mean(kf["K"][K][k]["within"])), float(np.mean(np.array(kf["K"][K][k]["within"]) - np.array(kf["K"][K][kf["ref"]]["within"]))),
                              float(np.mean(kf["K"][K][k]["pooled"]))] for K in kf["K"]}
        if k in NL:
            na, tag = NL[k]; r["null"] = dict(n=len(na), tag=tag, p=float((1 + (na >= A[i]).sum()) / (1 + len(na))),
                                              q95=float(np.percentile(na, 95)) if len(na) >= 40 else None, max=float(na.max()) if len(na) >= 40 else None)
        r["better"] = bool(r["d"] > 0 and lo > 0 and r["d_ll_src"] >= 0)
        res["decisive"][k] = r
        kfs = " | ".join("K=%s %.3f (%+.3f)" % (K, v[0], v[1]) for K, v in r.get("kfold", {}).items()) or "-"
        nus = ("n %d p %.3f%s" % (r["null"]["n"], r["null"]["p"], ", 95%% %.3f, max %.3f" % (r["null"]["q95"], r["null"]["max"]) if r["null"]["q95"] else
                                  " (resolution 1/%d)" % (r["null"]["n"] + 1))) if "null" in r else "-"
        pr("  %-40s %.3f [%.3f; %.3f] | %+.3f [%+.3f; %+.3f] | %+5.1f%% | %+5.1f%%, %+5.1f | %3d | %s | %s | %s%s" % (
            k, r["auc"], *r["ci"], r["d"], lo, hi, r["ll"], r["ll_src"], r["d_ll_src"], fa,
            "%.3f (%.2f)" % (r["third"], r.get("third_better", np.nan)) if "third" in r else "-", kfs, nus, "  BETTER" if r["better"] else ""))
    for rr in refs[1:]:
        j = pn.index(rr)
        for k in keys:
            if k in REF[t]:
                continue
            i = pn.index(k); d = BA[:, i] - BA[:, j]; lo, hi = np.percentile(d, [5, 95])
            res.setdefault("vs", {}).setdefault(rr, {})[k] = [float(A[i] - A[j]), float(lo), float(hi), float(LS[k] - LS.get(rr, np.nan))]
        pr("  vs %s: %s" % (rr, "; ".join("%s %+.3f [%+.3f; %+.3f], dLLsrc %+.1f" % (k, *v) for k, v in res["vs"][rr].items())))
    # the scores themselves, for an audit through Git
    with open(os.path.join(out, "loo_scores_%s.csv" % t), "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f); wr.writerow(["task_id", "label_020", "source"] + keys)
        for i in lab:
            wr.writerow([ids[i], int(y[i]), "text_" if src[i] else "src_"] + ["%.6g" % full[pn.index(k), i] for k in keys])
    json.dump(res, open(os.path.join(out, "fix_%s.json" % t), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def cross(out):
    """the pipeline chosen by the other three networks; in every test block of the target, their AUC without that block's tasks"""
    W, F, RAW = {}, {}, {}
    for t, d in DIRS.items():
        w = Q.world(t); dd = Q.cdir(os.path.join(BASE, d), w, "loo"); pn, full, _ = Q.loo_scores(w, dd); W[t] = w; F[t] = (pn, full)
        RAW[t] = {b: pickle.load(open(os.path.join(dd, "b%03d.pkl" % b), "rb"))[0] for b in Q.blocks_of(w)}
    common = [p for p in Q.NULL_PIPES("skywork") if all(p in F[t][0] for t in DIRS)]
    log = open(os.path.join(out, "cross37.log"), "w", encoding="utf-8"); res = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    pr("the pipeline chosen by the other three networks (mean leave-one-out AUC on them over the %d common search pipelines), in every test block "
       "of the target without that block's tasks; the chosen pipeline's score standardised in its fold" % len(common))
    for t in DIRS:
        w = W[t]; y = w["yt"]["0.20"]; src = w["c"]["src"]; dup = w["c"]["dup"]; lab = w["lab"]; oth = [m for m in DIRS if m != t]
        sc = np.full(len(y), np.nan); ch = {}
        for b in Q.blocks_of(w):
            mean = {}
            for p in common:
                v = []
                for m in oth:
                    pm, fm = F[m]; ym = W[m]["yt"]["0.20"]; keep = np.flatnonzero((ym >= 0) & (dup != b))
                    v.append(P.auc_src(fm[pm.index(p)][None], keep, ym[keep], src[keep])[0])
                mean[p] = np.mean(v)
            best = max(common, key=lambda p: mean[p]); ch[best] = ch.get(best, 0) + 1
            s = RAW[t][b][best].astype(float); s = (s - s[lab].mean()) / (s[lab].std() + 1e-9)
            te = np.flatnonzero((dup == b) & (y >= 0)); sc[te] = s[te]
        a, ll = L.metrics(sc[None], y, src); pn, full = F[t]; refs = REF[t]
        res[t] = dict(auc=float(a[0]), ll=float(ll[0]), chosen=ch, ll_src=float(ll_src(sc, y, src)))
        rl = [r_ for r_ in refs if r_ in pn]; M = np.vstack([sc[None], full[[pn.index(r_) for r_ in rl]]]); BA, _ = R.boot(M, y, src, lab)
        Ar = L.metrics(M, y, src)[0]
        res[t]["vs"] = {r_: [float(Ar[0] - Ar[1 + j]), *map(float, np.percentile(BA[:, 0] - BA[:, 1 + j], [5, 95]))] for j, r_ in enumerate(rl)}
        pr("  %-8s chosen: %s -> AUC %.3f, LL %+.1f%%, LL with the source %+.1f%%; %s" % (t, sorted(ch.items(), key=lambda x: -x[1]), a[0], ll[0], res[t]["ll_src"],
                                                                                     "; ".join("vs %s %+.3f [90%% %+.3f; %+.3f]" % (r_, *v) for r_, v in res[t]["vs"].items())))
    json.dump(res, open(os.path.join(out, "cross37.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "cross":
        cross(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2])
