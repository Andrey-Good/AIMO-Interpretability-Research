"""Exps 37-40, across the networks: the pipeline chosen by the OTHER networks. For every target, every search pipeline that all four
networks ran is ranked by its mean leave-one-block-out AUC on the other three networks (.20 v2); the best one is then read on the target -
the target's labels take no part in the choice (they enter the other networks' pipelines only as training rows of the lens, never their
test). Reported with the target's interval, the paired difference to its reference and the target's null of that pipeline.
usage: summary37.py <out_dir>"""
import os, sys, json, glob, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import report37 as R
import loo32 as L
import olmo32 as P
import cross33 as X
import shared34 as S

DIRS = {"olmo": "37-olmo-rebuild", "skywork": "38-skywork-model", "qwen": "39-qwen-rework", "deepseek": "40-deepseek-combos"}
BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(out):
    W, F, A, N = {}, {}, {}, {}
    for t, d in DIRS.items():
        w = Q.world(t); pn, full, _ = Q.loo_scores(w, Q.cdir(os.path.join(BASE, d), w, "loo")); y = w["yt"]["0.20"]; src = w["c"]["src"]
        a, ll = L.metrics(full, y, src); W[t] = w; F[t] = (pn, full); A[t] = {k: (float(a[i]), float(ll[i])) for i, k in enumerate(pn)}
        nf = sorted(glob.glob(os.path.join(Q.cdir(os.path.join(BASE, d), w, "null"), "p*.pkl"))); N[t] = [pickle.load(open(f, "rb")) for f in nf]
    common = [p for p in Q.NULL_PIPES("skywork") if all(p in A[t] for t in DIRS)]
    log = open(os.path.join(out, "summary37.log"), "w", encoding="utf-8"); res = {"common": common, "targets": {}}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    pr("%d search pipelines run on all four networks; leave-one-out AUC on .20 v2:" % len(common))
    pr("  %-40s %s | mean" % ("pipeline", " ".join("%-8s" % t for t in DIRS)))
    for p in sorted(common, key=lambda p: -np.mean([A[t][p][0] for t in DIRS])):
        pr("  %-40s %s | %.3f" % (p, " ".join("%.3f   " % A[t][p][0] for t in DIRS), np.mean([A[t][p][0] for t in DIRS])))
    refs = {"olmo": ["cur final", "cur final .10"], "skywork": ["L3 .20", "srclen"], "qwen": ["cur Qwen .20 z"],
            "deepseek": ["cur DeepSeek ours z", "cur DeepSeek .20 z", "cur DeepSeek .30 z"]}
    pr("\nchosen by the other three networks (best mean AUC on them), read on the target:")
    for t in DIRS:
        oth = [m for m in DIRS if m != t]; sc = {p: np.mean([A[m][p][0] for m in oth]) for p in common}; best = max(common, key=lambda p: sc[p])
        w = W[t]; pn, full = F[t]; y = w["yt"]["0.20"]; src = w["c"]["src"]; lab = np.flatnonzero(y >= 0); BA, BT = R.boot(full, y, src, lab)
        i = pn.index(best); r = dict(pipe=best, others=float(sc[best]), auc=A[t][best][0], ci=list(map(float, S.ci(BA[:, i]))), ll=A[t][best][1],
                                     fa70=int(X.fa70(full[i][lab], y[lab])), vs={})
        if N[t] and best in N[t][0]["pipes"]:
            na = np.array([n["auc"][N[t][0]["pipes"].index(best)] for n in N[t]]); r["null"] = [float(np.percentile(na, 95)), float((1 + (na >= r["auc"]).sum()) / (1 + len(na)))]
        for rf in refs[t]:
            j = pn.index(rf); d = BA[:, i] - BA[:, j]; lo, hi = np.percentile(d, [5, 95])
            r["vs"][rf] = [r["auc"] - A[t][rf][0], float(lo), float(hi), r["ll"] - A[t][rf][1], int(r["fa70"] - X.fa70(full[j][lab], y[lab]))]
            r["vs"][rf].append(bool(r["vs"][rf][0] > 0 and lo > 0 and r["vs"][rf][3] >= 0))
        res["targets"][t] = r
        pr("  %-8s %s (mean on the others %.3f): AUC %.3f [%.3f; %.3f], LL %+.1f%%, FA70 %d%s" % (
            t, best, sc[best], r["auc"], *r["ci"], r["ll"], r["fa70"], ", null 95%% %.3f p %.3f" % tuple(r["null"]) if "null" in r else ""))
        for rf, v in r["vs"].items():
            pr("           vs %-22s dAUC %+.3f [90%% %+.3f; %+.3f], dLL %+.1f, dFA70 %+d%s" % (rf, *v[:5], "  BETTER" if v[5] else ""))
    json.dump(res, open(os.path.join(out, "summary37.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
