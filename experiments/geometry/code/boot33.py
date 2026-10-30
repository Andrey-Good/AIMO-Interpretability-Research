"""Exp 33: is a leave-one-out difference between two scores more than noise? Paired bootstrap over the labelled tasks (positives
and negatives resampled separately, 2000 times): AUC over same-source pairs of A minus B, 95% interval, share of resamples A > B;
also the false alarms at 70% caught on the full data. Rows: L added to the final models (pre-set variants), from cross33_<t>.npz.
usage: boot33.py <out_dir>"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import own32 as O
import cross33 as X

N_BOOT = 2000


def pairs(t):
    if t == "olmo":
        return [("final + L k=50", "final"), ("final + L PCA 30", "final + L k=50"), ("final + L k=100", "final + L k=50")]
    vers = X.VERS[t]; nm = {"qwen": "Qwen", "deepseek": "DeepSeek"}[t]; out = []
    for v in vers:
        b = "%s %s" % (nm, v); bz = b + " z"          # sums against the standardised model, inputs against the model itself
        out += [(bz, b), ("%s + L k=50 sum 0.5" % b, bz), ("%s + L k=50 sum 1" % b, bz), ("%s + L k=50 input" % b, b),
                ("%s + L L1 30 sum 0.5" % b, bz), ("%s + L chosen: other models sum 0.5" % b, bz), ("%s + L target in lens sum 0.5" % b, bz)]
    return out


def main(out):
    src = O.setup(X.OUT32)["src"]; log = open(os.path.join(out, "boot33.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    for t in ("olmo", "deepseek", "qwen"):
        z = np.load(os.path.join(out, "cross33_%s.npz" % t)); names = list(z["names"]); S = z["loo"]
        for yd, y in (("0.20", z["y20"]), ("0.30", z["y30"])) if t != "olmo" else (("0.20", z["y20"]),):
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); rng = np.random.default_rng(33)
            B = [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(N_BOOT)]
            pr("== %s, leave-one-out on org %s (%d nonrobust / %d robust)" % (t, yd, len(pos), len(neg)))
            for a, b in pairs(t):
                sa, sb = S[names.index(a)], S[names.index(b)]
                full = lambda s: float(P.auc_src(s[None], np.r_[pos, neg], y[np.r_[pos, neg]], src[np.r_[pos, neg]])[0])
                d = np.array([P.auc_src(np.vstack([sa, sb]), i, y[i], src[i]) @ np.array([1, -1]) for i in B])
                fa = lambda s: X.fa70(s[y >= 0], y[y >= 0])
                pr("   %-44s vs %-16s dAUC %+.3f [%+.3f; %+.3f], A > B in %.0f%% | FA70 %d vs %d" % (
                    a, b, full(sa) - full(sb), np.percentile(d, 2.5), np.percentile(d, 97.5), 100 * (d > 0).mean(), fa(sa), fa(sb)))


if __name__ == "__main__":
    main(sys.argv[1])
