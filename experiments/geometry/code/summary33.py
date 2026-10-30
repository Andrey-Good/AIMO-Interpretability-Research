"""Exp 33: compact tables over the three targets from cross33_<target>.json -> summary33.log
  A - L alone, every variant: leave-one-out AUC / LL at org .20, AUC on the third, share of splits better than L k=50;
  B - the final models with and without L: every version, L k=50 and the chosen variants as sums and as inputs, the outputs.
usage: summary33.py <out_dir>"""
import json, os, sys

TARGETS = ("olmo", "deepseek", "qwen")
SINGLE = ["k=10", "k=20", "k=30", "k=40", "k=50", "k=100", "L1 10", "L1 20", "L1 30", "L1 40", "PCA 5", "PCA 10", "PCA 20", "PCA 30",
          "chosen: other models", "chosen: target", "target in lens", "target rows"]
MULTI = ["thr .10/.20/.30", "text + rest", "PLS 2", "PLS 3", "per model"]


def main(out):
    R = {t: json.load(open(os.path.join(out, "cross33_%s.json" % t), encoding="utf-8")) for t in TARGETS}
    log = open(os.path.join(out, "summary33.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s); log.write(s + "\n")
    pr("A. L alone: leave-one-out AUC / LL at org .20 | AUC on the third | share of splits better / worse than L k=50")
    pr("%-22s" % "variant" + "".join(" | %-36s" % t for t in TARGETS))
    for v in SINGLE + MULTI:
        cells = []
        for t in TARGETS:
            m = R[t]["models"]["L " + v]; p = R[t]["paired"].get("L %s vs L k=50" % v)
            cells.append("%.3f %+5.1f%% | %.3f | %s" % (m["loo"]["0.20"][0], m["loo"]["0.20"][1], m["third"][0],
                                                       "%.2f/%.2f" % (p[1], p[2]) if p else "  —  "))
        pr("%-22s" % v + "".join(" | %-36s" % x for x in cells))
    pr("\nB. final models: leave-one-out .20 AUC / LL / FA70 [.30 AUC / FA70] | third AUC | better / worse than without L on the splits")
    for t in TARGETS:
        mods, par = R[t]["models"], R[t]["paired"]
        bases = ["final"] if t == "olmo" else [k for k in mods if k.split(" ")[0] in ("Qwen", "DeepSeek") and " + " not in k and not k.endswith(" z")]
        for b in bases:
            pr("-- %s %s" % (t, b))
            if t == "olmo":
                keys = ["final"] + ["final + L " + v for v in SINGLE] + ["final lr", "final lr + L k=50"] + ["final lr + L " + v for v in MULTI]
            else:
                keys = [b, b + " z"] + ["%s + L %s sum %s" % (b, v, w) for v in SINGLE for w in ("0.5", "1")]
                keys += ["%s + L %s input" % (b, v) for v in ("k=50", "chosen: other models", "chosen: target", "target in lens", "target rows") + tuple(MULTI)]
            for k in keys:
                m = mods[k]; l2 = m["loo"]["0.20"]; l3 = m["loo"].get("0.30")
                if t == "olmo":
                    ref = "final + L k=50" if (k.startswith("final + L") and k != "final + L k=50") else \
                          ("final lr + L k=50" if (k.startswith("final lr") and k != "final lr + L k=50") else "final")
                else:
                    ref = b + " z" if " sum " in k else b
                p = par.get("%s vs %s" % (k, ref))
                pr("   %-48s %.3f %+6.1f%% %3d%s | %.3f | %s" % (k, l2[0], l2[1], l2[2], (" [%.3f %3d]" % (l3[0], l3[2])) if l3 else "",
                                                             m["third"][0], ("%.2f/%.2f vs %s" % (p[1], p[2], ref)) if p else ""))


if __name__ == "__main__":
    main(sys.argv[1])
