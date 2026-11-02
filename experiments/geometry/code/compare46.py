"""Exp 46: the full models of exp 41 (experiments/geometry/final-models/final_<net>.pkl, trained on whole traces) on the same split
parts: (a) on whole traces - their in-sample P of final_predictions.csv (trained on all 209 tasks, optimistic); (b) on the cut traces
(the raw columns recomputed on prompt + first K tokens, what the server gives them for a trace cut by the time limit).
AUC at .10 / .20 on test, holdout and all labelled tasks; BA with the model's own prior.
usage: compare46.py <K>[,K...]   -> 46-prefix-features/compare46.json"""
import os, sys, json, csv, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S

MAIN = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10", "skywork": "L3 .20"}


def ba(flag, y, m):
    m = m & (y >= 0); pos, neg = m & (y == 1), m & (y == 0)
    return round(float(0.5 * (flag[pos].mean() + (~flag[neg]).mean())), 4) if pos.any() and neg.any() else None


def metrics(p, flag, y10, y20, part):
    out = {}
    for nm, m in (("test", part == 2), ("holdout", part == 3), ("all", part >= 0)):
        for th, y in (("10", y10), ("20", y20)):
            a = S.auc(p, y, m); out["auc_%s%s" % (nm, th)] = None if not np.isfinite(a) else round(a, 4)
            out["ba_%s%s" % (nm, th)] = ba(flag, y, m)
    return out


def main(Ks):
    sp = S.split()["nets"]; f = os.path.join(S.EXP, "compare46.json"); out = json.load(open(f)) if os.path.exists(f) else {}
    fp = list(csv.DictReader(open(os.path.join(S.ROOT, "experiments", "geometry", "final-models", "final_predictions.csv"), encoding="utf-8")))
    for net in S.NETS:
        d = sp[net]; y10, y20, part = np.array(d["y10"]), np.array(d["y20"]), np.array(d["part"])
        art = pickle.load(open(os.path.join(S.ROOT, "experiments", "geometry", "final-models", "final_%s.pkl" % net), "rb"))["model"]
        P = {r["task_id"]: float(r["p_nonrobust_in_sample"]) for r in fp if r["network"] == net and r["version"] == MAIN[net]}
        p = np.array([P.get(t, np.nan) for t in d["task_id"]])
        out.setdefault("full", {})[net] = metrics(p, p > art.prior, y10, y20, part)
        for K in Ks:
            if not os.path.exists(os.path.join(S.PRE, "%s-k%d" % (net, K), "tables", "f13.csv")):
                continue
            raw, _ = S.load(net, K, filt=False)
            if net == "deepseek":
                raw["moment"] = raw.get("final_first_rel", np.full(len(y10), np.nan))
            miss = [c for c in art.raw_columns() if c not in raw]
            n = len(y10); rr = {c: raw.get(c, np.full(n, np.nan)) for c in art.raw_columns()}
            p = art.proba(rr); r = metrics(p, p > art.prior, y10, y20, part); r["missing_columns"] = miss
            out.setdefault("k%d" % K, {})[net] = r
            print(net, K, r)
        print(net, "full in-sample", out["full"][net])
    json.dump(out, open(f, "w"), indent=1)


if __name__ == "__main__":
    main([int(k) for k in sys.argv[1].split(",")])
