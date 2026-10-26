"""Selection-corrected estimate: the choice among ALL (pool, model, hyper-parameter) candidates of tune_top is made
inside each outer training fold by inner 5-fold weighted log-loss. Compare with the best configuration's own score:
the gap is the optimism of picking the best-looking configuration.
usage: honest_select.py <table.csv> <out.json> [--reps 3] [--kinds lr,gb]"""
import argparse, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
import tune_top as T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("table"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--kinds", default="lr,gb")
    a = ap.parse_args()
    labels = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X = E.load(a.table, labels); hard, soft, W, drop = E.targets(ids, labels)
    strat = np.where(hard == -1, 2, hard)
    pools = {p: [j for j, k in enumerate(names) if re.search(rx, k) and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
             for p, rx in T.POOLS.items()}
    allc = []
    for p, cols in pools.items():
        for kind in a.kinds.split(","):
            allc += [(f"{p} | {lab}", f) for lab, f in T.cands(kind, cols)]
    print(len(allc), "candidates", flush=True)
    res, loss, chosen, oofm = E.cv_eval(X, soft, W, hard, strat, lambda Xtr: allc, reps=a.reps)
    L0 = names.index("loglen")
    base, bl, _, _ = E.cv_eval(X, soft, W, hard, strat, lambda Xtr: T.cands("lr", [L0]), reps=a.reps)
    m = hard >= 0; thr = np.average(soft, weights=W); pr = oofm >= thr
    res["ba"] = float(0.5 * (np.mean(pr[m & (hard == 1)]) + np.mean(~pr[m & (hard == 0)])))
    res["dll"] = res["ll"] - base["ll"]; res["dll_ci"] = list(map(float, E.boot_dll(loss, bl, W)))
    vals, cnt = np.unique(chosen, return_counts=True)
    res["choices"] = {str(v): int(c) for v, c in sorted(zip(vals, cnt), key=lambda t: -t[1])}
    res["length"] = base
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "choices"}, indent=1)); print(list(res["choices"].items())[:8])


if __name__ == "__main__":
    main()
