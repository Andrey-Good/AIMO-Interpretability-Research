"""Family A (layer 36): every feature alone, every pair (logistic, C chosen inside folds), pairs/triples with R_w8 on
stumps, and an honest nested forward selection (features chosen inside each outer training fold).
usage: pairs_A.py <table.csv> <out_dir>"""
import itertools, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
import tune_top as T

TABLE = None


def setup(table):
    labels = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    ids, names, X = E.load(table, labels); hard, soft, W, drop = E.targets(ids, labels)
    strat = np.where(hard == -1, 2, hard)
    cols = [j for j, k in enumerate(names) if (re.match(r"^A36_", k) or k in ("loglen",) or re.match(r"^R(4|8|16)_(last4096|think)$|^R8_last2048$", k))
            and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
    return names, X, hard, soft, W, strat, cols


def score(args):
    table, feats, kind, reps = args
    names, X, hard, soft, W, strat, _ = setup(table)
    cols = [names.index(f) for f in feats]
    res, loss, _, oofm = E.cv_eval(X, soft, W, hard, strat, lambda Xtr: T.cands(kind, cols), reps=reps)
    m = hard >= 0; thr = np.average(soft, weights=W); pr = oofm >= thr
    res["ba"] = float(0.5 * (np.mean(pr[m & (hard == 1)]) + np.mean(~pr[m & (hard == 0)])))
    res["feats"] = list(feats); res["kind"] = kind
    return res


def forward_select_fit(names, kmax=3):
    """Returns a fitter that, on its training data, greedily picks up to kmax features (inner CV log-loss, lr C=0.3)
    from the candidate pool, then fits lr with C chosen in an inner split."""
    def fitter(pool):
        def fit(A, y, w):
            strat = (y > 0.5).astype(int)
            chosen, best = [], 1e9
            for _ in range(kmax):
                cand = None
                for j in pool:
                    if j in chosen:
                        continue
                    cs = chosen + [j]
                    _, f = E.inner_select(A, y, w, strat, [("lr", lambda B, yy, ww, cs=cs: (lambda g: lambda Z: g(Z[:, cs]))(E.fit_lr(B[:, cs], yy, ww, 0.3)))])
                    o = np.zeros(len(y))
                    from sklearn.model_selection import StratifiedKFold
                    for itr, ite in StratifiedKFold(5, shuffle=True, random_state=0).split(A, strat):
                        o[ite] = E.fit_lr(A[itr][:, cs], y[itr], w[itr], 0.3)(A[ite][:, cs])
                    s = E.wll(y, o, w).sum() / w.sum()
                    if cand is None or s < cand[0]:
                        cand = (s, j)
                if cand[0] < best - 1e-4:
                    best = cand[0]; chosen.append(cand[1])
                else:
                    break
            g = E.fit_lr(A[:, chosen], y, w, 0.3)
            fit.last = [names[c] for c in chosen]
            return lambda B: g(B[:, chosen])
        return fit
    return fitter


def main():
    table, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    names, X, hard, soft, W, strat, cols = setup(table)
    feats = [names[j] for j in cols]
    t0 = time.time()
    jobs = [(table, (f,), "lr", 5) for f in feats]
    jobs += [(table, p, "lr", 5) for p in itertools.combinations(feats, 2)]
    others = [f for f in feats if f != "A36_R_w8"]
    jobs += [(table, ("A36_R_w8", f), "gb", 5) for f in others]
    jobs += [(table, ("A36_R_w8", "loglen", f), "gb", 5) for f in others if f != "loglen"]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(score, jobs, chunksize=4))
    json.dump(res, open(os.path.join(out, "pairs.json"), "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s", flush=True)
    single = sorted([r for r in res if len(r["feats"]) == 1], key=lambda r: r["ll"])
    pairs = sorted([r for r in res if len(r["feats"]) == 2 and r["kind"] == "lr"], key=lambda r: r["ll"])
    gbp = sorted([r for r in res if r["kind"] == "gb"], key=lambda r: r["ll"])
    fmt = lambda r: f"{' + '.join(r['feats']):58s} AUC {r['auc_hard']:.3f}/{r['auc_band']:.3f} BA {r['ba']:.3f} LL {r['ll']:.4f}"
    print("\n# single features (logistic), best 15 by LL"); [print(fmt(r)) for r in single[:15]]
    print("\n# pairs (logistic), best 15 by LL"); [print(fmt(r)) for r in pairs[:15]]
    print("\n# R_w8 + one / R_w8 + len + one (stumps), best 15 by LL"); [print(fmt(r)) for r in gbp[:15]]
    # honest: forward selection (up to 3 features) inside each outer fold
    fs = forward_select_fit(names)(cols)
    res_h, loss, chosen, oofm = E.cv_eval(X, soft, W, hard, strat, lambda Xtr: [("fs", fs)], reps=3)
    m = hard >= 0; thr = np.average(soft, weights=W); pr = oofm >= thr
    res_h["ba"] = float(0.5 * (np.mean(pr[m & (hard == 1)]) + np.mean(~pr[m & (hard == 0)])))
    print("\n# honest nested forward selection (<=3 features, logistic):", {k: round(v, 4) for k, v in res_h.items()})
    json.dump(dict(single=single[:30], pairs=pairs[:30], stumps=gbp[:30], honest=res_h), open(os.path.join(out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
