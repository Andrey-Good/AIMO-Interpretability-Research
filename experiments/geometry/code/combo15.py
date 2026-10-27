"""Exp 15: combinations of the inputs that came out of 12-14, and different models (autoresearch, Andrey 27.10).
Inputs come from a JSON spec: {"tables": [csv, ...], "base": [names], "alt_base": {name: [names]}, "candidates": [names]}.
Feature sets: base; every alt base; base + each candidate; base + each pair of candidates; base + all candidates.
Models (same folds, 5-fold x 20, soft targets):
  stumps (boosting depth 1), gb2 (the main model's boosting), gb3 (depth 3), tree2 / tree3 (one tree, leaf >= 20),
  lr (L2 logistic regression on quantile-normal inputs), lr_inter (+ pairwise products, C 0.3),
  mlp (one hidden layer of 8, dropout 0.3, weight decay, mean of 10 seeds).
Two-level ('cascade'): level 1 = the main model; level 2 = logistic regression on [logit p1, candidates], trained only on
  the training tasks that level 1 ranks in its top 35% (where the false alarms live), applied to the test tasks above the
  same level-1 cut; everything is fitted inside the training folds.
Honest nested choice: the (feature set, model) pair is chosen by inner CV inside every training fold, scored outside.
Offset ensemble (12b/12c): the main model jumps when the 8-token block borders move, so with "offsets": true every set that
holds R8 (or R8_noop) is fitted 8 times, once with R8 of each border offset, and the 8 out-of-fold predictions are averaged;
the baseline is the main model averaged the same way. The mlp is run without offsets (slow), the nested choice at offset 0.
usage: combo15.py <spec.json> <out.json>"""
import itertools, json, sys, time, warnings, numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
import harness12 as H

MODELS = {"stumps": ("gb", {"max_depth": 1}), "gb2": ("gb", {}), "gb3": ("gb", {"max_depth": 3}),
          "tree2": ("tree", {"max_depth": 2}), "tree3": ("tree", {"max_depth": 3}),
          "lr": ("lr", {"C": 1.0}), "lr_inter": ("lr", {"C": 0.3, "inter": True}),
          "mlp": ("mlp", {"hidden": 8, "dropout": 0.3, "wd": 1e-2, "epochs": 300, "seeds": 10})}


def feature_sets(spec):
    b, c = spec["base"], spec["candidates"]
    S = {"base": b}
    for k, v in spec.get("alt_base", {}).items():
        S[k] = v
    for x in c:
        S["base+" + x] = b + [x]
    for x, y in itertools.combinations(c, 2):
        S["base+%s+%s" % (x, y)] = b + [x, y]
    if len(c) > 2:
        S["base+all"] = b + c
    for k, v in spec.get("alt_base", {}).items():
        if c:
            S[k + "+all"] = v + c
    return S


def cascade_rep(X1, Xc, soft, W, strat, r, top=0.35):
    """one repetition of the two-level model, everything fitted inside the training folds"""
    warnings.filterwarnings("ignore")
    p = np.zeros(len(soft))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X1, strat):
        # level-1 out-of-fold scores on the training part (inner 5-fold) and its scores on the test part
        p1_tr = np.zeros(len(tr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=500 + r).split(X1[tr], strat[tr]):
            p1_tr[b] = H.fit_predict("gb", X1[tr][a], soft[tr][a], W[tr][a], X1[tr][b], {})
        p1_te = H.fit_predict("gb", X1[tr], soft[tr], W[tr], X1[te], {})
        cut = np.quantile(p1_tr, 1 - top); sel = p1_tr >= cut
        lg = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
        Z_tr = np.c_[lg(p1_tr), Xc[tr]][sel]; Z_te = np.c_[lg(p1_te), Xc[te]]
        out = p1_te.copy(); hi = p1_te >= cut
        if hi.any() and sel.sum() >= 20:
            out[hi] = H.fit_predict("lr", Z_tr, soft[tr][sel], W[tr][sel], Z_te[hi], {"C": 0.5})
        p[te] = out
    return p


def nested_rep(Xs, soft, W, strat, r, combos):
    """choose (set, model) inside every training fold by inner CV log-loss; returns outer predictions and choices"""
    warnings.filterwarnings("ignore")
    p = np.zeros(len(soft)); chosen = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=200 + r).split(Xs[combos[0][0]], strat):
        best, bl = None, np.inf
        for s, m in combos:
            X = Xs[s]; mod, kw = MODELS[m]; l = 0.0
            for a, b in StratifiedKFold(5, shuffle=True, random_state=700 + r).split(X[tr], strat[tr]):
                q = np.clip(H.fit_predict(mod, X[tr][a], soft[tr][a], W[tr][a], X[tr][b], kw), 1e-4, 1 - 1e-4)
                l += -(W[tr][b] * (soft[tr][b] * np.log(q) + (1 - soft[tr][b]) * np.log(1 - q))).sum()
            if l < bl:
                best, bl = (s, m), l
        mod, kw = MODELS[best[1]]; X = Xs[best[0]]
        p[te] = H.fit_predict(mod, X[tr], soft[tr], W[tr], X[te], kw); chosen.append("%s | %s" % best)
    return p, chosen


def main(spec_path, out):
    spec = json.load(open(spec_path, encoding="utf-8")); B = H.base(); t0 = time.time()
    F = {"R8": B["R8"], "moment": B["moment"], "loglen": B["loglen"]}
    for p in spec["tables"]:
        F.update(H.read_feats(p, B))
    S = feature_sets(spec); Xs = {k: np.column_stack([F[x] for x in v]) for k, v in S.items()}
    offs = range(8) if spec.get("offsets") else [None]
    sub = lambda x, o: x if o is None else {"R8": "R8_off%d" % o, "R8_noop": "R8_noop_off%d" % o}.get(x, x)
    Xo = {(k, o): np.column_stack([F[sub(x, o)] for x in v]) for k, v in S.items() for o in offs}
    pb = np.mean(H.oof_many([Xo[("base", o)] for o in offs], "gb", 20), 0) if spec.get("offsets") else H.main_oof(20)
    res = {"spec": spec, "sets": S, "grid": {}, "baseline": H.report(pb)}
    print("baseline (main model%s): %s" % (", offset ensemble" if spec.get("offsets") else "", res["baseline"]), flush=True)
    for m, (mod, kw) in MODELS.items():
        if m == "mlp":
            names = [k for k in S if k == "base" or k in spec.get("alt_base", {}) or k.endswith("+all")]
            P = H.oof_many([Xs[k] for k in names], mod, 10, kw); pm = H.main_oof(20)
            for k, p in zip(names, P):
                res["grid"]["%s | %s" % (k, m)] = dict(H.report(p, pm), note="offset 0, 10 reps")
        else:
            names = list(S); keys = [(k, o) for k in names for o in offs]
            P = H.oof_many([Xo[q] for q in keys], mod, 20, kw)
            for k in names:
                p = np.mean([P[j] for j, q in enumerate(keys) if q[0] == k], 0)
                res["grid"]["%s | %s" % (k, m)] = H.report(p, pb)
        print("%s: %d sets, %.0fs" % (m, len(names), time.time() - t0), flush=True)
    top = sorted(res["grid"], key=lambda k: res["grid"][k]["ll"])[:15]
    print("best by LL:", [(k, res["grid"][k]["ll"], res["grid"][k]["FP_at_TP10"]) for k in top], flush=True)
    # two-level model
    X1 = B["X"]; res["cascade"] = {}
    cand_sets = {"all": spec["candidates"]} if spec["candidates"] else {}
    cand_sets.update({x: [x] for x in spec["candidates"]})
    for k, v in cand_sets.items():
        Xc = np.column_stack([F[x] for x in v])
        Xc = np.where(np.isfinite(Xc), Xc, np.nanmedian(Xc, 0))
        Pc = Parallel(n_jobs=H.JOBS)(delayed(cascade_rep)(X1, Xc, B["soft"], B["W"], B["strat"], r) for r in range(20))
        res["cascade"][k] = dict(H.report(np.mean(Pc, 0), H.main_oof(20)), note="offset 0"); print("cascade", k, res["cascade"][k], flush=True)
    # honest nested choice over the grid without the slow mlp
    combos = [tuple(k.split(" | ")) for k in res["grid"] if not k.endswith("| mlp")]
    outs = Parallel(n_jobs=H.JOBS)(delayed(nested_rep)(Xs, B["soft"], B["W"], B["strat"], r, combos) for r in range(10))
    pn = np.mean([o[0] for o in outs], 0); ch = {}
    for o in outs:
        for c in o[1]:
            ch[c] = ch.get(c, 0) + 1
    Pm = np.mean([H._one_rep("gb", B["X"], B["soft"], B["W"], B["strat"], 200 + r, {}) for r in range(10)], 0)
    res["nested"] = dict(H.report(pn, Pm), n_combos=len(combos), chosen=dict(sorted(ch.items(), key=lambda kv: -kv[1])[:12]),
                         main_same_folds=H.report(Pm))
    print("nested:", res["nested"], flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("saved", out, res["seconds"], "s")


if __name__ == "__main__":
    main(*sys.argv[1:3])
