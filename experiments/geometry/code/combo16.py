"""Exp 16, combinations asked by Andrey (28.10, after the width table): R8 of the whole path + the answer moment + the width of
the biggest of 4 clusters (k-means K = 4, 'W'), with and without math signs (R8_noop of 12b; 'Wn' = the same width on the
no-sign tokens), always averaged over the 8 block-border offsets (every input at the same offset).
Models: boosting depth 2 (the main model) and 3, 5-fold x 20 per offset; small neural net (1 hidden layer of 8, dropout 0.3,
10 seeds), offset 0, 5-fold x 10. Everything is compared with the main model averaged over the offsets.
Honesty: W was noticed in the descriptive table as the best single in the risk zone among ~90 split variables, so its numbers
are optimistic; for the sets with W the W rows are shuffled (20 copies, the whole CV redone) -> p.
usage: combo16.py <f16.csv> <f16_noop.csv> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
import harness12 as H

MAIN = "R8 + момент (основная)"
SETS = {"R8": ["R8"], "R8 без знаков": ["R8n"], MAIN: ["R8", "mom"], "R8 без знаков + момент": ["R8n", "mom"], "R8 + R8 без знаков + момент": ["R8", "R8n", "mom"],
        "R8 + W": ["R8", "W"], "R8 без знаков + W без знаков": ["R8n", "Wn"],
        "R8 + момент + W": ["R8", "mom", "W"], "R8 без знаков + момент + W": ["R8n", "mom", "W"],
        "R8 без знаков + момент + W без знаков": ["R8n", "mom", "Wn"], "R8 + R8 без знаков + момент + W": ["R8", "R8n", "mom", "W"]}
MODELS = {"gb2": ("gb", {}, 20, True), "gb3": ("gb", {"max_depth": 3}, 20, True),
          "mlp": ("mlp", {"hidden": 8, "dropout": 0.3, "wd": 1e-2, "epochs": 300, "seeds": 10}, 10, False)}
QUICK = os.environ.get("QUICK") == "1"          # smoke test: 1 rep, 2 shuffles, a tiny net
if QUICK:
    MODELS = {"gb2": ("gb", {}, 1, True), "gb3": ("gb", {"max_depth": 3}, 1, True), "mlp": ("mlp", {"hidden": 8, "dropout": 0.3, "wd": 1e-2, "epochs": 5, "seeds": 1}, 1, False)}
SHUF = ("R8 + W", "R8 + момент + W", "R8 без знаков + момент + W", "R8 без знаков + момент + W без знаков")


def design(col, names, s, perm=None):
    return np.column_stack([col[x][s][perm] if perm is not None and x in ("W", "Wn") else col[x][s] for x in names])


def run(model, sets, col, perm=None):
    mod, kw, reps, offs = MODELS[model]; O = list(range(8)) if offs else [0]; n = len(O)
    P = H.oof_many([design(col, sets[k], s, perm) for k in sets for s in O], mod, reps, kw)
    return {k: np.mean(P[j * n:(j + 1) * n], 0) for j, k in enumerate(sets)}


def main(f16, f16n, out):
    warnings.filterwarnings("ignore")
    B = H.base(); t0 = time.time()
    F = H.read_feats(f16, B); N = H.read_feats(f16n, B); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B)
    col = {"R8": [R["R8_off%d" % s] for s in range(8)], "R8n": [R["R8_noop_off%d" % s] for s in range(8)],
           "W": [F["km4_wid_big_o%d" % s] for s in range(8)], "Wn": [N["km4n_wid_big_o%d" % s] for s in range(8)], "mom": [B["moment"]] * 8}
    for s in range(8):
        assert np.allclose(col["R8"][s], F["R8_o%d" % s], atol=1e-6) and np.allclose(col["R8n"][s], N["R8n_o%d" % s], atol=1e-6)
    zone = B["R8"] > H.ZONE; Wm = np.nanmean(np.stack(col["W"]), 0); mom = B["moment"]; ok = np.isfinite(mom)
    res = {"rho_moment_W": round(float(spearmanr(mom[ok], Wm[ok]).statistic), 2),
           "rho_moment_W_zone": round(float(spearmanr(mom[ok & zone], Wm[ok & zone]).statistic), 2),
           "rho_R8_W": round(float(spearmanr(B["R8"], Wm).statistic), 2), "models": {}}
    print("rho(moment, W) = %s, in the zone %s; rho(R8, W) = %s" % (res["rho_moment_W"], res["rho_moment_W_zone"], res["rho_R8_W"]), flush=True)
    P = {m: run(m, SETS, col) for m in MODELS}; pm = P["gb2"][MAIN]
    for m in MODELS:
        res["models"][m] = {k: H.report(p, pm) for k, p in P[m].items()}
        for k, r in res["models"][m].items():
            print("%-4s %-42s ll %.4f dll %+.4f [%+.4f; %+.4f] auc %.3f zone %.3f TP %d FP %d FP@10 %d" % (
                m, k, r["ll"], r["dll"], r["ci"][0], r["ci"][1], r["auc"], r["auc_zone"], r["TP"], r["FP"], r["FP_at_TP10"]), flush=True)
    print("models done %.0fs" % (time.time() - t0), flush=True)
    for a, b in (("R8 + W", "R8"), ("R8 без знаков + W без знаков", "R8 без знаков"), ("R8 без знаков + момент", MAIN)):
        res["%s vs %s" % (a, b)] = H.report(P["gb2"][a], P["gb2"][b]); print("%s vs %s: %s" % (a, b, res["%s vs %s" % (a, b)]), flush=True)
    rng = np.random.default_rng(1); res["shuffle_W"] = {}
    perms = [rng.permutation(len(mom)) for _ in range(2 if QUICK else 20)]
    sub = {k: SETS[k] for k in SHUF}; S = [run("gb2", sub, col, pp) for pp in perms]
    for k in SHUF:
        r = dict(res["models"]["gb2"][k]); q = [H.report(s[k], pm) for s in S]
        for key, better in (("ll", -1), ("auc_zone", 1), ("FP_at_TP10", -1)):
            v = np.array([x[key] for x in q]); r["shuf_" + key] = round(float(np.median(v)), 4)
            r["p_" + key] = round(float((1 + (better * v >= better * r[key]).sum()) / (1 + len(v))), 3)
        res["shuffle_W"][k] = r; print("shuffled W, %s: %s" % (k, r), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
    print("saved", out, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
