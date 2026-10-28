"""Exp 16 evaluation. The families are fixed before the run (16-r8-split-length-free/README.md, 'План'):
A   Andrey's transit numbers without length (24): p8 x {sp, sp1} x {ret, same, old, ppp} x
      r = residual on log length (no labels), w = counts pooled over 2048-token windows, z = against 8 surrogates
B   Andrey's R8 split (7): Gaussian-mixture clusters (BIC); [R8_in, R8_between, moment] instead of [R8, moment] ('split',
    null = the share between shuffled, R8 kept), and [R8, moment, f] for share between, own R8 of clusters (weighted mean,
    max), mean distance between centres, widest cluster, separation
C   exploratory: the split with k-means K = 2..8 and the mixture, every feature, the spread of R8 over directions; raw and
    residual on length
A3  Andrey's 'divide by the average' (12): counts of moves (same, old, new, returns, all) and paths per place, p8 x {sp, sp1}
    (exp 14), each divided by the average of the tasks of similar length (Gaussian kernel on log length, the task itself left out)
A2  exploratory: transit numbers on p32 and sentences (r, w, z, real - surrogate) and p8 real - surrogate
D   other features tied to length (|rho| >= 0.5 with log length; no labels used to choose) from all earlier tables, as
    residuals on length
Offset ensemble (12b/15): a design with R8 is fitted once per block-border offset, with R8 (and the split) of that offset;
the 8 predictions are averaged. Family null: rows of all features of the family permuted jointly (same permutation),
max gain over the family -> p_family; the same permutations give p_single per feature.
usage: eval16.py <f16.csv> <out.json> [parts=A,A3,B,C,A2,D]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, re, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import norm, rankdata, spearmanr
import harness12 as H

TABLES = ("f209_plus.csv", "f04.csv", "f05.csv", "f07.csv", "f08.csv", "f10.csv", "f12.csv", "f12b.csv", "f13.csv",
          "f14_L36.csv", "f14_sent.csv", "f14_static.csv", "f14_graph.csv")
CLS = ("gmm", "km2", "km3", "km4", "km6", "km8")
SPLIT = ("k", "in", "between", "eta2", "wid_max", "wid_min", "wid_mean", "wid_big", "wid_cv", "r8c_wmean", "r8c_max",
         "r8c_min", "r8c_big", "dist_mean", "dist_min", "dist_max", "dist_nn", "sep")
DIRS = ("top1", "top3", "pr", "n50", "r8_top1")
QS = ("ret", "same", "old", "ppp")
SKIP = re.compile(r"^(i|seconds|loglen|logprompt|think_tok|n_tok|n_win|found|A36_R_w8|R8|R8_off0)$|_sur$")
OFFS = range(8)
QUICK = os.environ.get("QUICK") == "1"          # smoke test of every code path: 1 rep, 1 permutation


def resid(f, L):
    """residual of the normal scores of f on log length (quadratic); no labels; nan stays nan"""
    out = np.full(len(f), np.nan); ok = np.isfinite(f) & np.isfinite(L)
    if ok.sum() < 20 or np.std(f[ok]) == 0:
        return out
    z = norm.ppf((rankdata(f[ok]) - 0.5) / ok.sum()); A = np.c_[np.ones(ok.sum()), L[ok], L[ok] ** 2]
    out[ok] = z - A @ np.linalg.lstsq(A, z, rcond=None)[0]
    return out


def per_len(f, L, bw=0.3):
    """f divided by the average f of the tasks of similar length (Gaussian kernel on log length, the task left out); no labels"""
    out = np.full(len(f), np.nan); ok = np.isfinite(f) & np.isfinite(L)
    K = np.exp(-0.5 * ((L[ok][:, None] - L[ok][None]) / bw) ** 2); np.fill_diagonal(K, 0)
    m = K @ f[ok] / K.sum(1)
    out[ok] = np.where(m > 0, f[ok] / np.where(m > 0, m, 1), np.nan)
    return out


_PB = {}


def base_pred(R8s, mom, reps, offs):
    key = (reps, tuple(offs))
    if key not in _PB:
        _PB[key] = np.mean(H.oof_many([np.c_[R8s[s], mom] for s in offs], "gb", reps), 0)
    return _PB[key]


def design(f, s, R8s, mom, kind="add", perm=None):
    x = f[s] if f.ndim == 2 else f
    if perm is not None:
        x = x[perm]
    if kind == "split":
        return np.c_[R8s[s] * (1 - x), R8s[s] * x, mom]
    return np.c_[R8s[s], mom, x]


def at0(f):
    return f[0] if f.ndim == 2 else f


def family(feats, kinds, R8s, mom, offs, reps, n_perm, seed=0, tag=""):
    if QUICK:
        reps, n_perm = 1, 1
    B = H.base(); names = list(feats); Wsum = B["W"].sum(); t0 = time.time(); m = len(offs)
    pb = base_pred(R8s, mom, reps, offs); lb = H.task_ll(pb).sum()

    def run(perm):
        P = H.oof_many([design(feats[k], s, R8s, mom, kinds.get(k, "add"), perm) for k in names for s in offs], "gb", reps)
        preds = [np.mean(P[j * m:(j + 1) * m], 0) for j in range(len(names))]
        return preds, np.array([(lb - H.task_ll(p).sum()) / Wsum for p in preds])

    preds, gain = run(None)
    out = {}
    for k, p, g in zip(names, preds, gain):
        r = H.report(p, pb); r.pop("ci", None); r["gain"] = round(float(g), 4)
        if kinds.get(k, "add") == "add":
            r.update({"single_" + a: b for a, b in H.single(at0(feats[k])).items()})
        out[k] = r
    print("  %s: %d features x %d offsets x %d reps, real pass %.0fs" % (tag, len(names), m, reps, time.time() - t0), flush=True)
    rng = np.random.default_rng(seed); G = []
    for j in range(n_perm):
        G.append(run(rng.permutation(len(mom)))[1])
        if j % 10 == 9:
            print("    %s null %d/%d  %.0fs" % (tag, j + 1, n_perm, time.time() - t0), flush=True)
    if n_perm:
        G = np.array(G); mx = G.max(1)
        for j, k in enumerate(names):
            out[k]["p_family"] = round(float((1 + (mx >= gain[j]).sum()) / (1 + n_perm)), 3)
            out[k]["p_single"] = round(float((1 + (G[:, j] >= gain[j]).sum()) / (1 + n_perm)), 3)
        out["_null"] = dict(max_median=round(float(np.median(mx)), 4), max_p95=round(float(np.percentile(mx, 95)), 4),
                            n_perm=n_perm, best=names[int(gain.argmax())], best_gain=round(float(gain.max()), 4))
        print("  %s done %.0fs: best %s gain %.4f; null max median %.4f p95 %.4f" % (tag, time.time() - t0, names[int(gain.argmax())],
              gain.max(), np.median(mx), np.percentile(mx, 95)), flush=True)
    return out


def confirm(f, kind, R8s, mom, offs, reps=20, n_shuffle=30, seed=1, name=""):
    if QUICK:
        reps, n_shuffle = 1, 2
    t0 = time.time(); m = len(offs)
    pb = base_pred(R8s, mom, reps, offs)
    p = np.mean(H.oof_many([design(f, s, R8s, mom, kind) for s in offs], "gb", reps), 0)
    r = H.report(p, pb)
    rng = np.random.default_rng(seed); X = []
    for _ in range(n_shuffle):
        pm = rng.permutation(len(mom)); X += [design(f, s, R8s, mom, kind, pm) for s in offs]
    Q = H.oof_many(X, "gb", reps)
    S = [H.report(np.mean(Q[j * m:(j + 1) * m], 0), pb) for j in range(n_shuffle)]
    for key, better in (("ll", -1), ("auc_zone", 1), ("FP_at_TP10", -1)):
        v = np.array([s[key] for s in S]); r["shuf_" + key] = round(float(np.median(v)), 4)
        r["p_" + key] = round(float((1 + (better * v >= better * r[key]).sum()) / (1 + n_shuffle)), 3)
    print("confirm %s: %s  (%.0fs)" % (name, r, time.time() - t0), flush=True)
    return r, p


def top(res, n):
    return sorted([k for k in res if not k.startswith("_")], key=lambda k: -res[k]["gain"])[:n]


def main(f16, out, parts="A,A3,B,C,A2,D"):
    B = H.base(); F = H.read_feats(f16, B); L = B["loglen"]; mom = B["moment"]; parts = parts.split(","); t0 = time.time()
    R8s = [F["R8_o%d" % s] for s in OFFS]
    assert np.allclose(R8s[0], B["R8"], atol=1e-3), "R8 of f16 differs from the main model's R8"
    po = lambda stem: np.stack([F["%s_o%d" % (stem, s)] for s in OFFS])
    pr = lambda A: np.stack([resid(a, L) for a in A])
    res = {"baseline_offsets_reps20": H.report(base_pred(R8s, mom, 20, OFFS)), "main_reps20": H.report(H.main_oof(20))}
    print("baseline (offset ensemble, reps 20):", res["baseline_offsets_reps20"], flush=True)
    fam, kinds = {}, {}
    if "A" in parts:
        fa = {}
        for a in ("sp", "sp1"):
            for q in QS:
                k = "p8_%s_%s" % (a, q)
                fa[k + "|r"] = resid(F[k], L); fa[k + "|w"] = F[k + "_win"]; fa[k + "|z"] = F[k + "_z"]
        res["A"] = family(fa, {}, R8s, mom, OFFS, 5, 50, tag="A"); fam.update(fa)
    if "A3" in parts:
        G = H.read_feats(os.path.join(H.TAB, "f14_L36.csv"), B); f3 = {}
        for a in ("sp", "sp1"):
            c = {q: G["p8_%s_%s" % (a, q)] for q in ("tr_same", "tr_old", "tr_new", "n_transits", "n_places")}
            c["tr_ret"] = c["tr_same"] + c["tr_old"]; c["ppp"] = c["n_transits"] / np.where(c["n_places"] > 0, c["n_places"], np.nan)
            for q in ("tr_same", "tr_old", "tr_new", "tr_ret", "n_transits", "ppp"):
                f3["p8_%s_%s|m" % (a, q)] = per_len(c[q], L)
        res["A3"] = family(f3, {}, R8s, mom, OFFS, 5, 50, tag="A3"); fam.update(f3)
    if "B" in parts:
        fb = {"split_in_between": po("gmm_eta2"), "eta2": po("gmm_eta2"), "r8c_wmean": po("gmm_r8c_wmean"), "r8c_max": po("gmm_r8c_max"),
              "dist_mean": po("gmm_dist_mean"), "wid_max": po("gmm_wid_max"), "sep": po("gmm_sep")}
        kinds["split_in_between"] = "split"
        res["B"] = family(fb, kinds, R8s, mom, OFFS, 5, 100, tag="B"); fam.update(fb)
    if "C" in parts:
        fc = {}
        for c in CLS:
            for k in SPLIT:
                if "%s_%s_o0" % (c, k) in F and np.nanstd(F["%s_%s_o0" % (c, k)]) > 0:     # k of k-means is constant
                    fc["%s_%s" % (c, k)] = po("%s_%s" % (c, k)); fc["%s_%s|r" % (c, k)] = pr(fc["%s_%s" % (c, k)])
        for k in DIRS:
            fc["dir_" + k] = po("dir_" + k); fc["dir_%s|r" % k] = pr(fc["dir_" + k])
        res["C"] = family(fc, {}, R8s, mom, OFFS, 2, 20, tag="C"); fam.update(fc)
    if "A2" in parts:
        f2 = {}
        for rep in ("p32", "sent", "p8"):
            for a in ("sp", "sp1"):
                for q in QS:
                    k = "%s_%s_%s" % (rep, a, q)
                    if rep != "p8":
                        f2[k + "|r"] = resid(F[k], L); f2[k + "|z"] = F[k + "_z"]
                        if rep == "p32":
                            f2[k + "|w"] = F[k + "_win"]
                    f2[k + "|d"] = F[k + "_dsur"]
        res["A2"] = family(f2, {}, R8s, mom, OFFS, 2, 20, tag="A2"); fam.update(f2)
    if "D" in parts:
        fd, src = {}, {}
        for t in TABLES:
            for k, v in H.read_feats(os.path.join(H.TAB, t), B).items():
                if SKIP.search(k) or not np.isfinite(v).any() or np.nanstd(v) == 0:
                    continue
                ok = np.isfinite(v)
                if ok.sum() < 100 or abs(spearmanr(v[ok], L[ok]).statistic) < 0.5:
                    continue
                name = "%s:%s|r" % (t[:-4], k); fd[name] = resid(v, L); src[name] = t
        print("D: %d features tied to length (|rho| >= 0.5)" % len(fd), flush=True)
        res["D"] = family(fd, {}, R8s, mom, [0], 3, 20, tag="D")
        by = {}
        for k in fd:
            if res["D"][k]["gain"] > by.get(src[k], ("", -9))[1]:
                by[src[k]] = (k, res["D"][k]["gain"])
        res["D_best_by_table"] = {t: dict(feature=k, **{a: res["D"][k][a] for a in ("gain", "ll", "auc_zone", "FP_at_TP10", "p_family", "p_single")})
                                  for t, (k, g) in by.items()}
        res["D_n_by_table"] = {t: sum(1 for s in src.values() if s == t) for t in TABLES}
        fam.update(fd)
    # confirmation: the two best of every pre-registered family, the best of every exploratory one
    res["confirm"] = {}; P = {}
    for part, n in (("A", 2), ("A3", 1), ("B", 2), ("C", 1), ("A2", 1), ("D", 1)):
        if part in res:
            for k in top(res[part], n):
                r, p = confirm(fam[k], kinds.get(k, "add"), R8s, mom, OFFS, name=k)
                res["confirm"]["%s: %s" % (part, k)] = r; P[k] = p
    np.save(out.replace(".json", "_oof.npy"), np.array([P[k] for k in P])); res["confirm_order"] = list(P)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("saved", out, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
