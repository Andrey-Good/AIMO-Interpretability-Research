"""Exp 47, evaluation of the perturbation columns (A:/Datasets/AIMO/lastlayer/<net>-pert/pert47.csv, pert47.py table).
Single columns: repeated stratified 5-fold over blocks (check37.partition: the 8 partitions of exp 41, stratified by .20 label x source),
the sign of a column fixed on the training tasks of the fold (same-source pair AUC > 0.5), AUC over same-source pairs of the test fold,
pairs summed over the folds of a partition, mean (and sd) over the partitions; separately for the .20 and the .10 org v2 labels.
Addition to the final model of exp 41 (deepseek 'DeepSeek ours v2', qwen 'Qwen .20', olmo 'fix + L.10', skywork 'L3 .20'): the model's
out-of-fold z of the same folds (41-final-models/cache/<net>/K5_r<rep>_f<fold>.pkl, refitted without the fold) + the column's z
(mean / sd and sign from the training tasks, missing = 0), weight 1, nothing else fitted; gain = AUC(sum) - AUC(model) per partition.
usage: eval47.py <net> [columns regex]  -> prints the tables, writes 47-perturbation/eval47_<net>.json"""
import os, sys, re, csv, json, pickle
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
EXP = os.path.join(HERE, "..", "47-perturbation"); CACHE41 = os.path.join(HERE, "..", "41-final-models", "cache")
B = r"A:\Datasets\AIMO\lastlayer"
BASE = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10", "skywork": "L3 .20"}
NREP = 8


def world(net):
    """ids, src, dup, labels .20 / .10 of the target (exp 41 world), cached next to the tables"""
    f = os.path.join(B, net + "-pert", "world47.npz")
    if not os.path.exists(f):
        import search37 as Q, check37 as K
        w = Q.world(net); parts = [K.partition(w, 5, r) for r in range(NREP)]; dup = w["c"]["dup"]
        fold = np.array([[p.get(b, -1) for b in dup] for p in parts])
        np.savez(f, ids=np.array(w["c"]["ids"]), src=w["c"]["src"], dup=dup, y20=w["yt"]["0.20"], y10=w["yt"]["0.10"], fold=fold)
    z = np.load(f); return {k: z[k] for k in z.files}


def pairs_auc(s, idx, y, src):
    num = den = 0.0
    for g in (0, 1):
        p = idx[(y[idx] == 1) & (src[idx] == g)]; n = idx[(y[idx] == 0) & (src[idx] == g)]
        if len(p) and len(n):
            a, b = s[p][:, None], s[n][None, :]; num += (a > b).sum() + 0.5 * (a == b).sum(); den += len(p) * len(n)
    return num, den


def single(x, W, y):
    """mean / sd over the partitions of the test AUC with the sign from the training tasks"""
    src = W["src"]; ok = np.isfinite(x) & (y >= 0); out = []
    for r in range(NREP):
        num = den = 0.0
        for f in range(5):
            te = np.flatnonzero(ok & (W["fold"][r] == f)); tr = np.flatnonzero(ok & (W["fold"][r] != f))
            a, b = pairs_auc(x, tr, y, src); sg = 1.0 if b == 0 or a / b >= 0.5 else -1.0
            a, b = pairs_auc(sg * x, te, y, src); num += a; den += b
        out.append(num / den if den else np.nan)
    return float(np.nanmean(out)), float(np.nanstd(out))


def base_folds(net, W):
    """[(rep, fold, test indices, out-of-fold z of the final model)] from the exp 41 cache"""
    ids = list(W["ids"]); res = []
    for r in range(NREP):
        for f in range(5):
            d = pickle.load(open(os.path.join(CACHE41, net, "K5_r%02d_f%02d.pkl" % (r, f)), "rb"))[BASE[net]]
            te = np.asarray(d["te"]); assert (W["fold"][r][te] == f).all(), "exp 41 folds differ"
            res.append((r, f, te, np.asarray(d["z"], float)))
    return res


def addition(x, W, y, BF):
    """mean / sd over partitions of AUC(model + z(column)) - AUC(model), and AUC(model), on the cache's test tasks labelled at y"""
    src = W["src"]; fin = np.isfinite(x); g, base = [], []
    for r in range(NREP):
        n0 = n1 = den = 0.0
        for rr, f, te, z in BF:
            if rr != r:
                continue
            tr = np.flatnonzero(fin & (W["fold"][r] != f) & (y >= 0)); a, b = pairs_auc(x, tr, y, src)
            sg = 1.0 if b == 0 or a / b >= 0.5 else -1.0; mu, sd = x[tr].mean(), x[tr].std() + 1e-12
            zf = np.where(fin[te], (x[te] - mu) / sd * sg, 0.0); keep = y[te] >= 0; t = te[keep]
            s0 = np.zeros(len(y)); s1 = np.zeros(len(y)); s0[t] = z[keep]; s1[t] = z[keep] + zf[keep]
            a0, b0 = pairs_auc(s0, t, y, src); a1, _ = pairs_auc(s1, t, y, src); n0 += a0; n1 += a1; den += b0
        base.append(n0 / den); g.append((n1 - n0) / den)
    return float(np.mean(g)), float(np.std(g)), float(np.mean(base))


def load(net):
    rows = list(csv.DictReader(open(os.environ.get("EVAL47_CSV") or os.path.join(B, net + "-pert", "pert47.csv"), encoding="utf-8")))
    cols = [c for c in rows[0] if c != "task_id"]; pos = {r["task_id"]: r for r in rows}
    return cols, pos


def main(net, pat=None):
    W = world(net); cols, pos = load(net); ids = list(W["ids"])
    X = {c: np.array([float(pos[i][c]) if i in pos and pos[i][c] not in ("", "nan") else np.nan for i in ids]) for c in cols}
    cols = [c for c in cols if (pat is None or re.search(pat, c)) and np.nanstd(X[c]) > 0 and not c.startswith(("p47_nchg", "p47_prompt"))]
    BF = base_folds(net, W); out = {"n_tasks_with_columns": int(sum(i in pos for i in ids)), "base": BASE[net], "columns": {}}
    for lab in ("y20", "y10"):
        y = W[lab]; out["n_" + lab] = dict(nonrobust=int((y == 1).sum()), robust=int((y == 0).sum()))
    for c in cols:
        r = {}
        for lab in ("y20", "y10"):
            m, s = single(X[c], W, W[lab]); gm, gs, b0 = addition(X[c], W, W[lab], BF)
            r[lab] = dict(auc=round(m, 4), auc_sd=round(s, 4), gain=round(gm, 4), gain_sd=round(gs, 4), base=round(b0, 4))
        out["columns"][c] = r
    os.makedirs(EXP, exist_ok=True); json.dump(out, open(os.path.join(EXP, "eval47_%s%s.json" % (os.environ.get("EVAL47_TAG", ""), net)), "w"), indent=1)
    print("%s: %d tasks with columns, %d columns; .20 %s; .10 %s; base %s AUC .20 %.3f" % (
        net, out["n_tasks_with_columns"], len(cols), out["n_y20"], out["n_y10"], BASE[net], next(iter(out["columns"].values()))["y20"]["base"]))
    key = lambda c: -out["columns"][c]["y20"]["auc"]
    print("%-34s %14s %14s %16s %16s" % ("column", "AUC .20", "AUC .10", "gain .20", "gain .10"))
    show = [c for c in cols if re.search(r"^p47_(tm|diff_kl|diff_hid|cont_kl|cont_hid)_k", c)] + sorted(cols, key=key)[:15]
    for c in dict.fromkeys(show):
        r = out["columns"][c]
        print("%-34s %6.3f ± %.3f %6.3f ± %.3f %+7.3f ± %.3f %+7.3f ± %.3f" % (
            c, r["y20"]["auc"], r["y20"]["auc_sd"], r["y10"]["auc"], r["y10"]["auc_sd"], r["y20"]["gain"], r["y20"]["gain_sd"],
            r["y10"]["gain"], r["y10"]["gain_sd"]))




def summary(pat=r"^(p47_(tm|diff_kl|diff_hid|cont_kl|cont_hid)_k\d+|a47_(len|lp_mean|lp_sum|tr_ent))$"):
    """one line per column x network from every eval47_*.json: AUC .20 / .10 and the gain to the exp 41 model"""
    import glob
    for f in sorted(glob.glob(os.path.join(EXP, "eval47_*.json"))):
        d = json.load(open(f)); tag = os.path.basename(f)[7:-5]
        for c, r in d["columns"].items():
            if re.search(pat, c):
                print("%-28s %-22s AUC .20 %.3f .10 %.3f  gain .20 %+.3f .10 %+.3f  (base %.3f)" % (
                    tag, c, r["y20"]["auc"], r["y10"]["auc"], r["y20"]["gain"], r["y10"]["gain"], r["y20"]["base"]))


def nested(net, lab="y20", pat=r"^p47_"):
    """honest best-of-many: in every training fold the column with the best training AUC (sign included) is chosen and applied to the
    test fold, alone and added to the exp 41 model's out-of-fold z; mean over the 8 partitions"""
    W = world(net); cols, pos = load(net); ids = list(W["ids"]); y = W[lab]; src = W["src"]; BF = base_folds(net, W)
    X = {c: np.array([float(pos[i][c]) if i in pos and pos[i][c] not in ("", "nan") else np.nan for i in ids]) for c in cols
         if re.search(pat, c) and not c.startswith(("p47_nchg", "p47_prompt", "p47_nvar", "p47_len"))}
    X = {c: v for c, v in X.items() if np.isfinite(v).sum() >= 150 and np.nanstd(v) > 0}
    single_r, gain_r, picks = [], [], []
    for r in range(NREP):
        n1 = d1 = n0 = n2 = d2 = 0.0
        for rr, f, te, z in BF:
            if rr != r:
                continue
            best = None
            for c, x in X.items():
                tr = np.flatnonzero(np.isfinite(x) & (W["fold"][r] != f) & (y >= 0)); a, b = pairs_auc(x, tr, y, src)
                if b:
                    v = max(a / b, 1 - a / b)
                    if best is None or v > best[0]:
                        best = (v, c, 1.0 if a / b >= 0.5 else -1.0, x[tr].mean(), x[tr].std() + 1e-12)
            _, c, sg, mu, sd = best; picks.append(c); x = X[c]
            tt = np.flatnonzero(np.isfinite(x) & (W["fold"][r] == f) & (y >= 0)); a, b = pairs_auc(sg * x, tt, y, src); n1 += a; d1 += b
            keep = y[te] >= 0; t = te[keep]; zf = np.where(np.isfinite(x[t]), (x[t] - mu) / sd * sg, 0.0)
            s0 = np.zeros(len(y)); s1 = np.zeros(len(y)); s0[t] = z[keep]; s1[t] = z[keep] + zf
            a0, b0 = pairs_auc(s0, t, y, src); a2, _ = pairs_auc(s1, t, y, src); n0 += a0; n2 += a2; d2 += b0
        single_r.append(n1 / d1); gain_r.append((n2 - n0) / d2)
    from collections import Counter
    print("%s %s nested best-of-%d: test AUC %.3f +- %.3f, gain to exp 41 %+.3f +- %.3f; picked %s" % (
        net, lab, len(X), np.mean(single_r), np.std(single_r), np.mean(gain_r), np.std(gain_r), Counter(picks).most_common(3)))
    return dict(n_columns=len(X), auc=float(np.mean(single_r)), auc_sd=float(np.std(single_r)), gain=float(np.mean(gain_r)),
                gain_sd=float(np.std(gain_r)), picks=Counter(picks).most_common(5))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    elif sys.argv[1] == "nested":
        nested(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
