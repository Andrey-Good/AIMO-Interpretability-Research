"""Exp 32, part 8 (Andrey 30.10): is the regression of the other models (L) better when it learns from one or two of them
instead of all three? L_S for every non-empty subset S of DeepSeek / Qwen / Skywork: own32.x_part restricted to the models of S
(lens = Stouffer z of their source-controlled AUC with the test hidden, top 50, a feature needs >= min(2, |S|) models; pooled
rows of the models of S, C = 0.1, balanced). The signs of P / coh / far stay those of all three, as in the model.
Checks on the same 200 splits and leave-one-block-out folds as own32, the trio re-chosen on the training part each time:
  L_S alone and the final sum T + P + L_S + 1/2 coh + 1/2 far (F5PL), next to F5P = the sum without L;
  choice of S on the training part only, then the final sum with that S on the test part - does choosing beat all three?
    by L   - the S whose L_S has the best AUC on the Olmo training tasks (L_S never sees Olmo labels: honest on them);
    by sum - the S whose final sum has the best AUC on the training tasks (trio chosen on the same tasks).
usage: subsets32.py <out_dir> [n_split] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools, json, time, warnings, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import own32 as O
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
SUBSETS = [s for k in (1, 2, 3) for s in itertools.combinations(P.OTHERS, k)]
NAME = {"deepseek": "DeepSeek", "qwen": "Qwen", "skywork": "Skywork"}


def tag(s):
    return "+".join(NAME[m] for m in s)


def l_parts(c, hidden):
    """L_S scores of every task for every subset S, the tasks in 'hidden' removed from the other models; X signs (all three)"""
    z, rows = {}, {}
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~hidden)
        z[m] = np.where(hm, L.z_auc(Mm, T, yo[T], c["src"][T]), np.nan); rows[m] = (Mm, T, yo[T])
    Ls, sgn = {}, None
    for s in SUBSETS:
        ok = [np.isfinite(z[m]) for m in s]; n = sum(o.astype(int) for o in ok)
        zX = np.where(n > 0, sum(np.where(o, z[m], 0) for m, o in zip(s, ok)) / np.sqrt(np.maximum(n, 1)), 0.0)
        top = P.top_list(np.abs(zX), c["have"] & (n >= min(2, len(s))), c["cgrp"], 50)
        Xo = np.vstack([rows[m][0][top].T[rows[m][1]] for m in s]); Yo = np.concatenate([rows[m][2] for m in s])
        Ls[s] = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(Xo, Yo).decision_function(c["Mo"][top].T)
        if len(s) == len(P.OTHERS):
            sgn = {k: (1.0 if zX[f] >= 0 else -1.0) for k, f in c["fix"].items()}
    return Ls, sgn


def learn(c, yv, D, test, hidden):
    Mo, src, lab = c["Mo"], c["src"], c["lab"]; Ls, sgn = l_parts(c, hidden)
    zO = L.z_auc(Mo, D, yv[D], src[D]); sO = np.sign(zO); sO[sO == 0] = 1; tri = P.top_list(np.abs(zO), c["have"], c["cgrp"], 3)
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    fx = {k: zl(Mo[f] * sgn[k]) for k, f in c["fix"].items()}
    base = zl((Mo[tri] * sO[tri][:, None]).sum(0) / np.sqrt(3)) + fx["P"] + 0.5 * fx["coh"] + 0.5 * fx["far"]
    full = {s: base + zl(Ls[s]) for s in SUBSETS}
    aD = lambda v: float(P.auc_src(v[None], D, yv[D], src[D])[0])
    byL = max(SUBSETS, key=lambda s: aD(Ls[s])); byF = max(SUBSETS, key=lambda s: aD(full[s]))
    out = {"F5P": base[test]}
    for s in SUBSETS:
        out["L " + tag(s)] = Ls[s][test]; out["F5PL " + tag(s)] = full[s][test]
    out["F5PL chosen by L"] = full[byL][test]; out["F5PL chosen by sum"] = full[byF][test]
    return out, (tag(byL), tag(byF)), Ls


def split_job(c, sp):
    H, Hb, D = sp; out, ch, _ = learn(c, c["y"], D, H, Hb)
    return {k: O.third_metrics(v, c["y"], c["src"], H) for k, v in out.items()}, ch


def loo_job(c, t):
    y, dup = c["y"], c["dup"]; D = np.flatnonzero((y >= 0) & (dup != dup[t])); out, ch, _ = learn(c, y, D, np.array([t]), dup == dup[t])
    return {k: float(v[0]) for k, v in out.items()}, ch


def run(out, n_split=200, n_jobs=8):
    t0 = time.time(); c = O.setup(out); y, lab = c["y"], c["lab"]
    log = open(os.path.join(out, "subsets32.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    for m in P.OTHERS:
        yo = c["oth"][m][2]; pr("%-8s labelled at .20: %3d nonrobust, %3d robust" % (NAME[m], (yo == 1).sum(), (yo == 0).sum()))
    Ls, _ = l_parts(c, np.zeros(len(y), bool)); xp = O.x_part(c, np.zeros(len(y), bool))
    pr("check: L of all three = own32.x_part, max |diff| %.2e" % np.abs(Ls[tuple(P.OTHERS)] - xp["Lsc"]).max())
    pr("rho of L_S with L of all three over the 132 labelled tasks: " + ", ".join(
        "%s %.2f" % (tag(s), np.corrcoef(Ls[s][lab], xp["Lsc"][lab])[0, 1]) for s in SUBSETS[:-1]))
    splits = O.make_splits(c, n_split)
    SP = Parallel(n_jobs=n_jobs)(delayed(split_job)(c, s) for s in splits)
    LO = Parallel(n_jobs=n_jobs)(delayed(loo_job)(c, t) for t in lab)
    models = list(SP[0][0])
    sa = {m: np.array([r[0][m][0] for r in SP]) for m in models}; sf = {m: np.array([r[0][m][1] for r in SP]) for m in models}
    S = {m: np.array([r[0][m] for r in LO]) for m in models}; lm = O.loo_metrics(c, S, y)
    pr("done %.0fs: %d splits, %d leave-one-out folds\n" % (time.time() - t0, n_split, len(lab)))
    pr("%-34s | third: AUC mean  sd  FA(3 of 4)/40 | leave-one-out: AUC  LL   FA9 FA10" % "model")
    res = {"models": {}, "paired": {}, "chosen": {}}
    for m in models:
        r = dict(third_auc=[float(sa[m].mean()), float(sa[m].std())], third_fa=float(np.nanmean(sf[m])), loo=list(lm[m]))
        res["models"][m] = r
        pr("%-34s | %.3f %.3f %4.1f | %.3f %+6.1f%% %3d %3d" % (m, *r["third_auc"], r["third_fa"], *r["loo"]))
    ref, refL = "F5PL " + tag(P.OTHERS), "L " + tag(P.OTHERS)
    pr("\npaired on the splits: mean dAUC on the third, share of splits A better / worse")
    cmp = [(a, b) for a in models if a.startswith("L ") and a != refL for b in (refL,)]
    cmp += [(a, b) for a in models if a.startswith("F5PL") and a != ref for b in (ref, "F5P")]
    for a, b in cmp:
        if True:
            dd = sa[a] - sa[b]; res["paired"]["%s vs %s" % (a, b)] = [float(dd.mean()), float((dd > 0).mean()), float((dd < 0).mean())]
            pr("   %-30s vs %-30s %+.3f  better %.2f, worse %.2f" % (a, b, dd.mean(), (dd > 0).mean(), (dd < 0).mean()))
    for i, how in enumerate(("by L", "by sum")):
        cs, cl = Counter(r[1][i] for r in SP), Counter(r[1][i] for r in LO)
        res["chosen"][how] = {"splits": dict(cs), "loo": dict(cl)}
        pr("chosen %s: splits %s; leave-one-out %s" % (how, cs.most_common(), cl.most_common()))
    np.savez_compressed(os.path.join(out, "subsets32.npz"), models=np.array(models), third_auc=np.array([sa[m] for m in models]),
                        third_fa=np.array([sf[m] for m in models]), loo=np.array([S[m] for m in models]), lab=lab, y=y)
    json.dump(res, open(os.path.join(out, "subsets32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    run(a[1], int(a[2]) if len(a) > 2 else 200, int(a[3]) if len(a) > 3 else 8)
