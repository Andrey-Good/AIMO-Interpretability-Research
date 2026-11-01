"""Exp 41 (Andrey 01.11, evening): the final models of the four networks, each trained on organizer labels .10 and on .20 (v2, exp 35),
always checked on .20 v2; Olmo also with its trio T and its other-network regression L trained on different labels; the True/False answer.
Nothing is chosen on test tasks: every fold refits the whole model (the trio, the lenses and L, the signs of the fixed parts, the
calibration, the threshold) on its training tasks; the test tasks and their copies are hidden from every network.
Models (the current inputs; only the training labels change):
  DeepSeek  main_model (8 offset boostings, depth 2, on R8 without operators + moment) on ours (exp 01 soft labels, the current version),
            ours v2 (exp 36), org .10 / .20 / .30;
  Qwen      qwen_model (LR on memory path, moment, cluster count) on org .10 / .20 / .30;
  Olmo      shared34.final_fold with the trio T chosen on Olmo's labels a and L fitted on the other networks' labels b (a, b in .10 / .20):
            final = z(T) + z(P) + 1/2 z(coh) + 1/2 z(far) + z(L) (signs of P, coh, far from the lens of L), noL = the same without L;
            the parts T, L and fix = z(P) + 1/2 z(coh) + 1/2 z(far) alone;
  Skywork   L3 (exps 32-38: lens of the other three, top 50, LR C = 0.1 balanced) on .10 / .20; R4 (ridge alpha 10 on 1 - org_score of all
            four networks, lens of the four, one-hot network) on .20 / .10.
Checks on the target's .20 v2 labels:
  LOO   leave-one-block-out; AUC over same-source pairs of the scores standardised in every fold (z over the labelled tasks, label-free);
  K=k   repeated k-fold over blocks (check37.partition: stratified by label x source); k = 2 (train on one half, test on the other half),
        3, 5, 10; AUC over same-source pairs inside one test fold, summed over the folds; mean over the partitions;
  LL    a 1-D logistic calibration (C = 1) of the training tasks' scores on their .20 labels, applied to the test tasks; gain over the
        constant (share of .20 nonrobust among the training tasks);
  BA    balanced accuracy of the True/False answer on the test tasks (= accuracy if the test is half robust, half nonrobust; the
        organizers' val-sample has 9 robust / 19 nonrobust). 'False' (nonrobust) when the score passes a threshold fixed on the training
        tasks: q-rules flag the share q of the training tasks (all of them, labelled or not), q = share of .20 nonrobust (q20), of .10
        nonrobust (q10) or fixed 0.10 / 0.20 / 0.30 / 0.50; 'platt' flags calibrated p > share of .20 nonrobust; 'youden' takes the
        threshold with the best balanced accuracy on the training tasks themselves.
usage: final41.py run <net> <out> [n_jobs]     all checks of one network (cached per fold)
       final41.py check                        one Olmo fold: the reimplemented final equals shared34.final_fold
       final41.py report <out>                 the tables of all networks"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, pickle, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import shared34 as S
import cross33 as X
import olmo32 as P
import check37 as K
import main_model as MM
import qwen_model as QM
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, Ridge

warnings.filterwarnings("ignore")
NETS = Q.NETS
OURS2 = os.path.join(Q.LAB2, "ours", "labels-%s.csv")
KS = {2: 20, 3: 20, 5: 8, 10: 8}                     # k -> number of partitions
QFIX = (0.10, 0.20, 0.30, 0.50)
RULES = ["q20", "q10"] + ["q%.2f" % q for q in QFIX] + ["platt", "youden"]
REF = {"deepseek": "DeepSeek ours", "qwen": "Qwen .20", "olmo": "final T.20 L.20", "skywork": "L3 .20"}
SH = {"0.10": ".10", "0.20": ".20", "0.30": ".30"}


# ---------------- data ----------------
def world(t):
    w = Q.world(t); ids = list(w["c"]["ids"])
    rows = {m: {r["task_id"]: r for r in csv.DictReader(open(os.path.join(Q.LAB2, "org-style", "org-%s.csv" % m), encoding="utf-8"))}
            for m in NETS}
    w["s10"] = {m: np.array([1 - float(rows[m][i]["org_score_0.10"]) for i in ids]) for m in NETS}
    if t == "deepseek":
        o = {r["task_id"]: r for r in csv.DictReader(open(OURS2 % "deepseek", encoding="utf-8"))}
        w["ours2"] = (np.array([1 - float(o[i]["robust_score"]) for i in ids]), np.array([1 - float(o[i]["p_band"]) for i in ids]))
    return w


# ---------------- the models ----------------
def lens(LZ, nets, thr, TR):
    return Q.stouffer([LZ[(m, thr)].z(TR[None])[:, 0] for m in nets])


def fit_L3(w, LZ, TR, thr, nets=None):
    """L of exps 32-38: lens of the other networks at thr, top 50 (one per group), their labelled rows, LR C = 0.1 balanced"""
    t = w["target"]; Mt, ht = w["W"][t]; nets = nets or [m for m in NETS if m != t]
    zo, no = lens(LZ, nets, thr, TR); top = P.top_list(np.abs(zo), ht & (no >= 2), w["c"]["cgrp"], 50); Xs, Ys = [], []
    for m in nets:
        y = Q.lab_of(w, m, thr); T = np.flatnonzero((y >= 0) & TR); Xs.append(w["W"][m][0][top].T[T]); Ys.append(y[T])
    mod = X.lr(np.vstack(Xs), np.concatenate(Ys)); coef = getattr(mod, "coef_", np.zeros((1, 0)))[0]
    info = dict(top=top.tolist(), coef=coef.tolist(), intercept=float(getattr(mod, "intercept_", [0.0])[0]), zlens=zo)
    return mod.decision_function(Mt[top].T).astype(float), info


def fit_R4(w, LZ, TR, thr, alpha=10.0):
    """ridge on the continuous target 1 - org_score_thr of every training task of all four networks, lens of the four at thr"""
    t = w["target"]; Mt, ht = w["W"][t]; soft = w["soft"] if thr == "0.20" else w["s10"]
    zo, no = lens(LZ, NETS, thr, TR); top = P.top_list(np.abs(zo), ht & (no >= 2), w["c"]["cgrp"], 50); Xs, Ys = [], []
    for j, m in enumerate(NETS):
        T = np.flatnonzero(TR & np.isfinite(soft[m])); oh = np.zeros((len(T), 4), np.float32); oh[:, j] = 1
        Xs.append(np.c_[w["W"][m][0][top].T[T], oh]); Ys.append(soft[m][T])
    rg = Ridge(alpha=alpha).fit(np.vstack(Xs), np.concatenate(Ys)); oh = np.zeros((len(Mt[0]), 4), np.float32); oh[:, NETS.index(t)] = 1
    info = dict(top=top.tolist(), coef=rg.coef_.tolist(), intercept=float(rg.intercept_))
    return rg.predict(np.c_[Mt[top].T, oh]).astype(float), info


def olmo_fold(w, LZ, hid):
    """shared34.final_fold with T on Olmo's labels a and L (and the signs of the fixed parts) on the other networks' labels b"""
    c = w["c"]; src, cg = c["src"], c["cgrp"]; Mt, ht = w["W"]["olmo"]; lab = w["lab"]; TR = ~hid
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    out, info = {}, {}
    for a in ("0.10", "0.20"):
        y = w["yt"][a]; D = np.flatnonzero((y >= 0) & TR); zO = Q.L.z_auc(Mt, D, y[D], src[D]); sO = np.sign(zO); sO[sO == 0] = 1
        tri = P.top_list(np.abs(zO), ht, cg, 3); out["T" + SH[a]] = zl((Mt[tri] * sO[tri][:, None]).sum(0) / np.sqrt(3))
        info["T" + SH[a]] = dict(tri=tri.tolist(), sign=sO[tri].tolist())
    for b in ("0.10", "0.20"):
        s, inf = fit_L3(w, LZ, TR, b); zX = inf.pop("zlens"); info["L" + SH[b]] = inf; out["L" + SH[b]] = s
        sg = {k: (1.0 if zX[f] >= 0 else -1.0) for k, f in c["fix"].items()}; info["fix" + SH[b]] = sg
        fx = {k: zl(Mt[f] * sg[k]) for k, f in c["fix"].items()}; out["fix" + SH[b]] = fx["P"] + 0.5 * fx["coh"] + 0.5 * fx["far"]
    for a in (".10", ".20"):
        for b in (".10", ".20"):
            base = out["T" + a] + out["fix" + b]
            out["noL T%s fix%s" % (a, b)] = base; out["final T%s L%s" % (a, b)] = base + zl(out["L" + b])
    for b in (".10", ".20"):                            # added after the first count: the final without the trio
        out["fix + L" + b] = out["fix" + b] + zl(out["L" + b])
    return out, info


def fold41(w, LZ, hid):
    """every model of the target refitted without the tasks hid -> ({model: scores of all tasks}, {model: what was chosen})"""
    t = w["target"]; TR = ~hid; out, info = {}, {}
    if t == "olmo":
        out, info = olmo_fold(w, LZ, hid)
    elif t == "deepseek":
        X8 = w["X8"]; cols = lambda s: np.c_[X8[:, s], X8[:, MM.OFFSETS]]
        for nm in ("ours", "ours v2", ".10", ".20", ".30"):
            if nm.startswith("ours"):
                sv, wv = w["ours"] if nm == "ours" else w["ours2"]
            else:
                yv = w["yt"]["0" + nm]; sv, wv = (yv == 1).astype(float), (yv >= 0).astype(float)
            Dv = np.flatnonzero((wv > 0) & TR); ms = [MM.fit_main(cols(s)[Dv], sv[Dv], wv[Dv]) for s in range(MM.OFFSETS)]
            out["DeepSeek " + nm] = X.logit(np.mean([m.predict_proba(cols(s))[:, 1] for s, m in enumerate(ms)], 0))
    elif t == "qwen":
        for thr in ("0.10", "0.20", "0.30"):
            y = w["yt"][thr]; Dv = np.flatnonzero((y >= 0) & TR)
            out["Qwen " + SH[thr]] = X.logit(QM.Model().fit(w["X3"][Dv], y[Dv].astype(float)).predict(w["X3"]))
    elif t == "skywork":
        for thr in ("0.10", "0.20"):
            s, inf = fit_L3(w, LZ, TR, thr); inf.pop("zlens"); out["L3 " + SH[thr]], info["L3 " + SH[thr]] = s, inf
            s, inf = fit_R4(w, LZ, TR, thr); out["R4 " + SH[thr]], info["R4 " + SH[thr]] = s, inf
    return {k: np.asarray(v, float) for k, v in out.items()}, info


# ---------------- what one fold gives ----------------
def youden(s, y):
    """threshold with the best balanced accuracy on (s, y): flag s > thr"""
    o = np.sort(np.unique(s)); best, thr = -1.0, o[-1]
    pos, neg = s[y == 1], s[y == 0]
    for c_ in np.r_[o[0] - 1, (o[:-1] + o[1:]) / 2]:
        ba = 0.5 * ((pos > c_).mean() + (neg <= c_).mean())
        if ba > best:
            best, thr = ba, c_
    return thr


def fold_eval(w, sc, hid):
    """per model: test tasks, z scores, p and constant of the calibration, the flags of every rule"""
    y20, y10 = w["yt"]["0.20"], w["yt"]["0.10"]; lab = w["lab"]; tr = np.flatnonzero(~hid & (y20 >= 0)); te = np.flatnonzero(hid & (y20 >= 0))
    pi20 = (y20[tr] == 1).mean(); t10 = np.flatnonzero(~hid & (y10 >= 0)); pi10 = (y10[t10] == 1).mean(); allt = np.flatnonzero(~hid)
    res = {}
    for k, s in sc.items():
        z = (s - s[lab].mean()) / (s[lab].std() + 1e-9)
        if np.unique(y20[tr]).size > 1 and np.std(s[tr]) > 0:
            cal = LogisticRegression(C=1.0, max_iter=1000).fit(z[tr, None], y20[tr]); p = cal.predict_proba(z[te, None])[:, 1]
        else:
            p = np.full(len(te), pi20)
        fl = {}
        for r in RULES:
            if r == "platt":
                fl[r] = p > pi20
            elif r == "youden":
                fl[r] = z[te] > youden(z[tr], y20[tr])
            else:
                q = pi20 if r == "q20" else pi10 if r == "q10" else float(r[1:])
                fl[r] = z[te] > np.quantile(z[allt], 1 - q)
        res[k] = dict(te=te, z=z[te], p=p, c=np.full(len(te), pi20), flags=fl)
    return res


def run_fold(w, LZ, hid, path):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    sc, _ = fold41(w, LZ, hid); r = fold_eval(w, sc, hid); pickle.dump(r, open(path, "wb")); return r


# ---------------- metrics ----------------
def auc_pairs(sc, idx, y, src):
    return K.pairs_auc(sc, idx, y, src)


def ll_gain(p, c, y):
    p, c = np.clip(p, 1e-6, 1 - 1e-6), np.clip(c, 1e-6, 1 - 1e-6)
    lp = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum(); lc = -(y * np.log(c) + (1 - y) * np.log(1 - c)).sum()
    return 1 - lp / lc


def collect(w, folds):
    """folds: list of fold_eval results of one partition (or of leave-one-out) -> per model: pooled arrays"""
    y = w["yt"]["0.20"]; src = w["c"]["src"]; out = {}
    for k in folds[0]:
        te = np.concatenate([f[k]["te"] for f in folds]); z = np.concatenate([f[k]["z"] for f in folds])
        p = np.concatenate([f[k]["p"] for f in folds]); c = np.concatenate([f[k]["c"] for f in folds])
        nd = np.array([auc_pairs(np.r_[f[k]["z"]], np.arange(len(f[k]["te"])), y[f[k]["te"]], src[f[k]["te"]]) for f in folds])
        fl = {r: np.concatenate([f[k]["flags"][r] for f in folds]) for r in RULES}
        out[k] = dict(te=te, z=z, p=p, c=c, within=nd[:, 0].sum() / max(nd[:, 1].sum(), 1e-9), flags=fl)
    return out


def summarise(w, d):
    """pooled arrays of one partition -> metrics"""
    y = w["yt"]["0.20"]; src = w["c"]["src"]; out = {}
    for k, v in d.items():
        yt = y[v["te"]]; n_, d_ = auc_pairs(v["z"], np.arange(len(yt)), yt, src[v["te"]])
        ba = {r: 0.5 * (f[yt == 1].mean() + (~f[yt == 0]).mean()) for r, f in v["flags"].items()}
        share = {r: f.mean() for r, f in v["flags"].items()}
        out[k] = dict(pooled=n_ / d_, within=v["within"], ll=ll_gain(v["p"], v["c"], yt), ba=ba, flagged=share)
    return out


def boot_diff(w, d, a, b, n_boot=2000, seed=41):
    """leave-one-out: paired bootstrap of AUC(a) - AUC(b) over the tasks, strata label x source -> (diff, 5%, 95%)"""
    y = w["yt"]["0.20"]; src = w["c"]["src"]; te = d[a]["te"]; assert (te == d[b]["te"]).all()
    yt, st = y[te], src[te]; za, zb = d[a]["z"], d[b]["z"]; rng = np.random.default_rng(seed)
    strata = [np.flatnonzero((yt == l) & (st == g)) for l in (0, 1) for g in (0, 1)]
    def dif(idx):
        n1, d1 = auc_pairs(za[idx], np.arange(len(idx)), yt[idx], st[idx]); n2, d2 = auc_pairs(zb[idx], np.arange(len(idx)), yt[idx], st[idx])
        return n1 / d1 - n2 / d2
    base = dif(np.arange(len(te))); bs = []
    for _ in range(n_boot):
        idx = np.concatenate([s[rng.integers(len(s), size=len(s))] for s in strata if len(s)]); bs.append(dif(idx))
    return base, float(np.percentile(bs, 5)), float(np.percentile(bs, 95))


# ---------------- run ----------------
def run(t, out, n_jobs=10):
    t0 = time.time(); w = world(t); LZ = Q.build_lenses(w); y = w["yt"]["0.20"]; dup = w["c"]["dup"]
    cd = os.path.join(out, "cache", t); os.makedirs(cd, exist_ok=True)
    jobs = [("loo", b, dup == b) for b in Q.blocks_of(w)]
    for k, nrep in KS.items():
        for rep in range(nrep):
            part = K.partition(w, k, rep)
            for f in range(k):
                jobs.append((("K%d" % k, rep), f, np.isin(dup, [b for b, x in part.items() if x == f])))
    name = lambda j: os.path.join(cd, "%s_%s.pkl" % (j[0] if isinstance(j[0], str) else "%s_r%02d" % j[0], "b%04d" % j[1] if j[0] == "loo" else "f%02d" % j[1]))
    R = Parallel(n_jobs=n_jobs)(delayed(run_fold)(w, LZ, h, name((s, i))) for s, i, h in jobs)
    print("%s: %d folds in %.0fs" % (t, len(jobs), time.time() - t0), flush=True)
    res = {}
    loo = [r for (s, i, h), r in zip(jobs, R) if s == "loo"]; dl = collect(w, loo); res["LOO"] = summarise(w, dl)
    res["LOO boot"] = {k: boot_diff(w, dl, k, REF[t]) for k in dl if k != REF[t]}
    if t == "olmo":
        res["LOO boot T.10 L.10"] = {k: boot_diff(w, dl, k, "final T.10 L.10") for k in dl if k != "final T.10 L.10"}
    for k, nrep in KS.items():
        parts = []
        for rep in range(nrep):
            fs = [r for (s, i, h), r in zip(jobs, R) if s == ("K%d" % k, rep)]; parts.append(summarise(w, collect(w, fs)))
        res["K%d" % k] = parts
    res["n"] = dict(nonrobust=int((y == 1).sum()), robust=int((y == 0).sum()), blocks=len(loo), seconds=time.time() - t0)
    pickle.dump(res, open(os.path.join(out, "res_%s.pkl" % t), "wb"))
    print("done %s %.0fs" % (t, time.time() - t0), flush=True)


def check():
    """the reimplemented Olmo final (T .20, L .20) equals shared34.final_fold on one leave-one-out fold and on a half"""
    w = world("olmo"); LZ = Q.build_lenses(w); dup = w["c"]["dup"]; b = Q.blocks_of(w)[5]
    for hid in (dup == b, np.isin(dup, [x for x, f in K.partition(w, 2, 0).items() if f == 0])):
        a, _ = olmo_fold(w, LZ, hid); r = S.final_fold(w, hid)
        for k1, k2 in (("final T.20 L.20", "final"), ("noL T.20 fix.20", "final without L"), ("L.20", "L")):
            print("%-18s max |diff| %.2e" % (k1, np.abs(a[k1] - r[k2]).max()))


# ---------------- report ----------------
def report(out):
    log = open(os.path.join(out, "final41.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    allres = {}
    for t in NETS:
        f = os.path.join(out, "res_%s.pkl" % t)
        if not os.path.exists(f):
            continue
        r = pickle.load(open(f, "rb")); allres[t] = r; n = r["n"]
        pr("\n== %s: %d nonrobust / %d robust at .20 v2, %d leave-one-out blocks ==" % (t, n["nonrobust"], n["robust"], n["blocks"]))
        pr("AUC: LOO (pooled z) [d vs %s, 90%%] | K=2 / K=3 / K=5 / K=10 (within the test fold, mean over partitions) | LL LOO / K=2 / K=3" % REF[t])
        for k in r["LOO"]:
            bd = r["LOO boot"].get(k); bs = "%+.3f [%+.3f; %+.3f]" % bd if bd else "      —            "
            ks = " / ".join("%.3f" % np.mean([p[k]["within"] for p in r["K%d" % kk]]) for kk in KS)
            ll = " / ".join("%+.1f%%" % (100 * v) for v in [r["LOO"][k]["ll"]] + [np.mean([p[k]["ll"] for p in r["K%d" % kk]]) for kk in (2, 3)])
            pr("  %-22s %.3f %s | %s | %s" % (k, r["LOO"][k]["pooled"], bs, ks, ll))
        if t == "olmo":
            pr("  d vs final T.10 L.10 (LOO): " + ", ".join("%s %+.3f [%+.3f; %+.3f]" % ((k,) + v) for k, v in r["LOO boot T.10 L.10"].items()
                                                            if k.startswith("final") or k.startswith("noL")))
        pr("K-fold, paired d vs %s (mean, min..max over partitions):" % REF[t])
        for kk in KS:
            for k in r["LOO"]:
                if k == REF[t]:
                    continue
                d = np.array([p[k]["within"] - p[REF[t]]["within"] for p in r["K%d" % kk]])
                pr("  K=%-2d %-22s d %+.3f (%+.3f..%+.3f), better in %d/%d" % (kk, k, d.mean(), d.min(), d.max(), (d > 0).sum(), len(d)))
        pr("True/False: balanced accuracy LOO / K=2 / K=3 / K=5 (share flagged LOO), by threshold rule")
        for k in r["LOO"]:
            cells = []
            for rl in RULES:
                v = [r["LOO"][k]["ba"][rl]] + [np.mean([p[k]["ba"][rl] for p in r["K%d" % kk]]) for kk in (2, 3, 5)]
                cells.append("%s %.2f/%.2f/%.2f/%.2f (%.0f%%)" % (rl, *v, 100 * r["LOO"][k]["flagged"][rl]))
            pr("  %-22s %s" % (k, " | ".join(cells)))
    json.dump(tojson(allres), open(os.path.join(out, "final41.json"), "w", encoding="utf-8"), indent=1)


def tojson(x):
    if isinstance(x, dict):
        return {str(k): tojson(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tojson(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[2], a[3], int(a[4]) if len(a) > 4 else 10)
    elif a[1] == "check":
        check()
    elif a[1] == "report":
        report(a[2])
