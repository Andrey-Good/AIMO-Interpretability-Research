"""Exp 46: models that read only the first K generated tokens - single features, combinations, transfer between networks, final pkl.
Data: the tables of prep46.py / new46.py on the cut corpus $AIMO_DATA/prefix46/<net>-k<K>/tables (+ text32.json, n46.csv).
Labels: org-style v2 (labels/02-regraded-20261031/org-style): y10 / y20 = 1 nonrobust, 0 robust (0 errors), -1 excluded.
Split (split46.json, seed 46): per network the 209 tasks in 4 equal parts, stratified by label (robust / nonrobust .20 / nonrobust
.10 only / excluded) and source (src_ / text_): 0 train, 1 val, 2 test, 3 holdout.
Rules (fixed before the first count, README):
  target for selection and fitting: y10 (the .20 classes have 5-16 nonrobust per network, 1-4 per part); AUC reported at .10 and .20
  features: normal scores of the raw values over all tasks of the network (label-free), missing -> 0 (as aimo_final.Input)
  CV: train+val, labelled y10 rows, stratified 4-fold x 10 repeats (seed 46); the sign of a feature fixed on the fold's train part
  stable single feature: signed fold AUC > .5 in >= 70% of the folds and mean signed fold AUC >= .57
  confirmed: stable and test AUC (sign of train+val) >= .55; only confirmed features enter the combinations
  combinations (every one scored by the mean fold AUC, signs / weights refitted on every fold's train part):
    S<m>  z-sum of the top m confirmed (rank: CV mean AUC), m = 2, 3, 5, 8, 12
    L<m>  logistic regression (L2, C = 0.3, balanced) on the top m, m = 3, 5, 8, 12
    P     the best pair (z-sum) among the top 15 confirmed
    G     greedy from P: add a term (top-40 stable single, pair-sum of two of the top 10 confirmed, or the transfer score X3) while the CV
          mean AUC grows >= .005; at most 8 terms
    X3    transfer score alone (logistic regression on the top-50 shared features of the other three networks, see below)
    GB    depth-2 boosting on the top 5: kept only if its CV AUC beats the best linear one by >= .02
  choice: the highest CV mean AUC; within .005 the one with fewer terms. Then test AUC, then holdout AUC once.
  BA at prior: 1-D logistic calibration of the chosen score on train+val .20 labels (on .10 if fewer than 2 nonrobust .20), answer
  nonrobust when P > prior = train+val share of .20 nonrobust; BA on test and holdout at .20 and .10.
Transfer: features present in all four networks; ranked by the mean signed AUC over the training networks (all their y10 tasks), the
same sign in all of them; top 50; LR (C = 0.1, balanced) on the stacked rows. X3: three other networks -> fourth; X4: the three others
plus the target's train+val -> target's test / holdout.
Final (all 209 tasks): the chosen combination refitted on all y10 tasks -> aimo_final.Final (SumCore of Inputs; calibration on all .20
labels; prior = .20 share) -> experiments/geometry/final-models/prefix/final_<net>_k<K>.pkl
usage: select46.py <K> [nets]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, glob, pickle, re, time, warnings
import numpy as np
from scipy.stats import rankdata, norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "geometry", "final-models"))
import screen19 as S19
import aimo_final as A
NETS = ("deepseek", "qwen", "olmo", "skywork")
LAB = os.path.join(ROOT, "experiments", "labels", "02-regraded-20261031", "org-style", "org-%s.csv")
EXP = os.path.join(ROOT, "experiments", "geometry", "46-prefix-features")
PRE = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "prefix46")
FIN = os.path.join(ROOT, "experiments", "geometry", "final-models", "prefix")
CODE = {"robust": 0, "nonrobust": 1, "excluded": -1}
SEED = 46


# ---------------- labels and split ----------------
def labels(net):
    r = list(csv.DictReader(open(LAB % net, encoding="utf-8"))); ids = [x["task_id"] for x in r]
    return ids, np.array([CODE[x["org_hard_0.10"]] for x in r]), np.array([CODE[x["org_hard_0.20"]] for x in r])


def make_split():
    out = {"seed": SEED, "parts": ["train", "val", "test", "holdout"], "labels": "labels/02-regraded-20261031/org-style (v2)", "nets": {}}
    for net in NETS:
        ids, y10, y20 = labels(net); rng = np.random.default_rng(SEED + NETS.index(net))
        st = np.where(y20 == 1, 1, np.where(y10 == 1, 2, np.where(y10 == -1, 3, 0))) * 2 + np.array([t.startswith("text_") for t in ids])
        part = np.zeros(len(ids), int); k = 0
        for s in np.unique(st):
            ix = np.flatnonzero(st == s); ix = ix[rng.permutation(len(ix))]
            for j in ix:
                part[j] = k % 4; k += 1
        out["nets"][net] = {"task_id": ids, "y10": y10.tolist(), "y20": y20.tolist(), "part": part.tolist()}
    return out


def split():
    f = os.path.join(EXP, "split46.json")
    if not os.path.exists(f):
        json.dump(make_split(), open(f, "w"), indent=0)
    return json.load(open(f))


# ---------------- features ----------------
def load(net, K, filt=True):
    """{column: raw values over the network's label ids}, {column: table file}"""
    sp = split()["nets"][net]; ids = sp["task_id"]; tab = os.path.join(PRE, "%s-k%d" % (net, K), "tables")
    _, cols, fam, data = S19.load_tables(tab, ids)
    where = {}
    for path in sorted(glob.glob(os.path.join(tab, "*.csv"))):
        t = os.path.basename(path)[:-4]
        if t in S19.FILES:
            for c in next(csv.reader(open(path, encoding="utf-8"))):
                where.setdefault(c, t + ".csv")
    where = {c: where[c] for c in cols}
    f = os.path.join(tab, "n46.csv")
    if os.path.exists(f):
        rows = {r["task_id"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}
        for c in next(iter(rows.values())):
            if c != "task_id":
                data[c] = np.array([float(rows[t][c]) if t in rows and rows[t].get(c) not in (None, "", "nan") else np.nan for t in ids])
                where[c] = "n46.csv"
    f = os.path.join(tab, "text32.json")
    if os.path.exists(f):
        rows = {r["task_id"]: r for r in json.load(open(f))}
        for c in next(iter(rows.values())):
            if c != "task_id":
                v = np.array([float(rows[t][c]) if t in rows and rows[t].get(c) is not None else np.nan for t in ids])
                data["T: " + c] = v; where["T: " + c] = "text32"
    keep = {}
    for c, v in data.items():
        fin = np.isfinite(v)
        if not filt or (fin.mean() >= 0.5 and len(np.unique(v[fin])) >= 5):
            keep[c] = v
    return keep, {c: where.get(c, "") for c in keep}


def nscore(v):
    v = np.asarray(v, float); ref = np.sort(v[np.isfinite(v)])
    return np.nan_to_num(A.nsc(ref, v))


def zmat(raw):
    names = sorted(raw); return names, np.column_stack([nscore(raw[c]) for c in names])


# ---------------- AUC ----------------
def auc_cols(Z, y):
    """AUC of every column of Z for y in {0, 1} (ties averaged)"""
    R = rankdata(Z, axis=0); n1 = (y == 1).sum(); n0 = (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.full(Z.shape[1], np.nan)
    return (R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(s, y, m=None):
    m = (y >= 0) if m is None else m & (y >= 0); s, y = np.asarray(s, float)[m], y[m]
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return float(auc_cols(s[:, None], y)[0])


def folds(y, idx):
    """CV folds over idx (rows with y in {0, 1}): list of (train rows, val rows)"""
    ii = np.array([i for i in idx if y[i] >= 0])
    cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)
    return [(ii[a], ii[b]) for a, b in cv.split(ii, y[ii])]


# ---------------- models (fit on rows, score all) ----------------
def fit_zsum(Z, y, rows, cols):
    s = np.sign(auc_cols(Z[np.ix_(rows, cols)], y[rows]) - 0.5); s[s == 0] = 1
    return ("zsum", list(cols), s)


def fit_lr(Z, y, rows, cols, C=0.3):
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Z[np.ix_(rows, cols)], y[rows])
    return ("lr", list(cols), m)


def fit_gb(Z, y, rows, cols):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_depth=2, max_iter=80, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0,
                                       class_weight="balanced", random_state=0).fit(Z[np.ix_(rows, cols)], y[rows])
    return ("gb", list(cols), m)


def score(model, Z):
    k, cols, p = model
    if k == "zsum":
        return Z[:, cols] @ p
    if k == "lr":
        return p.decision_function(Z[:, cols])
    return p.predict_proba(Z[:, cols])[:, 1]


def cv_auc(Z, y, F, fitter, cols, **kw):
    a = [auc(score(fitter(Z, y, tr, cols, **kw), Z)[va], y[va], None) for tr, va in F]
    return float(np.nanmean(a)), a


# ---------------- transfer ----------------
def transfer_fit(Zs, ys, rows, shared, top=50):
    """Zs, ys: per training network; rows: per network the rows used -> (columns, LR) on the top shared features"""
    A_ = np.array([auc_cols(Zs[m][rows[m]][:, shared[m]], ys[m][rows[m]]) - 0.5 for m in Zs])
    same = (np.sign(A_) == np.sign(A_[0])).all(0); sc = np.where(same, np.abs(A_.mean(0)), 0)
    top_i = np.argsort(-sc)[:top]
    X = np.vstack([Zs[m][rows[m]][:, shared[m][top_i]] for m in Zs]); Y = np.concatenate([ys[m][rows[m]] for m in Zs])
    return top_i, LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit(X, Y)


def main(K, nets=",".join(NETS), mode="fp"):
    """mode fp: only columns the server pipeline computes (featpipe tables + text32) - the final pkl; all: also the new n46 columns
    (reported, no pkl)"""
    K = int(K); nets = nets.split(","); t0 = time.time(); tag = "" if mode == "fp" else "_" + mode
    log = open(os.path.join(EXP, "select_k%d%s.log" % (K, tag)), "a", encoding="utf-8")
    def pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    SP = split(); D = {}
    for net in NETS:
        if not os.path.exists(os.path.join(PRE, "%s-k%d" % (net, K), "tables", "f13.csv")):
            continue
        raw, where = load(net, K)
        if mode == "fp":
            raw = {c: v for c, v in raw.items() if not c.startswith("n46_")}
            ex = os.path.join(EXP, "exclude46_%s_k%d.json" % (net, K))     # columns the server round trip does not reproduce
            if os.path.exists(ex):
                bad = set(json.load(open(ex))); raw = {c: v for c, v in raw.items() if c not in bad}
            if net == "deepseek":       # the server computes for DeepSeek only main_model.inputs: R8 without operators, moment
                raw = {c: v for c, v in raw.items() if c.startswith("R8_noop_off")}
                raw["moment"] = load(net, K, filt=False)[0]["final_first_rel"]; where["moment"] = "main_model"
        names, Z = zmat(raw); sp = SP["nets"][net]
        D[net] = dict(raw=raw, where=where, names=names, Z=Z, y10=np.array(sp["y10"]), y20=np.array(sp["y20"]), part=np.array(sp["part"]),
                      ids=sp["task_id"])
    pr("\n==== K=%d  nets with tables: %s  (%.0fs)" % (K, list(D), time.time() - t0))
    # ---- transfer scores (other networks) ----
    common = sorted(set.intersection(*[set(d["names"]) for d in D.values()])) if len(D) >= 2 else []
    for net in D:
        others = [m for m in D if m != net]; d = D[net]; d["X3"] = d["X4"] = None
        if len(others) < 2 or not common:
            continue
        sh = {m: np.array([D[m]["names"].index(c) for c in common]) for m in D}
        rows = {m: np.flatnonzero(D[m]["y10"] >= 0) for m in others}
        ti, lr = transfer_fit({m: D[m]["Z"] for m in others}, {m: D[m]["y10"] for m in others}, rows, sh)
        d["X3"] = lr.decision_function(d["Z"][:, sh[net][ti]]); d["X3_model"] = ([common[j] for j in ti], lr)
        rows4 = dict(rows); rows4[net] = np.flatnonzero((d["y10"] >= 0) & (d["part"] <= 1))
        ti4, lr4 = transfer_fit({m: D[m]["Z"] for m in others + [net]}, {m: D[m]["y10"] for m in others + [net]}, rows4, sh)
        d["X4"] = lr4.decision_function(d["Z"][:, sh[net][ti4]])
    res = {}
    for net in [n for n in nets if n in D]:
        d = D[net]; Z, y10, y20, part = d["Z"], d["y10"], d["y20"], d["part"]; names = list(d["names"])
        if d["X3"] is not None:
            Z = np.c_[Z, nscore(d["X3"])]; names.append("X: transfer3")
        tv = np.flatnonzero(part <= 1); te = part == 2; ho = part == 3; F = folds(y10, tv)
        # ---- single features ----
        fa = []
        for tr, va in F:
            s = np.sign(auc_cols(Z[tr], y10[tr]) - 0.5); s[s == 0] = 1
            fa.append((auc_cols(Z[va], y10[va]) - 0.5) * s + 0.5)
        fa = np.array(fa); mean = fa.mean(0); share = (fa > 0.5).mean(0)
        tvl = tv[y10[tv] >= 0]; sg = np.sign(auc_cols(Z[tvl], y10[tvl]) - 0.5); sg[sg == 0] = 1
        tel = np.flatnonzero(te & (y10 >= 0)); test_a = (auc_cols(Z[tel], y10[tel]) - 0.5) * sg + 0.5
        stable = np.flatnonzero((share >= 0.7) & (mean >= 0.57)); stable = stable[np.argsort(-mean[stable])]
        conf = [j for j in stable if test_a[j] >= 0.55 and names[j] != "X: transfer3"]
        pr("\n== %s K=%d: %d features, y10 %d/%d (tv %d/%d), y20 %d/%d; stable %d, confirmed on test %d" % (
            net, K, len(names), (y10 == 1).sum(), (y10 == 0).sum(), (y10[tv] == 1).sum(), (y10[tv] == 0).sum(), (y20 == 1).sum(),
            (y20 == 0).sum(), len(stable), len(conf)))
        for j in conf[:15]:
            pr("   %-45s cv %.3f share %.2f test %.3f sign %+d  [%s]" % (names[j][:45], mean[j], share[j], test_a[j], sg[j], d["where"].get(names[j], "")))
        singles = [dict(name=names[j], cv=round(float(mean[j]), 4), share=round(float(share[j]), 3), test=round(float(test_a[j]), 4),
                        sign=int(sg[j]), table=d["where"].get(names[j], "")) for j in stable]
        # ---- combinations ----
        cands = {}
        if len(conf) >= 1:
            cands["S1"] = (fit_zsum, [conf[0]], {})
        for m in (2, 3, 5, 8, 12):
            if len(conf) >= m:
                cands["S%d" % m] = (fit_zsum, conf[:m], {})
        for m in (3, 5, 8, 12):
            if len(conf) >= m:
                cands["L%d" % m] = (fit_lr, conf[:m], {})
        cvs = {k: cv_auc(Z, y10, F, f, c, **kw)[0] for k, (f, c, kw) in cands.items()}
        top15 = conf[:15]; best_pair, bp = None, -1
        for a_ in range(len(top15)):
            for b_ in range(a_ + 1, len(top15)):
                v = cv_auc(Z, y10, F, fit_zsum, [top15[a_], top15[b_]])[0]
                if v > bp:
                    bp, best_pair = v, [top15[a_], top15[b_]]
        if best_pair:
            cands["P"] = (fit_zsum, best_pair, {}); cvs["P"] = bp
        # greedy from P (or S1)
        core = list(best_pair or conf[:1]); cur = cvs.get("P", cvs.get("S1", 0.5)); extra = {}
        pool = [j for j in stable[:40]]
        top10 = conf[:10]
        for a_ in range(len(top10)):
            for b_ in range(a_ + 1, len(top10)):
                ja, jb = top10[a_], top10[b_]
                v = Z[:, ja] * sg[ja] + Z[:, jb] * sg[jb]; extra["pair(%s + %s)" % (names[ja], names[jb])] = v / max(v.std(), 1e-9)
        if "X: transfer3" in names:
            pool.append(names.index("X: transfer3"))
        Zg = np.c_[Z, np.column_stack(list(extra.values()))] if extra else Z; gnames = names + list(extra)
        pool += list(range(Z.shape[1], Zg.shape[1]))
        while core and len(core) < 8:
            best, bj = cur, None
            for j in pool:
                if j in core:
                    continue
                v = cv_auc(Zg, y10, F, fit_zsum, core + [j])[0]
                if v > best:
                    best, bj = v, j
            if bj is None or best - cur < 0.005:
                break
            core.append(bj); cur = best
        if core:
            cands["G"] = (fit_zsum, core, {}); cvs["G"] = cur
        if "X: transfer3" in names:
            cands["X3"] = (fit_zsum, [names.index("X: transfer3")], {}); cvs["X3"] = cv_auc(Z, y10, F, fit_zsum, cands["X3"][1])[0]
        if len(conf) >= 5:
            g = cv_auc(Z, y10, F, fit_gb, conf[:5])[0]
            if g >= max(cvs.values()) + 0.02:
                cands["GB5"] = (fit_gb, conf[:5], {}); cvs["GB5"] = g
            pr("   GB5 cv %.3f (%s)" % (g, "kept" if "GB5" in cands else "not kept"))
        if not cands:
            pr("   no confirmed feature"); continue
        order = sorted(cvs, key=lambda k: -cvs[k]); top = cvs[order[0]]
        choice = min([k for k in order if cvs[k] >= top - 0.005], key=lambda k: (len(cands[k][1]), -cvs[k]))
        # ---- test, holdout (once), BA ----
        def evaluate(k, holdout=False):
            f, c, kw = cands[k]; Zc = Zg if k == "G" else Z
            mdl = f(Zc, y10, tvl, c, **kw); s = score(mdl, Zc)
            out = dict(test10=auc(s, y10, te), test20=auc(s, y20, te))
            if holdout:
                out.update(holdout10=auc(s, y10, ho), holdout20=auc(s, y20, ho))
                lab = y20 if ((y20[tv] == 1).sum() >= 2) else y10
                cm = (lab >= 0) & (part <= 1); zz = (s - s[cm].mean()) / (s[cm].std() + 1e-9)
                cal = LogisticRegression(C=1.0).fit(zz[cm, None], lab[cm]); prior = float((y20[(y20 >= 0) & (part <= 1)] == 1).mean())
                p = cal.predict_proba(zz[:, None])[:, 1]; flag = p > prior
                for nm_, msk in (("test", te), ("holdout", ho)):
                    for th, yy in (("20", y20), ("10", y10)):
                        mm = msk & (yy >= 0); pos = mm & (yy == 1); neg = mm & (yy == 0)
                        out["BA_%s%s" % (nm_, th)] = 0.5 * (flag[pos].mean() + (~flag[neg]).mean()) if pos.any() and neg.any() else np.nan
                out["calib_on"] = ".20" if lab is y20 else ".10"; out["prior"] = prior
            return out
        rows = {}
        for k in order:
            rows[k] = dict(cv=round(cvs[k], 4), terms=[gnames[j] for j in cands[k][1]], **{a: round(b, 4) for a, b in evaluate(k).items()})
            pr("   %-5s cv %.3f test .10 %.3f .20 %s  terms %d%s" % (k, cvs[k], rows[k]["test10"], "%.3f" % rows[k]["test20"] if np.isfinite(rows[k]["test20"]) else "nan",
                                                               len(cands[k][1]), "  <- choice" if k == choice else ""))
        ev = evaluate(choice, holdout=True)
        rows[choice].update({a: (round(b, 4) if isinstance(b, float) else b) for a, b in ev.items()})
        pr("   CHOICE %s: cv %.3f | test .10 %.3f .20 %.3f | holdout .10 %.3f .20 %.3f | BA(prior %.3f, calib %s) test .20 %.3f .10 %.3f holdout .20 %.3f .10 %.3f" % (
            choice, cvs[choice], ev["test10"], ev["test20"], ev["holdout10"], ev["holdout20"], ev["prior"], ev["calib_on"], ev["BA_test20"], ev["BA_test10"],
            ev["BA_holdout20"], ev["BA_holdout10"]))
        for nm_ in ("X3", "X4"):
            if d.get(nm_) is not None:
                rows["transfer " + nm_] = {a: round(auc(d[nm_], yy, msk), 4) for a, yy, msk in (("tv10", y10, part <= 1), ("test10", y10, te), ("test20", y20, te),
                                                                                                ("holdout10", y10, ho), ("holdout20", y20, ho))}
                pr("   transfer %s: %s" % (nm_, rows["transfer " + nm_]))
        res[net] = dict(K=K, n_features=len(names), stable=len(stable), confirmed=len(conf), singles=singles, combos=rows, choice=choice,
                        choice_terms=rows[choice]["terms"])
        # ---- final model on all 209 ----
        buildable = [k for k in order if k not in ("X3", "GB5") and "X: transfer3" not in rows[k]["terms"]]
        fk = choice if choice in buildable else (buildable[0] if buildable else None)
        if fk != choice:
            pr("   final: the choice %s needs the transfer model / boosting; the final pkl is the best buildable one: %s" % (choice, fk))
        # rule 2 (main chat, 02.11, after K=4096): G is chosen on the folds it is scored on (optimistic CV); when the test AUC (.10)
        # of the best of L12 / S8 is within .03 of the choice's, the pkl is that one (fewer chances of overfitting)
        fk1 = fk; alt = [k for k in ("L12", "S8") if k in rows]
        if fk and fk not in ("L12", "S8") and alt:
            ka = max(alt, key=lambda k: rows[k]["test10"])
            if rows[ka]["test10"] >= rows[fk]["test10"] - 0.03:
                ev2 = evaluate(ka, holdout=True); rows[ka].update({a: (round(b, 4) if isinstance(b, float) else b) for a, b in ev2.items()})
                pr("   RULE 2 -> %s: cv %.3f | test .10 %.3f .20 %.3f | holdout .10 %.3f .20 %.3f | BA test .20 %.3f holdout .20 %.3f .10 %.3f" % (
                    ka, cvs[ka], ev2["test10"], ev2["test20"], ev2["holdout10"], ev2["holdout20"], ev2["BA_test20"], ev2["BA_holdout20"], ev2["BA_holdout10"]))
                fk = ka
        res[net]["final_key"] = fk
        res[net]["final"] = final_model(net, K, d, cands[fk], names, gnames, extra, sg, fk, pr) if fk and mode == "fp" else None
        if fk and fk1 != fk and mode == "fp":                 # the rule-1 choice as a second pkl, final_<net>_k<K>_cv.pkl
            res[net]["final_cv"] = final_model(net, K, d, cands[fk1], names, gnames, extra, sg, fk1, pr, suffix="_cv")
    pickle.dump(res, open(os.path.join(EXP, "res46_k%d%s.pkl" % (K, tag)), "wb"))
    js = os.path.join(EXP, "summary46%s.json" % tag); S = json.load(open(js)) if os.path.exists(js) else {}
    for net, r in res.items():
        S.setdefault(str(K), {})[net] = {k: v for k, v in r.items() if k != "singles"} | {"top_singles": r["singles"][:20]}
    json.dump(S, open(js, "w"), indent=1, default=float)
    pr("done K=%d %.0fs" % (K, time.time() - t0))


def make_inputs(d, names, terms, extra, sg):
    """Inputs (aimo_final.Input) for the raw columns a combination reads; pair terms become two inputs"""
    inp, coefs = {}, []
    for nm in terms:
        if nm in extra:
            a, b = nm[5:-1].split(" + ")
            for c in (a, b):
                inp[c] = A.Input(c, "R", [c], [1.0], [d["raw"][c]])
            v = nscore(d["raw"][a]) * sg[names.index(a)] + nscore(d["raw"][b]) * sg[names.index(b)]; sd = max(v.std(), 1e-9)
            coefs.append([(a, sg[names.index(a)] / sd), (b, sg[names.index(b)] / sd)])
        else:
            inp[nm] = A.Input(nm, "R", [nm], [1.0], [d["raw"][nm]]); coefs.append([(nm, 1.0)])
    return inp, coefs


def final_model(net, K, d, cand, names, gnames, extra, sg, choice, pr, suffix=""):
    f, cols, kw = cand; y10, y20 = d["y10"], d["y20"]; lab = np.flatnonzero(y10 >= 0)
    terms = [gnames[j] for j in cols]
    raw = d["raw"]; inp, groups = make_inputs(d, names, terms, extra, sg)
    Zl = {nm: inp[nm]([raw[nm]]) for nm in inp}                                 # normal scores as the server computes them
    G = np.column_stack([sum(c * Zl[n] for n, c in g) for g in groups])
    if f is fit_lr:
        m = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000).fit(G[lab], y10[lab]); w = m.coef_[0]; b = float(m.intercept_[0])
    else:
        w = np.sign(auc_cols(G[lab], y10[lab]) - 0.5); w[w == 0] = 1; b = 0.0
    tt = {}
    for g, wi in zip(groups, w):
        for n, c in g:
            tt[n] = tt.get(n, 0.0) + float(wi * c)
    v = b + sum(c * Zl[n] for n, c in tt.items()); l20 = y20 >= 0
    part = dict(key="S", weight=1.0, terms=list(tt.items()), b=b, mu=float(v[l20].mean()), sd=float(v[l20].std() + 1e-9))
    core = A.SumCore(inp, [part]); s = core.score(raw); zmu, zsd = float(s[l20].mean()), float(s[l20].std() + 1e-9)
    z = (s - zmu) / zsd; cal = LogisticRegression(C=1.0).fit(z[l20, None], y20[l20]); prior = float((y20[l20] == 1).mean())
    fin = A.Final(net, "prefix-k%d" % K, "exp46 %s" % choice, core, zmu, zsd, (float(cal.intercept_[0]), float(cal.coef_[0, 0])), prior,
                  info=dict(K=K, choice=choice, terms=terms, labels_fit="org .10 v2", labels_calib="org .20 v2",
                            columns={c: d["where"].get(c, "") for c in core.raw_columns()}))
    os.makedirs(FIN, exist_ok=True); path = os.path.join(FIN, "final_%s_k%d%s.pkl" % (net, K, suffix))
    have = np.zeros(len(y10), bool)                      # tasks whose features were computed (some column finite)
    for c in core.raw_columns():
        have |= np.isfinite(np.asarray(raw[c], float))
    p_all = fin.proba(raw)
    pickle.dump(dict(model=fin, record=dict(fin.info, network=net, model_id=fin.model_id, version=fin.version, prior=prior,
                                            p_in_sample=[float(x) for x in p_all[have]], p_in_sample_task_ids=[t for t, h in zip(d["ids"], have) if h],
                                            calib=fin.calib, trained=time.strftime("%Y-%m-%d %H:%M"))), open(path, "wb"))
    chk = np.abs(fin.z(raw) - z).max(); ins = auc(fin.proba(raw), y20)
    pr("   final -> %s  columns %d  round trip %.2g  in-sample AUC .20 %.3f  flagged %.2f" % (path, len(core.raw_columns()), chk, ins,
                                                                                         1 - np.mean(fin.is_robust(raw))))
    return dict(path=os.path.relpath(path, ROOT), columns=fin.info["columns"], prior=prior, in_sample_auc20=round(ins, 4))


if __name__ == "__main__":
    if sys.argv[1] == "split":
        sp = split(); print({n: np.bincount(v["part"]).tolist() for n, v in sp["nets"].items()})
    else:
        main(*sys.argv[1:])
