"""Exp 48: prefix models (first K generated tokens, the server-computable columns of exp 46) fitted on the ORGANIZERS' labels instead of
ours. Why: on the 137 of our tasks the organizers labelled (aimo-interp/baselines math-robust-agg.csv, model qwen3-8b:low, a problem-level
proxy for every network) 101 are nonrobust (74%), the public Small test is ~50% nonrobust, our org-style v2 labels 5-30%; agreement of the
two label sets is 25-38% and our final models score AUC .42-.55 on the official labels (exp 46, official46.log).
Labels: official_mapped.csv source agg -> per task nonrobust = not model_is_robust; tasks with conflicting rows excluded.
Split (fixed before counting, seed 48): per network the labelled tasks in 4 parts stratified by label; parts 0-2 = development (CV),
part 3 = holdout, read once for the chosen model.
Protocol (as exp 46): normal scores over all 209 tasks; CV on the development rows, stratified 4-fold x 10 repeats, signs / weights on
the fold's train part; stable single feature: signed fold AUC > .5 in >= 70% of folds and mean >= .57. Candidates: S<m> z-sum of the top
m stable (m = 1, 2, 3, 5, 8, 12), L<m> LR C = 0.3 balanced (m = 3, 5, 8, 12). Choice: highest CV mean; within .005 fewer terms.
Reported for the choice: holdout AUC on the official labels, and AUC of the choice on our .10/.20 labels (all tasks) and of the exp 46
prefix model on the official holdout (what each label set's model says about the other).
Final: the choice refitted on all official-labelled tasks -> aimo_final.Final (z-sum or LR of Inputs; 1-D calibration on the official
labels; prior = official share) with record p_in_sample (P over all 209 tasks) -> final-models/prefix-official/final_<net>_k<K>.pkl
usage: official48.py <K> [nets]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, pickle, time, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S
A = S.A
OFF = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "official-labels", "official_mapped.csv")
EXP = os.path.join(S.ROOT, "experiments", "geometry", "48-official-labels")
FIN = os.path.join(S.ROOT, "experiments", "geometry", "final-models", "prefix-official")
SEED = 48


def official(ids):
    rows = [r for r in csv.DictReader(open(OFF, encoding="utf-8")) if r["source"] == "agg"]
    v = {}
    for r in rows:
        v.setdefault(r["task_id"], set()).add(r["model_is_robust"] == "False")
    return np.array([(int(next(iter(v[t]))) if len(v[t]) == 1 else -1) if t in v else -1 for t in ids])


def parts(y, net):
    rng = np.random.default_rng(SEED + S.NETS.index(net)); part = np.full(len(y), -1); k = 0
    for c in (0, 1):
        ix = np.flatnonzero(y == c); ix = ix[rng.permutation(len(ix))]
        for j in ix:
            part[j] = k % 4; k += 1
    return part


def folds(y, idx):
    ii = np.array([i for i in idx if y[i] >= 0])
    cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)
    return [(ii[a], ii[b]) for a, b in cv.split(ii, y[ii])]


def main(K, nets=",".join(S.NETS)):
    K = int(K); os.makedirs(EXP, exist_ok=True); os.makedirs(FIN, exist_ok=True)
    log = open(os.path.join(EXP, "official48_k%d.log" % K), "a", encoding="utf-8"); res = {}
    def pr(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    SP = S.split()
    for net in nets.split(","):
        if not os.path.exists(os.path.join(S.PRE, "%s-k%d" % (net, K), "tables", "f13.csv")):
            continue
        raw, where = S.load(net, K)
        raw = {c: v for c, v in raw.items() if not c.startswith("n46_")}
        if net == "deepseek":
            raw = {c: v for c, v in raw.items() if c.startswith("R8_noop_off")}
            raw["moment"] = S.load(net, K, filt=False)[0]["final_first_rel"]; where["moment"] = "main_model"
        names, Z = S.zmat(raw); sp = SP["nets"][net]; ids = sp["task_id"]
        y = official(ids); y10, y20 = np.array(sp["y10"]), np.array(sp["y20"]); part = parts(y, net)
        dev = np.flatnonzero((part >= 0) & (part <= 2)); ho = part == 3; F = folds(y, dev)
        fa = []
        for tr, va in F:
            s = np.sign(S.auc_cols(Z[tr], y[tr]) - 0.5); s[s == 0] = 1
            fa.append((S.auc_cols(Z[va], y[va]) - 0.5) * s + 0.5)
        fa = np.array(fa); mean = np.nanmean(fa, 0); share = np.nanmean(fa > 0.5, 0)
        stable = [i for i in np.argsort(-mean) if share[i] >= 0.7 and mean[i] >= 0.57]
        # null: the same count with the labels permuted (one permutation per repeat of 4 folds, 5 permutations)
        nulls = []
        for p in range(5):
            yp = y.copy(); m = dev[y[dev] >= 0]; yp[m] = np.random.default_rng(100 + p).permutation(y[m]); fp = []
            for tr, va in folds(yp, dev)[:8]:
                s = np.sign(S.auc_cols(Z[tr], yp[tr]) - 0.5); s[s == 0] = 1
                fp.append((S.auc_cols(Z[va], yp[va]) - 0.5) * s + 0.5)
            fp = np.array(fp); nulls.append(int(((np.nanmean(fp > 0.5, 0) >= 0.7) & (np.nanmean(fp, 0) >= 0.57)).sum()))
        pr("\n== %s K=%d: %d features; official labelled %d (nonrobust %d), dev %d holdout %d; stable %d (label-permuted: %s)" % (
            net, K, len(names), (y >= 0).sum(), (y == 1).sum(), len(dev), ho.sum(), len(stable), nulls))
        for i in stable[:12]:
            pr("   %-44s cv %.3f share %.2f  [%s]" % (names[i], mean[i], share[i], where.get(names[i], "")))
        cands = {}
        for m in (1, 2, 3, 5, 8, 12):
            if len(stable) >= m:
                cands["S%d" % m] = (S.fit_zsum, stable[:m], {})
        for m in (3, 5, 8, 12):
            if len(stable) >= m:
                cands["L%d" % m] = (S.fit_lr, stable[:m], {})
        if not cands:
            pr("   no stable feature"); continue
        cvs = {k: S.cv_auc(Z, y, F, f, c, **kw)[0] for k, (f, c, kw) in cands.items()}
        best = max(cvs.values()); choice = min((k for k in cvs if cvs[k] >= best - 0.005), key=lambda k: (len(cands[k][1]), -cvs[k]))
        devl = dev[y[dev] >= 0]
        for k in sorted(cvs, key=lambda k: -cvs[k]):
            f, c, kw = cands[k]; s = S.score(f(Z, y, devl, c, **kw), Z)
            pr("   %-4s cv %.3f | ours .10 %.3f .20 %.3f%s" % (k, cvs[k], S.auc(s, y10), S.auc(s, y20), "  <- choice" if k == choice else ""))
        f, c, kw = cands[choice]; s = S.score(f(Z, y, devl, c, **kw), Z); hold = S.auc(s, y, ho)
        ours = os.path.join(S.FIN, "final_%s_k%d.pkl" % (net, K)); ours_ho = None
        if os.path.exists(ours):
            om = pickle.load(open(ours, "rb"))["model"]; ours_ho = S.auc(om.proba({cc: raw.get(cc, np.full(len(ids), np.nan)) for cc in om.raw_columns()}), y, ho)
        pr("   CHOICE %s: cv %.3f | official holdout %.3f | exp 46 model on official holdout %s" % (choice, cvs[choice], hold,
           "%.3f" % ours_ho if ours_ho is not None else "-"))
        # final on all official-labelled tasks: exp 46's builder with the official labels as both fit and calibration labels
        S.FIN = FIN; lab = np.flatnonzero(y >= 0)
        sg = np.sign(S.auc_cols(Z[lab], y[lab]) - 0.5); sg[sg == 0] = 1
        d = dict(raw=raw, where=where, y10=y, y20=y, ids=ids)
        fr = S.final_model(net, K, d, cands[choice], names, names, {}, sg, choice, pr)
        rec = dict(net=net, K=K, choice=choice, cv=cvs[choice], official_holdout=hold, columns=[names[i] for i in cands[choice][1]],
                   final=fr, labels="official agg (qwen3-8b:low, problem level)")
        res[net] = rec | {"ours_on_official_holdout": ours_ho, "stable": len(stable), "null_stable": nulls}
    json.dump(res, open(os.path.join(EXP, "official48_k%d.json" % K), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
