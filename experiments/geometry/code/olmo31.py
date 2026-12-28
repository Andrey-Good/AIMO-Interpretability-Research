"""Exp 31 (Andrey 29.10): Olmo-3-7B-Think, organizer labels .20 only (12 nonrobust, 120 robust; the 77 excluded tasks are left
out), from scratch: which features carry a signal that holds on tasks they were not chosen on, and what can be built from them.

Candidates (label-free transforms only, computed on all 209 tasks):
  R - the 2750 single features of exps 19-30 (>= 70% finite);
  C - family scores: features grouped by |Spearman| >= 0.8 (average linkage); each group of >= 2 is the mean of its members'
      normal scores, every member's sign aligned with the group's centre (less measurement noise than any one member);
  P - the first 30 principal components of all features (normal scores, missing = 0);
  E - U-shapes: |quantile - 0.5| of every single feature (extreme values on either side against the middle).

Part 'rep' (per feature, Andrey's scheme). The 132 labelled tasks are halved at random (stratified by label x source).
  Half A, first check: A is halved again, the direction is read on one quarter and the AUC is scored on the other (both
  ways); passed if that inner AUC >= 0.55 (lenient, so that weak features are not lost).
  Half B, confirmation: AUC on B in the direction read on the whole of A; confirmed if >= 0.60. Then A and B swap roles.
  100 halvings x 2.
  rep_auc = mean AUC on the confirmation half in the direction of the discovery half over all halvings (= AUC on tasks
  the direction was not read on); conf = share of halvings where the feature passed the first check and was confirmed.
  AUC everywhere over pairs of tasks from the same source (text_ / src_).
  Null: labels permuted inside each source, 200 copies, each through its own 100 halvings -> per feature z = (rep_auc -
  null mean) / null sd, p (normal), BH q inside the family, p_global = share of copies whose LARGEST z over the family
  reaches the feature's z (the correction for the whole search of that family).
  LL next to AUC (Andrey): per feature a 1-D logistic regression is fitted on the discovery half and its log-loss on the
  other half is compared with the discovery base rate -> ll_gain_pct (how much better than the constant, %); its null from
  the first 50 permuted copies (the same halvings), z_ll and p_ll.
  Stability selection (R): L1 logistic regression (balanced) on 300 random halves (half of each class); how often each
  feature is picked, against the largest such share on 50 permuted copies.
  Other models: AUC of the same column on DeepSeek / Qwen / Skywork organizer .20 labels (their own tables) - description.

Part 'combo' (honest building, nested). Each run halves the labelled tasks into D (training) and T (test); everything is
  chosen on D only and scored on T (plain AUC):
  top1       - the best single feature of D;
  sumK       - unit-weighted sum of the K best features of D (one per group, normal scores, sign from D), K = 3, 10, 30, 100;
  prior sumK - the same, ranked by Olmo-on-D together with DeepSeek / Qwen / Skywork on the D tasks (their own labels);
  famK       - unit-weighted sum of the K best family scores (C), K = 3, 10;  pcK - principal components, K = 1, 3;
  greedy     - logistic regression (C = 0.1, balanced), pool = 20 best of D (one per group); each step adds the feature with
               the largest inner-CV AUC on D (3-fold x 3); steps 1..5;
  base+      - [entropy, SFA share] plus greedy additions from the same pool (steps 0..3).
  Real labels: 40 halvings x 2 = 80 runs; null: 100 copies with labels permuted inside each source, 80 runs each.
  p = share of null copies whose mean test AUC reaches the real mean. LL: every learner's score is turned into a probability by a
  1-D logistic regression fitted on out-of-fold scores of the D tasks (the learners re-run on 2/3 of D); its test log-loss
  against the D base rate, in % (same null).
Part 'final': the same learners on all 132 labelled tasks -> the features they pick.
usage: olmo31.py <olmo_tab> <org-olmo.csv> <out_dir> rep|combo|final"""
import os, sys
_PART = sys.argv[4] if len(sys.argv) > 4 else ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "6" if _PART == "rep" else "1"
import csv, json, time, warnings, numpy as np
from scipy.stats import rankdata, norm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen19 as S19
import screen30 as S30
import select22 as S
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
LAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "01-multi-model-20261028", "org-style")
OTHER = {"deepseek": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab"), "qwen": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "qwen-tab"), "skywork": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "skywork-tab")}
H_REP, K_NULL, N_PC, RHO_GROUP = 100, 200, 30, 0.8
H_LL, K_LL = 50, 50
PASS, CONF = 0.55, 0.60
N_STAB, N_STAB_NULL, STAB_NZ = 300, 50, 8
H_COMBO, K_COMBO = 40, 100
SUMK, FAMK, PCK, POOL, STEPS = (3, 10, 30, 100), (3, 10), (1, 3), 20, 5
BASE = ["ent_p90", "sfa_share_k1"]


# ---------------- data ----------------
def nscore(v):
    out = np.full(len(v), np.nan); m = np.isfinite(v)
    out[m] = norm.ppf(rankdata(v[m]) / (m.sum() + 1))
    return out


def quant(v):
    out = np.full(len(v), np.nan); m = np.isfinite(v)
    out[m] = rankdata(v[m]) / (m.sum() + 1)
    return out


def prepare(tab, org_csv):
    ids, cols, fam, data, Y, src = S30.load(tab, org_csv)
    y = Y["0.20"]; R = np.vstack([data[c] for c in cols])
    Z = np.vstack([nscore(r) for r in R])                                       # normal scores, label-free
    # groups of near copies (Spearman on ranks, missing = middle rank)
    Rk = np.vstack([np.where(np.isfinite(z), z, 0.0) for z in Z])
    rho = np.corrcoef(Rk); rho = np.nan_to_num(rho); np.fill_diagonal(rho, 1.0)
    D = 1 - np.abs(rho); np.fill_diagonal(D, 0); D = np.clip((D + D.T) / 2, 0, None)
    grp = fcluster(linkage(squareform(D, checks=False), "average"), 1 - RHO_GROUP, "distance") - 1
    cnames, cvals, cmembers = [], [], []
    for g in np.unique(grp):
        mem = np.flatnonzero(grp == g)
        if len(mem) < 2:
            continue
        ctr = mem[np.argmax(np.abs(rho[np.ix_(mem, mem)]).mean(1))]
        sg = np.sign(rho[mem, ctr]); sg[sg == 0] = 1
        v = np.nanmean(Z[mem] * sg[:, None], 0)
        cnames.append("group %d: %s (+%d)" % (g, cols[ctr], len(mem) - 1)); cvals.append(v); cmembers.append([cols[i] for i in mem])
    Z0 = np.nan_to_num(Z); Zs = (Z0 - Z0.mean(1, keepdims=True)) / (Z0.std(1, keepdims=True) + 1e-12)
    U, sv, Vt = np.linalg.svd(Zs.T, full_matrices=False)                        # tasks x features
    P = (U[:, :N_PC] * sv[:N_PC]).T; load = Vt[:N_PC]
    pnames = ["PC%d (%.1f%%): %s" % (k + 1, 100 * sv[k] ** 2 / (sv ** 2).sum(), ", ".join("%s%s" % ("+" if load[k, j] > 0 else "-", cols[j])
              for j in np.argsort(-np.abs(load[k]))[:4])) for k in range(N_PC)]
    E = np.abs(np.vstack([quant(r) for r in R]) - 0.5)
    fams = {"R": (list(cols), R), "C": (cnames, np.vstack(cvals)), "P": (pnames, P), "E": (["U: " + c for c in cols], E)}
    famz = {k: (Z0 if k == "R" else np.nan_to_num(np.vstack([nscore(v) for v in M]))) for k, (_, M) in fams.items()}
    return dict(ids=ids, cols=cols, fam=fam, data=data, y=y, src=src, Z=Z, Z0=Z0, grp=grp, cmembers=cmembers, fams=fams, famz=famz, rho=rho)


def other_models(ids, cols):
    """feature values (aligned to Olmo ids and columns) and organizer .20 labels of the other three models"""
    out = {}
    for m, tab in OTHER.items():
        oids, ocols, _, odata = S19.load_tables(tab)
        pos = {t: i for i, t in enumerate(oids)}
        F = np.full((len(cols), len(ids)), np.nan)
        for j, c in enumerate(cols):
            if c in odata:
                v = odata[c]; F[j] = [v[pos[t]] if t in pos else np.nan for t in ids]
        O = {r["task_id"]: r["org_hard_0.20"] for r in csv.DictReader(open(os.path.join(LAB, "org-%s.csv" % m), encoding="utf-8"))}
        yo = np.array([{"robust": 0, "nonrobust": 1}.get(O.get(t), -1) for t in ids])
        out[m] = (F, yo)
    return out


# ---------------- AUC ----------------
def auc_direct(F, pos, neg, src):
    """AUC of every row of F over pairs from the same source; missing values left out"""
    num = np.zeros(len(F)); den = np.zeros(len(F))
    for g in (0, 1):
        p = np.flatnonzero(pos & (src == g)); n = np.flatnonzero(neg & (src == g))
        if len(p) == 0 or len(n) == 0:
            continue
        A = F[:, p][:, :, None]; B = F[:, n][:, None, :]
        num += (A > B).sum((1, 2)) + 0.5 * (A == B).sum((1, 2))
        den += np.isfinite(F[:, p]).sum(1) * np.isfinite(F[:, n]).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


class Pairs:
    """all pairwise comparisons of the labelled tasks, so that the AUC of any set of (positives, negatives) configurations
    is one matrix product"""

    def __init__(self, M, lab, src):
        X = M[:, lab]; self.s = src[lab]; m = len(lab)
        self.fin = np.isfinite(X).astype(np.float32)
        G = (X[:, :, None] > X[:, None, :]).astype(np.float32)
        G += (X[:, :, None] == X[:, None, :]).astype(np.float32) * np.float32(0.5)
        G *= (self.s[:, None] == self.s[None, :])[None].astype(np.float32)
        self.G = G.reshape(len(M), m * m)

    def auc(self, Pm, Nm):
        W = (Pm[:, :, None] * Nm[:, None, :]).reshape(len(Pm), -1).T
        num = self.G @ W; den = 0
        for g in (0, 1):
            sg = (self.s == g).astype(np.float32)
            den = den + (self.fin @ (Pm * sg).T) * (self.fin @ (Nm * sg).T)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den


def halve(rng, yl, sl, sub=None):
    """stratified (label x source) random half of the tasks in sub (all if None) -> boolean mask of the first half"""
    sub = np.ones(len(yl), bool) if sub is None else sub; a = np.zeros(len(yl), bool)
    for c in (0, 1):
        for g in (0, 1):
            ix = rng.permutation(np.flatnonzero(sub & (yl == c) & (sl == g)))
            k = len(ix) // 2 + (int(rng.random() < 0.5) if len(ix) % 2 else 0); a[ix[:k]] = True
    return a


def permute(rng, yl, sl):
    out = yl.copy()
    for g in (0, 1):
        ix = np.flatnonzero(sl == g); out[ix] = yl[rng.permutation(ix)]
    return out


def rep_configs(rng, yl, sl, H):
    Pm, Nm, hv = [], [], []
    for _ in range(H):
        a = halve(rng, yl, sl); b = ~a; a1 = halve(rng, yl, sl, a); b1 = halve(rng, yl, sl, b); hv.append(a)
        for mk in (a, a1, a & ~a1, b, b1, b & ~b1):
            Pm.append(mk & (yl == 1)); Nm.append(mk & (yl == 0))
    return np.array(Pm, np.float32), np.array(Nm, np.float32), hv


def orient(a, ref):
    return np.where(ref >= 0.5, a, 1 - a)


def rep_stats(Au):
    aA, aA1, aA2, aB, aB1, aB2 = [Au[:, k::6] for k in range(6)]
    cAB, cBA = orient(aB, aA), orient(aA, aB)
    iA = 0.5 * (orient(aA2, aA1) + orient(aA1, aA2)); iB = 0.5 * (orient(aB2, aB1) + orient(aB1, aB2))
    rep = np.nanmean(np.c_[cAB, cBA], 1)
    passed = np.c_[iA >= PASS, iB >= PASS]; conf = passed & (np.c_[cAB, cBA] >= CONF)
    return rep, passed.mean(1), conf.mean(1)


def ll_one(Xtr, ytr, Xte, yte, C=1.0, iters=10):
    """1-D logistic regression per row of Xtr (slope penalty b^2 / 2C, natural class balance) -> log-loss gain on the test
    tasks over the training base rate, and that constant log-loss"""
    pr = float(np.clip(ytr.mean(), 1e-3, 1 - 1e-3)); b0 = np.full(len(Xtr), np.log(pr / (1 - pr))); b1 = np.zeros(len(Xtr))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(b0[:, None] + b1[:, None] * Xtr, -30, 30))); r = p - ytr; w = p * (1 - p)
        g0 = r.sum(1); g1 = (r * Xtr).sum(1) + b1 / C
        h00 = w.sum(1) + 1e-9; h01 = (w * Xtr).sum(1); h11 = (w * Xtr ** 2).sum(1) + 1 / C; det = h00 * h11 - h01 ** 2
        b0 -= (h11 * g0 - h01 * g1) / det; b1 -= (h00 * g1 - h01 * g0) / det
    p = np.clip(1 / (1 + np.exp(-np.clip(b0[:, None] + b1[:, None] * Xte, -30, 30))), 1e-4, 1 - 1e-4)
    llc = -float((yte * np.log(pr) + (1 - yte) * np.log(1 - pr)).mean())
    return llc + (yte * np.log(p) + (1 - yte) * np.log(1 - p)).mean(1), llc


def ll_rep(X, yl, halves):
    g, c = np.zeros(len(X)), 0.0
    for a in halves:
        for tr, te in ((a, ~a), (~a, a)):
            gi, ci = ll_one(X[:, tr], yl[tr].astype(float), X[:, te], yl[te].astype(float)); g += gi; c += ci
    n = 2 * len(halves)
    return g / n, c / n


# ---------------- part rep ----------------
def stab_freq(X, yl, C, n, seed):
    rng = np.random.default_rng(seed); cnt = np.zeros(X.shape[1])
    pos, neg = np.flatnonzero(yl == 1), np.flatnonzero(yl == 0)
    for _ in range(n):
        tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
        m = LogisticRegression(penalty="l1", C=C, solver="liblinear", class_weight="balanced").fit(X[tr], yl[tr]); cnt += m.coef_[0] != 0
    return cnt / n


def stab_null(X, yl, sl, C, seed):
    return stab_freq(X, permute(np.random.default_rng(seed), yl, sl), C, N_STAB // 3, seed + 1)


def part_rep(d, out):
    t0 = time.time(); y, src = d["y"], d["src"]; lab = np.flatnonzero(y >= 0); yl, sl = y[lab], src[lab]
    res = {"n_pos": int((yl == 1).sum()), "n_neg": int((yl == 0).sum()), "H": H_REP, "K_null": K_NULL, "families": {}}
    oth = other_models(d["ids"], d["cols"])
    for fk, (names, M) in d["fams"].items():
        PR = Pairs(M, lab, src)
        full = PR.auc(np.array([yl == 1], np.float32), np.array([yl == 0], np.float32))[:, 0]
        XL = d["famz"][fk][:, lab]
        rng = np.random.default_rng(31); Pm, Nm, hv = rep_configs(rng, yl, sl, H_REP); rep, pas, conf = rep_stats(PR.auc(Pm, Nm))
        llg, llc = ll_rep(XL, yl, hv[:H_LL])
        null = np.zeros((K_NULL, len(names))); nll = np.zeros((K_LL, len(names)))
        for k in range(K_NULL):
            r2 = np.random.default_rng(1000 + k); yp = permute(r2, yl, sl); Pm, Nm, hv2 = rep_configs(r2, yp, sl, H_REP)
            null[k] = rep_stats(PR.auc(Pm, Nm))[0]
            if k < K_LL:
                nll[k] = ll_rep(XL, yp, hv2[:H_LL])[0]
        del PR
        zl = (llg - nll.mean(0)) / (nll.std(0) + 1e-12)
        mu, sd = np.nanmean(null, 0), np.nanstd(null, 0) + 1e-9
        z = (rep - mu) / sd; zn = (null - mu) / sd; mx = np.nanmax(zn, 1)
        p = norm.sf(z); o = np.argsort(p); q = np.empty(len(p))
        q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        pg = (1 + (mx[None, :] >= z[:, None]).sum(1)) / (1 + K_NULL)
        rows = [dict(name=names[i], auc_full=round(float(full[i]), 4), rep_auc=round(float(rep[i]), 4), pass_rate=round(float(pas[i]), 3),
                     conf_rate=round(float(conf[i]), 3), null_mean=round(float(mu[i]), 4), null_sd=round(float(sd[i]), 4), z=round(float(z[i]), 3),
                     p=float("%.3g" % p[i]), q=round(float(q[i]), 4), p_global=round(float(pg[i]), 4),
                     ll_gain_pct=round(float(100 * llg[i] / llc), 2), null_ll_gain_pct=round(float(100 * nll[:, i].mean() / llc), 2),
                     z_ll=round(float(zl[i]), 3), p_ll=float("%.3g" % norm.sf(zl[i]))) for i in range(len(names))]
        if fk == "R":
            for i, r in enumerate(rows):
                r["table"] = d["fam"][d["cols"][i]]; r["group"] = int(d["grp"][i]); r["group_size"] = int((d["grp"] == d["grp"][i]).sum())
            X = d["Z0"][:, lab].T
            Cs = np.logspace(-2.5, 1, 40); nz = [int((LogisticRegression(penalty="l1", C=c, solver="liblinear", class_weight="balanced").fit(X, yl).coef_[0] != 0).sum()) for c in Cs]
            C = float(Cs[int(np.argmin([abs(v - STAB_NZ) for v in nz]))])
            fr = np.mean(Parallel(n_jobs=6)(delayed(stab_freq)(X, yl, C, N_STAB // 6, 50 + j) for j in range(6)), 0)
            fn = np.array(Parallel(n_jobs=6)(delayed(stab_null)(X, yl, sl, C, 500 + 7 * k) for k in range(N_STAB_NULL)))
            mxs = fn.max(1); res["stability"] = dict(C=C, nonzero_on_all=nz[int(np.argmin([abs(v - STAB_NZ) for v in nz]))],
                                                      null_max_median=float(np.median(mxs)), null_max_p95=float(np.percentile(mxs, 95)))
            for m, (F, yo) in oth.items():
                a = auc_direct(F, yo == 1, yo == 0, src)
                for i, r in enumerate(rows):
                    r["auc_" + m] = round(float(a[i]), 3) if np.isfinite(a[i]) else ""
            for i, r in enumerate(rows):
                r["stab_freq"] = round(float(fr[i]), 3); r["stab_p_global"] = round(float((1 + (mxs >= fr[i]).sum()) / (1 + N_STAB_NULL)), 3)
                sd_ = [np.sign(r["auc_" + m] - 0.5) for m in oth if r["auc_" + m] != "" and abs(r["auc_" + m] - 0.5) >= 0.05]
                r["other_same_dir"] = int(sum(s == np.sign(r["auc_full"] - 0.5) for s in sd_)); r["other_opposite"] = int(len(sd_) - r["other_same_dir"])
        rows.sort(key=lambda r: -r["z"])
        keys = list(rows[0].keys())
        with open(os.path.join(out, "rep31_%s.csv" % fk), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
        nq = {a: int((q < a).sum()) for a in (0.05, 0.1, 0.2)}
        res["families"][fk] = dict(n=len(names), n_p_global_05=int((pg < 0.05).sum()), n_p_global_10=int((pg < 0.10).sum()), n_q=nq,
                                   null_max_z_median=float(np.median(mx)), null_max_z_p95=float(np.percentile(mx, 95)), top=rows[:15])
        print("family %s: %d candidates; p_global < 0.05: %d, < 0.10: %d; q < 0.05/0.1/0.2: %s; largest null z median %.2f, 95%% %.2f (%.0fs)"
              % (fk, len(names), (pg < 0.05).sum(), (pg < 0.10).sum(), nq, np.median(mx), np.percentile(mx, 95), time.time() - t0), flush=True)
        for r in rows[:12]:
            print("   %-60s full %.3f rep %.3f conf %.2f z %.2f p %.2g q %.3f p_glob %.3f | LL %+.1f%% (null %+.1f%%, p %.2g)%s" % (r["name"][:60], r["auc_full"],
                  r["rep_auc"], r["conf_rate"], r["z"], r["p"], r["q"], r["p_global"], r["ll_gain_pct"], r["null_ll_gain_pct"], r["p_ll"], "  stab %.2f (p %.2f) other %s" % (r["stab_freq"], r["stab_p_global"], [r["auc_" + m] for m in oth]) if fk == "R" else ""), flush=True)
        json.dump(res, open(os.path.join(out, "rep31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    json.dump({"groups": {n: m for n, m in zip(d["fams"]["C"][0], d["cmembers"])}}, open(os.path.join(out, "groups31.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("saved %.0fs" % (time.time() - t0), flush=True)


# ---------------- part combo ----------------
def lr_batch(A, yv, B, C=0.1, iters=40):
    """L2 logistic regression, penalty |beta|^2 / (2C), intercept free, balanced classes; A: (K, n, p), B: (K, m, p) -> logits"""
    K, n, p = A.shape; n1 = yv.sum()
    w = np.where(yv == 1, n / (2 * max(n1, 1)), n / (2 * max(n - n1, 1)))
    X = np.concatenate([np.ones((K, n, 1)), A], 2); b = np.zeros((K, p + 1)); Rg = np.eye(p + 1) / C; Rg[0, 0] = 0
    for _ in range(iters):
        qv = 1 / (1 + np.exp(-np.clip(np.einsum("knp,kp->kn", X, b), -30, 30)))
        g = np.einsum("knp,kn->kp", X, w * (qv - yv)) + b @ Rg
        Hs = np.matmul(X.transpose(0, 2, 1) * (w * qv * (1 - qv))[:, None, :], X) + Rg
        st = np.linalg.solve(Hs, g[..., None])[..., 0]; b -= st
        if np.abs(st).max() < 1e-8:
            break
    return np.einsum("kmp,kp->km", np.concatenate([np.ones((K, B.shape[1], 1)), B], 2), b)


def greedy(Zt, yv, pool, start, steps, seed):
    """Zt: (tasks, features) of the training tasks; returns chosen indices and inner-CV AUC path"""
    chosen, path = list(start), []
    folds = [f for r in range(3) for f in StratifiedKFold(3, shuffle=True, random_state=seed + r).split(Zt, yv)]
    for _ in range(steps):
        cand = [c for c in pool if c not in chosen]
        if not cand:
            break
        sc = np.zeros(len(cand))
        for tr, te in folds:
            A = np.stack([Zt[tr][:, chosen + [c]] for c in cand]); B = np.stack([Zt[te][:, chosen + [c]] for c in cand])
            sc += S.auc(lr_batch(A, yv[tr], B), yv[te] == 1, yv[te] == 0) / len(folds)
        b = int(np.argmax(sc)); chosen.append(cand[b]); path.append(float(sc[b]))
    return chosen, path


def rank_dedup(a, grp, k):
    out, seen = [], set()
    for i in np.argsort(-np.abs(a - 0.5)):
        if not np.isfinite(a[i]) or grp[i] in seen:
            continue
        seen.add(grp[i]); out.append(int(i))
        if len(out) >= k:
            break
    return out


def learners(d, oth, y, D, T, seed):
    """every learner chosen on D only; returns its score on all tasks, so that the test AUC and LL on T can be taken"""
    src = d["src"]; R = d["fams"]["R"][1]; Z0 = d["Z0"]; grp = d["grp"]; sc, picks, paths = {}, {}, {}
    posD, negD = D & (y == 1), D & (y == 0)
    a = auc_direct(R, posD, negD, src); sg = np.sign(a - 0.5)
    top = rank_dedup(a, grp, max(SUMK))
    sc["top1"] = sg[top[0]] * Z0[top[0]]; picks["top1"] = top[:1]
    for k in SUMK:
        sc["sum%d" % k] = (sg[top[:k], None] * Z0[top[:k]]).mean(0); picks["sum%d" % k] = top[:k]
    # prior from the other models (their own labels of the D tasks only)
    se = lambda p_, n_: np.sqrt((p_.sum() + n_.sum() + 1) / (12.0 * max(p_.sum(), 1) * max(n_.sum(), 1)))
    zc = np.nan_to_num((a - 0.5) / se(posD, negD))
    for m, (F, yo) in oth.items():
        pm, nm = D & (yo == 1), D & (yo == 0); zc = zc + np.nan_to_num((auc_direct(F, pm, nm, src) - 0.5) / se(pm, nm))
    zc /= 2.0; ptop = rank_dedup(0.5 + zc, grp, max(SUMK)); ps = np.sign(zc)
    sc["prior top1"] = ps[ptop[0]] * Z0[ptop[0]]; picks["prior top1"] = ptop[:1]
    for k in SUMK[:3]:
        sc["prior sum%d" % k] = (ps[ptop[:k], None] * Z0[ptop[:k]]).mean(0); picks["prior sum%d" % k] = ptop[:k]
    for fk, ks in (("C", FAMK), ("P", PCK)):
        M, Mz = d["fams"][fk][1], d["famz"][fk]
        af = auc_direct(M, posD, negD, src); o = np.argsort(-np.abs(np.nan_to_num(af - 0.5))); sf = np.sign(af - 0.5)
        for k in ks:
            nm_ = ("fam%d" if fk == "C" else "pc%d") % k
            sc[nm_] = (sf[o[:k], None] * Mz[o[:k]]).mean(0); picks[nm_] = [int(i) for i in o[:k]]
    # greedy logistic regression and base + additions (fitted on D, score on all tasks)
    Dix = np.flatnonzero(D & (y >= 0)); yD = (y[Dix] == 1).astype(float); ZD = Z0[:, Dix].T; ZA = Z0.T
    fit = lambda cols: lr_batch(ZD[None][:, :, cols], yD, ZA[None][:, :, cols])[0]
    ch, paths["greedy"] = greedy(ZD, yD, top[:POOL], [], STEPS, seed)
    for k in range(1, len(ch) + 1):
        sc["greedy %d" % k] = fit(ch[:k])
    picks["greedy"] = ch
    bix = [d["cols"].index(c) for c in BASE]; bg = {grp[i] for i in bix}
    bpool = [i for i in rank_dedup(a, grp, POOL + 5) if grp[i] not in bg][:POOL]
    chb, paths["base+"] = greedy(ZD, yD, bpool, bix, 3, seed + 7)
    for k in range(len(bix), len(chb) + 1):
        sc["base+%d" % (k - len(bix))] = fit(chb[:k])
    picks["base+"] = chb[len(bix):]
    return sc, picks, paths


def score_run(d, oth, y, D, T, seed, sc):
    """test AUC of every learner, and its test LL: the score is turned into a probability by a 1-D logistic regression fitted
    on OUT-OF-FOLD scores of the D tasks (the learners re-run on 2/3 of D, 3 folds), so the calibration is not fooled by the
    choice made on D"""
    posT, negT = T & (y == 1), T & (y == 0); au = {k: float(S.auc(s[None], posT, negT)[0]) for k, s in sc.items()}
    lab = np.flatnonzero(D & (y >= 0)); yl = (y[lab] == 1).astype(int); oof = {k: np.full(len(y), np.nan) for k in sc}
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(lab, yl):
        Dk = np.zeros(len(y), bool); Dk[lab[tr]] = True
        sk = learners(d, oth, y, Dk, None, seed + 11)[0]
        for k in sc:
            oof[k][lab[te]] = sk[k][lab[te]]
    tl = np.flatnonzero(T & (y >= 0)); ll = {}
    for k, s in sc.items():
        o = oof[k][lab]; mu, sd = o.mean(), o.std() + 1e-9
        g, c = ll_one(((o - mu) / sd)[None], yl.astype(float), ((s[tl] - mu) / sd)[None], (y[tl] == 1).astype(float))
        ll[k] = float(g[0] / c)
    return au, ll


def combo_runs(d, oth, y, seed, n_halv):
    rng = np.random.default_rng(seed); lab = y >= 0; out = []
    for h in range(n_halv):
        a = np.zeros(len(y), bool); a[np.flatnonzero(lab)] = halve(rng, y[lab], d["src"][lab])
        for D, T in ((a, lab & ~a), (lab & ~a, a)):
            sc, picks, paths = learners(d, oth, y, D, T, seed + h); au, ll = score_run(d, oth, y, D, T, seed + h, sc)
            out.append((au, ll, picks, paths))
    return out


def null_runs(d, oth, k):
    rng = np.random.default_rng(7000 + k); y = d["y"].copy(); lab = y >= 0
    y[lab] = permute(rng, y[lab], d["src"][lab])
    R = combo_runs(d, oth, y, 8000 + 97 * k, H_COMBO)
    return ({x: float(np.mean([r[0][x] for r in R])) for x in R[0][0]}, {x: float(np.mean([r[1][x] for r in R])) for x in R[0][1]})


def part_combo(d, out):
    t0 = time.time(); oth = other_models(d["ids"], d["cols"])
    real = Parallel(n_jobs=6)(delayed(combo_runs)(d, oth, d["y"], 300 + j, H_COMBO // 6 + (1 if j < H_COMBO % 6 else 0)) for j in range(6))
    real = [r for part in real for r in part]
    print("real runs %d (%.0fs)" % (len(real), time.time() - t0), flush=True)
    null = Parallel(n_jobs=6)(delayed(null_runs)(d, oth, k) for k in range(K_COMBO))
    res = {"n_real_runs": len(real), "n_null": K_COMBO, "learners": {}}; names = d["cols"]
    for x in real[0][0]:
        v = np.array([r[0][x] for r in real]); nv = np.array([n[0][x] for n in null]); m = float(np.mean(v))
        lv = 100 * np.array([r[1][x] for r in real]); nl = 100 * np.array([n[1][x] for n in null]); ml = float(np.mean(lv))
        res["learners"][x] = dict(auc_mean=round(m, 3), auc_median=round(float(np.median(v)), 3), auc_ci90=[round(float(np.percentile(v, q)), 3) for q in (5, 95)],
                                  auc_null_mean=round(float(np.mean(nv)), 3), auc_null_p95=round(float(np.percentile(nv, 95)), 3),
                                  auc_p=round(float((1 + (nv >= m).sum()) / (1 + len(nv))), 3),
                                  ll_gain_pct_mean=round(ml, 2), ll_gain_pct_median=round(float(np.median(lv)), 2),
                                  ll_null_mean=round(float(np.mean(nl)), 2), ll_null_p95=round(float(np.percentile(nl, 95)), 2),
                                  ll_p=round(float((1 + (nl >= ml).sum()) / (1 + len(nl))), 3))
    for x in ("greedy", "base+"):
        res["inner path " + x] = [round(float(np.mean([r[3][x][i] for r in real if len(r[3][x]) > i])), 3) for i in range(STEPS)]
    freq = {}
    for kname in ("top1", "sum3", "sum10", "prior sum3", "prior sum10", "greedy", "base+"):
        cnt = {}
        for r in real:
            for i in r[2][kname]:
                cnt[names[i]] = cnt.get(names[i], 0) + 1
        freq[kname] = sorted(([c, n] for c, n in cnt.items()), key=lambda x: -x[1])[:25]
    for kname, fk in (("fam3", "C"), ("pc1", "P")):
        cnt = {}
        for r in real:
            for i in r[2][kname]:
                nm = d["fams"][fk][0][i]; cnt[nm] = cnt.get(nm, 0) + 1
        freq[kname] = sorted(([c, n] for c, n in cnt.items()), key=lambda x: -x[1])[:15]
    res["picked_how_often"] = freq; res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "combo31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    for x, e in res["learners"].items():
        print("%-14s test AUC %.3f (median %.3f [%.2f; %.2f]) null %.3f (95%% %.3f) p %.3f | LL gain %+.1f%% (median %+.1f%%) null %+.1f%% (95%% %+.1f%%) p %.3f"
              % (x, e["auc_mean"], e["auc_median"], *e["auc_ci90"], e["auc_null_mean"], e["auc_null_p95"], e["auc_p"], e["ll_gain_pct_mean"],
                 e["ll_gain_pct_median"], e["ll_null_mean"], e["ll_null_p95"], e["ll_p"]), flush=True)
    print("inner path greedy", res["inner path greedy"], "base+", res["inner path base+"])
    for k, v in freq.items():
        print(k, v[:10], flush=True)
    print("saved %.0fs" % (time.time() - t0), flush=True)


def part_final(d, out):
    oth = other_models(d["ids"], d["cols"]); lab = d["y"] >= 0
    sc, picks, paths = learners(d, oth, d["y"], lab, lab, 31)
    names = d["cols"]; a = auc_direct(d["fams"]["R"][1], lab & (d["y"] == 1), lab & (d["y"] == 0), d["src"])
    fin = {k: [[names[i], d["fam"][names[i]], round(float(a[i]), 3)] for i in v] for k, v in picks.items() if k not in ("fam3", "fam10", "pc1", "pc3")}
    fin["fam10"] = [d["fams"]["C"][0][i] for i in picks["fam10"]]; fin["pc3"] = [d["fams"]["P"][0][i] for i in picks["pc3"]]
    fin["inner path greedy"] = paths["greedy"]; fin["inner path base+"] = paths["base+"]
    json.dump(fin, open(os.path.join(out, "final31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    for k, v in fin.items():
        print(k, v[:12] if isinstance(v, list) else v, flush=True)


if __name__ == "__main__":
    tab, org_csv, out, part = sys.argv[1:5]
    S.low_priority(); t0 = time.time(); d = prepare(tab, org_csv)
    print("prepared %.0fs: %d features, %d groups of >= 2 (%d features in them), %d singles; %d nonrobust / %d robust"
          % (time.time() - t0, len(d["cols"]), len(d["fams"]["C"][0]), sum(len(m) for m in d["cmembers"]),
             len(d["cols"]) - sum(len(m) for m in d["cmembers"]), (d["y"] == 1).sum(), (d["y"] == 0).sum()), flush=True)
    {"rep": part_rep, "combo": part_combo, "final": part_final}[part](d, out)
