"""Exp 32 (Andrey 29.10): Olmo-3-7B-Think, organizer labels .20 (12 nonrobust / 120 robust; the 77 excluded tasks are never
Olmo test tasks). Every feature is screened on 2/3 of the labelled tasks (discovery D) and the survivors are confirmed on the
untouched 1/3 (holdout H), as Andrey asked:
  inner  - D is halved again (stratified label x source); a feature's 1-D model is fitted on one half and scored on the other
           (both ways, N_INNER random halvings) -> inner AUC (direction read on the training half) and inner LL gain (1-D
           logistic regression, natural class balance, against the training base rate, in %);
  H      - the 1-D model fitted on the whole of D, scored on H: AUC in the direction of the lens, LL gain in %.
One split puts only 4 nonrobust tasks into H (AUC noise ~0.15), so the whole pipeline is repeated on S_REAL random D/H splits
and every number is an average over them; the null re-runs the SAME pipeline after the Olmo labels are permuted inside each
source (one permutation per null copy, used on all its splits, so that the average over splits is compared like with like).
Lenses = what may choose a feature (H tasks are never seen by any of them, for any model):
  O  - Olmo D labels only, inner AUC (Andrey's scheme);
  X  - the other three models' organizer .20 labels on every non-H task, Stouffer z (Olmo labels unused);
  M  - Stouffer z of Olmo D and the other three;
  OX - passes O (inner AUC >= PASS_AUC, inner LL > 0) and the other three models agree in sign (z_X >= 1 in the same direction).
Candidates (label-free transforms of all 209 tasks): R - single features with >= 50% finite values (exp 30/31 used >= 70%);
C - means of near-copy groups (|Spearman| >= 0.8, average linkage, signs aligned); E - U-shapes |quantile - 0.5|.
One feature per group in every top list (U-shapes have their own groups).
AUC everywhere over pairs of tasks from the same source (text_ / src_). Normal scores, missing = 0 (the median).
Copies of the same problem (dup blocks) of a holdout task are never seen by any lens. null32.npz is saved after every 10 copies
(the 29.10 run was stopped at 40 of K_NULL for time). Tables: report32.py.
usage: olmo32.py run <out_dir> [n_jobs]        - real splits + null copies -> run32.npz, summ32.npz, null32.npz"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, re, time, warnings, numpy as np
from scipy.stats import rankdata, norm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen19 as S19
import olmo31 as O
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
TAB = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "olmo-tab")
ORG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "01-multi-model-20261028", "org-style", "org-olmo.csv")
TEXTS = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "texts.json")
OTHERS = ("deepseek", "qwen", "skywork")
MIN_FIN, RHO_GROUP, DUP_J = 0.5, 0.8, 0.7
H_FRAC, N_INNER = 1 / 3, 5
S_REAL, K_NULL, S_NULL = 80, 100, 80
PASS_AUC, TOP_N, TOP_BEST = 0.60, 30, 5
KS = (1, 2, 3, 5, 10, 20, 50)
AUC_PP = (0, 2, 5, 10, 15, 20, 25, 30)
LL_PP = (0, 2, 5, 10, 15, 20)
LENSES = ("O", "X", "M", "OX")


# ---------------- data ----------------
def nscore(v):
    return O.nscore(v)


def prepare():
    ids, cols0, fam0, data = S19.load_tables(TAB)
    famd = dict(zip(cols0, fam0))
    cols = [c for c in cols0 if np.isfinite(data[c]).mean() >= MIN_FIN and np.nanstd(data[c]) > 0]
    org = {r["task_id"]: r for r in csv.DictReader(open(ORG, encoding="utf-8"))}
    y = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[org[i]["org_hard_0.20"]] for i in ids])
    src = np.array([i.startswith("text_") for i in ids]).astype(int)
    Rraw = np.vstack([data[c] for c in cols]); fin = np.isfinite(Rraw).mean(1)
    Z = np.vstack([nscore(r) for r in Rraw]); Z0 = np.nan_to_num(Z)
    rho = np.nan_to_num(np.corrcoef(Z0)); np.fill_diagonal(rho, 1.0)
    D = 1 - np.abs(rho); np.fill_diagonal(D, 0); D = np.clip((D + D.T) / 2, 0, None)
    grp = fcluster(linkage(squareform(D, checks=False), "average"), 1 - RHO_GROUP, "distance") - 1
    G = int(grp.max()) + 1
    groups = []                                          # (centre index, member indices, signs) of groups with >= 2 members
    for g in range(G):
        mem = np.flatnonzero(grp == g)
        if len(mem) < 2:
            continue
        ctr = mem[np.argmax(np.abs(rho[np.ix_(mem, mem)]).mean(1))]
        sg = np.sign(rho[mem, ctr]); sg[sg == 0] = 1
        groups.append((g, ctr, mem, sg))
    names = list(cols) + ["group: %s (+%d)" % (cols[c], len(m) - 1) for g, c, m, s in groups] + ["U: " + c for c in cols]
    kind = np.array(["R"] * len(cols) + ["C"] * len(groups) + ["E"] * len(cols))
    cgrp = np.r_[grp, [g for g, c, m, s in groups], G + grp]
    table = [famd[c] for c in cols] + [famd[cols[c]] for g, c, m, s in groups] + [famd[c] for c in cols]
    base = np.r_[np.arange(len(cols)), [c for g, c, m, s in groups], np.arange(len(cols))]   # the single feature behind
    return dict(ids=ids, cols=cols, fin=fin, y=y, src=src, Rraw=Rraw, groups=groups, names=names, kind=kind, cgrp=cgrp,
                table=table, base=base, rho=rho, dup=dup_groups(ids))


def dup_groups(ids):
    """the same problem under two ids (4 src_/text_ copies, 7 near-copies among text_, char-5-gram Jaccard > DUP_J): one block
    id per task, so that a holdout task's copies are never seen by any lens (at most one copy per block is Olmo-labelled)"""
    T = json.load(open(TEXTS, encoding="utf-8")); sh = {}
    for i in ids:
        s = re.sub(r"\s+", " ", T[i].lower()); sh[i] = set(s[k:k + 5] for k in range(max(1, len(s) - 4)))
    par = list(range(len(ids)))

    def root(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            A, B = sh[ids[a]], sh[ids[b]]
            if len(A & B) / len(A | B) > DUP_J:
                par[root(a)] = root(b)
    return np.array([root(a) for a in range(len(ids))])


def block(H, dup):
    """H plus every copy of an H task"""
    return np.isin(dup, dup[H])


def candidates(Rraw, groups):
    """label-free candidate matrix (normal scores, missing = 0) and a mask of candidates that exist (>= 50% finite)"""
    Z = np.vstack([nscore(r) for r in Rraw])
    C = np.vstack([np.nanmean(Z[m] * s[:, None], 0) for g, c, m, s in groups])
    E = np.abs(np.vstack([O.quant(r) for r in Rraw]) - 0.5); E[~np.isfinite(Rraw)] = np.nan
    M = np.vstack([Z, np.vstack([nscore(v) for v in C]), np.vstack([nscore(v) for v in E])])
    have = np.isfinite(M).mean(1) >= MIN_FIN
    return np.nan_to_num(M).astype(np.float32), have


def other_rows(d):
    """the other models' candidate matrices (same columns, same transforms; the groups and signs are Olmo's) and labels"""
    oth = O.other_models(d["ids"], d["cols"]); out = {}
    for m in OTHERS:
        F, yo = oth[m]
        M, have = candidates(F, d["groups"])
        out[m] = (M, have, yo)
    return out


# ---------------- splits and scores ----------------
def split_frac(rng, yl, sl, frac, sub=None):
    """stratified random subset: for each class the share frac of its tasks (rounded), spread over sources at random"""
    sub = np.ones(len(yl), bool) if sub is None else sub; out = np.zeros(len(yl), bool)
    for c in (0, 1):
        per = [rng.permutation(np.flatnonzero(sub & (yl == c) & (sl == g))) for g in (0, 1)]
        n_c = sum(len(p) for p in per); k = int(round(frac * n_c))
        want = np.array([frac * len(p) for p in per]); take = np.floor(want).astype(int)
        rest = k - take.sum()
        if rest > 0:
            fr = want - take; pr = fr / fr.sum() if fr.sum() > 0 else np.ones(2) / 2
            for _ in range(rest):
                g = rng.choice(2, p=pr); take[g] += 1; pr[g] = 0; pr = pr / pr.sum() if pr.sum() > 0 else np.ones(2) / 2
        for g in (0, 1):
            out[per[g][:take[g]]] = True
    return out


def auc_src(M, idx, yv, sv):
    """AUC of every row of M (higher = nonrobust) on tasks idx, over pairs from the same source"""
    num = np.zeros(len(M)); den = 0.0
    for g in (0, 1):
        m = sv == g; n1 = int(yv[m].sum()); n0 = int(m.sum()) - n1
        if n1 == 0 or n0 == 0:
            continue
        Rk = rankdata(M[:, idx[m]], axis=1)
        num += Rk[:, yv[m] == 1].sum(1) - n1 * (n1 + 1) / 2; den += n1 * n0
    return num / den if den > 0 else np.full(len(M), 0.5)


def se_auc(n1, n0):
    return np.sqrt((n1 + n0 + 1) / (12.0 * max(n1, 1) * max(n0, 1)))


def one_split(Mo, y, src, others, lab, H, Hb, rng):
    """all per-candidate numbers of one D/H split; y: Olmo labels (-1 excluded) for all 209 tasks; H: mask over all tasks;
    Hb: H with the copies of its tasks (never used by any lens)"""
    D = lab & ~Hb; Di = np.flatnonzero(D); Hi = np.flatnonzero(H)
    yD, sD = y[Di], src[Di]
    ia, il = np.zeros(len(Mo)), np.zeros(len(Mo))
    for _ in range(N_INNER):
        a = split_frac(rng, yD, sD, 0.5)
        for tr, te in ((a, ~a), (~a, a)):
            at = auc_src(Mo, Di[tr], yD[tr], sD[tr]); ae = auc_src(Mo, Di[te], yD[te], sD[te])
            ia += np.where(at >= 0.5, ae, 1 - ae)
            g, c = O.ll_one(Mo[:, Di[tr]], yD[tr].astype(float), Mo[:, Di[te]], yD[te].astype(float)); il += 100 * g / c
    ia /= 2 * N_INNER; il /= 2 * N_INNER
    aD = auc_src(Mo, Di, yD, sD); aH = auc_src(Mo, Hi, y[Hi], src[Hi])
    g, c = O.ll_one(Mo[:, Di], yD.astype(float), Mo[:, Hi], y[Hi].astype(float)); llH = 100 * g / c
    zD = (aD - 0.5) / se_auc((yD == 1).sum(), (yD == 0).sum())
    zo = []
    for m in OTHERS:
        Mm, have, yo = others[m]; T = np.flatnonzero((yo >= 0) & ~Hb)
        a = auc_src(Mm, T, yo[T], src[T]); z = (a - 0.5) / se_auc((yo[T] == 1).sum(), (yo[T] == 0).sum())
        zo.append(np.where(have, z, np.nan))
    return dict(ia=ia, il=il, aD=aD, aH=aH, llH=llH, zD=zD, zo=np.array(zo))


def lens_scores(r, have_o):
    """per lens: (ranking score, sign, eligible mask)"""
    zo = r["zo"]; n = np.isfinite(zo).sum(0); zX = np.where(n > 0, np.nansum(zo, 0) / np.sqrt(np.maximum(n, 1)), 0.0)
    zM = (np.nansum(zo, 0) + r["zD"]) / np.sqrt(n + 1)
    sO = np.where(r["aD"] >= 0.5, 1.0, -1.0)
    passO = have_o & (r["ia"] >= PASS_AUC) & (r["il"] > 0)
    out = {"O": (r["ia"], sO, passO),
           "X": (np.abs(zX), np.sign(zX) + (zX == 0), have_o & (n >= 2)),
           "M": (np.abs(zM), np.sign(zM) + (zM == 0), have_o),
           "OX": (r["ia"], sO, passO & (sO * zX >= 1.0))}
    return out


def top_list(score, elig, cgrp, k):
    o = np.argsort(-np.where(elig, score, -np.inf)); seen, out = set(), []
    for i in o:
        if not elig[i] or len(out) >= k:
            break
        if cgrp[i] in seen:
            continue
        seen.add(cgrp[i]); out.append(i)
    return np.array(out, int)


def combos(Mo, y, src, others, lab, H, Hb, tops, signs):
    """for each k: signed unit-weighted sum of the top k (Olmo normal scores) and a pooled logistic regression on all four
    models' non-H rows (top k as inputs) -> H AUC and H LL gain (1-D logistic calibration fitted on Olmo D)"""
    D = lab & ~Hb; Di, Hi = np.flatnonzero(D), np.flatnonzero(H); out = {}
    for k in KS:
        if len(tops) < k:
            continue
        t = tops[:k]; s = signs[t][:, None]
        sc = (Mo[t] * s).sum(0) / np.sqrt(k)
        rows = [sc]
        X = [Mo[t].T[Di]]; Y = [y[Di]]
        for m in OTHERS:
            Mm, have, yo = others[m]; T = np.flatnonzero((yo >= 0) & ~Hb); X.append(Mm[t].T[T]); Y.append(yo[T])
        X = np.vstack(X); Y = np.concatenate(Y)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(X, Y)
        rows.append(lr.decision_function(Mo[t].T))
        lr2 = LogisticRegression(C=0.1, class_weight="balanced", max_iter=500).fit(Mo[t].T[Di], y[Di])
        rows.append(lr2.decision_function(Mo[t].T))
        R = np.array(rows)
        a = auc_src(R, Hi, y[Hi], src[Hi])
        Rs = (R - R[:, Di].mean(1, keepdims=True)) / (R[:, Di].std(1, keepdims=True) + 1e-9)
        g, c = O.ll_one(Rs[:, Di], y[Di].astype(float), Rs[:, Hi], y[Hi].astype(float))
        out[k] = np.c_[a, 100 * g / c]                    # rows: sum, pooled LR, Olmo-only LR; cols: AUC, LL%
    return out


def summarise(r, have_o, cgrp, Mo, y, src, others, lab, H, Hb, with_combos=True):
    """per lens: top-N list, its oriented H AUC and H LL, counts by p.p.; combos"""
    L = lens_scores(r, have_o); res = {}
    for ln, (score, sign, elig) in L.items():
        top = top_list(score, elig, cgrp, max(TOP_N, max(KS)))
        aH = np.where(sign[top] > 0, r["aH"][top], 1 - r["aH"][top]); llH = r["llH"][top]
        res[ln] = dict(top=top, aH=aH, llH=llH, n_pass=int(elig.sum()))
        if with_combos:
            res[ln]["combo"] = combos(Mo, y, src, others, lab, H, Hb, top, sign)
    return res


def run_one(Mo, have_o, cgrp, dup, y, src, others, seed, n_split, keep_full):
    """one label set (real or permuted) through n_split D/H splits"""
    rng = np.random.default_rng(seed); lab = y >= 0; yl, sl = y[lab], src[lab]; li = np.flatnonzero(lab)
    full, summ = [], []
    for s in range(n_split):
        h = split_frac(rng, yl, sl, H_FRAC); H = np.zeros(len(y), bool); H[li[h]] = True; Hb = block(H, dup)
        r = one_split(Mo, y, src, others, lab, H, Hb, rng)
        sm = summarise(r, have_o, cgrp, Mo, y, src, others, lab, H, Hb)
        summ.append(sm)
        if keep_full:
            full.append({k: v.astype(np.float32) for k, v in r.items()} | {"H": H})
    return full, summ


def permute_src(rng, y, src):
    out = y.copy(); lab = np.flatnonzero(y >= 0)
    for g in (0, 1):
        ix = lab[src[lab] == g]; out[ix] = y[rng.permutation(ix)]
    return out


def pack_summ(summ):
    """list over splits of {lens: {...}} -> compact arrays"""
    out = {}
    for ln in LENSES:
        top = np.array([s[ln]["top"][:TOP_N] for s in summ]); aH = np.array([s[ln]["aH"][:TOP_N] for s in summ])
        llH = np.array([s[ln]["llH"][:TOP_N] for s in summ]); npass = np.array([s[ln]["n_pass"] for s in summ])
        cb = np.full((len(summ), len(KS), 3, 2), np.nan)
        for i, s in enumerate(summ):
            for j, k in enumerate(KS):
                if k in s[ln]["combo"]:
                    cb[i, j] = s[ln]["combo"][k]
        out[ln] = dict(top=top, aH=aH, llH=llH, npass=npass, combo=cb)
    return out


def null_copy(Mo, have_o, cgrp, dup, y, src, others, k):
    rng = np.random.default_rng(70000 + k); yp = permute_src(rng, y, src)
    _, summ = run_one(Mo, have_o, cgrp, dup, yp, src, others, 80000 + k, S_NULL, False)
    return pack_summ(summ)


def run(out, n_jobs=10):
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    d = prepare(); Mo, have_o = candidates(d["Rraw"], d["groups"]); others = other_rows(d)
    y, src = d["y"], d["src"]
    print("prepared %.0fs: %d single features (>= %.0f%% finite), %d groups, %d candidates; %d nonrobust / %d robust"
          % (time.time() - t0, len(d["cols"]), 100 * MIN_FIN, len(d["groups"]), len(Mo), (y == 1).sum(), (y == 0).sum()), flush=True)
    json.dump(dict(names=d["names"], kind=d["kind"].tolist(), cgrp=d["cgrp"].tolist(), table=d["table"], base=d["base"].tolist(),
                   cols=d["cols"], fin=d["fin"].tolist(), ids=d["ids"], y=y.tolist(), src=src.tolist(), dup=d["dup"].tolist()),
              open(os.path.join(out, "meta32.json"), "w", encoding="utf-8"), ensure_ascii=False)
    full, summ = run_one(Mo, have_o, d["cgrp"], d["dup"], y, src, others, 32, S_REAL, True)
    np.savez_compressed(os.path.join(out, "run32.npz"), **{k: np.array([f[k] for f in full]) for k in full[0]})
    P = pack_summ(summ)
    np.savez_compressed(os.path.join(out, "summ32.npz"), **{"%s_%s" % (ln, k): v for ln in LENSES for k, v in P[ln].items()})
    print("real %d splits %.0fs" % (S_REAL, time.time() - t0), flush=True)
    for ln in LENSES:
        print("  %-3s passed %.0f | top-%d H AUC mean %.3f | top-5 H AUC %.3f | combos sum k=1,3,5,10: %s | pooled LR k=5,10,20,50: %s"
              % (ln, P[ln]["npass"].mean(), TOP_N, P[ln]["aH"].mean(), P[ln]["aH"][:, :5].mean(),
                 " ".join("%.3f" % np.nanmean(P[ln]["combo"][:, KS.index(k), 0, 0]) for k in (1, 3, 5, 10)),
                 " ".join("%.3f" % np.nanmean(P[ln]["combo"][:, KS.index(k), 1, 0]) for k in (5, 10, 20, 50))), flush=True)
    NL = []
    for b in range(0, K_NULL, n_jobs):
        NL += Parallel(n_jobs=n_jobs)(delayed(null_copy)(Mo, have_o, d["cgrp"], d["dup"], y, src, others, k) for k in range(b, min(K_NULL, b + n_jobs)))
        print("null %d/%d %.0fs" % (len(NL), K_NULL, time.time() - t0), flush=True)
        np.savez_compressed(os.path.join(out, "null32.npz"), **{"%s_%s" % (ln, k): np.array([p[ln][k] for p in NL]) for ln in LENSES for k in NL[0][ln]})
    print("done %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
