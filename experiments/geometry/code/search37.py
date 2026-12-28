"""Exps 37-40 (Andrey 01.11, night): rebuild the models of Olmo / Skywork / Qwen / DeepSeek from the whole candidate pool, with every
step of the search nested. Labels: organizer v2 (exp 35, labels/02-regraded-20261031); evaluation always on .20 of the same version.
Candidates: the pool of the lens (cross33.world: features x tasks, normal scores, missing = 0; one per near-copy group in every top list).
Lenses: z of the source-controlled AUC on the training tasks of a step; 'own' = the target network only, 'all' = Stouffer over the four
networks (each on its own matrix), 'oth' = the other three. Computed exactly as loo32.z_auc, but through the pair matrices G (feature x
same-source nonrobust/robust pair: 1 / 0.5 / 0), so that any subset of tasks is one matrix product.
Pipelines (everything that looks at labels is redone in every outer fold, on its training tasks only):
  sum, method A (Andrey's stepwise): pool U = top 60 of the outer lens; R inner splits of the training tasks (1/3 held out, strata
       label .20 x source, blocks of copies kept together); in split r a feature counts only if it is in the top 100 of the lens of the
       inner 2/3 (its sign from there too), so the held-out third never chooses it. Criterion = mean AUC of the signed unit sum on the
       held-out thirds (labels of the target, or of all four networks on their own matrices, equal weights). Start with the 3 best,
       add the next 5, drop every feature without which the criterion is not lower, repeat to the end of U;
  sum, method F: greedy forward on the same criterion (at most 15); method C: the best triple of the top 12, then the best single or the
       best pair of the rest (a pair only if it beats the best single) while the criterion grows, then the same cleaning; T3 / T10: top
       3 / 10 of the lens, no criterion. Score = signed unit sum with the signs of the outer lens.
  lr  L3 = the L of exps 32-35 (lens 'oth', rows of the other three, top 50, C = 0.1, balanced); L4 = lens 'all', rows of all four
       (the target's training rows too) plus a one-hot offset per network.
  ref the current model of the target, refitted in the fold exactly as in exps 33-35 (Olmo: shared34.final_fold; Qwen: qwen_model on
       X3, .20; DeepSeek: main_model on R8 + moment, ours / .20 / .30; Skywork: L3) and 'source + length' (LR on [source, loglen]).
  sums of the standardised parts (z over the target's labelled tasks, label-free).
Outer checks: leave-one-block-out over the target's tasks labelled at .20 (one fold per block of copies, the block hidden from every
network) and the 200 thirds of own32.make_splits (seed 3201). Null: every network's labels permuted inside its source (all thresholds
with one permutation), the whole fold loop re-run.
usage: search37.py screen <net> <out> [n_null] [n_jobs]          single features: thirds, signs from the 2/3; null copies
       search37.py loo <net> <out> [version] [n_jobs] [pipes]    leave-one-block-out, cached per fold
       search37.py thirds <net> <out> [n_split] [n_jobs] [pipes]
       search37.py null <net> <out> [n_perm] [n_jobs] [pipes]
       search37.py full <net> <out>                              the pipelines on all tasks: chosen sets, traces (selection saw all labels)
       search37.py report <net> <out>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, pickle, time, itertools, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import own32 as O
import cross33 as X
import shared34 as S
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
NETS = X.MODELS
LAB2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "02-regraded-20261031")
J35 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "35-regraded-labels", "regrade35.json")
CODE = {"robust": 0, "nonrobust": 1, "excluded": -1}
THR = ("0.10", "0.20", "0.30")
KPOOL, KIN, R_IN = 60, 100, 16
OFFS = 3.0
SHORT = {"0.20": ".20", "0.10": ".10"}


# ---------------- data ----------------
def labels(ids, version="v2"):
    """{net: {thr: labels}} and {net: soft} (1 - org_score_0.20) of a version: v2 / strict (files) or 3b6d (regrade35.json)"""
    Y, soft = {}, {}
    sub = "org-style-strict" if version == "strict" else "org-style"
    for m in NETS:
        r = {x["task_id"]: x for x in csv.DictReader(open(os.path.join(LAB2, sub, "org-%s.csv" % m), encoding="utf-8"))}
        Y[m] = {t: np.array([CODE[r[i]["org_hard_" + t]] for i in ids]) for t in THR}
        soft[m] = np.array([1 - float(r[i]["org_score_0.20"]) for i in ids])
    if version == "3b6d":
        j = json.load(open(J35, encoding="utf-8")); assert list(j["ids"]) == list(ids)
        Y = {m: {t: np.array(j["labels"]["v2 3b6d"][m][t]) for t in THR} for m in NETS}
    return Y, soft


def world(target, version="v2"):
    w = X.world(target); ids = list(w["c"]["ids"]); Y, soft = labels(ids, version)
    w = S.with_labels(w, Y); w["soft"] = soft; w["version"] = version
    return w


def permuted(w, seed):
    """every network's labels (all thresholds, one permutation per network) permuted inside the source"""
    rng = np.random.default_rng(seed); src = w["c"]["src"]; Y, soft = {}, {}
    for m in NETS:
        pm = np.arange(len(src))
        for g in (0, 1):
            ix = np.flatnonzero(src == g); pm[ix] = ix[rng.permutation(len(ix))]
        Y[m] = {t: w["Y"][m][t][pm] for t in THR}; soft[m] = w["soft"][m][pm]
    v = S.with_labels(w, Y); v["perm"] = seed; v["soft"] = soft
    return v


def lab_of(w, m, thr):
    return w["yt"][thr] if m == w["target"] else w["Y"][m][thr]


# ---------------- fast lenses ----------------
def pairs_of(y, src, mask=None):
    ok = np.ones(len(y), bool) if mask is None else mask
    pos, neg = np.flatnonzero((y == 1) & ok), np.flatnonzero((y == 0) & ok); pi, ni = [], []
    for g in (0, 1):
        p, n = pos[src[pos] == g], neg[src[neg] == g]
        pi.append(np.repeat(p, len(n))); ni.append(np.tile(n, len(p)))
    return np.concatenate(pi).astype(int), np.concatenate(ni).astype(int)


class Lens:
    """z of the source-controlled AUC of every feature of one network on any set of tasks (labels y of one threshold)"""
    def __init__(self, M, have, y, src):
        self.y, self.have = y, have; self.pi, self.ni = pairs_of(y, src)
        self.G = np.empty((len(M), len(self.pi)), np.float32)
        for a in range(0, len(self.pi), 256):
            A, B = M[:, self.pi[a:a + 256]], M[:, self.ni[a:a + 256]]
            self.G[:, a:a + 256] = (A > B) + np.float32(0.5) * (A == B)

    def z(self, masks):
        """masks (k, tasks) bool -> z (features, k), nan where the network lacks the feature"""
        masks = np.atleast_2d(masks); pm = (masks[:, self.pi] & masks[:, self.ni]).astype(np.float32)
        cnt = pm.sum(1); A = (self.G @ pm.T) / np.maximum(cnt, 1)
        A[:, cnt == 0] = 0.5
        n1 = (masks & (self.y == 1)).sum(1); n0 = (masks & (self.y == 0)).sum(1)
        se = np.sqrt((n1 + n0 + 1) / (12.0 * np.maximum(n1, 1) * np.maximum(n0, 1)))
        z = (A - 0.5) / se; z[~self.have] = np.nan
        return z


def build_lenses(w, thrs=("0.20", "0.10")):
    src = w["c"]["src"]
    return {(m, t): Lens(w["W"][m][0], w["W"][m][1], lab_of(w, m, t), src) for m in NETS for t in thrs}


def stouffer(zl):
    ok = [np.isfinite(z) for z in zl]; n = sum(o.astype(int) for o in ok)
    return np.where(n > 0, sum(np.where(o, z, 0) for z, o in zip(zl, ok)) / np.sqrt(np.maximum(n, 1)), 0.0), n


# ---------------- inner splits and the criterion ----------------
def inner_splits(w, TR, R, seed):
    """R splits of the training tasks: (inner 2/3, held-out 1/3), strata = the target's .20 label x source, copies kept together"""
    rng = np.random.default_rng(seed); c = w["c"]; y = w["yt"]["0.20"]; src, dup = c["src"], c["dup"]; out = []
    for _ in range(R):
        B = np.zeros(len(y), bool)
        for lv in (1, 0, -1):
            for g in (0, 1):
                ix = rng.permutation(np.flatnonzero(TR & (y == lv) & (src == g))); k = int(round(len(ix) / 3))
                if lv == 1 and len(ix) >= 2:
                    k = max(k, 1)
                B[ix[:k]] = True
        B = np.isin(dup, dup[B]) & TR; out.append((TR & ~B, B))
    return out


def crit_of(D, wc, sets):
    """criterion of every row-sum: sets (k, ncols) sums -> (k,)"""
    return ((np.sign(sets) + 1) * 0.5) @ wc


class Crit:
    def __init__(self, D, wc):
        self.D, self.wc = D, wc

    def one(self, S):
        return float(crit_of(self.D, self.wc, self.D[list(S)].sum(0)[None])[0]) if len(S) else 0.5

    def add(self, S, cands):
        base = self.D[list(S)].sum(0) if len(S) else np.zeros(self.D.shape[1], np.float32)
        return crit_of(self.D, self.wc, base[None] + self.D[cands])

    def drop(self, S):
        base = self.D[list(S)].sum(0)
        return crit_of(self.D, self.wc, base[None] - self.D[list(S)])


def clean(cr, S):
    S = list(S); gone = []
    while len(S) > 1:
        c0 = cr.one(S); v = cr.drop(S); j = int(np.argmax(v))
        if v[j] >= c0 - 1e-12:
            gone.append(S.pop(j))
        else:
            break
    return S, gone


def m_andrey(cr, K, b0=3, b=5):
    S = list(range(min(b0, K))); pos = len(S); trace = []
    while True:
        S, gone = clean(cr, S); trace.append(dict(upto=pos, kept=list(S), dropped=gone, crit=cr.one(S)))
        if pos >= K:
            break
        S = S + list(range(pos, min(pos + b, K))); pos = min(pos + b, K)
    return S, trace


def m_forward(cr, K, kmax=15):
    S, cur, trace = [], 0.5, []
    while len(S) < kmax:
        cand = [f for f in range(K) if f not in S]; v = cr.add(S, cand); j = int(np.argmax(v))
        if v[j] <= cur + 1e-12:
            break
        S.append(cand[j]); cur = float(v[j]); trace.append(dict(add=cand[j], crit=cur))
    return S, trace


def m_combo(cr, K, ktop=12, kmax=15):
    top = range(min(ktop, K)); best, bv = [], -1
    for tri in itertools.combinations(top, 3):
        v = cr.one(tri)
        if v > bv:
            best, bv = list(tri), v
    S, cur, trace = best, bv, [dict(triple=list(best), crit=bv)]
    while len(S) < kmax:
        cand = [f for f in range(K) if f not in S]
        if not cand:
            break
        v1 = cr.add(S, cand); j1 = int(np.argmax(v1)); b1 = float(v1[j1])
        base = cr.D[S].sum(0); b2, p2 = -1, None
        for a in range(len(cand)):
            rest = cand[a + 1:]
            if not rest:
                continue
            v = crit_of(cr.D, cr.wc, base[None] + cr.D[cand[a]][None] + cr.D[rest]); j = int(np.argmax(v))
            if v[j] > b2:
                b2, p2 = float(v[j]), (cand[a], rest[j])
        if b2 > b1 and b2 > cur + 1e-12 and len(S) + 2 <= kmax:
            S += list(p2); cur = b2; trace.append(dict(pair=list(p2), crit=cur))
        elif b1 > cur + 1e-12:
            S.append(cand[j1]); cur = b1; trace.append(dict(add=cand[j1], crit=cur))
        else:
            break
    S, gone = clean(cr, S); trace.append(dict(dropped=gone, crit=cr.one(S)))
    return S, trace


# ---------------- one fold ----------------
GRID = []
for _l in ("own", "all"):
    for _t in (".20", ".10", ".10c20"):
        for _m in ("A", "F", "C"):
            GRID.append("%s %s %s" % (_m, _l, _t))
GRID += ["T3 own .20", "T10 own .20", "T3 all .20", "T10 all .20", "T3 own .10", "T10 own .10", "T3 all .10", "L3 .20", "L4 .20", "L4 .10", "srclen"]
COMBOS = ["A all .20 + L4 .20", "A all .20 + L3 .20", "C all .20 + L4 .20", "F all .20 + L4 .20", "A own .20 + L4 .20", "A all .20 + L4 .10",
          "A all .10 + L4 .10", "A own .10c20 + L4 .20", "A all .10c20 + L4 .20", "L4 .20 + L4 .10", "A all .20 + L4 .20 + L4 .10",
          "T3 own .10 + L4 .20", "T3 own .10 + A all .20", "T3 own .10 + A all .20 + L4 .20", "T3 own .10 + L4 .20 + L4 .10",
          "T3 own .10 + A all .20 + L4 .20 + L4 .10", "T3 own .20 + L4 .20"]
PRIMARY = "A all .20 + L4 .20"
REFS = {"olmo": ["cur final", "cur without L", "cur L", "cur final .10", "cur without L .10", "cur L .10"], "skywork": ["L3 .20"],
        "qwen": ["cur Qwen .20", "cur Qwen .20 z", "cur Qwen .30", "cur Qwen .30 z"],
        "deepseek": ["cur DeepSeek ours", "cur DeepSeek .20", "cur DeepSeek .30", "cur DeepSeek ours z", "cur DeepSeek .20 z", "cur DeepSeek .30 z"]}
REF0 = {"olmo": "cur final", "skywork": "L3 .20", "qwen": "cur Qwen .20", "deepseek": "cur DeepSeek .20"}     # z of a raw score in its fold: ' z'



def sums_for(t):
    """the sums of standardised parts evaluated for target t: the search's own and those with the current model"""
    out = list(COMBOS); r0 = REF0[t]
    if t != "skywork":
        out += ["%s + A all .20" % r0, "%s + L4 .20" % r0, "%s + %s" % (r0, PRIMARY)]
    if t in ("qwen", "deepseek"):      # the ridge on the continuous target, added after Olmo and Skywork, before these two were run
        out += ["R4 10 + L4 .20", "A all .20 + R4 10", "%s + R4 10" % r0]
    if t == "olmo":
        out += ["cur without L + L4 .20", "cur without L + A all .20 + L4 .20", "cur final .10 + A all .10", "cur final .10 + L4 .10",
                "cur final .10 + A all .10 + L4 .10", "cur final .10 + L4 .20", "cur final .10 + A all .20 + L4 .20", "fix all .20",
                "fix P .20", "fix coh .20", "fix far .20", "T3 own .10 + fix all .10", "T3 own .20 + fix all .20"]
    return out


def ref_scores(w, hid, D20):
    """the current model(s) of the target refitted in the fold -> {name: scores of all tasks}"""
    t = w["target"]; out = {}
    if t == "olmo":
        r = S.final_fold(w, hid); out = {"cur final": r["final"], "cur without L": r["final without L"], "cur L": r["L"]}
        v = dict(w); v["Y"] = {m: {"0.20": w["Y"][m]["0.10"]} for m in NETS}; v["yt"] = {"0.20": w["yt"]["0.10"]}   # as labelings36.olmo_job
        r = S.final_fold(v, hid); out.update({"cur final .10": r["final"], "cur without L .10": r["final without L"], "cur L .10": r["L"]})
    elif t == "qwen":
        import qwen_model as QM
        for ver in ("0.20", "0.30"):
            y = w["yt"][ver]; Dv = np.flatnonzero((y >= 0) & ~hid)
            out["cur Qwen " + ver[1:]] = X.logit(QM.Model().fit(w["X3"][Dv], y[Dv].astype(float)).predict(w["X3"]))
    elif t == "deepseek":
        import main_model as MM
        X8 = w["X8"]; cols = lambda s: np.c_[X8[:, s], X8[:, MM.OFFSETS]]
        for nm, ver in (("ours", "ours"), (".20", "0.20"), (".30", "0.30")):
            if ver == "ours":
                sv, wv = w["ours"]
            else:
                yv = w["yt"][ver]; sv, wv = (yv == 1).astype(float), (yv >= 0).astype(float)
            Dv = np.flatnonzero((wv > 0) & ~hid)
            ms = [MM.fit_main(cols(s)[Dv], sv[Dv], wv[Dv]) for s in range(MM.OFFSETS)]
            out["cur DeepSeek " + nm] = X.logit(np.mean([m.predict_proba(cols(s))[:, 1] for s, m in enumerate(ms)], 0))
    return out


def fold(w, LZ, hid, pipes, seed, R=R_IN, keep_info=True):
    """hid: tasks hidden from every network -> ({pipeline: scores of all tasks}, {pipeline: chosen features / trace})"""
    c = w["c"]; t = w["target"]; src, cg = c["src"], c["cgrp"]; TR = ~hid; Mt, ht = w["W"][t]; n = len(src)
    want = set(pipes)
    for p in pipes:
        if " + " in p:
            want |= set(p.split(" + "))
    want |= {p[:-2] for p in list(want) if p.endswith(" z") and not p.startswith("cur ")}
    lab = w["lab"]; zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    inner = None; zo_c, zi_c = {}, {}

    def nets_of(k):
        return [t] if k == "own" else [m for m in NETS if m != t] if k == "oth" else list(NETS)

    zn_c = {}

    def znet(m, thr):
        if (m, thr) not in zn_c:
            zn_c[(m, thr)] = LZ[(m, thr)].z(TR[None])[:, 0]
        return zn_c[(m, thr)]

    def zouter(k, thr):
        if (k, thr) not in zo_c:
            zo_c[(k, thr)] = stouffer([znet(m, thr) for m in nets_of(k)])
        return zo_c[(k, thr)]

    def zinner(k, thr):
        nonlocal inner
        if inner is None:
            inner = inner_splits(w, TR, R, seed)
        if (k, thr) not in zi_c:
            Am = np.array([a for a, b in inner]); zi_c[(k, thr)] = stouffer([LZ[(m, thr)].z(Am) for m in nets_of(k)])
        return zi_c[(k, thr)]

    out, info = {}, {}
    if any(p.startswith("cur ") for p in want) or (t == "skywork" and "L3 .20" in want):
        out.update(ref_scores(w, hid, None))
    for p in sorted(want):
        if p in out or " + " in p or (p.endswith(" z") and p[:-2] in out):
            continue
        parts = p.split()
        if p == "srclen":
            y = w["yt"]["0.20"]; D = np.flatnonzero((y >= 0) & TR); f = c["names"].index("loglen")
            Z = np.c_[src, Mt[f]]; out[p] = X.lr(Z[D], y[D], C=1.0, it=1000).decision_function(Z)
        elif parts[0] == "fix":                         # a fixed part of the current Olmo model, sign from the other networks (.20 or .10)
            thr = {".20": "0.20", ".10": "0.10"}[parts[2]]; zo, no = zouter("oth", thr)
            out[p] = sum(wt * Mt[f] * (1.0 if zo[f] >= 0 else -1.0) for k, wt in (("P", 1.0), ("coh", 0.5), ("far", 0.5))
                         if parts[1] in (k, "all") for f in [c["fix"][k]])
        elif parts[0] == "R4":                          # continuous target: ridge on 1 - org_score_0.20 of every training task, all four networks
            from sklearn.linear_model import Ridge
            zo, no = zouter("all", "0.20"); top = P.top_list(np.abs(zo), ht & (no >= 2), cg, 50); Xs, Ys = [], []
            for j, m in enumerate(NETS):
                T = np.flatnonzero(TR & np.isfinite(w["soft"][m])); oh = np.zeros((len(T), 4), np.float32); oh[:, j] = 1
                Xs.append(np.c_[w["W"][m][0][top].T[T], oh]); Ys.append(w["soft"][m][T])
            oh = np.zeros((n, 4), np.float32); oh[:, NETS.index(t)] = 1
            rg = Ridge(alpha=float(parts[1])).fit(np.vstack(Xs), np.concatenate(Ys))
            out[p] = rg.predict(np.c_[Mt[top].T, oh]); info[p] = dict(top=top.tolist(), coef=rg.coef_[:len(top)].tolist())
        elif parts[0] in ("L3", "L4"):
            thr = {".20": "0.20", ".10": "0.10"}[parts[1]]; k = "oth" if parts[0] == "L3" else "all"
            zo, no = zouter(k, thr); top = P.top_list(np.abs(zo), ht & (no >= 2), cg, 50); rows = nets_of(k); Xs, Ys = [], []
            for j, m in enumerate(rows):
                y = lab_of(w, m, thr); T = np.flatnonzero((y >= 0) & TR); Z = w["W"][m][0][top].T[T]
                if k == "all":
                    oh = np.zeros((len(T), len(rows)), np.float32); oh[:, j] = OFFS; Z = np.c_[Z, oh]
                Xs.append(Z); Ys.append(y[T])
            F = Mt[top].T
            if k == "all":
                oh = np.zeros((n, len(rows)), np.float32); oh[:, rows.index(t)] = OFFS; F = np.c_[F, oh]
            out[p] = X.lr(np.vstack(Xs), np.concatenate(Ys)).decision_function(F); info[p] = dict(top=top.tolist())
        else:
            meth, k = parts[0], parts[1]; th2 = parts[2].split("c")           # '.10c20': lens on .10, held-out criterion on .20
            thr = {".20": "0.20", ".10": "0.10"}[th2[0]]; cthr = thr if len(th2) == 1 else "0.%s" % th2[1]
            zo, no = zouter(k, thr); nn = len(nets_of(k)); U = P.top_list(np.abs(zo), ht & (no >= min(2, nn)), cg, KPOOL)
            inner_pool = meth.endswith("i"); meth = meth.rstrip("i") if inner_pool else meth
            if inner_pool:        # 01.11 fix: pool and order from the inner 2/3 of every split, never from the held-out third
                zi, ni = zinner(k, thr); pools = [P.top_list(np.abs(zi[:, r]), ht & (ni[:, r] >= min(2, nn)), cg, KPOOL) for r in range(R)]
                cnt = np.zeros(len(zo)); mz = np.zeros(len(zo))
                for r, pr_ in enumerate(pools):
                    cnt[pr_] += 1; mz[pr_] += np.abs(zi[pr_, r])
                cand = np.flatnonzero(cnt > 0); cand = cand[np.lexsort((-mz[cand], -cnt[cand]))]; U = cand[:KPOOL]
            so = np.sign(zo[U]); so[so == 0] = 1
            if meth in ("T3", "T10"):
                Ssel, trace = list(range(int(meth[1:]))), []
            else:
                zi, ni = zinner(k, thr); blocks, wts = [], []
                for r, (A, B) in enumerate(inner):
                    Cr = set(pools[r].tolist()) if inner_pool else set(P.top_list(np.abs(zi[:, r]), ht & (ni[:, r] >= min(2, nn)), cg, KIN).tolist())
                    inC = np.isin(U, list(Cr)).astype(np.float32); sr = np.sign(zi[U, r]); sr[sr == 0] = 1
                    for m in nets_of(k):
                        pi, nj = pairs_of(lab_of(w, m, cthr), src, B)
                        if len(pi) == 0:
                            continue
                        Mm, hm = w["W"][m]; MU = Mm[U]
                        blocks.append((sr * inC * hm[U])[:, None] * (MU[:, pi] - MU[:, nj])); wts.append(np.full(len(pi), 1.0 / len(pi)))
                if not blocks:
                    Ssel, trace = [0, 1, 2], []
                else:
                    D = np.hstack(blocks).astype(np.float32); wc = np.concatenate(wts); wc /= wc.sum(); cr = Crit(D, wc)
                    Ssel, trace = {"A": m_andrey, "F": m_forward, "C": m_combo}[meth](cr, len(U))
                    if not Ssel:
                        Ssel = [0]
            out[p] = (so[Ssel, None] * Mt[U[Ssel]]).sum(0) / np.sqrt(len(Ssel))
            info[p] = dict(sel=[int(U[i]) for i in Ssel], sign=[int(so[i]) for i in Ssel], pool=U.tolist(),
                           trace=[{kk: ([int(U[i]) for i in vv] if isinstance(vv, list) else int(U[vv]) if kk == "add" else vv)
                                   for kk, vv in st.items()} for st in trace])
    for p in pipes:
        if p.endswith(" z") and p[:-2] in out:
            out[p] = zl(out[p[:-2]])
        if " + " in p:
            out[p] = sum(zl(out[q]) for q in p.split(" + "))
    res = {p: out[p].astype(np.float32) for p in pipes}
    return res, ({p: info[p] for p in pipes if p in info} if keep_info else {})


# ---------------- outer loops ----------------
CODE_V = __import__("hashlib").md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:10]   # version of this file, kept in the caches
CUT = ("C own .10", "C all .10", "C own .10c20", "C all .10c20")      # the slowest (pair search on the .10 pairs), weak on Olmo


def grid(t):
    """Olmo: the grid as run first (exp 37); the other networks (fixed before their first run): without the four C on .10 pairs, with
    the ridge on the continuous target"""
    return list(GRID) if t == "olmo" else [p for p in GRID if p not in CUT] + ["R4 10"]


def all_pipes(t):
    return list(dict.fromkeys(grid(t) + REFS[t] + sums_for(t)))


def blocks_of(w):
    y = w["yt"]["0.20"]; dup = w["c"]["dup"]
    return [int(b) for b in np.unique(dup[y >= 0])]


def cdir(out, w, mode):
    d = os.path.join(out, "cache", "%s_%s_%s" % (w["target"], w["version"], mode)); os.makedirs(d, exist_ok=True); return d


def loo_job(w, LZ, b, pipes, path):
    if os.path.exists(path):
        old = pickle.load(open(path, "rb"))
        miss = [p for p in pipes if p not in old[0]]
        if not miss:
            return
    else:
        old, miss = ({}, {}), pipes
    hid = w["c"]["dup"] == b; r, inf = fold(w, LZ, hid, miss, 37000 + b)
    old[0].update(r); old[1].update(inf); old[1]["_code_" + CODE_V] = sorted(miss)
    pickle.dump(old, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)


def run_loo(t, out, version="v2", n_jobs=6, pipes=None):
    t0 = time.time(); w = world(t, version); LZ = build_lenses(w); pipes = pipes or all_pipes(t); d = cdir(out, w, "loo")
    bl = blocks_of(w); print("%s %s: %d blocks, lenses %.0fs" % (t, version, len(bl), time.time() - t0), flush=True)
    Parallel(n_jobs=n_jobs, verbose=0)(delayed(loo_job)(w, LZ, b, pipes, os.path.join(d, "b%03d.pkl" % b)) for b in bl)
    print("loo done %.0fs" % (time.time() - t0), flush=True)


def loo_scores(w, d, pipes=None):
    """cached leave-one-block-out -> (names, full (pipes, tasks) with nan outside the labelled tasks), infos per block"""
    y = w["yt"]["0.20"]; dup = w["c"]["dup"]; bl = blocks_of(w); C = {b: pickle.load(open(os.path.join(d, "b%03d.pkl" % b), "rb")) for b in bl}
    names = pipes or [p for p in C[bl[0]][0] if all(p in C[b][0] for b in bl)]
    full = np.full((len(names), len(y)), np.nan)
    for i in np.flatnonzero(y >= 0):
        for j, p in enumerate(names):
            full[j, i] = C[int(dup[i])][0][p][i]
    return names, full, {b: C[b][1] for b in bl}


def thirds_job(w, LZ, i, sp, pipes, path):
    if os.path.exists(path):
        return
    H, Hb, D = sp; r, inf = fold(w, LZ, Hb, pipes, 38000 + i, keep_info=False)
    out = {p: v[H] for p, v in r.items()}; out["_code"] = CODE_V
    pickle.dump(out, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)


def splits_of(w, n_split):
    cs = dict(w["c"]); cs["y"] = w["yt"]["0.20"]; cs["lab"] = w["lab"]; return O.make_splits(cs, n_split)


def run_thirds(t, out, n_split=200, n_jobs=6, pipes=None, tag=""):
    t0 = time.time(); w = world(t); LZ = build_lenses(w); pipes = pipes or all_pipes(t); d = cdir(out, w, tag or "thirds_" + str(len(pipes)))
    sp = splits_of(w, n_split)
    Parallel(n_jobs=n_jobs)(delayed(thirds_job)(w, LZ, i, s, pipes, os.path.join(d, "s%03d.pkl" % i)) for i, s in enumerate(sp))
    json.dump(pipes, open(os.path.join(d, "pipes.json"), "w")); print("thirds done %.0fs" % (time.time() - t0), flush=True)


def null_job(w0, k, pipes, path, R):
    """one permutation: the whole leave-one-block-out with the null pipelines -> AUC and LL of each"""
    if os.path.exists(path):
        return
    w = permuted(w0, 900000 + k); LZ = build_lenses(w, thrs=tuple(sorted({"0.20"} | {"0.10" for p in pipes if ".10" in p})))
    y = w["yt"]["0.20"]; dup = w["c"]["dup"]; full = np.full((len(pipes), len(y)), np.nan)
    for b in blocks_of(w):
        r, _ = fold(w, LZ, dup == b, pipes, 37000 + b, R=R, keep_info=False)
        for i in np.flatnonzero((y >= 0) & (dup == b)):
            full[:, i] = [r[p][i] for p in pipes]
    A, LLg = L.metrics(full, y, w["c"]["src"])
    pickle.dump(dict(auc=A, ll=LLg, pipes=pipes, npos=int((y == 1).sum()), code=CODE_V, full=full.astype(np.float32)), open(path + ".tmp", "wb"))
    os.replace(path + ".tmp", path)


def run_null(t, out, n_perm=20, n_jobs=6, pipes=None, R=R_IN, tag="", start=0):
    t0 = time.time(); w = world(t); pipes = pipes or NULL_PIPES(t); d = cdir(out, w, "null" + ("_" + tag if tag else ""))
    json.dump(pipes, open(os.path.join(d, "pipes.json"), "w"))
    Parallel(n_jobs=n_jobs)(delayed(null_job)(w, k, pipes, os.path.join(d, "p%03d.pkl" % k), R) for k in range(start, n_perm))
    print("null done %.0fs" % (time.time() - t0), flush=True)


def NULL_PIPES(t):
    """the search's candidates: everything that does not use the current model or its parts chosen in exps 30-32"""
    return [p for p in grid(t) if p != "srclen"] + list(COMBOS)


# ---------------- the search chosen inside every fold ----------------
def meta_job(w, LZ, b, cands, Q, path):
    """outer block b: Q inner splits of its training tasks (1/3 held out); every candidate pipeline run on the inner 2/3 and scored on
    the held-out third (AUC, target .20) -> mean inner AUC of every candidate"""
    if os.path.exists(path):
        return
    c = w["c"]; hid = c["dup"] == b; y = w["yt"]["0.20"]; src = c["src"]; acc = np.zeros(len(cands)); nq = 0
    for q, (A, B) in enumerate(inner_splits(w, ~hid, Q, 39000 + b)):
        Bl = np.flatnonzero(B & (y >= 0))
        if not ((y[Bl] == 1).any() and (y[Bl] == 0).any()):
            continue
        r, _ = fold(w, LZ, hid | B, cands, 39500 + 31 * b + q, keep_info=False)
        acc += P.auc_src(np.vstack([r[p] for p in cands]), Bl, y[Bl], src[Bl]); nq += 1
    pickle.dump(dict(cands=cands, inner=(acc / max(nq, 1)).tolist(), nq=nq), open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)


def run_meta(t, out, Q=8, n_jobs=10, version="v2"):
    t0 = time.time(); w = world(t, version); LZ = build_lenses(w); cands = NULL_PIPES(t); d = cdir(out, w, "meta")
    Parallel(n_jobs=n_jobs)(delayed(meta_job)(w, LZ, b, cands, Q, os.path.join(d, "b%03d.pkl" % b)) for b in blocks_of(w))
    print("meta done %.0fs" % (time.time() - t0), flush=True)


# ---------------- single features (Andrey's table) ----------------
PP = (5, 10, 15, 20, 25, 30)


def screen_one(w, LZ, splits):
    """for every feature: mean AUC on the third over the splits, the sign read on the 2/3 (lens own .20 and all .20); and of the 30
    best of the 2/3 how many reach +N pp on the third (exp 32 format)"""
    t = w["target"]; c = w["c"]; y = w["yt"]["0.20"]; Mt, ht = w["W"][t]; src = c["src"]; G = LZ[(t, "0.20")]
    res = {}
    for k in ("own", "all"):
        acc = np.zeros(len(Mt)); top30 = np.zeros(len(PP))
        for H, Hb, D in splits:
            TR = ~Hb
            zs = [LZ[(m, "0.20")].z(TR[None])[:, 0] for m in ([t] if k == "own" else NETS)]; z, nn = stouffer(zs)
            sg = np.sign(z); sg[sg == 0] = 1; Hm = np.zeros(len(y), bool); Hm[H] = True
            aH = (G.z(Hm[None])[:, 0]); n1, n0 = (y[H] == 1).sum(), (y[H] == 0).sum()
            aH = 0.5 + aH * np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))                  # z back to AUC
            a = np.where(ht, 0.5 + sg * (aH - 0.5), 0.5); acc += a
            top = P.top_list(np.abs(z), ht & (nn >= (2 if k == "all" else 1)), c["cgrp"], 30)
            top30 += [(a[top] - 0.5 >= q / 100 - 1e-9).sum() for q in PP]
        res[k] = dict(mean_auc=acc / len(splits), top30=top30 / len(splits))
    return res


def screen_null(w0, k, splits):
    w = permuted(w0, 910000 + k); LZ = build_lenses(w, ("0.20",)); y = w["yt"]["0.20"]
    cs = dict(w["c"]); cs["y"] = y; cs["lab"] = w["lab"]; sp = O.make_splits(cs, len(splits))
    r = screen_one(w, LZ, sp); return {kk: dict(counts=[int((v["mean_auc"] - 0.5 >= q / 100 - 1e-9).sum()) for q in PP], top30=v["top30"].tolist(),
                                              best=float(np.max(v["mean_auc"]))) for kk, v in r.items()}


def run_screen(t, out, n_null=20, n_jobs=6, n_split=200):
    t0 = time.time(); w = world(t); LZ = build_lenses(w, ("0.20",)); sp = splits_of(w, n_split); c = w["c"]
    real = screen_one(w, LZ, sp); print("real %.0fs" % (time.time() - t0), flush=True)
    NL = Parallel(n_jobs=n_jobs)(delayed(screen_null)(w, k, sp) for k in range(n_null))
    print("null %.0fs" % (time.time() - t0), flush=True)
    y = w["yt"]["0.20"]; labd = np.flatnonzero(y >= 0)
    allauc = {m: np.where(w["W"][m][1], P.auc_src(w["W"][m][0], np.flatnonzero(lab_of(w, m, "0.20") >= 0),
                                                  lab_of(w, m, "0.20")[lab_of(w, m, "0.20") >= 0], c["src"][lab_of(w, m, "0.20") >= 0]), np.nan) for m in NETS}
    res = {"n_split": n_split, "n_null": n_null, "pp": PP, "lens": {}}
    for k in ("own", "all"):
        ma = real[k]["mean_auc"]; cnt = [int((ma - 0.5 >= q / 100 - 1e-9).sum()) for q in PP]
        nc = np.array([n[k]["counts"] for n in NL]); nt = np.array([n[k]["top30"] for n in NL]); nb = np.array([n[k]["best"] for n in NL])
        order = np.argsort(-ma)[:40]
        res["lens"][k] = dict(counts=cnt, null_med=np.median(nc, 0).tolist(), null_95=np.percentile(nc, 95, axis=0).tolist(),
                              p=[float((1 + (nc[:, j] >= cnt[j]).sum()) / (1 + len(nc))) for j in range(len(PP))],
                              top30=real[k]["top30"].tolist(), top30_null_med=np.median(nt, 0).tolist(),
                              top30_p=[float((1 + (nt[:, j] >= real[k]["top30"][j]).sum()) / (1 + len(nt))) for j in range(len(PP))],
                              best_null=[float(np.median(nb)), float(np.percentile(nb, 95))],
                              top=[dict(name=c["names"][i], third=float(ma[i]), **{m: float(allauc[m][i]) for m in NETS}) for i in order])
    res["mean_auc"] = {k: real[k]["mean_auc"].astype(np.float32).tolist() for k in real}
    json.dump(res, open(os.path.join(out, "screen_%s.json" % t), "w", encoding="utf-8"), ensure_ascii=False)
    print("screen saved %.0fs" % (time.time() - t0), flush=True)


# ---------------- all tasks (selection saw every label) ----------------
def run_full(t, out, pipes=None):
    w = world(t); LZ = build_lenses(w); pipes = pipes or [p for p in GRID if p[0] in "AFC"] + ["L4 .20", "R4 10"]
    r, inf = fold(w, LZ, np.zeros(len(w["c"]["src"]), bool), pipes, 37999)
    pickle.dump((r, inf), open(os.path.join(out, "full_%s.pkl" % t), "wb")); print("full saved", flush=True)


if __name__ == "__main__":
    a = sys.argv; cmd, t, out = a[1], a[2], a[3]; os.makedirs(out, exist_ok=True)
    if cmd == "screen":
        run_screen(t, out, int(a[4]) if len(a) > 4 else 20, int(a[5]) if len(a) > 5 else 6)
    elif cmd == "loo":
        run_loo(t, out, a[4] if len(a) > 4 else "v2", int(a[5]) if len(a) > 5 else 6, a[6].split(",") if len(a) > 6 else None)
    elif cmd == "thirds":
        run_thirds(t, out, int(a[4]) if len(a) > 4 else 200, int(a[5]) if len(a) > 5 else 6, a[6].split(",") if len(a) > 6 else None,
                   tag=a[7] if len(a) > 7 else "")
    elif cmd == "null":
        run_null(t, out, int(a[4]) if len(a) > 4 else 20, int(a[5]) if len(a) > 5 else 6, a[6].split(",") if len(a) > 6 else None,
                 tag=a[7] if len(a) > 7 else "", start=int(a[8]) if len(a) > 8 else 0)
    elif cmd == "meta":
        run_meta(t, out, int(a[4]) if len(a) > 4 else 8, int(a[5]) if len(a) > 5 else 10)
    elif cmd == "full":
        run_full(t, out)
