"""Exp 51, steps 3-5: features across reformulations, honest nested search on the organizers' labels.
build  per network: the step-2 tables (reform51 feat51.pkl) + manifest -> per row (task) aggregates over the variants of every
       token-robust column (filter51: rho(K=2048, K=8192) >= .7, T: columns not computed for variants):
         <c>|mean  mean over variants of the normal score (reference: the network's 209 tasks of the K=2048 prefix table, label-free)
         <c>|sd    sd over variants;  <c>|cn  content mean - null mean;  <c>|mx  max |variant - original|
       + perturbation scores from the same pass: tm_v1 (his v1null set, recomputed), tm_v2 (v2 set + four nulls), tm_all, frame / typos /
       distract hid and kl. Sanity: recomputed original vs the stored K=2048 table value.
       -> 51-reform-features/rows51.pkl
search pooled model (four networks; every column ranked within its network over the network's 49 official rows, label-free, -> normal
       scores; tm = -p47_tm_k2048 always an input in track "tm", absent in track "notm").
       Outer leave-one-problem-out (23 problems, 43 decisive rows); inside, on the training rows only: grouped (by problem) stratified
       4-fold x 3 repeats; every recipe is re-run on each inner training part (screen included), scored on its validation part; the recipe
       with the best mean inner AUC (ties within .005 -> fewer terms) is refitted on all outer training rows; a held-out row gets the
       percentile of its score among all rows of its network. Recipes:
         T0 tm alone | S1 S2 S3 S5 tm + signed z-sum of the top m of the pair screen (AUC of tm + s x_j on the training part) |
         P  tm + best pair of the top 10 | G greedy adding from the top 20 while the training AUC grows >= .01 (<= 4 terms) |
         L3 L5 L8 logistic regression (C .3, balanced) on tm + top k | GB5 GB10 depth-2 boosting (50 trees, lr .1) on tm + top k |
         RF10 random forest (depth 3, 100 trees, leaf 3) on tm + top k |
         SHAP screen: depth-2 boosting on tm + the top 40 univariate columns of the training part, exact interventional Shapley values
         per tree (training part as background), columns ranked by mean |phi| -> H3 (tm + signed sum of top 3), HL5 (LR top 5), HG5 (GB top 5).
       Null: labels permuted within network, the whole outer pipeline re-run (n_perm); p = (#null >= observed + 1) / (n + 1).
usage: search51.py build | search51.py search [n_perm] [jobs] | search51.py fixed"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, pickle, time, warnings, itertools, math
import numpy as np
from scipy.stats import rankdata, norm, spearmanr
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S
import off49 as O

EXP = os.path.join(S.ROOT, "experiments", "geometry", "51-reform-features")
WORK = r"A:\Datasets\AIMO\reform51"
NETS = O.NETS
SEED = 51
AGG = ("mean", "sd", "cn", "mx")


# ======================= build =======================
def build():
    import aimo_final as A
    filt = json.load(open(os.path.join(EXP, "filter51.json")))
    rows = O.official_rows(); out = dict(rows=rows, cols={}, X={}, sanity={})
    pert = {n: O.read_pert(n) for n in NETS}
    feats = {}
    for net in NETS:
        W = os.path.join(WORK, net); man = {json.loads(l)["task"]: json.loads(l) for l in open(os.path.join(W, "manifest.jsonl"))}
        F = pickle.load(open(os.path.join(W, "feat51.pkl"), "rb")); pos = {t: i for i, t in enumerate(F["ids"])}
        ref, _ = S.load(net, 2048)
        keep = [c for c, r in filt["nets"][net]["rho8192"].items() if r >= 0.7 and not c.startswith("T: ") and c in F["raw"] and c in ref]
        ix = O.IX[net]; tasks = sorted(man)
        d = {}
        san = []
        for c in keep:
            rv = np.sort(ref[c][np.isfinite(ref[c])]); vals = F["raw"][c]
            nz = lambda v: float(np.nan_to_num(A.nsc(rv, np.array([v]))[0])) if np.isfinite(v) else np.nan
            o_tab, o_new = [], []
            for t in tasks:
                vs = man[t]["variants"]; z = {v["name"]: nz(vals[pos[v["trace"]]]) for v in vs}; zo = z.pop("orig")
                arr = np.array([z[k] for k in z]); cont = np.array([z[k] for k in z if not k.startswith("null")])
                nul = np.array([z[k] for k in z if k.startswith("null")])
                ok = np.isfinite(arr)
                d.setdefault(c + "|mean", {})[t] = float(np.nanmean(arr)) if ok.sum() >= 3 else np.nan
                d.setdefault(c + "|sd", {})[t] = float(np.nanstd(arr)) if ok.sum() >= 3 else np.nan
                d.setdefault(c + "|cn", {})[t] = float(np.nanmean(cont) - np.nanmean(nul)) if np.isfinite(cont).sum() and np.isfinite(nul).sum() else np.nan
                d.setdefault(c + "|mx", {})[t] = float(np.nanmax(np.abs(arr - zo))) if np.isfinite(zo) and ok.any() else np.nan
                o_tab.append(ref[c][ix[t]]); o_new.append(vals[pos[man[t]["variants"][0]["trace"]]])
            a, b = np.array(o_tab, float), np.array(o_new, float); m = np.isfinite(a) & np.isfinite(b)
            sd = np.nanstd(ref[c]) + 1e-12
            san.append((c, float(np.median(np.abs(a[m] - b[m]) / sd)) if m.any() else np.nan,
                        float(spearmanr(a[m], b[m]).correlation) if m.sum() >= 5 and len(np.unique(a[m])) > 1 else np.nan, int(m.sum()), len(tasks)))
        # perturbation-score columns
        for t in tasks:
            r = man[t]; st = r["stats"]
            for k in ("tm_v1", "tm_v2", "tm_v2own", "tm_all"):
                d.setdefault("pert|" + k, {})[t] = -r[k]                      # higher = nonrobust, as tm
            for fam in ("frame", "typos", "distract", "rephrase", "rename", "null"):
                ss = [s for n, s in st.items() if (n.startswith(fam) or (fam == "null" and n.startswith("null"))) and "kl" in s]
                for m_ in ("hid", "kl"):
                    d.setdefault("pert|%s_%s" % (fam, m_), {})[t] = float(np.mean([s[m_] for s in ss])) if ss else np.nan
            d.setdefault("pert|tm_stored2048", {})[t] = -pert[net]["p47_tm_k2048"][ix[t]]
        feats[net] = d
        dd = np.array([x[1] for x in san], float); rr = np.array([x[2] for x in san], float)
        out["sanity"][net] = dict(columns=len(keep), med_rel_diff=float(np.nanmedian(dd)), share_within_05sd=float(np.nanmean(dd <= 0.05)),
                                  share_within_25sd=float(np.nanmean(dd <= 0.25)), med_spearman=float(np.nanmedian(rr)),
                                  worst=[x[0] for x in sorted(san, key=lambda x: -np.nan_to_num(x[1], nan=9))[:10]],
                                  prompt_same=float(np.mean([man[t]["prompt_same"] for t in tasks])),
                                  tm_v1_vs_stored=float(spearmanr([man[t]["tm_v1"] for t in tasks], [pert[net]["p47_tm_k2048"][ix[t]] for t in tasks]).correlation),
                                  tm_v1_absdiff=float(np.median([abs(man[t]["tm_v1"] - pert[net]["p47_tm_k2048"][ix[t]]) for t in tasks])),
                                  n_variants=float(np.mean([len(man[t]["variants"]) - 1 for t in tasks])))
        print(net, out["sanity"][net], flush=True)
    names = sorted(set.intersection(*[set(feats[n]) for n in NETS]))
    out["names"] = names; out["feats"] = feats
    pickle.dump(out, open(os.path.join(EXP, "rows51.pkl"), "wb"))
    print("columns shared by the four networks:", len(names))


# ======================= matrices =======================
def matrices():
    """rows (49), y (strict coding; -1 grey), net, prob, X (normal scores of the within-network rank over the 49 rows), names, tm"""
    D = pickle.load(open(os.path.join(EXP, "rows51.pkl"), "rb")); rows = D["rows"]; R = O.Rows(rows)
    y = np.array([r["raw"] for r in rows]); net = R.net; prob = R.prob
    cols, names = [], []
    for c in D["names"]:
        v = np.array([D["feats"][r["net"]][c].get(r["task"], np.nan) for r in rows], float)
        if np.isfinite(v).mean() < 0.7:
            continue
        z = np.zeros(len(v)); ok = True
        for g in range(4):
            k = np.flatnonzero((net == g) & np.isfinite(v))
            if len(np.unique(v[k])) < 4:
                ok = False; break
            z[k] = norm.ppf((rankdata(v[k]) - 0.5) / len(k))
        if ok:
            cols.append(z); names.append(c)
    X = np.column_stack(cols)
    tm = X[:, names.index("pert|tm_stored2048")]
    return dict(X=X, names=names, y=y, net=net, prob=prob, tm=tm, rows=rows)


# ======================= recipes =======================
def auc_cols(Z, y):
    R = rankdata(Z, axis=0); n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return (R[y == 1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc1(s, y):
    return float(auc_cols(np.asarray(s, float)[:, None], y)[0])


def lr(C=0.3):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000)


def gb():
    from sklearn.ensemble import GradientBoostingClassifier
    return GradientBoostingClassifier(max_depth=2, n_estimators=50, learning_rate=0.1, subsample=1.0, random_state=0)


def rf():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_leaf=3, class_weight="balanced", random_state=0)


def tree_shap(model, Xe, Xb):
    """exact interventional Shapley values of a GradientBoostingClassifier (log-odds), tree by tree over the features of the tree"""
    phi = np.zeros(Xe.shape); ne, nb = len(Xe), len(Xb)
    for est in model.estimators_[:, 0]:
        f = est.tree_.feature; F = np.unique(f[f >= 0]); m = len(F)
        if m == 0:
            continue
        base = np.repeat(Xb[None], ne, 0).reshape(ne * nb, -1)
        vals = {}
        for mask in range(2 ** m):
            Z = base.copy()
            for i in range(m):
                if mask >> i & 1:
                    Z[:, F[i]] = np.repeat(Xe[:, F[i]], nb)
            vals[mask] = est.predict(Z).reshape(ne, nb).mean(1)
        for i in range(m):
            for mask in range(2 ** m):
                if mask >> i & 1:
                    continue
                s = bin(mask).count("1"); w = math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m)
                phi[:, F[i]] += w * (vals[mask | 1 << i] - vals[mask])
    return phi * model.learning_rate


class Recipe:
    """a recipe: fit(X, tm, y, tr) -> scorer(X, tm) -> scores; nterm for the tie rule"""
    def __init__(self, name, use_tm):
        self.name, self.use_tm = name, use_tm

    def fit(self, X, tm, y, tr):
        n = self.name; yt = y[tr]; Xt = X[tr]; tmt = tm[tr] if self.use_tm else None
        sg = np.sign(auc_cols(Xt, yt) - 0.5); sg[sg == 0] = 1
        if self.use_tm:
            scr = auc_cols(tmt[:, None] + Xt * sg, yt)              # pair screen with tm (in-sample on the training part)
        else:
            scr = np.abs(auc_cols(Xt, yt) - 0.5) + 0.5
        order = np.argsort(-scr)
        base = (lambda X_, tm_: tm_) if self.use_tm else (lambda X_, tm_: np.zeros(len(X_)))
        if n == "T0":
            self.terms = []; return lambda X_, tm_: tm_.copy()
        if n[0] == "S":
            c = order[:int(n[1:])]; self.terms = list(c); s = sg[c]
            return lambda X_, tm_: base(X_, tm_) + X_[:, c] @ s
        if n == "P":
            top = order[:10]; best, bp = -1, None
            for a, b in itertools.combinations(top, 2):
                v = auc1(base(Xt, tmt) + Xt[:, a] * sg[a] + Xt[:, b] * sg[b], yt)
                if v > best:
                    best, bp = v, [a, b]
            c = np.array(bp); s = sg[c]; self.terms = list(c)
            return lambda X_, tm_: base(X_, tm_) + X_[:, c] @ s
        if n == "G":
            core = [] if self.use_tm else [order[0]]; cur = auc1(base(Xt, tmt) + (Xt[:, core] @ sg[core] if core else 0), yt)
            while len(core) < 4:
                best, bj = cur, None
                for j in order[:20]:
                    if j in core:
                        continue
                    v = auc1(base(Xt, tmt) + Xt[:, core + [j]] @ sg[core + [j]], yt)
                    if v > best:
                        best, bj = v, j
                if bj is None or best - cur < 0.01:
                    break
                core.append(bj); cur = best
            c = np.array(core, int); s = sg[c]; self.terms = list(c)
            return lambda X_, tm_: base(X_, tm_) + (X_[:, c] @ s if len(c) else 0)
        if n[0] == "H":                                             # SHAP screen
            pre = np.argsort(-(np.abs(auc_cols(Xt, yt) - 0.5)))[:40]
            M = np.c_[tmt, Xt[:, pre]] if self.use_tm else Xt[:, pre]
            g = gb().fit(M, yt); ph = np.abs(tree_shap(g, M, M)).mean(0)
            ph = ph[1:] if self.use_tm else ph
            order = pre[np.argsort(-ph)]; n = {"H3": "S3", "HL5": "L5", "HG5": "GB5"}[n]
            if n == "S3":
                c = order[:3]; s = sg[c]; self.terms = list(c)
                return lambda X_, tm_: base(X_, tm_) + X_[:, c] @ s
        k = int("".join(ch for ch in n if ch.isdigit())); c = order[:k]; self.terms = list(c)
        M = (lambda X_, tm_: np.c_[tm_, X_[:, c]]) if self.use_tm else (lambda X_, tm_: X_[:, c])
        mdl = (lr() if n[0] == "L" else gb() if n.startswith("GB") else rf()).fit(M(Xt, tmt), yt)
        if n[0] == "L":
            return lambda X_, tm_: mdl.decision_function(M(X_, tm_))
        return lambda X_, tm_: mdl.predict_proba(M(X_, tm_))[:, 1]


RECIPES = ("T0", "S1", "S2", "S3", "S5", "P", "G", "L3", "L5", "L8", "GB5", "GB10", "RF10", "H3", "HL5", "HG5")
NTERM = {"T0": 0, "S1": 1, "S2": 2, "S3": 3, "S5": 5, "P": 2, "G": 3, "L3": 3, "L5": 5, "L8": 8, "GB5": 5, "GB10": 10, "RF10": 10,
         "H3": 3, "HL5": 5, "HG5": 5}


def splits(prob, y, idx, rng, nrep=3, nfold=4):
    """grouped (problem) stratified folds over rows idx: [(train rows, val rows)]"""
    out = []; P = np.unique(prob[idx])
    npos = {p: int((y[idx][prob[idx] == p] == 1).sum()) for p in P}
    for _ in range(nrep):
        pp = list(P); rng.shuffle(pp); pp.sort(key=lambda p: -npos[p]); f = np.zeros(nfold, int); fn = np.zeros(nfold, int); asg = {}
        for p in pp:
            k = int(np.lexsort((f, fn))[0]) if npos[p] else int(np.argmin(f)); asg[p] = k; f[k] += (prob[idx] == p).sum(); fn[k] += npos[p]
        for k in range(nfold):
            va = np.array([i for i in idx if asg[prob[i]] == k]); tr = np.array([i for i in idx if asg[prob[i]] != k])
            if (y[va] == 1).any() and (y[va] == 0).any() and (y[tr] == 1).sum() >= 2:
                out.append((tr, va))
    return out


def choose(X, tm, y, prob, tr, rng, use_tm, recipes=RECIPES):
    F = splits(prob, y, tr, rng); cv = {}
    for r in recipes:
        if r == "T0" and not use_tm:
            continue
        a = []
        for t_, v_ in F:
            try:
                a.append(auc1(Recipe(r, use_tm).fit(X, tm, y, t_)(X[v_], tm[v_]), y[v_]))
            except Exception:
                a.append(0.5)
        cv[r] = float(np.mean(a))
    top = max(cv.values()); pick = min([r for r in cv if cv[r] >= top - 0.005], key=lambda r: (NTERM[r], -cv[r]))
    return pick, cv


DUP_TM = ("pert|tm_stored2048", "pert|tm_v1", "pert|tm_all")


def pool(D, use_tm):
    """track tm: every column except copies of tm (tm_v2 stays, as a candidate stronger tm); track notm: no perturbation column"""
    return np.array([j for j, c in enumerate(D["names"]) if (c not in DUP_TM if use_tm else not c.startswith("pert|"))])


def outer(D, y, use_tm, seed, recipes=RECIPES, track_terms=False):
    cols = pool(D, use_tm); names = [D["names"][j] for j in cols]
    X, tm, net, prob = D["X"][:, cols], D["tm"], D["net"], D["prob"]; rng = np.random.default_rng(seed)
    dec = np.flatnonzero(y >= 0); oof = np.full(len(y), np.nan); picks = []; terms = []
    for p in np.unique(prob[dec]):
        te = dec[prob[dec] == p]; tr = dec[prob[dec] != p]
        pick, cv = choose(X, tm, y, prob, tr, rng, use_tm, recipes)
        rc = Recipe(pick, use_tm); f = rc.fit(X, tm, y, tr); s = f(X, tm)
        for i in te:
            k = net == net[i]; oof[i] = (rankdata(s[k])[np.flatnonzero(k).tolist().index(i)] - 0.5) / k.sum()
        picks.append(pick); terms.append([names[j] for j in rc.terms])
    return oof, picks, terms


def perm_job(a):
    D, track, b, recipes = a
    rng = np.random.default_rng(1000 + b); y = D["y"].copy()
    for g in range(4):
        k = np.flatnonzero((D["net"] == g) & (y >= 0)); y[k] = y[k][rng.permutation(len(k))]
    oof, _, _ = outer(D, y, track == "tm", SEED + b, recipes)
    return track, b, O.evaluate(oof, y, D["net"])["pooled_auc"]


def search(n_perm=30, jobs=10, only=None):
    from multiprocessing import Pool
    n_perm, jobs = int(n_perm), int(jobs); D = matrices(); y = D["y"]; t0 = time.time()
    print("matrix: %d rows x %d columns (decisive %d, nonrobust %d)" % (D["X"].shape[0], D["X"].shape[1], (y >= 0).sum(), (y == 1).sum()), flush=True)
    res = {"n_columns": D["X"].shape[1], "tracks": {}}
    tracks = [("tm", True), ("notm", False)] if not only else [(only, only == "tm")]
    for name, use_tm in tracks:
        oof, picks, terms = outer(D, y, use_tm, SEED)
        ev = O.evaluate(oof, y, D["net"])
        res["tracks"][name] = dict(eval=ev, picks=picks, terms=terms, oof=oof.tolist())
        from collections import Counter
        print("%s: outer AUC %.3f per net %s acc_half %.3f | picks %s | %.0fs" % (name, ev["pooled_auc"], {k: round(v, 2) for k, v in ev["per_net"].items()},
              ev["acc_half"], dict(Counter(picks)), time.time() - t0), flush=True)
        cnt = Counter(t for ts in terms for t in ts); print("   frequent terms:", cnt.most_common(8), flush=True)
        res["tracks"][name]["term_counts"] = cnt.most_common(30)
    json.dump(res, open(os.path.join(EXP, "search51_obs.json"), "w"), indent=1, default=float)
    jobs_ = [(D, name, b, RECIPES) for name, _ in tracks for b in range(n_perm)]
    nulls = {name: [] for name, _ in tracks}
    with Pool(jobs) as pool:
        for k, (tr, b, a) in enumerate(pool.imap_unordered(perm_job, jobs_)):
            nulls[tr].append(a)
            if (k + 1) % 10 == 0:
                print("  null %d/%d %.0fs" % (k + 1, len(jobs_), time.time() - t0), flush=True)
    for name, _ in tracks:
        nl = np.array(nulls[name]); obs = res["tracks"][name]["eval"]["pooled_auc"]
        res["tracks"][name]["null"] = dict(mean=float(nl.mean()), sd=float(nl.std()), q95=float(np.quantile(nl, 0.95)), n=len(nl),
                                           p=float(((nl >= obs).sum() + 1) / (len(nl) + 1)), values=nl.tolist())
        print("%s: observed %.3f null %.3f +- %.3f (95%% %.3f) p %.3f" % (name, obs, nl.mean(), nl.std(), np.quantile(nl, 0.95),
                                                                       res["tracks"][name]["null"]["p"]), flush=True)
    json.dump(res, open(os.path.join(EXP, "search51.json"), "w"), indent=1, default=float)
    print("done %.0fs" % (time.time() - t0))


# ======================= fixed scores =======================
def fixed():
    """fixed candidates (no selection): tm variants, our K=2048 / prefix scores; AUC, permutation p, bootstrap difference to tm"""
    D = matrices(); y = D["y"]; net = D["net"]; prob = D["prob"]; nm = D["names"]; rng = np.random.default_rng(SEED)
    raw, _ = O.load_scores(); R = O.Rows(D["rows"])
    def rank_net(v):
        z = np.full(len(v), np.nan)
        for g in range(4):
            k = np.flatnonzero((net == g) & np.isfinite(v)); z[k] = norm.ppf((rankdata(v[k]) - 0.5) / len(k))
        return np.nan_to_num(z)
    c = {k: D["X"][:, nm.index(k)] for k in nm if k.startswith("pert|")}
    c["prefix8192 (exp46 pkl)"] = rank_net(R.values(raw["c2_k8192"])); c["exp41"] = rank_net(R.values(raw["c1_exp41"]))
    c["tm + prefix8192"] = c["pert|tm_stored2048"] + c["prefix8192 (exp46 pkl)"]
    c["tm_v2 + prefix8192"] = c["pert|tm_v2"] + c["prefix8192 (exp46 pkl)"]
    c["tm + tm_v2"] = c["pert|tm_stored2048"] + c["pert|tm_v2"]
    pert = {n: O.read_pert(n) for n in NETS}                                  # exp 49 form: z over the 209 tasks, nan-mean
    zz = {n: np.nanmean(np.vstack([O.nz(raw["c2_k8192"][n]), O.nz(-pert[n]["p47_tm_k2048"])]), 0) for n in NETS}
    c["tm + prefix8192 (exp49 form)"] = np.nan_to_num(R.values({n: O.pr(zz[n]) for n in NETS}), nan=0.5)
    c["tm (exp49 form)"] = np.nan_to_num(R.values({n: O.pr(-pert[n]["p47_tm_k2048"]) for n in NETS}), nan=0.5)
    dec = y >= 0; out = {}
    tm = c["pert|tm_stored2048"]
    for k, v in c.items():
        a = O.auc(v[dec], y[dec]); nl = []
        for b in range(2000):
            yy = y.copy()
            for g in range(4):
                kk = np.flatnonzero((net == g) & dec); yy[kk] = yy[kk][rng.permutation(len(kk))]
            nl.append(O.auc(v[dec], yy[dec]))
        P = np.unique(prob[dec]); dif = []
        for b in range(2000):
            pp = rng.choice(P, len(P)); ii = np.concatenate([np.flatnonzero(dec & (prob == p)) for p in pp])
            if (y[ii] == 1).any() and (y[ii] == 0).any():
                dif.append(O.auc(v[ii], y[ii]) - O.auc(tm[ii], y[ii]))
        ev = O.evaluate(v, y, net)
        out[k] = dict(auc=a, p=float((np.sum(np.array(nl) >= a) + 1) / 2001), per_net=ev["per_net"], acc_half=ev["acc_half"],
                      diff_tm=float(np.mean(dif)), diff_ci=[float(np.quantile(dif, .025)), float(np.quantile(dif, .975))])
    json.dump(out, open(os.path.join(EXP, "fixed51.json"), "w"), indent=1, default=float)
    for k, r in sorted(out.items(), key=lambda x: -x[1]["auc"]):
        print("%-28s AUC %.3f p %.4f | %s | acc_half %.2f | - tm %+.3f [%+.2f; %+.2f]" % (k, r["auc"], r["p"],
              " ".join("%.2f" % r["per_net"][n] for n in NETS), r["acc_half"], r["diff_tm"], *r["diff_ci"]))


def compare():
    """outer (out-of-fold) scores of the search vs tm and tm + prefix8192 (exp 49 form): bootstrap over problems"""
    D = matrices(); y = D["y"]; prob = D["prob"]; dec = y >= 0; rng = np.random.default_rng(SEED)
    res = json.load(open(os.path.join(EXP, "search51.json"))); raw, _ = O.load_scores(); R = O.Rows(D["rows"])
    pert = {n: O.read_pert(n) for n in NETS}
    zz = {n: np.nanmean(np.vstack([O.nz(raw["c2_k8192"][n]), O.nz(-pert[n]["p47_tm_k2048"])]), 0) for n in NETS}
    refs = {"tm": np.nan_to_num(R.values({n: O.pr(-pert[n]["p47_tm_k2048"]) for n in NETS}), nan=0.5),
            "tm+prefix8192": np.nan_to_num(R.values({n: O.pr(zz[n]) for n in NETS}), nan=0.5)}
    out = {}
    for tr, r in res["tracks"].items():
        s = np.array(r["oof"], float); P = np.unique(prob[dec])
        for k, v in refs.items():
            d = []
            for b in range(4000):
                pp = rng.choice(P, len(P)); ii = np.concatenate([np.flatnonzero(dec & (prob == p)) for p in pp])
                if (y[ii] == 1).any() and (y[ii] == 0).any():
                    d.append(O.auc(s[ii], y[ii]) - O.auc(v[ii], y[ii]))
            d = np.array(d); out["%s - %s" % (tr, k)] = dict(obs=O.auc(s[dec], y[dec]) - O.auc(v[dec], y[dec]), mean=float(d.mean()),
                                                         ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], p_win=float((d > 0).mean()))
            print("%-26s %+.3f [%+.3f; %+.3f] P(win) %.2f" % ("%s - %s" % (tr, k), out["%s - %s" % (tr, k)]["obs"], *out["%s - %s" % (tr, k)]["ci"],
                                                             out["%s - %s" % (tr, k)]["p_win"]))
    json.dump(out, open(os.path.join(EXP, "compare51.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"build": build, "search": search, "fixed": fixed, "compare": compare}[a[0]](*a[1:])
