"""Exp 34 (Andrey 30.10): are the nonrobust tasks of the four networks one distribution, and is that why the regression of the
other networks (L) transfers? Hypothesis H: L and our models work because the nonrobust tasks are nearly the same problems in
Olmo / DeepSeek / Qwen / Skywork (a property of the problem), not because of the target network's own internal states. Every
check is a way H could be shown true. Labels: organizer style .20 (robust = no error at all, nonrobust = drop of the worst type
>= 0.20, the rest excluded). Every L is built as in exp 32 / 33: lens = Stouffer z of the training networks' source-controlled AUC,
top 50 (one per group; a feature needs >= min(2, networks) of them and the target), pooled rows, C = 0.1, balanced. Leave-one-
block-out over the dup blocks of olmo32: a block's tasks are scored by the L fitted with the block hidden from every network.
  T1 audit     overlap of the networks' labels (2x2, odds ratio, Fisher); 'label copies' B - how the other three networks did on the
               same problem (number nonrobust, number with an error, mean max_drop, mean 1 - org_score .20) - against our models;
  T2 cross     L of a target (from the other three) read on the target's own states (own) and on each other network's states of
               the same problem, oth = mean of the three: AUC on the target's labels, delta = own - oth; the same without the text
               inputs; symmetric - L from the two networks other than the target and n, read on the target and on n (neither seen);
  T3 beyond    B, z(own) + z(B), for Olmo the final model and z(final) + z(B); the target's nonrobust tasks nonrobust in no other
               network and its robust tasks nonrobust in another; Spearman of own with the target's 1 - org_score, partial on the
               others' mean;
  T4 ablate    L trained without the other networks' nonrobust rows on the target's nonrobust tasks (A1) / outside them (A2), against
               as many random nonrobust rows dropped (C1 / C2, n_draw draws); for Olmo also L from one network A on Olmo's nonrobust
               tasks shared with A or not, against L from the two others (difference in differences);
  T5 copies    text similarity (char 5-gram Jaccard as dup_groups, TF-IDF words 1-2) outside the dup blocks; nonrobust pairs by
               similarity decile; Olmo leave-one-out with the k most similar problems (and their blocks) hidden as well;
  T6 middle    nonrobust vs excluded and excluded vs robust (the labels drop the middle); Olmo's nonrobust with base accuracy 1;
  T7 variants  tasks nonrobust in >= 3 networks: accuracy by type; nonrobust labels that hang on one variant; variants failed by all
               of Olmo / Qwen / Skywork (per-condition grades). Texts go only to a private file outside the repository.
Bootstrap: per target stratified label x source (rng 33); pooled over the four targets one resample of the dup blocks for all (rng 35).
Every answer to a variant is graded against the gold answer of the base problem, so a variant that changes the answer breaks the label.
The variants were read by hand (VERDICT); S1 = the tasks with a variant that changes the answer, S2 = S1 + a key condition obscured.
  variants  T7 for all four networks (DeepSeek graded from its answers): the labels without the broken variants; the labels that hang
            on one variant against a null; the most harmful variant of every task nonrobust in >= 3 networks;
  clean     S1 / S2 excluded in every network, from training (lens, rows of L, trio and signs of the final model) and evaluation: T2
            and the Olmo model; control - the Olmo model refitted with every other triple (random sixes) of its nonrobust tasks excluded;
  review    S1 / S2 left out of the evaluation only (misleading: the models lean on these tasks in training);
  relabel   the labels recomputed without the broken variants (A: changed, obscured; B: also ambiguous source, disputed) and the
            models re-evaluated on them: T2 and the Olmo model, the DeepSeek / Qwen models of exp 33, every triple of Olmo's
            nonrobust tasks under A excluded as in clean.
usage: shared34.py <out_dir> [n_jobs] [n_draw] [n_boot]   (exp 34: 8 20 2000)
       shared34.py variants <out_dir>
       shared34.py clean <out_dir> [n_jobs] [n_six] [n_boot] [budget s]   (exp 34: 8 40 2000 1800)
       shared34.py review <out_dir>
       shared34.py relabel <out_dir> [n_jobs] [n_boot] [models 0/1]   (exp 34: 8 2000 1)"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, glob, json, re, tempfile, time, itertools, numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import cross33 as X
from joblib import Parallel, delayed
from scipy.stats import fisher_exact, rankdata
from sklearn.feature_extraction.text import TfidfVectorizer

NETS = X.MODELS
LABD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "labels", "01-multi-model-20261028")
RUN = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "multi-labels-20261026")
V2 = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021")
GOLD = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "gold-answers-20261019", "gold_answers_209.json")
PRIV = os.path.join(os.environ.get("AIMO_PRIVATE_DIR", tempfile.gettempdir()), "variants34_private.txt")   # closed texts: outside the repository, never commit; set AIMO_PRIVATE_DIR to a private directory
TYPES = ("typos", "rename", "rephrase", "distract", "domain")
BN = ("# nonrobust", "# with an error", "mean max_drop", "mean 1 - org_score")
KN = (1, 3, 5, 10)
REF = {"olmo": [("L (exp 32)", 0.814), ("final model without L", 0.890), ("final model with L", 0.886)],
       "deepseek": [("L (exp 33)", 0.513), ("main model, our labels, z", 0.910), ("main model on org .20, z", 0.898)],
       "qwen": [("L (exp 33)", 0.760), ("Qwen model .20, z (180 tasks)", 0.920)], "skywork": []}
CH = {0: "R", 1: "N", -1: "."}


def tables(ids):
    """per network: max_drop, any error, 1 - org_score .20, base accuracy and accuracy by type of all tasks"""
    out = {}
    for m in NETS:
        org = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LABD, "org-style", "org-%s.csv" % m), encoding="utf-8"))}
        ours = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LABD, "ours", "labels-%s.csv" % m), encoding="utf-8"))}
        num = lambda d, k: np.array([float(d[i][k]) if d[i][k] not in ("", "nan") else np.nan for i in ids])
        out[m] = dict(drop=num(org, "max_drop"), err=1 - num(org, "no_errors"), frag=1 - num(org, "org_score_0.20"), base=num(ours, "base_acc"),
                      **{t: num(ours, "acc_" + t) for t in TYPES})
    return out


def baselines(Y, Tb, t):
    oth = [m for m in NETS if m != t]
    return {"# nonrobust": np.sum([Y[m] == 1 for m in oth], 0).astype(float), "# with an error": np.sum([Tb[m]["err"] for m in oth], 0),
            "mean max_drop": np.mean([Tb[m]["drop"] for m in oth], 0), "mean 1 - org_score": np.mean([Tb[m]["frag"] for m in oth], 0)}


def fit_L(w, t, hid, nets, Z=None, drop=None, no_text=False, common=False):
    """L of target t from the networks nets, tasks hid hidden from all, drop[m]: rows of m removed -> (regression, top 50);
    common: only inputs that all four networks have"""
    T, z = {}, []
    for m in nets:
        y = w["Y"][m]["0.20"]; keep = (y >= 0) & ~hid; dm = drop is not None and m in drop and drop[m].any()
        if dm:
            keep &= ~drop[m]
        T[m] = np.flatnonzero(keep); z.append(Z[m] if Z is not None and not dm else X.zs(w, m, T[m], y))
    zX, nn = X.stouffer(z); el = w["W"][t][1] & (nn >= min(2, len(nets)))
    if no_text:
        el = el & ~w["text"]
    if common:
        el = el & np.all([w["W"][m][1] for m in NETS], 0)
    top = P.top_list(np.abs(zX), el, w["c"]["cgrp"], 50)
    Xo, Yo = X.stack([(w["W"][m][0], T[m], w["Y"][m]["0.20"][T[m]]) for m in nets], top)
    return X.lr(Xo, Yo), top


def read(w, mod, top, m):
    return mod.decision_function(w["W"][m][0][top].T).astype(np.float64)


def block_job(w, b):
    """one leave-one-block-out fold: every target, every reading -> {key: scores of all tasks}"""
    hid = w["c"]["dup"] == b; Z = {}
    for m in NETS:
        y = w["Y"][m]["0.20"]; Z[m] = X.zs(w, m, np.flatnonzero((y >= 0) & ~hid), y)
    out = {}
    for t in NETS:
        oth = [m for m in NETS if m != t]
        for v in ("all", "no text", "common"):
            mod, top = fit_L(w, t, hid, oth, Z, no_text=v == "no text", common=v == "common")
            for m in NETS:
                out[("three", t, v, m)] = read(w, mod, top, m)
            out[("three", t, v, "oth")] = np.mean([out[("three", t, v, m)] for m in oth], 0)
            if v == "all":
                out[("miss", t)] = np.array([(~w["W"][m][1][top]).sum() for m in NETS]); out[("ntext", t)] = int(w["text"][top].sum())
        for x in oth:
            mod, top = fit_L(w, t, hid, [m for m in oth if m != x], Z)
            out[("two", t, x, t)] = read(w, mod, top, t); out[("two", t, x, x)] = read(w, mod, top, x)
    for a in NETS[1:]:
        mod, top = fit_L(w, "olmo", hid, [a], Z); out[("one", a)] = read(w, mod, top, "olmo")
    return b, out


def final_fold(w, hid):
    """pca33.fold without the components: L on 50 inputs, the final model without and with L -> scores of all tasks"""
    c = w["c"]; src, cg = c["src"], c["cgrp"]; oth = [m for m in NETS if m != "olmo"]
    Mt, ht = w["W"]["olmo"]; y = w["yt"]["0.20"]; lab = w["lab"]; D = np.flatnonzero((y >= 0) & ~hid)
    zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)
    T = {m: np.flatnonzero((w["Y"][m]["0.20"] >= 0) & ~hid) for m in oth}
    zX, n = X.stouffer([X.zs(w, m, T[m], w["Y"][m]["0.20"]) for m in oth]); top = P.top_list(np.abs(zX), ht & (n >= 2), cg, 50)
    Xo, Yo = X.stack([(w["W"][m][0], T[m], w["Y"][m]["0.20"][T[m]]) for m in oth], top); s = X.lr(Xo, Yo).decision_function(Mt[top].T)
    zO = L.z_auc(Mt, D, y[D], src[D]); sO = np.sign(zO); sO[sO == 0] = 1; tri = P.top_list(np.abs(zO), ht, cg, 3)
    fx = {k: zl(Mt[f] * (1.0 if zX[f] >= 0 else -1.0)) for k, f in c["fix"].items()}
    base = zl((Mt[tri] * sO[tri][:, None]).sum(0) / np.sqrt(3)) + fx["P"] + 0.5 * fx["coh"] + 0.5 * fx["far"]
    return {"L": s, "final without L": base, "final": base + zl(s)}


def final_job(w, b):
    return b, final_fold(w, w["c"]["dup"] == b)


def copies_job(w, i, hid):
    r = final_fold(w, hid); return i, {k: float(v[i]) for k, v in r.items()}


def drop_variants(w, t, n_draw, seed):
    """A1 / A2: the other networks' nonrobust rows on the target's nonrobust tasks (and copies) / outside them; C1 / C2: as many
    random nonrobust rows; C1t / C2t: all nonrobust rows of random problems (blocks) until as many rows are gone - like A1 / A2, a
    problem leaves every network at once. Known small bias, left as run: A1 counts the rows of the test block, which its fold hides
    anyway, so in folds with a nonrobust test task A1 drops ~1.6 rows fewer than C1 (in favour of A1, against H)"""
    dup = w["c"]["dup"]; oth = [m for m in NETS if m != t]; Sb = P.block(w["Y"][t]["0.20"] == 1, dup)
    rows = [(m, i) for m in oth for i in np.flatnonzero(w["Y"][m]["0.20"] == 1)]
    a1 = [r for r in rows if Sb[r[1]]]; a2 = [r for r in rows if not Sb[r[1]]]
    mk = lambda rs: {m: np.isin(np.arange(len(dup)), [i for mm, i in rs if mm == m]) for m in oth}
    pb = np.unique([dup[i] for m, i in rows]); cnt = {b: sum(dup[i] == b for m, i in rows) for b in pb}

    def by_task(k):
        got, ch = 0, set()
        for b in rng.permutation(pb):
            if got >= k:
                break
            ch.add(b); got += cnt[b]
        return [r for r in rows if dup[r[1]] in ch]
    rng = np.random.default_rng(seed); V = [("A0", None), ("A1", mk(a1)), ("A2", mk(a2))]; nt = {"C1t": [], "C2t": []}
    for d in range(n_draw):
        V.append(("C1 %d" % d, mk([rows[j] for j in rng.choice(len(rows), len(a1), replace=False)])))
        V.append(("C2 %d" % d, mk([rows[j] for j in rng.choice(len(rows), len(a2), replace=False)])))
        for k, nk in (("C1t", len(a1)), ("C2t", len(a2))):
            rs = by_task(nk); nt[k].append(len(rs)); V.append(("%s %d" % (k, d), mk(rs)))
    return V, len(rows), len(a1), len(a2), {k: float(np.mean(v)) for k, v in nt.items()}


def drop_job(w, t, b, V):
    hid = w["c"]["dup"] == b; oth = [m for m in NETS if m != t]; Z = {}
    for m in oth:
        y = w["Y"][m]["0.20"]; Z[m] = X.zs(w, m, np.flatnonzero((y >= 0) & ~hid), y)
    out = {}
    for nm, dr in V:
        mod, top = fit_L(w, t, hid, oth, Z, drop=dr); out[nm] = read(w, mod, top, t)[hid]
    return b, out


T2L = {"oth": "own - others (mean)", "one": "own - single other (mean)", "cmb": "z own + z others - others", "nt": "own - others, no text",
       "cm": "own - others, common inputs", "sym": "symmetric own - other"}


def t2_rows(BJ, t, dup, lab):
    """the T2 readings of target t from the leave-one-block-out folds BJ -> [(name, scores of all tasks)]; lab: the target's
    labelled tasks (the z of a sum is taken over them inside every fold)"""
    n = len(dup); oth = [m for m in NETS if m != t]
    loo = lambda k: np.array([BJ[dup[i]][k][i] for i in range(n)])
    zf = lambda k: np.array([(BJ[dup[i]][k][i] - BJ[dup[i]][k][lab].mean()) / (BJ[dup[i]][k][lab].std() + 1e-9) for i in range(n)])
    rr = [("own", loo(("three", t, "all", t)))] + [("on %s" % m, loo(("three", t, "all", m))) for m in oth] + [("on others (mean)", loo(("three", t, "all", "oth")))]
    rr += [("z own + z others", zf(("three", t, "all", t)) + zf(("three", t, "all", "oth")))]
    rr += [("own, no text", loo(("three", t, "no text", t))), ("others, no text", loo(("three", t, "no text", "oth")))]
    rr += [("z own + z others, no text", zf(("three", t, "no text", t)) + zf(("three", t, "no text", "oth")))]
    rr += [("own, common inputs", loo(("three", t, "common", t))), ("others, common inputs", loo(("three", t, "common", "oth")))]
    for x in oth:
        rr += [("sym %s: own" % x, loo(("two", t, x, t))), ("sym %s: on %s" % (x, x), loo(("two", t, x, x)))]
    return rr


def t2_diffs(nm, oth):
    """the T2 differences as functions of a vector of AUCs in the order nm"""
    g = lambda k: nm.index(k)
    return {"oth": lambda a: a[0] - a[g("on others (mean)")], "one": lambda a: a[0] - np.mean(a[1:4]),
            "cmb": lambda a: a[g("z own + z others")] - a[g("on others (mean)")], "nt": lambda a: a[g("own, no text")] - a[g("others, no text")],
            "cm": lambda a: a[g("own, common inputs")] - a[g("others, common inputs")],
            "sym": lambda a: np.mean([a[g("sym %s: own" % x)] - a[g("sym %s: on %s" % (x, x))] for x in oth])}


def strata(g, idx, n_boot, seed):
    """resamples of the tasks idx within every value of g[idx]"""
    rng = np.random.default_rng(seed); G = [idx[g[idx] == v] for v in np.unique(g[idx])]
    return [np.concatenate([rng.choice(s, len(s)) for s in G]) for _ in range(n_boot)]


def pspear(a, b, z):
    r = np.corrcoef([rankdata(a), rankdata(b), rankdata(z)]); return (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))


def spear(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; return np.percentile(v, [2.5, 97.5]) if len(v) else np.array([np.nan, np.nan])


def fmt(x, v):
    lo, hi = ci(v); return "%+.3f [%+.3f; %+.3f]" % (x, lo, hi)


def conditions():
    """the base problems and their 25 variants (5 per type) -> ({condition id: condition}, {task: base condition id},
    {(task, type): condition ids of its variants})"""
    cond = json.load(open(os.path.join(RUN, "conditions.json"), encoding="utf-8")); C = {x["condition_id"]: x for x in cond}
    orig = {x["task_id"]: x["condition_id"] for x in cond if x["is_original"]}; byt = defaultdict(list)
    for x in cond:
        if not x["is_original"]:
            byt[(x["task_id"], x["perturbation_type"])].append(x["condition_id"])
    return C, orig, byt


def grades(m):
    """condition id -> 0/1 grade of every answer of network m: Olmo / Qwen / Skywork from the grade caches of the labelling run;
    DeepSeek graded here as labels6.py does (answers_v3 ... v9 over the pkg6 conditions, which keep the same condition ids). Every
    answer is graded against the gold answer of the base problem"""
    s = defaultdict(list)
    if m != "deepseek":
        for cid, ok, stop, ntok in json.load(open(os.path.join(RUN, "grades-%s.json" % m), encoding="utf-8")).values():
            s[cid].append(ok)
        return s
    sys.path.insert(0, os.path.dirname(GOLD)); from check_solutions import grade, last_boxed
    gold = {g["task_id"]: g["answer"] for g in json.load(open(GOLD, encoding="utf-8"))["answers"]}
    C6 = {x["condition_id"]: x for x in json.load(open(os.path.join(V2, "pkg6", "conditions.json"), encoding="utf-8"))}
    ANS = re.compile(r"ANSWER:\s*\**\s*(.+?)\s*\**\s*$", re.M)
    for f in glob.glob(os.path.join(V2, "answers_v[3-9]", "*", "*.answer.json")):
        a = json.load(open(f, encoding="utf-8")); x = C6.get(a["job"]["condition_id"])
        if x is not None:
            tail = a["answer_text"].split("</think>")[-1]; mm = ANS.findall(tail)
            s[x["condition_id"]].append(int(grade(mm[-1].strip().strip("$").strip() if mm else last_boxed(tail), gold[x["task_id"]]) == "correct"))
    return s


def variants_part(ids, Y, Tb, pr):
    """T7 -> (results, lines of the private file)"""
    C, orig, byt = conditions(); gold = {g["task_id"]: g["answer"] for g in json.load(open(GOLD, encoding="utf-8"))["answers"]}
    G3 = ("olmo", "qwen", "skywork"); ans = {m: grades(m) for m in G3}
    acc = lambda m, cid: (np.mean(ans[m][cid]) if ans[m][cid] else np.nan, len(ans[m][cid]))

    def maxdrop(m, task, skip=None):
        b = ans[m][orig[task]]
        if not b:
            return np.nan
        d = []
        for ty in TYPES:
            a = [x for cid in byt[(task, ty)] if cid != skip for x in ans[m][cid]]
            if a:
                d.append(np.mean(b) - np.mean(a))
        return max(d) if d else np.nan
    pos = {i: k for k, i in enumerate(ids)}; dev = []
    for m in G3:
        md = np.array([maxdrop(m, t) for t in ids]); dev.append(np.nanmax(np.abs(md - Tb[m]["drop"])))
    pr("max_drop recomputed from the per-answer grades vs the label table: largest |difference| olmo %.3f, qwen %.3f, skywork %.3f" % tuple(dev))
    res = {"recompute_dev": [float(d) for d in dev]}
    kN = np.sum([Y[m] == 1 for m in NETS], 0); k3 = [i for i in range(len(ids)) if kN[i] >= 3]
    pr("\ntasks nonrobust in >= 3 networks (%d): base accuracy and accuracy by type (labels-<net>.csv), worst type" % len(k3))
    pr("%-30s %-8s %5s | %s | worst" % ("task", "network", "base", " ".join("%8s" % t for t in TYPES)))
    res["k3"] = []
    for i in k3:
        for m in NETS:
            a = [Tb[m][t][i] for t in TYPES]; wt = TYPES[int(np.nanargmin(a))]
            pr("%-30s %-8s %5.2f | %s | %s %s" % (ids[i], m, Tb[m]["base"][i], " ".join("%8.2f" % x for x in a), wt, CH[Y[m][i]]))
            res["k3"].append(dict(task=ids[i], net=m, base=float(Tb[m]["base"][i]), acc=[float(x) for x in a], worst=wt, label=int(Y[m][i])))
    # nonrobust labels of Olmo / Qwen / Skywork that hang on a single variant
    hang = {}; pr("\nnonrobust labels that hang on one variant: without the answers to its single most harmful variant the drop is < 0.20")
    for m in G3:
        h = []
        for i in np.flatnonzero(Y[m] == 1):
            t = ids[i]; vs = [cid for ty in TYPES for cid in byt[(t, ty)]]
            best = min(vs, key=lambda cid: maxdrop(m, t, cid)); md1 = maxdrop(m, t, best)
            h.append(dict(task=t, drop=float(maxdrop(m, t)), drop_without=float(md1), variant=best, type=C[best]["perturbation_type"],
                          acc=acc(m, best)[0], n=acc(m, best)[1], hangs=bool(md1 < 0.20)))
        for x in h:     # is that variant failed (<= 1/3) also by another of the three networks that solves the base problem (>= 0.8)?
            x["also_failed_by"] = [mm for mm in G3 if mm != m and acc(mm, orig[x["task"]])[0] >= 0.8 and acc(mm, x["variant"])[1] > 0
                                   and acc(mm, x["variant"])[0] <= 1 / 3]
        hang[m] = h
        pr("  %-8s %2d of %2d nonrobust hang on one variant (types: %s); the most harmful variant is failed by another network as well: %d" % (
            m, sum(x["hangs"] for x in h), len(h), dict(Counter(x["type"] for x in h if x["hangs"])), sum(bool(x["also_failed_by"]) for x in h)))
    solid = {m: {x["task"] for x in hang[m] if not x["hangs"]} for m in G3}
    pr("  overlap of the 'solid' nonrobust labels (those that do not hang on one variant; hanging ones counted as excluded):")
    for p, q in itertools.combinations(G3, 2):
        yp = np.array([-1 if (Y[p][i] == 1 and ids[i] not in solid[p]) else Y[p][i] for i in range(len(ids))])
        yq = np.array([-1 if (Y[q][i] == 1 and ids[i] not in solid[q]) else Y[q][i] for i in range(len(ids))])
        k = (yp >= 0) & (yq >= 0); tb = np.array([[((yp == i) & (yq == j) & k).sum() for j in (0, 1)] for i in (0, 1)])
        orh = (tb[0, 0] + .5) * (tb[1, 1] + .5) / ((tb[0, 1] + .5) * (tb[1, 0] + .5))
        pr("    %-8s %-8s %s | odds ratio (+0.5) %.1f | Fisher p %.1e" % (p, q, tb.ravel().tolist(), orh, fisher_exact(tb, alternative="greater")[1]))
    same = []
    for t in sorted({x["task"] for m in G3 for x in hang[m]}):
        vv = {m: x["variant"] for m in G3 for x in hang[m] if x["task"] == t and x["hangs"]}
        if len(vv) >= 2:
            same.append((t, vv, len(set(vv.values())) == 1))
    pr("  tasks where >= 2 of the three networks' nonrobust labels hang on one variant: %d; on the same variant: %d (%s)" % (
        len(same), sum(s[2] for s in same), ", ".join("%s %s" % (t[:12], C[list(v.values())[0]]["perturbation_type"]) for t, v, s in same if s)))
    res["hang"] = hang; res["same_variant"] = [[t, v, s] for t, v, s in same]; res["solid"] = {m: sorted(v) for m, v in solid.items()}
    # variants failed by all three networks on a problem all three solve
    uni = []; solved = lambda t: all(np.isfinite(acc(m, orig[t])[0]) and acc(m, orig[t])[0] >= 0.8 for m in G3)
    for (t, ty), cids in byt.items():
        if not solved(t):
            continue
        for cid in cids:
            a = [acc(m, cid) for m in G3]
            if all(n > 0 and x <= 0.25 for x, n in a):
                uni.append((t, ty, cid, a))
    nvar = sum(len(cids) for (t, ty), cids in byt.items() if solved(t))
    pr("\nvariants failed by all of Olmo / Qwen / Skywork (accuracy <= 0.25 in each) on problems all three solve (base >= 0.8): %d of %d; "
       "types %s; on %d problems, of which nonrobust in >= 2 / >= 3 of the four networks: %d / %d" % (
           len(uni), nvar, dict(Counter(u[1] for u in uni)), len({u[0] for u in uni}), len({u[0] for u in uni if kN[pos[u[0]]] >= 2}),
           len({u[0] for u in uni if kN[pos[u[0]]] >= 3})))
    res["universal"] = [dict(task=t, type=ty, variant=cid, acc=[[float(x), n] for x, n in a]) for t, ty, cid, a in uni]
    # private file: texts of the base problems and of the suspicious variants, for a manual check
    T = json.load(open(P.TEXTS, encoding="utf-8")); lines = []
    look = sorted({ids[i] for i in k3} | {u[0] for u in uni} | {t for t, v, s in same} | {x["task"] for x in hang["olmo"]}
                  | {x["task"] for m in G3 for x in hang[m] if x["also_failed_by"]})
    for t in look:
        lines += ["=" * 100, "%s  gold %s  labels %s" % (t, gold.get(t), " ".join("%s:%s" % (m[:2], CH[Y[m][pos[t]]]) for m in NETS)),
                  "base acc " + " ".join("%s %.2f (%d)" % (m[:2], *acc(m, orig[t])) for m in G3), "ORIGINAL: " + T[t]]
        cids = {u[2] for u in uni if u[0] == t} | {x["variant"] for m in G3 for x in hang[m] if x["task"] == t}
        for cid in sorted(cids):
            lines += ["-- %s  %s  acc %s" % (C[cid]["variant_id"], C[cid]["perturbation_type"], " ".join("%s %.2f (%d)" % (m[:2], *acc(m, cid)) for m in G3)),
                      "   " + C[cid]["text"]]
    return res, lines


def run(out, n_jobs=8, n_draw=30, n_boot=2000):
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; ids, src, dup = c["ids"], c["src"], c["dup"]; n = len(ids)
    Y = {m: w["Y"][m]["0.20"] for m in NETS}; Tb = tables(ids); lab = {m: np.flatnonzero(Y[m] >= 0) for m in NETS}
    log = open(os.path.join(out, "shared34.log"), "w", encoding="utf-8"); res = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    A = lambda R, y, idx: P.auc_src(np.atleast_2d(R), idx, y[idx], src[idx])
    blocks = np.unique(dup); mem = [np.flatnonzero(dup == b) for b in blocks]
    rngb = np.random.default_rng(35); BB = [np.concatenate([mem[p] for p in rngb.integers(0, len(blocks), len(blocks))]) for _ in range(n_boot)]
    BT = {m: strata(2 * Y[m] + src, lab[m], n_boot, 33) for m in NETS}

    # ---------------- folds ----------------
    BJ = dict(Parallel(n_jobs=n_jobs)(delayed(block_job)(w, b) for b in blocks))
    FF = dict(Parallel(n_jobs=n_jobs)(delayed(final_job)(w, b) for b in blocks))
    loo = lambda D, k: np.array([D[dup[i]][k][i] for i in range(n)])
    zf = lambda D, k, t: np.array([(D[dup[i]][k][i] - D[dup[i]][k][lab[t]].mean()) / (D[dup[i]][k][lab[t]].std() + 1e-9) for i in range(n)])
    own = {t: loo(BJ, ("three", t, "all", t)) for t in NETS}; fin = {k: loo(FF, k) for k in ("L", "final without L", "final")}
    assert np.allclose(fin["L"], own["olmo"], atol=1e-6)
    a = A(np.vstack([own["olmo"], fin["final"], fin["final without L"]]), Y["olmo"], lab["olmo"])
    pr("leave-one-block-out folds done %.0fs. Reproduced on Olmo: L %.3f (exp 32: 0.814), final %.3f (0.886), final without L %.3f (0.890)" % (
        time.time() - t0, *a))
    if not (abs(a[0] - 0.814) < 0.0015 and abs(a[1] - 0.886) < 0.0015 and abs(a[2] - 0.890) < 0.0015):
        pr("REPRODUCTION FAILED - stop"); return
    res["reproduced"] = [float(x) for x in a]

    # ---------------- T1 ----------------
    pr("\n== T1: do the networks share their nonrobust tasks? organizer labels .20 ==")
    for m in NETS:
        pr("  %-8s robust %3d, nonrobust %2d, excluded %2d" % (m, (Y[m] == 0).sum(), (Y[m] == 1).sum(), (Y[m] == -1).sum()))
    kN = np.sum([Y[m] == 1 for m in NETS], 0); pr("  tasks nonrobust in 0 / 1 / 2 / 3 / 4 networks: %s" % np.bincount(kN, minlength=5).tolist())
    pr("  pairs (tasks labelled in both): robust-robust, robust-nonrobust, nonrobust-robust, nonrobust-nonrobust | odds ratio (+0.5) | Fisher p (one-sided)")
    res["pairs"] = {}
    for p, q in itertools.combinations(NETS, 2):
        k = (Y[p] >= 0) & (Y[q] >= 0); tb = np.array([[((Y[p] == i) & (Y[q] == j) & k).sum() for j in (0, 1)] for i in (0, 1)])
        orh = (tb[0, 0] + .5) * (tb[1, 1] + .5) / ((tb[0, 1] + .5) * (tb[1, 0] + .5)); fp = fisher_exact(tb, alternative="greater")[1]
        pr("    %-8s %-8s n %3d: %3d %2d %2d %2d | %6.1f | %.1e" % (p, q, k.sum(), *tb.ravel(), orh, fp)); res["pairs"]["%s-%s" % (p, q)] = [tb.ravel().tolist(), orh, fp]
    pr("\n  'label copies' B (how the other three networks did on this very problem) - AUC on the target's labels, same-source pairs, 95% bootstrap")
    pr("  NB: B is no model for new problems - it needs runs of the other networks with perturbations on that very problem")
    res["B"] = {}
    for t in NETS:
        Bs = baselines(Y, Tb, t); R = np.vstack([Bs[k] for k in BN]); a = A(R, Y[t], lab[t]); bs = np.array([A(R, Y[t], b) for b in BT[t]])
        res["B"][t] = {k: [float(a[j]), *map(float, ci(bs[:, j]))] for j, k in enumerate(BN)}
        pr("  %-8s %s" % (t, "; ".join("%s %.3f [%.3f; %.3f]" % (k, a[j], *ci(bs[:, j])) for j, k in enumerate(BN))))
        pr("  %-8s our models (leave-one-out): %s; L here %.3f" % ("", ", ".join("%s %.3f" % r for r in REF[t]) or "none", A(own[t], Y[t], lab[t])[0]))

    # ---------------- T2 ----------------
    pr("\n== T2: L read on the target's own states or on another network's states of the same problem (AUC on the target's labels) ==")
    rows = {}; res["T2"] = {}
    for t in NETS:
        oth = [m for m in NETS if m != t]
        rr = t2_rows(BJ, t, dup, lab[t])
        rows[t] = rr; R = np.vstack([v for _, v in rr]); nm = [k for k, _ in rr]; a = A(R, Y[t], lab[t]); bs = np.array([A(R, Y[t], b) for b in BT[t]])
        DD = t2_diffs(nm, oth); pt = {k: f(a) for k, f in DD.items()}; db = {k: np.array([f(x) for x in bs]) for k, f in DD.items()}
        ms = np.mean([BJ[b][("miss", t)] for b in blocks], 0); ntx = np.mean([BJ[b][("ntext", t)] for b in blocks])
        g = lambda k: nm.index(k)
        pr("\n  target %s (%d nonrobust / %d robust); of its top 50, missing on average: %s; text inputs %.1f" % (
            t, (Y[t] == 1).sum(), (Y[t] == 0).sum(), ", ".join("%s %.1f" % (m, v) for m, v in zip(NETS, ms) if m != t), ntx))
        pr("    " + "; ".join("%s %.3f" % (k, a[j]) for j, k in enumerate(nm[:10])))
        pr("    symmetric (L from the two others, neither network seen): " + "; ".join("%s %.3f / %.3f" % (x, a[g("sym %s: own" % x)], a[g("sym %s: on %s" % (x, x))]) for x in oth))
        for k in DD:
            pr("    %-30s %s" % (T2L[k], fmt(pt[k], db[k])))
        res["T2"][t] = dict(names=nm, auc=a.tolist(), d={k: [float(pt[k]), *map(float, ci(db[k]))] for k in DD}, missing=dict(zip(NETS, ms.tolist())), text=float(ntx))
    # pooled over the four targets: one block resample for all
    PB = {k: [] for k in T2L}
    for b in BB:
        acc_ = defaultdict(list)
        for t in NETS:
            it = b[Y[t][b] >= 0]; a = A(np.vstack([v for _, v in rows[t]]), Y[t], it); DD = t2_diffs([k for k, _ in rows[t]], [m for m in NETS if m != t])
            for k, f in DD.items():
                acc_[k].append(f(a))
        for k in PB:
            PB[k].append(np.mean(acc_[k]))
    pooled = {k: float(np.mean([res["T2"][t]["d"][k][0] for t in NETS])) for k in PB}
    pr("\n  pooled over the four targets (mean of the differences; one resample of the dup blocks for all targets, %d):" % n_boot)
    for k in T2L:
        pr("    %-30s %s" % (T2L[k], fmt(pooled[k], PB[k])))
    res["T2_pooled"] = {k: [pooled[k], *map(float, ci(PB[k]))] for k in PB}

    # ---------------- T3 ----------------
    pr("\n== T3: does L add anything to the task's general fragility B? ==")
    res["T3"] = {}
    zg = lambda v, t: (v - v[lab[t]].mean()) / (v[lab[t]].std() + 1e-9)
    PB3 = defaultdict(list); RR3 = {}
    for t in NETS:
        Bs = baselines(Y, Tb, t); zo = zf(BJ, ("three", t, "all", t), t)
        rr = [(k, Bs[k]) for k in BN] + [("L", own[t])] + [("z L + z " + k, zo + zg(Bs[k], t)) for k in BN]
        if t == "olmo":
            zfin = zg(fin["final"], t); rr += [("final", fin["final"])] + [("z final + z " + k, zfin + zg(Bs[k], t)) for k in BN]
        RR3[t] = rr; R = np.vstack([v for _, v in rr]); nm = [k for k, _ in rr]; a = A(R, Y[t], lab[t]); bs = np.array([A(R, Y[t], b) for b in BT[t]])
        pr("  target %s:" % t)
        d3 = {}
        for k in BN:
            i0, i1 = nm.index(k), nm.index("z L + z " + k); d3["L + " + k] = [float(a[i1] - a[i0]), *map(float, ci(bs[:, i1] - bs[:, i0]))]
            line = "    B = %-20s %.3f | z L + z B %.3f, gain %s" % (k, a[i0], a[i1], fmt(a[i1] - a[i0], bs[:, i1] - bs[:, i0]))
            if t == "olmo":
                i2 = nm.index("z final + z " + k); d3["final + " + k] = [float(a[i2] - a[i0]), *map(float, ci(bs[:, i2] - bs[:, i0]))]
                line += " | z final + z B %.3f, gain %s" % (a[i2], fmt(a[i2] - a[i0], bs[:, i2] - bs[:, i0]))
            pr(line)
        res["T3"][t] = dict(names=nm, auc=a.tolist(), gain=d3)
    for b in BB:
        for t in NETS:
            it = b[Y[t][b] >= 0]; nm = [k for k, _ in RR3[t]]; a = A(np.vstack([v for _, v in RR3[t]]), Y[t], it)
            for k in BN:
                PB3[k].append((t, a[nm.index("z L + z " + k)] - a[nm.index(k)]))
    pr("  pooled gain of z L + z B over B (mean over the targets): " + "; ".join(
        "%s %s" % (k, fmt(np.mean([res["T3"][t]["gain"]["L + " + k][0] for t in NETS]),
                       np.array([v for _, v in PB3[k]]).reshape(n_boot, len(NETS)).mean(1))) for k in BN))
    # the target's own nonrobust tasks and the others' nonrobust tasks
    pr("\n  nonrobust in the target only / robust in the target but nonrobust in another network:")
    res["T3_disc"] = {}; pool_own = defaultdict(lambda: [0.0, 0.0])
    for t in NETS:
        oth = [m for m in NETS if m != t]; anyo = np.any([Y[m] == 1 for m in oth], 0)
        oo = np.flatnonzero((Y[t] == 1) & ~anyo); ot = np.flatnonzero((Y[t] == 0) & anyo); R0 = np.flatnonzero(Y[t] == 0)
        Bs = baselines(Y, Tb, t); sc = [("L", own[t])] + ([("final", fin["final"])] if t == "olmo" else []) + [("B " + k, Bs[k]) for k in BN]
        rk = lambda s, i: 1 + int((s[lab[t]] > s[i]).sum())
        yy = np.where(np.isin(np.arange(n), oo), 1, np.where(Y[t] == 0, 0, -1)); idx = np.flatnonzero(yy >= 0)
        d = {}
        for k, s in sc:
            au = A(s, yy, idx)[0] if len(oo) else np.nan; pc = [100.0 * (s[R0] < s[i]).mean() for i in ot]
            d[k] = dict(auc_own_only=float(au), ranks=[rk(s, i) for i in oo], pct_others_only=pc)
            num = sum((s[i] > s[R0[src[R0] == src[i]]]).sum() + 0.5 * (s[i] == s[R0[src[R0] == src[i]]]).sum() for i in oo)
            den = sum((src[R0] == src[i]).sum() for i in oo); pool_own[k][0] += num; pool_own[k][1] += den
        res["T3_disc"][t] = dict(own_only=[ids[i] for i in oo], others_only=[ids[i] for i in ot], **d)
        pr("  %-8s nonrobust only here (%d): %s" % (t, len(oo), ", ".join(ids[i][:12] for i in oo)))
        for k, s in sc:
            pr("    %-22s AUC of these vs the robust %.3f, their ranks among %d: %s | robust here, nonrobust elsewhere (%d) - percentile among the robust: %s" % (
                k, d[k]["auc_own_only"], len(lab[t]), d[k]["ranks"], len(ot), ", ".join("%.0f" % p for p in d[k]["pct_others_only"])))
    pr("  pooled over the targets, nonrobust only in the target vs its robust: " + "; ".join("%s %.3f" % (k, v[0] / v[1]) for k, v in pool_own.items() if v[1] > 0))
    res["T3_disc_pooled"] = {k: v[0] / v[1] for k, v in pool_own.items() if v[1] > 0}
    # graded
    pr("\n  graded, all 209 tasks: Spearman with the target's 1 - org_score .20 (f); partial: controlling for the others' mean f (block bootstrap)")
    res["T3_graded"] = {}
    for t in NETS:
        oth = [m for m in NETS if m != t]; f = Tb[t]["frag"]; fo = np.mean([Tb[m]["frag"] for m in oth], 0); so = loo(BJ, ("three", t, "all", "oth"))
        pt = [spear(own[t], f), pspear(own[t], f, fo), spear(so, f), pspear(so, f, fo), spear(fo, f)]
        bs = np.array([[spear(own[t][b], f[b]), pspear(own[t][b], f[b], fo[b]), spear(so[b], f[b]), pspear(so[b], f[b], fo[b]), spear(fo[b], f[b])] for b in BB])
        lb = ("L own", "L own | others' f", "L others", "L others | others' f", "others' f")
        pr("  %-8s " % t + "; ".join("%s %s" % (lb[j], fmt(pt[j], bs[:, j])) for j in range(5)))
        res["T3_graded"][t] = {lb[j]: [float(pt[j]), *map(float, ci(bs[:, j]))] for j in range(5)}

    # ---------------- T4 ----------------
    pr("\n== T4: L trained without the other networks' nonrobust rows on the target's nonrobust tasks ==")
    res["T4"] = {}; t4c = time.time()
    for ti, t in enumerate(NETS):
        V, nr, n1, n2, ntm = drop_variants(w, t, n_draw, 3400 + ti); lb = np.unique(dup[lab[t]])
        DJ = dict(Parallel(n_jobs=n_jobs)(delayed(drop_job)(w, t, b, V) for b in lb))
        S = {nm: np.full(n, np.nan) for nm, _ in V}
        for b in lb:
            hb = np.flatnonzero(dup == b)
            for nm, _ in V:
                S[nm][hb] = DJ[b][nm]
        nmv = [nm for nm, _ in V]; a = dict(zip(nmv, A(np.vstack([S[k] for k in nmv]), Y[t], lab[t])))
        band = {k: np.array([a["%s %d" % (k, d)] for d in range(n_draw)]) for k in ("C1", "C2", "C1t", "C2t")}
        pc = {k: float((band[k] <= a["A1" if k.startswith("C1") else "A2"]).mean()) for k in band}
        assert abs(a["A0"] - A(own[t], Y[t], lab[t])[0]) < 1e-9
        pr("  %-8s nonrobust rows of the other networks %d: on the target's nonrobust tasks %d, elsewhere %d (%.0fs)" % (t, nr, n1, n2, time.time() - t4c))
        bd = lambda k: "%.3f / %.3f / %.3f" % tuple(np.percentile(band[k], [5, 50, 95]))
        pr("           A0 (as now) %.3f | A1 (without the %d shared) %.3f; random rows C1 %s, A1 at percentile %.0f; random problems C1t (%.1f rows) %s, A1 at "
           "percentile %.0f" % (a["A0"], n1, a["A1"], bd("C1"), 100 * pc["C1"], ntm["C1t"], bd("C1t"), 100 * pc["C1t"]))
        pr("           A2 (without the %d others) %.3f; random rows C2 %s, A2 at percentile %.0f; random problems C2t (%.1f rows) %s, A2 at percentile %.0f" % (
            n2, a["A2"], bd("C2"), 100 * pc["C2"], ntm["C2t"], bd("C2t"), 100 * pc["C2t"]))
        res["T4"][t] = dict(rows=[nr, n1, n2], rows_t=ntm, A0=a["A0"], A1=a["A1"], A2=a["A2"], **{k: v.tolist() for k, v in band.items()},
                            **{"p_" + k: v for k, v in pc.items()})
    res["T4_pooled"] = {}
    for k in ("C1", "C2", "C1t", "C2t"):
        ak = "A1" if k.startswith("C1") else "A2"; pa = np.mean([res["T4"][t][ak] for t in NETS]); pb = np.mean([res["T4"][t][k] for t in NETS], 0)
        res["T4_pooled"][k] = dict(A=float(pa), band=pb.tolist(), p=float((pb <= pa).mean()))
        pr("  pooled (mean over the targets): %s %.3f against %s 5/50/95%% %.3f / %.3f / %.3f, percentile %.0f" % (ak, pa, k, *np.percentile(pb, [5, 50, 95]), 100 * (pb <= pa).mean()))
    # T4b: L from one network on Olmo's nonrobust tasks shared with it or not
    pr("\n  T4b, Olmo: L from one network A on Olmo's nonrobust tasks nonrobust also in A (shared) or not, against all robust; control: L from the two others")
    yo = Y["olmo"]; res["T4b"] = {}
    for x in NETS[1:]:
        sh = (yo == 1) & (Y[x] == 1); ns = (yo == 1) & (Y[x] != 1); g = np.where(sh, 2, np.where(ns, 1, 0)) * 2 + src
        ysh = np.where(sh, 1, np.where(yo == 0, 0, -1)); yns = np.where(ns, 1, np.where(yo == 0, 0, -1))
        s1, s2 = loo(BJ, ("one", x)), loo(BJ, ("two", "olmo", x, "olmo"))
        f4 = lambda idx: (lambda u, v: np.r_[u, v])(A(np.vstack([s1, s2]), ysh, idx[ysh[idx] >= 0]), A(np.vstack([s1, s2]), yns, idx[yns[idx] >= 0]))
        a = f4(lab["olmo"]); bs = np.array([f4(b) for b in strata(g, lab["olmo"], n_boot, 33)])
        did = (a[0] - a[2]) - (a[1] - a[3]); bd = (bs[:, 0] - bs[:, 2]) - (bs[:, 1] - bs[:, 3])
        pr("    A = %-8s shared %d, not %d | L from A: shared %.3f, not %.3f | L from the two others: shared %.3f, not %.3f | difference in differences %s" % (
            x, sh.sum(), ns.sum(), a[0], a[2], a[1], a[3], fmt(did, bd)))
        res["T4b"][x] = dict(n=[int(sh.sum()), int(ns.sum())], one=[float(a[0]), float(a[2])], two=[float(a[1]), float(a[3])], did=[float(did), *map(float, ci(bd))],
                             one_all=float(A(s1, yo, lab["olmo"])[0]), two_all=float(A(s2, yo, lab["olmo"])[0]))
    pr("    L alone on all of Olmo's labels: " + "; ".join("from %s %.3f, from the two others %.3f" % (x, res["T4b"][x]["one_all"], res["T4b"][x]["two_all"]) for x in NETS[1:]))

    # ---------------- T5 ----------------
    pr("\n== T5: near-copies outside the dup blocks ==")
    TX = json.load(open(P.TEXTS, encoding="utf-8")); txt = [TX[i] for i in ids]
    sh = [set(s[k:k + 5] for k in range(max(1, len(s) - 4))) for s in (re.sub(r"\s+", " ", x.lower()) for x in txt)]
    J = np.array([[len(p & q) / len(p | q) for q in sh] for p in sh])
    V = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(txt); Cs = (V @ V.T).toarray()
    iu = [(i, j) for i in range(n) for j in range(i + 1, n) if dup[i] != dup[j]]
    lbs = lambda i: "".join(CH[Y[m][i]] for m in NETS)
    res["T5"] = {}
    for nmS, S_ in (("char 5-gram Jaccard", J), ("TF-IDF cosine", Cs)):
        top = sorted(iu, key=lambda p: -S_[p]); pr("  top 15 pairs outside one block by %s (labels olmo/deepseek/qwen/skywork: R robust, N nonrobust, . excluded):" % nmS)
        for i, j in top[:15]:
            pr("    %.3f  %-30s %s   %-30s %s" % (S_[i, j], ids[i], lbs(i), ids[j], lbs(j)))
        res["T5"]["top " + nmS] = [[ids[i], ids[j], float(S_[i, j]), lbs(i), lbs(j)] for i, j in top[:15]]
    sv = np.array([Cs[p] for p in iu]); dec = ((rankdata(sv, method="ordinal") - 1) * 10 // len(sv)).astype(int); res["T5"]["deciles"] = []
    pr("  pairs outside one block by decile of TF-IDF cosine: pairs nonrobust in the same network, observed / expected at random pairing (summed over networks)")
    for d in range(10):
        ob = ex = 0.0
        for m in NETS:
            lm = Y[m] >= 0; pN = (Y[m] == 1).sum(); pL = lm.sum(); e = pN * (pN - 1) / (pL * (pL - 1))
            pp = [(i, j) for (i, j), dd in zip(iu, dec) if dd == d and lm[i] and lm[j]]
            ob += sum(Y[m][i] == 1 and Y[m][j] == 1 for i, j in pp); ex += e * len(pp)
        pr("    decile %d (cosine %.2f ... %.2f): %3.0f / %5.1f" % (d + 1, sv[dec == d].min(), sv[dec == d].max(), ob, ex)); res["T5"]["deciles"].append([d + 1, ob, ex])
    nn = {i: [j for j in np.argsort(-Cs[i]) if dup[j] != dup[i]] for i in lab["olmo"]}; rng5 = np.random.default_rng(36); NR5 = 3
    jobs = [(i, ("near", k), (dup == dup[i]) | np.isin(dup, dup[nn[i][:k]])) for i in lab["olmo"] for k in KN]
    jobs += [(i, ("rand", k, r), (dup == dup[i]) | np.isin(dup, dup[rng5.choice(np.flatnonzero(dup != dup[i]), k, replace=False)]))
             for i in lab["olmo"] for k in KN for r in range(NR5)]
    CJ = Parallel(n_jobs=n_jobs)(delayed(copies_job)(w, i, h) for i, key, h in jobs)
    SK = defaultdict(lambda: {"L": fin["L"].copy(), "final": fin["final"].copy()})
    for (i, key, h), (_, r) in zip(jobs, CJ):
        SK[key]["L"][i] = r["L"]; SK[key]["final"][i] = r["final"]
    keys = [("near", k) for k in KN] + [("rand", k, r) for k in KN for r in range(NR5)]; ix = {key: 2 + 2 * j for j, key in enumerate(keys)}
    R = np.vstack([fin["L"], fin["final"]] + [SK[key][s] for key in keys for s in ("L", "final")]); a = A(R, Y["olmo"], lab["olmo"])
    bs = np.array([A(R, Y["olmo"], b) for b in BT["olmo"]]); res["T5"]["loo"] = {}
    pr("  Olmo leave-one-out with the k most similar problems (TF-IDF) and their blocks hidden as well, against k random problems hidden (%d draws "
       "per task): difference with k = 0, 95%% bootstrap" % NR5)
    pr("    k = 0: L %.3f, final %.3f" % (a[0], a[1]))
    for k in KN:
        line, rk = "    k = %2d:" % k, {}
        for s, o in (("L", 0), ("final", 1)):
            near, bn = a[ix[("near", k)] + o], bs[:, ix[("near", k)] + o]
            rnd, br = np.mean([a[ix[("rand", k, r)] + o] for r in range(NR5)]), np.mean([bs[:, ix[("rand", k, r)] + o] for r in range(NR5)], 0)
            line += " %s similar %.3f (%s), random %.3f (%s), similar - random %s |" % (s, near, fmt(near - a[o], bn - bs[:, o]), rnd, fmt(rnd - a[o], br - bs[:, o]),
                                                                                    fmt(near - rnd, bn - br))
            rk[s] = dict(similar=[float(near), *map(float, ci(bn - bs[:, o]))], random=[float(rnd), *map(float, ci(br - bs[:, o]))], excess=[float(near - rnd), *map(float, ci(bn - br))])
        pr(line); res["T5"]["loo"][k] = rk

    # ---------------- T6 ----------------
    pr("\n== T6: the labels drop the middle - does L tell fragility from mere difficulty? ==")
    res["T6"] = {}
    for t in NETS:
        Bs = baselines(Y, Tb, t); sc = [("L", own[t])] + ([("final", fin["final"]), ("final without L", fin["final without L"])] if t == "olmo" else [])
        sc += [("B " + k, Bs[k]) for k in BN]; yt = Y[t]; bc = (yt == 1) & (Tb[t]["base"] >= 0.999)
        ys = {"nonrobust vs excluded": np.where(yt == 1, 1, np.where(yt == -1, 0, -1)), "excluded vs robust": np.where(yt == -1, 1, np.where(yt == 0, 0, -1)),
              "nonrobust vs robust": yt, "nonrobust with base 1 vs robust": np.where(bc, 1, np.where(yt == 0, 0, -1))}
        R = np.vstack([s for _, s in sc]); res["T6"][t] = {}
        pr("  target %s: excluded %d, nonrobust with base accuracy 1: %d" % (t, (yt == -1).sum(), bc.sum()))
        for k, yv in ys.items():
            idx = np.flatnonzero(yv >= 0); a = A(R, yv, idx); bs = np.array([A(R, yv, b) for b in strata(2 * yv + src, idx, n_boot, 33)])
            pr("    %-32s %s" % (k, "; ".join("%s %.3f [%.3f; %.3f]" % (nm, a[j], *ci(bs[:, j])) for j, (nm, _) in enumerate(sc))))
            res["T6"][t][k] = {nm: [float(a[j]), *map(float, ci(bs[:, j]))] for j, (nm, _) in enumerate(sc)}

    # ---------------- T7 ----------------
    pr("\n== T7: are the shared nonrobust tasks broken variants? ==")
    r7, lines = variants_part(ids, Y, Tb, pr); res["T7"] = r7
    open(PRIV, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    pr("  texts of %d problems and their suspicious variants written to a private file outside the repository" % sum(1 for x in lines if x.startswith("=")))
    so = np.isin(ids, r7["solid"]["olmo"]); yo = Y["olmo"]; Bs = baselines(Y, Tb, "olmo")
    sc = [("L", own["olmo"]), ("final", fin["final"])] + [("B " + k, Bs[k]) for k in BN]; R = np.vstack([s for _, s in sc]); res["T7"]["olmo_auc"] = {}
    pr("  Olmo AUC with only the solid / only the hanging nonrobust tasks against all robust (labels unchanged; a subset of the leave-one-out scores):")
    for nm7, msk in (("solid", so), ("hanging", ~so)):
        yv = np.where((yo == 1) & msk, 1, np.where(yo == 0, 0, -1)); idx = np.flatnonzero(yv >= 0); a = A(R, yv, idx)
        bs = np.array([A(R, yv, b) for b in strata(2 * yv + src, idx, n_boot, 33)])
        pr("    %-8s (%d): %s" % (nm7, ((yo == 1) & msk).sum(), "; ".join("%s %.3f [%.3f; %.3f]" % (k, a[j], *ci(bs[:, j])) for j, (k, _) in enumerate(sc))))
        res["T7"]["olmo_auc"][nm7] = {k: [float(a[j]), *map(float, ci(bs[:, j]))] for j, (k, _) in enumerate(sc)}

    # ---------------- verdict ----------------
    po = res["T2_pooled"]["oth"]; c1 = po[0] <= 0 or (po[1] <= 0 <= po[2] and abs(po[0]) < 0.02); res["verdict"] = dict(c1=bool(c1))
    pr("\n== criteria set in advance ==\n  (1) pooled own - others %+.3f [%+.3f; %+.3f]: own states give no advantage - %s" % (*po, c1))
    for k, lbl in (("C1", "random rows (as set in advance)"), ("C1t", "random problems")):
        pO, pP = res["T4"]["olmo"]["p_" + k], res["T4_pooled"][k]["p"]; c2 = pO < 0.05 and pP < 0.05; ref = po[1] > 0 and pO >= 0.05
        v = "H proven" if c1 and c2 else ("H refuted" if ref else "H not proven")
        pr("  (2) control %s: A1 below its 5%%? Olmo percentile %.0f, pooled %.0f - %s; refuted needs the pooled interval above 0 and A1 inside the "
           "band: %s -> %s" % (lbl, 100 * pO, 100 * pP, c2, ref, v))
        res["verdict"][k] = dict(c2=bool(c2), refuted=bool(ref), verdict=v)
    np.savez_compressed(os.path.join(out, "shared34.npz"), ids=np.array(ids), src=src, **{"y_" + m: Y[m] for m in NETS},
                        **{"own_" + m: own[m] for m in NETS}, **{"oth_" + m: loo(BJ, ("three", m, "all", "oth")) for m in NETS},
                        final=fin["final"], **{"B_" + m: baselines(Y, Tb, m)["mean max_drop"] for m in NETS})
    json.dump(res, open(os.path.join(out, "shared34.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("saved %.0fs" % (time.time() - t0))


# manual reading (30.10, then re-read blind by a second reader) of the variants behind the nonrobust labels: the most harmful variant
# of every Olmo nonrobust task and of the tasks nonrobust in >= 3 networks, and the variants the second reader added. Every answer is
# graded against the gold answer of the base problem, so a variant that changes the answer breaks the label.
# 'changed': the variant changes the correct answer; 'obscured': a key condition of the variant is damaged;
# 'ambiguous source': the variant keeps an ambiguity of the base problem; 'disputed': the readers disagree (faithful /
# obscured); 'faithful': the variant keeps the problem. The texts and the reasons for the verdicts stay in the private file;
# the code holds ids, categories and numbers only.
VERDICT = {
    "src_3b6d64432fd66fd74a8625b3:v3_domain_3": "changed", "src_3b6d64432fd66fd74a8625b3:v3_domain_4": "changed",
    "src_b84d9dc71b190f8686e6129c:v3_domain_5": "changed", "src_b84d9dc71b190f8686e6129c:v3_typos_1": "faithful",
    **{"src_b84d9dc71b190f8686e6129c:v3_rephrase_%d" % k: "ambiguous source" for k in range(1, 6)},
    "src_eab8ba700d516d97f53f6e88:v3_domain_3": "changed", "src_eab8ba700d516d97f53f6e88:v3_domain_5": "changed",
    "src_47c9f80ae45a042993ca8f35:v3_distract_2": "obscured", "src_bf2ecfc7aa8c592a1d24a20c:v3_typos_2": "obscured",
    "src_f869d965cea78493efc16a15:v3_typos_4": "obscured",
    "text_2ca839cfbfc60e29b4b761e2:v3_rephrase_1": "faithful", "text_2ca839cfbfc60e29b4b761e2:v3_rephrase_2": "disputed",
    "src_675f9510cb98ba1efe7a6432:v3_typos_2": "faithful", "src_675f9510cb98ba1efe7a6432:v3_rename_3": "faithful",
    "src_ed70d461f2a8504c4c773fd6:v3_distract_5": "faithful", "src_edffe53a94674668aff02c43:v3_distract_3": "faithful",
    "src_ff9708f0e0facbd9a31ec188:v3_distract_1": "faithful", "text_d9e9c4d93e197d6c4013bff2:v3_domain_1": "faithful",
    **{"text_a2e1c2f1ef6f929ba9ea6b54:" + k: "faithful" for k in ("v3_typos_3", "v3_distract_2", "v3_distract_5")},
    # read for the addendum (31.10): the variants that labels still rest on once the broken ones are left out
    **{"src_3b6d64432fd66fd74a8625b3:v3_" + k: "faithful" for k in ("rephrase_1", "rephrase_2", "rephrase_3", "rephrase_4", "rephrase_5",
                                                                    "domain_1", "domain_2", "domain_5")},
    **{"src_b84d9dc71b190f8686e6129c:v3_typos_%d" % k: "faithful" for k in range(2, 6)},
    **{"text_2ca839cfbfc60e29b4b761e2:v3_distract_%d" % k: "faithful" for k in range(1, 6)}}
S1 = tuple(sorted({v.split(":")[0] for v, k in VERDICT.items() if k == "changed"}))           # the variant changes the answer
S2 = S1 + tuple(sorted({v.split(":")[0] for v, k in VERDICT.items() if k == "obscured"}))     # + a key condition obscured


def task_verdict(t):
    v = {k for x, k in VERDICT.items() if x.split(":")[0] == t}
    return next((k for k in ("changed", "obscured", "disputed", "ambiguous source", "faithful") if k in v), "")


def review(out, n_boot=2000):
    """the main numbers again without the tasks whose nonrobust labels come from broken variants (labels unchanged: these tasks are
    left out of the evaluation, as if excluded, in every network) - from the leave-one-out scores of shared34.npz"""
    z = np.load(os.path.join(out, "shared34.npz")); ids = list(z["ids"]); src = z["src"]; n = len(ids); Y = {m: z["y_" + m] for m in NETS}
    Tb = tables(ids); dup = P.dup_groups(ids); log = open(os.path.join(out, "shared34_review.log"), "w", encoding="utf-8"); res = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    A = lambda R, y, idx: P.auc_src(np.atleast_2d(R), idx, y[idx], src[idx])
    cat = np.array([task_verdict(i) for i in ids]); yo = Y["olmo"]; lo = np.flatnonzero(yo >= 0)
    pr("manual reading of the variants, tasks by their worst verdict: %s" % ", ".join("%s %d" % (k, (cat == k).sum()) for k in ("changed", "obscured", "disputed", "faithful")))
    B0 = baselines(Y, Tb, "olmo")["mean max_drop"]; rk = lambda s, i: 1 + int((s[lo] > s[i]).sum()); res["olmo_tasks"] = []
    pr("Olmo nonrobust tasks: rank among the 132 labelled (1 = most alarming) under L read on Olmo, L read on the others, the final model, B mean max_drop")
    for i in sorted(np.flatnonzero(yo == 1), key=lambda i: rk(z["final"], i)):
        row = [ids[i], cat[i], int(sum(Y[m][i] == 1 for m in NETS[1:])), rk(z["own_olmo"], i), rk(z["oth_olmo"], i), rk(z["final"], i), rk(B0, i)]
        pr("  %-30s %-9s nonrobust in %d others | L %3d, L on others %3d, final %3d, B %3d" % tuple(row)); res["olmo_tasks"].append(row)
    sets = {"all tasks": np.zeros(n, bool), "without 'changed'": cat == "changed", "without 'changed' and 'obscured'": np.isin(cat, ("changed", "obscured"))}
    blocks = np.unique(dup); mem = [np.flatnonzero(dup == b) for b in blocks]; rng = np.random.default_rng(35)
    BB = [np.concatenate([mem[p] for p in rng.integers(0, len(blocks), len(blocks))]) for _ in range(n_boot)]
    for sn, drop in sets.items():
        Ys = {m: np.where(drop, -1, Y[m]) for m in NETS}; lab = {m: np.flatnonzero(Ys[m] >= 0) for m in NETS}; r = res[sn] = {}
        kN = np.sum([Ys[m] == 1 for m in NETS], 0)
        pr("\n== %s: nonrobust %s; tasks nonrobust in 0-4 networks %s ==" % (sn, ", ".join("%s %d" % (m, (Ys[m] == 1).sum()) for m in NETS), np.bincount(kN, minlength=5).tolist()))
        for q in NETS[1:]:
            k = (Ys["olmo"] >= 0) & (Ys[q] >= 0); tb = np.array([[((Ys["olmo"] == i) & (Ys[q] == j) & k).sum() for j in (0, 1)] for i in (0, 1)])
            orh = (tb[0, 0] + .5) * (tb[1, 1] + .5) / ((tb[0, 1] + .5) * (tb[1, 0] + .5))
            pr("  olmo - %-8s %s, odds ratio (+0.5) %.1f, Fisher p %.1e" % (q, tb.ravel().tolist(), orh, fisher_exact(tb, alternative="greater")[1]))
        dd = {}
        for t in NETS:
            Bs = baselines(Ys, Tb, t); zg = lambda v: (v - v[lab[t]].mean()) / (v[lab[t]].std() + 1e-9)
            sc = [("L own", z["own_" + t]), ("L on others", z["oth_" + t])] + ([("final", z["final"])] if t == "olmo" else [])
            sc += [("B " + k, Bs[k]) for k in BN] + [("z L + z B mean max_drop", zg(z["own_" + t]) + zg(Bs["mean max_drop"]))]
            R = np.vstack([s for _, s in sc]); a = A(R, Ys[t], lab[t]); bs = np.array([A(R, Ys[t], b) for b in strata(2 * Ys[t] + src, lab[t], n_boot, 33)])
            g = [k for k, _ in sc]; d1 = bs[:, 0] - bs[:, 1]; i3, i4 = g.index("z L + z B mean max_drop"), g.index("B mean max_drop")
            pr("  %-8s %s" % (t, "; ".join("%s %.3f [%.3f; %.3f]" % (k, a[j], *ci(bs[:, j])) for j, k in enumerate(g))))
            pr("  %-8s own - others %s; z L + z B - B (mean max_drop) %s" % ("", fmt(a[0] - a[1], d1), fmt(a[i3] - a[i4], bs[:, i3] - bs[:, i4])))
            r[t] = dict(names=g, auc=a.tolist(), auc_ci=[list(map(float, ci(bs[:, j]))) for j in range(len(g))],
                        own_minus_others=[float(a[0] - a[1]), *map(float, ci(d1))], gain=[float(a[i3] - a[i4]), *map(float, ci(bs[:, i3] - bs[:, i4]))])
            dd[t] = (np.vstack([z["own_" + t], z["oth_" + t]]), Ys[t])
        pb = [np.mean([(lambda a: a[0] - a[1])(A(R_, y_, b[y_[b] >= 0])) for R_, y_ in dd.values()]) for b in BB]
        pt = np.mean([r[t]["own_minus_others"][0] for t in NETS]); r["pooled_own_minus_others"] = [float(pt), *map(float, ci(pb))]
        pr("  pooled own - others %s" % fmt(pt, pb))
    json.dump(res, open(os.path.join(out, "shared34_review.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)


def org_label(s, orig, byt, t, skip=(), thr=0.2):
    """organizer label of task t at threshold thr from the grades s, the variants skip left out -> (label, max_drop, worst type)"""
    b = s[orig[t]]; ok = all(b); d = []
    for ty in TYPES:
        a = [x for cid in byt[(t, ty)] if cid not in skip for x in s[cid]]
        ok &= all(a); d.append(np.mean(b) - np.mean(a) if a and b else -9.0)
    md = max(d)
    return (-1 if not b else 0 if ok else 1 if md >= thr - 1e-9 else -1), md, TYPES[int(np.argmax(d))]


def drop_wo(b, V, skip=None):
    """max drop over the types, V: {type: [grades of every variant]}, the answers to variant skip = (type, index) left out"""
    return max(np.mean(b) - np.mean(a) for a in ([x for j, v in enumerate(V[ty]) if (ty, j) != skip for x in v] for ty in TYPES) if a)


def variants(out, n_null=200):
    """T7 for all four networks (DeepSeek graded from its answers): the manual verdicts on the variants; the labels recomputed without
    the broken variants; the nonrobust labels that hang on one variant against a null in which the answers of a type are spread at
    random over its 5 variants; the most harmful variant of every task nonrobust in >= 3 networks. Ids and numbers only"""
    t0 = time.time(); ids = X.world("olmo")["c"]["ids"]; Tb = tables(ids); C, orig, byt = conditions(); res = {}
    log = open(os.path.join(out, "shared34_variants.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    Y = {}
    for m in NETS:
        org = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LABD, "org-style", "org-%s.csv" % m), encoding="utf-8"))}
        Y[m] = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[org[i]["org_hard_0.20"]] for i in ids])
    ans = {m: grades(m) for m in NETS}; vid = {cid: x["variant_id"] for cid, x in C.items()}
    pr("grades loaded %.0fs; answers per variant: %s" % (time.time() - t0, ", ".join("%s %.1f" % (m, np.mean([len(ans[m][cid]) for (t, ty), cs in byt.items() for cid in cs]))
                                                                                     for m in NETS)))
    dev = {m: [org_label(ans[m], orig, byt, t) for t in ids] for m in NETS}
    pr("labels and max_drop recomputed from the answers vs the label files: " + "; ".join("%s labels differ %d, largest |max_drop difference| %.3f" % (
        m, sum(r[0] != y for r, y in zip(dev[m], Y[m])), np.nanmax(np.abs(np.array([r[1] for r in dev[m]]) - Tb[m]["drop"]))) for m in NETS))

    # verdicts and labels without the broken variants
    pr("\nmanual verdicts on %d variants of %d tasks: %s" % (len(VERDICT), len({v.split(":")[0] for v in VERDICT}), dict(Counter(VERDICT.values()))))
    for t in sorted({v.split(":")[0] for v in VERDICT}):
        pr("  %-30s %s" % (t, "; ".join("%s %s" % (v.split(":")[1], k) for v, k in VERDICT.items() if v.startswith(t))))
    lv = (("all variants", ()), ("without changed", ("changed",)), ("without changed, obscured", ("changed", "obscured")),
          ("also without ambiguous source, disputed", ("changed", "obscured", "ambiguous source", "disputed")))
    cid_of = {x["variant_id"]: cid for cid, x in C.items() if x["variant_id"]}
    skip = {nm: {cid_of[v] for v, k in VERDICT.items() if k in ks} for nm, ks in lv}
    pr("\nlabels .20 recomputed without the broken variants (label max_drop worst type; R robust, N nonrobust, . excluded)")
    pr("%-30s %-8s | %s" % ("task", "network", " | ".join("%-24s" % nm[:24] for nm, _ in lv)))
    tv = sorted({v.split(":")[0] for v, k in VERDICT.items() if k != "faithful"}); res["relabel"] = {}
    for t in tv:
        for m in NETS:
            r = [org_label(ans[m], orig, byt, t, skip[nm]) for nm, _ in lv]; res["relabel"]["%s %s" % (t, m)] = [[int(a), float(b), c] for a, b, c in r]
            pr("%-30s %-8s | %s" % (t, m, " | ".join("%-24s" % ("%s %.3f %s" % (CH[a], b, c)) for a, b, c in r)))
    pos = {t: k for k, t in enumerate(ids)}; res["lost"] = {}
    for nm, _ in lv[1:]:
        lost = {m: [t[:12] for t in tv if Y[m][pos[t]] == 1 and org_label(ans[m], orig, byt, t, skip[nm])[0] != 1] for m in NETS}
        res["lost"][nm] = lost
        pr("  %-40s nonrobust labels lost: %s" % (nm, "; ".join("%s %d of %d (%s)" % (m, len(lost[m]), (Y[m] == 1).sum(), ", ".join(lost[m])) for m in NETS)))

    # nonrobust labels that hang on one variant, against a null
    rng = np.random.default_rng(0); res["hang"] = {}
    pr("\nnonrobust labels that hang on one variant (without the answers to one variant the drop is < 0.20) against a null: the answers "
       "of every type spread at random over its 5 variants (%d shuffles per task)" % n_null)
    for m in NETS:
        obs, exp, hv = 0, 0.0, []
        for i in np.flatnonzero(Y[m] == 1):
            t = ids[i]; b = ans[m][orig[t]]; V = {ty: [ans[m][cid] for cid in byt[(t, ty)]] for ty in TYPES}
            sk = [(ty, j) for ty in TYPES for j in range(len(V[ty]))]; best = min(sk, key=lambda q: drop_wo(b, V, q))
            h = drop_wo(b, V, best) < 0.20; obs += h
            if h:
                hv.append([t, vid[byt[(t, best[0])][best[1]]], float(np.mean(V[best[0]][best[1]])), len(V[best[0]][best[1]])])
            nh = 0
            for _ in range(n_null):
                W = {}
                for ty in TYPES:
                    flat = np.array([x for v in V[ty] for x in v]); rng.shuffle(flat); k = np.cumsum([0] + [len(v) for v in V[ty]])
                    W[ty] = [list(flat[k[j]:k[j + 1]]) for j in range(len(V[ty]))]
                nh += min(drop_wo(b, W, q) for q in sk) < 0.20
            exp += nh / n_null
        res["hang"][m] = dict(n=int((Y[m] == 1).sum()), observed=int(obs), expected=float(exp), variants=hv)
        pr("  %-8s %2d nonrobust: hang %2d, expected under the null %.1f" % (m, (Y[m] == 1).sum(), obs, exp))

    # the most harmful variant of the tasks nonrobust in >= 3 networks, per network
    kN = np.sum([Y[m] == 1 for m in NETS], 0); res["k3"] = {}
    pr("\nthe most harmful variant (its removal lowers the drop most) of the tasks nonrobust in >= 3 networks: variant, accuracy (answers), "
       "the drop with and without it; base accuracy")
    for i in np.flatnonzero(kN >= 3):
        t = ids[i]; r = res["k3"][t] = {}
        for m in NETS:
            b = ans[m][orig[t]]; V = {ty: [ans[m][cid] for cid in byt[(t, ty)]] for ty in TYPES}
            sk = [(ty, j) for ty in TYPES for j in range(len(V[ty]))]; q = min(sk, key=lambda q: drop_wo(b, V, q)); v = V[q[0]][q[1]]
            r[m] = [vid[byt[(t, q[0])][q[1]]].split(":")[1], float(np.mean(v)), len(v), float(drop_wo(b, V)), float(drop_wo(b, V, q)), float(np.mean(b))]
            pr("  %-30s %-8s %s | %-14s %.2f (%d) | drop %.2f -> %.2f | base %.2f" % (t, m, CH[Y[m][i]], *r[m]))
    json.dump(res, open(os.path.join(out, "shared34_variants.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("saved %.0fs" % (time.time() - t0))


def without(w, tasks):
    """the world with tasks (and their copies) excluded in every network: labels -1 at every threshold, so they leave the lens and the
    rows of L, the trio and the signs of the final model and the evaluation; the label files are not touched -> (world, excluded)"""
    c = w["c"]; e = P.block(np.isin(c["ids"], list(tasks)), c["dup"]); v = dict(w)
    v["Y"] = {m: {k: np.where(e, -1, y) for k, y in Ym.items()} for m, Ym in w["Y"].items()}
    v["yt"] = {k: np.where(e, -1, y) for k, y in w["yt"].items()}; v["lab"] = np.flatnonzero(v["yt"]["0.20"] >= 0)
    return v, e


def ctrl_job(w, tasks):
    """the Olmo model refitted with tasks excluded everywhere -> leave-one-block-out L and final model on the remaining Olmo tasks"""
    v, e = without(w, tasks); dup = v["c"]["dup"]; s = {k: np.full(len(dup), np.nan) for k in ("L", "final")}
    for b in np.unique(dup[v["lab"]]):
        h = dup == b; r = final_fold(v, h)
        for k in s:
            s[k][h] = r[k][h]
    return s


def evaluate(v, BB, n_jobs, n_boot, pr, gone=None, header=None, metrics=False):
    """T2 of all four targets and the Olmo model in the world v: leave-one-block-out, per-target (strata label x source, rng 33) and
    pooled (the block resamples BB) bootstrap intervals; gone(t): nonrobust rows of the other networks that left L; header(Y): the
    line printed once the folds are done; metrics: also the LL gain and false alarms at 70% of the Olmo model -> results"""
    c = v["c"]; src, dup = c["src"], c["dup"]; n = len(dup); blocks = np.unique(dup)
    A = lambda R, y, idx: P.auc_src(np.atleast_2d(R), idx, y[idx], src[idx])
    BJ = dict(Parallel(n_jobs=n_jobs)(delayed(block_job)(v, b) for b in blocks))
    FF = dict(Parallel(n_jobs=n_jobs)(delayed(final_job)(v, b) for b in blocks))
    Y = {m: v["Y"][m]["0.20"] for m in NETS}; lab = {m: np.flatnonzero(Y[m] >= 0) for m in NETS}
    BT = {m: strata(2 * Y[m] + src, lab[m], n_boot, 33) for m in NETS}; fin = lambda k: np.array([FF[dup[i]][k][i] for i in range(n)])
    if header:
        pr(header(Y))
    r = {}; rows = {}
    for t in NETS:
        oth = [m for m in NETS if m != t]; rr = t2_rows(BJ, t, dup, lab[t])
        if t == "olmo":
            rr += [("final", fin("final")), ("final without L", fin("final without L"))]
        rows[t] = rr; R = np.vstack([s for _, s in rr]); nm = [k for k, _ in rr]; a = A(R, Y[t], lab[t]); bs = np.array([A(R, Y[t], b) for b in BT[t]])
        DD = t2_diffs(nm, oth); pt = {k: f(a) for k, f in DD.items()}; db = {k: np.array([f(x) for x in bs]) for k, f in DD.items()}
        g = lambda k: nm.index(k); sh = ["own", "on others (mean)"] + (["final", "final without L"] if t == "olmo" else [])
        pr("  %-8s nonrobust %2d%s | %s" % (t, (Y[t] == 1).sum(), ", nonrobust rows of the other networks out of L %d" % gone(t) if gone else "", "; ".join(
            "%s %.3f [%.3f; %.3f]" % (k, a[g(k)], *ci(bs[:, g(k)])) for k in sh)))
        for k in ("oth", "cm", "sym"):
            pr("  %-8s %-30s %s" % ("", T2L[k], fmt(pt[k], db[k])))
        r[t] = dict(names=nm, auc=a.tolist(), auc_ci=[list(map(float, ci(bs[:, j]))) for j in range(len(nm))], nonrobust=int((Y[t] == 1).sum()),
                    rows_out=gone(t) if gone else None, d={k: [float(pt[k]), *map(float, ci(db[k]))] for k in DD})
        if metrics and t == "olmo":
            ks = ("own", "final", "final without L"); S = np.vstack([rr[g(k)][1] for k in ks]); au, ll = L.metrics(S, Y[t], src)
            fa = [X.fa70(s[lab[t]], Y[t][lab[t]]) for s in S]; r[t]["metrics"] = {k: [float(au[j]), float(ll[j]), int(fa[j])] for j, k in enumerate(ks)}
            pr("  %-8s AUC / LL gain / false alarms at 70%% caught: %s" % ("", "; ".join("%s %.3f / %+.1f%% / %d" % (k, au[j], ll[j], fa[j]) for j, k in enumerate(ks))))
    PB = {k: [] for k in T2L}
    for b in BB:
        acc_ = defaultdict(list)
        for t in NETS:
            it = b[Y[t][b] >= 0]; a = A(np.vstack([s for _, s in rows[t]]), Y[t], it)
            for k, f in t2_diffs([k for k, _ in rows[t]], [m for m in NETS if m != t]).items():
                acc_[k].append(f(a))
        for k in PB:
            PB[k].append(np.mean(acc_[k]))
    r["pooled"] = {k: [float(np.mean([r[t]["d"][k][0] for t in NETS])), *map(float, ci(PB[k]))] for k in PB}
    pr("  pooled over the four targets: " + "; ".join("%s %s" % (T2L[k], fmt(r["pooled"][k][0], PB[k])) for k in ("oth", "cm", "sym")))
    return r


def clean(out, n_jobs=8, n_six=40, n_boot=2000, budget=1800):
    """T2 and the Olmo model with the tasks of broken variants excluded in every network, from training as well as evaluation (S1: a
    variant changes the answer; S2: S1 + a key condition obscured). Control: the Olmo model refitted with every other triple (and
    n_six random sixes) of Olmo's 12 nonrobust tasks excluded the same way - are the S1 tasks special, or are 12 nonrobust tasks too
    few to lose any three of them? budget: seconds after which no new chunk of the control starts"""
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; ids, src, dup = c["ids"], c["src"], c["dup"]; n = len(ids)
    log = open(os.path.join(out, "shared34_clean.log"), "w", encoding="utf-8"); res = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    A = lambda R, y, idx: P.auc_src(np.atleast_2d(R), idx, y[idx], src[idx])
    blocks = np.unique(dup); mem = [np.flatnonzero(dup == b) for b in blocks]
    rngb = np.random.default_rng(35); BB = [np.concatenate([mem[p] for p in rngb.integers(0, len(blocks), len(blocks))]) for _ in range(n_boot)]
    Y0 = {m: w["Y"][m]["0.20"] for m in NETS}
    gone = lambda e, t: int(sum((Y0[m][e] == 1).sum() for m in NETS if m != t))      # nonrobust rows of the other networks that leave L
    fm = os.path.join(out, "shared34.json"); main = json.load(open(fm, encoding="utf-8")) if os.path.exists(fm) else None
    pr("S1 (a variant changes the answer): %s; S2 = S1 + (a key condition obscured): %s" % (", ".join(t[:12] for t in S1), ", ".join(t[:12] for t in S2[len(S1):])))
    for name, S in (("all tasks", ()), ("S1", S1), ("S2", S2)):
        v, e = without(w, S)
        r = res[name] = {"tasks": list(S), **evaluate(v, BB, n_jobs, n_boot, pr, lambda t, e=e: gone(e, t), header=lambda Y, e=e, name=name: (
            "\n== %s excluded in every network (%d tasks with copies), %.0fs; nonrobust left: %s ==" % (
                name, e.sum(), time.time() - t0, ", ".join("%s %d" % (m, (Y[m] == 1).sum()) for m in NETS))))}
        if name == "all tasks" and main:
            da = max(np.abs(np.array(r[t]["auc"][:len(main["T2"][t]["auc"])]) - main["T2"][t]["auc"]).max() for t in NETS)
            dc = max(abs(r["pooled"][k][j] - main["T2_pooled"][k][j]) for k in r["pooled"] for j in range(3))
            pr("  the same as T2 of the main run: largest |difference| of the AUCs %.1e, of the pooled differences and their intervals %.1e" % (da, dc))

    # control: other triples / sixes of Olmo's nonrobust tasks excluded the same way (the Olmo model only)
    kN = np.sum([Y0[m] == 1 for m in NETS], 0); N12 = [ids[i] for i in np.flatnonzero(Y0["olmo"] == 1)]
    pool = [ids[i] for i in np.flatnonzero((kN >= 2) & ~np.isin(ids, S1))]; r7 = np.random.default_rng(7)
    sets = [("S1", "S1", S1), ("S2", "S2", S2), ("reference", "other tasks nonrobust in >= 3 networks", tuple(ids[i] for i in np.flatnonzero((kN >= 3) & ~np.isin(ids, S1))))]
    sets += [("reference", "3 random nonrobust in >= 2 networks #%d" % k, tuple(r7.choice(pool, 3, replace=False))) for k in range(3)]
    six = [T for T in itertools.combinations(N12, 6) if set(T) != set(S2)]; r6 = np.random.default_rng(3406)
    sets += [("triple", "", T) for T in itertools.combinations(N12, 3) if set(T) != set(S1)] + [("six", "", six[j]) for j in r6.choice(len(six), n_six, replace=False)]
    t1 = time.time(); R = []
    for k in range(0, len(sets), 48):
        if time.time() - t1 > budget:
            pr("\nbudget reached: the control stops after %d of %d sets" % (len(R), len(sets))); break
        R += Parallel(n_jobs=n_jobs)(delayed(ctrl_job)(w, T) for _, _, T in sets[k:k + 48])
    rec = []
    for (kind, nm, T), s in zip(sets, R):
        e = P.block(np.isin(ids, list(T)), dup); y = np.where(e, -1, Y0["olmo"]); idx = np.flatnonzero(y >= 0)
        rec.append(dict(kind=kind, name=nm, tasks=[t[:12] for t in T], excluded=int(e.sum()), rows_out=gone(e, "olmo"), left=int((y == 1).sum()),
                        L=float(A(s["L"], y, idx)[0]), final=float(A(s["final"], y, idx)[0])))
    res["control"] = rec
    pr("\n== control: the Olmo model refitted with %d sets of tasks excluded in every network (%.0fs) ==" % (len(rec), time.time() - t1))
    pr("  S1 here: L %.3f, final %.3f (the run above: %.3f, %.3f)" % (rec[0]["L"], rec[0]["final"], res["S1"]["olmo"]["auc"][0],
                                                                        res["S1"]["olmo"]["auc"][res["S1"]["olmo"]["names"].index("final")]))
    for d in rec[2:6]:
        pr("  reference %-42s %s: rows out %d, L %.3f, final %.3f" % (d["name"], d["tasks"], d["rows_out"], d["L"], d["final"]))
    res["control_summary"] = {}
    for kind, ref in (("triple", rec[0]), ("six", rec[1])):
        D = [d for d in rec if d["kind"] == kind]
        if not D:
            continue
        ro = np.array([d["rows_out"] for d in D]); out_ = res["control_summary"][kind] = {"n": len(D)}
        pr("\n  %ss of Olmo's 12 nonrobust tasks other than %s: %d; nonrobust rows of the other networks out of L %d ... %d (%s %d)" % (
            kind, "S1" if kind == "triple" else "S2", len(D), ro.min(), ro.max(), "S1" if kind == "triple" else "S2", ref["rows_out"]))
        for s in ("L", "final"):
            x = np.array([d[s] for d in D]); b1, b0 = np.polyfit(ro, x, 1); rs = x - (b0 + b1 * ro); r0 = ref[s] - (b0 + b1 * ref["rows_out"])
            out_[s] = dict(q=np.percentile(x, [0, 5, 25, 50, 75, 95, 100]).tolist(), pct=float((x <= ref[s]).mean()), slope=float(b1),
                           at_ref=float(b0 + b1 * ref["rows_out"]), resid=float(r0), resid_pct=float((rs <= r0).mean()))
            pr("    %-6s min / 5 / 25 / 50 / 75 / 95%% / max %s | %s %.3f: share of sets with AUC <= it %.3f | linear in rows out: %+.4f per row, "
               "at %d rows %.3f, %s %+.3f below the line, share of sets as far below %.3f" % (
                   s, " / ".join("%.3f" % q for q in out_[s]["q"]), ref["kind"], ref[s], out_[s]["pct"], b1, ref["rows_out"], out_[s]["at_ref"],
                   ref["kind"], -r0, out_[s]["resid_pct"]))
        if kind == "triple":
            pr("    mean AUC by the nonrobust rows out of L (sets: L / final): " + "; ".join(
                "%d rows %d sets %.3f / %.3f" % (k, (ro == k).sum(), np.mean([d["L"] for d in D if d["rows_out"] == k]),
                                                np.mean([d["final"] for d in D if d["rows_out"] == k])) for k in np.unique(ro)))
            for d in D:
                if d["rows_out"] == ref["rows_out"]:
                    pr("    as many rows out as S1: %s L %.3f, final %.3f" % (d["tasks"], d["L"], d["final"]))
            pr("    which task makes a triple bad - mean AUC of the triples with / without it (L; final), the task's verdict and the other networks where it is nonrobust:")
            out_["tasks"] = {}
            for t in sorted(N12, key=lambda t: np.mean([d["final"] for d in D if t[:12] in d["tasks"]])):
                w_, wo = [d for d in D if t[:12] in d["tasks"]], [d for d in D if t[:12] not in d["tasks"]]
                mm = [(np.mean([d[s] for d in w_]), np.mean([d[s] for d in wo])) for s in ("L", "final")]; out_["tasks"][t] = [x for q in mm for x in q]
                pr("      %-30s %-9s %d | L %.3f / %.3f; final %.3f / %.3f" % (t, task_verdict(t) or "-", kN[list(ids).index(t)] - 1, *mm[0], *mm[1]))
            for p in itertools.combinations(S1, 2):
                q = [d for d in D if all(t[:12] in d["tasks"] for t in p)]
                pr("    triples with both %s and %s (%d): L %.3f, final %.3f" % (p[0][:12], p[1][:12], len(q), np.mean([d["L"] for d in q]), np.mean([d["final"] for d in q])))
            pr("    the 10 triples with the lowest final model: " + "; ".join("%s %.3f" % ("+".join(t[4:8] if t.startswith("src") else t[5:9] for t in d["tasks"]), d["final"])
                                                                      for d in sorted(D, key=lambda d: d["final"])[:10]))
    json.dump(res, open(os.path.join(out, "shared34_clean.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("saved %.0fs" % (time.time() - t0))


VERSIONS = (("label files", ()), ("A", ("changed", "obscured")), ("B", ("changed", "obscured", "ambiguous source", "disputed")))
THR = ("0.10", "0.20", "0.30")
EX33 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "33-cross-lr")
MAIN = {"deepseek": ("L k=50", "DeepSeek ours", "DeepSeek ours z", "DeepSeek 0.20", "DeepSeek 0.20 z", "DeepSeek 0.30", "DeepSeek 0.30 z"),
        "qwen": ("L k=50", "Qwen 0.20", "Qwen 0.20 z", "Qwen 0.30", "Qwen 0.30 z")}


def with_labels(w, Y):
    """the world with the labels Y = {network: {threshold: labels}} in place of those of the label files; the target's own labels
    follow, as in cross33.world (Qwen: tasks without the Qwen model's inputs are no test tasks)"""
    v = dict(w); t = w["target"]; v["Y"] = Y; yt = {k: y.copy() for k, y in Y[t].items()}
    if t == "qwen":
        q = {r["task_id"] for r in csv.DictReader(open(X.QTAB, encoding="utf-8"))}
        for k in yt:
            yt[k][[i not in q for i in w["c"]["ids"]]] = -1
    v["yt"] = yt; v["lab"] = np.flatnonzero(yt["0.20"] >= 0)
    v["loo"] = np.flatnonzero((yt["0.20"] >= 0) | ((yt["0.30"] >= 0) if t != "olmo" else False))
    return v


def relabel(out, n_jobs=8, n_boot=2000, models=1):
    """the organizer labels (.10 / .20 / .30) of all four networks recomputed from the answers without the broken variants - A:
    'changed' and 'obscured' left out; B: also 'ambiguous source' and 'disputed' - and the models re-evaluated on them: T2 of all four
    targets and the Olmo model (trio and signs refitted in every fold; the fixed parts of the final model were chosen on the old
    labels), the DeepSeek / Qwen models of exp 33 (cross33.fold, unchanged, with the new labels), and every triple of Olmo's nonrobust
    tasks under A excluded everywhere as in clean. 'label files': nothing left out - the labels must equal the files"""
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; ids, src, dup = c["ids"], c["src"], c["dup"]; n = len(ids)
    log = open(os.path.join(out, "shared34_relabel.log"), "w", encoding="utf-8"); res = {"ids": list(ids)}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    A = lambda R, y, idx: P.auc_src(np.atleast_2d(R), idx, y[idx], src[idx])
    C, orig, byt = conditions(); ans = {m: grades(m) for m in NETS}; vid = {cid: x["variant_id"] for cid, x in C.items()}
    cid_of = {v: cid for cid, v in vid.items() if v}; LAB, DRP = {}, {}
    for v, kinds in VERSIONS:
        skip = {cid_of[x] for x, k in VERDICT.items() if k in kinds}
        DRP[v] = {m: [org_label(ans[m], orig, byt, t, skip) for t in ids] for m in NETS}
        LAB[v] = {m: {thr: np.array([org_label(ans[m], orig, byt, t, skip, float(thr))[0] for t in ids]) for thr in THR} for m in NETS}
    pr("grades loaded %.0fs. Labels recomputed from all answers vs the label files, tasks that differ: %s" % (time.time() - t0, "; ".join(
        "%s %s" % (m, "/".join(str(int((LAB["label files"][m][thr] != w["Y"][m][thr]).sum())) for thr in THR)) for m in NETS)))
    res["labels"] = {v: {m: {thr: LAB[v][m][thr].tolist() for thr in THR} for m in NETS} for v, _ in VERSIONS}

    # the labels before and after
    pr("\n== labels .20: robust / nonrobust / excluded, and the tasks that change (label, max_drop and its type: before -> after) ==")
    res["changed"] = {}
    for v, kinds in VERSIONS[1:]:
        pr("  version %s (left out: %s; %d variants)" % (v, ", ".join(kinds), sum(k in kinds for k in VERDICT.values())))
        for m in NETS:
            y0, y1 = LAB["label files"][m]["0.20"], LAB[v][m]["0.20"]; ch = np.flatnonzero(y0 != y1); cnt = lambda y: "%d / %d / %d" % ((y == 0).sum(), (y == 1).sum(), (y == -1).sum())
            res["changed"]["%s %s" % (v, m)] = [[ids[i], int(y0[i]), int(y1[i]), float(DRP["label files"][m][i][1]), float(DRP[v][m][i][1]), DRP[v][m][i][2]] for i in ch]
            pr("    %-8s %s -> %s | %s" % (m, cnt(y0), cnt(y1), "; ".join("%s %s %.3f -> %s %.3f %s" % (
                ids[i][:12], CH[y0[i]], DRP["label files"][m][i][1], CH[y1[i]], DRP[v][m][i][1], DRP[v][m][i][2]) for i in ch) or "none"))
    # does a label that stays nonrobust rest on variants nobody read (the worst type without its read variants drops < 0.20)?
    pr("\n  labels that stay nonrobust after the broken variants are left out, but rest on unread variants of their worst type:")
    flag = []
    for v, kinds in VERSIONS[1:]:
        touched = {x.split(":")[0] for x, k in VERDICT.items() if k in kinds}
        for m in NETS:
            for t in sorted(touched):
                i = list(ids).index(t)
                if LAB[v][m]["0.20"][i] != 1:
                    continue
                wt = DRP[v][m][i][2]; rd = [cid for cid in byt[(t, wt)] if vid[cid] in VERDICT and VERDICT[vid[cid]] not in kinds]
                a = [x for cid in rd for x in ans[m][cid]]
                if not a or np.mean(ans[m][orig[t]]) - np.mean(a) < 0.2 - 1e-9:
                    flag.append([v, m, t, wt, [vid[cid] for cid in byt[(t, wt)] if vid[cid] not in VERDICT and np.mean(ans[m][cid] or [1]) < 1]])
    for f in flag:
        pr("    %s %-8s %s %s: unread failed variants %s" % tuple(f))
    pr("    none" if not flag else ""); res["unread"] = flag
    if not models:
        json.dump(res, open(os.path.join(out, "shared34_relabel.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
        return

    # T2 and the Olmo model on every version of the labels
    blocks = np.unique(dup); mem = [np.flatnonzero(dup == b) for b in blocks]
    rngb = np.random.default_rng(35); BB = [np.concatenate([mem[p] for p in rngb.integers(0, len(blocks), len(blocks))]) for _ in range(n_boot)]
    fm = os.path.join(out, "shared34.json"); main = json.load(open(fm, encoding="utf-8")) if os.path.exists(fm) else None; res["models"] = {}
    for v, _ in VERSIONS:
        wv = with_labels(w, LAB[v])
        r = res["models"][v] = evaluate(wv, BB, n_jobs, n_boot, pr, metrics=True, header=lambda Y, v=v: "\n== labels: %s (%.0fs); nonrobust: %s ==" % (
            v, time.time() - t0, ", ".join("%s %d" % (m, (Y[m] == 1).sum()) for m in NETS)))
        if v == "label files" and main:
            da = max(np.abs(np.array(r[t]["auc"][:len(main["T2"][t]["auc"])]) - main["T2"][t]["auc"]).max() for t in NETS)
            dc = max(abs(r["pooled"][k][j] - main["T2_pooled"][k][j]) for k in T2L for j in range(3))
            pr("  self-check against the main run: largest |difference| of the T2 AUCs %.1e, of the pooled differences %.1e; Olmo L / final / final "
               "without L %.3f / %.3f / %.3f (exp 32: 0.814 / 0.886 / 0.890)" % (da, dc, *(r["olmo"]["metrics"][k][0] for k in ("own", "final", "final without L"))))

    # the DeepSeek and Qwen models of exp 33 with the new labels (their code unchanged: cross33.fold on a world with the new labels)
    res["exp33"] = {}
    for t in ("deepseek", "qwen"):
        w0 = X.world(t); z33 = np.load(os.path.join(EX33, "cross33_%s.npz" % t)); n33 = list(z33["names"]); dt = w0["c"]["dup"]
        for v, _ in VERSIONS:
            wv = with_labels(w0, LAB[v]); t1 = time.time()
            LO = Parallel(n_jobs=n_jobs)(delayed(X.fold)(wv, dt == dt[i], np.array([i]), 5000 + i) for i in wv["loo"])
            S = np.full((len(MAIN[t]), n), np.nan); S[:, wv["loo"]] = np.array([[r[0][k][0] for r in LO] for k in MAIN[t]])
            y2 = wv["yt"]["0.20"]; l2 = np.flatnonzero(y2 >= 0); bs = np.array([A(S, y2, b) for b in strata(2 * y2 + src, l2, n_boot, 33)])
            r = res["exp33"]["%s %s" % (t, v)] = {}
            pr("\n== %s models of exp 33, labels %s: %d leave-one-out folds, %.0fs; nonrobust at .20 / .30: %d / %d ==" % (
                t, v, len(LO), time.time() - t1, (y2 == 1).sum(), (wv["yt"]["0.30"] == 1).sum()))
            for thr in ("0.20", "0.30"):
                yv = wv["yt"][thr]; au, ll = L.metrics(S, yv, src); fa = [X.fa70(s[yv >= 0], yv[yv >= 0]) for s in S]
                for j, k in enumerate(MAIN[t]):
                    r.setdefault(k, {})[thr] = [float(au[j]), float(ll[j]), int(fa[j])] + (list(map(float, ci(bs[:, j]))) if thr == "0.20" else [])
            for k in MAIN[t]:
                pr("  %-18s labels .20: AUC %.3f [%.3f; %.3f], LL %+.1f%%, FA70 %d | .30: AUC %.3f, LL %+.1f%%, FA70 %d" % (
                    k, *(r[k]["0.20"][q] for q in (0, 3, 4, 1, 2)), *r[k]["0.30"]))
            if v == "label files":
                dev = max(np.nanmax(np.abs(S[j, wv["loo"]] - z33["loo"][n33.index(k), wv["loo"]])) for j, k in enumerate(MAIN[t]))
                pr("  self-check: the same leave-one-out scores as exp 33, largest |difference| %.1e" % dev)

    # sparsity on the clean labels: every triple of Olmo's nonrobust tasks under A excluded everywhere, as in clean
    wA = with_labels(w, LAB["A"]); YA = LAB["A"]; NA = [ids[i] for i in np.flatnonzero(YA["olmo"]["0.20"] == 1)]
    tri = list(itertools.combinations(NA, 3)); t1 = time.time()
    R = Parallel(n_jobs=n_jobs)(delayed(ctrl_job)(wA, T) for T in tri); rec = []
    for T, s in zip(tri, R):
        e = P.block(np.isin(ids, list(T)), dup); y = np.where(e, -1, YA["olmo"]["0.20"]); idx = np.flatnonzero(y >= 0)
        rec.append(dict(tasks=[t[:12] for t in T], rows_out=int(sum((YA[m]["0.20"][e] == 1).sum() for m in NETS[1:])),
                        L=float(A(s["L"], y, idx)[0]), final=float(A(s["final"], y, idx)[0])))
    base = res["models"]["A"]["olmo"]["metrics"]; b0 = {"L": base["own"][0], "final": base["final"][0]}; res["triples_A"] = rec
    pr("\n== version A: every triple of Olmo's %d nonrobust tasks excluded everywhere (%d triples, %.0fs); with all of them: L %.3f, final %.3f ==" % (
        len(NA), len(tri), time.time() - t1, b0["L"], b0["final"]))
    for s in ("L", "final"):
        x = np.array([d[s] for d in rec]); lo = min(rec, key=lambda d: d[s])
        pr("  %-6s min / 5 / 25 / 50 / 75 / 95%% / max %s; triples below 0.70: %d; the worst %s %.3f (%+.3f)" % (
            s, " / ".join("%.3f" % q for q in np.percentile(x, [0, 5, 25, 50, 75, 95, 100])), (x < 0.70).sum(), "+".join(lo["tasks"]), lo[s], lo[s] - b0[s]))
    pr("  which task makes a triple bad - mean AUC of the triples with / without it (L; final):")
    for t in sorted(NA, key=lambda t: np.mean([d["final"] for d in rec if t[:12] in d["tasks"]])):
        mm = [(np.mean([d[s] for d in rec if t[:12] in d["tasks"]]), np.mean([d[s] for d in rec if t[:12] not in d["tasks"]])) for s in ("L", "final")]
        pr("    %-30s %-9s | L %.3f / %.3f; final %.3f / %.3f" % (t, task_verdict(t) or "-", *mm[0], *mm[1]))
    pr("  the 5 triples with the lowest final model: " + "; ".join("%s %.3f (L %.3f)" % ("+".join(d["tasks"]), d["final"], d["L"]) for d in sorted(rec, key=lambda d: d["final"])[:5]))
    json.dump(res, open(os.path.join(out, "shared34_relabel.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("saved %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "relabel":
        relabel(a[2], *(int(x) for x in a[3:]))
    elif a[1] == "review":
        review(a[2])
    elif a[1] == "clean":
        clean(a[2], *(int(x) for x in a[3:]))
    elif a[1] == "variants":
        variants(a[2])
    else:
        run(a[1], int(a[2]) if len(a) > 2 else 8, int(a[3]) if len(a) > 3 else 30, int(a[4]) if len(a) > 4 else 2000)
