"""Exp 49: which score predicts the ORGANIZERS' labels best, honestly (train-main-v2 rows of the four Small networks).
Rows: A:/Datasets/AIMO/official-labels/train_main_v2_mapped.csv, the four networks, task in split46's list for that network.
  strict coding (main): nonrobust = is_robust "False" (12), robust = "True" (31); the 6 grey rows (is_robust empty, max_drop .11-.24)
  are neither and are dropped. Sensitivity: 49 rows with grey = nonrobust (exp 48 coding) and grey = robust (literal "== False").
Score of a row = percentile rank of the candidate score among the network's own tasks (population standardisation, label-free);
  higher = nonrobust. Pooled AUC = all row pairs (networks on one scale); within AUC = pairs inside a network only.
  accuracy at half: a row is flagged nonrobust when its percentile > 0.5 (the network flags the top half of its tasks).
Candidates (nothing is fitted on the official labels unless marked LOPO):
  c1  exp 41 final model, final_predictions.csv p_nonrobust_in_sample (version as off47.py)
  c2  exp 46 prefix model, record p_in_sample, K = 4096 / 8192 (task ids from p_in_sample_task_ids)
  c3  perturbation columns of exp 47 in the teammate's direction (tm: higher -> robust, so the score is -tm); diff_hid, typos_hid2 the same
      direction by analogy (stronger reaction -> robust). The method and z constants of tm were tuned by the teammate on these labels.
  c4  LOPO: single features of the exp 46 prefix tables (K = 4096 / 8192; seed-dependent columns excluded), the top m <= 3 columns by the
      training rows' AUC (pooled over the networks by within-network pairs, or per network), sign from the training rows, z-sum
  c3n LOPO: the same selection among the perturbation columns p47_* (K 512 / 2048)
  c5  z-average (normal scores inside the network) of c1 or c2 with tm
LOPO = leave one problem out (group = task_id over the networks): selection and sign use only the rows of the other problems; the
selected columns score all tasks of the network, the held-out row gets the percentile rank of its task.
Extras: label-permutation nulls (within network) for the selection candidates, cluster bootstrap over problems (CI and paired
differences), permutation p and best-of-k null for the fixed candidates. No problem texts are read or written.
usage: off49.py [n_null=200] [n_boot=2000]"""
import os, sys, re, csv, json, pickle, time, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
from scipy.stats import rankdata, norm

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "geometry", "final-models"))
import select46 as S

EXP = os.path.join(ROOT, "experiments", "geometry", "49-official-train")
FM = os.path.join(ROOT, "experiments", "geometry", "final-models")
TM = r"A:\Datasets\AIMO\official-labels\train_main_v2_mapped.csv"
B = r"A:\Datasets\AIMO\lastlayer"
NETS = ("qwen", "skywork", "olmo", "deepseek")
MID = {"qwen": "Qwen/Qwen3.5-4B", "skywork": "Skywork/Skywork-OR1-Math-7B", "olmo": "allenai/Olmo-3-7B-Think",
       "deepseek": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}
VER = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10", "skywork": "L3 .20"}
EXCL = re.compile(r"_dsur|_z|_ex|_x|_ph|rand|_align|^n46_")
PERT_SKIP = ("p47_nvar", "p47_cover", "p47_nchg", "p47_prompt", "p47_len")
SEED = 49


# ---------------- small helpers ----------------
def pr(v):
    """percentile rank (rank - .5) / n among the finite values; nan stays nan"""
    v = np.asarray(v, float); out = np.full(len(v), np.nan); f = np.isfinite(v)
    out[f] = (rankdata(v[f]) - 0.5) / f.sum()
    return out


def nz(v):
    """normal scores of the percentile ranks (label-free, inside the network); nan stays nan"""
    p = pr(v); f = np.isfinite(p); out = np.full(len(p), np.nan); out[f] = norm.ppf(p[f])
    return out


def auc(x, y):
    """all-pairs AUC, ties .5; y in {0, 1}"""
    p, n = x[y == 1], x[y == 0]
    if not len(p) or not len(n):
        return float("nan")
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def pairs(x, y):
    p, n = x[y == 1], x[y == 0]
    return float((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()), float(len(p) * len(n))


# ---------------- world ----------------
SP = S.split()["nets"]
IDS = {n: SP[n]["task_id"] for n in NETS}
IX = {n: {t: i for i, t in enumerate(IDS[n])} for n in NETS}


def official_rows():
    rows = []
    inv = {v: k for k, v in MID.items()}
    for r in csv.DictReader(open(TM, encoding="utf-8")):
        net = inv.get(r["model_id"])
        if net is None or r["task_id"] not in IX[net]:
            continue
        rows.append(dict(net=net, task=r["task_id"], i=IX[net][r["task_id"]], raw={"True": 0, "False": 1, "": -1}[r["is_robust"]]))
    return rows


def codings(rows):
    raw = np.array([r["raw"] for r in rows])
    return {"strict43": raw.copy(), "grey_N49": np.where(raw < 0, 1, raw), "grey_R49": np.where(raw < 0, 0, raw)}


def col_by_ids(table, ids):
    return np.array([table.get(t, np.nan) for t in ids], float)


def read_pert(net, name="pert47.csv"):
    rows = list(csv.DictReader(open(os.path.join(B, net + "-pert", name), encoding="utf-8")))
    cols = [c for c in rows[0] if c != "task_id"]
    out = {}
    for c in cols:
        d = {}
        for r in rows:
            try:
                d[r["task_id"]] = float(r[c]) if r[c] not in ("", "nan") else np.nan
            except ValueError:
                d[r["task_id"]] = np.nan
        out[c] = col_by_ids(d, IDS[net])
    return out


def load_scores():
    """raw (higher = nonrobust) score arrays over the network's 209 task ids, nan = not computed"""
    raw = {}
    pred = {}
    for r in csv.DictReader(open(os.path.join(FM, "final_predictions.csv"), encoding="utf-8")):
        if r["version"] == VER[r["network"]]:
            pred[(r["network"], r["task_id"])] = float(r["p_nonrobust_in_sample"])
    raw["c1_exp41"] = {n: np.array([pred.get((n, t), np.nan) for t in IDS[n]]) for n in NETS}
    for K in (4096, 8192):
        d = {}
        for n in NETS:
            rec = pickle.load(open(os.path.join(FM, "prefix", "final_%s_k%d.pkl" % (n, K)), "rb"))["record"]
            m = dict(zip(rec["p_in_sample_task_ids"], rec["p_in_sample"]))
            d[n] = np.array([m.get(t, np.nan) for t in IDS[n]])
        raw["c2_k%d" % K] = d
    pert = {n: read_pert(n) for n in NETS}
    raw["c3_tm512"] = {n: -pert[n]["p47_tm_k512"] for n in NETS}
    raw["c3_tm2048"] = {n: -pert[n]["p47_tm_k2048"] for n in NETS}
    raw["c3_dhid512"] = {n: -pert[n]["p47_diff_hid_k512"] for n in NETS}
    raw["c3_dhid2048"] = {n: -pert[n]["p47_diff_hid_k2048"] for n in NETS}
    raw["c3_typos2048"] = {n: -pert[n]["p47_typos_hid2_k2048"] for n in NETS}
    return raw, pert


def shared_matrix(tables):
    """tables: net -> {column: raw values}; columns present in all networks -> names, net -> (n_tasks, C) normal scores"""
    shared = sorted(set.intersection(*[set(t) for t in tables.values()]))
    return shared, {n: np.column_stack([S.nscore(tables[n][c]) for c in shared]) for n in NETS}


def prefix_tables(K):
    out = {}
    for n in NETS:
        raw, _ = S.load(n, K)
        out[n] = {c: v for c, v in raw.items() if not EXCL.search(c)}
    return out


def pert_tables(pert):
    out = {}
    for n in NETS:
        d = {}
        for c, v in pert[n].items():
            if c.startswith("p47_") and not c.startswith(PERT_SKIP) and re.search(r"_k(512|2048)$", c) and np.isfinite(v).sum() >= 150 \
                    and np.nanstd(v) > 0:
                d[c] = v
        out[n] = d
    return out


# ---------------- evaluation ----------------
class Rows:
    """eval rows as arrays: net index, task index, problem id"""
    def __init__(self, rows):
        self.rows = rows; self.net = np.array([NETS.index(r["net"]) for r in rows]); self.i = np.array([r["i"] for r in rows])
        probs = sorted({r["task"] for r in rows}); self.prob = np.array([probs.index(r["task"]) for r in rows]); self.n_prob = len(probs)

    def values(self, score):
        """score: net -> percentile array over the network's tasks -> row vector"""
        return np.array([score[NETS[g]][i] for g, i in zip(self.net, self.i)])


def evaluate(x, y, net):
    m = (y >= 0) & np.isfinite(x); x, y, net = x[m], y[m], net[m]
    out = dict(n=int(m.sum()), N=int((y == 1).sum()), pooled_auc=auc(x, y))
    num = den = 0.0; per = {}
    for g in range(4):
        k = net == g
        per[NETS[g]] = auc(x[k], y[k])
        if (y[k] == 1).any() and (y[k] == 0).any():
            a, b = pairs(x[k], y[k]); num += a; den += b
    out["within_auc"] = num / den; out["per_net"] = per
    flag = x > 0.5; out["acc_half_pop"] = float((flag == (y == 1)).mean())
    out["ba_half_pop"] = float((flag[y == 1].mean() + (~flag[y == 0]).mean()) / 2)
    fr = np.zeros(len(x), bool)                      # rows version: the network flags the top half of ITS evaluation rows
    for g in range(4):
        k = np.flatnonzero(net == g)
        if len(k):
            fr[k] = (rankdata(x[k]) - 0.5) / len(k) > 0.5
    out["acc_half"] = float((fr == (y == 1)).mean()); out["ba_half"] = float((fr[y == 1].mean() + (~fr[y == 0]).mean()) / 2)
    out["acc_half_net"] = {NETS[g]: float((fr[net == g] == (y[net == g] == 1)).mean()) for g in range(4) if (net == g).any()}
    return out


# ---------------- LOPO selection ----------------
def usums(X, y):
    """Mann-Whitney U of every column of X for y in {0, 1}, and the number of pairs"""
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    Rk = rankdata(X, axis=0)
    return Rk[y == 1].sum(0) - n1 * (n1 + 1) / 2, n1 * n0


def select(XR, y, net, tr, m, mode):
    """per network (cols, signs): top-m columns by |AUC - .5| of the training rows; pool = within-network pairs summed over the networks"""
    parts = {g: usums(XR[tr & (net == g)], y[tr & (net == g)]) for g in range(4)}
    parts = {g: v for g, v in parts.items() if v is not None}
    if not parts:
        return {g: None for g in range(4)}
    U = sum(v[0] for v in parts.values()); N = sum(v[1] for v in parts.values()); A_pool = U / N
    def pick(a):
        top = np.argsort(-np.abs(a - 0.5), kind="stable")[:m]
        s = np.sign(a[top] - 0.5); s[s == 0] = 1
        return top, s
    sel = {}
    for g in range(4):
        sel[g] = pick(parts[g][0] / parts[g][1]) if (mode == "net" and g in parts) else pick(A_pool)
    return sel


def lopo(XR, Zfull, R, y, m, mode):
    """out-of-problem percentile score for every row (rows of the held-out problem scored by the selection of the other problems)"""
    oof = np.full(len(y), np.nan); picks = []
    for g in range(R.n_prob):
        te = R.prob == g; tr = (R.prob != g) & (y >= 0)
        sel = select(XR, y, R.net, tr, m, mode)
        if mode == "pool" and sel[0] is not None:
            picks.append([int(c) for c in sel[0][0]])
        for net in set(R.net[te]):
            if sel[net] is None:
                oof[te & (R.net == net)] = 0.5; continue
            cols, sg = sel[net]; p = pr(Zfull[NETS[net]][:, cols] @ sg)
            k = te & (R.net == net); oof[k] = p[R.i[k]]
    return oof, picks


def permute_within(y, net, rng):
    yp = y.copy()
    for g in range(4):
        k = np.flatnonzero((net == g) & (y >= 0)); yp[k] = y[k][rng.permutation(len(k))]
    return yp


# ---------------- bootstrap / permutation ----------------
def boot(X, y, R, names, n_boot, rng, ref):
    """cluster bootstrap over problems; X: (rows, candidates) percentile scores; returns CI of the pooled AUC, of the difference to ref"""
    keep = np.flatnonzero(y >= 0); probs = np.unique(R.prob[keep]); idx = {p: keep[R.prob[keep] == p] for p in probs}
    res = np.full((n_boot, len(names)), np.nan)
    for b in range(n_boot):
        pick = rng.choice(probs, len(probs)); rows = np.concatenate([idx[p] for p in pick]); yy = y[rows]
        if (yy == 1).sum() == 0 or (yy == 0).sum() == 0:
            continue
        for j in range(len(names)):
            res[b, j] = auc(X[rows, j], yy)
    out = {}; r = names.index(ref)
    for j, nm in enumerate(names):
        a = res[:, j]; d = a - res[:, r]; ok = np.isfinite(a)
        out[nm] = dict(ci=[float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))], se=float(np.nanstd(a)),
                       diff_ref_mean=float(np.nanmean(d)), diff_ref_ci=[float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                       p_better_than_ref=float(np.nanmean(d > 0)))
    return out


def perm_fixed(X, y, R, names, n_perm, rng):
    """within-network label permutations for the fixed candidates: one-sided p of each pooled AUC and the best-of-k null"""
    m = y >= 0; obs = np.array([auc(X[m, j], y[m]) for j in range(len(names))]); mx = []; cnt = np.zeros(len(names)); yy = y[m]; net = R.net[m]; Xm = X[m]
    for _ in range(n_perm):
        yp = permute_within(yy, net, rng); a = np.array([auc(Xm[:, j], yp) for j in range(len(names))]); cnt += a >= obs; mx.append(a.max())
    mx = np.array(mx)
    return dict(p={nm: float((cnt[j] + 1) / (n_perm + 1)) for j, nm in enumerate(names)}, best_of_k_mean=float(mx.mean()),
                best_of_k_p95=float(np.percentile(mx, 95)), k=len(names), n_perm=n_perm)


# ---------------- main ----------------
def main(n_null=200, n_boot=2000):
    n_null = int(n_null); n_boot = int(n_boot); t0 = time.time(); rng = np.random.default_rng(SEED)
    rows = official_rows(); R = Rows(rows); Y = codings(rows); y = Y["strict43"]
    log = open(os.path.join(EXP, "off49.log"), "w", encoding="utf-8")
    def pt(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    pt("rows: %d on %d problems; strict %d (N %d, R %d), grey %d" % (len(rows), R.n_prob, (y >= 0).sum(), (y == 1).sum(), (y == 0).sum(), (y < 0).sum()))
    byn = {NETS[g]: dict(n=int((R.net[y >= 0] == g).sum()), N=int(((R.net == g) & (y == 1)).sum()), grey=int(((R.net == g) & (y < 0)).sum()))
           for g in range(4)}
    pt("by network:", byn)
    out = dict(rows=dict(total=len(rows), problems=int(R.n_prob), strict=int((y >= 0).sum()), N=int((y == 1).sum()), by_net=byn), codings=list(Y))
    # agreement of our own labels with the official ones
    ag = {}
    for lab in ("y10", "y20"):
        yo = np.array([SP[r["net"]][lab][r["i"]] for r in rows]); m = (y >= 0) & (yo >= 0)
        ag[lab] = dict(n=int(m.sum()), auc=auc(yo[m].astype(float), y[m]), ours_excluded=int(((y >= 0) & (yo < 0)).sum()))
    out["agreement_our_labels"] = ag; pt("our labels as a score for the official (strict):", ag)

    # ---- fixed candidates ----
    raw, pert = load_scores()
    pop = {n: np.all([np.isfinite(raw[k][n]) for k in ("c1_exp41", "c2_k4096", "c2_k8192", "c3_tm512", "c3_tm2048")], axis=0) for n in NETS}
    pt("population (tasks with all main scores):", {n: int(pop[n].sum()) for n in NETS})
    inpop = np.array([pop[NETS[g]][i] for g, i in zip(R.net, R.i)])
    if not inpop.all():
        pt("WARNING: eval rows outside the common population:", int((~inpop).sum()))
    cand = {}
    for k, d in raw.items():
        base = {n: np.where(pop[n], d[n], np.nan) for n in NETS}
        cand[k] = dict(z={n: nz(base[n]) for n in NETS}, p={n: pr(base[n]) for n in NETS})
    for a, b in (("c1_exp41", "c3_tm512"), ("c2_k8192", "c3_tm512"), ("c1_exp41", "c3_tm2048"), ("c2_k8192", "c3_tm2048")):
        key = "c5_%s+%s" % (a[3:], b[3:])
        zz = {n: (cand[a]["z"][n] + cand[b]["z"][n]) / 2 for n in NETS}
        cand[key] = dict(z=zz, p={n: pr(zz[n]) for n in NETS})
    fixed = list(cand)
    X = {k: R.values(cand[k]["p"]) for k in fixed}
    X = {k: np.where(np.isfinite(v), v, 0.5) for k, v in X.items()}          # missing column (typos not applicable) = neutral, as z = 0
    for yc in Y.values():
        yc[~inpop] = -1                                                      # the same rows for every candidate
    y = Y["strict43"]; pt("strict rows used: %d (N %d)" % ((y >= 0).sum(), (y == 1).sum()))

    # ---- LOPO candidates ----
    sel_info = {}
    lopo_cfg = {}
    for K in (8192, 4096):
        shared, Zs = shared_matrix(prefix_tables(K)); pt("prefix K=%d: %d shared columns after exclusions" % (K, len(shared)))
        XRk = np.stack([Zs[NETS[g]][i] for g, i in zip(R.net, R.i)])
        for m in (3, 2, 1):
            for mode in ("pool", "net"):
                lopo_cfg["c4_k%d_m%d_%s" % (K, m, mode)] = dict(XR=XRk, Z=Zs, names=shared, m=m, mode=mode, K=K, fam="prefix")
    shared_p, Zp = shared_matrix(pert_tables(pert)); pt("perturbation family: %d shared columns" % len(shared_p))
    XRp = np.stack([Zp[NETS[g]][i] for g, i in zip(R.net, R.i)])
    for m in (3, 1):
        lopo_cfg["c3n_pert_m%d_pool" % m] = dict(XR=XRp, Z=Zp, names=shared_p, m=m, mode="pool", K=0, fam="pert")
    oof = {}; picks = {}
    for k, c in lopo_cfg.items():
        o, pk = lopo(c["XR"], c["Z"], R, y, c["m"], c["mode"]); oof[k] = o; picks[k] = pk
        from collections import Counter
        cc = Counter(c["names"][j] for p in pk for j in p).most_common(4)
        sel_info[k] = [(nm, cn) for nm, cn in cc]
    for k in lopo_cfg:
        X[k] = oof[k]
    allk = list(X); XM = np.column_stack([X[k] for k in allk])

    # ---- evaluation on the three codings ----
    res = {k: {} for k in allk}
    for cname, yc in Y.items():
        for k in allk:
            if k in lopo_cfg and cname != "strict43":
                c = lopo_cfg[k]; o, _ = lopo(c["XR"], c["Z"], R, yc, c["m"], c["mode"]); xv = o
            else:
                xv = X[k]
            res[k][cname] = evaluate(xv, yc, R.net)
    # ---- noise ----
    names_fixed = fixed
    ref = "c3_tm512"
    out["boot_strict"] = boot(XM, y, R, allk, n_boot, rng, ref)
    out["boot_strict_ref_tm2048"] = boot(XM, y, R, allk, n_boot, np.random.default_rng(SEED + 1), "c3_tm2048")
    out["perm_fixed_strict"] = perm_fixed(XM[:, :len(fixed)], y, R, names_fixed, 5000, rng)
    # null of the selection candidates (strict coding): permute the labels within network, rerun the whole LOPO
    nulls = {}
    heads = ["c4_k8192_m3_pool", "c4_k4096_m3_pool", "c4_k8192_m3_net", "c4_k8192_m1_pool", "c3n_pert_m3_pool", "c3n_pert_m1_pool"]
    for k in heads:
        c = lopo_cfg[k]; v = []
        for b in range(n_null):
            yp = permute_within(y, R.net, np.random.default_rng(SEED * 1000 + b)); o, _ = lopo(c["XR"], c["Z"], R, yp, c["m"], c["mode"])
            mm = yp >= 0; v.append(auc(o[mm], yp[mm]))
        v = np.array(v); obs = res[k]["strict43"]["pooled_auc"]
        nulls[k] = dict(n=n_null, mean20=float(v[:20].mean()), sd20=float(v[:20].std()), mean=float(v.mean()), sd=float(v.std()),
                        p95=float(np.percentile(v, 95)), p_obs=float((np.sum(v >= obs) + 1) / (len(v) + 1)), observed=obs)
        pt("null %-22s observed %.3f | null (20 perms) %.3f +- %.3f | null (%d) %.3f +- %.3f, 95%% %.3f, p %.3f (%.0fs)" % (
            k, obs, nulls[k]["mean20"], nulls[k]["sd20"], n_null, nulls[k]["mean"], nulls[k]["sd"], nulls[k]["p95"], nulls[k]["p_obs"], time.time() - t0))
    out["null_selection"] = nulls
    out["selected_columns"] = {k: v for k, v in sel_info.items() if k in heads or k.startswith("c4_k8192_m3")}
    # tm among its siblings (free sign, all strict rows)
    m = y >= 0; sib = []
    for j, c in enumerate(shared_p):
        xv = XRp[:, j]; a, b = 0.0, 0.0
        for g in range(4):
            k = m & (R.net == g)
            if (y[k] == 1).any() and (y[k] == 0).any():
                u, nn = pairs(xv[k], y[k]); a += u; b += nn
        sib.append(abs(a / b - 0.5))
    sib = np.array(sib); order = {c: s for c, s in zip(shared_p, sib)}
    out["tm_among_pert_columns"] = {c: dict(abs_dev=float(order[c]), rank=int((sib > order[c]).sum() + 1), of=len(sib))
                                    for c in ("p47_tm_k512", "p47_tm_k2048", "p47_diff_hid_k512", "p47_diff_hid_k2048", "p47_typos_hid2_k2048") if c in order}
    out["candidates"] = res
    # ---- c1 out of fold: exp 41 CV cache (8 repeats x 5 folds, model refitted without the fold), tasks with our labels only ----
    import glob
    oo = {}
    for n in NETS:
        W = np.load(os.path.join(B, n + "-pert", "world47.npz"), allow_pickle=True); ids = list(W["ids"]); acc = {}
        for f in sorted(glob.glob(os.path.join(ROOT, "experiments", "geometry", "41-final-models", "cache", n, "K5_r*_f*.pkl"))):
            d = pickle.load(open(f, "rb"))[VER[n]]
            for t, z in zip(d["te"], d["z"]):
                acc.setdefault(ids[t], []).append(float(z))
        oo[n] = np.array([np.mean(acc[t]) if t in acc else np.nan for t in IDS[n]])
    xo = R.values({n: pr(oo[n]) for n in NETS}); sub = np.isfinite(xo) & (y >= 0)
    sub_names = ["c1_exp41", "c2_k8192", "c3_tm512", "c3_tm2048", "c5_exp41+tm512", "c5_exp41+tm2048"]
    yS = np.where(sub, y, -1)
    out["c1_out_of_fold_subset"] = dict(n=int(sub.sum()), N=int((yS == 1).sum()), c1_oof=evaluate(xo, yS, R.net),
                                        same_rows={k: evaluate(X[k], yS, R.net) for k in sub_names})
    pt("\nc1 out of fold (exp 41 CV, mean of 8 repeats; rows with our labels only): n %d N %d pooled AUC %.3f | per net %s" % (
        sub.sum(), (yS == 1).sum(), out["c1_out_of_fold_subset"]["c1_oof"]["pooled_auc"],
        {k: (round(v, 2) if v == v else None) for k, v in out["c1_out_of_fold_subset"]["c1_oof"]["per_net"].items()}))
    for k in sub_names:
        pt("   same rows: %-18s pooled AUC %.3f" % (k, out["c1_out_of_fold_subset"]["same_rows"][k]["pooled_auc"]))
    # ---- replication of the prefix picks across K: the columns picked on the full strict data at one K, scored at the other K ----
    rep = {}
    for K0, K1 in ((4096, 8192), (8192, 4096)):
        c = lopo_cfg["c4_k%d_m3_pool" % K0]; sel = select(c["XR"], y, R.net, y >= 0, 3, "pool")[0]; cols = [c["names"][j] for j in sel[0]]
        other = lopo_cfg["c4_k%d_m3_pool" % K1]; nm1 = {nm: j for j, nm in enumerate(other["names"])}
        r = {}
        for K_, cc in ((K0, c), (K1, other)):
            idx = [cc["names"].index(nm) if nm in cc["names"] else None for nm in cols]
            if any(i is None for i in idx):
                continue
            sc = {n: pr(cc["Z"][n][:, idx] @ sel[1]) for n in NETS}
            r["K%d" % K_] = evaluate(R.values(sc), y, R.net)["pooled_auc"]
        rep["picked at K=%d" % K0] = dict(columns=cols, signs=[float(v) for v in sel[1]], in_sample_auc_by_K=r)
        pt("picked on all rows at K=%d: %s signs %s -> in-sample pooled AUC by K %s" % (K0, cols, [int(v) for v in sel[1]], r))
    out["prefix_pick_replication"] = rep
    out["rows_detail"] = [dict(net=r["net"], task=r["task"], raw=r["raw"], **{k: round(float(X[k][j]), 4) for k in fixed}) for j, r in enumerate(rows)]
    # ---- print the compact table ----
    def line(k, cn="strict43"):
        r = res[k][cn]; p = r["per_net"]
        return "%-26s %.3f (w %.3f) | %s | acc %.2f BA %.2f (pop %.2f/%.2f)" % (k, r["pooled_auc"], r["within_auc"], " ".join("%s %.2f" % (n[:2], p[n]) for n in NETS),
                                                              r["acc_half"], r["ba_half"], r["acc_half_pop"], r["ba_half_pop"])
    pt("\nSTRICT 43 rows (12 nonrobust): pooled AUC (within-network pairs) | per network qw sk ol de | accuracy at half, balanced accuracy")
    for k in allk:
        b = out["boot_strict"][k]
        pt(line(k) + " | CI %.2f-%.2f | vs tm512 %+.3f [%+.2f, %+.2f]" % (b["ci"][0], b["ci"][1], b["diff_ref_mean"], b["diff_ref_ci"][0], b["diff_ref_ci"][1]))
    for k in ("c5_exp41+tm512", "c5_k8192+tm512"):
        b = out["boot_strict"][k]; pt("combo vs tm512: %-16s diff %+.3f 95%% [%+.3f, %+.3f] P(diff>0) %.2f" % (k, b["diff_ref_mean"], b["diff_ref_ci"][0], b["diff_ref_ci"][1], b["p_better_than_ref"]))
    for k in ("c5_exp41+tm2048", "c5_k8192+tm2048"):
        b = out["boot_strict_ref_tm2048"][k]; pt("combo vs tm2048: %-16s diff %+.3f 95%% [%+.3f, %+.3f] P(diff>0) %.2f" % (k, b["diff_ref_mean"], b["diff_ref_ci"][0], b["diff_ref_ci"][1], b["p_better_than_ref"]))
    pt("fixed-candidate permutation p (within network, 5000):", {k: round(v, 3) for k, v in out["perm_fixed_strict"]["p"].items()},
       "best-of-%d null mean %.3f, 95%% %.3f" % (out["perm_fixed_strict"]["k"], out["perm_fixed_strict"]["best_of_k_mean"], out["perm_fixed_strict"]["best_of_k_p95"]))
    for cn in ("grey_N49", "grey_R49"):
        pt("\n%s (49 rows): pooled AUC" % cn)
        for k in allk:
            if k in fixed or k in heads:
                pt(line(k, cn))
    pt("selected columns (top 4 by frequency over folds):")
    for k, v in out["selected_columns"].items():
        pt("  ", k, v)
    pt("tm among its siblings:", out["tm_among_pert_columns"])
    json.dump(out, open(os.path.join(EXP, "off49.json"), "w"), indent=1, default=float)
    pt("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    os.makedirs(EXP, exist_ok=True)
    main(*sys.argv[1:])
