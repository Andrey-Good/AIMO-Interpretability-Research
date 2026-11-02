"""Exp 52 steps 2-3: the teammate's exact greedy-512 score (tm52.py, rows52.jsonl) against the organizers' labels, and honest combinations.
step2  rule raw > 0 -> robust on the decisive rows (strict: 12 nonrobust / 31 robust; grey = nonrobust or robust as sensitivity): pooled AUC, AUC of
       percentile ranks inside the network, accuracy / balanced accuracy of the FIXED rule, per network; correlation with the noisy version
       (exp 47 p47_tm_k512 / k2048, sampled trace + our prompt) on the same rows.
step3a linear fixed-threshold rule  c = raw - w * u  (> 0 -> robust), u = normal score of our label-free score over the network's 209 tasks
       (population standardisation, higher = nonrobust): u = exp 46 prefix K=8192 / 4096 (record p_in_sample), exp 41 final model (p_in_sample).
       w from a grid chosen inside an outer leave-one-problem-out loop (by training AUC, or by training balanced accuracy at the fixed threshold 0);
       held-out rows are scored with the chosen w. Permutation null: labels permuted inside the network, the whole loop re-run.
       Also the rank form (exp 49/51): normal scores inside the network over the 49 rows, equal weights, no fitting.
step3b nested search of exp 51 (search51.outer, the same recipes / inner CV) over the fixed-K token-robust prefix and perturbation-family columns of
       rows51.pkl, with the greedy tm forced as input (tm column replaced; all noisy tm columns removed from the pool); permutation null.
usage: an52.py step2 | step3a [n_perm] | step3b [n_perm] [jobs]      (--dry: fill missing greedy rows from the noisy score, code test only)"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np
from scipy.stats import rankdata, norm, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import off49 as O
import search51 as S51
S51.DUP_TM = ("pert|tm_stored2048", "pert|tm_v1", "pert|tm_all", "pert|tm_v2", "pert|tm_v2own")
EXP = os.path.join(O.ROOT, "experiments", "geometry", "52-greedy-tm")
NETS = O.NETS
DRY = "--dry" in sys.argv
CAP = 20.0
SRC = os.environ.get("SRC", "g512")         # g512: his raw score on the first 512 greedy tokens; g2048raw: the same formula (512 constants) on 2048;
                                            # g2048std: 2048 components standardised inside the network over the labelled rows (label-free)
SUF = ("_dry" if DRY else "") + ("" if SRC == "g512" else "_" + SRC)
MOLAB = os.path.join(EXP, "molab_rows.jsonl")


def _std_total(recs, comp):
    """his formula with the standardisation constants taken from the labelled rows of the network (mean / sd of the log components)"""
    out = {}
    for n in NETS:
        ks = [k for k in recs if k[0] == n and all(recs[k][comp].get(c) is not None for c in ("v1_hid", "v1_kl", "null3_hid", "null3_kl"))]
        M = {c: np.array([recs[k][comp][c] for k in ks], float) for c in ("v1_hid", "v1_kl", "null3_hid", "null3_kl")}
        z = {c: (M[c] - M[c].mean()) / (M[c].std() + 1e-12) for c in M}
        for j, k in enumerate(ks):
            out[k] = 0.5 * (z["v1_hid"][j] + z["v1_kl"][j]) - 0.5 * (z["null3_hid"][j] + z["null3_kl"][j])
    return out


def greedy_by_row(rows):
    """-> array over rows: the chosen greedy score (robust direction); nan where missing"""
    gr = {}
    if os.path.exists(MOLAB):
        import csv
        csvr = list(csv.DictReader(open(O.TM, encoding="utf-8"))); inv = {v: k for k, v in O.MID.items()}
        for l in open(MOLAB, encoding="utf-8"):
            l = l.strip()
            if not l.startswith("{"):
                continue
            r = json.loads(l)
            if "error" in r or "raw512" not in r:
                continue
            c = csvr[r["row"]]; assert c["model_id"] == r["model_id"]
            gr[(inv[c["model_id"]], c["task_id"])] = r
        assert len(set(gr)) == len(gr)
        if SRC == "g512":
            val = {k: r["raw512"] for k, r in gr.items()}
        elif SRC == "g2048raw":
            val = {k: r["raw2048"] for k, r in gr.items()}
        else:
            val = _std_total({k: {"c": r["c2048"]} for k, r in gr.items()}, "c")
    else:
        p = os.path.join(EXP, "rows52.jsonl"); val = {}
        if os.path.exists(p) and SRC == "g512":
            for l in open(p, encoding="utf-8"):
                r = json.loads(l); val[(r["net"], r["task"])] = r["raw"]
    return np.array([np.clip(val[(r["net"], r["task"])], -CAP, CAP) if (r["net"], r["task"]) in val else np.nan for r in rows]), gr


def world():
    rows = O.official_rows(); R = O.Rows(rows); cod = O.codings(rows)
    pert = {n: O.read_pert(n) for n in NETS}
    n512 = np.array([pert[r["net"]]["p47_tm_k512"][r["i"]] for r in rows]); n2048 = np.array([pert[r["net"]]["p47_tm_k2048"][r["i"]] for r in rows])
    g, gr = greedy_by_row(rows)
    if DRY:
        rng = np.random.default_rng(0); g = np.where(np.isnan(g), np.nan_to_num(n512) + rng.normal(0, 0.7, len(g)), g)
    raw, _ = O.load_scores()
    u = {}
    for k in ("c2_k8192", "c2_k4096", "c1_exp41"):
        u[k] = np.nan_to_num(R.values({n: O.nz(raw[k][n]) for n in NETS}), nan=0.0)      # population normal score, higher = nonrobust
    return dict(rows=rows, R=R, cod=cod, g=g, n512=n512, n2048=n2048, u=u, net=R.net, prob=R.prob, gr=gr)


def rule_stats(c, y, net):
    """c: robust-direction score, rule c > 0 -> robust; y 1 = nonrobust"""
    m = (y >= 0) & np.isfinite(c); c, y, net = c[m], y[m], net[m]; flag = c <= 0
    tp = int((flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum()); P = int((y == 1).sum()); N = int((y == 0).sum())
    out = dict(n=int(m.sum()), N=P, acc=(tp + tn) / len(y), ba=(tp / max(P, 1) + tn / max(N, 1)) / 2, tp=tp, fp=int((flag & (y == 0)).sum()), fn=P - tp, tn=tn,
               auc=O.auc(-c, y), per_net_auc={}, per_net_acc={}, per_net_n={})
    pn, pd = 0.0, 0.0
    for g in range(4):
        k = net == g
        if k.any():
            out["per_net_auc"][NETS[g]] = O.auc(-c[k], y[k]); out["per_net_acc"][NETS[g]] = float(((c[k] <= 0) == (y[k] == 1)).mean())
            out["per_net_n"][NETS[g]] = (int(k.sum()), int((y[k] == 1).sum()))
            if (y[k] == 1).any() and (y[k] == 0).any():
                a, b = O.pairs(-c[k], y[k]); pn += a; pd += b
    out["within_auc"] = pn / pd if pd else float("nan")
    return out


def step2():
    W = world(); net = W["net"]; res = {"coverage": {n: int(np.isfinite(W["g"][net == i]).sum()) for i, n in enumerate(NETS)}}
    have = np.isfinite(W["g"])
    for cname, y in W["cod"].items():
        res[cname] = {}
        yy = np.where(have, y, -1)                                                       # the same rows for all versions
        for nm, c in (("greedy", W["g"]), ("noisy_k512", W["n512"]), ("noisy_k2048", W["n2048"])):
            res[cname][nm] = rule_stats(c, yy, net)
    corr = {}
    for i, n in enumerate(NETS):
        k = (net == i) & have
        if k.sum() >= 4:
            corr[n] = dict(n=int(k.sum()), spearman_k512=float(spearmanr(W["g"][k], W["n512"][k]).correlation), spearman_k2048=float(spearmanr(W["g"][k], W["n2048"][k]).correlation),
                           sign_agree_k512=float(((W["g"][k] > 0) == (W["n512"][k] > 0)).mean()), sign_agree_k2048=float(((W["g"][k] > 0) == (W["n2048"][k] > 0)).mean()),
                           share_robust_greedy=float((W["g"][k] > 0).mean()), share_robust_k512=float((W["n512"][k] > 0).mean()))
    k = have
    if k.sum() >= 4:
        corr["all"] = dict(n=int(k.sum()), spearman_k512=float(spearmanr(W["g"][k], W["n512"][k]).correlation), sign_agree_k512=float(((W["g"][k] > 0) == (W["n512"][k] > 0)).mean()))
    res["corr"] = corr
    p = MOLAB if os.path.exists(MOLAB) else os.path.join(EXP, "rows52.jsonl"); ln = [dict(json.loads(l), net=next((n for n, m in O.MID.items() if m == json.loads(l).get("model_id")), json.loads(l).get("net"))) for l in open(p, encoding="utf-8") if l.strip().startswith("{")] if os.path.exists(p) else []
    res["ylen_eos"] = {n: dict(n=len([r for r in ln if r["net"] == n]), eos=sum(r.get("eos", r.get("eos512")) for r in ln if r["net"] == n),
                               median_sec=float(np.median([r.get("sec", 0) for r in ln if r["net"] == n])) if any(r["net"] == n for r in ln) else None) for n in NETS}
    json.dump(res, open(os.path.join(EXP, "step2%s.json" % SUF), "w"), indent=1, default=float)
    for cname in W["cod"]:
        print("== coding", cname)
        for nm in ("greedy", "noisy_k512", "noisy_k2048"):
            r = res[cname][nm]
            print("  %-12s n %d (nonrob %d) AUC %.3f within %.3f | rule acc %.3f ba %.3f (tp %d fp %d fn %d tn %d) | per-net AUC %s acc %s" % (nm, r["n"], r["N"], r["auc"], r["within_auc"], r["acc"], r["ba"],
                  r["tp"], r["fp"], r["fn"], r["tn"], {k: round(v, 2) for k, v in r["per_net_auc"].items()}, {k: round(v, 2) for k, v in r["per_net_acc"].items()}))
    print("corr greedy vs noisy:", json.dumps(corr, default=float)); print("coverage", res["coverage"], res["ylen_eos"])


# ---------------- 3a ----------------
GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def pick_w(g, u, y, tr, how):
    best, bw = -1, 0.0
    for w in GRID:
        c = g[tr] - w * u[tr]; yt = y[tr]
        if how == "auc":
            v = O.auc(-c, yt)
        else:
            v = (np.mean(c[yt == 1] <= 0) + np.mean(c[yt == 0] > 0)) / 2
        if v > best + 1e-9:
            best, bw = v, w
    return bw


def lopo(g, u, y, prob, how):
    dec = np.flatnonzero(y >= 0); out = np.full(len(y), np.nan); ws = []
    for p in np.unique(prob[dec]):
        te = dec[prob[dec] == p]; tr = dec[prob[dec] != p]; w = pick_w(g, u, y, tr, how); out[te] = g[te] - w * u[te]; ws.append(w)
    return out, ws


def perm_labels(y, net, rng):
    yy = y.copy()
    for g_ in range(4):
        k = np.flatnonzero((net == g_) & (y >= 0)); yy[k] = yy[k][rng.permutation(len(k))]
    return yy


def boot_diff(a, b, y, prob, rng, nb=4000, stat="auc"):
    """paired cluster bootstrap over problems of stat(a) - stat(b); a, b robust-direction scores"""
    dec = y >= 0; P = np.unique(prob[dec]); d = []
    f = (lambda c, yy: O.auc(-c, yy)) if stat == "auc" else (lambda c, yy: float(((c <= 0) == (yy == 1)).mean()))
    for _ in range(nb):
        pp = rng.choice(P, len(P)); ii = np.concatenate([np.flatnonzero(dec & (prob == p)) for p in pp])
        if (y[ii] == 1).any() and (y[ii] == 0).any():
            d.append(f(a[ii], y[ii]) - f(b[ii], y[ii]))
    d = np.array(d)
    return dict(obs=f(a[dec], y[dec]) - f(b[dec], y[dec]), ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], p_win=float((d > 0).mean()))


def step3a(n_perm=500):
    n_perm = int(n_perm); W = world(); g = W["g"]; net = W["net"]; prob = W["prob"]; rng = np.random.default_rng(52); res = {}
    assert np.isfinite(g).all(), "greedy rows missing"

    def zn(v):
        z = np.zeros(len(v))
        for i in range(4):
            k = net == i; z[k] = norm.ppf((rankdata(v[k]) - 0.5) / k.sum())
        return z
    for cname, y in W["cod"].items():
        res[cname] = {}
        base = rule_stats(g, y, net); res[cname]["greedy_alone"] = base
        for uname, u in W["u"].items():
            r = {}
            for how in ("auc", "ba"):
                oof, ws = lopo(g, u, y, prob, how); st = rule_stats(oof, y, net)
                nl = []
                for b in range(n_perm):
                    yy = perm_labels(y, net, rng); o2, _ = lopo(g, u, yy, prob, how); s2 = rule_stats(o2, yy, net); nl.append((s2["auc"], s2["acc"], s2["ba"]))
                nl = np.array(nl)
                st.update(w_chosen={str(w): ws.count(w) for w in sorted(set(ws))}, p_auc=float((np.sum(nl[:, 0] >= st["auc"]) + 1) / (n_perm + 1)),
                          p_ba=float((np.sum(nl[:, 2] >= st["ba"]) + 1) / (n_perm + 1)), null_auc=[float(nl[:, 0].mean()), float(nl[:, 0].std())], null_ba=[float(nl[:, 2].mean()), float(nl[:, 2].std())],
                          diff_auc=boot_diff(oof, g, y, prob, rng, stat="auc"), diff_acc=boot_diff(oof, g, y, prob, rng, stat="acc"))
                r["lopo_sel_" + how] = st
            # fixed w, no fitting (descriptive; the grid is looked at on all rows, so optimistic)
            r["fixed_w"] = {str(w): {k: v for k, v in rule_stats(g - w * u, y, net).items() if k in ("auc", "acc", "ba", "within_auc")} for w in GRID}
            # rank form of exp 49/51: normal scores inside the network over the 49 rows, equal weights
            rk = zn(-g) + zn(u); dec = y >= 0
            res_rank = dict(auc=O.auc(rk[dec], y[dec]), acc_half=O.evaluate(rk, y, net)["acc_half"], diff_auc=boot_diff(-rk, g, y, prob, rng))
            nl = [O.auc(rk[dec], perm_labels(y, net, rng)[dec]) for _ in range(n_perm)]
            res_rank["p"] = float((np.sum(np.array(nl) >= res_rank["auc"]) + 1) / (n_perm + 1)); r["rank_form"] = res_rank
            res[cname][uname] = r
            print(cname, uname, "| greedy alone AUC %.3f acc %.3f | LOPO(auc) AUC %.3f acc %.3f ba %.3f p %.3f w %s dAUC %s | LOPO(ba) AUC %.3f acc %.3f ba %.3f w %s | rank AUC %.3f acc_half %.3f p %.3f dAUC %s" % (
                base["auc"], base["acc"], r["lopo_sel_auc"]["auc"], r["lopo_sel_auc"]["acc"], r["lopo_sel_auc"]["ba"], r["lopo_sel_auc"]["p_auc"], r["lopo_sel_auc"]["w_chosen"],
                r["lopo_sel_auc"]["diff_auc"], r["lopo_sel_ba"]["auc"], r["lopo_sel_ba"]["acc"], r["lopo_sel_ba"]["ba"], r["lopo_sel_ba"]["w_chosen"], res_rank["auc"], res_rank["acc_half"], res_rank["p"], res_rank["diff_auc"]), flush=True)
    json.dump(res, open(os.path.join(EXP, "step3a%s.json" % SUF), "w"), indent=1, default=float)


# ---------------- 3b ----------------
def perm_job(a):
    D, b = a
    rng = np.random.default_rng(2000 + b); y = D["y"].copy()
    for g_ in range(4):
        k = np.flatnonzero((D["net"] == g_) & (y >= 0)); y[k] = y[k][rng.permutation(len(k))]
    oof, _, _ = S51.outer(D, y, True, 52 + b)
    return b, O.evaluate(oof, y, D["net"])["pooled_auc"]


def step3b(n_perm=30, jobs=8):
    from multiprocessing import Pool
    from collections import Counter
    n_perm, jobs = int(n_perm), int(jobs); W = world(); D = S51.matrices(); y = D["y"]; net = D["net"]
    assert [r["task"] for r in D["rows"]] == [r["task"] for r in W["rows"]]
    # greedy tm as the forced input: normal score of the within-network rank over the 49 rows, higher = nonrobust (as the tm column of exp 51)
    z = np.zeros(len(y))
    for i in range(4):
        k = net == i; z[k] = norm.ppf((rankdata(-W["g"][k]) - 0.5) / k.sum())
    names = D["names"]; j = names.index("pert|tm_stored2048"); D["X"][:, j] = z; D["tm"] = z
    oof, picks, terms = S51.outer(D, y, True, 52); ev = O.evaluate(oof, y, net)
    cnt = Counter(t for ts in terms for t in ts)
    res = dict(eval=ev, picks=picks, terms=terms, term_counts=cnt.most_common(30), oof=oof.tolist())
    print("search with greedy tm: outer AUC %.3f per net %s acc_half %.3f | picks %s | terms %s" % (ev["pooled_auc"], {k: round(v, 2) for k, v in ev["per_net"].items()}, ev["acc_half"], dict(Counter(picks)), cnt.most_common(6)), flush=True)
    dec = y >= 0
    res["greedy_alone_auc"] = O.auc(-W["g"][dec], y[dec])
    res["diff_vs_greedy"] = boot_diff(-np.array(res["oof"], float), W["g"], y, D["prob"], np.random.default_rng(52))
    json.dump(res, open(os.path.join(EXP, "step3b_obs%s.json" % SUF), "w"), indent=1, default=float)
    with Pool(jobs) as pool:
        nl = [a for _, a in pool.imap_unordered(perm_job, [(D, b) for b in range(n_perm)])]
    nl = np.array(nl); obs = ev["pooled_auc"]
    res["null"] = dict(mean=float(nl.mean()), sd=float(nl.std()), q95=float(np.quantile(nl, .95)), n=len(nl), p=float(((nl >= obs).sum() + 1) / (len(nl) + 1)), values=nl.tolist())
    print("search: observed %.3f null %.3f +- %.3f p %.3f ; greedy alone %.3f ; diff %s" % (obs, nl.mean(), nl.std(), res["null"]["p"], res["greedy_alone_auc"], res["diff_vs_greedy"]))
    json.dump(res, open(os.path.join(EXP, "step3b%s.json" % SUF), "w"), indent=1, default=float)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--dry"]
    {"step2": step2, "step3a": step3a, "step3b": step3b}[a[0]](*a[1:])
