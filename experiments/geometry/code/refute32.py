"""Exp 32, part 'refute' (Andrey 30.10): try to knock out each feature of the final model; what is inside L.
Features: the trio (share_op_powsub, U p32_rqa5_TT, U p8_sp1_mom_tr_per1k_dsur), new places, number of clusters, coherence_ex,
far repeats (sent_rqa5_far_share_dsur), share_punct; L = the other models' regression (LOO score of loo32, 'X lr k=50').
Tests, each one a way the signal could turn out to be an accident:
  thirds - N_THIRD random 2/3 : 1/3 splits (copies of the third hidden): direction read on the 2/3, AUC on the third (4 + 40);
           mean, share of thirds > 0.5. The trio, places and the weak ones were chosen on these very labels, so the thirds
           cannot catch luck of that choice - only instability;
  drop   - AUC on the 132 tasks without the 1 / 2 / 3 nonrobust tasks that help it most: does it stand on a few tasks;
  others - AUC on the DeepSeek / Qwen / Skywork labels .20 (the feature computed on that model's own trace) in Olmo's direction,
           on their tasks without Olmo's 12 nonrobust and their copies - tasks the Olmo choice never saw; Stouffer z;
  length - AUC after the trace length and the problem length are regressed out (label-free, all 209 tasks);
  ablate - the final model z(T) + z(L) + 1/2 z(coh) + 1/2 z(far) (LOO parts of sets32) without each part / each trio feature and
           with places / clusters added: dAUC, dLL, dFA9 with paired bootstrap 95%.
Inside L: lens X top 50 on all tasks with the pooled regression's weights, kind, AUC on Olmo, in how many LOO folds' top 50,
largest |Spearman| with the named features; and L rebuilt in every LOO fold without the problem / answer text features.
usage: refute32.py <out_dir> [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, warnings, numpy as np
from collections import Counter
from itertools import combinations
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
import sets32 as S
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
FEATS = (("share_op_powsub", "trio"), ("U: p32_rqa5_TT", "trio"), ("U: p8_sp1_mom_tr_per1k_dsur", "trio"), ("p32_sp1_n_places_dsur", "places"),
         ("p8_st_hd_k", "clusters"), ("coherence_ex", "weak"), ("sent_rqa5_far_share_dsur", "weak"), ("share_punct", "weak"))
N_THIRD, N_BOOT = 1000, 2000


def kind(nm):
    b = nm.replace("U: ", "").replace("group: ", "")
    for pre, k in (("T: pq", "problem text"), ("prompt_", "problem text"), ("T: pa", "answer text"), ("share_", "trace text"),
                   ("p8_", "places / clusters, 8 tok"), ("p32_", "places / clusters, 32 tok"), ("p256_", "places / clusters, 256 tok"),
                   ("sent_", "places / repeats, sentences"), ("st_", "clusters, steps"), ("K50", "graph"), ("K100", "graph"),
                   ("A36_", "path memory"), ("gmm", "clusters (GMM)"), ("km", "clusters (k-means)"), ("acf", "autocorrelation")):
        if b.startswith(pre):
            return k
    return "other"


def auc1(v, idx, yv, sv):
    return float(P.auc_src(v[None], idx, yv, sv)[0])


def thirds(c, rows, n, seed=3301):
    """rows: (n_feat, 209) values -> (n_feat, n) AUC on the third with the direction of the 2/3"""
    y, src, lab = c["y"], c["src"], c["lab"]; rng = np.random.default_rng(seed); out = np.zeros((len(rows), n))
    for s in range(n):
        h = P.split_frac(rng, y[lab], src[lab], P.H_FRAC); H = np.zeros(len(y), bool); H[lab[h]] = True; Hb = P.block(H, c["dup"])
        D = np.flatnonzero((y >= 0) & ~Hb); Hi = np.flatnonzero(H)
        aD = P.auc_src(rows, D, y[D], src[D]); aH = P.auc_src(rows, Hi, y[Hi], src[Hi]); out[:, s] = np.where(aD >= 0.5, aH, 1 - aH)
    return out


def drop_worst(v, yl, sl, k):
    """lowest AUC over all ways to remove k nonrobust tasks (v oriented: higher = fragile)"""
    pos = np.flatnonzero(yl == 1); best = 1.0
    for rm in combinations(pos, k):
        keep = np.setdiff1d(np.arange(len(yl)), rm); best = min(best, auc1(v, keep, yl[keep], sl[keep]))
    return best


def x_top(c, hidden, excl):
    zs, n = 0.0, 0
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~hidden)
        z = np.where(hm, L.z_auc(Mm, T, yo[T], c["src"][T]), np.nan); ok = np.isfinite(z); zs = zs + np.where(ok, z, 0); n = n + ok
    zX = np.where(n > 0, zs / np.sqrt(np.maximum(n, 1)), 0.0)
    return zX, P.top_list(np.abs(zX), c["have"] & (n >= 2) & ~excl, c["cgrp"], 50)


def l_fold(c, t, excl):
    """L of one LOO fold with the candidates in 'excl' left out -> score of task t and the fold's top 50"""
    hidden = c["dup"] == c["dup"][t]; zX, top = x_top(c, hidden, excl); rows, ys = [], []
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~hidden); rows.append(Mm[top].T[T]); ys.append(yo[T])
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(np.vstack(rows), np.concatenate(ys))
    return float(lr.decision_function(c["Mo"][top, t][None])[0]), top


def boot_delta(R, ref, yl, sl, n=N_BOOT, seed=7):
    rng = np.random.default_rng(seed); dA, dF = [], []
    for _ in range(n):
        ix = S.resample(rng, yl, sl); a = P.auc_src(R, ix, yl[ix], sl[ix]); f = S.fa_at(R[:, ix], yl[ix], 9)
        dA.append(a - a[ref]); dF.append(f - f[ref])
    dA, dF = np.array(dA), np.array(dF)
    return np.percentile(dA, [2.5, 97.5], 0), np.percentile(dF, [2.5, 97.5], 0), (dA > 0).mean(0)


def run(out, n_jobs=8):
    t0 = time.time(); c = S.setup(out, n_jobs); y, src, lab, Mo, names = c["y"], c["src"], c["lab"], c["Mo"], c["names"]
    yl, sl = y[lab], src[lab]; log = open(os.path.join(out, "refute32.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    idx = [names.index(f) for f, _ in FEATS]; Lsc = np.full(len(y), np.nan); Lsc[lab] = c["L"]
    rows = np.vstack([Mo[idx], np.nan_to_num(Lsc)[None]]); fnames = [f for f, _ in FEATS] + ["L (other models' regression)"]
    sgn = np.array([1.0 if auc1(r, lab, yl, sl) >= 0.5 else -1.0 for r in rows]); V = rows * sgn[:, None]
    res = {"features": {}}
    # thirds; drop; length; others
    TH = thirds(c, V, N_THIRD)
    il, ip = names.index("loglen"), names.index("prompt_chars_log"); Z = np.c_[np.ones(len(y)), Mo[il], Mo[ip]]
    others_ix = {}
    olmo_nr_blocks = np.isin(c["dup"], c["dup"][lab[yl == 1]])
    pr("feature                                   dir | full AUC | thirds: mean, share>0.5, 5%% | without best 1 / 2 / 3 nonrobust | length out | others (indep. tasks) D / Q / S, z")
    for j, nm in enumerate(fnames):
        v = V[j]; a = auc1(v, lab, yl, sl); dr = [drop_worst(v[lab], yl, sl, k) for k in (1, 2, 3)]
        res_v = v[lab] - Z[lab] @ np.linalg.lstsq(Z[lab], v[lab], rcond=None)[0]; alen = auc1(res_v, np.arange(len(lab)), yl, sl)
        oth = []
        if j < len(FEATS):
            for m in P.OTHERS:
                Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~olmo_nr_blocks)
                oth.append(auc1(Mm[idx[j]] * sgn[j], T, yo[T], src[T]) if hm[idx[j]] else np.nan)
                others_ix[m] = (int((yo[T] == 1).sum()), int((yo[T] == 0).sum()))
            zz = [(o - 0.5) / P.se_auc(*others_ix[m]) for o, m in zip(oth, P.OTHERS) if np.isfinite(o)]
            zst = float(np.sum(zz) / np.sqrt(len(zz))) if zz else np.nan
        else:
            oth, zst = [np.nan] * 3, np.nan
        r = dict(direction=int(sgn[j]), auc=a, thirds=[float(TH[j].mean()), float((TH[j] > 0.5).mean()), float(np.percentile(TH[j], 5))],
                 drop=dr, length_out=alen, others=oth, others_z=zst)
        res["features"][nm] = r
        pr("%-41s %+d | %.3f | %.3f %.2f %.3f | %.3f %.3f %.3f | %.3f | %s z %s" % (
            nm[:41], sgn[j], a, *r["thirds"], *dr, alen, " / ".join("%.2f" % o for o in oth), "%.1f" % zst if np.isfinite(zst) else "-"))
    pr("   (other models, tasks without Olmo's nonrobust and copies: nonrobust / robust %s)" % others_ix)
    # ablation
    rn = list(np.load(os.path.join(out, "sets32.npz"))["names"]); R0 = np.load(os.path.join(out, "sets32.npz"))["R"]
    zT, zL = R0[rn.index("T")], R0[rn.index("L")]
    part = {}
    for f, key in (("coherence_ex", "coh"), ("sent_rqa5_far_share_dsur", "far"), ("p32_sp1_n_places_dsur", "P"), ("p8_st_hd_k", "K")):
        i = names.index(f); part[key] = S.zs(S.fold_sign(c, i) * Mo[i, lab])
    tri_i = [names.index(f) for f, k in FEATS if k == "trio"]; TS = np.zeros((3, len(lab)))
    ZO = np.array([L.fold_o(Mo, y, src, c["dup"], t) for t in lab])       # the O lens of every fold
    for q, t in enumerate(lab):
        TS[:, q] = np.where(ZO[q, tri_i] >= 0, 1, -1) * Mo[tri_i, t]
    zTf = S.zs(TS.sum(0) / np.sqrt(3))                        # the trio by name in every fold: chosen with the test task, optimistic

    def t_nested(ban=None, drop=None):
        """the fold's own top 3; ban: that feature's group may not be chosen (the next one comes in); drop: removed if chosen"""
        T = np.zeros(len(lab))
        for q, t in enumerate(lab):
            zO = ZO[q]; s = np.where(zO >= 0, 1.0, -1.0); el = c["have"] & (c["cgrp"] != c["cgrp"][ban]) if ban is not None else c["have"]
            tp = [i for i in P.top_list(np.abs(zO), el, c["cgrp"], 3) if i != drop]; T[q] = (Mo[tp, t] * s[tp]).sum() / np.sqrt(len(tp))
        return S.zs(T)
    zTn = t_nested(); w2 = 0.5 * part["coh"] + 0.5 * part["far"]; base = zTn + zL + w2
    var = {"final: T + L + 1/2 coh + 1/2 far": base, "same, trio fixed by name (not nested)": zTf + zL + w2,
           "- trio": zL + w2, "- L": zTn + w2, "- coherence_ex": zTn + zL + 0.5 * part["far"], "- far repeats": zTn + zL + 0.5 * part["coh"],
           "- both weak": zTn + zL}
    for k, (f, _) in enumerate(FEATS[:3]):
        var["- %s, next one instead" % f] = t_nested(ban=tri_i[k]) + zL + w2
        var["- %s, trio of 2" % f] = t_nested(drop=tri_i[k]) + zL + w2
    var["+ places"] = base + part["P"]; var["+ clusters"] = base + part["K"]; var["+ places + clusters"] = base + part["P"] + part["K"]
    var["no L: T + 1/2 coh + 1/2 far + places"] = zTn + w2 + part["P"]
    vn = list(var); R = np.array([var[k] for k in vn]); A, LLg, FA = S.metrics(c, R, y)
    ciA, ciF, win = boot_delta(R, 0, yl, sl)
    pr("\nablation of the final model (LOO, 132 tasks): AUC, LL, FA at 9 (10) of 12 | dAUC [95%%], dFA9 [95%%], share of bootstraps with higher AUC than final")
    res["ablation"] = {}
    for j, k in enumerate(vn):
        res["ablation"][k] = dict(auc=float(A[j]), ll=float(LLg[j]), fa9=int(FA[0, j]), fa10=int(FA[1, j]), d_auc=[float(A[j] - A[0]), *map(float, ciA[:, j])],
                                  d_fa9=[int(FA[0, j] - FA[0, 0]), *map(float, ciF[:, j])], win=float(win[j]))
        pr("   %-44s %.3f %+6.1f%% %3d (%3d) | %+.3f [%+.3f; %+.3f] | %+3d [%+.0f; %+.0f] | %.2f" % (
            k, A[j], LLg[j], FA[0, j], FA[1, j], A[j] - A[0], *ciA[:, j], FA[0, j] - FA[0, 0], *ciF[:, j], win[j]))
    # would 2/3 of the tasks find them again (the 200 splits of own32): rank among all candidates by |z| of the O lens
    import own32
    RK = []
    for H, Hb, D in own32.make_splits(c, 200):
        zO = np.abs(L.z_auc(Mo, D, y[D], src[D])); zO[~c["have"]] = -1
        RK.append([int((zO > zO[i]).sum()) + 1 for i in idx])
    RK = np.array(RK); rk_all = [int((np.abs(ZO.mean(0)) > abs(ZO.mean(0)[i])).sum()) + 1 for i in idx]
    pr("\nfound again on 2/3 (200 splits, %d candidates): place by |z| of the O lens - median, share in top 3 / 10 / 50; on all 132" % int(c["have"].sum()))
    res["refound"] = {}
    for j, nm in enumerate(fnames[:-1]):
        r = RK[:, j]; res["refound"][nm] = dict(median=float(np.median(r)), top3=float((r <= 3).mean()), top10=float((r <= 10).mean()), top50=float((r <= 50).mean()), all=rk_all[j])
        pr("   %-41s %6.0f  %.2f %.2f %.2f  | %d" % (nm[:41], np.median(r), (r <= 3).mean(), (r <= 10).mean(), (r <= 50).mean(), rk_all[j]))
    # inside L
    allhidden = np.zeros(len(y), bool); zX, top = x_top(c, allhidden, np.zeros(len(Mo), bool)); rws, ys = [], []
    for m in P.OTHERS:
        Mm, hm, yo = c["oth"][m]; T = np.flatnonzero(yo >= 0); rws.append(Mm[top].T[T]); ys.append(yo[T])
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=300).fit(np.vstack(rws), np.concatenate(ys)); w = lr.coef_[0]
    fold_tops = [P.top_list(np.abs(c["zX"][i]), c["have"] & (c["nX"][i] >= 2), c["cgrp"], 50) for i in range(len(lab))]
    freq = np.zeros(len(Mo))
    for tp in fold_tops:
        freq[tp] += 1
    named = {f: names.index(f) for f, _ in FEATS}
    rho = spearmanr(np.vstack([Mo[top], Mo[list(named.values())]]).T).correlation[:len(top), len(top):]
    pr("\ninside L (lens X top 50 on all tasks; weight = pooled regression on normal scores; Olmo AUC in the X direction; folds = LOO folds with it in the top 50)")
    res["inside_L"] = []
    for q in np.argsort(-np.abs(w)):
        i = top[q]; ao = auc1(Mo[i] * np.sign(zX[i]), lab, yl, sl); jn = int(np.argmax(np.abs(rho[q])))
        row = dict(name=names[i], kind=kind(names[i]), weight=float(w[q]), z_x=float(zX[i]), olmo_auc=ao, folds=int(freq[i]),
                   max_rho=float(rho[q, jn]), with_named=list(named)[jn])
        res["inside_L"].append(row)
        pr("   %-42s %-27s w %+.3f  zX %+5.2f  Olmo AUC %.2f  folds %3d  |rho| max %.2f (%s)" % (
            names[i][:42], row["kind"], w[q], zX[i], ao, freq[i], abs(row["max_rho"]), row["with_named"]))
    kc = Counter(r["kind"] for r in res["inside_L"]); pr("   kinds: %s" % kc.most_common())
    pr("   sum |w| by kind: %s" % sorted(((k, round(sum(abs(r["weight"]) for r in res["inside_L"] if r["kind"] == k), 2)) for k in kc), key=lambda x: -x[1]))
    ov = [r for r in res["inside_L"] if abs(r["max_rho"]) >= 0.5]
    pr("   with |rho| >= 0.5 to a named feature: %s" % [(r["name"], r["with_named"], round(r["max_rho"], 2)) for r in ov])
    LR_ = np.vstack([c["L"], zT, part["P"], part["K"], part["coh"], part["far"]])
    pr("   Spearman of L with T / places / clusters / coh / far over the 132 tasks: %s" % np.round(spearmanr(LR_.T).correlation[0, 1:], 2))
    # L without text features
    excl = np.array([n.startswith("T: ") or n.startswith("prompt_") for n in names])
    out2 = Parallel(n_jobs=n_jobs)(delayed(l_fold)(c, t, excl) for t in lab)
    Lnt = np.array([o[0] for o in out2]); A2, LL2, FA2 = S.metrics(c, np.vstack([c["L"], Lnt, zT + S.zs(Lnt) + 0.5 * part["coh"] + 0.5 * part["far"]]), y)
    pr("   L as is: AUC %.3f LL %+.1f%% FA9 %d; L without problem / answer text inputs: AUC %.3f LL %+.1f%% FA9 %d; final model with it: AUC %.3f LL %+.1f%% FA9 %d"
       % (A2[0], LL2[0], FA2[0, 0], A2[1], LL2[1], FA2[0, 1], A2[2], LL2[2], FA2[0, 2]))
    res["L_no_text"] = dict(auc=float(A2[1]), ll=float(LL2[1]), fa9=int(FA2[0, 1]), final_auc=float(A2[2]), final_ll=float(LL2[2]), final_fa9=int(FA2[0, 2]))
    json.dump(res, open(os.path.join(out, "refute32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    pr("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
