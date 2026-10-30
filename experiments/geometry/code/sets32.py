"""Exp 32, part 'sets' (Andrey's questions 29.10, night): do the named parts add up, and how many false alarms at 70% caught.
Parts, each scored leave-one-block-out as in loo32 (task t is scored without t and its copies):
  P - 'new places' p32_sp1_n_places_dsur, sign from the other models in every fold. Exp 32 picked it as the X-lens feature with
      the best mean holdout AUC over the 80 splits of olmo32, i.e. WITH the Olmo labels. So the null re-picks it: on every
      permuted copy the same rule (80 fresh 2/3 : 1/3 splits, X-lens top 30, best mean holdout AUC among features selected
      >= 10 times) chooses that copy's P;
  T - the Olmo trio: O-lens top 3 of the fold (loo32 'O sum k=3'). T_OX - the same among features the other models agree with
      (sign z_O * z_X >= 1); this drops U p8_sp1_mom_tr_per1k_dsur, which goes the other way on Qwen;
  K - number of clusters p8_st_hd_k (named before exp 32 from Qwen + Skywork), sign from the other models;
  L - logistic regression of the other models (loo32 'X lr k=50': features and weights from DeepSeek / Qwen / Skywork only).
Every part is standardised over the 132 labelled tasks (label-free); a set is the unit sum of its parts.
Weak features on top of every set ('maybe the ~10 rejected weak ones still add a couple of points or stability'):
  weak list - named candidates (POOL) whose AUC over the 132 tasks, in the other models' direction, has z >= 1.645; on the real
      labels this gives the weak list of exp 32. In the null it is re-chosen by the same rule on the permuted labels;
  +blk - the weak list averaged into one block that counts as one more part;
  +all - every feature of the weak list with weight 1/2;
  +fwd - nested forward choice in every fold: add the weak-list feature that raises the AUC on the fold's training tasks most
         (weight 1/2) while the gain is >= 0.005, at most 5; +fwdP - the same from the whole POOL (fixed, 25 features).
Metrics on the 132 LOO scores: AUC over same-source pairs; LL gain vs the constant with the LOO 1-D calibration of loo32;
false alarms among the 120 robust at 9 of 12 nonrobust caught (ceil 70%, as in exp 24) and at 10 of 12; bootstrap 95% (tasks
resampled inside label x source); spread on random thirds of 4 + 40 tasks (the size of the olmo32 holdout).
Null: Olmo labels permuted inside source; everything that looks at Olmo labels (P, T, weak list, forward choice) is re-done.
usage: sets32.py <out_dir> [n_null] [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools, json, time, warnings, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loo32 as L
import olmo32 as P
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
PLACES, HEAPS = "p32_sp1_n_places_dsur", "p8_st_hd_k"
POOL = ("coherence_ex", "sfa_share_k1", "turns_ex", "sent_rqa5_far_share_dsur", "Cp36_DET_q0.2", "T: pq_sent", "T: pa_len",
        "st_hd_tr_same", "prompt_latex_share", "share_punct", "R8_noop", "R8", "moment_char", "A36_msd_lag128", "hes_wait",
        "st_hd_tr_old_per1k", "K50_mv_back_share", "prompt_chars_log", "loglen", "K50_clustering", "p32_sp1_visits_per1k",
        "T: pq_words", "T: pq_howmany", "T: pa_nboxed", "T: pq_fraction")
PARTS = ("P", "T", "K", "L")
SETS = [s for r in range(1, 5) for s in itertools.combinations(PARTS, r)]
OX_SETS = [("T",), ("T", "L"), ("P", "T", "K"), ("P", "T", "L"), ("T", "K", "L"), ("P", "T", "K", "L")]
WEAK_Z, W_HALF, FWD_GAIN, FWD_MAX = 1.645, 0.5, 0.005, 5
CATCH = (9, 10)
N_BOOT, N_THIRD = 2000, 2000


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def setup(out, n_jobs):
    d, Mo, have, oth, names, cgrp = L.setup(out); y, src, dup = d["y"], d["src"], d["dup"]; lab = np.flatnonzero(y >= 0)
    ZX = Parallel(n_jobs=n_jobs)(delayed(L.fold_x)(oth, src, dup, t) for t in lab)
    zX = np.array([z for z, n in ZX]); nX = np.array([n for z, n in ZX])
    lr = np.load(os.path.join(out, "loo32_lr.npz"))
    assert (lr["y"] == y).all()
    Lsc = lr["S"][L.LENSES.index("X"), L.KS_LR.index(50)][lab]
    pool = np.array([names.index(c) for c in POOL])
    zall, nall = 0.0, 0                                          # the other models on every task: sign of the weak-list rule
    for m in P.OTHERS:
        Mm, hm, yo = oth[m]; T = np.flatnonzero(yo >= 0)
        z = np.where(hm, L.z_auc(Mm, T, yo[T], src[T]), np.nan); ok = np.isfinite(z); zall = zall + np.where(ok, z, 0); nall = nall + ok
    return dict(ids=d["ids"], Mo=Mo, have=have, oth=oth, names=names, cgrp=cgrp, y=y, src=src, dup=dup, lab=lab, zX=zX, nX=nX, L=Lsc,
                ip=names.index(PLACES), ik=names.index(HEAPS), pool=pool, sall=np.where(zall >= 0, 1.0, -1.0), n_base=len(d["names"]))


def pick_p(c, yv, seed):
    """the exp 32 rule that found 'new places' (olmo32 splits drawn afresh): X-lens top 30 of every split (other models' labels
    outside the holdout and its copies), mean holdout AUC of each feature over the splits that selected it, best of those
    selected >= 10 times"""
    Mo, src, nb = c["Mo"], c["src"], c["n_base"]; rng = np.random.default_rng(seed)
    lab = yv >= 0; li = np.flatnonzero(lab); yl, sl = yv[lab], src[lab]; sel = np.zeros(nb); sa = np.zeros(nb)
    for _ in range(P.S_REAL):
        h = P.split_frac(rng, yl, sl, P.H_FRAC); H = np.zeros(len(yv), bool); H[li[h]] = True; Hb = P.block(H, c["dup"])
        zo = []
        for m in P.OTHERS:
            Mm, hm, yo = c["oth"][m]; T = np.flatnonzero((yo >= 0) & ~Hb)
            zo.append(np.where(hm[:nb], L.z_auc(Mm[:nb], T, yo[T], src[T]), np.nan))
        zo = np.array(zo); n = np.isfinite(zo).sum(0); zX = np.where(n > 0, np.nansum(zo, 0) / np.sqrt(np.maximum(n, 1)), 0.0)
        top = P.top_list(np.abs(zX), c["have"][:nb] & (n >= 2), c["cgrp"][:nb], P.TOP_N)
        Hi = np.flatnonzero(H); a = P.auc_src(Mo[top], Hi, yv[Hi], src[Hi])
        sel[top] += 1; sa[top] += np.where(zX[top] >= 0, a, 1 - a)
    ma = np.where(sel >= 10, sa / np.maximum(sel, 1), -np.inf); f = int(np.argmax(ma))
    return f, float(ma[f]), int(sel[f])


def weak_list(c, yv):
    lab = c["lab"]; V = c["Mo"][c["pool"]][:, lab] * c["sall"][c["pool"]][:, None]
    z = L.z_auc(V, np.arange(len(lab)), yv[lab], c["src"][lab])
    return c["pool"][z >= WEAK_Z], z


def fold_sign(c, f):
    s = np.sign(c["zX"][:, f]); s[s == 0] = 1
    return s


def forward(base, Wz, sg, yl, sl, blocks):
    """nested forward choice: base (132,) LOO scores of a set, Wz (n_w, 132) standardised weak features, sg (132, n_w) their
    signs per fold -> test scores (132,) and how often every weak feature was taken"""
    out = np.zeros(len(base)); taken = np.zeros(len(Wz))
    for i in range(len(base)):
        J = np.flatnonzero(blocks != blocks[i]); W = Wz * sg[i][:, None]; cur = base.copy(); ch = []
        a0 = P.auc_src(cur[None], J, yl[J], sl[J])[0]
        for _ in range(FWD_MAX):
            rest = [w for w in range(len(W)) if w not in ch]
            if not rest:
                break
            a = P.auc_src(cur[None] + W_HALF * W[rest], J, yl[J], sl[J]); b = int(np.argmax(a))
            if a[b] - a0 < FWD_GAIN:
                break
            ch.append(rest[b]); cur = cur + W_HALF * W[rest[b]]; a0 = a[b]
        out[i] = cur[i]; taken[ch] += 1
    return out, taken


def rows_for(c, yv, p_feat, weak):
    """every set and variant for one label vector -> (row names, scores rows x 132, info)"""
    Mo, lab, src, dup = c["Mo"], c["lab"], c["src"], c["dup"]; yl, sl = yv[lab], src[lab]; blocks = dup[lab]
    T, TOX, tops = np.zeros(len(lab)), np.zeros(len(lab)), []
    for i, t in enumerate(lab):
        zO = L.fold_o(Mo, yv, src, dup, t); s = np.sign(zO); s[s == 0] = 1
        tp = P.top_list(np.abs(zO), c["have"], c["cgrp"], 3); ox = P.top_list(np.abs(zO), c["have"] & (s * c["zX"][i] >= 1.0), c["cgrp"], 3)
        T[i] = (Mo[tp, t] * s[tp]).sum() / np.sqrt(3); TOX[i] = (Mo[ox, t] * s[ox]).sum() / np.sqrt(3); tops.append((tp, ox))
    part = {"P": zs(fold_sign(c, p_feat) * Mo[p_feat, lab]), "T": zs(T), "K": zs(fold_sign(c, c["ik"]) * Mo[c["ik"], lab]), "L": zs(c["L"])}
    tox = zs(TOX)
    Wz = np.array([zs(Mo[w, lab]) for w in weak]) if len(weak) else np.zeros((0, len(lab)))
    sgw = np.array([fold_sign(c, w) for w in weak]).T if len(weak) else np.zeros((len(lab), 0))
    blk = zs((Wz * sgw.T).sum(0)) if len(weak) else None          # block of the weak list (signs barely change between folds)
    Pz = np.array([zs(Mo[w, lab]) for w in c["pool"]]); sgp = np.array([fold_sign(c, w) for w in c["pool"]]).T
    names, R, info = [], [], {"taken_weak": {}, "taken_pool": {}}
    for S in SETS:
        base = sum(part[p] for p in S); nm = "+".join(S)
        names.append(nm); R.append(base / np.sqrt(len(S)))
        if len(weak):
            names.append(nm + " +blk"); R.append((base + blk) / np.sqrt(len(S) + 1))
            names.append(nm + " +all"); R.append(base + W_HALF * (Wz * sgw.T).sum(0))
            f, tk = forward(base, Wz, sgw, yl, sl, blocks); names.append(nm + " +fwd"); R.append(f); info["taken_weak"][nm] = tk
        else:
            for v in (" +blk", " +all", " +fwd"):
                names.append(nm + v); R.append(base / np.sqrt(len(S)))
        f, tk = forward(base, Pz, sgp, yl, sl, blocks); names.append(nm + " +fwdP"); R.append(f); info["taken_pool"][nm] = tk
    for S in OX_SETS:
        base = sum(tox if p == "T" else part[p] for p in S); names.append("+".join("Tox" if p == "T" else p for p in S)); R.append(base / np.sqrt(len(S)))
    info["tops"] = tops
    return names, np.array(R), info


def fa_at(R, yl, k):
    """false alarms (robust tasks at or above the k-th highest nonrobust score) for every row"""
    pos = np.sort(R[:, yl == 1], 1)[:, ::-1]; thr = pos[:, k - 1]
    return (R[:, yl == 0] >= thr[:, None]).sum(1)


def metrics(c, R, yv):
    lab = c["lab"]; S = np.full((len(R), len(yv)), np.nan); S[:, lab] = R
    A, LLg = L.metrics(S, yv, c["src"]); yl = yv[lab]
    return A, LLg, np.array([fa_at(R, yl, k) for k in CATCH])


def null_copy(c, k):
    yp = P.permute_src(np.random.default_rng(33000 + k), c["y"], c["src"])
    f, a, s = pick_p(c, yp, 34000 + k); weak, _ = weak_list(c, yp)
    names, R, info = rows_for(c, yp, f, weak)
    A, LLg, FA = metrics(c, R, yp)
    return A, LLg, FA, f, a, len(weak)


def resample(rng, yl, sl):
    ix = []
    for cl in (0, 1):
        for g in (0, 1):
            m = np.flatnonzero((yl == cl) & (sl == g))
            if len(m):
                ix.append(rng.choice(m, len(m)))
    return np.concatenate(ix)


def spread(c, R, yv):
    """bootstrap of the 132 tasks and random thirds (4 + 40) -> AUC and false alarms"""
    lab = c["lab"]; yl, sl = yv[lab], c["src"][lab]; rng = np.random.default_rng(5)
    BA, BF = [], []
    for _ in range(N_BOOT):
        ix = resample(rng, yl, sl); BA.append(P.auc_src(R, ix, yl[ix], sl[ix])); BF.append(fa_at(R[:, ix], yl[ix], CATCH[0]))
    TA, TF = [], []
    for _ in range(N_THIRD):
        h = np.flatnonzero(P.split_frac(rng, yl, sl, P.H_FRAC)); TA.append(P.auc_src(R, h, yl[h], sl[h]))
        TF.append(fa_at(R[:, h], yl[h], int(np.ceil(0.7 * (yl[h] == 1).sum()))))
    return np.array(BA), np.array(BF), np.array(TA), np.array(TF)


def run(out, n_null=200, n_jobs=8):
    t0 = time.time(); c = setup(out, n_jobs); y, lab = c["y"], c["lab"]; yl = y[lab]
    log = open(os.path.join(out, "sets32.log"), "w", encoding="utf-8")

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    pr("setup %.0fs; 132 tasks (%d nonrobust), false alarms counted among %d robust at %s of 12 caught" % (time.time() - t0, (yl == 1).sum(), (yl == 0).sum(), CATCH))
    weak, zw = weak_list(c, y)
    pr("weak list on the real labels (z >= %.3f in the other models' direction): %s" % (WEAK_Z, [c["names"][w] for w in weak]))
    pr("   pool z: " + ", ".join("%s %+.2f" % (c["names"][w], z) for w, z in zip(c["pool"], zw)))
    picks = Parallel(n_jobs=min(n_jobs, 5))(delayed(pick_p)(c, y, 34000 + 1000 + s) for s in range(5))
    pr("the P rule on the real labels with 5 fresh sets of 80 splits: " + "; ".join("%s (mean holdout AUC %.3f, selected %d)" % (c["names"][f], a, s) for f, a, s in picks))
    names, R, info = rows_for(c, y, c["ip"], weak)
    A, LLg, FA = metrics(c, R, y)
    tp, ox = info["tops"][0]
    pr("T in fold 1: %s; T_OX: %s; T the same in %d of 132 folds, T_OX in %d" % (
        [c["names"][i] for i in tp], [c["names"][i] for i in ox], sum(set(a) == set(tp) for a, b in info["tops"]), sum(set(b) == set(ox) for a, b in info["tops"])))
    pr("real %.0fs" % (time.time() - t0))
    BA, BF, TA, TF = spread(c, R, y)
    NL = Parallel(n_jobs=n_jobs)(delayed(null_copy)(c, k) for k in range(n_null))
    NA = np.array([n[0] for n in NL]); NLL = np.array([n[1] for n in NL]); NF = np.array([n[2] for n in NL])
    pf = [c["names"][n[3]] for n in NL]; pa = np.array([n[4] for n in NL]); nw = np.array([n[5] for n in NL])
    pr("null (%d copies): P re-picked - mean holdout AUC of the pick median %.3f / 95%% %.3f (real 'new places' 0.837); most common picks %s; weak list size median %d (real %d)"
       % (n_null, np.median(pa), np.percentile(pa, 95), Counter(pf).most_common(3), np.median(nw), len(weak)))
    gA, gL, gF = NA.max(1), NLL.max(1), NF[:, 0].min(1)        # the best of all rows on every null copy: choosing the set
    pr("best of all %d rows on a null copy: AUC median %.3f / 95%% %.3f; LL %+.1f%% / %+.1f%%; FA9 median %.0f / 5%% %.0f" % (
        len(names), np.median(gA), np.percentile(gA, 95), np.median(gL), np.percentile(gL, 95), np.median(gF), np.percentile(gF, 5)))
    ref = names.index("T+L")
    res = {"rows": {}, "weak": [c["names"][w] for w in weak], "p_picks_real": [[c["names"][f], a, s] for f, a, s in picks],
           "null_p_picks": Counter(pf).most_common(), "null_p_pick_auc": [float(np.median(pa)), float(np.percentile(pa, 95))]}
    pr("\n%-16s %6s %6s %6s %6s | %7s %7s | %5s %13s %5s %5s | %5s | third: AUC sd, FA9/40 | dAUC vs T+L [95%%] | dFA9 [95%%] | p over all rows: AUC LL FA9" % (
        "set", "AUC", "null95", "p", "boot95", "LL%", "p", "FA9", "boot95", "null5", "p", "FA10"))
    for j, nm in enumerate(names):
        na, nl, nf = NA[:, j], NLL[:, j], NF[:, 0, j]
        r = dict(auc=float(A[j]), ll=float(LLg[j]), fa9=int(FA[0, j]), fa10=int(FA[1, j]),
                 null_auc=[float(np.median(na)), float(np.percentile(na, 95))], p_auc=float((1 + (na >= A[j]).sum()) / (1 + len(na))),
                 null_ll=[float(np.median(nl)), float(np.percentile(nl, 95))], p_ll=float((1 + (nl >= LLg[j]).sum()) / (1 + len(nl))),
                 null_fa9=[float(np.median(nf)), float(np.percentile(nf, 5))], p_fa9=float((1 + (nf <= FA[0, j]).sum()) / (1 + len(nf))),
                 boot_auc=[float(np.percentile(BA[:, j], 2.5)), float(np.percentile(BA[:, j], 97.5))],
                 boot_fa9=[float(np.percentile(BF[:, j], 2.5)), float(np.percentile(BF[:, j], 97.5))],
                 third_auc=[float(TA[:, j].mean()), float(TA[:, j].std())], third_fa=[float(TF[:, j].mean()), float(TF[:, j].std())],
                 d_auc=[float(A[j] - A[ref]), float(np.percentile(BA[:, j] - BA[:, ref], 2.5)), float(np.percentile(BA[:, j] - BA[:, ref], 97.5)),
                        float((BA[:, j] > BA[:, ref]).mean())],
                 d_fa9=[int(FA[0, j] - FA[0, ref]), float(np.percentile(BF[:, j] - BF[:, ref], 2.5)), float(np.percentile(BF[:, j] - BF[:, ref], 97.5))],
                 p_glob=[float((1 + (gA >= A[j]).sum()) / (1 + len(gA))), float((1 + (gL >= LLg[j]).sum()) / (1 + len(gL))),
                         float((1 + (gF <= FA[0, j]).sum()) / (1 + len(gF)))])
        res["rows"][nm] = r
        pr("%-16s %6.3f %6.3f %6.3f %.2f-%.2f | %+6.1f%% %7.3f | %5d %6.0f-%-6.0f %5.0f %5.3f | %5d | %.3f %.3f, %4.1f %4.1f | %+.3f [%+.3f; %+.3f] | %+d [%+.0f; %+.0f] | %.3f %.3f %.3f" % (
            nm, r["auc"], r["null_auc"][1], r["p_auc"], *r["boot_auc"], r["ll"], r["p_ll"], r["fa9"], *r["boot_fa9"], r["null_fa9"][1], r["p_fa9"], r["fa10"],
            *r["third_auc"], *r["third_fa"], *r["d_auc"][:3], *r["d_fa9"], *r["p_glob"]))
    for key in ("taken_weak", "taken_pool"):
        pool = weak if key == "taken_weak" else c["pool"]
        res[key] = {nm: {c["names"][w]: int(t) for w, t in zip(pool, tk) if t > 0} for nm, tk in info[key].items()}
    pr("\nforward choice from the weak list, folds (of 132) taking each feature:")
    for nm in ("T+L", "P+T+K+L"):
        pr("   %s: %s | from the pool: %s" % (nm, res["taken_weak"].get(nm), res["taken_pool"].get(nm)))
    yl = y[lab]
    for nm in ("T", "P", "L", "P+T", "T+L", "P+T+L", "P+T+K+L", "T+L +fwd", "P+T+L +fwd"):
        r = R[names.index(nm)]; thr = np.sort(r[yl == 1])[::-1][CATCH[0] - 1]
        miss = [c["ids"][lab[i]][:10] for i in np.flatnonzero((yl == 1) & (r < thr))]
        pr("   %-11s nonrobust missed at 9 of 12: %s" % (nm, miss))
    np.savez_compressed(os.path.join(out, "sets32.npz"), names=np.array(names), R=R, y=y, lab=lab, NA=NA, NLL=NLL, NF=NF, null_p=np.array(pf), null_p_auc=pa)
    json.dump(res, open(os.path.join(out, "sets32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pr("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, int(sys.argv[3]) if len(sys.argv) > 3 else 8)
