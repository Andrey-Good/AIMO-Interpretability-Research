"""Exp 32, part 'add': do the candidate features add up, duplicate each other, or wobble?  On the 80 D/H splits of olmo32:
  corr    - Spearman between candidates over all 209 tasks (|rho| >= 0.6 = near copies);
  single  - H AUC (direction from D) and H LL of each candidate; sign agreement D vs H direction (share of splits);
  pairs   - for every pair: H AUC of the signed sum (signs from D) against the better single one of the pair, share of splits
            where the pair beats both;
  forward - candidates in the given order: signed sum of the first k (signs from D) and logistic regression (C = 0.3, natural
            balance) fitted on D, H AUC and H LL; null: Olmo labels permuted inside source (N_NULL copies, same procedure).
The candidates were chosen with the H tasks in view (exps 30-31, named32), so these curves are descriptive; the honest number for
'choose then combine' is loo32.
usage: add32.py <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import csv, json, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import olmo31 as O
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
N_NULL = 100
CANDS = ["p8_st_hd_k", "coherence_ex", "sfa_share_k1", "turns_ex", "sent_rqa5_far_share_dsur", "Cp36_DET_q0.2", "st_hd_tr_same",
         "prompt_latex_share", "share_punct", "K50_clustering", "T: pq_sent", "T: pa_len",
         "share_op_powsub", "U: p32_rqa5_TT", "D36_departures", "p32_sp1_n_places_dsur", "U: gmm_r8c_min_o2", "U: shrink", "ent_p90",
         "U: st_rqa10_rec_time_med_rel", "st_st_hd_prob"]
ORDERS = {"clean_first": ["p8_st_hd_k", "coherence_ex", "sfa_share_k1", "sent_rqa5_far_share_dsur", "Cp36_DET_q0.2", "turns_ex", "T: pq_sent",
                          "prompt_latex_share", "st_hd_tr_same", "T: pa_len"],
          "olmo31_first": ["share_op_powsub", "U: p32_rqa5_TT", "p32_sp1_n_places_dsur", "D36_departures", "U: gmm_r8c_min_o2", "ent_p90",
                           "p8_st_hd_k", "coherence_ex", "sfa_share_k1", "T: pq_sent"]}


def matrix(out, d, Mo):
    names = json.load(open(os.path.join(out, "meta32.json"), encoding="utf-8"))["names"]
    R = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(out, "text32_olmo.csv"), encoding="utf-8"))}
    rows = []
    for c in CANDS:
        if c.startswith("T: "):
            k = c[3:]; rows.append(O.nscore(np.array([float(R[i][k]) if R[i][k] not in ("", "nan") else np.nan for i in d["ids"]])))
        else:
            rows.append(Mo[names.index(c)])
    return np.nan_to_num(np.array(rows, float))


def splits(y, src, dup, S, seed=32):
    rng = np.random.default_rng(seed); lab = y >= 0; li = np.flatnonzero(lab); out = []
    for _ in range(S):
        h = P.split_frac(rng, y[lab], src[lab], P.H_FRAC); H = np.zeros(len(y), bool); H[li[h]] = True; out.append((lab & ~P.block(H, dup), H))
    return out


def forward(F, order_idx, y, src, SP):
    """mean over splits of H AUC / LL for the sum and the LR of the first k"""
    K = len(order_idx); A = np.zeros((2, K)); L = np.zeros((2, K))
    for D, H in SP:
        Di, Hi = np.flatnonzero(D), np.flatnonzero(H); sg = np.where(P.auc_src(F[order_idx], Di, y[Di], src[Di]) >= 0.5, 1.0, -1.0)
        rows = []
        for k in range(1, K + 1):
            X = F[order_idx[:k]] * sg[:k, None]; rows.append(X.sum(0) / np.sqrt(k))
        R = np.array(rows); a = P.auc_src(R, Hi, y[Hi], src[Hi]); g, c = O.ll_one(R[:, Di], y[Di].astype(float), R[:, Hi], y[Hi].astype(float))
        A[0] += a; L[0] += 100 * g / c
        for k in range(1, K + 1):
            X = F[order_idx[:k]].T; lr = LogisticRegression(C=0.3, max_iter=500).fit(X[Di], y[Di])
            p = np.clip(lr.predict_proba(X[Hi])[:, 1], 1e-4, 1 - 1e-4); pr = np.clip(y[Di].mean(), 1e-3, 1 - 1e-3); yh = y[Hi]
            llc = -np.mean(yh * np.log(pr) + (1 - yh) * np.log(1 - pr)); llm = -np.mean(yh * np.log(p) + (1 - yh) * np.log(1 - p))
            A[1, k - 1] += P.auc_src(lr.decision_function(X)[None], Hi, y[Hi], src[Hi])[0]; L[1, k - 1] += 100 * (llc - llm) / llc
    return A / len(SP), L / len(SP)


def main(out):
    d = P.prepare(); Mo, _ = P.candidates(d["Rraw"], d["groups"]); y, src, dup = d["y"], d["src"], d["dup"]
    F = matrix(out, d, Mo); SP = splits(y, src, dup, 80); res = {"cands": CANDS}
    rho = np.corrcoef(np.vstack([O.nscore(r) for r in F])); res["rho"] = np.round(rho, 2).tolist()
    print("near copies (|rho| >= 0.6):")
    for i in range(len(CANDS)):
        for j in range(i + 1, len(CANDS)):
            if abs(rho[i, j]) >= 0.6:
                print("   %-28s ~ %-28s rho %+.2f" % (CANDS[i], CANDS[j], rho[i, j]))
    # single and pairs
    n = len(CANDS); sa = np.zeros(n); agree = np.zeros(n); pa = np.zeros((n, n)); win = np.zeros((n, n))
    for D, H in SP:
        Di, Hi = np.flatnonzero(D), np.flatnonzero(H)
        aD = P.auc_src(F, Di, y[Di], src[Di]); aH = P.auc_src(F, Hi, y[Hi], src[Hi]); sg = np.where(aD >= 0.5, 1.0, -1.0)
        a1 = np.where(sg > 0, aH, 1 - aH); sa += a1; agree += (np.sign(aD - 0.5) == np.sign(aH - 0.5))
        G = (F * sg[:, None]); I, J = np.triu_indices(n, 1); Sx = (G[I] + G[J]) / np.sqrt(2)
        ap = P.auc_src(Sx, Hi, y[Hi], src[Hi]); pa[I, J] += ap; win[I, J] += ap > np.maximum(a1[I], a1[J])
    sa /= len(SP); agree /= len(SP); pa /= len(SP); win /= len(SP)
    res["single"] = {c: dict(h_auc=round(float(sa[i]), 3), dir_agree=round(float(agree[i]), 2)) for i, c in enumerate(CANDS)}
    print("\nsingle: H AUC (direction from D) and share of splits where the H direction agrees with D")
    for i in np.argsort(-sa):
        print("   %-30s %.3f  agree %.2f" % (CANDS[i], sa[i], agree[i]))
    print("\npairs that beat both of their singles in >= 50% of the splits (H AUC of the pair):")
    I, J = np.triu_indices(n, 1); o = np.argsort(-win[I, J]); res["pairs"] = []
    for t in o[:25]:
        i, j = I[t], J[t]; res["pairs"].append(dict(a=CANDS[i], b=CANDS[j], pair_auc=round(float(pa[i, j]), 3), beats_both=round(float(win[i, j]), 2)))
        if win[i, j] >= 0.5:
            print("   %-28s + %-28s pair %.3f (singles %.3f / %.3f), beats both in %.0f%%" % (CANDS[i], CANDS[j], pa[i, j], sa[i], sa[j], 100 * win[i, j]))
    # forward paths with null
    res["forward"] = {}
    for name, order in ORDERS.items():
        idx = [CANDS.index(c) for c in order]; A, L = forward(F, idx, y, src, SP)
        rng = np.random.default_rng(77); NA, NL = [], []
        for _ in range(N_NULL):
            yp = P.permute_src(rng, y, src); a, l = forward(F, idx, yp, src, splits(yp, src, dup, 20, seed=int(rng.integers(1e9)))); NA.append(a); NL.append(l)
        NA, NL = np.array(NA), np.array(NL)
        res["forward"][name] = dict(order=order, sum_auc=A[0].round(3).tolist(), sum_ll=L[0].round(1).tolist(), lr_auc=A[1].round(3).tolist(),
                                    lr_ll=L[1].round(1).tolist(), null_sum_auc95=np.percentile(NA[:, 0], 95, 0).round(3).tolist(),
                                    null_lr_auc95=np.percentile(NA[:, 1], 95, 0).round(3).tolist(), null_sum_ll95=np.percentile(NL[:, 0], 95, 0).round(1).tolist(),
                                    null_lr_ll95=np.percentile(NL[:, 1], 95, 0).round(1).tolist())
        print("\nforward '%s' (sum: H AUC / LL; LR C=0.3: H AUC / LL; null 95%% of sum AUC / LR LL):" % name)
        for k, c in enumerate(order):
            print("   +%-28s sum %.3f / %+5.1f%%   LR %.3f / %+5.1f%%   (null95 sum %.3f, LR LL %+.1f%%)" % (c, A[0, k], L[0, k], A[1, k], L[1, k],
                  res["forward"][name]["null_sum_auc95"][k], res["forward"][name]["null_lr_ll95"][k]))
    json.dump(res, open(os.path.join(out, "add32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
