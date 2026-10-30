"""Exp 32, part 'named': every feature named by an earlier experiment (so that none is forgotten) on the same 80 D/H splits of
olmo32, without any new choice: direction from D (Olmo labels) or from the other three models (non-H tasks), AUC and LL on H.
Where it came from decides how clean the check is:
  other - named on DeepSeek / Qwen / Skywork or before any Olmo .20 label was seen (clean check);
  olmo  - found on Olmo .20 labels of ALL tasks in exps 30-31 (the H tasks were part of that search: optimistic);
  new   - generic problem / answer features of text32 (written before their Olmo AUC was seen);
  seen  - text32 features suggested by Olmo's own fragile tasks (optimistic).
Null for each feature: the Olmo labels permuted inside source (500 copies) through the same splits -> p of the mean H AUC.
usage: named32.py <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import csv, json, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import olmo31 as O

warnings.filterwarnings("ignore")
N_NULL = 500
NAMED = [  # (column, origin, short meaning)
    ("R8_noop", "other", "DeepSeek R8 without math signs"), ("R8", "other", "DeepSeek R8"), ("moment_char", "other", "moment of the answer (DeepSeek)"),
    ("A36_msd_lag128", "other", "path memory MSD lag 128 (Qwen)"), ("p8_st_hd_k", "other", "number of clusters (Qwen+Skywork, exp 21)"),
    ("hes_wait", "other", "'Wait' per 1000 words (Qwen)"), ("st_hd_tr_old_per1k", "other", "returns to old clusters (DeepSeek idea)"),
    ("Cp36_DET_q0.2", "other", "RQA determinism (3-model meta)"), ("sfa_share_k1", "other", "share of the first slow SFA axis (3-model meta)"),
    ("K50_mv_back_share", "other", "back steps in the reasoning graph (exp 31 pool)"), ("prompt_latex_share", "other", "LaTeX share of the problem"),
    ("prompt_chars_log", "other", "problem length"), ("loglen", "other", "trace length"), ("turns_ex", "other", "turns of the slow path"),
    ("K50_clustering", "other", "graph clustering"), ("sent_rqa5_far_share_dsur", "other", "far repeats by sentences"),
    ("p32_sp1_visits_per1k", "other", "visits of places per 1000 tokens"), ("coherence_ex", "other", "coherence of the slow path"),
    ("st_hd_tr_same", "other", "returns to the same cluster"), ("share_punct", "other", "punctuation share"),
    ("ent_p90", "olmo", "logit entropy p90 (exp 30 search)"), ("share_op_powsub", "olmo", "share of ^ _ (exp 31)"),
    ("D36_departures", "olmo", "departures from the answer state (exp 31)"), ("p32_sp1_n_places_dsur", "olmo", "new places (exp 31)"),
    ("st_st_hd_prob", "olmo", "HDBSCAN confidence (exp 31)"), ("st_hd_visit_tok", "olmo", "visit length (exp 31)"),
    ("U: p32_rqa5_TT", "olmo", "U: RQA trapping time (exp 31)"), ("U: gmm_r8c_min_o2", "olmo", "U: cluster R8 (exp 31)"),
    ("U: st_rqa10_rec_time_med_rel", "olmo", "U: recurrence time (exp 31)"), ("U: shrink", "olmo", "U: shrink of the slow path (exp 31)"),
    ("U: p8_sp1_mom_tr_per1k_dsur", "olmo", "U: transits after the moment (LOO O-lens top)")]
TEXT = {"pq_sent": "new", "pq_words": "new", "pq_howmany": "new", "pa_len": "new", "pa_nboxed": "new", "pq_fraction": "new",
        "pq_express": "seen", "pq_has_decimal": "seen", "pa_dot": "seen", "pa_int": "seen"}


def main(out):
    meta = json.load(open(os.path.join(out, "meta32.json"), encoding="utf-8")); names = meta["names"]
    run = dict(np.load(os.path.join(out, "run32.npz"))); S = run["H"].shape[0]
    d = P.prepare(); Mo, have = P.candidates(d["Rraw"], d["groups"]); others = P.other_rows(d); y, src, dup = d["y"], d["src"], d["dup"]
    rows = [(names.index(c), c, o, m) for c, o, m in NAMED if c in names]
    missing = [c for c, o, m in NAMED if c not in names]
    R = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(out, "text32_olmo.csv"), encoding="utf-8"))}
    Tm = {}
    for m in P.OTHERS:
        Rm = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(out, "text32_%s.csv" % m), encoding="utf-8"))}
        Tm[m] = np.nan_to_num(np.vstack([O.nscore(np.array([float(Rm[i][k]) if i in Rm and Rm[i][k] not in ("", "nan") else np.nan for i in d["ids"]])) for k in TEXT]))
    Tz = np.nan_to_num(np.vstack([O.nscore(np.array([float(R[i][k]) if R[i][k] not in ("", "nan") else np.nan for i in d["ids"]])) for k in TEXT]))
    idx = [r[0] for r in rows]
    F = np.vstack([Mo[idx], Tz]).astype(np.float32); Fo = {m: np.vstack([others[m][0][idx], Tm[m]]).astype(np.float32) for m in P.OTHERS}
    labels = [(c, o, m) for _, c, o, m in rows] + [("T: " + k, v, "problem / answer: " + k) for k, v in TEXT.items()]

    def through(yv):
        """mean over the splits of: H AUC (direction from D), H AUC (direction from others), H LL"""
        rng = np.random.default_rng(32); lab = yv >= 0; li = np.flatnonzero(lab); aD_, aX_, ll_ = 0, 0, 0
        for s in range(S):
            h = P.split_frac(rng, yv[lab], src[lab], P.H_FRAC); H = np.zeros(len(yv), bool); H[li[h]] = True; Hb = P.block(H, dup)
            D = lab & ~Hb; Di, Hi = np.flatnonzero(D), np.flatnonzero(H)
            aD = P.auc_src(F, Di, yv[Di], src[Di]); aH = P.auc_src(F, Hi, yv[Hi], src[Hi])
            zs, n = 0, 0
            for m in P.OTHERS:
                yo = others[m][2]; T = np.flatnonzero((yo >= 0) & ~Hb); a = P.auc_src(Fo[m], T, yo[T], src[T]); zs = zs + (a - 0.5); n += 1
            aD_ = aD_ + np.where(aD >= 0.5, aH, 1 - aH); aX_ = aX_ + np.where(zs >= 0, aH, 1 - aH)
            g, c = O.ll_one(F[:, Di], yv[Di].astype(float), F[:, Hi], yv[Hi].astype(float)); ll_ = ll_ + 100 * g / c
        return aD_ / S, aX_ / S, ll_ / S

    real = through(y)
    rng = np.random.default_rng(3232); NN = [through(P.permute_src(rng, y, src)) for _ in range(N_NULL)]
    NA = np.array([n[0] for n in NN]); NX = np.array([n[1] for n in NN]); NL = np.array([n[2] for n in NN])
    out_rows = []
    print("%d splits, null %d copies; not in the table: %s" % (S, N_NULL, missing))
    print("%-34s %-6s | H AUC dir D (p) | H AUC dir others (p) | H LL %% (p) | %s" % ("feature", "origin", "meaning"))
    for j, (c, o, m) in enumerate(labels):
        pa = (1 + (NA[:, j] >= real[0][j]).sum()) / (1 + N_NULL); px = (1 + (NX[:, j] >= real[1][j]).sum()) / (1 + N_NULL); pl = (1 + (NL[:, j] >= real[2][j]).sum()) / (1 + N_NULL)
        out_rows.append(dict(name=c, origin=o, meaning=m, h_auc_dirD=round(float(real[0][j]), 3), p_dirD=round(float(pa), 4), h_auc_dirX=round(float(real[1][j]), 3),
                             p_dirX=round(float(px), 4), h_ll=round(float(real[2][j]), 2), p_ll=round(float(pl), 4),
                             null_dirD=[round(float(np.median(NA[:, j])), 3), round(float(np.percentile(NA[:, j], 95)), 3)]))
        print("%-34s %-6s | %.3f (%.3f) | %.3f (%.3f) | %+5.1f (%.3f) | %s" % (c[:34], o, real[0][j], pa, real[1][j], px, real[2][j], pl, m))
    json.dump(out_rows, open(os.path.join(out, "named32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
