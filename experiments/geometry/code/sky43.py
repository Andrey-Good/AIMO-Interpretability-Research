"""Exp 43 (Andrey 01.11, evening): Skywork - (A) do the single features chosen on part of the tasks hold up on an untouched holdout;
(B) the other networks' models with every choice made inside the fold, and their outputs as inputs of a regression on Skywork's labels.
(A) R_OUT times: one third of Skywork's labelled tasks (stratified by label and source, copies kept with their task) is put aside -
    the holdout; it is hidden from every network's lens and from every choice. On the other 2/3 (selection part) the screen of exp 42:
    N_IN inner thirds, sign on the inner 2/3, AUC on the inner third, mean over the inner thirds = the selection growth. Features with
    selection growth >= q (q = +20 ... +40 pp) are taken; their sign is read on the whole selection part and they are checked on the
    holdout: AUC of every one (same-source pairs) and of their signed unit sum. Lens: Skywork alone or Stouffer over the four networks.
    Labels .20 and .10 (choice and check on the same labels).
(B) models on Skywork's pool matrix, refitted in every fold without the test tasks (hidden from every network), checked as in exp 42
    (leave-one-block-out, K-fold K = 2, 3, 5, Skywork labels .20 and .10):
      the models of exp 42 (DeepSeek / Qwen models, Olmo fix, sum3, L3, own top 10 ...);
      honest foreign: for each other network, its top 10 of its own lens (labels .20 or .10) on the training tasks, signed unit sum on
        Skywork's activations ('<net> T10 .20'), and the sum of the three ('sum3 T10 .20' / '.10');
      stacking (Andrey's idea, as L in the Olmo model): a logistic regression (C = 1) on Skywork's training labels (.10 or .20) whose
        inputs are the standardised outputs of the other networks' models:
          'stack3'  = [DeepSeek model, Qwen model, Olmo fix]; 'stack3h' = the three honest foreign T10 .20;
          'stack5'  = stack3 + [L3 .10, T10 own .10] (Skywork's own lens and the L of the other networks).
usage: sky43.py holdout <out> [r_out] [n_jobs]  |  sky43.py models <out> [n_jobs]  |  sky43.py report <out>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, pickle, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search37 as Q
import final41 as F
import olmo32 as P
import check37 as K
import sky42 as S
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
NETS = Q.NETS; T = "skywork"; THRS = ("0.20", "0.10")
QS = (20, 25, 30, 35, 40)
N_IN = 100


# ---------------- (A) the holdout ----------------
def third(rng, y, src, lab, dup, sub=None):
    """a stratified third of the labelled tasks (sub: only these) and its block of copies"""
    m = np.ones(len(lab), bool) if sub is None else sub[lab]
    h = P.split_frac(rng, y[lab], src[lab], P.H_FRAC, m); H = np.zeros(len(y), bool); H[lab[h]] = True
    return H, P.block(H, dup)


def auc_set(score, H, y, src):
    n_, d_ = K.pairs_auc(score, np.flatnonzero(H & (y >= 0)), y, src); return n_ / d_ if d_ else np.nan


def holdout_job(w, LZ, thr, r):
    c = w["c"]; y = w["yt"][thr]; src, dup = c["src"], c["dup"]; lab = np.flatnonzero(y >= 0); Mt, ht = w["W"][T]
    rng = np.random.default_rng(43000 + r); Ho, Hbo = third(rng, y, src, lab, dup); Sel = ~Hbo; G = LZ[(T, thr)]; out = {}
    n1o, n0o = (y[Ho] == 1).sum(), (y[Ho] == 0).sum()
    for k in ("own", "all"):
        nets = [T] if k == "own" else NETS; acc = np.zeros(len(Mt))
        for _ in range(N_IN):
            Hi, Hbi = third(rng, y, src, lab, dup, Sel); tr = Sel & ~Hbi
            z, _ = Q.stouffer([LZ[(m, thr)].z(tr[None])[:, 0] for m in nets]); sg = np.sign(z); sg[sg == 0] = 1
            n1, n0 = (y[Hi] == 1).sum(), (y[Hi] == 0).sum(); aH = 0.5 + G.z(Hi[None])[:, 0] * np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0))
            acc += np.where(ht, 0.5 + sg * (aH - 0.5), 0.5)
        sel_growth = acc / N_IN - 0.5
        z, _ = Q.stouffer([LZ[(m, thr)].z(Sel[None])[:, 0] for m in nets]); sg = np.sign(z); sg[sg == 0] = 1
        aO = 0.5 + G.z(Ho[None])[:, 0] * np.sqrt((n1o + n0o + 1) / (12.0 * n1o * n0o)); hold = np.where(ht, sg * (aO - 0.5), 0.0)
        rows = {}
        for q in QS:
            f = np.flatnonzero(ht & (sel_growth >= q / 100 - 1e-9))
            if len(f) == 0:
                rows[q] = dict(n=0); continue
            ssum = (Mt[f] * sg[f, None]).sum(0) / np.sqrt(len(f))
            rows[q] = dict(n=int(len(f)), sel=float(sel_growth[f].mean()), hold=float(hold[f].mean()), hold_pos=float((hold[f] > 0).mean()),
                           hold_half=float((hold[f] >= q / 200).mean()), hold_q=float((hold[f] >= q / 100).mean()),
                           sum_auc=float(auc_set(ssum, Ho, y, src)))
        o = np.argsort(-np.where(ht, sel_growth, -1))[:10]
        top10 = (Mt[o] * sg[o, None]).sum(0) / np.sqrt(10)
        out[k] = dict(rows=rows, top1=(int(o[0]), float(sel_growth[o[0]]), float(hold[o[0]])), top10_sel=float(sel_growth[o].mean()),
                      top10_hold=float(hold[o].mean()), top10_sum_auc=float(auc_set(top10, Ho, y, src)), all_hold=float(hold[ht].mean()))
    return out


def run_holdout(out, r_out=50, n_jobs=10):
    t0 = time.time(); w = F.world(T); LZ = Q.build_lenses(w); res = {}
    for thr in THRS:
        res[thr] = Parallel(n_jobs=n_jobs)(delayed(holdout_job)(w, LZ, thr, r) for r in range(r_out))
        print("holdout %s %.0fs" % (thr, time.time() - t0), flush=True)
    pickle.dump(res, open(os.path.join(out, "holdout43.pkl"), "wb"))


# ---------------- (B) honest foreign models and stacking ----------------
def models(w, LZ, hid):
    out = S.models(w, LZ, hid); lab = w["lab"]; zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9); TR = ~hid
    Mt, ht = w["W"][T]; cg = w["c"]["cgrp"]
    for thr in THRS:
        parts = []
        for m in ("deepseek", "qwen", "olmo"):
            z = LZ[(m, thr)].z(TR[None])[:, 0]; z = np.where(np.isfinite(z), z, 0.0); sg = np.sign(z); sg[sg == 0] = 1
            top = P.top_list(np.abs(z), ht & w["W"][m][1], cg, 10)
            out["%s T10 %s" % (m, F.SH[thr])] = (Mt[top] * sg[top, None]).sum(0) / np.sqrt(10); parts.append(zl(out["%s T10 %s" % (m, F.SH[thr])]))
        out["sum3 T10 " + F.SH[thr]] = sum(parts)
    sets = {"stack3": ["DeepSeek model", "Qwen model", "Olmo fix"], "stack3h": ["deepseek T10 .20", "qwen T10 .20", "olmo T10 .20"],
            "stack5": ["DeepSeek model", "Qwen model", "Olmo fix", "L3 .10", "T10 own .10"]}
    for nm, cols in sets.items():
        X = np.column_stack([zl(out[c]) for c in cols])
        for thr in THRS:
            y = w["yt"][thr]; D = np.flatnonzero((y >= 0) & TR)
            out["%s fit %s" % (nm, F.SH[thr])] = LogisticRegression(C=1.0, max_iter=2000).fit(X[D], y[D]).decision_function(X)
    return out


def job(w, LZ, hid):
    return {k: v.astype(np.float32) for k, v in models(w, LZ, hid).items()}


def run_models(out, n_jobs=10):
    S.job = job                                       # the loop of exp 42 with these models
    S.run_transfer(out, n_jobs)
    os.replace(os.path.join(out, "transfer42.pkl"), os.path.join(out, "models43.pkl"))


# ---------------- report ----------------
def report(out):
    w = F.world(T); names = w["c"]["names"]; src = w["c"]["src"]
    log = open(os.path.join(out, "sky43.log"), "w", encoding="utf-8"); js = {}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n")
    f = os.path.join(out, "holdout43.pkl")
    if os.path.exists(f):
        R = pickle.load(open(f, "rb")); js["holdout"] = {}
        for thr in THRS:
            y = w["yt"][thr]
            for k, nm in (("own", "sign by Skywork"), ("all", "sign by the four networks")):
                rr = [x[k] for x in R[thr]]
                pr("\n== (A) holdout, Skywork %s (%d nonrobust / %d robust), %s; %d outer splits (holdout = 1/3), %d inner thirds ==" % (
                    thr, (y == 1).sum(), (y == 0).sum(), nm, len(rr), N_IN))
                pr("  growth on the selection part >= q | features chosen | their growth: selection -> holdout | share on the holdout: > 0 / >= q/2 / >= q | holdout AUC of their sum")
                rows = []
                for q in QS:
                    v = [x["rows"][q] for x in rr if x["rows"][q]["n"] > 0]; n = np.array([x["rows"][q]["n"] for x in rr])
                    if not v:
                        pr("    >= +%d pp  none chosen" % q); continue
                    g = lambda key: np.array([x[key] for x in v])
                    sa = g("sum_auc"); sa = sa[np.isfinite(sa)]
                    pr("    >= +%d pp  %6.1f (in %d/%d splits) | %+.1f -> %+.1f pp | %.2f / %.2f / %.2f | %.3f (5%%-95%%: %.3f-%.3f)" % (
                        q, n.mean(), len(v), len(rr), 100 * g("sel").mean(), 100 * g("hold").mean(), g("hold_pos").mean(), g("hold_half").mean(),
                        g("hold_q").mean(), sa.mean(), np.percentile(sa, 5), np.percentile(sa, 95)))
                    rows.append(dict(q=q, n=float(n.mean()), splits=len(v), sel=float(g("sel").mean()), hold=float(g("hold").mean()),
                                     hold_pos=float(g("hold_pos").mean()), hold_half=float(g("hold_half").mean()), hold_q=float(g("hold_q").mean()),
                                     sum_auc=float(sa.mean()), sum_auc_5_95=[float(np.percentile(sa, 5)), float(np.percentile(sa, 95))]))
                t1 = np.array([x["top1"][1:] for x in rr]); ts = np.array([x["top10_sum_auc"] for x in rr]); ah = np.array([x["all_hold"] for x in rr])
                pr("    best feature of the selection part: %+.1f -> %+.1f pp on the holdout; top 10: %+.1f -> %+.1f pp, their sum %.3f on the holdout; all features %+.2f pp" % (
                    100 * t1[:, 0].mean(), 100 * t1[:, 1].mean(), 100 * np.mean([x["top10_sel"] for x in rr]), 100 * np.mean([x["top10_hold"] for x in rr]), np.nanmean(ts), 100 * ah.mean()))
                from collections import Counter
                pr("    most often the best: " + ", ".join("%s %d" % (names[i], c) for i, c in Counter(x["top1"][0] for x in rr).most_common(5)))
                js["holdout"]["%s %s" % (thr, k)] = dict(rows=rows, top1=t1.mean(0).tolist(), top10_sum_auc=float(np.nanmean(ts)))
    f = os.path.join(out, "models43.pkl")
    if os.path.exists(f):
        R = pickle.load(open(f, "rb")); js["models"] = {}
        for thr in THRS:
            y = w["yt"][thr]; r = R[thr]; te = r["loo_te"]
            pr("\n== (B) models on Skywork's activations, Skywork %s: %d nonrobust / %d robust ==" % (thr, (y[te] == 1).sum(), (y[te] == 0).sum()))
            pr("  model                    LOO AUC [95%]          | K=2 / K=3 / K=5")
            for k in r["loo"]:
                a = S.auc_of(r["loo"][k], te, y, src); ci = S.boot(r["loo"][k], te, y, src); kk = [np.mean([p[k] for p in r["K"][Kn]]) for Kn in S.KS]
                pr("  %-24s %.3f [%.3f; %.3f] | %s" % (k, a, ci[0], ci[1], " / ".join("%.3f" % v for v in kk)))
                js["models"]["%s %s" % (thr, k)] = dict(loo=a, ci=ci.tolist(), K=dict(zip([str(x) for x in S.KS], kk)))
            for a_, b_ in (("stack3 fit .10", "sum3"), ("stack5 fit .10", "sum3"), ("stack3h fit .10", "sum3 T10 .20"), ("sum3 T10 .20", "sum3"), ("sum3", "L3 .20")):
                kd = {Kn: np.array([p[a_] - p[b_] for p in r["K"][Kn]]) for Kn in S.KS}
                pr("  K-fold %-16s - %-12s %s" % (a_, b_, " ".join("K=%d %+.3f (%d/%d)" % (Kn, v.mean(), (v > 0).sum(), len(v)) for Kn, v in kd.items())))
    json.dump(js, open(os.path.join(out, "sky43.json"), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "holdout":
        run_holdout(a[2], int(a[3]) if len(a) > 3 else 50, int(a[4]) if len(a) > 4 else 10)
    elif a[1] == "models":
        run_models(a[2], int(a[3]) if len(a) > 3 else 10)
    elif a[1] == "report":
        report(a[2])
