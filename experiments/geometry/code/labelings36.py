"""Exp 36 (Andrey 31.10): our models on the other labelings - the organizer labels v2 at .10 and our own labels (ours) - to see whether
a softer labeling gives more useful nonrobust examples, as there are so few of them.
  labels    the organizer labels v2 (labels/02-regraded-20261031, main version) at .10 / .20 / .30; ours recomputed with the regrading
            of exp 35 (regrade35.regraded 'v2'): the steps of labels.py (Olmo / Qwen / Skywork) and of labels6.py + labels_eb.py +
            export_labels.py (DeepSeek) - the same Empirical-Bayes computation - on the regraded grades; without the regrading the same
            code gives labels/01-multi-model-20261028/ours byte for byte. Per network: robust / nonrobust / excluded in every labeling,
            the nonrobust at .10 at .20, ours against the organizer labels, and the nonrobust labels at .10 whose worst type holds
            variants not read by hand (counted, not read)
  models    the final models with their inputs unchanged, only refitted on each training labeling, leave-one-block-out as in exp 33-35
            (the test block hidden from every network): Olmo final / without L / L (shared34.final_fold unchanged; the labeling takes
            the place of the .20 labels of all four networks - lens, rows of L, trio, signs) on org .20 / .10 / ours (hard, band left
            out); DeepSeek (main_model, as cross33.fold) on org .20 / .10 / ours (soft 1 - robust_score, weight 1 - p_band) / org .30,
            and on the ours of labels/01 for the check against exp 35; Qwen (qwen_model.Model, as cross33.fold) on org .20 / .10 /
            ours (soft, as qwen_model.fit_cmd) / org .30. DeepSeek and Qwen 'z': standardised in the fold over the tasks labelled at
            .20 v2, as in exp 33. Each scored on org .10, org .20 v2 and ours (hard): AUC over same-source pairs, LL gain (leave-one-
            out 1-D calibration), false alarms at 70% caught; 95% intervals from n_boot resamples within label x source (rng 33) - the
            LL interval resamples the per-task losses of that calibration, not the calibration itself
  extra     the extra nonrobust tasks of a labeling - nonrobust at .10, or in ours (nonrobust, or robust_score < 0.5), but not at .20
            v2 - against the robust tasks (no error at all): AUC of every model
  platt     Andrey: trained on .10 or ours, a model may only shift its probabilities - LL on .20 v2 of its probabilities as they are and
            after a Platt fit on the .20 labels of the fold's training tasks (ll_platt); AUC and FA70 do not depend on that threshold
  rule      set in advance: a softer labeling is useful for training a network if (1) on its extra nonrobust tasks the model trained
            on .20 v2 (Olmo final, DeepSeek .20 z, Qwen .20 z) has AUC > 0.5 with the lower end of the interval > 0.5 for at least two
            of the three networks, and (2) the same model trained on it loses at most 0.02 AUC on .20 v2 (point) against training on
            .20. If (1) fails, the extra labels are noise: stay with .20
usage: labelings36.py run <out_dir> <labels_dir> [n_jobs] [n_boot] [models 0/1]   (exp 36: 5 2000 1)
       labelings36.py chart <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, time, numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regrade35 as R
import shared34 as S
import cross33 as X
import olmo32 as P
import loo32 as L
import main_model as MM
import qwen_model as QM
from joblib import Parallel, delayed
from scipy.special import betaln
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NETS, TYPES, THR = S.NETS, S.TYPES, S.THR
HARD = {"robust": 0, "nonrobust": 1, "band": -1}
EVAL = ("org .10", "org .20", "ours")
TRAIN = {"olmo": ("org .20", "org .10", "ours"), "deepseek": ("org .20", "org .10", "ours", "org .30", "ours 01"),
         "qwen": ("org .20", "org .10", "ours", "org .30")}
OUTS = {"olmo": ("final", "final without L", "L"), "deepseek": ("z", "raw"), "qwen": ("z", "raw")}
REF = {"olmo": "final", "deepseek": "z", "qwen": "z"}          # the output the rule reads
EXTRA = ("org .10", "ours", "org .10 or ours")
EX35 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "35-regraded-labels", "regrade35.json")
SURF, INK, INK2, GRID, NULL, BLUE, ORANGE, AQUA = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#b4b3ad", "#2a78d6", "#eb6834", "#1baf7a"
COL = {"org .20": BLUE, "org .10": ORANGE, "ours": AQUA}


def ours(g, orig, byt, tasks, kappa=None):
    """our labels of one network from its grades g {condition: [0/1]}, as labels.py (Olmo / Qwen / Skywork) and labels6.py + labels_eb.py
    + export_labels.py (DeepSeek) compute them - the same steps: tasks in sorted order; kappa of the Beta shrinkage of every type toward
    the base by marginal likelihood (grid, 400 draws a cell); then 4000 draws a task, P(drop <= .10) and P(drop >= .25); one generator,
    rng 0; hard label robust if max_drop <= .10, nonrobust if >= .25, else band. kappa given: the grid is still drawn (the same stream)
    but kappa is kept -> (kappa the grid chooses, rows in the columns of labels/01 ours, marginal log likelihood of the grid)"""
    raw = []
    for t in sorted(tasks):
        b = g[orig[t]]; v = {ty: [x for cid in byt[(t, ty)] for x in g[cid]] for ty in TYPES}
        if b and all(v.values()):
            raw.append((t, sum(b), len(b), {ty: sum(x) for ty, x in v.items()}, {ty: len(x) for ty, x in v.items()},
                        {ty: float(np.mean(x)) for ty, x in v.items()}, float(np.mean(b))))
    rng = np.random.default_rng(0); cells = [(kb, nb, k[ty], nn[ty]) for t, kb, nb, k, nn, acc, ba in raw for ty in TYPES]

    def marg_ll(kappa):
        ll = 0.0
        for kb, nb, k, nn in cells:
            pb = rng.beta(.5 + kb, .5 + nb - kb, 400).clip(1e-4, 1 - 1e-4); a, b_ = kappa * pb, kappa * (1 - pb)
            ll += np.log(np.mean(np.exp(betaln(a + k, b_ + nn - k) - betaln(a, b_))))
        return ll
    grid = [5, 10, 20, 40, 80, 160, 320, 640]; lls = [marg_ll(k) for k in grid]; chosen = grid[int(np.argmax(lls))]; kappa = kappa or chosen; rows = []
    for t, kb, nb, k, nn, acc, ba in raw:
        pb = rng.beta(.5 + kb, .5 + nb - kb, 4000).clip(1e-4, 1 - 1e-4)
        d = pb - np.min(np.stack([rng.beta(kappa * pb + k[ty], kappa * (1 - pb) + nn[ty] - k[ty]) for ty in TYPES]), 0)
        pr_, pn = float((d <= .10).mean()), float((d >= .25).mean()); md = ba - min(acc.values())
        rows.append({"task_id": t, "robust_score": round(pr_ / (pr_ + pn), 4) if pr_ + pn > 0 else 0.5, "p_robust": round(pr_, 4),
                     "p_nonrobust": round(pn, 4), "p_band": round(1 - pr_ - pn, 4), "zone_confidence": round(max(pr_, pn, 1 - pr_ - pn), 4),
                     "max_drop": round(md, 4), "hard_label": "robust" if md <= .10 else "nonrobust" if md >= .25 else "band",
                     "base_acc": round(kb / nb, 4), "base_n": nb, "min_type_n": min(nn.values()), **{"acc_" + ty: round(x, 4) for ty, x in acc.items()}})
    return chosen, rows, dict(zip(grid, lls))


def olmo_job(w, b, trains):
    """one leave-one-block-out fold of the Olmo models (shared34.final_fold) for every training labeling {network: labels}: they take the
    place of the .20 labels; the tasks the parts are standardised over stay those labelled at .20 v2"""
    hid = w["c"]["dup"] == b; out = {}
    for k, Y in trains.items():
        v = dict(w); v["Y"] = {m: {"0.20": y} for m, y in Y.items()}; v["yt"] = {"0.20": Y["olmo"]}
        for o, s in S.final_fold(v, hid).items():
            out["%s %s" % (k, o)] = s
    return b, out


def ds_job(w, b, trains):
    """one fold of the DeepSeek model as cross33.fold (8 offset boostings on R8 without operators + moment, soft target as two weighted
    copies) for every training target (soft, weight) -> logit of the mean probability and its z over the tasks labelled at .20"""
    hid = w["c"]["dup"] == b; X8 = w["X8"]; lab = w["lab"]; out = {}
    cols = lambda s: np.c_[X8[:, s], X8[:, MM.OFFSETS]]
    for k, (sv, wv) in trains.items():
        D = np.flatnonzero((wv > 0) & ~hid); ms = [MM.fit_main(cols(s)[D], sv[D], wv[D]) for s in range(MM.OFFSETS)]
        s0 = X.logit(np.mean([m.predict_proba(cols(s))[:, 1] for s, m in enumerate(ms)], 0))
        out[k + " raw"] = s0; out[k + " z"] = (s0 - s0[lab].mean()) / (s0[lab].std() + 1e-9)
    return b, out


def qw_job(w, b, trains):
    """one fold of the Qwen model as cross33.fold (qwen_model.Model on memory path, moment, cluster count) for every training target"""
    hid = w["c"]["dup"] == b; lab = w["lab"]; out = {}
    for k, (sv, wv) in trains.items():
        D = np.flatnonzero((wv > 0) & ~hid); s0 = X.logit(QM.Model().fit(w["X3"][D], sv[D], wv[D]).predict(w["X3"]))
        out[k + " raw"] = s0; out[k + " z"] = (s0 - s0[lab].mean()) / (s0[lab].std() + 1e-9)
    return b, out


def sig(v):
    return np.clip(1 / (1 + np.exp(-np.clip(v, -30, 30))), 1e-4, 1 - 1e-4)


def cal_fit(x, y, C=1.0):
    """the 1-D logistic calibration of olmo31.ll_one solved to its optimum: slope penalty b^2 / 2C, natural class balance, start at the
    base rate; Newton steps halved until the penalised log loss falls - the 10 undamped steps of ll_one can settle far from it (LL -120
    to -140% for scores with many ties) -> (b0, b1)"""
    pr = float(np.clip(y.mean(), 1e-3, 1 - 1e-3)); sg = 2 * y - 1
    f = lambda b0, b1: np.logaddexp(0, -sg * (b0 + b1 * x)).sum() + b1 * b1 / (2 * C)
    b0, b1 = np.log(pr / (1 - pr)), 0.0; fb = f(b0, b1)
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(b0 + b1 * x, -30, 30))); r = p - y; w = p * (1 - p)
        g0, g1 = r.sum(), (r * x).sum() + b1 / C; h00, h01, h11 = w.sum() + 1e-9, (w * x).sum(), (w * x * x).sum() + 1 / C
        det = h00 * h11 - h01 ** 2; d0, d1 = (h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det; st = 1.0
        while st > 1e-10 and f(b0 - st * d0, b1 - st * d1) > fb:
            st /= 2
        b0, b1 = b0 - st * d0, b1 - st * d1; fn = f(b0, b1); done = fb - fn < 1e-12; fb = fn
        if done:
            break
    return b0, b1


def ll_cal(Xtr, ytr, Xte, yte, C=1.0):
    """olmo31.ll_one with cal_fit for every row -> log-loss gain on the test tasks over the training base rate, that constant log loss"""
    pr = float(np.clip(ytr.mean(), 1e-3, 1 - 1e-3)); llc = -float((yte * np.log(pr) + (1 - yte) * np.log(1 - pr)).mean()); out = []
    for x, xt in zip(Xtr, Xte):
        b0, b1 = cal_fit(x, ytr, C); p = sig(b0 + b1 * xt); out.append(llc + (yte * np.log(p) + (1 - yte) * np.log(1 - p)).mean())
    return np.array(out), llc


def ll_platt(F, key, dup, y2, src, n_boot, own=None):
    """Andrey: trained on .10 or ours, a model may only shift its probabilities, so that .20 asks for another threshold. LL gain % on the
    .20 labels y2 of the leave-one-block-out probabilities - before: as the model gives them (DeepSeek / Qwen: the sigmoid of the raw
    score; Olmo, whose sum is no probability: a Platt fit on its own training labels own); after: a Platt fit on the .20 labels of the
    fold's training tasks. Platt = cal_fit on the score standardised over those tasks; the constant is their .20 base rate; intervals
    from the per-task losses, resamples within label x source (rng 33) -> {"before": [LL, lo, hi], "after": [LL, lo, hi]}"""
    lab = np.flatnonzero(y2 >= 0); ix = np.full(len(y2), -1); ix[lab] = np.arange(len(lab)); c = np.zeros(len(lab)); g = {"before": np.zeros(len(lab)), "after": np.zeros(len(lab))}
    for b in np.unique(dup[lab]):
        s = F[b][key]; te = lab[dup[lab] == b]; tr = np.flatnonzero((y2 >= 0) & (dup != b)); pr = float(np.clip(y2[tr].mean(), 1e-3, 1 - 1e-3))

        def fit(T, yy):
            mu, sd = s[T].mean(), s[T].std() + 1e-9; b0, b1 = cal_fit((s[T] - mu) / sd, yy.astype(float)); return sig(b0 + b1 * (s[te] - mu) / sd)
        T = None if own is None else np.flatnonzero((own >= 0) & (dup != b))
        p = {"after": fit(tr, y2[tr]), "before": sig(s[te]) if own is None else fit(T, own[T] == 1)}; yt = y2[te]
        c[ix[te]] = -(yt * np.log(pr) + (1 - yt) * np.log(1 - pr))
        for k, v in p.items():
            g[k][ix[te]] = c[ix[te]] + yt * np.log(v) + (1 - yt) * np.log(1 - v)
    BT = S.strata(2 * y2 + src, lab, n_boot, 33)
    return {k: [float(100 * v.sum() / c.sum()), *map(float, S.ci([100 * v[ix[bb]].sum() / c[ix[bb]].sum() for bb in BT]))] for k, v in g.items()}


def evaluate(Rm, y, src, n_boot, ll=True):
    """rows Rm (models x tasks, leave-one-out scores) on the labels y -> AUC over same-source pairs, LL gain % (leave-one-out 1-D
    calibration as loo32.metrics, solved to its optimum by ll_cal) and false alarms at 70% caught of every row; n_boot resamples within
    label x source (rng 33)"""
    lab = np.flatnonzero(y >= 0); yl = y[lab]; BT = S.strata(2 * y + src, lab, n_boot, 33)
    r = dict(n1=int((yl == 1).sum()), n0=int((yl == 0).sum()), auc=P.auc_src(Rm, lab, yl, src[lab]), auc_b=np.array([P.auc_src(Rm, b, y[b], src[b]) for b in BT]))
    if ll:
        F = Rm[:, lab]; Z = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-9); g = np.zeros((len(Rm), len(lab))); c = np.zeros(len(lab))
        for i in range(len(lab)):
            tr = np.ones(len(lab), bool); tr[i] = False; g[:, i], c[i] = ll_cal(Z[:, tr], yl[tr].astype(float), Z[:, [i]], yl[[i]].astype(float))
        pos = np.full(len(y), -1); pos[lab] = np.arange(len(lab))
        r["ll"] = 100 * g.sum(1) / c.sum(); r["ll_b"] = np.array([100 * g[:, pos[b]].sum(1) / c[pos[b]].sum() for b in BT])
        r["fa"] = np.array([X.fa70(s[lab], yl) for s in Rm]); r["fa_b"] = np.array([[X.fa70(s[b], y[b]) for s in Rm] for b in BT])
    return r


def run(out, labdir, n_jobs=8, n_boot=2000, models=1):
    t0 = time.time(); w = X.world("olmo"); c = w["c"]; ids = list(c["ids"]); src, dup = c["src"], c["dup"]; n = len(ids)
    log = open(os.path.join(out, "labelings36.log"), "w", encoding="utf-8"); res = {"ids": ids}

    def pr(s=""):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    cnt = lambda y: "%d/%d/%d" % ((y == 0).sum(), (y == 1).sum(), (y == -1).sum())
    C, orig, byt = S.conditions(); vid = {cid: x["variant_id"] for cid, x in C.items()}; cid_of = {v: cid for cid, v in vid.items() if v}
    LO = {m: R.load(m, {cid_of[v] for v in R.REGRADE}) for m in NETS}; ans = {m: LO[m][0] for m in NETS}; outs = {m: LO[m][1] for m in NETS}
    G = {v: R.regraded(ans, outs, C, orig, byt, v) for v in ("old", "v2")}
    E = {m: {r["task_id"]: r for r in rows} for m, rows in R.export(G["v2"], orig, byt, ids).items()}
    same = {m: R.csv_text(sorted(E[m].values(), key=lambda r: r["task_id"])) == open(os.path.join(labdir, "org-style", "org-%s.csv" % m), encoding="utf-8",
                                                                                    newline="").read() for m in NETS}
    pr("answers loaded %.0fs. Self-check: the organizer labels v2 recomputed (regrade35, version v2) equal %s byte for byte: %s" % (
        time.time() - t0, os.path.join(os.path.basename(labdir), "org-style"), ", ".join("%s %s" % kv for kv in same.items())))
    ORG = {m: {thr: np.array([R.CODE[E[m][t]["org_hard_" + thr]] for t in ids]) for thr in THR} for m in NETS}

    # our labels, recomputed on the regraded grades
    # kappa as in labels/01 (= export_org.py); chosen again on v2 it flips 10 -> 20 for Olmo on the Monte Carlo noise of 400 draws a cell
    tasks = {x["task_id"] for x in C.values()}; OU = {(v, m): ours(G[v][m], orig, byt, tasks, R.KAPPA[m]) for v in ("old", "v2") for m in NETS}
    same = {m: R.csv_text(OU[("old", m)][1]) == open(os.path.join(R.OLD, "ours", "labels-%s.csv" % m), encoding="utf-8", newline="").read() for m in NETS}
    pr("  self-check: ours computed from the grades as graded give labels/01-multi-model-20261028/ours byte for byte: %s" % ", ".join(
        "%s %s" % kv for kv in same.items()))
    if not all(same.values()):
        pr("SELF-CHECK FAILED - stop"); return
    os.makedirs(os.path.join(labdir, "ours"), exist_ok=True)
    for m in NETS:
        open(os.path.join(labdir, "ours", "labels-%s.csv" % m), "w", encoding="utf-8", newline="").write(R.csv_text(OU[("v2", m)][1]))
    od = {k: {r["task_id"]: r for r in rows} for k, (kp, rows, lls) in OU.items()}
    OH = {v: {m: np.array([HARD[od[(v, m)][t]["hard_label"]] for t in ids]) for m in NETS} for v in ("old", "v2")}
    RS = {v: {m: np.array([od[(v, m)][t]["robust_score"] for t in ids]) for m in NETS} for v in ("old", "v2")}
    PB = {v: {m: np.array([od[(v, m)][t]["p_band"] for t in ids]) for m in NETS} for v in ("old", "v2")}
    res["labels"] = {m: {"org .10": ORG[m]["0.10"].tolist(), "org .20": ORG[m]["0.20"].tolist(), "org .30": ORG[m]["0.30"].tolist(),
                         "ours": OH["v2"][m].tolist(), "ours 01": OH["old"][m].tolist(), "robust_score": RS["v2"][m].tolist()} for m in NETS}
    reg = {C[cid_of[v]]["task_id"] for v in R.REGRADE}; res["ours"] = {}
    pr("\n== ours v2 against ours 01: kappa (kept as in 01, and the one the grid would choose); hard labels that change; robust_score of the "
       "tasks not regraded (Monte Carlo noise of the shared generator) ==")
    for m in NETS:
        ch = [(t, od[("old", m)][t]["hard_label"], od[("v2", m)][t]["hard_label"]) for t in ids if od[("old", m)][t]["hard_label"] != od[("v2", m)][t]["hard_label"]]
        dz = np.abs(RS["v2"][m] - RS["old"][m])[[t not in reg for t in ids]]
        res["ours"][m] = dict(kappa=R.KAPPA[m], kappa_chosen=[OU[("old", m)][0], OU[("v2", m)][0]], marg_ll={v: {str(k): float(x) for k, x in OU[(v, m)][2].items()} for v in ("old", "v2")},
                              changed=ch, noise=[float(np.median(dz)), float(dz.max())])
        pr("  %-8s marginal log likelihood of kappa 5 / 10 / 20 / 40: 01 %s, v2 %s" % (m, " / ".join("%.1f" % OU[("old", m)][2][k] for k in (5, 10, 20, 40)),
                                                                                  " / ".join("%.1f" % OU[("v2", m)][2][k] for k in (5, 10, 20, 40))))
        pr("  %-8s kappa %d (the grid chooses %d on 01, %d on v2); hard labels changed: %s; robust_score of the untouched tasks: |diff| median %.4f, max %.4f" % (
            m, R.KAPPA[m], OU[("old", m)][0], OU[("v2", m)][0], "; ".join("%s %s -> %s" % (t[:12], a, b) for t, a, b in ch) or "none", np.median(dz), dz.max()))

    # the labelings side by side
    pr("\n== labels: robust / nonrobust / excluded (ours: band) ==")
    res["summary"] = {}
    for m in NETS:
        y1, y2 = ORG[m]["0.10"], ORG[m]["0.20"]; oh = OH["v2"][m]
        res["summary"][m] = dict(org={thr: [int((ORG[m][thr] == k).sum()) for k in (0, 1, -1)] for thr in THR}, ours=[int((oh == k).sum()) for k in (0, 1, -1)],
                                 ours01=[int((OH["old"][m] == k).sum()) for k in (0, 1, -1)], soft_nr=int((RS["v2"][m] < 0.5).sum()),
                                 nr10_at20=[int(((y1 == 1) & (y2 == k)).sum()) for k in (1, -1, 0)],
                                 x10={str(a): [int(((oh == a) & (y1 == k)).sum()) for k in (0, 1, -1)] for a in (0, -1, 1)},
                                 x20={str(a): [int(((oh == a) & (y2 == k)).sum()) for k in (0, 1, -1)] for a in (0, -1, 1)},
                                 rs={thr: [float(RS["v2"][m][ORG[m][thr] == k].mean()) for k in (0, 1, -1)] for thr in ("0.10", "0.20")})
        pr("  %-8s org .10 %s | .20 %s | .30 %s | ours %s (01: %s); robust_score < 0.5: %d" % (
            m, cnt(y1), cnt(y2), cnt(ORG[m]["0.30"]), cnt(oh), cnt(OH["old"][m]), (RS["v2"][m] < 0.5).sum()))
    pr("\n  nonrobust at .10, at .20: still nonrobust / excluded / robust (a robust task has no error at all, at every threshold)")
    for m in NETS:
        pr("  %-8s %d: %s" % (m, (ORG[m]["0.10"] == 1).sum(), " / ".join(map(str, res["summary"][m]["nr10_at20"]))))
    pr("\n  ours (rows robust / band / nonrobust) against org .10 and .20 v2 (columns robust / nonrobust / excluded); mean robust_score "
       "in the org classes robust / nonrobust / excluded")
    for m in NETS:
        sm = res["summary"][m]
        pr("  %-8s .10: %s | .20: %s | robust_score .10 %s, .20 %s" % (m, "; ".join("/".join(map(str, sm["x10"][str(a)])) for a in (0, -1, 1)),
                                                                   "; ".join("/".join(map(str, sm["x20"][str(a)])) for a in (0, -1, 1)),
                                                                   "/".join("%.2f" % x for x in sm["rs"]["0.10"]), "/".join("%.2f" % x for x in sm["rs"]["0.20"])))

    # the nonrobust labels at .10 whose worst type was not read in full (counted, not read)
    pr("\n== nonrobust labels at .10 whose worst type holds variants not read by hand (regrade35.VERDICT): labels, of them still nonrobust "
       "at .10 without those variants, tasks, unread variants ==")
    res["unread"] = {}; un_all = set()
    for m in NETS:
        lab_, keep, tk, vs = 0, 0, set(), set()
        for i in np.flatnonzero(ORG[m]["0.10"] == 1):
            t = ids[i]; wt = S.org_label(G["v2"][m], orig, byt, t, thr=0.1)[2]; un = [cid for cid in byt[(t, wt)] if vid[cid] not in R.VERDICT]
            if un:
                lab_ += 1; tk.add(t); vs.update(un); keep += S.org_label(G["v2"][m], orig, byt, t, skip=set(un), thr=0.1)[0] == 1
        res["unread"][m] = dict(n10=int((ORG[m]["0.10"] == 1).sum()), labels=lab_, kept=int(keep), tasks=len(tk), variants=len(vs)); un_all |= vs
        pr("  %-8s of %d nonrobust at .10: %d with unread variants in the worst type (%d of them stay nonrobust without them; %d tasks, %d variants)" % (
            m, (ORG[m]["0.10"] == 1).sum(), lab_, keep, len(tk), len(vs)))
    res["unread"]["all"] = dict(variants=len(un_all), tasks=len({C[cid]["task_id"] for cid in un_all}))
    pr("  all four networks: %d unread variants of %d tasks" % (len(un_all), res["unread"]["all"]["tasks"]))

    # the evaluation labels and the extra nonrobust tasks of every network with a model
    q = {r["task_id"] for r in csv.DictReader(open(X.QTAB, encoding="utf-8"))}; hasq = np.array([t in q for t in ids])
    EV, EX = {}, {}
    for t in ("olmo", "deepseek", "qwen"):
        mk = hasq if t == "qwen" else np.ones(n, bool); y2 = ORG[t]["0.20"]
        EV[t] = {"org .10": np.where(mk, ORG[t]["0.10"], -1), "org .20": np.where(mk, y2, -1), "ours": np.where(mk, OH["v2"][t], -1)}
        e = {"org .10": (ORG[t]["0.10"] == 1) & (y2 != 1), "ours": ((OH["v2"][t] == 1) | (RS["v2"][t] < 0.5)) & (y2 != 1)}; e["org .10 or ours"] = e["org .10"] | e["ours"]
        EX[t] = {k: np.where(mk & (y2 == 0), 0, np.where(mk & v, 1, -1)) for k, v in e.items()}
    pr("\n== extra nonrobust tasks (not nonrobust at .20 v2) against the robust tasks: %s ==" % "; ".join(
        "%s %s" % (t, ", ".join("%s %d" % (k, (EX[t][k] == 1).sum()) for k in EXTRA)) for t in EX))
    res["extra_drop"] = {}
    for t in EX:
        sel = [ids[i][:12] for i in np.flatnonzero(EX[t]["ours"] == 1)]; md = np.array([E[t][ids[i]]["max_drop"] for i in np.flatnonzero(EX[t]["org .10"] == 1)])
        res["extra_drop"][t] = [int((md <= 0.1 + 1e-9).sum()), int(((md > 0.1 + 1e-9) & (md < 0.15)).sum()), int((md >= 0.15).sum())]
        pr("  %-8s from ours: %s; robust %d; max_drop of the extra from .10: exactly .10 %d, (.10; .15) %d, [.15; .20) %d" % (
            t, ", ".join(sel) or "none", (EX[t]["org .10"] == 0).sum(), *res["extra_drop"][t]))
    res["extra_n"] = {t: {k: int((EX[t][k] == 1).sum()) for k in EXTRA} for t in EX}
    if not models:
        json.dump(res, open(os.path.join(out, "labelings36.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
        pr("labels only, saved %.0fs" % (time.time() - t0)); return

    # the models: leave-one-block-out over every block with a task labelled in any labeling
    LAB = {m: {thr: ORG[m][thr] for thr in THR} for m in NETS}; wo = S.with_labels(w, LAB)
    wd = S.with_labels(X.world("deepseek"), LAB); wq = S.with_labels(X.world("qwen"), LAB)
    TR = {k: {m: (ORG[m][k[-3:].replace(".", "0.")] if k.startswith("org") else OH["v2"][m]) for m in NETS} for k in TRAIN["olmo"]}
    hs = lambda y: ((y == 1).astype(float), (y >= 0).astype(float))
    trains = {"olmo": TR,
              "deepseek": {**{k: hs(wd["yt"][k[-3:].replace(".", "0.")]) for k in ("org .20", "org .10", "org .30")}, "ours": (1 - RS["v2"]["deepseek"], 1 - PB["v2"]["deepseek"]),
                           "ours 01": wd["ours"]},
              "qwen": {**{k: hs(wq["yt"][k[-3:].replace(".", "0.")]) for k in ("org .20", "org .10", "org .30")},
                       "ours": (1 - RS["v2"]["qwen"], np.where(hasq, 1 - PB["v2"]["qwen"], 0.0))}}
    worlds = {"olmo": (wo, olmo_job), "deepseek": (wd, ds_job), "qwen": (wq, qw_job)}
    res["eval"], res["extra"], res["practical"], res["platt"], res["pred"], PR = {}, {}, {}, {}, {}, {}
    for t, (wt_, job) in worlds.items():
        t1 = time.time(); used = np.flatnonzero(np.any([y >= 0 for y in list(EV[t].values()) + list(EX[t].values())], 0)); blocks = np.unique(dup[used])
        F = dict(Parallel(n_jobs=n_jobs)(delayed(job)(wt_, b, trains[t]) for b in blocks))
        keys = ["%s %s" % (k, o) for k in TRAIN[t] for o in OUTS[t]]; Rm = np.full((len(keys), n), np.nan)
        for i in used:
            Rm[:, i] = [F[dup[i]][k][i] for k in keys]
        PR[t] = (keys, Rm); res["pred"][t] = {k: [None if not np.isfinite(x) else float(x) for x in Rm[j]] for j, k in enumerate(keys)}
        pr("\n== %s: %d blocks of %d tasks, %.0fs; trained on %s ==" % (t, len(blocks), len(used), time.time() - t1, ", ".join(TRAIN[t])))
        res["eval"][t] = {}
        for lb in EVAL:
            ev = evaluate(Rm, EV[t][lb], src, n_boot); res["eval"][t][lb] = {"n": [ev["n1"], ev["n0"]]}
            pr("  scored on %s (nonrobust %d, robust %d):" % (lb, ev["n1"], ev["n0"]))
            for j, k in enumerate(keys):
                res["eval"][t][lb][k] = dict(auc=[float(ev["auc"][j]), *map(float, S.ci(ev["auc_b"][:, j]))], ll=[float(ev["ll"][j]), *map(float, S.ci(ev["ll_b"][:, j]))],
                                             fa=[int(ev["fa"][j]), *map(float, S.ci(ev["fa_b"][:, j]))])
                pr("    %-26s AUC %.3f [%.3f; %.3f], LL %+.1f%% [%+.1f; %+.1f], FA70 %d [%.0f; %.0f]" % (
                    k, *res["eval"][t][lb][k]["auc"], *res["eval"][t][lb][k]["ll"], *res["eval"][t][lb][k]["fa"]))
            if lb == "org .20":
                res["practical"][t] = {}
                for k in TRAIN[t][1:]:
                    for o in OUTS[t]:
                        j, j0 = keys.index("%s %s" % (k, o)), keys.index("org .20 %s" % o); dd = ev["auc_b"][:, j] - ev["auc_b"][:, j0]
                        res["practical"][t]["%s %s" % (k, o)] = [float(ev["auc"][j] - ev["auc"][j0]), *map(float, S.ci(dd))]
                pr("  trained on another labeling minus trained on .20, AUC on .20 v2: " + "; ".join("%s %+.3f [%+.3f; %+.3f]" % (k, *v) for k, v in res["practical"][t].items()))
                o = "final" if t == "olmo" else "raw"
                res["platt"][t] = {k: ll_platt(F, "%s %s" % (k, o), dup, EV[t]["org .20"], src, n_boot, TR[k]["olmo"] if t == "olmo" else None) for k in TRAIN[t]}
                pr("  LL on .20 v2 of the %s probabilities, before / after a Platt fit on the .20 labels of the fold's training tasks: %s" % (o, "; ".join(
                    "%s %+.1f%% [%+.1f; %+.1f] / %+.1f%% [%+.1f; %+.1f]" % (k, *v["before"], *v["after"]) for k, v in res["platt"][t].items())))
        res["extra"][t] = {}
        for k in EXTRA:
            ev = evaluate(Rm, EX[t][k], src, n_boot, ll=False)
            res["extra"][t][k] = {"n": [ev["n1"], ev["n0"]], **{kk: [float(ev["auc"][j]), *map(float, S.ci(ev["auc_b"][:, j]))] for j, kk in enumerate(keys)}}
            pr("  extra nonrobust from %s (%d) against robust (%d): %s" % (k, ev["n1"], ev["n0"], "; ".join(
                "%s %.3f [%.3f; %.3f]" % (kk, *res["extra"][t][k][kk]) for kk in keys if kk.endswith(" " + REF[t]) or kk.endswith(" z"))))

    # exp 35 again: the models trained on .20 v2 (DeepSeek also on ours 01) scored on .20 v2
    r35 = json.load(open(EX35, encoding="utf-8")); o35 = r35["models"]["v2"]["olmo"]; dif, dll = [], []
    pairs = [("olmo", "org .20 final", "final"), ("olmo", "org .20 final without L", "final without L"), ("olmo", "org .20 L", "own")]
    for nm, a, b in pairs:
        x = res["eval"][nm]["org .20"][a]; dll.append(abs(x["ll"][0] - o35["metrics"][b][1]))
        dif += [abs(x["auc"][0] - o35["metrics"][b][0]), abs(x["fa"][0] - o35["metrics"][b][2]), *np.abs(np.array(x["auc"][1:]) - o35["auc_ci"][o35["names"].index(b)])]
    for t, mp in (("deepseek", (("ours 01", "DeepSeek ours"), ("org .20", "DeepSeek 0.20"), ("org .30", "DeepSeek 0.30"))), ("qwen", (("org .20", "Qwen 0.20"), ("org .30", "Qwen 0.30")))):
        for a, b in mp:
            for o, sfx in (("z", " z"), ("raw", "")):
                x = res["eval"][t]["org .20"]["%s %s" % (a, o)]; y = r35["exp33"]["%s v2" % t][b + sfx]["0.20"]; dll.append(abs(x["ll"][0] - y[1]))
                dif += [abs(x["auc"][0] - y[0]), abs(x["fa"][0] - y[2]), abs(x["auc"][1] - y[3]), abs(x["auc"][2] - y[4])]
    res["check35"] = [float(max(dif)), float(max(dll))]
    pr("\n  self-check: the models trained on .20 v2 (DeepSeek also on ours 01, DeepSeek and Qwen also on .30) scored on .20 v2 give exp 35 "
       "again - largest |difference| of AUC, its interval and FA70 %.1e; of LL %.1e (ll_cal against the ll_one of exp 35)" % (max(dif), max(dll)))
    res["trio"] = {}
    for k in TRAIN["olmo"]:
        y = TR[k]["olmo"]; kk = y >= 0; zO = L.z_auc(w["W"]["olmo"][0], np.flatnonzero(kk), y[kk], src[kk])
        res["trio"][k] = [c["names"][i] for i in P.top_list(np.abs(zO), w["W"]["olmo"][1], c["cgrp"], 3)]
    pr("  the trio of the Olmo final model chosen on all labels of each training labeling: " + "; ".join("%s %s" % kv for kv in res["trio"].items()))

    # the rule set in advance
    pr("\n== the rule set in advance: (1) on the extra nonrobust tasks of the labeling the model trained on .20 v2 has AUC > 0.5 with the lower "
       "end > 0.5 for at least two of Olmo / DeepSeek / Qwen; (2) trained on the labeling it loses at most 0.02 AUC on .20 v2 (point) ==")
    res["rule"] = {}
    for lb in ("org .10", "ours"):
        ok1 = {t: bool(res["extra"][t][lb]["n"][0] > 0 and res["extra"][t][lb]["org .20 " + REF[t]][0] > 0.5 and res["extra"][t][lb]["org .20 " + REF[t]][1] > 0.5) for t in EX}
        c1 = sum(ok1.values()) >= 2; loss = {t: -res["practical"][t]["%s %s" % (lb, REF[t])][0] for t in EX}; ok2 = {t: bool(loss[t] <= 0.02) for t in EX}
        res["rule"][lb] = dict(extra_ok=ok1, cond1=bool(c1), loss=loss, cond2=ok2, useful={t: bool(c1 and ok2[t]) for t in EX})
        pr("  %-8s (1) %s: %s -> %s | (2) loss on .20 v2: %s | useful for training: %s" % (
            lb, "; ".join("%s AUC %.3f [%.3f; %.3f] (%d extra)" % (t, *res["extra"][t][lb]["org .20 " + REF[t]], res["extra"][t][lb]["n"][0]) for t in EX),
            ", ".join("%s %s" % kv for kv in ok1.items()), "holds" if c1 else "FAILS - the extra labels are noise, stay with .20",
            "; ".join("%s %+.3f %s" % (t, -loss[t], "ok" if ok2[t] else "TOO MUCH") for t in EX), ", ".join(t for t in EX if c1 and ok2[t]) or "none"))
    json.dump(res, open(os.path.join(out, "labelings36.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    chart(out, res)
    pr("saved %.0fs" % (time.time() - t0))


def chart(out, res):
    """labelings36.json -> labelings36.png: left - each network's model trained on org .20 / .10 / ours, AUC on .20 v2; right - the model
    trained on .20 v2 against the robust tasks: on the nonrobust of .20 and on the extra nonrobust of .10 and of ours"""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw=dict(wspace=0.32), facecolor=SURF)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.27)
    nets = (("olmo", "Olmo: итоговая"), ("deepseek", "DeepSeek"), ("qwen", "Qwen"))
    yy = np.arange(len(nets))[::-1]; lbl = {"org .20": "орг. 0.20 v2", "org .10": "орг. 0.10 v2", "ours": "наши (ours v2)"}; seen = set()
    for a in (a1, a2):
        a.set_facecolor(SURF); a.grid(True, color=GRID, lw=1); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
        a.axvline(0.5, color=NULL, lw=1, zorder=1); a.set_yticks(yy); a.set_yticklabels([x[1] for x in nets]); a.tick_params(axis="y", length=0)
        a.grid(False, axis="y"); a.set_xlim(0.2, 1.0)
    for y, (t, nm) in zip(yy, nets):
        for j, k in enumerate(("org .20", "org .10", "ours")):
            v = res["eval"][t]["org .20"]["%s %s" % (k, REF[t])]["auc"]; yj = y + (1 - j) * 0.22
            a1.plot(v[1:], [yj, yj], color=COL[k], lw=2, zorder=2); a1.scatter([v[0]], [yj], s=40, color=COL[k], zorder=3, label=("обучение: " + lbl[k]) if y == yy[0] else None)
            if k == "org .20":
                v = res["eval"][t]["org .20"]["org .20 " + REF[t]]["auc"]; lab_ = "хрупкие 0.20 v2"
            else:
                e = res["extra"][t][k]; v = e["org .20 " + REF[t]]; lab_ = "добавочные из " + ("0.10" if k == "org .10" else "ours"); nn = e["n"][0]
                if nn == 0:
                    a2.annotate("добавочных из %s нет" % ("0.10" if k == "org .10" else "ours"), (0.22, yj), va="center", fontsize=8, color=INK2); continue
                word = "задача" if nn % 10 == 1 and nn % 100 != 11 else "задачи" if 2 <= nn % 10 <= 4 and not 12 <= nn % 100 <= 14 else "задач"
                a2.annotate("%d %s" % (nn, word), (v[1], yj), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8, color=INK2)
            a2.plot(v[1:], [yj, yj], color=COL[k], lw=2, zorder=2); a2.scatter([v[0]], [yj], s=40, color=COL[k], zorder=3, label=None if k in seen else lab_); seen.add(k)
    a1.set_xlabel("AUC на метках 0.20 v2 (leave-one-out), 95%")
    a1.set_title("Обучение на разных метках, проверка на 0.20 v2", loc="left", fontsize=11, color=INK)
    a2.set_xlabel("AUC против устойчивых (модель обучена на 0.20 v2), 95%")
    a2.set_title("Сигнал на добавочных хрупких", loc="left", fontsize=11, color=INK)
    for a in (a1, a2):
        a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.13), frameon=False, fontsize=8.5, labelcolor=INK, ncol=2)
    fig.suptitle("Эксп. 36: другие разметки — метки 0.10 и наши", x=0.14, ha="left", y=0.965, fontsize=13, color=INK)
    fig.savefig(os.path.join(out, "labelings36.png"), dpi=150, facecolor=SURF)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "run":
        run(a[2], a[3], *(int(x) for x in a[4:]))
    elif a[1] == "chart":
        chart(a[2], json.load(open(os.path.join(a[2], "labelings36.json"), encoding="utf-8")))
