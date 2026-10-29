"""Exp 30 (Andrey 29.10): the Qwen road on Olmo-3-7B-Think, now on the organizer-style labels .10 (46 nonrobust) and .20 (12).
Exp 21 screened the Olmo features on our labels only (7 nonrobust); 22 of the 46 organizer .10 nonrobust are robust there.
Organizer labels: nonrobust = 1, robust (no errors) = 0, excluded = left out. Source matters: at .10 12 of 18 text_ tasks are
nonrobust against 34 of 148 src_ tasks, so the main measures are source-controlled (pairs inside text_ / src_, as exp 19).
Part 'screen', every single feature of exp 21 (the same tables and columns as screen19):
  auc_s   - AUC nonrobust vs robust over pairs from the same source;
  auc_sl  - the same with the feature's rank freed from a linear fit on rank(length);
  p       - two-sided, labels permuted inside each source n_perm times; p_global - the real |auc_s - 0.5| against the largest one
            over ALL features on each permuted copy (the correction for the whole search); q - Benjamini-Hochberg over features;
  split   - small train / large test without any model: the feature's direction is read on k nonrobust + 35 robust training
            tasks (plain AUC), test AUC (plain) on all the other tasks; median over 500 splits and share of splits above 0.5.
Part 'pipe', the whole search on a small training part (the honest check of 'pick the best features on few tasks'):
  each split: k nonrobust + 35 robust (or half of each class) -> every feature ranked by its training AUC, the top m (1, 3, 5,
  10) -> lr2 (C = 1, harness12._prep inputs, as exps 22-28) -> AUC on all the other tasks. Null: the same on labels permuted
  inside each source (a fresh permutation per split), so the source share of nonrobust tasks stays.
usage: screen30.py <tab_dir> <org-olmo.csv> <out_dir> screen [n_perm=2000]
       screen30.py <tab_dir> <org-olmo.csv> <out_dir> pipe [n_split=300]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, json, sys, time, numpy as np
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
import screen19 as S19
import select22 as S
from joblib import Parallel, delayed

THR = ("0.10", "0.20")
M_NEG = 35
PLANS = {"0.10": [3, 7, "half"], "0.20": [2, 3, "half"]}
TOPS = (1, 3, 5, 10)
OTHER = {"qwen": "19-qwen-wave1/screen19_features.csv", "skywork": "21-skywork-olmo/skywork/screen19_features.csv"}


def load(tab, org_csv):
    ids, cols, fam, data = S19.load_tables(tab)
    keep = [c for c in cols if np.isfinite(data[c]).mean() >= 0.7 and np.nanstd(data[c]) > 0]
    fam = {c: f for c, f in zip(cols, fam)}
    O = {r["task_id"]: r for r in csv.DictReader(open(org_csv, encoding="utf-8"))}
    y = {t: np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[i]["org_hard_" + t]] for i in ids]) for t in THR}
    src = np.array([i.startswith("text_") for i in ids]).astype(int)
    return ids, keep, fam, data, y, src


def screen_chunk(cols, data, y, src, loglen, n_perm):
    out = {}
    for t in THR:
        Sc = S19.Screen(y[t], np.zeros(len(src)), y[t], loglen, n_perm, src, seed=30)
        pos, neg = y[t] == 1, y[t] == 0
        for c in cols:
            f = data[c]
            out[(t, c)] = (Sc.auc_s(f, pos, neg), Sc.auc_s(Sc.len_free(f), pos, neg))
    return out


def split_single(F, y, k, n_split, seed):
    """F: (features, tasks) median-imputed; the direction from the training part, test AUC -> (n_split, features)"""
    rng = np.random.default_rng(seed); pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); out = np.zeros((n_split, len(F)))
    for j in range(n_split):
        tp, tn = rng.choice(pos, k, replace=False), rng.choice(neg, M_NEG, replace=False)
        a_tr = ((F[:, tp][:, :, None] > F[:, tn][:, None, :]).mean((1, 2)) + 0.5 * (F[:, tp][:, :, None] == F[:, tn][:, None, :]).mean((1, 2)))
        sg = np.where(a_tr >= 0.5, 1.0, -1.0)
        te = np.setdiff1d(np.r_[pos, neg], np.r_[tp, tn]); yt = y[te] == 1
        R = rankdata(F[:, te], axis=1); n1 = yt.sum(); n0 = len(te) - n1
        a_te = (R[:, yt].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        out[j] = np.where(sg > 0, a_te, 1 - a_te)
    return out


def screen(tab, org_csv, out, n_perm=2000):
    S.low_priority(); t0 = time.time(); n_perm = int(n_perm)
    ids, cols, fam, data, y, src = load(tab, org_csv); loglen = data["loglen"]
    print("%d tasks, %d features; .10: %d nr / %d r, .20: %d nr / %d r" % (len(ids), len(cols), (y["0.10"] == 1).sum(), (y["0.10"] == 0).sum(),
          (y["0.20"] == 1).sum(), (y["0.20"] == 0).sum()), flush=True)
    chunks = [cols[i::6] for i in range(6)]
    parts = Parallel(n_jobs=6)(delayed(screen_chunk)(ch, {c: data[c] for c in ch}, y, src, loglen, n_perm) for ch in chunks)
    R = {}
    for p in parts:
        R.update(p)
    print("screen done %.0fs" % (time.time() - t0), flush=True)
    F = np.vstack([np.where(np.isfinite(data[c]), data[c], np.nanmedian(data[c])) for c in cols])
    other = {}
    for m, path in OTHER.items():
        other[m] = {r["feature"]: r for r in csv.DictReader(open(os.path.join(os.path.dirname(out.rstrip("/\\")), path), encoding="utf-8"))}
    ds = {r["feature"]: r for r in csv.DictReader(open(os.path.join(os.path.dirname(out.rstrip("/\\")), "21-skywork-olmo/olmo/screen19_features.csv"), encoding="utf-8"))}
    res = {"n_tasks": len(ids), "n_features": len(cols), "n_perm": n_perm, "thresholds": {}}
    rows = {c: {"feature": c, "family": fam[c]} for c in cols}
    for t in THR:
        A = np.vstack([R[(t, c)][0] for c in cols]); AL = np.vstack([R[(t, c)][1] for c in cols])
        dev = np.abs(A - 0.5); gmax = np.nanmax(dev[:, 1:], 0)
        p = (1 + (dev[:, 1:] >= dev[:, :1]).sum(1)) / (1 + n_perm)
        pg = (1 + (gmax[None, :] >= dev[:, :1]).sum(1)) / (1 + n_perm)
        o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
        # how many features pass p < 0.01 on the real labels vs on permuted copies (first 200 copies, each against the rest)
        srt = np.sort(dev[:, 1:], 1); sub = dev[:, 1:201]                                        # (features, 200 copies)
        p_null = np.vstack([(n_perm - np.searchsorted(srt[i], sub[i], "left")) / n_perm for i in range(len(cols))])
        n_real = {a: int((p < a).sum()) for a in (0.01, 0.001)}
        n_null = {a: [float(np.median((p_null < a).sum(0))), float(np.percentile((p_null < a).sum(0), 95))] for a in (0.01, 0.001)}
        yt = y[t]; sp = {}
        for k in PLANS[t][:2]:
            sp[k] = split_single(F, yt, k, 500, 300 + k)
        tr = dict(n_pos=int((yt == 1).sum()), n_neg=int((yt == 0).sum()), n_p01_real=n_real[0.01], n_p01_null_median_p95=n_null[0.01],
                  n_p001_real=n_real[0.001], n_p001_null_median_p95=n_null[0.001], p_global_best=float(pg.min()))
        res["thresholds"][t] = tr
        for i, c in enumerate(cols):
            r = rows[c]; r["auc_s_" + t] = round(float(A[i, 0]), 4); r["auc_sl_" + t] = round(float(AL[i, 0]), 4) if np.isfinite(AL[i, 0]) else ""
            r["p_" + t] = round(float(p[i]), 4); r["p_global_" + t] = round(float(pg[i]), 4); r["q_" + t] = round(float(q[i]), 4)
            for k in PLANS[t][:2]:
                r["split%d_auc_%s" % (k, t)] = round(float(np.median(sp[k][:, i])), 4); r["split%d_share_%s" % (k, t)] = round(float(np.mean(sp[k][:, i] > 0.5)), 3)
        print("org %s: %d nr / %d r; features with p < 0.01: %d (permuted labels: median %.0f, 95%% %.0f); p < 0.001: %d (%.0f, %.0f); best p_global %.3f"
              % (t, tr["n_pos"], tr["n_neg"], n_real[0.01], *n_null[0.01], n_real[0.001], *n_null[0.001], pg.min()), flush=True)
    for c in cols:
        r = rows[c]; r["ours_auc_nrb_s"] = ds.get(c, {}).get("auc_nrb_s", "")
        r["deepseek_auc_nrb_s"] = ds.get(c, {}).get("ds_auc_nrb_s", "")
        for m in OTHER:
            r[m + "_auc_nrb_s"] = other[m].get(c, {}).get("auc_nrb_s", "")
    keys = list(next(iter(rows.values())).keys())
    with open(os.path.join(out, "screen30_features.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader()
        for c in sorted(cols, key=lambda c: rows[c]["p_0.10"] + rows[c]["p_0.20"]):
            w.writerow(rows[c])
    json.dump(res, open(os.path.join(out, "screen30.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


def pipe_one(F, X, y, src, plan, seed, n_split):
    """F: (features, tasks) median-imputed for the ranking, X: (tasks, features) raw for _prep. Returns (n_split, 2, len(TOPS))
    test AUC on real [:, 0] and on permuted labels [:, 1], plus the chosen top-1 per real split"""
    rng = np.random.default_rng(seed); out = np.full((n_split, 2, len(TOPS)), np.nan); top1 = []
    for j in range(n_split):
        for c in (0, 1):
            yy = y.copy()
            if c == 1:
                for g in (0, 1):
                    ix = np.flatnonzero(src == g); yy[ix] = y[rng.permutation(ix)]
            pos, neg = np.flatnonzero(yy == 1), np.flatnonzero(yy == 0)
            if plan == "half":
                tp, tn = rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)
            else:
                tp, tn = rng.choice(pos, plan, replace=False), rng.choice(neg, M_NEG, replace=False)
            tr = np.r_[tp, tn]; te = np.setdiff1d(np.r_[pos, neg], tr); ytr = (yy[tr] == 1).astype(float)
            a = rankdata(F[:, tr], axis=1); n1 = len(tp); n0 = len(tn)
            a_tr = (a[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
            order = np.argsort(-np.abs(a_tr - 0.5), kind="stable")
            if c == 0:
                top1.append(int(order[0]))
            for i, m in enumerate(TOPS):
                cols = order[:m]; A, B = H._prep(X[tr][:, cols], X[te][:, cols])
                p = S.lr2(A[None], ytr, np.ones(len(tr)), B[None])[0]
                out[j, c, i] = S.auc(p, yy[te] == 1, yy[te] == 0)[0]
    return out, top1


def pipe(tab, org_csv, out, n_split=300):
    S.low_priority(); t0 = time.time(); n_split = int(n_split)
    ids, cols, fam, data, y, src = load(tab, org_csv)
    X = np.column_stack([data[c] for c in cols]); F = np.vstack([np.where(np.isfinite(data[c]), data[c], np.nanmedian(data[c])) for c in cols])
    res = {"n_split": n_split, "tops": TOPS, "plans": {}}
    jobs = [(t, k, s) for t in THR for k in PLANS[t] for s in range(3)]          # 3 seeds per plan -> 3 x n_split/3 splits
    outs = Parallel(n_jobs=6)(delayed(pipe_one)(F, X, y[t], src, k, 3000 + 100 * THR.index(t) + 10 * PLANS[t].index(k) + s, n_split // 3) for t, k, s in jobs)
    for t in THR:
        for k in PLANS[t]:
            o = np.concatenate([outs[i][0] for i, j in enumerate(jobs) if j[:2] == (t, k)])
            t1 = [cols[c] for i, j in enumerate(jobs) if j[:2] == (t, k) for c in outs[i][1]]
            vals, cnt = np.unique(t1, return_counts=True); top = sorted(zip(cnt, vals), reverse=True)[:8]
            e = {"top%d" % m: dict(auc=round(float(np.nanmedian(o[:, 0, i])), 3), ci90=[round(float(np.nanpercentile(o[:, 0, i], q)), 3) for q in (5, 95)],
                                   null=round(float(np.nanmedian(o[:, 1, i])), 3), null_p95=round(float(np.nanpercentile(o[:, 1, i], 95)), 3),
                                   share_above_null_median=round(float(np.mean(o[:, 0, i] > np.nanmedian(o[:, 1, i]))), 3)) for i, m in enumerate(TOPS)}
            e["most_chosen_top1"] = [[v, int(c)] for c, v in top]
            res["plans"]["org %s, train %s nonrobust" % (t, k)] = e
            print("org %s train %s nr: %s | top1 picks %s" % (t, k, "  ".join("top%d %.2f [%.2f;%.2f] null %.2f" % (m, e["top%d" % m]["auc"], *e["top%d" % m]["ci90"],
                  e["top%d" % m]["null"]) for m in TOPS), top[:4]), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(out, "pipe30.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"screen": screen, "pipe": pipe}[a[3]](*a[:3], *a[4:])
