"""Exp 31, part 'meta': which single features predict the organizer .20 fragility on all four models at once
(DeepSeek 18 nonrobust, Qwen 7, Skywork 14, Olmo 12 = 51), each model's feature computed from its own activations by the same
code. Per model and feature: AUC over pairs from the same source, its sd over 1000 copies with the labels permuted inside
each source -> z_m; Stouffer Z = sum z_m / sqrt(models with the feature). p_global_meta = share of copies whose LARGEST |Z|
over all features reaches the feature's |Z|. The copies permute the TASKS jointly for all four models: fragility is largely a
property of the task (9 of the 12 Olmo-fragile tasks are fragile on another model, 3 of the 120 Olmo-robust ones), so
independent permutations per model would make the null too narrow. The four models share the tasks, so this is not four
independent replications; it says which features follow task fragility across models.
usage: meta31.py <olmo_tab> <org-olmo.csv> <out_dir> [n_perm=1000]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen19 as S19
import screen30 as S30
import select22 as S
from olmo31 import OTHER, LAB
from joblib import Parallel, delayed


def model_auc(F, y, src, n_perm, seed):
    """F: (features, tasks); -> (features, 1 + n_perm) source-controlled AUC on the real (column 0) and permuted labels"""
    Sc = S19.Screen(y, np.zeros(len(y)), y, np.zeros(len(y)), n_perm, src, seed=seed); pos, neg = y == 1, y == 0
    return np.vstack([Sc.auc_s(f, pos, neg) if np.isfinite(f).mean() >= 0.7 and np.nanstd(f) > 0 else np.full(n_perm + 1, np.nan) for f in F])


def main(tab, org_csv, out, n_perm="1000"):
    S.low_priority(); t0 = time.time(); n_perm = int(n_perm)
    ids, cols, fam, data, Y, src = S30.load(tab, org_csv)
    models = {"olmo": (np.vstack([data[c] for c in cols]), Y["0.20"])}
    for m, mt in OTHER.items():
        oids, ocols, _, odata = S19.load_tables(mt); pos = {t: i for i, t in enumerate(oids)}
        F = np.full((len(cols), len(ids)), np.nan)
        for j, c in enumerate(cols):
            if c in odata:
                F[j] = [odata[c][pos[t]] if t in pos else np.nan for t in ids]
        O = {r["task_id"]: r["org_hard_0.20"] for r in csv.DictReader(open(os.path.join(LAB, "org-%s.csv" % m), encoding="utf-8"))}
        models[m] = (F, np.array([{"robust": 0, "nonrobust": 1}.get(O.get(t), -1) for t in ids]))
    A = {}
    for i, (m, (F, y)) in enumerate(models.items()):
        parts = Parallel(n_jobs=6)(delayed(model_auc)(F[j::6], y, src, n_perm, 31) for j in range(6))     # the same task permutation for all
        M = np.full((len(cols), n_perm + 1), np.nan)
        for j in range(6):
            M[j::6] = parts[j]
        A[m] = M
        print("%s: %d nonrobust / %d robust, %d features (%.0fs)" % (m, (y == 1).sum(), (y == 0).sum(), np.isfinite(M[:, 0]).sum(), time.time() - t0), flush=True)
    Z, n = 0, 0
    zm = {}
    for m, M in A.items():
        sd = np.nanstd(M[:, 1:], 1, keepdims=True); z = (M - 0.5) / np.where(sd > 1e-3, sd, np.nan); zm[m] = z[:, 0]
        ok = np.isfinite(z); Z = Z + np.where(ok, z, 0); n = n + ok
    Z = Z / np.sqrt(np.maximum(n, 1)); Z[n < 2] = np.nan
    mx = np.nanmax(np.abs(Z[:, 1:]), 0)
    pg = (1 + (mx[None, :] >= np.abs(Z[:, :1])).sum(1)) / (1 + n_perm); pg[~np.isfinite(Z[:, 0])] = 1.0     # fewer than 2 models: no test
    rows = []
    for j, c in enumerate(cols):
        r = dict(feature=c, table=fam[c], Z=round(float(Z[j, 0]), 3) if np.isfinite(Z[j, 0]) else "", n_models=int(n[j, 0]), p_global_meta=round(float(pg[j]), 4))
        for m, M in A.items():
            r["auc_" + m] = round(float(M[j, 0]), 3) if np.isfinite(M[j, 0]) else ""; r["z_" + m] = round(float(zm[m][j]), 2) if np.isfinite(zm[m][j]) else ""
        rows.append(r)
    rows.sort(key=lambda r: -abs(r["Z"]) if r["Z"] != "" else 0)
    with open(os.path.join(out, "meta31.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    res = dict(n_perm=n_perm, null_max_Z_median=float(np.median(mx)), null_max_Z_p95=float(np.percentile(mx, 95)),
               n_p_global_05=int((pg < 0.05).sum()), n_p_global_10=int((pg < 0.10).sum()), top=rows[:30])
    json.dump(res, open(os.path.join(out, "meta31.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print("largest |Z| on permuted labels: median %.2f, 95%% %.2f; features with p_global < 0.05: %d, < 0.10: %d" % (np.median(mx), np.percentile(mx, 95),
          (pg < 0.05).sum(), (pg < 0.10).sum()), flush=True)
    for r in rows[:25]:
        print("  %-34s Z %+.2f p_glob %.3f | olmo %s deepseek %s qwen %s skywork %s" % (r["feature"][:34], r["Z"], r["p_global_meta"], r["auc_olmo"], r["auc_deepseek"],
              r["auc_qwen"], r["auc_skywork"]), flush=True)
    print("saved %.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
