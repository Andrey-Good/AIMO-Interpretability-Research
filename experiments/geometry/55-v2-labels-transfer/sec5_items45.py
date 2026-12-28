"""Exp 55, section 5 items 4-5: single-feature AUCs on Qwen / Skywork / Olmo (and DeepSeek's R8 as a predictor of their labels),
protocol of exps 19, 21, 25 (screen19.Screen.auc_s: AUC over same-source pairs; one-sided p from 5000 label permutations inside each
source, seed 0). Three label sets per network: ours nonrobust+band vs robust (nrb), ours nonrobust vs robust (nr), O_0.20.
usage: sec5_items45.py v1|v2 out.json"""
import os, sys, csv, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
import screen19 as S19
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VER = sys.argv[1]
LAB = os.path.join(REPO, "experiments", "labels", {"v1": "01-multi-model-20261028", "v2": "02-regraded-20261031"}[VER])
T = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer")
TAB = {"qwen": os.path.join(T, "qwen-tab"), "skywork": os.path.join(T, "skywork-tab"), "olmo": os.path.join(T, "olmo-tab"), "deepseek": os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-tab")}
FEAT = {"R8": "A36_R_w8", "R8 no signs": "R8_noop_ph", "R8 think": "R8_think", "R8 full dim": "R8_full", "R8 raw": "R8_raw", "R8 w4": "A36_R_w4", "R8 w16": "A36_R_w16",
        "R8 w32": "A36_R_w32", "R8 w64": "A36_R_w64", "moment": "af_final_first_rel", "RQA longest": "st4096_rqa5_Lmax_rel", "RQA longest (st)": "st_rqa5_Lmax_rel",
        "entropy p90": "ent_p90", "entropy mean": "ent_mean", "clusters (p8_st_hd_k)": "p8_st_hd_k", "length": "loglen"}
NPERM = 5000
def labels(m, ids):
    O = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LAB, "org-style", "org-%s.csv" % m), encoding="utf-8"))}
    U = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(LAB, "ours", "labels-%s.csv" % m), encoding="utf-8"))}
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[U[i]["hard_label"]] for i in ids])
    org = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[O[i]["org_hard_0.20"]] for i in ids])
    return hard, org
res = {"version": VER, "nperm": NPERM, "labels_dir": LAB}
tabs = {m: S19.load_tables(TAB[m]) for m in TAB}
def plain_auc(f, pos, neg):
    from scipy.stats import rankdata
    ok = np.isfinite(f) & (pos | neg); r = rankdata(f[ok]); p = pos[ok]; n1 = p.sum(); n0 = (~p).sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def one(fdata, ids_f, tgt, feats):
    """feature values fdata (dict name -> array over ids_f) against the labels of network tgt (aligned by id)"""
    ids_t = list(tabs[tgt][0]); hard, org = labels(tgt, ids_t); src = np.array([i.startswith("text_") for i in ids_t]).astype(int)
    pos_ix = {i: k for k, i in enumerate(ids_f)}
    sc = S19.Screen(hard, np.zeros(len(ids_t)), org, np.zeros(len(ids_t)), NPERM, src, seed=0)
    out = {"n": len(ids_t), "n_nonrobust": int((hard == 1).sum()), "n_band": int((hard == -1).sum()), "n_fragile_O20": int((org == 1).sum()), "n_robust_O20": int((org == 0).sum()),
           "n_robust_ours": int((hard == 0).sum()), "features": {}}
    for k, col in feats.items():
        if col not in fdata:
            continue
        f = np.array([fdata[col][pos_ix[i]] if i in pos_ix else np.nan for i in ids_t]); r = {}
        for tag, pos, neg in (("nrb", (hard == 1) | (hard == -1), hard == 0), ("nr", hard == 1, hard == 0), ("O20", org == 1, org == 0)):
            a = sc.auc_s(f, pos, neg); real = float(a[0]); null = a[1:][np.isfinite(a[1:])]
            p_hi = float((1 + (null >= real).sum()) / (1 + len(null))); p_lo = float((1 + (null <= real).sum()) / (1 + len(null)))
            r[tag] = dict(auc=round(real, 3), plain=round(plain_auc(f, pos, neg), 3), p_high=round(p_hi, 4), p_low=round(p_lo, 4))
        out["features"][k] = r
    return out
res["on_own"] = {}
for m in ("qwen", "skywork", "olmo"):
    ids, cols, fam, data = tabs[m]; res["on_own"][m] = one(data, ids, m, FEAT); print(m, "own done", flush=True)
res["deepseek_R8_on"] = {}
ids, cols, fam, data = tabs["deepseek"]
for m in ("qwen", "skywork", "olmo"):
    res["deepseek_R8_on"][m] = one(data, ids, m, {k: FEAT[k] for k in ("R8", "R8 no signs", "moment", "length", "R8 think")}); print("ds on", m, flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
for m in res["on_own"]:
    d = res["on_own"][m]; print("==", m, {k: d[k] for k in d if k != "features"})
    for k, r in d["features"].items():
        print("  %-24s nrb %.3f (hi p %.3f) | nr %.3f | O20 %.3f (plain %.3f, p_hi %.3f p_lo %.3f)" % (k, r["nrb"]["auc"], r["nrb"]["p_high"], r["nr"]["auc"], r["O20"]["auc"], r["O20"]["plain"], r["O20"]["p_high"], r["O20"]["p_low"]))
for m in res["deepseek_R8_on"]:
    d = res["deepseek_R8_on"][m]; print("== DeepSeek feature on", m)
    for k, r in d["features"].items():
        print("  %-14s nrb %.3f | nr %.3f | O20 %.3f" % (k, r["nrb"]["auc"], r["nr"]["auc"], r["O20"]["auc"]))
