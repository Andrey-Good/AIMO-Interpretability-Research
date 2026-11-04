"""Exp 55, section 2 of the paper (labels) on the current labels (labels/02-regraded-20261031), CPU only.
Items: 1 label as a measurement, 2 shared fragility, 3 fragility is not difficulty (Olmo, exps 30-32)."""
import os, sys, csv, json, itertools, numpy as np
from scipy.stats import fisher_exact, rankdata, spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
L1 = os.path.join(REPO, "experiments", "labels", "01-multi-model-20261028"); L2 = os.path.join(REPO, "experiments", "labels", "02-regraded-20261031")
NETS = ("deepseek", "qwen", "skywork", "olmo")
def rd(p): return {r["task_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}
res = {}
for ver, base in (("v1", L1), ("v2", L2)):
    org = {m: rd(os.path.join(base, "org-style", "org-%s.csv" % m)) for m in NETS}
    ours = {m: rd(os.path.join(base, "ours", "labels-%s.csv" % m)) for m in NETS}
    ids = sorted(org["olmo"]); r = {}
    # 1. posterior of 'true drop below threshold'
    for t in ("0.10", "0.20", "0.30"):
        fr, ro = {}, {}
        for m in NETS:
            fr[m] = [float(org[m][i]["org_score_" + t]) for i in ids if org[m][i]["org_hard_" + t] == "nonrobust"]
            ro[m] = [float(org[m][i]["org_score_" + t]) for i in ids if org[m][i]["org_hard_" + t] == "robust"]
        r["post_" + t] = {"fragile_mean": {m: [float(np.mean(fr[m])), len(fr[m])] for m in NETS}, "robust_mean": {m: [float(np.mean(ro[m])), len(ro[m])] for m in NETS}}
    # unsure: DeepSeek ours-nonrobust with zone_confidence < 0.8 (exp 04 protocol) and O_0.20-fragile
    zc = {i: float(ours["deepseek"][i]["zone_confidence"]) for i in ids}
    nr_ours = [i for i in ids if ours["deepseek"][i]["hard_label"] == "nonrobust"]
    f20 = [i for i in ids if org["deepseek"][i]["org_hard_0.20"] == "nonrobust"]
    r["deepseek_unsure"] = {"ours_nonrobust": len(nr_ours), "ours_nonrobust_zc<0.8": sum(zc[i] < 0.8 for i in nr_ours),
                            "O0.20_fragile": len(f20), "O0.20_fragile_zc<0.8": sum(zc[i] < 0.8 for i in f20),
                            "O0.20_fragile_in_ours_nonrobust": sum(i in set(nr_ours) for i in f20),
                            "O0.20_fragile_pnonrobust<0.5": sum(float(ours["deepseek"][i]["p_nonrobust"]) < 0.5 for i in f20)}
    # 2. overlap at O_0.20
    Y = {m: np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[org[m][i]["org_hard_0.20"]] for i in ids]) for m in NETS}
    pairs = {}
    for p, q in itertools.combinations(NETS, 2):
        k = (Y[p] >= 0) & (Y[q] >= 0); tb = np.array([[((Y[p] == a) & (Y[q] == b) & k).sum() for b in (0, 1)] for a in (0, 1)])
        orh = (tb[0, 0] + .5) * (tb[1, 1] + .5) / ((tb[0, 1] + .5) * (tb[1, 0] + .5))
        pairs["%s-%s" % (p, q)] = dict(n=int(k.sum()), table=tb.ravel().tolist(), odds=float(orh), fisher=float(fisher_exact(tb, alternative="greater")[1]))
    kN = np.sum([Y[m] == 1 for m in NETS], 0)
    r["overlap"] = dict(pairs=pairs, odds_range=[min(v["odds"] for v in pairs.values()), max(v["odds"] for v in pairs.values())],
                        qwen_fragile=int((Y["qwen"] == 1).sum()), qwen_fragile_also_deepseek=int(((Y["qwen"] == 1) & (Y["deepseek"] == 1)).sum()),
                        ge1=int((kN >= 1).sum()), ge2=int((kN >= 2).sum()), ge3=int((kN >= 3).sum()), all4=int((kN == 4).sum()), hist=np.bincount(kN, minlength=5).tolist(),
                        ids_ge3=[ids[i][:12] for i in np.flatnonzero(kN >= 3)], ids_all4=[ids[i][:12] for i in np.flatnonzero(kN == 4)])
    res[ver] = r
    if ver == "v2":
        res["_ids"] = ids; res["_Y"] = {m: Y[m].tolist() for m in NETS}
json.dump({k: v for k, v in res.items() if not k.startswith("_")}, open(os.path.join(HERE, "sec2_items12.json"), "w"), indent=1, ensure_ascii=False)
for v in ("v1", "v2"):
    print("==", v)
    for t in ("0.10", "0.30"):
        print(t, "fragile", {m: round(x[0], 2) for m, x in res[v]["post_" + t]["fragile_mean"].items()}, "robust", {m: round(x[0], 2) for m, x in res[v]["post_" + t]["robust_mean"].items()})
    print(res[v]["deepseek_unsure"]); o = res[v]["overlap"]; print({k: o[k] for k in o if k != "pairs"})
