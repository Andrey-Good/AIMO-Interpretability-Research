"""Exp 55, section 2 item 3 (Olmo, exps 30-32): AUC profiles of the 2750 single features, 'excluded vs robust' against 'fragile vs
robust' (O_0.20), Olmo-fragile tasks with decimals (pq_has_decimal, no texts read), AUC of the decimal features on independent tasks.
Run on v1 labels (calibration against 0.15 of exp 32) and v2 (current)."""
import os, sys, csv, json, numpy as np
from scipy.stats import rankdata, spearmanr, pearsonr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
import screen30 as S30, olmo31 as O31, olmo32 as P
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TAB = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "olmo-tab")
LAB = {"v1": os.path.join(REPO, "experiments", "labels", "01-multi-model-20261028", "org-style"),
       "v2": os.path.join(REPO, "experiments", "labels", "02-regraded-20261031", "org-style")}
TXT = os.path.join(REPO, "experiments", "geometry", "32-olmo-holdout", "text32_olmo.csv")
OTH = ("deepseek", "qwen", "skywork")
res = {}
dup = P.dup_groups  # block ids (texts used only internally for Jaccard)
for ver in ("v1", "v2"):
    ids, keep, fam, data, Y, src = S30.load(TAB, os.path.join(LAB[ver], "org-olmo.csv")); y = Y["0.20"]
    F = np.vstack([data[c] for c in keep]); n = len(ids)
    pos_f, pos_e, neg = y == 1, y == -1, y == 0
    af = O31.auc_direct(F, pos_f, neg, src); ae = O31.auc_direct(F, pos_e, neg, src)
    ok = np.isfinite(af) & np.isfinite(ae)
    r = dict(n_features=len(keep), n_ok=int(ok.sum()), n_fragile=int(pos_f.sum()), n_robust=int(neg.sum()), n_excluded=int(pos_e.sum()),
             pearson=float(pearsonr(af[ok], ae[ok])[0]), spearman=float(spearmanr(af[ok], ae[ok])[0]))
    # decimals
    T = {x["task_id"]: x for x in csv.DictReader(open(TXT, encoding="utf-8"))}
    g = lambda k: np.array([float(T[i][k]) for i in ids])
    dec, money = g("pq_has_decimal") > 0, g("pq_money") > 0
    r["olmo_fragile_ids"] = [ids[i][:12] for i in np.flatnonzero(pos_f)]
    r["olmo_fragile_src"] = {"src_": int(sum(ids[i].startswith("src_") for i in np.flatnonzero(pos_f))), "text_": int(sum(ids[i].startswith("text_") for i in np.flatnonzero(pos_f)))}
    r["olmo_fragile_with_decimal"] = int((dec & pos_f).sum()); r["olmo_fragile_decimal_or_money"] = int(((dec | money) & pos_f).sum())
    r["robust_with_decimal"] = [int((dec & neg).sum()), int(neg.sum())]
    # independent tasks: other networks' fragile, not Olmo-fragile and not copies of those
    dg = dup(ids); hid = np.isin(dg, dg[pos_f])
    ind = {}
    for m in OTH:
        org = {x["task_id"]: x["org_hard_0.20"] for x in csv.DictReader(open(os.path.join(LAB[ver], "org-%s.csv" % m), encoding="utf-8"))}
        ym = np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[org[i]] for i in ids]); ym[hid] = -1
        d = {"n_fragile": int((ym == 1).sum()), "n_robust": int((ym == 0).sum())}
        for k in ("pq_has_decimal", "pq_n_decimal", "pq_asks_decimal"):
            d[k] = float(O31.auc_direct(g(k)[None], ym == 1, ym == 0, src)[0])
        d["fragile_with_decimal"] = int((dec & (ym == 1)).sum())
        ind[m] = d
    # tasks with decimals not hidden: fragile in another network?
    fr_any = np.any([np.array([{"robust": 0, "nonrobust": 1, "excluded": -1}[x["org_hard_0.20"]] for x in
                     [ {r_["task_id"]: r_ for r_ in csv.DictReader(open(os.path.join(LAB[ver], "org-%s.csv" % m), encoding="utf-8"))}[i] for i in ids]]) == 1 for m in OTH], 0)
    other_dec = dec & ~hid
    r["decimal_tasks_not_olmo_fragile_or_copies"] = int(other_dec.sum()); r["of_them_fragile_elsewhere"] = int((other_dec & fr_any).sum())
    r["independent"] = ind
    res[ver] = r
    print(ver, json.dumps(r, ensure_ascii=False))
json.dump(res, open(os.path.join(HERE, "sec2_item3.json"), "w"), indent=1, ensure_ascii=False)
