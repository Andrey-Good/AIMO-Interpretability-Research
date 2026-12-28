"""Exp 10, follow-up: size of the final answer and when it first appears in the text.
Found after the fact (09's best probe window was the final \\boxed; 10's best text feature was final_first_rel), so it is tested
on things the search never saw: a stratified permutation inside digit-count strata, and the robustness labels of 3 other models.
usage: answer10.py <f209_plus.csv> <f10.csv> <logits_dir> <multi_labels_dir> <out.json> <out_feats.csv>"""
import csv, json, os, re, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from feats10 import boxed_all, norm
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr, mannwhitneyu

L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
R8 = X[:, names.index("A36_R_w8")]; LN = X[:, names.index("loglen")]; zone = R8 > 2.19
F10 = {r["task_id"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
ffr = np.array([float(F10[t]["final_first_rel"]) if F10[t]["final_first_rel"] not in ("", "nan") else np.nan for t in ids])
idx = {r["task_id"]: r["i"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
ans = []
for t in ids:
    m = json.loads(str(np.load(os.path.join(sys.argv[3], "t%03d.npz" % idx[t]), allow_pickle=True)["meta"]))
    b = boxed_all(m["generated_text"]); ans.append(norm(b[-1][1]) if b else "")
isnum = np.array([bool(re.fullmatch(r"-?\d+(?:\.\d+)?", a)) for a in ans])
nd = np.array([len(re.sub(r"\D", "", a.split(".")[0])) if n else np.nan for a, n in zip(ans, isnum)])
lg = np.array([np.log10(abs(float(a)) + 1) if n else np.nan for a, n in zip(ans, isnum)])
out = dict(n_numeric=int(isnum.sum()), digits_hist={int(k): int((nd == k).sum()) for k in np.unique(nd[~np.isnan(nd)])})


def auc(y, x, sel):
    s = sel & ~np.isnan(x); y = y[s]; x = x[s]
    if y.min() == y.max():
        return None
    return dict(n=int(s.sum()), pos=int(y.sum()), auc=round(roc_auc_score(y, x), 3), mw_p=round(float(mannwhitneyu(x[y == 1], x[y == 0]).pvalue), 4))


m = hard >= 0
out["ours"] = {nm: {"all": auc(hard == 1, x, m), "zone": auc(hard == 1, x, m & zone)}
               for nm, x in (("digits", nd), ("log10_answer", lg), ("final_first_rel", ffr), ("R8", R8), ("loglen", LN))}
# does the 'first appearance' carry anything beyond the digit count? permute it inside digit-count strata (1, 2, 3, >=4 digits)
strata = np.where(np.isnan(nd), -1, np.minimum(nd, 4))
rng = np.random.default_rng(0)
for nm, sel in (("all", m), ("zone", m & zone)):
    s = sel & ~np.isnan(ffr) & ~np.isnan(nd); y = (hard == 1)[s]; x = ffr[s]; st = strata[s]
    real = roc_auc_score(y, x); null = []
    for _ in range(5000):
        xp = x.copy()
        for k in np.unique(st):
            j = np.where(st == k)[0]; xp[j] = x[rng.permutation(j)]
        null.append(roc_auc_score(y, xp))
    null = np.array(null)
    out[f"first_rel_within_digit_strata_{nm}"] = dict(auc=round(real, 3), null_mean=round(float(null.mean()), 3), p=round(float((null >= real).mean()), 4))
    for k in (1, 2, 3, 4):
        j = st == k
        if 0 < y[j].sum() < j.sum():
            out[f"first_rel_within_digit_strata_{nm}"][f"auc_digits{k}"] = [round(roc_auc_score(y[j], x[j]), 3), int(j.sum()), int(y[j].sum())]
# replication on other models' labels for the same tasks
out["other_models"] = {}
for mdl in ("qwen", "olmo", "skywork"):
    O = {r["task_id"]: r for r in json.load(open(os.path.join(sys.argv[4], f"labels-{mdl}.json"), encoding="utf-8"))["rows"]}
    oh = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[O[t]["hard_label"]] for t in ids]); os_ = np.array([1 - O[t]["robust_score"] for t in ids])
    om = oh >= 0; r = dict(n_nr=int((oh == 1).sum()), n_band=int((oh == -1).sum()))
    for nm, x in (("digits", nd), ("log10_answer", lg), ("final_first_rel", ffr), ("R8_deepseek", R8), ("loglen_deepseek", LN)):
        ok = ~np.isnan(x)
        r[nm] = dict(auc_hard=auc(oh == 1, x, om), spearman_soft=round(spearmanr(x[ok], os_[ok])[0], 3),
                     spearman_p=round(float(spearmanr(x[ok], os_[ok])[1]), 4))
    out["other_models"][mdl] = r
json.dump(out, open(sys.argv[5], "w"), indent=1)
print(json.dumps(out, indent=1))
with open(sys.argv[6], "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["task_id", "ans_digits", "ans_log10"])
    for t, a, b in zip(ids, nd, lg):
        w.writerow([t, a, b])
