"""Exp 10, follow-up 2: when does the final answer first appear in <think>, with the confounds separated.
- ffr: first plain occurrence of the final answer string (feats10.final_first_rel)
- ffr_res: first time it is written as a result ("= X", "is X", "get X", "\\boxed{X}", ...), relative position in the think text
- in_prompt: the answer number already occurs in the problem statement (then the restatement brings it in early)
Tests on our labels and on 3 other models' labels (never used in the search): all tasks, and tasks whose answer is not in the prompt.
usage: first10.py <f209_plus.csv> <f10.csv> <logits_dir> <multi_labels_dir> <out.json> <out_feats.csv>"""
import csv, json, os, re, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from feats10 import boxed_all, norm, NUM
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

L = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
ids, names, X = E.load(sys.argv[1], L); hard, soft, W, _ = E.targets(ids, L)
R8 = X[:, names.index("A36_R_w8")]; zone = R8 > 2.19
F10 = {r["task_id"]: r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
ffr = np.array([float(F10[t]["final_first_rel"]) if F10[t]["final_first_rel"] not in ("", "nan") else np.nan for t in ids])
idx = {r["task_id"]: r["i"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
VERB = r"(?:=|\\approx|\bis\b|\bbe\b|\bget\b|\bgets\b|\bgives\b|\bequals\b|\bwas\b|\\boxed\{)"
res, inp, nd = [], [], []
for t in ids:
    m = json.loads(str(np.load(os.path.join(sys.argv[3], "t%03d.npz" % idx[t]), allow_pickle=True)["meta"]))
    b = boxed_all(m["generated_text"]); a = norm(b[-1][1]) if b else ""
    num = bool(NUM.fullmatch(a)) if a else False
    nd.append(len(re.sub(r"\D", "", a.split(".")[0])) if num else np.nan)
    if not a or "</think>" not in m["generated_text"]:
        res.append(np.nan); inp.append(False); continue
    q = re.sub(r"[\s$]", "", m["original_text"]); th = m["generated_text"].split("</think>")[0]
    core = (r"(?<![\d.])" + re.escape(a) + r"(?![\d])") if num else re.escape(a)
    inp.append(re.search(core, q) is not None)
    mm = re.search(VERB + r"\s*(?:\$|\\\(|\\\[)?\s*" + core, th)       # written as a result
    res.append(mm.start() / max(len(th), 1) if mm else 1.0)
res, inp, nd = np.array(res), np.array(inp), np.array(nd)


def auc(y, x, sel):
    s = sel & ~np.isnan(x); y, x = y[s], x[s]
    if y.min() == y.max():
        return None
    return dict(n=int(s.sum()), pos=int(y.sum()), auc=round(roc_auc_score(y, x), 3), mw_p=round(float(mannwhitneyu(x[y == 1], x[y == 0]).pvalue), 4))


def digit_perm(y, x, st, n=5000, seed=0):
    rng = np.random.default_rng(seed); real = roc_auc_score(y, x); null = []
    for _ in range(n):
        xp = x.copy()
        for k in np.unique(st):
            j = np.where(st == k)[0]; xp[j] = x[rng.permutation(j)]
        null.append(roc_auc_score(y, xp))
    return dict(auc=round(real, 3), p=round(float((np.array(null) >= real).mean()), 4))


def block(oh, extra_sel=None):
    m = oh >= 0; out = {}
    for nm, sel in (("all", m), ("not_in_prompt", m & ~inp)) + ((("zone", m & zone), ("zone_not_in_prompt", m & zone & ~inp)) if extra_sel else ()):
        out[nm] = {k: auc(oh == 1, x, sel) for k, x in (("ffr", ffr), ("ffr_res", res))}
        s = sel & ~np.isnan(res) & ~np.isnan(nd)
        if 0 < (oh[s] == 1).sum() < s.sum():
            out[nm]["ffr_res_within_digits"] = digit_perm((oh == 1)[s], res[s], np.minimum(nd[s], 4))
    return out


out = dict(n_in_prompt=int(inp.sum()), ours=block(hard, True))
out["ours"]["in_prompt_counts"] = dict(nr=int((inp & (hard == 1)).sum()), band=int((inp & (hard == -1)).sum()), r=int((inp & (hard == 0)).sum()))
out["other_models"] = {}
for mdl in ("qwen", "olmo", "skywork"):
    O = {r["task_id"]: r for r in json.load(open(os.path.join(sys.argv[4], f"labels-{mdl}.json"), encoding="utf-8"))["rows"]}
    oh = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[O[t]["hard_label"]] for t in ids])
    out["other_models"][mdl] = block(oh)
json.dump(out, open(sys.argv[5], "w"), indent=1)
print(json.dumps(out, indent=1))
with open(sys.argv[6], "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["task_id", "ffr_res", "ans_in_prompt"])
    for t, a, b in zip(ids, res, inp):
        w.writerow([t, a, int(b)])
