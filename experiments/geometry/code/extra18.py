"""Exp 18, follow-up checks after eval18 on Qwen (R8 did not carry over):
- bootstrap 95% CI of the single-feature AUCs on the other model (only 6 nonrobust -> wide);
- R8 on the <think> part only and its residual on length (R8 of Qwen falls with length, DeepSeek's grows);
- models on the moment alone and [moment, length] (the moment is the only input that kept its AUC);
- the same task in both models: DeepSeek's features against the other model's labels and back (task property or model property?);
- how the two models' labels and features agree per task.
usage: extra18.py <other_feats.csv> <labels-other.csv> <proj_dir> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob, json, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval18 as E
from eval16 import resid
from features import _slow_ratio
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def boot_auc(y, f, n=2000):
    ok = np.isfinite(f); y, f = y[ok], f[ok]; rng = np.random.default_rng(0); a = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            a.append(roc_auc_score(y[i], f[i]))
    return [round(roc_auc_score(y, f), 3), round(np.percentile(a, 2.5), 3), round(np.percentile(a, 97.5), 3)]


def main(feats_csv, labels_csv, pdir, out_json):
    D = E.deepseek(); Q = E.other(feats_csv, labels_csv); res = {}
    # R8 on <think> only
    import csv
    te = {r["task_id"]: int(r["think_tok"]) for r in csv.DictReader(open(feats_csv, encoding="utf-8"))}
    r8t = []
    for t in Q["ids"]:
        z = np.load(os.path.join(pdir, t + ".npz")); k = z["keep"][:te[t]]
        r8t.append(np.mean([_slow_ratio(z["proj"][:te[t]].astype(np.float64)[k][s:], 8) for s in range(8)]))
    Q["R8think"] = np.array(r8t); Q["R8len"] = resid(Q["R8"].mean(1), Q["loglen"]); D["R8len"] = resid(D["R8"].mean(1), D["loglen"])
    res["singles_ci"] = {}
    for nm, d, f in (("R8 qwen", Q, Q["R8"].mean(1)), ("R8 think-only qwen", Q, Q["R8think"]), ("R8 | length qwen", Q, Q["R8len"]),
                     ("R8 | length deepseek", D, D["R8len"]), ("moment qwen", Q, Q["mom"]), ("length qwen", Q, Q["loglen"]),
                     ("R8 deepseek", D, D["R8"].mean(1)), ("moment deepseek", D, D["mom"])):
        m = d["hard"] >= 0; nb = d["hard"] != 0
        res["singles_ci"][nm] = dict(nr_vs_r=boot_auc(d["hard"][m], f[m]), nr_band_vs_r=boot_auc(nb.astype(int), f))
        print("%-22s nr vs r %s | nr+band vs r %s" % (nm, res["singles_ci"][nm]["nr_vs_r"], res["singles_ci"][nm]["nr_band_vs_r"]), flush=True)
    # moment-only models inside Qwen
    sets = {"main [R8, moment]": ["R8", "mom"], "moment": ["mom"], "moment + length": ["mom", "loglen"], "R8 + length": ["R8", "loglen"]}
    P = E.oof(Q, sets, 20); res["within_other"] = {}
    for k in sets:
        res["within_other"][k] = r = E.report(Q, P[k], None if k == "main [R8, moment]" else P["main [R8, moment]"])
        print("Q %-20s %s" % (k, r), flush=True)
    res["const_ll_other"] = E.const_ll(Q)
    # same task, other model
    jd = {t: i for i, t in enumerate(D["ids"])}; common = [t for t in Q["ids"] if t in jd]; iq = np.arange(len(Q["ids"])); idd = np.array([jd[t] for t in common])
    res["cross"] = {}
    for nm, f, y in (("DeepSeek R8 -> Qwen labels", D["R8"].mean(1)[idd], Q["hard"][iq]), ("DeepSeek moment -> Qwen labels", D["mom"][idd], Q["hard"][iq]),
                     ("Qwen R8 -> DeepSeek labels", Q["R8"].mean(1), D["hard"][idd]), ("Qwen moment -> DeepSeek labels", Q["mom"], D["hard"][idd]),
                     ("DeepSeek soft label -> Qwen labels", D["soft"][idd], Q["hard"][iq])):
        m = y >= 0; res["cross"][nm] = boot_auc(y[m], f[m]); print("%-36s AUC %s" % (nm, res["cross"][nm]), flush=True)
    res["rho_R8_between_models"] = round(float(spearmanr(D["R8"].mean(1)[idd], Q["R8"].mean(1)).statistic), 3)
    res["rho_moment_between_models"] = round(float(spearmanr(D["mom"][idd], Q["mom"], nan_policy="omit").statistic), 3)
    res["rho_length_between_models"] = round(float(spearmanr(D["loglen"][idd], Q["loglen"]).statistic), 3)
    print({k: res[k] for k in res if k.startswith("rho")}, flush=True)
    json.dump(res, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
