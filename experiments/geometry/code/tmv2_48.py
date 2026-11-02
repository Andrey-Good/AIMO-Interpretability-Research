"""Exp 48: every candidate model scored on the organizers' labels of the four Small networks (aimo-interp/train-main-v2: 49 rows on 23
of our tasks; robust = max_drop <= .10, nonrobust >= .25). Per row the model of that row's network gives P(nonrobust) on that task
(in-sample features of the training tables: full = exp 41 tables, prefix = exp 46 cut tables). Reported: per network and pooled AUC
(pooled: per-network rank of P among the network's 209 tasks, so the networks are on one scale) and the accuracy at the flag-share cut.
usage: tmv2_48.py"""
import os, sys, csv, json, glob, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S, pack41 as PK
TM = r"A:\Datasets\AIMO\official-labels\train_main_v2_mapped.csv"
NET = {"deepseek-ai/DeepSeek-R1-0528-Qwen3-8B": "deepseek", "Qwen/Qwen3.5-4B": "qwen", "allenai/Olmo-3-7B-Think": "olmo",
       "Skywork/Skywork-OR1-Math-7B": "skywork"}
FM = os.path.join(S.ROOT, "experiments", "geometry", "final-models")
T = json.load(open(r"A:\Datasets\AIMO\lastlayer\texts.json", encoding="utf-8"))


def rank01(p):
    p = np.asarray(p, float); from scipy.stats import rankdata
    return (rankdata(p) - 0.5) / len(p)


def main():
    rows = [r for r in csv.DictReader(open(TM, encoding="utf-8")) if r["model_id"] in NET]
    full = PK.table_raw()
    cands = {"full exp41": lambda net, K: os.path.join(FM, "final_%s.pkl" % net),
             "full sum3 (sky)": lambda net, K: os.path.join(FM, "final_%s_sum3.pkl" % net),
             "prefix exp46": lambda net, K: os.path.join(FM, "prefix", "final_%s_k%d.pkl" % (net, K)),
             "prefix exp48 official": lambda net, K: os.path.join(FM, "prefix-official", "final_%s_k%d.pkl" % (net, K))}
    out = {}
    for K in (4096, 8192, 12288):
        tabs = {}
        for net in NET.values():
            try:
                tabs[net] = S.load(net, K, filt=False)[0]
                if net == "deepseek":
                    tabs[net]["moment"] = tabs[net].get("final_first_rel")
            except Exception:
                pass
        sp = S.split()["nets"]
        for name, path in cands.items():
            if name.startswith("full") and K != 4096:
                continue
            pooled, pooled_y, per = [], [], {}
            for net in NET.values():
                f = path(net, K)
                if not os.path.exists(f):
                    continue
                m = pickle.load(open(f, "rb"))["model"]
                if name.startswith("full"):
                    ids, raw = full[net]
                else:
                    if net not in tabs:
                        continue
                    ids = sp[net]["task_id"]; raw = tabs[net]
                n = len(ids); p = m.proba({c: np.asarray(raw.get(c, np.full(n, np.nan)), float) for c in m.raw_columns()}); r = rank01(p)
                ix = {t: i for i, t in enumerate(ids)}
                yy, ss = [], []
                for row in rows:
                    if NET[row["model_id"]] == net and row["task_id"] in ix:
                        yy.append(int(row["is_robust"] != "True")); ss.append(r[ix[row["task_id"]]])
                yy = np.array(yy); ss = np.array(ss); pooled += list(ss); pooled_y += list(yy)
                per[net] = (S.auc(ss, yy), len(yy), int(yy.sum()))
            if not pooled:
                continue
            py, ps = np.array(pooled_y), np.array(pooled)
            acc = float(((ps > 0.5) == (py == 1)).mean())
            out["%s K%d" % (name, K)] = dict(pooled_auc=S.auc(ps, py), n=len(py), nonrobust=int(py.sum()), acc_flag50=acc, per={k: v for k, v in per.items()})
            print("%-28s K%-5d pooled AUC %.3f (n %d, N %d) acc@flag50 %.3f | %s" % (name, K, S.auc(ps, py), len(py), py.sum(), acc,
                  "  ".join("%s %.2f (%d/%d)" % (k, v[0], v[2], v[1]) for k, v in per.items())))
    # problem length
    yy = np.array([int(r["is_robust"] != "True") for r in rows]); L = np.array([np.log(len(T[r["task_id"]])) for r in rows])
    print("%-28s        pooled AUC %.3f  (shorter = nonrobust)" % ("-log problem length", S.auc(-L, yy)))
    out["-log length"] = S.auc(-L, yy)
    json.dump(out, open(os.path.join(S.ROOT, "experiments", "geometry", "48-official-labels", "train_main_v2.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
