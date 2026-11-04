"""Exp 54: merge the component results into result.json (+ a few derived numbers). usage: merge54.py"""
import os, json, csv
import numpy as np
from common54 import *

D = HERE
load = lambda f: json.load(open(os.path.join(D, f), encoding="utf-8")) if os.path.exists(os.path.join(D, f)) else None
res = {"exp": 54, "title": "Recount of the DeepSeek-section numbers that were computed on old labels (v1) on the current labels (v2), CPU only",
       "labels": {"ours v2 (soft)": "12 nonrobust / 16 band / 181 robust", "O_0.10": "30 / 156 robust / 23 excl", "O_0.20": "16 / 156 / 37", "O_0.30": "8 / 156 / 45",
                  "v1 for comparison": "ours 14/17/178; O_0.10 31/155/23; O_0.20 18/155/36; O_0.30 9/155/45"},
       "seeds": {"cv_folds": "StratifiedKFold(5, shuffle, random_state = repetition number)", "boosting": "random_state 0 (main_model.PARAMS)",
                 "permutations": "default_rng(1) unless noted (digit strata: rng(0), 5000); bootstrap default_rng(0), 2000",
                 "shuffled moment (item 6)": "default_rng(1), 100 copies", "screens": "f13: rng(0), 30 perms; graph/clusters: rng(14), 10 perms",
                 "numpy MLP": "seeds 1000..1009 inside each fit (replica of the torch MLP)"}}
for key, f in (("analysis_items_2_5", "analysis54.json"), ("families_item1", "families54.json"), ("models_item6", "models54_models.json"), ("shifts_item7", "models54_shifts.json"),
               ("orgt_items_7_8", "models54_orgt.json"), ("screen_f13_item5", "screen54_f13.json"), ("screen_graph_item9", "screen54_graph.json"),
               ("screen_clusters_item9", "screen54_clusters.json"), ("signature_gru_item9_10", "sig54.json"), ("probe09_item9", "probe09_v2.json")):
    res[key] = load(f)
# logits/04 nested len+best1 (text outputs of eval_labels6.py / nested_final.py)
res["logits04_nested_item9"] = {v: {"eval_labels6": open(os.path.join(D, "logits04_eval_%s.out" % v), encoding="utf-8").read().splitlines()[-12:],
                                    "nested_final": open(os.path.join(D, "logits04_nested_%s.out" % v), encoding="utf-8").read().splitlines()} for v in ("v2", "v1")
                                if os.path.exists(os.path.join(D, "logits04_nested_%s.out" % v))}
# R8 of the reasoning part without the 6 tasks that have no </think> (f13 version, as the original report)
B0, S2, S1, R12 = setup()
F13 = H.read_feats(os.path.join(H.TAB, "f13.csv"), B0)
res["R8_think_f13_nan_excluded"] = {lk: round(auc(L["hard"][L["hard"] >= 0] == 1, F13["R8_think"][L["hard"] >= 0]), 3) for lk, L in
                                    (("O_0.20 v2", S2["O_0.20"]), ("ours v2 hard", S2["ours"]), ("ours v1 hard", S1["ours"]), ("O_0.20 v1", S1["O_0.20"]))}
json.dump(res, open(os.path.join(D, "result.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("saved", os.path.getsize(os.path.join(D, "result.json")), "bytes; missing:", [k for k, v in res.items() if v is None])
