"""Exp 55: collects the numbers of the partial runs into result.json and prints the lines of the README table."""
import os, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); J = lambda f: json.load(open(os.path.join(H, f), encoding="utf-8")) if os.path.exists(os.path.join(H, f)) else None
R = {}
# ---- section 2
s2 = J("sec2_items12.json"); s3 = J("sec2_item3.json")
R["sec2"] = {"items12": s2, "item3": s3}
# ---- items 4-5
a1, a2 = J("items45_v1.json"), J("items45_v2.json"); d1, d2 = J("ds_own_v1.json"), J("ds_own_v2.json")
R["items45"] = {"v1": a1, "v2": a2, "deepseek_own_v1": d1, "deepseek_own_v2": d2}
R["meta21_v2"] = J("meta21_v2.json")
# ---- item 6
R["item6"] = {"half_v1": J("item6_half_v1.json"), "half_v2": J("item6_half_v2.json"), "qwen_fit_v1": J("qwen_fit_v1/qwen_model.json"), "qwen_fit_v2": J("qwen_fit_v2/qwen_model.json"),
              "eval18_v2_moment_models": (J("extra18_qwen_v2.json") or {}).get("within_other"), "screen19_v2": J("screen19_qwen_v2_families.json")}
# ---- item 7
R["item7"] = {"tab_v1": J("item7_tab_v1.json"), "tab_v2": J("item7_tab_v2.json"), "shared_v1": J("item7_shared_v1.json"), "shared_v2": J("item7_shared_v2.json"),
              "deepseek_v1": J("item7_ds_v1.json"), "deepseek_v2": J("item7_ds_v2.json")}
R["meta"] = {"labels_v1": "experiments/labels/01-multi-model-20261028", "labels_v2": "experiments/labels/02-regraded-20261031", "python": "C:/Dev/AIMO-Interpretability-Challenge-2026/.venv (sklearn 1.8.0, numpy 2.5.1)"}
json.dump(R, open(os.path.join(H, "result.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
print("result.json written", os.path.getsize(os.path.join(H, "result.json")), "bytes")
