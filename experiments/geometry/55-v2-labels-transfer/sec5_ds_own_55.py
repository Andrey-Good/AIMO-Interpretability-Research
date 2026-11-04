"""Exp 55, item 4: DeepSeek's own R8 scale gradient (w = 4, 16, 32, 64) against DeepSeek's labels, protocol of sec5_items45 (auc_s)."""
import sys, json
sys.argv = ["x", sys.argv[1], "/dev/null"]
exec(open("sec5_items45.py", encoding="utf-8").read().split("res[\"on_own\"] = {}")[0])
ids, cols, fam, data = tabs["deepseek"]
F2 = {k: FEAT[k] for k in ("R8", "R8 no signs", "R8 w4", "R8 w16", "R8 w32", "R8 w64", "moment", "length")}
out = one(data, ids, "deepseek", F2)
print(VER, {k: out[k] for k in out if k != "features"})
for k, r in out["features"].items():
    print("  %-12s nrb %.3f | nr %.3f | O20 %.3f (plain %.3f)" % (k, r["nrb"]["auc"], r["nr"]["auc"], r["O20"]["auc"], r["O20"]["plain"]))
json.dump(out, open("ds_own_%s.json" % VER, "w"), indent=1)
