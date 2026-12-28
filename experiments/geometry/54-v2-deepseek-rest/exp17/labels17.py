"""Exp 17 recount: DeepSeek 'ours' label CSV (v1 = labels/01-multi-model-20261028, v2 = labels/02-regraded-20261031) ->
JSON in the format of the old labels_final.json ({"rows": [...]}, only task_id and numbers), read by eval_geom via LABELS.
Also checks v1 against the file exp 17 used on 28.10 (labels_final.json) and both against exp 54's labels_v{1,2}_tmp.json.
usage: labels17.py   (writes labels_v1.json, labels_v2.json next to this script)"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = {1: os.path.join(REPO, "experiments", "labels", "01-multi-model-20261028", "ours", "labels-deepseek.csv"),
       2: os.path.join(REPO, "experiments", "labels", "02-regraded-20261031", "ours", "labels-deepseek.csv")}
OLD = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels_final.json")
KEYS = ("robust_score", "p_band", "p_nonrobust", "max_drop")


def rows(path):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        d = {"task_id": r["task_id"], "hard_label": r["hard_label"]}
        d.update({k: float(r[k]) for k in KEYS})
        out.append(d)
    return out


def diff(a, b):
    A = {r["task_id"]: r for r in a}; B = {r["task_id"]: r for r in b}
    n = dict(only_a=len(set(A) - set(B)), only_b=len(set(B) - set(A)), hard=0, max_abs={k: 0.0 for k in KEYS})
    for t in set(A) & set(B):
        n["hard"] += A[t]["hard_label"] != B[t]["hard_label"]
        for k in KEYS:
            n["max_abs"][k] = max(n["max_abs"][k], abs(float(A[t][k]) - float(B[t][k])))
    return n


if __name__ == "__main__":
    for v in (1, 2):
        R = rows(SRC[v])
        json.dump({"rows": R}, open(os.path.join(HERE, "labels_v%d.json" % v), "w", encoding="utf-8"))
        cnt = {h: sum(r["hard_label"] == h for r in R) for h in ("nonrobust", "band", "robust")}
        print("v%d: %d tasks %s" % (v, len(R), cnt))
        tmp = os.path.join(HERE, "..", "labels_v%d_tmp.json" % v)
        if os.path.exists(tmp):
            print("  vs exp54 labels_v%d_tmp.json:" % v, diff(R, json.load(open(tmp, encoding="utf-8"))["rows"]))
        if os.path.exists(OLD):
            print("  vs labels_final.json (exp 17 on 28.10):", diff(R, json.load(open(OLD, encoding="utf-8"))["rows"]))
