"""Exp 55, section 5 item 6 (Qwen): organizer-style label files of version v1/v2 in the format of exp 23, the half-train test of exp 28b
for the recommended logistic regression [moment, memory path, cluster count] (300 splits, seed 28, as tree28b.run), and
qwen_model.fit_cmd (weights on .20 / .30, out-of-fold cross table 5-fold x 20). usage: sec5_item6_qwen.py v1|v2"""
import os, sys, csv, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
import harness12 as H, models19 as M, select22 as S
from combo27 import FEATS, NAMES
from tree28 import REC
import qwen_model as QM
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VER = sys.argv[1]
LAB = os.path.join(REPO, "experiments", "labels", {"v1": "01-multi-model-20261028", "v2": "02-regraded-20261031"}[VER])
TAB = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "qwen-tab"); OURS = os.path.join(LAB, "ours", "labels-qwen.csv")
OD = os.path.join(HERE, "labels-org-%s" % VER); os.makedirs(OD, exist_ok=True)
org = list(csv.DictReader(open(os.path.join(LAB, "org-style", "org-qwen.csv"), encoding="utf-8")))
for t in ("0.10", "0.20", "0.30"):
    with open(os.path.join(OD, "labels-qwen-org%s.csv" % t), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id", "robust_score", "p_band", "hard_label"])
        for r in org:
            h = r["org_hard_" + t]; w.writerow([r["task_id"], r["org_score_" + t], 1.0 if h == "excluded" else 0.0, "band" if h == "excluded" else h])
res = {"version": VER, "half": {}}
for lname in ("ours", "org 0.10", "org 0.20", "org 0.30"):
    d = M.load(TAB, OURS if lname == "ours" else os.path.join(OD, "labels-qwen-org%s.csv" % lname[4:]))
    y = np.where(d["W"] == 0, -1, d["hard"]) if lname != "ours" else d["hard"]
    X = np.column_stack([M.feat(d, FEATS[n]) for n in NAMES]); rng = np.random.default_rng(28)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0); T = np.zeros(300)
    for j in range(300):
        tr = np.r_[rng.choice(pos, len(pos) // 2, replace=False), rng.choice(neg, len(neg) // 2, replace=False)]
        te = np.setdiff1d(np.r_[pos, neg], tr); yt = y[tr].astype(float); one = np.ones(len(tr))
        A, B = H._prep(X[tr][:, list(REC)], X[te][:, list(REC)])
        T[j] = S.auc(S.lr2(A[None], yt, one, B[None])[0], y[te] == 1, y[te] == 0)[0]
    res["half"][lname] = dict(n_pos=int(len(pos)), n_neg=int(len(neg)), train_pos=int(len(pos) // 2), median=round(float(np.median(T)), 3), q5=round(float(np.percentile(T, 5)), 3), q95=round(float(np.percentile(T, 95)), 3), mean=round(float(T.mean()), 3))
    print(VER, lname, res["half"][lname], flush=True)
json.dump(res, open(os.path.join(HERE, "item6_half_%s.json" % VER), "w"), indent=1)
QM.fit_cmd(TAB, OURS, OD, os.path.join(HERE, "qwen_fit_%s" % VER))
