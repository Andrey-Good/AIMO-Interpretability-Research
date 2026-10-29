"""Which labels to train the DeepSeek main model on (Andrey 29.10): ours (soft) or organizer-style .10 / .20 / .30.
The main model (depth-2 boosting on [R8 without math operators, moment], mean of the 8 block-offset models) is trained out of
fold (5-fold x 20) on each label set and its prediction is scored on every label set: AUC nonrobust vs robust of the target and
false alarms at 70% of the target's nonrobust caught. Folds are stratified by the training set's classes.
usage: ds_cross29.py <org-deepseek.csv> <out.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from org24 import label_sets
from select22 import low_priority
from sklearn.metrics import roc_auc_score


def score(p, h):
    pos, neg = h == 1, h == 0; m = pos | neg; k = int(np.ceil(0.7 * pos.sum())); pk = np.sort(p[pos])[::-1][k - 1]
    return dict(auc=round(float(roc_auc_score(pos[m], p[m])), 3), FP_at_70=int((p[neg] >= pk).sum()), k70=k)


def main(org_csv, out):
    low_priority(); t0 = time.time(); B = H.base(); B0 = dict(B)
    R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B); Xs = [np.c_[R["R8_noop_off%d" % s], B["moment"]] for s in range(8)]
    sets = label_sets(org_csv, B0); res = {"cross": {}}
    for tk, L in sets.items():
        H._CACHE["B"] = dict(B0, **L)
        p = np.mean(H.oof_many(Xs, "gb", 20), 0)
        res["cross"]["train " + tk] = {"test " + ek: score(p, E["hard"]) for ek, E in sets.items()}
        print("train %-8s %s (%.0fs)" % (tk, {k: (v["auc"], v["FP_at_70"]) for k, v in res["cross"]["train " + tk].items()}, time.time() - t0), flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
