"""Extra DeepSeek versions for submission (Andrey 29.10): the main model (depth-2 boosting on [R8 without math operators,
moment], 8 block-offset models, main_model.PARAMS) trained on all tasks with the organizer-style labels .20 and .30
(nonrobust = 1, robust = 0, excluded tasks left out). Saved in the format of main_model.pkl, so main_model.py predict reads them.
usage: ds_versions29.py <org-deepseek.csv> <out_dir>"""
import os, pickle, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness12 as H
from main_model import fit_main, predict_ens, PARAMS, INPUTS, OFFSETS
from org24 import label_sets


def main(org_csv, out):
    B = H.base(); R = H.read_feats(os.path.join(H.TAB, "f12b.csv"), B)
    X8 = np.c_[np.column_stack([R["R8_noop_off%d" % s] for s in range(OFFSETS)]), B["moment"]]
    for v in ("0.20", "0.30"):
        L = label_sets(org_csv, B)["org " + v]; keep = L["W"] > 0; y = L["soft"][keep]
        models = [fit_main(np.c_[X8[keep, s], X8[keep, OFFSETS]], y, np.ones(keep.sum())) for s in range(OFFSETS)]
        thr = float(y.mean()); p = predict_ens(models, X8)
        path = os.path.join(out, "main_model_org%s.pkl" % v.replace(".", ""))
        pickle.dump(dict(models=models, offsets=OFFSETS, params=PARAMS, inputs=INPUTS, threshold=thr, labels="organizer-style DeepSeek, threshold " + v,
                         n_train=int(keep.sum()), n_nonrobust=int(y.sum()), trained=time.strftime("%Y-%m-%d %H:%M")), open(path, "wb"))
        h = L["hard"]
        print("org %s: %d tasks (%d nonrobust), threshold %.3f; on its own training tasks alarms: %d of %d nonrobust, %d of %d robust -> %s"
              % (v, keep.sum(), y.sum(), thr, (p[h == 1] >= thr).sum(), (h == 1).sum(), (p[h == 0] >= thr).sum(), (h == 0).sum(), path), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
