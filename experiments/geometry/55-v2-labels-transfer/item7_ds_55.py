"""Exp 55, section 5 item 7 (end): L of the three other networks (Olmo, Qwen, Skywork; O_0.20) on DeepSeek, leave-one-block-out, and
the DeepSeek model [R8 without operators x 8 offsets, moment] (main_model, soft 'ours' labels or O_0.20) with L added as in exp 33
('sum w' = z(logit p) + w z(L), z over the labelled tasks of the fold; w = 1/2, 1). Same L as shared34.fit_L (lens of the three, top 50,
C = 0.1, balanced), every fold hides the block of the test task from every network.
usage: item7_ds_55.py v1|v2 out.json [n_jobs]"""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import search37 as Q, final41 as F, shared34 as S, cross33 as X, olmo32 as P, main_model as MM
from joblib import Parallel, delayed
VER, OUT = sys.argv[1], sys.argv[2]; NJ = int(sys.argv[3]) if len(sys.argv) > 3 else 8; t0 = time.time()
w = F.world("deepseek") if VER == "v2" else X.world("deepseek")
c = w["c"]; src, dup = c["src"], c["dup"]; y = w["yt"]["0.20"]; lab = w["lab"]; oth = ["olmo", "qwen", "skywork"]
print(VER, "DeepSeek labelled", len(lab), "fragile", int((y[lab] == 1).sum()), flush=True)
zl = lambda v: (v - v[lab].mean()) / (v[lab].std() + 1e-9)


def fold(b):
    hid = dup == b; Z = {m: X.zs(w, m, np.flatnonzero((w["Y"][m]["0.20"] >= 0) & ~hid), w["Y"][m]["0.20"]) for m in oth}
    mod, top = S.fit_L(w, "deepseek", hid, oth, Z); Ls = S.read(w, mod, top, "deepseek"); out = {"L": Ls}
    X8 = w["X8"]; cols = lambda s: np.c_[X8[:, s], X8[:, MM.OFFSETS]]
    soft = {".20": ((y == 1).astype(float), (y >= 0).astype(float))}
    soft["ours" if VER == "v1" else "ours v2"] = w["ours"] if VER == "v1" else w["ours2"]
    for nm, (sv, wv) in soft.items():
        Dv = np.flatnonzero((wv > 0) & ~hid); ms = [MM.fit_main(cols(s)[Dv], sv[Dv], wv[Dv]) for s in range(MM.OFFSETS)]
        p = X.logit(np.mean([m.predict_proba(cols(s))[:, 1] for s, m in enumerate(ms)], 0)); out[nm] = zl(p)
        for wt in (0.5, 1.0):
            out["%s + %g L" % (nm, wt)] = zl(p) + wt * zl(Ls)
    return b, {k: v[hid] for k, v in out.items()}, hid


blocks = np.unique(dup[lab]); R = Parallel(n_jobs=NJ)(delayed(fold)(b) for b in blocks)
keys = list(R[0][1]); S_ = {k: np.full(len(y), np.nan) for k in keys}
for b, o, hid in R:
    for k in keys:
        S_[k][hid] = o[k]
res = {"version": VER, "n_labelled": int(len(lab)), "n_fragile": int((y[lab] == 1).sum()), "loo_auc": {}}
for k in keys:
    res["loo_auc"][k] = float(P.auc_src(S_[k][None], lab, y[lab], src[lab])[0]); print("%-22s LOO AUC %.3f" % (k, res["loo_auc"][k]), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("done %.0fs" % (time.time() - t0))
