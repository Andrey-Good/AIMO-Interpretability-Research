"""Exp 56b (Andrey 05.11): the LOO of the final models standardises the scores in every step over ALL labelled tasks, the held-out
one included (label-free, but a reviewer will object). Here the same LOO with the standardisation over the TRAINING labelled tasks
of the step only, everywhere it occurs:
  - the final z of the score of every model (final41.fold_eval / sky42.run_transfer);
  - inside the models that add z-parts: Olmo 'fix + L.10' (z(P) + 1/2 z(coh) + 1/2 z(far) + z(L)) and Skywork 'sum3'
    (z(DeepSeek model) + z(Qwen model) + z(Olmo fix)).
The fits are the original ones (final41.fold41, sky42.models); only the standardisation changes. The original standardisation is
recomputed on the same fits as a control (it must give the exp 41 / 43 numbers: 0.928, 0.946, 0.908, 0.794).
LOO = leave-one-block-out over the blocks of copies; AUC over same-source pairs (check37.pairs_auc), labels O_0.20 v2.
usage: strict56.py [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "code")))
import search37 as Q
import final41 as F
import check37 as K
import sky42 as S
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
VER = {"deepseek": "DeepSeek ours v2", "qwen": "Qwen .20", "olmo": "fix + L.10"}


def idx_of(lab):
    lab = np.asarray(lab)
    return np.flatnonzero(lab) if lab.dtype == bool else lab.astype(int)


def zfun(ix):
    return lambda v: (v - v[ix].mean()) / (v[ix].std() + 1e-9)


def olmo_fixL10(w, LZ, hid, ix):
    """final41.olmo_fold 'fix + L.10' with the part standardisation over the tasks ix"""
    c = w["c"]; Mt = w["W"]["olmo"][0]; TR = ~hid; zl = zfun(ix)
    s, inf = F.fit_L3(w, LZ, TR, "0.10"); zX = inf.pop("zlens")
    sg = {k: (1.0 if zX[f] >= 0 else -1.0) for k, f in c["fix"].items()}
    fx = {k: zl(Mt[f] * sg[k]) for k, f in c["fix"].items()}
    return fx["P"] + 0.5 * fx["coh"] + 0.5 * fx["far"] + zl(s)


def fold_main(t, w, LZ, hid):
    lab = idx_of(w["lab"]); tr = np.intersect1d(lab, np.flatnonzero(~hid)); y = w["yt"]["0.20"]; te = np.flatnonzero(hid & (y >= 0))
    sc, _ = F.fold41(w, LZ, hid); s = sc[VER[t]]
    out = dict(te=te, orig=zfun(lab)(s)[te], final_only=zfun(tr)(s)[te])
    if t == "olmo":
        s0 = olmo_fixL10(w, LZ, hid, lab); s1 = olmo_fixL10(w, LZ, hid, tr)
        out["check_parts"] = float(np.abs(s0 - s).max())          # the reimplementation equals final41's 'fix + L.10'
        out["strict"] = zfun(tr)(s1)[te]
    else:
        out["strict"] = out["final_only"]
    return out


def fold_sky(w, LZ, hid):
    lab = idx_of(w["lab"]); tr = np.intersect1d(lab, np.flatnonzero(~hid)); y = w["yt"]["0.20"]; te = np.flatnonzero(hid & (y >= 0))
    m = S.models(w, LZ, hid); Ms = w["W"][S.T][0]; names = w["c"]["names"]
    def sum3(ix):
        zl = zfun(ix); fix = sum(wt * zl(Ms[names.index(c)].astype(np.float64)) for c, wt in S.FIX)
        return zl(m["DeepSeek model"]) + zl(m["Qwen model"]) + zl(fix)
    s0 = sum3(lab)
    return dict(te=te, check_parts=float(np.abs(s0 - m["sum3"]).max()), orig=zfun(lab)(s0)[te], final_only=zfun(tr)(s0)[te],
                strict=zfun(tr)(sum3(tr))[te])


def auc(z, te, y, src):
    n_, d_ = K.pairs_auc(z, np.arange(len(te)), y[te], src[te]); return n_ / d_


def main(n_jobs=4):
    n_jobs = int(n_jobs); res = {}
    for t in ("deepseek", "qwen", "olmo", "skywork"):
        t0 = time.time(); w = F.world(t); LZ = Q.build_lenses(w); y = w["yt"]["0.20"]; dup, src = w["c"]["dup"], w["c"]["src"]
        blocks = Q.blocks_of(w) if t != "skywork" else [int(b) for b in np.unique(dup[y >= 0])]
        hids = [dup == b for b in blocks]
        if t == "skywork":
            R = Parallel(n_jobs=n_jobs)(delayed(fold_sky)(w, LZ, h) for h in hids)
        else:
            R = Parallel(n_jobs=n_jobs)(delayed(fold_main)(t, w, LZ, h) for h in hids)
        R = [r for r in R if len(r["te"])]
        te = np.concatenate([r["te"] for r in R]); r_ = {}
        for k in ("orig", "final_only", "strict"):
            r_[k] = auc(np.concatenate([r[k] for r in R]), te, y, src)
        dz = np.concatenate([r["strict"] - r["orig"] for r in R])
        r_.update(n_test=int(len(te)), nonrobust=int((y[te] == 1).sum()), max_abs_dz=float(np.abs(dz).max()),
                  median_abs_dz=float(np.median(np.abs(dz))), check_parts=max([r.get("check_parts", 0.0) for r in R]),
                  seconds=round(time.time() - t0))
        res[t] = r_
        print("%-8s LOO AUC: original %.4f | strict final z only %.4f | strict everywhere %.4f  (n %d, %d nonrobust; |dz| max %.3f, "
              "median %.4f; parts check %.1e; %ds)" % (t, r_["orig"], r_["final_only"], r_["strict"], r_["n_test"], r_["nonrobust"],
                                                      r_["max_abs_dz"], r_["median_abs_dz"], r_["check_parts"], r_["seconds"]), flush=True)
    json.dump(res, open(os.path.join(HERE, "strict56.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:2])
