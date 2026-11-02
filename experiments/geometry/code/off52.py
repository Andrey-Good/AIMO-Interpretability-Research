"""Exp 52 step 3c: the STANDARD nested feature search of exp 50 (off50.run_config / cycle, unchanged) with the teammate's greedy score as the forced
input (track B), pooled model and a model per network, configs A and B of exp 50 (fixed-K prefix pool). The only change: the tm column is
the greedy score (an52.greedy_by_row; SRC env: g512 / g2048raw / g2048std) as a normal score of its rank inside the network over the labelled rows,
and the population on which a held-out row is ranked is the network's labelled rows (the greedy score exists only there; as in exp 51).
usage: off52.py [n_perm=30] [n_jobs=11] [nrep=3] [nrep_net=2] [only=A:B,B:B]    -> 52-greedy-tm/off52_<SRC>.json, .log"""
import os, sys, json, copy, time
import numpy as np
from scipy.stats import rankdata, norm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import off49 as O
import off50 as P
import an52 as A

P.EXP = A.EXP
NETS = O.NETS
_orig = P.build_aug
G = {}


def build_aug52(cfg):
    names, Z = _orig(cfg); out = {}
    for gi, n in enumerate(NETS):
        k = G["net"] == gi; idx = G["i"][k]; gv = G["g"][k]
        z = norm.ppf((rankdata(-gv) - 0.5) / len(gv))                       # higher = nonrobust
        pos = {int(i): j for j, i in enumerate(idx)}
        order = np.array(sorted(pos)); M = Z[n][order].copy(); M[:, -1] = [z[list(idx).index(i)] for i in order]
        out[n] = M; G.setdefault("pos", {})[n] = {int(i): j for j, i in enumerate(order)}
    return names, out


def main(n_perm=30, n_jobs=11, nrep=3, nrep_net=2, only="A:B,B:B"):
    n_perm, n_jobs, nrep, nrep_net = int(n_perm), int(n_jobs), int(nrep), int(nrep_net); t0 = time.time()
    W = A.world(); assert np.isfinite(W["g"]).all(), "greedy rows missing"
    G.update(g=W["g"], net=W["net"], i=W["R"].i)
    R = copy.copy(W["R"]); P.build_aug = build_aug52; build_aug52(P.CFG["A"])                       # fills G["pos"]
    R.i = np.array([G["pos"][NETS[g]][int(i)] for g, i in zip(W["net"], W["R"].i)])
    log = open(os.path.join(A.EXP, "off52_%s.log" % A.SRC), "a", encoding="utf-8")
    def pt(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
    out = {}
    for job in only.split(","):
        tag, track = job.split(":")
        out[job] = P.run_config(tag, P.CFG[tag], track, n_perm, n_jobs, nrep, nrep_net, pt, W["rows"], R, W["cod"], t0)
        json.dump(out, open(os.path.join(A.EXP, "off52_%s.json" % A.SRC), "w"), indent=1, default=float)
    pt("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main(**dict(s.split("=", 1) for s in sys.argv[1:] if "=" in s))
