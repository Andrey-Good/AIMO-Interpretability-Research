"""Exp 37 addendum: the ridge R4 10 (the pipeline the other three networks choose for Olmo) on the 200 thirds next to the current model,
and its null (20 permutations, the whole leave-one-out).  usage: r4_37.py   (from code/; the search37 caches of 37-olmo-rebuild and r4/)"""
import sys, os, glob, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "code"))
import search37 as Q, own32 as O, loo32 as L
w = Q.world("olmo"); y = w["yt"]["0.20"]; src = w["c"]["src"]; sp = Q.splits_of(w, 200)
d1 = Q.cdir("../37-olmo-rebuild/r4", w, "thirds_2"); d0 = Q.cdir("../37-olmo-rebuild", w, "thirds_68")
T1 = [pickle.load(open(os.path.join(d1, "s%03d.pkl" % i), "rb")) for i in range(200)]
T0 = [pickle.load(open(os.path.join(d0, "s%03d.pkl" % i), "rb")) for i in range(200)]
th = lambda T, k: np.array([O.third_metrics(r[k], y, src, s[0]) for r, s in zip(T, sp)])
res = {}
for k in ("R4 10", "R4 10 + L4 .20"):
    a = th(T1, k)
    for rf in ("cur final", "cur final .10", "L4 .20"):
        b = th(T0, rf); print("%s third %.3f FA %.1f | vs %s %.3f: d %+.3f better %.2f" % (k, a[:, 0].mean(), np.nanmean(a[:, 1]), rf, b[:, 0].mean(), (a[:, 0] - b[:, 0]).mean(), (a[:, 0] > b[:, 0]).mean()))
nl = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(Q.cdir("../37-olmo-rebuild/r4", w, "null"), "p*.pkl")))]
for j, k in enumerate(nl[0]["pipes"]):
    na = np.array([n["auc"][j] for n in nl]); real = {"R4 10": 0.881, "R4 10 + L4 .20": 0.895}[k]
    print(k, "null n %d median %.3f 95%% %.3f max %.3f p %.3f" % (len(na), np.median(na), np.percentile(na, 95), na.max(), (1 + (na >= real).sum()) / (1 + len(na))))
