"""Exp 51, step 1: token-robust filter of the exp 46 prefix columns (labels are NOT used).
Per network: columns of the K=2048 and K=8192 prefix tables (select46.load, the usual >= 50% finite / >= 5 values rule), minus the
seed-dependent ones (regex EXCL of off49: _dsur _z _ex _x _ph rand _align n46_) and minus exclude46_<net>_k2048 / _k8192 (columns the
server round trip does not reproduce). Spearman of the K=2048 value with the K=8192 value over the network's tasks with both finite
(>= 100). Kept at thresholds .5 / .7 (main) / .8; also Spearman K=2048 vs K=4096 for reference.
-> experiments/geometry/51-reform-features/filter51.json (per network the kept columns and rho), printed counts.
usage: filter51.py"""
import os, sys, json, re
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S
import off49 as O

EXP = os.path.join(S.ROOT, "experiments", "geometry", "51-reform-features")
NETS = O.NETS
THR = (0.5, 0.7, 0.8)


def excl(net, K):
    f = os.path.join(S.EXP, "exclude46_%s_k%d.json" % (net, K))
    return set(json.load(open(f))) if os.path.exists(f) else set()


def rho(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 100 or len(np.unique(a[m])) < 5 or len(np.unique(b[m])) < 5:
        return np.nan
    return float(spearmanr(a[m], b[m]).correlation)


def main():
    os.makedirs(EXP, exist_ok=True); out = {"thresholds": THR, "nets": {}}
    for net in NETS:
        t = {K: S.load(net, K)[0] for K in (2048, 4096, 8192)}
        bad = excl(net, 2048) | excl(net, 8192)
        cols = sorted(c for c in t[2048] if c in t[8192] and not O.EXCL.search(c) and c not in bad)
        r8 = {c: rho(t[2048][c], t[8192][c]) for c in cols}
        r4 = {c: rho(t[2048][c], t[4096][c]) if c in t[4096] else np.nan for c in cols}
        n = {th: sum(1 for c in cols if np.isfinite(r8[c]) and r8[c] >= th) for th in THR}
        tabs = {}
        for c in cols:
            if np.isfinite(r8[c]) and r8[c] >= 0.7:
                tb = "T" if c.startswith("T: ") else re.split(r"[_:]", c)[0]
                tabs[tb] = tabs.get(tb, 0) + 1
        out["nets"][net] = dict(n_cols=len(cols), n_2048=len(t[2048]), kept=n, rho8192={c: round(v, 4) for c, v in r8.items() if np.isfinite(v)},
                                rho4096={c: round(v, 4) for c, v in r4.items() if np.isfinite(v)})
        print("%-9s columns %5d (of %d at K=2048) | rho(2048, 8192) >= .5: %d  >= .7: %d  >= .8: %d | median rho %.2f" % (
            net, len(cols), len(t[2048]), n[0.5], n[0.7], n[0.8], np.nanmedian(list(r8.values()))), flush=True)
    sets = {th: [set(c for c, v in out["nets"][n]["rho8192"].items() if v >= th) for n in NETS] for th in THR}
    for th in THR:
        inter = set.intersection(*sets[th]); ge3 = {c for c in set.union(*sets[th]) if sum(c in s for s in sets[th]) >= 3}
        out["shared_%.1f" % th] = sorted(inter); out["ge3_%.1f" % th] = sorted(ge3)
        print("threshold %.1f: in all four networks %d, in >= 3 %d, in the three non-DeepSeek %d" % (
            th, len(inter), len(ge3), len(set.intersection(*[sets[th][NETS.index(n)] for n in ("qwen", "skywork", "olmo")]))))
    json.dump(out, open(os.path.join(EXP, "filter51.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
