"""Exp 31, part 'rep' for LL with the correction for the whole search (Andrey: look at LL next to AUC).
For every candidate of a family: the 1-D logistic regression of olmo31.ll_rep (fitted on the discovery half, log-loss on the
other half against the discovery base rate, the same halvings as part 'rep'), on the real labels and on 100 copies with the
labels permuted inside each source -> p_emp_ll (share of copies at least as good) and p_global_ll (share of copies whose
LARGEST z over the family reaches the feature's z). Features with almost constant values (null sd of the AUC < 0.02:
trace_correct, source_text, vacf_zero, p8_st_t_revisited_share) are left out. The columns are added to rep31_<family>.csv.
usage: ll31.py <olmo_tab> <org-olmo.csv> <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo31 as O
import select22 as S
from joblib import Parallel, delayed

K_LLG = 100


def null_one(XL, yl, sl, k):
    r2 = np.random.default_rng(1000 + k); yp = O.permute(r2, yl, sl); hv = O.rep_configs(r2, yp, sl, O.H_REP)[2]
    return O.ll_rep(XL, yp, hv[:O.H_LL])[0]


def main(tab, org_csv, out):
    S.low_priority(); t0 = time.time(); d = O.prepare(tab, org_csv)
    y, src = d["y"], d["src"]; lab = np.flatnonzero(y >= 0); yl, sl = y[lab], src[lab]
    for fk in ("R", "C", "P", "E"):
        path = os.path.join(out, "rep31_%s.csv" % fk); rows = list(csv.DictReader(open(path, encoding="utf-8")))
        names = d["fams"][fk][0]; idx = {n: i for i, n in enumerate(names)}
        ok = np.array([float(r["null_sd"]) >= 0.02 for r in sorted(rows, key=lambda r: idx[r["name"]])])
        XL = d["famz"][fk][:, lab]
        hv = O.rep_configs(np.random.default_rng(31), yl, sl, O.H_REP)[2]; real, llc = O.ll_rep(XL, yl, hv[:O.H_LL])
        null = np.array(Parallel(n_jobs=6)(delayed(null_one)(XL, yl, sl, k) for k in range(K_LLG)))
        mu, sd = null.mean(0), null.std(0) + 1e-12; z = (real - mu) / sd; zn = (null - mu) / sd
        mx = np.max(np.where(ok[None, :], zn, -np.inf), 1)
        pg = (1 + (mx[None, :] >= z[:, None]).sum(1)) / (1 + K_LLG); pe = (1 + (null >= real[None, :]).sum(0)) / (1 + K_LLG)
        for r in rows:
            i = idx[r["name"]]
            r.update(ll_gain_pct=round(float(100 * real[i] / llc), 2), null_ll_gain_pct=round(float(100 * mu[i] / llc), 2), z_ll=round(float(z[i]), 3),
                     p_emp_ll=round(float(pe[i]), 4), p_global_ll=round(float(pg[i]), 4) if ok[i] else "", degenerate=int(not ok[i]))
        keys = list(rows[0].keys()); rows.sort(key=lambda r: -float(r["z"]))
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
        top = sorted([r for r in rows if not r["degenerate"]], key=lambda r: -float(r["z_ll"]))[:10]
        print("family %s: LL p_global < 0.05: %d, < 0.10: %d; largest null z median %.2f, 95%% %.2f (%.0fs)" % (fk, sum(1 for r in rows if r["p_global_ll"] != "" and r["p_global_ll"] < 0.05),
              sum(1 for r in rows if r["p_global_ll"] != "" and r["p_global_ll"] < 0.10), np.median(mx), np.percentile(mx, 95), time.time() - t0), flush=True)
        for r in top:
            print("   %-60s LL %+.1f%% (null %+.1f%%) z %.2f p_glob %.3f | AUC rep %s z %s p_glob %s" % (r["name"][:60], r["ll_gain_pct"], r["null_ll_gain_pct"], r["z_ll"],
                  r["p_global_ll"], r["rep_auc"], r["z"], r["p_global"]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
