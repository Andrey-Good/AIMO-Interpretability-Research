"""Exp 32, Andrey's scheme literally on ONE split (split 0 of olmo32: D = 8 nonrobust + 80 robust, H = 4 + 40, H untouched):
the top-30 of a lens chosen in D, each scored on H (AUC in the lens's direction, LL of the 1-D model fitted on D); how many
reach a gain of x p.p., against 2000 permutations of the H labels inside source (the D side - choice, directions, fits - fixed).
Also the generic new problem / answer features (text32, written before looking at their Olmo AUC; the decimal / money / express
ones were suggested by Olmo's own fragile tasks and are listed apart) on all 132 tasks: AUC over pairs from the same source and a
permutation p inside source.
usage: sealed32.py <out_dir>"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import csv, json, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import olmo32 as P
import olmo31 as O

warnings.filterwarnings("ignore")
N_PERM = 2000
PP = (0, 5, 10, 15, 20, 30)
SEEN = ("pq_n_decimal", "pq_has_decimal", "pq_asks_decimal", "pq_money", "pq_units", "pq_express", "pa_dot", "pa_int")


def main(out):
    meta = json.load(open(os.path.join(out, "meta32.json"), encoding="utf-8")); names = meta["names"]
    run = dict(np.load(os.path.join(out, "run32.npz"))); summ = dict(np.load(os.path.join(out, "summ32.npz")))
    d = P.prepare(); Mo, have = P.candidates(d["Rraw"], d["groups"]); y, src = d["y"], d["src"]
    H = run["H"][0]; lab = y >= 0; D = lab & ~P.block(H, d["dup"]); Hi = np.flatnonzero(H)
    res = {"D": [int((y[D] == 1).sum()), int((y[D] == 0).sum())], "H": [int((y[H] == 1).sum()), int((y[H] == 0).sum())]}
    lines = []

    def pr(s=""):
        print(s, flush=True); lines.append(s)
    pr("split 0: D %d nonrobust + %d robust, H %d + %d (H text_ tasks: %d)" % (*res["D"], *res["H"], int(src[H].sum())))
    rng = np.random.default_rng(320)
    perms = [P.permute_src(rng, np.where(H, y, -1), src) for _ in range(N_PERM)]
    for L in ("O", "X", "M"):
        top = summ[L + "_top"][0]; aH = summ[L + "_aH"][0]; llH = summ[L + "_llH"][0]
        if L == "O":
            sign = np.where(run["aD"][0][top] >= 0.5, 1, -1)
        else:
            zo = run["zo"][0][:, top]; n = np.isfinite(zo).sum(0); zX = np.nansum(zo, 0) / np.sqrt(np.maximum(n, 1))
            sign = np.sign(zX) if L == "X" else np.sign(np.nansum(zo, 0) + run["zD"][0][top])
            sign[sign == 0] = 1
        real = np.array([(aH - 0.5 >= x / 100 - 1e-9).sum() for x in PP])
        NC = np.zeros((N_PERM, len(PP)))
        for k, yp in enumerate(perms):
            a = P.auc_src(Mo[top], Hi, yp[Hi], src[Hi]); a = np.where(sign > 0, a, 1 - a)
            NC[k] = [(a - 0.5 >= x / 100 - 1e-9).sum() for x in PP]
        res[L] = dict(top=[dict(name=names[i], inner_auc=round(float(run["ia"][0][i]), 3), inner_ll=round(float(run["il"][0][i]), 1),
                                 d_auc=round(float(max(run["aD"][0][i], 1 - run["aD"][0][i])), 3), h_auc=round(float(aH[j]), 3), h_ll=round(float(llH[j]), 1))
                            for j, i in enumerate(top)],
                      counts=real.tolist(), null_median=np.median(NC, 0).tolist(), null_p95=np.percentile(NC, 95, 0).tolist(),
                      p=[float((1 + (NC[:, j] >= real[j]).sum()) / (1 + N_PERM)) for j in range(len(PP))],
                      mean_h_auc=float(aH.mean()), mean_h_ll=float(llH.mean()))
        pr("\nlens %s on split 0: top-30 mean H AUC %.3f, mean H LL %+.1f%%" % (L, aH.mean(), llH.mean()))
        for j, x in enumerate(PP):
            pr("   AUC >= +%2d p.p. on H: %2d of 30   (H labels permuted: median %.0f, 95%% %.0f, p %.3f)" % (x, real[j], res[L]["null_median"][j], res[L]["null_p95"][j], res[L]["p"][j]))
        for r in res[L]["top"][:10]:
            pr("   %-50s inner AUC %.3f LL %+5.1f%% | D AUC %.3f | H AUC %.3f LL %+5.1f%%" % (r["name"][:50], r["inner_auc"], r["inner_ll"], r["d_auc"], r["h_auc"], r["h_ll"]))
    # ---- new text features, all labelled tasks
    R = {r["task_id"]: r for r in csv.DictReader(open(os.path.join(out, "text32_olmo.csv"), encoding="utf-8"))}
    keys = [k for k in next(iter(R.values())) if k != "task_id"]; ids = d["ids"]; li = np.flatnonzero(lab)
    T = np.array([[float(R[i][k]) if R[i][k] not in ("", "nan") else np.nan for i in ids] for k in keys])
    Tz = np.nan_to_num(np.vstack([O.nscore(v) for v in T]))
    a = P.auc_src(Tz, li, y[li], src[li]); NP = np.array([P.auc_src(Tz, li, P.permute_src(rng, y, src)[li], src[li]) for _ in range(N_PERM)])
    res["text"] = []
    pr("\nnew problem / answer features on all 132 labelled tasks (AUC over same-source pairs; two-sided permutation p inside source)")
    for j, k in enumerate(keys):
        p = (1 + (np.abs(NP[:, j] - 0.5) >= abs(a[j] - 0.5)).sum()) / (1 + N_PERM)
        res["text"].append(dict(name=k, auc=round(float(a[j]), 3), p=round(float(p), 4), seen_on_olmo_fragile=k in SEEN))
        pr("   %-20s AUC %.3f  p %.4f%s" % (k, a[j], p, "   (idea from Olmo's own fragile tasks)" if k in SEEN else ""))
    json.dump(res, open(os.path.join(out, "sealed32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    open(os.path.join(out, "sealed32.log"), "w", encoding="utf-8").write("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
