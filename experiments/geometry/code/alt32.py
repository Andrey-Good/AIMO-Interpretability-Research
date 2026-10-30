"""Exp 32, part 'alt': is 'new places' special as the third part, or does any feature of the same X-lens list do the same?
The P rule of sets32, re-run on the real labels with fresh splits, picked 'new places' only once in 5 (as its group); so every
feature the X lens selected in >= 10 of the 80 olmo32 splits (report32.json, the list 'new places' won) is put in its place:
Q alone, T + Q, T + L + Q, T + L + Q + the two weak features of sets32 '+fwd' (coherence_ex, sent_rqa5_far_share_dsur, 1/2 each).
Signs from the other models in every fold, parts standardised as in sets32. Metrics as sets32 (AUC, LL, false alarms at 9 / 10 of 12).
usage: alt32.py <out_dir> [n_jobs]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sets32 as S


def run(out, n_jobs=8):
    c = S.setup(out, n_jobs); y, lab = c["y"], c["lab"]
    z = np.load(os.path.join(out, "sets32.npz")); rn = list(z["names"]); R = z["R"]
    zT, zL, fwd = R[rn.index("T")], R[rn.index("L")], R[rn.index("T+L +fwd")]
    X = json.load(open(os.path.join(out, "report32.json"), encoding="utf-8"))["features"]["X"]["rows"]
    cand = [r["name"] for r in X]
    rows, names = [], []
    for q in cand:
        f = c["names"].index(q); zq = S.zs(S.fold_sign(c, f) * c["Mo"][f, lab])
        for nm, v in (("Q", zq), ("T+Q", (zT + zq) / np.sqrt(2)), ("T+L+Q", (zT + zL + zq) / np.sqrt(3)), ("T+L+fwd+Q", fwd + zq)):
            names.append((q, nm)); rows.append(v)
    A, LLg, FA = S.metrics(c, np.array(rows), y)
    res = {}
    log = open(os.path.join(out, "alt32.log"), "w", encoding="utf-8")
    hdr = "%-44s %5s | %-22s | %-22s | %-22s | %-22s" % ("X-lens feature (mean holdout AUC, selected)", "", "Q alone", "T + Q", "T + L + Q", "T + L + fwd + Q")
    print(hdr); log.write(hdr + "\n")
    for i, q in enumerate(cand):
        r = X[i]; cells = []
        for j in range(4):
            k = 4 * i + j; cells.append("%.3f %+5.1f%% %3d/%3d" % (A[k], LLg[k], FA[0, k], FA[1, k]))
            res.setdefault(q, {})[names[k][1]] = dict(auc=float(A[k]), ll=float(LLg[k]), fa9=int(FA[0, k]), fa10=int(FA[1, k]))
        line = "%-44s %.2f %2d | %s" % (q[:44], r["h_auc"], r["selected"], " | ".join(cells))
        print(line); log.write(line + "\n")
    for nm in ("T+L", "T+L +fwd", "P+T+L", "P+T+L +fwd"):
        j = rn.index(nm); a, l, f = S.metrics(c, R[[j]], y)
        line = "reference %-12s AUC %.3f LL %+5.1f%% FA %d/%d" % (nm, a[0], l[0], f[0, 0], f[1, 0]); print(line); log.write(line + "\n")
    json.dump(res, open(os.path.join(out, "alt32.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
