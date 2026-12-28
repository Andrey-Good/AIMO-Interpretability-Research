"""Exp 07 control: AUC of fixed-block R_w across w (is the sentence/paragraph scale itself weaker than w=8?)."""
import glob, os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio
from multiprocessing import Pool
WS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64)
def work(p):
    z = np.load(p); P = z["proj36"].astype(np.float64)[z["keep36"]]; return int(os.path.basename(p)[1:4]), [_slow_ratio(P, w) for w in WS]
if __name__ == "__main__":
    import eval_geom as E
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    with Pool(8) as pool: res = dict(pool.map(work, sorted(glob.glob(sys.argv[1] + "/g*.npz"))))
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    L = {r['task_id']: r for r in json.load(open(E.LAB, encoding='utf-8'))['rows']}
    ids, names, X = E.load(sys.argv[2], L); hard, *_ = E.targets(ids, L); inv = {t: i for i, t in idx.items()}
    R = np.array([res[inv[t]] for t in ids]); m = hard >= 0; LN = X[:, names.index('loglen')]
    out = {w: dict(auc=round(roc_auc_score(hard[m], R[m, j]), 3), rho_len=round(spearmanr(R[:, j], LN)[0], 2)) for j, w in enumerate(WS)}
    print(out); json.dump(out, open(sys.argv[3], "w"), indent=1)
