"""Tuning around the four best sources (length, R_w8 variants, family A layer 36, family D layer 36).
usage: tune_top.py <table.csv> <out_dir> [--reps 10] [--honest-reps 3] [--workers 8]
Every configuration = (feature pool, model kind); hyper-parameters of the kind are chosen inside each outer
training fold (inner 5-fold, weighted log-loss). 'honest' = the whole choice among configurations is also made
inside the outer folds, which estimates how much the best-looking configuration owes to the search."""
import argparse, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch, torch.nn as nn
torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_geom as E
from sklearn.linear_model import LogisticRegression

POOLS = {
    "len+R8": r"^(loglen|A36_R_w8)$",
    "len+Rvariants": r"^(loglen|A36_R_w(4|8|16)|R(4|8|16)_(last4096|think)|R8_last2048)$",
    "A36": r"^(loglen|A36_.*)$",
    "D36": r"^(loglen|D36_.*)$",
    "Rvar+A36+D36": r"^(loglen|A36_.*|D36_.*|R(4|8|16)_(last4096|think)|R8_last2048)$",
    "len": r"^loglen$",
    "R8 only": r"^A36_R_w8$",
    "A36 no len": r"^A36_.*$",
    "A36 R_w only": r"^A36_R_w\d+$",
}


def fit_l1(Xtr, ytr, wtr, C):
    p = E.Prep(Xtr); Zd, yd, wd = E.dup(p(Xtr), ytr, wtr)
    m = LogisticRegression(C=C, penalty="l1", solver="liblinear", max_iter=5000).fit(Zd, yd, sample_weight=wd)
    return lambda X: m.predict_proba(p(X))[:, 1]


def fit_gb(Xtr, ytr, wtr, d, it, l2):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = E.Prep(Xtr); Zd, yd, wd = E.dup(p(Xtr), ytr, wtr)
    m = HistGradientBoostingClassifier(max_depth=d, max_iter=it, learning_rate=0.05, min_samples_leaf=20,
                                       l2_regularization=l2, random_state=0).fit(Zd, yd, sample_weight=wd)
    return lambda X: m.predict_proba(p(X))[:, 1]


def fit_mlp(Xtr, ytr, wtr, h, drop, wd, ep, seed=0):
    torch.manual_seed(seed)
    p = E.Prep(Xtr); Z = torch.tensor(p(Xtr), dtype=torch.float32)
    y = torch.tensor(ytr, dtype=torch.float32); w = torch.tensor(wtr, dtype=torch.float32)
    net = nn.Sequential(nn.Dropout(drop / 2), nn.Linear(Z.shape[1], h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    for _ in range(ep):
        perm = torch.randperm(len(Z))
        for s in range(0, len(Z), 32):
            b = perm[s:s + 32]
            loss = (nn.functional.binary_cross_entropy_with_logits(net(Z[b]).squeeze(1), y[b], reduction="none") * w[b]).sum() / w[b].sum()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    def pred(X):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor(p(X), dtype=torch.float32)).squeeze(1)).numpy()
    return pred


def cands(kind, cols):
    def wrap(f):
        def fit(A, y, w):
            g = f(A[:, cols], y, w); return lambda B: g(B[:, cols])
        return fit
    if kind == "lr":
        return [(f"lr C={C}", wrap(lambda A, y, w, C=C: E.fit_lr(A, y, w, C))) for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
    if kind == "l1":
        return [(f"l1 C={C}", wrap(lambda A, y, w, C=C: fit_l1(A, y, w, C))) for C in (0.03, 0.1, 0.3, 1.0)]
    if kind == "gb":
        return [(f"gb d={d} it={it} l2={l2}", wrap(lambda A, y, w, d=d, it=it, l2=l2: fit_gb(A, y, w, d, it, l2)))
                for d in (1, 2) for it in (30, 80) for l2 in (1.0, 5.0)]
    if kind == "mlp":
        return [(f"mlp h={h} drop={dr} wd={wd} ep={ep}", wrap(lambda A, y, w, h=h, dr=dr, wd=wd, ep=ep: fit_mlp(A, y, w, h, dr, wd, ep)))
                for h in (4, 16) for dr in (0.5, 0.8) for wd in (0.1,) for ep in (60,)]
    raise ValueError(kind)


def ens_cands(cols_by_pool):
    """Average of three tuned members: lr(len+R8), gb(A36), lr(D36); each member tuned in an inner split."""
    def fit(A, y, w):
        strat = (y > 0.5).astype(int)
        members = []
        for pool, kind in (("len+R8", "lr"), ("A36", "gb"), ("D36", "lr")):
            lab, f = E.inner_select(A, y, w, strat, cands(kind, cols_by_pool[pool]))
            members.append(f(A, y, w))
        return lambda B: np.mean([m(B) for m in members], 0)
    return [("ensemble", fit)]


def load():
    labels = {r["task_id"]: r for r in json.load(open(E.LAB, encoding="utf-8"))["rows"]}
    return labels


def run_config(args):
    table, pool, kind, reps = args
    labels = load()
    ids, names, X = E.load(table, labels); hard, soft, W, drop = E.targets(ids, labels)
    strat = np.where(hard == -1, 2, hard)
    cols_by_pool = {p: [j for j, k in enumerate(names) if re.search(rx, k) and np.nanstd(X[:, j]) > 0 and np.mean(np.isnan(X[:, j])) < 0.3]
                    for p, rx in POOLS.items()}
    t = time.time()
    cf = (lambda Xtr: ens_cands(cols_by_pool)) if kind == "ens" else (lambda Xtr: cands(kind, cols_by_pool[pool]))
    res, loss, chosen, oofm = E.cv_eval(X, soft, W, hard, strat, cf, reps=reps)
    m = hard >= 0; thr = np.average(soft, weights=W); pr = oofm >= thr
    res["ba"] = float(0.5 * (np.mean(pr[m & (hard == 1)]) + np.mean(~pr[m & (hard == 0)])))
    vals, cnt = np.unique(chosen, return_counts=True)
    res.update(pool=pool, kind=kind, n_features=len(cols_by_pool.get(pool, [])), top_choice=str(vals[np.argmax(cnt)]),
               sec=round(time.time() - t), task_loss=loss.tolist())
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("table"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=10); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--honest-reps", type=int, default=3)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(a.table, p, k, a.reps) for p in POOLS if p != "len" for k in ("lr", "l1", "gb", "mlp")]
    jobs += [(a.table, "ensemble", "ens", a.reps), (a.table, "len", "lr", a.reps)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run_config, jobs))
    base = [r for r in res if r["pool"] == "len"][0]
    bl = np.array(base["task_loss"]); labels = load()
    ids, names, X = E.load(a.table, labels); hard, soft, W, drop = E.targets(ids, labels)
    for r in res:
        ci = E.boot_dll(np.array(r["task_loss"]), bl, W); r["dll"] = r["ll"] - base["ll"]; r["dll_ci"] = list(map(float, ci))
    res.sort(key=lambda r: r["ll"])
    print(f"# {len(res)} configurations, {time.time()-t0:.0f}s; length: AUC {base['auc_hard']:.3f} LL {base['ll']:.4f}")
    for r in res:
        print(f"{r['pool']:14s} {r['kind']:4s} AUC {r['auc_hard']:.3f}/{r['auc_band']:.3f} BA {r['ba']:.3f} LL {r['ll']:.4f} "
              f"dLL {r['dll']:+.4f} [{r['dll_ci'][0]:+.4f};{r['dll_ci'][1]:+.4f}] pick {r['top_choice']} ({r['sec']}s)", flush=True)
    json.dump([{k: v for k, v in r.items() if k != "task_loss"} for r in res], open(os.path.join(a.out, "configs.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
