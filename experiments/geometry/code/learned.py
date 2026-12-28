"""Learned set models (DeepSets) over a task's elements, nested-CV, with a synthetic positive control.

usage: learned.py prep <npz_dir> <out.npz>              # collect element sets per task
       learned.py run <sets.npz> <view> [--reps R] [--inject s]
views: steps18 / steps36 (projected z of reasoning steps, 256-d), tokvert (layer-path scalars of 512 sampled tokens).
Model: phi = MLP(elem) -> [mean, max] pool -> concat loglen -> MLP -> logit. Soft labels, weight 1 - p_band.
Hyper-parameters (width, weight decay, dropout, lr) and the stopping epoch are chosen on an inner split of each
outer training fold; the outer fold is never seen while choosing."""
import glob, json, os, sys, time
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LAB = os.environ.get("LABELS", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "runtime", "v2-runs-20261021", "labels_final.json"))
dev = "cuda" if torch.cuda.is_available() else "cpu"


def prep(npz_dir, out):
    import features as F
    sets = {}
    for p in sorted(glob.glob(os.path.join(npz_dir, "*.npz"))):
        z = dict(np.load(p))
        tid = json.loads(str(z["meta"]))["task_id"]
        gen = np.where(z["roles"] == 1)[0]
        d = {"loglen": np.log(len(gen))}
        for l in (18, 36):
            keep = z[f"keep{l}"]
            d[f"steps{l}"] = F.step_means_proj(z[f"proj{l}"].astype(np.float32)[keep], keep, z["step_bounds"]).astype(np.float16)
        cols = [z[k][gen].astype(np.float32) for k in ("lay_rel_a", "lay_rel_m", "lay_wr_a", "lay_wr_m", "lay_cc", "lay_dev")
                if k in z]
        if "lay_ll_margin" in z:
            cols.append(np.tanh(z["lay_ll_margin"][gen].astype(np.float32) / 5))
        V = np.concatenate(cols, 1)
        rng = np.random.default_rng(0)
        d["tokvert"] = V[np.sort(rng.choice(len(V), min(512, len(V)), replace=False))].astype(np.float16)
        sets[tid] = d
    np.save(out, sets, allow_pickle=True)
    print("saved", len(sets), "tasks to", out)


class DeepSet(nn.Module):
    def __init__(self, d_in, h, drop):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, h), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(2 * h + 1, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(self, X, M, ln):  # X [B, N, d], M [B, N] mask
        e = self.phi(X) * M[..., None]
        mean = e.sum(1) / M.sum(1, keepdim=True).clamp_min(1)
        mx = (e - 1e4 * (1 - M[..., None])).max(1).values
        return self.rho(torch.cat([mean, mx, ln[:, None]], 1)).squeeze(1)


def pack(sets, n=512, seed=0):
    """All task sets padded/subsampled to n elements, on the GPU once: X [T, n, d], M [T, n]."""
    rng = np.random.default_rng(seed)
    d = sets[0].shape[1]
    X = np.zeros((len(sets), n, d), np.float32); M = np.zeros((len(sets), n), np.float32)
    for i, s in enumerate(sets):
        if len(s) > n:
            s = s[np.sort(rng.choice(len(s), n, replace=False))]
        X[i, :len(s)] = s; M[i, :len(s)] = 1
    return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)


def train(XA, MA, ln, y, w, tr, va, hp, epochs=100, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    trt = torch.as_tensor(tr, device=dev)
    m_ = MA[trt][..., None]; cnt = m_.sum()
    mu = (XA[trt] * m_).sum((0, 1)) / cnt
    sd = (((XA[trt] - mu) ** 2) * m_).sum((0, 1)).div(cnt).sqrt() + 1e-3
    lnt = torch.tensor(ln, dtype=torch.float32, device=dev); lnt = (lnt - lnt[trt].mean()) / (lnt[trt].std() + 1e-6)
    Yt = torch.tensor(y, dtype=torch.float32, device=dev); Wt = torch.tensor(w, dtype=torch.float32, device=dev)
    def get(idx):
        it = torch.as_tensor(idx, device=dev)
        return (XA[it] - mu) / sd * MA[it][..., None], MA[it], lnt[it], Yt[it], Wt[it]
    model = DeepSet(XA.shape[2], hp["h"], hp["drop"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    va_b = get(va) if len(va) else None
    best, best_ep, state = 1e9, 0, None
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), 16):
            X, M, L_, Y, W_ = get(perm[s:s + 16])
            loss = (nn.functional.binary_cross_entropy_with_logits(model(X, M, L_), Y, reduction="none") * W_).sum() / W_.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        if va_b is not None:
            model.eval()
            with torch.no_grad():
                X, M, L_, Y, W_ = va_b
                vl = float((nn.functional.binary_cross_entropy_with_logits(model(X, M, L_), Y, reduction="none") * W_).sum() / W_.sum())
            if vl < best:
                best, best_ep = vl, ep + 1
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    model.eval()

    def predict(idx):
        X, M, L_, _, _ = get(idx)
        with torch.no_grad():
            return torch.sigmoid(model(X, M, L_)).cpu().numpy()
    return predict, best, best_ep, None


GRID = [dict(h=h, drop=dr, lr=2e-3, wd=wd) for h in (16, 64) for dr in (0.0, 0.3) for wd in (1e-3, 1e-1)]


def run(sets_path, view, reps=3, inject=0.0, out=None):
    S = np.load(sets_path, allow_pickle=True).item()
    labels = {r["task_id"]: r for r in json.load(open(LAB, encoding="utf-8"))["rows"]}
    ids = [t for t in S if t in labels]
    lab = [labels[t] for t in ids]
    hard = np.array([{"robust": 0, "band": -1, "nonrobust": 1}[x["hard_label"]] for x in lab])
    y = np.array([1 - x["robust_score"] for x in lab]); w = np.array([1 - x["p_band"] for x in lab])
    ln = np.array([S[t]["loglen"] for t in ids])
    sets = [S[t][view].astype(np.float32) for t in ids]
    if inject > 0:  # positive control: shift elements of each task along a fixed direction by s * standardized logit(y)
        rng = np.random.default_rng(1); u = rng.standard_normal(sets[0].shape[1]); u /= np.linalg.norm(u)
        lg = np.log(np.clip(y, 1e-3, 1 - 1e-3) / (1 - np.clip(y, 1e-3, 1 - 1e-3))); lg = (lg - lg.mean()) / lg.std()
        scale = np.mean([s.std(0).mean() for s in sets])
        sets = [s + inject * scale * lg[i] * u[None, :] for i, s in enumerate(sets)]
    strat = np.where(hard == -1, 2, hard)
    XA, MA = pack(sets)
    oof = np.zeros((reps, len(ids))); log = []
    t0 = time.time()
    for r in range(reps):
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r).split(ids, strat)):
            itr, iva = next(StratifiedKFold(4, shuffle=True, random_state=100 + r).split(tr, strat[tr]))
            itr, iva = tr[itr], tr[iva]
            scores = []
            for hp in GRID:
                _, vl, ep, hist = train(XA, MA, ln, y, w, itr, iva, hp, seed=r)
                scores.append((vl, ep, hp))
            vl, ep, hp = min(scores, key=lambda s: s[0])
            pred, _, _, _ = train(XA, MA, ln, y, w, tr, np.array([], int), hp, epochs=max(ep, 5), seed=r)
            oof[r, te] = pred(te)
            log.append(dict(rep=r, fold=k, hp=hp, epochs=ep, inner_val_ll=vl))
            print(f"rep {r} fold {k} hp {hp} ep {ep} inner LL {vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
    m = hard >= 0
    W = w
    ll = np.mean([-(y * np.log(np.clip(o, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - o, 1e-4, 1))) @ W / W.sum() for o in oof])
    res = dict(view=view, inject=inject, auc_hard=float(np.mean([roc_auc_score(hard[m], o[m]) for o in oof])),
               auc_band=float(np.mean([roc_auc_score(hard != 0, o) for o in oof])),
               rho=float(np.mean([spearmanr(o, y).statistic for o in oof])), ll=float(ll), folds=log)
    om = oof.mean(0); thr = np.average(y, weights=W); pr = om >= thr
    res["ba"] = float(0.5 * (np.mean(pr[m & (hard == 1)]) + np.mean(~pr[m & (hard == 0)])))
    res["ll_const"] = float(-(y * np.log(thr) + (1 - y) * np.log(1 - thr)) @ W / W.sum())
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}), flush=True)
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3])
    else:
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("sets"); ap.add_argument("view")
        ap.add_argument("--reps", type=int, default=3); ap.add_argument("--inject", type=float, default=0.0); ap.add_argument("--out")
        a = ap.parse_args()
        run(a.sets, a.view, a.reps, a.inject, a.out)
