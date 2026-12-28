# Label-free look at real residual-stream geometry for one local task.
import json, os, sys, time
import numpy as np
import torch
from safetensors import safe_open

root = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "deepseek-normal-tokenizer-62-20261016", "accepted", "deepseek-normal-tokenizer-20261015-v1-w0")
rec_name = sys.argv[1] if len(sys.argv) > 1 else "deepseek-normal-tokenizer-20261015-v1-w0-15-record.json"
rec = json.load(open(os.path.join(root, rec_name), encoding="utf-8"))
L, KEEP = 36, (0, 9, 18, 27, 36)
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()

kept = {l: [] for l in KEEP}
roles_all, ids_all = [], []
rel_upd, cos_consec, cos_write, s_vert, bundle = [], [], [], [], []
max_rec_err = 0.0
for sh in rec["shards"]:
    with safe_open(os.path.join(root, sh["key"]), "pt") as f:
        h = f.get_tensor("residual_initial").float().to(dev)
        roles = f.get_tensor("token_roles"); ids = f.get_tensor("input_ids")
        roles_all.append(roles.numpy()); ids_all.append(ids.numpy())
        kept[0].append(h.half().cpu())
        u_prev = h / h.pow(2).mean(1, keepdim=True).sqrt()
        path_len = torch.zeros(h.shape[0], device=dev)
        u0 = u_prev
        prev_d = None
        ru, cc, cw, bd = [], [], [], []
        for l in range(L):
            d = f.get_tensor(f"attention_{l:02d}").float().to(dev) + f.get_tensor(f"mlp_{l:02d}").float().to(dev)
            ru.append((d.norm(dim=1) / h.norm(dim=1)))
            cw.append(torch.nn.functional.cosine_similarity(d, h, dim=1))
            if prev_d is not None:
                cc.append(torch.nn.functional.cosine_similarity(d, prev_d, dim=1))
            prev_d = d
            h = h + d
            u = h / h.pow(2).mean(1, keepdim=True).sqrt()
            path_len += (u - u_prev).norm(dim=1)
            u_prev = u
            # bundle: mean cosine of this token's state to the shard-mean direction
            un = torch.nn.functional.normalize(h, dim=1)
            bd.append(un @ torch.nn.functional.normalize(un.mean(0), dim=0))
            if (l + 1) in KEEP:
                kept[l + 1].append(h.half().cpu())
        ref = f.get_tensor("reference_final").float().to(dev)
        max_rec_err = max(max_rec_err, float(((ref - h).norm(dim=1) / ref.norm(dim=1)).max()))
        s_vert.append(((u_prev - u0).norm(dim=1) / path_len).cpu())
        rel_upd.append(torch.stack(ru, 1).cpu()); cos_consec.append(torch.stack(cc, 1).cpu())
        cos_write.append(torch.stack(cw, 1).cpu()); bundle.append(torch.stack(bd, 1).cpu())

roles = np.concatenate(roles_all); ids = np.concatenate(ids_all)
gen = roles == 1
print(f"task {rec['task_id']}: {len(roles)} tokens ({gen.sum()} generated), read {time.time()-t0:.0f}s, "
      f"max rel error sum-of-updates vs reference_final = {max_rec_err:.2e}")

rel_upd = torch.cat(rel_upd)[gen]; cos_consec = torch.cat(cos_consec)[gen]
cos_write = torch.cat(cos_write)[gen]; s_vert = torch.cat(s_vert)[gen]; bundle = torch.cat(bundle)[gen]
print("\n--- vertical path (one token through 36 layers), medians over generated tokens ---")
print("layer:            ", " ".join(f"{l:5d}" for l in (0, 1, 2, 5, 10, 18, 27, 33, 34, 35)))
print("|update|/|resid|: ", " ".join(f"{rel_upd[:, l].median():5.2f}" for l in (0, 1, 2, 5, 10, 18, 27, 33, 34, 35)))
print("cos(update,resid):", " ".join(f"{cos_write[:, l].median():+5.2f}" for l in (0, 1, 2, 5, 10, 18, 27, 33, 34, 35)))
print("cos(upd_l,upd_l-1):", " ".join(f"{cos_consec[:, l-1].median():+5.2f}" for l in (1, 2, 5, 10, 18, 27, 33, 34, 35)))
print("cos(token, mean direction) after layer:", " ".join(f"L{l+1}:{bundle[:, l].median():.2f}" for l in (0, 4, 9, 17, 26, 34, 35)))
q = np.quantile(s_vert.numpy(), [0.1, 0.5, 0.9])
print(f"vertical straightness of RMS-normalised path: q10 {q[0]:.3f}  median {q[1]:.3f}  q90 {q[2]:.3f}")

def cos_lag(X, s):
    a = X[2*s:] - X[s:-s]; b = X[s:-s] - X[:-2*s]
    return float(torch.nn.functional.cosine_similarity(a, b, dim=1).mean())
def msd(X, s):
    return float((X[s:] - X[:-s]).pow(2).sum(1).mean())
def pr(X):
    X = X - X.mean(0)
    s = torch.linalg.svdvals(X).pow(2)
    return float(s.sum()**2 / s.pow(2).sum())

g = torch.from_numpy(gen)
print("\n--- horizontal path (token after token), generated tokens only ---")
for l in KEEP:
    X = torch.cat(kept[l]).float()[g].to(dev)
    absmax = X.abs().max(0).values
    top = torch.topk(absmax, 3)
    med = X.abs().median()
    norms = X.norm(dim=1)
    # anisotropy: mean cosine between random token pairs
    idx = torch.randint(0, X.shape[0], (2, 4000), device=dev)
    Xn = torch.nn.functional.normalize(X, dim=1)
    an_raw = float((Xn[idx[0]] * Xn[idx[1]]).sum(1).mean())
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Zn = torch.nn.functional.normalize(Z, dim=1)
    an_z = float((Zn[idx[0]] * Zn[idx[1]]).sum(1).mean())
    print(f"\nresidual after layer {l}: median |x| {med:.3f}; top dims by max|x|: "
          + ", ".join(f"d{int(i)}={float(v):.0f}" for v, i in zip(top.values, top.indices))
          + f"; token-norm q50 {norms.median():.0f}, max {norms.max():.0f} at gen pos {int(norms.argmax())}")
    print(f"   mean cos of random token pairs: raw {an_raw:+.2f}, z-scored {an_z:+.2f}")
    lags = (1, 4, 16, 64, 256, 1024)
    perm = torch.randperm(Z.shape[0], device=dev)
    for name, Y in (("z-scored", Z), ("shuffled", Z[perm])):
        cs = " ".join(f"{cos_lag(Y, s):+.2f}" for s in lags)
        m = [msd(Y, s) for s in lags]
        al = " ".join(f"{np.log(m[i+1]/m[i])/np.log(lags[i+1]/lags[i]):+.2f}" for i in range(len(lags)-1))
        rel = " ".join(f"{m[i]/m[-1]:.2f}" for i in range(len(lags)))
        print(f"   {name:9s} cos@lag{list(lags)}: {cs} | MSD alpha: {al} | MSD/MSD(1024): {rel}")
    w = [pr(Z[i:i+512]) for i in range(0, Z.shape[0] - 512, 512)]
    print(f"   participation ratio: whole trace {pr(Z):.1f}; 512-token windows median {np.median(w):.1f} (min {min(w):.1f}, max {max(w):.1f})")
