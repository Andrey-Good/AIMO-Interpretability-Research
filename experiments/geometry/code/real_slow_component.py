# Is there a slow "path" under the token-level jitter? Block/step means vs shuffled null.
import json, os, sys, time
import numpy as np
import torch
from safetensors import safe_open

root = os.environ.get("AIMO_RAW_ROOT", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "deepseek-normal-tokenizer-62-20261016", "accepted", "deepseek-normal-tokenizer-20261015-v1-w0"))
tok_path = os.environ.get("AIMO_TOK_JSON") or os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-0528-Qwen3-8B/snapshots/6e8885a6ff5c1dc5201574c8fd700323f23c25fa/tokenizer.json")
tok = json.load(open(tok_path, encoding="utf-8"))
inv = {v: k for k, v in tok["model"]["vocab"].items()}
for a in tok.get("added_tokens", []):
    inv[a["id"]] = a["content"]
dev = "cuda"
LAYERS = (18, 36)
torch.manual_seed(0)

def load(rec_name):
    rec = json.load(open(os.path.join(root, rec_name), encoding="utf-8"))
    kept = {l: [] for l in LAYERS}; roles_all, ids_all = [], []
    for sh in rec["shards"]:
        with safe_open(os.path.join(root, sh["key"]), "pt") as f:
            h = f.get_tensor("residual_initial").float().to(dev)
            roles_all.append(f.get_tensor("token_roles").numpy()); ids_all.append(f.get_tensor("input_ids").numpy())
            for l in range(max(LAYERS)):
                h = h + f.get_tensor(f"attention_{l:02d}").float().to(dev) + f.get_tensor(f"mlp_{l:02d}").float().to(dev)
                if l + 1 in LAYERS:
                    kept[l + 1].append(h.half().cpu())
    roles = np.concatenate(roles_all); ids = np.concatenate(ids_all)
    g = roles == 1
    return rec["task_id"], ids[g], {l: torch.cat(v).float()[torch.from_numpy(g)].to(dev) for l, v in kept.items()}

def block_means(Z, w):
    B = Z.shape[0] // w
    return Z[:B * w].reshape(B, w, -1).mean(1)

def stats(M, lags):
    out = []
    for s in lags:
        if 2 * s >= M.shape[0]:
            out.append((np.nan, np.nan)); continue
        a = M[2*s:] - M[s:-s]; b = M[s:-s] - M[:-2*s]
        c = float(torch.nn.functional.cosine_similarity(a, b, dim=1).mean())
        m = float((M[s:] - M[:-s]).pow(2).sum(1).mean())
        out.append((c, m))
    return out

for rec_name in sys.argv[1:]:
    t0 = time.time()
    tid, ids, X = load(rec_name)
    strs = [inv.get(int(i), "?") for i in ids]
    print(f"\n######## task {tid}: {len(ids)} generated tokens, loaded in {time.time()-t0:.0f}s")
    for l in LAYERS:
        x = X[l]
        nrm = x.norm(dim=1)
        big = nrm > 10 * nrm.median()
        top = torch.topk(nrm, 5).indices.tolist()
        print(f"\n== layer {l}: {int(big.sum())} 'massive' tokens (norm >10x median); largest-norm tokens: "
              + ", ".join(repr(strs[i]) + f"@{i}" for i in top))
        keep = ~big
        x = x[keep]; kid = ids[keep.cpu().numpy()]
        Z = (x - x.mean(0)) / (x.std(0) + 1e-6)
        tot = float(Z.var(0).sum())
        print("   slow-variance ratio R_w = w*var(block means)/var(tokens)  (=1 if no temporal structure)")
        for w in (4, 16, 64, 256):
            Rr = w * float(block_means(Z, w).var(0).sum()) / tot
            Rs = w * float(block_means(Z[torch.randperm(Z.shape[0], device=dev)], w).var(0).sum()) / tot
            print(f"     w={w:4d}: real {Rr:6.2f}   shuffled {Rs:5.2f}")
        for w in (16, 64):
            M = block_means(Z, w); Ms = block_means(Z[torch.randperm(Z.shape[0], device=dev)], w)
            lags = (1, 2, 4, 8, 16)
            sr, ss = stats(M, lags), stats(Ms, lags)
            m_ref = sr[-1][1] if not np.isnan(sr[-1][1]) else sr[-2][1]
            print(f"   block means w={w} ({M.shape[0]} blocks), lags in blocks {lags}:")
            print("     cos real    ", " ".join(f"{c:+.2f}" for c, _ in sr), "  shuffled", " ".join(f"{c:+.2f}" for c, _ in ss))
            print("     MSD/MSD(max)", " ".join(f"{m/m_ref:.2f}" for _, m in sr))
        # step means: split at tokens containing a blank line
        bnd = [i for i, i_ in enumerate(kid) if "ĊĊ" in inv.get(int(i_), "")]
        segs = [(a + 1, b) for a, b in zip([-1] + bnd, bnd + [len(kid)]) if b - a > 3]
        S = torch.stack([Z[a:b].mean(0) for a, b in segs])
        lens = np.array([b - a for a, b in segs])
        lags = (1, 2, 4, 8, 16, 32)
        sr = stats(S, lags)
        perm = torch.randperm(Z.shape[0], device=dev); Zs = Z[perm]
        Ss = torch.stack([Zs[a:b].mean(0) for a, b in segs]); ss = stats(Ss, lags)
        m_ref = sr[-1][1]
        print(f"   steps split at blank lines: {len(segs)} steps, median {int(np.median(lens))} tokens; lags in steps {lags}:")
        print("     cos real    ", " ".join(f"{c:+.2f}" for c, _ in sr), "  shuffled", " ".join(f"{c:+.2f}" for c, _ in ss))
        print("     MSD/MSD(32) ", " ".join(f"{m/m_ref:.2f}" for _, m in sr), "  shuffled", " ".join(f"{m/ss[-1][1]:.2f}" for _, m in ss))
