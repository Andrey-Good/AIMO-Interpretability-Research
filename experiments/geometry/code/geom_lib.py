"""Per-task extraction of path-geometry primitives from x7k shards (works locally and in a Kaggle kernel).

One pass over a task's shards gives, for generated tokens:
- layer path (per token, per layer): update norms for attn/mlp relative to the residual, write direction,
  cosine between consecutive layer updates, residual norm, deviation from the corpus mean state,
  RMS-normalised path straightness, logit-lens margin of the final top-1 among the final top-20;
- token path at layers HL: random projection (256-d) of standardised states, step means (blank-line steps)
  and answer-state means in full dimension, window spectra (256/512/1024 tokens).
"""
import json, math, os
import numpy as np
import torch
from safetensors import safe_open

L = 36
HL = (9, 18, 27, 36)
PROJ_DIM = 256
WINDOWS = (256, 512, 1024)


def rms_norm(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


class Aux:
    """Corpus statistics + token-id sets + optional final norm / lm_head rows."""

    def __init__(self, path, dev, lm_head=None, norm_w=None):
        z = np.load(path)
        self.mu = torch.from_numpy(z["mu"]).float().to(dev)          # [37, 4096] layer 0 = embedding
        self.sd = torch.from_numpy(z["sd"]).float().to(dev).clamp_min(1e-4)
        self.mu_ref = torch.from_numpy(z["mu_ref"]).float().to(dev)  # reference_final
        self.sd_ref = torch.from_numpy(z["sd_ref"]).float().to(dev).clamp_min(1e-4)
        self.mdir = torch.nn.functional.normalize(self.mu, dim=1)
        self.blank = set(z["blank_ids"].tolist())
        self.think_end = int(z["think_end_id"])
        self.boxed = set(z["boxed_ids"].tolist())
        g = torch.Generator().manual_seed(12345)
        self.R = (torch.randn(4096, PROJ_DIM, generator=g) / math.sqrt(PROJ_DIM)).to(dev)
        self.lm_head = lm_head  # [V, 4096] on dev (bf16) or None
        self.norm_w = norm_w


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


@torch.no_grad()
def process_task(shard_paths, aux, dev="cuda"):
    lay = {k: [] for k in ("rel_a", "rel_m", "wr_a", "wr_m", "cc", "nrm", "dev", "cmd", "ll_margin", "ll_top1")}
    straight, roles_l, ids_l, top_l = [], [], [], []
    H = {l: [] for l in HL}
    ref_raw_norm = []
    for si, p in enumerate(shard_paths):
        if si % 20 == 0:
            print('  shard', si, flush=True)
        with safe_open(p, "pt") as f:
            h = f.get_tensor("residual_initial").float().to(dev)
            roles_l.append(f.get_tensor("token_roles").numpy()); ids_l.append(f.get_tensor("input_ids").numpy())
            top = f.get_tensor("top20_token_ids").long()
            top_l.append(top[:, 0].numpy())
            top = top.to(dev)
            T = h.shape[0]
            u_prev = rms_norm(h); u0 = u_prev; plen = torch.zeros(T, device=dev)
            d_prev = None
            per = {k: [] for k in lay}
            per["nrm"].append(h.norm(dim=1))
            per["dev"].append(((h - aux.mu[0]) / aux.sd[0]).norm(dim=1) / 64.0)
            per["cmd"].append(cos(h, aux.mdir[0].expand_as(h)))
            for l in range(L):
                a = f.get_tensor(f"attention_{l:02d}").float().to(dev)
                m = f.get_tensor(f"mlp_{l:02d}").float().to(dev)
                hm = h + a
                per["rel_a"].append(a.norm(dim=1) / h.norm(dim=1).clamp_min(1e-6))
                per["rel_m"].append(m.norm(dim=1) / hm.norm(dim=1).clamp_min(1e-6))
                per["wr_a"].append(cos(a, h)); per["wr_m"].append(cos(m, hm))
                d = a + m
                if d_prev is not None:
                    per["cc"].append(cos(d, d_prev))
                d_prev = d
                h = hm + m
                u = rms_norm(h); plen += (u - u_prev).norm(dim=1); u_prev = u
                per["nrm"].append(h.norm(dim=1))
                per["dev"].append(((h - aux.mu[l + 1]) / aux.sd[l + 1]).norm(dim=1) / 64.0)
                per["cmd"].append(cos(h, aux.mdir[l + 1].expand_as(h)))
                if aux.lm_head is not None:
                    x = rms_norm(h, aux.norm_w).to(aux.lm_head.dtype)
                    W = aux.lm_head[top]                       # [T, 20, 4096]
                    lg = torch.einsum("td,tkd->tk", x, W).float()
                    per["ll_margin"].append(lg[:, 0] - lg[:, 1:].max(1).values)
                    per["ll_top1"].append((lg.argmax(1) == 0).float())
                if (l + 1) in HL and l + 1 != L:
                    H[l + 1].append(((h - aux.mu[l + 1]) / aux.sd[l + 1]).half().cpu())
            ref = f.get_tensor("reference_final").float().to(dev)
            ref_raw_norm.append(ref.norm(dim=1).cpu())
            H[L].append(((ref - aux.mu_ref) / aux.sd_ref).half().cpu())
            straight.append(((u_prev - u0).norm(dim=1) / plen.clamp_min(1e-6)).cpu())
            for k in lay:
                if per[k]:
                    lay[k].append(torch.stack(per[k], 1).half().cpu())
    roles = np.concatenate(roles_l); ids = np.concatenate(ids_l)
    out = {"roles": roles.astype(np.int8), "ids": ids.astype(np.int32), "top1": np.concatenate(top_l).astype(np.int32),
           "straight": torch.cat(straight).numpy().astype(np.float16)}
    for k, v in lay.items():
        if v:
            out["lay_" + k] = torch.cat(v).numpy()
    gen = np.where(roles == 1)[0]
    gid = ids[gen]
    # steps: split generated tokens at tokens that contain a blank line
    bnd = [i for i, t in enumerate(gid) if int(t) in aux.blank]
    seg = [(a + 1, b) for a, b in zip([-1] + bnd, bnd + [len(gid)]) if b - a > 2]
    out["step_bounds"] = np.array(seg, dtype=np.int32).reshape(-1, 2)
    te = [i for i, t in enumerate(gid) if int(t) == aux.think_end]
    bx = [i for i, t in enumerate(gid) if int(t) in aux.boxed]
    out["think_end_pos"] = np.int32(te[0] if te else -1)
    out["boxed_pos"] = np.array(bx, dtype=np.int32)
    gidx = torch.from_numpy(gen)
    for l in HL:
        Z = torch.cat(H[l])[gidx].to(dev).float()          # standardised states of generated tokens
        raw_n = (torch.cat(ref_raw_norm)[gidx] if l == L else
                 torch.from_numpy(out["lay_nrm"][gen, l].astype(np.float32))).to(dev)
        keep = raw_n <= 10 * raw_n.median()
        out[f"keep{l}"] = keep.cpu().numpy()
        Zk = Z * keep[:, None]
        out[f"proj{l}"] = (Z @ aux.R).half().cpu().numpy()
        cnt = keep.float()
        sm = torch.stack([Zk[a:b].sum(0) / cnt[a:b].sum().clamp_min(1) for a, b in seg]) if seg else torch.zeros(0, 4096, device=dev)
        out[f"steps{l}"] = sm.half().cpu().numpy()
        ans = {}
        if te:
            ans["after_think"] = Zk[te[0] + 1:].sum(0) / cnt[te[0] + 1:].sum().clamp_min(1)
        if bx:
            b0 = bx[-1]
            ans["boxed"] = Zk[b0:b0 + 16].sum(0) / cnt[b0:b0 + 16].sum().clamp_min(1)
        ans["last64"] = Zk[-64:].sum(0) / cnt[-64:].sum().clamp_min(1)
        for k, v in ans.items():
            out[f"ans{l}_{k}"] = v.half().cpu().numpy()
        Zc = Z[keep]
        for w in WINDOWS:
            sv = []
            for s in range(0, Zc.shape[0] - w + 1, w):
                X = torch.nan_to_num(Zc[s:s + w], nan=0.0, posinf=0.0, neginf=0.0); X = X - X.mean(0)
                sv.append(torch.linalg.svdvals(X).pow(2).cpu())
            out[f"spec{l}_w{w}"] = (torch.stack(sv).numpy().astype(np.float32) if sv else np.zeros((0, w), np.float32))
    return out
