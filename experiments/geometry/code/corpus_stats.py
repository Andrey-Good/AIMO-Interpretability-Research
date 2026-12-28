"""Label-free corpus statistics from the 25 fully local tasks: per-layer mean/sd of residual states (generated tokens,
massive tokens excluded) + token-id sets. Output: aux.npz used by geom_lib.Aux."""
import glob, json, os, sys
import numpy as np
import torch
from safetensors import safe_open

ROOT = os.environ.get("AIMO_RAW_ROOT", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "deepseek-normal-tokenizer-62-20261016", "accepted"))
TOK = os.environ.get("AIMO_TOK_JSON") or os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-0528-Qwen3-8B/snapshots/6e8885a6ff5c1dc5201574c8fd700323f23c25fa/tokenizer.json")
OUT = sys.argv[1]
dev = "cuda"

tok = json.load(open(TOK, encoding="utf-8"))
vocab = dict(tok["model"]["vocab"])
for a in tok["added_tokens"]:
    vocab[a["content"]] = a["id"]
blank = [i for s, i in vocab.items() if "ĊĊ" in s]
boxed = [i for s, i in vocab.items() if "boxed" in s]
think_end = vocab["</think>"]
print("blank ids", len(blank), "boxed ids", [(s, i) for s, i in vocab.items() if "boxed" in s][:10], "think_end", think_end)

S1 = torch.zeros(38, 4096, dtype=torch.float64, device=dev); S2 = torch.zeros_like(S1); N = torch.zeros(38, dtype=torch.float64, device=dev)
recs = []
for rp in sorted(glob.glob(os.path.join(ROOT, "*", "*-record.json"))):
    r = json.load(open(rp, encoding="utf-8")); d = os.path.dirname(rp)
    if all(os.path.exists(os.path.join(d, s["key"])) for s in r["shards"]):
        recs.append((r, d))
print(len(recs), "complete local tasks")
for r, d in recs:
    states = {}
    for s in r["shards"]:
        with safe_open(os.path.join(d, s["key"]), "pt") as f:
            g = torch.from_numpy(f.get_tensor("token_roles").numpy() == 1).to(dev)
            h = f.get_tensor("residual_initial").float().to(dev)
            hs = [h[g]]
            for l in range(36):
                h = h + f.get_tensor(f"attention_{l:02d}").float().to(dev) + f.get_tensor(f"mlp_{l:02d}").float().to(dev)
                hs.append(h[g])
            hs.append(f.get_tensor("reference_final").float().to(dev)[g])
            for l, x in enumerate(hs):
                states.setdefault(l, []).append(x.half().cpu())
    for l, xs in states.items():
        x = torch.cat(xs).to(dev).float()
        n = x.norm(dim=1); x = x[n <= 10 * n.median()]
        S1[l] += x.sum(0).double(); S2[l] += x.double().pow(2).sum(0); N[l] += x.shape[0]
    print(r["task_id"], int(N[0].item()), flush=True)
mu = (S1 / N[:, None]); sd = (S2 / N[:, None] - mu ** 2).clamp_min(0).sqrt()
np.savez(OUT, mu=mu[:37].float().cpu().numpy(), sd=sd[:37].float().cpu().numpy(),
         mu_ref=mu[37].float().cpu().numpy(), sd_ref=sd[37].float().cpu().numpy(),
         blank_ids=np.array(blank, np.int64), boxed_ids=np.array(boxed, np.int64), think_end_id=np.int64(think_end),
         n_tokens=N.cpu().numpy())
print("saved", OUT)
