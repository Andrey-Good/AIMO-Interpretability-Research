"""Per-position inputs from top-20 logits for generated tokens of labelled tasks."""
import glob, json, os
import numpy as np

DATA = os.environ.get('X7K_LOGITS', os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20"))  # tNNN.npz from extract.py + types6.npy
T6 = np.load(os.path.join(DATA, 'types6.npy'))
TO3 = np.array([0, 1, 1, 2, 2, 2])
FORK_P = 0.05

def load(i=None, labelled=True):
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, 't*.npz'))):
        d = np.load(f); m = json.loads(str(d['meta']))
        if labelled and not m['labels']:
            continue
        P, ids, inp = m['prompt_length'], d['top20_token_ids'], d['input_ids']
        t = np.arange(P - 1, len(inp) - 1)               # logits[t] predict generated token t+1
        lg = (d['top20_logits'][t].astype(np.uint32) << 16).view(np.float32)
        out.append(dict(meta=m, y=float(np.mean(m['labels'])) if m['labels'] else None,
                        ids=ids[t], lg=lg, nxt=inp[t + 1]))
    return out

def position_feats(task):
    """Returns per-position dict: logp [n,20], ty6 [n,20], fork, margin, dmass (n,)."""
    lg, ids = task['lg'], task['ids']
    logp = lg - lg[:, :1]
    logp = logp - np.log(np.exp(logp).sum(1, keepdims=True))
    p = np.exp(logp)
    ty6 = T6[ids]
    dig = ty6 == 0
    top1d = dig[:, 0]
    fork = np.where(top1d, ((p > FORK_P) & dig)[:, 1:].sum(1), 0).astype(np.float32)
    other = np.where(dig[:, 1:], lg[:, 1:], -np.inf).max(1)
    gap = np.where(np.isfinite(other), lg[:, 0] - other, lg[:, 0] - lg[:, -1] + 1)
    margin = np.where(top1d, gap, 0).astype(np.float32)
    dmass = (p * dig).sum(1).astype(np.float32)
    return dict(logp=logp.astype(np.float32), p=p, ty6=ty6, top1d=top1d, fork=fork, margin=margin, dmass=dmass)

def seq_inputs(f, variant):
    """variant: A (6 types + 3), B (3 types + 3), C (3 only), D6 (6 types), D3 (3 types)."""
    n = len(f['fork'])
    three = np.stack([f['fork'] / 3, np.minimum(f['margin'], 20) / 10, f['dmass']], 1)
    if variant == 'C':
        return three
    k = 6 if variant in ('A', 'D6') else 3
    ty = f['ty6'] if k == 6 else TO3[f['ty6']]
    oh = np.eye(k, dtype=np.float32)[ty]                          # [n,20,k]
    cand = np.concatenate([np.maximum(f['logp'], -20)[..., None] / 10, oh], 2).reshape(n, -1)
    return cand if variant.startswith('D') else np.concatenate([cand, three], 1)
