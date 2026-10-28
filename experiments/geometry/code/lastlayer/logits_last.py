"""Wave 0: logits of a model from its saved last-layer states (final residual, before the final norm):
logits = RMSNorm(h) @ W^T with W = lm_head, or the input embedding when the model ties them (lmhead.py). Norm convention:
weight w (Qwen2 / Skywork, Olmo-3) or 1 + w (Qwen3.5: Qwen3_5RMSNorm initialises the weight at zero, transformers 28.10).
`check` prints how often the most likely token is the written next token (DeepSeek, sampling at T = 1: 89%; Qwen3.5: 89.5%)
and the mean entropy for both conventions.
Files without the generated text in their meta (Molab extracts) get it by decoding the generated token ids with the model's
tokenizer (special tokens kept), and the problem text from texts.json (task_id -> problem, taken from the Qwen files).
Output per task, same layout as DeepSeek's x7k-logits-top20 t*.npz (logits[t] belongs to token t + 1):
  top20_token_ids int64 [T, 20], top20_logits uint16 [T, 20] (bf16 bits, sorted, descending), input_ids, token_roles, meta
  (json: i, task_id, labels, tokens, group, prompt_length, generated_text, original_text); extra fields from the full
  vocabulary: ent_full f16 [T] (entropy, nats), logp_next f16 [T] (log-probability of the token actually written next; nan at
  the last position).
usage: logits_last.py check <states_dir> <lmhead_dir> <task_id>
       logits_last.py run <states_dir> <lmhead_dir> <index.json> <out_dir> <plus_one 0|1> [<tokenizer.json> <texts.json>]"""
import glob, json, os, sys, time
import numpy as np
import torch

DEV = "cuda"


def load_head(lm):
    f = os.path.join(lm, "lm_head_bf16.npy")
    f = f if os.path.exists(f) else os.path.join(lm, "embed_tokens_bf16.npy")
    E = torch.from_numpy(np.load(f).view(np.int16)).view(torch.bfloat16).to(DEV).half()
    w = torch.from_numpy((np.load(os.path.join(lm, "norm_bf16.npy")).astype(np.uint32) << 16).view(np.float32)).to(DEV)
    return E, w


def states(path):
    z = np.load(path)
    return z, torch.from_numpy((z["final_bits"].astype(np.uint32) << 16).view(np.float32))


def logits_iter(h, E, w, plus_one, chunk=512):
    """yields (slice, log_softmax float32 [n, V]) chunk by chunk"""
    for a in range(0, len(h), chunk):
        x = h[a:a + chunk].to(DEV)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * ((1 + w) if plus_one else w)
        lg = (x.half() @ E.T).float()
        yield slice(a, a + len(x)), lg


def check(qdir, lm, tid):
    E, w = load_head(lm); z, h = states(os.path.join(qdir, tid + ".npz")); ids = torch.from_numpy(z["token_ids"].astype(np.int64))
    nxt_gen = np.r_[z["origin"][1:] == 1, False]                                  # position p predicts token p + 1
    for po in (0, 1):
        hit = n = 0; ent = []
        for sl, lg in logits_iter(h, E, w, po):
            pos = np.arange(sl.start, sl.stop); m = nxt_gen[pos]
            if m.any():
                top = lg[torch.from_numpy(m).to(DEV)].argmax(1).cpu(); nxt = ids[pos[m] + 1]
                hit += int((top == nxt).sum()); n += int(m.sum())
                lp = torch.log_softmax(lg[torch.from_numpy(m).to(DEV)], 1); ent.append(float(-(lp.exp() * lp).sum(1).mean()))
        print("norm %s: top-1 = written next token in %.1f%% of %d generated positions, mean entropy %.2f nats"
              % ("1 + w" if po else "w", 100 * hit / n, n, np.mean(ent)), flush=True)


def bf16_bits(t):
    return (t.float().cpu().numpy().view(np.uint32) >> 16).astype(np.uint16)


def run(qdir, lm, index_json, out, plus_one, tok_json=None, texts_json=None):
    plus_one = int(plus_one); os.makedirs(out, exist_ok=True); E, w = load_head(lm); t0 = time.time()
    tk = None
    if tok_json:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(tok_json)
    texts = json.load(open(texts_json, encoding="utf-8")) if texts_json else {}
    idx = json.load(open(index_json, encoding="utf-8"))
    for k, r in enumerate(idx):
        dst = os.path.join(out, "t%03d.npz" % r["i"])
        if os.path.exists(dst):
            continue
        z, h = states(os.path.join(qdir, r["task_id"] + ".npz")); ids = z["token_ids"].astype(np.int64); T = len(ids)
        meta = json.loads(str(z["meta"]))
        top_i = np.zeros((T, 20), np.int64); top_l = np.zeros((T, 20), np.uint16); ent = np.zeros(T, np.float16)
        lpn = np.full(T, np.nan, np.float16); nxt = torch.from_numpy(np.r_[ids[1:], 0]).to(DEV)
        for sl, lg in logits_iter(h, E, w, plus_one):
            v, i = lg.topk(20, 1); top_i[sl] = i.cpu().numpy(); top_l[sl] = bf16_bits(v)
            lp = torch.log_softmax(lg, 1); ent[sl] = (-(lp.exp() * lp).sum(1)).cpu().numpy()
            lpn[sl] = lp.gather(1, nxt[sl].unsqueeze(1)).squeeze(1).cpu().numpy()
        lpn[-1] = np.nan
        text = meta.get("generated_text") or (tk.decode(ids[z["origin"] == 1].tolist(), skip_special_tokens=False) if tk else "")
        m = dict(i=int(r["i"]), task_id=r["task_id"], labels=[], tokens=int(T), group=meta.get("split_group_id", ""),
                 prompt_length=int((z["origin"] == 0).sum()), generated_text=text,
                 original_text=meta.get("original_text") or texts.get(r["task_id"], ""))
        np.savez(dst + ".tmp.npz", top20_token_ids=top_i, top20_logits=top_l, input_ids=ids, token_roles=z["origin"].astype(np.int64),
                 ent_full=ent, logp_next=lpn, meta=json.dumps(m))
        os.replace(dst + ".tmp.npz", dst)
        if k % 20 == 0:
            print("%d/%d %s T=%d %.0fs" % (k + 1, len(idx), r["task_id"], T, time.time() - t0), flush=True)
    print("DONE %d tasks %.0fs" % (len(idx), time.time() - t0), flush=True)


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]](*sys.argv[2:])
