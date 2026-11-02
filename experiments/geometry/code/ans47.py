"""Exp 47, part B: the teammate's weight-free analogues on our saved traces (no model, no generation).
His sequence-mass family (SEQ / sequence VJP, best public 11/14 after a post-hoc complement) scores the likelihood of the emitted answer
string q_seq = mean_j log p(a_j | prompt, prefix, a_<j) (<= 48 tokens incl. the closing brace) under the network itself; his
answer-fork / confidence entries use answer changes and token confidence. Without weights we read the same quantities from the saved
per-token log-probabilities of our sampled traces (lastlayer/<net>-logits: logp_next, full-vocabulary entropy; DeepSeek x7k: only the
top-20 logits -> log-probability and entropy within the top 20, an approximation):
  a47_lp_mean / lp_min / lp_first / lp_sum / len   the final \\boxed{...} answer tokens (as the network emitted them; <= 48)
  a47_ent_mean                                     entropy at the answer positions
  a47_nboxed / a47_ndistinct / a47_changed         number of \\boxed{ in the trace, distinct boxed answers, final != first
  a47_tr_lp / a47_tr_ent / a47_tr_lp_q10           mean log-probability / entropy / 10% quantile of log-probability over the reasoning
(nothing here needs the gradient: his VJP directions are not reproduced).
usage: ans47.py <net>  -> A:/Datasets/AIMO/lastlayer/<net>-pert/ans47.csv"""
import os, sys, csv, glob, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pert47 as P

SRC = {"qwen": os.path.join(P.B, "qwen-logits"), "olmo": os.path.join(P.B, "olmo-logits"), "skywork": os.path.join(P.B, "skywork-logits"),
       "deepseek": os.path.join(P.X7K, "x7k-logits-top20")}


def bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def per_token(z):
    """log p of the next token and the entropy, per position (position i predicts token i + 1)"""
    ids = z["input_ids"]
    if "logp_next" in z.files:
        return z["logp_next"].astype(np.float64), z["ent_full"].astype(np.float64)
    L = bf16(z["top20_logits"]).astype(np.float64); T = z["top20_token_ids"]
    m = L.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(L - m).sum(1)); lp20 = L - lse[:, None]
    nxt = np.r_[ids[1:], -1]; hit = T == nxt[:, None]
    lp = np.where(hit.any(1), (lp20 * hit).sum(1), lp20[:, -1] - np.log(2.0))   # outside the top 20: below the 20th
    ent = -(np.exp(lp20) * lp20).sum(1)
    return lp, ent


def boxed_spans(pieces):
    """[(first token, last token)] of every \\boxed{...} in the concatenated token pieces"""
    text = "".join(pieces); ends = np.cumsum([len(p) for p in pieces]); out = []; a = 0
    while True:
        a = text.find("\\boxed{", a)
        if a < 0:
            return out, text
        depth, b = 0, a + 6
        while b < len(text):
            depth += (text[b] == "{") - (text[b] == "}")
            if depth == 0:
                break
            b += 1
        t0 = int(np.searchsorted(ends, a + 7, side="right")); t1 = int(np.searchsorted(ends, min(b, len(text) - 1), side="right"))
        out.append((t0, t1, text[a + 7:b].strip())); a = b


def features(z, tk):
    ids = z["input_ids"]; ro = z["token_roles"]; g = np.flatnonzero(ro == 1); lp, ent = per_token(z)
    glp = lp[g[:-1]]; gent = ent[g[:-1]]                     # predictions of generated tokens 1 ... n-1 (the first is predicted at the prompt end)
    glp = np.r_[lp[g[0] - 1], glp]; gent = np.r_[ent[g[0] - 1], gent]
    out = dict(a47_tr_lp=float(glp.mean()), a47_tr_ent=float(gent.mean()), a47_tr_lp_q10=float(np.quantile(glp, 0.1)))
    pieces = [tk.decode([int(t)], skip_special_tokens=False) for t in ids[g]]
    sp, _ = boxed_spans(pieces); ans = [s for _, _, s in sp]
    out.update(a47_nboxed=float(len(sp)), a47_ndistinct=float(len(set(ans))), a47_changed=float(len(ans) > 1 and ans[-1] != ans[0]))
    if sp:
        t0, t1, _ = sp[-1]; t1 = min(t1, t0 + 47); j = np.arange(t0, t1 + 1)
        a = glp[j]; out.update(a47_lp_mean=float(a.mean()), a47_lp_min=float(a.min()), a47_lp_first=float(a[0]), a47_lp_sum=float(a.sum()),
                               a47_len=float(len(j)), a47_ent_mean=float(gent[j].mean()))
    return out


def main(net):
    tk = P.tokenizer(net); rows = []
    for f in sorted(glob.glob(os.path.join(SRC[net], "*.npz"))):
        z = np.load(f); tid = json.loads(str(z["meta"]))["task_id"]; rows.append({"task_id": tid, **features(z, tk)})
    cols = sorted({k for r in rows for k in r if k != "task_id"}); d = os.path.join(P.B, net + "-pert"); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "ans47.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + cols)
        for r in rows:
            w.writerow([r["task_id"]] + [r.get(c, "") for c in cols])
    have = sum("a47_lp_mean" in r for r in rows)
    print("%s: %d tasks, %d with a boxed answer, mean answer log-prob %.3f" % (net, len(rows), have, np.nanmean([r.get("a47_lp_mean", np.nan) for r in rows])))


if __name__ == "__main__":
    main(sys.argv[1])
