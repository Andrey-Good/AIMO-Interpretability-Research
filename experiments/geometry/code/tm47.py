"""Exp 47: the teammate's submitted method reproduced as he runs it (transport47.py = his aimo/transport.py, verbatim): the prefix is
regenerated GREEDILY (512 tokens, his chat-template prompt), profile v1null, layers at depth 0.25 / 0.5 / 0.75 / 1.0, his score
0.5 (z log hid + z log kl)_content - 0.5 (z log hid + z log kl)_null with his z constants (pert47.TM_HEAD); his answer is 'robust' when
the score > 0. Needs the whole model on one GPU (bf16; 8B ~ 17 GB) - not the local 8 GB card.
Columns (prefix tm47g_): score, the summarize() columns of his transport (mean_/max_/<family>_ of kl, kl_q90, kl_late, flip, dnll,
dnll_pos, hid<l>), eos, ylen, plen, nll0, ent0; the table -> A:/Datasets/AIMO/lastlayer/<net>-pert/tm47_greedy.csv (eval47.py reads it
with EVAL47_CSV=...).
usage: tm47.py <net> [batch]"""
import os, sys, csv, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import pert47 as P
import transport47 as TR


def score(net, rec, layers):
    """his solution.score (group means over the variants, logs, his z) without the inf for an empty record"""
    fam = rec.get("families") or []

    def means(null):
        rows = [f for f in fam if (f["family"] == "null") == null]
        if not rows:
            return None
        hid = sum(sum(f["hid%d" % l] for l in layers) / len(layers) for f in rows) / len(rows); kl = sum(f["kl"] for f in rows) / len(rows)
        return None if hid <= 0 or kl <= 0 else (math.log(hid), math.log(kl))
    c, n = means(False), means(True)
    if c is None:
        return float("nan")
    H = P.TM_HEAD[net]; z = lambda k, v: (v - H[k][0]) / H[k][1]
    t = 0.5 * (z("v1_hid", c[0]) + z("v1_kl", c[1]))
    return t - 0.5 * (z("null3_hid", n[0]) + z("null3_kl", n[1])) if n else t


def main(net, batch=32):
    import torch
    from transformers import AutoTokenizer
    sys.path.insert(0, P.SOL)
    import server_features as SF
    mid = P.MODEL_ID[net]; tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    model = SF.load_model(net, mid)                     # the training config (DeepSeek: YaRN attention factor 1.0), bf16, cuda
    meter = TR.Transport(model, tok); T = P.texts(); ids = [t for t, _, _ in P.tasks(net)]; t0 = time.time()
    recs = meter.measure([T[i] for i in ids], tokens=512, batch=int(batch), profile="v1null")
    sec = (time.time() - t0) / len(ids); rows = []
    for i, r in zip(ids, recs):
        s = TR.summarize(r); s["score"] = score(net, r, meter.layers); s["sec_per_task"] = sec
        rows.append({"task_id": i, **{"tm47g_" + k: (float(v) if v is not None else "") for k, v in s.items()}})
    cols = sorted({k for r in rows for k in r if k != "task_id"}); out = os.path.join(P.B, net + "-pert"); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tm47_greedy.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + cols)
        for r in rows:
            w.writerow([r["task_id"]] + [r.get(c, "") for c in cols])
    print("%s: %d tasks, %.1f s / task, layers %s" % (net, len(ids), sec, meter.layers))


if __name__ == "__main__":
    main(*sys.argv[1:])
