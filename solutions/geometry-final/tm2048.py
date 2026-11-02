"""The teammate's perturbation score (twirlz-17, aimo-whitebox; his rules tm/transport.py, his z constants artifacts/tm_head.json,
profile v1null) computed on the first K = 2048 tokens of OUR OWN sampled reasoning (exp 47: experiments/geometry/code/pert47.py,
perturb_features / task_columns, column p47_tm_k2048; this file is its server form restricted to what the score needs).
The loaded model (the one that generated the reasoning) is teacher-forced on prompt + prefix under the original statement and under every
changed statement (content families typos x2, rephrase, distract x2, rename, and the null family; a renaming is applied to the prefix text
too, the changed prefix is re-tokenised and aligned to the original one with difflib). Over the aligned prefix positions:
  kl   mean KL(p_orig || p_changed) of the next-token distributions (the model's own final norm and head),
  hid  mean over the blocks at depths .25 / .5 / .75 / 1.0 of the mean 1 - cos of the block outputs.
Per family group (content = every family not called null..., null) the mean over its variants; the score
  tm = .5 (z log hid + z log kl)_content - .5 (z log hid + z log kl)_null     (higher = more robust)
with his z constants. nan on any failure, on a missing content group or when the deadline passes."""
import math
import time

import numpy as np

FRACS = (0.25, 0.5, 0.75, 1.0)
K = 2048


def layer_ids(n_layers):
    return sorted({min(n_layers - 1, max(0, round(f * n_layers) - 1)) for f in FRACS})


def _input_device(model):
    return model.get_input_embeddings().weight.device if model.get_input_embeddings().weight.device.type != "meta" else "cuda"


def _changed_prefix(tk, gen, mapping):
    """the prefix with the renaming applied to its text, re-tokenised, and the aligned index pairs (original, changed)"""
    from tm import transport as TR
    if not mapping:
        a = np.arange(len(gen)); return list(gen), a, a
    body = tk.encode(TR.apply_names(tk.decode(list(gen), skip_special_tokens=False), mapping), add_special_tokens=False).ids
    l, r = TR.aligned(list(gen), body); return body, l, r


def _hid_pairs(Ho, Hv, left, right):
    """1 - cos of the states of aligned generated tokens; rows: 0 = last prompt token, 1 + j = generated token j"""
    import torch
    li = torch.as_tensor(left, device=Ho.device) + 1; ri = torch.as_tensor(right, device=Hv.device) + 1
    return 1 - torch.nn.functional.cosine_similarity(Ho[li].float(), Hv[ri].float(), dim=-1)


def _kl_pairs(Ho, Hv, left, right, logits_fn, chunk=512):
    """KL(orig || changed) per aligned pair; row j of Ho / Hv predicts generated token j"""
    import torch
    L = torch.as_tensor(left, device=Ho.device); R = torch.as_tensor(right, device=Hv.device); out = []
    for a in range(0, len(L), chunk):
        p = torch.log_softmax(logits_fn(Ho[L[a:a + chunk]]).float(), -1); q = torch.log_softmax(logits_fn(Hv[R[a:a + chunk]]).float(), -1)
        out.append((p.exp() * (p - q)).sum(-1).clamp_min(0)); del p, q
    return torch.cat(out)


def tm_score(net, model_id, model, tk, problem, prompt, gen, deadline=None, k=K):
    """-> (tm, info). model: the loaded HF model on the GPU; tk: tokenizers.Tokenizer; prompt: the original prompt ids; gen: the generated ids
    (the first k are used)"""
    import torch
    import server_features as SF
    from tm import transport as TR, head
    t0 = time.monotonic(); gen = list(gen[:k]); info = {"len": len(gen)}
    if len(gen) < 16:
        return float("nan"), dict(info, why="short")
    base, _ = SF._decoder(model); blocks = max(((n, m) for n, m in base.named_modules() if n.endswith("layers") and hasattr(m, "__len__")),
                                               key=lambda x: len(x[1]))[1]
    lids = layer_ids(len(blocks)); norm = base.norm; out_emb = model.get_output_embeddings();

    def logits_fn(x):
        return out_emb(norm(x.to(torch.bfloat16))).float()

    def states(P, body):
        box = {}

        def hook(l):
            def f(m, i, o):
                box[l] = (o[0] if isinstance(o, tuple) else o)[0, len(P) - 1:len(P) + len(body)]
            return f
        hs = [blocks[l].register_forward_hook(hook(l)) for l in lids]
        try:
            base(input_ids=torch.tensor([P + body], device=_input_device(model)), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return box
    groups = {"cont": [], "null": []}
    with torch.inference_mode():
        ref = states(list(prompt), gen)
        for fam, text, mapping in TR.variants(problem) + TR.variants_null(problem):
            if deadline is not None and time.monotonic() > deadline:
                return float("nan"), dict(info, why="deadline", seconds=round(time.monotonic() - t0, 1))
            body, l, r = _changed_prefix(tk, gen, mapping)
            st = states(SF.prompt_ids(net, tk, text), body); keep = np.asarray(l) < k
            if int(keep.sum()) < 8:
                continue
            mean = lambda x: float(x[torch.as_tensor(keep, device=x.device)].mean())
            kl = mean(_kl_pairs(ref[lids[-1]], st[lids[-1]], l, r, logits_fn))
            hid = sum(mean(_hid_pairs(ref[li], st[li], l, r)) for li in lids) / len(lids)
            groups["null" if fam.startswith("null") else "cont"].append((hid, kl)); del st
    spec = head.HEAD["models"][model_id]

    def z(name, v):
        mean, sd = spec[name]; return (v - mean) / sd if sd > 0 else 0.0

    def mean_of(rows):
        hid = float(np.mean([a for a, _ in rows])); kl = float(np.mean([b for _, b in rows]))
        return (hid, kl) if hid > 0 and kl > 0 else None
    c = mean_of(groups["cont"]) if groups["cont"] else None; n = mean_of(groups["null"]) if groups["null"] else None
    info.update(cont=len(groups["cont"]), null=len(groups["null"]), seconds=round(time.monotonic() - t0, 1))
    if c is None:
        return float("nan"), info
    t = 0.5 * (z("v1_hid", math.log(c[0])) + z("v1_kl", math.log(c[1])))
    if n is not None:
        t -= 0.5 * (z("null3_hid", math.log(n[0])) + z("null3_kl", math.log(n[1])))
    return (t if math.isfinite(t) else float("nan")), info
