"""Exp 47: how the network reacts to a changed problem statement (the teammate's perturbation method on our saved, longer prefixes).
Rules (pure text, deterministic, any new problem, no generation): profile 'v1null' = the teammate's submitted rules (transport47.py, a
verbatim copy of his aimo/transport.py): content families typos (2 seeds), rephrase, distract (2 seeds), rename (person names, else the
two most frequent math letters; the mapping is applied to the prefix text too, the changed prefix is re-tokenised and aligned to the
original one with difflib), null family: 'Problem: ' label, spaced math, one sentence per line. Profile 'ours' = our own six rules
(typo, rename, para, distract, null_ws, null_case; below), kept for comparison.
The network's own reasoning prefix (the first K generated tokens of its saved, sampled trace) is teacher-forced under the original prompt
(the saved prompt ids) and under every changed prompt (written in the training prompt format of the network). Compared over the aligned
generated positions j < K (K = 512 / 2048 / 4096 from one pass of the longest prefix; causal):
  kl, kl_q90, kl_late (second half)  KL(p_orig || p_changed) of the next-token distributions (model's own final norm and head);
  flip   share of positions whose top-1 differs;  dnll / dnll_pos  NLL_changed - NLL_orig of the own next token (mean, mean of positive);
  hid<i> 1 - cos of the block outputs at depth 0.25 / 0.5 / 0.75 / 1.0 (hid = their mean; the last one is the state of our traces);
  ours:  dent / dpmax  entropy / top-1 probability changed - orig;  first  log(1 + first flip) / log(1 + K).
Per task: <family>_<metric> (mean over the family's variants), cont_ / null_ / diff_ (content - null), and the teammate's score
  tm = 0.5 (z log hid + z log kl)_content - 0.5 (z log hid + z log kl)_null  (his z constants, selective_head.json; higher -> 'robust').
Columns p47_<name>_k<K>; p47_nvar_<family>, p47_cover_rename_k<K> (aligned share of the renamed prefix).
Two engines give the same states (checked bit for bit on small random models of the four architectures):
  perturb_features(net, model, tokenizer, problem, prefix_ids)  the server form: a loaded HF model on one GPU, one forward per prompt;
  Offload (local 8 GB GPU)  layers read from the safetensors one at a time onto the GPU, every sequence of a chunk of tasks pushed through
                            a layer before the next one is loaded (bf16, sdpa; the layer's own arguments are captured from the model's
                            forward with the layers stubbed out, so masks / rotary / sliding windows are the model's own).
usage: pert47.py verify <net> [n_tasks]           states of the original prompt vs the saved traces (+ prompt ids), timing
       pert47.py run <net> [K] [chunk] [profile]  all 209 tasks -> A:/Datasets/AIMO/lastlayer/<net>-pert/t/<task>.json (resumable)
       pert47.py table <net>                      the per-task json -> A:/Datasets/AIMO/lastlayer/<net>-pert/pert47.csv"""
import os, sys, re, json, glob, math, time, hashlib, random
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
SOL = os.path.join(ROOT, "solutions", "geometry-final")
B = r"A:\Datasets\AIMO\lastlayer"; X7K = r"A:\Datasets\AIMO"
MODEL_ID = {"deepseek": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "qwen": "Qwen/Qwen3.5-4B", "olmo": "allenai/Olmo-3-7B-Think",
            "skywork": "Skywork/Skywork-OR1-Math-7B"}
KS = (512, 2048, 4096)
FRACS = (0.25, 0.5, 0.75, 1.0)
EDITS = ("typo", "rename", "para", "distract", "null_ws", "null_case")
# the teammate's z constants (his selective_head.json, v1null, greedy 512): (mean, sd) of log hid / log kl, content and null
TM_HEAD = {"deepseek": {"v1_hid": (-5.735885710606874, 0.503064411760934), "v1_kl": (-4.530254374321421, 0.6075089879461352),
                        "null3_hid": (-7.689779162080664, 0.6062488600094115), "null3_kl": (-7.049638237855099, 0.617489093968133)},
           "qwen": {"v1_hid": (-5.519761039759788, 0.679225079355986), "v1_kl": (-5.623330360845901, 0.9935225807300264),
                    "null3_hid": (-6.351401805299603, 0.5171259243131532), "null3_kl": (-6.6897341061815965, 0.5212309668845991)},
           "skywork": {"v1_hid": (-5.400312032654344, 0.6233172250858847), "v1_kl": (-4.299758138319058, 0.7854281564709247),
                       "null3_hid": (-6.5531607096832944, 0.6739881707379632), "null3_kl": (-5.818492802134546, 0.5584182165855615)},
           "olmo": {"v1_hid": (-5.699716065174644, 0.6384019857760972), "v1_kl": (-4.839498857713797, 0.7766594994677085),
                    "null3_hid": (-6.526088425687132, 0.7332047295928), "null3_kl": (-6.335639133836053, 0.6964813955779479)}}


# ======================= the rules (pure text, any new problem) =======================
_MATH = re.compile(r"(\$\$.+?\$\$|\$.+?\$|\\\(.+?\\\)|\\\[.+?\\\])", re.S)
NAMES = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Ivy", "Jack", "Kate", "Leo", "Mia", "Nick", "Olivia",
         "Paul", "Quinn", "Rose", "Sam", "Tom", "Uma", "Victor", "Wendy", "Xavier", "Yara", "Zoe", "John", "Mary", "Peter", "Anna",
         "James", "Linda", "Michael", "Sarah", "Daniel", "Laura", "Kevin", "Emily", "Ben", "Lucy", "Max", "Nina", "Oscar", "Eve"]
OBJECTS = [("apple", "orange"), ("ball", "marble"), ("box", "bag"), ("coin", "token"), ("card", "tile"), ("book", "notebook"),
           ("chair", "stool"), ("car", "truck"), ("cookie", "candy"), ("pencil", "crayon"), ("flower", "plant"), ("cat", "dog"),
           ("student", "pupil"), ("friend", "classmate"), ("table", "desk"), ("stone", "pebble"), ("bead", "button"), ("cup", "mug")]
SYN = [("Find", "Determine"), ("Determine", "Find"), ("Compute", "Calculate"), ("Calculate", "Compute"), ("Evaluate", "Compute"),
       ("such that", "so that"), ("the number of", "the count of"), ("What is", "Find"), ("Prove that", "Show that"),
       ("Show that", "Prove that"), ("integers", "whole numbers"), ("satisfies", "fulfils"), ("given", "provided"),
       ("Suppose", "Assume"), ("Assume", "Suppose"), ("positive", "strictly positive")]
TEMPLATES = ["Solve the following problem.\n\n{p}", "Here is a math problem.\n\n{p}", "Consider the following question carefully.\n\n{p}",
             "Problem:\n{p}", "{p}\n\nSolve this problem."]
DISTRACT = ["The library on the corner was painted green last summer.", "A small bird was singing outside the window.",
            "It was raining lightly that afternoon.", "The teacher had just returned from a long trip.",
            "Someone left an umbrella near the door.", "The room smelled faintly of fresh coffee.",
            "A cat was sleeping on the windowsill nearby.", "The old clock on the wall had stopped working."]
FUNC = ["the", "of", "and", "to", "in", "is", "are", "for", "with", "that", "on", "be", "by", "from", "as"]


def _segments(p):
    """[(is_math, text)]: LaTeX math is never touched by the text rules"""
    out, a = [], 0
    for m in _MATH.finditer(p):
        if m.start() > a:
            out.append((False, p[a:m.start()]))
        out.append((True, m.group(0))); a = m.end()
    if a < len(p):
        out.append((False, p[a:]))
    return out


def _join(seg):
    return "".join(s for _, s in seg)


def _rng(p, rule):
    return random.Random(int(hashlib.sha256((rule + "\x00" + p).encode("utf-8")).hexdigest()[:12], 16))


def rule_typo(p, rng):
    seg = _segments(p); spots = []
    for i, (mt, s) in enumerate(seg):
        if not mt:
            spots += [(i, m.start(), m.end()) for m in re.finditer(r"[A-Za-z]{4,}", s)]
    if not spots:
        return p, 0
    pick = sorted(rng.sample(spots, max(1, int(round(0.08 * len(spots))))), key=lambda x: (x[0], -x[1]))
    seg = [list(x) for x in seg]
    for i, a, b in pick:
        s = seg[i][1]; w = s[a:b]; k = rng.randrange(1, len(w) - 2)
        if w[k] == w[k + 1]:
            k = next((q for q in range(1, len(w) - 2) if w[q] != w[q + 1]), k)
        w = w[:k] + w[k + 1] + w[k] + w[k + 2:]; seg[i][1] = s[:a] + w + s[b:]
    q = _join(seg); return q, int(q != p) * len(pick)


_VAR = re.compile(r"(?<![\\A-Za-z])([A-Za-z])(?![A-Za-z])")


def rule_rename(p, rng):
    """all at once: math variables (single letters inside math and the same letters standing alone in the text; when the statement
    has no math, the standing-alone letters of the text except a / A / I), person names, objects -> consistent new ones"""
    seg = _segments(p); used = set(re.findall(r"[A-Za-z]", p)); n = 0
    letters = {m.group(1) for mt, s in seg if mt for m in _VAR.finditer(_CMD.sub(" ", s))}
    if not letters:
        letters = {m.group(1) for mt, s in seg if not mt for m in _VAR.finditer(s)} - set("aAI")
    mp = {}
    for c in sorted(letters):
        pool = [x for x in (string_lower if c.islower() else string_upper) if x not in used and x not in mp.values()]
        if pool:
            mp[c] = rng.choice(pool)
    if mp:
        def sub_math(s):
            parts = _CMDG.split(s)
            return "".join(x if _CMD.fullmatch(x) else _VAR.sub(lambda m: mp.get(m.group(1), m.group(1)), x) for x in parts)
        p = "".join(sub_math(s) if mt else _VAR.sub(lambda m: m.group(1) if m.group(1) in "aAI" else mp.get(m.group(1), m.group(1)), s)
                    for mt, s in seg)
        n += len(mp)
    names = [x for x in NAMES if re.search(_W % x, p)]
    if names:
        free = [x for x in NAMES if x not in names]; rng.shuffle(free)
        nm = dict(zip(names, free)); p = re.sub(_W % ("(" + "|".join(names) + ")"), lambda m: nm[m.group(1)], p); n += len(nm)
    for a, b in OBJECTS:
        if re.search(_W % (a + "s?"), p, re.I) and not re.search(_W % (b + "s?"), p, re.I):
            p = re.sub(_W % (a + "(s?)"), lambda m: b + m.group(1), p)
            p = re.sub(_W % (a.capitalize() + "(s?)"), lambda m: b.capitalize() + m.group(1), p); n += 1
    return p, n


_CMD = re.compile("\\\\[A-Za-z]+"); _CMDG = re.compile("(\\\\[A-Za-z]+)"); _W = r"\b%s\b"
string_lower = "abcdefghijklmnopqrstuvwxyz"; string_upper = string_lower.upper()


def rule_para(p, rng):
    seg = _segments(p); n = 0; out = []
    for mt, s in seg:
        if not mt:
            for a, b in SYN:
                s, k = re.subn(r"\b%s\b" % re.escape(a), b, s); n += k
        out.append(s)
    q = rng.choice(TEMPLATES).format(p="".join(out)); return q, n + 1


def rule_distract(p, rng):
    d = rng.choice(DISTRACT); seg = _segments(p)
    for i, (mt, s) in enumerate(seg):
        m = None if mt else re.search(r"[.!?](\s+)(?=[A-Z$\\])", s)
        if m:
            seg[i] = (mt, s[:m.end(1)] + d + " " + s[m.end(1):]); return _join(seg), 1
    return d + " " + p, 1


def rule_null_ws(p, rng):
    seg = _segments(p); n = 0; out = []
    for mt, s in seg:
        if not mt:
            s, k = re.subn(r"([.!?,;:]) (?=\S)", r"\1  ", s); n += k
        out.append(s)
    return "".join(out).rstrip("\n") + "\n", n + 1


def rule_null_case(p, rng):
    seg = _segments(p); spots = []
    for i, (mt, s) in enumerate(seg):
        if not mt:
            spots += [(i, m.start()) for m in re.finditer(r"\b(%s)\b" % "|".join(FUNC), s, re.I)]
    if not spots:
        return p.rstrip() + " ", 1
    pick = rng.sample(spots, max(1, int(round(0.3 * len(spots))))); seg = [list(x) for x in seg]
    for i, a in pick:
        s = seg[i][1]; c = s[a]; seg[i][1] = s[:a] + (c.lower() if c.isupper() else c.upper()) + s[a + 1:]
    return _join(seg), len(pick)


RULES = {"typo": rule_typo, "rename": rule_rename, "para": rule_para, "distract": rule_distract, "null_ws": rule_null_ws,
         "null_case": rule_null_case}


def variants(problem):
    """[(edit, text, n_changes)] of the six edits; deterministic for a given statement"""
    out = []
    for e in EDITS:
        t, n = RULES[e](problem, _rng(problem, e)); out.append((e, t, n if t != problem else 0))
    return out


# ======================= prompts =======================
def prompt_parts(net):
    sys.path.insert(0, SOL)
    import server_features as SF
    return SF.PROMPT[net]


def prompt_ids(net, tk, problem):
    a, b = prompt_parts(net)
    return tk.encode(a + problem + b, add_special_tokens=False).ids


# ======================= variants of a statement =======================
def statement_variants(problem, profile="v1null"):
    """[(family, text, mapping)]; family 'null...' = a null edit; mapping = names / letters renamed (applied to the prefix too)"""
    if profile == "v1null":
        import transport47 as TR
        return TR.variants(problem) + TR.variants_null(problem)
    return [(e, t, {}) for e, t, n in variants(problem) if n]


def changed_prefix(tk, gen, mapping):
    """the prefix with the renaming applied to its text, re-tokenised, and the aligned index pairs (orig, changed)"""
    import transport47 as TR
    if not mapping:
        a = np.arange(len(gen)); return list(gen), a, a
    body = tk.encode(TR.apply_names(tk.decode(list(gen), skip_special_tokens=False), mapping), add_special_tokens=False).ids
    l, r = TR.aligned(list(gen), body); return body, l, r


def layer_ids(n_layers):
    return sorted({min(n_layers - 1, max(0, round(f * n_layers) - 1)) for f in FRACS})


# ======================= metrics from the states =======================
def hid_pairs(Ho, Hv, left, right):
    """1 - cos of the states of aligned generated tokens; rows: 0 = last prompt token, 1 + j = generated token j"""
    import torch
    li = torch.as_tensor(left, device=Ho.device) + 1; ri = torch.as_tensor(right, device=Hv.device) + 1
    return 1 - torch.nn.functional.cosine_similarity(Ho[li].float(), Hv[ri].float(), dim=-1)


def logit_pairs(Ho, Hv, go, gv, left, right, logits_fn, CH=512):
    """per aligned pair: kl(orig || changed), flip, dnll, dent, dpmax; Ho / Hv rows j predict go[j] / gv[j]"""
    import torch
    dev = Ho.device; L = torch.as_tensor(left, device=dev); R = torch.as_tensor(right, device=dev)
    go = torch.as_tensor(go, device=dev); gv = torch.as_tensor(gv, device=dev)
    out = {k: [] for k in ("kl", "flip", "dnll", "dent", "dpmax")}
    for a in range(0, len(L), CH):
        l, r = L[a:a + CH], R[a:a + CH]
        p = torch.log_softmax(logits_fn(Ho[l]).float(), -1); q = torch.log_softmax(logits_fn(Hv[r]).float(), -1)
        ep, eq = p.exp(), q.exp()
        out["kl"].append((ep * (p - q)).sum(-1).clamp_min(0)); out["flip"].append((p.argmax(-1) != q.argmax(-1)).float())
        out["dnll"].append(-q.gather(1, gv[r][:, None])[:, 0] + p.gather(1, go[l][:, None])[:, 0])
        out["dent"].append(-(eq * q).sum(-1) + (ep * p).sum(-1)); out["dpmax"].append(eq.max(-1).values - ep.max(-1).values)
        del p, q, ep, eq
    return {k: torch.cat(v) for k, v in out.items()}


def variant_stats(per, left, k, layers):
    """the metrics of one variant over the aligned pairs whose original position < k"""
    import torch
    m = torch.as_tensor(np.asarray(left) < k, device=per["kl"].device)
    if int(m.sum()) < 8:
        return None
    kl = per["kl"][m]; fl = per["flip"][m]; d = per["dnll"][m]; nz = torch.nonzero(fl > 0); n = len(kl)
    s = dict(kl=kl.mean(), kl_q90=torch.quantile(kl, 0.9), kl_late=kl[n // 2:].mean(), flip=fl.mean(), dnll=d.mean(),
             dnll_pos=d.clamp_min(0).mean(), dent=per["dent"][m].mean(), dpmax=per["dpmax"][m].mean(),
             first=torch.tensor(math.log1p(int(nz[0, 0])) / math.log1p(n) if len(nz) else 1.0))
    for i, l in enumerate(layers):
        s["hid%d" % i] = per["hid%d" % l][m].mean()
    s["hid"] = sum(s["hid%d" % i] for i in range(len(layers))) / len(layers)
    return {a: float(b) for a, b in s.items()}


def task_columns(net, fam, per, lefts, K, layers, Ks=KS):
    """fam: [family of variant], per: [pair arrays], lefts: [aligned orig positions] -> {column: value}"""
    out = {}
    for f in sorted(set(fam)):
        out["p47_nvar_" + f] = float(fam.count(f))
    for k in Ks:
        sfx = "_k%d" % k; rows = [(f, variant_stats(p, l, k, layers)) for f, p, l in zip(fam, per, lefts)]
        rows = [(f, s) for f, s in rows if s]
        if not rows:
            continue
        names = list(rows[0][1])
        groups = {"cont": [s for f, s in rows if not f.startswith("null")], "null": [s for f, s in rows if f.startswith("null")]}
        for f in sorted(set(fam)):
            groups[f] = [s for g, s in rows if g == f]
        for g, ss in groups.items():
            for n in names:
                if ss:
                    out["p47_%s_%s%s" % (g, n, sfx)] = float(np.mean([s[n] for s in ss]))
        for n in names:
            if groups["cont"] and groups["null"]:
                out["p47_diff_%s%s" % (n, sfx)] = out["p47_cont_%s%s" % (n, sfx)] - out["p47_null_%s%s" % (n, sfx)]
        H = TM_HEAD[net]; z = lambda key, v: (v - H[key][0]) / H[key][1]
        c = groups["cont"]; nn = groups["null"]
        if c and out["p47_cont_hid%s" % sfx] > 0 and out["p47_cont_kl%s" % sfx] > 0:
            t = 0.5 * (z("v1_hid", math.log(out["p47_cont_hid%s" % sfx])) + z("v1_kl", math.log(out["p47_cont_kl%s" % sfx])))
            out["p47_tmcont%s" % sfx] = t
            if nn and out["p47_null_hid%s" % sfx] > 0 and out["p47_null_kl%s" % sfx] > 0:
                t -= 0.5 * (z("null3_hid", math.log(out["p47_null_hid%s" % sfx])) + z("null3_kl", math.log(out["p47_null_kl%s" % sfx])))
            out["p47_tm%s" % sfx] = t
        if "rename" in fam:
            i = fam.index("rename"); out["p47_cover_rename" + sfx] = float((np.asarray(lefts[i]) < k).sum()) / min(k, K)
    return out


def task_plan(net, tk, problem, P0, gen, profile="v1null"):
    """the sequences of one task: [(family, prompt ids, prefix ids, left, right)], the first = the original"""
    seqs = [("orig", list(P0), list(gen), None, None)]
    for f, t, mp in statement_variants(problem, profile):
        body, l, r = changed_prefix(tk, gen, mp); seqs.append((f, prompt_ids(net, tk, t), body, l, r))
    return seqs


# ======================= server form =======================
def _base_and_last(model):
    base = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    layers = max(((n, m) for n, m in base.named_modules() if n.endswith("layers") and hasattr(m, "__len__")), key=lambda x: len(x[1]))[1]
    return base, layers


def perturb_features(net, model, tokenizer, problem, prefix_ids, Ks=KS, profile="v1null", prompt=None):
    """one new problem on a loaded model (HF, on the GPU): prefix_ids = the network's own generated ids (the first max(Ks) are used);
    tokenizer = tokenizers.Tokenizer of the network; prompt = the original prompt ids (default: the training prompt format)"""
    import torch
    K = min(max(Ks), len(prefix_ids)); gen = list(prefix_ids[:K]); dev = next(model.parameters()).device
    base, blocks = _base_and_last(model); lids = layer_ids(len(blocks)); norm = base.norm; head = model.get_output_embeddings()
    P0 = prompt if prompt is not None else prompt_ids(net, tokenizer, problem)
    plan = task_plan(net, tokenizer, problem, P0, gen, profile)

    def states(P, body):
        box = {}

        def hook(l):
            def f(m, i, o):
                box[l] = (o[0] if isinstance(o, tuple) else o)[0, len(P) - 1:len(P) + len(body)]
            return f
        hs = [blocks[l].register_forward_hook(hook(l)) for l in lids]
        try:
            with torch.inference_mode():
                base(input_ids=torch.tensor([P + body], device=dev), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return box

    def logits_fn(x):
        return head(norm(x.to(torch.bfloat16))).float()
    ref = states(P0, gen); fam, per, lefts = [], [], []
    with torch.inference_mode():
        for f, P, body, l, r in plan[1:]:
            st = states(P, body); d = logit_pairs(ref[lids[-1]], st[lids[-1]], gen, body, l, r, logits_fn)
            for li in lids:
                d["hid%d" % li] = hid_pairs(ref[li], st[li], l, r)
            fam.append(f); per.append(d); lefts.append(l); del st
        return task_columns(net, fam, per, lefts, K, lids, Ks)


# ======================= local engine: layers streamed from the safetensors =======================
class Offload:
    def __init__(self, net, dev="cuda", path=None):
        """path: a local checkpoint folder instead of the hub snapshot of MODEL_ID[net] (tests)"""
        import torch, transformers
        from safetensors import safe_open
        sys.path.insert(0, SOL)
        import server_features as SF
        self.net, self.dev = net, dev
        cfg = SF.model_config(net, path or MODEL_ID[net]); cfg._attn_implementation = "sdpa"
        tc = cfg.get_text_config(); tc._attn_implementation = "sdpa"
        arch = (cfg.architectures or [""])[0]
        cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
        with torch.device("meta"):
            self.model = (cls._from_config(cfg, dtype=torch.bfloat16) if cls is not transformers.AutoModelForCausalLM
                          else cls.from_config(cfg, dtype=torch.bfloat16))
        self.model.eval()
        snap = path or snapshot(net)
        ix = os.path.join(snap, "model.safetensors.index.json")
        wm = json.load(open(ix))["weight_map"] if os.path.exists(ix) else None
        files = sorted(set(wm.values())) if wm else ["model.safetensors"]
        self.fh = {f: safe_open(os.path.join(snap, f), "pt", device="cpu") for f in files}
        self.where = wm or {k: files[0] for k in self.fh[files[0]].keys()}
        self.base, _ = _base_and_last(self.model)
        self.layers = max(((n, m) for n, m in self.base.named_modules() if n.endswith("layers") and hasattr(m, "__len__")),
                          key=lambda x: len(x[1]))[1]
        self.prefix = {id(m): n + "." if n else "" for n, m in self.model.named_modules()}
        sd_keys = set(self.model.state_dict().keys()); miss = [k for k in sd_keys if k not in self.where and "lm_head" not in k]
        if miss:
            raise RuntimeError("weights without a checkpoint key: %s" % miss[:5])
        for m in (self.base.embed_tokens, self.base.norm):
            self.load(m)
        head = self.model.get_output_embeddings()
        if self.prefix[id(head)] + "weight" in self.where:
            self.load(head); self.head = head
        else:                                                    # tied (Qwen3.5)
            self.head = lambda x: x @ self.base.embed_tokens.weight.T
        rot = self.base.rotary_emb
        self.base.rotary_emb = type(rot)(config=tc, device=dev)
        if net == "deepseek":
            sc = float(self.base.rotary_emb.attention_scaling); assert abs(sc - 1.0) < 1e-9, sc
        torch.set_grad_enabled(False)

    def load(self, mod):
        import torch
        pre = self.prefix[id(mod)]; mod.to_empty(device=self.dev)
        for n, t in list(mod.named_parameters()) + list(mod.named_buffers()):
            k = pre + n
            if k not in self.where:
                raise RuntimeError("no checkpoint key " + k)
            t.data.copy_(self.fh[self.where[k]].get_tensor(k).to(self.dev, dtype=t.dtype))

    def capture(self, seq):
        """(hidden states after the embedding, [per-layer (args, kwargs) on the CPU]) with the layers stubbed"""
        import torch
        caps = [None] * len(self.layers); first = {}; memo = {}           # one CPU copy of a mask shared by many layers
        saved = []
        for i, L in enumerate(self.layers):
            def stub(*a, _i=i, **kw):
                x = a[0] if a else kw.pop("hidden_states")
                if _i == 0:
                    first["x"] = x
                caps[_i] = (_tree(a[1:], "cpu", memo), _tree(kw, "cpu", memo)); return x
            saved.append(L.forward); L.forward = stub
        try:
            self.base(input_ids=torch.tensor([seq], device=self.dev), use_cache=False)
        finally:
            for L, f in zip(self.layers, saved):
                L.forward = f
                if "forward" in L.__dict__:
                    del L.__dict__["forward"]
        return first["x"][0].to("cpu").pin_memory(), caps

    def run(self, seqs, on_layer=None):
        """last-layer outputs [T, H] (bf16, CPU) of every sequence; on_layer(li, X) after every layer"""
        import torch
        st = [self.capture(s) for s in seqs]; X = [x for x, _ in st]
        for li, L in enumerate(self.layers):
            self.load(L)
            for s in range(len(seqs)):
                a, kw = st[s][1][li]
                y = L(X[s].to(self.dev, non_blocking=True)[None], *_tree(a, self.dev), **_tree(kw, self.dev))
                y = y[0] if isinstance(y, tuple) else y
                X[s].copy_(y[0])
            L.to("meta")
            if on_layer is not None:
                on_layer(li, X)
        return X

    def logits_fn(self, x):
        return self.head(self.base.norm(x.to(self.dev, torch_bf16()))).float()


def torch_bf16():
    import torch
    return torch.bfloat16


def _tree(x, dev, memo=None):
    import torch
    if isinstance(x, torch.Tensor):
        if memo is None:
            return x.to(dev, non_blocking=True)
        if id(x) not in memo:
            memo[id(x)] = (x, x.to(dev))                    # keep x alive so its id stays unique
        return memo[id(x)][1]
    if isinstance(x, dict):
        return {k: _tree(v, dev, memo) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_tree(v, dev, memo) for v in x)
    return x


# ======================= saved traces =======================
def tasks(net):
    """[(task_id, prompt ids, generated ids)] in the order of the training tables"""
    out = []
    if net == "deepseek":
        idx = json.load(open(os.path.join(X7K, "x7k-meta", "index.json")))
        for r in idx:
            z = np.load(os.path.join(X7K, "x7k-geom", "g%03d.npz" % r["i"])); ro, ids = z["roles"], z["ids"]
            out.append((r["task_id"], ids[ro == 0].tolist(), ids[ro == 1].tolist()))
        return out
    for f in sorted(glob.glob(os.path.join(B, net, "*.npz"))):
        if " (" in os.path.basename(f):                         # duplicate downloads ("<id> (1).npz")
            continue
        z = np.load(f); o, ids = z["origin"], z["token_ids"]
        out.append((os.path.basename(f)[:-4], ids[o == 0].tolist(), ids[o == 1].tolist()))
    return out


def snapshot(net):
    """the local hub snapshot folder of the network (also when the cache has no refs/main)"""
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(MODEL_ID[net], local_files_only=True)
    except Exception:
        hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface"), "hub")
        return sorted(glob.glob(os.path.join(hub, "models--" + MODEL_ID[net].replace("/", "--"), "snapshots", "*")))[-1]


def tokenizer(net):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(snapshot(net), "tokenizer.json"))


def texts():
    return json.load(open(os.path.join(B, "texts.json"), encoding="utf-8"))


# ======================= commands =======================
def verify(net, n=3, K=4096, profile="v1null"):
    import torch
    torch.set_num_threads(4); t0 = time.time(); E = Offload(net); print("loaded meta model + head %.1fs" % (time.time() - t0), flush=True)
    tk = tokenizer(net); T = texts(); TS = tasks(net)[:int(n)]; K = int(K)
    if net == "deepseek":
        aux = np.load(os.path.join(X7K, "x7k-geom-aux", "aux.npz")); g = torch.Generator().manual_seed(12345)
        R = torch.randn(4096, 256, generator=g) / math.sqrt(256)
        gi = {r["task_id"]: r["i"] for r in json.load(open(os.path.join(X7K, "x7k-meta", "index.json")))}
    for tid, P0, gen in TS:
        ours = prompt_ids(net, tk, T[tid])
        print("%s: prompt in our format == saved prompt: %s (%d / %d tokens), generated %d" % (tid[:12], ours == P0, len(ours), len(P0), len(gen)))
    t1 = time.time(); seqs = [P0 + gen[:K] for _, P0, gen in TS]; X = E.run(seqs); t2 = time.time()
    print("forward of %d original sequences (%d tokens): %.1fs" % (len(TS), sum(map(len, seqs)), t2 - t1), flush=True)
    for (tid, P0, gen), x in zip(TS, X):
        h = x.float()
        if net == "deepseek":
            z = np.load(os.path.join(X7K, "x7k-geom", "g%03d.npz" % gi[tid]))
            nrm = z["lay_nrm"][:len(h), 36].astype(np.float32); rel = np.abs(h.norm(dim=1).numpy() - nrm) / nrm
            Z = (h[len(P0):] - torch.from_numpy(aux["mu_ref"])) / torch.from_numpy(aux["sd_ref"]).clamp_min(1e-4)
            pj = (Z @ R).numpy(); ref = z["proj36"][:len(h) - len(P0)].astype(np.float32)
            c = (pj * ref).sum(1) / (np.linalg.norm(pj, axis=1) * np.linalg.norm(ref, axis=1) + 1e-9)
            print("%s |h| vs lay_nrm[36]: rel err median %.4f p99 %.4f max %.4f; proj36 cos median %.5f p01 %.5f min %.5f" %
                  (tid[:12], np.median(rel), np.quantile(rel, 0.99), rel.max(), np.median(c), np.quantile(c, 0.01), c.min()))
        else:
            zz = np.load(os.path.join(B, net, tid + ".npz"))
            ref = torch.from_numpy(zz["final_bits"][:len(h)].view(np.int16)).view(torch.bfloat16).float()
            c = torch.nn.functional.cosine_similarity(h, ref, dim=1).numpy(); rel = ((h - ref).norm(dim=1) / ref.norm(dim=1)).numpy()
            print("%s cos median %.6f p01 %.6f min %.6f (pos %d of %d)  rel err median %.4f p99 %.4f max %.4f" %
                  (tid[:12], np.median(c), np.quantile(c, 0.01), c.min(), int(c.argmin()), len(c), np.median(rel), np.quantile(rel, 0.99), rel.max()))
    plan = task_plan(net, tk, T[TS[0][0]], TS[0][1], TS[0][2][:K], profile)
    print("variants of task 0:", [(f, len(P), len(b)) for f, P, b, _, _ in plan])


def offload_chunk(E, net, tk, items, K, profile="v1null", Ks=KS):
    """items [(problem, prompt ids, generated ids)] -> ([column dicts], [prompt in our format == the given prompt], n seqs, tokens)"""
    import torch
    lids = layer_ids(len(E.layers)); plans = []; seqs = []; own = []
    for problem, P0, gen in items:
        g = list(gen[:K]); pl = task_plan(net, tk, problem, P0, g, profile); plans.append((pl, len(seqs), g))
        seqs += [P + b for _, P, b, _, _ in pl]; own.append(prompt_ids(net, tk, problem) == list(P0))
    per = {}                                                         # (task, variant) -> pair arrays

    def on_layer(li, X):
        if li not in lids:
            return
        for t, (pl, a, g) in enumerate(plans):
            Pr = len(pl[0][1]); Ho = X[a][Pr - 1:Pr + len(g)].to(E.dev)
            for v, (f, P, b, l, r) in enumerate(pl[1:], 1):
                Hv = X[a + v][len(P) - 1:len(P) + len(b)].to(E.dev)
                per.setdefault((t, v), {})["hid%d" % li] = hid_pairs(Ho, Hv, l, r)
    X = E.run(seqs, on_layer=on_layer); res = []
    for t, (pl, a, g) in enumerate(plans):
        Pr = len(pl[0][1]); Ho = X[a][Pr - 1:Pr + len(g)].to(E.dev); fam, pp, lefts = [], [], []
        with torch.inference_mode():
            for v, (f, P, b, l, r) in enumerate(pl[1:], 1):
                Hv = X[a + v][len(P) - 1:len(P) + len(b)].to(E.dev)
                d = logit_pairs(Ho, Hv, g, b, l, r, E.logits_fn); d.update(per.pop((t, v)))
                fam.append(f); pp.append(d); lefts.append(l)
            res.append(task_columns(net, fam, pp, lefts, len(g), lids, Ks))
    return res, own, len(seqs), sum(map(len, seqs))


def run(net, K=4096, chunk=6, profile="v1null"):
    import torch
    torch.set_num_threads(4); K, chunk = int(K), int(chunk)
    out = os.path.join(B, net + "-pert", _sub(profile, K)); os.makedirs(out, exist_ok=True)
    E = Offload(net); tk = tokenizer(net); T = texts(); TS = tasks(net)
    todo = [t for t in TS if not os.path.exists(os.path.join(out, t[0] + ".json"))]
    print("%s: %d tasks, %d to do, K %d, profile %s, layers %s" % (net, len(TS), len(todo), K, profile, layer_ids(len(E.layers))), flush=True)
    for c in range(0, len(todo), chunk):
        t0 = time.time(); part = todo[c:c + chunk]
        res, own, ns, ntok = offload_chunk(E, net, tk, [(T[tid], P0, gen) for tid, P0, gen in part], K, profile, tuple(k for k in KS if k <= K))
        for (tid, P0, gen), f, same in zip(part, res, own):
            f["p47_prompt_same"] = float(same); f["p47_len"] = float(min(K, len(gen)))
            json.dump(f, open(os.path.join(out, tid + ".json"), "w"))
        print("chunk %d/%d: %d tasks, %d seqs, %d tokens, %.1fs -> %.1fs / task" %
              (c // chunk + 1, (len(todo) + chunk - 1) // chunk, len(part), ns, ntok, time.time() - t0, (time.time() - t0) / len(part)), flush=True)


def _sub(profile, K):
    """per-task folder: t (v1null, K <= 2048), t_k4096 (v1null, longer), t_<profile>"""
    s = "t" if profile == "v1null" else "t_" + profile
    return s + ("_k%d" % int(K) if int(K) > 2048 else "")


def table(net, profile="v1null", K=2048):
    import csv
    d = os.path.join(B, net + "-pert"); sub = _sub(profile, K)
    rows = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, sub, "*.json")))}
    cols = sorted({k for r in rows.values() for k in r})
    name = "pert47%s.csv" % sub[1:]
    with open(os.path.join(d, name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + cols)
        for t, r in rows.items():
            w.writerow([t] + [r.get(c, "") for c in cols])
    print("%s: %d tasks x %d columns -> %s" % (net, len(rows), len(cols), name))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"verify": verify, "run": run, "table": table}[a[0]](*a[1:])
