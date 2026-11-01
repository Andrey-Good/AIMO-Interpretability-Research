"""Raw features of new problems on the Codabench server: the reasoning is generated as in the training corpus, the last decoder block's
output (before the final norm) of every token is taken, and featpipe.py computes the feature tables from it.

Generation (the organizers' settings, the same as the training traces): sampling, temperature 1.0, top_k 40, top_p 0.95, up to 100 000
new tokens, stop at the EOS of the model's config.json (Qwen: <|endoftext|>, which follows <|im_end|> in the training traces). The prompt
is written out exactly as in the training traces (checked against their prompt token ids: Olmo 40/40, DeepSeek 60/60, Skywork and
Qwen 30/30 against the chat template). The states come from one teacher-forced pass over prompt + generated tokens (the EOS
included, as in the traces), hooked at the last decoder block; the logits for the tables from the model's own final norm and head.
Time: the whole prediction run has 3600 s for every group; a group gets the remaining time divided by the networks not seen yet,
minus RESERVE seconds for the feature scripts. A problem whose reasoning does not reach EOS in time gets no features (answer False).
After the generation every step is bounded by the run's deadline (01.11, after a Small Track run failed without logs): the
teacher-forced passes stop POST seconds before it, the feature inputs and scripts are cut at it; a batch that runs out of GPU memory
(the GPU is shared on the server) loses only its own problems."""
import gc, json, os, shutil, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = {"deepseek": ("<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜>"),
          "skywork": ("<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜><think>\n"),
          "qwen": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n")}
_o = json.load(open(os.path.join(HERE, "olmo_prompt.json"), encoding="utf-8")); PROMPT["olmo"] = (_o["prefix"], _o["suffix"])
EOS = {"deepseek": 151645, "skywork": 151643, "qwen": 248044, "olmo": 100257}
GEN = dict(do_sample=True, temperature=1.0, top_k=40, top_p=0.95)
MAX_NEW = 100000
RESERVE = 180.0                     # seconds per group kept for the forward pass and the feature scripts
POST = 150.0                        # no new teacher-forced pass later than this before the run's deadline
BATCH = 16                          # problems generated together (decoding is memory-bound: a bigger batch costs little time)
NETS = ("deepseek", "qwen", "olmo", "skywork")
_seen = set()


def _log(**k):
    print(json.dumps({"method": "geometry-final-41", "stage": "features", **k}), flush=True)


def tok_json(model_id):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(model_id, "tokenizer.json", local_files_only=True)


def model_config(net, model_id):
    """the config as in the training corpus: DeepSeek's YaRN with the legacy attn_factor read as vLLM does
    (attn_factor x (1 + 0.1 ln 4) = 1.0 -> attention_factor 1.0, as the x7k collector)"""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    if net == "deepseek":
        tc = cfg.get_text_config(); rp = dict(tc.rope_parameters)
        if "attn_factor" in rp and "attention_factor" not in rp:
            rp.pop("attn_factor"); rp["attention_factor"] = 1.0; tc.rope_parameters = rp
    return cfg


def load_model(net, model_id):
    """Qwen3.5: the checkpoint's own class (its weights are model.language_model.*), the others: AutoModelForCausalLM"""
    import torch, transformers
    cfg = model_config(net, model_id); arch = (cfg.architectures or [""])[0]
    cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(model_id, config=cfg, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    if net == "deepseek":
        sc = float(_decoder(model)[0].rotary_emb.attention_scaling)
        assert abs(sc - 1.0) < 1e-9, "attention scaling %s" % sc
    return model


def kv_bytes_per_token(model):
    """bf16 key + value bytes per token of the layers whose cache grows with the sequence (full attention only: Olmo-3's sliding
    window and Qwen3.5's linear attention keep a bounded state)"""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    types = getattr(cfg, "layer_types", None); n = sum(t == "full_attention" for t in types) if types else cfg.num_hidden_layers
    return 2 * 2 * max(1, n) * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) * (
        getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)


def prompt_ids(net, tk, problem):
    a, b = PROMPT[net]
    return tk.encode(a + problem + b, add_special_tokens=False).ids


def _decoder(model):
    base = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    layers = max(((n, m) for n, m in base.named_modules() if n.endswith("layers") and hasattr(m, "__len__")), key=lambda x: len(x[1]))[1]
    return base, layers[-1]


class _TimeStop:
    def __init__(self, deadline):
        self.deadline = deadline

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        return torch.full((input_ids.shape[0],), time.monotonic() >= self.deadline, dtype=torch.bool, device=input_ids.device)


def _generate(model, net, prompts, deadline, kv_bytes):
    """left-padded batch sampling -> [(generated ids incl. EOS) or None if no EOS in time]"""
    import torch
    from transformers import StoppingCriteriaList
    eos = EOS[net]; L = max(len(p) for p in prompts); B = len(prompts)
    ids = torch.full((B, L), eos, dtype=torch.long); att = torch.zeros((B, L), dtype=torch.long)
    for r, p in enumerate(prompts):
        ids[r, L - len(p):] = torch.tensor(p); att[r, L - len(p):] = 1
    free = torch.cuda.mem_get_info()[0]; max_new = int(max(256, min(MAX_NEW, 0.6 * free / max(1, B * kv_bytes) - L)))
    with torch.inference_mode():
        out = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=max_new, eos_token_id=eos, pad_token_id=eos,
                             stopping_criteria=StoppingCriteriaList([_TimeStop(deadline)]), **GEN)
    res = []
    for r in range(B):
        g = out[r, L:].tolist()
        res.append(g[:g.index(eos) + 1] if eos in g else None)
    _log(net=net, batch=B, max_new=max_new, done=sum(x is not None for x in res), longest=max((len(x) for x in res if x), default=0))
    return res


def _states(model, layer, seq):
    """bf16 bits [T, H] of the last decoder block's output for every token of seq (one teacher-forced pass, no head)"""
    import torch
    box = {}
    h = layer.register_forward_hook(lambda m, i, o: box.__setitem__("x", (o[0] if isinstance(o, tuple) else o).detach()))
    try:
        base, _ = _decoder(model)
        with torch.inference_mode():
            base(input_ids=torch.tensor([seq], device="cuda"), use_cache=False)
    finally:
        h.remove()
    x = box["x"][0].to(torch.bfloat16).contiguous()
    return x.view(torch.int16).cpu().numpy().view(np.uint16)


def extract(net, model_id, problems, columns, deadline):
    """-> ({column: values over the problems, nan where missing}, [True where the problem's features were computed])"""
    n = len(problems); raw = {c: np.full(n, np.nan) for c in columns}; ok = [False] * n
    _seen.add(net); left = max(1, len(NETS) - len(_seen) + 1); now = time.monotonic()
    share = (deadline - now) / left; gen_deadline = now + share - RESERVE
    if gen_deadline - now < 60:
        _log(net=net, skipped="time", share=round(share)); return raw, ok
    model = None; work = tempfile.mkdtemp(prefix="geomfeat_")
    try:
        import torch
        from tokenizers import Tokenizer
        import featpipe
        tj = tok_json(model_id); tk = Tokenizer.from_file(tj)
        model = load_model(net, model_id)
        kv = kv_bytes_per_token(model)
        P = [prompt_ids(net, tk, p if isinstance(p, str) else "") for p in problems]; gens = [None] * n
        order = sorted(range(n), key=lambda k: len(P[k]))
        chunks = [order[a:a + BATCH] for a in range(0, n, BATCH)]
        for c, ch in enumerate(chunks):                         # the batches share the group's generation time
            dl = time.monotonic() + (gen_deadline - time.monotonic()) / (len(chunks) - c)
            try:
                for k, g in zip(ch, _generate(model, net, [P[k] for k in ch], dl, kv)):
                    gens[k] = g
            except torch.OutOfMemoryError:
                _log(net=net, batch_failed="cuda_oom", batch=len(ch)); gc.collect(); torch.cuda.empty_cache()
        _, layer = _decoder(model); traces, where = [], []
        for k in range(n):
            if gens[k] is None:
                continue
            if time.monotonic() > deadline - POST:
                _log(net=net, states_skipped=sum(g is not None for g in gens[k:])); break
            seq = P[k] + gens[k]
            traces.append(dict(task_id="p%03d" % k, problem=problems[k], ids=np.array(seq, np.int32),
                               origin=np.r_[np.zeros(len(P[k]), np.uint8), np.ones(len(gens[k]), np.uint8)], bits=_states(model, layer, seq),
                               generated_text=tk.decode(gens[k], skip_special_tokens=False)))
            where.append(k)
        if not traces:
            return raw, ok
        base, _ = _decoder(model); norm = base.norm; head = model.get_output_embeddings()

        def logits_fn(x):
            with torch.inference_mode():
                return head(norm(x.to(torch.bfloat16))).float()
        r = featpipe.features(net, traces, columns, os.path.join(HERE, "corpus", net), tj, logits_fn, work, jobs=32, device="cuda",
                              deadline=deadline - 30, log=_log)
        for j, k in enumerate(where):
            for c in columns:
                raw[c][k] = r[c][j]
            ok[k] = True
        _log(net=net, problems=n, with_features=sum(ok))
    except Exception as error:
        _log(net=net, failed=True, error_type=type(error).__name__, error=str(error)[:200])
    finally:
        del model
        try:
            import torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
        shutil.rmtree(work, ignore_errors=True)
    return raw, ok
