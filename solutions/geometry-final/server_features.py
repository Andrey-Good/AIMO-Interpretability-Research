"""Raw features of new problems on the Codabench server: the reasoning is generated as in the training corpus, the last decoder block's
output (before the final norm) of every token is taken, and featpipe.py computes the feature tables from it.

Generation (the organizers' settings, the same as the training traces): sampling, temperature 1.0, top_k 40, top_p 0.95, up to 100 000
new tokens, stop at the EOS of the model's config.json (Qwen: <|endoftext|>, which follows <|im_end|> in the training traces). The prompt
is written out exactly as in the training traces (checked against their prompt token ids: Olmo 40/40, DeepSeek 60/60, Skywork and
Qwen 30/30 against the chat template). The states come from one teacher-forced pass over prompt + generated tokens (the EOS
included, as in the traces), hooked at the last decoder block; the logits for the tables from the model's own final norm and head.
Time (v3, 01.11: the server calls every case alone in a fresh process, so the run's clock is kept by solution.py): each problem of a
call gets an equal part of the call's deadline; its generation stops POST seconds before the end of that part. A reasoning that
reached EOS gets the full model's features; one that did not is cut to the longest prefix length K of the prefix models (exp 46) it
reached, and gets that model's features (corpus references of the cut traces); shorter than every K -> no features (answer False).
Speed: DeepSeek / Olmo / Skywork sample with prompt lookup (candidates copied from the text so far, every token still sampled from
the model's own distribution, so the output distribution is unchanged; plain sampling if it fails); Qwen3.5's linear-attention layers
run on the fla Triton kernels of vendor/ (fla-core 0.6.0) when they agree with transformers' torch fallback on the problem's prompt."""
import gc, json, os, shutil, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
PROMPT = {"deepseek": ("<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜>"),
          "skywork": ("<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜><think>\n"),
          "qwen": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n")}
_o = json.load(open(os.path.join(HERE, "olmo_prompt.json"), encoding="utf-8")); PROMPT["olmo"] = (_o["prefix"], _o["suffix"])
EOS = {"deepseek": 151645, "skywork": 151643, "qwen": 248044, "olmo": 100257}
GEN = dict(do_sample=True, temperature=1.0, top_k=40, top_p=0.95)
MAX_NEW = 100000
POST = 25.0                         # seconds kept after a problem's generation for its teacher-forced pass and feature scripts
TM_S = 20.0                         # v9: seconds kept (before POST) for the teammate's score on the first 2048 generated tokens (tm2048.py)
LOOKUP = 0                          # prompt lookup off: on the server (v3, 01.11) it was slower than plain sampling (Skywork 35-50 vs 68 tok/s, DeepSeek 34-37), and Olmo's sliding-window cache cannot be rolled back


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
    # quiet stderr (v4 log of 02.11): the fla notice (Qwen3.5's layers are patched later by fast_qwen), DeepSeek's attn_factor notice
    # (model_config replaces the key) and the weight-loading bars
    transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
    cfg = model_config(net, model_id); arch = (cfg.architectures or [""])[0]
    cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(model_id, config=cfg, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    if net == "deepseek":
        sc = float(_decoder(model)[0].rotary_emb.attention_scaling)
        assert abs(sc - 1.0) < 1e-9, "attention scaling %s" % sc
    return model


def fast_qwen(model, ids):
    """Qwen3.5's gated delta rule on the fla Triton kernels instead of the torch fallback; kept only if the last-token logits of a
    forward over the prompt agree (max |diff| < 5% of max |logit|) and a greedy 8-token decode gives >= 6 of the same tokens"""
    import torch
    t0 = time.monotonic()
    try:
        if VENDOR not in sys.path:
            sys.path.append(VENDOR)
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as chunk, fused_recurrent_gated_delta_rule as rec
    except Exception as error:
        return "import %s" % type(error).__name__
    mods = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule") and hasattr(m, "recurrent_gated_delta_rule")]
    old = [(m.chunk_gated_delta_rule, m.recurrent_gated_delta_rule) for m in mods]

    def run():
        x = torch.tensor([ids[:256]], device="cuda")
        with torch.inference_mode():
            lg = model(input_ids=x).logits[0, -1].float()
            g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=8, do_sample=False,
                               pad_token_id=EOS["qwen"])[0, x.shape[1]:].tolist()
        return lg, g
    try:
        ref = run()
        for m in mods:
            m.chunk_gated_delta_rule, m.recurrent_gated_delta_rule = chunk, rec
        new = run()
        diff = float((new[0] - ref[0]).abs().max() / ref[0].abs().max()); same = sum(a == b for a, b in zip(new[1], ref[1]))
        if diff < 0.05 and same >= 6:
            return "fla layers %d diff %.4f same %d/8 %.0fs" % (len(mods), diff, same, time.monotonic() - t0)
        why = "mismatch diff %.4f same %d/8" % (diff, same)
    except Exception as error:
        why = "error %s %s" % (type(error).__name__, str(error)[:120])
    for m, (c, r) in zip(mods, old):
        m.chunk_gated_delta_rule, m.recurrent_gated_delta_rule = c, r
    return why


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


def _generate(model, net, prompt, deadline, max_new=MAX_NEW):
    """one problem -> (generated ids, incl. the EOS if reached, cut there; reached EOS)"""
    import torch
    from transformers import StoppingCriteriaList
    eos = EOS[net]; t0 = time.monotonic(); ids = torch.tensor([prompt], device="cuda")
    kw = dict(GEN, input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, eos_token_id=eos, pad_token_id=eos,
              use_cache=True)                            # Olmo's generation config turns the cache off; prompt lookup needs it
    mode = "plain"
    with torch.inference_mode():
        if net != "qwen" and LOOKUP:
            try:
                out = model.generate(stopping_criteria=StoppingCriteriaList([_TimeStop(deadline)]), prompt_lookup_num_tokens=LOOKUP, **kw)
                mode = "lookup"
            except Exception as error:
                _log(net=net, lookup_failed=type(error).__name__, error=str(error)[:160]); gc.collect(); torch.cuda.empty_cache()
        if mode == "plain":
            out = model.generate(stopping_criteria=StoppingCriteriaList([_TimeStop(deadline)]), **kw)
    g = out[0, len(prompt):].tolist(); done = eos in g
    g = g[:g.index(eos) + 1] if done else g
    dt = time.monotonic() - t0
    _log(net=net, mode=mode, tokens=len(g), eos=done, seconds=round(dt, 1), tok_s=round(len(g) / max(dt, 1e-6), 1))
    return g, done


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


def extract(net, model_id, problems, variants, deadline, tm_k=0):
    """variants: {"full": (columns, corpus dir), K: (columns, corpus dir) for the prefix models} ->
    per problem (the variant its features were computed for, or None; {column: value}). tm_k > 0 (v9): the teammate's perturbation score on
    the first tm_k generated tokens is computed right after the generation, on the loaded model, and returned as the extra entry "_tm2048"
    (nan when it failed), also for a problem without features"""
    n = len(problems); res = [(None, {})] * n; t_start = time.monotonic()
    if deadline - t_start < POST + 30:
        _log(net=net, skipped="time", left=round(deadline - t_start)); return res
    ks = sorted(k for k in variants if k != "full")
    if not variants:
        return res
    max_new = MAX_NEW if "full" in variants else max(ks)         # prefix models only (v8): no need to generate beyond the longest K
    model = None; work = tempfile.mkdtemp(prefix="geomfeat_")
    try:
        import torch
        from tokenizers import Tokenizer
        import featpipe
        tj = tok_json(model_id); tk = Tokenizer.from_file(tj)
        model = load_model(net, model_id)
        P = [prompt_ids(net, tk, p if isinstance(p, str) else "") for p in problems]
        if net == "qwen":
            _log(net=net, fast_path=fast_qwen(model, P[0]))
        _log(net=net, loaded_s=round(time.monotonic() - t_start, 1), prefix_ks=ks)
        _, layer = _decoder(model); base, _ = _decoder(model); norm = base.norm; head = model.get_output_embeddings()

        def logits_fn(x):
            with torch.inference_mode():
                return head(norm(x.to(torch.bfloat16))).float()
        for k in range(n):                                       # one problem per call on the server; equal parts otherwise
            end = time.monotonic() + (deadline - time.monotonic()) / (n - k)
            try:
                gen, done = _generate(model, net, P[k], end - POST - (TM_S if tm_k else 0.0), max_new)
            except torch.OutOfMemoryError:
                _log(net=net, failed="cuda_oom"); gc.collect(); torch.cuda.empty_cache(); continue
            t_gen = time.monotonic(); extra = {}
            if tm_k:
                try:
                    import tm2048
                    gc.collect(); torch.cuda.empty_cache()
                    tmv, info = tm2048.tm_score(net, model_id, model, tk, problems[k] if isinstance(problems[k], str) else "", P[k], gen,
                                                deadline=end - POST, k=tm_k)
                    extra = {"_tm2048": tmv}; _log(net=net, tm2048=None if tmv != tmv else round(tmv, 2), **info)
                except Exception as error:
                    extra = {"_tm2048": float("nan")}; _log(net=net, tm2048_failed=type(error).__name__, error=str(error)[:160])
                    gc.collect(); torch.cuda.empty_cache()
            if done and "full" in variants:
                var = "full"
            else:                   # the longest K reached; a reasoning that ended before every K: the smallest K, whole (as in training)
                var = max([K for K in ks if len(gen) >= K], default=min(ks) if (done and ks) else None)
            if var is None:
                res[k] = (None, extra); _log(net=net, no_variant=len(gen)); continue
            body = gen if var == "full" else gen[:var]
            seq = P[k] + body; columns, corpus = variants[var]
            trace = dict(task_id="p%03d" % k, problem=problems[k], ids=np.array(seq, np.int32),
                         origin=np.r_[np.zeros(len(P[k]), np.uint8), np.ones(len(body), np.uint8)], bits=_states(model, layer, seq),
                         generated_text=tk.decode(body, skip_special_tokens=False))
            r = featpipe.features(net, [trace], columns, corpus, tj, logits_fn, os.path.join(work, "p%03d" % k), jobs=32, device="cuda",
                                  deadline=deadline - 10, log=_log)
            res[k] = (var, {c: r[c][0] for c in columns} | extra)
            _log(net=net, variant=var, features_s=round(time.monotonic() - t_gen, 1))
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
    return res
