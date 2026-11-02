"""v10-fast: the only thing computed on the server is the teammate's perturbation score (tm2048.py, twirlz-17) on the first K tokens (2048; v12: 512, fast_k.json)
of the model's own sampled reasoning. No feature pipeline, no prefix model, no teacher-forced pass over the whole trace.
Generation: the organizers' settings (sampling, temperature 1.0, top_k 40, top_p 0.95, EOS of the model's config), stopped after K new
tokens (or at EOS: the whole short trace is scored) or at the case's deadline; the prompt is written out as in the training traces.
Qwen3.5's linear-attention layers run on the fla Triton kernels of vendor/ when they agree with transformers' torch fallback."""
import gc, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
PROMPT = {"deepseek": ("<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜>"),
          "skywork": ("<｜begin▁of▁sentence｜><｜User｜>", "<｜Assistant｜><think>\n"),
          "qwen": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n")}
_o = json.load(open(os.path.join(HERE, "olmo_prompt.json"), encoding="utf-8")); PROMPT["olmo"] = (_o["prefix"], _o["suffix"])
EOS = {"deepseek": 151645, "skywork": 151643, "qwen": 248044, "olmo": 100257}
GEN = dict(do_sample=True, temperature=1.0, top_k=40, top_p=0.95)
_FK = json.load(open(os.path.join(HERE, "fast_k.json"))) if os.path.exists(os.path.join(HERE, "fast_k.json")) else {}
K = int(_FK.get("k", 2048))     # v12: 512
GREEDY = bool(_FK.get("greedy"))     # v14: his greedy start, his prompt (chat template), his Transport rules
METHOD = "geometry-fast-14" if GREEDY else "geometry-fast-13" if _FK.get("rule") == "raw" else "geometry-fast-10"
TM_S = 15.0                         # seconds kept after the generation for the score (~10 forward passes of ~2.3k tokens; not measured on the server)


def _log(**k):
    print(json.dumps({"method": METHOD, "stage": "features", **k}), flush=True)


def tok_json(model_id):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(model_id, "tokenizer.json", local_files_only=True)


def model_config(net, model_id):
    """the config as in the training corpus: DeepSeek's YaRN with the legacy attn_factor read as vLLM does (attention_factor 1.0)"""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    if net == "deepseek":
        tc = cfg.get_text_config(); rp = dict(tc.rope_parameters)
        if "attn_factor" in rp and "attention_factor" not in rp:
            rp.pop("attn_factor"); rp["attention_factor"] = 1.0; tc.rope_parameters = rp
    return cfg


def load_model(net, model_id):
    import torch, transformers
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


def _generate(model, net, prompt, deadline, max_new=K):
    """-> (generated ids, incl. the EOS if reached; reached EOS; seconds)"""
    import torch
    from transformers import StoppingCriteriaList
    eos = EOS[net]; t0 = time.monotonic(); ids = torch.tensor([prompt], device="cuda")
    with torch.inference_mode():
        out = model.generate(stopping_criteria=StoppingCriteriaList([_TimeStop(deadline)]), **dict(
            GEN, input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, eos_token_id=eos, pad_token_id=eos, use_cache=True))
    g = out[0, len(prompt):].tolist(); done = eos in g
    g = g[:g.index(eos) + 1] if done else g
    return g, done, time.monotonic() - t0


def tm_greedy(model, tokenizer, model_id, text, deadline, tokens=K, profile="v1null"):
    """v14: the teammate's Transport.measure for one problem (tm/transport.py as it is: prompt_ids = apply_chat_template, greedy start, stop ids =
    generation_config eos + tokenizer eos, body = generated[:-1] if it ended with a stop id, reference / compare / the variants of the profile),
    his score() on the record. Ours: the generation also stops at the deadline, and the loop over the variants checks the deadline.
    -> (score or nan, {"eos", "ylen", "plen", "families", "seconds_gen", "seconds_tm"}); his empty-content score (inf) is returned as is"""
    import torch
    from tm import transport as TR, head
    t0 = time.monotonic(); tr = TR.Transport(model, tokenizer); prompt = TR.prompt_ids(tokenizer, text)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    from transformers import StoppingCriteriaList
    ids = torch.tensor([prompt], device=model.device)
    with torch.inference_mode():
        seq = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=tokens, do_sample=False, pad_token_id=pad, use_cache=True,
                             stopping_criteria=StoppingCriteriaList([_TimeStop(deadline - TM_S)]))
    generated = seq[0, len(prompt):].tolist(); end = next((p + 1 for p, t in enumerate(generated) if t in tr.stops), len(generated)); generated = generated[:end]
    t1 = time.monotonic(); gc.collect(); torch.cuda.empty_cache()
    record = {"eos": bool(generated and generated[-1] in tr.stops), "ylen": len(generated), "plen": len(prompt), "families": []}
    body = generated[:-1] if record["eos"] else generated
    info = {"eos": record["eos"], "ylen": len(generated), "plen": len(prompt), "gen_s": round(t1 - t0, 1)}
    if len(body) < 16:
        return float("nan"), dict(info, why="short")
    with torch.inference_mode():
        ref = tr.reference(prompt, body); body_text = tokenizer.decode(body, skip_special_tokens=False)
        for family, changed, mapping in TR.PROFILES[profile](text):
            if time.monotonic() > deadline:
                return float("nan"), dict(info, why="deadline")
            changed_body = body
            if mapping:
                changed_body = tokenizer(TR.apply_names(body_text, mapping), add_special_tokens=False).input_ids
            m = tr.compare(ref, TR.prompt_ids(tokenizer, changed), changed_body)
            if m:
                record["families"].append({"family": family, **m})
        del ref
    sc = head.score(model_id, record, tr.layers)
    return float(sc), dict(info, families=len(record["families"]), tm_s=round(time.monotonic() - t1, 1))


def extract_greedy(net, model_id, problems, deadline):
    nan = float("nan"); n = len(problems); res = [(nan, {})] * n; t_start = time.monotonic(); model = None
    if deadline - t_start < TM_S + 30:
        _log(net=net, skipped="time", left=round(deadline - t_start)); return res
    try:
        import torch
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = load_model(net, model_id)
        from tm import transport as TR
        fla = fast_qwen(model, TR.prompt_ids(tokenizer, problems[0] if isinstance(problems[0], str) else "")) if net == "qwen" else None
        load_s = round(time.monotonic() - t_start, 1); _log(net=net, load_s=load_s, fast_path=fla)
        for k in range(n):
            end = time.monotonic() + (deadline - time.monotonic()) / (n - k)
            try:
                tmv, info = tm_greedy(model, tokenizer, model_id, problems[k] if isinstance(problems[k], str) else "", end)
            except torch.OutOfMemoryError:
                _log(net=net, failed="cuda_oom"); gc.collect(); torch.cuda.empty_cache(); continue
            except Exception as error:
                _log(net=net, failed=type(error).__name__, error=str(error)[:160]); gc.collect(); torch.cuda.empty_cache(); continue
            info = dict(load_s=load_s, **info, tok_s=round(info["ylen"] / max(info["gen_s"], 1e-6), 1)); res[k] = (tmv, info)
            _log(net=net, tm=None if tmv != tmv else round(tmv, 2), **info)
    except Exception as error:
        _log(net=net, failed=True, error_type=type(error).__name__, error=str(error)[:200])
    finally:
        del model
        try:
            import torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
    return res


def extract(net, model_id, problems, deadline):
    if GREEDY:
        return extract_greedy(net, model_id, problems, deadline)
    return extract_sampled(net, model_id, problems, deadline)


def extract_sampled(net, model_id, problems, deadline):
    """-> per problem (tm or nan, {timings}); the score of the first K generated tokens of the model's own sampled reasoning"""
    nan = float("nan"); n = len(problems); res = [(nan, {})] * n; t_start = time.monotonic()
    if deadline - t_start < TM_S + 30:
        _log(net=net, skipped="time", left=round(deadline - t_start)); return res
    model = None
    try:
        import torch
        from tokenizers import Tokenizer
        import tm2048
        tj = tok_json(model_id); tk = Tokenizer.from_file(tj)
        model = load_model(net, model_id)
        P = [prompt_ids(net, tk, p if isinstance(p, str) else "") for p in problems]
        fla = fast_qwen(model, P[0]) if net == "qwen" else None
        load_s = round(time.monotonic() - t_start, 1); _log(net=net, load_s=load_s, fast_path=fla)
        for k in range(n):                                       # one problem per call on the server; equal parts otherwise
            end = time.monotonic() + (deadline - time.monotonic()) / (n - k)
            try:
                gen, done, gen_s = _generate(model, net, P[k], end - TM_S)
                t1 = time.monotonic(); gc.collect(); torch.cuda.empty_cache()
                tmv, info = tm2048.tm_score(net, model_id, model, tk, problems[k] if isinstance(problems[k], str) else "", P[k], gen,
                                            deadline=end, k=K)
                tm_s = round(time.monotonic() - t1, 1)
            except torch.OutOfMemoryError:
                _log(net=net, failed="cuda_oom"); gc.collect(); torch.cuda.empty_cache(); continue
            except Exception as error:
                _log(net=net, failed=type(error).__name__, error=str(error)[:160]); gc.collect(); torch.cuda.empty_cache(); continue
            tim = dict(load_s=load_s, gen_s=round(gen_s, 1), tok_s=round(len(gen) / max(gen_s, 1e-6), 1), tokens=len(gen), eos=done, tm_s=tm_s,
                       **{a: b for a, b in info.items() if a in ("cont", "null", "why")})
            res[k] = (tmv, tim); _log(net=net, tm2048=None if tmv != tmv else round(tmv, 2), **tim)
    except Exception as error:
        _log(net=net, failed=True, error_type=type(error).__name__, error=str(error)[:200])
    finally:
        del model
        try:
            import torch
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            pass
    return res
