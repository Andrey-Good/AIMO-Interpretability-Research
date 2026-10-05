"""Exact raw-h collector semantics, bounded inference, offline pinned checkpoint.

Only decoder block outputs h (before global final norm) are collected. All
moments use CPU FP32 sequential Welford updates of native FP16 states.
"""
from collections import deque
from collections.abc import Mapping
import hashlib
import json
import time
import torch

MODEL_ID = 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'
REVISION = '6e8885a6ff5c1dc5201574c8fd700323f23c25fa'
TOKENIZER_SHA = '106eab4cb832e00f0c0b78a77e7ee766a948cdfaa61a78bc3dfb70923da2662f'


class Welford:
    def __init__(self, width=147456):
        self.n = 0
        self.mean = torch.zeros(width, dtype=torch.float32)
        self.m2 = torch.zeros(width, dtype=torch.float32)

    def update(self, rows):
        if rows.ndim != 2 or rows.shape[1] != self.mean.numel() or not torch.isfinite(rows).all():
            raise ValueError('invalid native activation rows')
        rows = rows.detach().to(dtype=torch.float32, device='cpu').clone()
        for row in rows:
            self.n += 1
            delta = row - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (row - self.mean)


def render_prompt(tokenizer, question):
    messages = [{'role': 'user', 'content': question}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    template = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    template_ids = template['input_ids'] if isinstance(template, Mapping) else template
    if isinstance(template_ids, torch.Tensor):
        template_ids = template_ids.tolist()
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if encoded['input_ids'] != list(template_ids):
        raise ValueError('chat template IDs differ from rendered tokenization')
    start = rendered.find(question)
    if start < 0 or rendered.find(question, start + 1) >= 0:
        raise ValueError('question is not a unique prompt substring')
    end = start + len(question)
    positions = [i for i, (left, right) in enumerate(encoded['offset_mapping'])
                 if left >= start and right <= end and right > left]
    if not positions:
        raise ValueError('no fully contained question tokens')
    return torch.tensor(encoded['input_ids'], dtype=torch.long), positions


class Capture:
    def __init__(self, model):
        self.blocks = list(model.model.layers)
        if len(self.blocks) != 36 or model.config.hidden_size != 4096:
            raise ValueError('unexpected backbone dimensions')
        self.handles, self.values = [], {}

    def __enter__(self):
        for index, block in enumerate(self.blocks):
            def hook(_module, _inputs, output, index=index):
                value = output[0] if isinstance(output, tuple) else output
                if value.dtype != torch.float16:
                    raise ValueError('native FP16 h required')
                self.values[index] = value.detach()
            self.handles.append(block.register_forward_hook(hook))
        return self

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()

    def take(self):
        values, self.values = self.values, {}
        if set(values) != set(range(36)):
            raise ValueError('incomplete h capture')
        return values


def native_row(values, position):
    return torch.stack([values[layer][0, position].detach().to('cpu') for layer in range(36)]).reshape(1, -1)


def load_offline():
    # Invoked only for supported remote evaluation or a separately approved local test.
    from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast, AutoModelForCausalLM
    kw = dict(revision=REVISION, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(MODEL_ID, **kw)
    if getattr(config, '_commit_hash', None) != REVISION:
        raise ValueError('cached checkpoint revision differs')
    scaling = config.rope_scaling
    required = dict(rope_type='yarn', factor=4.0, original_max_position_embeddings=32768,
                    attn_factor=0.8782488562869419)
    if not isinstance(scaling, dict) or any(scaling.get(k) != v for k, v in required.items()) or 'attention_factor' in scaling:
        raise ValueError('cached RoPE config differs from pinned source')
    effective = dict(scaling)
    effective.pop('attn_factor')
    effective['attention_factor'] = 1.0
    config.rope_scaling = effective
    if config.max_position_embeddings != 131072:
        raise ValueError('unexpected model context')
    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(MODEL_ID, **kw)
    except (OSError, TypeError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kw)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    state = dict(vocab=tokenizer.get_vocab(), special=tokenizer.special_tokens_map, template=tokenizer.chat_template)
    sha = hashlib.sha256(json.dumps(state, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    if sha != TOKENIZER_SHA:
        raise ValueError('tokenizer differs from training collection')
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, config=config, dtype=torch.float16,
                                                device_map='auto', **kw).eval()
    scaling = getattr(model.model.rotary_emb, 'attention_scaling', None)
    if scaling is None or abs(float(scaling) - 1.0) > 1e-12:
        raise ValueError('effective rotary attention scale differs')
    return model, tokenizer


def collect(model, tokenizer, question, deadline, clock=time.monotonic):
    prompt, q_positions = render_prompt(tokenizer, question)
    if len(prompt) > 8192:
        return None, {'stop': 'prompt_limit', 'prompt_tokens': len(prompt)}
    device = model.get_input_embeddings().weight.device
    prompt = prompt[None].to(device)
    close = list(tokenizer('</think>', add_special_tokens=False)['input_ids'])
    if not close or tokenizer.eos_token_id is None:
        raise ValueError('missing close marker or EOS')
    eos = tokenizer.eos_token_id
    phases = [Welford() for _ in range(4)]
    global_moments = Welford()
    chosen, pending = [], deque()
    first_hit, hit_count, stop = None, 0, 'context_limit'

    def commit(frame):
        token, position, h, service = frame
        if service or not tokenizer.decode([token], skip_special_tokens=False).strip():
            return
        global_moments.update(h)
        phases[1 if first_hit is None or position < first_hit else 2].update(h)

    if clock() >= deadline:
        return None, {'stop': 'time_budget', 'generated_tokens': 0}
    with torch.inference_mode(), Capture(model) as capture:
        response = model(input_ids=prompt, attention_mask=torch.ones_like(prompt), use_cache=True, return_dict=True)
        values = capture.take()
        for pos in q_positions:
            phases[0].update(native_row(values, pos))
        del values
        cache, logits = response.past_key_values, response.logits[0, -1]
        for step in range(int(model.config.max_position_embeddings) - prompt.shape[1]):
            if clock() >= deadline:
                stop = 'time_budget'
                break
            if not torch.isfinite(logits).all():
                raise ValueError('nonfinite output logits')
            token = int(logits.argmax().item())
            chosen.append(token)
            response = model(input_ids=torch.tensor([[token]], dtype=torch.long, device=device),
                             past_key_values=cache, use_cache=True, return_dict=True)
            pending.append([token, len(chosen) - 1, native_row(capture.take(), 0), token == eos])
            if len(chosen) >= len(close) and chosen[-len(close):] == close:
                hit_count += 1
                if first_hit is None:
                    first_hit = len(chosen) - len(close)
                for frame in list(pending)[-len(close):]:
                    frame[3] = True
            if len(pending) > len(close) - 1:
                commit(pending.popleft())
            cache, logits = response.past_key_values, response.logits[0, -1]
            if token == eos:
                stop = 'eos'
                break
    info = dict(stop=stop, prompt_tokens=int(prompt.shape[1]), generated_tokens=len(chosen),
                phase_status='confirmed' if hit_count == 1 else 'absent' if hit_count == 0 else 'ambiguous')
    # A censored trace is deliberately never scored with the EOS-trained heads.
    if stop != 'eos':
        return None, info
    while pending:
        commit(pending.popleft())
    if hit_count != 1:
        phases[1], phases[2], phases[3] = Welford(), Welford(), global_moments
    return (list(p.n for p in phases), torch.stack([p.mean for p in phases]).numpy(),
            torch.stack([p.m2 for p in phases]).numpy(), info['prompt_tokens'], len(chosen)), info
