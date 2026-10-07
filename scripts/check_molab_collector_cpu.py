"""CPU-only random-model collector checks; never downloads model weights."""
from pathlib import Path
import json
import os
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import transformers
from research import _molab_collector as collector
from research._molab_io import native_bits


class TinyTokenizer:
    name_or_path = 'tiny-local-tokenizer'
    chat_template = '{% for message in messages %}{{message.content}}{% endfor %}'
    eos_token_id = 2
    all_special_ids = [0, 2]

    def __init__(self, length=71):
        self.ids = torch.tensor([[1 + (i % 50) for i in range(length)]])

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['chat_template'] == self.chat_template
        assert kwargs['add_generation_prompt']
        if not kwargs['tokenize']:
            return ''.join(message['content'] for message in messages)
        return self.ids.clone()


def case_for(name):
    return dict(task_id='test-original', model_id=name, model_revision='tiny-random',
                tokenizer_id='tiny-local-tokenizer', tokenizer_revision='fixture-v1',
                settings_hash='fixture-settings', original_text='test prompt',
                family_id='test-family', split_group_id='test-group',
                source_provenance=[{'source_id': 'synthetic'}],
                published_label_records=None,
                label_protocol_status='not_verified_for_collection_protocol',
                is_original=True, original_verification_ordinal=0)


def tiny_models():
    common = dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=256,
                  eos_token_id=2, pad_token_id=0, attention_dropout=0.0)
    for name in ['Qwen3', 'Qwen2', 'Olmo3']:
        config_class = getattr(transformers, name + 'Config', None)
        model_class = getattr(transformers, name + 'ForCausalLM', None)
        if config_class is None or model_class is None:
            raise RuntimeError('Required CPU architecture unavailable: ' + name)
        config = config_class(**common, head_dim=8)
        config._attn_implementation = 'eager'
        yield name, model_class(config).eval()
    config_class = getattr(transformers, 'Qwen3_5Config', None)
    model_class = getattr(transformers, 'Qwen3_5ForConditionalGeneration', None)
    if config_class is None or model_class is None:
        print('SKIP Qwen3.5: architecture is absent in installed Transformers', flush=True)
        return
    text = dict(common, num_hidden_layers=4, head_dim=8,
                layer_types=['linear_attention'] * 3 + ['full_attention'],
                linear_conv_kernel_dim=4, linear_key_head_dim=8,
                linear_value_head_dim=8, linear_num_key_heads=2,
                linear_num_value_heads=4, partial_rotary_factor=1.0,
                rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0,
                                 'mrope_section': [1, 1, 2]})
    vision = dict(depth=1, hidden_size=32, intermediate_size=64,
                  num_heads=4, out_hidden_size=32, patch_size=2,
                  spatial_merge_size=2, temporal_patch_size=2)
    config = config_class(text_config=text, vision_config=vision)
    config.text_config._attn_implementation = 'eager'
    config._attn_implementation = 'eager'
    yield 'Qwen3.5', model_class(config).eval()


def from_bits(bits, dtype):
    return torch.from_numpy(np.ascontiguousarray(bits)).view(getattr(torch, dtype))


def capture_run(model, name, *, sampled, length=71, cap=3, context_cap=256,
                stop_requested=None, deadline=None):
    tokenizer = TinyTokenizer(length)
    settings = collector.CollectorSettings(max_new_tokens=cap, chunk_tokens=64,
        prefill_chunk_tokens=64, model_context_cap=context_cap,
        verify_reconstruction=True)
    chunks, inputs, logits, references = [], [], [], []
    core = collector._core_model(model)
    handles = [model.register_forward_pre_hook(
        lambda _m, _a, kw: inputs.append(kw['input_ids'].detach().cpu().clone()), with_kwargs=True),
        model.register_forward_hook(
            lambda _m, _a, output: logits.append(output.logits.detach().cpu().clone())),
        core.norm.register_forward_pre_hook(
            lambda _m, a, kw: references.append(collector._input_tensor(a, kw, 'test norm').detach().cpu().clone()),
            with_kwargs=True)]
    old_sampler = collector._sample_token
    iterator = iter(sampled)
    collector._sample_token = lambda *_args: next(iterator)
    try:
        result = collector.collect_case(model, tokenizer, case_for(name), settings,
            lambda arrays, schema: chunks.append((arrays, schema)),
            stop_requested=stop_requested, deadline_monotonic=deadline, attempt_id='cpu-test')
    finally:
        collector._sample_token = old_sampler
        for handle in handles:
            handle.remove()
    return result, chunks, inputs, logits, references, tokenizer


def check_trace(model, name, sampled, expected_status):
    result, chunks, inputs, logits, refs, tokenizer = capture_run(model, name, sampled=sampled)
    assert result.status == expected_status, result.metadata
    assert result.metadata['attempt_complete'], result.metadata
    arrays = {key: np.concatenate([a[key] for a, _s in chunks], axis=0) for key in chunks[0][0]}
    total = 71 + len(sampled)
    assert result.tokens_captured == total
    assert np.array_equal(arrays['positions'], np.arange(total))
    assert np.array_equal(arrays['token_ids'], np.concatenate([tokenizer.ids.numpy()[0], sampled]))
    assert np.array_equal(arrays['token_origin'], [0] * 71 + [1] * len(sampled))
    assert [x.shape[1] for x in inputs] == [64, 7] + [1] * len(sampled)
    assert np.array_equal(torch.cat(inputs, dim=1).numpy()[0], arrays['token_ids'])
    assert all(a['positions'].shape[0] <= 64 for a, _s in chunks)
    schema = chunks[0][1]
    dtype = schema['activation_dtype']
    expected_integer = np.uint32 if dtype == 'float32' else np.uint16
    for key in ['input_embedding_bits', 'attention_addition_bits', 'mlp_addition_bits']:
        assert arrays[key].dtype == expected_integer
    hidden = from_bits(arrays['input_embedding_bits'], dtype)
    for layer in range(arrays['attention_addition_bits'].shape[1]):
        hidden = hidden + from_bits(arrays['attention_addition_bits'][:, layer], dtype)
        hidden = hidden + from_bits(arrays['mlp_addition_bits'][:, layer], dtype)
    reconstructed, _ = native_bits(hidden)
    expected_ref, _ = native_bits(torch.cat(refs, dim=1)[0])
    assert np.array_equal(reconstructed, expected_ref), (name, 'stored native reconstruction')
    native_logits = torch.cat(logits, dim=1)[0]
    top_values, top_ids = torch.topk(native_logits, 20, dim=-1)
    top_bits, _ = native_bits(top_values)
    assert np.array_equal(arrays['top20_token_ids'], top_ids.numpy())
    assert np.array_equal(arrays['top20_logit_bits'], top_bits)
    assert result.metadata['prompt_answer_boundary_position'] == 71
    checks = result.metadata['reference_checks']
    assert checks['embedding_plus_all_additions_matches_final_norm_preinput']['comparisons'] == len(inputs)
    assert all(c['bit_mismatches'] == 0 for c in checks.values())
    # Independent unchunked full-sequence reference checks the KV/absolute-position
    # alignment. Numerical kernels can round differently for different batch sizes.
    ids = torch.tensor([arrays['token_ids'].tolist()], dtype=torch.long)
    with torch.inference_mode():
        full = model(**collector._forward_kwargs(model, ids, 0, total, None,
                    collector._is_qwen35(model, collector._core_model(model)))).logits[0]
    assert torch.allclose(native_logits, full, atol=2e-5, rtol=2e-4), (
        name, 'chunked cache differs from full sequence', float((native_logits - full).abs().max()))
    if expected_status == 'EOS':
        assert arrays['token_ids'][-1] == 2 and arrays['special_token_mask'][-1] == 1
    return total


def check_failures(model, name):
    result, chunks, *_ = capture_run(model, name, sampled=[], stop_requested=lambda: True)
    assert result.status == 'STOP_REQUESTED' and result.tokens_captured == 0 and not chunks
    result, chunks, *_ = capture_run(model, name, sampled=[], deadline=time.monotonic() - 1)
    assert result.status == 'SESSION_DEADLINE' and result.tokens_captured == 0 and not chunks
    result, chunks, *_ = capture_run(model, name, sampled=[], context_cap=70)
    assert result.status == 'MODEL_CONTEXT_CAP' and not result.metadata['attempt_complete'] and not chunks
    result, chunks, *_ = capture_run(model, name, sampled=[], context_cap=71)
    assert result.status == 'MODEL_CONTEXT_CAP' and result.tokens_captured == 71
    norm = collector._core_model(model).norm
    sabotage = norm.register_forward_pre_hook(
        lambda _m, args, kwargs: ((args[0] + 1,) + args[1:], kwargs) if args else
        (args, {**kwargs, 'hidden_states': kwargs['hidden_states'] + 1}), with_kwargs=True)
    try:
        result, chunks, *_ = capture_run(model, name, sampled=[])
        assert result.status == 'REFERENCE_MISMATCH' and not result.metadata['attempt_complete'], result.metadata
        assert not chunks
    finally:
        sabotage.remove()
    weight = model.get_input_embeddings().weight
    saved = weight[1].detach().clone()
    with torch.no_grad():
        weight[1].fill_(float('nan'))
    try:
        result, chunks, *_ = capture_run(model, name, sampled=[])
        assert result.status == 'ERROR' and 'Nonfinite' in result.metadata['error']['message']
        assert not chunks
    finally:
        with torch.no_grad():
            weight[1].copy_(saved)
    assert not model.training


def main():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for dtype in [torch.bfloat16, torch.float16, torch.float32]:
        value = torch.tensor([0.0, -0.0, 1.125, -2.5], dtype=dtype)
        bits, actual_dtype = native_bits(value)
        integer = torch.uint32 if dtype == torch.float32 else torch.uint16
        assert np.array_equal(bits, value.view(integer).numpy())
        assert torch.equal(from_bits(bits, actual_dtype).view(integer), value.view(integer))
    models_checked = []
    for name, model in tiny_models():
        count_cap = check_trace(model, name, [3, 4, 5], 'MAX_GENERATION_CAP')
        count_eos = check_trace(model, name, [2], 'EOS')
        check_failures(model, name)
        models_checked.append(name)
        print(json.dumps({'architecture': name, 'passed': True, 'cap_tokens': count_cap,
                          'eos_tokens': count_eos, 'native_reconstruction': True}), flush=True)
    assert len(models_checked) >= 3
    print('PASS collector: native bits, actual branch additions, every-token top20, prompt/chunk/KV positions, EOS/cap consumption, reconstruction mismatch, finite failure, stop/deadline/context statuses', flush=True)


if __name__ == '__main__':
    main()
