"""Compare pinned native tokenizers and wrapped prompts on CPU; never load weights."""
from pathlib import Path
import argparse
import json
import sys
from unittest.mock import patch
from collections.abc import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import _molab_runner as runner


def main():
    from tokenizers import Tokenizer, AddedToken, decoders
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    from transformers.utils.hub import cached_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--private-config')
    parser.add_argument('--output')
    args = parser.parse_args()
    config = json.loads(Path(args.private_config).read_text()) if args.private_config else None
    cases = config['cases'] if config else [{'original_text': 'Find x: x + 1 = 2.\nОбъясни ответ.'}]
    samples = ['a b\nc', '  x  = 2\n\n', 'Привет, мир!\n',
               r'x^2 + \frac{a}{b} = 1', '<|im_start|>user\na b\n<|im_end|>',
               '<｜begin▁of▁sentence｜>a b<｜end▁of▁sentence｜>']
    rows = []
    for model_id, revision in runner.PINNED_MODELS.items():
        spec = {'model_id': model_id, 'revision': revision}
        native_path = cached_file(model_id, 'tokenizer.json', revision=revision, cache_dir=args.cache_dir)
        native = Tokenizer.from_file(native_path)
        config_path = cached_file(model_id, 'tokenizer_config.json', revision=revision, cache_dir=args.cache_dir)
        native_config = json.loads(Path(config_path).read_text())
        raw_native_records = {item['id']: item for item in json.loads(native.to_str())['added_tokens']}
        for token_id, record in sorted(native_config.get('added_tokens_decoder', {}).items(), key=lambda p: int(p[0])):
            if int(token_id) not in raw_native_records:
                native.add_tokens([AddedToken(**record)])
                assert native.token_to_id(record['content']) == int(token_id)
        expected_records = {item['id']: item for item in json.loads(native.to_str())['added_tokens']}
        for token_id, record in native_config.get('added_tokens_decoder', {}).items():
            assert expected_records[int(token_id)] == {'id': int(token_id), **record}
        fixed = runner.load_native_tokenizer(spec, args.cache_dir)
        auto = AutoTokenizer.from_pretrained(model_id, revision=revision,
                                            cache_dir=args.cache_dir, trust_remote_code=False)
        expected = runner.tokenizer_backend_fingerprint(native)
        actual_auto = runner.tokenizer_backend_fingerprint(auto.backend_tokenizer)
        assert runner.tokenizer_backend_fingerprint(fixed.backend_tokenizer) == expected
        auto_sample_mismatches = []
        for i, text in enumerate(samples):
            ids = native.encode(text, add_special_tokens=False).ids
            assert fixed.encode(text, add_special_tokens=False) == ids
            assert fixed.decode(ids, skip_special_tokens=False) == native.decode(ids, skip_special_tokens=False)
            if auto.encode(text, add_special_tokens=False) != ids:
                auto_sample_mismatches.append(i)
        prompt_mismatches = 0
        auto_render_mismatches = 0
        native_normalized_originals = 0
        template_hashes = set()
        for case in cases:
            text = case['original_text']
            original_ids = native.encode(text, add_special_tokens=False).ids
            assert fixed.encode(text, add_special_tokens=False) == original_ids
            native_decoded = native.decode(original_ids, skip_special_tokens=False)
            assert fixed.decode(original_ids, skip_special_tokens=False) == native_decoded
            native_normalized_originals += native_decoded != text
            messages = case.get('messages', [{'role': 'user', 'content': case['original_text']}])
            template, _ = runner.collector._choose_chat_template(fixed, case)
            template_hashes.add(__import__('hashlib').sha256(template.encode()).hexdigest())
            rendered = fixed.apply_chat_template(messages, chat_template=template,
                                                 tokenize=False, add_generation_prompt=True)
            expected_ids = native.encode(rendered, add_special_tokens=False).ids
            fixed_encoded = fixed.apply_chat_template(messages, chat_template=template,
                                                      tokenize=True, add_generation_prompt=True)
            fixed_ids = fixed_encoded['input_ids'] if isinstance(fixed_encoded, Mapping) else fixed_encoded
            assert fixed_ids == expected_ids
            # Exercise the unchanged collector's actual tensor-returning prompt path.
            assert runner.collector._template_input_ids(fixed, case, template).tolist()[0] == expected_ids
            auto_template, _ = runner.collector._choose_chat_template(auto, case)
            auto_render = auto.apply_chat_template(messages, chat_template=auto_template,
                                                  tokenize=False, add_generation_prompt=True)
            auto_render_mismatches += auto_render != rendered
            auto_encoded = auto.apply_chat_template(messages, chat_template=auto_template,
                                                    tokenize=True, add_generation_prompt=True)
            auto_ids = auto_encoded['input_ids'] if isinstance(auto_encoded, Mapping) else auto_encoded
            prompt_mismatches += auto_ids != expected_ids
        assert runner.tokenizer_backend_fingerprint(fixed.backend_tokenizer) == expected
        # A backend drift must prevent collection, even when the public loader succeeds.
        corrupt = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_file(native_path),
                                         eos_token=fixed.eos_token, chat_template=fixed.chat_template)
        corrupt.backend_tokenizer.decoder = decoders.Metaspace()
        with patch('transformers.PreTrainedTokenizerFast.from_pretrained', return_value=corrupt):
            try:
                runner.load_native_tokenizer(spec, args.cache_dir)
            except ValueError as exc:
                assert 'backend differs' in str(exc)
            else:
                raise AssertionError('Backend corruption was not rejected')
        row = {'model_id': model_id, 'revision': revision,
               'auto_class': type(auto).__name__,
               'auto_component_mismatch': [k for k in expected if expected[k] != actual_auto[k]],
               'auto_sample_token_mismatches': len(auto_sample_mismatches),
               'auto_prompt_token_mismatches': prompt_mismatches,
               'auto_rendered_prompt_mismatches': auto_render_mismatches,
               'checked_prompts': len(cases), 'checked_synthetics': len(samples),
               'checked_standalone_originals': len(cases),
               'native_normalized_originals': native_normalized_originals,
               'chat_template_sha256': sorted(template_hashes),
               'fixed_native_id_and_decode_mismatches': 0,
               'backend_drift_rejected': True, 'eos_token_id': fixed.eos_token_id,
               'pad_token_id': fixed.pad_token_id, 'proof': fixed._molab_native}
        rows.append(row)
        print(json.dumps(row, sort_keys=True))
    result = {'status': 'passed', 'unit': 'prompt encoding and native tokenizer backend on CPU',
              'models': rows, 'weights_loaded': False, 'generation_run': False}
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
