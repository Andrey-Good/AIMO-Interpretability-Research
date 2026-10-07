"""Sequential native collection; synchronous durable Drive commits and hard expiry."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import argparse
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import time
import uuid

from . import _molab_collector as collector
from ._molab_io import DriveUploader, atomic_json, sha256_file, write_shard

BUFFER_LIMIT = 2 * 1024**3
PINNED_MODELS = {
    'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B': '6e8885a6ff5c1dc5201574c8fd700323f23c25fa',
    'Qwen/Qwen3.5-4B': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
    'Skywork/Skywork-OR1-Math-7B': 'fcef970f1d10682f13c182b280146a194ed57d1e',
    'allenai/Olmo-3-7B-Think': 'd97e442d7cc678210054dbcc9b440894d62c89a4',
}
COLLECTION_MODELS = {key: revision for key, revision in PINNED_MODELS.items()
                     if key != 'Qwen/Qwen3.5-4B'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def validate_config(config):
    models = config['models']
    model_ids = [m['model_id'] for m in models]
    if (not 1 <= len(models) <= 3 or len(set(model_ids)) != len(model_ids)
            or any(COLLECTION_MODELS.get(m['model_id']) != m['revision'] for m in models)):
        raise ValueError('A nonempty unique subset of the three approved revisions is required; Qwen is excluded')
    if config.get('variants_enabled') is not False:
        raise ValueError('Variants are outside this session')
    fixed = {'buffer_limit_bytes': BUFFER_LIMIT, 'attention_backend': 'eager',
             'temperature': 1.0, 'top_k': 40, 'top_p': .95,
             'pilot_max_new_tokens': 256, 'main_max_new_tokens': 100_000}
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError('Session settings differ from the approved contract')
    if config.get('chunk_tokens') not in (64, 128) or config.get('stop_reserve_seconds') != 900:
        raise ValueError('Invalid chunk size or completion reserve')
    cases = config['cases']
    if config.get('input_sha256') and (len(cases) != 209 or
            len({c['split_group_id'] for c in cases}) != 205):
        raise ValueError('Approved private input requires 209 originals in 205 groups')
    if len({c['task_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate task IDs')
    for case in cases:
        for key in ('family_id', 'split_group_id', 'source_provenance', 'published_label_records'):
            if key not in case:
                raise ValueError('Missing task provenance')
        if hashlib.sha256(case['original_text'].encode()).hexdigest() != case['original_text_sha256']:
            raise ValueError('Original text hash mismatch')
    ids = config['pilot_task_ids']
    if len(ids) != 2 or len(set(ids)) != 2 or not set(ids) <= {c['task_id'] for c in cases}:
        raise ValueError('Pilot must use the same two originals on every model')


def queue(config, stage):
    """One original per model per round; a single loaded GPU model at a time."""
    if stage not in ('pilot', 'main'):
        raise ValueError('Explicit pilot/main stage required')
    by_id = {c['task_id']: c for c in config['cases']}
    cases = [by_id[i] for i in config['pilot_task_ids']] if stage == 'pilot' else config['cases']
    return [(model, case, index) for index, case in enumerate(cases) for model in config['models']]


def buffer_bytes(root):
    return sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file())


class BufferUsage:
    """One startup inventory, then constant-size known-file deltas per operation."""
    def __init__(self, root):
        self.sizes = {p: p.stat().st_size for p in Path(root).rglob('*') if p.is_file()}
        self.total = sum(self.sizes.values())

    def refresh(self, *paths):
        for path in paths:
            path = Path(path)
            size = path.stat().st_size if path.is_file() else 0
            self.total += size - self.sizes.pop(path, 0)
            if size:
                self.sizes[path] = size

    def json(self, path, value):
        try:
            atomic_json(path, value)
        finally:
            self.refresh(path, path.with_name(path.name + '.partial'))

    def remove(self, *paths):
        for path in paths:
            path.unlink(missing_ok=True)
        self.refresh(*paths)


def upload_paths(path):
    return (path, *(path.with_name(path.name + suffix) for suffix in
                   ('.partial', '.remote-receipt.json', '.remote-receipt.json.partial',
                    '.upload-state.json', '.upload-state.json.partial')))


def shard_paths(path):
    manifest = path.with_name(path.name + '.manifest.json')
    commit = path.with_name(path.name + '.commit.json')
    receipt = path.with_suffix('.json')
    return (*upload_paths(path), *upload_paths(manifest), commit,
            commit.with_name(commit.name + '.partial'), receipt,
            receipt.with_name(receipt.name + '.partial'))


def _remote_bytes(service, file_id, deadline):
    from googleapiclient.http import MediaIoBaseDownload
    output = io.BytesIO()
    download = MediaIoBaseDownload(output, service.files().get_media(fileId=file_id), chunksize=1024**2)
    done = False
    while not done:
        if time.monotonic() >= deadline:
            raise TimeoutError('Remote verification deadline')
        _, done = download.next_chunk(num_retries=0)
        if output.tell() > 64 * 1024**2:
            raise ValueError('Unexpectedly large EOS record')
    return output.getvalue()


def verified_eos(uploader, identity, deadline):
    """Skip only an EOS pointer whose final record and all covering artifacts still verify."""
    invalidated_key = hashlib.sha256(f'{identity}/invalidated.json'.encode()).hexdigest()
    if uploader._lookup(invalidated_key):
        return False  # private invalidation annotation excludes this identity from reuse
    object_key = hashlib.sha256(f'{identity}/eos-complete.json'.encode()).hexdigest()
    found = uploader._lookup(object_key)
    if not found:
        return False
    if len(found) != 1:
        raise ValueError('Ambiguous EOS identity')
    data = _remote_bytes(uploader.service, found[0]['id'], deadline)
    observed = (hashlib.sha256(data).hexdigest() if found[0].get('sha256Checksum')
                else hashlib.md5(data).hexdigest())
    if (found[0].get('sha256Checksum') or found[0].get('md5Checksum')) != observed:
        raise ValueError('EOS pointer checksum mismatch or unavailable content checksum')
    pointer = json.loads(data)
    if pointer['identity_hash'] != identity or pointer['status'] != 'EOS' or not pointer['attempt_complete']:
        raise ValueError('Invalid EOS pointer')
    final = pointer['final_receipt']
    final_data = _remote_bytes(uploader.service, final['remote_id'], deadline)
    if hashlib.sha256(final_data).hexdigest() != final['sha256']:
        raise ValueError('EOS final content mismatch')
    final_record = json.loads(final_data)
    if final_record['identity_hash'] != identity or final_record['status'] != 'EOS' or not final_record['attempt_complete']:
        raise ValueError('Final record is not an identical complete EOS')
    for commit in final_record['commits']:
        for receipt in (commit['shard'], commit['manifest']):
            if time.monotonic() >= deadline:
                raise TimeoutError('EOS shard verification deadline')
            remote = uploader.service.files().get(fileId=receipt['remote_id'],
                fields='id,size,sha256Checksum,md5Checksum', supportsAllDrives=True).execute()
            checksum = remote.get('sha256Checksum') or remote.get('md5Checksum')
            if int(remote.get('size', -1)) != receipt['size'] or checksum != receipt['remote_checksum']:
                raise ValueError('Previously committed EOS artifact no longer verifies')
    return True


def _main_protocol(spec, cache_dir, case, settings, tokenizer):
    """Expected capture metadata from pinned config and native tokenizer, without weights."""
    from types import SimpleNamespace
    from transformers import AutoConfig
    import torch
    import transformers
    config = AutoConfig.from_pretrained(spec['model_id'], revision=spec['revision'],
        cache_dir=str(cache_dir), trust_remote_code=False)
    if getattr(config, '_commit_hash', None) != spec['revision']:
        raise ValueError('Protocol config revision differs from pinned revision')
    text_config = getattr(config, 'text_config', None) or config
    context, context_source = collector._context_cap(SimpleNamespace(config=config),
        SimpleNamespace(config=text_config), settings)
    ids = collector._template_input_ids(tokenizer, case, case['chat_template']).reshape(-1).tolist()
    messages = case.get('messages') or [{'role': 'user', 'content': case['original_text']}]
    versions = {'collector': collector.COLLECTOR_VERSION, 'torch': torch.__version__,
        'transformers': transformers.__version__, 'collector_sha256': sha256_file(Path(collector.__file__)),
        **case['code_versions']}
    common = {'collector_version': collector.COLLECTOR_VERSION,
        'case_identity': collector._case_identity(case, None, tokenizer),
        'model_class': spec['architecture'], 'model_config_type': config.model_type,
        'model_parameter_dtypes': ['bfloat16'], 'code_versions': versions,
        'caller_settings': asdict(settings), 'effective_generation_settings': asdict(settings),
        'original_text': case['original_text'], 'messages': messages,
        'chat_template': case['chat_template'], 'chat_template_name': case['chat_template_name'],
        'chat_template_sha256': hashlib.sha256(case['chat_template'].encode()).hexdigest(),
        'prompt_token_count': len(ids), 'prompt_answer_boundary_position': len(ids),
        'rendered_prompt': tokenizer.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, chat_template=case['chat_template']),
        'backend': 'eager', 'seed': settings.seed, 'selection': 'none',
        'position_policy': 'absolute token indices; native model prepare_inputs_for_generation and native causal masks',
        'stored_vectors': 'input embedding and actual branch additions, never residual sums',
        'resume_policy': 'restart incomplete case with a new attempt_id; no KV state restoration',
        'top20_alignment': 'logit row at token position p predicts p+1; final collected row has no observed next token',
        'roles': 'token_origin: 0=prompt, 1=generated; special tokens are marked separately'}
    return {'schema': common, 'final': {**common, 'prompt_token_ids': ids,
        'model_context_cap': context, 'model_context_cap_source': context_source},
        'layers': int(text_config.num_hidden_layers), 'hidden': int(text_config.hidden_size)}


def _verified_receipt_bytes(uploader, receipt, deadline, *, json_bytes=True):
    if time.monotonic() >= deadline:
        raise TimeoutError('Terminal artifact verification deadline')
    if receipt.get('status') != 'remote_verified' or int(receipt.get('size', -1)) < 1:
        raise ValueError('Unverified terminal artifact receipt')
    remote = uploader.service.files().get(fileId=receipt['remote_id'],
        fields='id,size,sha256Checksum,md5Checksum', supportsAllDrives=True).execute()
    checksum = remote.get('sha256Checksum') or remote.get('md5Checksum')
    if (int(remote.get('size', -1)) != receipt['size'] or not checksum
            or checksum != receipt['remote_checksum']
            or (remote.get('sha256Checksum') and checksum != receipt['sha256'])):
        raise ValueError('Terminal artifact remote checksum/size mismatch')
    if not json_bytes:
        return None
    data = _remote_bytes(uploader.service, receipt['remote_id'], deadline)
    if len(data) != receipt['size'] or hashlib.sha256(data).hexdigest() != receipt['sha256']:
        raise ValueError('Terminal JSON content checksum/size mismatch')
    return json.loads(data)


def _verify_main_final(uploader, receipt, identity, case, settings, input_sha256, deadline, *, protocol):
    record = _verified_receipt_bytes(uploader, receipt, deadline)
    status = record.get('status')
    if any(record.get(key) != value for key, value in protocol['final'].items()):
        raise ValueError('Terminal final capture protocol differs from current pinned input')
    if (record.get('stage') != 'main' or status not in ('EOS', 'MAX_GENERATION_CAP', 'MODEL_CONTEXT_CAP')
            or record.get('identity_hash') != identity or record.get('case') != case
            or record.get('settings') != settings or settings.get('max_new_tokens') != 100_000
            or record.get('input_manifest_sha256') != input_sha256
            or record.get('attempt_complete') is not True or record.get('technical_attempt_complete') is not True
            or record.get('error') is not None
            or record.get('unconsumed_pending_token_id') is not None):
        raise ValueError('Final record is not the exact complete MAIN attempt')
    unhashed_case = dict(case); unhashed_case.pop('case_id', None)
    if digest({'case': unhashed_case, 'settings': settings, 'source': case['code_versions'],
               'input_manifest_sha256': input_sha256}) != identity:
        raise ValueError('Terminal identity does not recompute')
    if (COLLECTION_MODELS.get(case['model_id']) != case['model_revision']
            or case['backend'] != 'eager' or case['dtype'] != 'bfloat16'):
        raise ValueError('Terminal model/backend differs from approved collection')
    prompt = int(record['prompt_token_count']); generated = int(record['generated_tokens_sampled'])
    total = int(record['tokens_written'])
    if prompt < 1 or generated < 0 or total != prompt + generated or total != record['tokens_consumed_and_captured']:
        raise ValueError('Terminal token totals differ')
    if status == 'EOS' and not (record.get('eos_complete') and record.get('main_eligible_completion')):
        raise ValueError('EOS scientific eligibility differs')
    if status == 'MAX_GENERATION_CAP' and generated != 100_000:
        raise ValueError('MAIN generation cap was not reached')
    if status == 'MODEL_CONTEXT_CAP' and (record.get('terminal_detail') == 'prompt_exceeds_model_context_cap'
            or int(record.get('model_context_cap') or 0) != total):
        raise ValueError('MAIN context boundary was not completely captured')
    if status != 'EOS' and (record.get('eos_complete') or record.get('main_eligible_completion')):
        raise ValueError('Capped MAIN attempt was represented as EOS')
    if settings.get('verify_reconstruction') and (not record.get('reconstruction_verification', {}).get('enabled')
            or not record.get('reference_checks')
            or any(v.get('bit_mismatches') != 0 for v in record['reference_checks'].values())):
        raise ValueError('Terminal first-original reconstruction gate differs')
    commits = record['commits']; position = 0; remote_ids = set()
    if not commits or len(commits) != record['chunks_written']:
        raise ValueError('Terminal chunk count differs')
    for index, commit in enumerate(commits):
        if commit.get('status') != 'committed':
            raise ValueError('Incomplete terminal shard commit')
        for artifact in (commit['shard'], commit['manifest']):
            if artifact['remote_id'] in remote_ids:
                raise ValueError('Duplicate terminal artifact')
            remote_ids.add(artifact['remote_id'])
        _verified_receipt_bytes(uploader, commit['shard'], deadline, json_bytes=False)
        manifest = _verified_receipt_bytes(uploader, commit['manifest'], deadline)
        if (manifest.get('identity_hash') != identity or manifest.get('attempt_id') != record['attempt_id']
                or manifest.get('stage') != 'main' or manifest.get('case') != case
                or manifest.get('settings') != settings or manifest.get('input_manifest_sha256') != input_sha256
                or manifest.get('shard') != commit['shard']):
            raise ValueError('Terminal manifest identity/receipt differs')
        schema = manifest['schema']
        if (schema.get('attempt_id') != record['attempt_id']
                or any(schema.get(key) != value for key, value in protocol['schema'].items())):
            raise ValueError('Terminal manifest capture protocol differs from current pinned input')
        count = int(schema['token_count'])
        if (count < 1 or schema['chunk_index'] != index or schema['global_start_position'] != position
                or schema['global_end_position'] != position + count - 1):
            raise ValueError('Terminal coverage is not contiguous')
        shapes = schema['array_shapes']
        required = {'input_embedding_bits', 'attention_addition_bits', 'mlp_addition_bits',
                    'top20_logit_bits', 'top20_token_ids', 'positions', 'token_ids',
                    'special_token_mask', 'token_origin'}
        if (set(shapes) != required or count > settings['chunk_tokens']
                or schema.get('activation_dtype') != 'bfloat16' or schema.get('logit_dtype') != 'bfloat16'
                or schema.get('backend') != 'eager' or schema.get('model_parameter_dtypes') != ['bfloat16']
                or shapes['top20_logit_bits'] != [count, 20] or shapes['top20_token_ids'] != [count, 20]
                or len(shapes['input_embedding_bits']) != 2 or len(shapes['attention_addition_bits']) != 3
                or shapes['attention_addition_bits'] != shapes['mlp_addition_bits']
                or shapes['attention_addition_bits'][1] != protocol['layers']
                or shapes['input_embedding_bits'][1] != protocol['hidden']
                or shapes['attention_addition_bits'][2] != shapes['input_embedding_bits'][1]
                or schema.get('array_dtypes') != {
                    'input_embedding_bits':'uint16','attention_addition_bits':'uint16',
                    'mlp_addition_bits':'uint16','top20_logit_bits':'uint16',
                    'top20_token_ids':'int64','positions':'int64','token_ids':'int64',
                    'special_token_mask':'uint8','token_origin':'uint8'}
                or shapes['special_token_mask'] != [count] or shapes['token_origin'] != [count]):
            raise ValueError('Terminal native capture schema differs')
        if (shapes.get('positions') != [count] or shapes.get('token_ids') != [count]
                or any(not shape or shape[0] != count for shape in shapes.values())):
            raise ValueError('Terminal array token coverage differs')
        position += count
    if position != total:
        raise ValueError('Terminal manifest coverage differs from captured total')
    return status, record


def verified_main_terminal(uploader, identity, deadline, *, case, settings, input_sha256, protocol):
    """Reuse only exact fully verified MAIN terminal attempts; capped status is not EOS."""
    if uploader._lookup(hashlib.sha256(f'{identity}/invalidated.json'.encode()).hexdigest()):
        raise ValueError('Invalidated MAIN identity cannot be reused')
    found = uploader._lookup(hashlib.sha256(f'{identity}/main-terminal.json'.encode()).hexdigest())
    if not found:
        return False
    if len(found) != 1:
        raise ValueError('Ambiguous MAIN terminal identity')
    remote = found[0]
    data = _remote_bytes(uploader.service, remote['id'], deadline)
    checksum = hashlib.sha256(data).hexdigest() if remote.get('sha256Checksum') else hashlib.md5(data).hexdigest()
    if len(data) != int(remote.get('size', -1)) or checksum != (remote.get('sha256Checksum') or remote.get('md5Checksum')):
        raise ValueError('MAIN terminal pointer checksum/size mismatch')
    pointer = json.loads(data)
    if (pointer.get('identity_hash') != identity or pointer.get('stage') != 'main'
            or pointer.get('technical_attempt_complete') is not True):
        raise ValueError('Invalid MAIN terminal pointer')
    status, record = _verify_main_final(uploader, pointer['final_receipt'], identity, case,
                                      settings, input_sha256, deadline, protocol=protocol)
    if pointer.get('attempt_id') != record['attempt_id'] or pointer.get('status') != status:
        raise ValueError('MAIN terminal pointer/final attempt differs')
    return status


def tokenizer_backend_fingerprint(backend):
    """Hash the native encoding/decoding pipeline, including the complete vocabulary."""
    value = json.loads(backend.to_str())
    result = {key: digest(value.get(key)) for key in
              ('model', 'normalizer', 'pre_tokenizer', 'post_processor', 'decoder', 'added_tokens')}
    result['vocabulary'] = digest(backend.get_vocab())
    return result


def load_native_tokenizer(spec, cache_dir):
    """Load the pinned serialized backend without AutoTokenizer class reconstruction."""
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    from transformers.utils.hub import cached_file

    common = dict(revision=spec['revision'], cache_dir=str(cache_dir))
    paths = {name: Path(cached_file(spec['model_id'], name, **common)) for name in
             ('tokenizer.json', 'tokenizer_config.json')}
    for path in paths.values():
        revision = next((p.name for p in path.parents if p.parent.name == 'snapshots'), None)
        if revision != spec['revision']:
            raise ValueError('Tokenizer artifact differs from pinned revision')
    native = Tokenizer.from_file(str(paths['tokenizer.json']))
    config = json.loads(paths['tokenizer_config.json'].read_text())
    # The official config may declare additional serialized AddedTokens (Qwen
    # declares seven audio/tts tokens). Apply only these exact records and IDs.
    from tokenizers import AddedToken
    added_overlay = []
    existing = {item['id']: item for item in json.loads(native.to_str())['added_tokens']}
    for token_id, record in sorted(config.get('added_tokens_decoder', {}).items(), key=lambda pair: int(pair[0])):
        token_id = int(token_id)
        expected_record = {'id': token_id, **record}
        if token_id in existing:
            if existing[token_id] != expected_record:
                raise ValueError('Native tokenizer/config AddedToken properties conflict')
            continue
        if native.token_to_id(record['content']) is not None:
            raise ValueError('Configured AddedToken collides with native vocabulary')
        native.add_tokens([AddedToken(**record)])
        if native.token_to_id(record['content']) != token_id:
            raise ValueError('Configured AddedToken ID differs from declared native ID')
        added_overlay.append(expected_record)
    # This generic public loader retains tokenizer configuration, special tokens,
    # and external chat_template.jinja files while loading tokenizer.json directly.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        spec['model_id'], trust_remote_code=False, **common)
    # The generic constructor can inject an empty postprocessor when the native
    # file has none. Restore that exact native component through tokenizers' API.
    tokenizer.backend_tokenizer.post_processor = native.post_processor
    expected = tokenizer_backend_fingerprint(native)
    actual = tokenizer_backend_fingerprint(tokenizer.backend_tokenizer)
    if actual != expected:
        raise ValueError('Loaded tokenizer encoding/decoding backend differs from pinned tokenizer.json')
    for key in ('bos_token', 'eos_token', 'pad_token', 'unk_token', 'sep_token', 'cls_token', 'mask_token'):
        value = config.get(key)
        if isinstance(value, dict):
            value = value['content']
        if value is not None and str(getattr(tokenizer, key, None)) != value:
            raise ValueError(f'Loaded tokenizer changed configured {key}')
    collector._choose_chat_template(tokenizer, {})  # fail closed if no exact template exists
    tokenizer._molab_native = {
        'loader': 'pinned-json-generic-fast-v1',
        'tokenizer_json_sha256': sha256_file(paths['tokenizer.json']),
        'tokenizer_config_sha256': sha256_file(paths['tokenizer_config.json']),
        'backend_fingerprint': actual,
        'declared_added_token_overlay': added_overlay,
        'native_backend_verified': True,
    }
    return tokenizer


def load_model(spec, cache_dir):
    if COLLECTION_MODELS.get(spec['model_id']) != spec['revision']:
        raise ValueError('Model is outside the approved collection allowlist')
    import torch
    import transformers
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU is required')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Native BF16 GPU required')
    cls = getattr(transformers, spec['architecture'])
    common = dict(revision=spec['revision'], trust_remote_code=False, cache_dir=str(cache_dir))
    tokenizer = load_native_tokenizer(spec, cache_dir)
    model = cls.from_pretrained(spec['model_id'], **common, dtype='auto',
                               attn_implementation='eager', device_map={'': 0})
    if getattr(model.config, '_commit_hash', None) != spec['revision']:
        raise ValueError('Loaded model revision differs from pinned revision')
    # Some tokenizer classes discard _commit_hash from init_kwargs. Verify the
    # cached config's actual snapshot path as well as any exposed commit hash.
    from transformers.utils.hub import cached_file
    tokenizer_config = Path(cached_file(spec['model_id'], 'tokenizer_config.json',
        revision=spec['revision'], cache_dir=str(cache_dir), local_files_only=True))
    snapshot_revision = next((p.name for p in tokenizer_config.parents
                              if p.parent.name == 'snapshots'), None)
    token_revision = tokenizer.init_kwargs.get('_commit_hash')
    if snapshot_revision != spec['revision'] or token_revision not in (None, spec['revision']):
        raise ValueError('Loaded tokenizer revision differs from pinned revision')
    dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
    if dtypes != {torch.bfloat16} or getattr(model, 'is_quantized', False):
        raise TypeError(f'Expected native BF16 parameters, observed {dtypes}')
    model.eval()
    model._molab_runtime = {'tokenizer': tokenizer._molab_native}
    if spec['model_id'] == 'Qwen/Qwen3.5-4B':
        import importlib
        module = importlib.import_module(type(model).__module__)
        model._molab_runtime['linear_attention_backend'] = (
            'fast_kernels' if getattr(module, 'is_fast_path_available', False) else 'torch_fallback')
    return model, tokenizer


def unload_model(model, tokenizer):
    del model, tokenizer
    gc.collect()
    import torch
    torch.cuda.empty_cache()


def _activation_bound(model, chunk_tokens):
    core = collector._core_model(model)
    hidden = int(core.config.hidden_size)
    layers = len(core.layers)
    # Records, stacks, forward-frame copies, npz and transfer buffers coexist.
    # Eight native chunks deliberately overbound collector CPU copies and disk.
    return 8 * chunk_tokens * ((1 + 2 * layers) * hidden * 2 + 512) + 32 * 1024**2


def _prepared_case(config, spec, original, ordinal, stage, source_hashes, tokenizer, runtime):
    settings = collector.CollectorSettings(seed=config.get('base_seed', 0),
        max_new_tokens=config[f'{stage}_max_new_tokens'], chunk_tokens=config['chunk_tokens'],
        prefill_chunk_tokens=config['chunk_tokens'], verify_reconstruction=stage == 'pilot' or ordinal < 2)
    template, template_name = collector._choose_chat_template(tokenizer, original)
    case = dict(original, model_id=spec['model_id'], model_revision=spec['revision'],
        tokenizer_id=spec['model_id'], tokenizer_revision=spec['revision'],
        backend='eager', dtype='bfloat16', is_original=True, original_index=ordinal,
        original_verification_ordinal=ordinal, code_versions=source_hashes,
        chat_template=template, chat_template_name=template_name,
        label_protocol_status='UNVERIFIED')
    case['runtime_backends'] = runtime
    case['settings_hash'] = collector.settings_hash(settings, chat_template=template,
                                                  chat_template_name=template_name)
    identity = digest({'case': case, 'settings': asdict(settings), 'source': source_hashes,
                       'input_manifest_sha256': config.get('input_sha256')})
    case['case_id'] = identity
    return case, settings, identity


def run_session(config, service, folder_id, root, stage, deadline_monotonic,
                stop_requested=None, *, loader=load_model, collect=collector.collect_case,
                uploader_factory=DriveUploader, eos_checker=verified_eos,
                unload=unload_model, memory_estimator=_activation_bound,
                tokenizer_loader=load_native_tokenizer, terminal_checker=verified_main_terminal,
                protocol_loader=_main_protocol):
    """Run one explicit stage. Failures stop the queue; capped traces remain diagnostic."""
    validate_config(config)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    activation_root = root / 'buffer'
    activation_root.mkdir(exist_ok=True)
    usage = BufferUsage(activation_root)
    cache_dir = root.parent / 'hf-pinned-cache'  # deliberately outside the activation budget
    uploader = uploader_factory(service, folder_id, BUFFER_LIMIT)
    started = time.monotonic()
    deadline_monotonic = stage_deadline(stage, deadline_monotonic, started)
    soft_deadline = deadline_monotonic - 900
    status = {'phase': 'preparing', 'stage': stage, 'collected_cases': 0,
              'uploaded_cases': 0, 'eos_cases': 0, 'skipped_verified_eos': 0,
              'buffer_limit_bytes': BUFFER_LIMIT, 'history': [], 'started_generation': False,
              'technical_main_cases': 0, 'skipped_verified_main_terminal': 0,
              'verified_main_terminal_counts': {'EOS': 0, 'MAX_GENERATION_CAP': 0, 'MODEL_CONTEXT_CAP': 0}}
    total_tokens = 0
    model = tokenizer = loaded_id = None
    current_dir = current_case = None
    source_hashes = {p.name: sha256_file(p) for p in
                     (Path(__file__), Path(collector.__file__), Path(__file__).with_name('_molab_io.py'))}

    def stopped():
        return bool((stop_requested and stop_requested()) or time.monotonic() >= soft_deadline)

    def update(phase, *, resident=0, pending=0):
        status['phase'] = phase
        size = usage.total + resident
        if size > BUFFER_LIMIT:
            raise RuntimeError('Total activation buffer exceeds 2 GiB; stopping queue')
        elapsed = time.monotonic() - started
        status['history'].append({'elapsed_seconds': elapsed,
            'tokens_per_second': total_tokens / max(elapsed, 1e-9),
            'buffer_bytes': size, 'pending_upload_bytes': pending})
        # Journal history has a finite bound; the latest actual observation is retained.
        status['history'] = status['history'][-4096:]
        atomic_json(root / 'status.json', status)

    def final_upload(path, case_key):
        try:
            receipt = uploader.upload(path, case_key=case_key, deadline=deadline_monotonic)
        finally:
            usage.refresh(*upload_paths(path))
        usage.json(path.with_name(path.name + '.verified.json'), receipt)
        usage.remove(*upload_paths(path))
        return receipt

    try:
        update('preparing')
        for spec, original, ordinal in queue(config, stage):
            if stopped():
                update('stopped_deadline_or_request')
                return status
            if stage == 'main':
                pre_tokenizer = tokenizer if loaded_id == spec['model_id'] else tokenizer_loader(spec, cache_dir)
                pre_case, pre_settings, prepared_identity = _prepared_case(config, spec, original, ordinal,
                    stage, source_hashes, pre_tokenizer, {'tokenizer': pre_tokenizer._molab_native})
                pre_protocol = protocol_loader(spec, cache_dir, pre_case, pre_settings, pre_tokenizer)
                terminal = terminal_checker(uploader, prepared_identity, deadline_monotonic,
                    case=pre_case, settings=asdict(pre_settings), input_sha256=config.get('input_sha256'),
                    protocol=pre_protocol)
                if terminal:
                    status['skipped_verified_main_terminal'] += 1
                    status['technical_main_cases'] += 1
                    status['verified_main_terminal_counts'][terminal] += 1
                    if terminal == 'EOS':
                        status['skipped_verified_eos'] += 1
                    update('skipped_verified_main_terminal')
                    continue
            if loaded_id != spec['model_id']:
                if model is not None:
                    old_model, old_tokenizer = model, tokenizer
                    model = tokenizer = None
                    unload(old_model, old_tokenizer)
                    del old_model, old_tokenizer
                update('loading_model')
                model, tokenizer = loader(spec, cache_dir)
                loaded_id = spec['model_id']
            if stopped():
                update('stopped_deadline_or_request')
                return status
            case, settings, identity = _prepared_case(config, spec, original, ordinal, stage,
                source_hashes, tokenizer, getattr(model, '_molab_runtime', {}))
            if stage == 'main' and identity != prepared_identity:
                raise ValueError('Tokenizer preflight identity differs from loaded model identity')
            if stage == 'pilot' and eos_checker(uploader, identity, deadline_monotonic):
                status['skipped_verified_eos'] += 1
                update('skipped_verified_eos')
                continue
            estimate = memory_estimator(model, settings.chunk_tokens)
            if usage.total + estimate > BUFFER_LIMIT:
                raise RuntimeError('Activation chunk cannot fit the total 2 GiB budget')
            attempt = str(uuid.uuid4())
            case_key = f'{identity}/{attempt}'
            current_dir = activation_root / identity / attempt
            current_dir.mkdir(parents=True)
            current_case = {'identity_hash': identity, 'attempt_id': attempt, 'stage': stage,
                'case': case, 'settings': asdict(settings), 'resume_policy': 'new_attempt_full_prompt',
                'input_manifest_sha256': config.get('input_sha256')}
            usage.json(current_dir / 'attempt.json', current_case)
            final_upload(current_dir / 'attempt.json', case_key)
            commits = []
            captured_tokens = 0
            commit_journal = current_dir / 'case-commits.jsonl'

            def sink(arrays, schema):
                nonlocal total_tokens, captured_tokens
                count = int(schema['token_count'])
                start, end = int(schema['global_start_position']), int(schema['global_end_position'])
                positions = arrays['positions']
                if (int(schema['chunk_index']) != len(commits) or count <= 0
                        or start != captured_tokens or end != start + count - 1
                        or positions.shape != (count,)
                        or any(int(position) != start + i for i, position in enumerate(positions))):
                    raise ValueError('Chunk indexes/positions do not form complete contiguous coverage')
                raw_size = sum(array.nbytes for array in arrays.values())
                schema_size = len(json.dumps(schema, ensure_ascii=False).encode())
                resident = 4 * raw_size + 4 * schema_size + 32 * 1024**2
                update('uploading_chunk', resident=resident, pending=raw_size)
                path = current_dir / f"chunk-{int(schema['chunk_index']):06d}.npz"
                paths = shard_paths(path)
                try:
                    receipt = write_shard(current_dir, int(schema['chunk_index']), arrays, schema)
                finally:
                    usage.refresh(*paths)
                update('uploading_chunk', resident=3 * raw_size + schema_size,
                       pending=path.stat().st_size)
                try:
                    commit = uploader.commit_shard(path, case_key=case_key,
                        manifest={**current_case, 'schema': schema}, deadline=deadline_monotonic)
                finally:
                    usage.refresh(*paths)
                if path.exists() or commit.get('status') != 'committed':
                    raise RuntimeError('Sink returned without durable shard and covering manifest')
                # Append/fsync once, before deleting any per-chunk journals. The
                # verified covering manifest is remote; durable local commits
                # are retained in one linear-size per-case journal and final record.
                with commit_journal.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(commit, sort_keys=True, allow_nan=False) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                usage.refresh(commit_journal)
                commits.append(commit)
                usage.remove(*paths)
                captured_tokens += count
                total_tokens += count
                update('generating')

            status['started_generation'] = True
            update('generating')
            result = collect(model, tokenizer, case, settings, sink,
                stop_requested=stopped, deadline_monotonic=soft_deadline, attempt_id=attempt)
            if result.status == 'EOS' and (not result.metadata.get('attempt_complete')
                    or int(result.metadata.get('chunks_written', -1)) != len(commits)
                    or int(result.metadata.get('tokens_written', -1)) != captured_tokens
                    or int(result.metadata.get('tokens_consumed_and_captured', -1)) != captured_tokens
                    or (int(result.metadata.get('prompt_token_count', -1))
                        + int(result.metadata.get('generated_tokens_sampled', -1))) != captured_tokens
                    or result.metadata.get('unconsumed_pending_token_id') is not None):
                raise ValueError('EOS metadata differs from durably committed complete token coverage')
            final_record = {**current_case, **result.metadata, 'identity_hash': identity,
                'attempt_id': attempt, 'status': result.status, 'commits': commits,
                'eos_complete': result.status == 'EOS' and bool(result.metadata.get('attempt_complete')),
                'main_eligible_completion': stage == 'main' and result.status == 'EOS'
                    and bool(result.metadata.get('attempt_complete')),
                'capped_diagnostic': result.status in ('MAX_GENERATION_CAP', 'MODEL_CONTEXT_CAP'),
                'technical_attempt_complete': stage == 'main'
                    and result.status in ('EOS', 'MAX_GENERATION_CAP', 'MODEL_CONTEXT_CAP')
                    and bool(result.metadata.get('attempt_complete'))}
            usage.json(current_dir / 'case-final.json', final_record)
            status['collected_cases'] += 1
            final_receipt = final_upload(current_dir / 'case-final.json', case_key)
            status['uploaded_cases'] += 1
            if final_record['eos_complete']:
                pointer = {'identity_hash': identity, 'attempt_id': attempt, 'status': 'EOS',
                           'attempt_complete': True, 'final_receipt': final_receipt}
                pointer_path = current_dir / 'eos-complete.json'
                usage.json(pointer_path, pointer)
                final_upload(pointer_path, identity)
                status['eos_cases'] += 1
            if stage == 'main' and result.status in ('EOS', 'MAX_GENERATION_CAP', 'MODEL_CONTEXT_CAP'):
                terminal, checked_record = _verify_main_final(uploader, final_receipt, identity,
                    case, asdict(settings), config.get('input_sha256'), deadline_monotonic, protocol=pre_protocol)
                pointer = {'identity_hash': identity, 'attempt_id': attempt, 'stage': 'main',
                    'status': terminal, 'technical_attempt_complete': True, 'final_receipt': final_receipt}
                pointer_path = current_dir / 'main-terminal.json'
                usage.json(pointer_path, pointer)
                final_upload(pointer_path, identity)
                status['technical_main_cases'] += 1
                status['verified_main_terminal_counts'][terminal] += 1
            update('case_uploaded')
            if result.status not in ('EOS', 'MAX_GENERATION_CAP', 'MODEL_CONTEXT_CAP'):
                status['terminal_status'] = result.status
                update('stopped_case_failure')
                return status
        update('pilot_finished_requires_review' if stage == 'pilot' else 'main_queue_finished')
        return status
    except Exception as exc:
        failure = {**(current_case or {}), 'status': 'SESSION_FAILURE',
                   'error_type': type(exc).__name__, 'error': str(exc)[:2000]}
        failure_dir = current_dir or activation_root / ('session-failure-' + str(uuid.uuid4()))
        failure_path = failure_dir / ('failure-' + str(uuid.uuid4()) + '.json')
        usage.json(failure_path, failure)
        try:
            final_upload(failure_path, f"failure/{failure.get('attempt_id', failure_path.stem)}")
        except Exception:
            pass  # failure bytes are retained; no good manifests are overwritten
        status['terminal_status'] = 'SESSION_FAILURE'
        status['error_type'] = type(exc).__name__
        status['error'] = str(exc)[:2000]
        status['phase'] = 'stopped_session_failure'
        atomic_json(root / 'status.json', status)
        raise
    finally:
        if model is not None:
            unload(model, tokenizer)


def earliest_session_deadline():
    """Linux monotonic deadline from the earliest container/kernel process start."""
    hz = os.sysconf('SC_CLK_TCK')
    def start(pid):
        # comm may contain spaces/parentheses; fields after the final ')' start at field 3.
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(fields[19]) / hz
    return min(start(1), start(os.getpid())) + 12 * 3600


def stage_deadline(stage, container_deadline, now=None):
    now = time.monotonic() if now is None else now
    if stage not in ('pilot', 'main'):
        raise ValueError('Explicit pilot/main stage required')
    return min(container_deadline, now + 7200) if stage == 'pilot' else container_deadline


def bounded_session_deadline(requested, policy, container_deadline, now=None):
    """Bound each sandbox independently; successive sessions have no global expiry."""
    if policy != 'per_sandbox_12h':
        raise ValueError('Explicit per-sandbox lifecycle policy required')
    now = time.monotonic() if now is None else now
    deadline = min(requested, container_deadline)
    if deadline <= now:
        raise ValueError('Sandbox lifecycle budget has expired')
    return deadline


def process_info(pid):
    """Linux PID identity; zombies have finished even while their parent has not reaped."""
    try:
        fields = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {'pid': int(pid), 'state': fields[0], 'parent_pid': int(fields[1]),
            'start_ticks': int(fields[19])}


def process_alive(pid, start_ticks):
    info = process_info(pid)
    return bool(info and info['start_ticks'] == int(start_ticks) and info['state'] not in ('Z', 'X'))


def reap_owned(pid, start_ticks=None):
    """Never wait for another parent's process, and never block on a live child."""
    try:
        descriptor = os.pidfd_open(int(pid))
    except ProcessLookupError:
        return
    try:
        info = process_info(pid)
        if (info and info['parent_pid'] == os.getpid() and
                (start_ticks is None or info['start_ticks'] == int(start_ticks))):
            try:
                os.waitid(os.P_PIDFD, descriptor, os.WEXITED | os.WNOHANG)
            except ChildProcessError:
                pass
    finally:
        os.close(descriptor)


def signal_identified(pid, start_ticks, sig):
    """Signal through a pidfd so a PID reuse cannot target another process."""
    try:
        descriptor = os.pidfd_open(int(pid))
    except ProcessLookupError:
        return False
    try:
        if not process_alive(pid, start_ticks):
            return False
        try:
            signal.pidfd_send_signal(descriptor, sig)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(descriptor)


def launch_readiness(root):
    """Retire finished notebook children/watchdogs before reusing the stage root."""
    state_path = Path(root) / 'launch-state.json'
    if not state_path.exists():
        return
    old = json.loads(state_path.read_text())
    info = process_info(old['pid'])
    expected = old.get('worker_start_ticks')
    # Legacy states have no identity: do not authorize killing or replacing a
    # live process on the basis of their bare PID. Zombies can still be reaped.
    if info and info['state'] not in ('Z', 'X') and (expected is None or
            info['start_ticks'] == int(expected)):
        raise RuntimeError('A live collection worker already exists; launch blocked')
    reap_owned(old['pid'], expected)
    watch_pid = old.get('watchdog_pid')
    watch_start = old.get('watchdog_start_ticks')
    if watch_pid is None:
        return
    watch = process_info(watch_pid)
    if watch_start is None and watch and watch['state'] not in ('Z', 'X'):
        # Upgrade an earlier launch only when this notebook owns the exact
        # runner watchdog command. A bare legacy PID never authorizes a signal.
        command = Path(f'/proc/{watch_pid}/cmdline').read_bytes().split(b'\0')
        expected_args = [(b'--pid', str(old['pid']).encode()),
                         (b'--root', str(Path(root)).encode())]
        valid = (watch['parent_pid'] == os.getpid() and b'research._molab_runner' in command
                 and b'--watchdog' in command and all(
                     key in command and command[command.index(key) + 1] == value
                     for key, value in expected_args))
        current = process_info(watch_pid)
        if not valid or not current or current['start_ticks'] != watch['start_ticks']:
            raise RuntimeError('Legacy watchdog identity unavailable; retire it before another launch')
        watch_start = watch['start_ticks']
    if watch_start is not None and process_alive(watch_pid, watch_start):
        signal_identified(watch_pid, watch_start, signal.SIGTERM)
        until = time.monotonic() + 3
        while process_alive(watch_pid, watch_start) and time.monotonic() < until:
            time.sleep(.05)
        if process_alive(watch_pid, watch_start):
            raise RuntimeError('Prior watchdog has not exited; launch blocked')
    reap_owned(watch_pid, watch_start)


def _watchdog(args):
    root = Path(args.root)
    def active():
        if not process_alive(args.pid, args.start_ticks):
            return False
        state_path = root / 'launch-state.json'
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get('launch_id') != args.launch_id:
                return False
        return True

    while time.monotonic() < args.deadline:
        if not active():
            return
        if time.monotonic() >= args.deadline - 900:
            (root / 'STOP').touch()
        time.sleep(min(1, max(.01, args.deadline - time.monotonic())))
    if not active():
        return
    if not signal_identified(args.pid, args.start_ticks, signal.SIGKILL):
        return
    failure = {'status': 'HARD_SESSION_TIMEOUT', 'worker_pid': args.pid,
               'worker_start_ticks': args.start_ticks, 'launch_id': args.launch_id,
               'deadline_monotonic': args.deadline}
    atomic_json(root / ('watchdog-failure-' + str(uuid.uuid4()) + '.json'), failure)
    status_path = root / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    status.update(phase='hard_session_timeout', terminal_status='HARD_SESSION_TIMEOUT')
    atomic_json(status_path, status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--config-sha256')
    parser.add_argument('--folder-id')
    parser.add_argument('--root', required=True)
    parser.add_argument('--stage', choices=('pilot', 'main'))
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--watchdog', action='store_true')
    parser.add_argument('--pid', type=int)
    parser.add_argument('--start-ticks', type=int)
    parser.add_argument('--launch-id')
    args = parser.parse_args()
    if not args.config or not args.config_sha256:
        parser.error('Worker and watchdog require an exact reviewed config SHA256')
    payload = Path(args.config).read_bytes()
    if hashlib.sha256(payload).hexdigest() != args.config_sha256:
        raise ValueError('Private config differs from the exact reviewed artifact')
    config = json.loads(payload)
    args.deadline = bounded_session_deadline(args.deadline, config['session_budget_policy'],
                                            earliest_session_deadline())
    if args.watchdog:
        if args.pid is None or args.start_ticks is None or not args.launch_id:
            parser.error('Watchdog requires PID, start-ticks and launch-id')
        _watchdog(args)
        return
    if not args.config or not args.folder_id or not args.stage:
        parser.error('Worker requires config, folder-id and explicit stage')
    if config.get('input_sha256'):
        source = Path(config['input_source_path']).read_bytes()
        if hashlib.sha256(source).hexdigest() != config['input_sha256']:
            raise ValueError('Private input source differs from the reviewed manifest SHA256')
        tasks = json.loads(source)['tasks']
        if [(t['task_id'], t['original_text']) for t in tasks] != [
                (c['task_id'], c['original_text']) for c in config['cases']]:
            raise ValueError('Configured original tasks differ from the reviewed input source')
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (root / 'worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if time.monotonic() >= args.deadline - 900:
        atomic_json(root / 'status.json', {'phase': 'session_budget_exhausted',
            'collected_cases': 0, 'uploaded_cases': 0, 'buffer_limit_bytes': BUFFER_LIMIT,
            'history': [], 'started_generation': False})
        return
    from gdrive_fsspec import GoogleDriveFileSystem
    fs = GoogleDriveFileSystem(token='cache', use_listings_cache=False, skip_instance_cache=True,
                              auth_kwargs={'use_local_webserver': False})
    run_session(config, fs.service, args.folder_id, root, args.stage, args.deadline,
                stop_requested=lambda: (root / 'STOP').exists())


if __name__ == '__main__':
    main()
