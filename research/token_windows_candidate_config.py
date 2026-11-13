"""Pure configuration/provenance preparation for a future reviewed stage.

This module DOES NOT make hidden/lr/weight_decay configurable in the accepted
token_windows_predictor.fit. That initial implementation only consumes name,width.
No training driver is implemented or authorized here. A future predictor must use
the complete validated config in its model/optimizer and bind the same fingerprint
in receipt and checkpoint before a newly reviewed stage can run.
"""
from __future__ import annotations
import hashlib
import json
import math

SCHEMA_VERSION = 'token-window-candidate-v2-preparation'
BASE_CONFIGS = {
    'length_metadata': {'name': 'length_metadata', 'width': None},
    'output_windows_32': {'name': 'output_windows_32', 'width': 32},
    'output_windows_8': {'name': 'output_windows_8', 'width': 8},
    'output_windows_128': {'name': 'output_windows_128', 'width': 128},
}
DEFAULT_PARAMETERS = {'hidden_size': 16, 'learning_rate': .001, 'weight_decay': .01}
ALLOWED_SINGLE_MOVES = {'width': (16,), 'hidden_size': (8,),
                        'learning_rate': (.0003,), 'weight_decay': (.001, .1)}
PARAMETER_KEYS = ('width', 'hidden_size', 'learning_rate', 'weight_decay')


def _sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _parameters(config):
    return {key: config[key] for key in PARAMETER_KEYS}


def complete_config(config):
    """Validate exact scope; current two-field configs get mathematically identical defaults."""
    if set(config) - {'name', *PARAMETER_KEYS} or not {'name', 'width'} <= set(config):
        raise ValueError('Unknown or missing candidate config field')
    value = dict(DEFAULT_PARAMETERS, **config)
    name = value['name']
    if not isinstance(name, str):
        raise ValueError('Candidate name must be a string')
    metadata = name == 'length_metadata'
    if metadata:
        if value['width'] is not None or any(value[k] != v for k, v in DEFAULT_PARAMETERS.items()):
            raise ValueError('Metadata baseline method cannot be changed in this scope')
    elif type(value['width']) is not int or value['width'] not in (8, 16, 32, 128):
        raise ValueError('Unsupported window width; whole sequence excluded')
    if type(value['hidden_size']) is not int or value['hidden_size'] not in (8, 16):
        raise ValueError('Unsupported hidden_size')
    for key, allowed in (('learning_rate', (.0003, .001)), ('weight_decay', (.001, .01, .1))):
        if isinstance(value[key], bool) or not isinstance(value[key], (float, int)) or not math.isfinite(value[key]):
            raise ValueError('Nonfinite/invalid optimizer parameter')
        value[key] = float(value[key])
        if value[key] not in allowed:
            raise ValueError('Optimizer parameter outside proposed scope')
    if name in BASE_CONFIGS:
        if value['width'] != BASE_CONFIGS[name]['width'] or any(value[k] != v for k, v in DEFAULT_PARAMETERS.items()):
            raise ValueError('Changed parameter must not reuse an initial baseline ID')
    else:
        expected = 'autoresearch_output_' + _sha(dict(schema=SCHEMA_VERSION, parameters=_parameters(value)))[:16]
        if name != expected:
            raise ValueError('New candidate ID does not bind exact parameters')
        reference = dict(width=32, **DEFAULT_PARAMETERS)
        changed = [k for k in PARAMETER_KEYS if value[k] != reference[k]]
        if len(changed) != 1 or value[changed[0]] not in ALLOWED_SINGLE_MOVES[changed[0]]:
            raise ValueError('Exactly one allowed change from baseline32 required')
    return value


def proposal_config(base_id, changes=None):
    """KEEP any existing baseline; a new conceptual config changes baseline32 once."""
    if base_id not in BASE_CONFIGS:
        raise ValueError('Unknown base ID')
    changes = {} if changes is None else dict(changes)
    if not changes:
        return complete_config(BASE_CONFIGS[base_id])
    if base_id != 'output_windows_32' or len(changes) != 1:
        raise ValueError('New config must make one change to baseline32')
    key, choice = next(iter(changes.items()))
    if key not in ALLOWED_SINGLE_MOVES or choice not in ALLOWED_SINGLE_MOVES[key] or isinstance(choice, bool):
        raise ValueError('Unsupported conceptual parameter change')
    value = dict(DEFAULT_PARAMETERS, width=32)
    value.update(changes)
    value['name'] = 'autoresearch_output_' + _sha(dict(schema=SCHEMA_VERSION, parameters=_parameters(value)))[:16]
    return complete_config(value)


def original_source_config(config):
    """Only unchanged baselines can be passed to the initial fit without false parameter claims."""
    value = complete_config(config)
    if value['name'] not in BASE_CONFIGS:
        raise RuntimeError('New candidate requires a separately implemented predictor and scientific PRE')
    return dict(BASE_CONFIGS[value['name']])


def config_fingerprint(config):
    return _sha(dict(schema=SCHEMA_VERSION, config=complete_config(config)))


def training_contract(config, source_code_hashes, split_sha256):
    """Contract that a future actual fit must attach to BOTH receipt and checkpoint."""
    value = complete_config(config)
    if not source_code_hashes or not all(isinstance(x, str) and len(x) == 64 for x in source_code_hashes.values()):
        raise ValueError('Exact source SHA256 values required')
    if not isinstance(split_sha256, str) or len(split_sha256) != 64:
        raise ValueError('Exact train/validation split SHA256 required')
    return dict(schema=SCHEMA_VERSION, candidate_id=value['name'], config=value,
                config_sha256=config_fingerprint(value), source_code_hashes=dict(source_code_hashes),
                split_sha256=split_sha256, training_integration_implemented=False)


def assert_matching_training_contract(expected, receipt, checkpoint):
    """Reject missing/relabelled config, source or split provenance; no file mutation."""
    if receipt.get('training_contract') != expected or checkpoint.get('training_contract') != expected:
        raise ValueError('Receipt/checkpoint candidate contract mismatch')
    if receipt.get('config') != expected['config'] or checkpoint.get('config') != expected['config']:
        raise ValueError('Actual full config differs from bound contract')
    if expected['config_sha256'] != config_fingerprint(expected['config']):
        raise ValueError('Contract config fingerprint mismatch')
    return True
