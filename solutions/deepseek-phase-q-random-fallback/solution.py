"""DeepSeek Q probe; fixed-seed SHA256 fair coin for unsupported models."""
import hashlib
import json
import time
import torch
from phase_features import MODEL_ID, collect, load_offline
from phase_predictor import Predictor

_DEADLINE = time.monotonic() + 3450
_model = _tokenizer = _predictor = None
torch.set_num_threads(4)

# Fixed before any score. Each exact case has one stable bit, independently
# of batch boundaries/order. No PRNG state or observed labels are consumed.
RANDOM_SEED = 'phase-q-random-fallback-v1-fixed-seed-20261006'

def unsupported_coin(model_id: str, reasoning_effort: str, problem: str) -> bool:
    digest = hashlib.sha256()
    for field in ('unsupported-fair-coin-v1', RANDOM_SEED, model_id, reasoning_effort, problem):
        encoded = field.encode('utf-8')
        digest.update(len(encoded).to_bytes(8, 'big'))
        digest.update(encoded)
    return bool(digest.digest()[0] & 1)

def report(**info):
    print(json.dumps({'method': 'deepseek-phase-q-random-fallback', **info}), flush=True)

def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    global _model, _tokenizer, _predictor
    if not problems:
        return []
    result = [False] * len(problems)
    if model_id != MODEL_ID:
        report(model_id=model_id, cases=len(problems), learned=0, randomized_cases=len(problems), fallback='unsupported_random_coin', random_seed=RANDOM_SEED)
        return [unsupported_coin(model_id, reasoning_effort, problem) for problem in problems]
    if time.monotonic() >= _DEADLINE:
        report(model_id=model_id, cases=len(problems), learned=0, fallback='total_time_budget')
        return result
    try:
        if _predictor is None:
            _predictor = Predictor()
        if _model is None:
            _model, _tokenizer = load_offline()
    except Exception as error:
        report(model_id=model_id, cases=len(problems), learned=0, fallback='artifact_or_backbone_load', error_type=type(error).__name__)
        return result
    learned = 0
    for index, question in enumerate(problems):
        try:
            if not isinstance(question, str) or not question.strip():
                raise ValueError('invalid problem string')
            features, info = collect(_model, _tokenizer, question, _DEADLINE)
            if features is not None:
                result[index] = bool(_predictor.probability(*features) >= .5)
                learned += 1
            report(case_index=index, learned=features is not None, **info)
        except Exception as error:
            report(case_index=index, learned=False, stop='collection_error', error_type=type(error).__name__)
            break
    report(model_id=model_id, reasoning_effort=reasoning_effort, effort_policy='trained_prompt_unchanged', cases=len(problems), learned=learned, fallback_cases=len(problems)-learned)
    return result
