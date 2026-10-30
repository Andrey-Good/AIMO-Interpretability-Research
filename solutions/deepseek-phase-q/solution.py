"""Codabench Small Model Track: full-data DeepSeek question-only probe."""
import json
import time
import torch
from phase_features import MODEL_ID, collect, load_offline
from phase_predictor import Predictor

_DEADLINE = time.monotonic() + 3450
_model = _tokenizer = _predictor = None
torch.set_num_threads(4)

def report(**info):
    print(json.dumps({'method': 'deepseek-phase-q-full-data', **info}), flush=True)

def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    global _model, _tokenizer, _predictor
    if not problems:
        return []
    result = [False] * len(problems)
    if model_id != MODEL_ID:
        report(model_id=model_id, cases=len(problems), learned=0, fallback='unsupported_model')
        return result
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
