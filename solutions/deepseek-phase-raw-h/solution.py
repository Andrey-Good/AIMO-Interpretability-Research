"""Codabench Small Model Track entry; learned predictions cover DeepSeek only."""
import json
import time
import torch
from phase_features import MODEL_ID, collect, load_offline
from phase_predictor import Ensemble

# Entire ingestion shares this clock across all model/effort groups. The worker
# independently enforces 3600s. Reserve150s for imports, return, serialization.
_START = time.monotonic()
_DEADLINE = _START + 3450
_model = _tokenizer = _ensemble = None
torch.set_num_threads(4)


def _report(**info):
    # No input text, labels, IDs, hidden states or probabilities in logs.
    print(json.dumps({'method': 'deepseek-raw-h-fold-ensemble', **info}), flush=True)


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    global _model, _tokenizer, _ensemble
    if not problems:
        return []
    if model_id != MODEL_ID:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback='unsupported_model')
        return [False] * len(problems)
    result = [False] * len(problems)
    if time.monotonic() >= _DEADLINE:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback='total_time_budget')
        return result
    try:
        if _ensemble is None:
            _ensemble = Ensemble()
        if _model is None:
            _model, _tokenizer = load_offline()
    except Exception as error:
        _report(model_id=model_id, cases=len(problems), learned=0, fallback='artifact_or_backbone_load', error_type=type(error).__name__)
        return result
    learned = 0
    for index, question in enumerate(problems):
        # Fair share of remaining batch time; no arbitrary token truncation.
        now = time.monotonic()
        deadline = now + max(0, _DEADLINE - now) / (len(problems) - index)
        if now >= _DEADLINE:
            _report(case_index=index, learned=False, stop='total_time_budget')
            continue
        try:
            if not isinstance(question, str) or not question.strip():
                raise ValueError('invalid problem string')
            features, info = collect(_model, _tokenizer, question, deadline)
            if features is not None:
                result[index] = bool(_ensemble.probability(*features) >= .5)
                learned += 1
            _report(case_index=index, learned=features is not None, **info)
        except Exception as error:
            _report(case_index=index, learned=False, stop='collection_error', error_type=type(error).__name__)
            # Runtime failures terminate backbone use; remaining cases stay fixedFalse.
            break
    _report(model_id=model_id, reasoning_effort=reasoning_effort, effort_policy='trained_prompt_unchanged',
            cases=len(problems), learned=learned, fallback_cases=len(problems)-learned)
    return result
