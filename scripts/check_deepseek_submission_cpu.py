"""Clean-ZIP import, CPU toy collector, masks/marker/EOS and fallback contract."""
from pathlib import Path
from types import SimpleNamespace
import importlib
import json
import sys
import tempfile
import zipfile
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / '.runtime/deepseek-submission'


class Tokenizer:
    eos_token_id = 0
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [1, 10, 11, 8] if tokenize else '<AB>'
    def __call__(self, text, **kwargs):
        if text == '</think>':
            return {'input_ids': [8, 9]}
        return {'input_ids': [1, 10, 11, 8], 'offset_mapping': [(0, 1), (1, 2), (2, 3), (3, 4)]}
    def decode(self, ids, **kwargs):
        return ' ' if ids == [3] else str(ids[0])


class ToyModel(nn.Module):
    def __init__(self, generated):
        super().__init__()
        self.generated = generated
        self.steps = 0
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Identity() for _ in range(36)])
        self.emb = nn.Embedding(1, 1)
        self.config = SimpleNamespace(hidden_size=4096, max_position_embeddings=40)
    def get_input_embeddings(self):
        return self.emb
    def forward(self, input_ids, **kwargs):
        h = input_ids.to(dtype=torch.float16)[..., None].expand(-1, -1, 4096)
        for block in self.model.layers:
            h = block(h)
        logits = torch.zeros(1, input_ids.shape[1], 16)
        token = self.generated[min(self.steps, len(self.generated) - 1)]
        logits[0, -1, token] = 10
        self.steps += 1
        return SimpleNamespace(logits=logits, past_key_values=None)


def main():
    torch.set_num_threads(4)
    archive = RECEIPT / 'deepseek-raw-h-small.zip'
    # Independent folder imports exactly the uploaded modules, no repository PYTHONPATH.
    with tempfile.TemporaryDirectory(prefix='aimo-submission-cpu-') as temporary:
        directory = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(directory)
        sys.path.insert(0, str(directory))
        features = importlib.import_module('phase_features')
        predictor = importlib.import_module('phase_predictor')
        solution = importlib.import_module('solution')
        assert Path(solution.__file__).parent == directory
        assert solution.are_robust('Qwen/Qwen3.5-4B', 'medium', ['x', 'y']) == [False, False]
        assert solution.are_robust(features.MODEL_ID, 'default', []) == []
        tokenizer = Tokenizer()
        result, info = features.collect(ToyModel([2, 3, 8, 9, 4, 0]), tokenizer, 'AB', 100, clock=lambda: 0)
        n, mean, m2, prompt, generated = result
        assert n == [2, 1, 1, 0] and generated == 6 and prompt == 4 and info['stop'] == 'eos'
        assert np.all(mean[0] == 10.5) and np.all(m2[0] == .5)
        assert np.all(mean[1] == 2) and np.all(mean[2] == 4) and np.all(m2[1:] == 0)
        logged, cov = predictor.raw_features(*result)
        assert logged.shape == (36, 32768) and cov.shape == (14,)
        assert np.isnan(logged[:, 3*4096:4*4096]).all()
        ensemble = predictor.Ensemble()
        a = ensemble.probability(*result)
        b = ensemble.probability(*result)
        assert a == b and 0 <= a <= 1
        # No marker: generated content falls into G; repeated markers are ambiguous.
        absent, absent_info = features.collect(ToyModel([2, 4, 0]), tokenizer, 'AB', 100, clock=lambda: 0)
        assert absent[0] == [2, 0, 0, 2] and absent_info['phase_status'] == 'absent'
        assert np.all(absent[1][3] == 3) and np.all(absent[2][3] == 2)
        ambiguous, ambiguous_info = features.collect(ToyModel([2, 8, 9, 4, 8, 9, 0]), tokenizer, 'AB', 100, clock=lambda: 0)
        assert ambiguous[0] == [2, 0, 0, 2] and ambiguous_info['phase_status'] == 'ambiguous'
        censored, censored_info = features.collect(ToyModel([2]), tokenizer, 'AB', 100, clock=lambda: 101)
        assert censored is None and censored_info['stop'] == 'time_budget'
        # Explicit stubs exercise supported interface without any LLM load.
        solution._model, solution._tokenizer, solution._ensemble = object(), tokenizer, SimpleNamespace(probability=lambda *args: .7)
        solution.collect = lambda *args: (result, info)
        answer = solution.are_robust(features.MODEL_ID, 'low', ['one', 'two'])
        assert answer == [True, True] and all(type(x) is bool for x in answer)
        solution.collect = lambda *args: (None, dict(stop='time_budget', generated_tokens=4))
        assert solution.are_robust(features.MODEL_ID, 'default', ['one']) == [False]
        solution._DEADLINE = 0
        assert solution.are_robust(features.MODEL_ID, 'default', ['one', 'two']) == [False, False]
        report = dict(status='passed_cpu_only_no_llm_or_cuda', clean_zip_import=True, contract_shape_and_real_bools=True,
                      toy_q_mean_m2=True, native_fp16_and_fp32_welford=True, marker_and_whitespace_exclusion=True,
                      absent_and_ambiguous_to_G=True, non_eos_never_scored=True,
                      deterministic_ensemble=True, unsupported_and_expired_fallback=True,
                      external_models_loaded=0, scientific_fits=0, cuda_calls=0)
        (RECEIPT / 'cpu-contract-receipt.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report))


if __name__ == '__main__':
    main()
