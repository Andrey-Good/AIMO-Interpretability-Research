"""CPU-only collector/feature/boolean fixtures; no learned-head evaluation."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import sys
import tempfile
import hashlib
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOLUTION = ROOT / 'solutions/deepseek-phase-q'
sys.path.insert(0, str(SOLUTION))
from phase_features import collect, MODEL_ID
from phase_predictor import logged_features, Head
import solution

def extra_input_checks():
    spec=importlib.util.spec_from_file_location('phase_q_submission_preflight',ROOT/'research/phase_q_submission.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix='phase-q-input-sha-',dir=ROOT/'.runtime/phase-q-submission-v1') as temporary:
        corpus=Path(temporary);rows=[];expected=[]
        for i in range(2):
            content=('fixture'+str(i)).encode();name=f'fixture-{i}.h5';(corpus/name).write_bytes(content)
            sha=hashlib.sha256(content).hexdigest()
            rows.append(dict(case_id=str(i),family_id='fixture-family',historical_robust='True',h5_path=name,sha256=sha))
            expected.append(dict(case_id=str(i),family_id='fixture-family',historical_robust='True',whole_h5_sha256=sha))
        packet={'data':{'extra_cases':expected}}
        assert len(module.verify_extra_inputs(rows,packet,corpus))==2
        first=corpus/rows[0]['h5_path'];first.write_bytes(b'mutated')
        try:module.verify_extra_inputs(rows,packet,corpus)
        except RuntimeError as error:assert 'whole-file SHA differs' in str(error)
        else:raise AssertionError('mutated H5 allowed')
        first.unlink()
        try:module.verify_extra_inputs(rows,packet,corpus)
        except RuntimeError as error:assert 'missing/outside corpus' in str(error)
        else:raise AssertionError('missing H5 allowed')
        try:module.verify_extra_inputs(rows[:1],packet,corpus)
        except RuntimeError as error:assert 'membership differs' in str(error)
        else:raise AssertionError('missing extra case allowed')
    return dict(exact_bound_extra_files_pass=True,mutated_extra_H5_rejected=True,missing_extra_H5_rejected=True,changed_extra_membership_rejected=True)

class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [1, 10, 11, 8] if tokenize else '<AB>'
    def __call__(self, text, **unused):
        return {'input_ids':[1, 10, 11, 8], 'offset_mapping':[(0,1),(1,2),(2,3),(3,4)]}

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.model=nn.Module();self.model.layers=nn.ModuleList([nn.Identity() for _ in range(36)])
        self.emb=nn.Embedding(1,1);self.config=SimpleNamespace(hidden_size=4096);self.calls=0
    def get_input_embeddings(self):return self.emb
    def forward(self, input_ids, **kwargs):
        assert kwargs['use_cache'] is True
        self.calls+=1;h=input_ids.to(torch.float16)[...,None].expand(-1,-1,4096)
        for block in self.model.layers:h=block(h)
        return SimpleNamespace(past_key_values=None,logits=None)

def checks():
    torch.set_num_threads(4);model=Model()
    moments,info=collect(model,Tokenizer(),'AB',100,clock=lambda:0)
    n,mean,m2=moments
    assert model.calls==1 and n==2 and np.all(mean==10.5) and np.all(m2==.5)
    logged=logged_features(n,mean,m2)
    assert logged.shape==(36,8192) and np.all(logged[:,4096:]==np.log1p(.5))
    assert not np.array_equal(logged[:,4096:],np.log1p(m2/(n)).reshape(36,4096))
    assert len(model.model.layers[0]._forward_hooks)==0
    late=Model();assert collect(late,Tokenizer(),'AB',100,clock=lambda:101)[0] is None and late.calls==0
    assert solution.are_robust('unsupported','default',['x','y'])==[False,False]
    assert solution.are_robust(MODEL_ID,'default',[])==[]
    # Fixture probability only; no trained predictor loaded or run.
    solution._model=model;solution._tokenizer=Tokenizer();solution._predictor=SimpleNamespace(probability=lambda *args:.7)
    actual=solution.are_robust(MODEL_ID,'low',['AB'])
    assert actual==[True] and all(type(x) is bool for x in actual)
    return dict(status='passed_CPU_fixtures_no_learned_predictor',scientific_fits=0,scientific_evaluations=0,
                one_prefill_no_generation=True,Q_means_sample_variance=True,service_tokens_excluded=True,
                hooks_removed=True,deadline_before_forward=True,unsupported_False=True,boolean_interface=True,
                head_parameters=sum(p.numel() for p in Head().parameters()),extra_input_preflight=extra_input_checks())

if __name__=='__main__':
    result=checks();dest=ROOT/'.runtime/phase-q-submission-v1/cpu-contract-receipt.json';dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result))
