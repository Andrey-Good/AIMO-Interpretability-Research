import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from research import _collector as c
from research._activation_store import completed_manifest, write_completed
from research.tests.test_activation_store import ActivationStoreTests

def check(condition, message):
    if not condition: raise AssertionError(message)
plan={0:{'local_layers':18,'bytes_per_token':4096,'largest_layer_bytes_per_token':256}}
with patch.object(c.torch.cuda,'mem_get_info',return_value=(1024**3,16*1024**3)), patch.object(c.torch.cuda,'memory_allocated',return_value=512), patch.object(c.torch.cuda,'memory_reserved',return_value=2048), patch.object(c.torch.cuda,'max_memory_allocated',return_value=1024):
    stop, rows=c._memory_guard(plan)
    check(stop, 'low available must stop')
with patch.object(c.torch.cuda,'mem_get_info',return_value=(8*1024**3,16*1024**3)), patch.object(c.torch.cuda,'memory_allocated',return_value=512), patch.object(c.torch.cuda,'memory_reserved',return_value=2048), patch.object(c.torch.cuda,'max_memory_allocated',return_value=1024):
    stop, rows=c._memory_guard(plan)
    check(not stop, 'sufficient available must continue')
from transformers import Qwen3Config, Qwen3ForCausalLM
cfg=Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=36,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)
model=Qwen3ForCausalLM(cfg).to(dtype=torch.float16).eval()
args=SimpleNamespace(max_prompt_tokens=32,max_new_tokens=128,do_sample=False,temperature=1.,selection_seed=7)
case={'case_id':'f:original','family_id':'f','variant_id':'original','text':'2+2?'}
with tempfile.TemporaryDirectory() as d, patch.object(c,'_memory_guard_plan',return_value=plan), patch.object(c,'_memory_guard',return_value=(True,[{'index':0}])):
    path=c.collect_case(model,ActivationStoreTests.TinyChatTokenizer(),case,args,{'model':'tiny'},Path(d)/'zero.h5',is_raw=True)
    m=completed_manifest(path)
    check(m['stop_reason']=='memory_budget' and m['generated_tokens']==0,'zero-token memory archive contract')
    import h5py
    with h5py.File(path) as h: check(len(h['generated_ids'])==0 and len(h['generated_geometry'])==0,'zero archive datasets')
with tempfile.TemporaryDirectory() as d:
    root=Path(d); args=SimpleNamespace(out=root,max_seconds=60,max_new_tokens=3,max_prompt_tokens=32,selection_seed=7,do_sample=False,temperature=1.)
    def fake(_m,_t,case,args,spec,path,**kw):
        return write_completed(path,{'format':c.FORMAT_VERSION,'case_id':case['case_id'],'family_id':case['family_id'],'variant_id':case['variant_id'],'input_sha256':__import__('hashlib').sha256(case['text'].encode()).hexdigest(),'model':spec,'max_new_tokens':args.max_new_tokens,'max_prompt_tokens':args.max_prompt_tokens,'selection_seed':args.selection_seed,'do_sample':args.do_sample,'temperature':args.temperature,'collector_sha256':__import__('hashlib').sha256(Path(c.__file__).read_bytes()).hexdigest(),'store_sha256':__import__('hashlib').sha256(Path(c.__file__).with_name('_activation_store.py').read_bytes()).hexdigest(),'raw_subset':True,'stop_reason':'memory_budget'}, {'x':torch.tensor([1])})
    with patch.object(c,'collect_case',side_effect=fake):
        result=c.collect_all(None,None,[case],args,{'model':'tiny'},raw={'f'})
    check(result['status']=='memory_budget_exhausted' and result['censored']==1 and result['errors']==0,'collect_all memory censor contract')
print('memory guard CPU contracts: PASS')

