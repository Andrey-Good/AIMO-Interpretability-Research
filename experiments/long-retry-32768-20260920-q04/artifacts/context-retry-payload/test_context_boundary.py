import runpy, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ns = runpy.run_path('test_guard_contract.py')
c, model = ns['c'], ns['model']
tok = ns['ActivationStoreTests'].TinyChatTokenizer()
tok.eos_token_id = -1
case = ns['case']
prompt, _, _ = c.render_prompt(tok, case['text'])
model.config.max_position_embeddings = int(prompt.numel()) + 2
args = SimpleNamespace(max_prompt_tokens=32,max_new_tokens=model.config.max_position_embeddings,do_sample=False,temperature=1.,selection_seed=7)
with tempfile.TemporaryDirectory() as d, patch.object(c,'_memory_guard_plan',return_value={}):
    out = c.collect_case(model,tok,case,args,{'model':'tiny'},Path(d)/'case.h5',is_raw=True)
    m = ns['completed_manifest'](out)
    assert m['stop_reason']=='context_limit',m
    assert m['generated_tokens']==2 and m['effective_generation_limit']==2,m
    assert m['stopping_protocol']=='eos-or-model-context-v1',m
print('context boundary and atomic archive: PASS')
