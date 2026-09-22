"""Package the guarded EOS/context collector; never starts compute."""
import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/long-retry-32768-20260920-q04'


def cell(source):
    ast.parse(source)
    return dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                source=source.splitlines(keepends=True))


def build(ids, name):
    payload = {p.relative_to(BASE / 'artifacts/context-retry-payload').as_posix():
               p.read_text(encoding='utf8') for p in
               (BASE / 'artifacts/context-retry-payload/research').glob('*.py')}
    for name_in in ('data/collection_original_tasks.json', 'variations_tasks.json'):
        payload[name_in] = (ROOT / name_in).read_text(encoding='utf8')
    setup = '''import json, os, sys, time, subprocess
from pathlib import Path
# Set from fresh platform/quota evidence immediately before Save & Run.
# Absolute UTC deadline includes setup, generation and final archive saving.
PLATFORM_DEADLINE_UNIX = None
QUOTA_ALLOCATION_SECONDS = None
SAVE_RESERVE_SECONDS = 300
assert PLATFORM_DEADLINE_UNIX is not None and QUOTA_ALLOCATION_SECONDS is not None, 'Fresh resource receipt required'
available = min(float(PLATFORM_DEADLINE_UNIX)-time.time(), float(QUOTA_ALLOCATION_SECONDS))
assert available > SAVE_RESERVE_SECONDS + 60
deadline = time.monotonic() + available - SAVE_RESERVE_SECONDS
import torch, h5py, numpy as np
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
root = Path('/kaggle/working/context-retry-source')
for n,t in PAYLOAD.items():
 p=root/n; p.parent.mkdir(parents=True,exist_ok=True); p.write_text(t,encoding='utf8')
env={**os.environ,'HF_HOME':'/tmp/aimo-hf'}
subprocess.run([sys.executable,'-m','pip','install','--upgrade','--no-cache-dir','transformers==5.13.0','tokenizers==0.22.2','huggingface-hub==1.22.0'],check=True,env=env)
sys.path.insert(0,str(root))
from research._activation_store import completed_manifest
from transformers import AutoConfig
model='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'
revision='6e8885a6ff5c1dc5201574c8fd700323f23c25fa'
cfg=AutoConfig.from_pretrained(model,revision=revision,trust_remote_code=False)
assert cfg.max_position_embeddings==131072
out=Path('/kaggle/working')/ATTEMPT
assert not out.exists(), 'Use a new attempt directory; do not silently resume censored traces'
spec=root/'selection.json'; spec.write_text(json.dumps({'format':1,'case_ids':IDS}))
pilot=root/'pilot.json'; pilot.write_text(json.dumps({'format':1,'case_ids':IDS[:2]}))
'''
    run = '''def invoke(mode):
 remaining=int(deadline-time.monotonic())
 if remaining<=60: return None
 cmd=[sys.executable,'-m','research.experiment','collect','--out',str(out),'--originals',str(root/'data/collection_original_tasks.json'),'--variations',str(root/'variations_tasks.json'),'--case-selection',str(spec),*mode,'--two-gpu-shard','--dtype','float16','--model',model,'--revision',revision,'--max-new-tokens',str(cfg.max_position_embeddings),'--max-seconds',str(remaining),'--min-free-bytes',str(1024**3),'--allow-download']
 return subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(remaining+60)+'s',*cmd],cwd=root,env=env,check=False).returncode
codes=[invoke(['--pilot','--pilot-case-ids',str(pilot)])]
gate=out/'pilot-gate.json'
if codes[0]==0 and gate.exists() and len(IDS)>2:
 g=json.loads(gate.read_text())
 if g['status']=='passed' and g['max_batch_cases']>=len(IDS):
  codes.append(invoke(['--all-cases','--pilot-gate',str(gate),'--max-cases',str(len(IDS))]))
# Preserve and inspect closed archives even after a terminal subprocess error.
rows=[]
for p in sorted((out/'cases').glob('*.h5')):
 if p.name.endswith('.partial.h5'): continue
 m=completed_manifest(p)
 assert m['case_id'] in IDS
 assert m['model']['revision']==revision and m['model']['dtype']=='float16'
 assert m['stopping_protocol']=='eos-or-model-context-v1'
 assert m['stop_reason'] in ('eos','context_limit','time_budget','memory_budget')
 assert 0<=m['generated_tokens']<=m['effective_generation_limit']
 with h5py.File(p) as h:
  for d in h.values():
   if d.dtype.kind in 'fc': assert np.isfinite(d[...]).all(),p
 rows.append({k:m[k] for k in ('case_id','generated_tokens','stop_reason','effective_generation_limit')})
assert len(rows)==len({r['case_id'] for r in rows})
record={'protocol':'eos-or-model-context-v1','returncodes':codes,'per_case':rows,'notrun':sorted(set(IDS)-{r['case_id'] for r in rows}),'integrity':'manifest/payload SHA and finite numeric datasets passed','platform_deadline_unix':PLATFORM_DEADLINE_UNIX,'quota_allocation_seconds':QUOTA_ALLOCATION_SECONDS}
Path('/kaggle/working/context-retry-result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
'''
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
                cells=[cell('PAYLOAD='+repr(payload)+'\nIDS='+repr(ids)+'\nATTEMPT='+repr(name)+'\n'),
                       cell(setup),cell(run)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    ids=json.loads((BASE/'artifacts/remaining-30-queue.json').read_text())['case_ids']
    assert len(ids)==len(set(ids))==30
    registry=json.loads((BASE/'artifacts/remainingcoverage.json').read_text())
    assert set(ids)=={r['case_id'] for r in registry['records'] if r['coverage']=='closed_non_eos'}
    a.output.mkdir(parents=True,exist_ok=True)
    shards=[]
    for i in range(8):
        subset=ids[i::8]; name=f'context-retry-shard-{i+1:02d}'
        path=a.output/(name+'.ipynb')
        path.write_text(json.dumps(build(subset,name),ensure_ascii=True,indent=2),encoding='utf8')
        shards.append({'notebook':path.name,'case_ids':subset,'launched':False})
    (a.output/'assignment.json').write_text(json.dumps({'shards':shards,'status':'prepared; resources and account assignment required'},indent=2)+'\n')
    print('Prepared eight disjoint notebooks covering 30 cases; no GPU started.')


if __name__=='__main__':
    main()
