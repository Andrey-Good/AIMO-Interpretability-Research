"""Private Kaggle notebook: audit batch 0096, one real 12288 pilot, one batch."""
from __future__ import annotations

import json
from pathlib import Path


FILES = [
    "research/__init__.py", "research/_activation_store.py", "research/_collector.py",
    "research/_support.py", "research/experiment.py", "research/features.py", "research/predictor.py", "scripts/audit_activation_batch.py",
]


def build_12288_notebook(root: Path, cell, args, payload: dict[str, str], inputs: list[str]) -> None:
    originals, variations, selection = inputs
    pilot_ids = "data/long-pilot-case-ids.json"
    for name in FILES:
        payload[name] = (root / name).read_text(encoding="utf-8")
    payload[pilot_ids] = (root / pilot_ids).read_text(encoding="utf-8")
    bootstrap = """import json, time, torch, transformers, accelerate, h5py
JOB_STARTED=time.monotonic(); JOB_DEADLINE=JOB_STARTED+30000; OUTER_SECONDS=30600
assert torch.cuda.is_available() and torch.cuda.device_count()==2
print({'torch':torch.__version__,'transformers':transformers.__version__,'cuda':torch.version.cuda})"""
    materialize = """import json
from pathlib import Path
root=Path('/kaggle/working/aimo-src')
for relative,text in json.loads(PAYLOAD).items():
    path=root/relative; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(text,encoding='utf-8')
print(root)"""
    setup = """# The fresh Kaggle VM needs the collector's pinned runtime and cached model directory.
import os, subprocess, sys
from pathlib import Path
HF_HOME=Path('/tmp/aimo-hf'); HF_HOME.mkdir(exist_ok=True)
env={**os.environ,'HF_HOME':str(HF_HOME)}
subprocess.run([sys.executable,'-m','pip','install','--upgrade','--no-cache-dir','transformers==5.13.0','tokenizers==0.22.2','huggingface-hub==1.22.0'],check=True,env=env)"""
    audit = f"""# Check every closed archive first: payload hashes, numeric/shape audit, and exact ordered coverage.
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(root))
from research._activation_store import completed_manifest
archive=Path('/kaggle/input/notebooks/urakovandrey/aimo-long-answer-pilot-and-batch-0096')
cases=archive/'balanced-batch-0096'/'cases'; assert cases.is_dir(), 'attach latest completed batch-0096 output'
ids=json.loads((root/{selection!r}).read_text())['case_ids']; expected=ids[96:192]
files=sorted(p for p in cases.glob('*.h5') if not p.name.endswith('.partial.h5')); manifests={{p.name:completed_manifest(p) for p in files}}
assert all(m['case_id'] in expected for m in manifests.values())
covered=[case for case in expected if case.replace(':','__')+'.h5' in manifests]
assert covered==expected[:len(covered)] and len(covered)==39, covered
audit_selection=root/'data/audit-covered-0096.json'; audit_selection.write_text(json.dumps({{'format':1,'case_ids':covered}}))
audit_out=Path('/kaggle/working/audit-0096')
subprocess.run([sys.executable,str(root/'scripts/audit_activation_batch.py'),'--root',str(cases.parent),'--out',str(audit_out),'--case-selection',str(audit_selection),'--originals',str(root/{originals!r}),'--expected-count',str(len(covered))],cwd=root,check=True)
report=json.loads((audit_out/'audit.json').read_text()); assert not [f for f in report['flags'] if f['severity']=='error'],report['flags']
last=manifests[covered[-1].replace(':','__')+'.h5']; assert covered[-1]=='fbb3c34327d7f:v02' and last['stop_reason']=='time_budget',last
RERUN_OFFSET=96+len(covered)-1; print({{'rerun_offset':RERUN_OFFSET,'coverage':report['coverage']}})"""
    pilot = f"""# One raw real pilot, pinned to the original baseline revision; no install or download.
import json, subprocess, sys, time
from pathlib import Path
import h5py
from research._activation_store import plan_cases
from research._collector import raw_families
baseline_root=Path('/kaggle/input/notebooks/urakovandrey/aimo-activation-collection-t4x2/balanced-batch-0000')
case_id='f6b230ca194e4:original'; baseline_path=baseline_root/'cases'/(case_id.replace(':','__')+'.h5'); assert baseline_path.is_file()
with h5py.File(baseline_path,'r') as h5: baseline=json.loads(h5.attrs['manifest'])
spec=baseline['model']; assert (spec['model'],spec['revision'],spec['dtype'])==('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','6e8885a6ff5c1dc5201574c8fd700323f23c25fa','float16'),spec
assert case_id.split(':',1)[0] in raw_families(plan_cases(json.loads((root/{originals!r}).read_text()),json.loads((root/{variations!r}).read_text())))
one=root/'data/real-12288-pilot.json'; one.write_text(json.dumps({{'format':1,'case_ids':[case_id]}}))
remaining=int(JOB_DEADLINE-time.monotonic()); assert remaining>60
pilot_out=Path('/kaggle/working/real-pilot-12288')
cmd=[sys.executable,'-m','research.experiment','collect','--out',str(pilot_out),'--originals',str(root/{originals!r}),'--variations',str(root/{variations!r}),'--case-selection',str(root/{selection!r}),'--pilot-case-ids',str(one),'--pilot','--two-gpu-shard','--dtype','float16','--model',spec['model'],'--revision',spec['revision'],'--max-new-tokens','12288','--max-seconds',str(remaining),'--allow-download']
subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(min(remaining+60,OUTER_SECONDS))+'s',*cmd],cwd=root,check=True,env=env)
result=json.loads((pilot_out/'collection-result.json').read_text()); from research._activation_store import completed_manifest
pilot_path=pilot_out/'cases'/(case_id.replace(':','__')+'.h5'); manifest=completed_manifest(pilot_path)
memory=result.get('cuda_memory',[]); assert len(memory)==2 and {{row.get('index') for row in memory}}=={{0,1}} and all(row.get('max_allocated_bytes',0)>0 and row.get('max_reserved_bytes',0)>0 for row in memory),memory
status={{'status':'insufficient_memory_evidence','pilot_result':result,'manifest':manifest,'cuda_memory':memory}}
if result['errors']==0 and manifest['generated_tokens']==12288 and manifest['stop_reason']=='max_new_tokens': status['status']='reached_12288_pending_prefix'
(pilot_out/'long-pilot-status.json').write_text(json.dumps(status,indent=2)); print(json.dumps(status,indent=2))"""
    gate = f"""# Only a cap-reaching pilot may open the gate. Compare stable prefixes, not stopping-dependent summaries.
import json, numpy as np, shutil, sys
from pathlib import Path
sys.path.insert(0,str(root))
from research import _support as io
from research._activation_store import completed_manifest, plan_cases
from research._collector import raw_families
status=json.loads((pilot_out/'long-pilot-status.json').read_text())
if status['status']!='reached_12288_pending_prefix':
    print('memory not fully validated; do not run production')
else:
  immutable=('prompt_ids','q_mask','prompt_geometry','generated_ids','top_ids','top_logits','output_metrics','generated_geometry')
  with h5py.File(baseline_path,'r') as old,h5py.File(pilot_path,'r') as new:
    for name in immutable:
      for count in (32,2048): np.testing.assert_array_equal(new[name][:(count if name.startswith(('generated_','top_','output_')) else None)],old[name][:(count if name.startswith(('generated_','top_','output_')) else None)])
    np.testing.assert_array_equal(new['anchors_h_fp16'][:2],old['anchors_h_fp16'][:2])
  proof=completed_manifest(pilot_path); largest_prior=max(path.stat().st_size for path in files); longest_prior=max(row['generated_tokens'] for row in manifests.values()); prior_12288=largest_prior+(12288-longest_prior)*4096; per_case=max(pilot_path.stat().st_size,prior_12288)*1.25; free=shutil.disk_usage('/kaggle/working').free; limit=min(18*1024**3,max(free-1024**3,0)); capacity=min(96,int(limit//per_case)); selected=ids[RERUN_OFFSET:RERUN_OFFSET+capacity]
  while selected and RERUN_OFFSET+len(selected)<len(ids) and selected[-1].split(':',1)[0]==ids[RERUN_OFFSET+len(selected)].split(':',1)[0]: selected.pop()
  BATCH_CASES=len(selected); assert BATCH_CASES>=1
  op,vp,sp=root/{originals!r},root/{variations!r},root/{selection!r}; raw=raw_families(plan_cases(json.loads(op.read_text()),json.loads(vp.read_text())))
  identity=io.digest(io.canonical({{'model':proof['model'],'inputs':{{'originals':io.file_hash(op),'variations':io.file_hash(vp),'case_selection':io.file_hash(sp)}},'method':{{'collector':io.file_hash(root/'research/_collector.py'),'store':io.file_hash(root/'research/_activation_store.py'),'raw_families':sorted(raw),'max_prompt_tokens':8192,'max_new_tokens':12288,'selection_seed':20260910,'do_sample':False,'temperature':1.0,'two_gpu_shard':True}}}}).encode())
  gate={{'status':'passed','gate_kind':'real_12288_raw_pilot','model':proof['model'],'max_new_tokens':12288,'collection_identity':identity,'largest_closed_prior_bytes':largest_prior,'longest_closed_prior_tokens':longest_prior,'prior_12288_extrapolated_bytes':prior_12288,'conservative_bytes_per_case':per_case,'max_batch_cases':BATCH_CASES,'free_bytes':free,'limit_bytes':limit,'reserve_bytes':1024**3,'prefix_counts':[32,2048],'cuda_memory':memory,'whole_family_final_boundary':selected[-1]}}
  Path('/kaggle/working/nextbatch-12288-gate.json').write_text(json.dumps(gate,indent=2)); status.update(status='passed',gate=gate); (pilot_out/'long-pilot-status.json').write_text(json.dumps(status,indent=2)); print(json.dumps(gate,indent=2))"""
    production = f"""# One remaining batch. A valid time-budget archive ends this run.
import json, subprocess, sys, time
status=json.loads((pilot_out/'long-pilot-status.json').read_text()); assert status['status']=='passed',status
remaining=int(JOB_DEADLINE-time.monotonic()); assert remaining>60
gate=status['gate']; out=Path('/kaggle/working/balanced-batch-rerun-0134'); gate_path=Path('/kaggle/working/nextbatch-12288-gate.json')
cmd=[sys.executable,'-m','research.experiment','collect','--out',str(out),'--originals',str(root/{originals!r}),'--variations',str(root/{variations!r}),'--case-selection',str(root/{selection!r}),'--all-cases','--pilot-gate',str(gate_path),'--case-offset',str(RERUN_OFFSET),'--max-cases',str(BATCH_CASES),'--two-gpu-shard','--dtype','float16','--model',gate['model']['model'],'--revision',gate['model']['revision'],'--max-new-tokens','12288','--max-seconds',str(remaining),'--min-free-bytes',str(int(gate['conservative_bytes_per_case'])+1024**3),'--allow-download']
subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(min(remaining+60,OUTER_SECONDS))+'s',*cmd],cwd=root,check=True,env=env)
result=json.loads((out/'collection-result.json').read_text()); assert result['errors']==0 and result.get('status','completed') in ('completed','budget_exhausted'),result
print(json.dumps(result,indent=2))"""
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# AIMO 12288 pilot and one remaining batch\n"]}, cell(bootstrap), cell("PAYLOAD=" + repr(json.dumps(payload, ensure_ascii=False)) + "\n" + materialize), cell(setup), cell(audit), cell(pilot), cell(gate), cell(production)]}
    output = root / "dist" / "aimo-kaggle-nextbatch-12288-0096.ipynb"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)
