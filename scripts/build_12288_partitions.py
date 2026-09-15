"""Emit one pilot and two non-overlapping production Kaggle notebooks."""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL='deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'
REVISION='6e8885a6ff5c1dc5201574c8fd700323f23c25fa'
INPUTS=['research/__init__.py','research/_activation_store.py','research/_collector.py','research/_support.py','research/experiment.py','research/features.py','research/predictor.py','data/collection_original_tasks.json','variations_tasks.json','data/balanced72-k5-20260914/case-selection.json']

def cell(source): return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':[x+'\n' for x in source.splitlines()]}
def bootstrap(payload): return """import json,os,subprocess,sys,time
from pathlib import Path
import torch,h5py,numpy as np
JOB_STARTED=time.monotonic(); JOB_DEADLINE=JOB_STARTED+30000; OUTER_SECONDS=30600
assert torch.cuda.is_available() and torch.cuda.device_count()==2
HF_HOME=Path('/tmp/aimo-hf'); HF_HOME.mkdir(exist_ok=True); env={**os.environ,'HF_HOME':str(HF_HOME)}
subprocess.run([sys.executable,'-m','pip','install','--upgrade','--no-cache-dir','transformers==5.13.0','tokenizers==0.22.2','huggingface-hub==1.22.0'],check=True,env=env)
root=Path('/kaggle/working/aimo-src')
for name,text in json.loads(PAYLOAD).items():
 p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf8')
sys.path.insert(0,str(root))"""
def notebook(title,payload,cells): return {'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[{'cell_type':'markdown','metadata':{},'source':[title+'\n']},cell('PAYLOAD='+repr(json.dumps(payload,ensure_ascii=False))),cell(bootstrap(payload)),*[cell(x) for x in cells]]}
def main():
 payload={p:(ROOT/p).read_text(encoding='utf8') for p in INPUTS}
 pilot="""# Bound this proof job separately; production jobs retain the 30,000-second limit.
JOB_DEADLINE=JOB_STARTED+5400; OUTER_SECONDS=5700
from research._activation_store import completed_manifest
baseline=Path('/kaggle/input/notebooks/urakovandrey/aimo-activation-collection-t4x2/balanced-batch-0000/cases/f6b230ca194e4__original.h5'); old=completed_manifest(baseline)
assert (old['model']['model'],old['model']['revision'],old['model']['dtype'])==(MODEL,REVISION,'float16')
one=root/'data/one-pilot.json';one.write_text(json.dumps({'format':1,'case_ids':['f6b230ca194e4:original']}));out=Path('/kaggle/working/real-pilot-12288');remaining=int(JOB_DEADLINE-time.monotonic());assert remaining>60
cmd=[sys.executable,'-m','research.experiment','collect','--out',str(out),'--originals',str(root/'data/collection_original_tasks.json'),'--variations',str(root/'variations_tasks.json'),'--case-selection',str(root/'data/balanced72-k5-20260914/case-selection.json'),'--pilot-case-ids',str(one),'--pilot','--two-gpu-shard','--dtype','float16','--model',MODEL,'--revision',REVISION,'--max-new-tokens','12288','--max-seconds',str(remaining),'--allow-download']
subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(min(remaining+60,OUTER_SECONDS))+'s',*cmd],cwd=root,env=env,check=True)
proof=out/'cases/f6b230ca194e4__original.h5';m=completed_manifest(proof);r=json.loads((out/'collection-result.json').read_text());assert r['errors']==0 and m['generated_tokens']==12288 and m['stop_reason']=='max_new_tokens'
memory=r['cuda_memory'];assert len(memory)==2 and {x['index'] for x in memory}=={0,1} and all(x['max_allocated_bytes']>0 and x['max_reserved_bytes']>0 for x in memory)
with h5py.File(baseline,'r') as a,h5py.File(proof,'r') as b:
 for name in ('prompt_ids','q_mask','prompt_geometry','generated_ids','top_ids','top_logits','output_metrics','generated_geometry'):
  for n in (32,2048): np.testing.assert_array_equal(b[name][:(n if name.startswith(('generated_','top_','output_')) else None)],a[name][:(n if name.startswith(('generated_','top_','output_')) else None)])
 np.testing.assert_array_equal(b['anchors_h_fp16'][:2],a['anchors_h_fp16'][:2])
print('Create private transfer dataset from pilot-gate.json and proof H5 only.')"""
 (ROOT/'dist/aimo-pilot-final-isolated.ipynb').write_text(json.dumps(notebook('# 12288 pilot',payload,[f'MODEL={MODEL!r}\nREVISION={REVISION!r}',pilot]),ensure_ascii=False,indent=1)+'\n',encoding='utf8')
 for owner,start,end in [('A',134,282),('B',282,432)]:
  pre="""from research._activation_store import completed_manifest
candidates=[p for p in Path('/kaggle/input').rglob('pilot-gate.json') if (p.parent/'f6b230ca194e4__original.h5').is_file()]; assert len(candidates)==1,{'transfer_candidates':[str(p) for p in candidates]}; gate_path=candidates[0];proof=gate_path.parent/'f6b230ca194e4__original.h5';gate=json.loads(gate_path.read_text());m=completed_manifest(proof)
assert gate['status']=='passed' and gate['max_new_tokens']==12288 and m['generated_tokens']==12288 and m['stop_reason']=='max_new_tokens'
assert (m['model']['model'],m['model']['revision'],m['model']['dtype'])==(MODEL,REVISION,'float16')"""
  if owner in ('A','B'): pre += """
one=root/'data/one-smoke.json';one.write_text(json.dumps({'format':1,'case_ids':['f6b230ca194e4:original']}));smoke=Path('/kaggle/working/b-smoke-32');remaining=int(JOB_DEADLINE-time.monotonic());assert remaining>60
cmd=[sys.executable,'-m','research.experiment','collect','--out',str(smoke),'--originals',str(root/'data/collection_original_tasks.json'),'--variations',str(root/'variations_tasks.json'),'--case-selection',str(root/'data/balanced72-k5-20260914/case-selection.json'),'--pilot-case-ids',str(one),'--pilot','--two-gpu-shard','--dtype','float16','--model',MODEL,'--revision',REVISION,'--max-new-tokens','32','--max-seconds',str(remaining),'--allow-download'];subprocess.run(cmd,cwd=root,env=env,check=True)
with h5py.File(proof,'r') as a,h5py.File(smoke/'cases/f6b230ca194e4__original.h5','r') as b:
 for name in ('prompt_ids','q_mask','prompt_geometry','generated_ids','top_ids','top_logits','output_metrics','generated_geometry'): np.testing.assert_array_equal(b[name][:(32 if name.startswith(('generated_','top_','output_')) else None)],a[name][:(32 if name.startswith(('generated_','top_','output_')) else None)])
 np.testing.assert_array_equal(b['anchors_h_fp16'][:2],a['anchors_h_fp16'][:2])"""
  prod=f"""ids=json.loads((root/'data/balanced72-k5-20260914/case-selection.json').read_text())['case_ids'];owned=ids[{start}:{end}];assert len(owned)=={end-start};remaining=int(JOB_DEADLINE-time.monotonic());assert remaining>60;count=min(len(owned),int(gate['max_batch_cases']));selected=owned[:count];queue={{'owner':'{owner}','owned_case_ids':owned,'selected_case_ids':selected,'remaining_case_ids':owned[count:]}};Path('/kaggle/working/partition-{owner.lower()}-queue.json').write_text(json.dumps(queue,indent=2));assert count>=1;out=Path('/kaggle/working/partition-{owner.lower()}-{start:04d}')
cmd=[sys.executable,'-m','research.experiment','collect','--out',str(out),'--originals',str(root/'data/collection_original_tasks.json'),'--variations',str(root/'variations_tasks.json'),'--case-selection',str(root/'data/balanced72-k5-20260914/case-selection.json'),'--all-cases','--pilot-gate',str(gate_path),'--case-offset','{start}','--max-cases',str(count),'--two-gpu-shard','--dtype','float16','--model',MODEL,'--revision',REVISION,'--max-new-tokens','12288','--max-seconds',str(remaining),'--min-free-bytes',str(int(gate['conservative_bytes_per_case'])+1024**3),'--allow-download'];subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(min(remaining+60,OUTER_SECONDS))+'s',*cmd],cwd=root,env=env,check=True)"""
  (ROOT/f'dist/aimo-kaggle-12288-partition-{owner.lower()}.ipynb').write_text(json.dumps(notebook(f'# Partition {owner} [{start},{end})',payload,[f'MODEL={MODEL!r}\nREVISION={REVISION!r}',pre,prod]),ensure_ascii=False,indent=1)+'\n',encoding='utf8')
if __name__=='__main__': main()
