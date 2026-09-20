import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'deepseek-ai/DeepSeek-R1-0528-Qwen3-8B'
REVISION = '6e8885a6ff5c1dc5201574c8fd700323f23c25fa'
CAP = 32768
FILES = ['research/__init__.py','research/_activation_store.py','research/_collector.py','research/_support.py','research/experiment.py','research/features.py','research/predictor.py','data/collection_original_tasks.json','variations_tasks.json','experiments/long-retry-32768-20260919/immutable-selection.json']

def cell(lines):
    return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':[line+'\n' for line in lines]}

def closed_case_status(result, manifest, free):
    assert result['errors'] == 0, result
    assert manifest['stop_reason'] in ('eos', 'max_new_tokens'), manifest
    assert 0 < manifest['generated_tokens'] <= CAP, manifest
    assert min(free) >= 1024**3, free
    return {'status':'valid_closed_finite_case','observed_generated_tokens':manifest['generated_tokens'],'stop_reason':manifest['stop_reason'],'full_cap_memory_tested':manifest['generated_tokens']==CAP and manifest['stop_reason']=='max_new_tokens','free_after_case':free}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--second-only', action='store_true')
    parser.add_argument('--case-ids', help='comma-separated audited capped case IDs for an isolated retry')
    parser.add_argument('--output', type=Path, help='output notebook path for --case-ids')
    args = parser.parse_args()
    if args.case_ids and args.second_only:
        parser.error('--case-ids and --second-only are mutually exclusive')
    custom_ids = args.case_ids.split(',') if args.case_ids else None
    if custom_ids and (not args.output or any(not item for item in custom_ids)):
        parser.error('--case-ids needs nonempty IDs and --output')
    payload = {name:(ROOT/name).read_text(encoding='utf8') for name in FILES}
    boot = ["import json,os,subprocess,sys,time", "from pathlib import Path", "import h5py,numpy as np,torch", "JOB_DEADLINE=time.monotonic()+30000", "assert torch.cuda.is_available() and torch.cuda.device_count()==2", "env={**os.environ,'HF_HOME':'/tmp/aimo-hf'}", "root=Path('/kaggle/working/aimo-long-retry-src')", "for n,t in json.loads(PAYLOAD).items():", " q=root/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(t,encoding='utf8')", "sys.path.insert(0,str(root))", "subprocess.run([sys.executable,'-m','pip','install','--upgrade','--no-cache-dir','transformers==5.13.0','tokenizers==0.22.2','huggingface-hub==1.22.0'],check=True,env=env)"]
    selected = custom_ids if custom_ids else None
    selection_cell = (f"selection={{'active_case_ids':{selected!r},'new_max_new_tokens':32768}}" if selected else "selection=json.loads((root/'experiments/long-retry-32768-20260919/immutable-selection.json').read_text())")
    pre = ["from transformers import AutoConfig", "from research._activation_store import completed_manifest", "from research import _support as io", selection_cell, "assert selection['new_max_new_tokens']==32768 and selection['active_case_ids']", f"cfg=AutoConfig.from_pretrained({MODEL!r},revision={REVISION!r},trust_remote_code=False)", "assert cfg.max_position_embeddings>=32768", f"assert io.validate_rope_scaling({MODEL!r},{REVISION!r},cfg)['effective']['attention_factor']==1.0", "baseline=list(Path('/kaggle/input').rglob('balanced-batch-0000/cases/*.h5'));eos=list(Path('/kaggle/input').rglob('real-pilot-12288/cases/f6b230ca194e4__original.h5'))", "assert baseline and eos,{'baseline':len(baseline),'eos':len(eos)}", "assert completed_manifest(baseline[0])['stop_reason'] in ('eos','max_new_tokens') and completed_manifest(eos[0])['stop_reason'] in ('eos','max_new_tokens')", "print(json.dumps({'context':cfg.max_position_embeddings,'active':selection['active_case_ids']},indent=2))"]
    def run(out, ids, extra='[]'):
        return [f"spec=root/'data/{out}.json';spec.write_text(json.dumps({{'format':1,'case_ids':{ids}}}))", "remaining=int(JOB_DEADLINE-time.monotonic());assert remaining>60,remaining", f"cmd=[sys.executable,'-m','research.experiment','collect','--out','/kaggle/working/{out}','--originals',str(root/'data/collection_original_tasks.json'),'--variations',str(root/'variations_tasks.json'),'--case-selection',str(spec),*{extra},'--two-gpu-shard','--dtype','float16','--model',{MODEL!r},'--revision',{REVISION!r},'--max-new-tokens','32768','--max-seconds',str(remaining),'--min-free-bytes',str(1024**3),'--allow-download'];assert not [arg for arg in cmd if arg.startswith(chr(39))],cmd", "z=subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(min(remaining+60,30600))+'s',*cmd],cwd=root,env=env,check=False);assert z.returncode==0,z.returncode", f"result=json.loads((Path('/kaggle/working/{out}')/'collection-result.json').read_text())", f"expected=set({ids});files={{completed_manifest(f)['case_id']:(f,completed_manifest(f)) for f in Path('/kaggle/working/{out}/cases').glob('*.h5')}};assert set(files).issubset(expected),{{'expected':sorted(expected),'actual':sorted(files)}};missing=sorted(expected-set(files))", "for f,m in files.values():\n with h5py.File(f) as h: assert all(np.isfinite(d[...]).all() for d in h.values() if np.issubdtype(d.dtype,np.floating)),f\n assert m['stop_reason'] in ('eos','max_new_tokens','time_budget') and 0<m['generated_tokens']<=32768,m", "free=[int(torch.cuda.mem_get_info(i)[0]) for i in range(2)]"]
    validation = ["assert result['errors']==0,result", "assert min(free)>=1024**3,free", "case_status={'status':'valid_closed_finite_cases' if not missing else 'partial_attempt_preserved','expected_case_ids':sorted(expected),'completed_case_ids':sorted(files),'missing_case_ids':missing,'per_case':[{'case_id':k,'generated_tokens':v[1]['generated_tokens'],'stop_reason':v[1]['stop_reason'],'full_cap_memory_tested':v[1]['generated_tokens']==32768 and v[1]['stop_reason']=='max_new_tokens'} for k,v in sorted(files.items())],'free_after_attempt':free}", "print(json.dumps(case_status,indent=2))"]
    if custom_ids:
        custom = [
            "out=Path('/kaggle/working/long-retry-32768-custom');spec=root/'data/long-retry-32768-custom.json';spec.write_text(json.dumps({'format':1,'case_ids':selection['active_case_ids']}));pilot_spec=root/'data/long-retry-32768-custom-pilot.json';pilot_spec.write_text(json.dumps({'format':1,'case_ids':selection['active_case_ids'][:2]}))",
            "def invoke(mode):\n remaining=int(JOB_DEADLINE-time.monotonic());assert remaining>60,remaining\n cmd=[sys.executable,'-m','research.experiment','collect','--out',str(out),'--originals',str(root/'data/collection_original_tasks.json'),'--variations',str(root/'variations_tasks.json'),'--case-selection',str(spec),*mode,'--two-gpu-shard','--dtype','float16','--model',"+repr(MODEL)+",'--revision',"+repr(REVISION)+",'--max-new-tokens','32768','--max-seconds',str(remaining),'--min-free-bytes',str(1024**3),'--allow-download'];assert not [arg for arg in cmd if arg.startswith(chr(39))],cmd\n z=subprocess.run(['timeout','--signal=TERM','--kill-after=60s',str(min(remaining+60,30600))+'s',*cmd],cwd=root,env=env,check=False);assert z.returncode==0,z.returncode\n return json.loads((out/'collection-result.json').read_text())",
            "pilot_result=invoke(['--pilot','--pilot-case-ids',str(pilot_spec)]);assert (out/'pilot-gate.json').is_file(),pilot_result;result=invoke(['--all-cases','--pilot-gate',str(out/'pilot-gate.json'),'--max-cases',str(len(selection['active_case_ids']))])",
            "expected=set(selection['active_case_ids']);files={completed_manifest(f)['case_id']:(f,completed_manifest(f)) for f in (out/'cases').glob('*.h5')};assert set(files).issubset(expected),{'expected':sorted(expected),'actual':sorted(files)};missing=sorted(expected-set(files))",
            "for f,m in files.values():\n with h5py.File(f) as h: assert all(np.isfinite(d[...]).all() for d in h.values() if np.issubdtype(d.dtype,np.floating)),f\n assert m['stop_reason'] in ('eos','max_new_tokens','time_budget') and 0<m['generated_tokens']<=32768,m",
            "free=[int(torch.cuda.mem_get_info(i)[0]) for i in range(2)]",
            *validation,
        ]
        cells = [cell(['PAYLOAD='+repr(json.dumps(payload))]), cell(boot), cell(pre), cell(custom), cell(["record={'status':'audited_capped_retry_attempted','case_ids':selection['active_case_ids'],'case_status':case_status}", "Path('/kaggle/working/long-retry-32768-custom-result.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))"])]
        output = args.output
    elif args.second_only:
        second = run('long-retry-32768-second-only', "[selection['active_case_ids'][1]]", "['--pilot-case-ids',str(spec),'--pilot']") + validation
        provenance = ["first_case_provenance={'script_version_id':351083562,'case_id':'f8166b30041eb:original','generated_tokens':18880,'stop_reason':'eos','closed_h5_finite':True}", "print(json.dumps(first_case_provenance,indent=2))"]
        cells = [cell(['PAYLOAD='+repr(json.dumps(payload))]), cell(boot), cell(pre), cell(provenance), cell(second), cell(["record={'status':'second_only_attempted','first_case_provenance':first_case_provenance,'second':case_status}", "Path('/kaggle/working/long-retry-32768-second-only-result.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))"])]
        output = ROOT/'dist'/'aimo-long-retry-32768-second-only.ipynb'
    else:
        gate = run('long-retry-32768-gate', "[selection['active_case_ids'][0]]", "['--pilot-case-ids',str(root/'data/long-retry-32768-gate.json'),'--pilot']") + validation
        rest = run('long-retry-32768-rest', "[selection['active_case_ids'][1]]") + validation
        cells = [cell(['PAYLOAD='+repr(json.dumps(payload))]), cell(boot), cell(pre), cell(gate), cell(rest)]
        output = ROOT/'dist'/'aimo-long-retry-32768-two-capped.ipynb'
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'cells':[{'cell_type':'markdown','metadata':{},'source':['# 32768 long retry\n','Historical H5 is provenance only; runtime uses verified original texts plus normal baseline/EOS inputs.\n']},*cells]}
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook,indent=2),encoding='utf8')
    print(output)

if __name__ == '__main__':
    main()
