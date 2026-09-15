"""Audit closed A/B archives without copying activation payloads."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from research._activation_store import completed_manifest
from research._activation_store import plan_cases
from research._collector import raw_families

def main():
 p=argparse.ArgumentParser(); p.add_argument('--a',type=Path,required=True); p.add_argument('--b',type=Path,required=True); p.add_argument('--selection',type=Path,required=True); p.add_argument('--originals',type=Path,required=True); p.add_argument('--variations',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
 ids=json.loads(a.selection.read_text())['case_ids']; universe=plan_cases(json.loads(a.originals.read_text()),json.loads(a.variations.read_text())); by_id={x['case_id']:x for x in universe}; raw=raw_families(universe); ranges={'A':ids[134:282],'B':ids[282:432]}; rows={}; report={'format':1,'owners':{},'canonical_policy':'attempts remain distinct; no automatic replacement of capped archives','stops':{'eos':0,'max_new_tokens':0,'time_budget':0}}
 collector=hashlib.sha256(Path(__file__).parents[1].joinpath('research/_collector.py').read_bytes()).hexdigest(); store=hashlib.sha256(Path(__file__).parents[1].joinpath('research/_activation_store.py').read_bytes()).hexdigest(); allowed={'eos','max_new_tokens','time_budget'}
 for owner,directory in [('A',a.a),('B',a.b)]:
  found=[]
  for path in sorted((directory/'cases').glob('*.h5')):
   manifest=completed_manifest(path); case=manifest['case_id']; digest=hashlib.sha256(path.read_bytes()).hexdigest()
   if case not in ranges[owner]: raise ValueError(f'{owner} foreign case {case}')
   if case in rows: raise ValueError(f'duplicate case across owners: {case}')
   model=manifest.get('model',{})
   expected=by_id.get(case); expected_raw=expected and expected['family_id'] in raw and expected['variant_id'] in {'original','v01','v02'}
   if manifest['max_new_tokens']!=12288 or (model.get('model'),model.get('revision'),model.get('dtype'))!=('deepseek-ai/DeepSeek-R1-0528-Qwen3-8B','6e8885a6ff5c1dc5201574c8fd700323f23c25fa','float16') or manifest.get('collector_sha256')!=collector or manifest.get('store_sha256')!=store or manifest.get('max_prompt_tokens')!=8192 or manifest.get('selection_seed')!=20260910 or manifest.get('do_sample') is not False or manifest.get('temperature')!=1.0 or manifest.get('raw_subset')!=expected_raw or manifest.get('input_sha256')!=hashlib.sha256(expected['text'].encode()).hexdigest() or manifest['stop_reason'] not in allowed: raise ValueError(f'wrong identity {case}')
   rows[case]={'owner':owner,'sha256':digest,'stop_reason':manifest['stop_reason'],'generated_tokens':manifest['generated_tokens']}; found.append(case); report['stops'][manifest['stop_reason']]=report['stops'].get(manifest['stop_reason'],0)+1
  expected=ranges[owner]; prefix=expected[:len(found)]
  if found!=prefix: raise ValueError(f'{owner} closed manifests have a hole or wrong order')
  report['owners'][owner]={'closed_case_ids':found,'remaining_case_ids':expected[len(found):]}
 report['closed_case_count']=len(rows); a.out.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__': main()
