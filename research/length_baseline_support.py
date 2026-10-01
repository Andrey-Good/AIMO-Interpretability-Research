"""Private records and exact source/code identity; no source activations read."""
import hashlib
import json
import os
import time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.runtime/length-baseline-study-v1'
STUDY=ROOT/'experiments/length-baseline-study-v1'
GEOMETRY=Path('C:/Dev/AIMO-geometry-gru-study')
FREEZE=GEOMETRY/'.runtime/geometry-gru-study-v2/input-freeze.json'
FREEZE_SHA='ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
CODE=[ROOT/'research'/f'length_baseline_{n}.py' for n in ('features','predictor','experiment','support')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def code_hashes():
    return {str(p.relative_to(ROOT)):digest(p) for p in CODE}


def rows_for(rows,ids):
    return [r for r in rows if r['family_id'] in set(ids)]


def prepare_data():
    if digest(FREEZE)!=FREEZE_SHA:
        raise ValueError('Frozen source digest changed')
    frozen=read(FREEZE);rows=[];meta_hashes={}
    for row in frozen['rows']:
        path=GEOMETRY/'.runtime/geometry-gru-study-v1/cases'/row['case_id'].replace(':','__')/'meta.json'
        m=read(path)
        if m['source_sha256']!=row['sha256'] or m['generated_tokens']!=int(row['generated_tokens']):
            raise ValueError('Private length metadata mismatch')
        rows.append(dict(case_id=row['case_id'],family_id=row['family_id'],
                         label=int(row['historical_robust']=='True'),response_tokens=m['generated_tokens'],
                         prompt_tokens=m['prompt_tokens']))
        meta_hashes[row['case_id']]=digest(path)
    if len(rows)!=426 or len({r['family_id'] for r in rows})!=72:
        raise ValueError('Frozen membership changed')
    if any(r['prompt_tokens']<=0 or r['response_tokens']<=0 for r in rows):
        raise ValueError('Invalid length')
    value=dict(rows=rows,folds=frozen['folds'],prior_417_case_ids=frozen['prior_417_case_ids'],
               source_freeze_sha256=FREEZE_SHA,source_meta_hashes=meta_hashes)
    save(CACHE/'length-data.json',value)
    return value


class Deadline:
    def __init__(self): self.start=time.monotonic()
    def check(self):
        if time.monotonic()-self.start>=890: raise TimeoutError('CPU series budget reached')
