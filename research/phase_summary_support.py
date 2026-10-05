"""Private IO, fixed membership, reviewed launch and Windows process ownership."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shutil

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'4')
ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('C:/Dev/AIMO-Interpretability-Challenge-2026')
CORPUS=SOURCE/'data/eos-corpus'
FREEZE=Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA='ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
CACHE=ROOT/'.runtime/phase-summary-study-v1'
STUDY=ROOT/'experiments/phase-summary-study-v1'
ORIGINAL_BUDGET=dict(started_unix=1791132439.9424725,absolute_deadline_unix=1791175639.9424725,
    budget_seconds=43200,anchor='first scientific pilot',automatic_extension=False)
CODE=[ROOT/'research'/('phase_summary_'+n+'.py') for n in ('features','predictor','experiment','support')]

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def atomic_replace(source,target):
    # Windows readers (including scanners) can briefly deny replacement. Retry
    # only the same completed IO operation; no optimizer step is repeated.
    for delay in (0,.02,.05,.1,.25,.5,1):
        if delay:time.sleep(delay)
        try:return Path(source).replace(target)
        except PermissionError:
            if delay==1:raise
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');atomic_replace(tmp,path)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def code_hashes():return {str(p.relative_to(ROOT)):digest(p) for p in CODE+[ROOT/'research/geometry_gru_support.py',ROOT/'research/length_removed_predictor.py']}
def snapshot():
    if digest(FREEZE)!=FREEZE_SHA:raise ValueError('Original input-freeze bytes changed')
    d=read(FREEZE)
    assert len(d['rows'])==426 and len(d['family_labels'])==72 and len(d['folds'])==10
    assert len({r['case_id'] for r in d['rows']})==426
    for fold in d['folds']:
        assert not set(fold['train'])&set(fold['validation'])
        assert not set(fold['train']+fold['validation'])&set(fold['test'])
    assert sorted(f for fold in d['folds'] for f in fold['test'])==sorted(d['family_labels'])
    return d
class Limit:
    def __init__(self,deadline):self.deadline=deadline
    def check(self,reserve=0):
        if time.time()+reserve>=self.deadline:raise TimeoutError('Original 12h budget exhausted; no extension')
    def remaining(self):return max(0,self.deadline-time.time())
def require_gate(stage):
    packet=CACHE/'neutral-pre-review-packet.json';p=read(packet);gate=read(CACHE/'root-run-gate.json')
    validate_budget(read(CACHE/'budget.json'),p.get('original_budget'))
    if (gate.get('approved') is not True or stage not in gate.get('allowed_stages',[])
        or gate.get('packet_sha256')!=digest(packet) or not gate.get('fresh_sol_review')
        or not gate.get('remarks_delivered_to_user') or p['code_hashes']!=code_hashes()
        or p.get('plan_sha256')!=digest(STUDY/'PLAN_RU.md')
        or p['input_freeze_sha256']!=digest(FREEZE)
        or p['preparation_receipt_sha256']!=digest(CACHE/'preparation-receipt.json')):
        raise RuntimeError('Fresh matching review and root gate required before any scientific fit')
    if p.get('fixed_log_cache_receipt_sha256')!=digest(CACHE/'fixed-log-cache-receipt.json'):
        raise RuntimeError('Exact fixed-log cache receipt differs from reviewed packet')
    for name,sha in read(CACHE/'preparation-receipt.json')['array_sha256'].items():
        if digest(CACHE/name)!=sha:raise RuntimeError('Prepared array bytes differ from frozen receipt')
    for name,sha in read(CACHE/'fixed-log-cache-receipt.json')['arrays_sha256'].items():
        if digest(CACHE/'fixed-log-cache'/name)!=sha:raise RuntimeError('Fixed arithmetic cache bytes differ from reviewed receipt')
    if stage not in ('pilot','calibration','study','longer','adaptive','finalize'):raise ValueError(stage)
    if stage not in ('pilot','calibration'):
        resource=read(CACHE/'root-resource-gate.json')
        validate_resource_gate(resource,p,digest(packet),digest(CACHE/'pilot-receipt.json'),
            read(CACHE/'budget.json'),read(CACHE/'resource-forecast-resident.json'),digest(CACHE/'resource-forecast-resident.json'),
            calibration_sha=digest(CACHE/'resident-calibration-receipt.json'))
    return p
def validate_resource_gate(gate,packet,packet_sha,pilot_sha,budget,forecast,forecast_sha,now=None,calibration_sha=None):
    now=time.time() if now is None else now
    if (gate.get('approved') is not True or gate.get('full_series_approved') is not True
        or gate.get('packet_sha256')!=packet_sha or gate.get('pilot_receipt_sha256')!=pilot_sha
        or gate.get('plan_sha256')!=packet.get('plan_sha256')
        or gate.get('forecast_sha256')!=forecast_sha
        or gate.get('absolute_deadline_unix')!=budget['absolute_deadline_unix']
        or gate.get('candidate_names')!=[c['name'] for c in packet['candidates']]
        or gate.get('workload_mode')!='anytime_endpoint_major'
        or gate.get('calibration_receipt_sha256')!=calibration_sha or calibration_sha is None
        or forecast.get('calibration_receipt_sha256')!=calibration_sha
        or forecast.get('packet_sha256')!=packet_sha
        or forecast.get('absolute_deadline_unix')!=budget['absolute_deadline_unix']
        or forecast.get('core_fits_within_remaining_budget') is not True
        or forecast.get('generated_unix',now)>now
        or now>=budget['absolute_deadline_unix']):
        raise RuntimeError('Affirmative current packet/plan/pilot/deadline/workload resource gate required')
def require_fit_permission(context,config):
    # Cheap checks before EACH actual fit; full input checks occur at stage entry.
    gate=read(CACHE/'root-run-gate.json');packet=read(CACHE/'neutral-pre-review-packet.json')
    if (CACHE/'selection-freeze.json').exists():raise RuntimeError('Parameter selection closed; no fit after outer metrics are revealed')
    if shutil.disk_usage(CACHE).free<8*1024**3:raise RuntimeError('Private artifact disk reserve below8GiB; preserve completed work and stop')
    stage=context['stage'] if context['stage'] in ('pilot','calibration') else 'full_series'
    if (gate.get('approved') is not True or gate.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or packet['code_hashes']!=code_hashes()
        or (stage=='full_series' and gate.get('full_series_approved') is not True)):
        raise RuntimeError('Actual fit denied by root scope/code gate')
    if stage=='pilot' and gate.get('scope')!='pilot_only':raise RuntimeError('Pilot must have explicit bounded scope')
    if stage=='calibration':
        if gate.get('scope')!='calibration_only' or config not in packet.get('calibration',{}).get('configs',[]):
            raise RuntimeError('Calibration scope/config differs from the reviewed bounded packet')
    maximum=gate.get('maximum_actual_fits')
    if not isinstance(maximum,int) or len(list((CACHE/'fits').glob('*/receipt.json')))>=maximum:
        raise RuntimeError('Actual fit count reaches root-approved maximum; no silent expansion')
def anchor_budget():
    path=CACHE/'budget.json'
    if path.exists():
        budget=read(path)
        packet_path=CACHE/'neutral-pre-review-packet.json'
        if packet_path.exists() and read(packet_path).get('original_budget') is not None:
            validate_budget(budget,read(packet_path)['original_budget'])
        return budget
    if (CACHE/'neutral-pre-review-packet.json').exists() and read(CACHE/'neutral-pre-review-packet.json').get('original_budget') is not None:
        raise RuntimeError('Original budget missing; its anchor cannot be recreated')
    started=time.time();d=dict(started_unix=started,absolute_deadline_unix=started+12*3600,
                              budget_seconds=12*3600,anchor='first scientific pilot',automatic_extension=False)
    save(path,d);return d
def validate_budget(actual,original):
    if (original!=ORIGINAL_BUDGET or actual!=original or actual.get('automatic_extension') is not False
        or actual.get('budget_seconds')!=43200
        or actual.get('absolute_deadline_unix',0)-actual.get('started_unix',0)!=43200):
        raise RuntimeError('Budget must equal immutable reviewed original12h anchor and deadline')
def gpu_gate():
    import torch
    free,total=torch.cuda.mem_get_info()
    if free<2500*1024**2:raise RuntimeError('Less than reserved 2500 MiB available before fit')
    # Limit allocations to currently free VRAM minus the reserve; do not touch other processes.
    fraction=allocator_fraction(free,total)
    torch.cuda.set_per_process_memory_fraction(fraction)
    return dict(free_bytes=free,total_bytes=total,reserve_bytes=2500*1024**2)
def allocator_fraction(free,total,reserve=2500*1024**2):
    if free<=reserve or total<=0 or free>total:raise RuntimeError('GPU reserve leaves no valid positive allocator capacity')
    return (free-reserve)/total
def journal(value):
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(canonical(value)+'\n')
def supervised(command,stage):
    from research.geometry_gru_support import WindowsTrainingJob,wait_to_deadline,process_alive
    require_gate(stage)
    oldpath=CACHE/'supervisor.json'
    if oldpath.exists():
        old=read(oldpath)
        if any(process_alive(old.get(k)) for k in ('supervisor_pid','child_pid')):
            raise RuntimeError('Owned previous process still live; no duplicate launch')
        if old.get('status')=='running':raise RuntimeError('Unknown previous child death; inspect checkpoint before explicit resume')
        journal(dict(type='previous_supervisor',receipt=old))
    budget=anchor_budget();deadline=budget['absolute_deadline_unix'];Limit(deadline).check()
    validate_budget(budget,read(CACHE/'neutral-pre-review-packet.json')['original_budget'])
    job=WindowsTrainingJob();proc=None;assigned=False
    with (CACHE/'run.log').open('a',encoding='utf-8') as log:
        try:
            proc=subprocess.Popen([sys.executable,'-m','research.phase_summary_experiment']+command,
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            owned=job.assign_and_resume(proc)
            assigned=True
            receipt=dict(status='running',stage=stage,supervisor_pid=os.getpid(),child_pid=proc.pid,
                started_unix=time.time(),hard_deadline_unix=deadline,command=command,windows_job=owned,
                packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'))
            save(oldpath,receipt)
            receipt.update(wait_to_deadline(proc,deadline,job))
        finally:
            if proc is not None and proc.poll() is None:
                if assigned:job.terminate()
                else:proc.kill();proc.wait(timeout=30)
            job.terminate();job.close()
            if 'receipt' in locals():
                receipt['owned_job_cleanup_complete']=True;save(oldpath,receipt)
    return receipt
