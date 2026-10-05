"""Isolated four-hour continuation IO, immutable reference and owned Windows jobs."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,time,shutil
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'4')
ROOT=Path(__file__).resolve().parents[1]
REFERENCE=Path('C:/Dev/AIMO-phase-summary-study')
DATA_CACHE=REFERENCE/'.runtime/phase-summary-study-v1'
SOURCE=Path('C:/Dev/AIMO-Interpretability-Challenge-2026')
CORPUS=SOURCE/'data/eos-corpus'
FREEZE=Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA='ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
CACHE=ROOT/'.runtime/phase-summary-adaptive-v1'
STUDY=ROOT/'experiments/phase-summary-adaptive-v1'
BUDGET_POLICY=dict(experiment_id='phase-summary-adaptive-v1',budget_seconds=14400,
 anchor='first approved scientific training launch after preparation/resource checks',
 automatic_extension=False,final_reserve_seconds=3600)
CODE=[ROOT/'research'/('phase_adaptive_'+n+'.py') for n in ('features','predictor','experiment','support')]
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def atomic_replace(source,target):
    # Windows readers (including scanners) can briefly deny replacement. Retry
    # only the same completed IO operation; no optimizer step is repeated.
    for delay in (0,.02,.05,.1,.25,.5,1):
        if delay:time.sleep(delay)
        try:return Path(source).replace(target)
        except PermissionError:
            if delay==1:raise

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()

def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)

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
        if (CACHE/'STOP_REQUESTED').exists():raise InterruptedError('User stop requested; preserve partial continuation attempts')
        if time.time()+reserve>=self.deadline:raise TimeoutError('Separate4h continuation budget/reserve exhausted; no extension')
    def remaining(self):return max(0,self.deadline-time.time())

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

def save(path,value):
    path=Path(path).resolve()
    if not (path.is_relative_to(CACHE.resolve()) or path.is_relative_to(STUDY.resolve())):
        raise RuntimeError('Continuation writer cannot modify accepted reference or other workspace')
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');atomic_replace(tmp,path)

def code_hashes():return {str(p.relative_to(ROOT)):digest(p) for p in CODE+[ROOT/'research/geometry_gru_support.py',ROOT/'research/length_removed_predictor.py']}

def validate_budget(actual,anchor):
    if (actual!=anchor or any(actual.get(k)!=v for k,v in BUDGET_POLICY.items())
        or actual.get('absolute_deadline_unix',0)-actual.get('started_unix',0)!=14400):
        raise RuntimeError('Continuation must retain its own immutable4h anchor; original study is never extended')

def anchor_budget():
    if (CACHE/'STOP_REQUESTED').exists():raise InterruptedError('User stop requested before anchor; no scientific launch')
    path=CACHE/'budget.json';gate=read(CACHE/'root-run-gate.json')
    if path.exists():
        anchor=read(CACHE/'budget-anchor.json');validate_budget(read(path),anchor)
        if gate.get('budget_anchor_sha256')!=digest(CACHE/'budget-anchor.json'):raise RuntimeError('New budget anchor hash changed')
        return anchor
    if (CACHE/'budget-anchor.json').exists():raise RuntimeError('Missing current budget cannot be reanchored')
    if gate.get('approved') is not True or not gate.get('allow_first_anchor'):raise RuntimeError('Root-approved first scientific launch required to anchor new budget')
    started=time.time();b=dict(BUDGET_POLICY,started_unix=started,absolute_deadline_unix=started+14400)
    save(path,b);save(CACHE/'budget-anchor.json',b)
    gate.update(budget_anchor_sha256=digest(CACHE/'budget-anchor.json'),allow_first_anchor=False)
    save(CACHE/'root-run-gate.json',gate);return b

def verify_reference(full_arrays=False):
    manifest=read(CACHE/'readonly-reference.json')
    for path,sha in manifest['files_sha256'].items():
        if digest(REFERENCE/path)!=sha:raise RuntimeError('Accepted read-only reference changed: '+path)
    if full_arrays:
        for name,sha in read(DATA_CACHE/'preparation-receipt.json')['array_sha256'].items():
            if digest(DATA_CACHE/name)!=sha:raise RuntimeError('Old prepared array changed')
        for name,sha in read(DATA_CACHE/'fixed-log-cache-receipt.json')['arrays_sha256'].items():
            if digest(DATA_CACHE/'fixed-log-cache'/name)!=sha:raise RuntimeError('Old fixed log array changed')
    return manifest

def require_gate(stage):
    if (CACHE/'STOP_REQUESTED').exists():raise InterruptedError('User stop requested; new launch denied')
    p=read(CACHE/'neutral-pre-review-packet.json');g=read(CACHE/'root-run-gate.json')
    if (g.get('approved') is not True or stage not in g.get('allowed_stages',[])
        or g.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or not g.get('fresh_sol_review') or not g.get('remarks_delivered_to_user')
        or p['code_hashes']!=code_hashes() or p['budget_policy']!=BUDGET_POLICY
        or p['input_freeze_sha256']!=digest(FREEZE)
        or p['reference_manifest_sha256']!=digest(CACHE/'readonly-reference.json')
        or p['frozen_proposals_sha256']!=digest(CACHE/'frozen-proposals.json')
        or p['training_math_proof_sha256']!=digest(CACHE/'training-math-proof.json')
        or p['preparation_receipt_sha256']!=digest(CACHE/'preparation-receipt.json')
        or p['plan_sha256']!=digest(STUDY/'PLAN_RU.md')):
        raise RuntimeError('New matching PRE/root gate required; previous study gate confers no continuation permission')
    resource=read(CACHE/'root-resource-gate.json')
    forecast=read(CACHE/'resource-forecast.json')
    if (resource.get('approved') is not True or resource.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or resource.get('forecast_sha256')!=digest(CACHE/'resource-forecast.json')
        or resource.get('maximum_actual_fits')!=40 or resource.get('hard_final_reserve_seconds')!=3600
        or forecast.get('fits_new4h_budget') is not True or forecast.get('budget_seconds')!=14400
        or forecast.get('total_cap_sensitive_reservation_seconds',14400)>=14400):
        raise RuntimeError('New affirmative resource admission required')
    verify_reference(full_arrays=True)
    if (CACHE/'STOP_REQUESTED').exists():raise InterruptedError('User stop requested during input checks; no scientific launch')
    if (CACHE/'budget.json').exists():
        validate_budget(read(CACHE/'budget.json'),read(CACHE/'budget-anchor.json'))
        if g.get('budget_anchor_sha256')!=digest(CACHE/'budget-anchor.json'):raise RuntimeError('Anchor binding differs')
    return p

def require_fit_permission(context,config):
    p=read(CACHE/'neutral-pre-review-packet.json');g=read(CACHE/'root-run-gate.json')
    if (CACHE/'selection-freeze.json').exists():raise RuntimeError('All parameter choices closed; no new fit')
    if (g.get('approved') is not True or g.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
        or p['code_hashes']!=code_hashes() or g.get('maximum_actual_fits')!=40):raise RuntimeError('New actual fit denied')
    fold=context['outer_fold'];cfg=read(CACHE/'folds'/str(fold)/'proposed-config.json')
    if context['stage']=='adaptive_inner':
        if canonical(config)!=canonical(cfg):raise RuntimeError('Only exact frozen ownfold hypothesis may train')
    elif context['stage']=='outer_refit':
        locked=read(CACHE/'algorithm-selection-freeze.json')
        if len(locked)!=10 or {x['fold'] for x in locked}!=set(range(1,11)):raise RuntimeError('All10 choices must freeze before refit')
        own=next(x['record']['config'] for x in locked if x['fold']==fold)
        if canonical(config)!=canonical(own):raise RuntimeError('Outer refit differs from own frozen inner selection')
    else:raise RuntimeError('No fixed training/search or extra hypothesis authorized')
    if len(list((CACHE/'fits').glob('*/receipt.json')))>=40:raise RuntimeError('Maximum40new actual fits reached')
    if shutil.disk_usage(CACHE).free<8*1024**3:raise RuntimeError('Private8GiB disk reserve insufficient')
    verify_reference(False)
    anchor=read(CACHE/'budget-anchor.json');validate_budget(read(CACHE/'budget.json'),anchor)
    if g.get('budget_anchor_sha256')!=digest(CACHE/'budget-anchor.json'):raise RuntimeError('Anchor binding changed')
    Limit(anchor['absolute_deadline_unix']).check(reserve=3600)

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
    validate_budget(budget,read(CACHE/'budget-anchor.json'))
    job=WindowsTrainingJob();proc=None;assigned=False
    with (CACHE/'run.log').open('a',encoding='utf-8') as log:
        try:
            proc=subprocess.Popen([sys.executable,'-m','research.phase_adaptive_experiment']+command,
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
