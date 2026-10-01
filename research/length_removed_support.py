"""Private IO and immutable source boundaries for the length shortcut study."""
from __future__ import annotations
import hashlib
import json
import os
import time
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '4')
ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('C:/Dev/AIMO-geometry-gru-study')
FREEZE = SOURCE / '.runtime/geometry-gru-study-v2/input-freeze.json'
DATA = SOURCE / '.runtime/geometry-gru-study-v1/cases'
CACHE = ROOT / '.runtime/length-removed-predictors-v1'
STUDY = ROOT / 'experiments/length-removed-predictors-v1'
CODE = [ROOT / 'research' / ('length_removed_' + n + '.py') for n in ('features','predictor','experiment','support')]

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()

def code_hashes():
    return {str(p.relative_to(ROOT)): digest(p) for p in CODE+[ROOT/'research/geometry_gru_support.py']}

def snapshot():
    data = read(FREEZE)
    assert len(data['rows']) == 426 and len(data['family_labels']) == 72
    assert len(data['folds']) == 10 and set(data['family_labels'].values()) == {0,1}
    assert len({r['case_id'] for r in data['rows']}) == 426
    for f in data['folds']:
        assert not (set(f['train']) & set(f['validation']))
        assert not (set(f['train'] + f['validation']) & set(f['test']))
    assert sorted(x for f in data['folds'] for x in f['test']) == sorted(data['family_labels'])
    return data

class Limit:
    def __init__(self, hours=4,deadline=None):
        self.deadline = time.monotonic()+min(hours*3600,max(0,deadline-time.time())) if deadline else time.monotonic()+hours*3600
    def check(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Reviewed wall budget exhausted; stop without extension')

def require_gate(phase='pilot'):
    packet_path = CACHE/'neutral-pre-review-packet.json'
    gate = read(CACHE/'root-run-gate.json'); packet = read(packet_path)
    if (gate.get('packet_sha256') != digest(packet_path) or not gate.get('fresh_sol_review')
        or not gate.get('remarks_delivered_to_user') or packet['code_hashes'] != code_hashes()
        or packet['input_freeze_sha256'] != digest(FREEZE)):
        raise RuntimeError('Fresh reviewed code/input and root gate are required')
    if packet['prepared_sha256'] != digest(CACHE/'prepared.npz'):
        raise RuntimeError('Prepared representations changed after review')
    if packet['preparation_receipt_sha256'] != digest(CACHE/'preparation-receipt.json'):
        raise RuntimeError('Read-only source array hash manifest changed after review')
    if phase=='run':
        resource=read(CACHE/'root-resource-gate.json');pilot=read(CACHE/'pilot-receipt.json')
        if (pilot.get('status')!='completed_awaiting_root_resource_gate' or not pilot['forecast']['fits_within_remaining_budget']
            or resource.get('packet_sha256')!=digest(packet_path) or resource.get('pilot_receipt_sha256')!=digest(CACHE/'pilot-receipt.json')
            or resource.get('launch_full_series') is not True):
            raise RuntimeError('Measured pilot forecast and separate root resource gate are required')
        remaining=read(CACHE/'budget-anchor.json')['deadline_unix']-time.time()
        if remaining<pilot['forecast']['remaining_forecast_seconds']+pilot['forecast']['required_margin_seconds']:
            raise RuntimeError('Pilot forecast no longer fits remaining original wall budget')
    return packet

def verify_source_arrays():
    receipt=read(CACHE/'preparation-receipt.json')
    for item in receipt['cache_arrays']:
        path=DATA/item['case_id'].replace(':','__')/item['array']
        if digest(path)!=item['sha256']:
            raise RuntimeError('Read-only source arrays changed since reviewed preparation')

def terminal_failure(receipt,phase):
    for path in (CACHE/'fit-attempts').glob('*.json'):
        value=read(path)
        if value['status']=='started':
            value.update(status='interrupted_external_process',finished_unix=time.time(),reason=receipt['status'])
            save(path,value)
    save(STUDY/'result.json',dict(status=receipt['status'],phase=phase,complete=False,terminal_receipt=receipt,
        private_partial_oof=str(CACHE/'oof.jsonl'),unstarted_arms='not-run; plan preserved in packet'))

def owned_child(command,env,deadline,log,receipt,job_factory=None):
    """A failed assignment kills/waits our suspended child even if it never joined Job."""
    import subprocess
    from research.geometry_gru_support import WindowsTrainingJob,wait_to_deadline
    job=None;process=None
    try:
        job=(job_factory or WindowsTrainingJob)()
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW|0x4)
        receipt['child_pid']=process.pid;receipt['created_unix']=time.time()
        receipt['owned_job']=job.assign_and_resume(process)
        receipt.update(wait_to_deadline(process,deadline,job))
        if receipt['status']=='exited': receipt['status']='completed' if receipt['returncode']==0 else 'failed_nonzero_exit'
    except BaseException as error:
        receipt.update(status='failed_launch_or_supervisor',error_type=type(error).__name__,error=str(error),finished_unix=time.time())
        if process is not None and process.poll() is None:
            process.kill();process.wait(timeout=30)
        receipt['returncode']=process.returncode if process is not None else None
    finally:
        if process is not None and process.poll() is None:
            process.kill();process.wait(timeout=30)
        receipt['owned_job_members_before_close']=job.active_processes() if job is not None else None
        if job is not None:
            if receipt['owned_job_members_before_close']: job.terminate()
            receipt['owned_job_members_after_cleanup']=job.active_processes()
            job.close()
        receipt['own_child_stopped']=process is None or process.poll() is not None
        receipt['cleanup_finished_unix']=time.time()
    return receipt

def supervise(device,hours,phase='pilot'):
    """Own Windows job only; hard wall deadline also covers CPU aggregation."""
    import subprocess
    import sys
    packet=require_gate(phase)
    if hours>packet['protocol']['resources']['proposed_hours']: raise ValueError('Unapproved budget extension')
    receipt_path=CACHE/(phase+'-supervisor.json')
    if receipt_path.exists() or (phase=='run' and (CACHE/'oof.jsonl').exists()):
        raise RuntimeError('Existing run evidence; do not blindly duplicate or overwrite')
    anchor_path=CACHE/'budget-anchor.json'
    if phase=='pilot':
        if anchor_path.exists(): raise RuntimeError('Prior pilot budget anchor exists; no automatic restart')
        save(anchor_path,dict(started_unix=time.time(),deadline_unix=time.time()+hours*3600,hours=hours,packet_sha256=digest(CACHE/'neutral-pre-review-packet.json')))
    anchor=read(anchor_path)
    deadline=min(anchor['deadline_unix'],time.time()+1200) if phase=='pilot' else anchor['deadline_unix']
    if deadline<=time.time(): raise TimeoutError('Original total wall budget exhausted')
    env=os.environ.copy();env['AIMO_LENGTH_SUPERVISED']=phase;env['AIMO_LENGTH_DEADLINE']=str(deadline);env['PYTHONUTF8']='1'
    receipt=dict(status='running',phase=phase,supervisor_pid=os.getpid(),started_unix=time.time(),deadline_unix=deadline,packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'))
    save(receipt_path,receipt)
    with (CACHE/(phase+'.log')).open('w',encoding='utf-8') as log:
        receipt=owned_child([sys.executable,'-m','research.length_removed_experiment',phase,'--device',device,'--hours',str(hours)],env,deadline,log,receipt)
    save(receipt_path,receipt)
    if receipt['status']!='completed':terminal_failure(receipt,phase)
    return receipt
