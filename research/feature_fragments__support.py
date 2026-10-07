"""Private manifests, immutable new budget and owned process boundaries."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.runtime/feature-fragments-gru-v1'
STUDY = ROOT / 'experiments/feature-fragments-gru-v1'
SOURCE = Path('C:/Dev/AIMO-Interpretability-Challenge-2026/data/eos-corpus')
PRIOR = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v1/cases')
FREEZE = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA = 'ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
JOB_SOURCE = Path('C:/Dev/AIMO-geometry-gru-study/research/geometry_gru_support.py')
BUDGET_SECONDS, FINAL_RESERVE_SECONDS, PILOT_SECONDS = 43200, 3600, 3600
GPU_RESERVE_BYTES = 2500 * 1024**2
CODE = [ROOT / 'research' / ('feature_fragments_' + n + '.py') for n in ('features','predictor','experiment','_support')]
BASE_PACKET_SHA='c3d8a221804e74a2e8c6f604cc8c4cd8fc39abdbb41448b5c43036ee0b6a73c6'
BASE_PRE_SHA='e34aed3b97de16c53976bd83d822260f6a194669ca2bdf3a2df6323abf670cab'
ORIGINAL_BUDGET_SHA='1d7727eeda920a82c4efa5647dc00d1b0cce7e1afae1a09c5e002e55e367680a'
ORIGINAL_START=1791356871.5782664
ORIGINAL_END=1791400071.5782664
RECOVERY_ATTEMPT='attempt02'
DIAGNOSTIC_ATTEMPT='screen05'
DIAGNOSTIC_PLAN=STUDY/'SINGLE_INNER_CENTRAL_MOMENTS_PLAN_RU.md'

def active_attempt():
    attempt=os.environ.get('FEATURE_FRAGMENTS_ATTEMPT','attempt01')
    if attempt not in ('attempt01',RECOVERY_ATTEMPT,DIAGNOSTIC_ATTEMPT): raise RuntimeError('Unknown recovery attempt')
    return attempt

def attempt_suffix(): return '-'+RECOVERY_ATTEMPT if active_attempt()==RECOVERY_ATTEMPT else ''
def attempt_file(name):
    if active_attempt()==DIAGNOSTIC_ATTEMPT: return CACHE/'diagnostic'/DIAGNOSTIC_ATTEMPT/name
    return CACHE/'recovery'/RECOVERY_ATTEMPT/name if active_attempt()==RECOVERY_ATTEMPT else CACHE/name

def runtime_packet_path():
    if active_attempt()==DIAGNOSTIC_ATTEMPT: return attempt_file('neutral-pre-packet.json')
    return CACHE/'recovery-technical-packet.json' if active_attempt()==RECOVERY_ATTEMPT else CACHE/'neutral-pre-review-packet.json'

def diagnostic_scope():
    return read(CACHE/'diagnostic'/DIAGNOSTIC_ATTEMPT/'scope.json')

def file_snapshot(path,expected_sha=None,json_value=True):
    """Hash/parse the same bytes and retain their expected boundary stamp."""
    path=Path(path).resolve();before=stamp(path);data=path.read_bytes();after=stamp(path)
    if before!=after: raise RuntimeError('File changed while snapshotting: '+str(path))
    sha=hashlib.sha256(data).hexdigest()
    if expected_sha is not None and sha!=expected_sha: raise RuntimeError('Snapshot SHA mismatch: '+str(path))
    value=json.loads(data.decode('utf-8-sig')) if json_value else data
    return value,dict(path=str(path),sha256=sha,stamp=after)

def require_diagnostic_gate(stage,allow_archived_STOP=False):
    if stage!='diagnostic': raise RuntimeError('Single-inner attempt permits diagnostic only')
    packet,packet_entry=file_snapshot(runtime_packet_path())
    scope,scope_entry=file_snapshot(attempt_file('scope.json'),packet['scope_sha256'])
    b,budget_entry=file_snapshot(CACHE/'budget.json',ORIGINAL_BUDGET_SHA)
    checks,checks_entry=file_snapshot(attempt_file('CPU-checks.json'),packet['cpu_checks_sha256'])
    manifest,manifest_entry=file_snapshot(attempt_file('stage-manifest.json'),packet['stage_manifest_sha256'])
    _,plan_entry=file_snapshot(DIAGNOSTIC_PLAN,packet['plan_sha256'],False)
    _,helper_entry=file_snapshot(JOB_SOURCE,packet['job_source_sha256'],False)
    if (packet.get('stage')!='diagnostic' or packet.get('attempt_id')!=DIAGNOSTIC_ATTEMPT
        or packet.get('code_hashes')!=code_hashes()
        or packet.get('budget_sha256')!=ORIGINAL_BUDGET_SHA
        or b['started_unix']!=ORIGINAL_START or b['absolute_deadline_unix']!=ORIGINAL_END
        or b['budget_seconds']!=43200 or b['final_reserve_seconds']!=3600 or b['packet_sha256']!=BASE_PACKET_SHA
        or packet.get('input_freeze_sha256')!=digest(FREEZE)
        or packet.get('pilot_sha256')!=digest(CACHE/'recovery/attempt02/pilot-receipt.json')
        or packet.get('resource_packet_sha256')!=digest(CACHE/'recovery/attempt02/neutral-resource-packet.json')
        ):
        raise RuntimeError('Exact diagnostic code/data/resource/budget/CPU lineage required')
    if checks.get('failures') or checks.get('errors') or checks.get('source_code_hashes')!=code_hashes():
        raise RuntimeError('Passing current diagnostic CPU checks required')
    from research.feature_fragments_experiment import validate_diagnostic_scope
    validate_diagnostic_scope(scope)
    for e in packet['preserved_history']:
        if digest(e['path'])!=e['sha256']: raise RuntimeError('Prior experiment history mutation')
    review,review_entry=file_snapshot(attempt_file('fresh-pre-review.json'))
    gate,gate_entry=file_snapshot(attempt_file('root-run-gate.json'))
    if not (review.get('packet_sha256')==packet_entry['sha256']
        and review.get('model')=='GPT-6.1 Sol' and review.get('history')=='fork_none'
        and str(review.get('verdict','')).startswith(('READY','PASS','APPROVE'))
        and review.get('allowed_stages')==['diagnostic']
        and gate.get('approved') is True and gate.get('allowed_stages')==['diagnostic']
        and gate.get('packet_sha256')==packet_entry['sha256']
        and gate.get('fresh_review_sha256')==review_entry['sha256']
        and gate.get('remarks_delivered_to_user') is True
        and gate.get('resource_policy')=='best_effort_control_first_pair_prefix'
        and gate.get('unmeasured_validation_overhead_acknowledged') is True
        and gate.get('endpoint_names')==scope['endpoint_names']):
        raise RuntimeError('New exact fresh diagnostic PRE, remarks and resource gate required')
    if time.time()>=ORIGINAL_END-FINAL_RESERVE_SECONDS: raise TimeoutError('Original scientific budget exhausted')
    if (CACHE/'STOP').exists():
        if not allow_archived_STOP or digest(CACHE/'STOP')!=packet['prior_STOP_sha256']:
            raise RuntimeError('Active STOP differs from exact reviewed checkpoint STOP')
    # Only entries validated against these same byte snapshots may become the
    # guard baseline. A later closed gate can never replace this approved one.
    return dict(packet,_packet_entry=packet_entry,_budget=b,_stage_manifest=manifest,
        _boundary_entries=[packet_entry,gate_entry,review_entry,scope_entry,budget_entry],
        _fixed_entries=[manifest_entry,checks_entry,plan_entry,helper_entry])

def activate_diagnostic_once(ownership=None):
    ownership={} if ownership is None else ownership
    ownership.setdefault('claim_owned',False);ownership.setdefault('STOP_moved',False)
    packet=require_diagnostic_gate('diagnostic',allow_archived_STOP=True)
    stop=CACHE/'STOP';archive=attempt_file('prior-STOP')
    try:
        with attempt_file('launch-claim.json').open('x',encoding='utf-8') as f:
            ownership['claim_owned']=True
            f.write(json.dumps(dict(attempt_id=DIAGNOSTIC_ATTEMPT,claimed_unix=time.time(),packet_sha256=digest(runtime_packet_path())))+'\n')
        # Windows rename is an atomic same-volume move and refuses an existing
        # destination. The exclusive attempt claim makes this archive unique.
        if archive.exists(): raise RuntimeError('STOP archive already exists')
        stop.rename(archive)
        ownership['STOP_moved']=True
        if digest(archive)!=packet['prior_STOP_sha256']:
            raise RuntimeError('STOP changed before atomic archive; launch cancelled')
        if stop.exists(): raise RuntimeError('New STOP after archive; launch cancelled')
    except BaseException:
        if ownership['claim_owned']: restore_diagnostic_stop('Diagnostic activation failed',ownership)
        raise
    return packet

def restore_diagnostic_stop(reason,ownership):
    """Never replace a newer cancellation; preserve moved STOP bytes privately."""
    if not ownership.get('claim_owned'): return
    archive=attempt_file('prior-STOP')
    data=archive.read_bytes() if ownership.get('STOP_moved') and archive.exists() else (str(reason)+'\n').encode('utf-8')
    try:
        with (CACHE/'STOP').open('xb') as f: f.write(data)
    except FileExistsError: pass

def diagnostic_job(module,stop):
    """Exact helper plus checked handle closure and STOP and immutable cutoff immediately before resume."""
    class StopAwareJob(module.WindowsTrainingJob):
        def assign_and_resume(self,process):
            native_resume=self.kernel.ResumeThread;native_close=self.kernel.CloseHandle
            def resume(thread):
                if Path(stop).exists(): raise RuntimeError('New STOP blocks suspended child resume')
                if time.time()>=ORIGINAL_END-FINAL_RESERVE_SECONDS: raise TimeoutError('Scientific cutoff blocks suspended child resume')
                return native_resume(thread)
            def close(handle):
                result=native_close(handle)
                if not result: raise self.c.WinError(self.c.get_last_error())
                return result
            self.kernel.ResumeThread=resume;self.kernel.CloseHandle=close
            try: return super().assign_and_resume(process)
            finally: self.kernel.ResumeThread=native_resume;self.kernel.CloseHandle=native_close
        def close(self):
            if self.handle:
                if not self.kernel.CloseHandle(self.handle): raise self.c.WinError(self.c.get_last_error())
                self.handle=None
    return StopAwareJob()

def scientific_contract():
    # Scientist packet remains byte-identical; technical packet never impersonates PRE.
    if digest(CACHE/'neutral-pre-review-packet.json')!=BASE_PACKET_SHA: raise RuntimeError('Base scientific packet mutation')
    return read(CACHE/'neutral-pre-review-packet.json')

def verify_recovery_lineage(packet):
    if (packet.get('attempt_id')!=RECOVERY_ATTEMPT or packet.get('base_science_packet_sha256')!=BASE_PACKET_SHA
        or packet.get('base_fresh_science_PRE_sha256')!=BASE_PRE_SHA
        or packet.get('immutable_budget_sha256')!=ORIGINAL_BUDGET_SHA
        or packet.get('current_source_code_hashes')!=code_hashes()
        or packet.get('pilot_hard_deadline_unix')!=ORIGINAL_START+3600
        or packet.get('allowed_stages')!=['pilot'] or packet.get('maximum_new_fits')!=7
        or packet.get('maximum_total_attempted_fits')!=8 or packet.get('epochs')!=2):
        raise RuntimeError('Recovery lineage/config/budget/current code mutation')
    scientific_contract()
    if digest(CACHE/'independent-pre-review-receipt.json')!=BASE_PRE_SHA: raise RuntimeError('Original fresh science PRE mutated')
    review=read(CACHE/'independent-pre-review-receipt.json')
    if review.get('packet_sha256')!=BASE_PACKET_SHA or review.get('allowed_stages')!=['pilot']:
        raise RuntimeError('Original science PRE does not authorize this pilot')
    b=budget()
    if digest(CACHE/'budget.json')!=ORIGINAL_BUDGET_SHA or b['started_unix']!=ORIGINAL_START or b['absolute_deadline_unix']!=ORIGINAL_END:
        raise RuntimeError('Recovery must retain exact original budget')
    for entry in packet['preserved_failure_files']:
        if digest(entry['path'])!=entry['sha256']: raise RuntimeError('Preserved failure/history mutation')
    failure=read(CACHE/'failure-pilot.json')
    if failure.get('error_type')!='NameError' or failure.get('error')!="name 'began' is not defined":
        raise RuntimeError('Recovery permits this timer NameError only; no NaN/OOM recovery')
    cleanup=read(CACHE/'pilot-postSTOP-cleanup-receipt.json')
    if cleanup.get('all_owned_pids_absent') is not True or cleanup.get('external_cleanup_complete') is not True:
        raise RuntimeError('Original stale supervisor needs verified owned cleanup')
    if packet.get('recovery_manifest_sha256')!=digest(CACHE/'recovery-stage-manifest.json'):
        raise RuntimeError('Recovery stage manifest mutated')
    if packet.get('technical_CPU_checks_sha256')!=digest(CACHE/'technical-recovery-CPU-checks.json'):
        raise RuntimeError('Technical CPU receipt mutated')
    checks=read(CACHE/'technical-recovery-CPU-checks.json')
    if checks.get('failures') or checks.get('errors') or checks.get('source_code_hashes')!=code_hashes():
        raise RuntimeError('Exact passing current technical CPU checks required')
    return packet

def cleanup_owned(job,child,receipt,path,write_receipt=True):
    """Always own-handle kill/wait even if assignment/Job termination fails."""
    errors=[]
    if child is not None:
        try:
            if child.poll() is None:
                try:
                    if job is not None: job.terminate()
                finally:
                    if child.poll() is None: child.kill()
            child.wait(timeout=30)
        except BaseException as error: errors.append(str(error))
    if job is not None:
        try: job.close()
        except BaseException as error: errors.append(str(error))
    receipt.update(cleanup_complete=not errors and (child is None or child.poll() is not None),
        cleanup_errors=errors,owned_child_exited=child is None or child.poll() is not None)
    if write_receipt: save(path,receipt)
    if errors and write_receipt: record_stop('owned cleanup incomplete')
    return receipt

def require_recovery_gate(stage,allow_archived_STOP=False):
    if stage!='pilot': raise RuntimeError('Recovery authorizes timing pilot only')
    packet=verify_recovery_lineage(read(CACHE/'recovery-technical-packet.json'))
    acceptance=read(CACHE/'root-technical-recovery-acceptance.json')
    gate=read(CACHE/'root-recovery-run-gate.json')
    packet_sha=digest(CACHE/'recovery-technical-packet.json')
    if not (acceptance.get('accepted') is True and acceptance.get('technical_packet_sha256')==packet_sha
        and acceptance.get('base_science_PRE_sha256')==BASE_PRE_SHA
        and acceptance.get('new_fresh_science_PRE_claimed') is False
        and acceptance.get('remarks_delivered_to_user') is True
        and gate.get('approved') is True and gate.get('allowed_stages')==['pilot']
        and gate.get('attempt_id')==RECOVERY_ATTEMPT and gate.get('technical_packet_sha256')==packet_sha
        and gate.get('ROOT_technical_acceptance_sha256')==digest(CACHE/'root-technical-recovery-acceptance.json')
        and gate.get('immutable_budget_sha256')==ORIGINAL_BUDGET_SHA):
        raise RuntimeError('Exact ROOT technical acceptance and one recovery gate required')
    if time.time()>=ORIGINAL_START+3600: raise TimeoutError('Original pilot deadline expired; no extension')
    if (CACHE/'STOP').exists():
        archive=CACHE/'history/pilot-attempt01/STOP'
        if not allow_archived_STOP or not archive.exists() or digest(CACHE/'STOP')!=digest(archive):
            raise RuntimeError('Active STOP, or STOP not identical to preserved failed attempt')
    return packet

def activate_recovery_once():
    packet=require_recovery_gate('pilot',allow_archived_STOP=True)
    directory=CACHE/'recovery'/RECOVERY_ATTEMPT;directory.mkdir(parents=True,exist_ok=True)
    # Exclusive claim forbids duplicate launch even if child creation later fails.
    claim=directory/'launch-claim.json'
    with claim.open('x',encoding='utf-8') as f:
        f.write(json.dumps(dict(attempt_id=RECOVERY_ATTEMPT,claimed_unix=time.time(),
            technical_packet_sha256=digest(CACHE/'recovery-technical-packet.json')))+'\n')
    if (CACHE/'STOP').exists(): (CACHE/'STOP').unlink()
    return packet

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2), b''): h.update(b)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def object_sha(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def save(path, value):
    path = Path(path).resolve()
    if not any(path.is_relative_to(p.resolve()) for p in (CACHE,STUDY)):
        raise RuntimeError('Write outside new owned series')
    if active_attempt()==DIAGNOSTIC_ATTEMPT and isinstance(value,dict):
        value=dict(value,scientific_post_review_accepted=False,fresh_POST_required=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)
def code_hashes(): return {str(p.relative_to(ROOT)):digest(p) for p in CODE}
def case_dir(row): return PRIOR / row['case_id'].replace(':','__')
def rows_for(d,ids): return [r for r in d['rows'] if r['family_id'] in set(ids)]
def snapshot():
    d,_=file_snapshot(FREEZE,FREEZE_SHA)
    assert len(d['rows'])==426 and len(d['family_labels'])==72 and len(d['folds'])==10
    assert len({r['case_id'] for r in d['rows']})==426
    assert sorted(f for s in d['folds'] for f in s['test'])==sorted(d['family_labels'])
    for s in d['folds']:
        a,b,c=(set(s[k]) for k in ('train','validation','test'))
        assert not a&b and not a&c and not b&c
    for r in d['rows']: assert int(r['historical_robust']=='True')==d['family_labels'][r['family_id']]
    return d

def stamp(path):
    s=Path(path).stat()
    return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)

class RuntimeGuard:
    """Byte hashes at stage entry/end; input/code stat per case, time per allocation.

    This detects ordinary mutation cheaply. Same-size mutation with restored exact
    timestamps is outside this stat threat model; stage-end byte verification
    invalidates the stage before any result is accepted.
    """
    def __init__(self, manifest, deadline, stop):
        self.entries={}
        for entry in manifest['files']:
            path=str(Path(entry['path']).resolve());key=os.path.normcase(path)
            frozen=dict(entry,path=path)
            if key in self.entries and self.entries[key]!=frozen: raise RuntimeError('Conflicting duplicate manifest path: '+path)
            self.entries[key]=frozen
        self.deadline=deadline; self.stop=Path(stop)
        self.verify_bytes()
    def verify_bytes(self):
        for e in self.entries.values():
            self.check_time()
            p=e['path']
            if stamp(p)!=e['stamp'] or digest(p)!=e['sha256']: raise RuntimeError('Immutable input/code mutation: '+p)
    def check_time(self):
        if self.stop.exists(): raise RuntimeError('Explicit STOP')
        if time.time()>=self.deadline: raise TimeoutError('Scientific deadline; final reserve retained')
        for path in getattr(self,'runtime_boundary_paths',()):
            key=os.path.normcase(str(Path(path).resolve()))
            if key not in self.entries or stamp(key)!=self.entries[key]['stamp']:
                raise RuntimeError('Mutable runtime boundary changed: '+key)
    def check(self, paths=()):
        self.check_time()
        watched=[p for p in CODE+[FREEZE,STUDY/'PLAN_RU.md',CACHE/'scope-config-matrix.json'] if os.path.normcase(str(p.resolve())) in self.entries]
        for p in list(paths)+watched:
            p=os.path.normcase(str(Path(p).resolve()))
            if p not in self.entries or stamp(p)!=self.entries[p]['stamp']: raise RuntimeError('Stat mutation guard: '+p)
    def allocation(self,device,estimated_bytes=0):
        self.check_time()
        if str(device).startswith('cuda'):
            import torch
            free,_=torch.cuda.mem_get_info(device)
            if free < GPU_RESERVE_BYTES+estimated_bytes: raise RuntimeError('Live GPU reserve/admission rejected')
            return int(free)
    def require_protected(self):
        stage=getattr(self,'protected_stage',None)
        if stage not in ('pilot','screen','study','diagnostic'): raise RuntimeError('Scientific operation requires protected worker')
        if stage=='diagnostic':
            # Full immutable history verification is stage-entry/end work, not
            # repeated for each of49 validation passes. Allocation checks retain
            # STOP/deadline and stat guards for packet/gate/review/scope/budget.
            expected=getattr(self,'runtime_packet_sha256',None)
            if expected is None or active_attempt()!=DIAGNOSTIC_ATTEMPT: raise RuntimeError('Diagnostic guard identity')
        else:
            require_gate(stage);expected=digest(runtime_packet_path())
        if os.environ.get('FEATURE_FRAGMENTS_SUPERVISED')!=expected:
            raise RuntimeError('Scientific operation outside owned worker')
        self.check_time()

def require_gate(stage):
    if active_attempt()==DIAGNOSTIC_ATTEMPT: return require_diagnostic_gate(stage)
    if active_attempt()==RECOVERY_ATTEMPT: return require_recovery_gate(stage)
    if (CACHE/'STOP').exists(): raise RuntimeError('Explicit new-series STOP')
    p=read(CACHE/'neutral-pre-review-packet.json'); g=read(CACHE/'root-run-gate.json')
    if g.get('approved') is not True: raise RuntimeError('Root scientific gate is closed')
    review=read(CACHE/'independent-pre-review-receipt.json')
    if not (g.get('approved') is True and stage in g.get('allowed_stages',[])
        and g.get('packet_sha256')==digest(CACHE/'neutral-pre-review-packet.json')
        and g.get('fresh_review_sha256')==digest(CACHE/'independent-pre-review-receipt.json')
        and g.get('remarks_delivered_to_user') is True and g.get('new_12h_budget_authorized') is True
        and review.get('packet_sha256')==digest(CACHE/'neutral-pre-review-packet.json')
        and review.get('history')=='fork_none' and review.get('model')=='GPT-6.1 Sol'
        and str(review.get('verdict','')).startswith(('READY','PASS','APPROVE'))
        and p['code_hashes']==code_hashes() and p['plan_sha256']==digest(STUDY/'PLAN_RU.md')
        and p['preparation_receipt_sha256']==digest(CACHE/'preparation-receipt.json')
        and p['cpu_checks_sha256']==digest(CACHE/'CPU-checks.json')
        and p['input_freeze_sha256']==digest(FREEZE)):
        raise RuntimeError('Fresh exact PRE, delivered remarks and positive root gate required')
    return p

def budget():
    path=CACHE/'budget.json'; b,_=file_snapshot(path,(CACHE/'budget-anchor-sha256.txt').read_text().strip())
    assert b['budget_seconds']==43200 and b['final_reserve_seconds']==3600
    assert b['absolute_deadline_unix']-b['started_unix']==43200
    assert b['packet_sha256']==digest(CACHE/'neutral-pre-review-packet.json')
    return b

def require_worker(stage):
    p=require_gate(stage)
    expected=p['_packet_entry']['sha256'] if active_attempt()==DIAGNOSTIC_ATTEMPT else digest(runtime_packet_path())
    if os.environ.get('FEATURE_FRAGMENTS_SUPERVISED')!=expected:
        raise RuntimeError('Protected owned worker required')
    end=(p['_budget'] if active_attempt()==DIAGNOSTIC_ATTEMPT else budget())['absolute_deadline_unix']-FINAL_RESERVE_SECONDS
    if stage=='pilot': end=min(end,float(os.environ['FEATURE_FRAGMENTS_PILOT_DEADLINE']))
    if active_attempt()==DIAGNOSTIC_ATTEMPT:
        manifest=dict(p['_stage_manifest'],files=list(p['_stage_manifest']['files'])+p['_boundary_entries']+p['_fixed_entries'])
        boundaries=[entry['path'] for entry in p['_boundary_entries']]
    elif active_attempt()==RECOVERY_ATTEMPT:
        end=min(end,ORIGINAL_START+3600)
        manifest=read(CACHE/'recovery-stage-manifest.json')
        for path in (runtime_packet_path(),CACHE/'root-technical-recovery-acceptance.json',CACHE/'root-recovery-run-gate.json'):
            manifest['files'].append(dict(path=str(path.resolve()),sha256=digest(path),stamp=stamp(path)))
    else:
        manifest=read(CACHE/'stage-manifest.json')
        if digest(CACHE/'stage-manifest.json')!=p['stage_manifest_sha256']: raise RuntimeError('Manifest mutated')
    if stage not in ('pilot','diagnostic'):
        gate=read(CACHE/f'{stage}-resource-gate.json')
        if (gate.get('approved') is not True or gate.get('packet_sha256')!=digest(CACHE/'neutral-pre-review-packet.json')
            or gate.get('pilot_sha256')!=digest(CACHE/'pilot-receipt.json')):
            raise RuntimeError('Exact current resource gate required')
        for path in (CACHE/'pilot-receipt.json',CACHE/f'{stage}-resource-gate.json'):
            manifest['files'].append(dict(path=str(path.resolve()),sha256=digest(path),stamp=stamp(path)))
    guard=RuntimeGuard(manifest,end,CACHE/'STOP');guard.protected_stage=stage
    if active_attempt()==DIAGNOSTIC_ATTEMPT:
        guard.runtime_boundary_paths=boundaries;guard.runtime_packet_sha256=expected
    return guard

def record_stop(reason):
    try:
        with (CACHE/'STOP').open('x',encoding='utf-8') as f: f.write(str(reason)+'\n')
    except FileExistsError: pass

def supervised(stage,device):
    recovery=active_attempt()==RECOVERY_ATTEMPT
    diagnostic=active_attempt()==DIAGNOSTIC_ATTEMPT
    if recovery and stage!='pilot': raise RuntimeError('Recovery supervisor permits pilot only')
    if diagnostic and stage!='diagnostic': raise RuntimeError('Single-inner supervisor permits diagnostic only')
    supervisor_path=attempt_file(f'supervisor-{stage}.json')
    if supervisor_path.exists():
        raise RuntimeError('No duplicate protected stage')
    ownership=dict(claim_owned=False,STOP_moved=False)
    job=None; child=None; receipt=dict(stage=stage,attempt_id=active_attempt(),status='preparing',created_suspended=True,
        original_base_packet_sha256=BASE_PACKET_SHA,scientific_post_review_accepted=False,fresh_POST_required=True)
    try:
        p=require_diagnostic_gate(stage,allow_archived_STOP=True) if diagnostic else require_recovery_gate(stage,allow_archived_STOP=True) if recovery else require_gate(stage)
        if stage not in ('pilot','diagnostic'):
            g=read(CACHE/f'{stage}-resource-gate.json')
            if not (g.get('approved') is True and g.get('packet_sha256')==digest(CACHE/'neutral-pre-review-packet.json')):
                raise RuntimeError('Stage needs separate resource/scope admission')
        if digest(JOB_SOURCE)!=p['job_source_sha256']: raise RuntimeError('Process helper mutation')
        spec=importlib.util.spec_from_file_location('fragments_job',JOB_SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        job=diagnostic_job(module,CACHE/'STOP') if diagnostic else module.WindowsTrainingJob()
        if diagnostic: p=activate_diagnostic_once(ownership)
        elif recovery: p=activate_recovery_once()
        receipt['runtime_packet_sha256']=p['_packet_entry']['sha256'] if diagnostic else digest(runtime_packet_path())
        if stage=='pilot' and not recovery:
            if (CACHE/'budget.json').exists(): raise RuntimeError('New budget already anchored')
            started=time.time()
            b=dict(started_unix=started,absolute_deadline_unix=started+43200,budget_seconds=43200,
                final_reserve_seconds=3600,packet_sha256=digest(CACHE/'neutral-pre-review-packet.json'),
                anchor='before pilot child startup and byte verification',automatic_extension=False)
            with (CACHE/'budget.json').open('x',encoding='utf-8') as f: f.write(json.dumps(b)+'\n')
            with (CACHE/'budget-anchor-sha256.txt').open('x') as f: f.write(digest(CACHE/'budget.json')+'\n')
        end=budget()['absolute_deadline_unix']-3600
        if stage=='pilot': end=min(end,budget()['started_unix']+PILOT_SECONDS)
        env=os.environ.copy();env['PYTHONUTF8']='1'
        env['FEATURE_FRAGMENTS_SUPERVISED']=receipt['runtime_packet_sha256']
        env['FEATURE_FRAGMENTS_PILOT_DEADLINE']=str(end)
        with attempt_file(f'{stage}.log').open('x',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,'-m','research.feature_fragments_experiment','_worker',
                '--stage',stage,'--device',device,'--attempt',active_attempt()],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt.update(child_pid=child.pid,status='suspended',scientific_hard_deadline_unix=end,
                immutable_budget_sha256=digest(CACHE/'budget.json'))
            save(supervisor_path,receipt)
            if diagnostic and (CACHE/'STOP').exists(): raise RuntimeError('New STOP before job assignment/resume')
            receipt.update(job.assign_and_resume(child),status='running');save(supervisor_path,receipt)
            while child.poll() is None:
                if (CACHE/'STOP').exists() or time.time()>=end:
                    record_stop('external STOP/deadline');job.terminate();break
                time.sleep(.1)
            child.wait(timeout=30);receipt.update(status='exited',returncode=child.returncode)
            if child.returncode: record_stop('protected worker failed')
            elif diagnostic: record_stop('single-inner diagnostic checkpoint; no automatic next stage')
    except BaseException as e:
        receipt.update(status='error',error=str(e))
        if diagnostic:
            if ownership['claim_owned']: restore_diagnostic_stop(str(e),ownership)
        else: record_stop(str(e))
        raise
    finally:
        cleanup_owned(job,child,receipt,supervisor_path,write_receipt=not diagnostic or ownership['claim_owned'])
    return receipt
