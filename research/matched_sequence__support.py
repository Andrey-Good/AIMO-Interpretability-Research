"""Owned series files and a single immutable 12-hour scientific clock."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types
import uuid

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'.runtime/matched-outer-sequence-v1'
STUDY = ROOT/'experiments/matched-outer-sequence-v1'
SOURCE = Path('C:/Dev/AIMO-Interpretability-Challenge-2026/data/eos-corpus')
FREEZE = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA = 'ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
ACCEPTED = Path('C:/Users/urako/.codex/worktrees/phase-sparse-continuation/AIMO-Interpretability-Challenge-2026')
OLD = Path('C:/Dev/AIMO-phase-summary-study')
JOB_SOURCE = Path('C:/Dev/AIMO-geometry-gru-study/research/geometry_gru_support.py')
CODE = [ROOT/'research'/('matched_sequence_'+n+'.py') for n in ('features', 'predictor', 'experiment', '_support')]
BUDGET_SECONDS = 43200
FINAL_RESERVE_SECONDS = 3600
PILOT_SECONDS = 3600
GPU_RESERVE_BYTES = 2500*1024**2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def stamp(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def save(path, value):
    path = Path(path).resolve()
    if not any(path.is_relative_to(p.resolve()) for p in (CACHE, STUDY)):
        raise RuntimeError('Write outside this new owned series')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def exclusive_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as file:
        file.write(json.dumps(value, indent=2, allow_nan=False)+'\n')


def record_stop(reason):
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        with (CACHE/'STOP').open('x', encoding='utf-8') as file:
            file.write(str(reason)+'\n')
    except FileExistsError:
        pass


def code_hashes():
    return {str(p.relative_to(ROOT)): digest(p) for p in CODE}


def snapshot():
    if digest(FREEZE) != FREEZE_SHA:
        raise RuntimeError('Frozen input mutation')
    d = read(FREEZE)
    if len(d['rows']) != 426 or len(d['family_labels']) != 72 or len(d['folds']) != 10:
        raise RuntimeError('Frozen population changed')
    if len({r['case_id'] for r in d['rows']}) != 426:
        raise RuntimeError('Duplicate cases')
    if sorted(f for s in d['folds'] for f in s['test']) != sorted(d['family_labels']):
        raise RuntimeError('Outer OOF coverage changed')
    for split in d['folds']:
        a, b, c = (set(split[k]) for k in ('train', 'validation', 'test'))
        if a & b or a & c or b & c or a | b | c != set(d['family_labels']):
            raise RuntimeError('Outer family leakage/coverage')
    for row in d['rows']:
        if int(row['historical_robust'] == 'True') != d['family_labels'][row['family_id']]:
            raise RuntimeError('Case/family frozen label mismatch')
    return d


def rows_for(d, families):
    wanted = set(families)
    return [r for r in d['rows'] if r['family_id'] in wanted]


def stage_dir(stage):
    if stage not in ('pilot', 'full', 'recovery'):
        raise RuntimeError('Unapproved stage')
    if stage == 'recovery':
        unit = os.environ.get('MATCHED_SEQUENCE_UNIT')
        if unit is not None and unit not in [f'outer{i}' for i in range(4, 11)]+['meta', 'positions', 'aggregate']:
            raise RuntimeError('Unknown recovery unit')
        return CACHE/'recovery-02'/unit if unit else CACHE/'recovery-02'
    return CACHE/stage


def budget():
    b = read(CACHE/'budget.json')
    if (b['budget_seconds'] != BUDGET_SECONDS or b['final_reserve_seconds'] != FINAL_RESERVE_SECONDS
            or b['absolute_deadline_unix'] != b['started_unix']+BUDGET_SECONDS
            or b['scientific_end_unix'] != b['absolute_deadline_unix']-FINAL_RESERVE_SECONDS
            or b['series'] != 'matched-outer-sequence-v1'):
        raise RuntimeError('New immutable budget contract')
    return b


def anchor_budget(packet_sha):
    """Never consumes, resets, copies or extends an ancestor's clock."""
    now = time.time()
    b = dict(series='matched-outer-sequence-v1', started_unix=now,
             absolute_deadline_unix=now+BUDGET_SECONDS,
             scientific_end_unix=now+BUDGET_SECONDS-FINAL_RESERVE_SECONDS,
             budget_seconds=BUDGET_SECONDS, final_reserve_seconds=FINAL_RESERVE_SECONDS,
             anchored_before_first_scientific_launch_and_startup=True, first_packet_sha256=packet_sha)
    exclusive_json(CACHE/'budget.json', b)
    return b


def boundary(path):
    return dict(path=str(Path(path).resolve()), sha256=digest(path), stamp=stamp(path))


def require_gate(stage):
    if stage == 'recovery':
        return require_recovery_gate()
    directory = stage_dir(stage)
    if (directory/'ALLOW').read_bytes() != b'1':
        raise RuntimeError('Single-byte affirmative root stage gate missing')
    packet_path = CACHE/'neutral-pre-review-packet.json'; packet = read(packet_path)
    gate = read(directory/'root-gate.json')
    if (gate.get('approved') is not True or gate.get('stage') != stage
            or gate.get('packet_sha256') != digest(packet_path)
            or gate.get('code_hashes') != code_hashes()
            or packet['code_hashes'] != code_hashes()
            or gate.get('fresh_PRE_model') != 'gpt-6.1-sol'
            or gate.get('fresh_PRE_no_history') is not True
            or gate.get('PRE_findings_delivered_to_USER') is not True
            or gate.get('material_PRE_findings_resolved') is not True
            or gate.get('review_path') is None
            or digest(gate['review_path']) != gate.get('review_sha256')):
        raise RuntimeError('Fresh neutral PRE and exact positive root binding required')
    if packet['input_freeze_sha256'] != FREEZE_SHA:
        raise RuntimeError('Input contract mismatch')
    for field, filename in [('manifest_sha256', 'immutable-manifest.json'),
                            ('preparation_receipt_sha256', 'preparation-receipt.json'),
                            ('cpu_checks_sha256', 'cpu-checks.json'),
                            ('historical_binding_sha256', 'historical-binding.json')]:
        if digest(CACHE/filename) != packet[field]:
            raise RuntimeError('Neutral PRE packet artifact binding mutated')
    if stage == 'full':
        resource_path = CACHE/'pilot/neutral-resource-packet.json'
        if (gate.get('resource_sha256') != digest(resource_path)
                or gate.get('forecast_path') is None
                or gate.get('forecast_sha256') != digest(gate['forecast_path'])
                or gate.get('scope_path') is None or digest(gate['scope_path']) != gate.get('scope_sha256')
                or gate.get('scope_frozen_before_new_quality') is not True):
            raise RuntimeError('Actual pilot, current forecast and resource-only frozen scope required')
        from research.matched_sequence_experiment import validate_scope
        validate_scope(read(gate['scope_path']))
        b = budget()
        if gate.get('budget_sha256') != digest(CACHE/'budget.json'):
            raise RuntimeError('Cannot replace budget after pilot')
        forecast = read(gate['forecast_path'])
        from research.matched_sequence_experiment import validate_resource_plan
        validate_resource_plan(read(gate['scope_path']), forecast)
        if (forecast['scope_sha256'] != object_sha(read(gate['scope_path']))
                or forecast['work_cutoff_unix'] != b['scientific_end_unix']-forecast['tail_seconds']
                or forecast['fold_plans'][0]['forecast_seconds'] > forecast['work_cutoff_unix']-time.time()):
            raise RuntimeError('Current remaining time cannot admit the first whole outer fold')
    packet['_sha'] = digest(packet_path); packet['_gate'] = gate
    return packet


class RuntimeGuard:
    """Whole immutable bytes at entry/exit; STOP/time/stat guards per allocation."""
    def __init__(self, entries, deadline):
        self.deadline = deadline; self.entries = {}
        for entry in entries:
            key = os.path.normcase(str(Path(entry['path']).resolve()))
            if key in self.entries and self.entries[key] != entry:
                raise RuntimeError('Conflicting immutable file records')
            self.entries[key] = entry
        self.verify_bytes()

    def check_time(self):
        if (CACHE/'STOP').exists():
            raise RuntimeError('Explicit STOP')
        if time.time() >= self.deadline:
            raise TimeoutError('Hard scientific deadline; final reserve retained')
        for entry in getattr(self, 'mutable_boundaries', []):
            if stamp(entry['path']) != entry['stamp']:
                raise RuntimeError('Gate/claim/ownership boundary mutated')

    def check(self, paths=()):
        self.check_time()
        for path in list(paths)+CODE+[FREEZE, JOB_SOURCE]:
            key = os.path.normcase(str(Path(path).resolve()))
            if key not in self.entries or stamp(path) != self.entries[key]['stamp']:
                raise RuntimeError('Code/source stat mutation')

    def verify_bytes(self):
        for entry in self.entries.values():
            self.check_time()
            if stamp(entry['path']) != entry['stamp'] or digest(entry['path']) != entry['sha256']:
                raise RuntimeError('Immutable entry/exit byte mismatch')

    def allocation(self, device, estimated_bytes=0):
        self.check_time()
        if str(device).startswith('cuda'):
            import torch
            free, _ = torch.cuda.mem_get_info(device)
            if free < GPU_RESERVE_BYTES+estimated_bytes:
                raise RuntimeError('2500MiB live free reserve would be violated')
            return int(free)

    def require_protected(self):
        if (getattr(self, 'protected_stage', None) not in ('pilot', 'full', 'recovery')
                or os.environ.get('MATCHED_SEQUENCE_SUPERVISED') != getattr(self, 'packet_sha', None)
                or not worker_owned(self.protected_stage)):
            raise RuntimeError('Only exact native private-Job worker may run science')
        self.check()


def worker_owned(stage):
    try:
        directory = stage_dir(stage); identity = read(directory/'worker-ownership.json')
        receipt = read(directory/'supervisor.json')
        return (identity.get('actual_worker_pid') == os.getpid()
                and identity.get('created_process_pid') == receipt.get('child_pid')
                and identity.get('packet_sha256') == receipt.get('packet_sha256') == os.environ.get('MATCHED_SEQUENCE_SUPERVISED')
                and identity.get('member_of_exact_private_Job') is True
                and identity.get('owned_lineage_verified') is True
                and receipt.get('created_suspended') is True
                and receipt.get('child_assigned_before_resume') is True
                and receipt.get('child_membership_verified') is True)
    except (OSError, ValueError):
        return False


def require_worker(stage):
    if stage == 'recovery':
        return require_recovery_worker()
    p = require_gate(stage); directory = stage_dir(stage)
    if os.environ.get('MATCHED_SEQUENCE_SUPERVISED') != p['_sha']:
        raise RuntimeError('No owned worker environment binding')
    request = directory/f'worker-identity-request-{os.getpid()}.json'
    exclusive_json(request, dict(actual_worker_pid=os.getpid(), claimed_parent_pid=os.getppid(), packet_sha256=p['_sha']))
    until = min(read(directory/'launch-claim.json')['deadline'], time.time()+15)
    while not worker_owned(stage):
        if (CACHE/'STOP').exists() or time.time() >= until:
            raise RuntimeError('Owned worker attestation cancelled or unavailable')
        time.sleep(.01)
    manifest = read(CACHE/'immutable-manifest.json')
    mutable = [boundary(directory/n) for n in ('ALLOW', 'root-gate.json', 'launch-claim.json', 'worker-ownership.json')]
    mutable += [boundary(CACHE/n) for n in ('budget.json', 'neutral-pre-review-packet.json', 'immutable-manifest.json')]
    if stage == 'full':
        mutable += [boundary(p['_gate'][k]) for k in ('scope_path', 'forecast_path')]
    guard = RuntimeGuard(manifest['files']+mutable, read(directory/'launch-claim.json')['deadline'])
    guard.mutable_boundaries = mutable; guard.protected_stage = stage; guard.packet_sha = p['_sha']
    guard.scope = read(p['_gate']['scope_path']) if stage == 'full' else p['pilot']
    guard.require_protected()
    return guard


def supervised(stage, device):
    """Atomic claim before launch; created-suspended child assigned before ResumeThread."""
    if stage == 'recovery':
        return supervised_recovery(device)
    directory = stage_dir(stage); job = child = None; owned = False
    receipt = dict(stage=stage, status='preflight', scientific_post_review_accepted=False)
    try:
        p = require_gate(stage)
        helper = JOB_SOURCE.read_bytes()
        if hashlib.sha256(helper).hexdigest() != read(CACHE/'immutable-manifest.json')['native_job_sha256']:
            raise RuntimeError('Native Job helper mutated')
        if (directory/'launch-claim.json').exists():
            raise RuntimeError('Claim already exists; preserve stale owned receipts, no replay')
        if (CACHE/'STOP').exists():
            if stage != 'full' or p['_gate'].get('resume_stop_sha256') != digest(CACHE/'STOP'):
                raise RuntimeError('STOP cannot be cleared without exact reviewed resume binding')
        exclusive_json(directory/'launch-claim.json', dict(stage=stage, packet_sha256=p['_sha'], status='claimed', claimed_unix=time.time()))
        owned = True
        if stage == 'pilot':
            b = anchor_budget(p['_sha'])
        else:
            b = budget()
            if (CACHE/'STOP').exists():
                archived = directory/'archived-pilot-STOP'
                (CACHE/'STOP').replace(archived)
                if digest(archived) != p['_gate']['resume_stop_sha256']:
                    record_stop('STOP changed during resume'); raise RuntimeError('STOP race')
        deadline = (min(b['scientific_end_unix'], b['started_unix']+PILOT_SECONDS) if stage == 'pilot'
                    else read(p['_gate']['forecast_path'])['work_cutoff_unix'])
        save(directory/'launch-claim.json', dict(stage=stage, packet_sha256=p['_sha'], started_unix=b['started_unix'], deadline=deadline))
        free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0])
        if free < 2500:
            raise RuntimeError('Prelaunch GPU free reserve')
        module = load_job(helper); job = owned_job(module, CACHE/'STOP', deadline)
        env = os.environ.copy(); env['PYTHONUTF8'] = '1'; env['MATCHED_SEQUENCE_SUPERVISED'] = p['_sha']
        with (directory/'worker.log').open('x', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-m', 'research.matched_sequence_experiment', '_worker', '--stage', stage, '--device', device],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW | 0x4)
            receipt.update(child_pid=child.pid, status='suspended', created_suspended=True,
                           packet_sha256=p['_sha'], deadline=deadline, prelaunch_GPU_free_MiB=free)
            save(directory/'supervisor.json', receipt)
            receipt.update(job.assign_and_resume(child), status='running'); save(directory/'supervisor.json', receipt)
            while child.poll() is None:
                if (CACHE/'STOP').exists() or time.time() >= deadline:
                    record_stop('STOP/hard deadline'); job.terminate(); break
                attest_pending_worker(job, child, stage, p['_sha'])
                time.sleep(.1)
            child.wait(timeout=30); receipt.update(status='exited', returncode=child.returncode)
            partial = (stage == 'full' and (directory/'receipt.json').exists()
                       and read(directory/'receipt.json').get('status') == 'resource_stopped_partial_fresh_POST_required')
            record_stop('Next whole outer fold cannot be admitted; partial evidence preserved' if partial
                        else 'Stage complete; explicit next-stage root decision required')
    except BaseException as error:
        receipt.update(status='error', error_type=type(error).__name__, error=str(error))
        if owned:
            record_stop(str(error))
        else:
            save(CACHE/('preflight-error-'+uuid.uuid4().hex+'.json'), receipt)
        raise
    finally:
        cleanup_owned(job, child, receipt, directory/'supervisor.json', owned)
    return receipt


# Native ownership implementation retained from accepted continuation source.
def verify_job_worker(job,created_process,request,packet_sha):
    """Native membership plus actual direct bootstrap lineage; no PID substitution."""
    pid=request.get('actual_worker_pid')
    if not isinstance(pid,int) or pid<=0 or request.get('packet_sha256')!=packet_sha:
        raise RuntimeError('Invalid worker identity request')
    if created_process.poll() is not None:raise RuntimeError('Owned bootstrap already exited')
    c,w,k=job.c,job.w,job.kernel
    k.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];k.OpenProcess.restype=w.HANDLE
    k.Process32FirstW.argtypes=[w.HANDLE,w.LPVOID];k.Process32FirstW.restype=w.BOOL
    k.Process32NextW.argtypes=[w.HANDLE,w.LPVOID];k.Process32NextW.restype=w.BOOL
    class ProcessEntry(c.Structure):
        _fields_=[('size',w.DWORD),('usage',w.DWORD),('pid',w.DWORD),('heap',c.c_size_t),
            ('module',w.DWORD),('threads',w.DWORD),('parent',w.DWORD),('priority',w.LONG),('flags',w.DWORD),('exe',w.WCHAR*260)]
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:raise c.WinError(c.get_last_error())
    try:
        member=w.BOOL()
        if not k.IsProcessInJob(handle,job.handle,c.byref(member)) or not member.value:
            raise RuntimeError('Requesting PID is not in this exact owned private Job')
        snapshot=k.CreateToolhelp32Snapshot(2,0)
        if snapshot==c.c_void_p(-1).value:raise c.WinError(c.get_last_error())
        try:
            row=ProcessEntry();row.size=c.sizeof(row);found=k.Process32FirstW(snapshot,c.byref(row));parent=None
            while found:
                if row.pid==pid:parent=int(row.parent);break
                found=k.Process32NextW(snapshot,c.byref(row))
            if parent is None or (pid!=created_process.pid and parent!=created_process.pid):
                raise RuntimeError('Actual worker is not direct owned process or verified venv-bootstrap child')
        finally:
            if not k.CloseHandle(snapshot):raise c.WinError(c.get_last_error())
    finally:
        if not k.CloseHandle(handle):raise c.WinError(c.get_last_error())
    return dict(actual_worker_pid=pid,actual_parent_pid=parent,created_process_pid=created_process.pid,
        packet_sha256=packet_sha,member_of_exact_private_Job=True,owned_lineage_verified=True,
        lineage_kind='direct_created_process' if pid==created_process.pid else 'venv_bootstrap_direct_child',verified_unix=time.time())

def attest_pending_worker(job,created_process,stage,packet_sha):
    directory=stage_dir(stage)
    if (directory/'worker-ownership.json').exists():return
    for path in directory.glob('worker-identity-request-*.json'):
        reject=directory/(path.stem+'-rejected.json')
        if reject.exists():continue
        try:
            request=read(path);identity=verify_job_worker(job,created_process,request,packet_sha)
            save(directory/'worker-ownership.json',identity);return
        except (OSError,ValueError,RuntimeError) as error:
            # An unrelated request cannot cancel or bind the actual worker.
            save(reject,dict(status='FOREIGN_OR_INVALID_PID_REJECTED',error=str(error),packet_sha256=packet_sha))

def load_job(helper_bytes):
    # Execute the exact hash-validated byte snapshot, not a second loader read.
    module=types.ModuleType('matched_sequence_native_job');module.__file__=str(JOB_SOURCE)
    sys.modules[module.__name__]=module
    exec(compile(helper_bytes,str(JOB_SOURCE),'exec'),module.__dict__)
    return module
def owned_job(module,stop,deadline):
    """Native membership before resume, with both subdeadline and science cutoff."""
    class StopAwareJob(module.WindowsTrainingJob):
        def assign_and_resume(self,process):
            native_resume=self.kernel.ResumeThread;native_close=self.kernel.CloseHandle
            def resume(thread):
                if Path(stop).exists():raise RuntimeError('Cancellation before native resume')
                if time.time()>=deadline:raise TimeoutError('Hard cutoff before native resume')
                return native_resume(thread)
            def close(handle):
                result=native_close(handle)
                if not result:raise self.c.WinError(self.c.get_last_error())
                return result
            self.kernel.ResumeThread=resume;self.kernel.CloseHandle=close
            try:return super().assign_and_resume(process)
            finally:self.kernel.ResumeThread=native_resume;self.kernel.CloseHandle=native_close
        def close(self):
            if self.handle:
                if not self.kernel.CloseHandle(self.handle):raise self.c.WinError(self.c.get_last_error())
                self.handle=None
    return StopAwareJob()
def cleanup_owned(job,child,receipt,path,write):
    errors=[]
    if child is not None:
        try:
            if child.poll() is None:
                try:
                    if job is not None:job.terminate()
                finally:
                    if child.poll() is None:child.kill()
            child.wait(timeout=30)
        except BaseException as e:errors.append(str(e))
    if job is not None:
        try:job.close()
        except BaseException as e:errors.append(str(e))
    receipt.update(cleanup_complete=not errors and (child is None or child.poll() is not None),cleanup_errors=errors)
    if write:save(path,receipt)
    if errors and write:record_stop('Owned cleanup incomplete')



# Recovery is a separate exact gate and claim; the original failed attempt is immutable.
META_KINDS = ('weighted_mean', 'pooled_logistic', 'gru2', 'gru4')


def validate_scope(scope):
    if (scope.get('series') != 'matched-outer-sequence-v1'
            or scope.get('execution_contract') != 'best_effort_outer_sequence_v1'
            or scope.get('admission') != 'next_whole_outer_fold_resource_only'
            or scope.get('base_all10') != ['phase_pair01_p32']
            or scope.get('scope_selection') != 'resource_only_before_new_quality'
            or scope.get('outer_folds') != list(range(1, 11))
            or scope.get('secondary_after_all10_only') is not True
            or scope.get('max_epochs') != 48 or scope.get('threshold') != .5):
        raise ValueError('Fixed numeric best-effort whole-fold primary contract required')
    if scope.get('meta', []) != [dict(source='sparse_k1_p32', protocol='in_sample',
                                    coverage='examined_inner22', kinds=list(META_KINDS))]:
        raise ValueError('Only resource-admitted ordinary inner GRU2/GRU4 and shared baselines')
    if scope.get('position_audit', True) is not True:
        raise ValueError('Position audit is a separately labelled required diagnostic')


def require_recovery_gate():
    directory = CACHE/'recovery-02'
    if (directory/'ALLOW').read_bytes() != b'1':
        raise RuntimeError('Exact positive recovery gate missing')
    gate = read(directory/'root-gate.json'); packet_path = CACHE/'recovery-02-neutral-pre-review-packet.json'
    packet = read(packet_path)
    if packet.get('recovery_attempt') != 'recovery-02' or gate.get('recovery_attempt') != 'recovery-02':
        raise RuntimeError('Exact recovery02 namespace binding required')
    if (gate.get('approved') is not True or gate.get('stage') != 'recovery'
            or gate.get('packet_sha256') != digest(packet_path)
            or gate.get('code_hashes') != code_hashes() or packet['code_hashes'] != code_hashes()
            or gate.get('fresh_PRE_model') != 'gpt-6.1-sol' or gate.get('fresh_PRE_no_history') is not True
            or gate.get('PRE_findings_delivered_to_USER') is not True
            or gate.get('material_PRE_findings_resolved') is not True
            or digest(gate['review_path']) != gate.get('review_sha256')
            or gate.get('budget_sha256') != digest(CACHE/'budget.json')):
        raise RuntimeError('Fresh exact reviewed recovery ROOT bindings required')
    for name in ('manifest', 'scope', 'forecast', 'reuse_index'):
        if digest(packet[name+'_path']) != packet[name+'_sha256'] or gate.get(name+'_sha256') != packet[name+'_sha256']:
            raise RuntimeError('Recovery artifact binding changed')
    clock = budget(); plan = read(packet['forecast_path'])
    if (clock['started_unix'] != 1791436614.0910075
            or plan['work_cutoff_unix'] != 1791473394.0910075
            or clock['scientific_end_unix'] != 1791476214.0910075
            or clock['absolute_deadline_unix'] != 1791479814.0910075
            or (not os.environ.get('MATCHED_SEQUENCE_UNIT') and plan['units'][0]['forecast_seconds'] > plan['work_cutoff_unix']-time.time())
            or plan['outer_order'] != list(range(4, 11)) or plan['completed_prefix'] != [1, 2, 3]
            or packet['input_freeze_sha256'] != FREEZE_SHA):
        raise RuntimeError('Immutable original clock and next whole-fold recovery admission')
    validate_scope(read(packet['scope_path']))
    if [u['name'] for u in plan['units']] != [f'outer{i}' for i in range(4, 11)]+['meta', 'positions', 'aggregate']:
        raise RuntimeError('Fixed recovery unit order changed')
    packet['_sha'] = digest(packet_path); packet['_gate'] = gate
    return packet


def require_recovery_worker():
    packet = require_recovery_gate(); directory = stage_dir('recovery')
    if os.environ.get('MATCHED_SEQUENCE_SUPERVISED') != packet['_sha']:
        raise RuntimeError('Recovery worker environment binding')
    request = directory/f'worker-identity-request-{os.getpid()}.json'
    exclusive_json(request, dict(actual_worker_pid=os.getpid(), claimed_parent_pid=os.getppid(), packet_sha256=packet['_sha']))
    claim = read(directory/'launch-claim.json'); until = min(claim['deadline'], time.time()+15)
    while not worker_owned('recovery'):
        if (CACHE/'STOP').exists() or time.time() >= until:
            raise RuntimeError('Recovery native ownership cancelled')
        time.sleep(.01)
    if claim['unit'] != os.environ['MATCHED_SEQUENCE_UNIT']:
        raise RuntimeError('Recovery unit changed')
    manifest = read(packet['manifest_path']); gate_directory = CACHE/'recovery-02'
    mutable = [boundary(gate_directory/n) for n in ('ALLOW', 'root-gate.json')]
    mutable += [boundary(gate_directory/'archived-failed-attempt-STOP')]
    mutable += [boundary(directory/n) for n in ('launch-claim.json', 'worker-ownership.json')]
    mutable += [boundary(CACHE/'budget.json'), boundary(CACHE/'recovery-02-neutral-pre-review-packet.json')]
    if os.environ['MATCHED_SEQUENCE_UNIT'] == 'aggregate':
        mutable += [boundary(gate_directory/'completed-coverage.json')]
    guard = RuntimeGuard(manifest['files']+mutable, claim['deadline'])
    guard.mutable_boundaries = mutable; guard.protected_stage = 'recovery'; guard.packet_sha = packet['_sha']
    guard.scope = read(packet['scope_path']); guard.require_protected()
    # Direct actual-worker logging survives the venv launcher redirection boundary.
    sys.stdout = (directory/'actual-worker.log').open('a', encoding='utf-8', buffering=1)
    sys.stderr = sys.stdout
    return guard


def recovery_memory_observation(pid):
    """Read only an already verified owned worker PID; no foreign process changes."""
    import ctypes as c
    class Memory(c.Structure):
        _fields_ = [('cb', c.c_ulong), ('faults', c.c_ulong), ('peak_ws', c.c_size_t), ('ws', c.c_size_t),
                    ('peak_paged', c.c_size_t), ('paged', c.c_size_t), ('peak_nonpaged', c.c_size_t),
                    ('nonpaged', c.c_size_t), ('pagefile', c.c_size_t), ('peak_pagefile', c.c_size_t), ('private', c.c_size_t)]
    class Global(c.Structure):
        _fields_ = [('length', c.c_ulong), ('load', c.c_ulong)]+[(n, c.c_ulonglong) for n in
            ('physical', 'free_physical', 'pagefile', 'free_commit', 'virtual', 'free_virtual', 'extended')]
    kernel = c.WinDLL('kernel32', use_last_error=True); psapi = c.WinDLL('psapi', use_last_error=True)
    kernel.OpenProcess.restype = c.c_void_p; kernel.OpenProcess.argtypes = [c.c_ulong, c.c_bool, c.c_ulong]
    kernel.CloseHandle.argtypes = [c.c_void_p]
    psapi.GetProcessMemoryInfo.argtypes = [c.c_void_p, c.c_void_p, c.c_ulong]
    handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
    info = Memory(); info.cb = c.sizeof(info); global_memory = Global(); global_memory.length = c.sizeof(global_memory)
    try:
        if not handle or not psapi.GetProcessMemoryInfo(handle, c.byref(info), info.cb):
            raise c.WinError(c.get_last_error())
        if not kernel.GlobalMemoryStatusEx(c.byref(global_memory)):
            raise c.WinError(c.get_last_error())
        return dict(observed_unix=time.time(), private_bytes=info.private, working_set_bytes=info.ws,
                    peak_working_set_bytes=info.peak_ws, host_free_commit_bytes=global_memory.free_commit,
                    host_free_physical_bytes=global_memory.free_physical)
    finally:
        if handle:kernel.CloseHandle(handle)


def recovery_output_inventory():
    """Stat inventory of owned scientific outputs; control logs are excluded."""
    folders = [CACHE/n for n in ('fits', 'view-cache', 'meta', 'meta-inner', 'sequences', 'positions')]
    folders += [CACHE/'recovery-02'/n for n in ('selection', 'sealed')]
    paths = [p for folder in folders if folder.exists() for p in folder.rglob('*') if p.is_file()]
    result = STUDY/'recovery-02-result.json'
    if result.exists():paths.append(result)
    return {str(p.resolve()):stamp(p) for p in paths}


def recovery_required_outputs(unit, scope):
    directory = CACHE/'recovery-02'
    if unit in [f'outer{i}' for i in range(4, 11)]:
        return [directory/n/f'phase_pair01_p32-{unit}.json' for n in ('selection', 'sealed')]
    if unit == 'meta':
        paths = []
        for item in scope['meta']:
            if item['coverage'] != 'examined_inner22':raise RuntimeError('Unexpected recovery meta coverage')
            tag = f'{item["source"]}-{item["protocol"]}-outer1-inner1'
            paths.append(CACHE/'sequences'/f'{tag}.json')
            for kind in item['kinds']:
                paths += [CACHE/'meta-inner'/f'{tag}-{kind}.json', CACHE/'meta'/f'{tag}-{kind}'/'receipt.json']
                if kind.startswith('gru'):paths.append(CACHE/'meta'/f'{tag}-{kind}'/'best.pt')
                if kind == 'pooled_logistic':paths.append(CACHE/'meta'/f'{tag}-{kind}'/'model.pkl')
        return paths
    if unit == 'positions':
        return [CACHE/'positions'/n for n in ('accepted-sparseK1-private-view-predictions.json',
            'accepted_sparseK1_train_in_sample.json', 'accepted_sparseK1_selected_validation.json')]
    if unit == 'aggregate':return [STUDY/'recovery-02-result.json']
    raise RuntimeError('Unexpected recovery output stage')


def recovery_output_allowed(path, unit, scope):
    path = Path(path)
    if not path.is_absolute():return False
    path = path.resolve()
    if path in [p.resolve() for p in recovery_required_outputs(unit, scope)]:return True
    if unit in [f'outer{i}' for i in range(4, 11)]+['meta']:
        for root in (CACHE/'fits', CACHE/'view-cache'):
            if path.is_relative_to(root.resolve()):
                parts = path.relative_to(root.resolve()).parts
                if root.name == 'fits':
                    return len(parts) == 2 and len(parts[0]) == 64 and all(c in '0123456789abcdef' for c in parts[0]) and parts[1] in ('receipt.json', 'best.pt')
                return len(parts) == 1 and path.suffix == '.json' and len(path.stem) == 64 and all(c in '0123456789abcdef' for c in path.stem)
    if unit == 'meta' and path.is_relative_to((CACHE/'positions').resolve()):
        tags = [f'{i["source"]}-{i["protocol"]}-outer1-inner1' for i in scope['meta']]
        return path.name in [t+s+'.json' for t in tags for s in ('-training', '-evaluation-head1')]
    return False


def recovery_produced_outputs(unit, scope, before):
    after = recovery_output_inventory(); required = [str(p.resolve()) for p in recovery_required_outputs(unit, scope)]
    if not required or any(p in before or p not in after for p in required):
        raise RuntimeError('Missing or stale recovery required output')
    changed = sorted(p for p in after if before.get(p) != after[p])
    if not changed or any(not recovery_output_allowed(p, unit, scope) for p in changed):
        raise RuntimeError('Unexpected recovery output path/stage')
    if any(p not in after for p in before):raise RuntimeError('Existing recovery output removed')
    if any(Path(p).name == 'receipt.json' and read(p).get('status') != 'complete' for p in changed):
        raise RuntimeError('Recovery fit output is not complete')
    return [dict(path=p, status='complete', sha256=digest(p), stamp=after[p]) for p in changed]


def verify_recovery_unit_complete(target, unit, packet, scope, before):
    path = target/'unit-complete.json'; manifest_sha = digest(path); complete = read(path)
    outputs = complete.get('outputs')
    if (complete.get('unit') != unit or complete.get('stage') != 'recovery'
            or complete.get('status') != 'complete' or complete.get('packet_sha256') != packet['_sha']
            or complete.get('code_hashes') != code_hashes()
            or complete.get('launch_claim_sha256') != digest(target/'launch-claim.json')
            or not isinstance(outputs, list) or not outputs
            or any(not isinstance(r, dict) or r.get('status') != 'complete'
                or not isinstance(r.get('sha256'), str) or len(r['sha256']) != 64
                or not isinstance(r.get('path'), str) or not recovery_output_allowed(r['path'], unit, scope) for r in outputs)
            or complete.get('output_manifest_sha256') != object_sha(outputs)):
        raise RuntimeError('Recovery completed output manifest attestation mismatch')
    if outputs != recovery_produced_outputs(unit, scope, before):
        raise RuntimeError('Recovery produced output byte/stamp/coverage mismatch')
    endpoint_sha = digest(CACHE/'recovery-02/sealed'/f'phase_pair01_p32-{unit}.json') if unit.startswith('outer') else object_sha(outputs)
    if complete.get('endpoint_sha256') != endpoint_sha or digest(path) != manifest_sha:
        raise RuntimeError('Recovery completed endpoint/manifest byte mismatch')
    save(target/'unit-output-verification.json', dict(status='verified_after_zero_exit_and_cleanup',
        unit=unit, unit_complete_sha256=manifest_sha, output_manifest_sha256=object_sha(outputs),
        outputs=outputs, packet_sha256=packet['_sha']))
    return complete


def supervised_recovery(device):
    """Sequential new native Job per whole fold; no old fit/inference replay."""
    packet = require_recovery_gate(); directory = CACHE/'recovery-02'; clock = budget()
    if (directory/'series-claim.json').exists():
        raise RuntimeError('Recovery series already attempted; no replay')
    if digest(CACHE/'STOP') != packet['_gate']['resume_stop_sha256']:
        raise RuntimeError('Exact failed STOP resume binding required')
    plan = read(packet['forecast_path']); completed = [1, 2, 3]; omissions = []; outer_stopped = False; failed = False
    exclusive_json(directory/'series-claim.json', dict(packet_sha256=packet['_sha'], controller_pid=os.getpid(), original_budget_sha256=digest(CACHE/'budget.json')))
    (CACHE/'STOP').replace(directory/'archived-failed-attempt-STOP')
    if digest(directory/'archived-failed-attempt-STOP') != packet['_gate']['resume_stop_sha256']:
        record_stop('Recovery STOP race'); raise RuntimeError('STOP changed')
    endpoints = {str(i):digest(CACHE/'sealed'/f'phase_pair01_p32-outer{i}.json') for i in completed}
    save(directory/'completed-coverage.json', dict(completed_outer_folds=completed, cases=136,
        endpoint_sha256_by_fold=endpoints, omissions=omissions, quality_metrics_computed=False))
    old_unit = os.environ.get('MATCHED_SEQUENCE_UNIT')
    try:
        for unit in plan['units']:
            name = unit['name']; outer = name.startswith('outer'); aggregate = name == 'aggregate'
            if outer and outer_stopped:
                omissions.append(dict(stage=name, reason='earlier_whole_outer_not_admitted')); continue
            if not outer and not aggregate and completed != list(range(1, 11)):
                omissions.append(dict(stage=name, reason='primary_not_all10')); continue
            deadline = clock['scientific_end_unix'] if aggregate else plan['work_cutoff_unix']
            if time.time()+unit['forecast_seconds'] > deadline:
                omissions.append(dict(stage=name, reason='next_whole_unit_forecast_exceeds_remaining'))
                if outer:
                    outer_stopped = True
                    # Remaining outer folds stay unrun; proceed only to CPU aggregation.
                    continue
                if aggregate:
                    record_stop('Recovery CPU aggregation reserve unavailable'); break
                continue
            if outer and int(name[5:]) != len(completed)+1:
                continue
            save(directory/'completed-coverage.json', dict(completed_outer_folds=completed,
                endpoint_sha256_by_fold=endpoints, omissions=omissions, quality_metrics_computed=False))
            target = directory/name; target.mkdir(exist_ok=True)
            save(target/'admission.json', dict(unit=name, forecast_seconds=unit['forecast_seconds'], remaining_seconds=deadline-time.time(), quality_access=False))
            exclusive_json(target/'launch-claim.json', dict(unit=name, packet_sha256=packet['_sha'], deadline=deadline, original_anchor=clock['started_unix']))
            os.environ['MATCHED_SEQUENCE_UNIT'] = name
            # Recheck exact reviewed bindings before each new process, without quality access.
            require_recovery_gate()
            output_before = recovery_output_inventory()
            scope = read(packet['scope_path'])
            if any(str(p.resolve()) in output_before for p in recovery_required_outputs(name, scope)):
                raise RuntimeError('Stale recovery output before unit launch')
            helper = JOB_SOURCE.read_bytes()
            if hashlib.sha256(helper).hexdigest() != read(packet['manifest_path'])['native_job_sha256']:
                raise RuntimeError('Native helper changed')
            job = child = None; receipt = dict(stage='recovery', unit=name, status='preflight', deadline=deadline)
            samples = []
            try:
                free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).splitlines()[0]) if not aggregate else None
                if free is not None and free < 2500:raise RuntimeError('Recovery GPU free reserve')
                job = owned_job(load_job(helper), CACHE/'STOP', deadline)
                env = os.environ.copy(); env['PYTHONUTF8']='1'; env['MATCHED_SEQUENCE_SUPERVISED']=packet['_sha']
                with (target/'bootstrap-worker.log').open('x', encoding='utf-8') as log:
                    child = subprocess.Popen([sys.executable, '-m', 'research.matched_sequence_experiment', '_worker', '--stage', 'recovery', '--device', 'cpu' if aggregate else device], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW | 0x4)
                    receipt.update(child_pid=child.pid, created_suspended=True, packet_sha256=packet['_sha'], prelaunch_GPU_free_MiB=free)
                    save(target/'supervisor.json', receipt); receipt.update(job.assign_and_resume(child), status='running'); save(target/'supervisor.json', receipt)
                    last_memory = 0.
                    while child.poll() is None:
                        if (CACHE/'STOP').exists() or time.time() >= deadline:
                            record_stop('Recovery STOP/deadline'); job.terminate(); break
                        attest_pending_worker(job, child, 'recovery', packet['_sha'])
                        if (target/'worker-ownership.json').exists() and time.time()-last_memory >= 1.:
                            identity=read(target/'worker-ownership.json')
                            try:
                                sample = recovery_memory_observation(identity['actual_worker_pid']); samples.append(sample); last_memory=time.time()
                                if sample['host_free_commit_bytes'] < 512*1024**2:
                                    record_stop('Recovery host commit reserve below512MiB'); job.terminate(); break
                            except OSError:
                                if child.poll() is None:raise
                        time.sleep(.1)
                    child.wait(timeout=30); receipt.update(status='exited', returncode=child.returncode)
            finally:
                cleanup_owned(job, child, receipt, target/'supervisor.json', True)
                save(target/'memory-observations.json', dict(samples=samples, actual_historical_failure_peak_not_known=True))
            if receipt.get('returncode') != 0 or not receipt['cleanup_complete']:
                failed = True; record_stop('Recovery unit failed; no automatic retry'); break
            complete = verify_recovery_unit_complete(target, name, packet, scope, output_before)
            if outer:
                if complete.get('endpoint_sha256') != digest(directory/'sealed'/f'phase_pair01_p32-outer{int(name[5:])}.json'):
                    raise RuntimeError('Recovery sealed endpoint byte mismatch')
                endpoints[name[5:]] = complete['endpoint_sha256']
                completed.append(int(name[5:]))
                save(directory/'completed-coverage.json', dict(completed_outer_folds=completed,
                    endpoint_sha256_by_fold=endpoints, omissions=omissions, quality_metrics_computed=False))
        record_stop('Recovery ended; fresh actual POST required')
    except BaseException as error:
        failed = True; record_stop(str(error)); raise
    finally:
        save(directory/'controller-receipt.json', dict(completed_outer_folds=completed, omissions=omissions,
            failed=failed, packet_sha256=packet['_sha'], original_budget_sha256=digest(CACHE/'budget.json'),
            final_stop_sha256=digest(CACHE/'STOP') if (CACHE/'STOP').exists() else None, result_accepted=False))
        if old_unit is None:os.environ.pop('MATCHED_SEQUENCE_UNIT', None)
        else:os.environ['MATCHED_SEQUENCE_UNIT']=old_unit
    return dict(completed_outer_folds=completed, omissions=omissions, failed=failed, result_accepted=False)
