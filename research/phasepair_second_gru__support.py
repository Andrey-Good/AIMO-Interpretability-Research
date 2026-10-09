"""CPU-only files and native owned process protection; no automatic launch."""
from pathlib import Path
import ctypes
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from research import matched_sequence__support as native

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / '.runtime/phasepair-second-gru-v1'
ID = 'phasepair-second-gru-v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def save(path, value, exclusive=False):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE.resolve()):
        raise RuntimeError('Write escaped new experiment')
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x', encoding='utf-8') as f:
            f.write(text)
    else:
        tmp = path.with_suffix(path.suffix + '.tmp'); tmp.write_text(text, encoding='utf-8'); tmp.replace(path)


def stop(reason):
    try:
        save(HERE / 'STOP', dict(reason=str(reason), time=time.time()), exclusive=True)
    except FileExistsError:
        pass


def birth(pid, handle=None):
    from ctypes import wintypes as w
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]; k.OpenProcess.restype = w.HANDLE
    k.CloseHandle.argtypes = [w.HANDLE]; k.CloseHandle.restype = w.BOOL
    k.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
    k.GetProcessTimes.restype = w.BOOL
    owned = handle is None; h = k.OpenProcess(0x1000, False, pid) if owned else w.HANDLE(int(handle))
    if not h:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        values = [w.FILETIME() for _ in range(4)]
        if not k.GetProcessTimes(h, *[ctypes.byref(v) for v in values]):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks = (values[0].dwHighDateTime << 32) | values[0].dwLowDateTime
        return dict(pid=pid, OS_creation_FILETIME=ticks, OS_creation_unix=ticks / 1e7 - 11644473600)
    finally:
        if owned and not k.CloseHandle(h):
            raise ctypes.WinError(ctypes.get_last_error())


def gate():
    if sys.flags.optimize or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Optimized interpreter forbidden')
    packet = read(HERE / 'PRE-packet.json'); ps = digest(HERE / 'PRE-packet.json')
    accepted = read(HERE / 'ROOT-acceptance.json')
    if accepted.get('experiment_id') != ID or accepted.get('packet_sha256') != ps:
        raise RuntimeError('New exact ROOT acceptance required')
    for field in ('fresh_independent_PRE_accepted', 'findings_shared_with_user_before_launch', 'actual_fresh_reviewer_spawn_attested'):
        if accepted.get(field) is not True:
            raise RuntimeError('New PRE prerequisite: ' + field)
    if digest(accepted['review_path']) != accepted['review_sha256'] or digest(accepted['review_receipt_path']) != accepted['review_receipt_sha256']:
        raise RuntimeError('Changed PRE review')
    if read(accepted['review_receipt_path'])['packet_sha256'] != ps:
        raise RuntimeError('PRE review refers to different packet')
    for e in packet['immutable_files']:
        if digest(e['path']) != e['sha256'] or stamp(e['path']) != e['stamp']:
            raise RuntimeError('Immutable input/code changed: ' + e['path'])
    if (HERE / 'STOP').exists():
        raise RuntimeError('New experiment STOP')
    original_budget = packet['original_budget']
    if digest(original_budget['path']) != original_budget['sha256']:
        raise RuntimeError('Original absolute budget mutated')
    if read(original_budget['path'])['deadline_unix'] != packet['absolute_deadline_unix']:
        raise RuntimeError('Deadline extension forbidden')
    if time.time() >= packet['absolute_deadline_unix']:
        raise TimeoutError('Existing absolute emergency deadline expired')
    return packet, ps


class Guard:
    def __init__(self, folder, ps, budget):
        self.folder, self.ps, self.budget = folder, ps, budget
        self.require_protected()

    def require_protected(self):
        identity = read(self.folder / 'worker-ownership.json')
        if (identity['actual_worker_pid'] != os.getpid() or identity['packet_sha256'] != self.ps
                or identity['actual_interpreter_OS_birth'] != birth(os.getpid())
                or identity['member_of_exact_private_Job'] is not True or identity['owned_lineage_verified'] is not True
                or identity['controller_OS_birth'] != birth(identity['controller_OS_birth']['pid'])
                or identity['created_bootstrap_OS_birth'] != birth(identity['created_process_pid'])):
            raise RuntimeError('Exact native worker ownership required')

    def check(self):
        if (HERE / 'STOP').exists():
            raise RuntimeError('User/owned STOP')
        if time.time() >= self.budget['deadline_unix']:
            raise TimeoutError('23h emergency watchdog; convergence not established')
        value = native.recovery_memory_observation(os.getpid())
        if value['host_free_commit_bytes'] < 512 * 1024**2:
            save(self.folder / 'failure-memory.json', value)
            raise MemoryError('Host free commit below512MiB')

    def cuda_allocation(self, estimated_bytes=0):
        self.check()
        import torch
        free, total = torch.cuda.mem_get_info(0)
        if free - estimated_bytes < 2500 * 1024**2:
            save(self.folder / 'failure-cuda-memory.json', dict(free_bytes=free, total_bytes=total, estimated_bytes=estimated_bytes))
            raise MemoryError('CUDA reserve after estimated allocation below2500MiB')



def cleanup_owned(job, child, receipt):
    errors=[]; active=None; closed=False
    def attempt(name, action):
        try:
            return action()
        except BaseException as e:
            errors.append(name + ': ' + str(e)); return None
    if job is not None:
        attempt('job.terminate', job.terminate)
    if child is not None:
        if child.poll() is None:
            attempt('owned_child.kill', child.kill)
        attempt('owned_child.wait', lambda: child.wait(timeout=30))
    if job is not None:
        active = attempt('job.active_processes', job.active_processes)
        until = time.monotonic() + 5
        while active is not None and active != 0 and time.monotonic() < until:
            attempt('job.terminate_retry', job.terminate); time.sleep(.02)
            active = attempt('job.active_processes_retry', job.active_processes)
        before = len(errors); attempt('job.close', job.close); closed = before == len(errors)
    clean = child is not None and child.poll() is not None and active == 0 and closed and not errors
    receipt.update(cleanup_complete=clean, cleanup_errors=errors, owned_job_active_after_completion=active,
                   owned_job_close_succeeded=closed, owned_child_exited=child is not None and child.poll() is not None)
    return clean

def supervise(worker_args):
    packet, ps = gate()
    if any((HERE / n).exists() for n in ('launch-claim.json', 'budget.json', 'cache24', 'series-receipt.json')):
        raise RuntimeError('Experiment already consumed; preserve partial run')
    memory = native.recovery_memory_observation(os.getpid())
    save(HERE / 'startup-memory.json', memory)
    if memory['host_free_commit_bytes'] < 3 * 1024**3:
        raise MemoryError('Startup host free commit below3GiB')
    anchor = time.time()
    budget = dict(experiment_id=ID, run_started_unix=anchor, deadline_unix=packet['absolute_deadline_unix'],
                  original_budget=packet['original_budget'], ordinary_stop='validation_loss_plateau',
                  anchor_utc=datetime.datetime.fromtimestamp(anchor, datetime.timezone.utc).isoformat(),
                  deadline_extended=False, prep_seconds=packet['prep_seconds'], elapsed_total_seconds_reported=True)
    save(HERE / 'budget.json', budget, exclusive=True)
    save(HERE / 'launch-claim.json', dict(packet_sha256=ps, launcher=birth(os.getpid())), exclusive=True)
    budget_sha = digest(HERE / 'budget.json'); completed = []
    stages = [('cache24', 0, 'cache24')] + [(f'{r}-seed{s}', s, r)
                    for r in ('fc24', 'fc24_linear4') for s in (7143, 8143, 9143)]
    for stage, seed, representation in stages:
        gate()
        if digest(HERE / 'budget.json') != budget_sha:
            raise RuntimeError('Immutable new budget mutated')
        folder = HERE / stage; folder.mkdir(exist_ok=False); job = child = None
        receipt = dict(stage=stage, seed=seed, packet_sha256=ps, budget_sha256=budget_sha,
                       status='starting', deadline=budget['deadline_unix'])
        errors = []; active = None; closed = False
        try:
            helper = Path(packet['native_helper']['path']).read_bytes()
            job = native.owned_job(native.load_job(helper), HERE / 'STOP', budget['deadline_unix'])
            env = os.environ.copy(); env['PHASEPAIR_SECOND_GRU_PACKET'] = ps; env['PYTHONUTF8'] = '1'
            with (folder / 'worker.log').open('x', encoding='utf-8') as log:
                child = subprocess.Popen([sys.executable, '-m', 'research.phasepair_second_gru_experiment',
                    '_worker', stage, str(seed), representation], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW | 0x4)
                receipt['controller_OS_birth'] = birth(os.getpid())
                receipt['created_bootstrap_OS_birth'] = birth(child.pid, child._handle)
                receipt.update(job.assign_and_resume(child)); save(folder / 'supervisor.json', receipt)
                while child.poll() is None:
                    if (HERE / 'STOP').exists() or time.time() >= budget['deadline_unix']:
                        stop('User STOP or23h emergency watchdog'); job.terminate(); break
                    request = folder / 'worker-identity-request.json'
                    if request.exists() and not (folder / 'worker-ownership.json').exists():
                        req = read(request); identity = native.verify_job_worker(job, child, req, ps)
                        identity['controller_OS_birth'] = birth(os.getpid())
                        identity['created_bootstrap_OS_birth'] = receipt['created_bootstrap_OS_birth']
                        identity['actual_interpreter_OS_birth'] = birth(identity['actual_worker_pid'])
                        if identity['actual_interpreter_OS_birth'] != req['self_OS_birth']:
                            raise RuntimeError('Native birth mismatch')
                        save(folder / 'worker-ownership.json', identity)
                    memory = native.recovery_memory_observation(os.getpid())
                    if memory['host_free_commit_bytes'] < 512 * 1024**2:
                        save(folder / 'watchdog-memory.json', memory)
                        stop('512MiB host free commit floor'); job.terminate(); break
                    time.sleep(.1)
                child.wait(timeout=30)
            receipt['returncode'] = child.returncode
            if child.returncode != 0 or read(folder / 'receipt.json')['status'] != 'complete_pending_independent_POST':
                raise RuntimeError('Owned stage incomplete; preserve failure, no blind retry')
            receipt['status'] = 'worker_complete_pending_cleanup'
        except BaseException as error:
            receipt.update(status='failed', error=str(error)); stop(error)
        finally:
            clean = cleanup_owned(job, child, receipt)
            receipt['status'] = 'complete' if clean and receipt['status'] == 'worker_complete_pending_cleanup' else 'failed'
            save(folder / 'supervisor.json', receipt)
        if receipt['status'] != 'complete':
            stop('Owned stage/cleanup failed')
            save(HERE / 'series-receipt.json', dict(status='failed', completed=completed, failed_stage=stage,
                elapsed_total_seconds=time.time() - anchor, post_review_required=True))
            raise RuntimeError('Owned stage failed; no automatic retry')
        completed.append(stage)
        save(HERE / 'series-receipt.json', dict(status='running', completed=completed,
            elapsed_total_seconds=time.time() - anchor, post_review_required=True))
    save(HERE / 'series-receipt.json', dict(status='complete_pending_independent_POST', completed=completed,
        elapsed_total_seconds=time.time() - anchor, budget_sha256=budget_sha, post_review_required=True))
    stop('Two representations and all fixed seeds completed; independent POST required')
