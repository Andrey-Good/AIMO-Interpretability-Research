"""Private files and a separate, single-thread, CPU-only resource boundary."""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'experiments/paraphrase-activation-stability-v1'
CACHE = ROOT/'.runtime/paraphrase-activation-stability-v1'
SOURCE = Path('C:/Dev/AIMO-phase-summary-study/.runtime/phase-summary-study-v1')
FREEZE = Path('C:/Dev/AIMO-geometry-gru-study/.runtime/geometry-gru-study-v2/input-freeze.json')
FREEZE_SHA = 'ed4210a78f6ca455dea1807b7eb828bf3dee4306db5646538a08f6907e4c7475'
MEMORY_CAP = 2*1024**3
WALL_CAP = 3600
CODE = [ROOT/'research'/('paraphrase_stability_'+part+'.py') for part in ('features','experiment','_support')]
CODE += [ROOT/'research/tests/test_paraphrase_stability.py', STUDY/'PLAN_RU.md']

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)

def digest(path, guard=None):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):
            value.update(block)
            if guard: guard.check()
            time.sleep(.002)
    return value.hexdigest()

def low_priority():
    if os.name=='nt':
        kernel = ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p,ctypes.c_uint32)
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x4000):
            raise ctypes.WinError(ctypes.get_last_error())

def memory_bytes(pid=None):
    if os.name!='nt':
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    from ctypes import wintypes
    class MemoryCounters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
            ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
             'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD); kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    handle=kernel.OpenProcess(0x0410,False,os.getpid() if pid is None else pid)
    if not handle: raise ctypes.WinError(ctypes.get_last_error())
    counters=MemoryCounters(); counters.cb=ctypes.sizeof(counters)
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes=(wintypes.HANDLE,ctypes.POINTER(MemoryCounters),wintypes.DWORD)
    try:
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(counters),counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return max(int(counters.WorkingSetSize),int(counters.PrivateUsage))
    finally: kernel.CloseHandle(handle)

class Guard:
    def __init__(self, allowance=WALL_CAP):
        self.started=time.monotonic(); self.allowance=float(allowance); self.peak=0
        if self.allowance<=0 or self.allowance>WALL_CAP: raise ValueError('Invalid independent CPU allowance')
    def check(self):
        if (CACHE/'CANCEL').exists(): raise InterruptedError('Task-local CANCEL requested')
        if time.monotonic()-self.started>=self.allowance: raise TimeoutError('Independent CPU wall budget exhausted')
        self.peak=max(self.peak,memory_bytes())
        if self.peak>MEMORY_CAP: raise MemoryError('Independent CPU memory cap exceeded')
    def receipt(self):
        self.check()
        return dict(seconds=time.monotonic()-self.started,peak_observed_process_bytes=self.peak,
                    maximum_process_bytes=MEMORY_CAP,wall_allowance_seconds=self.allowance)

def snapshot():
    if digest(FREEZE)!=FREEZE_SHA: raise ValueError('Frozen input bytes changed')
    frozen=read(FREEZE); rows=frozen['rows']
    if len(rows)!=426 or len(frozen['family_labels'])!=72 or len(frozen['folds'])!=10:
        raise ValueError('Frozen cohort dimensions changed')
    if len({r['case_id'] for r in rows})!=426: raise ValueError('Duplicate frozen cases')
    labels=frozen['family_labels']
    if sorted(labels.values())!=[0]*36+[1]*36: raise ValueError('Frozen labels changed')
    tests=[f for fold in frozen['folds'] for f in fold['test']]
    if sorted(tests)!=sorted(labels): raise ValueError('Frozen outer test membership changed')
    for fold in frozen['folds']:
        train,val,test=map(set,(fold['train'],fold['validation'],fold['test']))
        if train&val or train&test or val&test or train|val|test!=set(labels):
            raise ValueError('Frozen family partition overlap/incompleteness')
    for r in rows:
        if int(r['historical_robust']=='True')!=labels[r['family_id']]: raise ValueError('Case label disagreement')
    return frozen

def code_hashes():
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in CODE}

def require_pre_gate(path):
    packet_path=CACHE/'neutral-pre-review-packet.json'; gate=read(path)
    if gate.get('packet_sha256')!=digest(packet_path): raise PermissionError('Gate does not match current neutral PRE packet')
    for field in ('fresh_review_proceed','user_remarks_delivered','root_authorized'):
        if gate.get(field) is not True: raise PermissionError('Missing ROOT review/user-remarks gate: '+field)
    review=Path(gate.get('fresh_review_path',''))
    if not review.is_file() or digest(review)!=gate.get('fresh_review_sha256'):
        raise PermissionError('Fresh independent PRE review receipt is absent/changed')
    packet=read(packet_path)
    if packet['code_sha256']!=code_hashes(): raise PermissionError('Scientific code changed after PRE packet')
    for name,sha in packet['private_prepared_files_sha256'].items():
        if digest(CACHE/name)!=sha: raise PermissionError('Prepared private input changed: '+name)
    if digest(FREEZE)!=FREEZE_SHA: raise PermissionError('Frozen cohort changed after preparation')
    return packet,gate

def supervise(stage, gate=None):
    """Hard child-process wall deadline plus memory/cancellation checks; no GPU API."""
    low_priority(); CACHE.mkdir(parents=True,exist_ok=True)
    if stage=='run':
        require_pre_gate(gate)
        allowance=WALL_CAP-read(CACHE/'preparation-receipt.json')['resource']['seconds']
    else: allowance=WALL_CAP
    args=[sys.executable,'-m','research.paraphrase_stability_experiment','_'+stage,'--allowance',str(allowance)]
    if gate: args += ['--gate',str(Path(gate).resolve())]
    started=time.monotonic()
    flags=0x4000 if os.name=='nt' else 0
    with (CACHE/(stage+'.log')).open('w',encoding='utf-8') as log:
        child=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
        save(CACHE/(stage+'-supervisor.json'),dict(pid=child.pid,stage=stage,cpu_only=True,deadline_seconds=allowance))
        try:
            while child.poll() is None:
                if (CACHE/'CANCEL').exists(): raise InterruptedError('Task-local CANCEL requested')
                if time.monotonic()-started>=allowance: raise TimeoutError('Hard independent CPU wall deadline')
                if memory_bytes(child.pid)>MEMORY_CAP: raise MemoryError('Hard independent CPU memory cap')
                time.sleep(.25)
            if child.returncode: raise RuntimeError('CPU child exited with code '+str(child.returncode)+'; see '+str(CACHE/(stage+'.log')))
        except BaseException as error:
            if child.poll() is None: child.kill(); child.wait(timeout=10)
            save(CACHE/(stage+'-failure.json'),dict(status='stopped',error=type(error).__name__,message=str(error),
                seconds=time.monotonic()-started,automatic_retry=False))
            raise
    return dict(status='completed',stage=stage,seconds=time.monotonic()-started,cpu_only=True)
