"""External CPU caps and receipt transport; invokes exact reviewed run_statistics.

No audit call or method changes. The trace retains existing permutation locals
at return; it neither resamples nor recomputes any statistic.
"""
import ctypes,importlib.util,json,os,subprocess,sys,time
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
E=Path(__file__).resolve().parent;D=E.parent;ROOT=D.parents[3];sys.path.insert(0,str(ROOT))
from research import phase_sparse__support as s
SOURCE=D/'raw18_descriptive.py';SHA='6796a216ea9951c6becb4b88418e9d5917a2b959a3e02e1280df2df0a97364f8'
def save(name,obj):s.save(E/name,obj)
def read(p):return s.read(p)
def source_module():
    if s.digest(SOURCE)!=SHA:raise RuntimeError('Reviewed raw source drift')
    spec=importlib.util.spec_from_file_location('exact_raw18_descriptive',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def caps(job):
    c,w,k=job.c,job.w,job.kernel
    class Basic(c.Structure):
        _fields_=[('user',c.c_int64),('job_user',c.c_int64),('flags',w.DWORD),('min_ws',c.c_size_t),('max_ws',c.c_size_t),('active',w.DWORD),('affinity',c.c_size_t),('priority',w.DWORD),('scheduling',w.DWORD)]
    class Extended(c.Structure):
        _fields_=[('basic',Basic),('io',c.c_uint64*6),('process_memory',c.c_size_t),('job_memory',c.c_size_t),('peak_process',c.c_size_t),('peak_job',c.c_size_t)]
    k.GetCurrentProcess.restype=w.HANDLE;k.GetProcessAffinityMask.argtypes=[w.HANDLE,c.POINTER(c.c_size_t),c.POINTER(c.c_size_t)]
    available=c.c_size_t();system=c.c_size_t()
    if not k.GetProcessAffinityMask(k.GetCurrentProcess(),c.byref(available),c.byref(system)):raise c.WinError(c.get_last_error())
    one_core=available.value&-available.value
    limits=Extended();limits.basic.flags=0x2000|0x100|0x200|0x20|0x10
    limits.basic.affinity=one_core;limits.basic.priority=0x4000;limits.process_memory=limits.job_memory=2*1024**3
    if not k.SetInformationJobObject(job.handle,9,c.byref(limits),c.sizeof(limits)):raise c.WinError(c.get_last_error())
    actual=Extended()
    if not k.QueryInformationJobObject(job.handle,9,c.byref(actual),c.sizeof(actual),None):raise c.WinError(c.get_last_error())
    if actual.basic.flags!=limits.basic.flags or actual.job_memory!=limits.job_memory or actual.basic.affinity!=one_core or actual.basic.priority!=0x4000:raise RuntimeError('Native CPU cap readback failed')
    return dict(memory_job_bytes=actual.job_memory,memory_process_bytes=actual.process_memory,priority_class=actual.basic.priority,
        affinity_mask=actual.basic.affinity,one_CPU=True,BLAS_threads=1,native_readback_verified=True)
def worker():
    packet=s.digest(D/'neutral-raw18-PRE-packet.json');save('identity-request.json',dict(actual_worker_pid=os.getpid(),packet_sha256=packet))
    until=time.time()+15
    while not (E/'worker-ownership.json').exists():
        if time.time()>until:raise RuntimeError('Native CPU owner handshake timeout')
        time.sleep(.05)
    identity=read(E/'worker-ownership.json')
    if identity['actual_worker_pid']!=os.getpid() or not identity['member_of_exact_private_Job'] or identity['packet_sha256']!=packet:raise RuntimeError('CPU owned worker mismatch')
    m=source_module();trace_result={}
    def trace(frame,event,arg):
        if frame.f_code is m.exact_family_permutation.__code__ and event=='return':
            loc=frame.f_locals;trace_result.update(permutation_standardized_contrasts=loc['perm'].tolist(),permutation_max_abs_statistics=loc['maximum'].tolist(),
                observed_standardized_contrasts=loc['observed'].tolist(),all_15_actual_permutations_retained=True,from_actual_function_locals=True,no_recomputation=True)
        return trace
    sys.settrace(trace)
    try:result=m.run_statistics()
    finally:sys.settrace(None)
    save('actual-permutation-execution.json',trace_result)
    save('worker-result.json',dict(status=result['status'],seconds=result['seconds'],result_path=str(D/'raw18-descriptive-result-private.json'),
        result_sha256=s.digest(D/'raw18-descriptive-result-private.json'),source_sha256=s.digest(SOURCE),function='run_statistics',audit_rerun=False,GPU_calls=0))
def supervise():
    packet=s.digest(D/'neutral-raw18-PRE-packet.json');b,be=s.stage_budget();start=time.time();deadline=min(start+600,b['scientific_end_unix'])
    if b['scientific_end_unix']-start<630:raise TimeoutError('CPU600 plus completion tail not admitted')
    source_module() # no statistics: verifies exact module and supports the new gate only
    if (D/'raw18-statistics-claim.json').exists() or (E/'launch-claim.json').exists():raise RuntimeError('Raw replay prohibited')
    with (E/'launch-claim.json').open('x',encoding='utf-8') as out:json.dump(dict(start_unix=start,hard_deadline_unix=deadline,packet_sha256=packet),out)
    module=s.load_job(s.JOB_SOURCE.read_bytes());job=s.owned_job(module,D/'raw18-CANCEL',deadline);child=None;receipt=dict(status='preflight',packet_sha256=packet,hard_deadline_unix=deadline,source_sha256=SHA)
    try:
        receipt['native_caps']=caps(job);save('supervisor.json',receipt)
        with (E/'worker.log').open('x',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'_worker'],cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|0x4)
            receipt.update(child_pid=child.pid,created_suspended=True,status='suspended');save('supervisor.json',receipt)
            receipt.update(job.assign_and_resume(child),status='running');save('supervisor.json',receipt)
            while child.poll() is None:
                if time.time()>=deadline or (D/'raw18-CANCEL').exists():job.terminate();receipt['external_cap_or_CANCEL']=True;break
                if (E/'identity-request.json').exists() and not (E/'worker-ownership.json').exists():save('worker-ownership.json',s.verify_job_worker(job,child,read(E/'identity-request.json'),packet))
                time.sleep(.05)
            child.wait(timeout=15);receipt.update(status='exited',returncode=child.returncode)
    except BaseException as error:receipt.update(status='error',error_type=type(error).__name__,error=str(error));raise
    finally:
        errors=[]
        try:
            if child and child.poll() is None:job.terminate()
            if child:child.wait(timeout=15)
        except BaseException as error:errors.append(str(error))
        try:job.close()
        except BaseException as error:errors.append(str(error))
        receipt.update(cleanup_complete=not errors,cleanup_errors=errors);save('supervisor.json',receipt)
if __name__=='__main__':
    if sys.argv[1]=='_worker':worker()
    else:supervise()
