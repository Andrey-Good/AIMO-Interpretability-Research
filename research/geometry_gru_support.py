"""Private IO, frozen membership and run limits for the geometry GRU study."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "8")

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("AIMO_GEOMETRY_SOURCE", "C:/Dev/AIMO-Interpretability-Challenge-2026"))
CORPUS = SOURCE / "data/eos-corpus"
CACHE = ROOT / ".runtime/geometry-gru-study-v2"
STUDY = ROOT / "experiments/geometry-gru-study-v2"
DATA_CACHE = ROOT / ".runtime/geometry-gru-study-v1/cases"
CHANNELS = ("r2", "a2", "m2", "ra", "rm", "am", "a_plus_m2", "h2", "u2", "ru", "uh", "rh", "h_minus_r2")
CODE = [ROOT / "research" / f"geometry_gru_{name}.py" for name in ("features", "predictor", "experiment", "support")]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case_path(case_id, name):
    return DATA_CACHE / case_id.replace(":", "__") / name


def rows_for(rows, families):
    wanted = set(families)
    return [r for r in rows if r["family_id"] in wanted]


def code_hashes():
    return {str(p.relative_to(ROOT)): digest(p) for p in CODE}


class Limit:
    def __init__(self, hours=24, deadline=None):
        self.started = time.monotonic()
        self.seconds = min(hours*3600,max(0,deadline-time.time())) if deadline is not None else hours*3600

    def check(self):
        if time.monotonic() - self.started >= self.seconds:
            raise TimeoutError("24h hard cap reached; no automatic extension")

    def remaining(self):
        return max(0,self.seconds-(time.monotonic()-self.started))


def verify_snapshot(path,expected):
    if not Path(path).exists() or digest(path)!=expected:
        raise RuntimeError("Frozen input SHA differs from independently reviewed snapshot")


def require_review():
    packet = CACHE / "neutral-pre-review-packet.json"
    approval = read(CACHE / "approval.json")
    if approval.get("packet_sha256") != digest(packet):
        raise RuntimeError("Fresh independent pre-run review approval does not match packet")
    expected = read(packet)["code_hashes"]
    if expected != code_hashes():
        technical_packet=CACHE/"technical-resume-review-packet.json"
        technical_approval=read(CACHE/"technical-resume-approval.json")
        if technical_approval.get("packet_sha256")!=digest(technical_packet):
            raise RuntimeError("Technical resume code requires matching fresh review approval")
        technical=read(technical_packet)
        if technical.get("original_packet_sha256")!=digest(packet):
            raise RuntimeError("Technical resume approval code/source hash mismatch")
        if technical.get("code_hashes")!=code_hashes():
            require_runtime_job_approval()
    verify_snapshot(CACHE/"input-freeze.json",read(packet)["data"]["snapshot_sha256"])
    return approval


def require_runtime_job_approval():
    packet_path=CACHE/"windows-job-runtime-review-packet.json"
    packet=read(packet_path);approval=read(CACHE/"windows-job-runtime-approval.json")
    if (approval.get("packet_sha256")!=digest(packet_path) or packet.get("code_hashes")!=code_hashes()
        or packet.get("previous_technical_packet_sha256")!=digest(CACHE/"technical-resume-review-packet.json")
        or packet.get("reviewed_first_fold_packet_sha256")!=digest(CACHE/"first-fold-review-packet.json")
        or packet.get("input_sha256")!=digest(CACHE/"input-freeze.json")):
        raise RuntimeError("Windows job boundary needs matching root technical approval")
    return approval


class WindowsTrainingJob:
    """One non-inheritable kill-on-close job for this run's suspended child only."""
    def __init__(self):
        import ctypes
        from ctypes import wintypes as w
        self.c=ctypes;self.w=w;self.kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel=self.kernel
        signatures={"CreateJobObjectW":([w.LPVOID,w.LPCWSTR],w.HANDLE),
            "SetInformationJobObject":([w.HANDLE,ctypes.c_int,w.LPVOID,w.DWORD],w.BOOL),
            "AssignProcessToJobObject":([w.HANDLE,w.HANDLE],w.BOOL),
            "IsProcessInJob":([w.HANDLE,w.HANDLE,ctypes.POINTER(w.BOOL)],w.BOOL),
            "TerminateJobObject":([w.HANDLE,w.UINT],w.BOOL),"CloseHandle":([w.HANDLE],w.BOOL),
            "QueryInformationJobObject":([w.HANDLE,ctypes.c_int,w.LPVOID,w.DWORD,w.LPVOID],w.BOOL),
            "CreateToolhelp32Snapshot":([w.DWORD,w.DWORD],w.HANDLE),
            "Thread32First":([w.HANDLE,w.LPVOID],w.BOOL),"Thread32Next":([w.HANDLE,w.LPVOID],w.BOOL),
            "OpenThread":([w.DWORD,w.BOOL,w.DWORD],w.HANDLE),"ResumeThread":([w.HANDLE],w.DWORD)}
        for name,(args,result) in signatures.items():
            function=getattr(kernel,name);function.argtypes=args;function.restype=result
        class BasicLimits(ctypes.Structure):
            _fields_=[("user",ctypes.c_int64),("job_user",ctypes.c_int64),("flags",w.DWORD),
                ("min_ws",ctypes.c_size_t),("max_ws",ctypes.c_size_t),("active",w.DWORD),
                ("affinity",ctypes.c_size_t),("priority",w.DWORD),("scheduling",w.DWORD)]
        class ExtendedLimits(ctypes.Structure):
            _fields_=[("basic",BasicLimits),("io",ctypes.c_uint64*6),("process_memory",ctypes.c_size_t),
                ("job_memory",ctypes.c_size_t),("peak_process",ctypes.c_size_t),("peak_job",ctypes.c_size_t)]
        self.handle=kernel.CreateJobObjectW(None,None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits=ExtendedLimits();limits.basic.flags=0x2000 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(self.handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
            error=ctypes.get_last_error();self.close();raise ctypes.WinError(error)

    def assign_and_resume(self,process):
        c,w,k=self.c,self.w,self.kernel
        if not k.AssignProcessToJobObject(self.handle,w.HANDLE(int(process._handle))):
            raise c.WinError(c.get_last_error())
        member=w.BOOL()
        if not k.IsProcessInJob(w.HANDLE(int(process._handle)),self.handle,c.byref(member)) or not member.value:
            raise RuntimeError("Suspended child not verified inside training job")
        class ThreadEntry(c.Structure):
            _fields_=[("size",w.DWORD),("usage",w.DWORD),("id",w.DWORD),("owner",w.DWORD),
                      ("base_priority",w.LONG),("delta_priority",w.LONG),("flags",w.DWORD)]
        snapshot=k.CreateToolhelp32Snapshot(4,0) # TH32CS_SNAPTHREAD
        if snapshot==c.c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        try:
            entry=ThreadEntry();entry.size=c.sizeof(entry);found=k.Thread32First(snapshot,c.byref(entry))
            while found:
                if entry.owner==process.pid:
                    thread=k.OpenThread(2,False,entry.id) # THREAD_SUSPEND_RESUME
                    if not thread:
                        raise c.WinError(c.get_last_error())
                    try:
                        previous=k.ResumeThread(thread)
                        if previous!=1:
                            raise RuntimeError(f"Unexpected primary-thread suspend count: {previous}")
                    finally:
                        k.CloseHandle(thread)
                    return dict(child_assigned_before_resume=True,kill_on_job_close=True,
                                child_membership_verified=True,primary_thread_resume_count=previous)
                found=k.Thread32Next(snapshot,c.byref(entry))
            raise RuntimeError("Suspended child primary thread not found")
        finally:
            k.CloseHandle(snapshot)

    def active_processes(self):
        c,w=self.c,self.w
        class Accounting(c.Structure):
            _fields_=[("times",c.c_int64*4),("faults",w.DWORD),("total",w.DWORD),
                      ("active",w.DWORD),("terminated",w.DWORD)]
        info=Accounting()
        if not self.kernel.QueryInformationJobObject(self.handle,1,c.byref(info),c.sizeof(info),None):
            raise c.WinError(c.get_last_error())
        return info.active

    def terminate(self):
        if not self.kernel.TerminateJobObject(self.handle,1):
            raise self.c.WinError(self.c.get_last_error())
        until=time.monotonic()+30
        while self.active_processes():
            if time.monotonic()>until:
                raise RuntimeError("Training job members did not terminate")
            time.sleep(.01)

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle);self.handle=None


def wait_to_deadline(process,deadline,job=None):
    try:
        returncode=process.wait(timeout=max(0,deadline-time.time()))
        return dict(status="exited",returncode=returncode,finished_unix=time.time())
    except subprocess.TimeoutExpired:
        if job is not None:
            job.terminate()
        else:
            process.kill()
        process.wait(timeout=30)
        return dict(status="hard_timeout",returncode=process.returncode,finished_unix=time.time(),
                    owned_job_active_after_kill=job.active_processes() if job is not None else None)


def preserve_timeout_partial(path):
    public=read(path) if Path(path).exists() else {}
    public.update(status="stopped_external_24h_timeout",complete=False,
                  limitation="Last flushed attempts/OOF are partial; no full-study completion is asserted")
    save(path,public)
    return public


def mark_interrupted_attempts(cache,exclude_paths=()):
    # A resumed supervisor may terminate only attempts created by its own child.
    # Legacy started records retain their unknown earlier cause and exact bytes.
    excluded={str(Path(path).resolve()) for path in exclude_paths}
    for folder in ("attempts","screening-attempts"):
        for path in (Path(cache)/folder).glob("*.json"):
            if str(path.resolve()) in excluded:
                continue
            meta=read(path)
            if meta.get("status")=="started":
                meta.update(status="interrupted_external_deadline",error_type="ExternalHardTimeout",
                            error="Child process killed at24h;last saved stage/history retained")
                save(path,meta)


def process_alive(pid):
    if not pid:
        return False
    if os.name=="nt":
        import ctypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x00100000,False,int(pid))
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(ctypes.c_void_p(handle),0)==258
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(int(pid),0)
        return True
    except ProcessLookupError:
        return False


def supervise_launch(device="cuda",resume=False):
    """External process deadline; preserves the last flushed partial result on hard kill."""
    require_review()
    if (CACHE/"attempts.jsonl").exists() and not resume:
        raise RuntimeError("This experiment ID already has attempts; do not blindly restart/overwrite")
    if resume:
        old=read(CACHE/"supervisor.json")
        if any(process_alive(old.get(key)) for key in ("supervisor_pid","child_pid")):
            raise RuntimeError("Previous supervisor/child is alive; refuse duplicate resume")
        history=CACHE/"supervisor-history.jsonl"
        with history.open("a",encoding="utf-8") as file:
            previous=dict(old,observed_unix=time.time())
            if old.get("status")=="running":
                previous["status"]="interrupted_unknown_process_exit"
            file.write(json.dumps(previous)+"\n")
    started=time.time()
    deadline=read(CACHE/"neutral-pre-review-packet.json")["protocol"]["budget"]["absolute_deadline_unix"]
    if deadline<=started:
        raise TimeoutError("Original whole-study24hdeadline is already exhausted; no extension")
    env=os.environ.copy();env["AIMO_GEOMETRY_DEADLINE"]=str(deadline);env["PYTHONUTF8"]="1"
    log_path=CACHE/"run.log"
    prior_attempt_paths=[str(path.resolve()) for folder in ("attempts","screening-attempts")
                         for path in (CACHE/folder).glob("*.json")]
    with log_path.open("a" if resume else "w",encoding="utf-8") as log:
        command=[sys.executable,"-m","research.geometry_gru_experiment","run","--device",device]
        if resume:
            command.append("--resume")
        job=WindowsTrainingJob() if os.name=="nt" else None
        process=None
        try:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                creationflags=(subprocess.CREATE_NO_WINDOW|0x4) if job is not None else 0) # CREATE_SUSPENDED
            job_receipt=job.assign_and_resume(process) if job is not None else {}
        except BaseException:
            if process is not None and process.poll() is None:
                process.kill();process.wait(timeout=30)
            if job is not None:
                job.close()
            raise
        receipt=dict(status="running",supervisor_pid=os.getpid(),child_pid=process.pid,started_unix=started,
                     hard_deadline_unix=deadline,packet_sha256=digest(CACHE/"neutral-pre-review-packet.json"),
                     code_hashes=code_hashes(),resume=resume,log_path=str(log_path))
        receipt["attempt_paths_existing_before_launch"]=prior_attempt_paths
        receipt["windows_training_job"]=job_receipt
        if (CACHE/"windows-job-runtime-review-packet.json").exists():
            receipt["windows_job_runtime_packet_sha256"]=digest(CACHE/"windows-job-runtime-review-packet.json")
        save(CACHE/"supervisor.json",receipt)
        try:
            receipt.update(wait_to_deadline(process,deadline,job))
            if receipt["status"]=="hard_timeout":
                mark_interrupted_attempts(CACHE,exclude_paths=prior_attempt_paths)
                preserve_timeout_partial(STUDY/"result.json")
        finally:
            if job is not None:
                receipt["owned_job_members_before_close"]=job.active_processes()
                job.terminate();job.close()
                receipt["owned_job_cleanup_complete"]=True
            elif process.poll() is None:
                process.kill()
            save(CACHE/"supervisor.json",receipt)
    return receipt


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="External24h geometry study supervisor")
    parser.add_argument("--supervise",action="store_true",required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    supervise_launch(args.device,args.resume)
