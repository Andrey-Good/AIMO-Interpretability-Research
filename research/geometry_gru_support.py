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
CACHE = ROOT / ".runtime/geometry-gru-study-v1"
STUDY = ROOT / "experiments/geometry-gru-study-v1"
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
    return CACHE / "cases" / case_id.replace(":", "__") / name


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
        raise RuntimeError("Reviewed code has changed; a new independent review is required")
    verify_snapshot(CACHE/"input-freeze.json",read(packet)["data"]["snapshot_sha256"])
    return approval


def wait_to_deadline(process,deadline):
    try:
        returncode=process.wait(timeout=max(0,deadline-time.time()))
        return dict(status="exited",returncode=returncode,finished_unix=time.time())
    except subprocess.TimeoutExpired:
        process.kill();process.wait(timeout=30)
        return dict(status="hard_timeout",returncode=process.returncode,finished_unix=time.time())


def preserve_timeout_partial(path):
    public=read(path) if Path(path).exists() else {}
    public.update(status="stopped_external_24h_timeout",complete=False,
                  limitation="Last flushed attempts/OOF are partial; no full-study completion is asserted")
    save(path,public)
    return public


def mark_interrupted_attempts(cache):
    for folder in ("attempts","screening-attempts"):
        for path in (Path(cache)/folder).glob("*.json"):
            meta=read(path)
            if meta.get("status")=="started":
                meta.update(status="interrupted_external_deadline",error_type="ExternalHardTimeout",
                            error="Child process killed at24h;last saved stage/history retained")
                save(path,meta)


def supervise_launch(device="cuda"):
    """External process deadline; preserves the last flushed partial result on hard kill."""
    require_review()
    if (CACHE/"attempts.jsonl").exists():
        raise RuntimeError("This experiment ID already has attempts; do not blindly restart/overwrite")
    started=time.time();deadline=started+24*3600
    env=os.environ.copy();env["AIMO_GEOMETRY_DEADLINE"]=str(deadline);env["PYTHONUTF8"]="1"
    log_path=CACHE/"run.log"
    with log_path.open("w",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,"-m","research.geometry_gru_experiment","run","--device",device],
                                 cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        receipt=dict(status="running",supervisor_pid=os.getpid(),child_pid=process.pid,started_unix=started,
                     hard_deadline_unix=deadline,packet_sha256=digest(CACHE/"neutral-pre-review-packet.json"),log_path=str(log_path))
        save(CACHE/"supervisor.json",receipt)
        try:
            receipt.update(wait_to_deadline(process,deadline))
            if receipt["status"]=="hard_timeout":
                mark_interrupted_attempts(CACHE)
                preserve_timeout_partial(STUDY/"result.json")
        finally:
            if process.poll() is None:
                process.kill()
            save(CACHE/"supervisor.json",receipt)
    return receipt


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="External24h geometry study supervisor")
    parser.add_argument("--supervise",action="store_true",required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    supervise_launch(args.device)
