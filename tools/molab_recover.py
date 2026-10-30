"""Resume an approved Molab recovery plan without repeating uncertain launches.

This file is the runtime-side controller. Plans and scientific inputs stay private.
It executes pinned, reviewed stage scripts; it does not implement inference, change
queues, control browsers, replace the ROOT publisher, or retry unknown launches.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time


FROZEN = {
    "model": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    "revision": "6e8885a6ff5c1dc5201574c8fd700323f23c25fa",
    "dtype": "bfloat16", "quantization": None,
    "temperature": 1, "top_k": 40, "top_p": 0.95,
    "max_tokens": 100000, "max_model_len": 131072,
    "eos_token_id": 151645, "conditions": 1249,
    "runner_sha256": "dbd3d6f40df081505caf97963a39ade154add432ed84f421ce7fdd0f36e639c9",
    "relay_sha256": "db3d0665255cd2aef7a0a6a1cb03614bd040137c86cd298a09ced68487f3233f",
}


class RecoveryStop(Exception):
    """A bounded stop reason, safe to expose without private paths or output."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def durable(path, value):
    data = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    temporary = path.with_name(path.name + ".tmp-" + os.urandom(8).hex())
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if temporary.exists():
            temporary.unlink()


def inside(root, relative):
    candidate = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise RecoveryStop("UNSAFE_PATH")
    current = root
    for component in Path(relative).parts:
        current = current / component
        if current.is_symlink():
            raise RecoveryStop("SYMLINK")
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise RecoveryStop("UNSAFE_PATH")
    return candidate


def read_json(path):
    if path.is_symlink():
        raise RecoveryStop("SYMLINK")
    return json.loads(path.read_bytes())


def process_identity(pid):
    """Return a process birth identifier, never a PID alone."""
    if type(pid) is not int or pid <= 0:
        return None
    if os.name != "nt":
        try:
            fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
            return None if fields[0] == "Z" else str(fields[19])
        except FileNotFoundError:
            return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        creation, exit_time, kernel_time, user_time = (ctypes.c_ulonglong() for _ in range(4))
        kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_ulonglong)] * 4
        if not kernel.GetProcessTimes(handle, *[ctypes.byref(x) for x in (creation, exit_time, kernel_time, user_time)]):
            raise RecoveryStop("PROCESS_IDENTITY_UNAVAILABLE")
        code = ctypes.c_ulong()
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise RecoveryStop("PROCESS_IDENTITY_UNAVAILABLE")
        return str(creation.value) if code.value == 259 else None
    finally:
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(handle)


def current_gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"],
        capture_output=True, check=True, text=True,
    )
    devices = result.stdout.strip().splitlines()
    if len(devices) != 1:
        raise RecoveryStop("GPU_COUNT_MISMATCH")
    return devices[0].strip()


def interpreter(stage):
    return sys.executable if stage["python"] == "$DRIVER_PYTHON" else stage["python"]


class SingleDriver:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        if self.path.is_symlink():
            raise RecoveryStop("SYMLINK")
        self.old_umask = os.umask(0o077)
        self.stream = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                if not self.stream.read(1):
                    self.stream.write(b"0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError):
            self.stream.close()
            os.umask(self.old_umask)
            raise RecoveryStop("DRIVER_ALREADY_RUNNING") from None
        return self

    def __exit__(self, *_):
        self.stream.close()
        os.umask(self.old_umask)


def field(value, key):
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return object()
        value = value[part]
    return value


def matches(root, predicate):
    if not predicate.get("equals"):
        raise RecoveryStop("EMPTY_COMPLETION_GUARD")
    path = inside(root, predicate["file"])
    if not path.exists():
        return False
    value = read_json(path)
    if any(field(value, key) != expected for key, expected in predicate["equals"].items()):
        return False
    # A validation status can still be visible while a collector starts. Wait
    # for its own status, then bind that status to the durable launch record.
    for key, reference in predicate.get("same_as", {}).items():
        other = inside(root, reference["file"])
        if not other.exists():
            return False
        expected = field(read_json(other), reference["key"])
        if field(value, key) != expected:
            return False
    if predicate.get("private") and os.name != "nt":
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            return False
    worker = predicate.get("worker")
    if worker:
        pid = field(value, worker["pid_key"])
        birth = field(value, worker["start_key"])
        actual = process_identity(pid)
        if actual is None or actual != str(birth):
            raise RecoveryStop("RECORDED_WORKER_NOT_CURRENT")
    return True


class Recovery:
    def __init__(self, config, config_sha256):
        self.config = config
        self.sha = config_sha256
        self.root = Path(config["root"])
        namespace = config.get("state_namespace", "recovery")
        if namespace not in ("recovery", "production"):
            raise RecoveryStop("INVALID_STATE_NAMESPACE")
        self.state_path = self.root / (namespace + "-driver-state.json")
        self.status_path = self.root / (namespace + "-driver-status.json")
        self.state = {"version": 1, "config_sha256": self.sha, "stages": {}}
        self.children = {}

    def validate(self, gpu_probe=None):
        c = self.config
        if c.get("version") != 1 or c.get("frozen") != FROZEN:
            raise RecoveryStop("FROZEN_SETTINGS_MISMATCH")
        if not self.root.is_absolute() or self.root.is_symlink() or not self.root.is_dir():
            raise RecoveryStop("ROOT_NOT_CURRENT")
        if os.name != "nt":
            info = self.root.stat()
            if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o022:
                raise RecoveryStop("ROOT_PERMISSIONS")
        if (gpu_probe or current_gpu)() != c["gpu_uuid"]:
            raise RecoveryStop("GPU_IDENTITY_MISMATCH")
        ids = [stage["id"] for stage in c["stages"]]
        if not ids or len(set(ids)) != len(ids):
            raise RecoveryStop("INVALID_STAGES")
        for stage in c["stages"]:
            if not stage["id"].replace("_", "").replace("-", "").isalnum():
                raise RecoveryStop("INVALID_STAGE_ID")
            if not stage.get("pins") or stage["script"] not in stage["pins"]:
                raise RecoveryStop("UNPINNED_STAGE")
            if not stage.get("completion", {}).get("equals"):
                raise RecoveryStop("EMPTY_COMPLETION_GUARD")
            for filename in list(stage["pins"]) + [stage["script"], stage["completion"]["file"]]:
                inside(self.root, filename)
            python_path = Path(interpreter(stage))
            # venv/bin/python is normally a symlink. Preserve that path so Python
            # finds pyvenv.cfg; the native validation stage verifies the environment.
            if not python_path.is_absolute():
                raise RecoveryStop("UNSAFE_INTERPRETER")
            if not isinstance(stage.get("args", []), list) or not all(isinstance(x, str) for x in stage.get("args", [])):
                raise RecoveryStop("INVALID_ARGUMENTS")
        if self.state_path.exists():
            state = read_json(self.state_path)
            if state.get("config_sha256") != self.sha:
                raise RecoveryStop("CONFIG_CHANGED_WITH_EXISTING_STATE")
            self.state = state

    def save(self):
        self.state["updated_unix"] = time.time()
        durable(self.state_path, self.state)

    def verify_pins(self, stage):
        for filename, expected in stage["pins"].items():
            path = inside(self.root, filename)
            raw = path.read_bytes() if path.is_file() else None
            if raw is None or digest(raw) != expected:
                raise RecoveryStop("ARTIFACT_HASH_MISMATCH")
            if path.suffix == ".py":
                try:
                    compile(raw, str(path), "exec")
                except SyntaxError:
                    raise RecoveryStop("ARTIFACT_SYNTAX_ERROR") from None

    def tick(self):
        for stage in self.config["stages"]:
            key = stage["id"]
            self.verify_pins(stage)
            record = self.state["stages"].get(key)
            # A valid old artifact does not waive current ROOT admission. Check
            # prerequisites on adoption too, and again before each later stage.
            for prerequisite in stage.get("requires", []):
                if not matches(self.root, prerequisite):
                    return {"state": "waiting_for_prerequisite", "stage": key}
            # Real artifacts and current PID birth evidence outrank an old status flag.
            if matches(self.root, stage["completion"]):
                if record is None or record.get("status") != "complete":
                    self.state["stages"][key] = {**(record or {}), "status": "complete", "verified_unix": time.time()}
                    self.save()
                continue
            if record and record.get("status") == "complete":
                raise RecoveryStop("COMPLETED_STAGE_PROOF_LOST")
            if record:
                pid = record.get("pid")
                if pid is None:
                    raise RecoveryStop("UNKNOWN_LAUNCH_DO_NOT_REPEAT")
                child = self.children.get(key)
                code = child.poll() if child else None
                actual = process_identity(pid)
                if actual is not None and actual != record.get("start_identity"):
                    raise RecoveryStop("PID_REUSED")
                if actual is None:
                    # A launcher may have delegated to a guarded child. Its birth
                    # record is required to distinguish ongoing work from a loss.
                    delegated = stage.get("delegated_worker")
                    if delegated and matches(self.root, delegated):
                        return {"state": "waiting", "stage": key}
                    if code not in (None, 0):
                        raise RecoveryStop("STAGE_PROCESS_FAILED")
                    raise RecoveryStop("STAGE_ENDED_WITHOUT_COMPLETION")
                return {"state": "running", "stage": key}
            delegated = stage.get("delegated_worker")
            if delegated and inside(self.root, delegated["file"]).exists():
                if not matches(self.root, delegated):
                    raise RecoveryStop("EXISTING_WORKER_RECORD_MISMATCH")
                if not delegated.get("worker"):
                    raise RecoveryStop("MISSING_WORKER_BIRTH_GUARD")
                value = read_json(inside(self.root, delegated["file"]))
                worker = delegated["worker"]
                self.state["stages"][key] = {
                    "status": "adopted_existing_worker",
                    "pid": field(value, worker["pid_key"]),
                    "start_identity": str(field(value, worker["start_key"])),
                }
                self.save()
                return {"state": "waiting", "stage": key}
            for filename in stage.get("absence_guards", []):
                if inside(self.root, filename).exists():
                    raise RecoveryStop("EXISTING_LAUNCH_INTENT_DO_NOT_REPEAT")
            log = inside(self.root, "recovery-" + key + ".private.log")
            if log.exists():
                raise RecoveryStop("EXISTING_LOG_WITHOUT_LAUNCH_RECORD")
            # This intent survives a crash between Popen and saving the PID.
            # Without an exact completion proof that window is UNKNOWN, not safe
            # permission to launch a second process.
            self.state["stages"][key] = {"status": "dispatch_intent", "at_unix": time.time()}
            self.save()
            fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as output:
                child = subprocess.Popen(
                    [interpreter(stage), str(inside(self.root, stage["script"])), *stage.get("args", [])],
                    cwd=self.root, stdout=output, stderr=subprocess.STDOUT,
                    start_new_session=os.name != "nt",
                    creationflags=0x08000000 if os.name == "nt" else 0,
                )
            self.children[key] = child
            identity = process_identity(child.pid)
            self.state["stages"][key].update(pid=child.pid, start_identity=identity, status="dispatched")
            self.save()
            return {"state": "dispatched", "stage": key}
        return {"state": "complete", "stage_count": len(self.config["stages"])}

    def run(self):
        if not self.root.is_absolute() or not self.root.is_dir() or self.root.is_symlink():
            raise RecoveryStop("ROOT_NOT_CURRENT")
        with SingleDriver(self.root / "recovery-driver.lock"):
            last = None
            try:
                self.validate()
                self.state["controller"] = {"pid": os.getpid(), "start_identity": process_identity(os.getpid())}
                self.save()
                while True:
                    result = self.tick()
                    if result != last:
                        print(json.dumps(result), flush=True)
                        durable(self.status_path, {**result, "at_unix": time.time()})
                        last = result
                    if result["state"] == "complete":
                        return result
                    time.sleep(2)
            except Exception as error:
                result = {"state": "stopped", "at_unix": time.time(),
                          "reason": str(error) if isinstance(error, RecoveryStop) else "UNEXPECTED_ERROR"}
                if not isinstance(error, RecoveryStop):
                    result["exception_class"] = type(error).__name__
                durable(self.status_path, result)
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--status", action="store_true", help="Read local status without launching anything")
    args = parser.parse_args()
    if args.config.is_symlink():
        raise RecoveryStop("SYMLINK")
    raw = args.config.read_bytes()
    if digest(raw) != args.config_sha256:
        raise RecoveryStop("CONFIG_HASH_MISMATCH")
    recovery = Recovery(json.loads(raw), args.config_sha256)
    if args.status:
        status = recovery.status_path
        value = read_json(status) if status.exists() else {"state": "not_started"}
        controller = read_json(recovery.state_path).get("controller", {}) if recovery.state_path.exists() else {}
        birth = process_identity(controller.get("pid"))
        value["controller_current"] = birth is not None and birth == controller.get("start_identity")
        print(json.dumps(value))
    else:
        recovery.run()


if __name__ == "__main__":
    try:
        main()
    except RecoveryStop as error:
        print(json.dumps({"state": "stopped", "reason": str(error)}), flush=True)
        raise SystemExit(2)
    except Exception as error:
        print(json.dumps({"state": "stopped", "reason": "UNEXPECTED_ERROR", "exception_class": type(error).__name__}), flush=True)
        raise SystemExit(3)
