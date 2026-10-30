"""Small native worker bootstrap. SPEC is supplied privately by ROOT.

Downloads only the pinned, reviewed assignment from the existing authenticated
ROOT endpoint. The assignment retains its own exact guards and launch lock.
"""
import base64
import hashlib
import hmac
import json
import os
import pathlib
import stat
import subprocess
import time
import urllib.parse
import urllib.request
import uuid

if not __debug__:
    raise RuntimeError("OPTIMIZED_MODE_UNSUPPORTED")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sync_dir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def wx(p, b):
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        assert f.write(b) == len(b)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(p.parent)


def read_private(p, limit):
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        s = os.fstat(fd)
        assert stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid() and stat.S_IMODE(s.st_mode) == 0o600
        assert s.st_size <= limit
        b = os.read(fd, s.st_size + 1)
        assert len(b) == s.st_size
        return b
    finally:
        os.close(fd)


def wire(key, worker, direction, value, decrypt=False):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    aad = ("ROOT-WORK-WIRE-v1\0" + direction + "\0" + worker).encode()
    cipher = AESGCM(hmac.new(key, aad, hashlib.sha256).digest())
    if decrypt:
        return cipher.decrypt(value[:12], value[12:], aad)
    nonce = os.urandom(12)
    return nonce + cipher.encrypt(nonce, value, aad)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("REDIRECT_FORBIDDEN")


def run(spec):
    assert str(uuid.UUID(spec["assignment_id"])) == spec["assignment_id"]
    artifact = spec.get("artifact", "validation")
    assert artifact in {"validation", "production_install", "empty_ack", "relay_launch", "collect_launch", "automatic_launch", "admission"}
    assert spec["stage"] == artifact
    root = pathlib.Path(spec["root"])
    s = root.lstat()
    assert stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid() and not (s.st_mode & 0o022)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=5).stdout.strip()
    assert gpu == spec["gpu_uuid"]
    setup = json.loads(read_private(root / "setup-status.json", 16384))
    assert setup["phase"] == "setup_ready" and setup["model_revision"] == spec["model_revision"] and setup["all_shards_present"] is True
    assert not (root / "setup-failure.json").exists()
    delivery = root / (".pc-work-" + spec["assignment_id"])
    try:
        os.mkdir(delivery, 0o700)
        sync_dir(root)
    except FileExistsError:
        pass
    s = delivery.lstat()
    assert stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid() and stat.S_IMODE(s.st_mode) == 0o700
    client_path = delivery / "client.json"
    if not client_path.exists():
        wx(client_path, json.dumps({"client_id": str(uuid.uuid4())}).encode())
    client = json.loads(read_private(client_path, 16384))
    if artifact != "validation":
        next_directory = delivery / ("artifact-" + artifact)
        try:
            os.mkdir(next_directory, 0o700)
            sync_dir(delivery)
        except FileExistsError:
            pass
        delivery = next_directory
        s = delivery.lstat()
        assert stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid() and stat.S_IMODE(s.st_mode) == 0o700
    intent = delivery / "execution-intent.json"
    if intent.exists():
        raise RuntimeError("EXISTING_EXECUTION_UNKNOWN_DO_NOT_REPEAT")
    worker = str(spec["worker_id"])
    assert worker in tuple("123456")
    url = urllib.parse.urlsplit(spec["endpoint"])
    assert url.scheme == "https" and url.path in ("", "/") and not url.query and not url.fragment and not url.username
    key = bytes.fromhex(spec["key_hex"])
    assert len(key) == 32
    binding = json.dumps([worker, spec["assignment_id"], gpu], separators=(",", ":"))
    request = dict(worker_id=worker, assignment_id=spec["assignment_id"], gpu_uuid=gpu, client_id=client["client_id"], artifact=artifact, issued_unix=time.time())
    body = wire(key, binding, "request", json.dumps(request, separators=(",", ":")).encode())
    body_sha = sha(body)
    tag = hmac.new(key, ("ROOT-WORK-v1\0" + binding + "\0" + body_sha).encode(), hashlib.sha256).hexdigest()
    req = urllib.request.Request(spec["endpoint"].rstrip("/") + "/v1/work/" + worker, data=body, headers={"Content-Type": "application/octet-stream", "X-Work-SHA256": body_sha, "X-Work-Auth": tag}, method="POST")
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=45) as response:
        encoded = response.read(12 * 1024 * 1024 + 1)
    assert len(encoded) <= 12 * 1024 * 1024
    result = json.loads(wire(key, binding, "reply", encoded, decrypt=True))
    assert result["status"] == "assigned"
    assert result["artifact"] == artifact
    for name in ("worker_id", "assignment_id", "gpu_uuid", "root", "stage", "bundle_sha256", "bundle_bytes"):
        assert result[name] == spec[name]
    source = base64.b64decode(result["bundle_b64"], validate=True)
    assert len(source) == spec["bundle_bytes"] and sha(source) == spec["bundle_sha256"]
    code = compile(source, "<ROOT-pinned-assignment>", "exec")
    source_path = delivery / "assignment.py"
    if source_path.exists():
        assert read_private(source_path, spec["bundle_bytes"]) == source
    else:
        wx(source_path, source)
    wx(intent, json.dumps({"assignment_id": spec["assignment_id"], "bundle_sha256": sha(source), "status": "execution_attempted_UNKNOWN"}, sort_keys=True).encode())
    exec(code, {"__builtins__": __builtins__, "__name__": "__ROOT_assignment__"})
    wx(delivery / "carrier-returned.json", json.dumps({"assignment_id": spec["assignment_id"], "status": "carrier_returned_not_validation_PASS"}).encode())
    print(spec["marker"] + " " + json.dumps({"status": "carrier_returned_not_validation_PASS", "worker_id": worker}), flush=True)


if __name__ == "__main__":
    import sys
    run(json.loads(pathlib.Path(sys.argv[1]).read_bytes()))
