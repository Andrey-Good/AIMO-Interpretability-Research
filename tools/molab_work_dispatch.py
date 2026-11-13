"""Pinned work delivery inside the existing ROOT HTTP receiver; no SDK or scheduler.

An offered assignment stays with its authenticated client until an operator has
fresh evidence permitting a replacement. Receiving or serving it never grants
an ACK lease and never means that the worker executed it.
"""
import base64
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from pathlib import Path

if not __debug__:
    raise RuntimeError("OPTIMIZED_MODE_UNSUPPORTED")

MAX_REQUEST = 16384
MAX_BUNDLE = 8 * 1024 * 1024
ARTIFACTS = {"validation", "production_install", "empty_ack", "relay_launch", "collect_launch", "automatic_launch", "admission"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def auth(key, worker, wire_sha):
    return hmac.new(key, ("ROOT-WORK-v1\0" + worker + "\0" + wire_sha).encode(), hashlib.sha256).hexdigest()


def context(worker, entry):
    return json.dumps([worker, entry["assignment_id"], entry["gpu_uuid"]], separators=(",", ":"))


def seal(key, worker, direction, clear):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    aad = ("ROOT-WORK-WIRE-v1\0" + direction + "\0" + worker).encode()
    derived = hmac.new(key, aad, hashlib.sha256).digest()
    nonce = os.urandom(12)
    return nonce + AESGCM(derived).encrypt(nonce, clear, aad)


def open_wire(key, worker, direction, wire):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    aad = ("ROOT-WORK-WIRE-v1\0" + direction + "\0" + worker).encode()
    derived = hmac.new(key, aad, hashlib.sha256).digest()
    return AESGCM(derived).decrypt(wire[:12], wire[12:], aad)


def durable_new(path, data):
    with Path(path).open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


class WorkDelivery:
    def __init__(self, config, halted):
        self.config = config
        self.store = Path(config["store"])
        self.store.mkdir(parents=True, exist_ok=True)
        self.halted = halted
        self.lock = threading.Lock()
        self.download_slot = threading.BoundedSemaphore(1)

    def handle(self, worker, wire, wire_sha, tag):
        entry = self.config["workers"].get(worker)
        if entry is None:
            return 403, None
        key = bytes.fromhex(entry["key_hex"])
        binding = context(worker, entry)
        if len(key) != 32 or not 28 < len(wire) <= MAX_REQUEST or sha(wire) != wire_sha:
            return 403, None
        if not hmac.compare_digest(auth(key, binding, wire_sha), tag):
            return 403, None
        try:
            request = json.loads(open_wire(key, binding, "request", wire))
            assert request["worker_id"] == worker
            assert request["assignment_id"] == entry["assignment_id"]
            assert request["gpu_uuid"] == entry["gpu_uuid"]
            assert str(uuid.UUID(request["client_id"])) == request["client_id"]
            assert abs(time.time() - request["issued_unix"]) <= 120
            artifact = request.get("artifact", "validation")
            assert artifact in ARTIFACTS
        except (ValueError, KeyError, TypeError, AssertionError):
            return 403, None
        except Exception:  # Includes authenticated-decryption failure; no private detail leaves ROOT.
            return 403, None
        with self.lock:
            if self.halted():
                return self.reply(key, binding, 503, {"status": "halted"})
            if entry["state"] != "ready":
                return self.reply(key, binding, 200, {"status": "no_work", "state": entry["state"]})
            offer = entry if artifact == "validation" else entry.get("artifacts", {}).get(artifact)
            if offer is None or offer["stage"] != artifact:
                return self.reply(key, binding, 409, {"status": "artifact_not_admitted"})
            claim_path = self.store / (worker + ".claim.json")
            expected_claim = {k: request[k] for k in ("worker_id", "assignment_id", "gpu_uuid", "client_id")}
            if claim_path.exists():
                if json.loads(claim_path.read_bytes()) != expected_claim:
                    return self.reply(key, binding, 409, {"status": "client_conflict"})
            else:
                durable_new(claim_path, json.dumps(expected_claim, sort_keys=True).encode())
            bundle_path = Path(offer["bundle_path"])
            if bundle_path.is_symlink() or not bundle_path.is_file():
                return self.reply(key, binding, 503, {"status": "bundle_unavailable"})
            if bundle_path.stat().st_size != offer["bundle_bytes"] or not 0 < offer["bundle_bytes"] <= MAX_BUNDLE:
                return self.reply(key, binding, 503, {"status": "bundle_mismatch"})
            bundle = bundle_path.read_bytes()
            if len(bundle) != offer["bundle_bytes"] or sha(bundle) != offer["bundle_sha256"]:
                return self.reply(key, binding, 503, {"status": "bundle_mismatch"})
            delivery_receipt = {**expected_claim, "artifact": artifact, "bundle_sha256": offer["bundle_sha256"], "bundle_bytes": offer["bundle_bytes"], "status": "delivery_attempted_not_execution"}
            receipt_path = self.store / (worker + "." + entry["assignment_id"] + "." + artifact + ".delivery.json")
            if receipt_path.exists():
                if json.loads(receipt_path.read_bytes()) != delivery_receipt:
                    return self.reply(key, binding, 409, {"status": "immutable_artifact_conflict"})
            else:
                durable_new(receipt_path, json.dumps(delivery_receipt, sort_keys=True).encode())
            result = {k: entry[k] for k in ("assignment_id", "gpu_uuid", "root")}
            result.update({k: offer[k] for k in ("stage", "bundle_sha256", "bundle_bytes")})
            result.update(status="assigned", artifact=artifact, worker_id=worker, bundle_b64=base64.b64encode(bundle).decode("ascii"))
            return self.reply(key, binding, 200, result)

    @staticmethod
    def reply(key, worker, code, result):
        return code, seal(key, worker, "reply", json.dumps(result, separators=(",", ":")).encode())


def http_work(handler, delivery):
    """Return False for the original packet route, True after handling /v1/work/."""
    import re
    match = re.fullmatch(r"/v1/work/([1-6])", handler.path)
    if not match:
        return False
    acquired = False
    try:
        entry = delivery.config["workers"].get(match[1])
        if entry is None:
            handler.send_error(403)
            return True
        key = bytes.fromhex(entry["key_hex"])
        binding = context(match[1], entry)
        if not hmac.compare_digest(auth(key, binding, handler.headers.get("X-Work-SHA256", "")), handler.headers.get("X-Work-Auth", "")):
            handler.send_error(403)
            return True
        size = int(handler.headers.get("Content-Length", "-1"))
        if handler.headers.get("Transfer-Encoding") or not 28 < size <= MAX_REQUEST:
            raise ValueError()
        acquired = delivery.download_slot.acquire(blocking=False)
        if not acquired:
            code, encoded = delivery.reply(key, binding, 202, {"status": "busy"})
        else:
            handler.connection.settimeout(15)
            body = handler.rfile.read(size)
            if len(body) != size:
                raise ValueError()
            code, encoded = delivery.handle(match[1], body, handler.headers.get("X-Work-SHA256", ""), handler.headers.get("X-Work-Auth", ""))
    except Exception:
        code, encoded = 503, None
    try:
        encoded = encoded or b""
        handler.send_response(code)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Content-Length", str(len(encoded)))
        handler.end_headers()
        handler.wfile.write(encoded)
    finally:
        if acquired:
            delivery.download_slot.release()
    return True
