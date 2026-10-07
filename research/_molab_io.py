"""Bounded, lossless shards and verified Drive transfers for molab collection.

This module contains no credentials. A caller supplies an authenticated Drive
service and a folder ID. Native tensors are reinterpreted, never quantized.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def native_bits(tensor):
    """Return exact native bits and a self-describing dtype; CPU transfer only."""
    import torch

    value = tensor.detach().to("cpu").contiguous()
    integer = {torch.bfloat16: torch.uint16, torch.float16: torch.uint16,
               torch.float32: torch.uint32}.get(value.dtype)
    if integer is None:
        raise TypeError(f"Unsupported native float dtype: {value.dtype}")
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite source tensor; stopping collection")
    return value.view(integer).numpy().copy(), str(value.dtype).removeprefix("torch.")


def write_shard(directory: Path, index: int, arrays: dict, schema: dict) -> dict:
    """Commit bytes before returning a receipt; interrupted writes stay partial."""
    if not arrays or any(not isinstance(v, np.ndarray) or v.dtype.hasobject for v in arrays.values()):
        raise TypeError("Shards require non-object numpy arrays")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"chunk-{index:06d}.npz"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite a shard: {path.name}")
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)  # ZIP_STORED: no dtype conversion or lossy compression.
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    receipt = {"name": path.name, "sha256": sha256_file(path),
               "size": path.stat().st_size, "schema": schema,
               "status": "local_complete"}
    atomic_json(path.with_suffix(".json"), receipt)
    return receipt


class DriveUploader:
    """Idempotent resumable uploads with metadata verification and backpressure.

    A completed upload is verified by remote bytes' checksum and size, never by
    a client-provided hash property. Local files survive every failed transfer.
    """
    def __init__(self, service, folder_id: str, buffer_limit_bytes: int = 2 * 1024**3):
        self.service, self.folder_id = service, folder_id
        self.buffer_limit_bytes = buffer_limit_bytes

    def quota(self) -> dict:
        return self.service.about().get(fields="storageQuota").execute()["storageQuota"]

    def _lookup(self, object_key: str) -> list[dict]:
        # object_key is hexadecimal; folder ID is checked before this class is constructed.
        query = (f"'{self.folder_id}' in parents and trashed = false and "
                 f"appProperties has {{ key='aimo_object_key' and value='{object_key}' }}")
        result, token = [], None
        while True:
            page = self.service.files().list(
                q=query, fields="nextPageToken,files(id,name,size,sha256Checksum,md5Checksum,appProperties)",
                pageToken=token, pageSize=100, supportsAllDrives=True,
                includeItemsFromAllDrives=True).execute()
            result.extend(page.get("files", []))
            token = page.get("nextPageToken")
            if not token:
                return result

    @staticmethod
    def _verify(remote: dict, path: Path, expected_sha: str) -> None:
        if int(remote.get("size", -1)) != path.stat().st_size:
            raise ValueError("Remote size mismatch; keeping local buffer")
        if remote.get("sha256Checksum"):
            if remote["sha256Checksum"] != expected_sha:
                raise ValueError("Remote SHA256 mismatch; keeping local buffer")
        elif remote.get("md5Checksum"):
            # MD5 is used only as the server's transport integrity check.
            h = hashlib.md5()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
                    h.update(chunk)
            if remote["md5Checksum"] != h.hexdigest():
                raise ValueError("Remote MD5 mismatch; keeping local buffer")
        else:
            raise ValueError("Server returned no content checksum; keeping local buffer")

    def upload(self, path: Path, *, case_key: str, expected_sha: str | None = None,
               deadline: float) -> dict:
        from googleapiclient.http import MediaFileUpload

        if not self.folder_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                                     for c in self.folder_id):
            raise ValueError("Invalid Drive folder ID")
        local_sha = sha256_file(path)
        if path.stat().st_size > self.buffer_limit_bytes:
            raise RuntimeError("Single file exceeds buffer budget; generation must stop")
        if time.monotonic() >= deadline:
            raise TimeoutError("Transfer deadline reached before starting")
        if expected_sha is not None and expected_sha != local_sha:
            raise ValueError("Local checksum mismatch before transfer")
        quota = self.quota()
        if "limit" in quota and int(quota["limit"]) - int(quota.get("usage", 0)) < path.stat().st_size:
            raise RuntimeError("Drive is full; generation must stop")
        object_key = hashlib.sha256(f"{case_key}/{path.name}".encode()).hexdigest()
        existing = self._lookup(object_key)
        if len(existing) > 1:
            raise RuntimeError("Duplicate remote identities; manual reconciliation required")
        if existing:
            remote = existing[0]
            self._verify(remote, path, local_sha)
        else:
            remote_id = self.service.files().generateIds(count=1, space="drive").execute()["ids"][0]
            state_path = path.with_name(path.name + ".upload-state.json")
            if state_path.exists():
                saved = json.loads(state_path.read_text(encoding="utf-8"))
                if saved["sha256"] != local_sha or saved["object_key"] != object_key:
                    raise ValueError("Upload state belongs to different bytes")
                remote_id = saved["remote_id"]
                try:
                    remote = self.service.files().get(
                        fileId=remote_id, fields="id,size,sha256Checksum,md5Checksum",
                        supportsAllDrives=True).execute()
                except Exception as exc:
                    if getattr(getattr(exc, "resp", None), "status", None) != 404:
                        raise
                else:
                    self._verify(remote, path, local_sha)
                    return self._finish(path, remote, local_sha)
            atomic_json(state_path, {"remote_id": remote_id, "object_key": object_key,
                                     "sha256": local_sha, "size": path.stat().st_size})
            request = self.service.files().create(
                body={"id": remote_id, "name": path.name, "parents": [self.folder_id],
                      "appProperties": {"aimo_object_key": object_key, "aimo_case_key": case_key}},
                media_body=MediaFileUpload(str(path), mimetype="application/octet-stream",
                                          resumable=True, chunksize=8 * 1024**2),
                fields="id,size,sha256Checksum,md5Checksum", supportsAllDrives=True)
            response, failures = None, 0
            while response is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Upload deadline; retaining local buffer and remote identity")
                try:
                    _, response = request.next_chunk(num_retries=0)
                    failures = 0
                except Exception as exc:
                    status = getattr(getattr(exc, "resp", None), "status", None)
                    payload = getattr(exc, "content", b"")
                    text = payload.decode(errors="replace") if isinstance(payload, bytes) else str(payload)
                    if status == 403 and not any(reason in text for reason in
                                                ("rateLimitExceeded", "userRateLimitExceeded")):
                        raise
                    if status not in (429, 500, 502, 503, 504, 403) and not isinstance(exc, (OSError, TimeoutError)):
                        raise
                    failures += 1
                    if failures > 5:
                        raise
                    delay = min(2**failures, 32)
                    if time.monotonic() + delay >= deadline:
                        raise TimeoutError("Transfer retry would exceed deadline") from exc
                    time.sleep(delay)
            remote = self.service.files().get(fileId=response["id"],
                fields="id,size,sha256Checksum,md5Checksum", supportsAllDrives=True).execute()
            self._verify(remote, path, local_sha)
        return self._finish(path, remote, local_sha)

    @staticmethod
    def _finish(path: Path, remote: dict, local_sha: str) -> dict:
        receipt = {"name": path.name, "remote_id": remote["id"], "sha256": local_sha,
                   "size": int(remote["size"]), "remote_checksum": remote.get("sha256Checksum") or remote.get("md5Checksum"),
                   "status": "remote_verified"}
        atomic_json(path.with_name(path.name + ".remote-receipt.json"), receipt)
        return receipt

    def commit_shard(self, path: Path, *, case_key: str, manifest: dict,
                     deadline: float) -> dict:
        """Only delete bytes after both shard AND a covering remote manifest verify."""
        receipt = self.upload(path, case_key=case_key, deadline=deadline)
        covering = dict(manifest)
        covering["shard"] = receipt
        manifest_path = path.with_name(path.name + ".manifest.json")
        atomic_json(manifest_path, covering)
        manifest_receipt = self.upload(manifest_path, case_key=case_key, deadline=deadline)
        journal = {"shard": receipt, "manifest": manifest_receipt, "status": "committed"}
        atomic_json(path.with_name(path.name + ".commit.json"), journal)
        path.unlink()
        return journal
