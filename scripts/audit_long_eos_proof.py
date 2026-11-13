"""CPU-only validation of the mounted 11060-token EOS proof and 2048 baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from research._activation_store import completed_manifest
from research._activation_store import write_completed

MODEL = "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"
REVISION = "6e8885a6ff5c1dc5201574c8fd700323f23c25fa"
PREFIX_ARRAYS = ("generated_ids", "top_ids", "top_logits", "output_metrics", "generated_geometry")
IMMUTABLE = ("prompt_ids", "q_mask", "prompt_geometry", *PREFIX_ARRAYS)

# ``balanced-batch-0000`` was written at f7159a.  Its collector differs from
# the current source only by the later per-case deadline/time_budget stop
# bookkeeping.  The mounted immutable arrays below provide the numeric check;
# do not widen this allowlist without a source review.
BASELINE_F7159_COLLECTOR = "ca04062acfd6a48d1e60478ee1a0871830e5eb9b6cba8b4ac17b0c2aac8f18ae"
BASELINE_F7159_STORE = "fa24d48f736600ad32a79dfcb065ba0f594daf0f1cebf52d63c99c60355cba8a"


def _source_hash(name: str) -> str:
    return hashlib.sha256((ROOT / "research" / name).read_bytes()).hexdigest()


def _assert_identity(manifest: dict, *, eos: bool) -> dict:
    assert (manifest["model"]["model"], manifest["model"]["revision"], manifest["model"]["dtype"]) == (MODEL, REVISION, "float16")
    assert manifest["max_prompt_tokens"] == 8192
    assert manifest["selection_seed"] == 20260910
    assert manifest["do_sample"] is False and manifest["temperature"] == 1.0
    assert manifest["raw_subset"] is True
    if eos:
        assert manifest["collector_sha256"] == _source_hash("_collector.py")
        assert manifest["store_sha256"] == _source_hash("_activation_store.py")
        assert manifest["stop_reason"] == "eos" and manifest["generated_tokens"] == 11060
        return {"policy": "current_exact", "collector_sha256": manifest["collector_sha256"], "store_sha256": manifest["store_sha256"]}
    else:
        assert manifest["collector_sha256"] == BASELINE_F7159_COLLECTOR
        assert manifest["store_sha256"] == BASELINE_F7159_STORE
        assert manifest["stop_reason"] == "max_new_tokens" and manifest["generated_tokens"] == 2048
        return {"policy": "f7159a_exact_historical_pair", "collector_sha256": manifest["collector_sha256"], "store_sha256": manifest["store_sha256"],
                "reviewed_difference": "current source adds deadline/time_budget stop bookkeeping only"}


def _finite(h5: h5py.File, manifest: dict) -> None:
    for name in h5:
        values = h5[name][...]
        if np.issubdtype(values.dtype, np.floating):
            assert np.isfinite(values).all(), name
    if "native fp16 bits" in manifest.get("state_encoding", ""):
        for name in h5:
            if name.endswith("_fp16"):
                assert np.isfinite(h5[name][...].astype("<u2").view("<f2")).all(), name


def run(proof: Path, baseline: Path, out: Path) -> dict:
    p, b = completed_manifest(proof), completed_manifest(baseline)
    proof_identity = _assert_identity(p, eos=True)
    baseline_identity = _assert_identity(b, eos=False)
    assert p["case_id"] == b["case_id"] == "f6b230ca194e4:original"
    with h5py.File(baseline, "r") as old, h5py.File(proof, "r") as new:
        for name in IMMUTABLE:
            for count in (32, 2048):
                limit = count if name in PREFIX_ARRAYS else None
                np.testing.assert_array_equal(new[name][:limit], old[name][:limit])
        np.testing.assert_array_equal(new["anchors_h_fp16"][:2], old["anchors_h_fp16"][:2])
        _finite(new, p)
    report = {
        "schema": 1,
        "status": "passed",
        "kind": "mounted_real_eos_11060_exact_baseline_prefix",
        "real_eos_tokens": 11060,
        "case_id": p["case_id"],
        "model": p["model"],
        "proof_source_identity": proof_identity,
        "baseline_source_identity": baseline_identity,
        "prefixes": [32, 2048],
        "anchors": [0, 1],
        "proof_sha256": hashlib.sha256(proof.read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
    }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def self_test() -> None:
    """Exercise the real mounted-directory shape and reject a payload mutation."""
    def manifest(tokens: int, stop: str, *, historical: bool) -> dict:
        collector = BASELINE_F7159_COLLECTOR if historical else _source_hash("_collector.py")
        store = BASELINE_F7159_STORE if historical else _source_hash("_activation_store.py")
        return {"case_id": "f6b230ca194e4:original", "model": {"model": MODEL, "revision": REVISION, "dtype": "float16"},
                "collector_sha256": collector, "store_sha256": store,
                "max_prompt_tokens": 8192, "selection_seed": 20260910, "do_sample": False, "temperature": 1.0,
                "raw_subset": True, "stop_reason": stop, "generated_tokens": tokens, "state_encoding": "little-endian uint16 native fp16 bits"}
    def arrays(tokens: int) -> dict[str, torch.Tensor]:
        return {"prompt_ids": torch.tensor([1, 2, 3]), "q_mask": torch.tensor([True, False, True]),
                "prompt_geometry": torch.zeros((3, 13)), "generated_ids": torch.arange(tokens),
                "top_ids": torch.arange(tokens).reshape(tokens, 1), "top_logits": torch.zeros((tokens, 1)),
                "output_metrics": torch.zeros((tokens, 1)), "generated_geometry": torch.zeros((tokens, 13)),
                "anchors_h_fp16": torch.zeros((2, 1, 1), dtype=torch.uint16)}
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw); proof = root / "real-pilot-12288" / "cases" / "f6b230ca194e4__original.h5"; baseline = root / "balanced-batch-0000" / "cases" / "f6b230ca194e4__original.h5"
        write_completed(baseline, manifest(2048, "max_new_tokens", historical=True), arrays(2048))
        write_completed(proof, manifest(11060, "eos", historical=False), arrays(11060))
        assert run(proof, baseline, root / "audit.json")["status"] == "passed"
        wrong = root / "wrong-baseline" / "cases" / "f6b230ca194e4__original.h5"
        bad_manifest = manifest(2048, "max_new_tokens", historical=True)
        bad_manifest["collector_sha256"] = "0" * 64
        write_completed(wrong, bad_manifest, arrays(2048))
        try:
            run(proof, wrong, root / "wrong-source.json")
        except AssertionError:
            pass
        else:
            raise AssertionError("unapproved historical collector hash was accepted")
        with h5py.File(proof, "r+") as h5:
            h5["generated_ids"][0] = -1
        try:
            run(proof, baseline, root / "should-not-exist.json")
        except ValueError:
            return
        raise AssertionError("corrupted payload was accepted")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); print("self-test: passed"); return
    if not all((args.proof, args.baseline, args.out)):
        parser.error("--proof, --baseline, and --out are required")
    print(json.dumps(run(args.proof, args.baseline, args.out), indent=2))


if __name__ == "__main__":
    main()
