"""CPU-only integrity and numeric audit for a completed activation batch.

Example:
  uv run python scripts/audit_activation_batch.py --root D:/aimo-activations/run-v3 \
      --out D:/aimo-audits/run-v3

The report deliberately contains aggregate counts and numerical summaries, never
prompts, decoded answers, token IDs, or activation vectors.  It accepts only
closed ``.h5`` files; ``.partial.h5`` files are reported but never trusted.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import h5py
import numpy as np


SCHEMA = 1
PHASES = ("Q", "R", "A", "G_unsegmented")
GEOMETRY_CHANNELS = ("r2", "a2", "m2", "ra", "rm", "am", "a_plus_m2",
                     "h2", "u2", "ru", "uh", "rh", "h_minus_r2")


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, help="collector output directory (contains cases/)")
    parser.add_argument("--out", type=Path, help="new or empty report directory")
    parser.add_argument("--case-selection", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/balanced72-k5-20260914/case-selection.json",
                        help="ordered selection; its first --expected-count IDs are required")
    parser.add_argument("--originals", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/balanced72-k5-20260914/collection_original_tasks.json",
                        help="full 137-family originals used to fix the raw subset before case selection")
    parser.add_argument("--expected-count", type=int, default=96)
    parser.add_argument("--chunk-rows", type=int, default=16, help="HDF5 rows read per numeric chunk")
    parser.add_argument("--self-test", action="store_true", help="make known-good and known-bad tiny archives, then audit them")
    return parser.parse_args()


def add_flag(report: dict[str, Any], code: str, detail: str, *, severity: str = "error") -> None:
    report["flags"].append({"severity": severity, "code": code, "detail": detail})


def percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "p05": None, "p50": None, "p95": None}
    data = np.asarray(values, dtype=np.float64)
    return {"n": int(data.size), "p05": float(np.percentile(data, 5)),
            "p50": float(np.percentile(data, 50)), "p95": float(np.percentile(data, 95))}


def iter_rows(dataset: h5py.Dataset, chunk_rows: int):
    if dataset.ndim == 0:
        yield np.asarray(dataset[()])
        return
    for start in range(0, dataset.shape[0], max(1, chunk_rows)):
        yield np.asarray(dataset[start:start + chunk_rows])


def stream_sha256(dataset: h5py.Dataset, chunk_rows: int) -> str:
    """Match write_completed: SHA-256 of C-order NumPy bytes without loading all rows."""
    hasher = hashlib.sha256()
    for chunk in iter_rows(dataset, chunk_rows):
        hasher.update(np.ascontiguousarray(chunk).tobytes(order="C"))
    return hasher.hexdigest()


def decode_native_bits(bits: np.ndarray, tag: str) -> np.ndarray:
    """Decode collector's little-endian uint16 native FP16/BF16 storage."""
    words = np.ascontiguousarray(bits, dtype="<u2")
    if tag == "fp16":
        return words.view("<f2").astype(np.float32)
    if tag == "bf16":
        widened = words.astype("<u4") << np.uint32(16)
        return widened.view("<f4")
    raise ValueError(f"unknown state tag {tag!r}")


def state_tag(manifest: dict[str, Any]) -> str | None:
    encoding = manifest.get("state_encoding", "")
    if "native fp16 bits" in encoding:
        return "fp16"
    if "native bf16 bits" in encoding:
        return "bf16"
    return None


def selection_ids(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"format", "case_ids"} or data.get("format") != 1:
        raise ValueError(f"invalid case selection schema: {path}")
    ids = data["case_ids"]
    if not isinstance(ids, list) or len(set(ids)) != len(ids):
        raise ValueError(f"selection must have unique IDs: {path}")
    return ids


def raw_families(families: set[str]) -> set[str]:
    key = lambda family: hashlib.sha256(("raw-v1\0" + family).encode()).digest()
    return set(sorted(families, key=key)[:12])


def universe_families(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = data.get("tasks") if isinstance(data, dict) else None
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"invalid originals payload: {path}")
    families = {task.get("family_id") for task in tasks if isinstance(task, dict)}
    if not families or any(not isinstance(family, str) or not family for family in families):
        raise ValueError(f"originals lacks nonempty family IDs: {path}")
    return families


def numeric_summary(values: np.ndarray) -> dict[str, Any]:
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    finite = np.isfinite(flat)
    result: dict[str, Any] = {"values": int(flat.size), "nonfinite": int((~finite).sum())}
    if finite.any():
        good = flat[finite]
        result.update(min=float(good.min()), max=float(good.max()), mean=float(good.mean()),
                      variance=float(good.var()), exact_zero_rate=float(np.mean(good == 0)))
    return result


def check_dataset_shape(name: str, ds: h5py.Dataset, manifest: dict[str, Any], flags: list[dict[str, str]]) -> None:
    def bad(detail: str) -> None:
        flags.append({"severity": "error", "code": "schema", "detail": f"{manifest.get('case_id', '?')} {name}: {detail}"})
    generated = int(manifest.get("generated_tokens", -1)); prompt = int(manifest.get("prompt_tokens", -1))
    if name in {"generated_ids", "generated_roles", "service_mask"} and (ds.ndim != 1 or ds.shape[0] != generated): bad("must be [generated_tokens]")
    if name in {"prompt_ids", "q_mask"} and (ds.ndim != 1 or ds.shape[0] != prompt): bad("must be [prompt_tokens]")
    if name in {"top_ids", "top_logits"} and (ds.ndim != 2 or ds.shape != (generated, 20)): bad("must be [generated_tokens, 20]")
    if name == "output_metrics" and (ds.ndim != 2 or ds.shape != (generated, 4)): bad("must be [generated_tokens, 4]")
    if name == "generated_geometry" and (ds.ndim != 3 or ds.shape[0] != generated or ds.shape[-1] != 13): bad("must be [generated_tokens, blocks, 13]")
    if name == "prompt_geometry" and (ds.ndim != 3 or ds.shape[0] != prompt or ds.shape[-1] != 13): bad("must be [prompt_tokens, blocks, 13]")
    if name in {"phase_geometry_n", "phase_h_n"} and ds.shape != (4,): bad("must be [4]")
    if name in {"phase_geometry_mean", "phase_geometry_m2", "phase_h_mean", "phase_h_m2"} and ds.ndim != 2 or name in {"phase_geometry_mean", "phase_geometry_m2", "phase_h_mean", "phase_h_m2"} and ds.shape[0] != 4: bad("must begin with 4 phases")


def update_geometry(dataset: h5py.Dataset, summary: dict[str, Any], chunk_rows: int) -> None:
    # Values are [tokens, layers, channels], so all identities are evaluated at their native axes.
    nonfinite = negative_norm = invalid_cosine = identity_bad = 0
    identity_abs: list[float] = []; residual_to_next_r: list[float] = []
    for chunk in iter_rows(dataset, chunk_rows):
        data = np.asarray(chunk, dtype=np.float32)
        nonfinite += int((~np.isfinite(data)).sum())
        if data.size == 0 or data.shape[-1] != 13:
            continue
        finite = np.isfinite(data).all(axis=-1)
        r2, a2, m2, ra, rm, am, apm2, h2, _u2, _ru, _uh, rh, hmr2 = [data[..., i] for i in range(13)]
        negative_norm += int(((r2 < 0) | (a2 < 0) | (m2 < 0) | (h2 < 0)).sum())
        for dot, left, right in ((ra, r2, a2), (rm, r2, m2), (am, a2, m2), (rh, r2, h2)):
            denom = np.sqrt(np.maximum(left * right, 0))
            valid = finite & (denom > 1e-12)
            cosine = np.zeros_like(dot); cosine[valid] = dot[valid] / denom[valid]
            invalid_cosine += int((valid & (np.abs(cosine) > 1.001)).sum())
        residual = np.maximum(np.abs(apm2 - (a2 + m2 + 2 * am)), np.abs(hmr2 - (h2 + r2 - 2 * rh)))
        identity_abs.extend(residual[finite].reshape(-1).astype(float).tolist())
        # A decoder block's h is the following block's residual.  Allow a small
        # relative tolerance because states were rounded to FP16/BF16 before norms.
        if data.shape[-2] > 1:
            left, right = h2[..., :-1], r2[..., 1:]
            scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
            residual_to_next_r.extend((np.abs(left - right) / scale).reshape(-1).astype(float).tolist())
    summary["geometry"] = {"nonfinite": nonfinite, "negative_norm_entries": negative_norm,
                           "cosine_out_of_range_entries": invalid_cosine,
                           "identity_abs_residual": percentiles(identity_abs),
                           "h2_to_next_layer_r2_relative_residual": percentiles(residual_to_next_r)}


def raw_norm_coherence(h5: h5py.File, tag: str, item: dict[str, Any], report: dict[str, Any]) -> None:
    """Raw h/a/m frames must reproduce geometry at exactly their stored positions."""
    results: dict[str, Any] = {}
    for phase, geom_name, pos_name in (("q", "prompt_geometry", "raw_q_positions"), ("g", "generated_geometry", "raw_g_positions")):
        if geom_name not in h5 or pos_name not in h5:
            continue
        positions = np.asarray(h5[pos_name][...], dtype=np.int64)
        geometry = np.asarray(h5[geom_name][...], dtype=np.float32)
        if positions.size == 0:
            results[phase] = {"frames": 0}; continue
        if np.any(positions < 0) or np.any(positions >= geometry.shape[0]):
            add_flag(report, "raw_position", f"{item.get('file')}: {phase} raw position outside geometry")
            continue
        expected_channels = {"h": 7, "a": 1, "m": 2}; phase_result: dict[str, Any] = {"frames": int(positions.size)}
        for name, channel in expected_channels.items():
            ds_name = f"raw_{phase}_{name}_{tag}"
            if ds_name not in h5:
                add_flag(report, "raw_dataset", f"{item.get('file')}: missing {ds_name}"); continue
            states = decode_native_bits(np.asarray(h5[ds_name][...]), tag).astype(np.float32)
            if states.ndim != 3 or states.shape[:2] != (positions.size, geometry.shape[1]):
                add_flag(report, "raw_shape", f"{item.get('file')}: {ds_name} does not align with geometry"); continue
            observed = np.sum(states * states, axis=-1)
            expected = geometry[positions, :, channel]
            relative = np.abs(observed - expected) / np.maximum(1.0, np.maximum(np.abs(observed), np.abs(expected)))
            phase_result[name + "_norm_relative_residual"] = percentiles(relative.reshape(-1).astype(float).tolist())
            if np.any(relative > 0.02):
                add_flag(report, "raw_geometry_mismatch", f"{item.get('file')}: {phase}/{name} norm differs from geometry beyond FP16 tolerance")
        results[phase] = phase_result
    if results: item["raw_geometry_coherence"] = results


def audit_file(path: Path, report: dict[str, Any], chunk_rows: int) -> dict[str, Any] | None:
    item: dict[str, Any] = {"file": path.name, "status": "ok", "arrays": {}}
    try:
        with h5py.File(path, "r") as h5:
            try:
                manifest = json.loads(h5.attrs["manifest"])
                payload = json.loads(h5.attrs["payload"])
            except (KeyError, json.JSONDecodeError, TypeError) as exc:
                add_flag(report, "manifest_or_payload_missing", f"{path.name}: {exc}")
                item["status"] = "invalid"; return item
            if h5.attrs.get("manifest_sha256") != digest(manifest):
                add_flag(report, "manifest_hash", f"{path.name}: manifest SHA-256 mismatch")
            if not isinstance(payload, dict) or set(h5.keys()) != set(payload):
                add_flag(report, "payload_set", f"{path.name}: datasets differ from payload manifest")
            for name in sorted(h5.keys()):
                ds = h5[name]; check_dataset_shape(name, ds, manifest, report["flags"])
                expected = payload.get(name, {}) if isinstance(payload, dict) else {}
                actual = {"shape": list(ds.shape), "dtype": str(ds.dtype), "sha256": stream_sha256(ds, chunk_rows)}
                item["arrays"][name] = {"shape": actual["shape"], "dtype": actual["dtype"]}
                if actual != expected:
                    add_flag(report, "payload_hash_or_schema", f"{path.name}: {name} differs from payload manifest")
                if np.issubdtype(ds.dtype, np.floating):
                    values = []
                    for chunk in iter_rows(ds, chunk_rows): values.append(np.asarray(chunk))
                    item["arrays"][name]["quality"] = numeric_summary(np.concatenate([x.reshape(-1) for x in values]) if values else np.array([]))
                    if item["arrays"][name]["quality"]["nonfinite"]:
                        add_flag(report, "float_nonfinite", f"{path.name}: {name} contains nonfinite values")
                if name in {"prompt_geometry", "generated_geometry"}:
                    update_geometry(ds, item["arrays"][name], chunk_rows)
                    geometry = item["arrays"][name]["geometry"]
                    if geometry["nonfinite"] or geometry["negative_norm_entries"] or geometry["cosine_out_of_range_entries"]:
                        add_flag(report, "geometry_invalid", f"{path.name}: {name} has invalid numeric geometry")
            tag = state_tag(manifest)
            if tag is None:
                add_flag(report, "state_encoding", f"{path.name}: unsupported {manifest.get('state_encoding')!r}")
            else:
                state_quality = {"tag": tag, "arrays": {}}
                for name, ds in h5.items():
                    if name.endswith("_" + tag) and ds.dtype == np.dtype("uint16"):
                        chunks = [decode_native_bits(chunk, tag) for chunk in iter_rows(ds, chunk_rows)]
                        state_quality["arrays"][name] = numeric_summary(np.concatenate([x.reshape(-1) for x in chunks]) if chunks else np.array([]))
                        if state_quality["arrays"][name]["nonfinite"]:
                            add_flag(report, "state_nonfinite", f"{path.name}: {name} contains nonfinite decoded states")
                item["state_quality"] = state_quality
                if manifest.get("raw_subset"):
                    raw_norm_coherence(h5, tag, item, report)
            check_semantics(h5, manifest, item, report)
            item["case_id"] = manifest.get("case_id"); item["family_id"] = manifest.get("family_id")
            item["raw_subset"] = manifest.get("raw_subset")
            item["anchors"] = anchors_for_pair_metrics(h5, tag)
    except OSError as exc:
        add_flag(report, "hdf5_open", f"{path.name}: {exc}")
        item["status"] = "invalid"
    return item


def check_semantics(h5: h5py.File, manifest: dict[str, Any], item: dict[str, Any], report: dict[str, Any]) -> None:
    case = str(manifest.get("case_id", "?"))
    required = {"generated_ids", "generated_roles", "top_ids", "top_logits", "output_metrics", "prompt_ids", "q_mask",
                "service_mask", "prompt_geometry", "generated_geometry", "phase_geometry_n", "phase_h_n", "anchors_h_"}
    keys = set(h5.keys())
    for name in required - {"anchors_h_"}:
        if name not in keys: add_flag(report, "required_dataset", f"{case}: missing {name}")
    if not any(name.startswith("anchors_h_") for name in keys): add_flag(report, "required_dataset", f"{case}: missing anchors state")
    tag = state_tag(manifest)
    if manifest.get("raw_subset") and tag is not None:
        for phase in ("q", "g"):
            for name in ("positions", "h", "a", "m"):
                suffix = "" if name == "positions" else "_" + tag
                required_name = f"raw_{phase}_{name}{suffix}"
                if required_name not in keys: add_flag(report, "required_raw_dataset", f"{case}: missing {required_name}")
    if "q_mask" in h5 and not np.any(h5["q_mask"][...] != 0): add_flag(report, "empty_question_mask", f"{case}: no question tokens")
    if "top_logits" in h5 and h5["top_logits"].shape[1:] == (20,):
        top = np.asarray(h5["top_logits"][...], dtype=np.float32)
        if top.size and np.any(np.diff(top, axis=1) > 1e-5): add_flag(report, "top_logits_order", f"{case}: top logits are not nonincreasing")
    if "output_metrics" in h5:
        metrics = np.asarray(h5["output_metrics"][...], dtype=np.float32)
        if metrics.size:
            entropy = metrics[:, 1]
            item["output"] = {"entropy": numeric_summary(entropy), "top1_top2_margin": {}}
            if np.any(entropy < -1e-5): add_flag(report, "negative_entropy", f"{case}: entropy below zero")
            if "top_logits" in h5:
                logits = np.asarray(h5["top_logits"][...], dtype=np.float64); logz = metrics[:, 0].astype(np.float64)
                if np.any(logits[:, 0] > logz + 1e-4): add_flag(report, "logit_logz_bound", f"{case}: top logit exceeds logZ")
                margin = np.exp(np.clip(logits[:, 0] - logz, -745, 0)) - np.exp(np.clip(logits[:, 1] - logz, -745, 0)) if logits.size else np.array([])
                item["output"]["top1_top2_margin"] = numeric_summary(margin)
                if np.any((margin < -1e-5) | (margin > 1.00001)): add_flag(report, "margin_range", f"{case}: top-1/top-2 margin outside [0,1]")
            if manifest.get("do_sample") is False and np.any(np.abs(metrics[:, 3]) > 1e-5):
                add_flag(report, "greedy_policy_logp", f"{case}: greedy policy log-probability is not zero")
    phase = {}
    for prefix in ("phase_geometry", "phase_h"):
        n_name, m2_name = prefix + "_n", prefix + "_m2"
        if n_name in h5:
            n = np.asarray(h5[n_name][...], dtype=np.int64)
            phase[prefix] = {name: int(count) for name, count in zip(PHASES, n)}
            if m2_name in h5:
                m2 = np.asarray(h5[m2_name][...], dtype=np.float32)
                if np.any(m2 < -1e-5): add_flag(report, "negative_m2", f"{case}: {m2_name} has negative variance accumulator")
    if "phase_geometry_n" in h5 and "phase_h_n" in h5 and not np.array_equal(h5["phase_geometry_n"][...], h5["phase_h_n"][...]):
        add_flag(report, "phase_count_mismatch", f"{case}: geometry and h phase counts differ")
    if phase: item["phase_counts"] = phase
    generated = int(manifest.get("generated_tokens", -1)); stop = manifest.get("stop_reason")
    item["token_lengths"] = {"prompt": manifest.get("prompt_tokens"), "generated": generated, "stop_reason": stop,
                             "truncated_at_limit": bool(stop == "max_new_tokens" and generated == manifest.get("max_new_tokens"))}
    if stop == "eos" and generated <= 0: add_flag(report, "eos_incoherent", f"{case}: EOS stop with no generated token")


def anchors_for_pair_metrics(h5: h5py.File, tag: str | None) -> np.ndarray | None:
    if tag is None: return None
    name = "anchors_h_" + tag
    if name not in h5: return None
    values = decode_native_bits(np.asarray(h5[name][...]), tag)
    return values if values.ndim == 3 and values.shape[0] == 3 else None


def aggregate(report: dict[str, Any], files: list[dict[str, Any]], expected: list[str], universe: set[str]) -> None:
    by_case: dict[str, dict[str, Any]] = {}
    for item in files:
        case = item.get("case_id")
        if case is None: continue
        if case in by_case: add_flag(report, "duplicate_case", f"duplicate completed case_id {case}")
        by_case[case] = item
    found = set(by_case); expected_set = set(expected)
    for case in sorted(expected_set - found): add_flag(report, "missing_case", case)
    for case in sorted(found - expected_set): add_flag(report, "foreign_case", case, severity="warning")
    raw = raw_families(universe)
    for case, item in by_case.items():
        family, variant = case.rsplit(":", 1)
        expected_raw = family in raw and variant in {"original", "v01", "v02"}
        if case in expected_set and item.get("raw_subset") != expected_raw:
            add_flag(report, "raw_subset", f"{case}: expected raw_subset={expected_raw}")
    per_layer: list[dict[str, Any]] = []
    for anchor_index, label in enumerate(("question_end", "prompt_end", "content_end")):
        arrays = [item["anchors"][anchor_index] for item in by_case.values() if item.get("anchors") is not None]
        if arrays and len({array.shape for array in arrays}) == 1:
            data = np.stack(arrays).astype(np.float64)
            variance = data.var(axis=0)
            per_layer.append({"anchor": label, "cases": int(data.shape[0]), "layers": [
                {"layer_index": int(layer), "mean_coordinate_variance": float(variance[layer].mean()),
                 "zero_variance_coordinate_rate": float(np.mean(variance[layer] == 0))}
                for layer in range(variance.shape[0])
            ]})
    report["aggregate"]["per_layer_anchor_variance"] = per_layer
    pairs: dict[str, list[float]] = {"question_end_l2_rms": [], "question_end_cosine": [], "prompt_end_l2_rms": [], "prompt_end_cosine": [], "content_end_l2_rms": [], "content_end_cosine": []}
    for family in sorted({case.rsplit(":", 1)[0] for case in found & expected_set}):
        rows = [by_case[case].get("anchors") for case in expected if case.startswith(family + ":") and case in by_case]
        rows = [row for row in rows if row is not None]
        for left, right in itertools.combinations(rows, 2):
            for index, label in enumerate(("question_end", "prompt_end", "content_end")):
                x, y = left[index].reshape(-1).astype(np.float64), right[index].reshape(-1).astype(np.float64)
                if not (np.isfinite(x).all() and np.isfinite(y).all()): continue
                pairs[label + "_l2_rms"].append(float(np.sqrt(np.mean((x - y) ** 2))))
                denom = math.sqrt(float(x @ x) * float(y @ y))
                if denom > 0: pairs[label + "_cosine"].append(float((x @ y) / denom))
    report["aggregate"]["within_family_pair_metrics"] = {key: percentiles(value) for key, value in pairs.items()}
    report["coverage"] = {"expected": len(expected), "completed_expected": len(found & expected_set), "closed_files": len(files),
                          "partial_files": report["coverage"].get("partial_files", 0), "raw_family_count": len(raw)}


def markdown(report: dict[str, Any]) -> str:
    coverage = report["coverage"]; flags = report["flags"]
    errors = sum(flag["severity"] == "error" for flag in flags); warnings = len(flags) - errors
    lines = ["# Activation batch CPU audit", "", f"- Schema: {SCHEMA}; closed archives: {coverage['closed_files']}; expected completed: {coverage['completed_expected']}/{coverage['expected']}.",
             f"- Partial archives ignored: {coverage['partial_files']}. Flags: {errors} errors, {warnings} warnings.",
             "- Payload SHA-256 is streamed from HDF5 arrays; reports contain no prompts, outputs, token IDs, or vectors.", "", "## Flags", ""]
    lines += ([f"- [{flag['severity']}] `{flag['code']}` — {flag['detail']}" for flag in flags] or ["- None."])
    lines += ["", "## Aggregate numeric checks", "", "```json", json.dumps(report["aggregate"], ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def run(root: Path, out: Path, selection: Path, originals: Path, expected_count: int, chunk_rows: int) -> dict[str, Any]:
    all_selection = selection_ids(selection)
    if len(all_selection) < expected_count: raise ValueError(f"selection must have at least {expected_count} IDs: {selection}")
    expected = all_selection[:expected_count]
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): raise ValueError(f"--out must be empty: {out}")
    # This is an audit of the agreed batch only.  Do not accidentally fold an
    # unrelated pilot archive found under a broad Kaggle attachment into its rates.
    expected_names = {case.replace(":", "__") + ".h5" for case in expected}
    expected_partial_names = {name.replace(".h5", ".partial.h5") for name in expected_names}
    files = sorted(path for path in root.rglob("*.h5") if path.name in expected_names)
    partials = sorted(path for path in root.rglob("*.partial.h5") if path.name in expected_partial_names)
    report: dict[str, Any] = {"schema": SCHEMA, "root": str(root), "expected_case_count": expected_count,
                              "coverage": {"partial_files": len(partials)}, "flags": [], "files": [], "aggregate": {}}
    for path in files:
        item = audit_file(path, report, chunk_rows)
        if item is not None: report["files"].append(item)
    aggregate(report, report["files"], expected, universe_families(originals))
    # Anchor arrays are transient CPU material for pair metrics.  Keeping them
    # would both expose vectors in the report and make JSON serialization fail.
    for item in report["files"]:
        item.pop("anchors", None)
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(markdown(report), encoding="utf-8")
    return report


def self_test() -> None:
    """Known values test decoding, payload checks, and a meaningful bad-data flag."""
    with tempfile.TemporaryDirectory() as temporary:
        root, out = Path(temporary) / "root", Path(temporary) / "out"; cases = root / "cases"; cases.mkdir(parents=True)
        selection = Path(temporary) / "selection.json"; ids = [f"f{i:02d}:original" for i in range(96)]
        selection.write_text(json.dumps({"format": 1, "case_ids": ids}), encoding="utf-8")
        path = cases / "f00__original.h5"; manifest = {"case_id": ids[0], "family_id": "f00", "variant_id": "original", "generated_tokens": 2,
                "prompt_tokens": 3, "max_new_tokens": 2, "stop_reason": "max_new_tokens", "raw_subset": False,
                "state_encoding": "little-endian uint16 native fp16 bits"}
        arrays = {"generated_ids": np.array([4, 5], np.int32), "generated_roles": np.array([1, 2], np.uint8), "service_mask": np.array([0, 0], np.uint8),
                  "top_ids": np.zeros((2, 20), np.uint32), "top_logits": np.tile(np.arange(-1, -21, -1, dtype=np.float32), (2, 1)),
                  "output_metrics": np.array([[3., .5, -1., 0.], [3., .6, -1., 0.]], np.float32), "prompt_ids": np.array([1, 2, 3], np.int32),
                  "q_mask": np.array([0, 1, 1], np.uint8), "prompt_geometry": np.zeros((3, 2, 13), np.float32), "generated_geometry": np.zeros((2, 2, 13), np.float32),
                  "phase_geometry_n": np.array([2, 0, 0, 0], np.int64), "phase_h_n": np.array([2, 0, 0, 0], np.int64),
                  "phase_geometry_mean": np.zeros((4, 26), np.float32), "phase_geometry_m2": np.zeros((4, 26), np.float32), "phase_h_mean": np.zeros((4, 4), np.float32), "phase_h_m2": np.zeros((4, 4), np.float32),
                  "anchors_h_fp16": np.array([[[1., -2.], [3., 4.]]] * 3, np.float16).view(np.uint16)}
        payload = {name: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": hashlib.sha256(value.tobytes()).hexdigest()} for name, value in arrays.items()}
        with h5py.File(path, "w") as h5:
            h5.attrs["manifest"] = canonical(manifest); h5.attrs["manifest_sha256"] = digest(manifest); h5.attrs["payload"] = canonical(payload)
            for name, value in arrays.items(): h5.create_dataset(name, data=value)
        decoded = decode_native_bits(arrays["anchors_h_fp16"], "fp16")
        assert decoded[0, 0, 1] == -2.0, "FP16 bit decoding changed a known negative value"
        originals = Path(temporary) / "originals.json"
        originals.write_text(json.dumps({"tasks": [{"family_id": f"f{i:02d}"} for i in range(96)]}), encoding="utf-8")
        report = run(root, out, selection, originals, 96, 2)
        assert len(report["files"]) == 1 and report["files"][0]["case_id"] == ids[0], "expected archive was not audited"
        assert any(flag["code"] == "missing_case" for flag in report["flags"]), "coverage audit did not flag missing expected archives"
        assert not any(flag["code"] == "payload_hash_or_schema" for flag in report["flags"]), "payload check rejected known-good bytes"
        with h5py.File(path, "r+") as h5:
            h5["generated_ids"][0] = 99
        corrupted = run(root, Path(temporary) / "corrupt-out", selection, originals, 96, 2)
        assert any(flag["code"] == "payload_hash_or_schema" for flag in corrupted["flags"]), "payload corruption was not detected"


if __name__ == "__main__":
    args = parse_args()
    if args.self_test:
        self_test(); print("self-test: passed")
    else:
        if args.expected_count <= 0 or args.chunk_rows <= 0: raise ValueError("--expected-count and --chunk-rows must be positive")
        if args.root is None or args.out is None: raise ValueError("--root and --out are required unless --self-test is used")
        report = run(args.root, args.out, args.case_selection, args.originals, args.expected_count, args.chunk_rows)
        print(json.dumps({"audit": "completed", "coverage": report["coverage"], "flags": len(report["flags"])}, ensure_ascii=False))
