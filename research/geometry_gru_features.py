"""Label-blind full-token geometry cache; train-only transforms are in predictor.

Every prompt/generated token and all 36 blocks are retained. No service/Q/content
mask, relative-time resampling, sequence truncation or hidden state extraction.
Coordinates are block-major, then channel-major: [tokens,36,13] -> [tokens,468].
The fixed signed log sign(x)*log1p(abs(x)) precedes train-only scaling and PCA.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import Counter

import h5py
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from research.geometry_gru_support import (CACHE, CHANNELS, CORPUS, SOURCE, STUDY,
                                         case_path, code_hashes, digest, read, save)


def freeze():
    path = CACHE / "input-freeze.json"
    if path.exists():
        return read(path)
    csv_bytes = (CORPUS / "ready.csv").read_bytes()
    # CSV contains multiline quoted fields; preserve its newlines exactly.
    import io
    source = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    fields = ("case_id", "family_id", "historical_robust", "h5_path", "generated_tokens", "sha256")
    rows = [{k: r[k] for k in fields} for r in source]
    excluded = [r for r in rows if r["case_id"] == "fea0f2ecee1da:original"]
    rows = [r for r in rows if r["case_id"] != "fea0f2ecee1da:original"]
    rows.sort(key=lambda r: r["case_id"])
    families = sorted({r["family_id"] for r in rows})
    if len(rows) != 426 or len(families) != 72 or len({r["case_id"] for r in rows}) != 426:
        raise ValueError("Expected authorized frozen 426 cases / 72 distinct families")
    for f in families:
        if len({r["historical_robust"] for r in rows if r["family_id"] == f}) != 1:
            raise ValueError("Inconsistent family labels")
    if any(r["historical_robust"] not in {"True","False"} for r in rows):
        raise ValueError("Invalid historical label")
    labels = np.array([int(next(r for r in rows if r["family_id"] == f)["historical_robust"] == "True") for f in families])
    if Counter(labels) != Counter({0: 36, 1: 36}):
        raise ValueError("Changed family label balance")
    previous = [json.loads(x) for x in (SOURCE / ".runtime/output-metrics-gru-fixed-v1/oof.jsonl").read_text().splitlines()]
    prior_folds = {r["family_id"]: r["fold"] for r in previous if r["unit"] == "family"}
    old_cases = {r["case_id"] for r in previous if r["unit"] == "row"}
    prior_labels = {r["family_id"]:r["label"] for r in previous if r["unit"] == "family"}
    if len(old_cases)!=417 or not old_cases <= {r["case_id"] for r in rows}:
        raise ValueError("Authorized426snapshot does not preserve prior417members")
    if any(prior_labels[f]!=int(y) for f,y in zip(families,labels)):
        raise ValueError("Historical family labels changed")
    folds = []
    for fold, (train, test) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(families, labels), 1):
        train_ids, val_ids = train_test_split([families[i] for i in train], test_size=.12,
                                             stratify=labels[train], random_state=42 + fold)
        test_ids = [families[i] for i in test]
        if any(prior_folds[f] != fold for f in test_ids):
            raise ValueError("Historical outer family fold membership changed")
        if set(train_ids) & set(val_ids) or set(train_ids + val_ids) & set(test_ids):
            raise ValueError("Family leakage")
        folds.append(dict(fold=fold, train=train_ids, validation=val_ids, test=test_ids))
    value = dict(csv_sha256=hashlib.sha256(csv_bytes).hexdigest(), rows=rows, folds=folds,
                 prior_417_case_ids=sorted(old_cases), additional_case_ids=sorted({r["case_id"] for r in rows} - old_cases),
                 cutoff=dict(rule="Initial426audit snapshot; exclude subsequently ingested fea0f2ecee1da:original only",
                             source_csv_rows=len(source),excluded=excluded),
                 family_labels=dict(zip(families, labels.tolist())), generated_tokens=sum(int(r["generated_tokens"]) for r in rows),
                 source_path=str(CORPUS), fold_reference_sha256=digest(SOURCE / ".runtime/output-metrics-gru-fixed-v1/oof.jsonl"))
    save(path, value)
    return value


def checked_array(h5, name):
    expected = json.loads(h5.attrs["payload"])[name]
    ds = h5[name]
    if list(ds.shape) != expected["shape"] or str(ds.dtype) != expected["dtype"]:
        raise ValueError(f"Payload schema mismatch {name}")
    out = np.empty(ds.shape, ds.dtype)
    h = hashlib.sha256()
    for start in range(0, len(ds), 256):
        x = ds[start:start+256]
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite source {name}")
        h.update(x.tobytes())
        out[start:start+256] = x
    if h.hexdigest() != expected["sha256"]:
        raise ValueError(f"Payload checksum mismatch {name}")
    return out


def signed_log(x):
    return (np.sign(x) * np.log1p(np.abs(x.astype(np.float64)))).astype(np.float32)


def moments(x):
    # Each case contributes its token distribution; the fit later weights families equally.
    mean = np.zeros(x.shape[1], dtype=np.float64)
    cross = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    for start in range(0, len(x), 1024):
        block = x[start:start+1024].astype(np.float64)
        mean += block.sum(axis=0)
        cross += block.T @ block
    return mean / len(x), cross / len(x)


def extract(row):
    meta_path = case_path(row["case_id"], "meta.json")
    if meta_path.exists():
        meta = read(meta_path)
        if meta["source_sha256"] != row["sha256"]:
            raise ValueError("Cache belongs to a different source")
        return meta
    started = time.monotonic()
    path = (CORPUS / row["h5_path"]).resolve()
    if not path.is_relative_to(CORPUS.resolve()) or digest(path) != row["sha256"]:
        raise ValueError("Source path/checksum mismatch")
    with h5py.File(path, "r") as h5:
        manifest_text = str(h5.attrs["manifest"])
        if hashlib.sha256(manifest_text.encode()).hexdigest() != h5.attrs["manifest_sha256"]:
            raise ValueError("Manifest checksum mismatch")
        manifest = json.loads(manifest_text)
        if manifest["case_id"] != row["case_id"] or manifest["stop_reason"] != "eos":
            raise ValueError("Case identity / EOS mismatch")
        generated = checked_array(h5, "generated_geometry")
        prompt = checked_array(h5, "prompt_geometry")
        output = checked_array(h5, "output_metrics")
        if generated.shape != (int(row["generated_tokens"]), 36, 13) or prompt.shape[1:] != (36, 13):
            raise ValueError("Geometry is not [tokens,36,13]")
        if output.shape != (len(generated), 4) or np.any(output[:,3] != 0):
            raise ValueError("Output metrics / greedy invariant changed")
        if len(h5["generated_ids"]) != len(generated) or not len(prompt):
            raise ValueError("Token count mismatch")
    directory = meta_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    g = signed_log(generated).reshape(len(generated), 468)
    p = signed_log(prompt).reshape(len(prompt), 468)
    np.save(directory / "generated.npy", g)
    np.save(directory / "prompt.npy", p)
    np.save(directory / "output.npy", output[:,:3])
    gm, gc = moments(g); pm, pc = moments(p)
    om, oc = moments(output[:,:3])
    np.savez(directory / "moments.npz", generated_mean=gm, generated_cross=gc,
             prompt_mean=pm, prompt_cross=pc, output_mean=om, output_cross=oc)
    # Algebraic redundancy is measured descriptively without labels, before signed log.
    a_plus_error = np.abs(generated[:,:,6] - generated[:,:,1] - generated[:,:,2] - 2*generated[:,:,5])
    h_minus_error = np.abs(generated[:,:,12] - generated[:,:,7] - generated[:,:,0] + 2*generated[:,:,11])
    scale = np.maximum(1, np.abs(generated)).max(axis=2)
    meta = dict(case_id=row["case_id"], source_sha256=row["sha256"], prompt_tokens=len(p), generated_tokens=len(g),
                seconds=time.monotonic()-started, maximum_raw_absolute=float(np.abs(generated).max()),
                maximum_signed_log_absolute=float(np.abs(g).max()),
                algebra_max_relative_error=dict(a_plus_m2=float((a_plus_error/scale).max()), h_minus_r2=float((h_minus_error/scale).max())),
                provenance={k: manifest.get(k) for k in ("collector_sha256", "max_new_tokens", "max_prompt_tokens", "model", "do_sample")})
    save(meta_path, meta)
    return meta


def sequence(row, stream):
    cid = row["case_id"]
    if stream == "output":
        return np.load(case_path(cid, "output.npy"), mmap_mode="r")
    if stream in ("generated", "prompt"):
        return np.load(case_path(cid, stream + ".npy"), mmap_mode="r")
    if stream == "prompt_generated":
        return np.concatenate([sequence(row, "prompt"), sequence(row, "generated")])
    raise ValueError(stream)


def case_moments(row, stream):
    with np.load(case_path(row["case_id"], "moments.npz")) as data:
        if stream != "prompt_generated":
            return data[stream + "_mean"], data[stream + "_cross"]
        meta = read(case_path(row["case_id"], "meta.json"))
        n, m = meta["prompt_tokens"], meta["generated_tokens"]
        return ((n*data["prompt_mean"] + m*data["generated_mean"])/(n+m),
                (n*data["prompt_cross"] + m*data["generated_cross"])/(n+m))


def coordinates(channels):
    return np.array([layer*13 + channel for layer in range(36) for channel in channels])


def synthetic_checks():
    x = np.arange(2*36*13, dtype=float).reshape(2,36,13)
    assert np.array_equal(x.reshape(2,468)[:,coordinates([2,5])], x[:,:,[2,5]].reshape(2,72))
    y = signed_log(np.array([-1e30, -1., 0., 1., 1e30]))
    assert np.isfinite(y).all() and y[2] == 0 and np.allclose(y[:2], -y[-1:-3:-1])
    z = np.array([[1.,2.],[3.,4.],[5.,6.]])
    mean, cross = moments(z)
    assert np.allclose(mean,z.mean(0)) and np.allclose(cross,z.T@z/3)
    return dict(flatten_axes=True, full_coordinates=True, finite_outlier_transform=True, moment_arithmetic=True)


def checkpoint(protocol):
    frozen = freeze()
    # 42 label-blind length quantiles cover short/long sequences; no predictor is fit.
    ordered = sorted(frozen["rows"], key=lambda r: (int(r["generated_tokens"]),r["case_id"]))
    pilot = [ordered[i] for i in np.linspace(0,len(ordered)-1,42,dtype=int)]
    start = time.monotonic()
    metas = []
    for i,row in enumerate(pilot,1):
        metas.append(extract(row))
        print(json.dumps(dict(extracted=i,total=42,seconds=round(time.monotonic()-start,2))),flush=True)
    packet = dict(status="awaiting_independent_prerun_review", code_hashes=code_hashes(),
                  data=dict(cases=426,families=72,generated_tokens=frozen["generated_tokens"],snapshot_sha256=digest(CACHE/"input-freeze.json"),
                            historical_outer_membership_verified=True,additional_cases=len(frozen["additional_case_ids"])),
                  private_snapshot=str(CACHE/"input-freeze.json"),folds=frozen["folds"],protocol=protocol,
                  synthetic_checks=synthetic_checks(),pilot_extraction=dict(cases=42,cache_access_seconds=time.monotonic()-start,
                     initial_extraction_case_seconds=sum(m["seconds"] for m in metas),
                     maximum_raw_absolute=max(m["maximum_raw_absolute"] for m in metas),maximum_signed_log_absolute=max(m["maximum_signed_log_absolute"] for m in metas)),
                  executed=dict(predictor_training=0,predictor_evaluation=0),progress=dict(practical_completed=100,practical_total=1000,
                     definition="protocol/code/freezing and42case extraction constitute preparation; no claim of trained study"))
    if (CACHE/"extraction-complete.json").exists():
        packet["label_blind_extraction_complete"]=read(CACHE/"extraction-complete.json")
    save(CACHE/"neutral-pre-review-packet.json",packet)
    save(STUDY/"checkpoint.json",{k:v for k,v in packet.items() if k not in ("folds","private_snapshot")})
    return packet
