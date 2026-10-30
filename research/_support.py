"""Служебный код: локальные данные, кеш, журнал, CLI и переносимый solution ZIP.
Не ML-framework. Научные операции живут в features/predictor/experiment.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import math
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import time
import traceback
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import torch

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {"qwen3-8b:low": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_rows(path: Path, model: str | None = None) -> list[dict]:
    if path.suffix == ".parquet":
        import pandas as pd
        rows = json.loads(pd.read_parquet(path).to_json(orient="records"))
    else:
        text = path.read_text(encoding="utf-8")
        rows = json.loads(text) if path.suffix == ".json" else [json.loads(s) for s in text.splitlines() if s.strip()]
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("Expected JSON records or JSONL/Parquet rows")
    result, ids, seen_texts = [], set(), {}
    for i, r in enumerate(rows):
        row_model = r.get("model_id")
        if row_model and model and ALIASES.get(row_model, row_model) != ALIASES.get(model, model):
            raise ValueError("Mixed/wrong model_id: explicitly filter source rows before preparing a study")
        problem = r.get("original_problem", r.get("problem"))
        label = r.get("model_is_robust", r.get("is_robust"))
        family = r.get("family_id")
        if family is None and r.get("dataset_id") is not None and r.get("problem_id") is not None:
            family = canonical([str(r["dataset_id"]), str(r["problem_id"])])
        if not isinstance(problem, str) or not problem.strip() or type(label) is not bool:
            raise ValueError(f"Row {i}: require problem string and real boolean robustness label")
        if not isinstance(family, str) or not family:
            raise ValueError(f"Row {i}: supply family_id or dataset_id + problem_id, never infer it from wording")
        identity = r.get("id") or digest(canonical([family, problem, i]).encode())
        if not isinstance(identity, str) or identity in ids:
            raise ValueError("IDs must be unique strings")
        if problem in seen_texts and seen_texts[problem] != (family, label):
            raise ValueError("Same input has conflicting family/label; resolve explicitly, not by dropping rows")
        seen_texts[problem] = (family, label)
        ids.add(identity)
        result.append(dict(id=identity, family_id=family, problem=problem, is_robust=label, model_id=row_model))
    if not result:
        raise ValueError("Empty data")
    models = {ALIASES.get(r["model_id"], r["model_id"]) for r in result if r["model_id"]}
    if len(models) > 1:
        raise ValueError("Prepare a separate study per evaluated LLM")
    return result


def load_splits(train_path: Path, valid_path: Path, model: str):
    train, valid = read_rows(train_path, model), read_rows(valid_path, model)
    for key in ("id", "family_id", "problem"):
        if {r[key] for r in train} & {r[key] for r in valid}:
            raise ValueError(f"Train/validation overlap in {key}")
    if {r["is_robust"] for r in train} != {False, True}:
        raise ValueError("Training requires both classes")
    return train, valid


def prepare(args) -> None:
    rows = read_rows(args.source, args.model)
    groups = sorted({r["family_id"] for r in rows})
    if len(groups) < 2 or not 0 < args.validation_fraction < 1:
        raise ValueError("Need at least two independent families and a fraction in (0,1)")
    random.Random(args.seed).shuffle(groups)
    size = min(len(groups) - 1, max(1, round(len(groups) * args.validation_fraction)))
    selected = set(groups[:size])
    train = [r for r in rows if r["family_id"] not in selected]
    valid = [r for r in rows if r["family_id"] in selected]
    if {r["is_robust"] for r in train} != {False, True}:
        raise ValueError("Proposed train lacks a class; design a grouped split explicitly, not by looking at scores")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, subset in (("train", train), ("validation", valid)):
        (args.out / f"{name}.jsonl").write_text("".join(canonical(r) + "\n" for r in subset), encoding="utf-8")
    write_json(args.out / "split.json", dict(source_sha256=file_hash(args.source), seed=args.seed,
               validation_fraction=args.validation_fraction, train_families=sorted(set(groups) - selected),
               validation_families=sorted(selected)))
    print(f"Prepared {len(train)} train / {len(valid)} validation rows in {args.out}")


def check_deadline(args) -> None:
    if time.monotonic() >= args._deadline:
        raise TimeoutError("Cooperative time budget reached between batches/epochs")


def model_context(args):
    from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast, __version__
    identifier = ALIASES.get(args.model, args.model)
    kw = dict(revision=args.revision, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(identifier, **kw)
    if getattr(config, "_commit_hash", None):
        kw["revision"] = config._commit_hash  # pin tokenizer to the same snapshot
    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(identifier, **kw)
    except (OSError, TypeError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(identifier, **kw)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    local = Path(identifier)
    revision = getattr(config, "_commit_hash", None)
    if local.is_dir():
        identifier = str(local.resolve())
        # Exact local checkpoint identity, including shards and tokenizer assets.
        revision = digest(canonical({p.relative_to(local).as_posix(): file_hash(p)
            for p in sorted(local.rglob("*")) if p.is_file() and ".git" not in p.parts
            and p.suffix in {".json", ".safetensors", ".bin", ".model", ".txt"}}).encode())
    elif not revision:
        raise ValueError("Could not resolve cached model revision")
    tokenizer_state = dict(vocab=tokenizer.get_vocab(), special=tokenizer.special_tokens_map,
                           template=tokenizer.chat_template)
    spec = dict(model=identifier, revision=revision, local=local.is_dir(), layers=args.layers,
                max_length=args.max_length, template=args.template, padding="right", truncation="right",
                dtype=args.dtype, device=args.device, transformers=__version__, torch=str(torch.__version__),
                tokenizer_sha256=digest(canonical(tokenizer_state).encode()),
                extractor_sha256=file_hash(Path(__file__).with_name("features.py")))
    return tokenizer, spec


def load_backbone(spec, device):
    from transformers import AutoModel
    model = AutoModel.from_pretrained(spec["model"], revision=None if spec["local"] else spec["revision"],
              local_files_only=True, trust_remote_code=False, dtype=getattr(torch, spec["dtype"]))
    return model.to(device).eval()


def features(args, texts, extractor):
    check_deadline(args)
    tokenizer, spec = model_context(args)
    signature = digest(canonical(dict(spec=spec, texts=texts, batch_size=args.batch_size)).encode())
    cache = ROOT / ".runtime/features" / f"{signature}.pt"
    if cache.is_file():
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        x = saved["x"]
        if saved["signature"] != signature or x.ndim != 3 or len(x) != len(texts) or x.shape[1] != len(args.layers) or not torch.isfinite(x).all():
            raise ValueError("Invalid feature cache")
        return x, spec
    check_deadline(args)
    llm = load_backbone(spec, args.device)
    try:
        batches = []
        for start in range(0, len(texts), args.batch_size):
            check_deadline(args)
            batches.append(extractor(llm, tokenizer, texts[start:start + args.batch_size], layers=args.layers,
                                     max_length=args.max_length, template=args.template))
        x = torch.cat(batches)
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    torch.save(dict(signature=signature, x=x), temporary)
    temporary.replace(cache)
    return x, spec


def save_outputs(args, head, mean, scale, spec, valid, probabilities):
    directory = ROOT / ".runtime" / args.name
    payload = dict(schema=1, state_dict=head.state_dict(), mean=mean, scale=scale,
                   input_dim=mean.numel(), width=args.width, threshold=args.threshold,
                   batch_size=args.batch_size, feature_spec=spec)
    torch.save(payload, directory / "head.pt")
    predictions = [dict(id=r["id"], family_id=r["family_id"], label=r["is_robust"], probability=float(p))
                   for r, p in zip(valid, probabilities)]
    (directory / "predictions.jsonl").write_text("".join(canonical(r) + "\n" for r in predictions), encoding="utf-8")


def predict_bundle(directory: Path, model_id: str, problems: list[str]) -> list[bool]:
    from research.features import extract_features
    from research.predictor import build_predictor, predict
    if not problems:
        return []
    payload = torch.load(directory / "head.pt", map_location="cpu", weights_only=True)
    spec = payload["feature_spec"]
    if ALIASES.get(model_id, model_id) != spec["model"]:
        raise ValueError("This trained head belongs to a different LLM")
    head = build_predictor(payload["input_dim"], payload["width"])
    head.load_state_dict(payload["state_dict"])
    # Use exactly the saved prompt/feature settings; device must be available, no silent fallback.
    llm = load_backbone(spec, spec["device"])
    try:
        args = SimpleNamespace(model=spec["model"], revision=spec["revision"], layers=spec["layers"],
                 max_length=spec["max_length"], template=spec["template"], dtype=spec["dtype"], device=spec["device"])
        tokenizer, current = model_context(args)
        if current != spec:
            raise ValueError("Checkpoint/tokenizer/runtime differs from training feature spec")
        decisions = []
        for start in range(0, len(problems), payload["batch_size"]):
            x = extract_features(llm, tokenizer, problems[start:start + payload["batch_size"]],
                                 layers=spec["layers"], max_length=spec["max_length"], template=spec["template"])
            decisions.extend((predict(head, x, payload["mean"], payload["scale"]) >= payload["threshold"]).tolist())
        return decisions
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def export(args):
    run_dir = ROOT / ".runtime" / args.name
    record = json.loads((ROOT / "experiments" / args.name / "result.json").read_text())
    if record["status"] != "completed" or file_hash(run_dir / "head.pt") != record["artifacts"]["head.pt"]:
        raise ValueError("Need a completed, unchanged training artifact")
    entry = ('from pathlib import Path\nfrom research._support import predict_bundle\n\n'
             'def are_robust(model_id: str, problems: list[str]) -> list[bool]:\n'
             '    return predict_bundle(Path(__file__).parent, model_id, problems)\n')
    for name, expected in record["source_files"].items():
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError("Invalid source snapshot path")
        if file_hash(run_dir / "source" / name) != expected:
            raise ValueError("Run source snapshot changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    owned = False
    try:
        with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
            owned = True
            bundle.writestr("solution.py", entry)
            bundle.write(run_dir / "head.pt", "head.pt")
            for name in record["source_files"]:
                bundle.write(run_dir / "source" / name, f"research/{name}")
    except BaseException:
        if owned:
            args.output.unlink(missing_ok=True)
        raise
    print(args.output)


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# Saved-activation IO. These helpers do not choose layers, phases, pooling or a loss.
def accepted_records(root: Path, task_ids: list[str]) -> list[dict]:
    """Resolve an EXPLICIT subset; reject incomplete local records, never silently drop.

    tasks-62 is an accepted remote inventory, not proof that a download is complete.
    Metadata/size checks happen here; selected shard bytes are hashed when loaded.
    Original labels and split_group_id are retained, including UNKNOWN compatibility.
    """
    root = root.resolve()
    tasks = json.loads((root / "_evidence/tasks-62.json").read_text(encoding="utf-8"))
    downloads = json.loads((root / "_evidence/download-manifest.json").read_text(encoding="utf-8"))
    inventory = {row["task_id"]: row for row in tasks}
    files = {row["relative_path"]: row for row in downloads if row["group"] == "accepted"}
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("Supply distinct, explicit accepted task IDs")
    resolved = []
    for task_id in task_ids:
        task = inventory[task_id]
        relative = f"accepted/{task['folder']}/{task['record']}"
        path = _corpus_path(root, relative)
        _verify_local_file(path, files[relative], checksum=True)
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("status") != "COMPLETE_VERIFIED" or record.get("finish_reason") != "eos"
                or record.get("task_id") != task_id or record.get("protocol_hash") != task["protocol_hash"]
                or record.get("total_tokens") != task["total_tokens"]):
            raise ValueError(f"Accepted record identity/status mismatch: {task_id}")
        provenance = record["official_label_provenance"]
        labels = {p["is_robust"] for p in provenance}
        if (type(task["is_robust"]) is not bool or labels != {task["is_robust"]}
                or any(type(p["is_robust"]) is not bool for p in provenance)):
            raise ValueError("Conflicting/nonboolean published labels")
        metadata = record["task_metadata"]
        if (len(record["prompt_token_ids"]) != record["prompt_length"]
                or len(record["prompt_token_ids"]) + len(record["generated_token_ids"]) != record["total_tokens"]
                or metadata.get("original_text_sha256") != task["original_text_sha256"]):
            raise ValueError("Record token counts/text identity mismatch")
        family = metadata.get("split_group_id")
        if not isinstance(family, str) or not family:
            raise ValueError("Missing explicit split_group_id; do not infer independence")
        cursor = 0
        shards = record["shards"]
        if len(shards) != task["shard_count"]:
            raise ValueError("Shard count mismatch")
        for shard in shards:
            if shard["start"] != cursor or shard["end"] <= cursor or shard["protocol_hash"] != record["protocol_hash"]:
                raise ValueError("Noncontiguous/wrong-protocol shard coverage")
            relative_shard = f"accepted/{task['folder']}/{shard['key']}"
            expected = files[relative_shard]
            if expected["sha256Checksum"] != shard["sha256"]:
                raise ValueError("Record/manifest shard checksum disagreement")
            _verify_local_file(_corpus_path(root, relative_shard), expected, checksum=False)
            cursor = shard["end"]
        if cursor != record["total_tokens"]:
            raise ValueError("Incomplete token coverage")
        resolved.append(dict(id=task_id, family_id=family, label=task["is_robust"], record=record,
                             directory=path.parent, record_sha256=file_hash(path),
                             label_compatibility=record.get("official_label_protocol_compatibility", "UNKNOWN")))
    return resolved


def _corpus_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Corpus path escapes root")
    return path


def _verify_local_file(path: Path, expected: dict, *, checksum: bool) -> None:
    if not path.is_file() or path.stat().st_size != int(expected["size"]):
        raise FileNotFoundError(f"Local download missing/incomplete: {path.name}")
    if checksum and file_hash(path) != expected["sha256Checksum"]:
        raise ValueError(f"Checksum mismatch: {path.name}")


def load_activation_sample(item: dict, *, fields: tuple[str, ...], layers: tuple[int, ...],
                           token_start: int, token_stop: int) -> dict:
    """Read explicit [start, stop) and layer order; return CPU tensors + identities.

    attention/mlp -> [T,L,D], residual_initial/reference_final -> [T,D].
    No normalization, pooling, phase choice, layer averaging or implicit clipping.
    Hashes each selected whole shard before a bounded tensor slice is read.
    """
    from safetensors import safe_open
    record = item["record"]
    if not 0 <= token_start < token_stop <= record["total_tokens"]:
        raise ValueError("Token range must be explicit and inside the complete record")
    if not fields or len(set(fields)) != len(fields) or not set(fields) <= {"attention", "mlp", "residual_initial", "reference_final"}:
        raise ValueError("Unknown/repeated activation field")
    if not layers or len(set(layers)) != len(layers) or any(type(k) is not int or not 0 <= k < record["protocol"]["num_layers"] for k in layers):
        raise ValueError("Explicit distinct valid block indices required")
    pieces = {key: [] for key in (*fields, "input_ids", "position_ids", "token_roles")}
    for shard in record["shards"]:
        if shard["end"] <= token_start or shard["start"] >= token_stop:
            continue
        path = item["directory"] / shard["key"]
        if Path(shard["key"]).name != shard["key"] or file_hash(path) != shard["sha256"]:
            raise ValueError("Invalid shard path or checksum")
        lo, hi = max(token_start, shard["start"]) - shard["start"], min(token_stop, shard["end"]) - shard["start"]
        with safe_open(path, framework="pt", device="cpu") as handle:
            if (handle.metadata() or {}).get("protocol_hash") != record["protocol_hash"]:
                raise ValueError("Safetensors protocol mismatch")
            for field in fields:
                if field in {"attention", "mlp"}:
                    x = torch.stack([handle.get_slice(f"{field}_{layer:02d}")[lo:hi] for layer in layers], dim=1)
                else:
                    x = handle.get_slice(field)[lo:hi]
                expected_shape = (hi - lo, len(layers), record["protocol"]["hidden_size"]) if field in {"attention", "mlp"} else (hi - lo, record["protocol"]["hidden_size"])
                if tuple(x.shape) != expected_shape:
                    raise ValueError("Activation shape disagrees with accepted protocol")
                if not torch.isfinite(x).all():
                    raise ValueError("Nonfinite source activations")
                pieces[field].append(x.float())
            for field in ("input_ids", "position_ids", "token_roles"):
                pieces[field].append(handle.get_slice(field)[lo:hi])
    tensors = {key: torch.cat(value) for key, value in pieces.items()}
    if not torch.equal(tensors["position_ids"], torch.arange(token_start, token_stop)):
        raise ValueError("Stored positions disagree with requested range")
    ids = record["prompt_token_ids"] + record["generated_token_ids"]
    if not torch.equal(tensors["input_ids"], torch.tensor(ids[token_start:token_stop])):
        raise ValueError("Stored token IDs disagree with accepted record")
    positions = tensors.pop("position_ids")
    return dict(id=item["id"], family_id=item["family_id"], label=item["label"], tensors=tensors,
                prompt_mask=positions < record["prompt_length"], generated_mask=positions >= record["prompt_length"],
                input_sha256=item["record_sha256"], label_compatibility=item["label_compatibility"],
                selection=dict(fields=list(fields), layers=list(layers), token_start=token_start, token_stop=token_stop,
                               protocol_hash=record["protocol_hash"],
                               shards={s["key"]: s["sha256"] for s in record["shards"] if s["start"] < token_stop and s["end"] > token_start}))


def collate_activations(samples: list[dict], device: str = "cpu") -> dict:
    """Pad only T: tensors [B,T,...], mask/prompt_mask/generated_mask [B,T].

    y is a separate batch field; feature functions receive tensors and masks only.
    Padding is zero and false; explicit masks also support holes in method-specific views.
    """
    from torch.nn.utils.rnn import pad_sequence
    if not samples:
        raise ValueError("Empty batch")
    keys = set(samples[0]["tensors"])
    if any(set(s["tensors"]) != keys for s in samples):
        raise ValueError("Batch tensor fields differ")
    lengths = [len(s["prompt_mask"]) for s in samples]
    if min(lengths) < 1:
        raise ValueError("Empty sample")
    for sample, length in zip(samples, lengths):
        prompt, generated = sample["prompt_mask"], sample["generated_mask"]
        if (prompt.dtype != torch.bool or generated.dtype != torch.bool or prompt.shape != (length,)
                or generated.shape != (length,) or not (prompt ^ generated).all()
                or any(len(x) != length for x in sample["tensors"].values())):
            raise ValueError("Bad token axes or phase masks")
        if type(sample["label"]) is not bool:
            raise ValueError("Expected a separate boolean label")
    batch = dict(tensors={k: pad_sequence([s["tensors"][k] for s in samples], batch_first=True).to(device) for k in sorted(keys)},
                 mask=(torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]).to(device),
                 y=torch.tensor([s["label"] for s in samples], dtype=torch.float32, device=device),
                 ids=[s["id"] for s in samples], families=[s["family_id"] for s in samples])
    for key in ("prompt_mask", "generated_mask"):
        batch[key] = pad_sequence([s[key] for s in samples], batch_first=True).to(device)
    return batch


def activation_batches(samples, indices, batch_size: int, device: str):
    for start in range(0, len(indices), batch_size):
        yield collate_activations([samples[int(i)] for i in indices[start:start + batch_size]], device)


@contextmanager
def recipe_journal(name: str, settings: dict, source_files: list[Path]):
    """Small journal for ordinary recipe functions; private tensors/splits stay .runtime."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
        raise ValueError("Invalid run name")
    public, private = ROOT / "experiments" / name, ROOT / ".runtime" / name
    if public.exists() or private.exists():
        raise FileExistsError("Run name exists")
    common = git("rev-parse", "--git-common-dir")
    lock = (ROOT / common if common else ROOT / ".runtime") / "aimo.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(name)
    record = dict(name=name, status="running", scientific_status="technical_only_unreviewed", settings=settings,
                  started_at=datetime.now(timezone.utc).isoformat(), code_sha=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    try:
        (private / "source").mkdir(parents=True)
        hashes = {}
        for path in source_files:
            (private / "source" / path.name).write_bytes(path.read_bytes())
            hashes[path.name] = file_hash(path)
        record["source_files"] = hashes
        write_json(public / "result.json", record)
        try:
            yield record, private
            if any(file_hash(path) != hashes[path.name] for path in source_files):
                raise RuntimeError("Source changed during run")
            record["artifacts"] = {p.name: file_hash(p) for p in private.iterdir() if p.is_file()}
            record["status"] = "completed"
        except BaseException as exc:
            record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error_type=type(exc).__name__)
            (private / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_json(public / "result.json", record)
    finally:
        lock.unlink(missing_ok=True)


@contextmanager
def journal(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.name):
        raise ValueError("Use a simple unique run name")
    directory, raw = ROOT / "experiments" / args.name, ROOT / ".runtime" / args.name
    if directory.exists() or raw.exists():
        raise FileExistsError("Run name exists; never overwrite previous attempts")
    # One cooperative writer/GPU job per Git common-dir (also shared by worktrees).
    common = git("rev-parse", "--git-common-dir")
    lock = (ROOT / common if common else ROOT / ".runtime") / "aimo.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x", encoding="utf-8") as f:
        f.write(args.name)
    try:
        directory.mkdir(parents=True)
        (raw / "source").mkdir(parents=True)
        sources = {}
        for path in sorted(Path(__file__).parent.glob("*.py")):
            (raw / "source" / path.name).write_bytes(path.read_bytes())
            sources[path.name] = file_hash(path)
        record = dict(status="running", scientific_status="unreviewed", name=args.name,
                      started_at=datetime.now(timezone.utc).isoformat(), code_sha=git("rev-parse", "HEAD"),
                      dirty=git("status", "--porcelain") != "", source_files=sources,
                      settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if not k.startswith("_")})
        write_json(directory / "result.json", record)
        args._deadline = time.monotonic() + args.max_seconds
        try:
            record["data_sha256"] = {key: file_hash(getattr(args, key)) for key in ("train", "validation")}
            yield record
            check_deadline(args)
            if any(file_hash(Path(__file__).with_name(name)) != sha for name, sha in sources.items()):
                raise RuntimeError("Source changed while experiment was running")
            if any(file_hash(getattr(args, key)) != sha for key, sha in record["data_sha256"].items()):
                raise RuntimeError("Input data changed while experiment was running")
            record["artifacts"] = {name: file_hash(raw / name) for name in ("head.pt", "predictions.jsonl")}
            record["status"] = "completed"
        except BaseException as exc:
            record["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            record["error_type"] = type(exc).__name__
            (raw / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            record["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_json(directory / "result.json", record)
    finally:
        lock.unlink(missing_ok=True)


def main(run):
    parser = argparse.ArgumentParser(description="Local AIMO experiment. No automatic downloads or GPU jobs.")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Group-split a LOCAL JSON/JSONL/Parquet source")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-fraction", type=float, default=.2)
    p = commands.add_parser("run", help="Extract, train, evaluate, record")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--name", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[16])
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--template", choices=["plain", "chat"], default="chat")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-seconds", type=float, default=300)
    p = commands.add_parser("export", help="Package exact run sources plus head, not the whole repo")
    p.add_argument("--name", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "export":
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.name):
            parser.error("Invalid run name")
        export(args)
    else:
        import math
        if min(args.epochs, args.batch_size, args.max_length) < 1 or args.width < 0:
            parser.error("Positive lengths/batches/epochs and nonnegative width required")
        if not (math.isfinite(args.learning_rate) and args.learning_rate > 0 and
                math.isfinite(args.max_seconds) and args.max_seconds > 0 and 0 <= args.threshold <= 1):
            parser.error("Invalid learning rate, threshold or time limit")
        with journal(args) as record:
            run(args, record)
        print(canonical({k: record[k] for k in ("name", "status", "accuracy", "majority_accuracy")}))


# Invariant checks, source provenance and saved-head IO for readable recipes.
def open_recipe_journal(config, recipe_source):
    return recipe_journal(config.name, asdict(config), [Path(recipe_source), Path(__file__)])


def copy_weights(head):
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}


def check_gradients(head):
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in head.parameters()):
        raise ValueError("Nonfinite gradients")


def check_parameters(head):
    if any(not torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Nonfinite parameters after update")


def validate_recipe_inputs(config, train, validation):
    if (min(config.batch_size, config.hidden, config.max_epochs, config.patience) < 1
            or not all(math.isfinite(v) for v in (config.learning_rate, config.weight_decay, config.max_seconds, config.min_delta, config.threshold))
            or config.max_seconds <= 0 or config.learning_rate <= 0 or config.weight_decay < 0
            or config.min_delta < 0 or not 0 <= config.threshold <= 1):
        raise ValueError("Invalid training configuration")
    if not train or not validation:
        raise ValueError("Nonempty explicit train/validation required")
    for key in ("id", "family_id"):
        if {s[key] for s in train} & {s[key] for s in validation}:
            raise ValueError(f"Train/validation overlap in {key}")
    if len({s["id"] for s in train + validation}) != len(train + validation):
        raise ValueError("Repeated sample ID")
    if {s["label"] for s in train} != {False, True}:
        raise ValueError("Train requires both classes")
    for family in {s["family_id"] for s in train + validation}:
        if len({s["label"] for s in train + validation if s["family_id"] == family}) != 1:
            raise ValueError("Contradictory family labels")


def record_recipe_inputs(private, train, validation):
    write_json(private / "folds.json", [dict(id=s["id"], family_id=s["family_id"], label=s["label"],
                  split=split, fold_id=0, input_sha256=s.get("input_sha256"), label_compatibility=s.get("label_compatibility", "UNSPECIFIED"))
                 for split, samples in (("train", train), ("validation", validation)) for s in samples])
    write_json(private / "inputs.json", [dict(id=s["id"], selection=s.get("selection"),
                  tensor_shapes={key: list(value.shape) for key, value in s["tensors"].items()}) for s in train + validation])


def save_recipe_outputs(private, head, best, input_dim, config, validation, p, initial, curve, evaluate):
    torch.save(dict(state_dict=best, input_dim=input_dim, hidden=config.hidden, config=asdict(config)), private / "head.pt")
    # Engineering verification calls the recipe's visible evaluation path unchanged.
    payload = torch.load(private / "head.pt", map_location=config.device, weights_only=True)
    reloaded = type(head)(payload["input_dim"], payload["hidden"]).to(config.device)
    reloaded.load_state_dict(payload["state_dict"])
    reloaded_p, _ = evaluate(reloaded, validation, config)
    if not torch.equal(p, reloaded_p):
        raise ValueError("Saved/reloaded predictions differ")
    write_json(private / "predictions.json", [dict(id=s["id"], family_id=s["family_id"], fold_id=0,
                  label=s["label"], probability=float(probability)) for s, probability in zip(validation, p)])
    write_json(private / "curves.json", dict(initial_validation=initial, epochs=curve))


def record_recipe_summary(record, config, train, validation, *, stop, fit_seconds, updates, curve, best_epoch, metrics):
    record.update(scientific_status="technical_only_unreviewed" if config.technical_smoke else "unreviewed",
                  fit_complete=config.technical_smoke or stop == "validation_plateau", stop_reason=stop,
                  technical_smoke=config.technical_smoke, fit_seconds=fit_seconds, updates=updates,
                  completed_epochs=len(curve), best_epoch=best_epoch, reload_predictions_exact=True,
                  train_rows=len(train), validation_rows=len(validation),
                  train_families=len({s["family_id"] for s in train}), validation_families=len({s["family_id"] for s in validation}),
                  metric_unit="rows; separately mean probability per family, equal family weights", metrics=metrics)


def synthetic_fixture(seed: int = 123) -> tuple[list[dict], list[dict]]:
    """32 artificial families, two variable-length samples each; fixed 24/8 split."""
    generator = torch.Generator().manual_seed(seed)
    train, validation = [], []
    for family in range(32):
        label = bool(family % 2)
        for variant in range(2):
            length = 4 + (family + variant) % 9
            tensors = {key: torch.randn(length, 2, 8, generator=generator) + (0.4 if label else -0.4)
                       for key in ("attention", "mlp")}
            prompt = torch.arange(length) < 3
            sample = dict(id=f"synthetic-{family:02d}-{variant}", family_id=f"synthetic-{family:02d}",
                          label=label, tensors=tensors, prompt_mask=prompt, generated_mask=~prompt,
                          selection=dict(fixture="synthetic_fixture", fixture_seed=seed), label_compatibility="SYNTHETIC")
            (train if family < 24 else validation).append(sample)
    return train, validation


def recipe_main(Config, run, *, fields, layers, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--name", default=Config.name)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--train-ids", type=Path, help="JSON array of accepted task IDs; caller owns split")
    parser.add_argument("--validation-ids", type=Path)
    parser.add_argument("--token-start", type=int)
    parser.add_argument("--token-stop", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = Config(name=args.name, max_seconds=args.seconds)
    if args.data_root:
        if any(value is None for value in (args.train_ids, args.validation_ids, args.token_start, args.token_stop)):
            parser.error("Real IO requires two explicit ID files and token start/stop")
        # These blocks/fields/range are part of THIS recipe, not loader defaults.
        def load(path):
            ids = json.loads(path.read_text(encoding="utf-8"))
            return [load_activation_sample(item, fields=fields, layers=layers,
                    token_start=args.token_start, token_stop=args.token_stop) for item in accepted_records(args.data_root, ids)]
        train, validation = load(args.train_ids), load(args.validation_ids)
    else:
        if any(value is not None for value in (args.train_ids, args.validation_ids, args.token_start, args.token_stop)):
            parser.error("Data options require --data-root")
        train, validation = synthetic_fixture()
    result = run(config, train, validation)
    print(canonical({k: result[k] for k in ("name", "status", "stop_reason", "updates", "fit_seconds")}))
