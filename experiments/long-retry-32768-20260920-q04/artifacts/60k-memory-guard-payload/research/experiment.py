"""Читать сверху вниз: признаки → обучение головы → честное сравнение.
CLI/файлы/кеш находятся в _support.py. python -m research.experiment --help
"""
import gc
import json
import signal
import shutil
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from research.features import extract_features
from research.predictor import build_predictor, normalize, predict
from research import _support as io
from research._activation_store import plan_cases, require_cuda, select_cases
from research._collector import collect_all, raw_families


def run(args, record) -> None:
    train, valid = io.load_splits(args.train, args.validation, args.model)
    # X не получает меток. Кеш зависит от текстов, модели, токенизации и кода извлечения.
    rows = train + valid
    x, feature_spec = io.features(args, [r["problem"] for r in rows], extract_features)
    y = torch.tensor([r["is_robust"] for r in rows], dtype=torch.float32)
    n = len(train)
    x_train, x_valid = x[:n], x[n:]
    y_train, y_valid = y[:n], y[n:]

    # Для каждой координаты: центр и масштаб оцениваем без validation.
    flat = x_train.flatten(start_dim=1)
    mean = flat.mean(dim=0)
    scale = flat.std(dim=0, unbiased=False).clamp_min(1e-6)
    z_train = normalize(x_train, mean, scale)
    torch.manual_seed(args.seed)
    head = build_predictor(z_train.shape[1], args.width)  # голова обучается на CPU
    optimizer = torch.optim.Adam(head.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(args.seed)
    history = []
    head.train()
    for _ in range(args.epochs):
        io.check_deadline(args)
        order = torch.randperm(n, generator=generator)
        total = 0.0
        for indices in order.split(args.batch_size):
            io.check_deadline(args)
            logits = head(z_train[indices]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[indices])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        history.append(total / n)

    # Validation не выбирает эпоху, признаки или порог внутри этого запуска.
    p_train = predict(head, x_train, mean, scale)
    p_valid = predict(head, x_valid, mean, scale)
    decision = p_valid >= args.threshold
    correct = decision == y_valid.bool()
    majority = bool(y_train.mean() >= 0.5)  # baseline выбирается по TRAIN
    # Отдельно равный вес исходным задачам, а не числу их перефразов.
    families = sorted({r["family_id"] for r in valid})
    group_accuracy = [float(correct[[i for i, r in enumerate(valid) if r["family_id"] == g]].float().mean())
                      for g in families]
    record.update(feature_spec=feature_spec, shape=list(x.shape), train_loss=history,
                  train_rows=n, validation_rows=len(valid), validation_families=len(families),
                  train_accuracy=float(((p_train >= args.threshold) == y_train.bool()).float().mean()),
                  accuracy=float(correct.float().mean()), family_accuracy=sum(group_accuracy) / len(families),
                  majority_accuracy=float((y_valid.bool() == majority).float().mean()))
    io.save_outputs(args, head, mean, scale, feature_spec, valid, p_valid)


def collect(args) -> None:
    """Collect a resumable activation archive; labels and final test are absent."""
    require_cuda()
    # This deadline includes tokenizer/model startup.  The notebook's outer
    # timeout keeps a small finalization cushion after it.
    args._collector_deadline = time.monotonic() + getattr(args, "max_seconds", float("inf"))
    original = json.loads(args.originals.read_text(encoding="utf-8"))
    variations = json.loads(args.variations.read_text(encoding="utf-8"))
    universe = plan_cases(original, variations)
    raw = raw_families(universe)  # fixed from the complete universe, never a batch
    cases = universe
    selection_path = getattr(args, "case_selection", None)
    if selection_path is not None:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        cases = select_cases(universe, selection)
    pilot = getattr(args, "pilot", False)
    all_cases = getattr(args, "all_cases", not hasattr(args, "pilot"))
    if pilot == all_cases:
        raise ValueError("choose exactly one of --pilot or --all-cases; full collection is never the default")
    gate_path = args.out / "pilot-gate.json"
    if all_cases and hasattr(args, "pilot"):
        gate_path = args.pilot_gate or gate_path
        if not gate_path.is_file():
            raise ValueError("--all-cases requires a passed pilot-gate.json in the same output directory")
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate.get("status") != "passed" or gate.get("max_new_tokens") != args.max_new_tokens:
            raise ValueError("pilot disk/integrity gate did not pass")
    if pilot:
        pilot_selection_path = getattr(args, "pilot_case_ids", None)
        if pilot_selection_path is not None:
            pilot_selection = json.loads(pilot_selection_path.read_text(encoding="utf-8"))
            cases = select_cases(universe, pilot_selection)
            if not 1 <= len(cases) <= 2:
                raise ValueError("--pilot-case-ids must name one or two cases")
        else:
            available_raw = sorted(raw & {case["family_id"] for case in cases})
            if not available_raw:
                raise ValueError("case selection contains no fixed raw-subset family for the required pilot")
            family = available_raw[0]
            wanted = {f"{family}:original", f"{family}:v01"}
            cases = [case for case in cases if case["case_id"] in wanted]
    elif hasattr(args, "pilot"):
        cases = cases[args.case_offset:args.case_offset + args.max_cases]
        if not cases:
            raise ValueError("selected batch is empty")
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer, spec = io.model_context(args)
    collection_identity = io.digest(io.canonical({
        "model": spec,
        "inputs": {"originals": io.file_hash(args.originals), "variations": io.file_hash(args.variations),
                   "case_selection": io.file_hash(selection_path) if selection_path is not None else None},
        "method": {"collector": io.file_hash(Path(__file__).with_name("_collector.py")),
                   "store": io.file_hash(Path(__file__).with_name("_activation_store.py")),
                   "raw_families": sorted(raw), "max_prompt_tokens": getattr(args, "max_prompt_tokens", None),
                   "max_new_tokens": getattr(args, "max_new_tokens", None), "selection_seed": getattr(args, "selection_seed", None),
                   "do_sample": getattr(args, "do_sample", False), "temperature": getattr(args, "temperature", None),
                   "two_gpu_shard": getattr(args, "two_gpu_shard", False)},
    }).encode())
    if all_cases and hasattr(args, "pilot"):
        if (gate.get("collection_identity") != collection_identity or
                args.max_cases > gate.get("max_batch_cases", 0)):
            raise ValueError("pilot gate model identity or output batch budget differs")
    if spec["dtype"] not in ("bfloat16", "float16"):
        raise ValueError("collector stores native BF16 or FP16 states")
    if getattr(args, "two_gpu_shard", False) and (args.cpu_offload or spec["dtype"] != "float16"):
        raise ValueError("--two-gpu-shard requires FP16 and forbids CPU offload")
    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError("collector requires the checkpoint's chat template")
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    def stop(_signum, _frame): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, stop)
    model = None
    try:
        model = io.load_backbone(spec, args.device, causal=True, allow_download=args.allow_download,
                                  cpu_offload=args.cpu_offload, gpu_memory_gib=args.gpu_memory_gib,
                                  offload_folder=args.offload_folder, two_gpu_shard=getattr(args, "two_gpu_shard", False))
        if getattr(args, "two_gpu_shard", False):
            io.verify_two_gpu_collection_model(model)
        layers = getattr(getattr(model, "model", None), "layers", ())
        if len(layers) != 36 or model.config.hidden_size != 4096:
            raise ValueError("collector contract is pinned to the 36-layer, hidden-size-4096 Qwen checkpoint")
        placement = {"hf_device_map": getattr(model, "hf_device_map", None), "cuda": [
            {"index": index, "name": torch.cuda.get_device_name(index),
             "allocated_bytes": torch.cuda.memory_allocated(index),
             "reserved_bytes": torch.cuda.memory_reserved(index),
             "max_allocated_bytes": torch.cuda.max_memory_allocated(index)}
            for index in range(torch.cuda.device_count())]}
        io.write_json(args.out / "collection.json", {"format": 1, "model": spec, "placement": placement, "total_cases": len(cases),
                                                       "command": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}})
        started = time.monotonic()
        result = collect_all(model, tokenizer, cases, args, spec, raw=raw)
        if pilot and args.verify_resume and result["errors"] == 0 and result["completed"] + result["skipped"] == len(cases):
            resumed = collect_all(model, tokenizer, cases, args, spec, raw=raw)
            if resumed["completed"] or resumed["errors"] or resumed["skipped"] != len(cases):
                raise RuntimeError("pilot resume validation did not skip every completed case")
            result["resume"] = resumed
        elapsed = max(time.monotonic() - started, 1e-9)
        from research._activation_store import completed_manifest
        generated_tokens = sum(completed_manifest(path).get("generated_tokens", 0)
                               for path in (args.out / "cases").glob("*.h5"))
        result.update(elapsed_seconds=elapsed, generated_tokens=generated_tokens,
                      tokens_per_second=generated_tokens / elapsed,
                      cuda_memory=[{"index": index,
                                    "max_allocated_bytes": torch.cuda.max_memory_allocated(index),
                                    "max_reserved_bytes": torch.cuda.max_memory_reserved(index)}
                                   for index in range(torch.cuda.device_count())])
        io.write_json(args.out / "collection-result.json", result)
        if pilot and result["errors"] == 0 and result["completed"] + result["skipped"] == len(cases):
            files = sorted((args.out / "cases").glob("*.h5"))
            if len(files) != len(cases):
                raise ValueError("pilot did not leave one completed HDF5 per selected case")
            # completed_manifest rechecks every HDF5 dataset hash before we extrapolate.
            for path in files:
                completed_manifest(path)
            observed_sizes = [path.stat().st_size for path in files]
            observed = sum(observed_sizes)
            # A two-case pilot must not hide a large raw archive behind an
            # average with a smaller ordinary archive.
            longest = max(completed_manifest(path)["generated_tokens"] for path in files)
            # Generated rows persist 13x36 FP32 geometry plus top-k/output
            # arrays: 4 KiB/token is above that fixed schema payload.  Raw
            # vectors are already included in the largest observed archive.
            per_case = (max(observed_sizes) +
                        (args.max_new_tokens - longest) * 4096) * 1.25
            free = shutil.disk_usage(args.out).free
            limit = min(18 * 1024**3, max(free - 1024**3, 0))
            max_batch_cases = int(limit // per_case)
            gate = {"status": "passed" if max_batch_cases >= 1 and free >= per_case else "blocked",
                    "pilot_cases": [case["case_id"] for case in cases], "observed_bytes": observed,
                    "largest_observed_case_bytes": max(observed_sizes),
                    "longest_observed_generated_tokens": longest,
                    "conservative_bytes_per_case": per_case, "max_batch_cases": max_batch_cases,
                    "free_bytes": free, "limit_bytes": limit, "collection_identity": collection_identity,
                    "model": spec,
                    "max_new_tokens": args.max_new_tokens, "pilot_result": result}
            io.write_json(gate_path, gate)
            if gate["status"] != "passed":
                raise RuntimeError("pilot output estimate exceeds Kaggle safety budget; do not start --all-cases")
        if result["errors"]:
            raise RuntimeError(f"collection completed with {result['errors']} failed inputs; see errors.jsonl")
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        if model is not None:
            del model
        gc.collect()
        io.clear_cuda_caches()


if __name__ == "__main__":
    io.main(run)
