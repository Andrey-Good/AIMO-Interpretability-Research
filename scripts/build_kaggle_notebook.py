"""Build a private Kaggle notebook with source and label-free inputs as JSON.

The generated file lives in dist/ (ignored).  It never starts a GPU job: the
notebook exposes separate environment, bootstrap, pilot, and gated-full cells.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "aimo-kaggle-t4x2.ipynb"
PRODUCTION_OUT = ROOT / "dist" / "aimo-kaggle-production.ipynb"
FILES = [
    "pyproject.toml", "uv.lock", "research/__init__.py", "research/_activation_store.py",
    "research/_collector.py", "research/_support.py", "research/experiment.py",
    "research/features.py", "research/predictor.py", "data/collection_original_tasks.json",
    "variations_tasks.json",
]


def cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a private Kaggle pilot or bounded production notebook")
    parser.add_argument("--pilot-gate", type=Path, help="passed 2048-token pilot gate for production")
    parser.add_argument("--batch-offset", type=int, default=0)
    parser.add_argument("--batch-cases", type=int, default=22)
    args = parser.parse_args()
    payload = {path: (ROOT / path).read_text(encoding="utf-8") for path in FILES}
    gate = None
    if args.pilot_gate is not None:
        if args.batch_offset < 0 or args.batch_offset % 11 or args.batch_cases != 22:
            parser.error("production requires a nonnegative whole-family offset and exactly 22 cases")
        try:
            gate = json.loads(args.pilot_gate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read pilot gate: {exc}")
        if gate.get("status") != "passed" or gate.get("max_new_tokens") != 2048:
            parser.error("production requires a passed 2048-token pilot gate")
        payload["pilot-gate.json"] = json.dumps(gate, ensure_ascii=False, indent=2) + "\n"
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# AIMO activation collection: manual T4x2 pilot\n",
                "Run cells individually. Do not use Run All. The full cell is blocked until the two-case pilot validates HDF5 and a conservative 18-GB output estimate. After each finished batch, Save Version and download its private output archive before stopping the session.\n"]},
            cell("""# CPU-first environment inspection: this does not enable or allocate a GPU.
import json, platform, shutil, sys
import torch, transformers, accelerate, h5py
print(json.dumps({
    "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
    "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
    "accelerate": accelerate.__version__, "h5py": h5py.__version__,
    "cuda_available": torch.cuda.is_available(), "cuda_count": torch.cuda.device_count(),
    "working_free_bytes": shutil.disk_usage('/kaggle/working').free,
    "tmp_free_bytes": shutil.disk_usage('/tmp').free,
}, indent=2))"""),
            cell("""# Bootstrap source and the 1,507 label-free inputs. Safe on CPU; no model download.
import json
from pathlib import Path
PAYLOAD = """ + repr(json.dumps(payload, ensure_ascii=False)) + """
payload = json.loads(PAYLOAD)
root = Path('/kaggle/working/aimo-src')
for relative, text in payload.items():
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
print(root, len(payload), 'files written')"""),
            cell("""# Manual prerequisite after GPU and Internet are explicitly enabled.
# Keep Kaggle's torch build: torch 2.10.0+cu128 matches the observed CUDA 12.8
# image and driver 580.  Upgrade only the user-space HF packages, then probe
# them in a fresh subprocess so notebook imports cannot hide a stale version.
import os, subprocess, sys
from pathlib import Path
HF_HOME = Path('/tmp/aimo-hf')
assert HF_HOME.parent.is_dir(), 'temporary model cache parent is unavailable'
HF_HOME.mkdir(exist_ok=True)
env = {**os.environ, 'HF_HOME': str(HF_HOME)}
subprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '--no-cache-dir',
                'transformers==5.13.0', 'tokenizers==0.22.2', 'huggingface-hub==1.22.0'], check=True, env=env)
probe = "import torch,transformers,tokenizers,huggingface_hub; print(torch.__version__, torch.version.cuda, transformers.__version__, tokenizers.__version__, huggingface_hub.__version__)"
subprocess.run([sys.executable, '-c', probe], check=True, env=env)
gpu_probe = '''import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
for index in range(2):
    with torch.cuda.device(index):
        print(index, torch.cuda.get_device_name(index), torch.cuda.is_bf16_supported(including_emulation=False))
'''
subprocess.run([sys.executable, '-c', gpu_probe], check=True, env=env)
print('HF_HOME:', HF_HOME, 'free bytes:', __import__('shutil').disk_usage(HF_HOME).free)"""),
            cell("""# Diagnostic only: two-layer FP16 Qwen split across both T4s, no download.
# It proves the hook capture occurs after an Accelerate boundary, preserves
# logits, supports cached decode, and moves per-layer geometry to CPU.
tiny_shard_probe = r'''import torch
from accelerate import dispatch_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from research._collector import HookCapture, _generated_rows, _prompt_geometry

torch.manual_seed(0)
config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
model = Qwen3ForCausalLM(config).to(dtype=torch.float16).eval()
device_map = {'model.embed_tokens': 0, 'model.rotary_emb': 0, 'model.layers.0': 0,
              'model.layers.1': 1, 'model.norm': 1, 'lm_head': 1}
model = dispatch_model(model, device_map=device_map)
ids = torch.tensor([[3, 4, 5]], device='cuda:0')
with torch.inference_mode():
    plain = model(input_ids=ids, use_cache=True, return_dict=True)
    with HookCapture(model) as hooks:
        first = model(input_ids=ids, use_cache=True, return_dict=True)
        prompt_capture = hooks.take()
        token = first.logits[0, -1].argmax().reshape(1, 1).to('cuda:0')
        cached = model(input_ids=token, past_key_values=first.past_key_values, use_cache=True, return_dict=True)
        cached_capture = hooks.take()
    full = model(input_ids=torch.cat((ids, token), dim=1), use_cache=False, return_dict=True)
torch.testing.assert_close(first.logits.float(), plain.logits.float(), rtol=2e-3, atol=2e-3)
torch.testing.assert_close(cached.logits[:, -1].float(), full.logits[:, -1].float(), rtol=2e-3, atol=2e-3)
for capture, position in ((prompt_capture, 2), (cached_capture, 0)):
    for layer, expected_device in ((0, 0), (1, 1)):
        assert set(capture[layer]) == {'r', 'a', 'u', 'm', 'h'}
        assert {value.device.index for value in capture[layer].values()} == {expected_device}
    geometry = _prompt_geometry(capture, position) if position else _generated_rows(capture, position)[1]
    assert geometry.device.type == 'cpu' and torch.isfinite(geometry).all()
print({'hf_device_map': model.hf_device_map, 'prompt_devices': {i: {k: str(v.device) for k, v in row.items()} for i, row in prompt_capture.items()}, 'cached_devices': {i: {k: str(v.device) for k, v in row.items()} for i, row in cached_capture.items()}})
'''
subprocess.run([sys.executable, '-c', tiny_shard_probe], check=True, cwd='/kaggle/working/aimo-src', env=env)"""),
            cell("""# Manual short pilot (two deterministic raw-subset cases; 32 forced tokens).
# `timeout` sends SIGTERM first, so the collector stops at a case boundary or retains a .partial.h5 for inspection.
%cd /kaggle/working/aimo-src
!HF_HOME=/tmp/aimo-hf timeout --signal=TERM --kill-after=60s 900s python -m research.experiment collect --out /kaggle/working/pilot-32 --pilot --verify-resume --two-gpu-shard --dtype float16 --max-new-tokens 32 --max-seconds 850 --allow-download
from pathlib import Path
print(Path('/kaggle/working/pilot-32/collection-status.json').read_text())"""),
            cell("""# Manual 2048-token pilot. This produces the only gate accepted by full batches.
%cd /kaggle/working/aimo-src
!HF_HOME=/tmp/aimo-hf timeout --signal=TERM --kill-after=60s 7200s python -m research.experiment collect --out /kaggle/working/pilot-2048 --pilot --two-gpu-shard --dtype float16 --max-new-tokens 2048 --max-seconds 7000 --allow-download
gate_path = Path('/kaggle/working/pilot-2048/pilot-gate.json')
assert gate_path.is_file(), '2048 pilot must complete and verify HDF5'
print(gate_path.read_text())"""),
            cell("""# Manual bounded production batch. Deliberately disabled until the user changes RUN_FULL.
# Use a new BATCH_OFFSET for each separate private output directory; rerun an interrupted
# batch with the same values to resume validated .h5 files. Never use Run All.
import json
RUN_FULL = False
BATCH_OFFSET = 0
BATCH_CASES = 8
gate_path = Path('/kaggle/working/pilot-2048/pilot-gate.json')
gate = json.loads(gate_path.read_text())
assert RUN_FULL, 'set RUN_FULL=True only after reviewing the 2048 pilot'
assert gate['status'] == 'passed' and BATCH_CASES <= gate['max_batch_cases']
out = f'/kaggle/working/batch-{BATCH_OFFSET:04d}'
%cd /kaggle/working/aimo-src
!HF_HOME=/tmp/aimo-hf timeout --signal=TERM --kill-after=60s 7200s python -m research.experiment collect --out {out} --all-cases --pilot-gate {gate_path} --case-offset {BATCH_OFFSET} --max-cases {BATCH_CASES} --two-gpu-shard --dtype float16 --max-new-tokens 2048 --max-seconds 7000 --allow-download
print(Path(out, 'collection-status.json').read_text())"""),
        ],
    }
    output = OUT
    if gate is not None:
        notebook["cells"] = [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# AIMO activation collection: bounded production batch\n",
                "This notebook is for one Kaggle Save & Run All job. It runs exactly 22 cases after checking the embedded passed 2048-token gate; timeout or any collector error fails the job.\n"]},
            *notebook["cells"][1:4],
            cell(f"""# One bounded production batch; no pilot is rerun.
import json, os, subprocess, sys
from pathlib import Path
root = Path('/kaggle/working/aimo-src')
gate_path = root / 'pilot-gate.json'
gate = json.loads(gate_path.read_text(encoding='utf-8'))
assert gate['status'] == 'passed', 'embedded pilot gate did not pass'
BATCH_OFFSET = {args.batch_offset}
BATCH_CASES = {args.batch_cases}
assert BATCH_CASES == 22 and BATCH_OFFSET % 11 == 0
assert BATCH_CASES <= gate['max_batch_cases'], 'gate output budget is smaller than this batch'
out = Path(f'/kaggle/working/production-batch-{{BATCH_OFFSET:04d}}')
command = ['timeout', '--signal=TERM', '--kill-after=60s', '7200s', sys.executable, '-m', 'research.experiment', 'collect',
           '--out', str(out), '--all-cases', '--pilot-gate', str(gate_path), '--case-offset', str(BATCH_OFFSET),
           '--max-cases', str(BATCH_CASES), '--two-gpu-shard', '--dtype', 'float16', '--max-new-tokens', '2048', '--max-seconds', '7000', '--allow-download']
subprocess.run(command, cwd=root, env={{**os.environ, 'HF_HOME': '/tmp/aimo-hf'}}, check=True)
print((out / 'collection-result.json').read_text(encoding='utf-8'))"""),
        ]
        output = PRODUCTION_OUT
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
