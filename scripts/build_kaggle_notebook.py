"""Build a private Kaggle notebook with source and label-free inputs as JSON.

The generated file lives in dist/ (ignored).  It never starts a GPU job: the
notebook exposes separate environment, bootstrap, pilot, and gated-full cells.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from build_12288_nextbatch import build_12288_notebook


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "aimo-kaggle-t4x2.ipynb"
PRODUCTION_OUT = ROOT / "dist" / "aimo-kaggle-production.ipynb"
FILES = [
    "research/__init__.py", "research/_activation_store.py",
    "research/_collector.py", "research/_support.py", "research/experiment.py",
    "research/features.py", "research/predictor.py",
]


def cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a private Kaggle pilot or bounded production notebook")
    parser.add_argument("--pilot-gate", type=Path, help="passed 2048-token pilot gate for production")
    parser.add_argument("--batch-offset", type=int, default=0)
    parser.add_argument("--batch-cases", type=int, default=22)
    parser.add_argument("--originals", type=Path, default=ROOT / "data" / "collection_original_tasks.json")
    parser.add_argument("--variations", type=Path, default=ROOT / "variations_tasks.json")
    parser.add_argument("--case-selection", type=Path, help="label-free ordered case selection")
    parser.add_argument("--first-batch", action="store_true", help="embed the matching 2048-token pilot before one production batch")
    parser.add_argument("--long-pilot-batch", action="store_true",
                        help="run two audited 8192-token cases, then only a gated batch at offset 96")
    parser.add_argument("--nextbatch-8192", action="store_true",
                        help="check a short archived prefix, then collect one capped 8192-token batch at offset 96")
    parser.add_argument("--nextbatch-cap", type=int, default=8192,
                        help="maximum generated tokens for --nextbatch-8192 (default: 8192)")
    parser.add_argument("--pilot-case-ids", type=Path,
                        default=ROOT / "data" / "long-pilot-case-ids.json")
    parser.add_argument("--outer-seconds", type=int, default=30600)
    parser.add_argument("--collector-seconds", type=int, default=30000)
    args = parser.parse_args()
    if args.first_batch and args.pilot_gate is not None:
        parser.error("--first-batch creates its own pilot gate; do not pass --pilot-gate")
    if args.first_batch and (args.case_selection is None or args.batch_offset != 0 or args.batch_cases != 96):
        parser.error("--first-batch requires --case-selection, --batch-offset 0, and --batch-cases 96")
    if args.outer_seconds <= args.collector_seconds or args.collector_seconds <= 0:
        parser.error("outer timeout must exceed a positive collector timeout")
    if args.long_pilot_batch and (args.pilot_gate is not None or args.case_selection is None or
                                  args.batch_offset < 0 or args.batch_cases < 1 or args.batch_cases > 96):
        parser.error("--long-pilot-batch requires --case-selection, offset 96, cases 96, and no --pilot-gate")
    if args.nextbatch_8192 and (args.pilot_gate is not None or args.case_selection is None or
                                args.batch_offset < 0 or args.batch_cases < 1 or args.batch_cases > 96):
        parser.error("--nextbatch-8192 requires --case-selection, a nonnegative offset, 1..96 cases, and no --pilot-gate")
    if args.nextbatch_8192 and not 32 <= args.nextbatch_cap <= 12288:
        parser.error("--nextbatch-cap must be between 32 and 12288")
    if args.long_pilot_batch and args.nextbatch_8192:
        parser.error("choose one 8192-token notebook mode")
    inputs = [args.originals, args.variations] + ([args.case_selection] if args.case_selection else [])
    if args.long_pilot_batch:
        inputs.append(args.pilot_case_ids)
    if any(path is None or not path.is_file() for path in inputs):
        parser.error("collection input files must exist")
    try:
        input_relatives = [path.resolve().relative_to(ROOT.resolve()).as_posix() for path in inputs]
    except ValueError as exc:
        parser.error(f"collection inputs must be inside {ROOT}: {exc}")
    payload = {path: (ROOT / path).read_text(encoding="utf-8") for path in FILES}
    for relative in input_relatives:
        payload[relative] = (ROOT / relative).read_text(encoding="utf-8")
    if args.nextbatch_8192 and args.nextbatch_cap == 12288:
        build_12288_notebook(ROOT, cell, args, payload, input_relatives)
        return
    if args.long_pilot_batch:
        originals, variations, selection, pilot_ids = input_relatives
        notebook = {
            "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [
                    "# AIMO long-answer gate and one bounded batch\\n",
                    "This private job first reruns two audited 2048-token truncations at 8192 tokens. It starts batch 0096 only when both end in EOS and every immutable 2048-token prefix observation equals the mounted prior archive. The one job has a 30,000-second collection deadline; completed archives remain valid if it expires.\\n"]},
                cell("""import json, shutil, sys, time\nimport torch, transformers, accelerate, h5py\nassert torch.cuda.is_available() and torch.cuda.device_count() == 2\nJOB_STARTED = time.monotonic(); JOB_DEADLINE = JOB_STARTED + 30000\nprint(json.dumps({'torch':torch.__version__, 'cuda':torch.version.cuda, 'transformers':transformers.__version__, 'accelerate':accelerate.__version__, 'h5py':h5py.__version__, 'free':shutil.disk_usage('/kaggle/working').free}, indent=2))"""),
                cell("""import json\nfrom pathlib import Path\nPAYLOAD = """ + repr(json.dumps(payload, ensure_ascii=False)) + """\nroot = Path('/kaggle/working/aimo-src')\nfor relative, text in json.loads(PAYLOAD).items():\n    path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text, encoding='utf-8')\nprint(root)"""),
                cell(f"""# Pin the actual prior archive's model revision; never use a floating model revision.\nimport json, os, subprocess, sys, time\nfrom pathlib import Path\nimport h5py\nprior_root = Path('/kaggle/input/notebooks/urakovandrey/aimo-activation-collection-t4x2/balanced-batch-0000')\npilot_ids = json.loads((root / {pilot_ids!r}).read_text())['case_ids']\ndef prior_manifest(case_id):\n    with h5py.File(prior_root / 'cases' / (case_id.replace(':', '__') + '.h5'), 'r') as h5:\n        return json.loads(h5.attrs['manifest'])\nprior = {{case_id: prior_manifest(case_id) for case_id in pilot_ids}}\nprior_model = prior[pilot_ids[0]]['model']\nassert all(row['model'] == prior_model and row['generated_tokens'] == 2048 and row['stop_reason'] == 'max_new_tokens' for row in prior.values())\nHF_HOME = Path('/tmp/aimo-hf'); HF_HOME.mkdir(exist_ok=True)\nenv = {{**os.environ, 'HF_HOME': str(HF_HOME)}}\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '--no-cache-dir', 'transformers==5.13.0', 'tokenizers==0.22.2', 'huggingface-hub==1.22.0'], check=True, env=env)\nprint(json.dumps({{'pilot_cases': pilot_ids, 'prior_model': prior_model, 'seconds_remaining': int(JOB_DEADLINE-time.monotonic())}}, indent=2))"""),
                cell(f"""# Long pilot and strict immutable-prefix comparison. Phase summaries and final anchors may change after token 2048.\nimport json, numpy as np, subprocess, time\npilot_out = Path('/kaggle/working/long-pilot-8192')\nremaining = int(JOB_DEADLINE - time.monotonic())\nassert remaining > 60, {{'status':'budget_exhausted_before_pilot', 'remaining':remaining}}\ncommand = [sys.executable, '-m', 'research.experiment', 'collect', '--out', str(pilot_out), '--originals', str(root / {originals!r}), '--variations', str(root / {variations!r}), '--case-selection', str(root / {selection!r}), '--pilot-case-ids', str(root / {pilot_ids!r}), '--pilot', '--two-gpu-shard', '--dtype', 'float16', '--model', prior_model['model'], '--revision', prior_model['revision'], '--max-new-tokens', '8192', '--max-seconds', str(remaining), '--allow-download']\nsubprocess.run(['timeout', '--signal=TERM', '--kill-after=60s', str(min(remaining + 60, {args.outer_seconds})) + 's', *command], cwd=root, env=env, check=True)\nnew_collection = json.loads((pilot_out / 'collection.json').read_text())\nassert new_collection['model'] == prior_model\nimmutable = ('prompt_ids', 'q_mask', 'prompt_geometry', 'generated_ids', 'top_ids', 'top_logits', 'output_metrics', 'generated_geometry')\nevidence = {{'status':'passed', 'runtime':{{'torch':torch.__version__, 'transformers':transformers.__version__, 'accelerate':accelerate.__version__}}, 'model':prior_model, 'cases':{{}}}}\nfor case_id in pilot_ids:\n    new_path = pilot_out / 'cases' / (case_id.replace(':', '__') + '.h5')\n    old_path = prior_root / 'cases' / (case_id.replace(':', '__') + '.h5')\n    with h5py.File(old_path, 'r') as old, h5py.File(new_path, 'r') as new:\n        manifest = json.loads(new.attrs['manifest'])\n        assert manifest['stop_reason'] == 'eos' and manifest['generated_tokens'] > 2048 and manifest['phase_status'] == 'confirmed'\n        assert int(new['phase_geometry_n'][1]) > 0 and int(new['phase_geometry_n'][2]) > 0\n        for name in immutable:\n            n = 2048 if name.startswith(('generated_', 'top_', 'output_')) else None\n            np.testing.assert_array_equal(new[name][:n], old[name][:n])\n        for name in ('phase_geometry_n', 'phase_geometry_mean', 'phase_geometry_m2', 'phase_h_n', 'phase_h_mean', 'phase_h_m2'):\n            np.testing.assert_array_equal(new[name][0], old[name][0])\n        np.testing.assert_array_equal(new['anchors_h_fp16'][:2], old['anchors_h_fp16'][:2])\n        if 'raw_q_positions' in old:\n            np.testing.assert_array_equal(new['raw_q_positions'][:], old['raw_q_positions'][:])\n            for component in ('h', 'a', 'm'):\n                np.testing.assert_array_equal(new['raw_q_' + component + '_fp16'][:], old['raw_q_' + component + '_fp16'][:])\n        # Stored vectors are selected by position; compare only their common positions.\n        for prefix in ('sparse', 'raw_g'):\n            pos = prefix + '_positions'\n            state = prefix + '_h_fp16' if prefix == 'sparse' else None\n            if pos in old and pos in new:\n                old_by_pos = {{int(p): i for i, p in enumerate(old[pos][:])}}; new_by_pos = {{int(p): i for i, p in enumerate(new[pos][:])}}\n                common = sorted(set(old_by_pos) & set(new_by_pos)); assert common\n                if state is not None: np.testing.assert_array_equal(new[state][[new_by_pos[p] for p in common]], old[state][[old_by_pos[p] for p in common]])\n                elif prefix == 'raw_g':\n                    for component in ('h', 'a', 'm'):\n                        name = 'raw_g_' + component + '_fp16'\n                        np.testing.assert_array_equal(new[name][[new_by_pos[p] for p in common]], old[name][[old_by_pos[p] for p in common]])\n        evidence['cases'][case_id] = {{'old_tokens':int(old['generated_ids'].shape[0]), 'new_tokens':int(new['generated_ids'].shape[0]), 'stop_reason':manifest['stop_reason'], 'phase_counts':new['phase_geometry_n'][:].tolist()}}\n(pilot_out / 'long-gate-evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')\nprint(json.dumps(evidence, indent=2))"""),
                cell(f"""# Exactly one next batch. This runs only after the previous cell passed; it never chains another batch.\ngate_path = pilot_out / 'pilot-gate.json'; gate = json.loads(gate_path.read_text())\nassert gate['status'] == 'passed' and gate['max_new_tokens'] == 8192, gate\nBATCH_CASES = min(96, (int(gate['max_batch_cases']) // 6) * 6); assert BATCH_CASES >= 6, gate\nremaining = int(JOB_DEADLINE - time.monotonic()); assert remaining > 60, {{'status':'budget_exhausted_before_batch', 'remaining':remaining}}\nout = Path('/kaggle/working/balanced-batch-0096')\ncommand = [sys.executable, '-m', 'research.experiment', 'collect', '--out', str(out), '--originals', str(root / {originals!r}), '--variations', str(root / {variations!r}), '--case-selection', str(root / {selection!r}), '--all-cases', '--pilot-gate', str(gate_path), '--case-offset', '96', '--max-cases', str(BATCH_CASES), '--two-gpu-shard', '--dtype', 'float16', '--model', prior_model['model'], '--revision', prior_model['revision'], '--max-new-tokens', '8192', '--max-seconds', str(remaining), '--min-free-bytes', str(int(gate['conservative_bytes_per_case']) + 1024**3), '--allow-download']\nsubprocess.run(['timeout', '--signal=TERM', '--kill-after=60s', str(min(remaining + 60, {args.outer_seconds})) + 's', *command], cwd=root, env=env, check=True)\nresult = json.loads((out / 'collection-result.json').read_text()); assert result['errors'] == 0 and result.get('status', 'completed') in ('completed', 'budget_exhausted'), result\nprint(json.dumps(result, indent=2))"""),
            ]}
        output = ROOT / 'dist' / 'aimo-kaggle-long-pilot-batch-0096.ipynb'
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(output)
        return
    if args.nextbatch_8192:
        originals, variations, selection = input_relatives
        pilot_ids = (ROOT / "data" / "long-pilot-case-ids.json").relative_to(ROOT).as_posix()
        payload[pilot_ids] = (ROOT / pilot_ids).read_text(encoding="utf-8")
        notebook = {
            "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [
                    f"# AIMO: one capped {args.nextbatch_cap}-token batch at offset {args.batch_offset:04d}\\n",
                    "The job reruns two mounted 2048-token cases for only 32 tokens and requires exact immutable-prefix equality. Disk capacity is conservatively extrapolated from the largest mounted 2048-token archive. This establishes prefix and capacity compatibility only; it does not claim EOS or 8192-token completion for every case. The collector retains valid time-censored activations.\\n"]},
                cell("""import json, shutil, sys, time\nimport torch, transformers, accelerate, h5py\nassert torch.cuda.is_available() and torch.cuda.device_count() == 2\nJOB_STARTED = time.monotonic(); JOB_DEADLINE = JOB_STARTED + 30000\nprint(json.dumps({'torch':torch.__version__, 'cuda':torch.version.cuda, 'transformers':transformers.__version__, 'accelerate':accelerate.__version__, 'h5py':h5py.__version__, 'free':shutil.disk_usage('/kaggle/working').free}, indent=2))"""),
                cell("""import json\nfrom pathlib import Path\nPAYLOAD = """ + repr(json.dumps(payload, ensure_ascii=False)) + """\nroot = Path('/kaggle/working/aimo-src')\nfor relative, text in json.loads(PAYLOAD).items():\n    path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text, encoding='utf-8')\nprint(root)"""),
                cell(f"""import json, os, subprocess, sys, time\nfrom pathlib import Path\nprior_root = Path('/kaggle/input/notebooks/urakovandrey/aimo-activation-collection-t4x2/balanced-batch-0000')\nassert (prior_root / 'cases').is_dir(), 'attach the private balanced-batch-0000 output'\nHF_HOME = Path('/tmp/aimo-hf'); HF_HOME.mkdir(exist_ok=True)\nenv = {{**os.environ, 'HF_HOME': str(HF_HOME)}}\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '--no-cache-dir', 'transformers==5.13.0', 'tokenizers==0.22.2', 'huggingface-hub==1.22.0'], check=True, env=env)\nprint(json.dumps({{'seconds_remaining': int(JOB_DEADLINE-time.monotonic())}}, indent=2))"""),
                cell(f"""# Short deterministic replay: exact invariant prefix, not a long-answer or EOS claim.\nimport json, numpy as np, subprocess, time\nprefix_out = Path('/kaggle/working/prefix-32')\npilot_ids = json.loads((root / {pilot_ids!r}).read_text())['case_ids']\nremaining = int(JOB_DEADLINE - time.monotonic()); assert remaining > 60, {{'status':'budget_exhausted_before_prefix', 'remaining':remaining}}\ncommand = [sys.executable, '-m', 'research.experiment', 'collect', '--out', str(prefix_out), '--originals', str(root / {originals!r}), '--variations', str(root / {variations!r}), '--case-selection', str(root / {selection!r}), '--pilot-case-ids', str(root / {pilot_ids!r}), '--pilot', '--two-gpu-shard', '--dtype', 'float16', '--max-new-tokens', '32', '--max-seconds', str(remaining), '--allow-download']\nsubprocess.run(['timeout', '--signal=TERM', '--kill-after=60s', str(min(remaining + 60, {args.outer_seconds})) + 's', *command], cwd=root, env=env, check=True)\nimmutable = ('prompt_ids', 'q_mask', 'prompt_geometry', 'generated_ids', 'top_ids', 'top_logits', 'output_metrics', 'generated_geometry')\nevidence = {{'status':'passed', 'kind':'exact_32_token_invariant_prefix', 'cases':{{}}}}\nfor case_id in pilot_ids:\n    with h5py.File(prior_root / 'cases' / (case_id.replace(':', '__') + '.h5'), 'r') as old, h5py.File(prefix_out / 'cases' / (case_id.replace(':', '__') + '.h5'), 'r') as new:\n        old_manifest = json.loads(old.attrs['manifest']); new_manifest = json.loads(new.attrs['manifest'])\n        assert old_manifest['model'] == new_manifest['model'] and old_manifest['generated_tokens'] == 2048\n        assert new_manifest['generated_tokens'] == 32 and new_manifest['stop_reason'] == 'max_new_tokens'\n        for name in immutable:\n            n = 32 if name.startswith(('generated_', 'top_', 'output_')) else None\n            np.testing.assert_array_equal(new[name][:n], old[name][:n])\n        np.testing.assert_array_equal(new['anchors_h_fp16'][:2], old['anchors_h_fp16'][:2])\n        if 'raw_q_positions' in old:\n            np.testing.assert_array_equal(new['raw_q_positions'][:], old['raw_q_positions'][:])\n            for component in ('h', 'a', 'm'):\n                np.testing.assert_array_equal(new['raw_q_' + component + '_fp16'][:], old['raw_q_' + component + '_fp16'][:])\n        for prefix in ('sparse', 'raw_g'):\n            pos = prefix + '_positions'\n            if pos in old and pos in new:\n                old_by_pos = {{int(p): i for i, p in enumerate(old[pos][:])}}; new_by_pos = {{int(p): i for i, p in enumerate(new[pos][:])}}\n                common = sorted(set(old_by_pos) & set(new_by_pos)); assert common\n                for component in (('h',) if prefix == 'sparse' else ('h', 'a', 'm')):\n                    name = (prefix + '_' + component + '_fp16')\n                    np.testing.assert_array_equal(new[name][[new_by_pos[p] for p in common]], old[name][[old_by_pos[p] for p in common]])\n        evidence['cases'][case_id] = {{'old_tokens':2048, 'checked_tokens':32}}\n(prefix_out / 'prefix-evidence.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')\nprint(json.dumps(evidence, indent=2))"""),
                cell(f"""# Construct a run-specific capacity gate only after the exact-prefix check.\nimport json, os, shutil, sys\nsys.path.insert(0, str(root))\nfrom research import _support as io\nfrom research._activation_store import plan_cases\nfrom research._collector import raw_families\nprior_files = sorted((prior_root / 'cases').glob('*.h5')); assert len(prior_files) == 96\nlargest_prior = max(path.stat().st_size for path in prior_files)\nper_case = (largest_prior + ({args.nextbatch_cap} - 2048) * 4096) * 1.25\nfree = shutil.disk_usage('/kaggle/working').free; limit = min(18 * 1024**3, max(free - 1024**3, 0)); max_batch_cases = int(limit // per_case)\nBATCH_CASES = min({args.batch_cases}, (max_batch_cases // 6) * 6) if {args.batch_cases} == 96 else min({args.batch_cases}, max_batch_cases); assert BATCH_CASES >= 1, {{'largest_prior':largest_prior, 'per_case':per_case, 'free':free, 'limit':limit, 'max_batch_cases':max_batch_cases}}\nshort_collection = json.loads((prefix_out / 'collection.json').read_text()); spec = short_collection['model']\nif {args.nextbatch_cap} > 8192:\n    proof_name = os.environ.get('AIMO_LONG_PILOT_ARCHIVE', '')\n    proof_path = Path(proof_name); assert proof_path.is_file(), 'attach a closed real 12288-token long-pilot HDF5 and set AIMO_LONG_PILOT_ARCHIVE'\n    from research._activation_store import completed_manifest\n    proof = completed_manifest(proof_path)\n    assert proof['model'] == spec and proof['max_new_tokens'] == {args.nextbatch_cap} and proof['generated_tokens'] == {args.nextbatch_cap}, proof\noriginal_path = root / {originals!r}; variation_path = root / {variations!r}; selection_path = root / {selection!r}\nraw = raw_families(plan_cases(json.loads(original_path.read_text()), json.loads(variation_path.read_text())))\nidentity = io.digest(io.canonical({{'model':spec, 'inputs':{{'originals':io.file_hash(original_path), 'variations':io.file_hash(variation_path), 'case_selection':io.file_hash(selection_path)}}, 'method':{{'collector':io.file_hash(root / 'research' / '_collector.py'), 'store':io.file_hash(root / 'research' / '_activation_store.py'), 'raw_families':sorted(raw), 'max_prompt_tokens':8192, 'max_new_tokens':{args.nextbatch_cap}, 'selection_seed':20260910, 'do_sample':False, 'temperature':1.0, 'two_gpu_shard':True}}}}).encode())\ngate = {{'status':'passed', 'gate_kind':'short_exact_prefix_plus_prior_capacity', 'prefix_evidence':evidence, 'prior_archive':'balanced-batch-0000', 'largest_prior_2048_case_bytes':largest_prior, 'conservative_bytes_per_case':per_case, 'max_batch_cases':max_batch_cases, 'free_bytes':free, 'limit_bytes':limit, 'collection_identity':identity, 'model':spec, 'max_new_tokens':{args.nextbatch_cap}, 'limitations':['No EOS claim from the 32-token prefix check.', 'Cancelled long run observed one case through at least 8181 tokens but did not complete its exact-prefix/EOS gate.', 'Time-censored cases remain valid archives and end this one batch.']}}\ngate_path = Path('/kaggle/working/nextbatch-{args.nextbatch_cap}-gate.json'); gate_path.write_text(json.dumps(gate, indent=2), encoding='utf-8')\nprint(json.dumps(gate, indent=2))"""),
                cell(f"""# Exactly one batch, bounded by the global 30,000-second deadline.\nimport json, os, subprocess, time\nremaining = int(JOB_DEADLINE - time.monotonic()); assert remaining > 60, {{'status':'budget_exhausted_before_batch', 'remaining':remaining}}\nout = Path('/kaggle/working/balanced-batch-{args.batch_offset:04d}')\nminimum_free = int(gate['conservative_bytes_per_case']) + 1024**3\ncommand = [sys.executable, '-m', 'research.experiment', 'collect', '--out', str(out), '--originals', str(root / {originals!r}), '--variations', str(root / {variations!r}), '--case-selection', str(root / {selection!r}), '--all-cases', '--pilot-gate', str(gate_path), '--case-offset', str({args.batch_offset}), '--max-cases', str(BATCH_CASES), '--two-gpu-shard', '--dtype', 'float16', '--max-new-tokens', str({args.nextbatch_cap}), '--max-seconds', str(remaining), '--min-free-bytes', str(minimum_free), '--allow-download']\nsubprocess.run(['timeout', '--signal=TERM', '--kill-after=60s', str(min(remaining + 60, {args.outer_seconds})) + 's', *command], cwd=root, env=env, check=True)\nresult = json.loads((out / 'collection-result.json').read_text()); assert result['errors'] == 0 and result.get('status', 'completed') in ('completed', 'budget_exhausted'), result\nprint(json.dumps(result, indent=2))"""),
            ]}
        output = ROOT / 'dist' / f'aimo-kaggle-nextbatch-{args.nextbatch_cap}-{args.batch_offset:04d}.ipynb'
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(output)
        return
    gate = None
    # A compact foundation is used by the autonomous first-batch notebook.  The
    # regular manual notebook below remains unchanged for the existing pilot.
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "cells": [
        {},
        cell("""import json, platform, shutil, sys
import torch, transformers, accelerate, h5py
print(json.dumps({'python': sys.version, 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
                  'transformers': transformers.__version__, 'accelerate': accelerate.__version__, 'h5py': h5py.__version__,
                  'cuda_available': torch.cuda.is_available(), 'cuda_count': torch.cuda.device_count(),
                  'working_free_bytes': shutil.disk_usage('/kaggle/working').free}, indent=2))"""),
        cell("""import json
from pathlib import Path
PAYLOAD = """ + repr(json.dumps(payload, ensure_ascii=False)) + """
payload = json.loads(PAYLOAD)
root = Path('/kaggle/working/aimo-src')
for relative, text in payload.items():
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
print(root, len(payload), 'files written')"""),
        cell("""import os, subprocess, sys
from pathlib import Path
HF_HOME = Path('/tmp/aimo-hf'); HF_HOME.mkdir(exist_ok=True)
env = {**os.environ, 'HF_HOME': str(HF_HOME)}
subprocess.run([sys.executable, '-m', 'pip', 'install', '--upgrade', '--no-cache-dir',
                'transformers==5.13.0', 'tokenizers==0.22.2', 'huggingface-hub==1.22.0'], check=True, env=env)
subprocess.run([sys.executable, '-c', 'import torch,transformers; assert torch.cuda.is_available() and torch.cuda.device_count()==2; print(torch.__version__, transformers.__version__)'], check=True, env=env)"""),
    ]}
    first_notebook = None
    if args.first_batch:
        originals, variations, selection = input_relatives
        notebook["cells"] = [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# AIMO balanced 72-family collection: pilot then first bounded batch\n",
                "This private notebook runs one matching two-case 2048-token pilot, checks its new input/code identity and disk budget, then collects exactly 96 cases. A failed gate, low disk, timeout, NaN, OOM, or collector error fails the job; no later batch is started automatically.\n"]},
            *notebook["cells"][1:4],
            cell(f"""# Matching 2048-token pilot for the new case-selection identity.
import json, os, shutil, subprocess, sys
from pathlib import Path
root = Path('/kaggle/working/aimo-src')
originals = root / {originals!r}
variations = root / {variations!r}
selection = root / {selection!r}
pilot_out = Path('/kaggle/working/balanced-pilot-2048')
command = [sys.executable, '-m', 'research.experiment', 'collect', '--out', str(pilot_out),
           '--originals', str(originals), '--variations', str(variations), '--case-selection', str(selection),
           '--pilot', '--verify-resume', '--two-gpu-shard', '--dtype', 'float16', '--max-new-tokens', '2048',
           '--max-seconds', '7000', '--allow-download']
subprocess.run(['timeout', '--signal=TERM', '--kill-after=60s', '7200s', *command], cwd=root,
               env={{**os.environ, 'HF_HOME': '/tmp/aimo-hf'}}, check=True)
gate = json.loads((pilot_out / 'pilot-gate.json').read_text(encoding='utf-8'))
assert gate['status'] == 'passed' and gate['max_new_tokens'] == 2048
assert gate['max_batch_cases'] >= 96, gate
required_free = int(gate['conservative_bytes_per_case'] * 96) + 1024**3
assert shutil.disk_usage('/kaggle/working').free >= required_free, {{'required_free': required_free, 'gate': gate}}
print(json.dumps({{'gate': gate, 'required_free': required_free}}, indent=2))"""),
            cell(f"""# First 16-family production batch. Completed HDF5 files resume by verified manifest; an interrupted current case restarts.
import json, os, subprocess, sys
from pathlib import Path
root = Path('/kaggle/working/aimo-src')
gate_path = Path('/kaggle/working/balanced-pilot-2048/pilot-gate.json')
gate = json.loads(gate_path.read_text(encoding='utf-8'))
out = Path('/kaggle/working/balanced-batch-0000')
minimum_free = int(gate['conservative_bytes_per_case']) + 1024**3
command = [sys.executable, '-m', 'research.experiment', 'collect', '--out', str(out),
           '--originals', str(root / {originals!r}), '--variations', str(root / {variations!r}),
           '--case-selection', str(root / {selection!r}), '--all-cases', '--pilot-gate', str(gate_path),
           '--case-offset', '0', '--max-cases', '96', '--two-gpu-shard', '--dtype', 'float16',
           '--max-new-tokens', '2048', '--max-seconds', '{args.collector_seconds}',
           '--min-free-bytes', str(minimum_free), '--allow-download']
subprocess.run(['timeout', '--signal=TERM', '--kill-after=60s', '{args.outer_seconds}s', *command], cwd=root,
               env={{**os.environ, 'HF_HOME': '/tmp/aimo-hf'}}, check=True)
result = json.loads((out / 'collection-result.json').read_text(encoding='utf-8'))
assert result.get('status', 'completed') == 'completed' and result['completed'] + result['skipped'] == 96 and result['errors'] == 0, result
print(json.dumps(result, indent=2))"""),
        ]
        output = ROOT / "dist" / "aimo-kaggle-balanced72-k5-first.ipynb"
        first_notebook = notebook
    elif args.pilot_gate is not None:
        selected_batch = args.case_selection is not None
        family_cases = 6 if selected_batch else 11
        if (args.batch_offset < 0 or args.batch_offset % family_cases or
                (selected_batch and (args.batch_cases not in (48, 96) or args.batch_cases % family_cases)) or
                (not selected_batch and args.batch_cases != 22)):
            parser.error("production batches must contain whole families (96 or final 48 selected cases; otherwise 22 full-input cases)")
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
    if first_notebook is not None:
        notebook = first_notebook
        output = ROOT / "dist" / "aimo-kaggle-balanced72-k5-first.ipynb"
    elif gate is not None:
        selected_batch = args.case_selection is not None
        selection_arg = [] if not selected_batch else ['--case-selection', input_relatives[2]]
        input_args = [] if not selected_batch else ['--originals', input_relatives[0], '--variations', input_relatives[1]]
        outer_seconds = args.outer_seconds if selected_batch else 7200
        collector_seconds = args.collector_seconds if selected_batch else 7000
        notebook["cells"] = [
            {"cell_type": "markdown", "metadata": {}, "source": [
                "# AIMO activation collection: bounded production batch\n",
                "This notebook is for one Kaggle Save & Run All job. It checks the embedded passed 2048-token gate, then runs one bounded whole-family batch; timeout, low disk, or any collector error fails the job.\n"]},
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
assert BATCH_OFFSET % {6 if selected_batch else 11} == 0
assert BATCH_CASES <= gate['max_batch_cases'], 'gate output budget is smaller than this batch'
out = Path(f'/kaggle/working/production-batch-{{BATCH_OFFSET:04d}}')
minimum_free = int(gate['conservative_bytes_per_case']) + 1024**3
command = ['timeout', '--signal=TERM', '--kill-after=60s', '{outer_seconds}s', sys.executable, '-m', 'research.experiment', 'collect',
           '--out', str(out), '--all-cases', '--pilot-gate', str(gate_path), '--case-offset', str(BATCH_OFFSET),
           '--max-cases', str(BATCH_CASES), '--two-gpu-shard', '--dtype', 'float16', '--max-new-tokens', '2048', '--max-seconds', '{collector_seconds}', '--min-free-bytes', str(minimum_free), '--allow-download']
command.extend({selection_arg!r})
command.extend({input_args!r})
subprocess.run(command, cwd=root, env={{**os.environ, 'HF_HOME': '/tmp/aimo-hf'}}, check=True)
result = json.loads((out / 'collection-result.json').read_text(encoding='utf-8'))
assert result.get('status', 'completed') == 'completed' and result['completed'] + result['skipped'] == BATCH_CASES and result['errors'] == 0, result
print(json.dumps(result, indent=2))"""),
        ]
        output = (ROOT / "dist" / f"aimo-kaggle-balanced72-k5-batch-{args.batch_offset:04d}.ipynb") if selected_batch else PRODUCTION_OUT
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
