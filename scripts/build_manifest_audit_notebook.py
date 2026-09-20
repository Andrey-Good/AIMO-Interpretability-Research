"""Build a CPU-only Kaggle notebook that records closed-case stop reasons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    queue = json.loads(Path(args.queue).read_text(encoding="utf-8"))
    expected = queue["case_ids"]
    code = f'''import hashlib, json
from pathlib import Path
import h5py, numpy as np
EXPECTED = {expected!r}
roots = list(Path('/kaggle/input').rglob('cases'))
matches = {{}}
for root in roots:
    for path in root.glob('*.h5'):
        key = path.stem.replace('__', ':', 1)
        if key in EXPECTED:
            matches[key] = path
assert set(matches) == set(EXPECTED), {{'missing': sorted(set(EXPECTED)-set(matches)), 'roots': [str(x) for x in roots]}}
records = []
for case_id in EXPECTED:
    path = matches[case_id]
    with h5py.File(path, 'r') as h5:
        manifest = json.loads(h5.attrs['manifest'])
        canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        assert h5.attrs['manifest_sha256'] == hashlib.sha256(canonical.encode()).hexdigest(), path.name
        payload = json.loads(h5.attrs['payload'])
        assert set(payload) == set(h5.keys()), path.name
        nonfinite = 0
        for name, spec in payload.items():
            ds = h5[name]
            assert list(ds.shape) == spec['shape'] and str(ds.dtype) == spec['dtype'], (path.name, name)
            digest = hashlib.sha256(ds[...].tobytes()).hexdigest()
            assert digest == spec['sha256'], (path.name, name)
            if np.issubdtype(ds.dtype, np.floating):
                nonfinite += int((~np.isfinite(ds[...])).sum())
        assert nonfinite == 0, (path.name, nonfinite)
        assert manifest['case_id'] == case_id
        records.append({{'case_id': case_id, 'generated_tokens': manifest['generated_tokens'],
                        'stop_reason': manifest['stop_reason'], 'max_new_tokens': manifest['max_new_tokens']}})
summary = {{'schema': 1, 'expected_count': len(EXPECTED), 'closed_count': len(records), 'records': records,
           'stop_reason_counts': {{key: sum(x['stop_reason'] == key for x in records) for key in sorted({{x['stop_reason'] for x in records}})}}}}
Path('/kaggle/working/manifest-audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
'''
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Closed manifest audit\n", "CPU-only, private input; report contains IDs and stop metadata only.\n"]}, cell(code)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == '__main__':
    main()
