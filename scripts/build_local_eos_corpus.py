"""Build a private, directly readable EOS corpus from local closed HDF5 files.

Run again as more Kaggle outputs are downloaded. Raw data stay under ignored
data/; this script never treats a partial or time-censored case as complete.
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = Path('C:/Dev/AIMO-kaggle-collection')
LONG = Path('C:/Dev/AIMO-long-traces')
sys.path.insert(0, str(LONG / 'experiments/long-retry-32768-20260920-q04/artifacts/context-retry-payload'))
from research._activation_store import completed_manifest as _completed_manifest  # noqa: E402


def completed_manifest(path):
    """Verify closed payloads and finite floats, including encoded FP16/BF16."""
    import h5py
    import numpy as np
    manifest = _completed_manifest(path)
    with h5py.File(path, 'r') as h5:
        for name, dataset in h5.items():
            array = dataset[...]
            if array.dtype.kind in 'fc' and not np.isfinite(array).all():
                raise ValueError(f'Nonfinite dataset: {name}')
            if array.dtype.kind == 'u' and array.dtype.itemsize == 2 and name.endswith(('_h_fp16', '_h_bf16')):
                mask = 0x7F80 if 'bf16' in manifest.get('state_encoding', '').lower() else 0x7C00
                if np.any((array & mask) == mask):
                    raise ValueError(f'Nonfinite encoded state: {name}')
    return manifest


def canonical_case_ids():
    coverage = json.loads((LONG / 'experiments/long-retry-32768-20260920-q04/artifacts/remainingcoverage.json').read_text())
    return set(coverage['canonical_universe']['ids_in_selection_order'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, action='append', required=True,
                    help='Directory containing closed *.h5 files (recursive); repeatable')
    ap.add_argument('--out', type=Path, default=ROOT / 'data/eos-corpus')
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    h5dir = out / 'cases'
    h5dir.mkdir(exist_ok=True)

    b = LONG / 'experiments/long-retry-32768-20260920-q04/artifacts'
    coverage = json.loads((b / 'remainingcoverage.json').read_text())
    accepted = {x['case_id'] for x in coverage['records'] if x['coverage'] == 'valid_eos'}
    canonical = set(coverage['canonical_universe']['ids_in_selection_order'])
    # Keep prior accepted rows and admit newly closed EOS only after local audit.
    previous_rows = {}
    if (out / 'index.csv').exists():
        with (out / 'index.csv').open(encoding='utf-8-sig', newline='') as f:
            previous_rows = {row['case_id']: row for row in csv.DictReader(f)}
            accepted.update(previous_rows)
    for source in args.source:
        for path in source.rglob('*.h5'):
            try:
                m = completed_manifest(path)
            except (OSError, ValueError, KeyError):
                continue
            if m.get('case_id') in canonical and m.get('stop_reason') == 'eos':
                accepted.add(m['case_id'])
    if not accepted <= canonical:
        raise ValueError('Accepted case outside canonical universe')
    manifest = json.loads((COLLECTION / 'data/balanced72-k5-20260914/selection-manifest.local.json').read_text())
    positives = set(manifest['historic_labels_local_only']['true_family_ids'])
    originals = {x['family_id']: x['original_problem'] for x in
                 json.loads((COLLECTION / 'data/balanced72-k5-20260914/collection_original_tasks.json').read_text())['tasks']}
    variants = {x['family_id']: {v['variant_id']: v['problem'] for v in x['variants']} for x in
                json.loads((COLLECTION / 'data/balanced72-k5-20260914/variations_tasks.json').read_text())['tasks']}
    rows = {}
    for cid in coverage['canonical_universe']['ids_in_selection_order']:
        if cid not in accepted:
            continue
        family, variant = cid.split(':')
        rows[cid] = dict(case_id=cid, family_id=family, variant_id=variant,
                         problem=originals[family] if variant == 'original' else variants[family][variant],
                         historical_robust=family in positives, h5_path='', generated_tokens='',
                         decoded_output='', source_h5='', sha256='')
        if cid in previous_rows:
            for key in ('problem', 'historical_robust', 'family_id', 'variant_id'):
                rows[cid][key] = previous_rows[cid][key]
    assert len(rows) == len(accepted)

    for source in args.source:
        for path in source.rglob('*.h5'):
            if path.name.endswith('.partial.h5'):
                continue
            try:
                m = completed_manifest(path)  # manifest and every dataset checksum
            except (OSError, ValueError, KeyError):
                continue
            cid = m.get('case_id')
            if cid not in rows or m.get('stop_reason') != 'eos':
                continue
            target = h5dir / (cid.replace(':', '__') + '.h5')
            if target.exists():
                old = completed_manifest(target)
                if old['stop_reason'] != 'eos' or old['case_id'] != cid:
                    raise ValueError(f'Unexpected existing archive: {target}')
                m = old
            else:
                shutil.copy2(path, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            row = rows[cid]
            row.update(h5_path='cases/' + target.name,
                       generated_tokens=m['generated_tokens'],
                       decoded_output=m.get('decoded_output', ''),
                       source_h5=str(path), sha256=digest)

    # Rebuild the index from a previous run even if source downloads moved.
    for cid, row in rows.items():
        if row['h5_path']:
            continue
        target = h5dir / (cid.replace(':', '__') + '.h5')
        if not target.exists():
            continue
        m = completed_manifest(target)
        if m['case_id'] != cid or m['stop_reason'] != 'eos':
            raise ValueError(f'Invalid stored archive: {target}')
        row.update(h5_path='cases/' + target.name,
                   generated_tokens=m['generated_tokens'],
                   decoded_output=m.get('decoded_output', ''),
                   source_h5='locally stored',
                   sha256=hashlib.sha256(target.read_bytes()).hexdigest())

    fields = list(next(iter(rows.values())))
    for filename, selection in [('index.csv', rows.values()),
                                ('ready.csv', (x for x in rows.values() if x['h5_path']))]:
        with (out / filename).open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selection)
    status = {'accepted_eos': len(rows), 'local_archives': sum(bool(x['h5_path']) for x in rows.values()),
              'missing_archives': [cid for cid, x in rows.items() if not x['h5_path']],
              'historical_labels_note': 'Historical family labels; keep families together in train/test splits.'}
    (out / 'status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf8')
    (out / 'README.md').write_text('''# Корпус завершённых ответов AIMO (приватный)

`index.csv` содержит принятые EOS с текстами и историческими семейными метками.
`ready.csv` содержит случаи с локально доступными полным ответом и H5.
`status.json` показывает число и ID пока не скачанных H5.
Пустой `h5_path` означает отсутствие локального архива. Непустой путь ведёт
к готовому файлу в `cases/`; `decoded_output` содержит полный текст ответа.

Пример работы прямо из этой папки:

```python
import csv
from pathlib import Path
import h5py

root = Path.cwd()
with (root / 'ready.csv').open(encoding='utf-8-sig', newline='') as f:
    row = next(csv.DictReader(f))
print(row['case_id'], row['problem'], row['decoded_output'])
with h5py.File(root / row['h5_path'], 'r') as h5:
    print(list(h5.keys()))
```

Все версии одного `family_id` держите в одной части при разделении выборки.
Сырые H5 и метки нельзя публиковать или добавлять в Git.
''', encoding='utf8')
    print(f"Verified local EOS archives: {status['local_archives']}/{len(rows)}; {len(status['missing_archives'])} pending download")


if __name__ == '__main__':
    main()
