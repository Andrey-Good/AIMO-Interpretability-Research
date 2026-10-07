"""Full-token local arrays, deterministic response windows and train-only scaling.

The initial study uses output_metrics[:, :3] (logZ, entropy and base logp of
the chosen token); fourth greedy-invariant column is excluded. Generated geometry is
audited for a later explicitly reviewed extension, not used in initial fits.
All generated tokens, including service/whitespace/EOS positions, are retained.
"""
from __future__ import annotations
from collections import Counter
import csv
import hashlib
import io
import json
import time
import h5py
import numpy as np
from research.token_windows__support import CACHE, SOURCE, cache_dir, digest, read, save, snapshot

def window_slices(n, width, max_windows=4):
    """Evenly cover answer using at most four nonoverlapping contiguous windows."""
    if n < 1 or max_windows < 1 or (width is not None and width < 1):
        raise ValueError('Invalid sequence/window length')
    if width is None or n <= width:
        return [(0, n)]
    count = min(max_windows, n // width)
    starts = np.rint(np.linspace(0, n - width, count)).astype(int)
    result = [(int(s), int(s + width)) for s in starts]
    assert len(set(result)) == count
    assert all(a[1] <= b[0] for a, b in zip(result, result[1:]))
    return result

def sequence(row, config):
    if config['name'] == 'length_metadata':
        m = read(cache_dir(row) / 'meta.json')
        return np.log1p([[m['prompt_tokens'], int(row['generated_tokens'])]]).astype(np.float32)
    x = np.load(cache_dir(row) / 'output.npy', mmap_mode='r')
    if x.shape != (int(row['generated_tokens']), 3):
        raise ValueError('Changed output token axis')
    return x

def windows(row, config):
    x = sequence(row, config)
    return [x[a:b] for a, b in window_slices(len(x), config['width'])]

def audit():
    if (CACHE / 'budget.json').exists():
        raise RuntimeError('Preparation cannot change after scientific budget anchor')
    began = time.monotonic()
    d = snapshot()
    current = list(csv.DictReader(io.StringIO((SOURCE / 'ready.csv').read_text(encoding='utf-8-sig'))))
    byid = {r['case_id']: r for r in current}
    receipts, generated, sparse = [], [], Counter()
    for i, row in enumerate(d['rows']):
        for k in ('family_id', 'historical_robust', 'h5_path', 'generated_tokens', 'sha256'):
            if byid.get(row['case_id'], {}).get(k) != row[k]:
                raise ValueError('Frozen cohort metadata changed: ' + k)
        path = (SOURCE / row['h5_path']).resolve()
        if not path.is_relative_to(SOURCE.resolve()) or digest(path) != row['sha256']:
            raise ValueError('Frozen whole-H5 SHA changed')
        directory = cache_dir(row)
        meta = read(directory / 'meta.json')
        if meta['source_sha256'] != row['sha256']:
            raise ValueError('Prior cache source mismatch')
        g = np.load(directory / 'generated.npy', mmap_mode='r')
        o = np.load(directory / 'output.npy', mmap_mode='r')
        n = int(row['generated_tokens'])
        if g.shape != (n, 468) or o.shape != (n, 3):
            raise ValueError('Full-token caches missing')
        with h5py.File(path, 'r') as h:
            text = str(h.attrs['manifest'])
            m = json.loads(text)
            payload = json.loads(h.attrs['payload'])
            if hashlib.sha256(text.encode()).hexdigest() != h.attrs['manifest_sha256']:
                raise ValueError('Manifest SHA')
            if (m['case_id'] != row['case_id'] or m['family_id'] != row['family_id']
                    or m['stop_reason'] != 'eos' or m['generated_tokens'] != n):
                raise ValueError('Manifest identity/stop reason')
            sums = {}
            for field in ('generated_geometry', 'output_metrics'):
                ds = h[field]
                shape = (n, 36, 13) if field == 'generated_geometry' else (n, 4)
                if ds.shape != shape or list(ds.shape) != payload[field]['shape'] or str(ds.dtype) != payload[field]['dtype']:
                    raise ValueError('Full-token source shape')
                sha = hashlib.sha256()
                for start in range(0, n, 256):
                    x = ds[start:start + 256]
                    if not np.isfinite(x).all():
                        raise ValueError('Nonfinite full-token payload')
                    sha.update(x.tobytes())
                    if field == 'generated_geometry':
                        expected = (np.sign(x) * np.log1p(np.abs(x.astype(np.float64)))).astype(np.float32).reshape(len(x), 468)
                        cached = g[start:start + len(x)]
                    else:
                        if np.any(x[:, 3] != 0):
                            raise ValueError('Greedy invariant changed')
                        expected, cached = x[:, :3], o[start:start + len(x)]
                    if not np.array_equal(expected, cached):
                        raise ValueError('Prior full-token cache does not equal current source')
                if sha.hexdigest() != payload[field]['sha256']:
                    raise ValueError('Full-token payload SHA')
                sums[field] = sha.hexdigest()
            sparse[int(h['sparse_positions'].shape[0])] += 1
            if h['anchors_h_fp16'].shape != (3, 36, 4096):
                raise ValueError('Unexpected anchor geometry')
            receipts.append(dict(case_id=row['case_id'], source_sha256=row['sha256'], payload_sha256=sums,
                output_sha256=digest(directory / 'output.npy'), geometry_sha256=digest(directory / 'generated.npy'),
                meta_sha256=digest(directory / 'meta.json')))
        generated.append(n)
        if (i + 1) % 40 == 0:
            print('Read-only full-token audit:', i + 1, '/426', flush=True)
    receipt = dict(status='prepared_zero_scientific_fits', cases=426, families=72,
        current_ready_cases=len(current), excluded_extra_cases=sorted(set(byid) - {r['case_id'] for r in d['rows']}),
        generated_tokens=sum(generated), generated_length_min=min(generated), generated_length_max=max(generated),
        length_quantiles=np.quantile(generated, [0, .25, .5, .75, 1]).tolist(),
        full_token_output=True, full_token_geometry=True, full_token_h=False, sparse_count_distribution=dict(sparse),
        cache_semantics='geometry=signed_log(raw geometry) block-major468; output=raw first3; all generated token positions',
        current_whole_h5_sha_verified=True, current_full_payload_sha_verified=True, every_cache_value_equals_current_payload=True,
        source_checks=receipts, seconds=time.monotonic() - began, scientific_fits=0)
    save(CACHE / 'preparation-receipt.json', receipt)
    return receipt

class Scale:
    """Each family, then case, then selected window, then token has equal mass."""
    def fit(self, rows, config):
        counts = Counter(r['family_id'] for r in rows)
        total = sum(1 / counts[r['family_id']] for r in rows)
        width = sequence(rows[0], config).shape[1]
        mean, second = np.zeros(width), np.zeros(width)
        for row in rows:
            ws = windows(row, config)
            weight = 1 / counts[row['family_id']] / total / len(ws)
            for x in ws:
                x = np.asarray(x, dtype=np.float64)
                mean += weight * x.mean(0)
                second += weight * (x * x).mean(0)
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(np.sqrt(np.maximum(second - mean * mean, 0)), 1e-6).astype(np.float32)
        self.fitted_families = sorted(counts)
        return self

    def transform(self, x):
        y = (np.asarray(x, dtype=np.float32) - self.mean) / self.std
        if not np.isfinite(y).all():
            raise ValueError('Nonfinite transformed input')
        return y
