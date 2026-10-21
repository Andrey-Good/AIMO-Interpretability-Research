"""Reader for the DeepSeek activation corpus published as Kaggle datasets urakovandrey/x7k-p01..p30.

See docs/X7K_ACTIVATIONS_RU.md for the layout. Only needs numpy.

    from scripts.x7k import Corpus
    c = Corpus(['/kaggle/input/x7k-p01', '/kaggle/input/x7k-p06'])   # folders with downloaded parts
    task = c.task(4)                       # by index i or by task_id
    x = c.layer(task, 'mlp', 20)           # [tokens, 4096] float32, MLP contribution of layer 20
    h = c.residual(task, 20)               # [tokens, 4096] float32, residual stream after layer 20

Download parts: `kaggle datasets download urakovandrey/x7k-p06 -p x7k-p06 --unzip`
or `kagglehub.dataset_download('urakovandrey/x7k-p06')`.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

N_LAYERS = 36
PARTS = [f'x7k-p{i:02d}' for i in range(1, 31)]


def bf16_to_f32(a):
    """safetensors 'numpy' framework cannot hold bfloat16; read raw uint16 bits and widen exactly."""
    return (a.astype(np.uint32) << 16).view(np.float32)


class Corpus:
    def __init__(self, folders):
        self.folders = [Path(f) for f in folders]
        index = next((f / 'index.json' for f in self.folders if (f / 'index.json').exists()), None)
        if index is None:
            raise FileNotFoundError('no index.json in the given folders')
        self.index = json.loads(index.read_text())
        self.by_id = {e['task_id']: e for e in self.index}
        self._where = {}
        for f in self.folders:
            for p in f.iterdir():
                self._where[p.name] = p

    def available(self):
        """Tasks whose record and all shards are present locally."""
        return [e for e in self.index if e['record'] in self._where and all(s['file'] in self._where for s in e['shards'])]

    def labelled(self):
        return [e for e in self.available() if e['labels']]

    def task(self, key):
        return self.index[key] if isinstance(key, int) else self.by_id[key]

    def record(self, task):
        return json.loads(self._where[task['record']].read_text())

    def _read(self, task, names, start=None, end=None):
        """Concatenate tensors over the task's shards, optionally only tokens [start, end)."""
        out = {n: [] for n in names}
        for s in task['shards']:
            if (start is not None and s['end'] <= start) or (end is not None and s['start'] >= end):
                continue
            lo = 0 if start is None else max(0, start - s['start'])
            hi = s['end'] - s['start'] if end is None else min(s['end'], end) - s['start']
            for n in names:
                out[n].append(_raw_slice(self._where[s['file']], n, lo, hi))
        return {n: np.concatenate(v) for n, v in out.items()}

    def tokens(self, task):
        r = self._read(task, ['input_ids', 'token_roles'])
        return r['input_ids'], r['token_roles']  # roles: 0 = prompt, 1 = generated

    def layer(self, task, kind, layer, start=None, end=None):
        """kind: 'attention' or 'mlp'. Contribution of that sub-block of `layer` (0..35) for every token."""
        return self._read(task, [f'{kind}_{layer:02d}'], start, end)[f'{kind}_{layer:02d}']

    def residual(self, task, layer, start=None, end=None):
        """Residual stream after layer `layer` (0-based; -1 = embeddings), rebuilt by the model's own bf16 additions."""
        names = ['residual_initial'] + [f'{k}_{l:02d}' for l in range(layer + 1) for k in ('attention', 'mlp')]
        r = self._read(task, names, start, end)
        h = r['residual_initial']
        for l in range(layer + 1):
            h = _bf16_add(h, r[f'attention_{l:02d}'])
            h = _bf16_add(h, r[f'mlp_{l:02d}'])
        return h

    def verify(self, task):
        """Check sha256 of every local shard of a task against index.json."""
        bad = []
        for s in task['shards']:
            h = hashlib.sha256()
            with open(self._where[s['file']], 'rb') as f:
                for b in iter(lambda: f.read(16 << 20), b''):
                    h.update(b)
            if h.hexdigest() != s['sha256']:
                bad.append(s['file'])
        return bad


_DTYPES = {'BF16': ('<u2', 2), 'I64': ('<i8', 8), 'F32': ('<f4', 4)}


def _raw_slice(path, name, lo, hi):
    """Read rows [lo, hi) of one tensor straight from the file (no full-file load)."""
    with open(path, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        meta = json.loads(f.read(n))[name]
        np_dtype, size = _DTYPES[meta['dtype']]
        shape, b0 = meta['shape'], meta['data_offsets'][0]
        row = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        f.seek(8 + n + b0 + lo * row * size)
        a = np.frombuffer(f.read((hi - lo) * row * size), dtype=np_dtype).reshape((hi - lo, *shape[1:]))
    return bf16_to_f32(a) if meta['dtype'] == 'BF16' else a


def _bf16_round(x):
    """Round float32 to the nearest bfloat16 (ties to even) and return it as float32."""
    b = x.astype(np.float32).view(np.uint32)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.view(np.float32)


def _bf16_add(a, b):
    return _bf16_round(a.astype(np.float32) + b.astype(np.float32))
