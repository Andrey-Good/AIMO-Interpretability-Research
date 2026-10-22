"""Extract top20 ids/logits + input_ids + token_roles per task from Drive shards (range reads). Usage: extract.py OUT [all]"""
import json, os, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1]; ALL = len(sys.argv) > 2
NAMES = ['top20_token_ids', 'top20_logits', 'input_ids', 'token_roles']
DT = {'BF16': '<u2', 'I64': '<i8', 'F32': '<f4'}
p = json.load(open(r'G:/My Drive/x7k/plan.json'))
loc = lambda s: s.replace('/content/drive/.shortcut-targets-by-id', 'G:/.shortcut-targets-by-id')

def read_shard(path):
    for attempt in range(5):
        try:
            out = {}
            with open(path, 'rb') as f:
                n = int.from_bytes(f.read(8), 'little'); hdr = json.loads(f.read(n))
                for name in NAMES:
                    m = hdr[name]; a, b = m['data_offsets']
                    f.seek(8 + n + a); out[name] = np.frombuffer(f.read(b - a), DT[m['dtype']]).reshape(m['shape'])
            return out
        except OSError:
            time.sleep(2 + 3 * attempt)
    raise

def do_task(e):
    dst = os.path.join(OUT, f"t{e['i']:03d}.npz")
    if os.path.exists(dst):
        return
    t = p['tasks'][e['task_id']]
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(lambda s: read_shard(loc(s['src'])), t['shards']))
    d = {k: np.concatenate([x[k] for x in parts]) for k in NAMES}
    rec = json.load(open(loc(t['record']), encoding='utf-8'))
    meta = dict(i=e['i'], task_id=e['task_id'], labels=e['labels'], tokens=e['tokens'],
                group=rec.get('task_metadata', {}).get('split_group_id'), prompt_length=rec.get('prompt_length'),
                generated_text=rec.get('generated_text'), original_text=rec.get('original_text'))
    np.savez_compressed(dst + '.tmp.npz', meta=json.dumps(meta), **d)
    os.replace(dst + '.tmp.npz', dst)

todo = [e for e in p['index'] if ALL or e['labels']]
todo.sort(key=lambda e: (not e['labels'], e['tokens']))
t0 = time.time()
with ThreadPoolExecutor(3) as ex:
    for k, _ in enumerate(ex.map(do_task, todo), 1):
        print(f'{k}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
