"""Colab: same output as extract_logits.py but reads only the needed byte ranges via Drive API (fast).
Needs google.colab.auth.authenticate_user() first. Skips tasks already present in MyDrive/x7k/logits."""
import json, os, time, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import google.auth
from google.auth.transport.requests import AuthorizedSession

B = '/content/drive/MyDrive/x7k'
OUT = B + '/logits'; LOCAL = '/content/x7k_logits'
os.makedirs(OUT, exist_ok=True); os.makedirs(LOCAL, exist_ok=True)
NAMES = ['top20_token_ids', 'top20_logits', 'input_ids', 'token_roles']
DT = {'BF16': '<u2', 'I64': '<i8', 'F32': '<f4'}
p = json.load(open(B + '/plan.json'))
todo = set(json.load(open(B + '/logits_todo.json')))
creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive.readonly'])
tls = threading.local()

def sess():
    if not hasattr(tls, 's'):
        tls.s = AuthorizedSession(creds)
    return tls.s

def rng(fid, a, b):  # bytes [a, b)
    for attempt in range(8):
        try:
            r = sess().get(f'https://www.googleapis.com/drive/v3/files/{fid}?alt=media&supportsAllDrives=true',
                           headers={'Range': f'bytes={a}-{b - 1}'}, timeout=120)
            if r.status_code in (200, 206):
                return r.content[:b - a] if r.status_code == 200 else r.content
            err = f'HTTP {r.status_code} {r.text[:200]}'
        except Exception as e:
            err = repr(e)
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(err)

def read_shard(path):
    fid = os.getxattr(path, 'user.drive.id').decode()
    head = rng(fid, 0, 65536)
    n = int.from_bytes(head[:8], 'little')
    if 8 + n > len(head):
        head = rng(fid, 0, 8 + n)
    hdr = json.loads(head[8:8 + n])
    out = {}
    for name in NAMES:
        m = hdr[name]; a, b = m['data_offsets']
        out[name] = np.frombuffer(rng(fid, 8 + n + a, 8 + n + b), DT[m['dtype']]).reshape(m['shape'])
    return out

def do_task(e):
    name = f"t{e['i']:03d}.npz"
    if os.path.exists(f'{OUT}/{name}'):
        return 'exists'
    t = p['tasks'][e['task_id']]
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(lambda s: read_shard(s['src']), t['shards']))
    d = {k: np.concatenate([x[k] for x in parts]) for k in NAMES}
    rec = json.load(open(t['record'], encoding='utf-8'))
    meta = dict(i=e['i'], task_id=e['task_id'], labels=e['labels'], tokens=e['tokens'],
                group=rec.get('task_metadata', {}).get('split_group_id'), prompt_length=rec.get('prompt_length'),
                generated_text=rec.get('generated_text'), original_text=rec.get('original_text'))
    assert len(d['input_ids']) == e['tokens'], (name, len(d['input_ids']), e['tokens'])
    np.savez_compressed(f'{LOCAL}/{name}', meta=json.dumps(meta), **d)
    os.system(f'cp {LOCAL}/{name} {OUT}/{name}.api.tmp && mv {OUT}/{name}.api.tmp {OUT}/{name}')
    return 'ok'

items = [e for e in p['index'] if e['task_id'] in todo]
items.sort(key=lambda e: -len(e['shards']))  # big tasks first: the FUSE extractor goes in index order
t0 = time.time(); done = 0
with ThreadPoolExecutor(4) as ex:
    for e, r in zip(items, ex.map(do_task, items)):
        done += 1
        print(f'{done}/{len(items)} t{e["i"]:03d} {r} {time.time()-t0:.0f}s', flush=True)
print('FINISHED', len([f for f in os.listdir(OUT) if f.endswith('.npz')]), 'files in', OUT)
