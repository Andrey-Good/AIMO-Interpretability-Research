"""Colab: last-layer residual of every token of the 209 originals for Qwen3.5-4B, Skywork-OR1-Math-7B and Olmo-3-7B-Think.
Run in a Colab cell after drive.mount + auth.authenticate_user():  %run /content/drive/MyDrive/aimo-lastlayer/extract_last.py
Several notebooks may run at once: each task is claimed in MyDrive/aimo-lastlayer/claims, finished tasks are skipped.

Output MyDrive/aimo-lastlayer/<model>/<task_id>.npz (uncompressed):
  final_bits uint16 [T, H]  last-layer residual (before the final norm) as bf16 bits, prompt + generated tokens
  token_ids int32 [T], origin uint8 [T] (0 prompt, 1 generated), special uint8 [T] (Molab only), meta (json string)
- Qwen (teammate collector, 512-token safetensors): reads only reference_final/input_ids/token_roles by byte range;
  accepted records = attempt-*-complete.json with COMPLETE_VERIFIED under the shared folders.
- Olmo / Skywork (own Molab run, 64-token npz, plan_molab.json): only branch additions are stored, so every chunk is
  downloaded whole, checked against its sha256, and the residual = input embedding + sum of all attention and MLP additions
  (summed in float32, rounded to bf16)."""
import random
import hashlib, io, json, os, sys, threading, time, traceback
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HOME = os.environ.get('LL_HOME', '/content/drive/MyDrive/aimo-lastlayer')
LOCAL = os.environ.get('LL_LOCAL', '/content/ll_local')
MODELS = os.environ.get('LL_MODELS', 'qwen,skywork,olmo').split(',')
THREADS = int(os.environ.get('LL_THREADS', 12))          # parallel chunk downloads inside one task
QWEN_ROOTS = ['1hAI8c6fHmSFAR8recDrs_nzxieKJsdid', '1a9L81p8-1OcVqF7Glr9FsJM_PgSa7WlV', '1tTwU3yeX6NzP0o6uZTafW5cnFxXOAtqd',
              '1kzwMbeEO6XR566ftAUKOlKhAWdqUieWf', '1UpWv321LkBPO-4LE8XVAKgB_4suuZE18', '1GiZKsaM43otqsWTVZXVSaLtaBY3IFjuc',
              '1Xu6-H21DnQlVNv6plG4Z1XHBFg6ih5Ms']
API = 'https://www.googleapis.com/drive/v3/files'
CLAIM_TTL = 3 * 3600
tls = threading.local()


def session():
    if not hasattr(tls, 's'):
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
        creds, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive.readonly'])
        tls.s = AuthorizedSession(creds)
    return tls.s


def fetch(fid, a=None, b=None):
    """file bytes, or bytes [a, b) of it"""
    hdr = {'Range': f'bytes={a}-{b - 1}'} if a is not None else {}
    err = ''
    for attempt in range(10):
        try:
            r = session().get(f'{API}/{fid}?alt=media&supportsAllDrives=true', headers=hdr, timeout=300)
            if r.status_code in (200, 206):
                return r.content[:b - a] if (a is not None and r.status_code == 200) else r.content
            err = f'HTTP {r.status_code} {r.text[:200]}'
        except Exception as e:
            err = repr(e)
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f'{fid}: {err}')


def list_children(fid):
    out, tok = [], None
    while True:
        p = dict(q=f"'{fid}' in parents and trashed=false", pageSize=1000, supportsAllDrives='true',
                 includeItemsFromAllDrives='true', fields='nextPageToken,files(id,name,mimeType,size)')
        if tok:
            p['pageToken'] = tok
        r = session().get(API, params=p, timeout=120); r.raise_for_status(); j = r.json()
        out += j['files']; tok = j.get('nextPageToken')
        if not tok:
            return out


# ---------------------------------------------------------------- helpers
WORKER = None


def worker_id():
    os.makedirs(LOCAL, exist_ok=True)
    p = os.path.join(LOCAL, 'worker_id')
    if not os.path.exists(p):
        open(p, 'w').write(hex(int(time.time() * 1000) % (1 << 32))[2:])
    return open(p).read().strip()


_last = [0.0]


def log(*a):
    line = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(LOCAL, 'log.txt'), 'a') as f:
        f.write(line + '\n')
    if time.time() - _last[0] > 60:
        _last[0] = time.time()
        try:
            os.system(f"cp {LOCAL}/log.txt '{HOME}/log-{WORKER}.txt'")
        except Exception:
            pass


def bits_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bits(x):
    """round to nearest even bf16"""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def save(model, task_id, arrays, meta):
    d = os.path.join(HOME, model); os.makedirs(d, exist_ok=True)
    loc = os.path.join(LOCAL, f'{model}__{task_id}.npz')
    np.savez(loc, meta=json.dumps(meta), **arrays)
    tmp = os.path.join(d, task_id + '.npz.tmp')
    os.system(f"cp '{loc}' '{tmp}' && mv '{tmp}' '{d}/{task_id}.npz'")
    os.remove(loc)
    if not os.path.exists(os.path.join(d, task_id + '.npz')):
        raise RuntimeError('copy to Drive failed')


def claim(model, task_id):
    """True if this worker may do the task (not finished, not claimed recently by another worker)"""
    if os.path.exists(os.path.join(HOME, model, task_id + '.npz')):
        return False
    cd = os.path.join(HOME, 'claims'); os.makedirs(cd, exist_ok=True)
    p = os.path.join(cd, f'{model}__{task_id}.json')
    if os.path.exists(p):
        try:
            c = json.load(open(p))
            if c['worker'] != WORKER and time.time() - c['time'] < CLAIM_TTL:
                return False
        except Exception:
            pass
    json.dump(dict(worker=WORKER, time=time.time()), open(p, 'w'))
    return True


# ---------------------------------------------------------------- Molab (Olmo, Skywork)
def molab_chunk(entry):
    fid, sha, size = entry
    for attempt in range(3):
        b = fetch(fid)
        if len(b) == size and hashlib.sha256(b).hexdigest() == sha:
            break
        log('  sha/size mismatch, retry', fid, len(b), size)
    else:
        raise RuntimeError(f'chunk {fid} failed sha256 check')
    z = np.load(io.BytesIO(b))
    h = bits_to_f32(z['input_embedding_bits'])
    h += bits_to_f32(z['attention_addition_bits']).sum(1)
    h += bits_to_f32(z['mlp_addition_bits']).sum(1)
    return dict(final_bits=f32_to_bits(h), token_ids=z['token_ids'].astype(np.int32), positions=z['positions'],
                origin=z['token_origin'].astype(np.uint8), special=z['special_token_mask'].astype(np.uint8)), len(b)


def do_molab(model, e, pool):
    t0 = time.time()
    parts = list(pool.map(molab_chunk, e['chunks']))
    nbytes = sum(p[1] for p in parts); parts = [p[0] for p in parts]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ('final_bits', 'token_ids', 'origin', 'special')}
    pos = np.concatenate([p['positions'] for p in parts])
    T = len(pos)
    assert T == e['tokens'] and np.array_equal(pos, np.arange(T)), (T, e['tokens'])
    assert int((out['origin'] == 0).sum()) == e['prompt_tokens'], (int((out['origin'] == 0).sum()), e['prompt_tokens'])
    f = bits_to_f32(out['final_bits'][:: max(1, T // 512)])
    assert np.isfinite(f).all()
    meta = {k: v for k, v in e.items() if k != 'chunks'}
    meta.update(n_chunks=len(e['chunks']), hidden=int(out['final_bits'].shape[1]), source='molab-sum-of-additions')
    save(model, e['task_id'], out, meta)
    return nbytes, time.time() - t0


# ---------------------------------------------------------------- Qwen (teammate collector)
def st_header(fid):
    head = fetch(fid, 0, 1 << 16)
    n = int.from_bytes(head[:8], 'little')
    if 8 + n > len(head):
        head = fetch(fid, 0, 8 + n)
    return json.loads(head[8:8 + n]), 8 + n


ST_DT = {'BF16': np.uint16, 'I64': np.int64, 'I32': np.int32, 'U8': np.uint8, 'I8': np.int8, 'F32': np.float32}


def st_tensor(fid, hdr, base, name):
    m = hdr[name]; a, b = m['data_offsets']
    return np.frombuffer(fetch(fid, base + a, base + b), ST_DT[m['dtype']]).reshape(m['shape'])


def qwen_shard(s):
    fid = s['receipt']['file_id']
    hdr, base = st_header(fid)
    ids = st_tensor(fid, hdr, base, 'input_ids'); roles = st_tensor(fid, hdr, base, 'token_roles')
    if 'reference_final' in hdr:
        fb = st_tensor(fid, hdr, base, 'reference_final'); src = 'reference_final'
        nb = fb.nbytes
    else:                                       # fallback: sum of updates, like Molab
        h = bits_to_f32(st_tensor(fid, hdr, base, 'residual_initial')).copy()
        L = sum(1 for k in hdr if k.startswith('attention_'))
        for l in range(L):
            h += bits_to_f32(st_tensor(fid, hdr, base, f'attention_{l:02d}'))
            h += bits_to_f32(st_tensor(fid, hdr, base, f'mlp_{l:02d}'))
        fb = f32_to_bits(h); src = 'sum-of-updates'; nb = int(s['receipt']['bytes'])
    assert fb.shape[0] == s['end'] - s['start'] == len(ids), (fb.shape, s['start'], s['end'], len(ids))
    return dict(final_bits=fb, token_ids=ids.astype(np.int32), origin=roles.astype(np.uint8)), src, nb


def qwen_plan():
    p = os.path.join(HOME, 'plan_qwen.json')
    if os.path.exists(p):
        return json.load(open(p))
    log('scanning Qwen folders')
    seen, stack, completes = set(), list(QWEN_ROOTS), []
    while stack:
        fid = stack.pop()
        if fid in seen:
            continue
        seen.add(fid)
        for f in list_children(fid):
            if f['mimeType'] == 'application/vnd.google-apps.folder':
                stack.append(f['id'])
            elif f['name'].startswith('attempt-') and f['name'].endswith('-complete.json'):
                completes.append(f['id'])
    log('folders', len(seen), 'attempt-complete files', len(completes))
    with ThreadPoolExecutor(16) as ex:
        comp = list(ex.map(lambda i: json.loads(fetch(i)), completes))
    acc = {}
    for c in comp:
        if c.get('status') != 'COMPLETE_VERIFIED':
            continue
        rid = c['record_receipt']['file_id']
        acc.setdefault(c['task_id'], {})[rid] = c['tokens']
    plan, dup = {}, {}
    for t, recs in sorted(acc.items()):
        if len(recs) > 1:
            dup[t] = recs
        rid = sorted(recs)[0]
        plan[t] = dict(record=rid, tokens=recs[rid])
    log('Qwen accepted tasks', len(plan), 'with several accepted records', len(dup), json.dumps(dup)[:500])
    json.dump(dict(tasks=plan, duplicates=dup), open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
    return dict(tasks=plan, duplicates=dup)


def do_qwen(task_id, e, pool):
    t0 = time.time()
    r = json.loads(fetch(e['record']))
    assert r['status'] == 'COMPLETE_VERIFIED' and r['task_id'] == task_id, (r['status'], r['task_id'])
    sh = sorted(r['shards'], key=lambda s: s['start'])
    assert sh[0]['start'] == 0 and all(a['end'] == b['start'] for a, b in zip(sh, sh[1:])) and sh[-1]['end'] == r['total_tokens']
    parts = list(pool.map(qwen_shard, sh))
    out = {k: np.concatenate([p[0][k] for p in parts]) for k in ('final_bits', 'token_ids', 'origin')}
    T = len(out['token_ids'])
    assert T == r['total_tokens'] == e['tokens'], (T, r['total_tokens'], e['tokens'])
    gen = r['generated_token_ids']
    assert np.array_equal(out['token_ids'][out['origin'] == 1], np.asarray(gen, np.int32)), 'generated ids differ from record'
    assert np.isfinite(bits_to_f32(out['final_bits'][:: max(1, T // 512)])).all()
    meta = dict(task_id=task_id, model_id=r.get('protocol', {}).get('model_id', 'Qwen/Qwen3.5-4B'), record=e['record'],
                tokens=T, prompt_tokens=r.get('prompt_length'), generated=len(gen), finish_reason=r.get('finish_reason'),
                generated_text=r.get('generated_text'), original_text=r.get('original_text'),
                family_id=r.get('task_metadata', {}).get('family_id'), split_group_id=r.get('task_metadata', {}).get('split_group_id'),
                hidden=int(out['final_bits'].shape[1]), source=sorted({p[1] for p in parts}), n_shards=len(sh))
    save('qwen', task_id, out, meta)
    return sum(p[2] for p in parts), time.time() - t0


# ---------------------------------------------------------------- main
def main():
    global WORKER
    WORKER = worker_id()
    os.makedirs(HOME, exist_ok=True)
    log('worker', WORKER, 'models', MODELS, 'threads', THREADS)
    jobs = []
    for m in MODELS:
        if m == 'qwen':
            q = qwen_plan()['tasks']
            jobs += [('qwen', t, e) for t, e in sorted(q.items(), key=lambda kv: -kv[1]['tokens'])]
        else:
            mp = json.load(open(os.path.join(HOME, 'plan_molab.json')))[m]
            mj = [(m, t, e) for t, e in sorted(mp.items(), key=lambda kv: -kv[1]['tokens'])]
            # Drive syncs claim files with a delay, so two notebooks walking the same order took the same task (28.10):
            # every worker walks the tasks in its own random order
            random.Random(WORKER).shuffle(mj); jobs += mj
    t_start = time.time(); tot_b = 0; n_ok = n_skip = 0; fails = []
    with ThreadPoolExecutor(THREADS) as pool:
        for k, (m, t, e) in enumerate(jobs):
            if not claim(m, t):
                n_skip += 1
                continue
            try:
                nb, sec = (do_qwen(t, e, pool) if m == 'qwen' else do_molab(m, e, pool))
                tot_b += nb; n_ok += 1
                log(f'{k + 1}/{len(jobs)} {m} {t} tokens {e["tokens"]} {nb / 1e9:.2f} GB {sec:.0f}s '
                    f'{nb / 1e6 / max(sec, 1e-3):.0f} MB/s | total {tot_b / 1e9:.0f} GB {tot_b / 1e6 / (time.time() - t_start):.0f} MB/s')
            except Exception as ex:
                fails.append((m, t, repr(ex)[:300])); log('FAILED', m, t, repr(ex)[:300]); traceback.print_exc()
    log('FINISHED worker', WORKER, 'done', n_ok, 'skipped', n_skip, 'failed', len(fails), json.dumps(fails)[:2000])
    os.system(f"cp {LOCAL}/log.txt '{HOME}/log-{WORKER}.txt'")


if not os.environ.get('LL_NO_MAIN'):
    main()
