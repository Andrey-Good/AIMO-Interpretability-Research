"""Colab, after extract_last.py: the same 256-d projection that DeepSeek's proj36 used, for each other model, so that only
~1/10 of the data has to be downloaded. No labels used.
Pass 1 - corpus mean/sd of every coordinate over generated tokens (per task, tokens with norm > 10x the task's median norm are
excluded, as in corpus_stats.py). Pass 2 - per task: z = (x - mu) / sd, proj = z @ randn(H, 256, seed 12345) / 16, float16;
keep = norm <= 10x median (as geom_lib keep36).
Output MyDrive/aimo-lastlayer/<model>-proj/<task_id>.npz: proj [n_gen, 256] f16, keep [n_gen] bool, ids [n_gen] int32 (generated
tokens only, in order), special [n_gen] uint8 (Molab only), meta (json of the extraction meta); <model>-proj/aux.npz: mu, sd, n_tokens.
Run in a Colab cell after drive.mount:
  import os; os.environ['LL_PROJ_MODELS'] = 'qwen'; exec(open('/content/drive/MyDrive/aimo-lastlayer/project_last.py').read())"""
import glob, json, os, time
import numpy as np
import torch

HOME = os.environ.get('LL_HOME', '/content/drive/MyDrive/aimo-lastlayer')
PROJ_MODELS = os.environ.get('LL_PROJ_MODELS', 'qwen').split(',')
LIMIT = int(os.environ.get('LL_PROJ_LIMIT', 0))           # >0: only the first N tasks (tests)
EXPECTED = {'qwen': 207, 'skywork': 209, 'olmo': 209}


def gen_states(path):
    z = np.load(path)
    g = z['origin'] == 1
    x = (z['final_bits'][g].astype(np.uint32) << 16).view(np.float32)
    sp = z['special'][g] if 'special' in z.files else None
    return x, z['token_ids'][g].astype(np.int32), sp, json.loads(str(z['meta']))


def run(model):
    src = os.path.join(HOME, model); out = os.path.join(HOME, model + '-proj'); os.makedirs(out, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(src, '*.npz')) if ' (' not in os.path.basename(f))   # Drive duplicates 'x (1).npz'
    if LIMIT:
        files = files[:LIMIT]
    elif len(files) < EXPECTED.get(model, 0):
        print(f'{model}: only {len(files)} of {EXPECTED[model]} tasks extracted - run again when extraction is complete')
        return
    t0 = time.time(); S1 = S2 = None; N = 0
    for k, f in enumerate(files):
        x, _, _, _ = gen_states(f)
        n = np.linalg.norm(x, axis=1); x = x[n <= 10 * np.median(n)].astype(np.float64)
        S1 = x.sum(0) if S1 is None else S1 + x.sum(0); S2 = (x ** 2).sum(0) if S2 is None else S2 + (x ** 2).sum(0); N += len(x)
        if k % 25 == 0:
            print(f'{model} stats {k + 1}/{len(files)} {time.time() - t0:.0f}s', flush=True)
    mu = S1 / N; sd = np.sqrt(np.clip(S2 / N - mu ** 2, 0, None))
    sdc = np.maximum(sd, 1e-4).astype(np.float32); mu32 = mu.astype(np.float32)
    H = len(mu)
    R = (torch.randn(H, 256, generator=torch.Generator().manual_seed(12345)) / 16).numpy()
    np.savez(os.path.join(out, 'aux.npz'), mu=mu32, sd=sd.astype(np.float32), n_tokens=N, hidden=H)
    print(f'{model}: hidden {H}, {N} tokens in stats, {time.time() - t0:.0f}s', flush=True)
    for k, f in enumerate(files):
        tid = os.path.basename(f)[:-4]; dst = os.path.join(out, tid + '.npz')
        if os.path.exists(dst):
            continue
        x, ids, sp, meta = gen_states(f)
        n = np.linalg.norm(x, axis=1)
        P = (((x - mu32) / sdc) @ R).astype(np.float16)
        arr = dict(proj=P, keep=n <= 10 * np.median(n), ids=ids, meta=json.dumps(meta))
        if sp is not None:
            arr['special'] = sp
        if os.path.isdir('/content'):          # Colab: write locally, then copy to Drive and rename (no half files on Drive)
            loc = f'/content/{model}_{tid}.npz'; np.savez(loc, **arr)
            os.system(f"cp '{loc}' '{dst}.tmp' && mv '{dst}.tmp' '{dst}' && rm '{loc}'")
        else:
            np.savez(dst + '.tmp.npz', **arr); os.replace(dst + '.tmp.npz', dst)
        if k % 25 == 0:
            print(f'{model} proj {k + 1}/{len(files)} {time.time() - t0:.0f}s', flush=True)
    print(f'{model}: DONE {len(files)} tasks -> {out}  {time.time() - t0:.0f}s', flush=True)


for m in PROJ_MODELS:
    run(m)
