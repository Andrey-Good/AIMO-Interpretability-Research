"""Features of new tasks from their traces: the training pipeline of the tables (lastlayer/run_model.sh, run_wave1.sh) replayed on a
temporary folder, with the corpus-level references fixed from the training corpus (corpus/<net>/, made by corpus41.py).

A trace: dict(task_id, problem, ids [T] all tokens, origin [T] 0 prompt / 1 generated, bits [T, H] uint16 = bf16 bits of the output of
the last decoder block (before the final norm) of every token, generated_text).
  states/<id>.npz   as extract_last.py     proj/<id>.npz  as project_last.py (corpus mean / sd, randn(H, 256, seed 12345) / 16)
  logits/tNNN.npz   as logits_last.py (logits = the model's final norm and head applied to the states; top 20, entropy, log p next)
  geom/gNNN.npz     as to_geom.py           tables/*.csv   the feature scripts in the order of run_wave1.sh, plus extra19 and text32
DeepSeek: main_model.inputs (R8 without operators at offsets 0..7, moment) on its g npz.
The feature scripts run as they are (featcode/, copies of experiments/geometry/code); the three corpus-level steps read the training
reference through AIMO_CALIB_JSON (build_table), AIMO_SLOW_AXES (feats10) and AIMO_KM_CENTERS (graph14)."""
import csv, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FEAT = os.path.join(HERE, "featcode")
BAD = ("", "nan", "None", "inf", "-inf")
# table -> (script, arguments); G geom, T logits, O tables, S states, P proj
SCRIPTS = {
    "f209_real.csv": ("build_table.py", ["{G}", "{O}/f209", "--workers", "{J}", "--shuffle-seeds", "0"]),
    "f04.csv": ("new_feats04.py", ["{G}", "{O}/f04.csv"]), "f05.csv": ("shape05.py", ["{G}", "{O}/f05"]),
    "f07.csv": ("text_units07.py", ["{G}", "{O}/f07.csv"]), "f08.csv": ("feats08.py", ["{G}", "{T}", "{O}/f08.csv"]),
    "f10.csv": ("feats10.py", ["{G}", "{T}", "{O}/f10.csv", "{O}/axes10.json"]), "f12.csv": ("junk12.py", ["{G}", "{O}/f12.csv"]),
    "f12b.csv": ("mathop12.py", ["{G}", "{O}/f12b.csv"]), "f13.csv": ("answer13.py", ["{G}", "{T}", "{O}/f13.csv"]),
    "f14_L36.csv": ("clusters14.py", ["{G}", "{O}/f13.csv", "{O}/f14_L36.csv", "36", "2", "0", "p8,p32,p256,st"]),
    "f14_sent.csv": ("clusters14.py", ["{G}", "{O}/f13.csv", "{O}/f14_sent.csv", "36", "2", "0", "sent"]),
    "f14_static.csv": ("static14.py", ["{G}", "{O}/f14_static.csv"]),
    "f14_graph.csv": ("graph14.py", ["{G}", "{O}/f13.csv", "{O}/f14_graph.csv", "{O}/modes12.json"]),
    "f16.csv": ("split16.py", ["{G}", "{O}/f16.csv"]), "f16_noop.csv": ("noopwidth16.py", ["{G}", "{O}/f16_noop.csv"]),
    "fx_R.csv": ("extra19.py", ["{G}", "{S}", "{T}", "{P}", "{O}/gold.json", "{O}"]),
}
SCRIPTS["fx_logits.csv"] = SCRIPTS["fx_text.csv"] = SCRIPTS["fx_R.csv"]
AFTER_F13 = ("f14_L36.csv", "f14_sent.csv", "f14_graph.csv")
TEXT = r'''
import sys, json, glob, os, numpy as np
sys.path.insert(0, sys.argv[1]); import text32 as X
rows = []
for r in json.load(open(sys.argv[2])):
    m = json.loads(str(np.load(os.path.join(sys.argv[3], "t%03d.npz" % r["i"]), allow_pickle=True)["meta"]))
    f = {"task_id": r["task_id"]}; f.update(X.problem_feats(m["original_text"])); f.update(X.answer_feats(m["generated_text"])); rows.append(f)
json.dump(rows, open(sys.argv[4], "w"))
'''
DEEPSEEK = r'''
import sys, json, os, numpy as np
sys.path.insert(0, sys.argv[1]); import main_model as MM
out = {}
for r in json.load(open(sys.argv[2])):
    m = json.loads(str(np.load(os.path.join(sys.argv[3], "t%03d.npz" % r["i"]), allow_pickle=True)["meta"]))
    out[r["task_id"]] = MM.inputs(os.path.join(sys.argv[4], "g%03d.npz" % r["i"]), m["generated_text"]).tolist()
json.dump(out, open(sys.argv[5], "w"))
'''


def bits_to_f32(b):
    return (np.asarray(b).astype(np.uint32) << 16).view(np.float32)


def write_inputs(net, traces, work, corpus, tok_json, logits_fn, start, device, indices=None, deadline=None):
    """the per-task files of the training corpus for the traces -> index (TimeoutError past the deadline)"""
    import torch
    sys.path.insert(0, FEAT); import to_geom
    to_geom.DEV = device
    S, P, T, G = (os.path.join(work, d) for d in ("states", "proj", "logits", "geom"))
    for d in (S, P, T, G):
        os.makedirs(d, exist_ok=True)
    a = np.load(os.path.join(corpus, "stats.npz")); mu32 = a["mu"].astype(np.float32); sdc = np.maximum(a["sd"], 1e-4).astype(np.float32)
    np.savez(os.path.join(P, "aux.npz"), mu=mu32, sd=a["sd"].astype(np.float32))
    R = (torch.randn(len(mu32), 256, generator=torch.Generator().manual_seed(12345)) / 16).numpy()
    aux_t = (torch.from_numpy(mu32).float().to(device), torch.from_numpy(sdc).float().to(device))
    blank, boxed, think_end = to_geom.vocab_sets(tok_json)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_json); index = []
    for k, tr in enumerate(traces):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("feature inputs: %d of %d traces written by the deadline" % (k, len(traces)))
        i = start + k if indices is None else indices[k]; tid = tr["task_id"]; index.append({"i": i, "task_id": tid})
        ids = np.asarray(tr["ids"], np.int32); origin = np.asarray(tr["origin"], np.uint8); bits = np.asarray(tr["bits"], np.uint16)
        meta = dict(task_id=tid, generated_text=tr["generated_text"], original_text=tr["problem"])
        np.savez(os.path.join(S, tid + ".npz"), final_bits=bits, token_ids=ids, origin=origin, meta=json.dumps(meta))
        g = origin == 1; x = bits_to_f32(bits[g]); n = np.linalg.norm(x, axis=1)
        np.savez(os.path.join(P, tid + ".npz"), proj=(((x - mu32) / sdc) @ R).astype(np.float16), keep=n <= 10 * np.median(n),
                 ids=ids[g], meta=json.dumps(meta))
        write_logits(os.path.join(T, "t%03d.npz" % i), i, tid, ids, origin, bits, logits_fn, tr, device)
        gz = to_geom.one(os.path.join(S, tid + ".npz"), os.path.join(P, tid + ".npz"), aux_t, blank, boxed, think_end, i, T, tk)
        np.savez(os.path.join(G, "g%03d.npz" % i), **gz)
    json.dump(index, open(os.path.join(G, "index.json"), "w"))
    return index


def write_logits(dst, i, tid, ids, origin, bits, logits_fn, tr, device):
    """as logits_last.run: logits[t] belongs to token t + 1"""
    import torch
    Tn = len(ids); top_i = np.zeros((Tn, 20), np.int64); top_l = np.zeros((Tn, 20), np.uint16); ent = np.zeros(Tn, np.float16)
    lpn = np.full(Tn, np.nan, np.float16); nxt = torch.from_numpy(np.r_[ids[1:], 0].astype(np.int64)).to(device)
    h = torch.from_numpy(bits_to_f32(bits))
    for a in range(0, Tn, 512):
        sl = slice(a, min(a + 512, Tn)); lg = logits_fn(h[sl].to(device))
        v, ix = lg.topk(20, 1); top_i[sl] = ix.cpu().numpy(); top_l[sl] = (v.float().cpu().numpy().view(np.uint32) >> 16).astype(np.uint16)
        lp = torch.log_softmax(lg, 1); ent[sl] = (-(lp.exp() * lp).sum(1)).cpu().numpy()
        lpn[sl] = lp.gather(1, nxt[sl].unsqueeze(1)).squeeze(1).cpu().numpy()
    lpn[-1] = np.nan
    m = dict(i=int(i), task_id=tid, labels=[], tokens=int(Tn), group="", prompt_length=int((origin == 0).sum()),
             generated_text=tr["generated_text"], original_text=tr["problem"])
    np.savez(dst, top20_token_ids=top_i, top20_logits=top_l, input_ids=ids.astype(np.int64), token_roles=origin.astype(np.int64),
             ent_full=ent, logp_next=lpn, meta=json.dumps(m))


def env_for(net, work, corpus, tok_json, jobs):
    e = dict(os.environ, AIMO_INDEX=os.path.join(work, "geom", "index.json"), AIMO_TOK_JSON=tok_json, AIMO_LAYERS="36",
             JOBS=str(jobs), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8",
             AIMO_CALIB_JSON=os.path.join(corpus, "calib.json"), AIMO_SLOW_AXES=os.path.join(corpus, "axes.npz"),
             AIMO_KM_CENTERS=os.path.join(corpus, "km.npz"))
    if net != "deepseek":
        e.update(AIMO_T6=os.path.join(corpus, "types6.npy"), AIMO_FINAL_FALLBACK="1")
    else:
        e.pop("AIMO_FINAL_FALLBACK", None)
        e["AIMO_T6"] = os.path.join(corpus, "types6.npy")
    return e


def run_scripts(tables, work, env, jobs, deadline, log):
    """the scripts that write the needed tables (answer13 first when its moments are needed), several at once"""
    D = dict(G=os.path.join(work, "geom"), T=os.path.join(work, "logits"), O=os.path.join(work, "tables"), S=os.path.join(work, "states"),
             P=os.path.join(work, "proj"), J=str(jobs))
    os.makedirs(D["O"], exist_ok=True); json.dump({"answers": []}, open(os.path.join(D["O"], "gold.json"), "w"))
    want = set(tables)
    if want & set(AFTER_F13):
        want.add("f13.csv")
    stages = [[t for t in sorted(want) if t not in AFTER_F13], [t for t in sorted(want) if t in AFTER_F13]]
    done = set()
    for stage in stages:
        procs = []
        for t in stage:
            sc, args = SCRIPTS[t]
            if (sc, tuple(args)) in done:
                continue
            done.add((sc, tuple(args)))
            cmd = [sys.executable, os.path.join(FEAT, sc)] + [x.format(**D) for x in args]
            procs.append((sc, subprocess.Popen(cmd, env=env, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                               encoding="utf-8", errors="replace")))
        for sc, p in procs:
            try:
                _, err = p.communicate(timeout=max(1.0, deadline - time.monotonic()))
                if p.returncode:
                    log(script=sc, failed=True, error=err.strip().splitlines()[-1][:200] if err.strip() else "")
            except subprocess.TimeoutExpired:
                p.kill(); log(script=sc, failed=True, error="time")
    return D["O"]


def read_tables(odir, where, ids):
    raw = {}
    for c, t in where.items():
        f = os.path.join(odir, t); v = np.full(len(ids), np.nan)
        if os.path.exists(f):
            rows = {r["task_id"]: r for r in csv.DictReader(open(f, encoding="utf-8"))}
            v = np.array([float(rows[i][c]) if i in rows and c in rows[i] and rows[i][c] not in BAD else np.nan for i in ids])
        raw[c] = v
    return raw


def features(net, traces, columns, corpus, tok_json, logits_fn, work, start=0, jobs=8, device="cuda", deadline=None, log=print, indices=None):
    """traces -> {raw column: values over the traces}; indices: the file numbers (the seeds of the surrogates), default start, start+1..."""
    deadline = deadline or time.monotonic() + 1e9
    ids = [tr["task_id"] for tr in traces]; env = env_for(net, work, corpus, tok_json, jobs)
    write_inputs(net, traces, work, corpus, tok_json, logits_fn, start, device, indices, deadline)
    if net == "deepseek":
        out = os.path.join(work, "deepseek.json")
        try:
            r = subprocess.run([sys.executable, "-c", DEEPSEEK, FEAT, os.path.join(work, "geom", "index.json"), os.path.join(work, "logits"),
                                os.path.join(work, "geom"), out], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            log(script="main_model.inputs", failed=True, error="time")
            return {c: np.full(len(ids), np.nan) for c in columns}
        if r.returncode:
            log(script="main_model.inputs", failed=True, error=r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else "")
            return {c: np.full(len(ids), np.nan) for c in columns}
        X = json.load(open(out)); names = ["R8_noop_off%d" % s for s in range(8)] + ["moment"]
        return {c: np.array([X[i][names.index(c)] if X[i][names.index(c)] is not None else np.nan for i in ids], float) for c in columns}
    where = json.load(open(os.path.join(corpus, "columns.json")))
    where = {c: t for c, t in where.items() if c in columns}
    odir = run_scripts(sorted(set(where.values())), work, env, jobs, deadline, log)
    raw = read_tables(odir, where, ids)
    tcols = [c for c in columns if c.startswith("T: ")]
    if tcols:
        out = os.path.join(work, "text.json")
        try:
            r = subprocess.run([sys.executable, "-c", TEXT, FEAT, os.path.join(work, "geom", "index.json"), os.path.join(work, "logits"), out],
                               env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=max(1.0, deadline - time.monotonic()))
            rows = {x["task_id"]: x for x in json.load(open(out))} if r.returncode == 0 else {}
        except subprocess.TimeoutExpired:
            log(script="text32", failed=True, error="time"); rows = {}
        for c in tcols:
            raw[c] = np.array([float(rows[i][c[3:]]) if i in rows and rows[i].get(c[3:]) is not None else np.nan for i in ids])
    return raw
