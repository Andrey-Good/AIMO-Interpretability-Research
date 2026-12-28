"""Exp 46: the training corpus cut to the first K generated tokens, in the layout the server pipeline (solutions/geometry-final/
featpipe.py) builds for a new trace, then every feature table of that pipeline on the cut corpus, with the corpus references
(stats, calib, slow axes, k-means centres) fitted on the cut corpus itself.
Cut: prompt + first K generated tokens (shorter traces whole). Per network and K -> $AIMO_DATA/prefix46/<net>-k<K>/
  states/ proj/ logits/ geom/ tables/ corpus/{stats.npz, calib.json, axes.npz, km.npz, types6.npy}
Olmo / Qwen / Skywork: from the saved last-layer states (lastlayer/<net>/), the full-vocabulary logit files sliced (logits of token t
depend only on its state), proj with the cut-corpus mean / sd, geom by featcode/to_geom.one on the CPU.
DeepSeek: no last-layer states on disk; the x7k-geom files are sliced (proj36, keep36 recomputed from the stored layer-36 norm,
whole steps only - the step cut by K is dropped -, spectra windows that fit, ans36_* only for traces that end within K);
no extra19 (needs states and entropies), the rest of the scripts as for the others.
usage: prep46.py <net> <K[,K...]> [workers]"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, glob, time, shutil, subprocess
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FEAT = os.path.join(ROOT, "solutions", "geometry-final", "featcode")
sys.path.insert(0, HERE)
import corpus41 as C41
B = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer"); OUT = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "prefix46")
DS_G = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom"); DS_T = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20"); DS_IDX = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json")


def b2f(b):
    return (np.asarray(b).astype(np.uint32) << 16).view(np.float32)


def index_of(net):
    return json.load(open(DS_IDX if net == "deepseek" else os.path.join(B, net + "-geom", "index.json")))


def stats_one(a):
    net, tid, Ks = a
    s = np.load(os.path.join(B, net, tid + ".npz")); o = s["origin"]; gen = np.flatnonzero(o == 1)
    x = b2f(s["final_bits"][gen]); out = []
    for K in Ks:
        xk = x[:K]; n = np.linalg.norm(xk, axis=1); k = n <= 10 * np.median(n); xx = xk[k].astype(np.float64)
        out.append((xx.sum(0), (xx * xx).sum(0), int(k.sum())))
    return out


def cut_text(tk, gid):
    """the generated text of a cut trace (as the stored texts: decode without skipping special tokens)"""
    return tk.decode([int(t) for t in gid], skip_special_tokens=False)


def fix_meta(a):
    """repair of the first run (the cut traces kept the whole text): rewrite the text of the meta of the t / states / proj files"""
    net, i, tid, K, R = a
    tp = os.path.join(R, "logits", "t%03d.npz" % i)
    if not os.path.exists(os.path.join(R, "geom", "g%03d.npz" % i)) or not os.path.exists(tp):
        return 0
    with np.load(tp, allow_pickle=True) as t:
        T = {k: t[k] for k in t.files}
    m = json.loads(str(T["meta"])); roles = T["token_roles"]; gid = T["input_ids"][roles == 1]
    tk, _ = tok(net); text = cut_text(tk, gid)
    if text == m["generated_text"]:
        return 0
    m["generated_text"] = text; T["meta"] = json.dumps(m); np.savez(tp + ".tmp.npz", **T); os.replace(tp + ".tmp.npz", tp)
    for d, f in (("states", tid + ".npz"), ("proj", tid + ".npz")):
        fp = os.path.join(R, d, f)
        if os.path.exists(fp):
            with np.load(fp) as z:
                Z = {k: z[k] for k in z.files}
            mm = json.loads(str(Z["meta"])); mm["generated_text"] = text; Z["meta"] = json.dumps(mm)
            np.savez(fp + ".tmp.npz", **Z); os.replace(fp + ".tmp.npz", fp)
    return 1


_TK = {}


def tok(net):
    if net not in _TK:
        from tokenizers import Tokenizer
        _TK[net] = (Tokenizer.from_file(C41.tok_json(net)), C41.tok_json(net))
    return _TK[net]


def cut_one(a):
    """one task of an Olmo / Qwen / Skywork corpus cut at K: states, proj, logits, geom as featpipe.write_inputs"""
    net, i, tid, K, R = a
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, FEAT); import to_geom
    to_geom.DEV = "cpu"
    S, P, T, G = (os.path.join(R, d) for d in ("states", "proj", "logits", "geom"))
    dst = os.path.join(G, "g%03d.npz" % i)
    if os.path.exists(dst):
        return
    tk, tj = tok(net)
    s = np.load(os.path.join(B, net, tid + ".npz")); o = s["origin"]; npr = int((o == 0).sum())
    assert (o[:npr] == 0).all() and (o[npr:] == 1).all()
    Tn = min(len(o), npr + K); bits = s["final_bits"][:Tn]; ids = s["token_ids"][:Tn].astype(np.int32); origin = o[:Tn].astype(np.uint8)
    t = np.load(os.path.join(B, net + "-logits", "t%03d.npz" % i), allow_pickle=True); m = json.loads(str(t["meta"]))
    assert len(t["input_ids"]) == len(o) and (t["input_ids"][:Tn] == ids).all()
    text = cut_text(tk, ids[npr:]) if Tn < len(o) else m["generated_text"]
    meta = dict(task_id=tid, generated_text=text, original_text=m["original_text"])
    np.savez(os.path.join(S, tid + ".npz"), final_bits=bits, token_ids=ids, origin=origin, meta=json.dumps(meta))
    a_ = np.load(os.path.join(P, "aux.npz")); mu32 = a_["mu"].astype(np.float32); sdc = np.maximum(a_["sd"], 1e-4).astype(np.float32)
    Rm = (torch.randn(len(mu32), 256, generator=torch.Generator().manual_seed(12345)) / 16).numpy()
    g = origin == 1; x = b2f(bits[g]); n = np.linalg.norm(x, axis=1)
    np.savez(os.path.join(P, tid + ".npz"), proj=(((x - mu32) / sdc) @ Rm).astype(np.float16), keep=n <= 10 * np.median(n), ids=ids[g],
             meta=json.dumps(meta))
    lpn = t["logp_next"][:Tn].copy(); lpn[-1] = np.nan
    mm = dict(m, tokens=int(Tn), generated_text=text)
    np.savez(os.path.join(T, "t%03d.npz" % i), top20_token_ids=t["top20_token_ids"][:Tn], top20_logits=t["top20_logits"][:Tn],
             input_ids=t["input_ids"][:Tn], token_roles=t["token_roles"][:Tn], ent_full=t["ent_full"][:Tn], logp_next=lpn, meta=json.dumps(mm))
    aux = (torch.from_numpy(mu32), torch.from_numpy(sdc))
    blank, boxed, think_end = to_geom.vocab_sets(tj)
    gz = to_geom.one(os.path.join(S, tid + ".npz"), os.path.join(P, tid + ".npz"), aux, blank, boxed, think_end, i, T, tk)
    np.savez(dst + ".tmp.npz", **gz); os.replace(dst + ".tmp.npz", dst)


def cut_ds(a):
    """one DeepSeek task cut at K from x7k-geom / x7k-logits-top20 (layer 36 only, the key set of to_geom)"""
    i, tid, K, R = a
    G, T = os.path.join(R, "geom"), os.path.join(R, "logits"); dst = os.path.join(G, "g%03d.npz" % i)
    if os.path.exists(dst):
        return
    tk, _ = tok("deepseek")
    z = np.load(os.path.join(DS_G, "g%03d.npz" % i)); t = np.load(os.path.join(DS_T, "t%03d.npz" % i), allow_pickle=True)
    m = json.loads(str(t["meta"])); roles = z["roles"]; npr = int((roles == 0).sum()); ng = len(roles) - npr; Kg = min(K, ng)
    Tn = npr + Kg; whole = Kg == ng
    ids = z["ids"][:Tn]; gid = ids[npr:]
    text = m["generated_text"] if whole else cut_text(tk, gid)
    n = z["lay_nrm"][npr:Tn, 36].astype(np.float64); keep = n <= 10 * np.median(n)
    out = {"meta": str(z["meta"]), "roles": roles[:Tn], "ids": ids, "keep36": keep, "proj36": z["proj36"][:Kg], "top1": z["top1"][:Tn]}
    sb = z["step_bounds"]; ok = sb[:, 1] <= Kg
    out["step_bounds"] = sb[ok]; out["steps36"] = z["steps36"][ok]
    te = int(z["think_end_pos"]); out["think_end_pos"] = np.int32(te if 0 <= te < Kg else -1)
    bx = z["boxed_pos"]; out["boxed_pos"] = bx[bx < Kg].astype(np.int32)
    if whole:
        for k in ("ans36_after_think", "ans36_boxed", "ans36_last64"):
            if k in z.files:
                out[k] = z[k]
    nk = int(keep.sum())
    for w in (256, 512, 1024):
        out["spec36_w%d" % w] = z["spec36_w%d" % w][:nk // w]
    np.savez(dst + ".tmp.npz", **out); os.replace(dst + ".tmp.npz", dst)
    mm = dict(m, tokens=int(Tn), generated_text=text)
    np.savez(os.path.join(T, "t%03d.npz" % i), top20_token_ids=t["top20_token_ids"][:Tn], top20_logits=t["top20_logits"][:Tn],
             input_ids=t["input_ids"][:Tn], token_roles=t["token_roles"][:Tn], meta=json.dumps(mm))


def tables(net, R, jobs, log):
    """every table of featpipe.SCRIPTS (training mode: the corpus references come from the cut corpus and are saved), text32"""
    sys.path.insert(0, os.path.join(ROOT, "solutions", "geometry-final")); import featpipe as FP
    Cd = os.path.join(R, "corpus"); os.makedirs(Cd, exist_ok=True)
    tj = C41.tok_json(net)
    t6 = os.path.join(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20"), "types6.npy") if net == "deepseek" else os.path.join(B, net + "-types6.npy")
    shutil.copy(t6, os.path.join(Cd, "types6.npy"))
    env = dict(os.environ, AIMO_INDEX=os.path.join(R, "geom", "index.json"), AIMO_TOK_JSON=tj, AIMO_LAYERS="36", JOBS=str(jobs),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8", AIMO_T6=t6,
               AIMO_SAVE_AXES=os.path.join(Cd, "axes.npz"), AIMO_SAVE_KM=os.path.join(Cd, "km.npz"))
    if net != "deepseek":
        env["AIMO_FINAL_FALLBACK"] = "1"
    for k in ("AIMO_CALIB_JSON", "AIMO_SLOW_AXES", "AIMO_KM_CENTERS"):
        env.pop(k, None)
    D = dict(G=os.path.join(R, "geom"), T=os.path.join(R, "logits"), O=os.path.join(R, "tables"), S=os.path.join(R, "states"),
             P=os.path.join(R, "proj"), J=str(jobs))
    os.makedirs(D["O"], exist_ok=True); json.dump({"answers": []}, open(os.path.join(D["O"], "gold.json"), "w"))
    order = ["f209_real.csv", "f04.csv", "f05.csv", "f07.csv", "f08.csv", "f10.csv", "f12.csv", "f12b.csv", "f13.csv", "f14_L36.csv",
             "f14_sent.csv", "f14_static.csv", "f14_graph.csv", "f16.csv", "f16_noop.csv"] + ([] if net == "deepseek" else ["fx_R.csv"])
    # two waves: answer13 (f13) before the scripts that read it; the rest several at once
    first = [t for t in order if t not in FP.AFTER_F13]; second = [t for t in order if t in FP.AFTER_F13]
    for wave in (first, second):
        procs = []
        for t in wave:
            if os.path.exists(os.path.join(D["O"], t)):
                continue
            sc, args = FP.SCRIPTS[t]
            cmd = [sys.executable, os.path.join(FEAT, sc)] + [x.format(**D) for x in args]
            procs.append((t, time.time(), subprocess.Popen(cmd, env=env, cwd=R, stdout=open(os.path.join(D["O"], t + ".log"), "w"),
                                                          stderr=subprocess.STDOUT)))
            while sum(p.poll() is None for _, _, p in procs) >= 4:
                time.sleep(2)
        for t, t0, p in procs:
            p.wait(); log("table %s rc=%s %.0fs" % (t, p.returncode, time.time() - t0))
    shutil.copy(os.path.join(D["O"], "f209_calib.json"), os.path.join(Cd, "calib.json"))
    out = os.path.join(D["O"], "text32.json")
    r = subprocess.run([sys.executable, "-c", FP.TEXT, FEAT, os.path.join(R, "geom", "index.json"), D["T"], out], env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log("text32 rc=%d %s" % (r.returncode, r.stderr.strip()[-300:]))


def main(net, Ks, workers=4):
    Ks = [int(k) for k in Ks.split(",")]; workers = int(workers); t0 = time.time()
    log = lambda s: print("[%s %s %.0fs] %s" % (net, time.strftime("%H:%M:%S"), time.time() - t0, s), flush=True)
    idx = index_of(net)
    Rs = {K: os.path.join(OUT, "%s-k%d" % (net, K)) for K in Ks}
    for K, R in Rs.items():
        for d in ("states", "proj", "logits", "geom", "tables", "corpus"):
            os.makedirs(os.path.join(R, d), exist_ok=True)
        json.dump([{"i": r["i"], "task_id": r["task_id"]} for r in idx], open(os.path.join(R, "geom", "index.json"), "w"))
    if net != "deepseek":
        todo = [K for K in Ks if not os.path.exists(os.path.join(Rs[K], "proj", "aux.npz"))]
        if todo:
            with Pool(workers) as pool:
                res = pool.map(stats_one, [(net, r["task_id"], todo) for r in idx])
            for j, K in enumerate(todo):
                S1 = sum(x[j][0] for x in res); S2 = sum(x[j][1] for x in res); N = sum(x[j][2] for x in res)
                mu = S1 / N; sd = np.sqrt(np.clip(S2 / N - mu ** 2, 0, None))
                np.savez(os.path.join(Rs[K], "proj", "aux.npz"), mu=mu.astype(np.float32), sd=sd.astype(np.float32), n_tokens=N, hidden=len(mu))
                np.savez(os.path.join(Rs[K], "corpus", "stats.npz"), mu=mu.astype(np.float32), sd=sd.astype(np.float32))
            log("stats %s" % todo)
    else:
        a = np.load(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom-aux", "aux.npz"))
        for R in Rs.values():
            np.savez(os.path.join(R, "corpus", "stats.npz"), mu=a["mu_ref"].astype(np.float32), sd=a["sd_ref"].astype(np.float32))
    for K in Ks:
        R = Rs[K]
        with Pool(workers) as pool:
            nf = sum(pool.map(fix_meta, [(net, r["i"], r["task_id"], K, R) for r in idx]))
        log("K=%d: texts of %d earlier cut files repaired" % (K, nf))
        with Pool(workers) as pool:
            if net == "deepseek":
                pool.map(cut_ds, [(r["i"], r["task_id"], K, R) for r in idx], chunksize=1)
            else:
                pool.map(cut_one, [(net, r["i"], r["task_id"], K, R) for r in idx], chunksize=1)
        log("cut K=%d" % K)
        tables(net, R, workers, log)
        log("tables K=%d done" % K)


if __name__ == "__main__":
    main(*sys.argv[1:])
