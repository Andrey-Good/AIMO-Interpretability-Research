"""Exp 46: the server side of the prefix models.
export: the corpus references of the cut corpus in the layout of solutions/geometry-final/corpus/<net>/ (corpus41.py) ->
        experiments/geometry/final-models/prefix/corpus/<net>/k<K>/ : stats.npz, types6.npy, calib.json, axes.npz, km.npz, columns.json.
        columns.json covers EVERY column of the server tables (featpipe.SCRIPTS) of the cut corpus, so that any pkl built on the fp
        columns (prefix/ of exp 46, prefix-official/ of exp 48) reads its columns from it; T: columns come from text32, n46 is not
        computed by featpipe.
check:  round trip on n training tasks longer than K: the trace cut at K is built from the saved last-layer states and passed to
        featpipe.features(...) with the exported references (CPU; logits = final RMSNorm + head in float32 from lastlayer/<net>-lmhead):
          exact   indices = the training file numbers (the same surrogate seeds as the tables) -> is the code path the same?
          server  every trace alone with file number 0, as solution.py calls it -> how much do seed-dependent columns move?
        Per table: share of columns within 0.01 sd of the training table (and same missing). Then every pkl of prefix/ and
        prefix-official/ for (net, K): its columns' status and z on both passes.
usage: rt46.py <net> <K> [n_tasks]      (DeepSeek: export only - no last-layer states on disk, no round trip)"""
import os, sys, json, shutil, pickle, time, tempfile, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import select46 as S
import prep46 as P
sys.path.insert(0, os.path.join(S.ROOT, "solutions", "geometry-final"))
PLUS_ONE = {"qwen": True, "olmo": False, "skywork": False}
PKL_DIRS = [S.FIN, os.path.join(S.ROOT, "experiments", "geometry", "final-models", "prefix-official")]


def export(net, K):
    raw, where = S.load(net, K, filt=False)
    cols = {c: t for c, t in where.items() if t not in ("n46.csv", "text32") and not c.startswith("T: ") and t}
    src = os.path.join(S.PRE, "%s-k%d" % (net, K), "corpus"); dst = os.path.join(S.FIN, "corpus", net, "k%d" % K)
    os.makedirs(dst, exist_ok=True)
    for f in ("stats.npz", "types6.npy", "calib.json", "axes.npz", "km.npz"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    json.dump(cols, open(os.path.join(dst, "columns.json"), "w"), indent=0)
    size = {f: os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst)}
    print(net, K, "->", dst, size, len(cols), "columns", flush=True)
    return raw, where, cols, dst, size


def logits_fn_of(net):
    import torch
    lm = os.path.join(P.B, net + "-lmhead"); f = os.path.join(lm, "lm_head_bf16.npy")
    f = f if os.path.exists(f) else os.path.join(lm, "embed_tokens_bf16.npy")
    E = torch.from_numpy((np.load(f).view(np.uint16).astype(np.uint32) << 16).view(np.float32))
    w = torch.from_numpy((np.load(os.path.join(lm, "norm_bf16.npy")).astype(np.uint32) << 16).view(np.float32))
    w = 1 + w if PLUS_ONE[net] else w

    def fn(x):
        x = x.float(); x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
        return x @ E.T
    return fn


def compare(r, raw, rows, cols):
    out = {}
    for c in cols:
        a = np.asarray(r[c], float); b = np.asarray(raw[c], float)[rows]; d = np.abs(a - b); sd = np.nanstd(raw[c])
        nan_ok = bool((np.isnan(a) == np.isnan(b)).all())
        dd = float(np.nanmax(d) / (sd + 1e-12)) if np.isfinite(d).any() else 0.0
        out[c] = (nan_ok and dd <= 0.01, round(dd, 4), nan_ok)
    return out


def check(net, K, n=2):
    import featpipe as FP, torch
    torch.set_num_threads(4)
    raw, where, cmap, corpus, size = export(net, K); cols = sorted(c for c in raw if c in cmap or c.startswith("T: "))
    sp = S.split()["nets"][net]; ids = sp["task_id"]; idx = {r["task_id"]: r["i"] for r in P.index_of(net)}
    tk, tj = P.tok(net); traces, ii, rows = [], [], []
    for j, tid in enumerate(ids):
        if tid not in idx:
            continue
        s = np.load(os.path.join(P.B, net, tid + ".npz")); o = s["origin"]; npr = int((o == 0).sum())
        if len(o) - npr <= K:
            continue
        t = np.load(os.path.join(P.B, net + "-logits", "t%03d.npz" % idx[tid]), allow_pickle=True); m = json.loads(str(t["meta"]))
        T = npr + K
        traces.append(dict(task_id=tid, problem=m["original_text"], ids=s["token_ids"][:T].astype(np.int32), origin=o[:T].astype(np.uint8),
                           bits=s["final_bits"][:T], generated_text=P.cut_text(tk, s["token_ids"][npr:T])))
        ii.append(idx[tid]); rows.append(j)
        if len(traces) >= n:
            break
    lf = logits_fn_of(net); t0 = time.time(); res = dict(net=net, K=K, tasks=[ids[j] for j in rows], corpus_files=size)
    work = tempfile.mkdtemp(prefix="rt46_", dir=S.PRE)
    r_exact = FP.features(net, traces, cols, corpus, tj, lf, work, jobs=4, device="cpu", indices=ii)
    print("exact pass %.0fs" % (time.time() - t0), flush=True)
    r_srv = {c: [] for c in cols}
    for k, tr in enumerate(traces):
        w2 = tempfile.mkdtemp(prefix="rt46s_", dir=S.PRE)
        rr = FP.features(net, [tr], cols, corpus, tj, lf, w2, jobs=4, device="cpu")
        for c in cols:
            r_srv[c].append(rr[c][0])
        shutil.rmtree(w2, ignore_errors=True)
    print("server pass %.0fs" % (time.time() - t0), flush=True)
    ce, cs = compare(r_exact, raw, rows, cols), compare(r_srv, raw, rows, cols)
    fam = {}
    for c in cols:
        t = where.get(c, "text32")
        f = fam.setdefault(t, dict(n=0, exact=0, server=0, bad_exact=[], bad_server=[]))
        f["n"] += 1; f["exact"] += ce[c][0]; f["server"] += cs[c][0]
        if not ce[c][0]:
            f["bad_exact"].append(c)
        if not cs[c][0]:
            f["bad_server"].append(c)
    for t, f in sorted(fam.items()):
        print("  %-16s %4d columns: exact %4d, server(i=0) %4d reproduced" % (t, f["n"], f["exact"], f["server"]), flush=True)
    res["families"] = {t: dict(f, bad_exact=f["bad_exact"][:60], bad_server=f["bad_server"][:60]) for t, f in fam.items()}
    res["bad_exact"] = sorted(c for c in cols if not ce[c][0]); res["bad_server"] = sorted(c for c in cols if not cs[c][0])
    res["pkls"] = {}
    for d in PKL_DIRS:
        for fp in sorted(glob.glob(os.path.join(d, "final_%s_k%d*.pkl" % (net, K)))):
            art = pickle.load(open(fp, "rb"))["model"]; pc = art.raw_columns()
            miss = [c for c in pc if c not in cols]
            g = lambda R: {c: np.asarray(R[c], float) if c in R else np.full(len(rows), np.nan) for c in pc}
            zt = art.z({c: np.asarray(raw[c], float)[rows] for c in pc})
            res["pkls"][os.path.relpath(fp, S.ROOT)] = dict(
                columns=len(pc), missing_in_tables=miss, bad_exact=[c for c in pc if c in ce and not ce[c][0]],
                bad_server=[c for c in pc if c in cs and not cs[c][0]], z_table=np.round(zt, 3).tolist(),
                z_exact=np.round(art.z(g(r_exact)), 3).tolist(), z_server=np.round(art.z(g(r_srv)), 3).tolist(),
                server_diff=[{c: [ce[c][1], cs[c][1]]} for c in pc if c in cs and not cs[c][0]])
            x = res["pkls"][os.path.relpath(fp, S.ROOT)]
            print("  %s: %d cols, bad exact %d, bad server %d | z table %s exact %s server %s" % (os.path.basename(fp) + " [" + os.path.basename(d) + "]",
                  len(pc), len(x["bad_exact"]), len(x["bad_server"]), x["z_table"], x["z_exact"], x["z_server"]), flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(S.EXP, "roundtrip46_%s_k%d.json" % (net, K)), "w"), indent=1)
    shutil.rmtree(work, ignore_errors=True)
    return res


if __name__ == "__main__":
    import faulthandler; faulthandler.dump_traceback_later(600, repeat=True)
    net, K = sys.argv[1], int(sys.argv[2])
    if net == "deepseek":
        export(net, K)
    else:
        check(net, K, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
