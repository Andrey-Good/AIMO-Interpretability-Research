"""Exp 14c: reasoning graphs as in Minegishi et al. 2025 ('Topology of Reasoning', arXiv 2506.05744), adapted to our data.
Steps = blank-line steps of <think> (step means of layer-36 standardised states, projected to 256-d, unit length:
cosine geometry, so long steps are not pulled to the origin). One k-means over the steps of all 209 tasks (no labels),
K = 12 / 50 / 100 / 200; a task = its sequence of nodes with repeats of the same node merged (no self-loops).
Per task (paper): cycle count = most visits to one node, cycle detection, diameter (weighted by centroid distance, and in
hops), small-world index S = (C / C_rand) / (L / L_rand) with C_rand = k/(N-1), L_rand = ln N / ln k.
Added: Andrey's three kinds of moves (straight back A->B->A, to an old node, to a new node), revisit share, nodes per
step; K = 12 'modes': time share of every mode, switch rate, entropy, mode at the answer moment.
Surrogate: the same steps in random order (3 times) -> '_dsur' = real - mean of shuffles (removes what follows from the
counts alone). Mode words: tokens most over-represented in the steps of each mode (for reading the modes).
usage: graph14.py <geom_dir> <f13.csv> <out.csv> <modes.json>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import collections, csv, glob, json, math, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from joblib import Parallel, delayed
from clusters14 import rproj

KS = (12, 50, 100, 200)


def load_steps(path, R):
    z = np.load(path); te = int(z["think_end_pos"]); sb = z["step_bounds"]
    if te >= 0:
        sb = sb[sb[:, 1] <= te]
    S = z["steps36"][:len(sb)].astype(np.float32) @ R.astype(np.float32)
    S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-6
    gid = z["ids"][z["roles"] == 1]
    return S, sb, gid, (te if te >= 0 else len(gid))


def compress(seq):
    out = [seq[0]]
    for x in seq[1:]:
        if x != out[-1]:
            out.append(x)
    return out


def graph_feats(pi, C):
    import networkx as nx
    f = {}; n = len(pi); nodes = sorted(set(pi)); f["n_nodes"] = len(nodes); f["len_path"] = n
    cnt = collections.Counter(pi); f["cycle_count"] = max(cnt.values()); f["cycle_detect"] = float(f["cycle_count"] >= 2)
    f["revisit_share"] = 1 - len(nodes) / n
    back = old = new = 0; seen = {pi[0]}
    for k in range(1, n):
        if k >= 2 and pi[k] == pi[k - 2]:
            back += 1
        elif pi[k] in seen:
            old += 1
        else:
            new += 1
        seen.add(pi[k])
    m = max(n - 1, 1); f["mv_back_share"], f["mv_old_share"], f["mv_new_share"] = back / m, old / m, new / m
    if n < 3 or len(nodes) < 3:
        return f
    G = nx.DiGraph()
    for a, b in zip(pi[:-1], pi[1:]):
        G.add_edge(a, b, weight=float(np.linalg.norm(C[a] - C[b])))
    dw = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight")); dh = dict(nx.all_pairs_shortest_path_length(G))
    f["diameter_w"] = max(max(v for t, v in d.items() if t != s) for s, d in dw.items() if len(d) > 1)
    f["diameter_hop"] = max(max(v for t, v in d.items() if t != s) for s, d in dh.items() if len(d) > 1)
    U = G.to_undirected(); N = U.number_of_nodes(); k = 2 * U.number_of_edges() / N
    cc = [c for v, c in nx.clustering(U).items() if U.degree(v) >= 2]
    Cc = float(np.mean(cc)) if cc else 0.0
    L = float(np.mean([v for s, d in nx.all_pairs_shortest_path_length(U) for t, v in d.items() if t != s]))
    f["clustering"] = Cc; f["avg_path"] = L
    if k > 1 and N > 2 and L > 0:
        f["small_world"] = (Cc / (k / (N - 1))) / (L / (math.log(N) / math.log(k)))
    return f


def task_feats(Cs, mom_step, rng):
    out = {}
    for K, (l, C) in Cs.items():
        pi = compress(list(l)); g = graph_feats(pi, C)
        sh = [graph_feats(compress(list(rng.permutation(l))), C) for _ in range(3)]
        for k, v in g.items():
            out[f"K{K}_{k}"] = v
            s = [x[k] for x in sh if k in x]
            if s:
                out[f"K{K}_{k}_dsur"] = v - float(np.mean(s))
    l = Cs[12][0]; n = len(l)
    for j in range(12):
        out[f"mode{j}_share"] = float(np.mean(l == j))
    out["mode_switch_rate"] = (len(compress(list(l))) - 1) / max(n - 1, 1)
    p = np.bincount(l, minlength=12) / n; p = p[p > 0]; out["mode_entropy"] = float(-(p * np.log(p)).sum() / math.log(12))
    if mom_step is not None and 0 <= mom_step < n:
        out["mode_at_moment"] = int(l[mom_step])
        a, b = l[:mom_step], l[mom_step:]
        out["mode_switch_after_moment"] = (len(compress(list(b))) - 1) / max(len(b) - 1, 1) if len(b) > 1 else np.nan
        out["modes_new_after_moment"] = len(set(b) - set(a))
    return out


def main(gdir, f13, out_csv, modes_json):
    from sklearn.cluster import MiniBatchKMeans
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz"))); R = rproj(np.load(files[0])["steps36"].shape[1])
    data = Parallel(n_jobs=int(os.environ.get("JOBS", "6")))(delayed(load_steps)(f, R) for f in files)
    ii = [int(os.path.basename(f)[1:4]) for f in files]
    X = np.concatenate([d[0] for d in data]); off = np.cumsum([0] + [len(d[0]) for d in data])
    print("steps %d from %d tasks, %.0fs" % (len(X), len(files), time.time() - t0), flush=True)
    labs, cents = {}, {}
    fixed = np.load(os.environ["AIMO_KM_CENTERS"]) if os.environ.get("AIMO_KM_CENTERS") else None
    for K in KS:
        if fixed is not None:                         # new tasks (submission): the nearest centre of the training k-means
            C = fixed["K%d" % K]; labs[K] = np.argmin((X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None], 1); cents[K] = C
            continue
        km = MiniBatchKMeans(K, batch_size=8192, n_init=3, random_state=0).fit(X)
        labs[K] = km.labels_; cents[K] = km.cluster_centers_
        print("k-means K=%d inertia %.0f  %.0fs" % (K, km.inertia_, time.time() - t0), flush=True)
    if os.environ.get("AIMO_SAVE_KM"):
        np.savez(os.environ["AIMO_SAVE_KM"], **{"K%d" % K: cents[K] for K in KS})
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    F13 = {r["task_id"]: r for r in csv.DictReader(open(f13, encoding="utf-8"))}
    rows = []; rng = np.random.default_rng(0)
    for t, (i, d) in enumerate(zip(ii, data)):
        S, sb, gid, te = d; r = F13.get(idx[i], {}); mom = None
        if r.get("found") in ("1", "1.0"):
            mt = float(r["moment_tok"]) * float(r["think_tok"]); mom = int(np.searchsorted(sb[:, 0], mt, "right") - 1)
        Cs = {K: (labs[K][off[t]:off[t + 1]], cents[K]) for K in KS}
        if len(S) < 3:
            rows.append({"i": i}); continue
        rows.append(dict(i=i, n_steps=len(S), **task_feats(Cs, mom, rng)))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + keys)
        for r in rows:
            w.writerow([idx[r["i"]]] + [r.get(k, "") for k in keys])
    # words of the 12 modes: tokens over-represented in the steps of each mode
    from tokenizers import Tokenizer
    from features import TOK_JSON
    tk = Tokenizer.from_file(TOK_JSON); tot = collections.Counter(); per = [collections.Counter() for _ in range(12)]
    for t, (i, d) in enumerate(zip(ii, data)):
        S, sb, gid, te = d; l = labs[12][off[t]:off[t + 1]]
        for (a, b), m in zip(sb, l):
            c = collections.Counter(gid[a:b].tolist()); per[m].update(c); tot.update(c)
    N = sum(tot.values()); modes = []
    for m in range(12):
        Nm = sum(per[m].values())
        sc = [(math.log((per[m][x] / Nm) / (tot[x] / N)), x) for x in per[m] if per[m][x] >= 30]
        modes.append(dict(mode=m, share_of_steps=float(np.mean(labs[12] == m)), tokens_share=Nm / N,
                          top=[tk.decode([x]) for _, x in sorted(sc, reverse=True)[:15]]))
    json.dump(modes, open(modes_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("%d tasks, %d columns -> %s  %.0fs" % (len(rows), len(keys), out_csv, time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:5])
