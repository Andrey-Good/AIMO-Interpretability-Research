"""Exp 51, step 2: the prefix features of exp 46 recomputed under reformulated problem statements.
Rows: the official train-main-v2 rows on our four networks (off49.official_rows: 49 rows, 23 tasks). Per task the network's own saved
(sampled) trace, first K = 2048 generated tokens (pert47.tasks). Sequences (pert47 / tm2048 conventions, teacher forcing, no generation):
  orig      the saved prompt ids + the prefix
  variants  the teammate's v1null set (transport47: typos s0 s1, rephrase, distract s0 s1, rename (applied to the prefix too, re-tokenised,
            difflib-aligned), null: label, spaced math, sentence lines) + his v2 extras (typos s2 s3, distract s2, frame s0 s1,
            null spacing), each in our training prompt format of the network.
Offload engine of exp 47 (pert47.Offload, layers streamed to the 8 GB GPU). From one pass:
  * per variant the perturbation metrics of pert47 (kl, kl_q90, kl_late, flip, dnll, dnll_pos, dent, dpmax, first, hid0..3, hid) over the
    aligned prefix positions -> tm (v1null set = his score, check against p47_tm_k2048) and tm_v2 (v2 content set, all four nulls).
  * every sequence as a trace (last-block outputs before the final norm, as the training corpus) through the server feature pipeline
    (featpipe.write_inputs + run_scripts, the K=2048 corpus references of exp 46: final-models/prefix/corpus/<net>/k2048).
Work folder A:\\Datasets\\AIMO\\reform51\\<net>\\ (outside Git); the state / logits / geom files (their meta hold texts) are deleted after
the tables are read. Nothing here prints or stores problem texts in the repository.
usage: reform51.py run <net> [chunk]     GPU pass + feature inputs (resumable per task)
       reform51.py tables <net> [jobs]   feature tables of all sequences -> <work>/<net>/feat51.pkl, then cleanup"""
import os, sys, json, time, glob, pickle, shutil, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pert47 as PT
import transport47 as TR
import select46 as S
import off49 as O
import prep46 as P
sys.path.insert(0, PT.SOL)
import featpipe as FP

K = 2048
WORK = r"A:\Datasets\AIMO\reform51"
CORPUS = os.path.join(S.ROOT, "experiments", "geometry", "final-models", "prefix", "corpus")
V1 = ("typos0", "typos1", "rephrase", "distract0", "distract1", "rename", "null_label", "null_spaced", "null_lines")
V2 = ("typos0", "typos1", "typos2", "typos3", "rephrase", "distract0", "distract1", "distract2", "frame0", "frame1", "null_spacing", "rename")


def variant_list(p):
    """[(name, family, text, mapping)]; variants identical to the statement are dropped (as transport47 does)"""
    out = [("typos%d" % s, "typos", TR.typos(p, s), {}) for s in range(4)]
    out += [("rephrase", "rephrase", TR.rephrase(p), {})]
    out += [("distract%d" % s, "distract", TR.distract(p, s), {}) for s in range(3)]
    out += [("frame%d" % s, "frame", TR.frame(p, s), {}) for s in range(2)]
    mp = TR.name_mapping(p) or TR.symbol_mapping(p)
    if mp:
        out.append(("rename", "rename", TR.apply_names(p, mp), mp))
    out += [("null_label", "null", TR.label_prefix(p), {}), ("null_spaced", "null", TR.spaced_math(p), {}),
            ("null_lines", "null", TR.sentence_lines(p), {}), ("null_spacing", "null", TR.spacing(p), {})]
    return [x for x in out if x[2] != p]


def tm_of(net, stats, names):
    """the teammate's score from per-variant (hid, kl) means over a set of variant names"""
    H = PT.TM_HEAD[net]; z = lambda key, v: (v - H[key][0]) / H[key][1]
    c = [stats[n] for n in names if n in stats and not n.startswith("null")]
    nn = [stats[n] for n in names if n in stats and n.startswith("null")]
    if not c:
        return float("nan")
    ch, ck = np.mean([s["hid"] for s in c]), np.mean([s["kl"] for s in c])
    if ch <= 0 or ck <= 0:
        return float("nan")
    t = 0.5 * (z("v1_hid", math.log(ch)) + z("v1_kl", math.log(ck)))
    if nn:
        nh, nk = np.mean([s["hid"] for s in nn]), np.mean([s["kl"] for s in nn])
        if nh > 0 and nk > 0:
            t -= 0.5 * (z("null3_hid", math.log(nh)) + z("null3_kl", math.log(nk)))
    return float(t)


def run(net, chunk=3):
    import torch
    torch.set_num_threads(4); chunk = int(chunk)
    W = os.path.join(WORK, net); os.makedirs(W, exist_ok=True); man_f = os.path.join(W, "manifest.jsonl")
    done = {json.loads(l)["task"] for l in open(man_f)} if os.path.exists(man_f) else set()
    idx0 = sum(len(json.loads(l)["variants"]) for l in open(man_f)) if os.path.exists(man_f) else 0   # file numbers 0.. (< 1000: the
    # scripts read the number back from the 3-digit file name)
    rows = sorted({r["task"] for r in O.official_rows() if r["net"] == net}); t0 = time.time(); TS = {t[0]: t for t in PT.tasks(net)}
    miss = [t for t in rows if t not in TS]; todo = [t for t in rows if t not in done and t in TS]
    if miss:
        print("%s: %d task(s) without a saved trace skipped: %s" % (net, len(miss), miss), flush=True)
    E = PT.Offload(net); tk, tj = P.tok(net); T = PT.texts()
    corpus = os.path.join(CORPUS, net, "k%d" % K); lids = PT.layer_ids(len(E.layers))
    print("%s: %d tasks, %d to do, layers %s, load %.0fs" % (net, len(rows), len(todo), lids, time.time() - t0), flush=True)
    for c in range(0, len(todo), chunk):
        t1 = time.time(); part = todo[c:c + chunk]; plans, seqs = [], []
        for tid in part:
            _, P0, gen = TS[tid]; g = list(gen[:K]); p = T[tid]
            pl = [dict(name="orig", fam="orig", P=list(P0), body=g, l=None, r=None, text=p)]
            for name, fam, text, mp in variant_list(p):
                body, l, r = PT.changed_prefix(tk, g, mp)
                pl.append(dict(name=name, fam=fam, P=PT.prompt_ids(net, tk, text), body=list(body), l=l, r=r, text=text))
            plans.append((tid, pl, len(seqs), g, PT.prompt_ids(net, tk, p) == list(P0))); seqs += [x["P"] + x["body"] for x in pl]
        per = {}

        def on_layer(li, X):
            if li not in lids:
                return
            for t, (tid, pl, a, g, _) in enumerate(plans):
                Pr = len(pl[0]["P"]); Ho = X[a][Pr - 1:Pr + len(g)].to(E.dev)
                for v, x in enumerate(pl[1:], 1):
                    Hv = X[a + v][len(x["P"]) - 1:len(x["P"]) + len(x["body"])].to(E.dev)
                    per.setdefault((t, v), {})["hid%d" % li] = PT.hid_pairs(Ho, Hv, x["l"], x["r"])
        X = E.run(seqs, on_layer=on_layer); t2 = time.time()
        recs = []
        for t, (tid, pl, a, g, same) in enumerate(plans):
            Pr = len(pl[0]["P"]); Ho = X[a][Pr - 1:Pr + len(g)].to(E.dev); stats = {}
            with torch.inference_mode():
                for v, x in enumerate(pl[1:], 1):
                    Hv = X[a + v][len(x["P"]) - 1:len(x["P"]) + len(x["body"])].to(E.dev)
                    d = PT.logit_pairs(Ho, Hv, g, x["body"], x["l"], x["r"], E.logits_fn); d.update(per.pop((t, v)))
                    s = PT.variant_stats(d, x["l"], K, lids)
                    if s:
                        stats[x["name"]] = s
                    if x["name"] == "rename":
                        stats.setdefault("rename", {})["cover"] = float((np.asarray(x["l"]) < K).sum()) / len(g)
            traces, ind = [], []
            for v, x in enumerate(pl):
                ids = np.asarray(x["P"] + x["body"], np.int32); orig = np.r_[np.zeros(len(x["P"])), np.ones(len(x["body"]))].astype(np.uint8)
                bits = X[a + v].contiguous().view(torch.int16).numpy().view(np.uint16)
                traces.append(dict(task_id="%s__%s" % (tid, x["name"]), problem=x["text"], ids=ids, origin=orig, bits=bits,
                                   generated_text=tk.decode([int(q) for q in x["body"]], skip_special_tokens=False)))
                ind.append(idx0 + len(ind))
            FP.write_inputs(net, traces, W, corpus, tj, E.logits_fn, 0, E.dev, indices=ind)
            rec = dict(task=tid, prompt_same=bool(same), len=len(g), idx0=idx0,
                       variants=[dict(name=x["name"], fam=x["fam"], n_prompt=len(x["P"]), n_body=len(x["body"]), i=i, trace="%s__%s" % (tid, x["name"]))
                                 for x, i in zip(pl, ind)],
                       stats=stats, tm_v1=tm_of(net, stats, V1), tm_v2=tm_of(net, stats, V2 + ("null_label", "null_spaced", "null_lines")),
                       tm_v2own=tm_of(net, stats, V2), tm_all=tm_of(net, stats, list(stats)))
            recs.append(rec); idx0 += len(ind)
        with open(man_f, "a") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        del X
        print("chunk %d/%d: %d tasks %d seqs %d tokens | forward %.0fs, inputs %.0fs | tm_v1 %s" % (
            c // chunk + 1, (len(todo) + chunk - 1) // chunk, len(part), len(seqs), sum(map(len, seqs)), t2 - t1, time.time() - t2,
            ["%.2f" % r["tm_v1"] for r in recs]), flush=True)
    print("%s run done %.0fs" % (net, time.time() - t0), flush=True)


def tables(net, jobs=3):
    W = os.path.join(WORK, net)
    if os.path.exists(os.path.join(WORK, "hold_" + net)):
        print("held", flush=True); return
    man = [json.loads(l) for l in open(os.path.join(W, "manifest.jsonl"))]
    tk, tj = P.tok(net); corpus = os.path.join(CORPUS, net, "k%d" % K); t0 = time.time()
    index = [{"i": v["i"], "task_id": v["trace"]} for r in man for v in r["variants"]]
    json.dump(index, open(os.path.join(W, "geom", "index.json"), "w"))
    where = json.load(open(os.path.join(corpus, "columns.json")))
    tabs = sorted(set(where.values()))
    if net == "deepseek":
        tabs = [t for t in tabs if not t.startswith("fx_")]
    env = FP.env_for(net, W, corpus, tj, int(jobs))
    errs = []
    odir = FP.run_scripts(tabs, W, env, int(jobs), time.monotonic() + 3 * 3600, lambda **k: errs.append(k))
    ids = [x["task_id"] for x in index]
    raw = FP.read_tables(odir, {c: t for c, t in where.items() if t in tabs}, ids)
    pickle.dump(dict(ids=ids, raw=raw, errors=errs, tables=tabs), open(os.path.join(W, "feat51.pkl"), "wb"))
    nf = {c: int(np.isfinite(v).sum()) for c, v in raw.items()}
    print("%s tables %s: %d traces, %d columns, finite median %d, errors %s, %.0fs" % (net, tabs, len(ids), len(raw), np.median(list(nf.values())),
                                                                                    errs, time.time() - t0), flush=True)
    if errs:
        print("errors - inputs kept", flush=True); return
    for d in ("states", "proj", "logits", "geom"):
        shutil.rmtree(os.path.join(W, d), ignore_errors=True)
    for f in glob.glob(os.path.join(W, "tables", "*")):
        if not f.endswith(".csv"):
            os.remove(f)


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": run, "tables": tables}[a[0]](*a[1:])
