"""Exp 12b: why does R8 get better without math-operator tokens? No labels used here.
Per task (layer 36, glue blocks as features._slow_ratio):
  R8 without each operator group (= / + - / * and slash / ^ _ / < > / other), without all of them, with w = 4 and 16,
  on layer 27, without operators and blank-line tokens together; random removal of as many tokens as the task has
  operators (10 seeds); how far operator tokens sit from their 8-token block mean compared with other tokens.
usage: mathop12.py <geom_dir> <out.csv>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio, TOK_JSON
from junk12 import kind_of, KINDS, r_glue
from joblib import Parallel, delayed

GROUPS = ("eq", "pm", "muldiv", "powsub", "cmp", "other")


def op_group(s):
    t = set(s.strip())
    for name, chars in (("eq", "="), ("pm", "+-"), ("muldiv", "*/"), ("powsub", "^_"), ("cmp", "<>=")):
        if t <= set(chars):
            return name
    return "other"


def vocab():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK_JSON)
    dec = [tk.decode([i]) for i in range(tk.get_vocab_size())]
    kinds = np.array([KINDS.index(kind_of(s)) for s in dec], dtype=np.int8)
    grp = np.array([GROUPS.index(op_group(s)) if k == KINDS.index("mathop") else -1 for s, k in zip(dec, kinds)], dtype=np.int8)
    blank = np.array(["\n\n" in s for s in dec])
    return kinds, grp, blank


def task(path, kinds, grp, blank):
    z = np.load(path); gid = z["ids"][z["roles"] == 1]
    out = {"i": int(os.path.basename(path)[1:4])}
    rng = np.random.default_rng(10_000 + out["i"])
    op = kinds[gid] == KINDS.index("mathop"); g = grp[gid]; bl = blank[gid]
    out["share_mathop"] = float(op.mean())
    for k, name in enumerate(GROUPS):
        out["share_op_" + name] = float((g == k).mean())
    for l in [l for l in (36, 27) if f"proj{l}" in z.files]:
        keep = z[f"keep{l}"]; P = z[f"proj{l}"].astype(np.float64); n = min(len(P), len(gid))
        P, keep, o, gg, b = P[:n], keep[:n], op[:n], g[:n], bl[:n]
        if l == 27:
            out["R8_L27"] = r_glue(P, keep); out["R8_noop_L27"] = r_glue(P, keep & ~o)
            continue
        out["R8"] = r_glue(P, keep); out["R8_noop"] = r_glue(P, keep & ~o)
        for k, name in enumerate(GROUPS):
            out["R8_no_" + name] = r_glue(P, keep & (gg != k))
        out["R8_noop_noblank"] = r_glue(P, keep & ~o & ~b)
        for w in (4, 16):
            out[f"R{w}"] = r_glue(P, keep, w); out[f"R{w}_noop"] = r_glue(P, keep & ~o, w)
        # removing even one token shifts all later block borders: R8 at the 8 border offsets and their mean
        ph = lambda X: [float(_slow_ratio(X[s:], 8)) for s in range(8)]
        a, c = ph(P[keep]), ph(P[keep & ~o])
        for s in range(8):
            out[f"R8_off{s}"] = a[s]; out[f"R8_noop_off{s}"] = c[s]
        out["R8_ph"] = float(np.mean(a)); out["R8_noop_ph"] = float(np.mean(c))
        kept = np.where(keep)[0]; no = int((keep & o).sum())
        rr, rp = [], []
        for s in range(10):
            m = keep.copy(); m[rng.choice(kept, no, replace=False)] = False
            rr.append(r_glue(P, m)); rp.append(float(np.mean(ph(P[m])))); out[f"rand{s}_noop"] = rr[-1]; out[f"rand{s}_noop_ph"] = rp[-1]
        out["R8_rand_noop"] = float(np.mean(rr)); out["R8_rand_noop_ph"] = float(np.mean(rp))
        # how far operator tokens sit from the mean of their 8-token block, relative to other tokens
        Pk = P[keep]; ok = o[keep]; B = len(Pk) // 8
        M = Pk[:B * 8].reshape(B, 8, -1).mean(1)
        d = ((Pk[:B * 8] - np.repeat(M, 8, 0)) ** 2).sum(1); ob = ok[:B * 8]
        out["op_dev_ratio"] = float(d[ob].mean() / d[~ob].mean()) if ob.any() else np.nan
        tv = ((Pk - Pk.mean(0)) ** 2).sum(1)
        out["op_var_ratio"] = float(tv[ok].mean() / tv[~ok].mean()) if ok.any() else np.nan
        # neighbours: does the state jump at an operator? distance to the previous token, operator vs others
        st = np.sqrt(((Pk[1:] - Pk[:-1]) ** 2).sum(1)); oj = ok[1:]
        out["op_jump_ratio"] = float(st[oj].mean() / st[~oj].mean()) if oj.any() else np.nan
    return out


def main(gdir, out_csv):
    t0 = time.time(); kinds, grp, blank = vocab()
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")))
    rows = Parallel(n_jobs=int(os.environ.get("JOBS", "4")))(delayed(task)(f, kinds, grp, blank) for f in files)
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    keys = list(rows[0])
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + keys)
        for r in rows:
            w.writerow([idx[r["i"]]] + [r.get(k, "") for k in keys])
    print("%d tasks -> %s  %.0fs" % (len(rows), out_csv, time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:3])
