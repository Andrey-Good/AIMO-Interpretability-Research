"""Exp 12: R8 without 'junk' tokens (Andrey 27.10: . , : ; ? ! spaces and newlines), only on junk, random-removal control,
token-kind map, step-boundary tokens; layer 36 (and 27 for the main variants). No labels used here.
Two ways to cut blocks after removing tokens:
  glue - drop the tokens, glue the rest, blocks of 8 consecutive remaining tokens (= features._slow_ratio on the subset);
  pos  - blocks of 8 original positions, mean over the remaining tokens of the block; unequal block sizes n_b are handled by
         R = mean_b(n_b |m_b - xbar|^2) / mean_t(|x_t - xbar|^2), which is 1 for independent tokens and equals R8 when n_b = 8.
usage: junk12.py <geom_dir> <out.csv>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, re, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio, TOK_JSON
from joblib import Parallel, delayed

JUNK_CHARS = set(".,;:!? \n\t\r")
KINDS = ("word", "digit", "mathop", "bracket", "latex", "mixed", "punct", "space")
N_RAND = 10


def kind_of(s):
    """token kind; 'punct' and 'space' together are the junk"""
    if s and set(s) <= JUNK_CHARS:
        return "space" if not s.strip() else "punct"
    t = s.strip()
    if re.fullmatch(r"[A-Za-z]+", t):
        return "word"
    if re.fullmatch(r"[0-9]+", t):
        return "digit"
    if re.fullmatch(r"[+\-*/=<>^_|~]+", t):
        return "mathop"
    if re.fullmatch(r"[()\[\]{}]+", t):
        return "bracket"
    if re.fullmatch(r"(\$|\\\(|\\\)|\\\[|\\\]|\\[A-Za-z]+)+", t):
        return "latex"
    return "mixed"


def vocab_kinds():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK_JSON)
    dec = [tk.decode([i]) for i in range(tk.get_vocab_size())]
    kinds = np.array([KINDS.index(kind_of(s)) for s in dec], dtype=np.int8)
    blank = np.array(["\n\n" in s for s in dec])
    return kinds, blank


def r_pos(P, mask, w=8):
    """blocks of w original positions, mean over the tokens of the block that are in mask (see module doc)"""
    n = len(P) // w * w
    if mask[:n].sum() < 4 * w:
        return np.nan
    Pm, mm = P[:n], mask[:n]
    xbar = Pm[mm].mean(0)
    tot = ((Pm[mm] - xbar) ** 2).sum(1).mean()
    cnt = mm.reshape(-1, w).sum(1)
    S = (Pm * mm[:, None]).reshape(-1, w, P.shape[1]).sum(1)
    ok = cnt > 0
    M = S[ok] / cnt[ok, None]
    return float((cnt[ok] * ((M - xbar) ** 2).sum(1)).mean() / tot)


def r_glue(P, mask, w=8):
    return float(_slow_ratio(P[mask], w)) if mask.sum() >= 4 * w else np.nan


def task(path, kinds, blank):
    z = np.load(path)
    gid = z["ids"][z["roles"] == 1]
    out = {"i": int(os.path.basename(path)[1:4])}
    k = kinds[gid]; junk = k >= KINDS.index("punct")
    out["n_tok"] = len(gid); out["junk_share"] = float(junk.mean())
    for kk, name in enumerate(KINDS):
        out["share_" + name] = float((k == kk).mean())
    rng = np.random.default_rng(out["i"])
    for l in [l for l in (36, 27) if f"proj{l}" in z.files]:
        keep = z[f"keep{l}"]
        P = z[f"proj{l}"].astype(np.float64)
        n = min(len(P), len(gid)); P, keep, kj, jj = P[:n], keep[:n], k[:n], junk[:n]
        L = "" if l == 36 else "_L27"
        out["R8_all" + L] = r_glue(P, keep)
        out["R8_all_pos" + L] = r_pos(P, keep)
        out["R8_nojunk_glue" + L] = r_glue(P, keep & ~jj)
        out["R8_nojunk_pos" + L] = r_pos(P, keep & ~jj)
        out["R8_junk_glue" + L] = r_glue(P, keep & jj)
        out["R8_junk_pos" + L] = r_pos(P, keep & jj)
        nj = int((keep & jj).sum()); kept = np.where(keep)[0]
        g, p = [], []
        for s in range(N_RAND):
            m = keep.copy(); m[rng.choice(kept, nj, replace=False)] = False
            g.append(r_glue(P, m)); p.append(r_pos(P, m))
        for s in range(N_RAND):
            out[f"rand{s}_glue" + L] = g[s]; out[f"rand{s}_pos" + L] = p[s]
        out["R8_rand_glue" + L] = float(np.mean(g)); out["R8_rand_pos" + L] = float(np.mean(p))
        if l != 36:
            continue
        for kk, name in enumerate(KINDS):
            out["R8_without_" + name] = r_glue(P, keep & (kj != kk))
            out["R8_only_" + name] = r_glue(P, keep & (kj == kk))
        bl = blank[gid[:n]] & keep
        out["n_blank_tok"] = int(bl.sum())
        out["R4_blank_tok"] = r_glue(P, bl, 4)
        out["R8_blank_tok"] = r_glue(P, bl, 8)
        out["R8_noblank_glue"] = r_glue(P, keep & ~bl)
    return out


def main(gdir, out_csv):
    t0 = time.time()
    kinds, blank = vocab_kinds()
    print("vocab kinds %.0fs" % (time.time() - t0), flush=True)
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")))
    rows = Parallel(n_jobs=int(os.environ.get("JOBS", "8")), verbose=0)(delayed(task)(f, kinds, blank) for f in files)
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    keys = list(rows[0])
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + keys)
        for r in rows:
            w.writerow([idx[r["i"]]] + [r.get(k, "") for k in keys])
    print("%d tasks -> %s  %.0fs" % (len(rows), out_csv, time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:3])
