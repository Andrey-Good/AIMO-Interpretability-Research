"""Exp 13: what happens around the first appearance of the final answer (answer direction, Andrey 27.10). No labels used.
The final answer and its first appearance are found as in feats10.answer_feats (last \\boxed{} of the text, first match in
<think> with spaces and $ removed), but on the decoded generated tokens, so the moment is a token index.
Features (layer 36, 256-d projection, keep36):
  moment_tok, R8 of the search phase (before the answer), of the check phase (answer -> </think>), after </think>, of the
  whole <think>; R8 in equal windows of 512 / 1024 tokens before and after the answer; their ratios; phase lengths;
  holding the answer: repeats of it after the first appearance, other candidates after it, the last other candidate
  ('final decision moment'); confidence (top-20 logits) on the answer tokens at the first appearance and in the final
  \\boxed; latent pressure of the answer's first digit at number starts before the answer.
R pieces use ddof=1 variances (unbiased for short pieces) and need >= 128 tokens.
usage: answer13.py <geom_dir> <logits_dir> <out.csv>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, re, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import TOK_JSON
from feats10 import boxed_all, norm, value, same, NUM, STATE, final_of
from joblib import Parallel, delayed

_DEC = {}


def dec():
    if "d" not in _DEC:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(TOK_JSON)
        _DEC["d"] = [tk.decode([i]) for i in range(tk.get_vocab_size())]
        _DEC["digit"] = np.array([bool(re.fullmatch(r"[0-9]", s)) for s in _DEC["d"]])
    return _DEC["d"], _DEC["digit"]


def R(P, w=8, min_tok=128):
    """w * sum Var(block means) / sum Var(tokens), ddof=1; nan if fewer than min_tok tokens"""
    B = len(P) // w
    if len(P) < min_tok or B < 3:
        return np.nan
    M = P[:B * w].reshape(B, w, -1).mean(1)
    return float(w * M.var(0, ddof=1).sum() / P.var(0, ddof=1).sum())


def logp_at(lg, ids, g, tok):
    """log p of token tok at generated position g (softmax over the top-20 that produced g); -inf if not in top-20"""
    l = lg[g]; lp = l - l.max(); lp = lp - np.log(np.exp(lp).sum())
    k = np.where(ids[g] == tok)[0]
    return float(lp[k[0]]) if len(k) else -np.inf, lp


def task(gpath, tpath):
    D, isdig = dec()
    i = int(os.path.basename(gpath)[1:4]); out = {"i": i}
    z = np.load(gpath); t = np.load(tpath, allow_pickle=True); meta = json.loads(str(t["meta"]))
    gid = z["ids"][z["roles"] == 1]; n = len(gid); te = int(z["think_end_pos"])
    Pn = meta["prompt_length"]
    lg = (t["top20_logits"][Pn - 1:Pn - 1 + n].astype(np.uint32) << 16).view(np.float32)   # row g -> distribution of token g
    tid = t["top20_token_ids"][Pn - 1:Pn - 1 + n]
    P = z["proj36"].astype(np.float64); keep = z["keep36"]
    text = meta["generated_text"]; bx = boxed_all(text)
    out["n_tok"] = n; out["think_tok"] = te
    final = final_of(text)
    if te < 0 or final is None:
        return out
    # decoded tokens of <think> with the token index of every char; the same stripping as answer_feats
    pieces = [D[x] for x in gid[:te]]
    tok_of = np.repeat(np.arange(te), [len(s) for s in pieces])
    think = "".join(pieces)
    keepc = np.array([not (c.isspace() or c == "$") for c in think], dtype=bool)
    stripped = "".join(c for c, k in zip(think, keepc) if k); tok_s = tok_of[keepc]
    pat = re.escape(final) if not NUM.fullmatch(final) else r"(?<![\d.])" + re.escape(final) + r"(?![\d])"
    hits = [m for m in re.finditer(pat, stripped)] if final else []
    if hits:
        ta = int(tok_s[hits[0].start()]); ta_end = int(tok_s[hits[0].end() - 1])
        out["moment_char"] = hits[0].start() / max(len(stripped), 1)
    else:
        ta = ta_end = te; out["moment_char"] = 1.0
    out["moment_tok"] = ta / max(te, 1); out["found"] = int(bool(hits))
    # phases
    idx = np.arange(n)
    sel = lambda a, b: P[(idx >= a) & (idx < b) & keep]
    out["R8_think"] = R(sel(0, te)); out["R8_search"] = R(sel(0, ta)); out["R8_check"] = R(sel(ta, te)); out["R8_post"] = R(sel(te + 1, n))
    out["R8_check_over_search"] = out["R8_check"] / out["R8_search"] if np.isfinite(out["R8_check"] * out["R8_search"]) else np.nan
    out["R8_check_minus_think"] = out["R8_check"] - out["R8_think"] if np.isfinite(out["R8_check"] * out["R8_think"]) else np.nan
    for W in (512, 1024):
        a = R(sel(ta - W, ta), min_tok=W) if ta >= W else np.nan
        b = R(sel(ta, ta + W), min_tok=W) if ta + W <= te else np.nan
        out[f"R8_before{W}"], out[f"R8_after{W}"] = a, b
        out[f"R8_after_minus_before{W}"] = b - a if np.isfinite(a * b) else np.nan
    # R of a short piece is lower by itself (the slow wander is not seen whole), so compare equal windows:
    # right after the answer, a window as long as the search phase
    am = R(sel(ta, 2 * ta)) if 2 * ta <= te else np.nan
    out["R8_after_matched"] = am
    out["R8_after_matched_minus_search"] = am - out["R8_search"] if np.isfinite(am * out["R8_search"]) else np.nan
    out["R8_last1024"] = R(sel(te - 1024, te), min_tok=1024) if te >= 1024 else np.nan
    out["log_search"] = np.log1p(ta); out["log_check"] = np.log1p(te - ta); out["log_post"] = np.log1p(n - te - 1)
    # holding the answer: repeats, other candidates after the first appearance, final decision moment
    a_char = hits[0].start() if hits else len(stripped)
    out["repeats_after"] = len(hits) - 1 if hits else 0
    out["repeats_after_per1k"] = (len(hits) - 1) / max(te - ta, 1) * 1000 if hits else 0.0
    st = [(m.start(), value(m.group(1))) for m in STATE.finditer(think)] + [(k, norm(v)) for k, v in boxed_all(think)]
    st = sorted((int(tok_of[min(k, len(tok_of) - 1)]), v) for k, v in st if v)
    after = [(g, v) for g, v in st if g >= ta]
    other = [(g, v) for g, v in after if not same(v, final)]
    out["cands_after"] = len(after); out["other_after"] = len(other); out["other_distinct_after"] = len({v for _, v in other})
    out["other_after_per1k"] = len(other) / max(te - ta, 1) * 1000
    vals = [v for _, v in after]
    out["switch_after"] = sum(not same(a, b) for a, b in zip(vals[1:], vals[:-1]))
    last_other = max([g for g, _ in other], default=ta)
    out["decision_rel"] = last_other / max(te, 1)                 # last time another candidate was stated
    out["decided_share_of_check"] = (te - last_other) / max(te - ta, 1)
    out["other_before"] = sum(1 for g, v in st if g < ta and not same(v, final))
    # confidence on the answer tokens at the first appearance and in the final \boxed
    def conf(a, b, tag):
        if a >= n or b < a:
            return
        lps, ents, margins = [], [], []
        for g in range(a, min(b, n - 1) + 1):
            lp_tok, lp = logp_at(lg, tid, g, gid[g]); lps.append(lp_tok)
            p = np.exp(lp); ents.append(float(-(p * lp).sum())); margins.append(float(np.sort(lg[g])[-1] - np.sort(lg[g])[-2]))
        lps = np.maximum(np.array(lps), -20)
        out[f"conf_{tag}_mean_logp"] = float(lps.mean()); out[f"conf_{tag}_min_p"] = float(np.exp(lps.min()))
        out[f"conf_{tag}_first_p"] = float(np.exp(lps[0])); out[f"conf_{tag}_ent"] = float(np.mean(ents)); out[f"conf_{tag}_margin"] = float(np.mean(margins))
    if hits:
        conf(ta, ta_end, "first")
    full = "".join(D[x] for x in gid); fb = boxed_all(full)
    if fb:
        c0 = fb[-1][0] + 7; c1 = c0 + max(len(fb[-1][1]), 1) - 1
        tof = np.repeat(np.arange(n), [len(D[x]) for x in gid])
        if c1 < len(tof):
            conf(int(tof[c0]), int(tof[c1]), "boxed")
    if f"conf_first_mean_logp" in out and f"conf_boxed_mean_logp" in out:
        out["conf_boxed_minus_first"] = out["conf_boxed_mean_logp"] - out["conf_first_mean_logp"]
    # latent pressure: at number starts before the answer, probability of the answer's first digit vs its usual share
    if final and final[0].isdigit():
        d0 = [k for k, s in enumerate(D[:300]) if s == final[0]]
        d0 = d0[0] if d0 else None
        starts = [g for g in range(1, ta) if isdig[gid[g]] and not isdig[gid[g - 1]]]
        allst = [g for g in range(1, te) if isdig[gid[g]] and not isdig[gid[g - 1]]]
        if d0 is not None and len(starts) >= 20 and allst:
            base = np.mean([gid[g] == d0 for g in allst])
            pr = np.array([np.exp(logp_at(lg, tid, g, d0)[0]) for g in starts])
            out["latent_pressure"] = float(pr.mean() / max(base, 1e-3))
            emitted = np.array([gid[g] == d0 for g in starts])
            out["latent_nearmiss_share"] = float(((pr >= 0.2) & ~emitted).mean())
    return out


def main(gdir, tdir, out_csv):
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(gdir, "g*.npz")))
    jobs = [(f, os.path.join(tdir, "t" + os.path.basename(f)[1:])) for f in files]
    rows = Parallel(n_jobs=int(os.environ.get("JOBS", "8")))(delayed(task)(g, t) for g, t in jobs)
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["task_id"] + keys)
        for r in rows:
            w.writerow([idx[r["i"]]] + [r.get(k, "") for k in keys])
    print("%d tasks -> %s  %.0fs" % (len(rows), out_csv, time.time() - t0))


if __name__ == "__main__":
    main(*sys.argv[1:4])
