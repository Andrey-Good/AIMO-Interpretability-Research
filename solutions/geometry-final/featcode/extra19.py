"""Wave 1 (exp 19): features that the DeepSeek scripts do not give for another model, and the per-task vectors for the wave-1
models (Q-only, phases, states at key points). No labels used (the gold answer only says whether the trace is correct).
Tables (one row per task):
  fx_text.csv   - problem text: tokens, characters, how many numbers, longest number, LaTeX, source (text_ / src_);
                  answer: digits and size of the final answer, answer already in the problem, trace correct;
                  lengths of <think> and of the answer part; hesitation words per 1000 words; blank-line steps per 1000 tokens;
                  feats10.answer_feats with the final-answer fallback (candidates, switches, moment)
  fx_logits.csv - full-vocabulary logits (logits_last.py): entropy and surprise (-log p of the written token) of generated
                  positions: mean, median, p90, share > 1 nat, R_w of both series, <think> vs answer part, last 64 tokens,
                  burst share, lag-1 autocorrelation; top-1 margin from the top-20
  fx_R.csv      - R8 in full dimension (z-scored, 8 block offsets averaged), without z-scoring (raw), full-dimension <think> only
Vectors (vectors.npz, [tasks, H] each, z-scored with the corpus mean/sd): prompt mean and sd, last prompt token, </think> token,
answer part mean, last token, <think> mean and sd.
usage: extra19.py <geom_dir> <states_dir> <logits_dir> <proj_dir> <gold.json> <out_dir>"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("AIMO_FINAL_FALLBACK", "1")
import csv, json, re, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import _slow_ratio
from feats10 import answer_feats, final_of, norm, same, NUM

HES = ("wait", "hmm", "but", "alternatively", "actually", "let me", "double-check", "verify", "check", "however", "maybe")


def write(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)


def text_feats(tid, text, problem, gold, n_think, n_after, n_gen, n_prompt, n_steps):
    f = {"task_id": tid, "prompt_tok_log": np.log(max(n_prompt, 1)), "prompt_chars_log": np.log(max(len(problem), 1))}
    nums = NUM.findall(problem.replace(",", ""))
    f["prompt_n_numbers"] = len(nums); f["prompt_max_digits"] = max((len(x.strip("-").split(".")[0]) for x in nums), default=0)
    f["prompt_latex_share"] = (problem.count("\\") + problem.count("$")) / max(len(problem), 1)
    f["source_text"] = int(tid.startswith("text_"))
    final = final_of(text)
    f["ans_digits"] = len(re.sub(r"\D", "", final)) if final else np.nan
    try:
        f["ans_log10"] = float(np.log10(abs(float(final)) + 1)) if final and NUM.fullmatch(final) else np.nan
    except ValueError:
        f["ans_log10"] = np.nan
    f["ans_in_prompt"] = int(bool(final) and NUM.fullmatch(final or "") is not None and
                             re.search(r"(?<![\d.])" + re.escape(final) + r"(?![\d])", problem.replace(",", "")) is not None)
    f["trace_correct"] = float(same(final, norm(str(gold)))) if final else 0.0
    f["think_tok_log"] = np.log(max(n_think, 1)); f["after_tok_log"] = np.log1p(n_after); f["think_share"] = n_think / max(n_gen, 1)
    think = text.split("</think>")[0].lower(); nw = max(len(re.findall(r"[a-z]+", think)), 1)
    for h in HES:
        f["hes_" + h.replace(" ", "_").replace("-", "_")] = 1000 * len(re.findall(r"\b" + re.escape(h) + r"\b", think)) / nw
    f["hes_all"] = sum(f["hes_" + h.replace(" ", "_").replace("-", "_")] for h in HES)
    f["steps_per1k"] = 1000 * n_steps / max(n_gen, 1)
    for k, v in answer_feats(text).items():
        f["af_" + k] = v
    return f


def series_feats(x, tag):
    f = {}
    x = x[np.isfinite(x)].astype(np.float64)
    if len(x) < 64:
        return f
    f[tag + "_mean"] = x.mean(); f[tag + "_median"] = np.median(x); f[tag + "_p90"] = np.percentile(x, 90)
    f[tag + "_gt1"] = float((x > 1).mean())
    for w in (4, 8, 16, 64):
        f[f"{tag}_R{w}"] = _slow_ratio(x[:, None], w)
    e = x - x.mean(); f[tag + "_acf1"] = float((e[1:] * e[:-1]).mean() / max((e * e).mean(), 1e-12))
    B = len(x) // 64
    if B >= 4:
        bs = np.sort(x[:B * 64].reshape(B, 64).sum(1))[::-1]; f[tag + "_top5_share64"] = float(bs[:max(1, B // 20)].sum() / bs.sum())
    return f


def logit_feats(tid, t, te):
    roles = t["token_roles"]; nxt = np.r_[roles[1:] == 1, False]          # position p predicts token p + 1
    ent = t["ent_full"].astype(np.float64)[nxt]; sur = -t["logp_next"].astype(np.float64)[nxt]
    f = {"task_id": tid}; f.update(series_feats(ent, "ent")); f.update(series_feats(sur, "sur"))
    if 0 < te < len(ent) - 16:
        f["ent_think_mean"] = ent[:te].mean(); f["ent_after_mean"] = ent[te + 1:].mean(); f["ent_after_minus_think"] = f["ent_after_mean"] - f["ent_think_mean"]
    f["ent_last64"] = ent[-64:].mean(); f["sur_last64"] = np.nanmean(sur[-64:])
    lg = (t["top20_logits"][nxt][:, :2].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    mg = lg[:, 0] - lg[:, 1]; f["margin_mean"] = mg.mean(); f["margin_median"] = np.median(mg); f["margin_lt1"] = float((mg < 1).mean())
    return f


def slow_ratio_lowmem(P, w=8):
    """features._slow_ratio for a large [n, H] float32 array, without full-size float64 temporaries (CPU)"""
    B = len(P) // w
    if B < 2:
        return np.nan
    M = P[:B * w].reshape(B, w, -1).mean(1, dtype=np.float64)
    s1 = np.zeros(P.shape[1]); s2 = np.zeros(P.shape[1])
    for a in range(0, len(P), 8192):
        c = P[a:a + 8192].astype(np.float64); s1 += c.sum(0); s2 += (c * c).sum(0)
    return float(w * M.var(0).sum() / (s2 / len(P) - (s1 / len(P)) ** 2).sum())


def r_full(Z, keep):
    Zk = Z[keep]                                     # one copy of the kept rows; the 8 offsets are views of it
    return float(np.mean([slow_ratio_lowmem(Zk[s:], 8) for s in range(8)]))


def main(gdir, sdir, tdir, pdir, gold_json, out):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    idx = json.load(open(os.path.join(gdir, "index.json")))
    gold = {g["task_id"]: g["answer"] for g in json.load(open(gold_json, encoding="utf-8"))["answers"]}
    a = np.load(os.path.join(pdir, "aux.npz")); mu = a["mu"].astype(np.float32); sd = np.maximum(a["sd"], 1e-4).astype(np.float32)
    nan = np.full(len(mu), np.nan, np.float32)
    T, L, R, V = [], [], [], {k: [] for k in ("prompt_mean", "prompt_sd", "last_prompt", "think_end", "after_mean", "last_tok", "think_mean", "think_sd")}
    for r in idx:
        i, tid = r["i"], r["task_id"]
        g = np.load(os.path.join(gdir, "g%03d.npz" % i)); t = np.load(os.path.join(tdir, "t%03d.npz" % i), allow_pickle=True)
        meta = json.loads(str(t["meta"])); s = np.load(os.path.join(sdir, tid + ".npz"))
        roles = g["roles"]; te = int(g["think_end_pos"]); n_gen = int((roles == 1).sum()); n_prompt = int((roles == 0).sum())
        n_think = te if te >= 0 else n_gen; n_after = n_gen - n_think - 1 if te >= 0 else 0
        T.append(text_feats(tid, meta["generated_text"], meta["original_text"], gold.get(tid, ""), n_think, n_after, n_gen, n_prompt, len(g["step_bounds"])))
        L.append(logit_feats(tid, t, te))
        assert (roles[:n_prompt] == 0).all() and (roles[n_prompt:] == 1).all()       # prompt first, then the generation
        x = (s["final_bits"].astype(np.uint32) << 16).view(np.float32); keep = g["keep36"]
        rr = {"task_id": tid, "R8_raw": r_full(x[n_prompt:], keep)}
        x -= mu; x /= sd                                                                    # z-score in place
        Zp, Zg = x[:n_prompt], x[n_prompt:]
        rr["R8_full"] = r_full(Zg, keep); rr["R8_full_think"] = r_full(Zg[:n_think], keep[:n_think]) if n_think >= 256 else np.nan
        P = g["proj36"].astype(np.float64)[keep]; rr["R8_proj"] = float(np.mean([_slow_ratio(P[s0:], 8) for s0 in range(8)]))
        rr["R8_last4096"] = float(np.mean([_slow_ratio(P[-4096:][s0:], 8) for s0 in range(8)]))      # as confirm_r8 (DeepSeek AUC 0.82)
        R.append(rr)
        V["prompt_mean"].append(Zp.mean(0)); V["prompt_sd"].append(Zp.std(0)); V["last_prompt"].append(Zp[-1].copy())
        V["think_end"].append(Zg[te].copy() if te >= 0 else nan)
        V["after_mean"].append(Zg[te + 1:][keep[te + 1:]].mean(0) if te >= 0 and n_after > 0 else nan)
        Zt = Zg[:n_think][keep[:n_think]]; V["last_tok"].append(Zg[-1].copy()); V["think_mean"].append(Zt.mean(0)); V["think_sd"].append(Zt.std(0))
        if i % 25 == 0:
            print("%d/%d %s %.0fs" % (i + 1, len(idx), tid, time.time() - t0), flush=True)
    write(T, os.path.join(out, "fx_text.csv")); write(L, os.path.join(out, "fx_logits.csv")); write(R, os.path.join(out, "fx_R.csv"))
    np.savez(os.path.join(out, "vectors.npz"), ids=np.array([r["task_id"] for r in idx]),
             **{k: np.stack(v).astype(np.float32) for k, v in V.items()})
    print("DONE %d tasks %.0fs" % (len(idx), time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
