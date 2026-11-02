"""Exp 46: cheap new features of the beginning of a reasoning, from the files the server pipeline already writes for a (cut) trace:
the logit file t*.npz (entropy, surprise, top-1 margin), the geometry file g*.npz (proj36, keep36, steps, </think>, boxed) and the
generated text. Every value is a function of the cut trace alone (no corpus reference), so the server computes it the same way.
  n46_gen_log, n46_eos (the trace ended with an end token within the cut), n46_think_closed, n46_boxed_n
  entropy / surprise / margin of the generated positions: mean of the first 256 / 1024 tokens and of all, slope of 256-token
    window means against window number (per 1000 windows), sd of the window means, last window - first window, share > 2 nats;
    ent20 = entropy of the softmax over the top-20 logits (DeepSeek has no full-vocabulary entropy; all networks get it)
  state drift (proj36 of kept tokens): mean step |p[t+1] - p[t]|, its slope over windows; 64-token block means: mean jump,
    straightness (|last - first| / path), radius of gyration, slope of the jumps
  text: per 1000 words of the <think> part - self-checks (wait, hmm, let me check / verify, double-check, actually, mistake, wrong,
    recheck, alternatively, no,), their rate in the second half minus the first, 'answer is' / boxed candidates, distinct numbers
usage: new46.py <cut_dir> [jobs]    -> <cut_dir>/tables/n46.csv"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, json, re
import numpy as np
from joblib import Parallel, delayed

CHECK = ("wait", "hmm", "let me check", "let me verify", "double-check", "double check", "actually", "mistake", "wrong", "recheck",
         "re-check", "alternatively", "no,", "verify", "but wait")
END = ("<|endoftext|>", "<|im_end|>", "<｜end▁of▁sentence｜>", "</s>", "<|end_of_text|>")


def slope(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 3:
        return np.nan
    return float(np.polyfit(np.arange(len(v)) / (len(v) - 1), v, 1)[0])     # change over the whole cut


def series(f, x, tag, W=256):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 32:
        return
    f[tag + "_m256"] = x[:256].mean(); f[tag + "_m1024"] = x[:1024].mean(); f[tag + "_mall"] = x.mean()
    nw = len(x) // W
    if nw >= 2:
        wm = x[:nw * W].reshape(nw, W).mean(1)
        f[tag + "_wslope"] = slope(wm); f[tag + "_wsd"] = wm.std(); f[tag + "_wlast_first"] = wm[-1] - wm[0]


def task(r, R):
    i, tid = r["i"], r["task_id"]; f = {"task_id": tid}
    tp = os.path.join(R, "logits", "t%03d.npz" % i); gp = os.path.join(R, "geom", "g%03d.npz" % i)
    if not (os.path.exists(tp) and os.path.exists(gp)):
        return f
    t = np.load(tp, allow_pickle=True); m = json.loads(str(t["meta"])); text = m["generated_text"]
    roles = t["token_roles"]; nxt = np.r_[roles[1:] == 1, False]; ng = int((roles == 1).sum())
    f["n46_gen_log"] = np.log(max(ng, 1)); f["n46_eos"] = float(any(text.rstrip().endswith(e) for e in END))
    if "ent_full" in t.files:
        ent = t["ent_full"].astype(np.float64)[nxt]; series(f, ent, "n46_ent"); f["n46_ent_gt2"] = float((ent > 2).mean()) if len(ent) else np.nan
        sur = -t["logp_next"].astype(np.float64)[nxt]; series(f, sur, "n46_sur")
    lg = (t["top20_logits"][nxt].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if len(lg):
        p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        series(f, -(p * np.log(np.clip(p, 1e-12, 1))).sum(1), "n46_ent20"); series(f, lg[:, 0] - lg[:, 1], "n46_margin")
        f["n46_top1p_lt05"] = float((p[:, 0] < 0.5).mean())
    g = np.load(gp); f["n46_think_closed"] = float(int(g["think_end_pos"]) >= 0); f["n46_boxed_n"] = float(len(g["boxed_pos"]))
    P = g["proj36"].astype(np.float64)[g["keep36"]]
    if len(P) >= 128:
        d = np.linalg.norm(np.diff(P, axis=0), axis=1); series(f, d, "n46_speed")
        nb = len(P) // 64; M = P[:nb * 64].reshape(nb, 64, -1).mean(1)
        if nb >= 3:
            j = np.linalg.norm(np.diff(M, axis=0), axis=1); f["n46_bjump"] = j.mean(); f["n46_bjump_slope"] = slope(j)
            f["n46_straight"] = np.linalg.norm(M[-1] - M[0]) / max(j.sum(), 1e-9)
            f["n46_gyr"] = float(np.sqrt(((M - M.mean(0)) ** 2).sum(1).mean()))
            f["n46_gyr_first8"] = float(np.sqrt(((M[:8] - M[:8].mean(0)) ** 2).sum(1).mean()))
    f["n46_steps_per1k"] = 1000 * len(g["step_bounds"]) / max(ng, 1)
    think = text.split("</think>")[0].lower(); words = re.findall(r"[a-z]+", think); nw = max(len(words), 1)
    pat = lambda h: (r"\b" if h[0].isalpha() else "") + re.escape(h)
    tot = sum(len(re.findall(pat(h), think)) for h in CHECK)
    f["n46_check_per1k"] = 1000 * tot / nw
    half = len(think) // 2; a, b = think[:half], think[half:]
    ra = sum(len(re.findall(r"\b" + re.escape(h), a)) for h in CHECK if h[0].isalpha()) / max(len(re.findall(r"[a-z]+", a)), 1)
    rb = sum(len(re.findall(r"\b" + re.escape(h), b)) for h in CHECK if h[0].isalpha()) / max(len(re.findall(r"[a-z]+", b)), 1)
    f["n46_check_trend"] = 1000 * (rb - ra)
    f["n46_wait_per1k"] = 1000 * len(re.findall(r"\bwait\b", think)) / nw
    f["n46_cand_per1k"] = 1000 * (len(re.findall(r"answer is", think)) + think.count("\\boxed")) / nw
    f["n46_numbers_distinct_log"] = np.log1p(len(set(re.findall(r"\d+(?:\.\d+)?", think))))
    f["n46_numbers_per1k"] = 1000 * len(re.findall(r"\d+(?:\.\d+)?", think)) / nw
    f["n46_question_per1k"] = 1000 * think.count("?") / nw
    return f


def main(R, jobs=4):
    idx = json.load(open(os.path.join(R, "geom", "index.json")))
    rows = Parallel(n_jobs=int(jobs))(delayed(task)(r, R) for r in idx)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(R, "tables", "n46.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print("n46", R, len(rows), "tasks", len(keys) - 1, "columns")


if __name__ == "__main__":
    main(*sys.argv[1:])
