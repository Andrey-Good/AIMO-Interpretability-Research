"""Exp 18: the DeepSeek feature set for another model, from its <model>-proj/*.npz (project_last.py) and its own tokenizer.
No labels used. Same definitions as for DeepSeek:
- R8_off0..7: features._slow_ratio(proj[keep][s:], 8) over all generated tokens (main_model.inputs);
- R8_noop_off0..7: the same without math-sign tokens (junk12.kind_of == 'mathop' of the decoded token, as mathop12);
- km4_wid_big_o0..7: k-means K = 4 on the 8-token block means, width of the biggest cluster (split16.split_feats);
- returns on the <think> path (clusters14.one_path, 2 phase-randomised surrogates): sent_sp_tr_old_per1k,
  sent_sp_tr_same_share, p8_sp1_tr_same_dsur (sentences = text_units07.units rebuilt for this tokenizer);
- R4, R16, R32, R64: the same slow-variance share with other block sizes (offset 0);
- moment = feats10.answer_feats rule (first place in <think> where the final answer appears / think length). Qwen almost never
  writes \\boxed (5 of 207), so the final answer = last \\boxed after </think> if any, else the last number of the answer part
  (after the last 'answer' word if there is one); see final_answer().
usage: feats_other.py <proj_dir> <tokenizer.json> <out.csv> [jobs=6] [limit=0]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, glob, json, re, sys, time, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from joblib import Parallel, delayed

EOS_TEXT = ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<|end_of_text|>")
RET = ("sent_sp_tr_old_per1k", "sent_sp_tr_same_share", "p8_sp1_tr_same_dsur")


def tok_tables(tok_json):
    """per token id: math-sign flag (junk12.kind_of), and the sentence-border tables of text_units07 for this vocabulary"""
    from tokenizers import Tokenizer
    from junk12 import kind_of
    j = json.load(open(tok_json, encoding="utf-8"))
    S = {i: s for s, i in j["model"]["vocab"].items()}; S.update({a["id"]: a["content"] for a in j["added_tokens"]})
    tk = Tokenizer.from_file(tok_json); nv = max(S) + 1
    op = np.zeros(nv, bool); NL = np.zeros(nv, bool); END = np.zeros(nv, bool); SPC = np.zeros(nv, bool)
    for i in range(nv):
        op[i] = kind_of(tk.decode([i])) == "mathop"
        s = S.get(i, "")
        NL[i] = "Ċ" in s; END[i] = s.rstrip("Ġ").endswith((".", "?", "!", ".)", ".**", ".$", ".\\]")); SPC[i] = s.startswith(("Ġ", "Ċ"))
    think_end = next(a["id"] for a in j["added_tokens"] if a["content"] == "</think>")
    return dict(op=op, NL=NL, END=END, SPC=SPC, think_end=think_end)


def sentences(gid, T):
    """text_units07.units(gid, 'sent') with this tokenizer's tables"""
    g = np.clip(gid, 0, len(T["NL"]) - 1)
    nxt = np.r_[T["SPC"][g[1:]] | T["NL"][g[1:]], True]
    end = T["NL"][g] | (T["END"][g] & nxt)
    return np.r_[0, np.cumsum(end[:-1])]


def final_answer(text):
    from feats10 import boxed_all, norm, NUM
    for e in EOS_TEXT:
        text = text.replace(e, "")
    if "</think>" not in text:
        return None
    tail = text.split("</think>")[-1]
    bx = boxed_all(tail)
    if bx:
        return norm(bx[-1][1])
    k = tail.lower().rfind("answer")
    part = tail[k:] if k >= 0 else tail
    part = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", part)
    part = re.sub(r"(?<=\d),(?=\d{3}\b)", "", part)
    m = NUM.findall(part)
    return m[-1] if m else None


def moment(text):
    """feats10.answer_feats final_first_rel with final_answer() as the final answer"""
    from feats10 import NUM
    final = final_answer(text)
    if final is None:
        return np.nan, None
    think = text.split("</think>")[0]
    th = re.sub(r"[\s$]", "", think)
    pat = re.escape(final) if not NUM.fullmatch(final) else r"(?<![\d.])" + re.escape(final) + r"(?![\d])"
    mm = re.search(pat, th) if final else None
    return (mm.start() / max(len(th), 1) if mm else 1.0), final


def task(path, T):
    warnings.filterwarnings("ignore")
    from features import _slow_ratio
    from split16 import blocks, split_feats
    from clusters14 import pca, one_path, surrogate
    from sklearn.cluster import KMeans
    t0 = time.time(); tid = os.path.basename(path)[:-4]
    z = np.load(path); P0 = z["proj"].astype(np.float64); keep = z["keep"]; gid = z["ids"]; meta = json.loads(str(z["meta"]))
    n = min(len(P0), len(gid)); P0, keep, gid = P0[:n], keep[:n], gid[:n]
    out = {"task_id": tid, "n_gen": n, "loglen": float(np.log(n))}
    Pk = P0[keep]; op = T["op"][np.clip(gid, 0, len(T["op"]) - 1)]; Pn = P0[keep & ~op]
    out["share_mathop"] = float(op.mean())
    for w in (4, 16, 32, 64):                    # exp 07 check: is 8 tokens still the best block size for this model
        out["R%d" % w] = float(_slow_ratio(Pk, w))
    for s in range(8):
        out["R8_off%d" % s] = float(_slow_ratio(Pk[s:], 8)); out["R8_noop_off%d" % s] = float(_slow_ratio(Pn[s:], 8))
        X = Pk[s:]; M, s2 = blocks(X); tv = X.var(0).sum()
        if len(M) >= 20:
            Y, _ = pca(M, 20); Y = Y / (np.sqrt((Y ** 2).sum(1).mean()) + 1e-12)
            lab = KMeans(4, n_init=4, random_state=0).fit_predict(Y)
            out["km4_wid_big_o%d" % s] = split_feats(M, s2, tv, lab)["wid_big"]
    text = meta.get("generated_text", "")
    out["moment"], fa = moment(text); out["final_answer"] = fa
    te_l = np.where(gid == T["think_end"])[0]; te = int(te_l[0]) if len(te_l) else n
    out["think_tok"] = te; out["has_think_end"] = int(len(te_l) > 0)
    pos = np.where(keep[:te])[0]; P = P0[:te][pos]
    u = sentences(gid, T)[:te]
    s0 = np.r_[0, np.where(np.diff(u) != 0)[0] + 1]; e0 = np.r_[s0[1:], te]; ok = e0 - s0 >= 2
    bounds = {"sent": np.c_[s0[ok], e0[ok]]}
    real = one_path(P, pos, te, bounds, None, None, ("p8", "sent"))
    rng = np.random.default_rng(1000 + int(tid.split("_")[1][:6], 16) % 100000)
    sur = [one_path(surrogate(P, rng), pos, te, bounds, None, None, ("p8",)) for _ in range(2)]
    out["sent_sp_tr_old_per1k"] = real.get("sent_sp_tr_old_per1k", np.nan)
    out["sent_sp_tr_same_share"] = real.get("sent_sp_tr_same_share", np.nan)
    k = "p8_sp1_tr_same"; m = np.nanmean([s.get(k, np.nan) for s in sur])
    out[k] = real.get(k, np.nan); out[k + "_sur"] = m; out[k + "_dsur"] = out[k] - m
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main(pdir, tok_json, out_csv, jobs="6", limit="0"):
    t0 = time.time(); T = tok_tables(tok_json); print("tokenizer tables %.0fs, mathop tokens %d" % (time.time() - t0, T["op"].sum()), flush=True)
    files = sorted([f for f in glob.glob(os.path.join(pdir, "*.npz")) if not f.endswith("aux.npz")], key=lambda f: -os.path.getsize(f))
    if int(limit):
        files = files[-int(limit):]
    rows = Parallel(n_jobs=int(jobs), verbose=5)(delayed(task)(f, T) for f in files)
    rows.sort(key=lambda r: r["task_id"]); keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print("%d tasks -> %s  %.0fs (slowest %.0fs)" % (len(rows), out_csv, time.time() - t0, max(r["seconds"] for r in rows)))


if __name__ == "__main__":
    main(*sys.argv[1:])
