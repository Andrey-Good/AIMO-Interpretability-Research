"""Exp 10 (own ideas; no labels are used to build anything):
(a) slow axes of layer 36: generalised eigenvectors of the corpus 'slow' (8-token block means) vs 'total' covariance, i.e. the
    directions where paths drift most smoothly. Per task: R8 inside the top-k slow axes and outside them, share of variance there,
    dwell times on the slowest axis. Corpus: which tokens sit at the two ends of the slowest axes.
(b) answer hesitation in the text: candidate answers the model states inside <think> ("answer is X", \\boxed{X}) vs the final \\boxed answer.
(c) burstiness of the model's own uncertainty: R_w of the per-token entropy / surprise series (top-20 logits).
usage: feats10.py <geom_dir> <logits_dir> <out.csv> <axes.json> [--limit N]"""
import os, sys, glob, csv, json, re, time, numpy as np
from fractions import Fraction
from scipy.linalg import eigh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import _slow_ratio, T6, WAIT, TOK_JSON
from feats08 import T7, bf16

KS = (1, 3, 10, 30)


def mats(path):
    z = np.load(path); P = z["proj36"].astype(np.float64)[z["keep36"]]; P -= P.mean(0)
    B = len(P) // 8; M = P[:B * 8].reshape(B, 8, -1).mean(1); M -= M.mean(0)
    return P.T @ P / len(P), 8 * M.T @ M / B


# ---------------- (b) answers stated in the text ----------------
def boxed_all(s):
    out, i = [], s.find("\\boxed{")
    while i >= 0:
        j = k = i + 7; d = 1
        while k < len(s) and d:
            d += {"{": 1, "}": -1}.get(s[k], 0); k += 1
        out.append((i, s[j:k - 1])); i = s.find("\\boxed{", k)
    return out


def final_of(text):
    """final answer: the last \\boxed{} of the text. Models that rarely box (Qwen3.5; set AIMO_FINAL_FALLBACK=1): otherwise the
    last number of the part after </think>, after its last word 'answer' if any (as lastlayer/feats_other.final_answer)"""
    bx = boxed_all(text)
    if bx:
        return norm(bx[-1][1])
    if os.environ.get("AIMO_FINAL_FALLBACK") != "1" or "</think>" not in text:
        return None
    tail = text.split("</think>")[-1]; k = tail.lower().rfind("answer"); part = tail[k:] if k >= 0 else tail
    part = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", part); part = re.sub(r"(?<=\d),(?=\d{3}\b)", "", part)
    m = NUM.findall(part)
    return m[-1] if m else None


def norm(a):
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    a = re.sub(r"\\left|\\right|\\[,;!]|\\quad|[\s$]", "", a).rstrip(".")
    return a


NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")
STATE = re.compile(r"(?:answer|result)\s+(?:is|should be|would be|must be|will be|=|:)\s*([^\n]{1,60})", re.I)


def value(chunk):
    """first answer-like token of a statement: a number if one starts it, else the first word/expression"""
    c = re.sub(r"^(?:[:=\s]|\$|\\\(|\\\[)+", "", chunk.strip())
    c = re.sub(r"^\\boxed\{", "", c)
    m = NUM.match(c)
    if m:
        return m.group(0)
    w = norm(re.split(r"[\s,;]|\.\s|\.$", c)[0])
    return w if re.search(r"\d|\\", w) or len(w) == 1 else ""


def num(a):
    try:
        return Fraction(a)
    except (ValueError, ZeroDivisionError):
        m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", a)
        return Fraction(int(m.group(1)), int(m.group(2))) if m and int(m.group(2)) else None


def same(a, b):
    if a == b:
        return True
    x, y = num(a), num(b)
    return x is not None and x == y


def answer_feats(text):
    f = dict.fromkeys(["cand_n", "cand_distinct", "cand_agree", "cand_first_final_rel", "cand_switch", "final_first_rel"], np.nan)
    if "</think>" not in text:
        return f
    think = text.split("</think>")[0]; final = final_of(text)
    if final is None:
        return f
    n = max(len(think), 1)
    st = [(m.start(), value(m.group(1))) for m in STATE.finditer(think)] + [(i, norm(v)) for i, v in boxed_all(think)]
    st = sorted([(i, v) for i, v in st if v])
    f["cand_n"] = len(st); f["cand_distinct"], f["cand_switch"], f["cand_first_final_rel"] = 0, 0, 1.0
    if st:
        vals = [v for _, v in st]; eq = [same(v, final) for v in vals]
        f["cand_distinct"] = len({v for v in vals}); f["cand_agree"] = float(np.mean(eq))
        f["cand_first_final_rel"] = next((i / n for (i, _), e in zip(st, eq) if e), 1.0)
        f["cand_switch"] = sum(a != b for a, b in zip(vals[1:], vals[:-1]))
    pat = re.escape(final) if not NUM.fullmatch(final) else r"(?<![\d.])" + re.escape(final) + r"(?![\d])"
    mm = re.search(pat, re.sub(r"[\s$]", "", think)) if final else None
    f["final_first_rel"] = mm.start() / max(len(re.sub(r"[\s$]", "", think)), 1) if mm else 1.0
    return f


# ---------------- (c) uncertainty series ----------------
def unc_feats(t, keep):
    gen = np.where(t["token_roles"] == 1)[0]; gen = gen[gen + 1 < len(t["input_ids"])]
    lg = bf16(t["top20_logits"][gen]); p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
    hit = t["top20_token_ids"][gen] == t["input_ids"][gen + 1][:, None]
    nll = np.where(hit.any(1), -np.log(np.clip((p * hit).sum(1), 1e-12, 1)), -np.log(p.min(1)))
    f = {}
    for nm, s in (("ent", ent), ("nll", nll)):
        for w in (8, 64):
            f[f"{nm}_R{w}"] = _slow_ratio(s[:, None].astype(np.float64), w)
    e = ent - ent.mean(); f["ent_acf1"] = float((e[1:] * e[:-1]).mean() / (e * e).mean())
    Bk = len(ent) // 64; bs = np.sort(ent[:Bk * 64].reshape(Bk, 64).sum(1))[::-1]
    f["ent_top5_share64"] = float(bs[:max(1, Bk // 20)].sum() / bs.sum())
    f["ent_start_ratio"] = float(ent[:256].mean() / ent.mean())
    return f


def work2(a):
    gpath, tdir, V, Q = a; i = int(os.path.basename(gpath)[1:4])
    z = np.load(gpath); keep = z["keep36"]; P = z["proj36"].astype(np.float64)[keep]; P -= P.mean(0)
    g = z["ids"][z["roles"] == 1][keep]
    Ct = P.T @ P / len(P); B = len(P) // 8; M = P[:B * 8].reshape(B, 8, -1).mean(1); M -= M.mean(0); Cs = 8 * M.T @ M / B
    f = {"i": i}
    for k in KS:
        q = Q[k]; ts, tt = np.trace(q.T @ Cs @ q), np.trace(q.T @ Ct @ q)
        f[f"sfa_R8_k{k}"] = ts / tt; f[f"sfa_share_k{k}"] = tt / np.trace(Ct)
        if k >= 10:
            f[f"sfa_R8_rest{k}"] = (np.trace(Cs) - ts) / (np.trace(Ct) - tt)
    lt = eigh(Cs, Ct + 0.01 * np.trace(Ct) / len(Ct) * np.eye(len(Ct)), eigvals_only=True)[::-1]   # the task's own slow modes
    f["own_slow_l1"], f["own_slow_l5"] = lt[0], lt[4]; f["own_slow_n4"] = int((lt > 4).sum())
    f["own_slow_pr"] = float((lt - 1).clip(0).sum() ** 2 / ((lt - 1).clip(0) ** 2).sum())   # how many modes share the excess slowness
    S = P @ V[:, :3]; S = (S - S.mean(0)) / S.std(0)            # task-standardised positions on the 3 slowest axes
    s8 = np.convolve(S[:, 0], np.ones(8) / 8, "valid"); up = s8 > np.median(s8)
    runs = np.diff(np.r_[0, np.where(up[1:] != up[:-1])[0] + 1, len(up)])
    f["sfa1_dwell_mean"] = float(np.log(runs.mean())); f["sfa1_dwell_max_share"] = float(runs.max() / len(up))
    math = np.isin(T6[g], (0, 4)).astype(float)
    f["sfa1_math_corr"] = float(np.corrcoef(S[:, 0], math)[0, 1])
    t = np.load(os.path.join(tdir, "t%03d.npz" % i), allow_pickle=True)
    f.update(answer_feats(json.loads(str(t["meta"]))["generated_text"]))
    f.update(unc_feats(t, keep))
    u, inv = np.unique(g, return_inverse=True)              # per-token sums on the slow axes (for the corpus picture)
    sums = np.zeros((len(u), 3)); np.add.at(sums, inv, S)
    typ = np.zeros((7, 3)); np.add.at(typ, T7[g], S); tcnt = np.bincount(T7[g], minlength=7)
    return f, (u, sums, np.bincount(inv)), (typ, tcnt)


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(sys.argv[1], "g*.npz")))
    if "--limit" in sys.argv:
        files = files[:int(sys.argv[sys.argv.index("--limit") + 1])]
    idx = {r["i"]: r["task_id"] for r in json.load(open(os.environ.get("AIMO_INDEX", os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))))}
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(8) as pool:
        if os.environ.get("AIMO_SLOW_AXES"):          # new tasks (submission): the slow axes of the training corpus
            a_ = np.load(os.environ["AIMO_SLOW_AXES"]); lam, V = a_["lam"], a_["V"]
        else:
            mm = pool.map(mats, files)
            A = sum(cs / np.trace(ct) for ct, cs in mm) / len(mm); Bm = sum(ct / np.trace(ct) for ct, _ in mm) / len(mm)
            lam, V = eigh(A, Bm); lam, V = lam[::-1], V[:, ::-1]      # slowest first; lam = corpus R8 along the axis
            if os.environ.get("AIMO_SAVE_AXES"):
                np.savez(os.environ["AIMO_SAVE_AXES"], lam=lam, V=V)
        Q = {k: np.linalg.qr(V[:, :k])[0] for k in KS}
        print("pass 1 %.0fs, slowest axes R8:" % (time.time() - t0), np.round(lam[:10], 2), "median axis", round(float(np.median(lam)), 2), flush=True)
        res = pool.map(work2, [(p, sys.argv[2], V, Q) for p in files])
    rows = [r[0] for r in res]
    for r in rows:
        r["task_id"] = idx[r["i"]]
    keys = ["i", "task_id"] + [k for k in rows[0] if k not in ("i", "task_id")]
    with open(sys.argv[3], "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    if os.environ.get("AIMO_SLOW_AXES"):              # new tasks: no corpus picture (few tasks, nothing to read)
        sys.exit(0)
    # corpus picture of the slow axes: tokens with the most extreme mean position, and token-type means
    vocab = {i: s for s, i in json.load(open(TOK_JSON, encoding="utf-8"))["model"]["vocab"].items()}
    tot = {}; cnt = {}
    for _, (u, s, c), _ in res:
        for a, b, n in zip(u, s, c):
            tot[a] = tot.get(a, 0) + b; cnt[a] = cnt.get(a, 0) + n
    ids_ = [a for a in cnt if cnt[a] >= 300]; mean = np.array([tot[a] / cnt[a] for a in ids_])
    typ = sum(r[2][0] for r in res); tc = sum(r[2][1] for r in res)
    axes = dict(lam=[round(float(x), 3) for x in lam[:30]], lam_median=float(np.median(lam)),
                type_names=["digit", "letter", "space", "punct", "latex", "other", "hesitation"],
                type_mean=(typ / np.maximum(tc, 1)[:, None]).round(3).tolist(), type_count=tc.tolist())
    for ax in range(3):
        o = np.argsort(mean[:, ax])
        axes[f"axis{ax + 1}_low"] = [(vocab.get(int(ids_[j]), str(ids_[j])), round(float(mean[j, ax]), 2), int(cnt[ids_[j]])) for j in o[:25]]
        axes[f"axis{ax + 1}_high"] = [(vocab.get(int(ids_[j]), str(ids_[j])), round(float(mean[j, ax]), 2), int(cnt[ids_[j]])) for j in o[::-1][:25]]
    json.dump(axes, open(sys.argv[4], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done %d tasks %.0fs" % (len(rows), time.time() - t0))
