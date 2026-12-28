"""Exp 41, submission check on CPU / the local GPU: the server feature pipeline (solutions/geometry-final/featpipe.py) on the saved traces
of training tasks gives the values of the training tables, and the final models give the same answers.
Olmo / Skywork / Qwen: traces from the saved last-layer states ($AIMO_DATA/lastlayer/<net>/<task>.npz: bf16 bits, token ids,
origin), the generated text decoded as the server does it, logits from the saved final norm and head (logits_last.py convention);
every needed raw column of the main model is compared with the table; the files get the training numbers (same surrogate seeds) or
other numbers (seeds as on the server).
DeepSeek: no raw states on disk (x7k on Kaggle); main_model.inputs on the training g npz and the decoded text against the training X8.
Options as name=value: model=<pkl> another artifact than solutions/geometry-final/artifacts/final_<net>.pkl (e.g. the sum3 version of
Skywork in final-models); device=cpu everything on the CPU (logits: the fp16 head product of the GPU emulated in float32, rounded to fp16).
usage: verify41.py <net> [n_tasks] [seeds: train|server] [model=<pkl>] [device=cuda|cpu]"""
import os, sys, json, glob, time, shutil, pickle, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SOL = os.path.join(ROOT, "solutions", "geometry-final"); B = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer")
sys.path.insert(0, SOL); sys.path.insert(0, HERE)
import corpus41 as C

PLUS = {"olmo": 0, "skywork": 0, "qwen": 1}


def decode(net, tok_json, ids, meta):
    """the generated text as the server writes it: tokenizers decode of the generated ids, special tokens kept"""
    from tokenizers import Tokenizer
    return Tokenizer.from_file(tok_json).decode(ids.tolist(), skip_special_tokens=False)


def logits_fn_of(net, device="cuda"):
    import torch
    lm = os.path.join(B, net + "-lmhead"); f = os.path.join(lm, "lm_head_bf16.npy")
    f = f if os.path.exists(f) else os.path.join(lm, "embed_tokens_bf16.npy")
    E = torch.from_numpy(np.load(f).view(np.int16)).view(torch.bfloat16).to(device).half()
    E = E if device == "cuda" else E.float()
    w = torch.from_numpy((np.load(os.path.join(lm, "norm_bf16.npy")).astype(np.uint32) << 16).view(np.float32)).to(device)
    w = (1 + w) if PLUS[net] else w

    def fn(x):
        x = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w
        if device == "cuda":
            return (x.half() @ E.T).float()
        return (x.half().float() @ E.T).half().float()
    return fn


def table_values(net, ids, cols):
    import screen19 as S19, loo32 as L
    tid, _, _, data = S19.load_tables(os.path.join(B, net + "-tab")); pos = {t: i for i, t in enumerate(tid)}
    keys, Tm = L.text_rows(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "experiments", "geometry", "32-olmo-holdout"), tid, net)
    out = {}
    for c in cols:
        v = Tm[keys.index(c[3:])] if c.startswith("T: ") else data[c]
        out[c] = np.array([v[pos[i]] for i in ids])
    return out


def main(net, n=6, seeds="train", model=None, device="cuda"):
    import featpipe
    t0 = time.time(); n = int(n)
    fm = pickle.load(open(model or os.path.join(SOL, "artifacts", "final_%s.pkl" % net), "rb"))["model"]; cols = fm.raw_columns()
    print("%s %s: %d columns, device %s" % (net, fm.version, len(cols), device), flush=True)
    tok = C.tok_json(net); corpus = os.path.join(SOL, "corpus", net)
    lab = {r["task_id"]: r for r in __import__("csv").DictReader(open(os.path.join(ROOT, "experiments", "labels", "02-regraded-20261031", "org-style", "org-%s.csv" % net), encoding="utf-8"))}
    if net == "deepseek":
        return deepseek(n, fm, tok, lab)
    idx = json.load(open(os.path.join(B, net + "-geom", "index.json"))); T = json.load(open(os.path.join(B, "texts.json"), encoding="utf-8"))
    non = [r for r in idx if lab[r["task_id"]]["org_hard_0.20"] == "nonrobust"]; rob = [r for r in idx if lab[r["task_id"]]["org_hard_0.20"] != "nonrobust"]
    pick = non[:max(2, n // 3)] + rob[::max(1, len(rob) // (n - max(2, n // 3)))][:n - max(2, n // 3)]
    traces = []
    for r in pick:
        z = np.load(os.path.join(B, net, r["task_id"] + ".npz")); meta = json.loads(str(z["meta"])); g = z["origin"] == 1
        text = decode(net, tok, z["token_ids"][g], meta)
        if net == "qwen":
            print("  qwen saved text == decoded:", meta.get("generated_text") == text, flush=True)
            text = meta.get("generated_text", text)
        traces.append(dict(task_id=r["task_id"], problem=T[r["task_id"]], ids=z["token_ids"], origin=z["origin"], bits=z["final_bits"],
                           generated_text=text))
    work = tempfile.mkdtemp(prefix="feat41_%s_" % net)
    raw = featpipe.features(net, traces, cols, corpus, tok, logits_fn_of(net, device), work, jobs=8, device=device,
                            indices=[r["i"] for r in pick] if seeds == "train" else None,
                            log=lambda **k: print("  LOG", k, flush=True))
    ids = [r["task_id"] for r in pick]; ref = table_values(net, ids, cols)
    bad = []
    for c in cols:
        a, b = raw[c], ref[c]; ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-3 * np.maximum(1, np.abs(b)))
        if not ok.all():
            bad.append((c, np.round(a, 4).tolist(), np.round(b, 4).tolist()))
    pa, pb = fm.proba(raw), fm.proba(ref)
    print("%s: %d tasks (%d nonrobust), %d columns, equal %d, different %d; %.0fs" % (net, len(ids), len(non[:max(2, n // 3)]), len(cols),
          len(cols) - len(bad), len(bad), time.time() - t0))
    dev = {c: np.nanmax(np.abs(raw[c] - ref[c]) / np.maximum(1, np.abs(ref[c]))) if np.isfinite(raw[c] - ref[c]).any() else np.nan for c in cols}
    nan_same = all((np.isnan(raw[c]) == np.isnan(ref[c])).all() for c in cols)
    print("  max |pipeline - table| / max(1, |table|) over the columns %.1e (%s); nan in the same places: %s" % (
        np.nanmax(list(dev.values())), max(dev, key=lambda c: -1 if np.isnan(dev[c]) else dev[c]), nan_same))
    for c, a, b in bad:
        print("  DIFF %-40s pipeline %s | table %s" % (c, a, b))
    print("  P(nonrobust) pipeline %s\n  P(nonrobust) table    %s\n  answers equal %d / %d" % (np.round(pa, 3).tolist(), np.round(pb, 3).tolist(),
          sum(x == y for x, y in zip(fm.is_robust(raw), fm.is_robust(ref))), len(ids)))
    shutil.rmtree(work, ignore_errors=True)


def deepseek(n, fm, tok, lab):
    sys.path.insert(0, HERE); os.environ["AIMO_TOK_JSON"] = tok; os.environ["AIMO_T6"] = os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20", "types6.npy")
    import main_model as MM, final41 as F
    w = F.world("deepseek"); ids = list(w["c"]["ids"]); X8 = w["X8"]
    idx = json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-meta", "index.json"))); same_t = 0; d = []
    for r in idx[:n * 5:5]:
        g = os.path.join(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-geom"), "g%03d.npz" % r["i"]); t = np.load(os.path.join(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20"), "t%03d.npz" % r["i"]), allow_pickle=True)
        meta = json.loads(str(t["meta"])); gen = t["token_roles"] == 1; text = decode("deepseek", tok, t["input_ids"][gen], meta)
        same_t += text == meta["generated_text"]
        x = MM.inputs(g, meta["generated_text"]); ref = X8[ids.index(r["task_id"])]
        d.append(np.nanmax(np.abs(x - ref)))
    print("deepseek: %d tasks; decoded text == saved %d; max |inputs - training X8| %s" % (len(d), same_t, np.round(d, 6).tolist()))


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if "=" not in a], **dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a))
