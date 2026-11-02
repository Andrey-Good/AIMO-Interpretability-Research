"""Exp 52, cloud run (Molab / any CUDA notebook). ONE self-contained script, no problem text inside.
What it does: for the 49 labelled rows of aimo-interp/train-main-v2 (four small networks) it computes the teammate's (twirlz-17, aimo-whitebox)
perturbation score on HIS start: greedy generation, HIS prompt (tokenizer.apply_chat_template, add_generation_prompt=True), HIS Transport code
(embedded unchanged below; sha256 is checked), profile v1null. ONE greedy generation of 2048 tokens (batch 1) per row, scored at the first 512
tokens (his setting; raw512 uses his z-constants from tm_head.json) and at the first 2048 (raw2048 = the same formula with the 512 constants,
NOT calibrated for 2048 - the four raw log-components are printed so they can be standardised later).
The GitHub repo twirlz-17/aimo-whitebox is not publicly reachable (404), so his transport.py is the copy from our submission, embedded.
Output: one compact JSON line per row (printed and appended to OUT), key = (model_id, row) where row = index in the parquet
(data/train-00000-of-00001.parquet of the dataset, rows with model_id of the four networks); psha = first 12 hex of sha256(problem) as a join check.
Resumable per model and per row: rerun the script, finished rows are re-printed from OUT and skipped.
Env: MODELS="qwen,skywork,olmo,deepseek" (order/subset), OUT (jsonl path), USE_FLA=1 (install flash-linear-attention for Qwen3.5; default 0 = torch
fallback as in our local run), LIMIT=n (first n rows per model, smoke test).
Expected runtime on an A100: ~90-130 s per row (2048 greedy tokens ~60-100 s at batch 1 + 2 x 9 teacher-forced passes), 49 rows ~ 1.5-2 h + 4 model downloads (~55 GB, 3-8 min each).
GPU memory: the 2048 scoring keeps ~3 vocab x length float32 tensors (about 8 GB) beside the model: 24 GB is enough for 7-8B, 40/80 GB comfortable."""
import os, sys, subprocess, json, time, gc, base64, zlib, hashlib, math, types

def pip(*pk):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pk], check=False)

try:
    import transformers, accelerate, pandas, pyarrow, huggingface_hub
    assert transformers.__version__.split(".")[0] >= "5"
except Exception:
    pip("transformers>=5.0", "accelerate", "pandas", "pyarrow", "huggingface_hub", "numpy")
if os.environ.get("USE_FLA") == "1":
    pip("flash-linear-attention")
import numpy as np, torch, transformers, pandas as pd
from huggingface_hub import hf_hub_download

_T = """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
UPJfpINHRA=="""
_H = """eNptk8tuE0EQRfd8ReR1ZlzvB0vEFkUQdsiKDBlkyxM7SkwiFPnfqZ5YIGKvZrrV1XXPvdUvs/1uM2wfZ+8vFOnyYvZ9uf+xqhW3
xf3D7ud6HGo5e8Ltr3Gc1eZ+9TA8rnbjbW1DD7Vzt7sdxnbFy+x2GO4fh2HTLdfzj/V/3f6/YAdK0X1+HrbcxYfp5BPerNbtjm+d
9s4aoY5gYOFyWRcrMJgIohsky+KyabjZjFOF9MpAKuzChELYKgxcITI8xZCVWkkTzX8beW+R7olGEGAmr2VGEmEAkNVO/5Udm3kP
ksZB7KEKmVMVukSWsrRA5sWhqhrffILstZMzmIrphsDpmh4x3eNJpODJqhn2P6b2RswMbBCiCRNm1tEqCXAGIJNTTOtZUQCjXM80
4MlPdCRNEkZGZTrBtMkclgoBAzVNpzJCYkizaAoSJ9Drze/n3cNmfvx2V5Xwp+V+1fkZaAFgJGCyykteLS8q9MYdlbv423BLtWvZ
GowJOvlU1guVLBOHgvBz1KqMNQSlNpjy2Mo5I9DLLa8QT7G1DwxJCiBkUbGJWkMwCE0rcauZaNTLcRy2NddX492u42Ltvq7W280p
sZX8EmJludhRBkcFkjXjbZyd3hIHp2R7Ao6l0ydiN9ParWl2L6POElNNRghpvRpsT7bKmAnEKSvrOBMysxpnjWzUVOk0GpYm5XZq
tU/xXBwOh3d/ADnv/gE="""
TSHA = "788e566c4bab8aa5396585367692126f06141ed3850ea9cd2ac1f6be8c7df170"
_unz = lambda s: zlib.decompress(base64.b64decode("".join(s.split())))
SRC = _unz(_T)
assert hashlib.sha256(SRC).hexdigest() == TSHA, "embedded transport.py is damaged"
TR = types.ModuleType("transport"); sys.modules["transport"] = TR
exec(compile(SRC.decode("utf-8"), "transport.py", "exec"), TR.__dict__)
HEAD = json.loads(_unz(_H))

NETS = {"qwen": "Qwen/Qwen3.5-4B", "skywork": "Skywork/Skywork-OR1-Math-7B", "olmo": "allenai/Olmo-3-7B-Think", "deepseek": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"}
OUT = os.environ.get("OUT", "molab52_rows.jsonl")
LIMIT = int(os.environ.get("LIMIT", "0"))
LAYERS_CAP = 20.0


# ---- his score (tm/head.py: group_means and score, unchanged) ----
def group_means(families, layers, null):
    rows = [f for f in families if (f["family"] == "null") == null]
    if not rows:
        return {}
    hid = sum(sum(f["hid%d" % layer] for layer in layers) / len(layers) for f in rows) / len(rows)
    kl = sum(f["kl"] for f in rows) / len(rows)
    if hid <= 0 or kl <= 0:
        return {}
    return {"hid": math.log(hid), "kl": math.log(kl)}


def score(model_id, record, layers):
    families = record.get("families") or []
    content = group_means(families, layers, False); null = group_means(families, layers, True)
    if not content:
        return math.inf
    spec = HEAD["models"][model_id]

    def z(name, value):
        mean, sd = spec[name]
        return (value - mean) / sd if sd > 0 else 0.0
    total = 0.5 * (z("v1_hid", content["hid"]) + z("v1_kl", content["kl"]))
    if null:
        total -= 0.5 * (z("null3_hid", null["hid"]) + z("null3_kl", null["kl"]))
    return total


# ---- model as in our load_model (DeepSeek YaRN: legacy attn_factor read as vLLM does) ----
def load_model(net, mid):
    transformers.logging.set_verbosity_error()
    cfg = transformers.AutoConfig.from_pretrained(mid)
    if net == "deepseek":
        tc = cfg.get_text_config(); rp = dict(tc.rope_parameters)
        if "attn_factor" in rp and "attention_factor" not in rp:
            rp.pop("attn_factor"); rp["attention_factor"] = 1.0; tc.rope_parameters = rp
    arch = (cfg.architectures or [""])[0]
    cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(mid, config=cfg, dtype=torch.bfloat16, device_map="cuda").eval()
    if net == "deepseek":
        base = model.model
        sc = float((base.rotary_emb if hasattr(base, "rotary_emb") else base.layers[0].self_attn.rotary_emb).attention_scaling)
        assert abs(sc - 1.0) < 1e-9, "attention scaling %s" % sc
    return model


def prefix_record(tr, tk, text, prompt, generated):
    """the body of Transport.measure after the greedy start, for a given generated prefix (his stop rule, reference, profile v1null, score)"""
    rec = {"eos": bool(generated and generated[-1] in tr.stops), "ylen": len(generated), "plen": len(prompt)}
    body = generated[:-1] if rec["eos"] else generated
    if len(body) < 16:
        rec["families"] = []; return rec
    ref = tr.reference(prompt, body); body_text = tk.decode(body, skip_special_tokens=False); fams = []
    for family, changed, mapping in TR.PROFILES["v1null"](text):
        cb = body
        if mapping:
            cb = tk(TR.apply_names(body_text, mapping), add_special_tokens=False).input_ids
        m = tr.compare(ref, TR.prompt_ids(tk, changed), cb)
        if m:
            fams.append({"family": family, **m})
    rec["families"] = fams; del ref; gc.collect(); torch.cuda.empty_cache()
    return rec


def comps(rec, layers, mid):
    c = group_means(rec.get("families") or [], layers, False); n = group_means(rec.get("families") or [], layers, True)
    raw = score(mid, rec, layers)
    return dict(raw=(float(np.clip(raw, -LAYERS_CAP, LAYERS_CAP)) if np.isfinite(raw) else (LAYERS_CAP if raw > 0 else -LAYERS_CAP)),
                v1_hid=c.get("hid"), v1_kl=c.get("kl"), null3_hid=n.get("hid"), null3_kl=n.get("kl"), nfam=len(rec.get("families") or []),
                ylen=rec["ylen"], eos=rec["eos"])


def main():
    assert torch.cuda.is_available(), "no CUDA"
    print("gpu", torch.cuda.get_device_name(0), "torch", torch.__version__, "transformers", transformers.__version__, flush=True)
    path = hf_hub_download("aimo-interp/train-main-v2", "data/train-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path)
    done = {}
    if os.path.exists(OUT):
        for l in open(OUT, encoding="utf-8"):
            if l.strip():
                r = json.loads(l); done[(r["model_id"], r["row"])] = r; print(l.strip(), flush=True)
    for net in os.environ.get("MODELS", "qwen,skywork,olmo,deepseek").split(","):
        mid = NETS[net]; idx = [i for i in df.index[df["model_id"] == mid]]
        if LIMIT:
            idx = idx[:LIMIT]
        todo = [i for i in idx if (mid, int(i)) not in done]
        print("== %s: %d rows, %d to do" % (mid, len(idx), len(todo)), flush=True)
        if not todo:
            continue
        t0 = time.time(); tk = transformers.AutoTokenizer.from_pretrained(mid); model = load_model(net, mid)
        tr = TR.Transport(model, tk); print("loaded %.0fs, layers %s" % (time.time() - t0, tr.layers), flush=True)
        for i in todo:
            t1 = time.time(); text = df.at[i, "problem"]; prompt = TR.prompt_ids(tk, text)
            try:
                g = TR.greedy_prefixes(model, tk, [prompt], 2048, 1)[0]; tg = time.time() - t1
                g512 = g[:512]
                r512 = prefix_record(tr, tk, text, prompt, g512)
                r2048 = prefix_record(tr, tk, text, prompt, g)
            except torch.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache(); print(json.dumps({"model_id": mid, "row": int(i), "error": "oom"}), flush=True); continue
            a, b = comps(r512, tr.layers, mid), comps(r2048, tr.layers, mid)
            row = dict(row=int(i), model_id=mid, psha=hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], plen=len(prompt), raw512=a["raw"], raw2048=b["raw"],
                       c512={k: a[k] for k in ("v1_hid", "v1_kl", "null3_hid", "null3_kl", "nfam")}, c2048={k: b[k] for k in ("v1_hid", "v1_kl", "null3_hid", "null3_kl", "nfam")},
                       ylen512=a["ylen"], eos512=a["eos"], ylen2048=b["ylen"], eos2048=b["eos"], sec=round(time.time() - t1, 1), sec_gen=round(tg, 1))
            line = json.dumps(row)
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            print(line, flush=True)
        del tr, model; gc.collect(); torch.cuda.empty_cache()
    print("DONE", flush=True)


main()
