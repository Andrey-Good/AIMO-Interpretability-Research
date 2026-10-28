"""Output layer of a Hugging Face model for computing logits from saved last-layer states: the lm_head weight (or the input
embedding when the model ties them) and the final norm weight, read with HTTP Range requests from the public safetensors files
(header -> byte offsets), so the rest of the weights is not downloaded. Resumable. Saves <name>_bf16.npy (uint16 bf16 bits):
lm_head or embed_tokens, and norm.
usage: lmhead.py <repo, e.g. Skywork/Skywork-OR1-Math-7B> <out_dir>"""
import json, os, struct, sys, time
import urllib.request
import numpy as np


def get(url, a, b):
    for k in range(10):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "aimo-research"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == b - a:
                return data
            raise IOError(f"status {r.status}, {len(data)} of {b - a} bytes")
        except Exception as e:
            print("retry", k, e, flush=True); time.sleep(5 * (k + 1))
    raise IOError("giving up on " + url)


def fetch(url, a, b, dst, step=64 << 20):
    """bytes [a, b) of url into dst; resumes from an existing dst.part"""
    part = dst + ".part"; done = os.path.getsize(part) if os.path.exists(part) else 0
    t0 = time.time()
    with open(part, "ab") as fo:
        while done < b - a:
            n = min(step, b - a - done); fo.write(get(url, a + done, a + done + n)); fo.flush(); done += n
            print("%s %.0f%% %.1f MB/s" % (os.path.basename(dst), 100 * done / (b - a), done / 1e6 / max(time.time() - t0, 1e-3)), flush=True)
    os.replace(part, dst)


def main(repo, out):
    from huggingface_hub import hf_hub_download
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(hf_hub_download(repo, "config.json"))); tied = cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings", False))
    wm = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    head = next(k for k in wm if (k.endswith("embed_tokens.weight") if tied else k == "lm_head.weight"))
    norm = next(k for k in wm if k.endswith("norm.weight") and k.count(".") == 2 and "layers" not in k)   # model.norm.weight
    print("tied" if tied else "untied", head, norm, flush=True)
    for name in (head, norm):
        url = f"https://huggingface.co/{repo}/resolve/main/{wm[name]}"
        n = struct.unpack("<Q", get(url, 0, 8))[0]; hdr = json.loads(get(url, 8, 8 + n)); base = 8 + n
        h = hdr[name]; a, b = h["data_offsets"]; assert h["dtype"] == "BF16", h
        short = name.split(".")[-2]; raw = os.path.join(out, short + ".bin")
        if not os.path.exists(os.path.join(out, short + "_bf16.npy")):
            fetch(url, base + a, base + b, raw)
            np.save(os.path.join(out, short + "_bf16.npy"), np.fromfile(raw, dtype=np.uint16).reshape(h["shape"])); os.remove(raw)
        print(name, h["shape"], "saved", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
