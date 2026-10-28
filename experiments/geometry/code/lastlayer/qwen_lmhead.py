"""Wave 0: the output layer of Qwen3.5-4B for computing logits from the saved last-layer states. Qwen3.5 ties the output layer to
the input embedding (config tie_word_embeddings = true), so only model.language_model.embed_tokens.weight (248320 x 2560 bf16,
1.27 GB, in shard 1 of 2) and the final norm weight (shard 2) are needed. Both are read with HTTP Range requests from the
public Hugging Face files (safetensors header -> byte offsets), so the 9 GB of other weights are not downloaded. Resumable.
usage: qwen_lmhead.py <out_dir>"""
import json, os, struct, sys, time
import urllib.request
import numpy as np

REPO = "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/"
WANT = {"model.safetensors-00001-of-00002.safetensors": ["model.language_model.embed_tokens.weight"],
        "model.safetensors-00002-of-00002.safetensors": ["model.language_model.norm.weight"]}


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


def main(out):
    os.makedirs(out, exist_ok=True)
    for fn, names in WANT.items():
        url = REPO + fn
        n = struct.unpack("<Q", get(url, 0, 8))[0]; hdr = json.loads(get(url, 8, 8 + n)); base = 8 + n
        for name in names:
            h = hdr[name]; a, b = h["data_offsets"]; assert h["dtype"] == "BF16", h
            raw = os.path.join(out, name.split(".")[-2] + ".bin")
            if not os.path.exists(raw):
                fetch(url, base + a, base + b, raw)
            arr = np.fromfile(raw, dtype=np.uint16).reshape(h["shape"])
            np.save(os.path.join(out, name.split(".")[-2] + "_bf16.npy"), arr); os.remove(raw)
            print(name, h["shape"], "saved", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
