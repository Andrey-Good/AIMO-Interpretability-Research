"""Wave 0 adapter: another model's last layer in the layout of DeepSeek's x7k-geom g*.npz (geom_lib.process_task), so that every
DeepSeek feature script runs unchanged. The last layer is stored in the 'layer 36' slot; other layers and the per-layer arrays
lay_* do not exist (family E and the 9/18/27 variants are skipped by the scripts).
Same definitions as geom_lib: z = (x - corpus mu) / sd over generated tokens (mu, sd from project_last.py aux.npz);
keep36 = norm <= 10 x the task's median norm; proj36 = the 256-d projection of project_last.py (copied, identical);
steps = blank-line steps of the generated tokens, full-dimension means of kept z; ans36_after_think / _boxed (16 tokens from the
last boxed token) / _last64; spec36_w256/512/1024 = squared singular values of centred kept z in non-overlapping windows;
top1 = argmax of the logits (logits_last.py t-file) when present. </think>: its token, or (Olmo-3, no such token) the token that
completes the first '</think>' of the decoded text.
Writes <out>/g{i:03d}.npz and <out>/index.json ([{i, task_id}], tasks sorted by id).
usage: to_geom.py <states_dir> <proj_dir> <tokenizer.json> <out_dir> [<logits_dir>]"""
import glob, json, os, sys, time
import numpy as np
import torch

DEV = "cuda"
WINDOWS = (256, 512, 1024)


def vocab_sets(tok_json):
    j = json.load(open(tok_json, encoding="utf-8"))
    v = dict(j["model"]["vocab"]); v.update({a["content"]: a["id"] for a in j["added_tokens"]})
    return ({i for s, i in v.items() if "ĊĊ" in s}, {i for s, i in v.items() if "boxed" in s}, v.get("</think>"))


def think_end_by_text(gid, tk, cache={}):
    """for tokenizers without a single </think> token (Olmo-3): the token whose text completes the first '</think>'"""
    pieces = []
    for t in gid:
        t = int(t)
        if t not in cache:
            cache[t] = tk.decode([t], skip_special_tokens=False)
        pieces.append(cache[t])
    i = "".join(pieces).find("</think>")
    return -1 if i < 0 else int(np.searchsorted(np.cumsum([len(x) for x in pieces]), i + len("</think>")))


def one(src, proj, aux, blank, boxed, think_end, i, tdir, tk=None):
    z = np.load(src); p = np.load(proj); meta = json.loads(str(z["meta"]))
    roles = z["origin"].astype(np.int8); ids = z["token_ids"].astype(np.int32); gen = np.where(roles == 1)[0]
    x = torch.from_numpy((z["final_bits"][gen].astype(np.uint32) << 16).view(np.float32)).to(DEV)
    keep = torch.from_numpy(p["keep"]).to(DEV); assert len(p["proj"]) == len(gen)      # keep as in project_last.py (numpy median)
    Z = (x - aux[0]) / aux[1]; Zk = Z * keep[:, None]; cnt = keep.float()
    gid = ids[gen]; out = {"meta": json.dumps({"i": i, "task_id": meta["task_id"]}), "roles": roles, "ids": ids}
    bnd = [k for k, t in enumerate(gid) if int(t) in blank]
    seg = [(a + 1, b) for a, b in zip([-1] + bnd, bnd + [len(gid)]) if b - a > 2]
    out["step_bounds"] = np.array(seg, dtype=np.int32).reshape(-1, 2)
    if think_end is not None:
        te = [k for k, t in enumerate(gid) if int(t) == think_end]
    else:
        k = think_end_by_text(gid, tk); te = [k] if k >= 0 else []
    bx = [k for k, t in enumerate(gid) if int(t) in boxed]
    out["think_end_pos"] = np.int32(te[0] if te else -1); out["boxed_pos"] = np.array(bx, dtype=np.int32)
    out["keep36"] = p["keep"]; out["proj36"] = p["proj"]
    cs = torch.cat([torch.zeros(1, Z.shape[1], device=DEV), Zk.cumsum(0)]); cc = torch.cat([torch.zeros(1, device=DEV), cnt.cumsum(0)])
    mean = lambda a, b: (cs[b] - cs[a]) / (cc[b] - cc[a]).clamp_min(1)
    out["steps36"] = (torch.stack([mean(a, b) for a, b in seg]) if seg else torch.zeros(0, Z.shape[1], device=DEV)).half().cpu().numpy()
    if te:
        out["ans36_after_think"] = mean(te[0] + 1, len(gid)).half().cpu().numpy()
    if bx:
        out["ans36_boxed"] = mean(bx[-1], min(bx[-1] + 16, len(gid))).half().cpu().numpy()
    out["ans36_last64"] = mean(max(len(gid) - 64, 0), len(gid)).half().cpu().numpy()
    Zc = Z[keep]
    for w in WINDOWS:
        nw = len(Zc) // w; sv = []
        for a in range(0, nw, 16):
            X = Zc[a * w:min(a + 16, nw) * w].reshape(-1, w, Zc.shape[1]); X = X - X.mean(1, keepdim=True)
            sv.append(torch.linalg.svdvals(X).pow(2).cpu())
        out[f"spec36_w{w}"] = torch.cat(sv).numpy().astype(np.float32) if sv else np.zeros((0, w), np.float32)
    tf = os.path.join(tdir, "t%03d.npz" % i) if tdir else ""
    out["top1"] = (np.load(tf)["top20_token_ids"][:, 0].astype(np.int32) if tf and os.path.exists(tf) else np.full(len(ids), -1, np.int32))
    return out


def main(sdir, pdir, tok_json, out, tdir=None):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    a = np.load(os.path.join(pdir, "aux.npz"))
    aux = (torch.from_numpy(a["mu"]).float().to(DEV), torch.from_numpy(np.maximum(a["sd"], 1e-4)).float().to(DEV))
    blank, boxed, think_end = vocab_sets(tok_json)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_json)
    tids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(pdir, "*.npz")) if not f.endswith("aux.npz"))
    json.dump([{"i": i, "task_id": t} for i, t in enumerate(tids)], open(os.path.join(out, "index.json"), "w"))
    for i, t in enumerate(tids):
        dst = os.path.join(out, "g%03d.npz" % i)
        if os.path.exists(dst):
            continue
        g = one(os.path.join(sdir, t + ".npz"), os.path.join(pdir, t + ".npz"), aux, blank, boxed, think_end, i, tdir, tk)
        np.savez(dst + ".tmp.npz", **g); os.replace(dst + ".tmp.npz", dst)
        if i % 20 == 0:
            print("%d/%d %s steps %d %.0fs" % (i + 1, len(tids), t, len(g["step_bounds"]), time.time() - t0), flush=True)
    print("DONE %d tasks -> %s %.0fs" % (len(tids), out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
