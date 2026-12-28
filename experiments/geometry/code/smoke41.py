"""Exp 41, submission smoke test on the local GPU (8 GB, no weights on disk): the server code with every network replaced by a random
2-layer model of the same architecture, width and vocabulary (real config and tokenizer).
  (1) server_features._generate: the organizers' sampling, the time stop and the EOS handling run (random weights rarely reach EOS);
  (2) server_features.extract end to end on two saved training traces per network: the prompt written by prompt_ids must equal the
      saved prompt ids, the generation is replaced by the saved generated ids, then the teacher-forced states, the logits of the model's
      head and featpipe.py; every raw column of the model must come back (values are meaningless: random weights).
usage: smoke41.py [net ...]"""
import os, sys, glob, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SOL = os.path.join(ROOT, "solutions", "geometry-final"); sys.path.insert(0, SOL); sys.path.insert(0, HERE)
import server_features as SF
import corpus41 as C
HUB = os.path.expanduser(r"~\.cache\huggingface\hub")
MID = C.MID


def snap(mid):
    return glob.glob(os.path.join(HUB, "models--" + mid.replace("/", "--"), "snapshots", "*"))[0]


def fake_model(net, model_id):
    import torch, transformers
    cfg = SF.model_config(net, snap(model_id)); arch = (cfg.architectures or [""])[0]; tc = cfg.get_text_config()
    tc.num_hidden_layers = 2; tc.intermediate_size = 256
    if getattr(tc, "layer_types", None):
        tc.layer_types = tc.layer_types[-2:]
    if hasattr(cfg, "vision_config"):
        cfg.vision_config.depth = 1
    cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
    torch.manual_seed(0)
    m = (cls._from_config(cfg, dtype=torch.bfloat16) if arch.endswith("ForConditionalGeneration") else cls.from_config(cfg, dtype=torch.bfloat16)).cuda().eval()
    if net == "deepseek":
        assert abs(float(SF._decoder(m)[0].rotary_emb.attention_scaling) - 1.0) < 1e-9
    return m


def saved(net, k=2):
    """two saved traces: (problem, prompt ids, generated ids incl. EOS)"""
    T = json.load(open(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer", "texts.json"), encoding="utf-8")); out = []
    if net == "deepseek":
        for f in sorted(glob.glob(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "x7k-logits-top20", "t*.npz")))[3:3 + k]:
            t = np.load(f, allow_pickle=True); m = json.loads(str(t["meta"])); r = t["token_roles"]
            out.append((m["original_text"], t["input_ids"][r == 0].tolist(), t["input_ids"][r == 1].tolist()))
        return out
    for f in sorted(glob.glob(os.path.join(os.path.join(os.environ.get("AIMO_DATA", "aimo-data"), "lastlayer"), net, "*.npz")))[3:3 + k]:
        z = np.load(f); o = z["origin"]
        out.append((T[os.path.basename(f)[:-4]], z["token_ids"][o == 0].tolist(), z["token_ids"][o == 1].tolist()))
    return out


def main(nets):
    import torch
    SF.tok_json = lambda mid: os.path.join(snap(mid), "tokenizer.json"); SF.load_model = fake_model
    import pickle
    for net in nets:
        t0 = time.time(); mid = MID[net]; m = fake_model(net, mid)
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(SF.tok_json(mid)); S = saved(net)
        P = [SF.prompt_ids(net, tk, p) for p, _, _ in S]
        print("%s: prompt_ids == saved prompt ids: %s" % (net, [a == b for a, (_, b, _) in zip(P, S)]), flush=True)
        g = SF._generate(m, net, P, time.monotonic() + 15, SF.kv_bytes_per_token(m))
        print("  (1) _generate ran: %d rows, finished %d" % (len(g), sum(x is not None for x in g)), flush=True)
        del m; torch.cuda.empty_cache()
        gen = {tuple(p): s for (_, p, s) in S}
        real_generate = SF._generate
        SF._generate = lambda model, net_, prompts, dl, kv_: [gen[tuple(p)] for p in prompts]
        cols = pickle.load(open(os.path.join(SOL, "artifacts", "final_%s.pkl" % net), "rb"))["model"].raw_columns()
        SF._seen.clear(); raw, ok = SF.extract(net, mid, [p for p, _, _ in S], cols, time.monotonic() + 3000)
        SF._generate = real_generate
        nan = {c: int(np.isnan(v).sum()) for c, v in raw.items() if np.isnan(v).any()}
        print("  (2) extract: features for %s; %d columns, with nan: %s; %.0fs" % (ok, len(raw), nan or "none", time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen", "skywork", "olmo", "deepseek"])
