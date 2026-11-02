"""Exp 52 step 1: the teammate's exact greedy-512 perturbation score (solutions/geometry-final/tm, unchanged) for the organizers' labelled rows
(49 rows, 4 small networks, same rows as exp 49). Model loaded as server_features.load_model (DeepSeek YaRN fix) but with accelerate CPU offload.
Per row (jsonl, checkpoint after every row): raw score (head.score), the 4 log components, ylen, eos, n variants, seconds. No problem text is written.
usage: tm52.py net [net ...]"""
import os, sys, json, time, gc
os.environ.setdefault("HF_HOME", r"A:\hf"); os.environ["HF_HUB_OFFLINE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SOL = os.path.join(ROOT, "solutions", "geometry-final")
sys.path.insert(0, SOL); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "experiments", "geometry", "final-models"))
import torch, transformers
import off49 as O, server_features as SF
from tm import transport as TR, head

OUT = os.path.join(ROOT, "experiments", "geometry", "52-greedy-tm", "rows52.jsonl")
TEXTS = os.path.join(r"A:\Datasets\AIMO\lastlayer", "texts.json")


def done():
    if not os.path.exists(OUT):
        return set()
    return {(r["net"], r["task"]) for r in map(json.loads, open(OUT, encoding="utf-8"))}


def main(nets):
    T = json.load(open(TEXTS, encoding="utf-8")); rows = O.official_rows(); seen = done()
    transformers.logging.set_verbosity_error()
    for net in nets:
        mine = [r for r in rows if r["net"] == net and (net, r["task"]) not in seen]
        if not mine:
            continue
        mid = O.MID[net]; t0 = time.time()
        tk = transformers.AutoTokenizer.from_pretrained(mid, local_files_only=True)
        cfg = SF.model_config(net, mid); arch = (cfg.architectures or [""])[0]
        cls = getattr(transformers, arch) if arch.endswith("ForConditionalGeneration") else transformers.AutoModelForCausalLM
        model = cls.from_pretrained(mid, config=cfg, dtype=torch.bfloat16, device_map="auto", max_memory={0: "5GiB", "cpu": "28GiB"},
                                    local_files_only=True).eval()
        if net == "deepseek":
            base = model.model; assert abs(float(base.layers[0].self_attn.rotary_emb.attention_scaling if hasattr(base.layers[0].self_attn, "rotary_emb") else base.rotary_emb.attention_scaling) - 1.0) < 1e-9
        print(net, "loaded %.0fs" % (time.time() - t0), "todo", len(mine), flush=True)
        tr = TR.Transport(model, tk)
        for r in mine:
            t1 = time.time()
            rec = tr.measure([T[r["task"]]], tokens=512, batch=1, profile="v1null")[0]
            fam = rec.get("families") or []
            c = head.group_means(fam, tr.layers, False); n = head.group_means(fam, tr.layers, True)
            sc = head.score(mid, rec, tr.layers)
            out = dict(net=net, task=r["task"], raw=sc, v1_hid=c.get("hid"), v1_kl=c.get("kl"), null3_hid=n.get("hid"), null3_kl=n.get("kl"),
                       ylen=rec["ylen"], eos=rec["eos"], plen=rec["plen"], nfam=len(fam), sec=round(time.time() - t1, 1))
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(out) + "\n")
            print(net, r["task"][:10], "score %.3f ylen %d eos %s nfam %d  %.0fs" % (sc, rec["ylen"], rec["eos"], len(fam), time.time() - t1), flush=True)
            gc.collect(); torch.cuda.empty_cache()
        del tr, model; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
