"""The teammate's (twirlz-17, aimo-whitebox) perturbation score: load, group_means and score are copied from his solution.py;
the head is artifacts/tm_head.json. score > 0 -> robust (higher = more robust)."""
import gc
import json
import math
import os

HEAD = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "tm_head.json")))


def load(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
    except (ValueError, ImportError):
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model.eval()
    return model, tokenizer


def group_means(families: list, layers: list, null: bool) -> dict:
    rows = [f for f in families if (f["family"] == "null") == null]
    if not rows:
        return {}
    hid = sum(sum(f[f"hid{layer}"] for layer in layers) / len(layers) for f in rows) / len(rows)
    kl = sum(f["kl"] for f in rows) / len(rows)
    if hid <= 0 or kl <= 0:
        return {}
    return {"hid": math.log(hid), "kl": math.log(kl)}


def score(model_id: str, record: dict, layers: list) -> float:
    families = record.get("families") or []
    content = group_means(families, layers, null=False)
    null = group_means(families, layers, null=True)
    if not content:
        return math.inf
    spec = HEAD["models"][model_id]

    def z(name: str, value: float) -> float:
        mean, sd = spec[name]
        return (value - mean) / sd if sd > 0 else 0.0

    total = 0.5 * (z("v1_hid", content["hid"]) + z("v1_kl", content["kl"]))
    if null:
        total -= 0.5 * (z("null3_hid", null["hid"]) + z("null3_kl", null["kl"]))
    return total
