# Perturbation transport meter: code by the teammate twirlz-17 (aimo-whitebox), copied unchanged from his submission (scored 9/14 on the leaderboard).
import difflib
import hashlib
import random
import re

import numpy as np

MATH = re.compile(r"(\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)|\\\[.*?\\\])", re.S)
WORD = re.compile(r"(?<![\\A-Za-z])[A-Za-z]{4,}(?![A-Za-z])")
NAMES = (
    "Alice",
    "Bob",
    "Carol",
    "Charlie",
    "David",
    "Dave",
    "Emma",
    "Emily",
    "Eve",
    "Frank",
    "Grace",
    "Hannah",
    "Henry",
    "Jack",
    "James",
    "Jane",
    "Jessica",
    "John",
    "Kate",
    "Kevin",
    "Laura",
    "Linda",
    "Lisa",
    "Mark",
    "Mary",
    "Michael",
    "Mike",
    "Nancy",
    "Paul",
    "Peter",
    "Rachel",
    "Robert",
    "Sam",
    "Sarah",
    "Steve",
    "Susan",
    "Tom",
    "Tony",
    "Victor",
    "William",
    "Anna",
    "Ben",
    "Chris",
    "Daniel",
    "George",
    "Harry",
    "Joe",
    "Julia",
    "Lucy",
    "Max",
    "Nick",
    "Oliver",
    "Sophie",
    "Tim",
    "Amy",
    "Ann",
    "Betty",
    "Claire",
    "Diana",
    "Ella",
    "Fiona",
    "Jenny",
    "Kelly",
    "Megan",
    "Olivia",
    "Rose",
    "Ted",
    "Zoe",
    "Joy",
    "Jill",
)
ALT = (
    "Priya",
    "Tariq",
    "Ingrid",
    "Mateo",
    "Yusuf",
    "Leilani",
    "Dmitri",
    "Nadia",
    "Kenji",
    "Amara",
    "Bruno",
    "Svetlana",
    "Omar",
    "Freya",
    "Rafael",
    "Chiara",
    "Arjun",
    "Elif",
    "Hugo",
    "Wanjiru",
    "Lorenzo",
    "Mirela",
    "Tobias",
    "Keiko",
    "Anders",
    "Zainab",
)
SWAPS = (
    (r"\bFind\b", "Determine"),
    (r"\bfind\b", "determine"),
    (r"\bCompute\b", "Calculate"),
    (r"\bcompute\b", "calculate"),
    (r"\bWhat is\b", "Find"),
    (r"\bwhat is\b", "find"),
    (r"\bHow many\b", "What is the number of"),
    (r"\bhow many\b", "what is the number of"),
    (r"\bSuppose\b", "Assume"),
    (r"\bsuch that\b", "so that"),
    (r"\bpositive integers\b", "positive whole numbers"),
    (r"\bLet\b", "Suppose"),
)
DISTRACT = (
    "A total of {a} students attended the session where this problem was first presented.",
    "The author of this problem spent {a} minutes writing it on a {b}-page notepad.",
    "In the original contest, this was problem number {a}, and {b} teams submitted answers.",
)


def seeded(text: str, salt: str) -> random.Random:
    return random.Random(int(hashlib.sha256((salt + "\x00" + text).encode()).hexdigest()[:16], 16))


def prose_map(text: str, edit) -> str:
    parts = MATH.split(text)
    return "".join(part if index % 2 else edit(part) for index, part in enumerate(parts))


def typos(text: str, seed: int = 0, rate: float = 0.12) -> str:
    rng = seeded(text, f"typo{seed}")

    def corrupt(word: str) -> str:
        if rng.random() >= rate:
            return word
        kind = rng.randrange(3)
        position = rng.randrange(1, len(word) - 2)
        if kind == 0:
            return word[:position] + word[position + 1] + word[position] + word[position + 2 :]
        if kind == 1:
            return word[:position] + word[position + 1 :]
        return word[: position + 1] + word[position] + word[position + 1 :]

    return prose_map(text, lambda part: WORD.sub(lambda m: corrupt(m.group(0)), part))


SYMBOL = r"(?<![A-Za-z\\]){}(?![A-Za-z])"
SYMBOL_POOL = "uvwpqrstkmjlhgfbcyzUVWPQRSTKMJLHGFBCYZ"
SYMBOL_SKIP = set("aeioAIOdlL")


def name_mapping(text: str) -> dict[str, str]:
    prose = " ".join(part for index, part in enumerate(MATH.split(text)) if index % 2 == 0)
    found = [name for name in NAMES if re.search(rf"\b{name}\b", prose)]
    pool = [name for name in ALT if not re.search(rf"\b{name}\b", text)]
    return dict(zip(found, pool, strict=False))


def symbol_mapping(text: str, limit: int = 2) -> dict[str, str]:
    counts = {}
    for index, part in enumerate(MATH.split(text)):
        if index % 2:
            for m in re.finditer(r"(?<![A-Za-z\\])([A-Za-z])(?![A-Za-z])", part):
                letter = m.group(1)
                if letter not in SYMBOL_SKIP:
                    counts[letter] = counts.get(letter, 0) + 1
    for index, part in enumerate(MATH.split(text)):
        if index % 2:
            for m in re.finditer(r"(?<![A-Za-z\\])[A-Za-z]{2,}", part):
                for letter in m.group(0):
                    counts.pop(letter, None)
    used = {m.group(1) for m in re.finditer(r"(?<![A-Za-z\\])([A-Za-z])(?![A-Za-z])", text)}
    pool = [c for c in SYMBOL_POOL if c not in used and c not in counts]
    chosen = sorted(counts, key=lambda c: (-counts[c], c))[:limit]
    mapping = {}
    for letter in chosen:
        same_case = [c for c in pool if c.isupper() == letter.isupper() and c not in mapping.values()]
        if same_case:
            mapping[letter] = same_case[0]
    return mapping


def apply_names(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    words = {k: v for k, v in mapping.items() if len(k) > 1}
    letters = {k: v for k, v in mapping.items() if len(k) == 1}
    if words:
        text = re.sub(r"\b(" + "|".join(map(re.escape, words)) + r")\b", lambda m: words[m.group(1)], text)
    if letters:
        text = re.sub(SYMBOL.format("([" + "".join(letters) + "])"), lambda m: letters[m.group(1)], text)
    return text


def rephrase(text: str, limit: int = 2) -> str:
    done = 0

    def edit(part: str) -> str:
        nonlocal done
        for pattern, replacement in SWAPS:
            if done >= limit:
                break
            changed = re.sub(pattern, replacement, part, count=1)
            if changed != part:
                part = changed
                done += 1
        return part

    out = prose_map(text, edit)
    return out if out != text else "Solve the following problem. " + text


def sentence_cuts(text: str) -> list[int]:
    cuts = []
    for m in re.finditer(r"[.?!](?:''|\"|\))?(?=\s)", text):
        before = text[: m.end()]
        if before.count("$") % 2 == 0 and before.count("``") <= before.count("''"):
            cuts.append(m.end())
    return cuts


def distract(text: str, seed: int = 0) -> str:
    rng = seeded(text, f"distract{seed}")
    sentence = DISTRACT[seed % len(DISTRACT)].format(a=rng.randrange(11, 98), b=rng.randrange(3, 30))
    stripped = text.rstrip()
    cuts = sentence_cuts(stripped)
    if not cuts:
        return sentence + " " + stripped
    return stripped[: cuts[-1]] + " " + sentence + stripped[cuts[-1] :]


def variants(text: str) -> list[tuple[str, str, dict]]:
    out = [
        ("typos", typos(text, 0), {}),
        ("typos", typos(text, 1), {}),
        ("rephrase", rephrase(text), {}),
        ("distract", distract(text, 0), {}),
        ("distract", distract(text, 1), {}),
    ]
    mapping = name_mapping(text) or symbol_mapping(text)
    if mapping:
        out.append(("rename", apply_names(text, mapping), mapping))
    return [(family, changed, mapping) for family, changed, mapping in out if changed != text]


FRAMES = (
    "A logistics analyst at a shipping company must answer the following question for a quarterly report. ",
    "During a robotics club meeting, a student challenged the group with this puzzle. ",
)


def frame(text: str, seed: int = 0) -> str:
    return FRAMES[seed % len(FRAMES)] + text


def spacing(text: str) -> str:
    changed = prose_map(text, lambda part: part.replace(". ", ".  "))
    return changed if changed != text else text.rstrip() + "\n"


def variants_v2(text: str) -> list[tuple[str, str, dict]]:
    out = [("typos", typos(text, seed), {}) for seed in range(4)]
    out += [("rephrase", rephrase(text), {})]
    out += [("distract", distract(text, seed), {}) for seed in range(3)]
    out += [("frame", frame(text, seed), {}) for seed in range(2)]
    out += [("null", spacing(text), {})]
    mapping = name_mapping(text) or symbol_mapping(text)
    if mapping:
        out.append(("rename", apply_names(text, mapping), mapping))
    return [(family, changed, mapping) for family, changed, mapping in out if changed != text]


def label_prefix(text: str) -> str:
    return "Problem: " + text


def spaced_math(text: str) -> str:
    parts = MATH.split(text)
    out = []
    for index, part in enumerate(parts):
        if index % 2:
            width = 2 if part[:2] in ("$$", "\\(", "\\[") else 1
            inner = re.sub(r"\s*(=|\+|<|>|\\cdot|\\times|\\leq?|\\geq?)\s*", r" \1 ", part[width:-width]).strip()
            out.append(part[:width] + " " + inner + " " + part[-width:])
        else:
            out.append(part)
    return "".join(out)


def sentence_lines(text: str) -> str:
    return prose_map(text, lambda part: re.sub(r"([.?!]) (?=[A-Z])", r"\1\n", part))


def variants_null(text: str) -> list[tuple[str, str, dict]]:
    out = [("null", label_prefix(text), {}), ("null", spaced_math(text), {}), ("null", sentence_lines(text), {})]
    return [(family, changed, mapping) for family, changed, mapping in out if changed != text]


PROFILES = {"v1": variants, "v2": variants_v2, "null": variants_null, "v1null": lambda text: variants(text) + variants_null(text)}


def copy_rate(prompt: list[int], body: list[int], n: int = 6) -> float:
    grams = {tuple(prompt[i : i + n]) for i in range(len(prompt) - n + 1)}
    hit = [False] * len(body)
    for i in range(len(body) - n + 1):
        if tuple(body[i : i + n]) in grams:
            for j in range(i, i + n):
                hit[j] = True
    return sum(hit) / max(1, len(body))


def prompt_ids(tokenizer, text: str) -> list[int]:
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tokenizer(rendered, add_special_tokens=False).input_ids


def decoder_layers(model):
    for owner in (getattr(model, "model", None), getattr(getattr(model, "model", None), "language_model", None)):
        if owner is not None and hasattr(owner, "layers"):
            return owner.layers
    raise ValueError("decoder layers not found")


def stop_ids(model, tokenizer) -> set[int]:
    stops = model.generation_config.eos_token_id
    stops = set(stops if isinstance(stops, (list, tuple)) else [stops])
    if tokenizer.eos_token_id is not None:
        stops.add(tokenizer.eos_token_id)
    return {s for s in stops if s is not None}


def greedy_prefixes(model, tokenizer, prompts: list[list[int]], tokens: int, batch: int = 32) -> list[list[int]]:
    import torch

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    stops = stop_ids(model, tokenizer)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[list[int] | None] = [None] * len(prompts)
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        width = max(len(prompts[i]) for i in chunk)
        ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, i in enumerate(chunk):
            ids[row, width - len(prompts[i]) :] = torch.tensor(prompts[i])
            mask[row, width - len(prompts[i]) :] = 1
        with torch.inference_mode():
            seq = model.generate(
                input_ids=ids.to(model.device),
                attention_mask=mask.to(model.device),
                max_new_tokens=tokens,
                do_sample=False,
                pad_token_id=pad,
                use_cache=True,
            )
        for row, i in enumerate(chunk):
            generated = seq[row, width:].tolist()
            end = next((p + 1 for p, t in enumerate(generated) if t in stops), len(generated))
            out[i] = generated[:end]
    return out


def aligned(a: list[int], b: list[int]) -> tuple[np.ndarray, np.ndarray]:
    if a == b:
        index = np.arange(len(a))
        return index, index
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    left, right = [], []
    for block in matcher.get_matching_blocks():
        left.extend(range(block.a, block.a + block.size))
        right.extend(range(block.b, block.b + block.size))
    return np.asarray(left, dtype=int), np.asarray(right, dtype=int)


class Transport:
    def __init__(self, model, tokenizer, layer_fracs=(0.25, 0.5, 0.75, 1.0)):
        blocks = decoder_layers(model)
        self.model = model
        self.tokenizer = tokenizer
        self.layers = sorted({min(len(blocks) - 1, max(0, round(f * len(blocks)) - 1)) for f in layer_fracs})
        self.blocks = blocks
        self.stops = stop_ids(model, tokenizer)

    def forward(self, ids: list[int], start: int):
        import torch

        captured = {}

        def hook(layer):
            def save(module, args, output):
                value = output[0] if isinstance(output, tuple) else output
                captured[layer] = value[0, start - 1 :].float()

            return save

        handles = [self.blocks[layer].register_forward_hook(hook(layer)) for layer in self.layers]
        try:
            with torch.inference_mode():
                logits = self.model(input_ids=torch.tensor([ids], device=self.model.device), use_cache=False).logits[0, start - 1 : -1].float()
        finally:
            for handle in handles:
                handle.remove()
        return torch.log_softmax(logits, dim=-1), captured

    def reference(self, prompt: list[int], generated: list[int]) -> dict:
        import torch

        logp, states = self.forward(prompt + generated, len(prompt))
        target = torch.tensor(generated, device=logp.device)
        nll = -logp.gather(1, target[:, None])[:, 0]
        entropy = -(logp.exp() * logp).sum(-1)
        return {"logp": logp, "states": states, "nll": nll, "entropy": entropy, "prompt": prompt, "generated": generated}

    def compare(self, ref: dict, prompt: list[int], generated: list[int]) -> dict:
        import torch

        logp, states = self.forward(prompt + generated, len(prompt))
        target = torch.tensor(generated, device=logp.device)
        nll = -logp.gather(1, target[:, None])[:, 0]
        left, right = aligned(ref["generated"], generated)
        if len(left) < 8:
            return {}
        li = torch.as_tensor(left, device=logp.device)
        ri = torch.as_tensor(right, device=logp.device)
        p, q = ref["logp"][li], logp[ri]
        kl = (p.exp() * (p - q)).sum(-1).clamp_min(0)
        flip = (p.argmax(-1) != q.argmax(-1)).float()
        dnll = nll[ri] - ref["nll"][li]
        half = len(left) // 2
        out = {
            "kl": kl.mean().item(),
            "kl_q90": torch.quantile(kl, 0.9).item(),
            "kl_late": kl[half:].mean().item(),
            "flip": flip.mean().item(),
            "dnll": dnll.mean().item(),
            "dnll_pos": dnll.clamp_min(0).mean().item(),
            "coverage": len(left) / max(1, len(ref["generated"])),
        }
        for layer in self.layers:
            a = ref["states"][layer]
            b = states[layer]
            prompt_cos = torch.nn.functional.cosine_similarity(a[0], b[0], dim=0).item()
            cos = torch.nn.functional.cosine_similarity(a[1:][li], b[1:][ri], dim=-1)
            out[f"hid{layer}"] = (1 - cos).mean().item()
            out[f"hid{layer}_prompt"] = 1 - prompt_cos
        return out

    def measure(self, texts: list[str], tokens: int = 512, batch: int = 32, profile: str = "v1", keep_text: bool = False) -> list[dict]:
        import torch

        prompts = [prompt_ids(self.tokenizer, text) for text in texts]
        prefixes = greedy_prefixes(self.model, self.tokenizer, prompts, tokens, batch)
        results = []
        for text, prompt, generated in zip(texts, prompts, prefixes, strict=True):
            record = {"eos": bool(generated and generated[-1] in self.stops), "ylen": len(generated), "plen": len(prompt)}
            body = generated[:-1] if record["eos"] else generated
            if len(body) < 16:
                record["families"] = []
                results.append(record)
                continue
            ref = self.reference(prompt, body)
            record["nll0"] = ref["nll"].mean().item()
            record["ent0"] = ref["entropy"].mean().item()
            record["ent0_late"] = ref["entropy"][len(body) // 2 :].mean().item()
            body_text = self.tokenizer.decode(body, skip_special_tokens=False)
            if keep_text:
                record["body"] = body_text
                record["copy"] = copy_rate(prompt, body)
            families = []
            for family, changed, mapping in PROFILES[profile](text):
                changed_body = body
                if mapping:
                    changed_body = self.tokenizer(apply_names(body_text, mapping), add_special_tokens=False).input_ids
                metrics = self.compare(ref, prompt_ids(self.tokenizer, changed), changed_body)
                if metrics:
                    families.append({"family": family, **metrics})
            record["families"] = families
            results.append(record)
            del ref
            torch.cuda.empty_cache()
        return results


def summarize(record: dict, keys=("kl", "kl_q90", "kl_late", "flip", "dnll", "dnll_pos")) -> dict:
    out = {name: record.get(name) for name in ("eos", "ylen", "plen", "nll0", "ent0", "ent0_late")}
    families = record.get("families") or []
    if not families:
        return out
    metric_names = [k for k in families[0] if k not in ("family", "coverage")]
    for name in metric_names:
        values = np.array([f[name] for f in families if name in f], dtype=float)
        out[f"max_{name}"] = float(values.max())
        out[f"mean_{name}"] = float(values.mean())
        by_family = {}
        for f in families:
            by_family.setdefault(f["family"], []).append(f[name])
        out[f"maxfam_{name}"] = float(max(np.mean(v) for v in by_family.values()))
        for family, values_f in by_family.items():
            out[f"{family}_{name}"] = float(np.mean(values_f))
    return out
