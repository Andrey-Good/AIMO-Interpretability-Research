#!/usr/bin/env python3
"""Prepare a private, family-level text-only probe from the pinned source files.

The public prompts contain only opaque IDs and the original problem text.  The
manifest and answer key are intentionally written beneath PRIVATE/, which must
stay local and ignored by Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


SOURCE_REVISION = "f972ced0705096f8d7ca7fac30825900b8b7fb6a"
NORMALIZE_RE = re.compile(r"\s+")


def normalized(text: str) -> str:
    return NORMALIZE_RE.sub(" ", text).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_families(source_dir: Path) -> list[dict[str, object]]:
    mapping_path = source_dir / ".source-mapping.json"
    tasks_path = source_dir / "source" / "all_original_tasks.json"
    metadata_path = source_dir / ".source-metadata.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))["families"]
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))["tasks"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("main_revision_sha_after") != SOURCE_REVISION:
        raise ValueError("source revision is not the pinned revision")
    by_family: dict[str, dict[str, object]] = {}
    for item in mapping:
        family_id = item["family_id"]
        if family_id in by_family:
            raise ValueError(f"duplicate mapping family: {family_id}")
        by_family[family_id] = item
    texts: dict[str, str] = {}
    for item in tasks:
        family_id, text = item["family_id"], item["original_problem"]
        if family_id in texts:
            raise ValueError(f"duplicate task family: {family_id}")
        texts[family_id] = text
    if set(by_family) != set(texts) or len(by_family) != 137:
        raise ValueError("mapping and original texts do not join one-to-one over 137 families")
    duplicate_texts = [text for text, count in Counter(normalized(x) for x in texts.values()).items() if count > 1]
    if duplicate_texts:
        raise ValueError("normalized duplicate original text across families")
    families = []
    for family_id, item in by_family.items():
        label = item.get("historic_label")
        if not isinstance(label, bool):
            raise ValueError(f"missing or non-boolean historical label: {family_id}")
        families.append({"family_id": family_id, "historic_label": label, "original_problem": texts[family_id]})
    return families


def opaque_ids(count: int, rng: random.Random) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    while len(result) < count:
        candidate = f"probe-{rng.getrandbits(64):016x}"
        if candidate not in seen:
            seen.add(candidate)
            result.append(candidate)
    rng.shuffle(result)
    return result


def write_problem_blocks(handle, entries: list[dict[str, object]], include_label: bool) -> None:
    for entry in entries:
        handle.write(f"\n[[BEGIN PROBLEM {entry['id']}]]\n")
        handle.write(str(entry["original_problem"]))
        handle.write(f"\n[[END PROBLEM {entry['id']}]]\n")
        if include_label:
            handle.write(f"Historical label for this problem: {entry['display_label']}\n")


def make_stage_one(entries: list[dict[str, object]]) -> str:
    from io import StringIO

    out = StringIO()
    out.write("""You are helping with a small, label-limited research probe. Below are 40 original mathematical problem statements. Each has a historical label, `robust` (positive) or `nonrobust` (negative), from benchmark variations of the behavior of the fixed target setting `qwen3-8b:low`. This is a historical robustness label for that model behavior, not an intrinsic property of the text. The precise benchmark threshold is not supplied, so do not invent one. The label is not a claim that the mathematics is correct, that future paraphrases will have the same outcome, or that it is causal.\n\nYour goal is to infer input-text qualities that might be predictively useful for this historical robustness outcome. Explore freely: solve problems or reason through them wherever useful for the prediction task, but do not infer a causal explanation from these 40 examples. We want interpretable binary feature detectors that can be applied later to unseen problem text, including an honest assessment of whether a small roughly 3B-parameter LLM could extract each feature reliably.\n\nDo not look up these tasks, their source dataset, labels, answers, or metadata externally. General mathematical and linguistic reasoning is allowed. This restriction protects the blind evaluation.\n\nReply in Russian. Give an analysis, then finish with a concrete, frozen `method_spec` that can be copied verbatim into a fresh second chat. The `method_spec` must contain:\n- stable feature IDs, binary definitions, and explicit handling of ambiguity or missing information;\n- for every feature, an extraction method: deterministic rule, CPU-based computation, or a small approximately 3B LLM, plus its expected reliability;\n- one explicit compact decision rule (a deterministic decision tree or another fully specified rule), including its score convention, threshold, and an explicit fallback that reports uncertainty;\n- counterexamples, likely failure modes, and features you judge unreliable.\n\nDo not choose a method from the apparent class balance, do not impose a class quota, and do not claim that 40 examples establish feature quality. Keep the final method small enough to apply consistently to a later blind batch.\n\n## Labeled discovery problems\n""")
    write_problem_blocks(out, entries, include_label=True)
    return out.getvalue()


def make_stage_two(entries: list[dict[str, object]]) -> str:
    from io import StringIO

    out = StringIO()
    out.write("""Use a fresh chat if possible. Attach the frozen `method_spec` produced in stage 1, then apply it exactly to the following unseen original mathematical problem statements. Do not revise, tune, simplify, or expand the method after seeing this batch. Do not use the batch distribution to infer a class quota.\n\nDo not look up these tasks, their source dataset, labels, answers, or metadata externally. General reasoning tools are allowed, but do not use external task lookup. There is no key available to you, so do not ask to validate your own quality.\n\nFor every opaque ID below, output one object in a parseable `predictions.json` JSON array. Each ID must appear exactly once. Each object must have `id`, `features` (a mapping from the frozen feature IDs to `true`, `false`, or `null` for uncertainty), and `predicted_label` (`robust` or `nonrobust`). `robust_score` in [0, 1] is optional; include it only if it follows the frozen score convention and threshold. After the JSON, write a brief Russian aggregate explanation outside the JSON. Do not put comments inside the JSON.\n\n## Blind prediction problems\n""")
    write_problem_blocks(out, entries, include_label=False)
    return out.getvalue()


def verify_prompt_blocks(prompt: str, entries: list[dict[str, object]], labels: bool) -> None:
    found = re.findall(r"\[\[BEGIN PROBLEM ([^]]+)\]\]\n(.*?)\n\[\[END PROBLEM \1\]\]", prompt, flags=re.DOTALL)
    expected = [(str(x["id"]), str(x["original_problem"])) for x in entries]
    if found != expected:
        raise ValueError("prompt problem blocks are not exact source texts in the expected order")
    if labels:
        shown = re.findall(r"Historical label for this problem: (robust|nonrobust)", prompt)
        if shown != [str(x["display_label"]) for x in entries]:
            raise ValueError("stage-one labels do not match the selected entries")
    else:
        forbidden = ("Historical label for this problem", "historic_label", "family_id", "dataset_id", "problem_id", "seed")
        if any(token in prompt for token in forbidden):
            raise ValueError("stage-two prompt exposes forbidden metadata")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("text-only-probe"))
    parser.add_argument("--seed", type=int, required=True, help="Keep this value private; it is recorded only in PRIVATE/manifest.json.")
    args = parser.parse_args()
    families = load_families(args.source_dir)
    rng = random.Random(args.seed)
    robust = [x for x in families if x["historic_label"]]
    nonrobust = [x for x in families if not x["historic_label"]]
    if len(robust) != 36 or len(nonrobust) != 101:
        raise ValueError("unexpected source label counts")
    stage_one_families = rng.sample(robust, 20) + rng.sample(nonrobust, 20)
    stage_one_ids = opaque_ids(40, rng)
    stage_one = []
    for item, opaque_id in zip(stage_one_families, stage_one_ids, strict=True):
        stage_one.append({**item, "id": opaque_id, "display_label": "robust" if item["historic_label"] else "nonrobust"})
    stage_two_families = [x for x in families if x["family_id"] not in {y["family_id"] for y in stage_one}]
    stage_two_ids = opaque_ids(97, rng)
    stage_two = [{**item, "id": opaque_id} for item, opaque_id in zip(stage_two_families, stage_two_ids, strict=True)]
    rng.shuffle(stage_one)
    rng.shuffle(stage_two)
    if len(stage_one) != 40 or len(stage_two) != 97 or {x["family_id"] for x in stage_one} & {x["family_id"] for x in stage_two}:
        raise ValueError("invalid family-level split")
    if len({x["id"] for x in stage_one + stage_two}) != 137:
        raise ValueError("opaque IDs are not globally unique")
    output = args.output_dir
    external = output / "external"
    private = output / "PRIVATE"
    external.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    stage_one_prompt = make_stage_one(stage_one)
    stage_two_prompt = make_stage_two(stage_two)
    verify_prompt_blocks(stage_one_prompt, stage_one, labels=True)
    verify_prompt_blocks(stage_two_prompt, stage_two, labels=False)
    (external / "01_discover.md").write_text(stage_one_prompt, encoding="utf-8", newline="\n")
    (external / "02_predict.md").write_text(stage_two_prompt, encoding="utf-8", newline="\n")
    answer_key = {
        "schema_version": 1,
        "label_meaning": "historic_label: true is displayed as robust; false as nonrobust",
        "entries": [
            {"id": x["id"], "family_id": x["family_id"], "historic_label": x["historic_label"], "original_problem": x["original_problem"]}
            for x in stage_one + stage_two
        ],
    }
    manifest = {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "source_sha256": {
            ".source-mapping.json": sha256(args.source_dir / ".source-mapping.json"),
            "source/all_original_tasks.json": sha256(args.source_dir / "source" / "all_original_tasks.json"),
            ".source-metadata.json": sha256(args.source_dir / ".source-metadata.json"),
        },
        "seed": args.seed,
        "shuffling_algorithm": "Python random.Random(seed); stratified sample 20 true and 20 false labels; unique 64-bit hexadecimal opaque IDs; independently shuffled stage entries",
        "split_ids": {"stage_01": [x["id"] for x in stage_one], "stage_02": [x["id"] for x in stage_two]},
        "split_counts": {"stage_01": {"robust": 20, "nonrobust": 20}, "stage_02": {"robust": 16, "nonrobust": 81}},
    }
    (private / "answer_key.json").write_text(json.dumps(answer_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (private / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"families": len(families), "stage_01": len(stage_one), "stage_02": len(stage_two), "output_dir": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
