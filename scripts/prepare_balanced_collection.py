"""Prepare a fixed, label-free balanced activation-collection subset locally.

Historical labels select the 72 families here and are recorded only in the local
manifest.  The two JSON files intended for Kaggle contain text and opaque family
IDs only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]


def canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def tasks(payload: dict, fields: set[str], name: str) -> list[dict]:
    rows = payload.get("tasks")
    if set(payload) != {"tasks"} or not isinstance(rows, list) or not rows:
        raise ValueError(f"{name}: expected a nonempty {{'tasks': [...]}} payload")
    if any(not isinstance(row, dict) or set(row) != fields for row in rows):
        raise ValueError(f"{name}: unexpected task schema")
    return rows


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the fixed 36 true + 36 sampled false collection inputs")
    parser.add_argument("--mapping", type=Path, required=True, help="LOCAL historic-label source mapping")
    parser.add_argument("--originals", type=Path, default=ROOT / "data" / "collection_original_tasks.json")
    parser.add_argument("--variations", type=Path, default=ROOT / "variations_tasks.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--k", type=int, required=True, help="randomly retain this many of v01..v10 per family")
    args = parser.parse_args()
    if not 1 <= args.k <= 10:
        parser.error("--k must be in 1..10")

    originals = tasks(read_json(args.originals), {"family_id", "original_problem"}, "originals")
    variations = tasks(read_json(args.variations), {"family_id", "variants"}, "variations")
    original_by_id = {row["family_id"]: row for row in originals}
    variation_by_id = {row["family_id"]: row for row in variations}
    if len(original_by_id) != len(originals) or set(original_by_id) != set(variation_by_id):
        raise ValueError("original and variation family IDs must match uniquely")
    for family, row in variation_by_id.items():
        variants = row["variants"]
        if (not isinstance(variants, list) or len(variants) != 10 or
                {item.get("variant_id") for item in variants if isinstance(item, dict)} != {f"v{i:02d}" for i in range(1, 11)}):
            raise ValueError(f"{family}: require exactly v01..v10")

    mapping = read_json(args.mapping)
    families = mapping.get("families")
    if not isinstance(families, list):
        raise ValueError("mapping: missing families list")
    labels: dict[str, bool] = {}
    for row in families:
        if not isinstance(row, dict) or not isinstance(row.get("family_id"), str) or not isinstance(row.get("historic_label"), bool):
            raise ValueError("mapping: every family needs family_id and boolean historic_label")
        if row["family_id"] in labels:
            raise ValueError("mapping: duplicate family ID")
        labels[row["family_id"]] = row["historic_label"]
    if set(labels) != set(original_by_id):
        raise ValueError("mapping/input family IDs differ")
    true_ids = sorted(family for family, label in labels.items() if label)
    false_ids = sorted(family for family, label in labels.items() if not label)
    if (len(true_ids), len(false_ids)) != (36, 101):
        raise ValueError(f"expected 36 true and 101 false families, got {len(true_ids)} true / {len(false_ids)} false")
    sampled_false = sorted(random.Random(args.seed).sample(false_ids, 36))
    selected = set(true_ids) | set(sampled_false)
    # A label-independent order prevents the public label-free payload from exposing
    # class blocks while keeping all subsequent batch offsets reproducible.
    ordered = sorted(selected, key=lambda family: hashlib.sha256(f"balanced-order-v1:{args.seed}:{family}".encode()).digest())
    # Keep the complete, already validated v01..v10 payload.  plan_cases has a
    # strict ten-variant contract; a separate selection file filters it only
    # after validation, without weakening that contract.
    chosen_variants: dict[str, list[str]] = {}
    case_ids: list[str] = []
    for family in ordered:
        if args.k < 2:
            raise ValueError("k must be at least 2 so raw v01/v02 archives retain their fixed contract")
        chosen = ["v01", "v02"] + sorted(random.Random(f"balanced-variants-v1:{args.seed}:{family}").sample(
            [f"v{i:02d}" for i in range(3, 11)], args.k - 2))
        chosen_variants[family] = chosen
        case_ids.extend([f"{family}:original", *(f"{family}:{variant}" for variant in chosen)])

    label_free_originals = {"tasks": originals}
    label_free_variations = {"tasks": variations}
    case_selection = {"format": 1, "case_ids": case_ids}
    manifest = {
        "format": 1,
        "selection": "all-36-historical-true + random-36-of-101-historical-false",
        "seed": args.seed,
        "k": args.k,
        "families": 72,
        "cases": 72 * (args.k + 1),
        "case_order": "family-order=balanced-order-v1, original then v01/v02 plus ascending seeded selection of v03..v10",
        "source_sha256": {"mapping": digest(mapping), "originals": digest({"tasks": originals}), "variations": digest({"tasks": variations})},
        "output_sha256": {"originals": digest(label_free_originals), "variations": digest(label_free_variations),
                          "case_selection": digest(case_selection)},
        "historic_labels_local_only": {"true_family_ids": true_ids, "sampled_false_family_ids": sampled_false},
        "ordered_family_ids": ordered,
        "selected_variant_ids": chosen_variants,
    }
    write_json(args.out / "collection_original_tasks.json", label_free_originals)
    write_json(args.out / "variations_tasks.json", label_free_variations)
    write_json(args.out / "case-selection.json", case_selection)
    write_json(args.out / "selection-manifest.local.json", manifest)
    print(canonical({key: manifest[key] for key in ("seed", "k", "families", "cases", "output_sha256")}))


if __name__ == "__main__":
    main()
