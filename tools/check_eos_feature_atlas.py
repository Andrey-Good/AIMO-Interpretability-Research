"""Audit the public EOS atlas against all local completed H5 schemas."""
from __future__ import annotations

from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import sys

import h5py

from _eos_atlas_page import grouping_manifest
from _eos_atlas_rows import ROWS


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "eos-explorer"
CASES = ROOT / "data" / "eos-corpus" / "cases"
HEADINGS = ["Поле", "Что за данные", "Форма простыми словами", "Где в модели", "Что это", "Где и что: подробно", "Охват", "Ограничение"]


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.in_row = False
        self.in_cell = False
        self.cell = ""
        self.row = []
        self.rows = {"atlas": [], "auxiliary": []}
        self.headings = {"atlas": [], "auxiliary": []}
        self.in_head = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table" and attrs.get("id") in self.rows:
            self.current = attrs["id"]
        elif self.current and tag == "thead":
            self.in_head = True
        elif self.current and tag == "tr":
            self.in_row = True
            self.row = []
        elif self.in_row and tag in {"td", "th"}:
            self.in_cell = True
            self.cell = ""

    def handle_data(self, data):
        if self.in_cell:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.in_cell:
            self.row.append(self.cell.strip())
            self.in_cell = False
        elif tag == "tr" and self.in_row:
            (self.headings if self.in_head else self.rows)[self.current].append(self.row)
            self.in_row = False
        elif tag == "thead" and self.current:
            self.in_head = False
        elif tag == "table":
            self.current = None


def check() -> None:
    expected = grouping_manifest()
    actual = json.loads((DOCS / "grouping_manifest.json").read_text(encoding="utf-8"))
    assert actual == expected, "grouping_manifest.json differs from source rows"
    assert len({row["id"] for row in ROWS}) == len(ROWS), "duplicate row ID"
    assert all(row["classification"] in {"direct activation/output feature candidate", "auxiliary sequence feature candidate"} for row in ROWS)

    parsed = Tables()
    html = (DOCS / "feature_atlas.html").read_text(encoding="utf-8")
    parsed.feed(html)
    for table in ("atlas", "auxiliary"):
        assert parsed.headings[table] == [HEADINGS], f"wrong {table} headings"
        assert all(len(row) == 8 and all(cell for cell in row) for row in parsed.rows[table]), f"empty or missing {table} cell"
    direct = sum(row["classification"].startswith("direct") for row in ROWS)
    auxiliary = len(ROWS) - direct
    assert len(parsed.rows["atlas"]) == direct
    assert len(parsed.rows["auxiliary"]) == auxiliary
    assert not any(marker in html for marker in ("TODO", "TBD", "ЗАГЛУШКА", "[описание]"))
    assert 'id="search"' in html and 'data-filter="geometry"' in html and 'toLocaleLowerCase' in html
    assert 'model_map.svg' in html and (DOCS / "model_map.svg").exists()

    paths = sorted(CASES.glob("*.h5"))
    assert len(paths) == 402, f"expected 402 H5 files, got {len(paths)}"
    datasets, manifest_fields, attrs = Counter(), Counter(), Counter()
    for path in paths:
        with h5py.File(path) as h5:
            datasets.update(h5.keys())
            attrs.update(h5.attrs.keys())
            manifest = json.loads(h5.attrs["manifest"])
            manifest_fields.update(manifest.keys())
            assert manifest["case_id"] == path.stem.replace("__", ":", 1), path
            prompt_len, generated_len = len(h5["prompt_ids"]), len(h5["generated_ids"])
            assert prompt_len == manifest["prompt_tokens"] and generated_len == manifest["generated_tokens"], path
            fixed = {
                "anchor_positions": (3,), "anchor_present": (3,), "anchors_h_fp16": (3, 36, 4096),
                "prompt_geometry": (prompt_len, 36, 13), "generated_geometry": (generated_len, 36, 13),
                "generated_roles": (generated_len,), "service_mask": (generated_len,),
                "q_mask": (prompt_len,), "top_ids": (generated_len, 20), "top_logits": (generated_len, 20),
                "output_metrics": (generated_len, 4), "phase_geometry_n": (4,),
                "phase_geometry_mean": (4, 468), "phase_geometry_m2": (4, 468),
                "phase_h_n": (4,), "phase_h_mean": (4, 147456), "phase_h_m2": (4, 147456),
                "sparse_positions": (len(h5["sparse_h_fp16"]),),
                "sparse_selection_roles": (len(h5["sparse_h_fp16"]),),
            }
            assert all(h5[name].shape == shape for name, shape in fixed.items()), path
            assert h5["sparse_h_fp16"].shape[1:] == (12, 4096), path
            assert ("raw_q_h_fp16" in h5) == manifest["raw_subset"], path
            if manifest["raw_subset"]:
                for prefix, positions in (("raw_q_", "raw_q_positions"), ("raw_g_", "raw_g_positions")):
                    for part in ("h", "a", "m"):
                        assert h5[f"{prefix}{part}_fp16"].shape == (len(h5[positions]), 36, 4096), path
    assert dict(sorted(datasets.items())) == expected["expected_dataset_counts"], "dataset coverage mismatch"
    assert set(manifest_fields) == set(expected["expected_manifest_fields"]), "unmapped manifest field"
    assert set(attrs) == set(expected["expected_h5_attrs"]), "unmapped H5 attribute"
    assert all(count == 402 for count in manifest_fields.values())
    assert all(count == 402 for count in attrs.values())
    assignments = expected["assignments"]
    for name in datasets:
        if name not in expected["containers"]:
            assert name in assignments, f"unassigned H5 dataset: {name}"
    for name in manifest_fields:
        assert f"manifest.{name}" in assignments, f"unassigned manifest field: {name}"
    for name in attrs:
        assert f"attr.{name}" in assignments
    for name, width in (("prompt_geometry", 13), ("generated_geometry", 13), ("output_metrics", 4)):
        for index in range(width):
            assert f"{name}[{index}]" in assignments, f"unassigned channel: {name}[{index}]"
    print(f"PASS: {len(paths)} H5; {len(datasets)} dataset names (22 common, 8 raw); {len(manifest_fields)} manifest fields; {len(ROWS)} rows ({direct} main, {auxiliary} auxiliary); 8 complete columns")


if __name__ == "__main__":
    try:
        check()
    except (AssertionError, OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1)
