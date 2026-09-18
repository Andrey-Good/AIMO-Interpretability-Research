"""Dataset conversion keeps model and reasoning-effort identities separate."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMPORTER_PATH = ROOT / "scripts" / "import_hf_dataset.py"


def load_importer():
    spec = importlib.util.spec_from_file_location("import_reasoning_effort_test", IMPORTER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load dataset importer")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ImportReasoningEffortTests(unittest.TestCase):
    def test_effort_is_part_of_case_identity_and_input_contract(self) -> None:
        importer = load_importer()
        rows = [
            {
                "model_id": "Qwen/Qwen3.5-4B",
                "dataset_id": "dataset",
                "problem_id": "problem",
                "original_problem": "Prove x = x.",
                "reasoning_effort": "low",
                "model_is_robust": True,
            },
            {
                "model_id": "Qwen/Qwen3.5-4B",
                "dataset_id": "dataset",
                "problem_id": "problem",
                "original_problem": "Prove x = x.",
                "reasoning_effort": "medium",
                "model_is_robust": False,
            },
        ]

        cases, labels, summary = importer.convert_rows(rows)

        self.assertEqual(
            cases,
            [
                {
                    "id": "case-a883894b3b9438aee9200a4b",
                    "model_id": "Qwen/Qwen3.5-4B",
                    "problem": "Prove x = x.",
                    "reasoning_effort": "low",
                },
                {
                    "id": "case-8f3a4359c58beb6354cd0a62",
                    "model_id": "Qwen/Qwen3.5-4B",
                    "problem": "Prove x = x.",
                    "reasoning_effort": "medium",
                },
            ],
        )
        self.assertEqual([label["is_robust"] for label in labels], [True, False])
        self.assertEqual(summary["cases"], 2)


if __name__ == "__main__":
    unittest.main()
