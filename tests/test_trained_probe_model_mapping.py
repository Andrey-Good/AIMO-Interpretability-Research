"""The trained-probe wrapper must not reuse an artifact across checkpoints."""

from __future__ import annotations

import importlib.util
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "solutions" / "trained-probe" / "probe_inference.py"


def load_module():
    spec = importlib.util.spec_from_file_location("trained_probe_mapping_test", MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load trained-probe inference")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TrainedProbeModelMappingTests(unittest.TestCase):
    def test_generic_artifact_cannot_serve_a_different_model(self) -> None:
        probe = load_module()
        payload = {
            "schema_version": 2,
            "artifact_type": "all_folds_layers_seed_probe_ensemble",
            "groups": [object()],
            "best_layer_index": 0,
            "model_id": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
        }
        with tempfile.TemporaryDirectory() as temporary:
            artifact = Path(temporary) / "probe_artifact.pkl"
            with artifact.open("wb") as stream:
                pickle.dump(payload, stream)
            original = probe._artifact_candidates
            probe._artifact_candidates = lambda _model_id: [artifact]
            try:
                self.assertIsNone(probe._load_artifact("Qwen/Qwen3.5-4B"))
            finally:
                probe._artifact_candidates = original


if __name__ == "__main__":
    unittest.main()
