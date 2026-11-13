"""IO and hand-computed math only: these checks do not fit/evaluate a predictor."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from research import _support as io
from research import masked_mlp as recipe
from research.masked_mlp import features, synthetic_fixture


class BatchMathTests(unittest.TestCase):
    def test_recipe_rejects_split_overlap_before_model_or_fit(self):
        config = recipe.Config(name="unused-refactor-test")
        train, valid = synthetic_fixture()
        with patch.object(recipe, "Head", side_effect=AssertionError("Model must not be constructed")) as head:
            with self.assertRaisesRegex(ValueError, "overlap"):
                recipe.run(config, train, [train[0], *valid])
        head.assert_not_called()

    def test_shared_metrics_keep_rows_separate_from_equal_family_weights(self):
        # Fixed numbers, no model inference: the larger family must not dominate pooled metrics.
        p, y = torch.tensor([.9, .9, .9, .2]), torch.tensor([1., 1., 1., 0.])
        metrics = recipe.metrics(p, y, ["a", "a", "a", "b"], .5)
        expected = torch.nn.functional.binary_cross_entropy(torch.tensor([.9, .2]), torch.tensor([1., 0.]))
        self.assertAlmostEqual(metrics["pooled_family_logloss"], float(expected), places=7)
        self.assertNotEqual(metrics["row_logloss"], metrics["pooled_family_logloss"])
        self.assertEqual(metrics["pooled_family_accuracy"], 1.)

    def test_padding_and_masked_mean_hand_example(self):
        def sample(name, values):
            x = torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1)
            prompt = torch.arange(len(x)) < 1
            return dict(id=name, family_id=name, label=False, tensors=dict(attention=x, mlp=2*x),
                        prompt_mask=prompt, generated_mask=~prompt)
        batch = io.collate_activations([sample("a", [1, 3]), sample("b", [6])])
        self.assertEqual(batch["mask"].tolist(), [[True, True], [True, False]])
        self.assertEqual(batch["generated_mask"].tolist(), [[False, True], [False, False]])
        batch["tensors"]["attention"][1, 1] = float("nan")
        self.assertTrue(torch.equal(features(batch["tensors"], batch["mask"]), torch.tensor([[2., 4.], [6., 12.]])))
        # Labels and family IDs are not inputs to the feature function.
        batch["y"].fill_(1)
        self.assertTrue(torch.equal(features(batch["tensors"], batch["mask"]), torch.tensor([[2., 4.], [6., 12.]])))

    def test_no_observed_tokens_and_nonfinite_observation_rejected(self):
        x = {key: torch.ones(1, 2, 1, 1) for key in ("attention", "mlp")}
        with self.assertRaises(ValueError):
            features(x, torch.zeros(1, 2, dtype=torch.bool))
        x["mlp"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            features(x, torch.ones(1, 2, dtype=torch.bool))

    def test_fixture_split_is_explicit_disjoint_and_reproducible(self):
        train, valid = synthetic_fixture()
        again, _ = synthetic_fixture()
        self.assertEqual((len(train), len(valid)), (48, 16))
        self.assertFalse({s["family_id"] for s in train} & {s["family_id"] for s in valid})
        self.assertTrue(torch.equal(train[0]["tensors"]["attention"], again[0]["tensors"]["attention"]))
        custom, _ = synthetic_fixture(seed=999)
        self.assertEqual(custom[0]["selection"]["fixture_seed"], 999)
        self.assertEqual(custom[0]["label_compatibility"], "SYNTHETIC")


class AcceptedIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root / "accepted/worker"
        self.folder.mkdir(parents=True)
        (self.root / "_evidence").mkdir()
        self.manifest, shards = [], []
        for start, end in ((0, 3), (3, 5)):
            path = self.folder / f"shard-{start}.safetensors"
            tensors = dict(input_ids=torch.arange(10+start, 10+end), position_ids=torch.arange(start, end),
                           token_roles=torch.zeros(end-start, dtype=torch.int64))
            for field in ("attention", "mlp"):
                for layer in range(2):
                    tensors[f"{field}_{layer:02d}"] = (torch.arange(start, end).float()[:, None] + layer*10).expand(-1, 2).contiguous()
            save_file(tensors, path, metadata=dict(protocol_hash="protocol"))
            shards.append(dict(key=path.name, sha256=io.file_hash(path), start=start, end=end, protocol_hash="protocol"))
            self.add_file(path)
        record = dict(status="COMPLETE_VERIFIED", finish_reason="eos", task_id="task", protocol_hash="protocol",
                      total_tokens=5, prompt_length=2, prompt_token_ids=[10, 11], generated_token_ids=[12, 13, 14],
                      protocol=dict(num_layers=2, hidden_size=2), official_label_provenance=[dict(is_robust=True)],
                      task_metadata=dict(split_group_id="explicit-group", original_text_sha256="text"), shards=shards)
        path = self.folder / "record.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        self.add_file(path)
        io.write_json(self.root / "_evidence/download-manifest.json", self.manifest)
        io.write_json(self.root / "_evidence/tasks-62.json", [dict(task_id="task", folder="worker", record="record.json",
                      is_robust=True, total_tokens=5, shard_count=2, protocol_hash="protocol", original_text_sha256="text")])

    def add_file(self, path):
        self.manifest.append(dict(relative_path=path.relative_to(self.root).as_posix(), group="accepted",
                                  size=path.stat().st_size, sha256Checksum=io.file_hash(path)))

    def test_order_cross_shard_interval_and_phase_masks(self):
        item = io.accepted_records(self.root, ["task"])[0]
        sample = io.load_activation_sample(item, fields=("attention", "mlp"), layers=(1, 0), token_start=1, token_stop=4)
        self.assertEqual(sample["family_id"], "explicit-group")
        self.assertEqual(sample["tensors"]["attention"][:, :, 0].tolist(), [[11., 1.], [12., 2.], [13., 3.]])
        self.assertEqual(sample["prompt_mask"].tolist(), [True, False, False])
        self.assertEqual(sample["generated_mask"].tolist(), [False, True, True])

    def test_partial_download_is_not_a_ready_record(self):
        (self.folder / "shard-3.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            io.accepted_records(self.root, ["task"])

    def test_same_size_corruption_is_rejected_before_tensor_use(self):
        item = io.accepted_records(self.root, ["task"])[0]
        path = self.folder / "shard-0.safetensors"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "checksum"):
            io.load_activation_sample(item, fields=("attention",), layers=(0,), token_start=0, token_stop=1)


if __name__ == "__main__":
    unittest.main()
