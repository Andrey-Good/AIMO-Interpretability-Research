import math
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from research._activation_store import native_float_bits, write_completed
from research._collector import FORMAT_VERSION, collect_all
from research._support import ROPE_POLICIES, validate_rope_scaling, verify_two_gpu_collection_model


class KaggleCompatibilityTests(unittest.TestCase):
    def test_native_float_bits_preserve_fp16_and_bf16(self):
        for dtype in (torch.float16, torch.bfloat16):
            value = torch.tensor([1.5, -2.0], dtype=dtype)
            self.assertEqual(native_float_bits(value).dtype, torch.uint16)
            self.assertTrue(torch.equal(native_float_bits(value).view(dtype), value))

    def test_tiny_fp16_archive_names_and_declares_native_bits(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from research._collector import collect_case
        from research.tests.test_activation_store import ActivationStoreTests

        config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=36,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
        model = Qwen3ForCausalLM(config).to(dtype=torch.float16).eval()
        args = SimpleNamespace(max_prompt_tokens=32, max_new_tokens=2, do_sample=False, temperature=1.0,
                               selection_seed=7)
        case = {"case_id": "f:original", "family_id": "f", "variant_id": "original", "text": "2+2?"}
        with tempfile.TemporaryDirectory() as temporary:
            path = collect_case(model, ActivationStoreTests.TinyChatTokenizer(), case, args,
                                {"model": "tiny"}, Path(temporary) / "fp16.h5", is_raw=True)
            import h5py
            with h5py.File(path) as h5:
                manifest = json.loads(h5.attrs["manifest"])
                self.assertEqual(manifest["state_dtype"], "torch.float16")
                self.assertEqual(manifest["state_encoding"], "little-endian uint16 native fp16 bits")
                self.assertIn("anchors_h_fp16", h5)
                self.assertIn("raw_q_h_fp16", h5)
                self.assertNotIn("anchors_h_bf16", h5)
                values = torch.from_numpy(h5["anchors_h_fp16"][:])
                self.assertEqual(values.dtype, torch.uint16)
                self.assertTrue(torch.isfinite(values.view(torch.float16)).all())

    def test_residual_hook_is_input_layernorm_input(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from research._collector import HookCapture

        config = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
        model = Qwen3ForCausalLM(config).to(dtype=torch.float16).eval()
        residuals = []
        handle = model.model.layers[1].input_layernorm.register_forward_pre_hook(
            lambda _module, inputs: residuals.append(inputs[0].detach().clone()))
        try:
            with torch.inference_mode(), HookCapture(model) as hooks:
                model(input_ids=torch.tensor([[3, 4, 5]]), use_cache=True, return_dict=True)
                captured = hooks.take()
        finally:
            handle.remove()
        self.assertEqual(len(residuals), 1)
        torch.testing.assert_close(captured[1]["r"], residuals[0])

    def test_revision_scoped_legacy_yarn_becomes_final_scalar_one(self):
        key, policy = next(iter(ROPE_POLICIES.items()))
        normalized = {**policy["required_legacy"], "rope_theta": 1_000_000,
                      "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0}
        config = SimpleNamespace(rope_scaling=normalized, rope_theta=1_000_000,
                                 max_position_embeddings=131072)
        found = validate_rope_scaling(*key, config)
        self.assertEqual(found["policy"], "vllm-yarn-legacy")
        self.assertEqual(config.rope_scaling["attention_factor"], 1.0)
        self.assertNotIn("attn_factor", config.rope_scaling)
        self.assertEqual({key: value for key, value in config.rope_scaling.items() if key != "attention_factor"},
                         {key: value for key, value in normalized.items() if key != "attn_factor"})
        self.assertEqual(found["effective"]["rope_theta"], 1_000_000)
        self.assertAlmostEqual(policy["required_legacy"]["attn_factor"] * (1 + .1 * math.log(4)), 1.0)

    def test_unknown_legacy_yarn_fails_closed(self):
        config = SimpleNamespace(rope_scaling={"rope_type": "yarn", "factor": 4.0,
                                 "original_max_position_embeddings": 32768, "attn_factor": .8})
        with self.assertRaisesRegex(ValueError, "revision-scoped"):
            validate_rope_scaling("other", "revision", config)

    def test_cpu_or_disk_device_map_is_rejected(self):
        model = SimpleNamespace(hf_device_map={"model.layers.0": 0, "model.layers.1": "cpu"},
                                model=SimpleNamespace(rotary_emb=SimpleNamespace(attention_scaling=1.0)))
        with self.assertRaisesRegex(ValueError, "forbids"):
            verify_two_gpu_collection_model(model)

    def test_nonfinite_case_stops_instead_of_becoming_a_skipped_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(out=Path(temporary), max_seconds=60, max_new_tokens=32,
                                   max_prompt_tokens=64, selection_seed=7, do_sample=False,
                                   temperature=1.0)
            case = {"case_id": "f:original", "family_id": "f", "variant_id": "original", "text": "q"}
            with patch("research._collector.collect_case", side_effect=ValueError("nonfinite hook tensors")):
                with self.assertRaisesRegex(ValueError, "nonfinite"):
                    collect_all(None, None, [case], args, {"model": "test"}, raw={"f"})

    def test_low_disk_stops_before_starting_the_next_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(out=Path(temporary), max_seconds=60, min_free_bytes=2,
                                   max_new_tokens=32, max_prompt_tokens=64, selection_seed=7,
                                   do_sample=False, temperature=1.0)
            case = {"case_id": "f:original", "family_id": "f", "variant_id": "original", "text": "q"}
            with patch("research._collector.shutil.disk_usage", return_value=SimpleNamespace(free=1)), \
                 patch("research._collector.collect_case") as collect_case:
                result = collect_all(None, None, [case], args, {"model": "test"}, raw={"f"})
            self.assertEqual(result["status"], "disk_low")
            self.assertEqual(result["completed"], 0)
            collect_case.assert_not_called()

    def test_resume_refuses_a_32_token_archive_for_a_2048_token_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(out=root, max_seconds=60, max_new_tokens=2048,
                                   max_prompt_tokens=64, selection_seed=7, do_sample=False,
                                   temperature=1.0)
            case = {"case_id": "f:original", "family_id": "f", "variant_id": "original", "text": "q"}
            model_spec = {"model": "test"}
            manifest = {"format": FORMAT_VERSION, "case_id": case["case_id"],
                        "input_sha256": hashlib.sha256(case["text"].encode()).hexdigest(), "model": model_spec,
                        "max_new_tokens": 32, "max_prompt_tokens": args.max_prompt_tokens,
                        "selection_seed": args.selection_seed, "do_sample": args.do_sample,
                        "temperature": args.temperature,
                        "collector_sha256": hashlib.sha256(Path(collect_all.__code__.co_filename).read_bytes()).hexdigest(),
                        "store_sha256": hashlib.sha256(Path(collect_all.__code__.co_filename).with_name("_activation_store.py").read_bytes()).hexdigest(),
                        "raw_subset": True}
            path = root / "cases" / "f__original.h5"
            write_completed(path, manifest, {"x": torch.tensor([1])})
            with self.assertRaisesRegex(ValueError, "does not validate"):
                collect_all(None, None, [case], args, model_spec, raw={"f"})


if __name__ == "__main__":
    unittest.main()
