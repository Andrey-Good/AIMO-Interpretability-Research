"""CPU-only schema/provenance boundary checks; no model, inference or fitting."""
import copy
import unittest
from research.token_windows_candidate_config import (
    BASE_CONFIGS, DEFAULT_PARAMETERS, complete_config, proposal_config,
    original_source_config, config_fingerprint, training_contract, assert_matching_training_contract,
)


class CandidateConfigTests(unittest.TestCase):
    def test_all_initial_configs_have_exact_default_semantics(self):
        for name, config in BASE_CONFIGS.items():
            full = complete_config(config)
            self.assertEqual({k: full[k] for k in DEFAULT_PARAMETERS}, DEFAULT_PARAMETERS)
            self.assertEqual(original_source_config(full), config)
            self.assertEqual(full['name'], name)

    def test_each_new_single_move_is_distinct_and_not_initial_api(self):
        fingerprints = set()
        for changes in ({'width':16}, {'hidden_size':8}, {'learning_rate':.0003}, {'weight_decay':.001}, {'weight_decay':.1}):
            config = proposal_config('output_windows_32', changes)
            fingerprints.add(config_fingerprint(config))
            self.assertEqual(complete_config(config), config)
            with self.assertRaises(RuntimeError):
                original_source_config(config)
        self.assertEqual(len(fingerprints), 5)

    def test_changed_config_cannot_reuse_old_candidate_id(self):
        with self.assertRaises(ValueError):
            complete_config(dict(BASE_CONFIGS['output_windows_32'], hidden_size=8))

    def test_unknown_whole_nonfinite_and_multiple_changes_rejected(self):
        for config in (
            {'name':'output_windows_32','width':32,'lr':.0003},
            {'name':'whole','width':None},
            {'name':'output_windows_32','width':True},
            {'name':'output_windows_32','width':32,'learning_rate':float('nan')},
        ):
            with self.assertRaises(ValueError):
                complete_config(config)
        for changes in ({'hidden_size':32}, {'width':64}, {'learning_rate':.003}, {'hidden_size':8,'learning_rate':.0003}):
            with self.assertRaises(ValueError):
                proposal_config('output_windows_32', changes)
        with self.assertRaises(ValueError):
            proposal_config('output_windows_128', {'hidden_size':8})

    def test_contract_binds_exact_config_source_and_split(self):
        config = proposal_config('output_windows_32', {'hidden_size':8})
        contract = training_contract(config, {'future_predictor':'a'*64}, 'b'*64)
        receipt = {'config':config, 'training_contract':copy.deepcopy(contract)}
        checkpoint = copy.deepcopy(receipt)
        self.assertTrue(assert_matching_training_contract(contract, receipt, checkpoint))
        checkpoint['training_contract']['split_sha256'] = 'c'*64
        with self.assertRaises(ValueError):
            assert_matching_training_contract(contract, receipt, checkpoint)
        with self.assertRaises(ValueError):
            assert_matching_training_contract(contract, {}, {})


if __name__ == '__main__':
    unittest.main()
