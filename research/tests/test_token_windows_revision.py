"""Scope/resource/review-chain tests without scientific fitting."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from research import token_windows__support as s
from research.token_windows_experiment import CANDIDATES,OPTIONAL_CANDIDATES

class RevisionChecks(unittest.TestCase):
    def test_actual_pilot_scope_forecast_and_excluded_whole(self):
        core=s.scope_forecast(CANDIDATES)
        all_heads=s.scope_forecast(CANDIDATES+OPTIONAL_CANDIDATES)
        self.assertEqual(core['maximum_fits'],80)
        self.assertEqual(all_heads['maximum_fits'],160)
        self.assertEqual(core['maximum_epochs'],160)
        self.assertGreater(core['sum_fit_train_case_ratios'],40)
        self.assertGreater(all_heads['projected_scientific_seconds'],core['projected_scientific_seconds'])
        with self.assertRaisesRegex(RuntimeError,'Excluded whole'):
            s.scope_forecast([dict(name='output_whole',width=None)])
        self.assertEqual([c['name'] for c in CANDIDATES],['length_metadata','output_windows_32'])

    def test_original_budget_anchor_and_pilot_exact_bytes_preserved(self):
        history=s.CACHE/'history/pre-67240a61'
        for name in ('budget.json','budget-anchor-sha256.txt','pilot-receipt.json'):
            self.assertEqual((s.CACHE/name).read_bytes(),(history/name).read_bytes())
        b=s.read(s.CACHE/'budget.json')
        self.assertEqual(b['absolute_deadline_unix']-b['started_unix'],43200)
        self.assertEqual(b['packet_sha256'],s.digest(history/'neutral-pre-review-packet.json'))

    def test_stale_pre_rejected_and_exact_ready_pre_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp)
            study=cache/'study'
            study.mkdir()
            (study/'REVISION_RU.md').write_text('test revision',encoding='utf-8')
            for name in ('technical-delta-receipt.json','independent-pre-review-receipt.json','preparation-receipt.json'):
                s.save(cache/name,dict(test_only=True))
            p=dict(scientific_revision=True,code_hashes={},input_freeze_sha256=s.digest(s.FREEZE),
                plan_sha256=s.digest(study/'REVISION_RU.md'),
                technical_delta_receipt_sha256=s.digest(cache/'technical-delta-receipt.json'),
                prior_PRE_receipt_sha256=s.digest(cache/'independent-pre-review-receipt.json'),
                preparation_receipt_sha256=s.digest(cache/'preparation-receipt.json'))
            s.save(cache/'neutral-pre-review-packet.json',p)
            packet_sha=s.digest(cache/'neutral-pre-review-packet.json')
            r=dict(packet_sha256='old-packet',verdict='READY')
            s.save(cache/'independent-revision-pre-review-receipt.json',r)
            gate=dict(approved=True,packet_sha256=packet_sha,allowed_stages=['study'],
                fresh_sol_review=s.digest(cache/'independent-revision-pre-review-receipt.json'),
                remarks_delivered_to_user=True,new_12h_budget_authorized=True,
                technical_delta_receipt_sha256=p['technical_delta_receipt_sha256'])
            s.save(cache/'root-run-gate.json',gate)
            with patch.object(s,'CACHE',cache),patch.object(s,'STUDY',study),patch.object(s,'code_hashes',return_value={}):
                with self.assertRaisesRegex(RuntimeError,'Fresh exact scientific revision'):
                    s.require_gate('study')
                r['packet_sha256']=packet_sha
                s.save(cache/'independent-revision-pre-review-receipt.json',r)
                gate['fresh_sol_review']=s.digest(cache/'independent-revision-pre-review-receipt.json')
                s.save(cache/'root-run-gate.json',gate)
                self.assertTrue(s.require_gate('study')['scientific_revision'])
                r['verdict']='HOLD'
                s.save(cache/'independent-revision-pre-review-receipt.json',r)
                gate['fresh_sol_review']=s.digest(cache/'independent-revision-pre-review-receipt.json')
                s.save(cache/'root-run-gate.json',gate)
                with self.assertRaises(RuntimeError):
                    s.require_gate('study')

if __name__=='__main__':
    unittest.main()
