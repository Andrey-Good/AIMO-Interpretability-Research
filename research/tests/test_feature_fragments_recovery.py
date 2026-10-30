"""Small CPU fixtures for one exact recovery; no corpus fit or GPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import research.feature_fragments__support as s
from research.feature_fragments_experiment import validate_fit_scope,configs,endpoints,inner_splits

class RecoveryFixture(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.patches=[patch.object(s,'CACHE',self.root),patch.object(s,'STUDY',self.root/'study'),
            patch.object(s,'code_hashes',return_value={'synthetic-code':'current'}),
            patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'attempt02'})]
        for p in self.patches:p.start()
        s.save(self.root/'neutral-pre-review-packet.json',{'synthetic_scientific_contract':True})
        self.base=s.digest(self.root/'neutral-pre-review-packet.json')
        s.save(self.root/'independent-pre-review-receipt.json',dict(packet_sha256=self.base,allowed_stages=['pilot']))
        self.pre=s.digest(self.root/'independent-pre-review-receipt.json')
        s.save(self.root/'budget.json',dict(started_unix=s.ORIGINAL_START,absolute_deadline_unix=s.ORIGINAL_END,
            budget_seconds=43200,final_reserve_seconds=3600,packet_sha256=self.base))
        self.bsha=s.digest(self.root/'budget.json')
        (self.root/'budget-anchor-sha256.txt').write_text(self.bsha+'\n')
        for name,value in [('BASE_PACKET_SHA',self.base),('BASE_PRE_SHA',self.pre),('ORIGINAL_BUDGET_SHA',self.bsha)]:
            p=patch.object(s,name,value);p.start();self.patches.append(p)
        s.save(self.root/'failure-pilot.json',dict(error_type='NameError',error="name 'began' is not defined"))
        s.save(self.root/'pilot-postSTOP-cleanup-receipt.json',dict(all_owned_pids_absent=True,external_cleanup_complete=True))
        s.save(self.root/'supervisor-pilot.json',dict(status='running',stale_after_outer_cleanup=True))
        (self.root/'STOP').write_text("pilot: NameError: name 'began' is not defined\n")
        archive=self.root/'history/pilot-attempt01/STOP';archive.parent.mkdir(parents=True);archive.write_bytes((self.root/'STOP').read_bytes())
        s.save(self.root/'recovery-stage-manifest.json',dict(files=[]))
        s.save(self.root/'technical-recovery-CPU-checks.json',dict(failures=0,errors=0,source_code_hashes=s.code_hashes()))
        self.packet=dict(attempt_id='attempt02',base_science_packet_sha256=self.base,base_fresh_science_PRE_sha256=self.pre,
            immutable_budget_sha256=self.bsha,current_source_code_hashes=s.code_hashes(),pilot_hard_deadline_unix=s.ORIGINAL_START+3600,
            allowed_stages=['pilot'],maximum_new_fits=7,maximum_total_attempted_fits=8,epochs=2,
            preserved_failure_files=[dict(path=str(p),sha256=s.digest(p)) for p in
                [archive,self.root/'failure-pilot.json',self.root/'pilot-postSTOP-cleanup-receipt.json',self.root/'supervisor-pilot.json']],
            recovery_manifest_sha256=s.digest(self.root/'recovery-stage-manifest.json'),
            technical_CPU_checks_sha256=s.digest(self.root/'technical-recovery-CPU-checks.json'))
        self.packet['job_source_sha256']=s.digest(s.JOB_SOURCE)
        s.save(self.root/'recovery-technical-packet.json',self.packet)
        self.packetsha=s.digest(self.root/'recovery-technical-packet.json')
        s.save(self.root/'root-technical-recovery-acceptance.json',dict(accepted=True,technical_packet_sha256=self.packetsha,
            base_science_PRE_sha256=self.pre,new_fresh_science_PRE_claimed=False,remarks_delivered_to_user=True))
        s.save(self.root/'root-recovery-run-gate.json',dict(approved=True,allowed_stages=['pilot'],attempt_id='attempt02',
            technical_packet_sha256=self.packetsha,ROOT_technical_acceptance_sha256=s.digest(self.root/'root-technical-recovery-acceptance.json'),
            immutable_budget_sha256=self.bsha))
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def test_lineage_accepts_stale_original_supervisor_only_with_cleanup(self):
        s.verify_recovery_lineage(self.packet)
        s.save(self.root/'pilot-postSTOP-cleanup-receipt.json',dict(all_owned_pids_absent=False,external_cleanup_complete=False))
        with self.assertRaises(RuntimeError):s.verify_recovery_lineage(self.packet)
    def test_missing_receipt_denied(self):
        (self.root/'independent-pre-review-receipt.json').unlink()
        with self.assertRaises((RuntimeError,FileNotFoundError)):s.verify_recovery_lineage(self.packet)
    def test_budget_mutation_denied(self):
        b=s.read(self.root/'budget.json');b['absolute_deadline_unix']+=1;s.save(self.root/'budget.json',b)
        with self.assertRaises(RuntimeError):s.verify_recovery_lineage(self.packet)
    def test_base_contract_mutation_denied(self):
        s.save(self.root/'neutral-pre-review-packet.json',{'changed_science':True})
        with self.assertRaises(RuntimeError):s.verify_recovery_lineage(self.packet)
    def test_current_code_mismatch_denied(self):
        with patch.object(s,'code_hashes',return_value={'synthetic-code':'changed'}):
            with self.assertRaises(RuntimeError):s.verify_recovery_lineage(self.packet)
    def test_config_epochs_attempt_mutation_denied(self):
        for key,value in [('epochs',1),('maximum_new_fits',8),('attempt_id','attempt03')]:
            packet=dict(self.packet);packet[key]=value
            with self.assertRaises(RuntimeError):s.verify_recovery_lineage(packet)
    def test_active_STOP_denied_except_exact_archived_failure(self):
        with self.assertRaises(RuntimeError):s.require_recovery_gate('pilot')
        s.require_recovery_gate('pilot',allow_archived_STOP=True)
        (self.root/'STOP').write_text('new human STOP')
        with self.assertRaises(RuntimeError):s.require_recovery_gate('pilot',allow_archived_STOP=True)
    def test_one_exclusive_recovery_claim_no_budget_or_failure_overwrite(self):
        before={p:s.digest(p) for p in [self.root/'budget.json',self.root/'budget-anchor-sha256.txt',self.root/'failure-pilot.json',self.root/'supervisor-pilot.json']}
        s.activate_recovery_once();self.assertFalse((self.root/'STOP').exists())
        with self.assertRaises(FileExistsError):s.activate_recovery_once()
        for p,sha in before.items():self.assertEqual(s.digest(p),sha)
        self.assertTrue((self.root/'history/pilot-attempt01/STOP').exists())
    def test_original_pilot_deadline_not_new_hour(self):
        with patch.object(s.time,'time',return_value=s.ORIGINAL_START+3600):
            with self.assertRaises(TimeoutError):s.require_recovery_gate('pilot',allow_archived_STOP=True)
        self.assertEqual(s.budget()['absolute_deadline_unix'],s.ORIGINAL_END)
    def test_root_acceptance_is_technical_not_fake_fresh_science_PRE(self):
        accept=s.read(self.root/'root-technical-recovery-acceptance.json');accept['new_fresh_science_PRE_claimed']=True
        s.save(self.root/'root-technical-recovery-acceptance.json',accept)
        with self.assertRaises(RuntimeError):s.require_recovery_gate('pilot',allow_archived_STOP=True)
    def test_no_screen_or_study_recovery(self):
        for stage in ('screen','study'):
            with self.assertRaises(RuntimeError):s.require_recovery_gate(stage,allow_archived_STOP=True)
            with self.assertRaises(RuntimeError):s.supervised(stage,'cpu')
        self.assertTrue((self.root/'STOP').exists())
    def test_attempt_namespace_preserves_old_paths(self):
        self.assertEqual(s.attempt_suffix(),'-attempt02')
        self.assertEqual(s.attempt_file('supervisor-pilot.json'),self.root/'recovery/attempt02/supervisor-pilot.json')
        self.assertNotEqual(s.attempt_file('supervisor-pilot.json'),self.root/'supervisor-pilot.json')
        with patch.dict(os.environ,{'FEATURE_FRAGMENTS_ATTEMPT':'attempt03'}):
            with self.assertRaises(RuntimeError):s.active_attempt()
    @unittest.skipUnless(os.name=='nt','Windows only')
    def test_actual_supervised_dummy_recovery_preserves_anchor_and_old_supervisor(self):
        originals={p:s.digest(p) for p in [self.root/'budget.json',self.root/'budget-anchor-sha256.txt',
            self.root/'supervisor-pilot.json',self.root/'failure-pilot.json']}
        real_popen=subprocess.Popen;commands=[]
        def harmless_child(command,**kwargs):
            commands.append(command)
            return real_popen([sys.executable,'-c','import time;time.sleep(.05)'],**kwargs)
        with patch.object(s.subprocess,'Popen',side_effect=harmless_child):
            receipt=s.supervised('pilot','cpu')
        self.assertTrue(receipt['child_assigned_before_resume']);self.assertTrue(receipt['child_membership_verified'])
        self.assertTrue(receipt['cleanup_complete']);self.assertEqual(receipt['returncode'],0)
        self.assertEqual(receipt['scientific_hard_deadline_unix'],s.ORIGINAL_START+3600)
        self.assertEqual(commands[0][-2:],['--attempt','attempt02'])
        self.assertTrue((self.root/'recovery/attempt02/supervisor-pilot.json').exists())
        for p,sha in originals.items():self.assertEqual(s.digest(p),sha)

class NativeOwnedLifecycle(unittest.TestCase):
    @unittest.skipUnless(os.name=='nt','Windows only')
    def test_actual_suspended_resume_timeout_own_cleanup(self):
        spec=importlib.util.spec_from_file_location('recovery_native_job',s.JOB_SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);marker=directory/'started';job=module.WindowsTrainingJob();child=None
            try:
                program='from pathlib import Path;import time;Path('+repr(str(marker))+').write_text(str(time.time()));time.sleep(30)'
                child=subprocess.Popen([sys.executable,'-c',program],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
                time.sleep(.05);self.assertFalse(marker.exists())
                evidence=job.assign_and_resume(child);self.assertTrue(evidence['child_membership_verified'])
                deadline=time.time()+.3
                while not marker.exists() and time.time()<deadline:time.sleep(.01)
                self.assertTrue(marker.exists())
                while time.time()<deadline:time.sleep(.01)
                self.assertIsNone(child.poll())
                with patch.object(s,'CACHE',directory),patch.object(s,'STUDY',directory/'study'):
                    receipt=s.cleanup_owned(job,child,dict(status='CPU_dummy_external_timeout'),directory/'cleanup.json')
                self.assertTrue(receipt['cleanup_complete']);self.assertIsNotNone(child.poll())
                # Windows can retain an exited PID while Popen holds its handle.
                get_exit=module.WindowsTrainingJob.__module__  # keep actual helper identity visible
                kernel=job.kernel;kernel.GetExitCodeProcess.argtypes=[job.w.HANDLE,job.c.POINTER(job.w.DWORD)]
                kernel.GetExitCodeProcess.restype=job.w.BOOL;exit_code=job.w.DWORD()
                self.assertTrue(kernel.GetExitCodeProcess(job.w.HANDLE(int(child._handle)),job.c.byref(exit_code)))
                self.assertNotEqual(exit_code.value,259)  # STILL_ACTIVE
            finally:
                if child is not None and child.poll() is None:child.kill();child.wait(timeout=5)
                job.close()
    @unittest.skipUnless(os.name=='nt','Windows only')
    def test_actual_unassigned_suspended_child_cleanup(self):
        spec=importlib.util.spec_from_file_location('recovery_unassigned_job',s.JOB_SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);job=module.WindowsTrainingJob();child=None
            try:
                child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],creationflags=subprocess.CREATE_NO_WINDOW|0x4)
                with patch.object(s,'CACHE',directory),patch.object(s,'STUDY',directory/'study'):
                    receipt=s.cleanup_owned(job,child,dict(status='CPU_dummy_assignment_failed'),directory/'cleanup.json')
                self.assertTrue(receipt['cleanup_complete']);self.assertTrue(receipt['owned_child_exited'])
            finally:
                if child is not None and child.poll() is None:child.kill();child.wait(timeout=5)
                job.close()

if __name__=='__main__':
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in (RecoveryFixture,NativeOwnedLifecycle)])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    s.save(s.CACHE/'technical-recovery-CPU-checks.json',dict(tests_run=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),test_source_sha256=s.digest(__file__),source_code_hashes=s.code_hashes(),
        real_scientific_cases=0,scientific_fits=0,GPU=0,actual_native_CPU_dummy_children=True,
        temporary_synthetic_lineage_fixtures=True,live_budget_or_failure_mutations=0,
        failure_details=[str(v) for v in result.failures+result.errors]))
    raise SystemExit(0 if result.wasSuccessful() else 1)
