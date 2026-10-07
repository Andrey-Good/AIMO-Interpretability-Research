"""Failure-injection CPU process tests: no predictor fit, CUDA or real series budget."""
from __future__ import annotations
import ast
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from research import token_windows_experiment as ex
from research import token_windows__support as support

class LifecycleChecks(unittest.TestCase):
    def launch_fault(self, fault):
        spec = importlib.util.spec_from_file_location('real_job_for_lifecycle_test',ex.JOB_SOURCE)
        helpers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helpers)
        jobs, children = [], []
        real_popen = subprocess.Popen
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache, study = root/'cache', root/'study'
            cache.mkdir()
            support.save(cache/'neutral-pre-review-packet.json',dict(
                external_windows_job_source_sha256=support.digest(ex.JOB_SOURCE)))
            class FaultJob:
                def __init__(self):
                    self.real = helpers.WindowsTrainingJob()
                    jobs.append(self)
                def assign_and_resume(self, process):
                    if fault in ('assign', 'terminate'):
                        raise OSError('injected assignment failure before membership')
                    if fault == 'resume':
                        self.real.kernel.ResumeThread = lambda handle: 0xffffffff
                    return self.real.assign_and_resume(process)
                def terminate(self):
                    if fault == 'terminate':
                        raise OSError('injected job termination failure')
                    return self.real.terminate()
                def close(self):
                    return self.real.close()
            def owned_sleep_child(*args, **kwargs):
                child = real_popen([sys.executable,'-c','import time; time.sleep(120)'],
                    cwd=root, creationflags=subprocess.CREATE_NO_WINDOW|0x4,
                    stdout=kwargs['stdout'],stderr=kwargs['stderr'])
                children.append(child)
                return child
            fake_module = SimpleNamespace(WindowsTrainingJob=FaultJob)
            fake_spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module:None))
            with ExitStack() as stack:
                for module,name,value in [(ex,'CACHE',cache),(ex,'STUDY',study),(ex,'ROOT',root),
                        (support,'CACHE',cache),(ex,'PILOT_SECONDS',.2)]:
                    stack.enter_context(patch.object(module,name,value))
                stack.enter_context(patch.object(ex,'require_gate',return_value={}))
                stack.enter_context(patch.object(ex.importlib.util,'spec_from_file_location',return_value=fake_spec))
                stack.enter_context(patch.object(ex.importlib.util,'module_from_spec',return_value=fake_module))
                stack.enter_context(patch.object(ex.subprocess,'Popen',side_effect=owned_sleep_child))
                if fault == 'stop':
                    def stop_midrun():
                        deadline = time.monotonic()+2
                        while not children and time.monotonic()<deadline:
                            time.sleep(.005)
                        time.sleep(.05)
                        (cache/'STOP').write_bytes(b'human STOP must remain unchanged\n')
                    thread = threading.Thread(target=stop_midrun)
                    thread.start()
                if fault in ('assign','resume','terminate'):
                    with self.assertRaises((OSError,RuntimeError)):
                        ex.supervised('pilot','cpu')
                else:
                    ex.supervised('pilot','cpu')
                if fault == 'stop':
                    thread.join(timeout=3)
                    self.assertEqual((cache/'STOP').read_bytes(),b'human STOP must remain unchanged\n')
            receipt = support.read(cache/'supervisor-pilot.json')
            self.assertTrue(receipt['cleanup_complete'])
            self.assertTrue(receipt['job_closed'])
            self.assertTrue(receipt['owned_child_exited'])
            self.assertIsNotNone(children[0].poll())
            self.assertIsNone(jobs[0].real.handle)
            self.assertTrue((cache/'STOP').exists())
            if fault == 'timeout':
                self.assertEqual(receipt['status'],'hard_timeout')
            if fault == 'stop':
                self.assertEqual(receipt['status'],'stop_requested')
            if fault == 'terminate':
                self.assertEqual(receipt['cleanup_errors'][0]['step'],'job_terminate')
            b = support.read(cache/'budget.json')
            self.assertEqual(b['absolute_deadline_unix']-b['started_unix'],43200)

    def test_actual_unassigned_suspended_child_cleanup(self):
        self.launch_fault('assign')
    def test_actual_assigned_but_resume_failure_cleanup(self):
        self.launch_fault('resume')
    def test_actual_job_termination_failure_fallback(self):
        self.launch_fault('terminate')
    def test_actual_owned_hard_timeout(self):
        self.launch_fault('timeout')
    def test_actual_stop_midrun_preserves_human_bytes(self):
        self.launch_fault('stop')

    def test_wait_error_still_closes_job_and_saves_truthful_receipt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ex,'CACHE',Path(tmp)):
            events = []
            job = SimpleNamespace(terminate=lambda:events.append('terminate'),close=lambda:events.append('close'))
            process = SimpleNamespace(poll=lambda:None,kill=lambda:events.append('kill'),
                wait=lambda timeout:(_ for _ in ()).throw(subprocess.TimeoutExpired('owned',timeout)))
            r = ex.cleanup_owned(job,process,dict(stage='pilot'))
            self.assertEqual(events,['terminate','kill','close'])
            self.assertFalse(r['cleanup_complete'])
            self.assertTrue(r['job_closed'])
            self.assertEqual(r['cleanup_errors'][0]['step'],'owned_handle_wait')
            self.assertTrue((Path(tmp)/'supervisor-pilot.json').exists())

    def test_stop_checked_before_budget_read_during_batches(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(support,'CACHE',Path(tmp)):
            (Path(tmp)/'STOP').write_bytes(b'user stop')
            with self.assertRaisesRegex(RuntimeError,'STOP'):
                support.check_time()

    def test_legacy_supervisor_and_budget_bytes_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ex,'CACHE',Path(tmp)), patch.object(ex,'require_gate',return_value={}):
            root=Path(tmp)
            support.save(root/'neutral-pre-review-packet.json',dict(external_windows_job_source_sha256=support.digest(ex.JOB_SOURCE)))
            (root/'budget.json').write_bytes(b'legacy budget bytes\r\n')
            (root/'supervisor-pilot.json').write_bytes(b'legacy supervisor bytes\r\n')
            before = {p.name:p.read_bytes() for p in root.iterdir()}
            with self.assertRaisesRegex(RuntimeError,'already started'):
                ex.supervised('pilot','cpu')
            after = {p.name:p.read_bytes() for p in root.iterdir()}
            self.assertEqual(before,after)

    def test_current_time_admission_recomputed_and_mutations_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(support,'CACHE',Path(tmp)), patch.object(support,'require_gate',return_value={}):
            cache=Path(tmp)
            support.save(cache/'neutral-pre-review-packet.json',dict(test_only=True))
            packet_sha=support.digest(cache/'neutral-pre-review-packet.json')
            b=dict(started_unix=1000.,absolute_deadline_unix=44200.,budget_seconds=43200,
                final_reserve_seconds=3600,packet_sha256=packet_sha)
            support.save(cache/'budget.json',b)
            (cache/'budget-anchor-sha256.txt').write_text(support.digest(cache/'budget.json'),encoding='ascii')
            pilot=dict(status='timing_only_complete',scientific_fits=3,predictions_discarded=True,
                absolute_deadline_unix=44200.,records=[dict(name=n,seconds=.1,epochs=2,
                    minimum_observed_cuda_free_bytes=None) for n in ('length_metadata','output_whole','output_windows_128')])
            support.save(cache/'pilot-receipt.json',pilot)
            pilot_sha=support.digest(cache/'pilot-receipt.json')
            projected=support.recompute_forecast(pilot)
            forecast=dict(packet_sha256=packet_sha,pilot_sha256=pilot_sha,absolute_deadline_unix=44200.,
                maximum_remaining_fits=200,fits_within_remaining_budget=True,
                conservative_projected_scientific_seconds=projected)
            support.save(cache/'resource-forecast.json',forecast)
            gate=dict(approved=True,packet_sha256=packet_sha,pilot_sha256=pilot_sha,
                forecast_sha256=support.digest(cache/'resource-forecast.json'),absolute_deadline_unix=44200.)
            support.save(cache/'root-resource-gate.json',gate)
            with patch.object(support,'check_time',return_value=b):
                support.require_resource_gate(now=1000.)
                self.assertTrue(support.read(cache/'resource-admission-receipt.json')['admitted'])
                with self.assertRaises(RuntimeError):
                    support.require_resource_gate(now=44200.-3600.-projected+1.)
                self.assertFalse(support.read(cache/'resource-admission-receipt.json')['admitted'])
                forecast['conservative_projected_scientific_seconds'] = projected/10
                support.save(cache/'resource-forecast.json',forecast)
                gate['forecast_sha256']=support.digest(cache/'resource-forecast.json')
                support.save(cache/'root-resource-gate.json',gate)
                with self.assertRaises(RuntimeError):
                    support.require_resource_gate(now=1000.)
            b['absolute_deadline_unix']+=100
            b['started_unix']+=100
            support.save(cache/'budget.json',b)
            with self.assertRaisesRegex(RuntimeError,'budget bytes changed'):
                support.budget()

    def test_cuda_preflight_precedes_model_and_batch_allocations(self):
        # Inspect exact AST ordering; no fit or CUDA needed for guard placement.
        from research import token_windows_predictor as pred
        tree=ast.parse(Path(pred.__file__).read_text(encoding='utf-8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fit')
        source=ast.unparse(fn)
        self.assertLess(source.index('resource_check(device)'),source.index('model = Head'))
        self.assertLess(source.index('free = resource_check(device, sum'),source.index('arrays = [x.to(device)'))
        self.assertNotIn('scaler.transform(x)).to(device)',source)

if __name__=='__main__':
    unittest.main()
