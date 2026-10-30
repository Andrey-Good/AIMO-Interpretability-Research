import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("molab_recover", Path(__file__).parents[1] / "molab_recover.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        if os.name != "nt":
            self.root.chmod(0o700)
        self.script = self.root / "stage.py"
        self.script.write_text(
            "import pathlib,json\n"
            "p=pathlib.Path('dispatch-count.txt')\n"
            "p.write_text(str(int(p.read_text())+1) if p.exists() else '1')\n"
            "pathlib.Path('done.json').write_text(json.dumps({'phase':'ready'}))\n",
            encoding="utf8",
        )
        self.config = {
            "version": 1, "root": str(self.root), "gpu_uuid": "GPU-test",
            "frozen": copy.deepcopy(m.FROZEN),
            "stages": [{"id": "stage", "script": "stage.py", "python": sys.executable,
                        "pins": {"stage.py": m.digest(self.script.read_bytes())},
                        "completion": {"file": "done.json", "equals": {"phase": "ready"}}}],
        }

    def tearDown(self):
        self.temporary.cleanup()

    def recovery(self, config=None):
        config = config or self.config
        r = m.Recovery(config, m.digest(json.dumps(config, sort_keys=True).encode()))
        r.validate(lambda: "GPU-test")
        return r

    def test_completed_stage_is_not_dispatched_again_after_resume(self):
        r = self.recovery()
        self.assertEqual(r.tick()["state"], "dispatched")
        r.children["stage"].wait(timeout=10)
        self.assertEqual(r.tick()["state"], "complete")
        resumed = self.recovery()
        self.assertEqual(resumed.tick()["state"], "complete")
        self.assertEqual((self.root / "dispatch-count.txt").read_text(), "1")

    def test_production_state_preserves_validation_state_and_common_lock(self):
        validation = self.recovery()
        validation.save()
        before = validation.state_path.read_bytes()
        config = copy.deepcopy(self.config)
        config["state_namespace"] = "production"
        production = self.recovery(config)
        production.save()
        self.assertNotEqual(validation.state_path, production.state_path)
        self.assertEqual(production.status_path.name, "production-driver-status.json")
        self.assertEqual(validation.state_path.read_bytes(), before)
        with m.SingleDriver(self.root / "recovery-driver.lock"):
            with self.assertRaisesRegex(m.RecoveryStop, "DRIVER_ALREADY_RUNNING"):
                with m.SingleDriver(self.root / "recovery-driver.lock"):
                    self.fail("second controller entered shared lock")

    @unittest.skipIf(os.name == "nt", "Windows CRT does not preserve POSIX umask bits; verify on native Molab")
    def test_driver_tightens_022_umask_and_restores_it(self):
        old = os.umask(0o022)
        try:
            with m.SingleDriver(self.root / "recovery-driver.lock"):
                observed = os.umask(0o077)
                self.assertEqual(observed, 0o077)
            observed = os.umask(0o022)
            self.assertEqual(observed, 0o022)
        finally:
            os.umask(old)

    def test_crash_after_intent_without_pid_is_unknown_and_never_retried(self):
        r = self.recovery()
        r.state["stages"]["stage"] = {"status": "dispatch_intent"}
        r.save()
        resumed = self.recovery()
        with patch.object(m.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(m.RecoveryStop, "UNKNOWN_LAUNCH"):
                resumed.tick()
            popen.assert_not_called()

    def test_invalid_pinned_source_stops_before_launch(self):
        self.script.write_text("if invalid syntax", encoding="utf8")
        self.config["stages"][0]["pins"]["stage.py"] = m.digest(self.script.read_bytes())
        r = self.recovery()
        with patch.object(m.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(m.RecoveryStop, "ARTIFACT_SYNTAX_ERROR"):
                r.tick()
            popen.assert_not_called()

    def test_existing_current_worker_is_adopted_before_dispatch(self):
        stage = self.config["stages"][0]
        stage["delegated_worker"] = {
            "file": "launch.json", "equals": {"gpu": "GPU-test"},
            "worker": {"pid_key": "pid", "start_key": "birth"},
        }
        (self.root / "launch.json").write_text(json.dumps({
            "gpu": "GPU-test", "pid": os.getpid(), "birth": m.process_identity(os.getpid()),
        }))
        r = self.recovery()
        with patch.object(m.subprocess, "Popen") as popen:
            self.assertEqual(r.tick()["state"], "waiting")
            popen.assert_not_called()
        self.assertEqual(r.state["stages"]["stage"]["status"], "adopted_existing_worker")

    def test_unknown_existing_worker_record_is_not_absence(self):
        self.config["stages"][0]["delegated_worker"] = {
            "file": "launch.json", "equals": {"gpu": "GPU-test"},
            "worker": {"pid_key": "pid", "start_key": "birth"},
        }
        (self.root / "launch.json").write_text(json.dumps({"gpu": "another"}))
        r = self.recovery()
        with patch.object(m.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(m.RecoveryStop, "RECORD_MISMATCH"):
                r.tick()
            popen.assert_not_called()

    def test_modified_source_stops_before_popen(self):
        r = self.recovery()
        self.script.write_text("raise RuntimeError('modified')\n")
        with patch.object(m.subprocess, "Popen") as popen:
            with self.assertRaisesRegex(m.RecoveryStop, "HASH_MISMATCH"):
                r.tick()
            popen.assert_not_called()

    def test_pending_root_admission_does_not_create_launch_intent(self):
        self.config["stages"][0]["requires"] = [{"file": "admission.json", "equals": {"ready": True}}]
        r = self.recovery()
        self.assertEqual(r.tick()["state"], "waiting_for_prerequisite")
        self.assertEqual(r.state["stages"], {})

    def test_automatic_stage_waits_for_current_collector_status(self):
        pid, birth = os.getpid(), m.process_identity(os.getpid())
        launch = {"pid": pid, "birth": birth}
        (self.root / "launch.json").write_text(json.dumps(launch))
        status = self.root / "generation.json"
        guard = {
            "file": "generation.json", "equals": {"mode": "collect", "total": 20},
            "same_as": {key: {"file": "launch.json", "key": key} for key in launch},
            "worker": {"pid_key": "pid", "start_key": "birth"}, "private": True,
        }
        self.config["stages"][0]["requires"] = [guard]
        r = self.recovery()
        for value in ({"mode": "validate"}, {"mode": "collect", "total": 20, "pid": pid, "birth": "old"}):
            status.write_text(json.dumps(value))
            with patch.object(m.subprocess, "Popen") as popen:
                self.assertEqual(r.tick()["state"], "waiting_for_prerequisite")
                popen.assert_not_called()
                self.assertEqual(r.state["stages"], {})
        status.write_text(json.dumps({"mode": "collect", "total": 20, **launch}))
        status.chmod(0o600)
        self.assertTrue(m.matches(self.root, guard))

    def test_frozen_settings_or_gpu_mismatch_stops(self):
        self.config["frozen"]["dtype"] = "float16"
        with self.assertRaisesRegex(m.RecoveryStop, "FROZEN_SETTINGS"):
            self.recovery()
        self.config["frozen"] = copy.deepcopy(m.FROZEN)
        with self.assertRaisesRegex(m.RecoveryStop, "GPU_IDENTITY"):
            m.Recovery(self.config, "test").validate(lambda: "GPU-other")

    def test_completion_cannot_bypass_current_root_admission(self):
        self.config["stages"][0]["requires"] = [{"file": "admission.json", "equals": {"ready": True}}]
        (self.root / "done.json").write_text('{"phase":"ready"}')
        r = self.recovery()
        with patch.object(m.subprocess, "Popen") as popen:
            self.assertEqual(r.tick()["state"], "waiting_for_prerequisite")
            self.assertEqual(r.state["stages"], {})
            popen.assert_not_called()

    def test_second_driver_cannot_acquire_lock(self):
        with m.SingleDriver(self.root / "driver.lock"):
            with self.assertRaisesRegex(m.RecoveryStop, "ALREADY_RUNNING"):
                with m.SingleDriver(self.root / "driver.lock"):
                    self.fail("second driver acquired lock")

    def test_unexpected_error_persists_safe_stopped_status(self):
        (self.root / "done.json").write_text("broken JSON")
        r = self.recovery()
        with patch.object(m, "current_gpu", return_value="GPU-test"):
            with self.assertRaises(json.JSONDecodeError):
                r.run()
        status = json.loads((self.root / "recovery-driver-status.json").read_text())
        self.assertEqual(status["state"], "stopped")
        self.assertEqual(status["reason"], "UNEXPECTED_ERROR")
        self.assertEqual(status["exception_class"], "JSONDecodeError")

    def test_pid_reuse_cannot_be_treated_as_original_worker(self):
        r = self.recovery()
        r.state["stages"]["stage"] = {"pid": os.getpid(), "start_identity": "wrong-birth", "status": "dispatched"}
        with self.assertRaisesRegex(m.RecoveryStop, "PID_REUSED"):
            r.tick()

    def test_existing_launch_intent_blocks_new_dispatch(self):
        self.config["stages"][0]["absence_guards"] = ["native-dispatch-intent.json"]
        (self.root / "native-dispatch-intent.json").write_text("{}")
        with self.assertRaisesRegex(m.RecoveryStop, "EXISTING_LAUNCH_INTENT"):
            self.recovery().tick()

    def test_lost_completion_does_not_restart_completed_stage(self):
        (self.root / "done.json").write_text('{"phase":"ready"}')
        r = self.recovery()
        self.assertEqual(r.tick()["state"], "complete")
        (self.root / "done.json").unlink()
        with self.assertRaisesRegex(m.RecoveryStop, "PROOF_LOST"):
            self.recovery().tick()

    def test_config_change_and_path_escape_are_rejected(self):
        r = self.recovery()
        r.save()
        with self.assertRaisesRegex(m.RecoveryStop, "CONFIG_CHANGED"):
            m.Recovery(self.config, "another-hash").validate(lambda: "GPU-test")
        with self.assertRaisesRegex(m.RecoveryStop, "UNSAFE_PATH"):
            m.inside(self.root, "../other")


if __name__ == "__main__":
    unittest.main()
