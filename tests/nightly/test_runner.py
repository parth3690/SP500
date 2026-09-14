import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("nightly", Path(__file__).resolve().parents[2] / "scripts/nightly.py")
nightly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nightly)


class NightlyRunnerTests(unittest.TestCase):
    def test_macos_run_holds_sleep_only_until_runner_exit(self):
        with patch.object(nightly.sys, "platform", "darwin"), \
                patch.object(nightly.os, "getpid", return_value=12345), \
                patch.object(nightly.subprocess, "Popen") as spawn, \
                patch.object(nightly, "stop_process") as stop:
            with nightly.prevent_sleep():
                spawn.assert_called_once_with(
                    ["/usr/bin/caffeinate", "-i", "-s", "-w", "12345"],
                    stdout=nightly.subprocess.DEVNULL, stderr=nightly.subprocess.DEVNULL,
                    start_new_session=True)
                stop.assert_not_called()
            stop.assert_called_once_with(spawn.return_value)

    def test_sleep_guard_is_released_when_tests_fail(self):
        with patch.object(nightly.sys, "platform", "darwin"), \
                patch.object(nightly.subprocess, "Popen") as spawn, \
                patch.object(nightly, "stop_process") as stop:
            with self.assertRaisesRegex(RuntimeError, "Synthetic failure"):
                with nightly.prevent_sleep():
                    raise RuntimeError("Synthetic failure")
            stop.assert_called_once_with(spawn.return_value)

    def test_non_macos_does_not_launch_caffeinate(self):
        with patch.object(nightly.sys, "platform", "linux"), \
                patch.object(nightly.subprocess, "Popen") as spawn:
            with nightly.prevent_sleep():
                pass
            spawn.assert_not_called()

    def test_sleep_guard_permission_error_is_not_silenced(self):
        with patch.object(nightly.sys, "platform", "darwin"), \
                patch.object(nightly.subprocess, "Popen", side_effect=PermissionError("denied")), \
                patch.object(nightly, "stop_process") as stop:
            with self.assertRaises(PermissionError):
                with nightly.prevent_sleep():
                    self.fail("Denied sleep guard should not run tests")
            stop.assert_not_called()

    def test_secrets_are_not_inherited_and_production_db_is_overridden(self):
        with patch.dict(os.environ, {"FMP_API_KEY": "secret", "OPENAI_API_KEY": "secret",
                                     "EVIDENCE_DB_PATH": "/production.sqlite3"}):
            env = nightly.isolated_environment(Path("/tmp/isolated"))
        self.assertNotIn("FMP_API_KEY", env)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["PYTHON_DOTENV_DISABLED"], "1")
        self.assertEqual(env["EVIDENCE_DB_PATH"], "/tmp/isolated/unit.sqlite3")

    def test_failed_command_is_not_reported_as_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            result = nightly.run_stage("fail", [sys.executable, "-c", "raise SystemExit(7)"],
                                       Path(folder), os.environ.copy(), Path(folder))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["exitCode"], 7)

    def test_timeout_stops_owned_child(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            result = nightly.run_stage("timeout", [sys.executable, "-c", "import os,time; print(os.getpid(), flush=True); time.sleep(30)"],
                                       folder, os.environ.copy(), folder, timeout=.5)
            pid = int((folder / "timeout.log").read_text().strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        self.assertEqual(result["status"], "failed")
        self.assertIn("Timed out", result["error"])

    def test_blocked_stage_keeps_overall_run_red(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(nightly, "REPORTS", Path(folder)):
            result = nightly.save_report(Path(folder), [{"name": "build", "status": "passed"},
                                                         {"name": "browser", "status": "blocked"}], "test")
        self.assertEqual(result["status"], "failed")
