"""CPU-only watchdog dry runs; service and systemd calls never leave the temporary fixture."""
import hashlib
import json
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prod_autoresume as watchdog


class ProductionAutoresumeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runs = self.root / "training"
        self.run = self.runs / "experiment"
        self.config = self.run / "options.json"
        self.pending = {"step": 20, "batch_hash": "a" * 64, "failed_attempts": 2,
                        "plan_identity": "frozen-plans"}
        start = self.root / "initial-checkpoint"
        start.mkdir()
        (start / "resume.json").write_text(json.dumps({"consumed_tokens": 1000}))
        latest = self.run / "latest"
        latest.mkdir(parents=True)
        self.resume = {"version": 5, "next_step": 20, "consumed_tokens": 4000,
                       "nonfinite_gradient_batch": self.pending, "loader": {"rng_state": 77}}
        (latest / "resume.json").write_text(json.dumps(self.resume))
        (latest / "optimizer.bpk").write_bytes(b"unchanged optimizer fixture")
        (latest / "manifest.json").write_text(json.dumps({"files": [
            {"file": name, "sha256": hashlib.sha256((latest / name).read_bytes()).hexdigest()}
            for name in ("resume.json", "optimizer.bpk")
        ]}))
        binary = self.run / "executables" / "prod_train"
        binary.parent.mkdir()
        binary.write_bytes(b"binary fixture, never executed; knows excluded_nonfinite_batches")
        self.config.write_text(json.dumps({"output": str(self.run), "trial": False,
            "experiment_start": {"checkpoint": str(start), "remaining_tokens": 9000},
            "experiment_learning_rate_continue": True}))
        self.original = {path: path.read_bytes() for path in latest.iterdir()}
        patches = [
            mock.patch.object(watchdog, "ROOT", self.root),
            mock.patch.object(watchdog, "RUNS", self.runs),
            mock.patch.object(watchdog, "LOG", self.runs / "autoresume.jsonl"),
            mock.patch.object(watchdog, "PAUSE", self.runs / "AUTORESUME_PAUSED"),
            mock.patch.object(watchdog, "unit_state", return_value={
                "ActiveState": "failed", "ExecMainStatus": "78", "FragmentPath": "not-read"}),
            mock.patch.object(watchdog, "unit_setting", side_effect=lambda _, name:
                self.config if name == "config" else "isolated-cpu-test"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.control = self.enterContext(mock.patch.object(watchdog, "systemctl",
            return_value=SimpleNamespace(returncode=0, stdout="")))
        self.service = self.enterContext(mock.patch.object(watchdog, "service"))

    def tearDown(self):
        for path, content in self.original.items():
            self.assertEqual(path.read_bytes(), content, f"source checkpoint changed: {path}")

    def mark_retried(self):
        previous = self.runs / "previous"
        previous.mkdir()
        (self.run / watchdog.PROVENANCE).write_text(json.dumps({
            "previous_run": str(previous), "pending_record_removed": self.pending,
            "endpoint_tokens": 10000}))

    def actions(self):
        return [json.loads(line) for line in watchdog.LOG.read_text().splitlines()]

    def assert_created(self, excluded):
        target = self.runs / "experiment-r1"
        source = target / "source" / "latest"
        resume = json.loads((source / "resume.json").read_text())
        self.assertIsNone(resume["nonfinite_gradient_batch"])
        self.assertEqual(resume["loader"], self.resume["loader"])
        self.assertEqual(resume["next_step"], self.resume["next_step"])
        self.assertEqual(resume["consumed_tokens"], self.resume["consumed_tokens"])
        for member in json.loads((source / "manifest.json").read_text())["files"]:
            self.assertEqual(member["sha256"], hashlib.sha256((source / member["file"]).read_bytes()).hexdigest())
        self.assertFalse((source / "resume.json").stat().st_mode & 0o222)
        options = json.loads((target / "options.json").read_text())
        self.assertEqual(options["experiment_start"]["remaining_tokens"] + resume["consumed_tokens"], 10000)
        self.assertTrue(options["experiment_learning_rate_continue"])
        provenance = json.loads((target / watchdog.PROVENANCE).read_text())
        self.assertEqual(provenance["pending_record_removed"], self.pending)
        self.assertEqual(provenance["endpoint_tokens"], 10000)
        if excluded:
            self.assertEqual(resume["excluded_nonfinite_batches"][:-1], self.resume.get("excluded_nonfinite_batches", []))
            entry = resume["excluded_nonfinite_batches"][-1]
            self.assertEqual(entry["step"], self.pending["step"])
            self.assertEqual(entry["batch_hash"], self.pending["batch_hash"])
            self.assertTrue(entry["reason"])
            self.assertEqual(provenance["excluded_nonfinite_batch"], entry)
            self.assertEqual(self.actions()[-1]["action"], "new_run_excluding_batch")
        else:
            self.assertEqual(resume.get("excluded_nonfinite_batches", []), [])
            self.assertNotIn("excluded_nonfinite_batch", provenance)
            self.assertEqual(self.actions()[-1]["action"], "new_run")
        self.assertFalse(watchdog.PAUSE.exists())
        self.control.assert_called_once_with("reset-failed", watchdog.UNIT)
        self.assertEqual(self.service.call_args_list, [
            mock.call("install", target / "options.json", "isolated-cpu-test"),
            mock.call("start", target / "options.json", "isolated-cpu-test")])

    def test_first_failure_retries_in_fresh_run_with_valid_manifest_and_fixed_endpoint(self):
        watchdog.check()
        self.assert_created(excluded=False)

    def test_nonfinite_objective_retries_with_quantity_preserved_in_provenance(self):
        self.pending["quantity"] = "objective"
        path = self.run / "latest" / "resume.json"
        path.write_text(json.dumps(self.resume))
        self.original[path] = path.read_bytes()
        watchdog.check()
        self.assert_created(excluded=False)

    def test_repeated_batch_creates_excluding_run_with_valid_manifest_and_fixed_endpoint(self):
        self.assertNotIn("quantity", self.pending)
        self.mark_retried()
        watchdog.check()
        self.assert_created(excluded=True)
        resume = json.loads((self.runs / "experiment-r1" / "source" / "latest" / "resume.json").read_text())
        self.assertIn("gradients", resume["excluded_nonfinite_batches"][-1]["reason"])

    def test_repeated_objective_failure_creates_excluding_run_with_objective_reason(self):
        self.pending["quantity"] = "objective"
        path = self.run / "latest" / "resume.json"
        path.write_text(json.dumps(self.resume))
        self.original[path] = path.read_bytes()
        self.mark_retried()
        watchdog.check()
        self.assert_created(excluded=True)
        resume = json.loads((self.runs / "experiment-r1" / "source" / "latest" / "resume.json").read_text())
        self.assertIn("objective", resume["excluded_nonfinite_batches"][-1]["reason"])

    def test_repeated_batch_preserves_previous_exclusions(self):
        path = self.run / "latest" / "resume.json"
        self.resume["excluded_nonfinite_batches"] = [{
            "step": 10, "batch_hash": "b" * 64, "reason": "earlier repeated batch"}]
        path.write_text(json.dumps(self.resume))
        self.original[path] = path.read_bytes()
        self.mark_retried()
        watchdog.check()
        self.assert_created(excluded=True)

    def test_already_excluded_hash_pauses_instead_of_creating_loop(self):
        path = self.run / "latest" / "resume.json"
        resume = dict(self.resume, excluded_nonfinite_batches=[{
            "step": 19, "batch_hash": self.pending["batch_hash"], "reason": "previous exclusion"}])
        path.write_text(json.dumps(resume))
        self.original[path] = path.read_bytes()
        watchdog.check()
        self.assertIn("already excluded batch", watchdog.PAUSE.read_text())
        self.assertEqual(self.actions()[-1]["action"], "paused_excluded_batch")
        self.service.assert_not_called()
        self.control.assert_not_called()

    def test_excluding_runs_count_toward_existing_daily_rate_limit(self):
        with watchdog.LOG.open("w") as out:
            for _ in range(watchdog.MAX_NEW_RUNS_PER_DAY):
                out.write(json.dumps({"action": "new_run_excluding_batch", "unix_time": watchdog.time.time()}) + "\n")
        watchdog.check()
        self.assertEqual(self.actions()[-1]["action"], "paused_rate_limit")
        self.assertTrue(watchdog.PAUSE.exists())
        self.service.assert_not_called()

    def test_excluding_run_creation_failure_pauses_with_error(self):
        self.mark_retried()
        self.service.side_effect = RuntimeError("mock install failure")
        with self.assertRaisesRegex(RuntimeError, "mock install failure"):
            watchdog.check()
        self.assertIn("mock install failure", watchdog.PAUSE.read_text())
        self.assertEqual(self.actions()[-1]["action"], "paused_resume_failed")

    def test_repeated_batch_on_trainer_without_exclusion_support_pauses_without_new_run(self):
        (self.run / "executables" / "prod_train").write_bytes(b"trainer built before batch exclusion")
        self.mark_retried()
        watchdog.check()
        self.assertIn("cannot exclude batches", watchdog.PAUSE.read_text())
        self.assertEqual(self.actions()[-1]["action"], "paused_repeated_batch")
        self.service.assert_not_called()

    def test_old_exhaustion_does_not_kill_a_restarted_trainer(self):
        self.assert_hung_diagnostics(event_time=500, start_micros=100_000_000, killed=False)

    def test_exhaustion_at_process_start_does_not_kill_trainer(self):
        self.assert_hung_diagnostics(event_time=600, start_micros=100_000_000, killed=False)

    def test_current_process_hung_diagnostics_are_killed(self):
        self.assert_hung_diagnostics(event_time=700, start_micros=100_000_000, killed=True)

    def test_missing_process_start_does_not_kill_trainer(self):
        self.assert_hung_diagnostics(event_time=700, start_micros=0, killed=False)

    def assert_hung_diagnostics(self, event_time, start_micros, killed):
        (self.run / "metrics.jsonl").write_text(json.dumps({
            "kind": "nonfinite_gradient_retry_exhausted", "unix_time": event_time, "step": 20}) + "\n")
        with mock.patch.object(watchdog, "unit_state", return_value={
                "ActiveState": "active", "FragmentPath": "not-read",
                "ExecMainStartTimestampMonotonic": str(start_micros)}), \
             mock.patch.object(watchdog.time, "time", return_value=1000), \
             mock.patch.object(watchdog.time, "monotonic", return_value=500):
            watchdog.check()
        if killed:
            self.control.assert_called_once_with("kill", "--signal=SIGKILL", watchdog.UNIT)
            self.assertEqual(self.actions()[-1]["action"], "killed_hung_diagnostics")
        else:
            self.control.assert_not_called()
            self.assertFalse(watchdog.LOG.exists())
        self.service.assert_not_called()


class ProductionWatchdogInstallTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "repo space%"
        self.home = Path(temporary.name) / "home"
        self.sources = self.root / "scripts"
        self.sources.mkdir(parents=True)
        for name in ("prod_autoresume.py", "prod_service.py"):
            shutil.copyfile(Path(watchdog.__file__).with_name(name), self.sources / name)
        self.runs = self.root / "runs" / "prod"
        self.unit_dir = self.home / ".config" / "systemd" / "user"
        self.unit_dir.mkdir(parents=True)
        self.run = self.runs / "experiment"
        self.run.mkdir(parents=True)
        self.config = self.run / "options.json"
        self.config.write_text(json.dumps({"output": "runs/prod/experiment"}))
        self.training_unit = self.unit_dir / watchdog.UNIT
        self.training_unit.write_text(
            f'[Service]\nExecStart=unused --config "{self.config}"\n'
            'Environment="CUBECL_ENVIRONMENT=watchdog-install-test"\n'
            "Environment=DRE_VALIDATION_DOCUMENT_WORKERS=1\n")
        self.commands = self.root / "commands"
        self.commands.mkdir()
        for name, content in {
            "systemctl": '#!/bin/sh\nif [ "$2" = show ]; then\n'
                         'printf "ActiveState=failed\\nExecMainStatus=1\\nFragmentPath=%s\\n" "$TEST_UNIT"\nfi\n',
            "pgrep": "#!/bin/sh\nexit 1\n",
        }.items():
            command = self.commands / name
            command.write_text(content)
            command.chmod(0o755)
        for patch in (
            mock.patch.object(watchdog, "ROOT", self.root),
            mock.patch.object(watchdog, "RUNS", self.runs),
            mock.patch.object(watchdog.Path, "home", return_value=self.home),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.systemctl = self.enterContext(mock.patch.object(watchdog, "systemctl",
            return_value=SimpleNamespace(returncode=0, stdout="", stderr="")))

    def execute_installed_watchdog(self, repo_root=True):
        unit = (self.unit_dir / "dre-prod-autoresume.service").read_text()
        command = next(line.removeprefix("ExecStart=") for line in unit.splitlines()
                       if line.startswith("ExecStart="))
        arguments = shlex.split(command.replace("%%", "%"))
        if not repo_root:
            position = arguments.index("--repo-root")
            del arguments[position:position + 2]
        return self.execute(arguments)

    def execute(self, arguments):
        return subprocess.run(arguments, cwd=self.home,
            env=dict(os.environ, HOME=str(self.home), TEST_UNIT=str(self.training_unit),
                     PATH=str(self.commands) + os.pathsep + os.environ["PATH"]),
            capture_output=True, text=True)

    def test_installed_watchdog_and_service_survive_checkout_changes(self):
        watchdog.install()
        pinned = self.runs / "bin"
        manifest = json.loads((pinned / "manifest.json").read_text())
        self.assertEqual(manifest["repo_root"], str(self.root))
        self.assertEqual({member["file"] for member in manifest["files"]},
                         {"prod_autoresume.py", "prod_service.py"})
        for member in manifest["files"]:
            path = pinned / member["file"]
            self.assertEqual(member["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertFalse(path.stat().st_mode & 0o222)
        self.assertFalse((pinned / "manifest.json").stat().st_mode & 0o222)
        for source in self.sources.iterdir():
            source.write_text("raise SystemExit(99)\n")
        result = self.execute_installed_watchdog()
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = json.loads((self.run / "launch.json").read_text())
        self.assertEqual(launch["output"], str(self.run))
        self.assertEqual(launch["config"], str(self.config))
        self.systemctl.assert_has_calls([
            mock.call("daemon-reload"), mock.call("disable", "dre-prod-autoresume.timer"),
            mock.call("start", "dre-prod-autoresume.timer")])
        self.assertFalse(any(call.args[0] == "enable" for call in self.systemctl.call_args_list))

    def test_reinstall_explicitly_replaces_read_only_service(self):
        watchdog.install()
        original = (self.runs / "bin" / "prod_service.py").read_bytes()
        (self.sources / "prod_service.py").write_text("raise SystemExit(99)\n")
        watchdog.install()
        self.assertNotEqual((self.runs / "bin" / "prod_service.py").read_bytes(), original)
        result = self.execute_installed_watchdog()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.run / "launch.json").exists())

    def test_install_recovers_from_leftover_read_only_temporary_files(self):
        binaries = self.runs / "bin"
        binaries.mkdir()
        for name in ("prod_autoresume.py.tmp", "prod_service.py.tmp", "manifest.json.tmp"):
            temporary = binaries / name
            temporary.write_text("interrupted previous install\n")
            temporary.chmod(0o444)
        watchdog.install()
        result = self.execute_installed_watchdog()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.run / "launch.json").is_file())
        self.assertFalse(any(binaries.glob("*.tmp")))

    def test_pinned_watchdog_without_root_uses_manifest_repository(self):
        watchdog.install()
        result = self.execute_installed_watchdog(repo_root=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = json.loads((self.run / "launch.json").read_text())
        self.assertEqual(launch["output"], str(self.run))

    def test_pinned_service_without_root_uses_manifest_repository_and_default_config(self):
        watchdog.install()
        (self.runs / "options.json").write_bytes(self.config.read_bytes())
        result = self.execute([sys.executable, str(self.runs / "bin" / "prod_service.py"), "start", "--no-probes"])
        self.assertEqual(result.returncode, 0, result.stderr)
        launch = json.loads((self.run / "launch.json").read_text())
        self.assertEqual(launch["output"], str(self.run))
        self.assertEqual(launch["config"], str(self.runs / "options.json"))


if __name__ == "__main__":
    unittest.main()
