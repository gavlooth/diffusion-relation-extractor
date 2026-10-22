"""CPU-only watchdog dry runs; service and systemd calls never leave the temporary fixture."""
import hashlib
import json
from pathlib import Path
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

    def test_repeated_batch_creates_excluding_run_with_valid_manifest_and_fixed_endpoint(self):
        self.mark_retried()
        watchdog.check()
        self.assert_created(excluded=True)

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


if __name__ == "__main__":
    unittest.main()
