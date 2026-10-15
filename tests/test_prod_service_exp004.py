"""CPU-only service configuration tests; all process and network calls are intercepted."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prod_service as service


class ProductionServiceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "repo space%"
        self.home = Path(temporary.name) / "home"
        self.legacy = self.root / "runs" / "prod"
        self.output = self.legacy / "exp004-20261018"
        self.output.mkdir(parents=True)
        self.config = self.root / "configs" / "exp004.json"
        self.config.parent.mkdir(parents=True)
        self.write_config({"output": "runs/prod/exp004-20261018"})
        self.binary = self.root / "target" / "release" / "prod_train"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"not executed by controller tests")
        self.frozen = self.output / "executables" / "prod_train"
        self.unit = self.home / ".config" / "systemd" / "user" / service.SERVICE
        self.original = {}
        for name in ("service.log", "metrics.jsonl", "launch.json", "tuning.json",
                     "shared_service_health.jsonl", "first_hour_report.json"):
            path = self.legacy / name
            content = json.dumps({"legacy_marker": name, "kind": "step", "step": 999}) + "\n"
            path.write_text(content)
            self.original[path] = path.read_bytes()
        patches = [
            mock.patch.object(service, "ROOT", self.root),
            mock.patch.object(service.Path, "home", return_value=self.home),
            mock.patch.dict(os.environ, {"CUBECL_ENVIRONMENT": "exp004-test-fresh-cache",
                                        "DRE_VALIDATION_DOCUMENT_WORKERS": "4"}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        for path, content in self.original.items():
            self.assertEqual(path.read_bytes(), content, f"legacy file changed: {path}")

    def write_config(self, value):
        self.config.write_text(json.dumps(value))

    def invoke(self, *arguments, returncode=0, stdout="", config=None):
        argv = ["prod_service.py", *arguments, "--config", str(config or self.config)]
        output = StringIO()
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.object(service.subprocess, "run", return_value=SimpleNamespace(
                 returncode=returncode, stdout=stdout)) as process, \
             mock.patch.object(service, "systemctl") as control, \
             mock.patch.object(service, "probe") as probe, \
             mock.patch.object(service.urllib.request, "urlopen") as network, \
             redirect_stdout(output):
            service.main()
        return output.getvalue(), process, control, probe, network

    def test_relative_output_uses_training_working_directory_not_config_directory(self):
        config, output = service.selected_run(self.config)
        self.assertEqual(config, self.config.resolve())
        self.assertEqual(output, self.output.resolve())
        self.assertNotEqual(output, self.config.parent / "runs/prod/exp004-20261018")

    def test_absolute_output_and_default_output_match_training_paths(self):
        self.write_config({"output": str(self.output)})
        self.assertEqual(service.selected_run(self.config)[1], self.output)
        self.write_config({})
        self.assertEqual(service.selected_run(self.config)[1], self.legacy)

    def test_relative_config_still_uses_calling_directory(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            config, output = service.selected_run(Path("configs/exp004.json"))
        finally:
            os.chdir(previous)
        self.assertEqual(config, self.config)
        self.assertEqual(output, self.output)

    def test_invalid_output_is_rejected_without_process_calls(self):
        for options in ([], {"output": ""}, {"output": None}, {"output": 12}):
            with self.subTest(options=options):
                self.write_config(options)
                with mock.patch.object(service.subprocess, "run") as process, \
                     self.assertRaises(SystemExit):
                    service.selected_run(self.config)
                process.assert_not_called()

    def test_install_prefers_frozen_binary_and_keeps_memory_and_shutdown_settings(self):
        self.frozen.parent.mkdir()
        self.frozen.write_bytes(b"frozen file selection fixture")
        _, _, control, probe, network = self.invoke("install", "--no-probes")
        unit = self.unit.read_text()
        executable = str(self.frozen).replace("%", "%%")
        config = str(self.config).replace("%", "%%")
        log = str(self.output / "service.log").replace("%", "%%")
        self.assertIn(f'ExecStart="{executable}" --config "{config}"\n', unit)
        self.assertIn(f"WorkingDirectory={str(self.root).replace('%', '%%')}\n", unit)
        self.assertIn(f"StandardOutput=append:{log}\n", unit)
        self.assertIn(f"StandardError=append:{log}\n", unit)
        for setting in (
            "MemoryHigh=74G", "MemoryMax=80G", "MemorySwapMax=0",
            "Environment=CARGO_BUILD_JOBS=12",
            "Environment=BURN_DEVICE=cuda",
            "Environment=DRE_CUDA_MEMORY_LIMIT_BYTES=80000000000",
            "Environment=DRE_CUDA_MEMORY_RESERVE_BYTES=27000000000",
            'Environment="CUBECL_ENVIRONMENT=exp004-test-fresh-cache"',
            "Environment=DRE_VALIDATION_DOCUMENT_WORKERS=4",
            "KillMode=mixed", "KillSignal=SIGTERM", "TimeoutStopSec=1800",
            "Restart=on-failure", "RestartPreventExitStatus=78",
        ):
            self.assertIn(setting + "\n", unit)
        self.assertNotIn("DRE_PROD_TRAIN_CHILD", unit)
        self.assertEqual(control.call_args_list, [
            mock.call("daemon-reload"), mock.call("enable", service.SERVICE)])
        probe.assert_not_called()
        network.assert_not_called()

    def test_fatal_cuda_exit_78_prevents_restart_without_changing_oom_or_transient_policy(self):
        self.invoke("install", "--no-probes")
        lines = self.unit.read_text().splitlines()
        self.assertEqual([line for line in lines if line.startswith("Restart=")], ["Restart=on-failure"])
        self.assertEqual([line for line in lines if line.startswith("RestartSec=")], ["RestartSec=30"])
        prevented = [line.split("=", 1)[1] for line in lines if line.startswith("RestartPreventExitStatus=")]
        self.assertEqual(prevented, ["78"], "the Rust supervisor's fatal CUDA exit must stop the service")
        for status in ("0", "1", "70", "101"):
            self.assertNotIn(status, prevented[0].split(),
                             "do not broaden the existing policy for success, transient errors or recoverable OOM")
        self.assertFalse(any(line.startswith(("RestartForceExitStatus=", "SuccessExitStatus=")) for line in lines))

    def test_start_preserves_fatal_exit_rule_latest_and_cuda_failure_identity(self):
        self.invoke("install", "--no-probes")
        installed = self.unit.read_bytes()
        latest = self.output / "latest"
        latest.mkdir()
        resume = latest / "resume.json"
        resume.write_text(json.dumps({"next_step": 5438, "validation_identity": "unchanged-native-and-checked"}))
        diagnosis = self.output / "diagnosis"
        diagnosis.mkdir()
        failure = diagnosis / "cuda-failure-fixture.json"
        failure.write_text(json.dumps({"step": 5438, "batch_hash": "failed-batch-identity"}))
        saved_resume, saved_failure = resume.read_bytes(), failure.read_bytes()
        _, _, control, probe, network = self.invoke("start", "--no-probes", returncode=1)
        self.assertEqual(self.unit.read_bytes(), installed)
        self.assertIn(b"RestartPreventExitStatus=78\n", installed)
        self.assertEqual(resume.read_bytes(), saved_resume)
        self.assertEqual(failure.read_bytes(), saved_failure)
        control.assert_called_once_with("start", service.SERVICE)
        probe.assert_not_called()
        network.assert_not_called()

    def test_install_uses_existing_release_binary_if_no_frozen_binary_exists(self):
        self.invoke("install", "--no-probes")
        self.assertIn(f'ExecStart="{str(self.binary).replace("%", "%%")}" --config', self.unit.read_text())

    def test_existing_invalid_frozen_path_does_not_select_different_binary(self):
        self.frozen.mkdir(parents=True)
        with mock.patch.object(service, "systemctl") as control, self.assertRaises(SystemExit):
            service.install(*service.selected_run(self.config))
        control.assert_not_called()
        self.assertFalse(self.unit.exists())

    def test_install_requires_explicit_cache_environment(self):
        for value in (None, "", "   ", "bad\nvalue", "bad\rvalue", "bad\0value"):
            with self.subTest(value=value), mock.patch.dict(os.environ):
                if value is None:
                    os.environ.pop("CUBECL_ENVIRONMENT", None)
                elif "\0" in value:
                    with mock.patch.object(service.os.environ, "get", return_value=value), \
                         self.assertRaises(SystemExit):
                        service.install(*service.selected_run(self.config))
                    continue
                else:
                    os.environ["CUBECL_ENVIRONMENT"] = value
                with mock.patch.object(service, "systemctl") as control, self.assertRaises(SystemExit):
                    service.install(*service.selected_run(self.config))
                control.assert_not_called()
                self.assertFalse(self.unit.exists())

    def test_install_validation_workers_default_and_ascii_integer_grammar(self):
        for raw, expected in ((None, 4), ("1", 1), ("+01", 1), ("18446744073709551615", 18446744073709551615)):
            with self.subTest(raw=raw), mock.patch.dict(os.environ):
                if raw is None:
                    os.environ.pop(service.VALIDATION_WORKERS_ENV, None)
                else:
                    os.environ[service.VALIDATION_WORKERS_ENV] = raw
                self.invoke("install", "--no-probes")
                self.assertIn(f"Environment={service.VALIDATION_WORKERS_ENV}={expected}\n", self.unit.read_text())

    def test_invalid_validation_workers_prevent_install_and_start(self):
        invalid = ("", "0", "-1", "+", " 1", "1 ", "1_0", "1.0", "١", "18446744073709551616")
        for action in ("install", "start"):
            for raw in invalid:
                with self.subTest(action=action, raw=raw), \
                     mock.patch.dict(os.environ, {service.VALIDATION_WORKERS_ENV: raw}), \
                     mock.patch.object(service, "systemctl") as control, \
                     mock.patch.object(service.subprocess, "run") as process, \
                     mock.patch.object(service, "probe") as probe, \
                     mock.patch.object(sys, "argv", ["prod_service.py", action, "--config", str(self.config)]), \
                     self.assertRaisesRegex(SystemExit, "must be a positive integer"):
                    service.main()
                control.assert_not_called()
                process.assert_not_called()
                probe.assert_not_called()
                self.assertFalse(self.unit.exists())

    def test_start_overrides_only_validation_workers_and_records_runtime_snapshot(self):
        self.invoke("install", "--no-probes")
        original = self.unit.read_text()
        options = self.config.read_bytes()
        with mock.patch.dict(os.environ, {service.VALIDATION_WORKERS_ENV: "1"}):
            _, _, control, probe, network = self.invoke("start", "--no-probes", returncode=1)
        self.assertEqual(self.unit.read_text(), original.replace(
            "Environment=DRE_VALIDATION_DOCUMENT_WORKERS=4\n",
            "Environment=DRE_VALIDATION_DOCUMENT_WORKERS=1\n"))
        self.assertEqual(control.call_args_list, [
            mock.call("daemon-reload"), mock.call("start", service.SERVICE)])
        launch = json.loads((self.output / "launch.json").read_text())
        self.assertEqual(launch["validation_document_workers"], 1)
        self.assertEqual(self.config.read_bytes(), options)
        probe.assert_not_called()
        network.assert_not_called()

    def test_start_without_worker_environment_preserves_installed_one(self):
        with mock.patch.dict(os.environ, {service.VALIDATION_WORKERS_ENV: "1"}):
            self.invoke("install", "--no-probes")
            installed = self.unit.read_text()
            os.environ.pop(service.VALIDATION_WORKERS_ENV)
            _, _, control, probe, network = self.invoke("start", "--no-probes", returncode=1)
        self.assertEqual(self.unit.read_text(), installed)
        control.assert_called_once_with("start", service.SERVICE)
        launch = json.loads((self.output / "launch.json").read_text())
        self.assertEqual(launch["validation_document_workers"], 1)
        probe.assert_not_called()
        network.assert_not_called()

    def test_start_requires_installed_unit_before_probes_or_systemctl(self):
        with mock.patch.object(sys, "argv", ["prod_service.py", "start", "--config", str(self.config)]), \
             mock.patch.object(service.subprocess, "run", return_value=SimpleNamespace(returncode=1)) as process, \
             mock.patch.object(service, "systemctl") as control, \
             mock.patch.object(service, "probe") as probe, \
             self.assertRaisesRegex(SystemExit, "Install .* before starting"):
            service.main()
        self.assertEqual(process.call_count, 1)
        control.assert_not_called()
        probe.assert_not_called()

    def test_status_reads_selected_metrics_and_launch_without_probes(self):
        (self.output / "metrics.jsonl").write_text(json.dumps({"kind": "step", "step": 42}) + "\n")
        (self.output / "launch.json").write_text(json.dumps({"experiment": "exp004"}))
        text, _, _, probe, network = self.invoke("status", "--no-probes")
        self.assertIn('"step": 42', text)
        self.assertIn('"experiment": "exp004"', text)
        self.assertNotIn("legacy_marker", text)
        probe.assert_not_called()
        network.assert_not_called()

    def test_start_uses_selected_timing_and_launch_path_without_probes(self):
        self.invoke("install", "--no-probes")
        (self.output / "tuning.json").write_text(json.dumps({"planned_seconds": 600}))
        (self.output / "latest").mkdir()
        (self.output / "latest" / "resume.json").write_text(json.dumps({"elapsed_seconds": 100}))
        _, process, control, probe, network = self.invoke("start", "--no-probes", returncode=1)
        launch = json.loads((self.output / "launch.json").read_text())
        self.assertEqual(launch["output"], str(self.output))
        self.assertEqual(launch["config"], str(self.config))
        self.assertEqual(launch["validation_document_workers"], 4)
        self.assertEqual(launch["remaining_measured_schedule_seconds"], 500)
        self.assertIn("/executables/prod_train", process.call_args.args[0][2])
        control.assert_called_once_with("start", service.SERVICE)
        probe.assert_not_called()
        network.assert_not_called()

    def test_start_without_tuning_records_launch_without_inventing_end_time(self):
        self.invoke("install", "--no-probes")
        self.invoke("start", "--no-probes", returncode=1)
        launch = json.loads((self.output / "launch.json").read_text())
        self.assertEqual(launch["output"], str(self.output))
        self.assertNotIn("estimated_end", launch)
        self.assertNotIn("remaining_measured_schedule_seconds", launch)

    def test_frozen_gpu_process_prevents_second_start(self):
        with mock.patch.object(sys, "argv", ["prod_service.py", "start", "--config", str(self.config)]), \
             mock.patch.object(service.subprocess, "run", return_value=SimpleNamespace(
                 returncode=0, stdout=f"123 {self.frozen} --config {self.config}\n")), \
             mock.patch.object(service, "systemctl") as control, \
             mock.patch.object(service, "probe") as probe, self.assertRaises(SystemExit):
            service.main()
        control.assert_not_called()
        probe.assert_not_called()
        self.assertFalse((self.output / "launch.json").exists())

    def test_watch_uses_selected_metrics_and_report_path_without_probes(self):
        rows = [
            {"kind": "step", "step": 4, "unix_time": 101, "tokens": 1000, "seconds": 2,
             "loss": 3.0, "gpu": {"cuda_pool_peak_bytes": 4096}, "minimum_available_bytes": 40000},
            {"kind": "eval", "step": 4, "unix_time": 101, "f1": 0.25},
            {"kind": "checkpoint", "step": 4, "unix_time": 101, "bundle": "best"},
        ]
        (self.output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        with mock.patch.object(service.time, "time", side_effect=[100.0, 101.0, 101.0]), \
             mock.patch.object(service.time, "monotonic", return_value=0.0):
            _, _, _, probe, network = self.invoke("watch", "--minutes", "0", "--no-probes",
                stdout="ActiveState=active\nNRestarts=0\n")
        report = json.loads((self.output / "first_hour_report.json").read_text())
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual(report["tokens_per_second"], 500)
        self.assertEqual(report["evaluations"][0]["step"], 4)
        self.assertEqual(report["checkpoints"][0]["bundle"], "best")
        self.assertEqual(report["cuda_pool_peak_bytes"], 4096)
        self.assertEqual(report["minimum_available_bytes"], 40000)
        probe.assert_not_called()
        network.assert_not_called()

    def test_explicit_probe_action_respects_no_probes(self):
        _, _, _, probe, network = self.invoke("probe", "--no-probes")
        probe.assert_not_called()
        network.assert_not_called()
        self.assertFalse((self.output / "shared_service_health.jsonl").exists())

    def test_requested_probe_writes_only_selected_health_log(self):
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.status = 200
        response.read.return_value = b"ok"
        with mock.patch.object(service.urllib.request, "urlopen", return_value=response), \
             redirect_stdout(StringIO()):
            service.probe("manual", self.output)
        rows = [json.loads(line) for line in (self.output / "shared_service_health.jsonl").read_text().splitlines()]
        self.assertEqual([row["service"] for row in rows], ["classifier", "gliner"])
        self.assertTrue(all(row["label"] == "manual" for row in rows))

    def test_stop_does_not_require_readable_config_or_query_health(self):
        _, process, control, probe, network = self.invoke("stop", config=self.root / "missing.json")
        control.assert_called_once_with("stop", service.SERVICE)
        process.assert_not_called()
        probe.assert_not_called()
        network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
