"""CPU-only checks that large GPU jobs refuse to overlap production."""
import re
from argparse import Namespace
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nan_repro
import prod_tune


class ProductionGpuGuardTest(unittest.TestCase):
    def invoke(self, command, state, process_running, gpu_command=""):
        def process(arguments, **_kwargs):
            if arguments[:4] == ["systemctl", "--user", "is-active", "dre-prod-training.service"]:
                return SimpleNamespace(returncode=0 if state == "active" else 3, stdout=state + "\n")
            if arguments == ["pgrep", "-x", "prod_train"]:
                return SimpleNamespace(returncode=0 if process_running else 1, stdout="123\n" if process_running else "")
            if arguments[:2] == ["pgrep", "-f"]:
                return SimpleNamespace(returncode=0 if re.search(arguments[2], gpu_command) else 1, stdout="")
            if arguments[:2] == ["pgrep", "-af"]:
                return SimpleNamespace(returncode=1, stdout="")
            raise AssertionError(f"unexpected process: {arguments}")

        with tempfile.TemporaryDirectory() as root, \
             mock.patch.object(prod_tune, "ROOT", Path(root)), \
             mock.patch.object(nan_repro, "ROOT", Path(root)), \
             mock.patch.object(prod_tune.subprocess, "run", side_effect=process), \
             mock.patch.object(sys, "argv", ["prod_tune.py", "--precision", "fp32", "--tokenizer", str(Path(root) / "missing")]):
            if command == "tune":
                prod_tune.main()
            else:
                nan_repro.run(Namespace(gpu_window_open=True, case="r2"))

    def test_active_unit_refuses_tuning_and_full_model_replay(self):
        for command in ("tune", "replay"):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "Stop production"):
                self.invoke(command, state="active", process_running=False)

    def test_pinned_trainer_refuses_tuning_and_full_model_replay(self):
        for command in ("tune", "replay"):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "prod_train process"):
                self.invoke(command, state="inactive", process_running=True)

    def test_release_gpu_jobs_refuse_tuning_and_full_model_replay(self):
        for command in ("tune", "replay"):
            for gpu_command in ("target/release/deps/encoder-test --ignored",
                                "/home/user/code/repo/target/release/extract --config options.json"):
                with self.subTest(command=command, gpu_command=gpu_command), \
                     self.assertRaisesRegex(SystemExit, "GPU executable"):
                    self.invoke(command, state="inactive", process_running=False, gpu_command=gpu_command)

    def test_shell_command_containing_release_path_is_not_a_gpu_job(self):
        for command in ("tune", "replay"):
            with self.subTest(command=command), \
                 self.assertRaisesRegex(SystemExit, "prerequisite missing|prepare --case"):
                self.invoke(command, state="inactive", process_running=False,
                            gpu_command="bash -c 'pgrep -f ^([^ ]*/)?target/release/'")

    def test_inactive_unit_without_trainer_reaches_input_checks(self):
        for command in ("tune", "replay"):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "prerequisite missing|prepare --case"):
                self.invoke(command, state="inactive", process_running=False)

    def test_failed_unit_does_not_start_large_gpu_jobs(self):
        for command in ("tune", "replay"):
            with self.subTest(command=command), self.assertRaisesRegex(SystemExit, "Stop production"):
                self.invoke(command, state="failed", process_running=False)

    def test_full_model_replay_still_requires_explicit_gpu_window(self):
        with mock.patch.object(nan_repro.subprocess, "run") as process, self.assertRaises(SystemExit):
            nan_repro.run(Namespace(gpu_window_open=False))
        process.assert_not_called()


class CudaShellGuardTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        source = Path(__file__).resolve().parents[1] / "scripts" / "cuda_gates.sh"
        shutil.copyfile(source, scripts / "cuda_gates.sh")
        self.commands = self.root / "commands"
        self.commands.mkdir()
        self.remote_marker = self.root / "remote-called"
        self.cargo_marker = self.root / "cargo-called"
        self.remote = scripts / "remote.sh"
        self.executable(self.remote, '#!/bin/sh\ntouch "$REMOTE_MARKER"\n'
                        'if [ "$REMOTE_EXECUTE" = 1 ]; then\n'
                        'export TEST_UNIT_STATE="$REMOTE_UNIT_STATE"\n'
                        'export TEST_TRAINER_RUNNING="$REMOTE_TRAINER_RUNNING"\nexec "$@"\nfi\n')
        self.executable(self.commands / "systemctl", '#!/bin/sh\nprintf "%s\\n" "$TEST_UNIT_STATE"\n'
                        '[ "$TEST_UNIT_STATE" = active ]\n')
        self.executable(self.commands / "pgrep", '#!/usr/bin/env python3\nimport os, re, sys\n'
                        'if sys.argv[1] == "-x":\n'
                        '    sys.exit(0 if sys.argv[2] == "prod_train" and os.environ["TEST_TRAINER_RUNNING"] == "1" else 1)\n'
                        'if sys.argv[1] == "-f":\n'
                        '    sys.exit(0 if re.search(sys.argv[2], os.environ["REMOTE_GPU_COMMAND"]) else 1)\n'
                        'sys.exit(1)\n')
        self.executable(self.commands / "sudo", "#!/bin/sh\nexit 0\n")
        self.executable(self.commands / "cargo", '#!/bin/sh\nprintf "%s\\n" "$DRE_TEST_GPU" "$*" > "$CARGO_MARKER"\n')

    def executable(self, path, text):
        path.write_text(text)
        path.chmod(0o755)

    def invoke(self, state, process_running=False, remote_execute=False, remote_state="inactive",
               remote_process_running=False, gpu_command=""):
        return subprocess.run(["bash", str(self.root / "scripts" / "cuda_gates.sh"), "matmul"],
            cwd=self.root, capture_output=True, text=True,
            env=dict(os.environ, PATH=str(self.commands) + os.pathsep + os.environ["PATH"],
                     TEST_UNIT_STATE=state, TEST_TRAINER_RUNNING="1" if process_running else "0",
                     REMOTE_MARKER=str(self.remote_marker), CARGO_MARKER=str(self.cargo_marker),
                     REMOTE_EXECUTE="1" if remote_execute else "0", REMOTE_UNIT_STATE=remote_state,
                     REMOTE_TRAINER_RUNNING="1" if remote_process_running else "0", REMOTE_GPU_COMMAND=gpu_command))

    def test_active_remote_unit_exits_before_cargo(self):
        result = self.invoke(state="inactive", remote_execute=True, remote_state="active")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.remote_marker.exists())
        self.assertFalse(self.cargo_marker.exists())

    def test_pinned_remote_trainer_exits_before_cargo(self):
        result = self.invoke(state="inactive", remote_execute=True, remote_process_running=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.remote_marker.exists())
        self.assertFalse(self.cargo_marker.exists())

    def test_release_gpu_job_exits_before_cargo(self):
        result = self.invoke(state="inactive", remote_execute=True,
                             gpu_command="/home/user/code/repo/target/release/deps/encoder-test --ignored")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.remote_marker.exists())
        self.assertFalse(self.cargo_marker.exists())

    def test_explicit_gate_runs_ignored_tests_with_gpu_opt_in(self):
        result = self.invoke(state="active", process_running=True, remote_execute=True,
                             gpu_command="bash -c 'pgrep -f ^([^ ]*/)?target/release/'")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        environment, arguments = self.cargo_marker.read_text().splitlines()
        self.assertEqual(environment, "1")
        self.assertIn("--ignored", arguments.split())


if __name__ == "__main__":
    unittest.main()
