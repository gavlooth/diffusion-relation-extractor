"""The extract command publishes its report and sidecar as one pair that an interrupted run cannot block."""

import json
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import pytest

import dre.extract.run as extract_run


def _pair(model: str) -> tuple[dict, dict]:
    """A report and its sidecar from one run, identified as the extract command identifies them."""
    identity = dict(model_sha256=model, evaluator_sha256="evaluator", overlays=[])
    cohort = dict(name="cohort-3", seed=0, sha256="cohort", split="validation", record_rows=[1, 2, 3])
    report = dict(version=3, **identity, cohort=cohort, modes={"proposed_entities": {"f1": 0.5}})
    sidecar = dict(version=1, kind="proposed_entity_relation_tuples", documents=[{"id": "a", "tuples": []}],
                   manifest=dict(bundle_manifest_sha256=None, **identity, cohort=cohort))
    return report, sidecar


REPORT, SIDECAR = _pair("new model")
OLD_REPORT, OLD_SIDECAR = _pair("old model")
# Every filesystem change of a publication. The forked child exits just before the n-th one.
_CHANGES = [(os, "replace"), (os, "unlink"), (os, "fsync"), (extract_run.json, "dump")]
_KILLED = 9


def _paths(directory: Path) -> tuple[Path, Path]:
    return directory / "report.json", directory / "report.proposed-tuples.json"


def _main(directory: Path, monkeypatch: pytest.MonkeyPatch, report=REPORT, sidecar=SIDECAR) -> None:
    monkeypatch.setattr(extract_run, "run", lambda options: (report, sidecar))
    extract_run.main(["--bundle", "unused", "--output", str(_paths(directory)[0]), "--cohort", "unused",
                      "--max-slots", "1", "--max-calls", "1"])


def _contents(directory: Path) -> tuple[dict, dict]:
    report_path, sidecar_path = _paths(directory)
    return json.loads(report_path.read_text()), json.loads(sidecar_path.read_text())


def _parsed_or_none(path: Path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def test_an_earlier_complete_pair_is_kept(tmp_path, monkeypatch):
    _main(tmp_path, monkeypatch, report=OLD_REPORT, sidecar=OLD_SIDECAR)
    with pytest.raises(FileExistsError):
        _main(tmp_path, monkeypatch)
    assert _contents(tmp_path) == (OLD_REPORT, OLD_SIDECAR)


def test_a_report_and_sidecar_of_different_runs_are_replaced(tmp_path, monkeypatch):
    report_path, sidecar_path = _paths(tmp_path)
    report_path.write_text(json.dumps(OLD_REPORT))
    sidecar_path.write_text(json.dumps(SIDECAR))
    assert not extract_run._published_pair(report_path, sidecar_path)
    _main(tmp_path, monkeypatch)
    assert _contents(tmp_path) == (REPORT, SIDECAR)


def test_cleanup_treats_the_output_name_as_literal(tmp_path):
    report_path = tmp_path / "report*.json"
    sidecar_path = tmp_path / "report*.proposed-tuples.json"
    unrelated = tmp_path / ".report-other.json.abcdef.partial"
    interrupted = tmp_path / ".report*.json.abcdef.partial"
    unrelated.write_text("unrelated")
    interrupted.write_text("interrupted")
    extract_run._publish_report_and_sidecar(report_path, sidecar_path, REPORT, SIDECAR)
    assert unrelated.read_text() == "unrelated"
    assert not interrupted.exists()


@pytest.mark.parametrize("left_by_the_old_writer", [
    {"report": '{"modes": {"proposed'},
    {"report": json.dumps(OLD_REPORT)},
    {"report": json.dumps(OLD_REPORT), "sidecar": '{"version": 1, "doc'},
    {"sidecar": json.dumps(OLD_SIDECAR)},
])
def test_files_of_an_interrupted_exclusive_create_writer_do_not_block_a_rerun(tmp_path, monkeypatch, left_by_the_old_writer):
    report_path, sidecar_path = _paths(tmp_path)
    for name, text in left_by_the_old_writer.items():
        (report_path if name == "report" else sidecar_path).write_text(text)
    _main(tmp_path, monkeypatch)
    assert _contents(tmp_path) == (REPORT, SIDECAR)


def _exit_code_when_killed_before_change(n: int, work) -> int:
    pid = os.fork()
    if pid == 0:
        try:
            count = [0]

            def stop_before_nth(fn):
                def wrapper(*args, **kwargs):
                    count[0] += 1
                    if count[0] == n:
                        os._exit(_KILLED)
                    return fn(*args, **kwargs)
                return wrapper

            for owner, name in _CHANGES:
                setattr(owner, name, stop_before_nth(getattr(owner, name)))
            work()
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.01)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    raise AssertionError(f"publication killed before change {n} did not finish within 60 s")


@pytest.mark.parametrize("left_report", [json.dumps(OLD_REPORT), '{"stale": '])
def test_every_interruption_leaves_no_half_pair_and_the_rerun_publishes(tmp_path, monkeypatch, left_report):
    interrupted = 0
    for n in range(1, 100):
        directory = tmp_path / f"killed_before_change_{n}"
        report_path, sidecar_path = _paths(directory)
        # An earlier interrupted run left its report and a truncated sidecar.
        directory.mkdir()
        report_path.write_text(left_report)
        sidecar_path.write_text('{"version": 1, "doc')
        code = _exit_code_when_killed_before_change(
            n, lambda: extract_run._publish_report_and_sidecar(report_path, sidecar_path, REPORT, SIDECAR))
        assert code in (0, _KILLED), f"publication killed before change {n} raised instead"
        files = [_parsed_or_none(path) for path in (report_path, sidecar_path)]
        assert files != [OLD_REPORT, SIDECAR], f"old report beside the new sidecar after a kill before change {n}"
        if extract_run._published_pair(report_path, sidecar_path):
            # A report that parses beside a sidecar that parses is always this run's complete pair.
            assert _contents(directory) == (REPORT, SIDECAR)
        else:
            _main(directory, monkeypatch)
            assert _contents(directory) == (REPORT, SIDECAR)
        assert not list(directory.glob(".*.partial"))
        if code == 0:
            break
        interrupted += 1
    assert interrupted >= 10, f"only {interrupted} interruption points were exercised"


def test_a_kill_right_after_the_new_sidecar_leaves_no_report_and_the_rerun_publishes(tmp_path, monkeypatch):
    report_path, sidecar_path = _paths(tmp_path)
    report_path.write_text(json.dumps(OLD_REPORT))
    sidecar_path.write_text('{"version": 1, "doc')
    replaced = []

    def exit_after_the_sidecar(source, target):
        os.replace(source, target)
        replaced.append(Path(target))
        os._exit(_KILLED)

    def publish():
        extract_run.os = SimpleNamespace(**{**vars(os), "replace": exit_after_the_sidecar})
        extract_run._publish_report_and_sidecar(report_path, sidecar_path, REPORT, SIDECAR)

    assert _exit_code_when_killed_before_change(0, publish) == _KILLED
    assert not report_path.exists() and json.loads(sidecar_path.read_text()) == SIDECAR
    _main(tmp_path, monkeypatch)
    assert _contents(tmp_path) == (REPORT, SIDECAR)


def test_a_second_publication_waits_for_the_first(tmp_path):
    import fcntl
    import threading

    report_path, sidecar_path = _paths(tmp_path)
    held = os.open(tmp_path, os.O_RDONLY)
    fcntl.flock(held, fcntl.LOCK_EX)
    worker = threading.Thread(target=extract_run._publish_report_and_sidecar,
                              args=(report_path, sidecar_path, REPORT, SIDECAR))
    worker.start()
    worker.join(timeout=0.5)
    assert worker.is_alive() and not report_path.exists() and not sidecar_path.exists()
    os.close(held)
    worker.join(timeout=30)
    assert not worker.is_alive() and _contents(tmp_path) == (REPORT, SIDECAR)
