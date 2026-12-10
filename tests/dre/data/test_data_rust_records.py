"""The data path against what the Rust trainer recorded on dgx: loader states, logged batches, hardest batches.

Records read (run `slot-born-v28-h172`, `$DRE_RUN`):
- `snapshots/<step>/resume.json` `.loader`: the Rust loader state after `<step>` updates;
- `run/metrics.jsonl` `kind: step`: documents, tokens and microbatch shapes of each update (the line of update
  `u` carries `step: u + 1`);
- `run/current-batch.json`: the `batch_identity` hash of the update in progress when the run stopped;
- `hardest-batches/`: the replayed hardest batches, their step records and batch hashes;
- the H173 scan of all training data (`$DRE_SCAN`): tokens, labelled facts and candidate pairs of the documents
  largest in each, per shard.
"""

import json
import os
from pathlib import Path

import pytest
import sentencepiece

from dre.data.documents import DocumentPreparer, TrustedFacts, batch_identity, native_label_indices
from dre.data.hardest import read_batch_file, read_documents
from dre.data.loader import Loader, read_state
from dre.data.packing import PackingLimits, plan_training_batch
from dre.data.tokenizer import Tokenizer
from dre.testing.reference import case, reference_dir

EXPERIMENTS = Path.home() / "dre-scratch/experiments"
RUN = Path(os.environ.get("DRE_RUN", EXPERIMENTS / "slot-born-v28-h172"))
SCAN = Path(os.environ.get("DRE_SCAN", EXPERIMENTS / "H173-partly-labelled-documents-keep-every-labelled-fact/scan"))
MAX_SLOTS = 256  # the run's `max_slots` (options.json), the slots each document reserves

pytestmark = [
    pytest.mark.reference,
    pytest.mark.skipif(not RUN.is_dir(), reason=f"Rust run records not present at {RUN}"),
]


@pytest.fixture(scope="module")
def preparer():
    config = json.loads((RUN / "snapshots/12400/config.json").read_text())
    labels = native_label_indices(config)
    state = read_state(RUN / "snapshots/12400/resume.json")
    trusted = TrustedFacts(state["config"]["trusted_inventory"], labels)
    return DocumentPreparer(Tokenizer(RUN / "snapshots/12400/tokenizer.json"), labels, config["encoder"]["max_tokens"],
                            trusted)


def _shapes(plans):
    return [{"documents": sum(map(len, plan.placement)), "queries": plan.slots_per_row,
             "rows": len(plan.placement), "tokens": plan.tokens} for plan in plans]


def _logged_updates():
    logged = {}
    for line in (RUN / "run/metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record.get("kind") == "step":
            logged[record["step"] - 1] = record
    return logged


def test_the_loader_continues_as_the_rust_trainer_did(preparer):
    start, stop = 12360, 12437
    resume = json.loads((RUN / f"snapshots/{start}/resume.json").read_text())
    limits = PackingLimits(**resume["packing"])
    loader = Loader(resume["loader"], preparer)
    logged = _logged_updates()
    current = json.loads((RUN / "run/current-batch.json").read_text())
    compared = 0
    for update in range(start, stop):
        snapshot_path = RUN / f"snapshots/{update}/resume.json"
        if update > start and snapshot_path.exists():
            recorded = read_state(snapshot_path)
            state = loader.snapshot()
            assert [key for key in recorded if key != "allocation_recovery" and state[key] != recorded[key]] == [], update
        batch = loader.next_batch()
        plans = plan_training_batch(batch, limits, MAX_SLOTS)
        if update in logged:
            record = logged[update]
            assert (len(batch), sum(document.token_count for document in batch), _shapes(plans)) == \
                (record["logical_documents"], record["tokens"], record["microbatch_shapes"]), update
            compared += 1
        if update == current["step"]:
            assert batch_identity(batch) == current["batch_hash"]
            assert any([list(row) for row in plan.placement if row] == current["placement"] for plan in plans)
    assert compared == stop - start - 1


def _hardest_cases():
    baseline = json.loads((EXPERIMENTS / "H162-converging-coupled-revision/inputs/test-2/baseline.json").read_text())
    return [case for case in baseline["case_ledger"]]


@pytest.mark.parametrize("case", ["facts", "tokens", "spans", "d32-exclusions"])
def test_hardest_batches_hold_the_documents_the_rust_trainer_replayed(preparer, case):
    hardest = RUN / "hardest-batches"
    ledger = {entry["id"]: entry for entry in _hardest_cases()}[case]
    run = hardest / "runs-fitted-1" / (case + "-warm" if case in ("facts", "d32-exclusions") else case)
    if ledger["replay_batch"]:
        batch = read_documents(read_batch_file(ledger["replay_batch"]).documents, preparer)
    else:
        # A case without a batch file trains on the loader's draw at its target step.
        resume = json.loads((hardest / f"fitted-{case}/resume.json").read_text())
        batch = Loader(resume["loader"], preparer).next_batch()
    resume = json.loads((run / "train/latest/resume.json").read_text())
    plans = plan_training_batch(batch, PackingLimits(**resume["packing"]), MAX_SLOTS)
    record = json.loads((run / "step-record.json").read_text())
    current = json.loads((run / "train/current-batch.json").read_text())
    assert batch_identity(batch) == current["batch_hash"]
    assert (len(batch), sum(document.token_count for document in batch), _shapes(plans)) == \
        (record["logical_documents"], record["tokens"], record["microbatch_shapes"])


@pytest.mark.skipif(not SCAN.is_dir(), reason=f"scan of the training data not present at {SCAN}")
def test_document_sizes_equal_the_rust_scan_of_every_shard(preparer):
    """The first documents of each of the scan's six lists per shard: every dataset, the largest documents."""
    no_relation = preparer.labels["NO_RELATION"]
    checked = 0
    for shard_file in sorted((SCAN / "shards").glob("*.json")):
        scan = json.loads(shard_file.read_text())
        by_place = {}
        for listed in scan["largest"]:
            for size in listed[:12]:
                by_place[(size["path"], size["byte_offset"])] = size
        with open(scan["path"], "rb") as file:
            for (path, offset), size in sorted(by_place.items()):
                file.seek(offset)
                document = preparer.prepare(file.readline())
                assert document.record["id"] == size["id"]
                assert (document.token_count, document.labelled_fact_count(no_relation), len(document.candidate_pairs),
                        not document.fully_labelled) == \
                    (size["tokens"], size["facts"], size["candidate_pairs"], size["partial"]), (path, offset)
                checked += 1
    assert checked > 0


TOKENS_CASE = reference_dir() / "cases/data/tokens.safetensors"


@pytest.mark.skipif(not TOKENS_CASE.exists(), reason=f"recorded case not present at {TOKENS_CASE}")
@pytest.mark.skipif(sentencepiece.__version__ != "0.2.1",
                    reason="ids are compared with the pinned SentencePiece 0.2.1; 0.2.3 splits 32-bit score ties differently")
def test_token_ids_equal_the_rust_tokenizer_on_every_recorded_document():
    """`cases/data/tokens`: the Rust `TokenizedSource` ids of the first lines of every prepared training file."""
    tensors, settings = case("data", "tokens")
    tokenizer = Tokenizer(settings["tokenizer"]["config"])
    ids, starts = tensors["ids"].tolist(), tensors["starts"].tolist()
    root = Path(settings["prepared"])
    lines_of = {}
    differing = []
    for index, document in enumerate(settings["documents"]):
        if document["file"] not in lines_of:
            with open(root / document["file"], "rb") as file:
                lines_of[document["file"]] = [file.readline() for _ in range(max(
                    entry["line"] for entry in settings["documents"] if entry["file"] == document["file"]))]
        record = json.loads(lines_of[document["file"]][document["line"] - 1])
        assert record["id"] == document["id"]
        expected = ids[starts[index]:starts[index + 1]]
        if tokenizer.encode(record["text"]).ids.tolist() != expected:
            differing.append((document["file"], document["line"]))
    assert len(settings["documents"]) == settings["documents_total"]
    assert differing == []


BATCHES_CASE = reference_dir() / "cases/data/batches.json"


@pytest.mark.skipif(not BATCHES_CASE.exists(), reason=f"recorded case not present at {BATCHES_CASE}")
def test_the_first_twenty_batches_after_12400_equal_the_rust_loaders_record(preparer):
    """`cases/data/batches.json`: documents, batch hash and microbatch placement of 20 Rust `next_batch` calls."""
    record = json.loads(BATCHES_CASE.read_text())
    limits = {key: value for key, value in record["limits"].items() if key != "max_slots"}
    loader = Loader(read_state(Path(record["snapshot"]) / "resume.json"), preparer)
    for recorded in record["batches"]:
        batch = loader.next_batch()
        assert [(document.record["id"], document.token_count) for document in batch] == \
            [(document["id"], document["tokens"]) for document in recorded["documents"]], recorded["call"]
        assert batch_identity(batch) == recorded["batch_identity"]
        plans = plan_training_batch(batch, PackingLimits(**limits), record["limits"]["max_slots"])
        assert [(plan.placement, plan.tokens, plan.slots_per_row, plan.oversized_document) for plan in plans] == \
            [(tuple(tuple(row) for row in plan["placement"]), plan["tokens"], plan["slots_per_row"],
              plan["oversized_document"]) for plan in recorded["triplet_plans"]], recorded["call"]
    state = loader.snapshot()
    recorded_state = record["loader_state_after"]
    # The recorder pointed `config.tokenizer_config` at the snapshot's tokenizer; the rest of the state is the draw.
    assert [key for key in recorded_state
            if key not in ("allocation_recovery", "config") and state[key] != recorded_state[key]] == []
