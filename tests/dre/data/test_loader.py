"""The loader's draw on a small prepared corpus written here, with the fixture tokenizer."""

import json
import os
import random
import shutil
from pathlib import Path
from contextlib import closing

import pytest

from dre.data.documents import DocumentPreparer, raw_to_tokens
from dre.data.loader import Loader, initial_state, mix64, temperature_weights, training_shards
from dre.data.tokenizer import Tokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
LABELS = {"NO_RELATION": 0, "redfm:residence": 1, "redfm:employer": 2, "klue:per:origin": 3}
WORDS = ["Anna", "lives", "in", "Bilbo", "and", "works", "for", "Acme", "near", "the", "river", "Nervión"]


def _record(source, language, index, generator, relations=True, length=None):
    words = [generator.choice(WORDS) for _ in range(length or generator.randint(4, 30))]
    first, second = "Anna", "Acme"
    text = " ".join([first] + words + [second])
    entities = [
        {"id": 0, "mentions": [{"start": 0, "end": 4, "text": first}], "entity_type": "PER", "source_id": None},
        {"id": 1, "mentions": [{"start": len(text.encode()) - 4, "end": len(text.encode()), "text": second}],
         "entity_type": "ORG", "source_id": None},
    ]
    label = "klue:per:origin" if source == "klue" else "redfm:employer"
    return {
        "id": f"{source}-{language}-{index}", "text": text, "entities": entities,
        "relations": [{"subject": 0, "object": 1, "label": label, "evidence": [], "evidence_granularity": None,
                       "metadata": None}] if relations else [],
        "language": language, "source": source, "split": "train", "licence": "l", "annotation_quality": "q",
        "text_origin": "o", "source_id": None, "source_title": None, "converter_version": "v",
    }


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("prepared")
    generator = random.Random(7)
    for source, language, count in [("redfm", "de", 40), ("redfm", "en", 25), ("klue", "ko", 30)]:
        directory = root / source / language
        directory.mkdir(parents=True)
        lines = []
        for index in range(count):
            relations = index % 11 != 5  # some records without any annotated pair
            length = 400 if index % 13 == 7 else None  # some records longer than the encoder accepts
            lines.append(json.dumps(_record(source, language, index, generator, relations, length), ensure_ascii=False))
        (directory / "train.jsonl").write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture(scope="module")
def preparer():
    return DocumentPreparer(Tokenizer(FIXTURES / "fixture_unigram_4099.json"), LABELS, max_tokens=200)


def _state(corpus, tokens_per_batch=600):
    config = {"prepared_root": str(corpus), "checked_root": "", "tokenizer_config": "", "max_tokens": 200,
              "documents_per_batch": 8, "tokens_per_batch": tokens_per_batch, "workers": 1, "seed": 11,
              "training_tokens": 100000, "train_indefinitely": True, "allocation_recovery": None,
              "trusted_inventory": None, "trusted_inventory_sha256": None}
    return initial_state(config, list(LABELS), training_shards(corpus))


def _ids(batch):
    return [document.record["id"] for document in batch]


def test_a_loader_restored_from_its_snapshot_draws_the_same_batches(corpus, preparer):
    loader = Loader(_state(corpus), preparer)
    for _ in range(6):
        loader.next_batch()
    snapshot = loader.snapshot()
    continued = [_ids(loader.next_batch()) for _ in range(12)]
    restored = Loader(json.loads(json.dumps(snapshot)), preparer)
    assert [_ids(restored.next_batch()) for _ in range(12)] == continued
    assert restored.snapshot() == loader.snapshot()


@pytest.mark.parametrize("change", ["same_size", "added", "removed"])
def test_restore_rejects_a_changed_training_inventory(corpus, preparer, tmp_path, change):
    root = tmp_path / "prepared"
    shutil.copytree(corpus, root)
    with closing(Loader(_state(root), preparer)) as loader:
        loader.next_batch()
        snapshot = loader.snapshot()
    assert snapshot["pending"]
    shard = Path(snapshot["shards"][snapshot["pending"][0]["shard_index"]]["path"])
    if change == "same_size":
        stamp = shard.stat()
        data = shard.read_bytes()
        changed = data.replace(b'"converter_version": "v"', b'"converter_version": "w"', 1)
        assert changed != data and len(changed) == len(data)
        shard.write_bytes(changed)
        os.utime(shard, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    elif change == "added":
        added = root / "redfm/es/train.jsonl"
        added.parent.mkdir()
        shutil.copyfile(shard, added)
    else:
        shard.unlink()
    with pytest.raises(ValueError, match="training shard inventory differs"):
        with closing(Loader(snapshot, preparer)):
            pytest.fail("loaded a saved byte cursor against different training data")


def test_unusable_records_are_counted_by_reason_and_never_drawn(corpus, preparer):
    loader = Loader(_state(corpus), preparer)
    drawn = set()
    for _ in range(40):
        drawn.update(_ids(loader.next_batch()))
    skipped = loader.snapshot()["realized"]["skipped"]
    assert skipped["over_encoder_max_tokens"] > 0
    assert skipped["no_annotated_candidates_unknown_not_negative"] > 0
    unusable = {index for index in range(40) if index % 11 == 5 or index % 13 == 7}
    assert not any(int(identifier.rsplit("-", 1)[1]) in unusable for identifier in drawn)
    assert len(drawn) == 95 - sum(len([i for i in unusable if i < count]) for count in (40, 25, 30))
    # Every shard wrapped around at least once: the corpus is repeated without end.
    assert all(position["completed_passes"] >= 1 for position in loader.snapshot()["positions"])


def test_a_batch_fills_the_token_budget_with_whole_documents(corpus, preparer):
    loader = Loader(_state(corpus, tokens_per_batch=300), preparer)
    for _ in range(30):
        batch = loader.next_batch()
        tokens = [document.token_count for document in batch]
        assert len(batch) == 1 or sum(tokens) <= 300


def test_every_source_with_data_is_drawn_near_its_token_share(corpus, preparer):
    loader = Loader(_state(corpus), preparer)
    for _ in range(60):
        loader.next_batch()
    state = loader.snapshot()
    tokens = {}
    for shard, position in zip(state["shards"], state["positions"]):
        tokens[shard["source"]] = tokens.get(shard["source"], 0) + position["tokens"]
    # redfm 0.20 against klue 0.15: drawn tokens keep that ratio to within one document.
    assert abs(tokens["redfm"] / tokens["klue"] - 0.20 / 0.15) < 0.1


def test_mention_spans_map_to_the_tokens_that_cover_them(preparer):
    generator = random.Random(3)
    document = preparer.prepare(json.dumps(_record("redfm", "en", 0, generator)))
    tokens = document.tokens
    for entity, record_entity in zip(document.entities, document.record["entities"]):
        for (start, end), mention in zip(entity, record_entity["mentions"]):
            assert tokens.raw_start[start] <= mention["start"] < tokens.raw_end[start]
            assert tokens.raw_start[end - 1] < mention["end"] <= tokens.raw_end[end - 1]
    # An empty span covers nothing; the first byte maps to the first token alone.
    first, last, found = raw_to_tokens(tokens, [3, 0], [3, 1])
    assert found.tolist() == [False, True]
    assert (first[1], last[1]) == (0, 1)


def test_language_weights_saturate_at_the_ceiling_and_share_the_rest_by_size():
    weights = temperature_weights([1000.0, 10.0, 10.0, 10.0], 0.4)
    assert weights[0] == 0.4
    assert weights[1] == weights[2] == weights[3]
    assert sum(weights) == pytest.approx(1.0)
    assert mix64(0) == 0 and mix64(1) != mix64(2)
