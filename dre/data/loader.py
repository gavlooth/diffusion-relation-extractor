"""The training loader: which documents each batch holds, in the Rust trainer's order.

Mirrors `LoaderCore` in `rust/src/train/production_data.rs`. The loader state is the Rust `LoaderState` json
(`resume.json` `.loader` of a snapshot), so a loader restored from a snapshot continues exactly where the Rust
trainer continued, and `snapshot()` can be compared with the next snapshot's state.

Draw: the source furthest below its token share is chosen, then among its active language shards the one with
the fewest documents per language weight (ties broken by a SplitMix64 hash of the state and the shard index);
the shard's next line is prepared. Unusable lines are counted by reason and skipped. Drawn documents wait in a
bucket of `max(16 × documents_per_batch, tokens_per_batch / 16)`; a batch starts with the oldest draw, then takes
the documents nearest to it in length and candidate-pair count while they fit `tokens_per_batch`.

The Rust loader prepares lines on worker threads and reads ahead; neither changes what is drawn, so this
reads and prepares one line at a time.
"""

import copy
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from dre.data.documents import SOURCES, Document, DocumentPreparer, record_sha256

_MASK = (1 << 64) - 1
_GOLDEN_GAMMA = 0x9E3779B97F4A7C15


def mix64(value: int) -> int:
    """SplitMix64 finaliser (Rust `mix64`)."""
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return value ^ (value >> 31)


def temperature_weights(capacities: list[float], cap: float) -> list[float]:
    """Water filling at n^0.3 with a per-language ceiling `cap` (Rust `temperature_weights`)."""
    quotas = [0.0] * len(capacities)
    active = list(range(len(capacities)))
    remaining = 1.0
    while active and remaining > 1e-9:
        weight = 0.0
        for index in active:
            weight += capacities[index] ** 0.3
        available = remaining
        saturated = []
        for index in active:
            if available * capacities[index] ** 0.3 / weight >= cap:
                quotas[index] = cap
                remaining -= cap
                saturated.append(index)
        if not saturated:
            for index in active:
                quotas[index] = remaining * capacities[index] ** 0.3 / weight
            break
        active = [index for index in active if index not in saturated]
    return quotas


def prepared_paths(root: str | Path, split: str) -> list[tuple[Path, str, str]]:
    """`<root>/<source>/<language>/<split>.jsonl` of every known source, sorted by path (Rust `prepared_paths`)."""
    root = Path(root)
    paths = []
    for source, _ in SOURCES:
        source_root = root / source
        if not source_root.is_dir():
            continue
        for language_root in sorted(source_root.iterdir()):
            path = language_root / f"{split}.jsonl"
            if language_root.is_dir() and path.is_file():
                paths.append((path, source, language_root.name))
    return sorted(paths)


def _file_stamp(stat: os.stat_result) -> list[int]:
    # ctime also changes when an in-place edit restores the old mtime.
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _training_inventory(prepared_root: str | Path) -> tuple[list[dict], list[list[int]]]:
    """Scan nonempty shards once; reuse digests only for the same unchanged local files."""
    root = Path(prepared_root)
    key = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()
    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache_path = cache_root / "dre" / "training-shards" / f"{key}.json"
    try:
        cache = json.loads(cache_path.read_bytes())
    except FileNotFoundError:
        cache = {}
    shards, stamps, current = [], [], {}
    for path, source, language in prepared_paths(root, "train"):
        stamp = _file_stamp(path.stat())
        saved = cache.get(str(path))
        if saved is not None and saved[0] == stamp:
            _, lines, checksum = saved
        else:
            digest = hashlib.sha256()
            lines, last = 0, b"\n"
            with path.open("rb") as file:
                while chunk := file.read(1 << 24):
                    digest.update(chunk)
                    lines += chunk.count(b"\n")
                    last = chunk[-1:]
                if _file_stamp(os.fstat(file.fileno())) != stamp or _file_stamp(path.stat()) != stamp:
                    raise ValueError(f"prepared shard changed while reading its digest: {path}")
            lines += last != b"\n"
            checksum = digest.hexdigest()
        current[str(path)] = [stamp, lines, checksum]
        if lines:
            shards.append(dict(path=str(path), source=source, language=language, records=lines,
                               bytes=stamp[2], sha256=checksum))
            stamps.append(stamp)
    if current != cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=cache_path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(current, stream)
                stream.close()
                temporary.replace(cache_path)
            finally:
                temporary.unlink(missing_ok=True)
    return shards, stamps


def training_shards(prepared_root: str | Path) -> list[dict]:
    """Every nonempty training file with its line count, size and SHA-256."""
    return _training_inventory(prepared_root)[0]


def initial_state(config: dict, labels: list[str], shards: list[dict]) -> dict:
    """The state of a loader that has drawn nothing (Rust `LoaderCore::new`)."""
    if not shards:
        raise ValueError("no prepared training shards")
    positions = [
        {"shard_index": index, "line_offset": 0, "byte_offset": 0, "completed_passes": 0, "documents": 0,
         "tokens": 0, "exhausted": False, "pass_had_usable_data": False, "pass_complete": False}
        for index in range(len(shards))
    ]
    return {
        "version": 4, "config": config, "labels": labels,
        "trusted_inventory_sha256": config.get("trusted_inventory_sha256"), "shards": shards,
        "positions": positions, "rng_state": config["seed"], "sampled_documents": 0, "sampled_tokens": 0,
        "realized": {"strata": {}, "skipped": {}, "excluded_scoring_records": {}, "language_cap_infeasible": False},
        "pending": [], "next_sequence": 0, "emitted_documents": 0, "emitted_tokens": 0,
        "allocation_recovery": {"batches": {}, "skipped_documents": {}},
    }


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


class Loader:
    """Draws training batches from a Rust `LoaderState`.

    `state` is not modified; `snapshot()` returns the state after the batches drawn so far, in the Rust form.
    """

    def __init__(self, state: dict, preparer: DocumentPreparer):
        state = copy.deepcopy(state)
        config = state["config"]
        if state["version"] != 4 or len(state["positions"]) != len(state["shards"]):
            raise ValueError("incompatible loader state")
        if config["workers"] == 0 or config["documents_per_batch"] == 0 or config["max_tokens"] == 0:
            raise ValueError("workers, documents_per_batch and max_tokens must be positive")
        if config["max_tokens"] != preparer.max_tokens:
            raise ValueError(f"loader reads documents up to {config['max_tokens']} tokens, "
                             f"the preparer up to {preparer.max_tokens}")
        trusted_sha256 = preparer.trusted.sha256 if preparer.trusted is not None else None
        if state.get("trusted_inventory_sha256") != trusted_sha256 or config.get("trusted_inventory_sha256") != trusted_sha256:
            raise ValueError("trusted inventory differs from the loader state")
        if state.get("allocation_recovery", {}).get("skipped_documents"):
            raise ValueError("loader state records skipped documents; the Rust trainer refuses to resume it")
        current, stamps = _training_inventory(config["prepared_root"])
        if current != state["shards"]:
            recorded = {shard["path"]: shard for shard in state["shards"]}
            found = {shard["path"]: shard for shard in current}
            paths = [path for path in sorted(recorded.keys() | found.keys()) if recorded.get(path) != found.get(path)]
            difference = ", ".join(paths) if paths else "shard order"
            raise ValueError(f"training shard inventory differs from the saved byte cursor: {difference}")
        self.state = state
        self.preparer = preparer
        with ExitStack() as opened:
            self.files = []
            for index, (shard, position, stamp) in enumerate(zip(current, state["positions"], stamps, strict=True)):
                if position["shard_index"] != index or not (0 <= position["byte_offset"] <= shard["bytes"]) \
                        or not (0 <= position["line_offset"] <= shard["records"]):
                    raise ValueError("invalid committed shard position")
                file = opened.enter_context(open(shard["path"], "rb"))
                if _file_stamp(os.fstat(file.fileno())) != stamp:
                    raise ValueError(f"prepared shard changed after checking its digest: {shard['path']}")
                self.files.append(file)
            self._restore_bucket()
            opened.pop_all()

    def _restore_bucket(self):
        state, preparer = self.state, self.preparer
        self.language_weights = [0.0] * len(state["shards"])
        for source, _ in SOURCES:
            indices = [index for index, shard in enumerate(state["shards"]) if shard["source"] == source]
            if not indices:
                continue
            silver = source == "sredfm"
            capped = silver and len(indices) >= 7
            if silver and not capped:
                state["realized"]["language_cap_infeasible"] = True
            weights = temperature_weights([float(state["shards"][index]["records"]) for index in indices],
                                          0.15 if capped else 1.0)
            for index, weight in zip(indices, weights):
                self.language_weights[index] = weight
        # The bucket: (shard index, line start byte, sequence, document), in the state's order.
        self.bucket = []
        for pending in state.pop("pending"):
            file = self.files[pending["shard_index"]]
            file.seek(pending["byte_offset"])
            line = file.readline()
            if not line:
                raise ValueError("bucket reference past shard EOF")
            document = preparer.prepare(line)
            if document is None:
                raise ValueError("buffered document became overlong")
            self.bucket.append((pending["shard_index"], pending["byte_offset"], pending["sequence"], document))
        for file, position in zip(self.files, state["positions"]):
            file.seek(position["byte_offset"])
        if preparer.trusted is not None:
            kept = []
            for item in self.bucket:
                document = item[3]
                if not self._partition_skip(document):
                    kept.append(item)
                    continue
                tokens = document.token_count
                state["sampled_documents"] -= 1
                state["sampled_tokens"] -= tokens
                position = state["positions"][item[0]]
                position["documents"] -= 1
                position["tokens"] -= tokens
            self.bucket = kept

    def close(self) -> None:
        for file in self.files:
            file.close()

    def snapshot(self) -> dict:
        state = copy.deepcopy(self.state)
        state["pending"] = [
            {"shard_index": shard, "byte_offset": offset, "sequence": sequence}
            for shard, offset, sequence, _ in self.bucket
        ]
        return state

    def _skip(self, reason: str) -> None:
        skipped = self.state["realized"]["skipped"]
        skipped[reason] = skipped.get(reason, 0) + 1

    def _partition_skip(self, document: Document) -> bool:
        trusted = self.preparer.trusted
        if trusted is None or not trusted.excludes_training(document):
            return False
        self._skip("held_out_trusted_scoring_text")
        excluded = self.state["realized"]["excluded_scoring_records"]
        key = record_sha256(document.record)
        excluded[key] = excluded.get(key, 0) + 1
        return True

    def _active(self, index: int) -> bool:
        return not self.state["positions"][index]["exhausted"]

    def _source_tokens(self, source: str) -> int:
        return sum(position["tokens"] for position, shard in zip(self.state["positions"], self.state["shards"])
                   if shard["source"] == source)

    def drawn_documents(self) -> int:
        """Documents the loader has drawn so far, emitted or still waiting in its bucket."""
        return sum(position["documents"] for position in self.state["positions"])

    def complete_document_probability(self) -> float:
        """Probability that a drawn training document, one objective row, is completely labelled (H199).

        Each source's trusted share of its training records, weighted by the documents the loader has
        drawn from that source. The conditional EMPTY term is added once per complete document row,
        so its Horvitz-Thompson inclusion probability is per drawn document, not per drawn token.
        """
        trusted = self.preparer.trusted
        if trusted is None:
            return 0.0
        trusted_counts = trusted.training_counts_by_source()
        if not trusted_counts:
            return 0.0
        records_by_source: dict[str, int] = {}
        documents_by_source: dict[str, int] = {}
        for shard, position in zip(self.state["shards"], self.state["positions"], strict=True):
            source = shard["source"]
            records_by_source[source] = records_by_source.get(source, 0) + shard["records"]
            documents_by_source[source] = documents_by_source.get(source, 0) + position["documents"]
        drawn = sum(documents_by_source.values())
        if drawn == 0:
            raise ValueError("the complete-document probability needs drawn documents: take it after the first "
                             "batch is drawn, or from a snapshot that stores the EMPTY extra weight")
        return sum(documents * min(1.0, trusted_counts.get(source, 0) / records_by_source[source])
                   for source, documents in documents_by_source.items() if records_by_source[source] > 0) / drawn

    def empty_extra_weight(self) -> float:
        """Horvitz-Thompson excess weight (1 / p_complete - 1) for conditional EMPTY supervision on
        completely labelled documents; zero when every or no drawn document is completely labelled."""
        probability = self.complete_document_probability()
        return max(0.0, 1.0 / probability - 1.0) if 0.0 < probability < 1.0 else 0.0

    def _select_shard(self) -> int | None:
        state = self.state
        config = state["config"]

        def has_source(source: str) -> bool:
            return any(shard["source"] == source and self._active(index)
                       for index, shard in enumerate(state["shards"]))

        missing = 0.0
        if not config["train_indefinitely"]:
            for source, weight in SOURCES:
                if source != "sredfm" and not has_source(source):
                    missing += max(weight - self._source_tokens(source) / config["training_tokens"], 0.0)
        best = float("inf")
        selected = None
        for source, weight in SOURCES:
            if not has_source(source):
                continue
            score = self._source_tokens(source) / (weight + (missing if source == "sredfm" else 0.0))
            if score < best:
                best = score
                selected = source
        if selected is None:
            return None
        state["rng_state"] = (state["rng_state"] + _GOLDEN_GAMMA) & _MASK
        choice = None
        best_score = (float("inf"), _MASK)
        for index, shard in enumerate(state["shards"]):
            if shard["source"] != selected or not self._active(index):
                continue
            score = (state["positions"][index]["documents"] / self.language_weights[index],
                     mix64(state["rng_state"] ^ index))
            if score < best_score:
                best_score = score
                choice = index
        return choice

    def _draw(self, limit: int) -> list:
        state = self.state
        config = state["config"]
        drawn = []
        while len(drawn) < limit:
            if not config["train_indefinitely"] and state["sampled_tokens"] >= config["training_tokens"]:
                break
            index = self._select_shard()
            if index is None:
                if config["train_indefinitely"]:
                    raise ValueError("no usable training data: every shard completed a full pass without usable documents")
                break
            position = state["positions"][index]
            line = self.files[index].readline()
            if not line:
                if not position["pass_complete"]:
                    position["completed_passes"] += 1
                    position["pass_complete"] = True
                    if config["train_indefinitely"] and not position["pass_had_usable_data"]:
                        position["exhausted"] = True
                max_passes = 1 if state["shards"][index]["source"] == "sredfm" else 20
                if not config["train_indefinitely"] and position["completed_passes"] >= max_passes:
                    position["exhausted"] = True
                if not position["exhausted"]:
                    position["line_offset"] = 0
                    position["byte_offset"] = 0
                    position["pass_had_usable_data"] = False
                    position["pass_complete"] = False
                    self.files[index].seek(0)
                continue
            start_byte = position["byte_offset"]
            position["byte_offset"] += len(line)
            position["line_offset"] += 1
            document = self.preparer.prepare(line)
            if document is None:
                self._skip("over_encoder_max_tokens")
                continue
            shard = state["shards"][index]
            record = document.record
            if record["source"] != shard["source"] or record["language"] != shard["language"] \
                    or record["split"] != "train":
                raise ValueError("record source/language/split does not match training shard")
            if self._partition_skip(document):
                continue
            if not document.candidate_pairs and document.trusted_facts is None:
                self._skip("no_annotated_candidates_unknown_not_negative")
                continue
            tokens = document.token_count
            position["documents"] += 1
            position["tokens"] += tokens
            position["pass_had_usable_data"] = True
            state["sampled_documents"] += 1
            state["sampled_tokens"] += tokens
            drawn.append((index, start_byte, state["next_sequence"], document))
            state["next_sequence"] += 1
        return drawn

    def next_batch(self) -> list[Document]:
        """The next logical batch, in the order the Rust trainer receives it; empty when the data is used up."""
        state = self.state
        config = state["config"]
        capacity = max(config["documents_per_batch"] * 16, config["tokens_per_batch"] // 16)
        self.bucket.extend(self._draw(max(capacity - len(self.bucket), 0)))
        if not self.bucket:
            return []
        anchor = min(self.bucket, key=lambda item: item[2])[3]
        length = _ceil_div(anchor.token_count, 64)
        candidates = _ceil_div(len(anchor.candidate_pairs), 16)
        # The oldest draw anchors the batch so that a tail of short documents cannot starve long ones.
        self.bucket.sort(key=lambda item: (
            abs(_ceil_div(item[3].token_count, 64) - length),
            abs(_ceil_div(len(item[3].candidate_pairs), 16) - candidates),
            item[2],
        ))
        if config["tokens_per_batch"] == 0:
            count = min(config["documents_per_batch"], len(self.bucket))
        else:
            tokens = 0
            count = 0
            for item in self.bucket:
                document_tokens = item[3].token_count
                if count > 0 and document_tokens > max(config["tokens_per_batch"] - tokens, 0):
                    break
                tokens += document_tokens
                count += 1
                if tokens >= config["tokens_per_batch"]:
                    break
        batch = [item[3] for item in self.bucket[:count]]
        del self.bucket[:count]
        for document in batch:
            self._count_emitted(document)
        return batch

    def _count_emitted(self, document: Document) -> None:
        state = self.state
        tokens = document.token_count
        state["emitted_documents"] += 1
        state["emitted_tokens"] += tokens
        key = f"{document.record['source']}/{document.record['language']}"
        count = state["realized"]["strata"].setdefault(
            key, {"documents": 0, "tokens": 0, "candidate_pairs": 0, "multilabel_pairs": 0, "multilabel_documents": 0}
        )
        count["documents"] += 1
        count["tokens"] += tokens
        count["candidate_pairs"] += len(document.candidate_pairs)
        last_pair = None
        first_label = 0
        pair_is_multi = False
        for gold in document.gold:
            pair = (gold.subject, gold.object)
            if last_pair != pair:
                last_pair = pair
                first_label = gold.label
                pair_is_multi = False
            elif gold.label != first_label and not pair_is_multi:
                count["multilabel_pairs"] += 1
                pair_is_multi = True
        count["multilabel_documents"] += int(any(
            (a.subject, a.object) == (b.subject, b.object) and a.label != b.label
            for a, b in zip(document.gold, document.gold[1:])
        ))


def read_state(resume_path: str | Path) -> dict:
    """The loader state stored in a snapshot's `resume.json`."""
    return json.loads(Path(resume_path).read_text())["loader"]
