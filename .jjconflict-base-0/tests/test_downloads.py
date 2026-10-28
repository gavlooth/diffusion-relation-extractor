"""CPU-only recovery checks for pinned source and Wikipedia metadata downloads."""
import contextlib
import hashlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_relations
import expand_eval_wikipedia_links as wikipedia


class DownloadRecoveryTests(unittest.TestCase):
    def test_relation_checksum_failure_is_removed_and_the_next_download_succeeds(self):
        good = b"pinned relation records\n"
        entry = {"source": "redfm", "path": "sample.jsonl", "url": "https://example.test/sample.jsonl",
                 "expected_bytes": len(good), "expected_sha256": hashlib.sha256(good).hexdigest()}
        for corrupt in (b"short", b"x" * len(good)):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "raw/redfm/sample.jsonl"
                path.parent.mkdir(parents=True)
                path.write_bytes(corrupt)
                partial = path.with_suffix(".jsonl.part")
                partial.write_bytes(b"stale")
                with self.assertRaises(ValueError):
                    download_relations.download(entry, root)
                self.assertFalse(path.exists())
                self.assertFalse(partial.exists())
                response = io.BytesIO(good)
                response.status = 200
                response.headers = {"Content-Length": str(len(good))}
                with mock.patch.object(download_relations.urllib.request, "urlopen", return_value=response), \
                     contextlib.redirect_stdout(io.StringIO()):
                    result = download_relations.download(entry, root)
                self.assertEqual(path.read_bytes(), good)
                self.assertEqual(result["sha256"], entry["expected_sha256"])

    def test_relation_response_length_failure_discards_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = io.BytesIO(b"truncated")
            response.status = 200
            response.headers = {"Content-Length": "100"}
            entry = {"source": "redfm", "path": "sample.jsonl", "url": "https://example.test/sample.jsonl"}
            with mock.patch.object(download_relations.urllib.request, "urlopen", return_value=response), \
                 self.assertRaises(ValueError):
                download_relations.download(entry, root)
            self.assertEqual(list((root / "raw/redfm").iterdir()), [])

    def test_wikipedia_checksum_failure_removes_cached_and_partial_files_then_recovers(self):
        good = b"pinned metadata\n"
        entry = {"url": "https://example.test/wiki.sql.gz", "bytes": len(good),
                 "publisher_sha1": hashlib.sha1(good).hexdigest()}
        for cached in (False, True):
            for corrupt in (b"short", b"x" * len(good)):
                with self.subTest(cached=cached, corrupt=corrupt), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    path = root / "wikipedia-metadata-dumps/wiki.sql.gz"
                    path.parent.mkdir()
                    partial = path.with_suffix(".gz.part")
                    partial.write_bytes(corrupt)
                    if cached:
                        path.write_bytes(corrupt)
                    with mock.patch.object(wikipedia.subprocess, "run"), self.assertRaises(ValueError):
                        wikipedia.download(entry, root)
                    self.assertFalse(path.exists())
                    self.assertFalse(partial.exists())

                    def fetch(*_args, **_kwargs):
                        partial.write_bytes(good)
                        return SimpleNamespace(returncode=0)

                    with mock.patch.object(wikipedia.subprocess, "run", side_effect=fetch), \
                         contextlib.redirect_stdout(io.StringIO()):
                        downloaded, record = wikipedia.download(entry, root)
                    self.assertEqual(downloaded.read_bytes(), good)
                    self.assertEqual(record["sha256"], hashlib.sha256(good).hexdigest())

    def test_completed_partial_downloads_are_verified_without_resuming_past_eof(self):
        good = b"pinned completed object\n"
        for metadata in (False, True):
            for contents in (good, b"x" * len(good)):
                with self.subTest(metadata=metadata, contents=contents), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    if metadata:
                        path = root / "wikipedia-metadata-dumps/wiki.sql.gz"
                        entry = {"url": "https://example.test/wiki.sql.gz", "bytes": len(good),
                                 "publisher_sha1": hashlib.sha1(good).hexdigest()}
                        downloader = wikipedia.download
                        network = mock.patch.object(wikipedia.subprocess, "run",
                                                    side_effect=AssertionError("resumed a complete object"))
                    else:
                        path = root / "raw/redfm/sample.jsonl"
                        entry = {"source": "redfm", "path": "sample.jsonl", "url": "https://example.test/sample.jsonl",
                                 "expected_bytes": len(good), "expected_sha256": hashlib.sha256(good).hexdigest()}
                        downloader = download_relations.download
                        network = mock.patch.object(download_relations.urllib.request, "urlopen",
                                                    side_effect=AssertionError("resumed a complete object"))
                    path.parent.mkdir(parents=True)
                    partial = path.with_suffix(path.suffix + ".part")
                    partial.write_bytes(contents)
                    with network, contextlib.redirect_stdout(io.StringIO()):
                        if contents == good:
                            downloader(entry, root)
                            self.assertEqual(path.read_bytes(), good)
                        else:
                            with self.assertRaises(ValueError):
                                downloader(entry, root)
                            self.assertFalse(path.exists())
                    self.assertFalse(partial.exists())


if __name__ == "__main__":
    unittest.main()
