"""CPU fixtures for EXP004 timing summaries; no model or GPU execution."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp004_profile import summarize, union_seconds


class Exp004ProfileSummaryTest(unittest.TestCase):
    def summary(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "service.log"
            path.write_text("non-JSON launcher output\n" + "\n".join(json.dumps(row) for row in rows))
            return summarize(path)

    def region(self, name, first, seconds, *, scope="root", identity=0, **context):
        return {"kind": "exp004_profile", "scope": scope, "id": identity,
                "name": name, "unix_start": first, "total_seconds": seconds,
                "host_seconds": seconds, "resolve_seconds": 0.0, "gpu_wait_seconds": 0.0,
                "context": context}

    def test_exp004_nested_exclusive_time_does_not_double_count_grandchildren(self):
        rows = [self.region("update", 0, 10), self.region("document", 1, 6, identity=1),
                self.region("pointer", 2, 3, scope="core", identity=1),
                self.region("field", 3, 1, scope="core", identity=2)]
        result = self.summary(rows)
        exclusive = {row["name"]: row["exclusive_total_seconds"] for row in result["regions"]}
        self.assertEqual(exclusive, {"update": 4.0, "document": 3.0, "pointer": 2.0, "field": 1.0})
        self.assertEqual(sum(exclusive.values()), 10.0)

    def test_exp004_equal_starts_keep_outer_scope_first(self):
        result = self.summary([self.region("inner", 1, 2), self.region("outer", 1, 5)])
        exclusive = {row["name"]: row["exclusive_total_seconds"] for row in result["regions"]}
        self.assertEqual(exclusive, {"inner": 2.0, "outer": 3.0})

    def test_exp004_first_and_repeated_shapes_are_not_called_compile_measurements(self):
        rows = [self.region("document", first, seconds, identity=index,
                            document=index, tokens=512, queries=177, rows=1, mode="proposed_entities")
                for index, (first, seconds) in enumerate(((0, 10), (20, 2), (30, 4)))]
        result = self.summary(rows)
        shape = result["shapes"][0]
        self.assertEqual(shape["first_observed_seconds"], 10)
        self.assertEqual(shape["repeat_mean_seconds"], 3)
        self.assertEqual(shape["calls"], 3)
        self.assertEqual([row["seconds"] for row in result["documents"]], [10, 4, 2])
        self.assertIn("do not isolate compilation", result["timing_semantics"])

    def test_exp004_pending_scopes_and_matching_transfers_survive_interruption(self):
        rows = [{"kind": "exp004_profile_begin", "scope": scope, "id": 1,
                 "name": "still-running", "unix_start": first}
                for scope, first in (("root", 1), ("core", 2))]
        rows += [self.region("complete", 2, 1, scope="core", identity=1),
                 {"kind": "exp004_matching_transfers", "device_to_host_copies": 37}]
        result = self.summary(rows)
        self.assertEqual(len(result["unfinished_regions"]), 1)
        self.assertEqual(result["unfinished_regions"][0]["scope"], "root")
        self.assertEqual(result["matching_transfer_records"][0]["device_to_host_copies"], 37)

    def test_exp004_union_handles_overlapping_intervals(self):
        self.assertEqual(union_seconds([(1, 3), (2, 4), (6, 8)]), 5.0)
        self.assertEqual(union_seconds([]), 0.0)

    def test_exp004_actual_autodiff_records_are_separate_from_region_or_handle_counts(self):
        rows = [
            {"kind": "exp004_autodiff_begin", "root_node": 10, "unix_start": 1},
            {"kind": "exp004_autodiff_backward", "root_node": 10, "unix_start": 1,
             "reachable_backward_steps": 40, "reachable_parent_edges": 55,
             "registered_steps_before_backward": 50},
            {"kind": "exp004_autodiff_begin", "root_node": 20, "unix_start": 5},
        ]
        result = self.summary(rows)
        self.assertEqual(result["completed_regions"], 0)
        self.assertEqual(result["autodiff_backward_records"][0]["reachable_backward_steps"], 40)
        self.assertEqual(result["unfinished_autodiff"][0]["root_node"], 20)

    def test_exp004_core_batch_axes_and_source_document_lengths_remain_distinct(self):
        rows = [self.region("pointer", 1, 2, scope="core", tokens=512, queries=64),
                self.region("pointer", 4, 3, scope="core", tokens=512, queries=64)]
        rows[0]["shape"] = [2, 64, 512]
        rows[1]["shape"] = [12, 64, 512]
        result = self.summary(rows)
        self.assertEqual(len(result["shapes"]), 2)
        self.assertEqual({tuple(row["shape"]["input_shape"]) for row in result["shapes"]},
                         {(2, 64, 512), (12, 64, 512)})
        views = [self.region("document", 1, 2, tokens=512, source_tokens=80, queries=64),
                 self.region("document", 4, 3, tokens=512, source_tokens=100, queries=64)]
        result = self.summary(views)
        self.assertEqual(len(result["shapes"]), 2)
        self.assertEqual({row["shape"]["source_tokens"] for row in result["shapes"]}, {80, 100})
        encoders = [self.region("encoder_forward", 1, 2, rows=16, tokens=512,
                                documents=17, document_capacity=32),
                    self.region("encoder_forward", 4, 3, rows=16, tokens=512,
                                documents=19, document_capacity=32)]
        result = self.summary(encoders)
        self.assertEqual(len(result["shapes"]), 2)
        self.assertEqual({row["shape"]["documents"] for row in result["shapes"]}, {17, 19})
        self.assertEqual({row["shape"]["document_capacity"] for row in result["shapes"]}, {32})

    def test_exp004_unrecorded_registration_counts_are_unknown_not_zero(self):
        row = self.region("encoder_forward", 1, 2)
        result = self.summary([row])
        self.assertIsNone(result["regions"][0]["autodiff_registration_calls"])
        row.update(autodiff_registration_calls=7, autodiff_new_step_insertions=6)
        result = self.summary([row])
        self.assertEqual(result["regions"][0]["autodiff_registration_calls"], 7)
        self.assertEqual(result["regions"][0]["autodiff_new_step_insertions"], 6)


if __name__ == "__main__":
    unittest.main()
