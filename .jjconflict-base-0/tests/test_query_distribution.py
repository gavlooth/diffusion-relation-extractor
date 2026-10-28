"""CPU regression for query reports with a non-production query floor."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class QueryDistributionTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bun"), "requires Bun")
    def test_comparison_uses_the_input_query_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, summary, enriched = (root / name for name in ("input.json", "summary.json", "enriched.json"))
            source.write_text(json.dumps({
                "split": "train", "max_tokens": 40,
                "formula": {"floor": 5, "numerator": 1, "denominator": 5},
                "exact_joint_distribution": [
                    {"tokens": 10, "targets": 4, "positive_targets": 4, "documents": 2},
                    {"tokens": 40, "targets": 8, "positive_targets": 8, "documents": 1},
                ],
                "exceedances": [],
            }))
            script = Path(__file__).resolve().parents[1] / "scripts/query_distribution.ts"
            subprocess.run(["bun", str(script), str(source), str(summary), str(enriched)],
                           check=True, capture_output=True, text=True)
            selected = json.loads(summary.read_text())["selected"]
            self.assertEqual(selected["mean_queries"], 6)
            self.assertEqual(selected["total_query_tokens"], "420")
            self.assertEqual(selected["covered_documents"], 3)
            self.assertEqual(json.loads(enriched.read_text())["formula"]["total_query_tokens"], "420")


if __name__ == "__main__":
    unittest.main()
