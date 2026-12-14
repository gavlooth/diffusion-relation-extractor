"""The binding diffusion contract retains every property and pinned source."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DiffusionContractAndHygieneGuardsTest(unittest.TestCase):
    def test_soft_diffusion_contract_keeps_all_properties_and_sources(self):
        text = (ROOT / "docs/references/soft_diffusion.md").read_text()
        for prop in [f"**D{i} " for i in range(1, 12)]:
            self.assertIn(prop, text, f"missing diffusion contract property {prop} in soft_diffusion.md")
        for citation in (
            "arXiv:2510.17206v2",
            "8c3ec65872f6943ad366ffac877a0d6d8cffe29e",
            "arXiv:2610.25723v1",
            "0e493054",
        ):
            self.assertIn(citation, text, f"missing pinned paper/code reference {citation}")


if __name__ == "__main__":
    unittest.main()
