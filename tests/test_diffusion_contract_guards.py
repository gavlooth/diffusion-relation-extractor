"""Repository-level guards against dead code and non-diffusion regressions.

Enforces invariants from AGENTS.md and docs/references/soft_diffusion.md (D1-D10)
so obsolete migration code cannot creep back in and the head cannot silently
regress to non-diffusion mechanisms (separate final MLP scorers, signed evidence
MLPs, or silently dropped documents).
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "rust"


def rust_source_files():
    roots = [RUST / "src"] + sorted((RUST / "crates").glob("*/src"))
    return sorted(p for root in roots for p in root.rglob("*.rs"))


class DiffusionContractAndHygieneGuardsTest(unittest.TestCase):
    def test_no_orphaned_rust_source_files(self):
        files = rust_source_files()
        corpus = "\n".join(p.read_text(errors="ignore") for p in files)
        orphans = []
        for path in files:
            rel = path.relative_to(RUST).as_posix()
            if path.name in ("lib.rs", "main.rs", "mod.rs") or rel.startswith("src/bin/") or "/src/bin/" in rel:
                continue
            pattern = rf"\bmod\s+{re.escape(path.stem)}\b|\"{re.escape(path.name)}\""
            if not re.search(pattern, corpus):
                orphans.append(rel)
        self.assertEqual(orphans, [], f"orphaned Rust files not wired into module tree: {orphans}")

    def test_retired_dead_code_stays_deleted(self):
        retired = [
            "rust/crates/dre-encoder/src/growth.rs",
            "rust/crates/dre-relations/src/gpu_scorer_replay.rs",
            "rust/crates/dre-relations/src/gpu_pool.rs",
            "scripts/prod_service.py",
            "scripts/prod_autoresume.py",
            "rust/src/bin/migrate_conditional_spans.rs",
            "rust/src/bin/gpu_probe.rs",
            "rust/src/bin/compare_modes.rs",
            "tests/test_exp004_profile.py",
            "tests/test_prod_gpu_guards.py",
        ]
        present = [rel for rel in retired if (ROOT / rel).exists()]
        self.assertEqual(present, [], f"retired dead files re-introduced: {present}")

    def test_soft_diffusion_contract_keeps_all_properties_and_sources(self):
        text = (ROOT / "docs/references/soft_diffusion.md").read_text()
        for prop in [f"**D{i} " for i in range(1, 11)]:
            self.assertIn(prop, text, f"missing diffusion contract property {prop} in soft_diffusion.md")
        for citation in (
            "arXiv:2510.17206v2",
            "8c3ec65872f6943ad366ffac877a0d6d8cffe29e",
            "arXiv:2610.25723v1",
            "0e493054",
        ):
            self.assertIn(citation, text, f"missing pinned paper/code reference {citation}")

    def test_no_non_diffusion_scorer_or_signed_evidence_mlp(self):
        # Permanent D8/D2/D3 guard: zero files may contain a separate learned final scorer
        # or signed EvidenceStrength MLP.
        banned = re.compile(r"\b(scoring_output|GpuScorerReplay|EvidenceStrength)\b")
        offenders = {}
        for path in rust_source_files():
            rel = path.relative_to(ROOT).as_posix()
            matches = sorted(set(banned.findall(path.read_text(errors="ignore"))))
            if matches:
                offenders[rel] = matches
        self.assertEqual(
            offenders,
            {},
            f"non-diffusion scorer/evidence symbols found: {offenders}",
        )

    def test_joint_run_stops_on_oom_or_dropped_documents(self):
        text = (ROOT / "scripts/joint_run.ts").read_text()
        self.assertIn("ALLOCATION_FAILURE_EXIT = 70", text)
        self.assertIn("piece_oom_or_dropped_document", text)
        self.assertIn("allocation-recovery.json", text)

    def test_graph_attention_guards_zero_edge_division(self):
        text = (RUST / "crates/dre-relations/src/graph_attention.rs").read_text()
        self.assertGreaterEqual(
            text.count("> 0.0_f32"),
            3,
            "graph_attention forward/backward kernels must guard against zero-edge division",
        )

    def test_local_attention_rope_has_no_per_call_host_upload(self):
        text = (RUST / "crates/dre-attention/src/layer.rs").read_text()
        fn_start = text.index("fn rotate_document_sources")
        fn_body = text[fn_start : text.index("\n#[cfg(test)]", fn_start)]
        self.assertNotIn("from_floats", fn_body, "rotate_document_sources must stay device-only")

    def test_count_head_guards_empty_batch_and_permuted_slots(self):
        text = (RUST / "crates/dre-relations/src/triplet_head.rs").read_text()
        self.assertIn("if inputs.is_empty() { return Tensor::zeros([0,0],device); }", text)
        self.assertNotIn("count law reads a document's slots as one contiguous run", text)

    def test_field_query_mlp_preserves_unaveraged_endpoints(self):
        text = (RUST / "crates/dre-relations/src/triplet_head.rs").read_text()
        self.assertIn("field_query_in:LinearConfig::new(5*h+10,2*h)", text)
        self.assertNotIn("subject_field", text)
        self.assertNotIn("object_field", text)

    def test_relays_final_mixer_and_softplus_soft_evidence(self):
        text = (RUST / "crates/dre-relations/src/triplet_head.rs").read_text()
        self.assertIn("pub relay_readout:Linear", text)
        self.assertIn("pub graph_final:GraphMixer", text)
        self.assertIn("softplus(raw,1.0)", text)
        self.assertNotIn("SOFT_EVIDENCE_CAP", text)

    def test_pointer_head_has_start_conditioned_end_mlps(self):
        text = (RUST / "crates/dre-relations/src/pointer.rs").read_text()
        self.assertIn("LinearConfig::new(2 * hidden + 1, 2 * hidden)", text)
        self.assertIn("effective_subject_start", text)
        self.assertIn("effective_object_start", text)

    def test_anti_collapse_slot_contrast_and_per_head_graph_gates(self):
        graph = (RUST / "crates/dre-relations/src/graph.rs").read_text()
        head = (RUST / "crates/dre-relations/src/triplet_head.rs").read_text()
        self.assertIn("pub gate: Linear", graph)
        self.assertNotIn("forward_with_interaction", graph)
        self.assertIn("pub slot_contrast:Linear", head)
        self.assertNotIn("graph_interaction", head)

    def test_count_head_uses_learned_attention_pooling_and_value_mlp(self):
        head = (RUST / "crates/dre-relations/src/triplet_head.rs").read_text()
        self.assertIn("pub count_doc_pool:Linear", head)
        self.assertIn("pub count_slot_pool:Linear", head)
        self.assertIn("pub count_value_in:Linear", head)
        self.assertIn("pub count_value_out:Linear", head)
        self.assertIn("pub const COUNT_POOLED_WIDTH:usize=256;", head)
        self.assertNotIn("COUNT_BASIS", head)

    def test_banded_span_prior_and_learned_relation_definition_pooling(self):
        prior = (RUST / "crates/dre-relations/src/span_prior.rs").read_text()
        head = (RUST / "crates/dre-relations/src/triplet_head.rs").read_text()
        model = (RUST / "src/model.rs").read_text()
        self.assertIn("pub fn banded_scores(", prior)
        self.assertIn("pub span_pair_strength:Param<Tensor<1>>", head)
        self.assertIn("pub relation_definition_pool:Linear", model)
        self.assertIn("pub relation_definition_norm:RmsNorm", model)
        self.assertNotIn("pooled/rms*0.02", model)


if __name__ == "__main__":
    unittest.main()
