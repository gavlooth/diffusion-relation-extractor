"""CPU regressions for EXP004 profiling options and native checkpoint selection."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase2_perf import (
    ROOT, artifact_directory, argument_parser, native_best_selection,
    native_extraction_protocol, trial_options, fresh_trial_environment,
    environment_databases, cuda_cache_root, trial_command,
)


def evaluation(f1):
    return {"phase": 2, "metrics": {"f1": f1, "selection_mode": "proposed_entities",
                                  "modes": {"provided_entities": {}, "proposed_entities": {}}}}


def best(f1, phase=2, mode="proposed_entities"):
    return {"best_f1": f1, "selection_phase": phase, "selection_mode": mode}


class NativeBestSelectionTest(unittest.TestCase):
    def test_first_native_evaluation_requires_best_even_at_zero_f1(self):
        result = native_best_selection(evaluation(0.0), None, best(0.0))
        self.assertTrue(result["new_best_expected"])
        self.assertTrue(result["correct"])
        self.assertFalse(native_best_selection(evaluation(0.0), None, None)["correct"])

    def test_inherited_best_does_not_require_a_new_bundle_without_improvement(self):
        for f1 in (0.0, 0.4, 0.5):
            with self.subTest(f1=f1):
                result = native_best_selection(evaluation(f1), 0.5, None)
                self.assertFalse(result["new_best_expected"])
                self.assertTrue(result["correct"])
                self.assertFalse(native_best_selection(evaluation(f1), 0.5, best(f1))["correct"])

    def test_improvement_requires_matching_native_best_metadata(self):
        self.assertTrue(native_best_selection(evaluation(0.6), 0.5, best(0.6))["correct"])
        for bundle in (None, best(0.5), best(0.6, phase=1), best(0.6, mode="provided_entities")):
            with self.subTest(bundle=bundle):
                self.assertFalse(native_best_selection(evaluation(0.6), 0.5, bundle)["correct"])

    def test_exp004_native_protocol_requires_both_current_modes_and_proposed_selection(self):
        self.assertTrue(native_extraction_protocol(evaluation(0.6)))
        for modes in ({"provided_entities": {}}, {"proposed_entities": {}},
                      {"provided_entities": {}, "proposed_entities": {}, "masked_pointer": {}}):
            row = evaluation(0.6)
            row["metrics"]["modes"] = modes
            self.assertFalse(native_extraction_protocol(row))
            self.assertFalse(native_best_selection(row, 0.5, best(0.6))["correct"])
        for mode in ("provided_entities", "masked_pointer"):
            row = evaluation(0.4)
            row["metrics"]["selection_mode"] = mode
            self.assertFalse(native_best_selection(row, 0.5, None)["correct"])


class Exp004ProfilingTest(unittest.TestCase):
    def arguments(self, *extra):
        return argument_parser().parse_args([
            "source-pointer", "--run", str(ROOT / "runs/exp/exp004-test"),
            "--options", str(ROOT / "runs/prod/exp004-test/options.json"),
            "--source-checkpoint", str(ROOT / "runs/exp/exp004-test/source"),
            *extra,
        ])

    def test_exp004_trial_imports_source_with_explicit_objective_and_lr_restart(self):
        args = self.arguments("--steps", "20")
        source = str(args.source_checkpoint.resolve())
        directory = artifact_directory(args.run, args.label, args.source_checkpoint)
        retired = {
            "phase2_restart", "experiment_learning_rate_continue", "masked_pointer_training",
            "span_loss_weight", "span_balance_exhaustive", "joint_span_scorer",
            "joint_span_warm_start", "bank_aware_adaptation", "proposal_max_spans",
            "proposal_min_confidence", "proposal_length_prior", "selection_proposal_max_spans",
            "adaptive_refinement", "constraints_enabled",
        }
        base = {key: True for key in retired}
        base.update(accumulation=8, workers=6, selection_mode="masked_pointer")
        original = dict(base)
        options = trial_options(base, args, directory)
        self.assertEqual(base, original)
        self.assertFalse(retired & options.keys())
        self.assertEqual(options["experiment_start"], {
            "checkpoint": source, "remaining_tokens": 42793971,
            "reason": "EXP004 profiling trial: source-pointer", "trial_steps": 20,
        })
        self.assertEqual(options["experiment_learning_rate_restart"],
                         {"peak_learning_rate": 0.0002, "warmup_tokens": 427940})
        self.assertEqual(options["source_queries"],
                         {"minimum": 64, "density_numerator": 10, "density_denominator": 29})
        self.assertEqual(options["encoder_learning_rate"], 0.00001)
        self.assertEqual(options["pointer_loss_weight"], 1.0)
        self.assertEqual(options["mention_boundary_loss_weight"], 1.0)
        self.assertEqual(options["selection_mode"], "proposed_entities")
        self.assertEqual(options["accumulation"], 1)
        self.assertEqual(options["workers"], 6)
        self.assertEqual(options["output"], str(directory))
        self.assertTrue(options["trial"])
        self.assertTrue(options["throughput_only"])

    def test_exp004_native_trial_uses_same_import_without_disabling_validation(self):
        args = self.arguments("--native-validation", "--remaining-tokens", "10000")
        options = trial_options({}, args, artifact_directory(args.run, args.label))
        self.assertFalse(options["throughput_only"])
        self.assertEqual(options["experiment_start"]["remaining_tokens"], 10000)
        self.assertEqual(options["phase2_consolidation_tokens"], 10000)
        self.assertTrue(native_best_selection(evaluation(0.0), None, best(0.0))["correct"])

    def test_exp004_trial_strips_retired_controls_but_preserves_active_guidance(self):
        args = self.arguments()
        directory = artifact_directory(args.run, args.label)
        active = {
            "energy_enabled": True, "energy_rerank_candidates": 4,
            "energy_step_guidance": True, "energy_lambda": 0.25,
            "constraint_specs": [], "max_component_slots": 22,
            "max_assignments": 128, "max_total_assignments": 512,
        }
        for retired_value in (False, True):
            base = {"adaptive_refinement": retired_value, "constraints_enabled": retired_value,
                    "guidance": {**active, "constraints_enabled": retired_value}}
            options = trial_options(base, args, directory)
            self.assertNotIn("adaptive_refinement", options)
            self.assertNotIn("constraints_enabled", options)
            self.assertEqual(options["guidance"], active)
            self.assertEqual(base["guidance"]["constraints_enabled"], retired_value)
            self.assertEqual(base["adaptive_refinement"], retired_value)
            self.assertIsNot(options["guidance"], base["guidance"])
        flags = {flag for action in argument_parser()._actions for flag in action.option_strings}
        self.assertNotIn("--guidance", flags)

    def test_exp004_output_paths_cannot_write_legacy_root_or_source(self):
        for run in (ROOT / "runs/prod", ROOT / "runs/prod/latest",
                    ROOT / "runs/prod/best", ROOT / "runs/prod/exp004-test",
                    ROOT / "runs/exp", ROOT / "models"):
            with self.subTest(run=run), self.assertRaises(ValueError):
                artifact_directory(run, "profile")
        run = ROOT / "runs/exp/exp004-test"
        for label in ("", ".", "..", "../latest", "nested/output", "/tmp/output"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                artifact_directory(run, label)
        for source in (run, run / "phase2-perf", run / "phase2-perf/profile/source"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                artifact_directory(run, "profile", source)
        self.assertEqual(artifact_directory(run, "profile", ROOT / "runs/prod/latest"),
                         run / "phase2-perf/profile")

    def test_exp004_profiler_has_no_legacy_service_or_restart_operations(self):
        parser = argument_parser()
        flags = {flag for action in parser._actions for flag in action.option_strings}
        self.assertTrue({"--run", "--options", "--source-checkpoint"} <= flags)
        self.assertFalse({"--select", "--validation-restart", "--operator-selected",
                          "--start", "--monitor", "--minutes"} & flags)

    def test_exp004_each_trial_uses_a_fresh_name_even_with_an_inherited_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            (root / "burn.toml").write_text("[fusion.beam_search]\nmax_blocks = 1\n")
            config = '[environment]\npath = { directory = "' + str(cache) + '" }\n'
            with patch("phase2_perf.ROOT", root), \
                 patch.dict("phase2_perf.os.environ", {"CUBECL_ENVIRONMENT": "shared-default"}), \
                 patch("phase2_perf.uuid.uuid4", side_effect=[UUID(int=1), UUID(int=2)]):
                first = fresh_trial_environment(config)
                second = fresh_trial_environment(config)
                self.assertNotEqual(first["name"], second["name"])
                for environment in (first, second):
                    self.assertRegex(environment["name"], r"^dre-exp004-perf-[0-9a-f]{32}$")
                    self.assertEqual(environment["inherited_name_replaced"], "shared-default")
                    self.assertEqual(environment["initial_databases"], [])
                    command = trial_command(root / "options.json", environment)
                    self.assertEqual(command[:2], ["env", "CUBECL_ENVIRONMENT=" + environment["name"]])
                    self.assertEqual(command[2], str(root / "target/release/prod_train"))
                    self.assertNotIn(".json", environment["name"])
                self.assertEqual(first["burn_config"]["contents"], "[fusion.beam_search]\nmax_blocks = 1\n")
                self.assertEqual(len(first["burn_config"]["sha256"]), 64)
                actual = cache / (first["name"] + "-dre-cuda-ieee-f32-v1.db")
                actual.write_bytes(b"fixture")
                observed = environment_databases(first)
                self.assertEqual(len(observed), 1)
                self.assertEqual(observed[0]["database"], str(actual))
                self.assertEqual(observed[0]["active_environment_name"], actual.stem)
                self.assertEqual(observed[0]["files"][0]["bytes"], 7)
                self.assertEqual(environment_databases(second), [])

    def test_exp004_existing_cache_cannot_be_relabelled_as_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = '[environment]\npath = { directory = "' + str(root) + '" }\n'
            with patch("phase2_perf.ROOT", root), patch("phase2_perf.uuid.uuid4", return_value=UUID(int=1)):
                first = fresh_trial_environment(config)
                (root / (first["name"] + "-dre-cuda-ieee-f32-v1.db")).write_bytes(b"fixture")
                with self.assertRaisesRegex(RuntimeError, "already has cache databases"):
                    fresh_trial_environment(config)

    def test_exp004_cache_provenance_respects_cubecl_location(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Cargo.toml").write_text("[workspace]\n")
            with patch("phase2_perf.ROOT", root):
                self.assertEqual(cuda_cache_root(""), root / "target/environment")
                self.assertEqual(cuda_cache_root('[environment]\npath = "local"\n'), root)
                self.assertEqual(cuda_cache_root('[environment]\npath = { directory = "custom-cache" }\n'),
                                 root / "custom-cache")
                with patch.dict("phase2_perf.os.environ", {"XDG_CACHE_HOME": str(root / "user-cache")}):
                    self.assertEqual(cuda_cache_root('[environment]\npath = "global"\n'),
                                     root / "user-cache/cubecl")


if __name__ == "__main__":
    unittest.main()
