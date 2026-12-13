"""The report writer on a hand-made extraction, the cohort reader, and the recorded Rust run of three documents."""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dre.data.record import record_sha256
from dre.extract.ontology import Ontology
from dre.extract.readout import SolverLimits, gold_call, new_step
from dre.extract.run import (_json_value, diffusion_report, evaluate_document, load_cohort, load_overlays, main, mode_report,
                             omit_gold_likelihood, readout_projector)


def _record(identity="tiny"):
    text = "Ann met Bob in Rome."
    span = lambda start, end: dict(start=start, end=end, text=text[start:end])
    relation = lambda subject, object_, label: dict(subject=subject, object=object_, label=label, evidence=[],
                                                    evidence_granularity=None, metadata=None)
    return dict(id=identity, text=text, entities=[
        dict(id=0, mentions=[span(0, 3)], entity_type="PER", source_id=None),
        dict(id=1, mentions=[span(8, 11)], entity_type="PER", source_id=None),
        dict(id=2, mentions=[span(15, 19)], entity_type="LOC", source_id=None)],
        relations=[relation(0, 2, "redocred:P27"), relation(1, 2, "redocred:P27")],
        language="en", source="redocred", split="validation", licence="test", annotation_quality="human",
        text_origin="test", source_id=None, source_title=None, converter_version="test")


def _extraction(record, ontology):
    """Trajectory 0: Ann-Rome at call 1, then also Bob-Rome; trajectory 1: nothing at call 1, then Ann-Rome and a wrong fact."""
    p27, p17 = (ontology.relation_index("redocred", f"redocred:{name}") for name in ("P27", "P17"))
    none = len(record["text"]) + 1
    empty = [ontology.no_relation, none, none, none, none]
    step = lambda call, drawn, scores, opened: SimpleNamespace(
        call=call, level=1 / call, drawn=drawn, scores=scores, n_hat=len(drawn) - opened,
        decision=SimpleNamespace(expected_missing=float(opened), expected_f1=1., tail_cut=opened, openings=opened, next_level=.5 / call),
        births=SimpleNamespace(first_newborn_id=len(drawn) - opened, newborn_count=opened, next_level=.5 / call, last=opened == 0),
        committed=0, accepted_revisions=0)
    a = [step(1, [[p27, 0, 3, 15, 19]], [.9], 1), step(2, [[p27, 0, 3, 15, 19], [p27, 8, 11, 15, 19]], [.9, .6], 1),
         step(3, [[p27, 0, 3, 15, 19], [p27, 8, 11, 15, 19]], [.9, .6], 0)]
    b = [step(1, [empty], [.5], 1), step(2, [[p27, 0, 3, 15, 19], [p17, 15, 19, 0, 3]], [.8, .5], 1)]
    return SimpleNamespace(record=record, boundaries=list(range(len(record["text"]) + 1)), seconds=2.0, trajectories=[
        SimpleNamespace(first=a[0], last=a[-1], steps=a, exit="natural_stop", capacity_reached=False),
        SimpleNamespace(first=b[0], last=b[-1], steps=b, exit="call_cap", capacity_reached=True)])


def _target(fact, fixed_slot, rematched_slot, fixed_log_p, rematched_log_p):
    return dict(fact=fact, fixed_slot=fixed_slot, rematched_slot=rematched_slot,
                fixed_log_p=fixed_log_p, rematched_log_p=rematched_log_p)


def _measured(step, anchor):
    """Only the fact with a first-call slot remains in both likelihood measurements."""
    log_p = -1. if step.call == 1 else -.25
    return [_target((0, 2, 1), 0, 0, log_p, log_p)]


def _project(extraction, ontology):
    return readout_projector(extraction.record, extraction.boundaries, ontology, SolverLimits(4, 16, 16),
                             "proposed_entities", lambda spans: (lambda subset: list(subset)))


def test_report_of_a_hand_made_extraction_has_first_and_last_call_side_by_side():
    ontology, record = Ontology(), _record()
    complete = [(0, 2, "redocred:P27"), (1, 2, "redocred:P27")]
    extraction = _extraction(record, ontology)
    project = _project(extraction, ontology)
    first_projection = project([t.first for t in extraction.trajectories])
    terminal_projection = project([t.last for t in extraction.trajectories])
    document, tuples, loss = evaluate_document(
        extraction, ontology, complete, "proposed_entities", lambda steps: pytest.fail("admitted readout was repeated"),
        _measured, tokens=6, completed=dict(first=first_projection, settled=terminal_projection, last=terminal_projection))
    assert document["seconds"] == extraction.seconds
    # Last call: Ann-Rome in both trajectories (.9, .8), Bob-Rome in one (.6), the wrong fact in one (.5); every
    # trajectory holds two facts, so E[F1] of the two best is 2 (.85 + .3) / (2 + 2). First call: one trajectory holds
    # the fact (.9), one is empty: E[F1] of answering it is 2 (.45) / 2 < P(empty) = .5, so the answer is empty.
    first, last = document["diffusion"]["steps"]
    assert (first["step"], first["counts"], first["expected_f1_sum"]) == (1, [0, 0, 2], pytest.approx(.5))
    assert (last["step"], last["counts"], last["expected_f1_sum"]) == (3, [2, 0, 0], pytest.approx(.575))
    assert (last["slots"], last["drawn_facts"], last["pooled_drawn_facts"], last["pooled_facts"]) == (2, 2, 4, 3)
    counts = document["counts"]
    assert (counts["tp"], counts["fp"], counts["fn_"], counts["query_slots"], counts["tokens"]) == (2, 0, 0, 2, 6)
    assert [(t["subject"]["start_byte"], t["predicate_id"], t["object"]["end_byte"]) for t in tuples] == \
        [(0, "redocred:P27", 19), (8, "redocred:P27", 19)]
    diffusion = document["diffusion"]
    assert (diffusion["termination"], diffusion["calls"], diffusion["opening_calls"]) == ("call_cap", 3, 4)
    # Trajectory zero opened its last slot at call 2: the growth-free pair starts at call 3.
    assert [row["step"] for row in diffusion["settled_steps"]] == [3, 3]
    assert [row["labelled_facts"] for row in diffusion["settled_steps"]] == [1, 1]
    # Labelled facts' log-probability: at the first call's slot for the fixed number, of trajectory zero.
    assert (first["labelled_log_p_sum"], first["labelled_facts"], last["labelled_log_p_sum"], last["labelled_facts"]) == (-1., 1, -.25, 1)
    assert (last["rematched_log_p_sum"], last["rematched_assigned"], last["gold_call"]) == (-.25, 1, 3)
    trajectories = diffusion["trajectories"]
    assert [(t["last"]["right"], t["last"]["wrong"], t["last"]["missed"]) for t in trajectories] == [(2, 0, 0), (1, 1, 1)]
    assert [t["first"]["right"] for t in trajectories] == [1, 0] and trajectories[1]["last"]["call"] == 2
    assert loss["stages"]["output"] == loss["stages"]["gold"] == 2

    twin = dict(document, id="twin", record_sha256="0" * 64, counts=dict(counts, tp=0, fp=8, fn_=2))
    report = mode_report([document, twin], [loss], 100, 1, wall=4.0)
    # Facts are summed over documents: 2 right, 8 wrong, 2 missed; not the mean of F1 = 1 and F1 = 0.
    assert report["overall"]["metrics"]["f1"]["value"] == pytest.approx(4 / 14)
    assert report["overall"]["canonical_document_clusters"] == 2
    pair = report["overall"]["diffusion"]["paired_first_last"]
    assert (pair["first"]["f1"], pair["terminal"]["f1"]) == (0., 1.)
    assert pair["differences"]["f1"]["last_minus_first"] == 1. and pair["differences"]["f1"]["ci95"] == [1., 1.]
    assert pair["differences"]["fixed_target_gold_log_p"]["last_minus_first"] == pytest.approx(.75)
    assert report["overall"]["diffusion"]["paired_settled_terminal"]["settled"]["f1"] == 1.
    table = report["overall"]["diffusion"]["trajectories"]["last"]
    assert [row["f1"] for row in table["trajectories"]] == [1., .5] and table["f1_mean"] == .75
    assert table["rematched_gold_log_p"] == pytest.approx(-.25)
    json.dumps(_json_value(report), allow_nan=False)
    omit_gold_likelihood(report)
    text = json.dumps(_json_value(report))
    assert "labelled_log_p_sum" not in text and "fixed_target_gold_log_p" not in text and '"f1"' in text


def test_settled_pair_uses_settled_gold_placement_not_first_or_new_terminal_targets():
    ontology, record = Ontology(), _record()
    extraction = _extraction(record, ontology)
    zero = extraction.trajectories[0]
    zero.last = SimpleNamespace(**(vars(zero.last) | {"call": 4}))
    zero.steps.append(zero.last)

    ann, bob = (0, 2, 1), (1, 2, 1)

    def measure(step, anchor):
        placements = {1: {ann: 0}, 2: {ann: 0}, 3: {ann: 1, bob: 0}, 4: {ann: 0, bob: 1}}
        slots = placements[step.call]
        fixed = slots if anchor is None else {target["fact"]: target["fixed_slot"] for target in anchor}
        return [_target(fact, slot, slots[fact], -step.call, -step.call / 2) for fact, slot in fixed.items()]

    document, _, _ = evaluate_document(extraction, ontology, None, "proposed_entities",
                                       _project(extraction, ontology), measure, tokens=6)
    first, terminal = document["diffusion"]["steps"]
    settled, end = document["diffusion"]["settled_steps"]
    assert (first["labelled_facts"], terminal["labelled_facts"]) == (1, 1)
    assert (settled["gold_call"], end["gold_call"]) == (3, 4)
    assert (settled["labelled_facts"], end["labelled_facts"], end["rematched_moved_targets"]) == (2, 2, 2)
    assert (settled["labelled_log_p_sum"], end["labelled_log_p_sum"], end["rematched_log_p_sum"]) == (-6., -8., -4.)
    assert [[target["fact"] for target in row["gold_likelihood_targets"]] for row in (first, terminal, settled, end)] == [
        [ann], [ann], [ann, bob], [ann, bob]]
    overall = mode_report([document], [], 100, 1, wall=4.)["overall"]["diffusion"]
    for pair, start, count in (("paired_first_last", "first", 1), ("paired_settled_terminal", "settled", 2)):
        endpoints = overall[pair]
        assert all(endpoints[side]["paired_fixed_targets"] == endpoints[side]["paired_rematched_targets"] == count
                   for side in (start, "terminal"))


def test_paired_likelihood_resamples_only_shared_events_and_keeps_loss_counts():
    ann, bob = (0, 2, 1), (1, 2, 1)

    def document(identity, first, last):
        steps = [new_step(call) for call in (1, 2)]
        for row, targets in zip(steps, (first, last), strict=True):
            row.update(gold_call(targets, row["step"]))
            row.update(documents=1, counts=[1, 0, 1], reference_targets=2)
        return dict(id=identity, record_sha256=identity, source="redocred", steps=steps, settled_steps=steps,
                    missed_without_readout=None, exhaustive=False, trusted_count=None, calls=2, opening_calls=1, single_opening_calls=1,
                    trajectories=[])

    one = document("one", [_target(ann, 0, 0, -1., -1.), _target(bob, 1, 1, -6., -6.)],
                   [_target(ann, 0, 2, -2., -2.), _target(bob, 1, None, None, None)])
    two = document("two", [_target(ann, 0, 0, -7., -7.)], [_target(ann, 0, 0, -3., -3.)])
    report = diffusion_report([one, two], 100, 1)
    for name, anchor in (("paired_first_last", "first"), ("paired_settled_terminal", "settled")):
        pair = report[name]
        assert pair[anchor]["counts"]["rematched_assigned"] == 3
        assert pair["terminal"]["counts"]["fixed_missing_targets"] == pair["terminal"]["counts"]["rematched_missing_targets"] == 1
        assert pair["terminal"]["counts"]["rematched_moved_targets"] == 1
        assert pair[anchor]["paired_fixed_targets"] == pair["terminal"]["paired_rematched_targets"] == 2
        for metric in ("fixed_target_gold_log_p", "rematched_gold_log_p"):
            assert [pair[side][metric] for side in (anchor, "terminal")] == [-4., -2.5]
            assert pair["differences"][metric] == dict(last_minus_first=1.5, ci95=[-1., 4.], bootstrap_samples=100)
    zero_probability = gold_call([_target(ann, 0, None, -float("inf"), None)], 2)
    assert zero_probability["fixed_zero_probability_targets"] == 1 and zero_probability["fixed_missing_targets"] == 0
    assert zero_probability["rematched_missing_targets"] == 1 and zero_probability["rematched_moved_targets"] == 0

    unavailable = document("unavailable", [_target(ann, 0, 0, -9., -9.)], None)
    mixed = diffusion_report([two, unavailable], 100, 1)["paired_first_last"]
    assert mixed["first"]["fixed_target_gold_log_p"] == -7.
    assert mixed["terminal"]["fixed_target_gold_log_p"] == -3.
    assert mixed["terminal"]["counts"]["gold_likelihood_unavailable_documents"] == 1
    assert mixed["first"]["counts"]["labelled_facts"] == 2 and mixed["first"]["paired_fixed_targets"] == 1

    zero = document("zero", [_target(ann, 0, 0, -1., -1.)], [_target(ann, 0, None, -float("inf"), None)])
    zero_report = diffusion_report([zero, two], 100, 1)["paired_first_last"]
    for metric in ("fixed_target_gold_log_p", "rematched_gold_log_p"):
        assert zero_report["first"][metric] is not None
    assert zero_report["terminal"]["fixed_target_gold_log_p"] is zero_report["terminal"]["fixed_target_gold_log_p_ci95"] is None
    assert zero_report["differences"]["fixed_target_gold_log_p"] is None
    assert zero_report["differences"]["rematched_gold_log_p"]["last_minus_first"] == 4.
    encoded = json.loads(json.dumps(_json_value([one, zero, zero_report]), allow_nan=False))
    missing = encoded[0]["steps"][1]["gold_likelihood_targets"][1]
    zero_mass = encoded[1]["steps"][1]["gold_likelihood_targets"][0]
    assert missing["fixed_log_p"] is zero_mass["fixed_log_p"] is None
    assert not missing["fixed_slot_available"] and zero_mass["fixed_slot_available"]

    two["steps"][1]["gold_likelihood_targets"] = [_target(bob, 0, 0, -3., -3.)]
    with pytest.raises(ValueError, match="different anchor facts"):
        diffusion_report([one, two], 100, 1)


def test_cohort_reader_keeps_the_order_and_refuses_changed_bytes(tmp_path):
    records = [_record("one"), _record("two"), _record("three")]
    lines = [json.dumps(record).encode() for record in records]
    source = tmp_path / "validation.jsonl"
    source.write_bytes(b"\n".join(lines) + b"\n")
    row = lambda i: dict(source="redocred", language="en", id=records[i]["id"], partition="report",
                         line_sha256=hashlib.sha256(lines[i]).hexdigest())
    manifest = dict(format="diffusion-step0-cohort-v1", source_file=str(source),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), records=[row(2), row(0)])
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps(manifest))
    found, found_lines, report = load_cohort(cohort, 2)
    assert [record["id"] for record in found] == ["three", "one"] and found_lines == [lines[2], lines[0]]
    assert [entry["record_sha256"] for entry in report["records"]] == [record_sha256(records[2]), record_sha256(records[0])]
    assert report["record_rows"] == 2 and report["manifest"] == manifest
    with pytest.raises(ValueError, match="record count"):
        load_cohort(cohort, 3)
    manifest["records"][0]["line_sha256"] = "0" * 64
    cohort.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="record changed: three"):
        load_cohort(cohort)
    source.write_bytes(b"\n".join(lines) + b"\n\n")
    with pytest.raises(ValueError, match="source bytes changed"):
        load_cohort(cohort)


@pytest.mark.parametrize("from_checkpoint", [True, False])
def test_extraction_rejects_another_valid_tokenizer_with_the_same_vocab(tmp_path, from_checkpoint):
    import sentencepiece
    from dre.data.tokenizer import Tokenizer

    original = Path(__file__).resolve().parents[1] / "data/fixtures/fixture_unigram_4099.json"
    spec = json.loads(original.read_text())
    model = original.with_name(spec["model_file"]).read_bytes()
    # Merge a new NormalizerSpec.add_dummy_prefix setting into the model, leaving the vocabulary intact.
    changed = model + b"\x1a\x02\x18\x01"
    processors = [sentencepiece.SentencePieceProcessor(model_proto=data) for data in (model, changed)]
    assert processors[0].encode("Anna") != processors[1].encode("Anna")
    alternate = tmp_path / "tokenizer.json"
    alternate.write_text(json.dumps(dict(spec, model_sha256=hashlib.sha256(changed).hexdigest())))
    (tmp_path / spec["model_file"]).write_bytes(changed)
    assert Tokenizer(alternate).vocab_size == Tokenizer(original).vocab_size
    config = {"text": {"tokenizer_model_sha256": spec["model_sha256"], "vocab_size": spec["vocab_size"]}}
    if from_checkpoint:
        checkpoint = tmp_path / "latest.pt"
        torch.save({"config": config}, checkpoint)
        bundle = ["--checkpoint", str(checkpoint)]
    else:
        (tmp_path / "config.json").write_text(json.dumps(config))
        bundle = ["--bundle", str(tmp_path)]
    with pytest.raises(ValueError, match="tokenizer model sha256 differs"):
        main([*bundle, "--tokenizer", str(alternate), "--device", "cpu", "--output", str(tmp_path / "report.json"),
              "--cohort", str(tmp_path / "unused.json"), "--max-slots", "1", "--max-calls", "1"])


SCRATCH = Path.home() / "dre-scratch"
REFERENCE = SCRATCH / "reference/12400/cases/extraction"
SNAPSHOT = SCRATCH / "experiments/slot-born-v28-h172/snapshots/12400"
COHORT = SCRATCH / "experiments/H169-keep-labels-that-do-not-depend-on-the-keep-decision/test-1/cohort-3.json"
TRUSTED = SCRATCH / "experiments/slot-born-v25-h162/src/data/h070-trusted-facts.json"
TRUSTED_SHA256 = "bcc324d34ac1aa13009ad79e97940f384df32d84b876b7c7e837603918414bf1"
#: Fields of the Rust report that this program does not fill, as patterns of their paths.
NOT_FILLED = re.compile("|".join((
    # Encoder attention was replaced by Grassmann in the Python model.
    r"local_attention_(policy|radius)",
    # The Rust evaluator's per-call instrumentation: count law, soft masks, commit counters, timings.
    r".*/refinement/(candidate_selection|decision|fact_probability|semantics|steps\[\]/.*)",
    r".*/pressure(\[\])?/.*",
    r".*/proposed_selected_candidate_diagnostics/.*",
    # Relaxed span matching.
    r".*/(boundary_variants|missed_spans\[\]|diagnostics)/.*",
    # Per labelled fact: its slot, log-probability and reveal curve.
    r".*/loss_stages/documents\[\]/gold_likelihood(/.*)?",
    # Not ported at all: the placement by cost.
    r".*/differences/cost_matched_gold_log_p/.*",
    # A recording holds no circuit call, so no log-probability of the labelled facts.
    r".*/differences/(fixed_target|rematched)_gold_log_p/.*",
    r".*/loss_stages/fixed_target_gold_log_p/(first|last)_call/by_source/.*",
)))


def _paths(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield prefix + key
            yield from _paths(item, prefix + key + "/")
    elif isinstance(value, list):
        for item in value:
            yield from _paths(item, prefix[:-1] + "[]/")


@pytest.mark.skipif(not REFERENCE.is_dir(), reason="the recorded Rust run is kept on the training machine")
def test_recorded_run_of_three_documents_scores_23_right_35_wrong(tmp_path):
    output = tmp_path / "recorded.json"
    main(["--bundle", str(SNAPSHOT), "--output", str(output), "--cohort", str(COHORT), "--recorded-input", str(REFERENCE),
          "--split", "validation", "--documents", "3", "--max-slots", "256", "--max-calls", "320", "--max-padded-tokens", "8192",
          "--threads", "1", "--modes", "proposed", "--gold-likelihood", "on",
          "--trusted-inventory", str(TRUSTED), "--trusted-inventory-sha256", TRUSTED_SHA256])
    report = json.loads(output.read_text())
    rust = json.loads((REFERENCE / "summary.json").read_text())
    mode, rust_mode = report["modes"]["proposed_entities"], rust["modes"]["proposed_entities"]
    # The recorded answer against the labels: every count of the Rust evaluator.
    assert (mode["overall"]["counts"]["tp"], mode["overall"]["counts"]["fp"], mode["overall"]["counts"]["fn_"]) == (23, 35, 63)
    for ours, theirs in zip(mode["documents"], rust_mode["documents"], strict=True):
        assert ours["id"] == theirs["id"] and ours["record_sha256"] == theirs["record_sha256"]
        assert {**ours["counts"], "tokens": theirs["counts"]["tokens"]} == theirs["counts"]
        # Draws of the recording: calls, slots, count decisions and the growth-free call are the recorded ones.
        for mine, recorded in zip(ours["refinement"]["steps"], theirs["refinement"]["steps"], strict=True):
            assert mine["step"] == recorded["step"]
            for a, b in zip(mine["pressure"], recorded["pressure"], strict=True):
                assert {name: a[name] for name in a if name in b} == {name: b[name] for name in a if name in b}
                assert {"trajectory", "expected_missing", "openings", "executed_openings", "existing_slots"} <= a.keys() & b.keys()
        ours, theirs = ours["diffusion"], theirs["diffusion"]
        for name in ("calls", "termination", "opening_calls", "single_opening_calls", "trusted_count", "exhaustive"):
            assert ours[name] == theirs[name], name
        assert [step["step"] for step in ours["steps"]] == [step["step"] for step in theirs["steps"]]
        assert [step["step"] for step in ours["settled_steps"]] == [step["step"] for step in theirs["settled_steps"]]
        for name in ("slots", "drawn_facts", "pooled_drawn_facts", "reference_targets"):
            assert [step[name] for step in ours["steps"]] == [step[name] for step in theirs["steps"]], name
    assert all(report["recorded_replay"]["assumptions"]["boundaries_confirmed_by_empty_slots"].values())
    assert report["cohort"] == rust["cohort"]
    for name in ("precision", "recall", "f1", "span_recall", "relation_pair_coverage"):
        assert mode["overall"]["metrics"][name]["value"] == pytest.approx(rust_mode["overall"]["metrics"][name]["value"])
    # The same fields as the Rust report, but for those listed.
    assert sorted(path for path in set(_paths(rust)) - set(_paths(report)) if not NOT_FILLED.fullmatch(path)) == []
    sidecar = json.loads(output.with_name("recorded.proposed-tuples.json").read_text())
    recorded = json.loads((REFERENCE / "final-facts.json").read_text())
    assert sidecar["documents"] == recorded["documents"] and sidecar["manifest"]["cohort"] == recorded["manifest"]["cohort"]


def test_overlay_loads_only_new_parameter_tensors_in_order_and_records_file_hashes(tmp_path):
    model = torch.nn.Module()
    model.retained = torch.nn.Linear(2, 2)
    model.fresh = torch.nn.Linear(2, 2)
    retained = model.retained.weight.detach().clone()
    flat, wrapped = tmp_path / "flat.pt", tmp_path / "wrapped.pt"
    torch.save({"fresh.weight": torch.ones_like(model.fresh.weight)}, flat)
    torch.save({"state": {"fresh.bias": torch.arange(2.)}}, wrapped)
    reports = load_overlays(model, [flat, wrapped], ["fresh.weight", "fresh.bias"])
    torch.testing.assert_close(model.retained.weight, retained)
    torch.testing.assert_close(model.fresh.weight, torch.ones_like(model.fresh.weight))
    torch.testing.assert_close(model.fresh.bias, torch.arange(2.))
    assert [row["sha256"] for row in reports] == [hashlib.sha256(path.read_bytes()).hexdigest() for path in (flat, wrapped)]
    bad = tmp_path / "retained.pt"
    torch.save({"retained.weight": torch.zeros_like(model.retained.weight)}, bad)
    with pytest.raises(ValueError, match="not initialized"):
        load_overlays(model, [bad], ["fresh.weight", "fresh.bias"])
    torch.testing.assert_close(model.retained.weight, retained)
    torch.save({"fresh.weight": torch.zeros(1)}, bad)
    with pytest.raises(ValueError, match="shape differs"):
        load_overlays(model, [bad], ["fresh.weight", "fresh.bias"])
