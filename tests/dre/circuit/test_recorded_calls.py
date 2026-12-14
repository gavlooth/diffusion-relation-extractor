"""Sanity check against the Rust build's recorded circuit calls (32-bit recordings, no `.f64`):
the largest absolute and relative difference of each output is printed; the check fails only when
an output is plainly different (another formula, a transposed weight, a missing term)."""

import pytest
import torch

from dre.circuit.call import ChainCall
from dre.circuit.evidence import HIDDEN, ChainEvidence, Point, Points, Values
from dre.circuit.queries import condition_pass, field_marginals, posterior


def _field(value):
    if value == "hidden":
        return HIDDEN
    if "values" in value:
        return Values(tuple(value["values"]))
    return Points(tuple(Point(t, b) for t, b in value["endpoint_values"]))


def _evidence(documents):
    out = []
    for document in documents:
        if document["absent"] or document["slot_absent"] or document["supplied_endpoint_mentions"] or document["slot_endpoint_pairs"]:
            pytest.skip("recorded evidence kinds beyond fields are not parsed by this sanity check")
        out.append(ChainEvidence(fields=[[_field(v) for v in slot] for slot in document["fields"]]))
    return out


def _call(tensors, settings) -> ChainCall:
    double = lambda name: tensors[name].double()  # noqa: E731
    soft = [double(f"virtual.{f}") for f in range(5)] if "virtual.0" in tensors else None
    return ChainCall(
        counts=settings["counts"], potentials=[double(f"potential.{f}") for f in range(5)],
        tables=[double(f"table.{f}") for f in range(5)], gates=double("gates"), initial_gates=double("initial_gates"),
        log_initial=double("log_initial"), log_transition=double("log_transition"), groups=settings["gate_groups"],
        no_relation=settings["no_relation"], byte_query=torch.stack([double(f"byte.query.{f}") for f in range(4)]),
        byte_source=double("byte.source"), byte_outside=tensors["byte.outside"].bool(), soft=soft,
        canonical=torch.stack([double(f"byte.canonical.{f}") for f in range(4)]) if "byte.canonical.0" in tensors else None,
        canonical_alias=tensors["byte.alias"].long() if "byte.alias" in tensors else None,
    )


def _report(name, actual, recorded):
    assert actual.shape == recorded.shape, name
    actual, recorded = actual.double(), recorded.double()
    both = torch.isfinite(actual) & torch.isfinite(recorded)
    assert torch.equal(torch.isfinite(actual), torch.isfinite(recorded)), f"{name}: different support"
    absolute = (actual - recorded)[both].abs().max().item() if both.any() else 0.0
    relative = ((actual - recorded)[both].abs() / recorded[both].abs().clamp_min(1e-30)).max().item() if both.any() else 0.0
    print(f"{name}: largest absolute difference {absolute:.3e}, relative {relative:.3e}")
    return absolute, relative


@pytest.mark.reference(archive=True)
@pytest.mark.parametrize("name", ["call0", "call12", "call25"])
def test_recorded_call_is_not_plainly_different(name):
    from dre.testing.reference import case

    tensors, settings = case("circuit", name)
    call = _call(tensors, settings)
    condition, target = _evidence(settings["condition"]), _evidence(settings["target"])
    with torch.no_grad():
        _report("log_evidence", call.log_evidence(condition), tensors["output.log_evidence"])
        _, relative = _report("event_nll", call.event_nll(target, condition), tensors["output.event_nll"])
        marginals = field_marginals(posterior(condition_pass(call, condition)))
    _report("marginals.relation", marginals.relation, tensors["output.marginals.relation"])
    _report("marginals.empty", marginals.empty, tensors["output.marginals.empty"])
    for f in range(4):
        _report(f"marginals.endpoints.{f}", marginals.endpoints[f], tensors[f"output.marginals.endpoints.{f}"])
    assert relative < 1e-2
