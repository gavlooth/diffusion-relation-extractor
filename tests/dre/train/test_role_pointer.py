"""Direct pointer supervision keeps physical head indices and local alias indices distinct."""

import math
from types import SimpleNamespace

import pytest
import torch

from dre.circuit.circuit import ChainCircuit, ChainDocument, HeadOutputs, compact_evidence
from dre.circuit.evidence import ChainEvidence, Point, Points
from dre.head.state import SourceSupport
from dre.layout import BatchLayout
from dre.testing.gradients import assert_gradients
from dre.train.loss import role_pointer_loss
from dre.train.targets import content_target


def test_supplied_start_of_packed_document_projects_only_its_own_alias_pairs():
    layout = BatchLayout.packed([[2, 3]], 5)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2), (0, 1), (1, 2), (2, 3)]], 2)
    # Only the second document has an assigned fact. Its start at raw byte 1 has
    # both physical aliases (2,1) and (3,0). The end at (3,1) must count once.
    subjects = ((Point(2, 1), Point(3, 1)), (Point(3, 0), Point(3, 1)),
                (Point(3, 0), Point(4, 1)), (Point(2, 0), Point(2, 1)))
    fact = SimpleNamespace(label=1, subjects=subjects, objects=((Point(3, 1), Point(4, 1)),))
    token = torch.tensor([[[0., 0., .2, .3, .4, .1]]], dtype=torch.float64).log()
    documents = [ChainDocument(0, 0, 1, ()), ChainDocument(0, 2, 4, (0,))]
    alias = support.boundary_alias(4)
    h = token.new_zeros(1, 1, 2)
    circuit = ChainCircuit(2, 1, 1).double()
    outside = support.byte_outside(layout)
    empty, supplied = ChainEvidence.hidden(0), ChainEvidence.hidden(1)
    supplied.fields[0][1] = Points((Point(2, 1), Point(3, 0)))
    supplied.fields[0][3:] = [Points((Point(3, 1),)), Points((Point(4, 1),))]
    target, _, _ = content_target(supplied, [0], [fact], [], False, 0)

    def loss(band, tail, query, source):
        heads = HeadOutputs(h[0].expand(2, -1), token.new_zeros(1, 1, 2), [token] * 4, query, source,
                            token.new_zeros(1, 1, 1, 1), token.new_zeros(1, 1, 1), 0,
                            end_band=band, end_tail=tail)
        call = circuit.call(heads, token.new_zeros(1, 6, 2), outside, documents, h, alias)
        frame = SimpleNamespace(heads=heads, documents=documents, circuit=call)
        conditioned = call.conditioned(compact_evidence([empty, supplied], documents, token.shape[-1]),
                                       fixed_without_gradient=True)
        return role_pointer_loss(frame, [empty, target], [empty, supplied], [[], [0]], conditioned)

    # The in-band token contributes only its byte after the start. In the next
    # token, byte zero ends in-band, and byte one is in the tail.
    inputs = (token.new_zeros(1, 5, 1), token.new_zeros(2), token.new_zeros(4, 1, 1, 2), token.new_zeros(1, 6, 2))
    scores, scored = loss(*inputs)
    assert scores.tolist() == pytest.approx([0., -math.log((.3 / 2 + .4 / 2) / (.3 / 2 + .4))])
    assert scored == 1
    assert_gradients(lambda *args: loss(*args)[0], *inputs)
