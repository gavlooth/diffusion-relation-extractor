"""Direct pointer supervision keeps physical head indices and local alias indices distinct."""

import math
from types import SimpleNamespace

import pytest
import torch

from dre.circuit.evidence import ChainEvidence, Point, Points
from dre.head.state import SourceSupport
from dre.layout import BatchLayout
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
    heads = SimpleNamespace(relation_log_potential=torch.zeros(1, 1, 2, dtype=torch.float64),
                            endpoint_log_potential=[token] * 4, byte_queries=[torch.zeros(1, 1, 2)] * 4,
                            byte_source=torch.zeros(1, 6, 2))
    frame = SimpleNamespace(heads=heads, documents=[SimpleNamespace(row=0, slots=()),
                            SimpleNamespace(row=0, slots=(0,))],
                            encoded=SimpleNamespace(byte_outside=support.byte_outside(layout)))
    empty, supplied = ChainEvidence.hidden(0), ChainEvidence.hidden(1)
    supplied.fields[0][1] = Points((Point(2, 1), Point(3, 0)))
    supplied.fields[0][3:] = [Points((Point(3, 1),)), Points((Point(4, 1),))]
    target, _, _ = content_target(supplied, [0], [fact], [], False, 0)
    loss, scored = role_pointer_loss(frame, [empty, target], [empty, supplied], [[], [0]])
    assert loss.tolist() == pytest.approx([0., -math.log((.3 + .4) / 2)])
    assert scored == 1
