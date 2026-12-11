"""Direct pointer supervision keeps physical head indices and local alias indices distinct."""

import math
from types import SimpleNamespace

import pytest
import torch

from dre.circuit.evidence import Point
from dre.head.state import FieldState, SourceSupport
from dre.layout import BatchLayout
from dre.train.loss import role_pointer_loss


def test_supplied_start_of_packed_document_projects_only_its_own_alias_pairs():
    layout = BatchLayout.packed([[2, 3]], 5)
    support = SourceSupport.from_layout(layout, [[(0, 1), (1, 2), (0, 1), (1, 2), (2, 3)]], 2)
    supplied = torch.tensor([[[False, True, False, True, True]]])
    state = FieldState(torch.tensor([[[-1, 1, -1, 2, 3]]]), supplied)
    # Only the second document has an assigned fact. Its start at raw byte 1 has
    # both physical aliases (2,1) and (3,0). The end at (3,1) must count once.
    subjects = ((Point(2, 1), Point(3, 1)), (Point(3, 0), Point(3, 1)),
                (Point(3, 0), Point(4, 1)), (Point(2, 0), Point(2, 1)))
    fact = SimpleNamespace(subjects=subjects, objects=())
    token = torch.tensor([[[0., 0., .2, .3, .4, .1]]], dtype=torch.float64).log()
    heads = SimpleNamespace(relation_log_potential=torch.zeros(1, 1, 2, dtype=torch.float64),
                            endpoint_log_potential=[token] * 4, byte_queries=[torch.zeros(1, 1, 2)] * 4,
                            byte_source=torch.zeros(1, 6, 2))
    frame = SimpleNamespace(heads=heads, state=state, documents=[SimpleNamespace(row=0, first=0, slots=()),
                            SimpleNamespace(row=0, first=2, slots=(0,))],
                            encoded=SimpleNamespace(boundary_alias_host=support.boundary_alias(4).tolist(),
                                                    byte_outside=support.byte_outside(layout)))
    loss = role_pointer_loss(frame, [[], [fact]], [[], [0]])
    assert loss.tolist() == pytest.approx([0., -math.log((.3 + .4) / 2)])
