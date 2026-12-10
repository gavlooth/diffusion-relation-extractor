import pytest
import torch

from dre.layout import BatchLayout


def test_two_documents_share_a_row_and_the_rest_is_padding():
    layout = BatchLayout.packed([[3, 2], [4]], tokens=6)

    assert layout.doc_start.tolist() == [[0, 0, 0, 3, 3, 5], [0, 0, 0, 0, 4, 5]]
    assert layout.doc_end.tolist() == [[2, 2, 2, 4, 4, 4], [3, 3, 3, 3, 3, 4]]
    assert layout.valid.squeeze(-1).tolist() == [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]]
    assert layout.position_ids.tolist() == [[0, 1, 2, 0, 1, 0], [0, 1, 2, 3, 0, 0]]
    assert layout.document_id.tolist() == [[0, 0, 0, 1, 1, -1], [2, 2, 2, 2, -1, -1]]
    assert layout.document_rows.tolist() == [0, 0, 1]
    assert layout.document_start.tolist() == [0, 3, 0]
    assert layout.document_end.tolist() == [2, 4, 3]
    assert torch.equal(layout.invalid, layout.valid == 0)


def test_a_row_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="holds 7 tokens"):
        BatchLayout.packed([[4, 3]], tokens=6)
