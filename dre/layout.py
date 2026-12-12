"""Where each document lies in a packed `[B, T]` batch.

Several documents may share one row, packed from position 0; the rest of the row is padding.
Same quantities as `DocumentLayout` and `BatchLayout` in `rust/crates/dre-core/src/lib.rs`.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BatchLayout:
    """Per-position and per-document index tensors of one batch, built once and read by every block."""

    documents_per_row: tuple[tuple[int, ...], ...]
    tokens: int
    #: `[B, T]` first position of the position's document; `t` itself at padding.
    doc_start: torch.Tensor
    #: `[B, T]` last position (inclusive) of the position's document; `t - 1` at padding.
    doc_end: torch.Tensor
    #: `[B, T, 1]` 1.0 at real positions, 0.0 at padding.
    valid: torch.Tensor
    #: `[B, T]` position counted from the start of its own document; 0 at padding.
    position_ids: torch.Tensor
    #: `[B, T]` index of the position's document over the whole batch; -1 at padding.
    document_id: torch.Tensor
    #: `[D]` row of each document.
    document_rows: torch.Tensor
    #: `[D]` first position of each document in its row.
    document_start: torch.Tensor
    #: `[D]` last position (inclusive) of each document in its row.
    document_end: torch.Tensor

    @property
    def batch(self) -> int:
        return len(self.documents_per_row)

    @property
    def document_count(self) -> int:
        return int(self.document_rows.shape[0])

    @property
    def invalid(self) -> torch.Tensor:
        """`[B, T, 1]` true at padding."""
        return self.valid == 0

    @classmethod
    def packed(cls, documents_per_row, tokens: int, device=None) -> "BatchLayout":
        """Rows holding the given document lengths in order, each row padded to `tokens` positions."""
        rows = tuple(tuple(int(length) for length in row) for row in documents_per_row)
        batch = len(rows)
        positions = torch.arange(tokens, dtype=torch.long)
        doc_start = positions.repeat(batch, 1)
        doc_end = doc_start - 1
        valid = torch.zeros(batch, tokens, 1)
        position_ids = torch.zeros(batch, tokens, dtype=torch.long)
        document_id = torch.full((batch, tokens), -1, dtype=torch.long)
        document_rows, document_start, document_end = [], [], []
        for row, lengths in enumerate(rows):
            if sum(lengths) > tokens:
                raise ValueError(f"row {row} holds {sum(lengths)} tokens but rows have {tokens} positions")
            first = 0
            for length in lengths:
                if length <= 0:
                    raise ValueError(f"row {row} has an empty document")
                last = first + length - 1
                span = slice(first, last + 1)
                doc_start[row, span] = first
                doc_end[row, span] = last
                valid[row, span] = 1.0
                position_ids[row, span] = positions[:length]
                document_id[row, span] = len(document_rows)
                document_rows.append(row)
                document_start.append(first)
                document_end.append(last)
                first += length
        return cls(
            documents_per_row=rows,
            tokens=tokens,
            doc_start=doc_start.to(device),
            doc_end=doc_end.to(device),
            valid=valid.to(device),
            position_ids=position_ids.to(device),
            document_id=document_id.to(device),
            document_rows=torch.tensor(document_rows, dtype=torch.long, device=device),
            document_start=torch.tensor(document_start, dtype=torch.long, device=device),
            document_end=torch.tensor(document_end, dtype=torch.long, device=device),
        )

    @classmethod
    def one_document_per_row(cls, lengths, tokens: int, device=None) -> "BatchLayout":
        return cls.packed([[length] for length in lengths], tokens, device)


class RelationDefinitionChunkLayout(BatchLayout):
    """Ontology definition texts encoded by one trainer call."""
