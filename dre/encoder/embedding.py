"""Factorised token embedding: a lookup of width `d_emb`, then a projection to the model width.

`FactorizedEmbedding` in `rust/crates/dre-encoder/src/embedding.rs`:

    ids [B, T] → E[ids] [B, T, d_emb] → padding to 0 → · P [B, T, d] → padding to 0

No bias and no position table: positions enter through the rotary encoding inside local attention.
Initialisation as Burn's defaults: `E ~ N(0, 1)`, `P ~ U(−1/√d_emb, 1/√d_emb)` (PyTorch's defaults are the same).
"""

import torch
from torch import nn

from dre.layout import BatchLayout
from dre.encoder.rust_weights import copy_linear_weight, copy_tensor
from dre.encoder.streams import zero_padding


class FactorisedEmbedding(nn.Module):
    def __init__(self, vocabulary: int, embedding_width: int, width: int):
        super().__init__()
        self.table = nn.Embedding(vocabulary, embedding_width)
        self.projection = nn.Linear(embedding_width, width, bias=False)

    def forward(self, input_ids: torch.Tensor, layout: BatchLayout) -> torch.Tensor:
        """`[B, T]` token ids to `[B, T, d]` features, exactly 0 at padding. Ids at padding are not read."""
        if tuple(input_ids.shape) != (layout.batch, layout.tokens):
            raise ValueError(f"input ids {tuple(input_ids.shape)} differ from the layout [{layout.batch}, {layout.tokens}]")
        ids = input_ids.masked_fill(layout.invalid.squeeze(-1), 0)
        embedded = zero_padding(self.table(ids), layout)
        return zero_padding(self.projection(embedded), layout)

    def load_rust(self, tensors: dict[str, torch.Tensor]) -> None:
        # Burn's embedding table is `[V, d_emb]`, the order PyTorch uses.
        copy_tensor(self.table.weight, tensors, "table.weight")
        copy_linear_weight(self.projection, tensors, "projection.weight")
