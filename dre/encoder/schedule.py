"""Operator kinds of the encoder's blocks and the A5 order of the twenty blocks.

`rust/crates/dre-encoder/src/schedule.rs`. The snapshot's configuration (`encoder.backbone.schedule`) names each
block's kind; A5 is the order snapshot 12400 was trained with.
"""

from enum import Enum


class OperatorKind(Enum):
    """Kind of a block's operator. The value is the name in the snapshot's `schedule`."""

    LOCAL_ATTENTION = "LocalAttention"
    WAVELET = "Wavelet"
    NGRAM_MEMORY = "Lngram"
    KRON_HOLA = "KronHola"
    SWIGLU = "SwiGlu"
    #: Local attention plus 16 relay positions per document; the only kind that reads and writes relays.
    RELAY_ATTENTION = "LocalGlobalRelaySparse"

    @property
    def letter(self) -> str:
        return _LETTERS[self]

    @property
    def rust_name(self) -> str:
        """Name of the kind in the snapshot's parameter paths and `block_configs`."""
        return "KronHolaBidir" if self is OperatorKind.KRON_HOLA else self.value


_LETTERS = {
    OperatorKind.LOCAL_ATTENTION: "L",
    OperatorKind.WAVELET: "W",
    OperatorKind.NGRAM_MEMORY: "N",
    OperatorKind.KRON_HOLA: "K",
    OperatorKind.SWIGLU: "F",
    OperatorKind.RELAY_ATTENTION: "H",
}


def kinds_from_letters(letters: str) -> tuple[OperatorKind, ...]:
    by_letter = {letter: kind for kind, letter in _LETTERS.items()}
    return tuple(by_letter[letter] for letter in letters)


#: A5: `L W N K F | H W N K F | K H | H W N K F | K H F`; the last feedforward block is twice as wide.
A5_SCHEDULE = kinds_from_letters("LWNKFHWNKFKHHWNKFKHF")

#: The early bank is read out after block 5, counted from 1 (spec §4, `EARLY_BANK_STAGE` in backbone.rs).
EARLY_BANK_AFTER_BLOCK = 5
