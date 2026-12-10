"""Operator kinds and order of the twenty source blocks after the Grassmann cutover."""

from enum import Enum


class OperatorKind(Enum):
    """Kind of a block's source operator."""

    GRASSMANN = "Grassmann"
    WAVELET = "Wavelet"
    NGRAM_MEMORY = "Lngram"
    KRON_HOLA = "KronHola"
    SWIGLU = "SwiGlu"

    @property
    def letter(self) -> str:
        return _LETTERS[self]

    @property
    def rust_name(self) -> str:
        """Name of the kind in the snapshot's parameter paths and `block_configs`."""
        return "KronHolaBidir" if self is OperatorKind.KRON_HOLA else self.value


_LETTERS = {
    OperatorKind.GRASSMANN: "G",
    OperatorKind.WAVELET: "W",
    OperatorKind.NGRAM_MEMORY: "N",
    OperatorKind.KRON_HOLA: "K",
    OperatorKind.SWIGLU: "F",
}


def kinds_from_letters(letters: str) -> tuple[OperatorKind, ...]:
    by_letter = {letter: kind for kind, letter in _LETTERS.items()}
    return tuple(by_letter[letter] for letter in letters)


#: Original A5 block indices, replacing only L/H by G; the last feedforward block is twice as wide.
A5_SCHEDULE = kinds_from_letters("GWNKFGWNKFKGGWNKFKGF")

#: The early bank is read out after block 5, counted from 1 (spec §4, `EARLY_BANK_STAGE` in backbone.rs).
EARLY_BANK_AFTER_BLOCK = 5
