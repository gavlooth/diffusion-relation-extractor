//! Acceptance tests M1 (`source_overlay`, `nfc_alignment`) and M2 (`tokenizer_contract`), PLAN §7.

mod nfc_alignment;
mod source_overlay;
mod tokenizer_contract;

use crate::source::ByteSpan;

fn span(start: usize, end: usize) -> ByteSpan {
    ByteSpan::new(start, end).unwrap()
}

/// Small deterministic generator (xorshift64*) so the random tests need no extra dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}
