//! Strict A4 and A5 backbone schedules. Architecture changes require an explicit import.

use std::fmt;

use burn::prelude::*;

/// Number of backbone blocks in A4.
pub const STAGE_COUNT: usize = 15;
/// Number of blocks after the explicit A4-to-A5 growth.
pub const A5_BLOCK_COUNT: usize = 20;
/// The last hybrid in A5 updates the sidecar used by the head.
pub(crate) const A5_FINAL_RELAY_BLOCK: usize = A5_BLOCK_COUNT - 2;
/// Zero-based destination of each original A4 block.
pub const A4_TO_A5_BLOCKS: [usize; STAGE_COUNT] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16];
/// Number of Lngram stages (spec §0 `L_N`).
const LNGRAM_COUNT: usize = 3;
/// Number of SwiGLU stages (spec §0 `L_F`).
const SWIGLU_COUNT: usize = 3;

/// Operator of one backbone stage.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum OperatorKind {
    /// `L`: bidirectional local window attention (spec §3.1).
    LocalAttention,
    /// `W`: dynamic undecimated wavelet (spec §3.2).
    Wavelet,
    /// `N`: Lngram latent n-gram memory (spec §3.3).
    Lngram,
    /// `K`: bidirectional KronLSTM + HOLA over immutable source features.
    KronHola,
    /// `F`: standalone SwiGLU (spec §3.5).
    SwiGlu,
    /// `H`: local attention plus 16 global relay positions (correction §2).
    LocalGlobalRelaySparse,
}

impl OperatorKind {
    /// All operator kinds that occur in the corrected schedule.
    pub const ALL: [OperatorKind; 6] = [
        OperatorKind::LocalAttention,
        OperatorKind::Wavelet,
        OperatorKind::Lngram,
        OperatorKind::KronHola,
        OperatorKind::SwiGlu,
        OperatorKind::LocalGlobalRelaySparse,
    ];

    /// Letter used in the corrected schedule.
    pub fn letter(self) -> char {
        match self {
            OperatorKind::LocalAttention => 'L',
            OperatorKind::Wavelet => 'W',
            OperatorKind::Lngram => 'N',
            OperatorKind::KronHola => 'K',
            OperatorKind::SwiGlu => 'F',
            OperatorKind::LocalGlobalRelaySparse => 'H',
        }
    }

    /// Name used in the spec §13 schedule.
    pub fn name(self) -> &'static str {
        match self {
            OperatorKind::LocalAttention => "local",
            OperatorKind::Wavelet => "wavelet",
            OperatorKind::Lngram => "lngram",
            OperatorKind::KronHola => "kron_hola_bidir",
            OperatorKind::SwiGlu => "swiglu",
            OperatorKind::LocalGlobalRelaySparse => "local_global_relay_sparse",
        }
    }
}

/// Simplification E02 (design choice): the fixed schedule spends global source communication on sparse H
/// blocks and uses local, memory, wavelet and per-token operators elsewhere, rather than global self-attention
/// at every block.
/// The native schedule `[L,W,N,K,F,H,W,N,K,F,H,W,N,K,F]`.
pub fn spec_schedule() -> Vec<OperatorKind> {
    use OperatorKind::{KronHola as K, LocalAttention as L, LocalGlobalRelaySparse as H, Lngram as N, SwiGlu as F, Wavelet as W};
    vec![L, W, N, K, F, H, W, N, K, F, H, W, N, K, F]
}

/// A5: `L W N K F | H W N K F | K H | H W N K F | K H F_3072`.
pub fn a5_schedule() -> Vec<OperatorKind> {
    use OperatorKind::{KronHola as K, LocalAttention as L, LocalGlobalRelaySparse as H, Lngram as N, SwiGlu as F, Wavelet as W};
    vec![L, W, N, K, F, H, W, N, K, F, K, H, H, W, N, K, F, K, H, F]
}

/// Reason a schedule is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    /// These operator kinds do not occur in the schedule.
    MissingKinds(Vec<OperatorKind>),
    /// The schedule has this many Lngram stages instead of 3.
    LngramCount(usize),
    /// The schedule has the wrong number of SwiGLU blocks for its architecture.
    SwiGluCount(usize),
    /// The schedule has neither 15 nor 20 blocks.
    StageCount(usize),
    /// Every count is right but the order differs from A4 and A5; holds its letters.
    Order(String),
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScheduleError::MissingKinds(kinds) => {
                let names: Vec<String> =
                    kinds.iter().map(|kind| format!("{} ({kind:?})", kind.letter())).collect();
                write!(f, "schedule is missing operator kinds: {}", names.join(", "))
            }
            ScheduleError::LngramCount(count) => {
                write!(f, "schedule has {count} Lngram stages; exactly {LNGRAM_COUNT} are required")
            }
            ScheduleError::SwiGluCount(count) => {
                write!(f, "schedule has {count} SwiGLU blocks; A4 requires {SWIGLU_COUNT}, A5 requires 4")
            }
            ScheduleError::StageCount(count) => {
                write!(f, "schedule has {count} blocks; A4 requires {STAGE_COUNT}, A5 requires {A5_BLOCK_COUNT}")
            }
            ScheduleError::Order(letters) => {
                write!(f, "schedule {letters} differs from A4 LWNKFHWNKFHWNKF and A5 LWNKFHWNKFKHHWNKFKHF")
            }
        }
    }
}

impl std::error::Error for ScheduleError {}

/// A schedule that passed every check of the module documentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule(Vec<OperatorKind>);

impl Schedule {
    pub fn new(kinds: &[OperatorKind]) -> Result<Self, ScheduleError> {
        let count = |kind| kinds.iter().filter(|&&k| k == kind).count();
        let missing: Vec<OperatorKind> = OperatorKind::ALL.into_iter().filter(|&kind| count(kind) == 0).collect();
        if !missing.is_empty() {
            return Err(ScheduleError::MissingKinds(missing));
        }
        if count(OperatorKind::Lngram) != LNGRAM_COUNT {
            return Err(ScheduleError::LngramCount(count(OperatorKind::Lngram)));
        }
        let expected_swiglu = if kinds.len() == A5_BLOCK_COUNT { 4 } else { SWIGLU_COUNT };
        if count(OperatorKind::SwiGlu) != expected_swiglu {
            return Err(ScheduleError::SwiGluCount(count(OperatorKind::SwiGlu)));
        }
        if !matches!(kinds.len(), STAGE_COUNT | A5_BLOCK_COUNT) {
            return Err(ScheduleError::StageCount(kinds.len()));
        }
        if kinds != spec_schedule().as_slice() && kinds != a5_schedule().as_slice() {
            return Err(ScheduleError::Order(letters(kinds)));
        }
        Ok(Self(kinds.to_vec()))
    }

    pub fn kinds(&self) -> &[OperatorKind] {
        &self.0
    }

    /// Schedule letters.
    pub fn letters(&self) -> String {
        letters(&self.0)
    }

    /// Number of stages of `kind`.
    pub fn count(&self, kind: OperatorKind) -> usize {
        self.0.iter().filter(|&&k| k == kind).count()
    }
}

fn letters(kinds: &[OperatorKind]) -> String {
    kinds.iter().map(|kind| kind.letter()).collect()
}

