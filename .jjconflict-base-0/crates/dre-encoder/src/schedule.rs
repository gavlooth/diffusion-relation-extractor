//! The native twenty-block A5 backbone schedule.

use std::fmt;

use burn::prelude::*;

/// Number of backbone blocks in the native model.
pub const A5_BLOCK_COUNT: usize = 20;
/// Zero-based blocks using the continuation learning-rate group.
pub const A5_NEW_BLOCKS: [usize; 5] = [10, 11, 17, 18, 19];
const LNGRAM_COUNT: usize = 3;
const SWIGLU_COUNT: usize = 4;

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

/// A5: `L W N K F | H W N K F | K H | H W N K F | K H F_2048`.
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
    /// The schedule does not have twenty blocks.
    StageCount(usize),
    /// Every count is right but the native order differs; holds its letters.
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
                write!(f, "schedule has {count} SwiGLU blocks; exactly {SWIGLU_COUNT} are required")
            }
            ScheduleError::StageCount(count) => {
                write!(f, "schedule has {count} blocks; exactly {A5_BLOCK_COUNT} are required")
            }
            ScheduleError::Order(letters) => {
                write!(f, "schedule {letters} differs from native LWNKFHWNKFKHHWNKFKHF")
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
        if count(OperatorKind::SwiGlu) != SWIGLU_COUNT {
            return Err(ScheduleError::SwiGluCount(count(OperatorKind::SwiGlu)));
        }
        if kinds.len() != A5_BLOCK_COUNT {
            return Err(ScheduleError::StageCount(kinds.len()));
        }
        if kinds != a5_schedule().as_slice() {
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

