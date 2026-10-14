//! Backbone schedule (spec §2, §13 `backbone.schedule`): exactly 15 stages `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F`.
//!
//! [`Schedule::new`] is the only way to obtain a schedule the backbone accepts. It refuses, in this order:
//! a schedule that lacks any of the six operator kinds, a Lngram count other than 3
//! (spec §0: hard architectural cap), a SwiGLU count other than 3 (spec §3.5: user-locked budget), a stage count
//! other than 15, and any other order than the v1.3 correction schedule. Changing the schedule is an architecture
//! revision (spec §0.2), not a configuration choice.

use std::fmt;

use burn::prelude::*;

/// Number of backbone stages (spec §2).
pub const STAGE_COUNT: usize = 15;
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
    /// `D`: bidirectional channel-wise GDN-2 (spec §3.4).
    Gdn2,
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
        OperatorKind::Gdn2,
        OperatorKind::SwiGlu,
        OperatorKind::LocalGlobalRelaySparse,
    ];

    /// Letter used in the corrected schedule.
    pub fn letter(self) -> char {
        match self {
            OperatorKind::LocalAttention => 'L',
            OperatorKind::Wavelet => 'W',
            OperatorKind::Lngram => 'N',
            OperatorKind::Gdn2 => 'D',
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
            OperatorKind::Gdn2 => "gdn2_bidir",
            OperatorKind::SwiGlu => "swiglu",
            OperatorKind::LocalGlobalRelaySparse => "local_global_relay_sparse",
        }
    }
}

/// The corrected schedule `[L,W,N,D,F,H,W,N,D,F,H,W,N,D,F]`.
pub fn spec_schedule() -> Vec<OperatorKind> {
    use OperatorKind::{Gdn2 as D, LocalAttention as L, LocalGlobalRelaySparse as H, Lngram as N, SwiGlu as F, Wavelet as W};
    vec![L, W, N, D, F, H, W, N, D, F, H, W, N, D, F]
}

/// Reason a schedule is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    /// These operator kinds do not occur in the schedule.
    MissingKinds(Vec<OperatorKind>),
    /// The schedule has this many Lngram stages instead of 3.
    LngramCount(usize),
    /// The schedule has this many SwiGLU stages instead of 3.
    SwiGluCount(usize),
    /// The schedule has this many stages instead of 15.
    StageCount(usize),
    /// Every count is right but the order differs from the correction schedule; holds its letters.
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
                write!(f, "schedule has {count} SwiGLU stages; exactly {SWIGLU_COUNT} are required")
            }
            ScheduleError::StageCount(count) => {
                write!(f, "schedule has {count} stages; exactly {STAGE_COUNT} are required")
            }
            ScheduleError::Order(letters) => {
                write!(f, "schedule {letters} differs from LWNDFHWNDFHWNDF")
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
        if kinds.len() != STAGE_COUNT {
            return Err(ScheduleError::StageCount(kinds.len()));
        }
        if kinds != spec_schedule().as_slice() {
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

