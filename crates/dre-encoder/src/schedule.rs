//! Backbone schedule (spec §2, §13 `backbone.schedule`, §15.2): exactly 15 stages `[L,W,N,D,F]×3`.
//!
//! [`Schedule::new`] is the only way to obtain a schedule the backbone accepts. It refuses, in this order:
//! a schedule that lacks any of the five operator kinds (the error names them), a Lngram count other than 3
//! (spec §0: hard architectural cap), a SwiGLU count other than 3 (spec §3.5: user-locked budget), a stage count
//! other than 15, and any other order than `[L,W,N,D,F]×3`. Changing the schedule is an architecture revision
//! (spec §0.2), not a configuration choice.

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
}

impl OperatorKind {
    /// The five kinds in schedule order.
    pub const ALL: [OperatorKind; 5] = [
        OperatorKind::LocalAttention,
        OperatorKind::Wavelet,
        OperatorKind::Lngram,
        OperatorKind::Gdn2,
        OperatorKind::SwiGlu,
    ];

    /// Letter used in spec §2 and §15.2 (`L`, `W`, `N`, `D`, `F`).
    pub fn letter(self) -> char {
        match self {
            OperatorKind::LocalAttention => 'L',
            OperatorKind::Wavelet => 'W',
            OperatorKind::Lngram => 'N',
            OperatorKind::Gdn2 => 'D',
            OperatorKind::SwiGlu => 'F',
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
        }
    }
}

/// The spec schedule `[L,W,N,D,F]×3`.
pub fn spec_schedule() -> Vec<OperatorKind> {
    (0..STAGE_COUNT / OperatorKind::ALL.len()).flat_map(|_| OperatorKind::ALL).collect()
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
    /// Every count is right but the order differs from `[L,W,N,D,F]×3`; holds the schedule letters.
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
                write!(f, "schedule {letters} differs from LWNDFLWNDFLWNDF")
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

    /// Schedule letters, e.g. `LWNDFLWNDFLWNDF`.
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
