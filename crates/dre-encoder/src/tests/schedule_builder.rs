//! `schedule_builder` (PLAN §7, M3): the builder accepts only `[L,W,N,D,F]×3` and names what is wrong otherwise.

use dre_core::gpu_device;

use crate::{Backbone15Config, EncoderConfig, EncoderConfigError, OperatorKind, Schedule, ScheduleError, spec_schedule};

use OperatorKind::{Gdn2 as D, LocalAttention as L, Lngram as N, SwiGlu as F, Wavelet as W};

#[test]
fn schedule_builder_accepts_the_spec_schedule() {
    let schedule = Schedule::new(&spec_schedule()).expect("spec schedule");
    assert_eq!(schedule.letters(), "LWNDFLWNDFLWNDF");
    assert_eq!(schedule.kinds().len(), 15);
    for kind in OperatorKind::ALL {
        assert_eq!(schedule.count(kind), 3, "{kind:?}");
    }
}

#[test]
fn schedule_builder_refuses_missing_operator_kinds() {
    let without_gdn2: Vec<OperatorKind> = spec_schedule().into_iter().filter(|&kind| kind != D).collect();
    let error = Schedule::new(&without_gdn2).unwrap_err();
    assert_eq!(error, ScheduleError::MissingKinds(vec![D]));
    let message = error.to_string();
    println!("{message}");
    assert!(message.contains("D (Gdn2)"), "the error names the missing kind: {message}");

    let only_three_kinds: Vec<OperatorKind> = (0..5).flat_map(|_| [L, W, N]).collect();
    assert_eq!(Schedule::new(&only_three_kinds).unwrap_err(), ScheduleError::MissingKinds(vec![D, F]));
    assert_eq!(Schedule::new(&[]).unwrap_err(), ScheduleError::MissingKinds(OperatorKind::ALL.to_vec()));
}

#[test]
fn schedule_builder_refuses_other_lngram_and_swiglu_counts() {
    let mut four_lngram = spec_schedule();
    four_lngram[1] = N;
    assert_eq!(Schedule::new(&four_lngram).unwrap_err(), ScheduleError::LngramCount(4));

    let mut two_lngram = spec_schedule();
    two_lngram[12] = W;
    assert_eq!(Schedule::new(&two_lngram).unwrap_err(), ScheduleError::LngramCount(2));

    let mut two_swiglu = spec_schedule();
    two_swiglu[9] = L;
    assert_eq!(Schedule::new(&two_swiglu).unwrap_err(), ScheduleError::SwiGluCount(2));

    // Six SwiGLUs is refused even though every kind is still present.
    let mut six_swiglu = spec_schedule();
    for index in [0, 6, 13] {
        six_swiglu[index] = F;
    }
    assert_eq!(Schedule::new(&six_swiglu).unwrap_err(), ScheduleError::SwiGluCount(6));
    // A hidden FFN after each of the 12 mixers: 27 stages, 15 SwiGLUs.
    let hidden_ffns: Vec<OperatorKind> = spec_schedule()
        .into_iter()
        .flat_map(|kind| if kind == F { vec![F] } else { vec![kind, F] })
        .collect();
    assert_eq!(Schedule::new(&hidden_ffns).unwrap_err(), ScheduleError::SwiGluCount(15));
}

#[test]
fn schedule_builder_refuses_other_stage_counts_and_orders() {
    let mut longer = spec_schedule();
    longer.extend([L, W, D]);
    assert_eq!(Schedule::new(&longer).unwrap_err(), ScheduleError::StageCount(18));

    let mut swapped = spec_schedule();
    swapped.swap(0, 1);
    assert_eq!(Schedule::new(&swapped).unwrap_err(), ScheduleError::Order("WLNDFLWNDFLWNDF".to_string()));
}

#[test]
fn schedule_builder_refusal_stops_initialization() {
    let device = gpu_device();
    let mut config = EncoderConfig::new();
    config.backbone.schedule.retain(|&kind| kind != N);
    match config.init(&device) {
        Err(EncoderConfigError::Schedule(ScheduleError::MissingKinds(kinds))) => assert_eq!(kinds, vec![N]),
        other => panic!("expected a missing-kind error, got {:?}", other.map(|_| ())),
    }

    let config = Backbone15Config::new().with_schedule(vec![L, W, N, D, F]);
    assert_eq!(config.init(&device).unwrap_err(), EncoderConfigError::Schedule(ScheduleError::LngramCount(1)));

    let config = EncoderConfig::new().with_embedding(crate::FactorizedEmbeddingConfig::new().with_d_model(256));
    assert_eq!(
        config.validate().unwrap_err(),
        EncoderConfigError::Width { component: "embedding", width: 256, d_model: 512 }
    );
}
