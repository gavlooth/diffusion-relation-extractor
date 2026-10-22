//! Schedule acceptance for the corrected 15-stage architecture.

use burn::prelude::Device;

use crate::{Backbone15Config, EncoderConfig, EncoderConfigError, OperatorKind, Schedule, ScheduleError, spec_schedule};

use OperatorKind::{Gdn2 as D, LocalAttention as L, LocalGlobalRelaySparse as H, Lngram as N, SwiGlu as F, Wavelet as W};

#[test]
fn schedule_builder_accepts_the_spec_schedule() {
    let schedule = Schedule::new(&spec_schedule()).expect("spec schedule");
    assert_eq!(schedule.letters(), "LWNDFHWNDFHWNDF");
    assert_eq!(schedule.kinds().len(), 15);
    assert_eq!(schedule.kinds()[0], L, "stage 1 has no relay input");
    assert_eq!(schedule.kinds()[5], H, "stage 6 is relay sparse attention");
    assert_eq!(schedule.kinds()[10], H, "stage 11 is relay sparse attention");
    assert_eq!(schedule.count(L), 1);
    assert_eq!(schedule.count(H), 2);
    for kind in [W, N, D, F] {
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
    assert_eq!(Schedule::new(&only_three_kinds).unwrap_err(), ScheduleError::MissingKinds(vec![D, F, H]));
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

    // Replacing the only local attention operator: the missing-kind check runs before the count checks.
    let mut without_local = spec_schedule();
    without_local[0] = F;
    assert_eq!(Schedule::new(&without_local).unwrap_err(), ScheduleError::MissingKinds(vec![L]));

    // Six SwiGLUs is refused even though every kind is still present: two wavelet and one GDN-2 operator become F.
    let mut six_swiglu = spec_schedule();
    for index in [6, 8, 11] {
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
    assert_eq!(Schedule::new(&swapped).unwrap_err(), ScheduleError::Order("WLNDFHWNDFHWNDF".to_string()));
}

#[test]
fn schedule_builder_refusal_stops_initialization() {
    let device = Device::ndarray();
    let mut config = EncoderConfig::new();
    config.backbone.schedule.retain(|&kind| kind != N);
    match config.init(&device) {
        Err(EncoderConfigError::Schedule(ScheduleError::MissingKinds(kinds))) => assert_eq!(kinds, vec![N]),
        other => panic!("expected a missing-kind error, got {:?}", other.map(|_| ())),
    }

    let mut too_few_lngrams = spec_schedule();
    too_few_lngrams[12] = W;
    let config = Backbone15Config::new().with_schedule(too_few_lngrams);
    assert_eq!(config.init(&device).unwrap_err(), EncoderConfigError::Schedule(ScheduleError::LngramCount(2)));

    let config = EncoderConfig::new().with_embedding(crate::FactorizedEmbeddingConfig::new().with_d_model(256));
    assert_eq!(
        config.validate().unwrap_err(),
        EncoderConfigError::Width { component: "embedding", width: 256, d_model: 512 }
    );
    let config = EncoderConfig::new().with_backbone(
        Backbone15Config::new().with_relay_init(dre_ohc::RelayStreamInitConfig::new().with_relay_slots(8)),
    );
    assert_eq!(config.validate().unwrap_err(), EncoderConfigError::RelaySlots(8));

    let config = EncoderConfig::new().with_backbone(
        Backbone15Config::new().with_relay_attention(
            dre_attention::LocalGlobalRelayAttentionConfig::new().with_radius(64),
        ),
    );
    assert_eq!(config.validate().unwrap_err(), EncoderConfigError::RelayRadius(64));
}
