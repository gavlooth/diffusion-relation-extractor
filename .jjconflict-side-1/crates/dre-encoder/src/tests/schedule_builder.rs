//! Schedule acceptance for the native twenty-block architecture.

use burn::prelude::Device;

use crate::{BackboneConfig, EncoderConfig, EncoderConfigError, OperatorKind, Schedule, ScheduleError, a5_schedule};

use OperatorKind::{KronHola as K, LocalAttention as L, LocalGlobalRelaySparse as H, Lngram as N, SwiGlu as F, Wavelet as W};

#[test]
fn schedule_builder_accepts_the_spec_schedule() {
    let schedule = Schedule::new(&a5_schedule()).expect("native schedule");
    assert_eq!(schedule.letters(), "LWNKFHWNKFKHHWNKFKHF");
    assert_eq!(schedule.kinds().len(), 20);
    assert_eq!(schedule.kinds()[0], L, "stage 1 has no relay input");
    for index in [5, 11, 12, 18] { assert_eq!(schedule.kinds()[index], H); }
    for (kind, count) in [(L, 1), (H, 4), (W, 3), (N, 3), (K, 5), (F, 4)] {
        assert_eq!(schedule.count(kind), count, "{kind:?}");
    }
}

#[test]
fn schedule_builder_refuses_missing_operator_kinds() {
    let without_kron: Vec<OperatorKind> = a5_schedule().into_iter().filter(|&kind| kind != K).collect();
    let error = Schedule::new(&without_kron).unwrap_err();
    assert_eq!(error, ScheduleError::MissingKinds(vec![K]));
    let message = error.to_string();
    println!("{message}");
    assert!(message.contains("K (KronHola)"), "the error names the missing kind: {message}");

    let only_three_kinds: Vec<OperatorKind> = (0..5).flat_map(|_| [L, W, N]).collect();
    assert_eq!(Schedule::new(&only_three_kinds).unwrap_err(), ScheduleError::MissingKinds(vec![K, F, H]));
    assert_eq!(Schedule::new(&[]).unwrap_err(), ScheduleError::MissingKinds(OperatorKind::ALL.to_vec()));
}

#[test]
fn schedule_builder_refuses_other_lngram_and_swiglu_counts() {
    let mut four_lngram = a5_schedule();
    four_lngram[1] = N;
    assert_eq!(Schedule::new(&four_lngram).unwrap_err(), ScheduleError::LngramCount(4));

    let mut two_lngram = a5_schedule();
    two_lngram[14] = W;
    assert_eq!(Schedule::new(&two_lngram).unwrap_err(), ScheduleError::LngramCount(2));

    let mut three_swiglu = a5_schedule();
    three_swiglu[9] = L;
    assert_eq!(Schedule::new(&three_swiglu).unwrap_err(), ScheduleError::SwiGluCount(3));

    // Replacing the only local attention operator: the missing-kind check runs before the count checks.
    let mut without_local = a5_schedule();
    without_local[0] = F;
    assert_eq!(Schedule::new(&without_local).unwrap_err(), ScheduleError::MissingKinds(vec![L]));

    // Three non-FFN operators become F; every operator kind still occurs.
    let mut seven_swiglu = a5_schedule();
    for index in [6, 8, 13] {
        seven_swiglu[index] = F;
    }
    assert_eq!(Schedule::new(&seven_swiglu).unwrap_err(), ScheduleError::SwiGluCount(7));
    // An extra FFN after each mixer is not the native schedule.
    let hidden_ffns: Vec<OperatorKind> = a5_schedule()
        .into_iter()
        .flat_map(|kind| if kind == F { vec![F] } else { vec![kind, F] })
        .collect();
    assert_eq!(Schedule::new(&hidden_ffns).unwrap_err(), ScheduleError::SwiGluCount(20));
}

#[test]
fn schedule_builder_refuses_other_stage_counts_and_orders() {
    let mut longer = a5_schedule();
    longer.extend([L, W, K]);
    assert_eq!(Schedule::new(&longer).unwrap_err(), ScheduleError::StageCount(23));

    let mut swapped = a5_schedule();
    swapped.swap(0, 1);
    assert_eq!(Schedule::new(&swapped).unwrap_err(), ScheduleError::Order("WLNKFHWNKFKHHWNKFKHF".to_string()));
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

    let mut too_few_lngrams = a5_schedule();
    too_few_lngrams[14] = W;
    let config = BackboneConfig::new().with_schedule(too_few_lngrams);
    assert_eq!(config.init(&device).unwrap_err(), EncoderConfigError::Schedule(ScheduleError::LngramCount(2)));

    let config = EncoderConfig::new().with_embedding(crate::FactorizedEmbeddingConfig::new().with_d_model(256));
    assert_eq!(
        config.validate().unwrap_err(),
        EncoderConfigError::Width { component: "embedding", width: 256, d_model: 512 }
    );
    let config = EncoderConfig::new().with_backbone(
        BackboneConfig::new().with_relay_init(dre_ohc::RelayStreamInitConfig::new().with_relay_slots(8)),
    );
    assert_eq!(config.validate().unwrap_err(), EncoderConfigError::RelaySlots(8));

    let config = EncoderConfig::new().with_backbone(
        BackboneConfig::new().with_relay_attention(
            dre_attention::LocalGlobalRelayAttentionConfig::new().with_radius(64),
        ),
    );
    assert_eq!(config.validate().unwrap_err(), EncoderConfigError::RelayRadius(64));
}
