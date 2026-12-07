//! Frozen Test 1 policy and receipts. Its incumbent logits and log-odds strengths
//! only nominate this fixed-checkpoint intervention.
use super::coupled::RevisionPolicy;
use super::*;
use crate::reverse::CoupledRelease;
use dre_relations::chain_circuit::ChainCall;
use dre_relations::coupled_revision::{
    CoupledAction, RepeatLogMasses, RepeatPenalty, UnitEvent, WeightedPass,
};
use serde_json::{Value, json};
use std::cell::RefCell;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayVariant {
    Coupled,
    Keep,
    Attribution,
    OldTemperature,
}

struct Capture {
    variant: ReplayVariant,
    events: Vec<Value>,
    names: BTreeMap<usize, String>,
    call: usize,
    masses: Vec<Vec<RepeatLogMasses>>,
    attributed: bool,
}

thread_local! {
    static REPLAY: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn with_replay<T>(variant: ReplayVariant, run: impl FnOnce() -> T) -> (T, Vec<Value>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            REPLAY.with(|cell| {
                cell.take();
            });
        }
    }
    REPLAY.with(|cell| {
        assert!(cell.borrow().is_none(), "test replay scopes are separate");
        *cell.borrow_mut() = Some(Capture {
            variant,
            events: Vec::new(),
            names: BTreeMap::new(),
            call: 0,
            masses: Vec::new(),
            attributed: false,
        });
    });
    let _reset = Reset;
    let result = run();
    let events = REPLAY.with(|cell| cell.take().expect("active replay").events);
    (result, events)
}

pub(super) fn policy() -> Option<Bridge> {
    REPLAY.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|capture| Bridge(capture.variant))
    })
}

pub(super) fn active() -> bool {
    policy().is_some()
}
pub(super) fn paired_attribution() -> bool {
    REPLAY.with(|cell| {
        cell.borrow().as_ref().is_some_and(|capture| {
            capture.variant == ReplayVariant::Attribution && !capture.attributed
        })
    })
}

pub(super) struct Bridge(ReplayVariant);

fn positive_log_odds(mass: RepeatLogMasses) -> Result<f32, String> {
    if [mass.event, mass.complement]
        .iter()
        .any(|value| value.is_nan() || *value == f64::INFINITY)
    {
        return Err("invalid mass in H162 Test 1 strength".into());
    }
    let strength = if mass.complement == f64::NEG_INFINITY {
        0.0
    } else {
        (mass.event - mass.complement).max(0.0) as f32
    };
    if !strength.is_finite() {
        return Err("nonfinite H162 Test 1 strength".into());
    }
    Ok(strength)
}

impl RevisionPolicy for Bridge {
    fn actions(
        &self,
        denoiser: &TripletDenoiser,
        pre: &TripletStep,
        state: &MaskedState,
        pass: Option<&ConditionPass>,
        rows: &[PrepassRow<'_>],
    ) -> Result<Vec<Vec<CoupledAction>>, String> {
        let _phase =
            dre_core::profile::component("h162_test1_incumbent_votes", || pre.hidden.device());
        let mut actions = rows
            .iter()
            .map(|row| vec![CoupledAction::Keep; row.host.slots])
            .collect::<Vec<_>>();
        if self.0 == ReplayVariant::Keep || rows.iter().all(|row| !row.host.has_predictions()) {
            return Ok(actions);
        }
        let pass = pass.ok_or("H162 Test 1 prediction has no conditioned prepass")?;
        let logits = denoiser
            .remask_logits(pre, state, pass, &state.held_rows(pre))?
            .inner()
            .into_data()
            .try_to_vec_as::<f32>()
            .map_err(|error| error.to_string())?;
        let stride = pre.hidden.dims()[1];
        for (row, actions) in rows.iter().zip(&mut actions) {
            let document = &pre.call.documents()[row.document];
            for (slot, action) in actions.iter_mut().enumerate() {
                let owner = document.row * stride + document.slots[slot];
                let score = |field: usize| logits[owner * CHAIN_FIELDS + field];
                let mut best = 0.0;
                for proposed in [
                    CoupledAction::SubjectPair,
                    CoupledAction::ObjectPair,
                    CoupledAction::WholeFact,
                ] {
                    let Some(release) = row.host.coupled_release(slot, proposed) else {
                        continue;
                    };
                    let gain = match proposed {
                        CoupledAction::Keep => unreachable!(),
                        CoupledAction::WholeFact => score(RELATION),
                        CoupledAction::SubjectPair | CoupledAction::ObjectPair => (1..CHAIN_FIELDS)
                            .filter(|&field| release.old[field].is_some())
                            .map(score)
                            .fold(f32::NEG_INFINITY, f32::max),
                    };
                    if !gain.is_finite() {
                        return Err("nonfinite H162 Test 1 action logit".into());
                    }
                    if gain > best {
                        best = gain;
                        *action = proposed;
                    }
                }
            }
        }
        Ok(actions)
    }

    fn penalties(
        &self,
        unit_law: &WeightedPass,
        events: &[Vec<UnitEvent>],
    ) -> Result<Vec<Vec<RepeatPenalty>>, String> {
        if events.iter().all(Vec::is_empty) {
            return Ok(vec![Vec::new(); events.len()]);
        }
        let masses = unit_law.repeat_log_masses(events);
        let strengths = events
            .iter()
            .zip(&masses)
            .map(|(events, masses)| {
                events
                    .iter()
                    .zip(masses)
                    .map(|(event, &mass)| {
                        let strength = positive_log_odds(mass)?;
                        Ok(RepeatPenalty {
                            event: event.clone(),
                            strength,
                        })
                    })
                    .collect()
            })
            .collect::<Result<Vec<Vec<_>>, String>>()?;
        REPLAY.with(|cell| {
            if let Some(capture) = cell.borrow_mut().as_mut() {
                capture.masses = masses;
            }
        });
        Ok(strengths)
    }

    fn uses_saved_laws(&self) -> bool {
        true
    }

    fn temperature(&self, old_temperature: f32) -> f32 {
        if self.0 == ReplayVariant::OldTemperature {
            old_temperature
        } else {
            1.0
        }
    }
}

pub(super) fn begin_content(call: usize, names: BTreeMap<usize, &str>) {
    REPLAY.with(|cell| {
        if let Some(capture) = cell.borrow_mut().as_mut() {
            capture.call = call;
            capture.names = names
                .into_iter()
                .map(|(row, name)| (row, name.to_owned()))
                .collect();
            capture.masses.clear();
        }
    });
}

fn digest(bytes: &[u8]) -> String {
    sha256(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn returns(
    releases: &[CoupledRelease],
    draw: &[[usize; CHAIN_FIELDS]],
    empty: usize,
) -> (usize, usize) {
    let same = releases
        .iter()
        .filter(|release| {
            release.old.iter().enumerate().all(|(field, old)| {
                old.is_none_or(|value| {
                    drawn_value(
                        draw,
                        empty,
                        FieldRef {
                            slot: release.slot,
                            field,
                        },
                    ) == value
                })
            })
        })
        .count();
    (same, releases.len() - same)
}

pub(super) fn record_content(
    step: &TripletStep,
    call: &ChainCall,
    law: &WeightedPass,
    evidence: &[ChainEvidence],
    uniforms: &ChainUniforms,
    rows: &[RowCall<'_>],
    releases: &[Vec<CoupledRelease>],
    events: &[Vec<UnitEvent>],
    repeats: &[Vec<RepeatPenalty>],
    drawn: &[Vec<[usize; CHAIN_FIELDS]>],
    scores: &[Option<Vec<f32>>],
    owners: &[Vec<usize>],
    reference: &FieldReference,
    alternate: Option<&TripletStep>,
    native: &WeightedPass,
) -> Result<(), String> {
    let device = step.hidden.device();
    let normalisers = law
        .log_evidence()
        .into_data()
        .try_to_vec_as::<f32>()
        .map_err(|error| error.to_string())?;
    if normalisers.iter().any(|value| !value.is_finite()) {
        return Err("H162 content has nonfinite total mass".into());
    }
    let attribution = if let Some(alternate) = alternate.filter(|_| paired_attribution()) {
        device.sync().map_err(|error| error.to_string())?;
        let score_arm = |call: &ChainCall| -> Result<_, String> {
            let started = Instant::now();
            let pass = WeightedPass::new(call, evidence, repeats);
            let draw = pass.sample_weighted(uniforms);
            let masses = pass.alone_log_probabilities(events);
            device.sync().map_err(|error| error.to_string())?;
            Ok((draw, masses, started.elapsed().as_secs_f64()))
        };
        let (repeated, log_mass, release_seconds) = score_arm(call)?;
        let repeated = repeated
            .documents
            .iter()
            .zip(owners)
            .map(|(sample, owners)| record_values(sample, owners, reference, step.no_relation))
            .collect::<Result<Vec<_>, _>>()?;
        if repeated != drawn {
            return Err("H162 shared variates changed the content draw".into());
        }
        let selected = rows.iter().map(|row| row.document).collect::<Vec<_>>();
        let alternate_call = alternate.call.documents_subset(&selected);
        let (zero_draw, zero_log_mass, zero_seconds) = score_arm(&alternate_call)?;
        let no_penalty = native.sample_weighted(uniforms);
        let zero_drawn = zero_draw
            .documents
            .iter()
            .zip(owners)
            .map(|(sample, owners)| record_values(sample, owners, reference, step.no_relation))
            .collect::<Result<Vec<_>, _>>()?;
        let no_penalty_drawn = no_penalty
            .documents
            .iter()
            .zip(owners)
            .map(|(sample, owners)| record_values(sample, owners, reference, step.no_relation))
            .collect::<Result<Vec<_>, _>>()?;
        Some((
            log_mass,
            zero_log_mass,
            zero_drawn,
            no_penalty_drawn,
            release_seconds,
            zero_seconds,
        ))
    } else {
        None
    };
    REPLAY.with(|cell| {
        let mut cell=cell.borrow_mut();
        let Some(capture)=cell.as_mut() else { return; };
        for (index,row) in rows.iter().enumerate() {
            let document=&capture.names[&row.document];
            let context_sha256=digest(format!("{:?}",evidence[index]).as_bytes());
            let draw_variates_sha256=digest(&uniforms.documents[index].iter().flat_map(|value|value.to_le_bytes()).collect::<Vec<_>>());
            let penalty_sha256=digest(format!("{:?}",repeats[index]).as_bytes());
            capture.events.push(json!({"kind":"h162_content","document":document,"call":capture.call,"trajectory":row.trajectory,
                "temperature":call.temperature(),"log_normalizer":normalisers[index],"context_sha256":context_sha256,
                "canonical_slot_probabilities":scores[index],
                "draw_variates_sha256":draw_variates_sha256,"old_events":format!("{:?}",events[index]),
                "strengths":repeats[index].iter().enumerate().map(|(event,repeat)| {
                    let previous=capture.masses.get(index).and_then(|row|row.get(event));
                    json!({"slot":repeat.event.slot,"unit":format!("{:?}",repeat.event.unit),"strength":repeat.strength,
                        "event_log_p":previous.map(|p|p.event),"complement_log_p":previous.map(|p|p.complement),
                        "has_alternative":previous.is_some_and(|p|p.complement.is_finite())})
                }).collect::<Vec<_>>()}));
            if let Some((log_mass,zero_log_mass,zero,unweighted,release_seconds,zero_seconds))=&attribution
                && !events[index].is_empty() {
                let points=owners[index].iter().map(|&owner|reference.legal_pairs(owner)).collect::<Vec<_>>();
                let legal_support_sha256=digest(format!("{points:?} {:?}",evidence[index]).as_bytes());
                let (same,changed)=returns(&releases[row.document],&drawn[index],step.no_relation);
                let (zero_same,zero_changed)=returns(&releases[row.document],&zero[index],step.no_relation);
                capture.events.push(json!({"kind":"h162_attribution","document":document,"call":capture.call,
                    "trajectory":row.trajectory,"context_sha256":context_sha256,"draw_variates_sha256":draw_variates_sha256,
                    "penalty_sha256":penalty_sha256,"legal_support_sha256":legal_support_sha256,
                    "timing_scope":"conditioned circuit construction, joint draw and old-event queries",
                    "arms":{"release_only":{"seconds":release_seconds,"released_units":events[index].len(),
                        "returned_same":same,"returned_changed":changed,"unit_event_log_p":log_mass[index]},
                        "zero_feedback":{"seconds":zero_seconds,"released_units":events[index].len(),
                        "returned_same":zero_same,"returned_changed":zero_changed,"unit_event_log_p":zero_log_mass[index]}},
                    "draw":drawn[index],"zero_feedback_draw":zero[index],"no_penalty_draw":unweighted[index]}));
            }
        }
        if attribution.is_some() { capture.attributed=true; }
    });
    Ok(())
}

pub(super) fn record_trajectory(
    document: &str,
    call: usize,
    trajectory: usize,
    births: &SlotBirthPlan,
    exit: Option<ExtractionExit>,
    releases: &[CoupledRelease],
    report: &CallReport,
    draw: &[[usize; CHAIN_FIELDS]],
    empty: usize,
    reference: &FieldReference,
    first_owner: usize,
    host: &TrajectoryState,
) {
    REPLAY.with(|cell| {
        let mut cell=cell.borrow_mut();
        let Some(capture)=cell.as_mut() else { return; };
        let terminal = exit.is_some();
        let fields = |value: &FieldRef|json!([value.slot,value.field]);
        let (same,changed)=returns(releases,draw,empty);
        capture.events.push(json!({"kind":"h162_trajectory","document":document,"call":call,"trajectory":trajectory,
            "first_newborn_id":births.first_newborn_id,"newborns":births.newborn_count,"next_level":births.next_level,
            "decision":format!("{:?}",births.kind),"exit":exit,"terminal":terminal,"terminal_draw":terminal,
            "cap_terminal":births.cap_terminal,"revision_continued":false,"same_returns":same,"changed_returns":changed,
            "released":report.remasked.iter().map(fields).collect::<Vec<_>>(),
            "committed":report.committed.iter().map(|(field,_)|fields(field)).collect::<Vec<_>>(),
            "deferred":report.deferred,"draw":draw}));
        let condition=host.condition();
        let mut tracked=report.remasked.iter().copied().chain(report.committed.iter().map(|(field,_)|*field)).collect::<BTreeSet<_>>();
        if draw.len()>9 {tracked.insert(FieldRef {slot:9,field:4});}
        for field in tracked {
            let owner=first_owner+field.slot;
            let newly_committed=report.committed.iter().any(|(committed,_)|*committed==field);
            let held=releases.iter().find(|release|release.slot==field.slot).and_then(|release|release.old[field.field])
                .or_else(||(!newly_committed).then(||condition.values.get(&field).copied().map(FieldValue::Value)).flatten());
            let byte=|value:Option<FieldValue>|match value {
                Some(FieldValue::Value(value)) if field.field!=RELATION=>reference.boundaries(owner).get(value).copied(),
                _=>None,
            };
            let returned=drawn_value(draw,empty,field);
            capture.events.push(json!({"kind":"h162_field_trace","document":document,"call":call,"trajectory":trajectory,
                "slot":field.slot,"field":field.field,"old":format!("{held:?}"),"value":format!("{returned:?}"),
                "held_byte":byte(held),"returned_byte":byte(Some(returned)),
                "released":report.remasked.contains(&field),"terminal":terminal}));
        }
    });
}

pub(super) fn record_readout(document: &str, call: usize, readout: &StepReadout, terminal: bool) {
    REPLAY.with(|cell| {
        if let Some(capture) = cell.borrow_mut().as_mut() {
            let emitted = readout
                .facts
                .iter()
                .filter(|fact| fact.emitted)
                .filter_map(|fact| {
                    let (subject, object) = (fact.subject_span?, fact.object_span?);
                    Some(json!([
                        [subject.start(), subject.end()],
                        fact.predicate_id,
                        [object.start(), object.end()]
                    ]))
                })
                .collect::<Vec<_>>();
            capture.events.push(
                json!({"kind":"h162_readout","document":document,"call":call,
                "emitted":emitted,"terminal":terminal}),
            );
        }
    });
}

#[test]
fn h162_test1_log_strength_uses_zero_on_singleton_support_cpu() {
    assert_eq!(
        positive_log_odds(RepeatLogMasses {
            event: 0.0,
            complement: f64::NEG_INFINITY
        })
        .unwrap(),
        0.0
    );
    assert_eq!(
        positive_log_odds(RepeatLogMasses {
            event: f64::NEG_INFINITY,
            complement: 0.0
        })
        .unwrap(),
        0.0
    );
    assert_eq!(
        positive_log_odds(RepeatLogMasses {
            event: -0.5,
            complement: -1000.5
        })
        .unwrap(),
        1000.0
    );
}
