//! A paired keep/reopen draw from one scheduled own-trajectory call.
use super::*;
use crate::extract::PrepassRow;
use crate::reverse::{CoupledRelease, TrajectoryState};
use dre_relations::chain_circuit::ChainUniforms;
use dre_relations::coupled_revision::{CoupledAction, UnitEvent};
use dre_relations::slot_born::SlotBirthPlan;
use dre_relations::triplet_head::{
    REVISION_ACTIONS, RevisionPredictions, SoftMask, TripletStep, legal_revision_actions,
};
use rand::{
    Rng, SeedableRng,
    distr::{Distribution, Uniform},
    rngs::StdRng,
};

type Span = [usize; 2];
type Fact = (usize, Span, Span);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NegativeEndpoint {
    Entity(usize),
    Span(Span),
}

enum Judgement {
    Gold(usize),
    Negative(NegativeEndpoint, NegativeEndpoint),
    Unknown,
}

/// Index role spans independently, without expanding products of mention aliases.
struct JudgedFacts {
    gold: BTreeMap<usize, Vec<(usize, [BTreeSet<Span>; 2])>>,
    negative: BTreeMap<(usize, Span), BTreeSet<Span>>,
    entities_by_span: BTreeMap<Span, Option<usize>>,
    gold_count: usize,
    complete: bool,
}

impl JudgedFacts {
    fn new(
        gold: &[GoldTriplet],
        absent: &[TupleSet],
        complete: bool,
        record: &crate::data::Record,
        reference: &FieldReference,
        owner: usize,
    ) -> Self {
        let span = |pair: &EndpointPair| {
            let bytes = reference.boundaries(owner);
            Some([
                bytes[reference.canonical_index(owner, pair[0])?],
                bytes[reference.canonical_index(owner, pair[1])?],
            ])
        };
        let mut gold_rows = BTreeMap::<usize, Vec<_>>::new();
        for (index, fact) in gold.iter().enumerate() {
            gold_rows.entry(fact.label).or_default().push((
                index,
                fact.roles()
                    .map(|role| role.iter().filter_map(&span).collect()),
            ));
        }
        let mut negative = BTreeMap::<(usize, Span), BTreeSet<Span>>::new();
        for set in absent {
            let objects = set
                .objects
                .iter()
                .filter_map(&span)
                .collect::<BTreeSet<_>>();
            for &relation in &set.relations {
                for subject in set.subjects.iter().filter_map(&span) {
                    negative
                        .entry((relation, subject))
                        .or_default()
                        .extend(&objects);
                }
            }
        }
        // Only exact, unambiguous aliases share an identity. Checked raw spans can also
        // refer to material outside the curated entity inventory.
        let mut entities_by_span = BTreeMap::new();
        if complete || !negative.is_empty() {
            for (entity, record_entity) in record.entities.iter().enumerate() {
                for mention in &record_entity.mentions {
                    let owner = entities_by_span
                        .entry([mention.start, mention.end])
                        .or_insert(Some(entity));
                    if *owner != Some(entity) {
                        *owner = None;
                    }
                }
            }
        }
        Self {
            gold: gold_rows,
            negative,
            entities_by_span,
            gold_count: gold.len(),
            complete,
        }
    }

    fn judgement(&self, fact: Fact) -> Judgement {
        let (relation, subject, object) = fact;
        if let Some((id, _)) =
            self.gold
                .get(&relation)
                .into_iter()
                .flatten()
                .find(|(_, [subjects, objects])| {
                    subjects.contains(&subject) && objects.contains(&object)
                })
        {
            Judgement::Gold(*id)
        } else if self.complete
            || self
                .negative
                .get(&(relation, subject))
                .is_some_and(|objects| objects.contains(&object))
        {
            let key = |span| {
                self.entities_by_span
                    .get(&span)
                    .copied()
                    .flatten()
                    .map_or(NegativeEndpoint::Span(span), NegativeEndpoint::Entity)
            };
            Judgement::Negative(key(subject), key(object))
        } else {
            Judgement::Unknown
        }
    }

    fn utility(&self, facts: &[Option<Fact>], intervened: usize) -> (f64, bool) {
        let mut true_facts = BTreeSet::new();
        let mut false_facts = BTreeSet::new();
        let mut judged = false;
        for (slot, &fact) in facts.iter().enumerate() {
            let Some(fact) = fact else {
                continue;
            };
            match self.judgement(fact) {
                Judgement::Gold(identity) => {
                    true_facts.insert(identity);
                }
                Judgement::Negative(subject, object) => {
                    false_facts.insert((fact.0, subject, object));
                }
                Judgement::Unknown => continue,
            }
            judged |= slot == intervened;
        }
        let denominator = true_facts.len() + false_facts.len() + self.gold_count;
        let f1 = if denominator == 0 {
            1.0
        } else {
            (2 * true_facts.len()) as f64 / denominator as f64
        };
        (f1, judged)
    }

    fn difference(
        &self,
        kept: &[Option<Fact>],
        revised: &[Option<Fact>],
        intervened: usize,
    ) -> Option<f64> {
        let (kept, kept_judged) = self.utility(kept, intervened);
        let (revised, revised_judged) = self.utility(revised, intervened);
        (self.complete || kept_judged || revised_judged).then_some(revised - kept)
    }
}

fn canonical_facts(
    draw: &[[usize; CHAIN_FIELDS]],
    owners: &[usize],
    reference: &FieldReference,
    no_relation: usize,
) -> Vec<Option<Fact>> {
    draw.iter()
        .zip(owners)
        .map(|(&[relation, ss, se, os, oe], &owner)| {
            if relation == no_relation {
                return None;
            }
            let bytes = reference.boundaries(owner);
            let (ss, se, os, oe) = (
                *bytes.get(ss)?,
                *bytes.get(se)?,
                *bytes.get(os)?,
                *bytes.get(oe)?,
            );
            (ss < se && os < oe).then_some((relation, [ss, se], [os, oe]))
        })
        .collect()
}

fn teacher_rng(key: u64, call: usize, purpose: &[u8]) -> StdRng {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"H162 paired revision");
    hash.update(key.to_le_bytes());
    hash.update((call as u64).to_le_bytes());
    hash.update(purpose);
    StdRng::from_seed(hash.finalize().into())
}

struct Intervention {
    row: usize,
    slot: usize,
    action: usize,
    legal_count: usize,
}

impl Intervention {
    fn probability(&self) -> f64 {
        1.0 / self.legal_count as f64
    }
    fn weight(&self) -> f64 {
        (1.0 / self.legal_count as f64) / self.probability()
    }
}

pub(super) struct PairedInterventions {
    picks: Vec<Intervention>,
    kept: MaskedState,
    reopened: MaskedState,
    releases: Vec<Vec<CoupledRelease>>,
    gains: Tensor<1>,
    strengths: Tensor<1>,
    strength_values: Vec<f32>,
    uniforms: ChainUniforms,
}

impl PairedInterventions {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        pre: &TripletStep,
        state: &MaskedState,
        trajectories: &[TrajectoryState],
        documents: &[usize],
        owners: &[usize],
        predictions: &RevisionPredictions,
        plans: &[SlotBirthPlan],
        ordinary_mask: Option<&SoftMask>,
        soft_rows: &[usize],
        docs: &[Occurrence],
        calls: &[usize],
    ) -> Result<Option<Self>, String> {
        let _phase = profile::phase("paired_intervention", || {
            pre.hidden.device().without_autodiff()
        });
        let chain = pre.call.documents();
        let queries = pre.hidden.dims()[1];
        let mut picks = Vec::new();
        let mut chain_indices = Vec::new();
        let mut prediction_indices = Vec::new();
        let mut uniforms = ChainUniforms {
            documents: Vec::new(),
        };
        for &document in documents {
            let item = &chain[document];
            let row = item.row;
            let legal = item
                .slots
                .iter()
                .enumerate()
                .flat_map(|(slot, &physical_slot)| {
                    let owner = row * queries + physical_slot;
                    legal_revision_actions(state, owner)
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, legal)| legal)
                        .map(move |(action, _)| (slot, action, owner))
                })
                .collect::<Vec<_>>();
            if legal.is_empty() {
                continue;
            }
            let mut rng = teacher_rng(docs[row].key, calls[row], b"action");
            let uniform =
                Uniform::new(0, legal.len()).expect("at least one eligible sampled action");
            let (slot, action, owner) = legal[uniform.sample(&mut rng)];
            let owner_index = owners
                .binary_search(&owner)
                .map_err(|_| "teacher action has no head prediction")?;
            picks.push(Intervention {
                row,
                slot,
                action,
                legal_count: legal.len(),
            });
            chain_indices.push(document);
            prediction_indices.push(owner_index * REVISION_ACTIONS.len() + action);
            let mut rng = teacher_rng(docs[row].key, calls[row], b"ffbs");
            let width = item.slots.len() + plans[row].newborn_count;
            uniforms.documents.push(
                (0..ChainUniforms::per_document(width))
                    .map(|_| rng.random())
                    .collect(),
            );
        }
        if picks.is_empty() {
            return Ok(None);
        }
        let device = predictions.gains.device();
        let indices = pointer_indices(prediction_indices, &device);
        let gains = predictions
            .gains
            .clone()
            .flatten::<1>(0, 1)
            .select(0, indices.clone());
        let strengths = predictions
            .strengths
            .clone()
            .flatten::<1>(0, 1)
            .select(0, indices);
        let strength_values = host(strengths.clone().inner());
        let mut reopened = state.clone();
        let reference = state.reference();
        let own_soft_rows = picks
            .iter()
            .map(|pick| pick.row)
            .filter(|row| soft_rows.contains(row))
            .collect::<Vec<_>>();
        let mut kept = state.clone();
        if let Some(mask) = ordinary_mask {
            kept.set_soft_mask_rows(mask.clone(), &own_soft_rows);
        }
        let kept = kept.detached_for(false);
        let mut nominations = vec![Vec::new(); chain.len()];
        for (index, pick) in picks.iter().enumerate() {
            nominations[chain_indices[index]].push(coupled::Nomination {
                slot: pick.slot,
                action: REVISION_ACTIONS[pick.action],
                strength: strength_values[index],
            });
        }
        let mut hosts = picks
            .iter()
            .map(|pick| trajectories[pick.row].clone())
            .collect::<Vec<_>>();
        let mut teacher_rows = hosts
            .iter_mut()
            .zip(picks.iter().zip(chain_indices.iter()))
            .map(|(host, (pick, &document))| PrepassRow {
                document,
                host,
                births: &plans[pick.row],
            })
            .collect::<Vec<_>>();
        // Ordinary soft feedback was already installed on the snapshot. All fields outside
        // the selected unit use that same evidence in both arms.
        let opening = coupled::open(
            pre,
            &mut reopened,
            reference,
            &mut teacher_rows,
            &nominations,
            ordinary_mask,
            &own_soft_rows,
        )?;
        drop(teacher_rows);
        for (index, (pick, reopened_host)) in picks.iter().zip(&mut hosts).enumerate() {
            let mut kept_host = trajectories[pick.row].clone();
            let rng = teacher_rng(docs[pick.row].key, calls[pick.row], b"births");
            kept_host.append_births(&plans[pick.row], &mut rng.clone())?;
            reopened_host.append_births(&plans[pick.row], &mut rng.clone())?;
            #[cfg(test)]
            for slot in plans[pick.row].first_newborn_id..kept_host.slots {
                for field in 0..CHAIN_FIELDS {
                    let at = dre_relations::chain_circuit::FieldRef { slot, field };
                    assert_eq!(kept_host.reveal_level(at), reopened_host.reveal_level(at));
                }
            }
            debug_assert_eq!(kept_host.slots, reopened_host.slots);
            debug_assert_eq!(
                ChainUniforms::per_document(kept_host.slots),
                uniforms.documents[index].len()
            );
        }
        let releases = chain_indices
            .iter()
            .map(|&document| opening.releases[document].clone())
            .collect();
        reopened = reopened.detached_for(false);
        Ok(Some(Self {
            picks,
            kept,
            reopened,
            releases,
            gains,
            strengths,
            strength_values,
            uniforms,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn loss(
        self,
        denoiser: &dre_relations::triplet_head::TripletDenoiser,
        cache: &TripletSourceCache,
        relations: &Tensor<2>,
        layout: &DocumentLayout,
        source: &SourcePointerContext,
        allowed: &[(usize, usize, Vec<usize>)],
        pointer_documents: &[SourcePointerDocument<'_>],
        docs: &[Occurrence],
        batch: &[BatchDocument],
        examples: &[ProductionExample],
        after: &[usize],
        placements: &[Vec<Option<(usize, usize)>>],
        absences: &[Vec<TupleSet>],
        seed: u64,
        no_relation: usize,
        metric: &mut [f32; JOINT_METRIC_WIDTH],
    ) -> Result<Tensor<1>, String> {
        use DenoisingMetric as M;
        let _phase = profile::phase("paired_intervention", || {
            relations.device().without_autodiff()
        });
        let originals = self.picks.iter().map(|pick| pick.row).collect::<Vec<_>>();
        let source = source.without_autodiff();
        let scope = ExposureRows::new(originals, layout, &source, allowed, pointer_documents)?;
        let frame = scope.slots(after, relations.dims()[0], no_relation)?;
        let rows = scope
            .originals
            .iter()
            .copied()
            .enumerate()
            .map(|(local, original)| (original, local))
            .collect::<Vec<_>>();
        let cache = exposure_cache(&cache.without_autodiff(), &scope);
        let plain_relations = relations.clone().inner();
        let indices = (0..rows.len()).collect::<Vec<_>>();
        let step = |state: &MaskedState| {
            denoiser.step(
                &frame.plan,
                &frame.slots,
                &cache,
                &frame.context,
                &plain_relations,
                &frame.domains,
                state,
                &frame.reference,
                1.0,
            )
        };
        let kept_facts = {
            let kept =
                frame.take_states(relations.dims()[0], no_relation, &[(&self.kept, &rows)])?;
            let step = step(&kept)?;
            let empty_releases = vec![Vec::new(); rows.len()];
            let law =
                coupled::content_law(&step, &kept, &frame.reference, &indices, &empty_releases)?;
            let draw = law.draw(&self.uniforms, &frame.reference, no_relation)?;
            draw.drawn
                .iter()
                .zip(&law.owners)
                .map(|(values, owners)| {
                    canonical_facts(values, owners, &frame.reference, no_relation)
                })
                .collect::<Vec<_>>()
        };
        let reopened =
            frame.take_states(relations.dims()[0], no_relation, &[(&self.reopened, &rows)])?;
        let step = step(&reopened)?;
        let law =
            coupled::content_law(&step, &reopened, &frame.reference, &indices, &self.releases)?;
        let draw = law.draw(&self.uniforms, &frame.reference, no_relation)?;
        let mut coefficient = vec![0.0; rows.len()];
        let mut deltas = vec![0.0; rows.len()];
        let mut gain_weights = vec![0.0; rows.len()];
        let gains = host(self.gains.clone().inner());
        let mut events = Vec::with_capacity(rows.len());
        for (local, pick) in self.picks.iter().enumerate() {
            let doc = &docs[pick.row];
            let owners = &law.owners[local];
            let owner = owners[pick.slot];
            let revised =
                canonical_facts(&draw.drawn[local], owners, &frame.reference, no_relation);
            let judgements = JudgedFacts::new(
                &doc.gold,
                &absences[pick.row],
                doc.complete,
                &examples[batch[pick.row].index].record,
                &frame.reference,
                owner,
            );
            let delta = judgements.difference(&kept_facts[local], &revised, pick.slot);
            let weight = pick.weight() as f32;
            for (key, value) in [
                (M::RevisionEligibleDocuments, 1.0),
                (M::RevisionInterventions, 1.0),
                (
                    [
                        M::RevisionSubjectPair,
                        M::RevisionObjectPair,
                        M::RevisionWholeFact,
                    ][pick.action],
                    1.0,
                ),
                (M::RevisionProbability, pick.probability() as f32),
                (M::RevisionWeight, weight),
                (M::RevisionStrengthSum, self.strength_values[local]),
                (M::RevisionPartialPairs, u8::from(!doc.complete) as f32),
                (
                    M::RevisionPartialUnjudgedPairs,
                    u8::from(delta.is_none()) as f32,
                ),
            ] {
                metric[key as usize] += value;
            }
            profile::phase_values(
                "revision_sample",
                &[
                    pick.action as f32,
                    pick.legal_count as f32,
                    pick.probability() as f32,
                    weight,
                ],
            );
            if let Some(delta) = delta {
                let error = gains[local] - delta as f32;
                if !error.is_finite() {
                    return Err("nonfinite paired revision gain error".into());
                }
                deltas[local] = delta as f32;
                gain_weights[local] = weight;
                metric[M::RevisionApplicablePairs as usize] += 1.0;
                metric[M::RevisionSignedUtility as usize] += weight * delta as f32;
                metric[M::RevisionGainSquaredError as usize] += weight * error * error;
                metric[M::InformativeGainPairs as usize] += u8::from(error != 0.0) as f32;
            }
            let release = &self.releases[local][0];
            let repeat = &law.repeats[local][0].event;
            let target = gold_unit(
                &reopened,
                owner,
                release,
                doc,
                placements[pick.row][pick.slot],
                seed,
                no_relation,
            );
            events.push(target.map_or_else(Vec::new, |gold| vec![(repeat.clone(), gold)]));
        }
        let partitions = law.law.strength_partitions(&events);
        for (local, pairs) in partitions.into_iter().enumerate() {
            if let Some(partitions) = pairs.into_iter().next().flatten() {
                let gradient = partitions.detached_gradient();
                let nll = partitions.single_unit_nll();
                if !gradient.is_finite() || !nll.is_finite() {
                    return Err("nonfinite paired revision strength partition".into());
                }
                coefficient[local] = gradient as f32 * self.picks[local].weight() as f32;
                metric[M::RevisionStrengthTargets as usize] += 1.0;
                metric[M::InformativeStrengthPairs as usize] +=
                    u8::from(coefficient[local] != 0.0) as f32;
                metric[M::RevisionUnitNll as usize] += nll as f32;
                metric[M::RevisionStrengthSurrogate as usize] +=
                    coefficient[local] * self.strength_values[local];
            } else {
                metric[M::RevisionStrengthSkipped as usize] += 1.0;
            }
        }
        let device = self.gains.device();
        let values = |items: &[f32]| Tensor::<1>::from_floats(items, &device);
        let gain_loss = (self.gains - values(&deltas)).square() * values(&gain_weights);
        let strength_loss = self.strengths * values(&coefficient);
        Ok((gain_loss + strength_loss).sum())
    }
}

/// One compatible alias of the placed gold identity, projected to the sampled unit.
fn gold_unit(
    state: &MaskedState,
    owner: usize,
    release: &CoupledRelease,
    doc: &Occurrence,
    placement: Option<(usize, usize)>,
    seed: u64,
    no_relation: usize,
) -> Option<UnitEvent> {
    let mut fields = [const { FieldEvidence::Hidden }; CHAIN_FIELDS];
    if let Some((fact_index, _)) = placement {
        let fact = &doc.gold[fact_index];
        let shown = state.owner_conditioning(owner);
        if !agrees_with_fact(state, owner, fact, &shown) {
            return None;
        }
        let [subjects, objects] = [0, 1].map(|role| {
            agreeing_role_aliases(
                state,
                owner,
                fact.roles()[role],
                ROLE_FIELDS[role].map(|field| shown[field]),
            )
            .collect::<Vec<_>>()
        });
        let rank = drawn_alias(seed, doc.key, fact_index, subjects.len() * objects.len());
        let assignment =
            fact.assignment(fact.alias_rank(fact.alias_indices(rank, &subjects, &objects)));
        if release.members[0] {
            fields[0] = FieldEvidence::Values(vec![assignment.relation]);
        }
        for (index, point) in assignment.endpoints.into_iter().enumerate() {
            if release.members[index + 1] {
                let reference = state.reference();
                let canonical = reference.canonical_index(owner, point)?;
                fields[index + 1] =
                    FieldEvidence::EndpointValues(reference.aliases(owner, canonical).to_vec());
            }
        }
    } else if doc.complete && release.action == CoupledAction::WholeFact && release.members[0] {
        fields[0] = FieldEvidence::Values(vec![no_relation]);
    } else {
        return None;
    }
    Some(UnitEvent {
        slot: release.slot,
        unit: release.kind(),
        fields,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reverse::FieldValue;

    #[test]
    fn paired_revision_scores_aliases_checked_negatives_and_partial_unknowns_cpu() {
        let gold = (0, [0, 1], [9, 10]);
        let alias = (0, [1, 2], [9, 10]);
        let known_false = (1, [0, 1], [9, 10]);
        let negative_alias = (1, [1, 2], [9, 10]);
        let unknown = (2, [1, 2], [9, 10]);
        let scorer = JudgedFacts {
            gold: BTreeMap::from([(
                0,
                vec![(
                    0,
                    [BTreeSet::from([[0, 1], [1, 2]]), BTreeSet::from([[9, 10]])],
                )],
            )]),
            negative: BTreeMap::from([
                ((1, [0, 1]), BTreeSet::from([[9, 10]])),
                ((1, [1, 2]), BTreeSet::from([[9, 10]])),
            ]),
            entities_by_span: BTreeMap::from([
                ([0, 1], Some(0)),
                ([1, 2], Some(0)),
                ([9, 10], Some(1)),
            ]),
            complete: false,
            gold_count: 1,
        };
        assert_eq!(
            scorer.utility(
                &[
                    Some(gold),
                    Some(alias),
                    Some(known_false),
                    Some(negative_alias)
                ],
                2
            ),
            (2.0 / 3.0, true)
        );
        assert_eq!(
            scorer.difference(&[Some(gold)], &[Some(unknown)], 0),
            Some(-1.0)
        );
        assert_eq!(
            scorer.difference(&[Some(unknown)], &[Some(alias)], 0),
            Some(1.0)
        );
        assert_eq!(scorer.difference(&[Some(unknown)], &[None], 0), None);
        assert_eq!(
            scorer.difference(&[Some(gold), Some(unknown)], &[Some(known_false), None], 1),
            None
        );
        let complete = JudgedFacts {
            complete: true,
            ..scorer
        };
        assert_eq!(complete.difference(&[None], &[None], 0), Some(0.0));
        assert_eq!(
            complete.utility(&[Some(gold), Some(unknown), Some((2, [0, 1], [9, 10]))], 2),
            (2.0 / 3.0, true)
        );
    }

    #[test]
    fn paired_revision_gold_unit_respects_surviving_supplied_pins_cpu() {
        use dre_relations::field_state::FieldConstraint;
        let fact = test_gold(
            [0, 1, 0],
            vec![RawAlternative {
                tokens: [0, 0, 0, 1, 1],
                bytes: [0, 1, 0, 1],
            }],
        );
        let good = fact.assignment(0);
        let release = CoupledRelease {
            slot: 0,
            action: CoupledAction::SubjectPair,
            members: [false, true, false, false, false],
            old: [None, Some(FieldValue::Value(0)), None, None, None],
            strength: 0.5,
        };
        let row = Occurrence {
            key: 31,
            sampled_level: 0.25,
            soft: true,
            own: true,
            gold: vec![fact],
            complete: false,
            order: vec![(0, 0.5)],
            survivors: vec![],
            overflow: false,
        };
        let state_with_relation = |relation| {
            let assignment = FieldAssignment {
                relation,
                endpoints: good.endpoints,
            };
            super::super::tests::supplied_state(
                3,
                &[None],
                &[[false; CHAIN_FIELDS]],
                &[Some(FieldConstraint {
                    values: assignment,
                    known: [true, false, true, false, false],
                })],
            )
        };
        let good_state = state_with_relation(0);
        let event = gold_unit(&good_state, 0, &release, &row, Some((0, 0)), 3, 2).unwrap();
        assert_eq!(
            event.fields[1],
            FieldEvidence::EndpointValues(
                good_state
                    .reference()
                    .aliases(
                        0,
                        good_state
                            .reference()
                            .canonical_index(0, good.endpoints[0])
                            .unwrap()
                    )
                    .to_vec()
            )
        );
        assert!(
            event
                .fields
                .iter()
                .enumerate()
                .all(|(field, value)| field == 1 || matches!(value, FieldEvidence::Hidden))
        );
        assert!(
            gold_unit(
                &state_with_relation(1),
                0,
                &release,
                &row,
                Some((0, 0)),
                3,
                2
            )
            .is_none()
        );
        assert!(gold_unit(&good_state, 0, &release, &row, None, 3, 2).is_none());
    }

    #[test]
    fn paired_revision_reuses_semantic_birth_and_draw_variates_cpu() {
        let uniforms = |call, purpose| {
            let mut rng = teacher_rng(51, call, purpose);
            (0..ChainUniforms::per_document(2))
                .map(|_| rng.random::<f64>())
                .collect::<Vec<_>>()
        };
        assert_eq!(uniforms(7, b"ffbs"), uniforms(7, b"ffbs"));
        assert_ne!(uniforms(7, b"ffbs"), uniforms(8, b"ffbs"));
        assert_ne!(uniforms(7, b"ffbs"), uniforms(7, b"births"));
        let selected = Intervention {
            row: 2,
            slot: 1,
            action: 0,
            legal_count: 3,
        };
        assert_eq!(selected.probability(), 1.0 / 3.0);
        assert_eq!(selected.weight(), 1.0);
    }
}
