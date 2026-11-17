//! Validation-only teacher-forced gold likelihood on one extracted document's actual step frames.
//!
//! Gold targets, frozen first-step matching and canonical observed-event probabilities are shared
//! with training. These are fixed-event likelihood diagnostics, not noisy direct-bound estimates.
//! Nothing here samples or changes extraction state or output.
use super::*;
use std::time::Instant;
use dre_relations::pointer::PointerEndpoint;
use dre_relations::triplet_head::{GpuCandidatePool, TripletStep};

/// Steps whose factor ranks enumerate every value of each factor.
const RANKED_STEPS: [usize; 2] = [1, dre_relations::triplet_head::TRIPLET_STEPS];
/// Alternative rows per circuit call; the indexed contraction keeps about 0.5 KiB per row.
const EVENT_ROWS_PER_CALL: usize = 65536;

type EventSpec = (usize, Vec<CanonicalRawAlternative>, [bool; 5]);

fn prefix_known(fields: usize) -> [bool; 5] { std::array::from_fn(|field| field < fields) }

/// One gold triple at one step. Log-probabilities are natural logarithms; zero probability
/// serializes as null, and so does a factor that conditions on a zero-probability prefix.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct GoldFactorStep {
    pub step: usize,
    /// Slot with the most probable complete gold event (lowest slot on ties).
    pub best_slot: usize,
    pub joint_log_p: f32,
    pub factor_log_p: [f32; 5],
    /// First and last steps only: rank of the best gold value among nonzero-probability values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factor_rank: Option<[Option<u32>; 5]>,
    /// First and last steps only: number of values with nonzero probability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factor_support: Option<[u32; 5]>,
    /// Slot fixed by training's step-one circuit matching.
    pub training_slot: usize,
    /// Natural log-probability of the same complete gold-alternative event, not a per-factor mean.
    pub training_joint_log_p: f32,
    pub training_factor_log_p: [f32; 5],
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GoldTripleLikelihood {
    /// `[subject entity, object entity, label]`.
    pub triple: [usize; 3],
    pub steps: Vec<GoldFactorStep>,
}

#[derive(Debug,Clone,Serialize)]
pub(crate) struct GoldProjectionStep {
    pub step:usize,
    pub triple:[usize;3],
    pub legal_representable:bool,
    pub valid_proposal_present:bool,
    pub beats_empty:bool,
    pub best_positive_in_some_slot:bool,
    pub no_non_gold_tie_in_some_best_slot:bool,
    pub selected:bool,
    pub best_exact_tuple_probability:Option<f32>,
    pub best_slot_log_odds:Option<f32>,
    pub loss_reason:Option<&'static str>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct DocumentGoldLikelihood {
    /// Why no step was measured; training targets or matching could not be formed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
    /// Wall time spent here; it is excluded from the document's extraction latency.
    pub seconds: f64,
    /// Training's step-one circuit assignment, one slot per entry of `triples`.
    pub training_assignment: Vec<usize>,
    /// Fixed matched observed-event document CE, without time or branch weighting.
    pub joint_nll: Vec<f32>,
    /// Exact chain-rule attribution of observed CE: positives, then exhaustive EMPTY.
    pub positive_nll: Vec<f32>,
    pub conditional_empty_nll: Vec<f32>,
    pub triples: Vec<GoldTripleLikelihood>,
    /// Exact canonical token/byte alias events, including exhaustive EMPTY where known.
    /// Source bytes and token IDs are separately immutable throughout extraction.
    pub fixed_events: Option<serde_json::Value>,
    /// One digest per actual call, computed from the exact event passed to the circuit.
    pub fixed_event_sha256_by_step: Vec<String>,
    pub projection:Vec<GoldProjectionStep>,
}

fn positive_gold_slot_rank(records:impl IntoIterator<Item=(usize,bool,f32)>,empty:&[f32],best:&[f32])->(bool,bool){
    let mut top=vec![0_u8;empty.len()];
    for (owner,gold,logp) in records{
        if logp==best[owner]&&logp>empty[owner]{top[owner]|=if gold{1}else{2};}
    }
    (top.iter().any(|value|value&1!=0),top.contains(&1))
}

#[cfg(test)]
mod projection_tests{
    use super::positive_gold_slot_rank;
    #[test]
    fn gold_positive_competition_and_alias_ties_are_not_final_projection_loss(){
        assert_eq!(positive_gold_slot_rank([(0,true,-2.0),(0,false,-1.0)],&[-3.0],&[-1.0]),(false,false));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0),(0,false,-1.0)],&[-3.0],&[-1.0]),(true,false));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0),(0,true,-1.0)],&[-3.0],&[-1.0]),(true,true));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0)],&[-0.5],&[-1.0]),(false,false));
        assert_eq!(positive_gold_slot_rank([(0,true,-2.0),(0,false,-1.0),(1,true,-0.5)],
            &[-3.0,-1.0],&[-1.0,-0.5]),(true,true));
    }
}

/// Rank of the most probable gold value among values with nonzero probability: one plus the
/// number of strictly more probable non-gold values. `None` when every gold value has zero
/// probability. The second value is the number of nonzero-probability values.
pub(crate) fn gold_rank(values: impl IntoIterator<Item=(f32, bool)>) -> (Option<u32>, u32) {
    let values = values.into_iter().filter(|&(log_p, _)| log_p > f32::NEG_INFINITY).collect::<Vec<_>>();
    let best = values.iter().filter(|&&(_, gold)| gold).map(|&(log_p, _)| log_p)
        .fold(None, |best: Option<f32>, log_p| Some(best.map_or(log_p, |best| best.max(log_p))));
    (best.map(|best| 1 + values.iter().filter(|&&(log_p, gold)| !gold && log_p > best).count() as u32),
        values.len() as u32)
}

/// Chain-rule factors from NLLs of nested gold-prefix events (one, two, ... five fields known).
fn factor_log_p(prefix_nll: &[f32]) -> [f32; 5] {
    std::array::from_fn(|field| if field == 0 { -prefix_nll[0] } else { prefix_nll[field - 1] - prefix_nll[field] })
}

/// Every legal value of endpoint `field` (1..=4) appended to each gold prefix projection.
fn endpoint_candidates<'a>(owner: usize, alternatives: &'a [RawAlternative], field: usize,
    points: &'a [(Option<usize>, Vec<PointerEndpoint>)]) -> impl Iterator<Item=EventSpec> + 'a {
    let prefix = RawEvents::projected_alternatives(alternatives, prefix_known(field)).collect::<Vec<_>>();
    let known = prefix_known(field + 1);
    points.iter().map(move |(_, encodings)| {
        let candidates = prefix.iter().flat_map(|base| encodings.iter().map(move |encoding| {
            let mut tokens = base.tokens;
            tokens[field] = encoding.token;
            let set = |mut bytes: [usize; 4]| { bytes[field - 1] = encoding.byte_offset; bytes };
            let bytes = if base.bytes.is_empty() { vec![set([0; 4])] } else { base.bytes.iter().copied().map(set).collect() };
            CanonicalRawAlternative { tokens, bytes }
        })).collect();
        (owner, candidates, known)
    })
}

/// Per-group raw event NLL in spec order, evaluated in calls of at most `EVENT_ROWS_PER_CALL` rows.
fn event_nll(step: &TripletStep, specs: impl IntoIterator<Item=EventSpec>) -> Tensor<1> {
    let device = step.hidden.device();
    let mut pieces = Vec::new();
    let mut events = RawEvents::default();
    for (owner, alternatives, known) in specs {
        if events.group_count > 0 && events.owners.len() + alternatives.len() > EVENT_ROWS_PER_CALL {
            pieces.push(step.raw_event_nll(&events.tensors(&device), &events.bytes));
            events = RawEvents::default();
        }
        events.push_canonical(owner, alternatives, known);
    }
    if events.group_count > 0 { pieces.push(step.raw_event_nll(&events.tensors(&device), &events.bytes)); }
    Tensor::cat(pieces, 0)
}

struct PreparedTargets {
    document: Document,
    targets: Vec<GoldTriplet>,
    inventory: MatchingInventory,
    /// Every legal raw byte and NONE, with their token/offset encodings.
    points: Vec<(Option<usize>, Vec<PointerEndpoint>)>,
    /// Per target and endpoint field, the raw bytes of all gold alternatives.
    gold_points: Vec<[BTreeSet<usize>; 4]>,
    events: Option<AssignedEvents>,
}

/// Teacher-forced gold likelihood of one proposed-mode extraction, measured step by step.
pub(crate) struct GoldLikelihoodRun<'a> {
    config: &'a RelationExtractorConfig,
    example: &'a ProductionExample,
    slots: usize,
    targets: Option<PreparedTargets>,
    result: DocumentGoldLikelihood,
}

impl<'a> GoldLikelihoodRun<'a> {
    /// Forms training's gold targets on the extraction's single-document source context.
    pub(crate) fn new(config: &'a RelationExtractorConfig, example: &'a ProductionExample,
        context: &SourcePointerContext, slots: usize) -> Self {
        let started = Instant::now();
        let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..slots };
        let mut result = DocumentGoldLikelihood::default();
        let targets = match gold_triplets(example, config, context, &document) {
            Err(error) => { result.unavailable = Some(error); None }
            Ok(targets) => {
                let identities = gold_identities(example, config).expect("identities formed with the targets");
                result.triples = identities.into_iter().map(|triple| GoldTripleLikelihood { triple, steps: Vec::new() }).collect();
                let mut points = BTreeMap::<usize, Vec<PointerEndpoint>>::new();
                for (token, metadata) in context.token_offsets[0].iter().enumerate() {
                    let Some(metadata) = metadata else { continue };
                    for &byte_offset in &metadata.valid_offsets {
                        points.entry(metadata.start + byte_offset).or_default().push(PointerEndpoint { token, byte_offset });
                    }
                }
                let gold_points = targets.iter().map(|target| std::array::from_fn(|field| target.alternatives.iter()
                    .map(|alternative| context.raw_offset(0, PointerEndpoint {
                        token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field],
                    }).expect("gold alternatives are grounded source endpoints")).collect())).collect();
                let inventory = matching_inventory(context, std::slice::from_ref(&document), std::slice::from_ref(&targets), slots);
                let mut points=points.into_iter().map(|(raw,encodings)|(Some(raw),encodings)).collect::<Vec<_>>();
                points.push((None,vec![PointerEndpoint{token:context.none,byte_offset:0}]));
                Some(PreparedTargets { document, targets, inventory, points, gold_points, events: None })
            }
        };
        result.seconds += started.elapsed().as_secs_f64();
        Self { config, example, slots, targets, result }
    }

    /// Measure one actual extraction step. Step one also fixes training's circuit assignment
    /// from the same step-one frame and retained-pool source that training matches against.
    pub(crate) fn measure(&mut self, step_number: usize, step: &TripletStep, pool: &GpuCandidatePool) {
        let started = Instant::now();
        if let Err(error) = self.measure_step(step_number, step, pool) {
            self.result.unavailable = Some(error);
            self.targets = None;
        }
        self.result.seconds += started.elapsed().as_secs_f64();
    }

    /// Attribute fixed gold losses in inference order without adding gold proposals.
    pub(crate) fn measure_projection(&mut self,step:usize,_frame:&TripletStep,pool:&GpuCandidatePool,
        records:&[(usize,TripletCandidate,f32)],empty:&[f32],chosen:&[Option<TripletCandidate>]){
        let started=Instant::now();
        let Some(prepared)=self.targets.as_ref()else{return};
        let proposals=match pool.materialize(){
            Ok(proposals)=>proposals,
            Err(error)=>{self.result.unavailable=Some(error);return;}
        };
        let mut best_by_owner=vec![f32::NEG_INFINITY;empty.len()];
        for (owner,_,logp) in records{if *logp>best_by_owner[*owner]{best_by_owner[*owner]=*logp;}}
        for (target,triple) in self.result.triples.iter().enumerate(){
            let values=prepared.inventory.documents[0].positive[target].iter().flatten()
                .map(|&index|prepared.inventory.records[index].1.value).collect::<BTreeSet<_>>();
            let present=proposals.iter().any(|(_,candidate)|values.contains(&candidate.value));
            let best=records.iter().filter(|(_,candidate,_)|values.contains(&candidate.value))
                .map(|(owner,_,logp)|(*logp-empty[*owner],*logp))
                .max_by(|a,b|a.0.total_cmp(&b.0));
            let beats_empty=best.is_some_and(|(odds,_)|odds>0.0);
            let selected=chosen.iter().flatten().any(|candidate|values.contains(&candidate.value));
            let (slot_best,unopposed)=positive_gold_slot_rank(records.iter().map(|(owner,candidate,logp)|
                (*owner,values.contains(&candidate.value),*logp)),empty,&best_by_owner);
            self.result.projection.push(GoldProjectionStep{
                step,triple:triple.triple,legal_representable:!values.is_empty(),
                valid_proposal_present:present,beats_empty,selected,
                best_positive_in_some_slot:slot_best,no_non_gold_tie_in_some_best_slot:unopposed,
                best_exact_tuple_probability:best.map(|(_,logp)|logp.exp()),
                best_slot_log_odds:best.map(|(odds,_)|odds).filter(|odds|odds.is_finite()),
                loss_reason:if selected{None}else if values.is_empty(){Some("not_representable")}else if !present{Some("proposal_missing")}
                    else if !beats_empty{Some("does_not_beat_empty")}
                    else if !selected&&!slot_best{Some("another_positive_tuple_ranks_higher")}
                    else if !selected&&!unopposed{Some("positive_tuple_tie_or_final_selection")}
                    else if !selected{Some("duplicate_or_ontology_selection")}else{None},
            });
        }
        self.result.seconds+=started.elapsed().as_secs_f64();
    }

    pub(crate) fn finish(self) -> DocumentGoldLikelihood { self.result }

    fn measure_step(&mut self, step_number: usize, step: &TripletStep, pool: &GpuCandidatePool) -> Result<(), String> {
        let Some(prepared) = self.targets.as_mut() else { return Ok(()) };
        let documents = std::slice::from_ref(&prepared.document);
        let examples = std::slice::from_ref(self.example);
        let gold = std::slice::from_ref(&prepared.targets);
        let roots = (!prepared.targets.is_empty())
            .then(|| step.candidate_root_log_ratios(pool, &prepared.inventory.records));
        if step_number == 1 {
            let assignment = match &roots {
                None => Vec::new(),
                Some(roots) => matching(step,documents,gold,examples,&prepared.inventory,roots)?.remove(0),
            };
            prepared.events = Some(assigned_events(documents, gold, std::slice::from_ref(&assignment), examples,
                self.slots, self.config.no_relation_label()));
            self.result.training_assignment = assignment;
        }
        let events = prepared.events.as_ref().ok_or("gold likelihood must start at step one")?;
        let fixed = events.with_empty.as_ref().unwrap_or(&events.positive);
        let value = serde_json::to_value(fixed).expect("canonical observed event serializes");
        let bytes = serde_json::to_vec(&value).expect("canonical observed event serializes");
        let digest = dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes));
        if let Some(previous) = self.result.fixed_events.as_ref() {
            assert_eq!(previous, &value, "observed event membership stays fixed across calls");
        } else {
            self.result.fixed_events = Some(value);
        }
        self.result.fixed_event_sha256_by_step.push(digest);
        let [positive_nll,empty_nll] = document_event_losses(step,events,documents,1);
        let joint_nll=positive_nll.clone()+empty_nll.clone();
        let Some(roots) = roots else {
            let values=host(Tensor::cat(vec![joint_nll,positive_nll,empty_nll],0));
            self.result.joint_nll.push(values[0]);
            self.result.positive_nll.push(values[1]);
            self.result.conditional_empty_nll.push(values[2]);
            return Ok(());
        };
        let posterior = step.prepared().root_log_posterior();
        let branches = posterior.dims()[2];
        let records = prepared.inventory.records.len();
        let packed = host(Tensor::cat(vec![joint_nll,positive_nll,empty_nll,posterior.reshape([branches]), roots.reshape([records * branches])], 0));
        self.result.joint_nll.push(packed[0]);
        self.result.positive_nll.push(packed[1]);self.result.conditional_empty_nll.push(packed[2]);
        let posterior = packed[3..3 + branches].iter().map(|&value| f64::from(value)).collect::<Vec<_>>();
        let (positive, _) = matching_raw_roots(&prepared.inventory, &packed[3 + branches..], branches);
        let slots = self.slots;
        let joint = |target: usize, slot: usize| host_log_union(posterior.iter().zip(&positive[target * slots + slot])
            .map(|(root, event)| root + event));
        let best = (0..prepared.targets.len()).map(|target| (0..slots)
            .max_by(|&a, &b| joint(target, a).total_cmp(&joint(target, b)).then(b.cmp(&a)))
            .expect("documents have slots")).collect::<Vec<_>>();

        // Nested gold-prefix events at the best and the training slot, then rank candidates.
        let ranked = RANKED_STEPS.contains(&step_number);
        let relations = step.relation_logits.dims()[2];
        let assignment = &self.result.training_assignment;
        let prefix_specs = prepared.targets.iter().zip(&best).zip(assignment).flat_map(|((target, &slot), &training)|
            [slot, training].into_iter().flat_map(move |owner| (1..=5).map(move |fields| {
                let known = prefix_known(fields);
                (owner, RawEvents::projected_alternatives(&target.alternatives, known).collect(), known)
            })));
        let points = &prepared.points;
        let rank_specs = prepared.targets.iter().zip(&best).filter(|_| ranked).flat_map(|(target, &slot)|
            (0..relations).map(move |relation| (slot, vec![CanonicalRawAlternative {
                tokens: [relation, 0, 0, 0, 0], bytes: Vec::new(),
            }], RELATION_ONLY_EVENT)).chain((1..=4).flat_map(move |field|
                endpoint_candidates(slot, &target.alternatives, field, points))));
        let nll = host(event_nll(step, prefix_specs.chain(rank_specs)));

        let (prefix, candidates) = nll.split_at(prepared.targets.len() * 10);
        let mut candidates = candidates.iter().map(|&value| -value);
        for (index, target) in prepared.targets.iter().enumerate() {
            let prefix = &prefix[index * 10..index * 10 + 10];
            let ranks = ranked.then(|| {
                let mut rank = [None; 5];
                let mut support = [0; 5];
                (rank[0], support[0]) = gold_rank(candidates.by_ref().take(relations).enumerate()
                    .map(|(relation, log_p)| (log_p, relation == target.label)));
                for field in 1..=4 {
                    let gold = &prepared.gold_points[index][field - 1];
                    (rank[field], support[field]) = gold_rank(candidates.by_ref().take(points.len()).zip(points)
                        .map(|(log_p, (raw, _))| (log_p, raw.is_some_and(|raw|gold.contains(&raw)))));
                }
                (rank, support)
            });
            self.result.triples[index].steps.push(GoldFactorStep {
                step: step_number, best_slot: best[index],
                joint_log_p: -prefix[4], factor_log_p: factor_log_p(&prefix[..5]),
                factor_rank: ranks.map(|(rank, _)| rank), factor_support: ranks.map(|(_, support)| support),
                training_slot: assignment[index],
                training_joint_log_p: -prefix[9], training_factor_log_p: factor_log_p(&prefix[5..]),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gold_rank_counts_strictly_more_probable_non_gold_values_in_nonzero_support_cpu() {
        let values = [(-1.0, false), (-2.0, true), (-0.5, false), (-2.0, false), (f32::NEG_INFINITY, false), (-3.0, true)];
        assert_eq!(gold_rank(values), (Some(3), 5), "the best gold value ranks behind two values; ties do not count");
        assert_eq!(gold_rank([(-0.1, true), (-4.0, false)]), (Some(1), 2));
        assert_eq!(gold_rank([(f32::NEG_INFINITY, true), (-1.0, false)]), (None, 1), "zero-probability gold has no rank");
        assert_eq!(gold_rank([(f32::NAN, true), (-1.0, false)]), (None, 1), "undefined values are outside the support");
    }

    #[test]
    fn factor_log_p_telescopes_to_the_complete_event_cpu() {
        let prefix = [0.5f32, 1.25, 2.0, 2.0, 3.5];
        let factors = factor_log_p(&prefix);
        assert_eq!(factors, [-0.5, -0.75, -0.75, 0.0, -1.5]);
        assert!((factors.iter().sum::<f32>() + prefix[4]).abs() < 1e-6);
        let impossible = factor_log_p(&[0.5, f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::INFINITY]);
        assert_eq!(impossible[1], f32::NEG_INFINITY);
        assert!(impossible[2..].iter().all(|value| value.is_nan()), "factors after a zero-probability prefix are undefined");
    }

    #[test]
    fn prefix_projection_unites_bytes_and_drops_unknown_fields_cpu() {
        let alternatives = [
            RawAlternative { tokens: [3, 1, 2, 5, 6], bytes: [0, 1, 0, 2] },
            RawAlternative { tokens: [3, 1, 2, 7, 7], bytes: [0, 1, 0, 1] },
            RawAlternative { tokens: [3, 1, 4, 5, 6], bytes: [1, 2, 0, 2] },
        ];
        let relation = RawEvents::projected_alternatives(&alternatives, prefix_known(1)).collect::<Vec<_>>();
        assert_eq!(relation.len(), 1);
        assert_eq!(relation[0].tokens, [3, 0, 0, 0, 0]);
        assert!(relation[0].bytes.is_empty(), "relation-only events carry no byte alternative");
        let start = RawEvents::projected_alternatives(&alternatives, prefix_known(2)).collect::<Vec<_>>();
        assert_eq!(start.len(), 1);
        assert_eq!(start[0].tokens, [3, 1, 0, 0, 0]);
        assert_eq!(start[0].bytes, vec![[0, 0, 0, 0], [1, 0, 0, 0]]);
        let subject = RawEvents::projected_alternatives(&alternatives, prefix_known(3)).collect::<Vec<_>>();
        assert_eq!(subject.iter().map(|alternative| alternative.tokens).collect::<Vec<_>>(), vec![[3, 1, 2, 0, 0], [3, 1, 4, 0, 0]]);
        assert_eq!(subject[0].bytes, vec![[0, 1, 0, 0]]);
        let complete = RawEvents::projected_alternatives(&alternatives, COMPLETE_EVENT).collect::<Vec<_>>();
        assert_eq!(complete.len(), 3);
    }

    #[test]
    fn endpoint_candidates_extend_every_gold_prefix_with_every_encoding_cpu() {
        let alternatives = [
            RawAlternative { tokens: [3, 1, 2, 5, 6], bytes: [0, 1, 0, 2] },
            RawAlternative { tokens: [3, 4, 4, 5, 6], bytes: [0, 2, 0, 2] },
        ];
        let points = vec![
            (Some(10), vec![PointerEndpoint { token: 2, byte_offset: 3 }, PointerEndpoint { token: 3, byte_offset: 0 }]),
            (Some(12), vec![PointerEndpoint { token: 3, byte_offset: 2 }]),
            (None, vec![PointerEndpoint { token: 9, byte_offset: 0 }]),
        ];
        let start = endpoint_candidates(7, &alternatives, 1, &points).collect::<Vec<_>>();
        assert_eq!(start.len(), 3);
        assert_eq!(start[0].0, 7);
        assert_eq!(start[0].2, prefix_known(2));
        assert_eq!(start[0].1.iter().map(|candidate| (candidate.tokens, candidate.bytes.clone())).collect::<Vec<_>>(),
            vec![([3, 2, 0, 0, 0], vec![[3, 0, 0, 0]]), ([3, 3, 0, 0, 0], vec![[0, 0, 0, 0]])]);
        let end = endpoint_candidates(7, &alternatives, 2, &points).collect::<Vec<_>>();
        assert_eq!(end[1].2, prefix_known(3));
        assert_eq!(end[1].1.iter().map(|candidate| (candidate.tokens, candidate.bytes.clone())).collect::<Vec<_>>(),
            vec![([3, 1, 3, 0, 0], vec![[0, 2, 0, 0]]), ([3, 4, 3, 0, 0], vec![[0, 2, 0, 0]])],
            "each gold subject start keeps its own byte alternatives");
        assert!(start[2].1.iter().all(|candidate|candidate.tokens[1]==9&&candidate.bytes==vec![[0;4]]));
        let gold:BTreeSet<_>=[10].into();
        assert_eq!(gold_rank([-2.0,-3.0,-1.0].into_iter().zip(&points)
            .map(|(logp,(raw,_))|(logp,raw.is_some_and(|raw|gold.contains(&raw))))),(Some(2),3),
            "legal NONE outranks gold and belongs in the support");
    }
}
