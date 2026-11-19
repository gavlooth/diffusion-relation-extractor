//! Validation-only teacher-forced gold likelihood on one extracted document's actual step frames.
//!
//! Gold targets, their fixed source order on the prefix slots and canonical observed-event
//! probabilities are shared with training. These are fixed-event likelihood diagnostics, not noisy
//! direct-bound estimates. Beside the fixed source-order slots, every step also runs a one-to-one
//! gold-to-slot matching on its own frame (diagnostic only), so a gold fact whose probability moves
//! to another slot is not counted as lost.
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
    /// Slot fixed by training's source order: gold fact i on prefix slot i.
    pub training_slot: usize,
    /// Natural log-probability of the same complete gold-alternative event, not a per-factor mean.
    pub training_joint_log_p: f32,
    pub training_factor_log_p: [f32; 5],
    /// Log-probability of EMPTY as the relation at `training_slot`.
    pub training_slot_empty_log_p: f32,
    /// Slot from the one-to-one matching run on this step's frame (diagnostic). Slots are
    /// interchangeable, so a fact whose probability moves to another slot keeps it here.
    /// `None` when that matching has no finite objective at this step.
    pub rematched_slot: Option<usize>,
    /// The same complete gold-alternative event at `rematched_slot`.
    pub rematched_joint_log_p: Option<f32>,
    pub rematched_factor_log_p: Option<[f32; 5]>,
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
    /// Training's fixed source order, one slot per entry of `triples` (gold fact i on slot i).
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
    /// D6 sampler comparison, exhaustive documents only, one entry per call (no gradient).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sampler: Vec<SamplerStep>,
}

/// Statistics of one state that have the same expectation over documents for the reverse chain's
/// state and a forward corruption of the data at the same noise level when the model's law equals
/// the data law: the count state's materialised slots, the slots whose state MAP relation is not
/// EMPTY, and the denoiser's expected count E[C | S].
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct StateStatistics {pub materialised: usize, pub map_positive: usize, pub count_mean: f64}

/// One call of the D6 sampler comparison (design §7): the chain's state against a forward
/// corruption q_j(. | X) of the exhaustive gold document X at the same noise level, read with the
/// zero self-conditioning input, and the recovery -log P(X | S_j) of that same X, the document
/// that generated the forward state. It tests whether the chain's states follow the forward
/// marginals; it does not attribute a difference to training on the chain's own states.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct SamplerStep {pub chain: StateStatistics, pub forward: StateStatistics, pub forward_recovery_nll: f32}

/// A slot's best tuple counts when its log odds against EMPTY exceed the extraction's emit `offset`.
fn positive_gold_slot_rank(records:impl IntoIterator<Item=(usize,bool,f32)>,empty:&[f32],best:&[f32],offset:f32)->(bool,bool){
    let mut top=vec![0_u8;empty.len()];
    for (owner,gold,logp) in records{
        if logp==best[owner]&&logp>empty[owner]+offset{top[owner]|=if gold{1}else{2};}
    }
    (top.iter().any(|value|value&1!=0),top.contains(&1))
}

#[cfg(test)]
mod projection_tests{
    use super::positive_gold_slot_rank;
    #[test]
    fn gold_positive_competition_and_alias_ties_are_not_final_projection_loss(){
        assert_eq!(positive_gold_slot_rank([(0,true,-2.0),(0,false,-1.0)],&[-3.0],&[-1.0],0.0),(false,false));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0),(0,false,-1.0)],&[-3.0],&[-1.0],0.0),(true,false));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0),(0,true,-1.0)],&[-3.0],&[-1.0],0.0),(true,true));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0)],&[-0.5],&[-1.0],0.0),(false,false));
        // The emit offset moves the EMPTY comparison exactly as selection does.
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0)],&[-0.5],&[-1.0],-0.95),(true,true));
        assert_eq!(positive_gold_slot_rank([(0,true,-1.0)],&[-3.0],&[-1.0],2.5),(false,false));
        assert_eq!(positive_gold_slot_rank([(0,true,-2.0),(0,false,-1.0),(1,true,-0.5)],
            &[-3.0,-1.0],&[-1.0,-0.5],0.0),(true,true));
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

/// One-to-one matching of the gold facts onto the prefix slots 0..L-1 of this call's frame
/// (diagnostic only; training uses the fixed source order).
fn prefix_matching(frame: &TripletStep, pool: &GpuCandidatePool, context: &SourcePointerContext,
    example: &ProductionExample, targets: &Vec<GoldTriplet>, slots: usize) -> Result<Vec<usize>, String> {
    if targets.is_empty() { return Ok(Vec::new()); }
    let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..targets.len() };
    let inventory = matching_inventory(context, std::slice::from_ref(&document), std::slice::from_ref(targets), slots);
    let roots = frame.candidate_root_log_ratios(pool, &inventory.records);
    Ok(matching(frame, std::slice::from_ref(&document), std::slice::from_ref(targets),
        std::slice::from_ref(example), &inventory, &roots)?.remove(0))
}

struct PreparedTargets {
    targets: Vec<GoldTriplet>,
    /// Per target, every grounded raw value of its gold alternatives.
    values: Vec<BTreeSet<TripletValue>>,
    /// Every legal raw byte and NONE, with their token/offset encodings.
    points: Vec<(Option<usize>, Vec<PointerEndpoint>)>,
    /// Per target and endpoint field, the raw bytes of all gold alternatives.
    gold_points: Vec<[BTreeSet<usize>; 4]>,
    /// Exhaustive inventories observe the exact count; partial ones only C >= L.
    exhaustive: bool,
    /// The gold-prefix event fixed at call one: event i is slot i's matched gold fact.
    events: Option<RawEvents>,
}

/// Teacher-forced gold likelihood of one extraction under the count node (design §23),
/// measured call by call. Gold facts take the prefix slots 0..L-1 in source order, and
/// the observed event is B = {C = L or C >= L, slot i in its gold event for i < L}.
pub(crate) struct GoldLikelihoodRun<'a> {
    example: &'a ProductionExample,
    targets: Option<PreparedTargets>,
    result: DocumentGoldLikelihood,
    /// The extraction's emit offset (log odds against EMPTY), so projection losses match selection.
    emit_offset: f32,
    no_relation: usize,
}

/// The clean gold prefix of one document for the count score (H050): fact i in training's
/// gold order on prefix slot i, each at its first canonical source alternative, so every
/// checkpoint scores the same clean target. `capacity` is the layout's slot capacity Q.
pub(crate) fn canonical_gold_prefix(config: &RelationExtractorConfig, example: &ProductionExample,
    context: &SourcePointerContext, capacity: usize) -> Result<Vec<FieldAssignment>, String> {
    let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..capacity };
    Ok(gold_triplets(example, config, context, &document)?.iter().map(GoldTriplet::representative).collect())
}

impl<'a> GoldLikelihoodRun<'a> {
    /// Forms training's gold targets on the extraction's single-document source context;
    /// `capacity` is the layout's slot capacity Q.
    pub(crate) fn new(config: &RelationExtractorConfig, example: &'a ProductionExample,
        context: &SourcePointerContext, capacity: usize) -> Self {
        let started = Instant::now();
        let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..capacity };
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
                let values = targets.iter().map(|target| gold_candidates(context, &document, target).into_iter()
                    .map(|candidate| candidate.value).collect()).collect();
                let mut points=points.into_iter().map(|(raw,encodings)|(Some(raw),encodings)).collect::<Vec<_>>();
                points.push((None,vec![PointerEndpoint{token:context.none,byte_offset:0}]));
                Some(PreparedTargets { targets, values, points, gold_points,
                    exhaustive: unmatched_empty_known(&example.record.source), events: None })
            }
        };
        result.seconds += started.elapsed().as_secs_f64();
        Self { example, targets, result, emit_offset: config.guidance.emit_log_odds_offset as f32,
            no_relation: config.no_relation_label() }
    }

    /// Slots a call's diagnostic set needs: the gold prefix 0..L.
    pub(crate) fn prefix_slots(&self) -> usize { self.targets.as_ref().map_or(0, |prepared| prepared.targets.len()) }

    /// Diagnostic-only work done by the caller for this measurement (a larger slot set).
    pub(crate) fn add_seconds(&mut self, seconds: f64) { self.result.seconds += seconds; }

    /// Measure one actual extraction call on a slot set holding at least the gold prefix:
    /// `frame` and its count `view` (same materialised slots as the call), the set's `pool`
    /// and `context`, and the call's count-node `inputs`. Call one fixes the observed event on
    /// the source-order prefix; every call also runs the one-to-one matching on its own frame
    /// for the re-matched number.
    pub(crate) fn measure(&mut self, step_number: usize, frame: &TripletStep, view: &TripletStep, pool: &GpuCandidatePool,
        context: &SourcePointerContext, inputs: &CountInputs) {
        let started = Instant::now();
        if let Err(error) = self.measure_step(step_number, frame, view, pool, context, inputs) {
            self.result.unavailable = Some(error);
            self.targets = None;
        }
        self.result.seconds += started.elapsed().as_secs_f64();
    }

    /// Attribute fixed gold losses in inference order without adding gold proposals.
    pub(crate) fn measure_projection(&mut self,step:usize,pool:&GpuCandidatePool,
        records:&[(usize,TripletCandidate,f32)],empty:&[f32],chosen:&[Option<TripletCandidate>]){
        let started=Instant::now();
        let Some(prepared)=self.targets.as_ref()else{return};
        let proposals=match pool.materialize(){
            Ok(proposals)=>proposals,
            Err(error)=>{self.result.unavailable=Some(error);return;}
        };
        let mut best_by_owner=vec![f32::NEG_INFINITY;empty.len()];
        for (owner,_,logp) in records{if *logp>best_by_owner[*owner]{best_by_owner[*owner]=*logp;}}
        for (values,triple) in prepared.values.iter().zip(&self.result.triples){
            let present=proposals.iter().any(|(_,candidate)|values.contains(&candidate.value));
            let best=records.iter().filter(|(_,candidate,_)|values.contains(&candidate.value))
                .map(|(owner,_,logp)|(*logp-empty[*owner],*logp))
                .max_by(|a,b|a.0.total_cmp(&b.0));
            let beats_empty=records.iter().any(|(owner,candidate,logp)|values.contains(&candidate.value)&&*logp>empty[*owner]+self.emit_offset);
            let selected=chosen.iter().flatten().any(|candidate|values.contains(&candidate.value));
            let (slot_best,unopposed)=positive_gold_slot_rank(records.iter().map(|(owner,candidate,logp)|
                (*owner,values.contains(&candidate.value),*logp)),empty,&best_by_owner,self.emit_offset);
            self.result.projection.push(GoldProjectionStep{
                step,triple:triple.triple,legal_representable:!values.is_empty(),
                valid_proposal_present:present,beats_empty,selected,
                best_positive_in_some_slot:slot_best,no_non_gold_tie_in_some_best_slot:unopposed,
                best_exact_tuple_probability:best.map(|(_,logp)|logp.exp()),
                best_slot_log_odds:best.map(|(odds,_)|odds).filter(|odds|odds.is_finite()),
                loss_reason:if selected{None}else if values.is_empty(){Some("not_representable")}else if !present{Some("proposal_missing")}
                    else if !beats_empty{Some("does_not_beat_empty")}
                    else if !slot_best{Some("another_positive_tuple_ranks_higher")}
                    else if !unopposed{Some("positive_tuple_tie_or_final_selection")}
                    else{Some("duplicate_or_ontology_selection")},
            });
        }
        self.result.seconds+=started.elapsed().as_secs_f64();
    }

    /// The clean document of the D6 sampler comparison, exhaustive documents only: gold fact i on
    /// slot i (training's prefix order) at its first source alternative, EMPTY above L.
    pub(crate) fn sampler_clean(&self) -> Option<Vec<FieldAssignment>> {
        let prepared = self.targets.as_ref().filter(|prepared| prepared.exhaustive)?;
        Some(prepared.targets.iter().map(|target| {
            let alternative = &target.alternatives[0];
            FieldAssignment { relation: target.label, endpoints: std::array::from_fn(|field|
                PointerEndpoint { token: alternative.tokens[field + 1], byte_offset: alternative.bytes[field] }) }
        }).collect())
    }

    /// Record one call of the sampler comparison. `frame` and `inputs` are the denoiser at the
    /// forward state of `sampler_clean`, whose prefix slots 0..L it holds; the recovery scores that
    /// same clean document: each gold fact's first alternative on its slot and the count exactly L.
    pub(crate) fn measure_sampler(&mut self, chain: StateStatistics, forward: StateStatistics,
        frame: &TripletStep, inputs: &CountInputs) {
        let started = Instant::now();
        let Some(prepared) = self.targets.as_ref().filter(|prepared| prepared.exhaustive) else { return };
        let mut events = RawEvents::default();
        for (slot, target) in prepared.targets.iter().enumerate() {
            events.push_canonical(slot, RawEvents::projected_alternatives(&target.alternatives[..1], COMPLETE_EVENT), COMPLETE_EVENT);
        }
        let prefix = if events.group_count == 0 { Vec::new() } else {
            host_rows(host(frame.count_raw_event_factors(&events.tensors(&frame.hidden.device()), &events.bytes)), inputs.roots())
        };
        let gold = prefix.len();
        let recovery = -inputs.event_log_probability(&CountEvent { min: gold, max: gold, prefix });
        self.result.sampler.push(SamplerStep { chain, forward, forward_recovery_nll: recovery as f32 });
        self.result.seconds += started.elapsed().as_secs_f64();
    }

    pub(crate) fn finish(self) -> DocumentGoldLikelihood { self.result }

    fn measure_step(&mut self, step_number: usize, frame: &TripletStep, view: &TripletStep, pool: &GpuCandidatePool,
        context: &SourcePointerContext, inputs: &CountInputs) -> Result<(), String> {
        let Some(prepared) = self.targets.as_mut() else { return Ok(()) };
        let gold = prepared.targets.len();
        let slots = frame.hidden.dims()[1];
        if slots < gold || frame.hidden.dims()[0] != 1 { return Err("the diagnostic slot set must hold the gold prefix of one document".into()); }
        let device = frame.hidden.device();
        if step_number == 1 {
            let mut events = RawEvents::default();
            push_prefix_events(&mut events, &prepared.targets, |slot| slot);
            prepared.events = Some(events);
            self.result.training_assignment = (0..gold).collect();
        }
        let events = prepared.events.as_ref().ok_or("gold likelihood must start at call one")?;
        let value = serde_json::json!({"prefix_events": events, "count": if prepared.exhaustive {"exactly_prefix"} else {"at_least_prefix"}});
        let bytes = serde_json::to_vec(&value).expect("canonical observed event serializes");
        let digest = dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes));
        if let Some(previous) = self.result.fixed_events.as_ref() {
            assert_eq!(previous, &value, "observed event membership stays fixed across calls");
        } else {
            self.result.fixed_events = Some(value);
        }
        self.result.fixed_event_sha256_by_step.push(digest);
        let prefix = if gold == 0 { Vec::new() } else {
            host_rows(host(frame.count_raw_event_factors(&events.tensors(&device), &events.bytes)), inputs.roots())
        };
        let observed = ObservedCount::new(inputs.capacity(), prefix, prepared.exhaustive);
        let positive = -inputs.event_log_probability(&observed.partial);
        let joint = -inputs.event_log_probability(&observed.exact);
        self.result.joint_nll.push(joint as f32);
        self.result.positive_nll.push(positive as f32);
        self.result.conditional_empty_nll.push((joint - positive) as f32);
        if gold == 0 { return Ok(()); }

        // Under the count node, slot i holds a tuple with probability Σ_z P(z, C > i) q_i(t | z):
        // the count view's single-slot event. The best slot maximises it (lowest slot on ties).
        let complete = host(event_nll(view, prepared.targets.iter().flat_map(|target| (0..slots).map(move |slot|
            (slot, RawEvents::projected_alternatives(&target.alternatives, COMPLETE_EVENT).collect(), COMPLETE_EVENT)))));
        let best = complete.chunks_exact(slots).map(|row| (0..slots)
            .min_by(|&a, &b| row[a].total_cmp(&row[b]).then(a.cmp(&b))).expect("documents have slots")).collect::<Vec<_>>();
        // One-to-one matching re-run on this call's own frame, a diagnostic beside the fixed source order.
        let rematched = prefix_matching(frame, pool, context, self.example, &prepared.targets, slots).ok();

        // Nested gold-prefix events at the best, the training and the re-matched slot, and EMPTY
        // at the training slot; then rank candidates.
        let ranked = RANKED_STEPS.contains(&step_number);
        let relations = view.relation_logits.dims()[2];
        let empty = self.no_relation;
        let assignment = &self.result.training_assignment;
        let scored = rematched.as_deref().unwrap_or(assignment);
        let prefix_specs = prepared.targets.iter().zip(&best).zip(assignment).zip(scored)
            .flat_map(|(((target, &slot), &training), &rematched)|
            [slot, training, rematched].into_iter().flat_map(move |owner| (1..=5).map(move |fields| {
                let known = prefix_known(fields);
                (owner, RawEvents::projected_alternatives(&target.alternatives, known).collect(), known)
            })).chain(std::iter::once((training, vec![CanonicalRawAlternative {
                tokens: [empty, 0, 0, 0, 0], bytes: Vec::new(),
            }], RELATION_ONLY_EVENT))));
        let points = &prepared.points;
        let rank_specs = prepared.targets.iter().zip(&best).filter(|_| ranked).flat_map(|(target, &slot)|
            (0..relations).map(move |relation| (slot, vec![CanonicalRawAlternative {
                tokens: [relation, 0, 0, 0, 0], bytes: Vec::new(),
            }], RELATION_ONLY_EVENT)).chain((1..=4).flat_map(move |field|
                endpoint_candidates(slot, &target.alternatives, field, points))));
        let nll = host(event_nll(view, prefix_specs.chain(rank_specs)));

        const PER_TARGET: usize = 16;
        let (prefix, candidates) = nll.split_at(gold * PER_TARGET);
        let mut candidates = candidates.iter().map(|&value| -value);
        for (index, target) in prepared.targets.iter().enumerate() {
            let prefix = &prefix[index * PER_TARGET..(index + 1) * PER_TARGET];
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
            let rematched_slot = rematched.as_ref().map(|slots| slots[index]);
            self.result.triples[index].steps.push(GoldFactorStep {
                step: step_number, best_slot: best[index],
                joint_log_p: -prefix[4], factor_log_p: factor_log_p(&prefix[..5]),
                factor_rank: ranks.map(|(rank, _)| rank), factor_support: ranks.map(|(_, support)| support),
                training_slot: assignment[index],
                training_joint_log_p: -prefix[9], training_factor_log_p: factor_log_p(&prefix[5..10]),
                training_slot_empty_log_p: -prefix[15],
                rematched_slot,
                rematched_joint_log_p: rematched_slot.map(|_| -prefix[14]),
                rematched_factor_log_p: rematched_slot.map(|_| factor_log_p(&prefix[10..15])),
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

    /// One root branch over the gold prefix slots: `probability[target][slot]` and the EMPTY probability of every slot.
    fn frame<const SLOTS: usize>(probability: &[[f64; SLOTS]], empty: f64, exhaustive: bool) -> MatchingDocument {
        MatchingDocument { posterior: vec![0.0],
            raw: probability.iter().map(|row| row.iter().map(|value| vec![value.ln()]).collect()).collect(),
            raw_empty: vec![vec![empty.ln()]; SLOTS], exhaustive }
    }

    /// Summed gold log-probability at the given slots, as D9 sums `training_joint_log_p`.
    fn summed(document: &MatchingDocument, slots: &[usize]) -> f64 {
        slots.iter().enumerate().map(|(target, &slot)| document.event_log_p(target, slot)).sum()
    }

    fn one_to_one(slots: &[usize]) -> bool { slots.iter().collect::<BTreeSet<_>>().len() == slots.len() }

    #[test]
    fn relocated_gold_falls_at_step_one_slots_but_not_when_rematched_cpu() {
        for exhaustive in [false, true] {
            let first = frame(&[[0.6, 0.01], [0.01, 0.5]], 0.3, exhaustive);
            // The two facts' probabilities trade prefix slots.
            let moved = frame(&[[0.01, 0.6], [0.5, 0.01]], 0.3, exhaustive);
            let training = first.assign().expect("finite call-one matching");
            assert_eq!(training, [0, 1]);
            let rematched = moved.assign().expect("finite re-matching");
            assert_eq!(rematched, [1, 0]);
            assert!(one_to_one(&rematched));
            let fall = summed(&moved, &training) - summed(&first, &training);
            assert!(fall < -6.0, "the call-one-slot number reports the move as lost probability: {fall}");
            let change = summed(&moved, &rematched) - summed(&first, &training);
            assert!(change.abs() < 1e-12, "the re-matched number keeps the moved facts: {change}");
            assert_eq!(rematched.iter().zip(&training).filter(|(a, b)| a != b).count(), 2, "both facts changed slot");
        }
    }

    #[test]
    fn unmoved_gold_gives_equal_step_one_slot_and_rematched_numbers_cpu() {
        let training = frame(&[[0.6, 0.01], [0.01, 0.5]], 0.3, true).assign().unwrap();
        let later = frame(&[[0.4, 0.01], [0.01, 0.45]], 0.3, true);
        let rematched = later.assign().unwrap();
        assert_eq!(rematched, training);
        assert_eq!(summed(&later, &rematched), summed(&later, &training));
    }

    #[test]
    fn rematched_gold_facts_never_share_a_slot_cpu() {
        // Both facts are most probable in slot 1; the re-matched assignment gives them distinct slots.
        let crowded = frame(&[[0.2, 0.7], [0.05, 0.6]], 0.3, false);
        let best = (0..2).map(|target| (0..2).max_by(|&a, &b|
            crowded.event_log_p(target, a).total_cmp(&crowded.event_log_p(target, b))).unwrap()).collect::<Vec<_>>();
        assert_eq!(best, [1, 1]);
        let rematched = crowded.assign().unwrap();
        assert!(one_to_one(&rematched));
        assert_eq!(rematched, [0, 1], "the joint optimum 0.2·0.6 beats 0.7·0.05");
        assert!(summed(&crowded, &rematched) < summed(&crowded, &best), "sharing a slot would overstate the gold");
    }
}
