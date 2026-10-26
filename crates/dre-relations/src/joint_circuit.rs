//! Exact five-field conditional annotation distribution for A5 Codpula.
//!
//! Field order is R, SS, SE, OS, OE. Source-dependent leaf tables are shared across
//! calls; matrix-product normalizers avoid query × position × state allocations.
//! Supervision is a conditional union-event NLL, with supplied-only loss evidence
//! distinct from absorbing model commitments. Observed neural potentials are detached
//! before normalization, while circuit tables and gates remain differentiable.
//! Decisions use exact conditional sampling with explicit indexed uniforms and absolute
//! candidate-subset dependence. Undefined conditionals have zero mass and no valid sample.
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, activation::log_softmax};
use crate::circuit_message::message_step;
use crate::plan::{boolean, int};
use crate::pointer::SourcePointerContext;

pub const CIRCUIT_FIELDS: usize = 5;

#[derive(Config, Debug)]
pub struct JointCircuitConfig {
    pub hidden: usize,
    pub relations: usize,
    #[config(default = 64)]
    pub states: usize,
    #[config(default = 8.0)]
    pub leaf_bound: f64,
}

impl JointCircuitConfig {
    pub fn init(&self, device: &Device) -> JointCircuit {
        assert!(self.hidden > 0 && self.relations > 0 && self.states > 0);
        assert!(self.leaf_bound.is_finite() && self.leaf_bound > 0.0 && self.leaf_bound <= 8.0,
            "circuit leaf bound must be in (0, 8] for FP32 normalizers");
        let small = Initializer::Normal { mean: 0.0, std: 0.01 / (self.hidden as f64).sqrt() };
        JointCircuit {
            relation_table: Initializer::Normal { mean: 0.0, std: 0.01 / (self.relations as f64).sqrt() }
                .init([self.relations, self.states], device),
            endpoints: std::array::from_fn(|_| LinearConfig::new(self.hidden, self.states)
                .with_initializer(small.clone()).init(device)),
            initial_logits: Initializer::Zeros.init([self.states], device),
            transition_logits: Initializer::Zeros.init([4, self.states, self.states], device),
            gates: std::array::from_fn(|_| LinearConfig::new(self.hidden, self.states)
                .with_initializer(Initializer::Zeros).init(device)),
            states: self.states,
            leaf_bound: self.leaf_bound,
        }
    }
}

#[derive(Module, Debug)]
pub struct JointCircuit {
    /// Contiguous value-major relation terms, `[R,K]`; no transposed view enters elementwise kernels.
    pub relation_table: Param<Tensor<2>>,
    pub endpoints: [Linear; 4],
    pub initial_logits: Param<Tensor<1>>,
    pub transition_logits: Param<Tensor<3>>,
    pub gates: [Linear; CIRCUIT_FIELDS],
    states: usize,
    leaf_bound: f64,
}

#[derive(Debug, Clone)]
struct LeafTable {
    /// Source rows × values × K; relation tables have one shared row.
    shifted: Tensor<3>,
    exponential: Tensor<3>,
}


impl LeafTable {
    /// Callers remove unknown, missing and out-of-axis coordinates before this selection.
    fn selected(&self, values: Tensor<3, Int>, detached: bool) -> Tensor<3> {
        let [batch, queries, _] = values.dims();
        let [rows, positions, states] = self.shifted.dims();
        let shifted = computation(&self.shifted, detached);
        if rows == 1 {
            // Relation terms are shared across the batch. Select contiguous [R,K]
            // rows directly instead of gathering through a zero-stride expanded view.
            shifted.reshape([positions, states]).select(0, values.reshape([batch * queries]))
                .reshape([batch, queries, states])
        } else {
            shifted.gather(1, values.expand([batch, queries, states]))
        }
    }
}
#[derive(Debug, Clone)]
pub struct EndpointTables {
    tables: [LeafTable; 4],
    outside: Tensor<3, Bool>,
    relation: std::sync::OnceLock<LeafTable>,
    coordinates:std::sync::OnceLock<[Tensor<3,Int>;CIRCUIT_FIELDS]>,
    query_documents: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
    document_ranges: std::sync::Arc<Vec<std::sync::Arc<Vec<(usize, usize)>>>>,
    none: usize,
}

impl EndpointTables {
    /// Select source rows for a different query layout without repeating attached leaf projections.
    pub fn for_rows(&self,rows:&[usize],context:&SourcePointerContext)->Self {
        let device=context.values.device();
        let source_rows=self.tables[0].shifted.dims()[0];
        let tables=if rows.len()==source_rows&&rows.iter().copied().eq(0..source_rows) {self.tables.clone()}
        else if !rows.is_empty()&&rows.windows(2).all(|pair|pair[1]==pair[0]+1) {
            let range=rows[0]..rows[0]+rows.len();
            self.tables.each_ref().map(|table|LeafTable {
                shifted:table.shifted.clone().slice([range.clone()]),
                exponential:table.exponential.clone().slice([range.clone()]),
            })
        }else {
            let indices=int(rows.iter().map(|&row|i32::try_from(row).expect("source row fits i32")).collect(),[rows.len()],&device);
            self.tables.each_ref().map(|table|LeafTable {
                shifted:table.shifted.clone().select(0,indices.clone()),
                exponential:table.exponential.clone().select(0,indices.clone()),
            })
        };
        Self {tables,
            relation:self.relation.clone(),outside:context.outside.clone(),
            coordinates:self.coordinates.clone(),
            query_documents:context.slot_documents.clone(),document_ranges:context.document_ranges.clone(),none:context.none,
        }
    }
}

/// Evidence values are integer field coordinates in order R, SS, SE, OS, OE.
/// Unknown coordinates are removed before gathers; they need not name legal values.
#[derive(Debug, Clone)]
pub struct CircuitEvidence {
    pub values: Tensor<3, Int>,
    pub known: Tensor<3, Bool>,
}

impl CircuitEvidence {
    pub fn from_host(values: Vec<i64>, known: Vec<bool>, batch: usize, queries: usize, device: &Device) -> Self {
        assert_eq!(values.len(), batch * queries * CIRCUIT_FIELDS);
        assert_eq!(known.len(), values.len());
        let values = values.into_iter().zip(&known).map(|(value, &known)| {
            if known { assert!(value >= 0); i32::try_from(value).expect("circuit evidence fits i32") } else { 0 }
        }).collect();
        Self { values: int(values, [batch, queries, CIRCUIT_FIELDS], device),
            known: boolean(known, [batch, queries, CIRCUIT_FIELDS], device) }
    }

    pub fn empty(batch: usize, queries: usize, device: &Device) -> Self {
        Self::from_host(vec![0; batch * queries * CIRCUIT_FIELDS],
            vec![false; batch * queries * CIRCUIT_FIELDS], batch, queries, device)
    }

    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        Self { values: self.values.clone().slice([row..row + 1, range.clone()]),
            known: self.known.clone().slice([row..row + 1, range]) }
    }

    pub fn cat_rows(rows: &[Self]) -> Self {
        assert!(!rows.is_empty());
        Self { values: Tensor::cat(rows.iter().map(|row| row.values.clone()).collect(), 0),
            known: Tensor::cat(rows.iter().map(|row| row.known.clone()).collect(), 0) }
    }
}

/// A union of disjoint assignments on one shared supervised mask per group.
/// Unknown/zero-weight queries are omitted by the caller; unknown coordinates are
/// sanitized and duplicate assignments on known coordinates are canonicalized here.
#[derive(Debug, Clone)]
pub struct JointGoldEvents {
    pub query: Tensor<1, Int>,
    pub values: Tensor<2, Int>,
    pub group: Tensor<1, Int>,
    pub known: Tensor<2, Bool>,
    pub groups: usize,
    /// Strictly positive finite weights in the summed loss; no implicit averaging.
    pub group_weight: Tensor<1>,
    host_query: std::sync::Arc<Vec<i64>>,
    host_values: std::sync::Arc<Vec<i64>>,
    host_group: std::sync::Arc<Vec<i64>>,
    host_known: std::sync::Arc<Vec<bool>>,
    host_owner: std::sync::Arc<Vec<i64>>,
}

impl JointGoldEvents {
    pub fn from_host(query: Vec<i64>, values: Vec<i64>, group: Vec<i64>, known: Vec<bool>,
        groups: usize, device: &Device) -> Self {
        Self::from_host_weighted(query, values, group, known, groups, vec![1.0; groups], device)
    }

    pub fn from_host_weighted(query: Vec<i64>, values: Vec<i64>, group: Vec<i64>, known: Vec<bool>,
        groups: usize, group_weight: Vec<f32>, device: &Device) -> Self {
        assert_eq!(group_weight.len(), groups);
        assert!(group_weight.iter().all(|weight| weight.is_finite() && *weight > 0.0),
            "joint event weights must be positive and finite; omit zero-weight groups");
        assert_eq!(known.len(), groups * CIRCUIT_FIELDS);
        assert_eq!(values.len(), query.len() * CIRCUIT_FIELDS);
        assert_eq!(group.len(), query.len());
        assert_eq!(query.is_empty(), groups == 0);
        let mut owners = vec![None; groups];
        for id in 0..groups {
            assert!(known[id * CIRCUIT_FIELDS..(id + 1) * CIRCUIT_FIELDS].iter().any(|&value| value),
                "joint event group {id} must supervise at least one field");
        }
        let mut alternatives = std::collections::BTreeSet::new();
        let mut selected_query = Vec::with_capacity(query.len());
        let mut selected_values = Vec::with_capacity(values.len());
        let mut selected_group = Vec::with_capacity(group.len());
        for index in 0..query.len() {
            assert!(query[index] >= 0 && group[index] >= 0 && (group[index] as usize) < groups,
                "invalid joint event owner/group at alternative {index}");
            let id = group[index] as usize;
            if let Some(owner) = owners[id] { assert_eq!(owner, query[index], "one query per joint event group"); }
            else { owners[id] = Some(query[index]); }
            let tuple: Vec<i64> = (0..CIRCUIT_FIELDS).map(|field| {
                if known[id * CIRCUIT_FIELDS + field] {
                    let value = values[index * CIRCUIT_FIELDS + field];
                    assert!(value >= 0, "negative known joint coordinate: group {id}, query {}, field {field}", query[index]);
                    value
                } else { 0 }
            }).collect();
            if alternatives.insert((group[index], tuple.clone())) {
                selected_query.push(query[index]);
                selected_values.extend(tuple);
                selected_group.push(group[index]);
            }
        }
        assert!(owners.iter().all(Option::is_some), "joint event groups must be dense and nonempty");
        let count = selected_query.len();
        let indices = |values: &[i64]| values.iter().map(|&value| i32::try_from(value).expect("circuit index fits i32")).collect();
        Self {
            query: int(indices(&selected_query), [count], device),
            values: int(indices(&selected_values), [count, CIRCUIT_FIELDS], device),
            group: int(indices(&selected_group), [count], device),
            known: boolean(known.clone(), [groups, CIRCUIT_FIELDS], device),
            group_weight: crate::plan::float(group_weight, [groups], device), groups,
            host_query: std::sync::Arc::new(selected_query),
            host_values: std::sync::Arc::new(selected_values),
            host_group: std::sync::Arc::new(selected_group),
            host_known: std::sync::Arc::new(known),
            host_owner: std::sync::Arc::new(owners.into_iter().map(Option::unwrap).collect()),
        }
    }
}

/// Validated immutable event indices, shared by all circuit rounds on one query layout.
#[derive(Debug,Clone)]
pub struct PreparedJointGoldEvents {
    gold:JointGoldEvents,
    fields:[PreparedEventField;CIRCUIT_FIELDS],
    invalid:Tensor<2,Bool>,
    owner:Tensor<1,Int>,
    shape:[usize;2],
    classes:[usize;CIRCUIT_FIELDS],
    none:usize,
    document_ranges:std::sync::Arc<Vec<std::sync::Arc<Vec<(usize,usize)>>>>,
    query_documents:std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
}
#[derive(Debug,Clone)]
struct PreparedEventField {
    value:Tensor<2,Int>,
    table_index:Tensor<1,Int>,
    unknown:Tensor<2,Bool>,
    unused:Tensor<2,Bool>,
    outside:Tensor<2,Bool>,
}
impl PreparedJointGoldEvents {
    pub fn groups(&self)->usize {self.gold.groups}
    pub fn weighted_sum(&self,nll:Tensor<1>)->Tensor<1> {(nll*self.gold.group_weight.clone()).sum()}
}

/// Detached exact joint draw. `valid` is false for padding or undefined evidence;
/// placeholder values in such rows must never be committed.
#[derive(Debug, Clone)]
pub struct CircuitSample {
    pub values: Tensor<3, Int>,
    pub valid: Tensor<3, Bool>,
}

#[derive(Debug, Clone)]
struct Leaf {
    /// Sanitized potentials from this call only, before its evidence-gradient mask.
    /// Kept to restore the queried field for a self-excluded differentiable readout.
    neural_logits: Tensor<3>,
    log_probability: Tensor<3>,
    table: LeafTable,
    log_normalizer: Tensor<3>,
    log_total_mass: Tensor<3>,
    coordinates: Tensor<3, Int>,
}

impl Leaf {
    fn with_gradient_mask(&self, observed: Option<Tensor<3, Bool>>) -> Self {
        if !self.neural_logits.is_tracked() { return self.clone(); }
        let logits = match observed {
            Some(observed) => self.neural_logits.clone().mask_where(
                observed.expand(self.neural_logits.dims()), self.neural_logits.clone().detach()),
            None => self.neural_logits.clone(),
        };
        let log_probability = log_softmax_with_zero_mass(logits, 2);
        let normalizer = log_probability.clone().exp().matmul(self.table.exponential.clone());
        let empty = normalizer.clone().equal_elem(0.0);
        Self { neural_logits: self.neural_logits.clone(), log_probability, table: self.table.clone(),
            log_normalizer: normalizer.mask_fill(empty, 1.0).log(),
            log_total_mass: self.log_total_mass.clone(), coordinates: self.coordinates.clone() }
    }
}

/// Reusable legal relation sets, one per document rather than one per query.
/// The small exclusion tensors broadcast over each contiguous document's queries.
#[derive(Debug, Clone)]
pub struct RelationDomains {
    rows: Vec<Vec<(std::ops::Range<usize>, usize)>>,
    labels: Vec<Vec<usize>>,
    excluded: Vec<Tensor<3, Bool>>,
    shape: [usize; 3],
}

impl RelationDomains {
    pub fn new(plan: &crate::SlotPlan, documents: &[(usize, usize, Vec<usize>)],
        labels: usize, no_relation: usize, device: &Device) -> Result<Self, String> {
        if labels == 0 || no_relation >= labels {
            return Err("relation domain requires an in-range NO_RELATION".into());
        }
        let mut supplied = std::collections::BTreeMap::new();
        for (row, document, allowed) in documents {
            if *row >= plan.batch() || supplied.contains_key(&(*row, *document)) {
                return Err("relation domain document is repeated or outside the batch".into());
            }
            let mut allowed = allowed.clone();
            allowed.sort_unstable();
            if allowed.is_empty() || allowed.iter().any(|&label| label >= labels)
                || allowed.windows(2).any(|pair| pair[0] == pair[1])
                || allowed.binary_search(&no_relation).is_err() {
                return Err("relation domain needs unique in-range labels including NO_RELATION".into());
            }
            supplied.insert((*row, *document), allowed);
        }
        let mut sets = vec![vec![no_relation]];
        let mut rows = Vec::with_capacity(plan.batch());
        for (row, slots) in plan.rows().iter().enumerate() {
            let mut ranges = Vec::new();
            let mut first = 0;
            while first < slots.len() {
                let document = slots[first].document;
                let end = first + slots[first..].iter().take_while(|slot| slot.document == document).count();
                let allowed = supplied.get(&(row, document))
                    .ok_or_else(|| format!("missing relation domain for row {row} document {document}"))?;
                let domain = sets.iter().position(|set| set == allowed).unwrap_or_else(|| {
                    sets.push(allowed.clone());
                    sets.len() - 1
                });
                ranges.push((first..end, domain));
                first = end;
            }
            if first < plan.slots_per_row() {
                ranges.push((first..plan.slots_per_row(), 0));
            }
            rows.push(ranges);
        }
        let excluded = sets.iter().map(|allowed| {
            boolean((0..labels).map(|label| allowed.binary_search(&label).is_err()).collect(),
                [1, 1, labels], device)
        }).collect();
        Ok(Self { rows, labels: sets, excluded, shape: [plan.batch(), plan.slots_per_row(), labels] })
    }

    /// An explicit single-schema domain for mathematical and diagnostic consumers.
    pub fn all(plan: &crate::SlotPlan, labels: usize, no_relation: usize, device: &Device) -> Self {
        let documents = plan.rows().iter().enumerate().flat_map(|(row, slots)| {
            let mut documents = Vec::new();
            for slot in slots {
                if documents.last().is_none_or(|(_, document, _)| *document != slot.document) {
                    documents.push((row, slot.document, (0..labels).collect()));
                }
            }
            documents
        }).collect::<Vec<_>>();
        Self::new(plan, &documents, labels, no_relation, device).expect("explicit full relation domain")
    }

    pub fn labels(&self, row: usize, query: usize) -> &[usize] {
        let domain = self.rows[row].iter().find(|(range, _)| range.contains(&query))
            .expect("query is outside relation domains").1;
        &self.labels[domain]
    }

    pub fn contains(&self, row: usize, query: usize, label: usize) -> bool {
        self.labels(row, query).binary_search(&label).is_ok()
    }

    pub fn mask_logits(&self, logits: Tensor<3>) -> Tensor<3> {
        assert_eq!(logits.dims(), self.shape, "relation logits do not match schema domains");
        if self.shape[1] == 0 { return logits; }
        let mut rows = Vec::with_capacity(self.shape[0]);
        for (row, ranges) in self.rows.iter().enumerate() {
            let mut pieces = Vec::with_capacity(ranges.len());
            for (range, domain) in ranges {
                let values = logits.clone().slice([row..row + 1, range.clone()]);
                let mask = self.excluded[*domain].clone().expand(values.dims());
                pieces.push(values.mask_fill(mask, f32::NEG_INFINITY));
            }
            rows.push(if pieces.len() == 1 { pieces.pop().unwrap() } else { Tensor::cat(pieces, 1) });
        }
        if rows.len() == 1 { rows.pop().unwrap() } else { Tensor::cat(rows, 0) }
    }
}

#[derive(Debug, Clone)]
pub struct CircuitCall {
    leaves: [Leaf; CIRCUIT_FIELDS],
    initial: Tensor<3>,
    transitions: [Tensor<4>; 4],
    missing: Tensor<3, Bool>,
    query_documents: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
    document_ranges: std::sync::Arc<Vec<std::sync::Arc<Vec<(usize, usize)>>>>,
    none: usize,
}

/// Messages for one evidence set. Reuse this value for proposal and dependency
/// readouts; feedback with different retained evidence gets its own preparation.
#[derive(Debug)]
pub struct PreparedCircuit<'a> {
    call: &'a CircuitCall,
    evidence: CircuitEvidence,
    emissions: [Tensor<3>; CIRCUIT_FIELDS],
    forward: [Tensor<3>; CIRCUIT_FIELDS],
    backward: [Tensor<3>; CIRCUIT_FIELDS],
    log_evidence: Tensor<3>,
    detached: bool,
}

fn computation<const D: usize>(value: &Tensor<D>, detached: bool) -> Tensor<D> {
    if detached { value.clone().inner() } else { value.clone() }
}

pub(super) fn logsumexp<const D: usize>(values: Tensor<D>, dim: usize) -> Tensor<D> {
    let maximum = values.clone().max_dim(dim);
    let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
    let maximum = maximum.mask_fill(absent.clone(), 0.0);
    let total = (values - maximum.clone()).exp().sum_dim(dim).mask_fill(absent.clone(), 1.0);
    (total.log() + maximum).mask_fill(absent, f32::NEG_INFINITY)
}

fn outside_axis<const D: usize>(indices: &Tensor<D, Int>, length: usize) -> Tensor<D, Bool> {
    indices.clone().lower_elem(0).bool_or(indices.clone().greater_equal_elem(length as i64))
}

/// A zero-mass row stays zero-mass, without evaluating -inf - -inf.
fn normalized_log_weights<const D: usize>(values: Tensor<D>, dim: usize) -> Tensor<D> {
    let dims = values.dims();
    let total = logsumexp(values.clone(), dim);
    let absent = total.clone().equal_elem(f32::NEG_INFINITY);
    let result = values.mask_fill(absent.clone().expand(dims), 0.0) - total.mask_fill(absent.clone(), 0.0);
    result.mask_fill(absent.expand(dims), f32::NEG_INFINITY)
}

fn log_softmax_with_zero_mass<const D: usize>(values: Tensor<D>, dim: usize) -> Tensor<D> {
    let absent = values.clone().max_dim(dim).equal_elem(f32::NEG_INFINITY).expand(values.dims());
    log_softmax(values.mask_fill(absent.clone(), 0.0), dim).mask_fill(absent, f32::NEG_INFINITY)
}

fn conditional_log_mass<const D: usize>(numerator: Tensor<D>, denominator: Tensor<D>) -> Tensor<D> {
    let absent = denominator.clone().equal_elem(f32::NEG_INFINITY);
    (numerator.mask_fill(absent.clone(), 0.0) - denominator.mask_fill(absent.clone(), 0.0))
        .mask_fill(absent, f32::NEG_INFINITY)
}

/// Inverse CDF in ascending legal coordinate order. The last positive class handles
/// cumulative floating-point roundoff; it is not an argmax or a zero-support fallback.
fn categorical(scores: &Tensor<3>, uniform: Tensor<3>) -> (Tensor<3, Int>, Tensor<3, Bool>) {
    let [batch, queries, classes] = scores.dims();
    let probability = scores.clone().exp();
    let positive = probability.clone().greater_elem(0.0);
    let coordinates = int((0..classes).map(|value| value as i32).collect(),
        [1, 1, classes], &scores.device()).expand([batch, queries, classes]);
    let after = probability.cumsum(2).greater(uniform.clone().expand([batch, queries, classes]))
        .bool_and(positive.clone());
    let first = coordinates.clone().mask_fill(after.bool_not(), classes as i64).min_dim(2);
    let last = coordinates.mask_fill(positive.clone().bool_not(), 0).max_dim(2);
    let choice = first.clone().mask_where(first.equal_elem(classes as i64), last);
    let valid = positive.int().sum_dim(2).greater_elem(0)
        .bool_and(uniform.clone().is_finite()).bool_and(uniform.clone().greater_equal_elem(0.0))
        .bool_and(uniform.lower_elem(1.0));
    (choice, valid)
}

impl JointCircuit {
    pub fn endpoint_tables(&self, context: &SourcePointerContext) -> EndpointTables {
        let [batch, positions, _] = context.values.dims();
        // Metadata, not a device reduction: physical padding is removed before any projection.
        let missing = boolean((0..batch).flat_map(|row| (0..positions).map(move |position|
            position != context.none && context.token_offsets[row][position].is_none())).collect(),
            [batch, positions, 1], &context.values.device());
        let values = context.values.clone().cast(DType::F32).mask_fill(missing.clone(), 0.0);
        let tables = std::array::from_fn(|field| {
            let terms = (self.endpoints[field].forward(values.clone()) / self.leaf_bound).tanh() * self.leaf_bound;
            let maximum = terms.clone().mask_fill(missing.clone(), f32::NEG_INFINITY).max_dim(1);
            let shifted = (terms - maximum).mask_fill(missing.clone(), f32::NEG_INFINITY);
            LeafTable { exponential: shifted.clone().exp(), shifted }
        });
        EndpointTables { tables,coordinates:std::sync::OnceLock::new(),outside: context.outside.clone(),relation:std::sync::OnceLock::new(),
            query_documents: context.slot_documents.clone(), document_ranges: context.document_ranges.clone(), none: context.none }
    }

    pub fn call(&self, hidden: Tensor<3>, relation_logits: Tensor<3>, token_logits: &[Tensor<3>; 4],
        tables: &EndpointTables, valid: &Tensor<2>, gradient_evidence: &CircuitEvidence) -> CircuitCall {
        let [batch, queries, _] = hidden.dims();
        let device = hidden.device();
        assert_eq!(valid.dims(), [batch, queries]);
        assert_eq!(relation_logits.dims()[..2], [batch, queries]);
        assert_eq!(tables.outside.dims()[..2], [batch, queries]);
        assert_eq!(gradient_evidence.known.dims(), [batch, queries, CIRCUIT_FIELDS]);
        let missing = valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let hidden = hidden.cast(DType::F32).mask_fill(missing.clone(), 0.0);
        let initial = log_softmax_with_zero_mass(self.initial_logits.val().reshape([1, 1, self.states])
            + self.gates[0].forward(hidden.clone()), 2);
        let transitions = std::array::from_fn(|edge| {
            let base = self.transition_logits.val().slice([edge..edge + 1])
                .reshape([1, 1, self.states, self.states]).expand([batch, queries, self.states, self.states]);
            let gate = self.gates[edge + 1].forward(hidden.clone()).unsqueeze_dim::<4>(2)
                .expand([batch, queries, self.states, self.states]);
            log_softmax_with_zero_mass(base + gate, 3)
        });
        let relation = tables.relation.get_or_init(|| {
            let relation = (self.relation_table.val() / self.leaf_bound).tanh() * self.leaf_bound;
            let relation = relation.clone() - relation.max_dim(0);
            LeafTable { shifted: relation.clone().unsqueeze_dim::<3>(0),
                exponential: relation.exp().unsqueeze_dim::<3>(0) }
        });
        let coordinates=tables.coordinates.get_or_init(||std::array::from_fn(|field| {
            let classes=if field==0 {relation_logits.dims()[2]}else{token_logits[field-1].dims()[2]};
            int((0..classes).map(|value|i32::try_from(value).expect("field axis fits i32")).collect(),[1,1,classes],&device)
        }));
        let leaves = std::array::from_fn(|field| {
            let (logits, table) = if field == 0 { (relation_logits.clone(), relation.clone()) }
                else { (token_logits[field - 1].clone(), tables.tables[field - 1].clone()) };
            assert_eq!(logits.dims()[2],coordinates[field].dims()[2]);
            let logits = logits.cast(DType::F32).mask_fill(missing.clone(), 0.0);
            let logits = if field == 0 { logits } else { logits.mask_fill(tables.outside.clone(), f32::NEG_INFINITY) };
            let neural_logits = logits.clone();
            // E_loss for supervised calls; a different differentiable readout must use
            // its own evidence mask. Forward values are unchanged, including -infinity.
            let observed = gradient_evidence.known.clone()
                .slice([0..batch, 0..queries, field..field + 1]).expand(logits.dims());
            let logits = logits.clone().mask_where(observed, logits.detach());
            let log_probability = log_softmax_with_zero_mass(logits, 2);
            let normalizer = log_probability.clone().exp().matmul(table.exponential.clone());
            let empty = normalizer.clone().equal_elem(0.0);
            let log_total_mass = Tensor::zeros(normalizer.dims(), &device)
                .mask_fill(empty.clone(), f32::NEG_INFINITY);
            // Select the unused divisor before log, never subtract -inf from -inf.
            let log_normalizer = normalizer.mask_fill(empty, 1.0).log();
            let coordinates=coordinates[field].clone();
            Leaf { neural_logits, log_probability, table, log_normalizer, log_total_mass, coordinates }
        });
        CircuitCall { leaves, initial, transitions, missing, query_documents: tables.query_documents.clone(),
            document_ranges: tables.document_ranges.clone(), none: tables.none }
    }
}

impl CircuitCall {
    /// Retain only source/parameter leaf tables, not this call's query-dependent graph.
    pub fn endpoint_tables(&self,context:&SourcePointerContext)->EndpointTables {
        EndpointTables {
            tables:std::array::from_fn(|field|self.leaves[field+1].table.clone()),
            relation:std::sync::OnceLock::from(self.leaves[0].table.clone()),
            coordinates:std::sync::OnceLock::from(self.leaves.each_ref().map(|leaf|leaf.coordinates.clone())),
            outside:context.outside.clone(),query_documents:context.slot_documents.clone(),
            document_ranges:context.document_ranges.clone(),none:context.none,
        }
    }
    fn shape(&self) -> (usize, usize, usize) {
        let [batch, queries, states] = self.initial.dims();
        (batch, queries, states)
    }

    fn evidence(&self, evidence: &CircuitEvidence) -> CircuitEvidence {
        let (batch, queries, _) = self.shape();
        assert_eq!(evidence.values.dims(), [batch, queries, CIRCUIT_FIELDS]);
        assert_eq!(evidence.known.dims(), evidence.values.dims());
        let known = evidence.known.clone().bool_and(self.missing.clone().bool_not());
        CircuitEvidence { values: evidence.values.clone().mask_fill(known.clone().bool_not(), 0), known }
    }

    fn emissions_using(&self, evidence: &CircuitEvidence, detached: bool) -> [Tensor<3>; CIRCUIT_FIELDS] {
        let (batch, queries, _) = self.shape();
        std::array::from_fn(|field| {
            let leaf = &self.leaves[field];
            let unknown = evidence.known.clone().slice([0..batch, 0..queries, field..field + 1]).bool_not();
            let value = evidence.values.clone().slice([0..batch, 0..queries, field..field + 1]);
            let outside = outside_axis(&value, leaf.log_probability.dims()[2]);
            let unused = unknown.clone().bool_or(outside.clone());
            let value = value.mask_fill(unused.clone(), 0);
            // Unknown and out-of-range coordinates are removed BEFORE either gather.
            // Known out-of-range coordinates describe impossible evidence, not value zero.
            let selected = computation(&leaf.log_probability, detached).gather(2, value.clone()).mask_fill(unused.clone(), 0.0)
                + leaf.table.selected(value, detached).mask_fill(unused.clone().expand(leaf.log_normalizer.dims()), 0.0)
                - computation(&leaf.log_normalizer, detached).mask_fill(unused.expand(leaf.log_normalizer.dims()), 0.0);
            selected.mask_fill(outside.bool_and(unknown.clone().bool_not()).expand(leaf.log_normalizer.dims()), f32::NEG_INFINITY)
                .mask_where(unknown.expand(leaf.log_normalizer.dims()), computation(&leaf.log_total_mass, detached))
        })
    }

    fn messages_using(&self, emissions: &[Tensor<3>; CIRCUIT_FIELDS], detached: bool) -> ([Tensor<3>; CIRCUIT_FIELDS], [Tensor<3>; CIRCUIT_FIELDS]) {
        let mut forward = Vec::with_capacity(CIRCUIT_FIELDS);
        forward.push(computation(&self.initial, detached));
        for field in 0..4 {
            forward.push(message_step(forward[field].clone(), emissions[field].clone(),
                computation(&self.transitions[field], detached), false));
        }
        (forward.try_into().unwrap(), self.backward_messages_using(emissions, detached))
    }

    fn backward_messages_using(&self, emissions: &[Tensor<3>; CIRCUIT_FIELDS], detached: bool) -> [Tensor<3>; CIRCUIT_FIELDS] {
        let (batch, queries, states) = self.shape();
        let device = computation(&self.initial, detached).device();
        let mut backward = vec![Tensor::zeros([batch, queries, states], &device); CIRCUIT_FIELDS];
        for field in (0..4).rev() {
            backward[field] = message_step(backward[field + 1].clone(), emissions[field + 1].clone(),
                computation(&self.transitions[field], detached), true);
        }
        backward.try_into().unwrap()
    }

    fn marginal_using(&self, field: usize, weights: Tensor<3>, detached: bool) -> Tensor<3> {
        Self::marginal_leaf(&self.leaves[field], weights, detached)
    }

    fn marginal_leaf(leaf: &Leaf, weights: Tensor<3>, detached: bool) -> Tensor<3> {
        let weights = normalized_log_weights(weights, 2);
        let probability = computation(&leaf.log_probability, detached);
        let outside = probability.clone().equal_elem(f32::NEG_INFINITY);
        let mixture = (weights - computation(&leaf.log_normalizer, detached)).exp()
            .matmul(computation(&leaf.table.exponential, detached).swap_dims(1, 2));
        let zero = mixture.clone().equal_elem(0.0).bool_or(outside);
        let log_mixture = mixture.mask_fill(zero.clone(), 1.0).log().mask_fill(zero, f32::NEG_INFINITY);
        probability + log_mixture
    }


    pub fn log_evidence(&self, evidence: &CircuitEvidence) -> Tensor<3> {
        let evidence = self.evidence(evidence);
        let (batch, queries, _) = self.shape();
        if batch * queries == 0 { return Tensor::zeros([batch, queries, 1], &self.initial.device()); }
        let emissions = self.emissions_using(&evidence, false);
        let mut forward = self.initial.clone();
        for field in 0..4 {
            forward = message_step(forward, emissions[field].clone(), self.transitions[field].clone(), false);
        }
        logsumexp(forward + emissions[4].clone(), 2)
    }

    /// Prepare differentiable messages for conditional-marginal or likelihood readout.
    /// Its call's gradient mask must match `evidence`; use `with_gradient_evidence`
    /// when reusing a differentiable call for a different conditioning event.
    pub fn prepared(&self, evidence: &CircuitEvidence) -> PreparedCircuit<'_> {
        self.prepare(evidence, false)
    }

    /// Prepare messages for decisions or feedback-only reads without registering an autodiff graph.
    pub fn prepared_decisions(&self, evidence: &CircuitEvidence) -> PreparedCircuit<'_> {
        self.prepare(evidence, true)
    }

    fn prepare(&self, evidence: &CircuitEvidence, detached: bool) -> PreparedCircuit<'_> {
        let mut evidence = self.evidence(evidence);
        if detached {
            evidence.values = evidence.values.inner();
            evidence.known = evidence.known.inner();
        }
        let (batch, queries, states) = self.shape();
        if batch * queries == 0 {
            let empty = Tensor::zeros([batch, queries, states], &self.initial.device());
            return PreparedCircuit { call: self, evidence,
                emissions: std::array::from_fn(|_| empty.clone()),
                forward: std::array::from_fn(|_| empty.clone()),
                backward: std::array::from_fn(|_| empty.clone()),
                log_evidence: Tensor::zeros([batch, queries, 1], &self.initial.device()), detached };
        }
        let emissions = self.emissions_using(&evidence, detached);
        let (forward, backward) = self.messages_using(&emissions, detached);
        let log_evidence = logsumexp(forward[4].clone() + emissions[4].clone(), 2);
        PreparedCircuit { call: self, evidence, emissions, forward, backward, log_evidence, detached }
    }

    pub fn conditional_log_marginals(&self, evidence: &CircuitEvidence, exclude_own_field: bool)
        -> (Tensor<3>, [Tensor<3>; 4]) {
        let call = self.with_gradient_evidence(evidence);
        call.prepared(evidence).conditional_log_marginals(exclude_own_field)
    }

    /// Set the exact neural stop-gradient mask for a differentiable evidence readout,
    /// without rerunning gates, source projections, or the denoiser. Frozen forward
    /// values remain unchanged; only leaf normalization gradient paths are rebuilt.
    pub fn with_gradient_evidence(&self, evidence: &CircuitEvidence) -> Self {
        let (batch, queries, _) = self.shape();
        assert_eq!(evidence.known.dims(), [batch, queries, CIRCUIT_FIELDS]);
        if batch * queries == 0 { return self.clone(); }
        let mut call = self.clone();
        call.leaves = std::array::from_fn(|field| self.leaves[field].with_gradient_mask(Some(
            evidence.known.clone().slice([0..batch, 0..queries, field..field + 1]))));
        call
    }

    pub fn relation_given_spans(&self, spans: &CircuitEvidence) -> Tensor<3> {
        let (batch, queries, _) = self.shape();
        let mut evidence = self.evidence(spans);
        if batch * queries == 0 { return Tensor::zeros(self.leaves[0].log_probability.dims(), &self.initial.device()); }
        // A sampled/committed relation is never evidence for its own confidence.
        evidence.known = Tensor::cat(vec![Tensor::<3>::zeros([batch, queries, 1], &self.initial.device()).equal_elem(1.0),
            evidence.known.slice([0..batch, 0..queries, 1..CIRCUIT_FIELDS])], 2);
        let call = self.with_gradient_evidence(&evidence);
        let backward = call.backward_messages_using(&call.emissions_using(&evidence, false), false);
        call.marginal_using(0, call.initial.clone() + backward[0].clone(), false)
            .mask_fill(call.missing.clone().expand(call.leaves[0].log_probability.dims()), f32::NEG_INFINITY)
    }

    /// Weighted SUM and eligible group count. No baseline, per-field cancellation,
    /// alternative averaging, or hidden document reduction is applied.
    pub fn joint_nll_from_call(&self, gold: &JointGoldEvents, loss_evidence: &CircuitEvidence) -> (Tensor<1>, usize) {
        if gold.groups == 0 {
            return (Tensor::zeros([1], &self.initial.device()), 0);
        }
        ((self.joint_event_nll(gold, loss_evidence) * gold.group_weight.clone()).sum(), gold.groups)
    }

    /// Unreduced direct conditional union-event NLL, one scalar per group.
    /// A positive-weight impossible event is +infinity. Undefined conditioning is
    /// also nonfinite, so the existing training nonfinite path can reject it.
    pub fn joint_event_nll(&self, gold: &JointGoldEvents, loss_evidence: &CircuitEvidence) -> Tensor<1> {
        if gold.groups==0 {return Tensor::zeros([0],&self.initial.device());}
        let prepared=self.prepare_events(gold,loss_evidence);
        self.joint_event_nll_prepared(&prepared,&self.log_evidence(loss_evidence))
    }

    pub fn prepare_events(&self,gold:&JointGoldEvents,loss_evidence:&CircuitEvidence)->PreparedJointGoldEvents {
        let (batch,queries,_)=self.shape();let device=self.initial.device();
        for (index, &owner) in gold.host_query.iter().enumerate() {
            let id = gold.host_group[index] as usize;
            assert!((owner as usize) < batch * queries,
                "joint event group {id}, query {owner} is outside the call query axis");
            let row = owner as usize / queries;
            let query = owner as usize % queries;
            let document = self.query_documents[row][query]
                .unwrap_or_else(|| panic!("joint event group {id}, query {owner} addresses padding"));
            let (first, last) = self.document_ranges[row][document];
            for field in 0..CIRCUIT_FIELDS {
                if gold.host_known[id * CIRCUIT_FIELDS + field] {
                    let value = gold.host_values[index * CIRCUIT_FIELDS + field];
                    assert!((value as usize) < self.leaves[field].log_probability.dims()[2],
                        "joint event group {id}, query {owner}, field {field}: coordinate {value} is outside the field axis");
                    assert!(field == 0 || value as usize == self.none || (first..=last).contains(&(value as usize)),
                        "joint event group {id}, query {owner}, field {field}: coordinate {value} is outside the query document");
                }
            }
        }
        let count=gold.host_query.len();
        let supplied=self.evidence(loss_evidence);
        let row=int(gold.host_query.iter().map(|&query|(query as usize/queries) as i32).collect(),[count],&device);
        let supplied_known=supplied.known.reshape([batch*queries,CIRCUIT_FIELDS]).select(0,gold.query.clone());
        let supplied_values=supplied.values.reshape([batch*queries,CIRCUIT_FIELDS]).select(0,gold.query.clone());
        let target_known=gold.known.clone().select(0,gold.group.clone());
        let compatible=supplied_values.clone().equal(gold.values.clone())
            .bool_or(supplied_known.clone().bool_and(target_known.clone()).bool_not())
            .int().sum_dim(1).equal_elem(CIRCUIT_FIELDS as i64);
        let known=supplied_known.bool_or(target_known.clone());
        let values=supplied_values.mask_where(target_known,gold.values.clone());
        let missing=self.missing.clone().reshape([batch*queries,1]).select(0,gold.query.clone());
        let fields=std::array::from_fn(|field| {
            let value=values.clone().slice([0..count,field..field+1]);
            let unknown=known.clone().slice([0..count,field..field+1]).bool_not();
            let outside=outside_axis(&value,self.leaves[field].log_probability.dims()[2]);
            let unused=unknown.clone().bool_or(outside.clone()).bool_or(missing.clone());
            let value=value.mask_fill(unused.clone(),0);
            let [rows,positions,_]=self.leaves[field].table.shifted.dims();
            let table_index=if rows==1 {value.clone().reshape([count])}
                else{row.clone().mul_scalar(positions as i32)+value.clone().reshape([count])};
            PreparedEventField {value,table_index,unused,
                outside:outside.bool_and(unknown.clone().bool_not()),unknown}
        });
        PreparedJointGoldEvents {
            gold:gold.clone(),
            fields,invalid:compatible.bool_not().bool_or(missing),
            owner:int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device),
            shape:[batch,queries],query_documents:self.query_documents.clone(),
            classes:self.leaves.each_ref().map(|leaf|leaf.log_probability.dims()[2]),none:self.none,
            document_ranges:self.document_ranges.clone(),
        }
    }

    /// Reuse an attached denominator for the same supplied evidence; never replace it by zero.
    pub fn joint_event_nll_prepared(&self,prepared:&PreparedJointGoldEvents,log_evidence:&Tensor<3>)->Tensor<1> {
        let (batch,queries,states)=self.shape();let device=self.initial.device();
        assert_eq!(prepared.shape,[batch,queries]);
        assert_eq!(prepared.classes,self.leaves.each_ref().map(|leaf|leaf.log_probability.dims()[2]));
        assert_eq!(prepared.none,self.none);
        assert!(std::sync::Arc::ptr_eq(&prepared.document_ranges,&self.document_ranges)
            ||prepared.document_ranges==self.document_ranges,"prepared events share source documents");
        assert!(std::sync::Arc::ptr_eq(&prepared.query_documents,&self.query_documents)
            ||prepared.query_documents==self.query_documents,
            "prepared events belong to this query layout");
        let gold=&prepared.gold;
        if gold.groups==0 {return Tensor::zeros([0],&device);}
        let count = gold.host_query.len();
        let emissions: [Tensor<2>; CIRCUIT_FIELDS] = std::array::from_fn(|field| {
            let leaf = &self.leaves[field];
            let classes = leaf.log_probability.dims()[2];
            let field=&prepared.fields[field];
            let probability=leaf.log_probability.clone().reshape([batch*queries,classes]).select(0,gold.query.clone())
                .gather(1,field.value.clone()).mask_fill(field.unused.clone(),0.0);
            let [rows,positions,_]=leaf.table.shifted.dims();
            let table=leaf.table.shifted.clone().reshape([rows*positions,states]).select(0,field.table_index.clone())
                .mask_fill(field.unused.clone().expand([count,states]),0.0);
            let normalizer=leaf.log_normalizer.clone().reshape([batch*queries,states]).select(0,gold.query.clone())
                .mask_fill(field.unused.clone().expand([count,states]),0.0);
            let total=leaf.log_total_mass.clone().reshape([batch*queries,states]).select(0,gold.query.clone());
            (probability+table-normalizer)
                .mask_fill(field.outside.clone().expand([count,states]),f32::NEG_INFINITY)
                .mask_where(field.unknown.clone().expand([count,states]),total)
        });
        let mut forward = self.initial.clone().reshape([batch * queries, states])
            .select(0, gold.query.clone()).reshape([1, count, states]);
        for edge in 0..4 {
            let transition = self.transitions[edge].clone().reshape([batch * queries, states, states])
                .select(0, gold.query.clone()).reshape([1, count, states, states]);
            forward = message_step(forward, emissions[edge].clone().reshape([1, count, states]), transition, false);
        }
        let scores = logsumexp(forward + emissions[4].clone().reshape([1, count, states]), 2).reshape([count, 1])
            .mask_fill(prepared.invalid.clone(), f32::NEG_INFINITY).reshape([count]);
        // Detached segment maxima are only a stability shift, not a stopped normalizer.
        let maximum = Tensor::<1>::full([gold.groups], f32::NEG_INFINITY, &device)
            .select_assign(0, gold.group.clone(), scores.clone().detach(), IndexingUpdateOp::Max);
        let absent = maximum.clone().equal_elem(f32::NEG_INFINITY);
        let maximum = maximum.mask_fill(absent.clone(), 0.0);
        let total = Tensor::<1>::zeros([gold.groups], &device).select_assign(0, gold.group.clone(),
            (scores - maximum.clone().select(0, gold.group.clone())).exp(), IndexingUpdateOp::Add);
        let numerator = (total.mask_fill(absent.clone(), 1.0).log() + maximum).mask_fill(absent, f32::NEG_INFINITY);
        let denominator = log_evidence.clone().reshape([batch * queries]).select(0,prepared.owner.clone());
        -conditional_log_mass(numerator, denominator)
    }

    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        Self {
            leaves: std::array::from_fn(|field| {
                let leaf = &self.leaves[field];
                Leaf { log_probability: leaf.log_probability.clone().slice([row..row + 1, range.clone()]),
                    neural_logits: leaf.neural_logits.clone().slice([row..row + 1, range.clone()]),
                    log_normalizer: leaf.log_normalizer.clone().slice([row..row + 1, range.clone()]),
                    log_total_mass: leaf.log_total_mass.clone().slice([row..row + 1, range.clone()]),
                    table: if field == 0 { leaf.table.clone() } else {
                        LeafTable { shifted: leaf.table.shifted.clone().slice([row..row + 1]),
                            exponential: leaf.table.exponential.clone().slice([row..row + 1]) }
                    }, coordinates: leaf.coordinates.clone() }
            }),
            initial: self.initial.clone().slice([row..row + 1, range.clone()]),
            transitions: std::array::from_fn(|edge| self.transitions[edge].clone().slice([row..row + 1, range.clone()])),
            query_documents: std::sync::Arc::new(vec![std::sync::Arc::new(self.query_documents[row][range.clone()].to_vec())]),
            document_ranges: std::sync::Arc::new(vec![self.document_ranges[row].clone()]),
            none: self.none,
            missing: self.missing.clone().slice([row..row + 1, range]),
        }
    }

    /// Concatenate calls from the same circuit; their relation reweighting table is shared.
    pub fn cat_rows(rows: &[Self]) -> Self {
        assert!(!rows.is_empty());
        assert!(rows.iter().all(|row| row.none == rows[0].none), "concatenated calls share the endpoint axis");
        Self {
            leaves: std::array::from_fn(|field| Leaf {
                neural_logits: Tensor::cat(rows.iter().map(|row| row.leaves[field].neural_logits.clone()).collect(), 0),
                log_probability: Tensor::cat(rows.iter().map(|row| row.leaves[field].log_probability.clone()).collect(), 0),
                log_normalizer: Tensor::cat(rows.iter().map(|row| row.leaves[field].log_normalizer.clone()).collect(), 0),
                log_total_mass: Tensor::cat(rows.iter().map(|row| row.leaves[field].log_total_mass.clone()).collect(), 0),
                table: if field == 0 { rows[0].leaves[field].table.clone() } else {
                    LeafTable {
                        shifted: Tensor::cat(rows.iter().map(|row| row.leaves[field].table.shifted.clone()).collect(), 0),
                        exponential: Tensor::cat(rows.iter().map(|row| row.leaves[field].table.exponential.clone()).collect(), 0),
                    }
                }, coordinates: rows[0].leaves[field].coordinates.clone(),
            }),
            initial: Tensor::cat(rows.iter().map(|row| row.initial.clone()).collect(), 0),
            transitions: std::array::from_fn(|edge| Tensor::cat(rows.iter().map(|row| row.transitions[edge].clone()).collect(), 0)),
            query_documents: std::sync::Arc::new(rows.iter().flat_map(|row| row.query_documents.iter().cloned()).collect()),
            document_ranges: std::sync::Arc::new(rows.iter().flat_map(|row| row.document_ranges.iter().cloned()).collect()),
            none: rows[0].none,
            missing: Tensor::cat(rows.iter().map(|row| row.missing.clone()).collect(), 0),
        }
    }
}

impl PreparedCircuit<'_> {
    fn log_evidence(&self, detached: bool) -> Tensor<3> {
        computation(&self.log_evidence, detached)
    }

    pub fn conditional_log_marginals(&self, exclude_own_field: bool) -> (Tensor<3>, [Tensor<3>; 4]) {
        let (batch, queries, _) = self.call.shape();
        if batch * queries == 0 {
            return (Tensor::zeros(self.call.leaves[0].log_probability.dims(), &self.call.initial.device()),
                std::array::from_fn(|field| Tensor::zeros(self.call.leaves[field + 1].log_probability.dims(), &self.call.initial.device())));
        }
        let missing = if self.detached { self.call.missing.clone().inner() } else { self.call.missing.clone() };
        let impossible = self.log_evidence(self.detached).is_finite().bool_not().bool_or(missing.clone());
        let logs: [Tensor<3>; CIRCUIT_FIELDS] = std::array::from_fn(|field| {
            let weights = self.forward[field].clone() + self.backward[field].clone();
            // These messages never contain this field's own emission. Restore only
            // its unobserved leaf; all other observed potentials remain stopped.
            let mut log = if exclude_own_field && !self.detached {
                CircuitCall::marginal_leaf(&self.call.leaves[field].with_gradient_mask(None), weights, false)
            } else { self.call.marginal_using(field, weights, self.detached) };
            if !exclude_own_field {
                // Masks are expanded to the full shape: ndarray's mask_where/mask_fill do not broadcast a narrower mask.
                let dims = log.dims();
                let known = self.evidence.known.clone().slice([0..batch, 0..queries, field..field + 1]).expand(dims);
                let value = self.evidence.values.clone().slice([0..batch, 0..queries, field..field + 1]);
                let unequal = self.call.leaves[field].coordinates.clone().expand(dims).equal(value.expand(dims)).bool_not();
                let fixed = Tensor::zeros(dims, &log.device()).mask_fill(unequal, f32::NEG_INFINITY);
                log = log.mask_where(known, fixed);
            }
            if !exclude_own_field {
                let dims = log.dims();
                log = log.mask_fill(impossible.clone().expand(dims), f32::NEG_INFINITY);
            }
            let dims = log.dims();
            log.mask_fill(missing.clone().expand(dims), f32::NEG_INFINITY)
        });
        let [relation, ss, se, os, oe] = logs;
        (relation, [ss, se, os, oe])
    }

    fn candidates(&self, candidate: &Tensor<3, Bool>) -> Tensor<3, Bool> {
        let (batch, queries, _) = self.call.shape();
        assert_eq!(candidate.dims(), [batch, queries, CIRCUIT_FIELDS]);
        if batch * queries == 0 { return candidate.clone().inner(); }
        candidate.clone().inner().bool_and(self.evidence.known.clone().inner().bool_not())
            .bool_and(self.call.missing.clone().inner().bool_not().expand(candidate.dims()))
    }

    /// Exact fixed-order chain-rule sampling. Inactive fields are integrated out,
    /// never accidentally conditioned on their placeholder value.
    pub fn sample(&self, candidate: &Tensor<3, Bool>, uniforms: &Tensor<3>) -> CircuitSample {
        let (batch, queries, states) = self.call.shape();
        assert_eq!(uniforms.dims(), [batch, queries, CIRCUIT_FIELDS]);
        let candidate = self.candidates(candidate);
        if batch * queries == 0 { return self.empty_sample(); }
        let mut valid = self.log_evidence(true).is_finite().bool_and(self.call.missing.clone().inner().bool_not());
        let mut forward = self.call.initial.clone().inner();
        let mut chosen = Vec::with_capacity(CIRCUIT_FIELDS);
        for field in 0..CIRCUIT_FIELDS {
            let active = candidate.clone().slice([0..batch, 0..queries, field..field + 1]);
            let uniform = uniforms.clone().inner().slice([0..batch, 0..queries, field..field + 1]);
            let scores = self.call.marginal_using(field, forward.clone() + self.backward[field].clone().inner(), true);
            let (index, supported) = categorical(&scores, uniform);
            valid = valid.bool_and(active.clone().bool_not().bool_or(supported));
            let supplied = self.evidence.values.clone().inner().slice([0..batch, 0..queries, field..field + 1]);
            let choice = supplied.mask_where(active.clone(), index);
            if field < 4 {
                let leaf = &self.call.leaves[field];
                let safe = choice.clone().mask_fill(outside_axis(&choice, leaf.log_probability.dims()[2]), 0);
                let emission = leaf.log_probability.clone().inner().gather(2, safe.clone())
                    + leaf.table.selected(safe, true) - leaf.log_normalizer.clone().inner();
                let emission = self.emissions[field].clone().inner()
                    .mask_where(active.expand([batch, queries, states]), emission);
                forward = message_step(forward, emission, self.call.transitions[field].clone().inner(), false);
            }
            chosen.push(choice);
        }
        CircuitSample { values: Tensor::cat(chosen, 2), valid }
    }

    fn empty_sample(&self) -> CircuitSample {
        let (batch, queries, _) = self.call.shape();
        let device = self.call.initial.device();
        CircuitSample { values: int(Vec::new(), [batch, queries, CIRCUIT_FIELDS], &device),
            valid: boolean(Vec::new(), [batch, queries, 1], &device) }
    }

    /// Equivalent fast path when all four endpoints are supplied and only R is free.
    pub fn sample_observed_endpoints(&self, uniforms: &Tensor<3>) -> CircuitSample {
        let (batch, queries, _) = self.call.shape();
        assert_eq!(uniforms.dims(), [batch, queries, CIRCUIT_FIELDS]);
        if batch * queries == 0 { return self.empty_sample(); }
        let scores = self.call.marginal_using(0, self.call.initial.clone().inner() + self.backward[0].clone().inner(), true);
        let (relation, supported) = categorical(&scores, uniforms.clone().inner().slice([0..batch, 0..queries, 0..1]));
        let known = self.evidence.known.clone().inner().slice([0..batch, 0..queries, 0..1]);
        let relation = relation.mask_where(known, self.evidence.values.clone().inner().slice([0..batch, 0..queries, 0..1]))
            .mask_fill(self.call.missing.clone().inner(), 0);
        CircuitSample {
            values: Tensor::cat(vec![relation, self.evidence.values.clone().inner().slice([0..batch, 0..queries, 1..5])], 2),
            valid: self.log_evidence(true).is_finite().bool_and(supported)
                .bool_and(self.call.missing.clone().inner().bool_not()),
        }
    }

    /// |log Z(C) - log Z(C\\i) - log Z({i}) + log Z(empty)|.
    /// All queries use the same pre-commit evidence and candidate set. Inactive or
    /// undefined scores are +infinity; positive-mass singleton scores are exactly zero.
    pub fn absolute_dependence(&self, proposed: &Tensor<3, Int>, candidate: &Tensor<3, Bool>) -> Tensor<3> {
        let (batch, queries, _) = self.call.shape();
        assert_eq!(proposed.dims(), [batch, queries, CIRCUIT_FIELDS]);
        let candidate = self.candidates(candidate);
        if batch * queries == 0 { return Tensor::zeros([batch, queries, CIRCUIT_FIELDS], &self.call.initial.device()); }
        let complete = CircuitEvidence {
            values: self.evidence.values.clone().inner().mask_where(candidate.clone(), proposed.clone().inner()),
            known: self.evidence.known.clone().inner().bool_or(candidate.clone()),
        };
        let emissions = self.call.emissions_using(&complete, true);
        let (forward, backward) = self.call.messages_using(&emissions, true);
        let complete_log = logsumexp(forward[4].clone() + emissions[4].clone(), 2);
        let base_log = self.log_evidence(true);
        let singleton = candidate.clone().int().sum_dim(2).equal_elem(1);
        let mut scores = Vec::with_capacity(CIRCUIT_FIELDS);
        for field in 0..CIRCUIT_FIELDS {
            let active = candidate.clone().slice([0..batch, 0..queries, field..field + 1]);
            let without = logsumexp(forward[field].clone() + self.emissions[field].clone().inner() + backward[field].clone(), 2);
            let alone = logsumexp(self.forward[field].clone().inner() + emissions[field].clone()
                + self.backward[field].clone().inner(), 2);
            let valid = complete_log.clone().is_finite().bool_and(base_log.clone().is_finite())
                .bool_and(without.clone().is_finite()).bool_and(alone.clone().is_finite()).bool_and(active);
            let invalid = valid.bool_not();
            let score = (complete_log.clone().mask_fill(invalid.clone(), 0.0)
                - without.mask_fill(invalid.clone(), 0.0) - alone.mask_fill(invalid.clone(), 0.0)
                + base_log.clone().mask_fill(invalid.clone(), 0.0)).abs()
                .mask_fill(singleton.clone(), 0.0).mask_fill(invalid, f32::INFINITY);
            scores.push(score);
        }
        Tensor::cat(scores, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{SlotPlan, float};
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    const HIDDEN: [f64; 2] = [0.4, -0.6];
    const SOURCE: [[f64; 2]; 3] = [[0.2, -0.8], [0.7, 0.3], [-0.4, 0.5]];
    const LOGITS: [[f64; 3]; 5] = [
        [-0.4, 0.6, 0.1], [0.2, -0.3, 0.7], [-0.6, 0.8, 0.2],
        [0.5, 0.1, -0.5], [-0.2, 0.4, 0.9],
    ];
    const GOLD: [[usize; 5]; 2] = [[1, 0, 1, 1, 2], [2, 0, 0, 2, 1]];

    fn host<const D: usize>(value: &Tensor<D>) -> Vec<f64> {
        value.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
    }
    fn host_int<const D: usize>(value: &Tensor<D, Int>) -> Vec<i64> {
        value.to_data().try_to_vec_as::<i64>().unwrap()
    }
    fn close(actual: f64, expected: f64, tolerance: f64) {
        if actual.is_finite() && expected.is_finite() {
            assert!((actual - expected).abs() <= tolerance * (1.0 + expected.abs()), "{actual} != {expected}");
        } else { assert_eq!(actual, expected); }
    }
    fn tensor<const D: usize>(values: &[f64], shape: [usize; D], device: &Device) -> Tensor<D> {
        float(values.iter().map(|&value| value as f32).collect(), shape, device).require_grad()
    }
    fn parameters() -> Vec<f64> {
        (0..78).map(|index| (((index * 17 + 11) % 43) as f32 / 19.0 - 1.0) as f64).collect()
    }
    fn make_model(theta: &[f64], device: &Device) -> JointCircuit {
        let mut model = JointCircuitConfig::new(2, 3).with_states(2).init(device);
        let mut cursor = 0;
        let mut take = |size: usize| { let start = cursor; cursor += size; &theta[start..cursor] };
        model.relation_table = Param::from_tensor(tensor(take(6), [3, 2], device));
        for endpoint in &mut model.endpoints {
            endpoint.weight = Param::from_tensor(tensor(take(4), [2, 2], device));
            endpoint.bias = Some(Param::from_tensor(tensor(take(2), [2], device)));
        }
        model.initial_logits = Param::from_tensor(tensor(take(2), [2], device));
        model.transition_logits = Param::from_tensor(tensor(take(16), [4, 2, 2], device));
        for gate in &mut model.gates {
            gate.weight = Param::from_tensor(tensor(take(4), [2, 2], device));
            gate.bias = Some(Param::from_tensor(tensor(take(2), [2], device)));
        }
        assert_eq!(cursor, theta.len());
        model
    }
    struct Inputs {
        hidden: Tensor<3>,
        relation: Tensor<3>,
        tokens: [Tensor<3>; 4],
    }
    fn fixture_with_inputs(model: &JointCircuit, device: &Device) -> (CircuitCall, SourcePointerContext, Inputs) {
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]], 2), &[vec![1]]).unwrap();
        let mut context = SourcePointerContext::new(&plan,
            tensor(&SOURCE[..2].concat(), [1, 2, 2], device),
            &[SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] }],
            tensor(&SOURCE[2], [2], device)).unwrap();
        context.values = tensor(&SOURCE.concat(), [1, 3, 2], device);
        let inputs = Inputs {
            hidden: tensor(&HIDDEN, [1, 1, 2], device),
            relation: tensor(&LOGITS[0], [1, 1, 3], device),
            tokens: std::array::from_fn(|field| tensor(&LOGITS[field + 1], [1, 1, 3], device)),
        };
        let call = model.call(inputs.hidden.clone(), inputs.relation.clone(), &inputs.tokens,
            &model.endpoint_tables(&context), &Tensor::ones([1, 1], device), &CircuitEvidence::empty(1, 1, device));
        (call, context, inputs)
    }
    fn fixture(model: &JointCircuit, device: &Device) -> (CircuitCall, SourcePointerContext) {
        let (call, context, _) = fixture_with_inputs(model, device);
        (call, context)
    }
    fn evidence(values: [usize; 5], known: [bool; 5], device: &Device) -> CircuitEvidence {
        CircuitEvidence::from_host(values.map(|value| value as i64).to_vec(), known.to_vec(), 1, 1, device)
    }
    fn gold(device: &Device) -> JointGoldEvents {
        JointGoldEvents::from_host(vec![0, 0], GOLD.concat().into_iter().map(|value| value as i64).collect(),
            vec![0, 0], vec![true; 5], 1, device)
    }

    #[test]
    fn schema_domain_masks_actual_joint_nll_gradients_and_exact_samples() {
        let device=Device::ndarray().autodiff();
        let mut model=JointCircuitConfig::new(2,3).with_states(2).init(&device);
        model.relation_table=Param::from_tensor(Tensor::zeros([3,2],&device));
        for endpoint in &mut model.endpoints {
            endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));
            endpoint.bias=Some(Param::from_tensor(Tensor::zeros([2],&device)));
        }
        let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]],2),&[vec![1]]).unwrap();
        let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1])],3,0,&device).unwrap();
        let (_,context,inputs)=fixture_with_inputs(&model,&device);
        let relation=tensor(&[-0.4,0.6,1000.0],[1,1,3],&device);
        let supplied=CircuitEvidence::empty(1,1,&device);
        let call=model.call(inputs.hidden,domains.mask_logits(relation.clone()),&inputs.tokens,
            &model.endpoint_tables(&context),&Tensor::ones([1,1],&device),&supplied);
        let target=JointGoldEvents::from_host(vec![0],vec![1,0,0,0,0],vec![0],
            vec![true,false,false,false,false],1,&device);
        let nll=call.joint_nll_from_call(&target,&supplied).0;
        close(host(&nll)[0],(1.0+(-1.0f64).exp()).ln(),3e-6);
        let gradients=nll.backward();
        let gradient=host(&relation.grad(&gradients).unwrap());
        assert!(gradient[0]>0.0&&gradient[1]<0.0);
        assert_eq!(gradient[2],0.0,"foreign competition must have no training adjoint");
        let marginal=host(&call.prepared_decisions(&supplied).conditional_log_marginals(false).0.exp());
        assert_eq!(marginal[2],0.0);
        let candidate=boolean(vec![true,false,false,false,false],[1,1,5],&device);
        for draw in [0.0,0.2,0.5,0.999999] {
            let sample=call.prepared_decisions(&supplied).sample(&candidate,
                &Tensor::full([1,1,5],draw,&device));
            let label=host_int(&sample.values)[0] as usize;
            assert!(domains.contains(0,0,label),"exact sampler returned foreign label {label}");
        }
        let foreign=evidence([2,0,0,0,0],[true,false,false,false,false],&device);
        assert_eq!(host(&call.log_evidence(&foreign))[0],f64::NEG_INFINITY,
            "foreign retained evidence has impossible support");
    }

    #[test]
    fn schema_domain_views_keep_packed_documents_and_padding_separate() {
        let device=Device::ndarray();
        let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![1,1],vec![1]],2),&[vec![2,1],vec![1]])
            .unwrap().with_slot_padding(4);
        let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1]),(0,1,vec![0,2]),(1,0,vec![0,2])],3,0,&device).unwrap();
        let masked=host(&domains.mask_logits(Tensor::zeros([2,4,3],&device)));
        for row in 0..2 { for query in 0..4 { for label in 0..3 {
            assert_eq!(masked[(row*4+query)*3+label].is_finite(),domains.contains(row,query,label));
        }}}
        assert!(RelationDomains::new(&plan,&[(0,0,vec![0,1])],3,0,&device).is_err());
    }
    fn softmax(values: &[f64]) -> Vec<f64> {
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = values.iter().map(|value| (value - maximum).exp()).collect();
        let total: f64 = weights.iter().sum();
        weights.into_iter().map(|weight| weight / total).collect()
    }
    fn linear(parameters: &[f64], input: [f64; 2]) -> [f64; 2] {
        std::array::from_fn(|state| input[0] * parameters[state] + input[1] * parameters[2 + state] + parameters[4 + state])
    }
    struct Dense {
        entries: Vec<([usize; 5], f64)>,
    }
    impl Dense {
        // Independent FP64 enumeration over all 3^5 value tuples and 2^5 state paths.
        // It starts from raw parameters/logits, not circuit messages or normalizers.
        fn new(theta: &[f64]) -> Self { Self::with_inputs(theta, HIDDEN, SOURCE, LOGITS) }
        fn with_inputs(theta: &[f64], hidden: [f64; 2], source: [[f64; 2]; 3], logits: [[f64; 3]; 5]) -> Self {
            let factorized: [Vec<f64>; 5] = std::array::from_fn(|field| softmax(&logits[field]));
            let mut leaves = [[[0.0; 3]; 2]; 5];
            for field in 0..5 { for state in 0..2 {
                let terms: [f64; 3] = std::array::from_fn(|value| {
                    let raw = if field == 0 { theta[value * 2 + state] }
                        else { linear(&theta[6 + (field - 1) * 6..12 + (field - 1) * 6], source[value])[state] };
                    8.0 * (raw / 8.0).tanh()
                });
                let total: f64 = (0..3).map(|value| factorized[field][value] * terms[value].exp()).sum();
                for value in 0..3 { leaves[field][state][value] = factorized[field][value] * terms[value].exp() / total; }
            }}
            let gate: [[f64; 2]; 5] = std::array::from_fn(|field| linear(&theta[48 + field * 6..54 + field * 6], hidden));
            let initial = softmax(&[theta[30] + gate[0][0], theta[31] + gate[0][1]]);
            let transitions: [[[f64; 2]; 2]; 4] = std::array::from_fn(|edge| std::array::from_fn(|from| {
                softmax(&[theta[32 + edge * 4 + from * 2] + gate[edge + 1][0],
                    theta[33 + edge * 4 + from * 2] + gate[edge + 1][1]]).try_into().unwrap()
            }));
            let mut entries = Vec::with_capacity(243);
            for code in 0..243usize {
                let mut remaining = code;
                let values: [usize; 5] = std::array::from_fn(|_| { let value = remaining % 3; remaining /= 3; value });
                let mut probability = 0.0;
                for path in 0..32usize {
                    let states: [usize; 5] = std::array::from_fn(|field| (path >> field) & 1);
                    let mut weight = initial[states[0]];
                    for field in 0..5 {
                        weight *= leaves[field][states[field]][values[field]];
                        if field < 4 { weight *= transitions[field][states[field]][states[field + 1]]; }
                    }
                    probability += weight;
                }
                entries.push((values, probability));
            }
            Self { entries }
        }
        fn mass(&self, values: [usize; 5], known: [bool; 5]) -> f64 {
            self.entries.iter().filter(|(candidate, _)| (0..5).all(|field| !known[field] || candidate[field] == values[field]))
                .map(|(_, probability)| probability).sum()
        }
        fn marginal(&self, field: usize, values: [usize; 5], known: [bool; 5], exclude_own: bool) -> Vec<f64> {
            let mut known = known;
            if exclude_own { known[field] = false; }
            let denominator = self.mass(values, known);
            (0..3).map(|value| {
                if known[field] && values[field] != value { return f64::NEG_INFINITY; }
                let mut candidate = values; candidate[field] = value;
                let mut selected = known; selected[field] = true;
                (self.mass(candidate, selected) / denominator).ln()
            }).collect()
        }
        fn event_nll(&self, alternatives: &[[usize; 5]], supervised: [bool; 5],
            values: [usize; 5], known: [bool; 5]) -> f64 {
            let numerator: f64 = self.entries.iter().filter(|(candidate, _)| {
                (0..5).all(|field| !known[field] || candidate[field] == values[field])
                    && alternatives.iter().any(|target| (0..5).all(|field| !supervised[field] || candidate[field] == target[field]))
            }).map(|(_, probability)| probability).sum();
            -(numerator / self.mass(values, known)).ln()
        }
        fn nll(&self) -> f64 {
            self.event_nll(&GOLD, [true; 5], [0; 5], [false, true, false, false, false])
        }
    }

    fn event(alternatives: &[[usize; 5]], supervised: [bool; 5], device: &Device) -> JointGoldEvents {
        JointGoldEvents::from_host(vec![0; alternatives.len()],
            alternatives.concat().into_iter().map(|value| value as i64).collect(),
            vec![0; alternatives.len()], supervised.to_vec(), 1, device)
    }

    fn enumeration_case(device: &Device) {
        let theta = parameters();
        let model = make_model(&theta, device);
        let (call, _) = fixture(&model, device);
        let dense = Dense::new(&theta);
        close(dense.entries.iter().map(|(_, probability)| probability).sum(), 1.0, 1e-12);
        for &(values, probability) in &dense.entries {
            close(host(&call.log_evidence(&evidence(values, [true; 5], device)))[0].exp(), probability, 3e-5);
        }
        let values = [1, 0, 2, 1, 2];
        for mask in 0..32 {
            let known = std::array::from_fn(|field| mask & (1 << field) != 0);
            let supplied = evidence(values, known, device);
            close(host(&call.log_evidence(&supplied))[0].exp(), dense.mass(values, known), 3e-5);
            let prepared = call.prepared(&supplied);
            for exclude in [false, true] {
                let (relation, endpoints) = prepared.conditional_log_marginals(exclude);
                let logs = [relation, endpoints[0].clone(), endpoints[1].clone(), endpoints[2].clone(), endpoints[3].clone()];
                for field in 0..5 {
                    let actual = host(&logs[field]);
                    for (&actual, expected) in actual.iter().zip(dense.marginal(field, values, known, exclude)) {
                        close(actual, expected, 3e-5);
                    }
                    close(actual.iter().map(|value| value.exp()).sum(), 1.0, 3e-5);
                }
            }
        }
        let cases = [
            (vec![GOLD[0]], [true; 5], [0; 5], [false; 5]),
            (GOLD.to_vec(), [true; 5], [0; 5], [false, true, false, false, false]),
            (vec![GOLD[0], [2, 1, 1, 0, 0]], [true; 5], [0; 5], [false, true, false, false, false]),
            (vec![[1, 0, 0, 1, 1], [1, 0, 1, 0, 0], [2, 0, 1, 1, 1]], [true; 5], [0; 5], [false; 5]),
            (vec![[0; 5], [2, 0, 0, 0, 0]], [true, false, false, false, false], [0; 5], [false; 5]),
            (GOLD.to_vec(), [false, true, true, true, true], [0; 5], [false; 5]),
            (GOLD.to_vec(), [false, true, true, false, false], [0; 5], [false; 5]),
            (GOLD.to_vec(), [false, false, false, true, true], [0; 5], [false, true, false, false, false]),
            (vec![GOLD[0]], [true; 5], GOLD[0], [true; 5]),
        ];
        for (alternatives, supervised, values, known) in cases {
            let targets = event(&alternatives, supervised, device);
            let supplied = evidence(values, known, device);
            let expected = dense.event_nll(&alternatives, supervised, values, known);
            close(host(&call.joint_event_nll(&targets, &supplied))[0], expected, 4e-5);
            let (sum, count) = call.joint_nll_from_call(&targets, &supplied);
            assert_eq!(count, 1);
            close(host(&sum)[0], expected, 4e-5);
        }
        let labels = [[0; 5], [2, 0, 0, 0, 0]];
        let mask = [true, false, false, false, false];
        let union = host(&call.joint_event_nll(&event(&labels, mask, device), &CircuitEvidence::empty(1, 1, device)))[0];
        let averaged_ce = -(dense.mass(labels[0], mask).ln() + dense.mass(labels[1], mask).ln()) / 2.0;
        assert!((union - averaged_ce).abs() > 0.1, "label alternatives are a union, not a uniform target");
        let spans = evidence([2, 0, 2, 1, 2], [true; 5], device);
        for (actual, expected) in host(&call.relation_given_spans(&spans)).into_iter()
            .zip(dense.marginal(0, [2, 0, 2, 1, 2], [true; 5], true)) { close(actual, expected, 3e-5); }
        let unknown = CircuitEvidence {
            values: int(vec![i32::MAX; 5], [1, 1, 5], device),
            known: boolean(vec![false; 5], [1, 1, 5], device),
        };
        for (actual, expected) in host(&call.conditional_log_marginals(&unknown, true).0).into_iter()
            .zip(dense.marginal(0, [0; 5], [false; 5], true)) { close(actual, expected, 3e-5); }
    }

    fn shared_relation_case(device: &Device) {
        let theta = parameters();
        let model = make_model(&theta, device);
        assert_eq!(model.relation_table.val().dims(), [3, 2]);
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2], vec![2]], 2),
            &[vec![2], vec![2]]).unwrap();
        let context = SourcePointerContext::new(&plan, tensor(&SOURCE[..2].concat().repeat(2), [2, 2, 2], device), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] },
            SourcePointerDocument { row: 1, document: 0, first_token: 0, text: "xy", token_offsets: &[(0, 1), (1, 2)] },
        ], tensor(&SOURCE[2], [2], device)).unwrap();
        let call = model.call(tensor(&HIDDEN.repeat(4), [2, 2, 2], device),
            tensor(&LOGITS[0].repeat(4), [2, 2, 3], device),
            &std::array::from_fn(|field| tensor(&LOGITS[field + 1].repeat(4), [2, 2, 3], device)),
            &model.endpoint_tables(&context), &Tensor::ones([2, 2], device), &CircuitEvidence::empty(2, 2, device));
        assert_eq!(call.leaves[0].table.shifted.dims(), [1, 3, 2]);
        assert_eq!(call.leaves[0].table.exponential.dims(), [1, 3, 2]);
        let tuples: [[usize; 5]; 4] = [[2, 0, 1, 1, 0], [0, 1, 2, 0, 2], [1, 2, 0, 2, 1], [2, 1, 1, 0, 2]];
        let evidence = CircuitEvidence::from_host(tuples.concat().into_iter().map(|value| value as i64).collect(),
            vec![true; 20], 2, 2, device);
        let prepared = call.prepared(&evidence);
        let dense = Dense::new(&theta);
        for exclude in [false, true] {
            let (relation, endpoints) = prepared.conditional_log_marginals(exclude);
            let logs = [relation, endpoints[0].clone(), endpoints[1].clone(), endpoints[2].clone(), endpoints[3].clone()];
            for field in 0..5 {
                let actual = host(&logs[field]);
                for (query, &tuple) in tuples.iter().enumerate() {
                    for (value, expected) in dense.marginal(field, tuple, [true; 5], exclude).into_iter().enumerate() {
                        close(actual[query * 3 + value], expected, 3e-5);
                    }
                }
            }
        }
        let view = call.slot_view(1, 0..2);
        assert_eq!(view.leaves[0].table.shifted.dims(), [1, 3, 2]);
        let actual = host(&view.conditional_log_marginals(&evidence.slot_view(1, 0..2), true).0);
        for (query, tuple) in tuples[2..].iter().enumerate() {
            for (value, expected) in dense.marginal(0, *tuple, [true; 5], true).into_iter().enumerate() {
                close(actual[query * 3 + value], expected, 3e-5);
            }
        }
    }

    fn gradient_case(device: &Device) {
        let theta = parameters();
        for supervised in [[true; 5], [false, true, true, false, false]] {
            let model = make_model(&theta, device);
            let (unmasked, context, inputs) = fixture_with_inputs(&model, device);
            let known = [false, true, false, false, false];
            let supplied = evidence([0; 5], known, device);
            let call = model.call(inputs.hidden.clone(), inputs.relation.clone(), &inputs.tokens,
                &model.endpoint_tables(&context), &Tensor::ones([1, 1], device), &supplied);
            for (actual, expected) in host(&call.log_evidence(&evidence(GOLD[0], [true; 5], device))).into_iter()
                .zip(host(&unmasked.log_evidence(&evidence(GOLD[0], [true; 5], device)))) { close(actual, expected, 0.0); }
            let objective = |dense: Dense| dense.event_nll(&GOLD, supervised, [0; 5], known);
            let gradients = call.joint_nll_from_call(&event(&GOLD, supervised, device), &supplied).0.backward();
            let grad = |value: &Tensor<2>| value.grad(&gradients).map(|gradient| host(&gradient))
                .unwrap_or_else(|| vec![0.0; value.dims().iter().product()]);
            let grad1 = |value: &Tensor<1>| value.grad(&gradients).map(|gradient| host(&gradient))
                .unwrap_or_else(|| vec![0.0; value.dims().iter().product()]);
            let grad3 = |value: &Tensor<3>| value.grad(&gradients).map(|gradient| host(&gradient))
                .unwrap_or_else(|| vec![0.0; value.dims().iter().product()]);
            let mut actual = grad(&model.relation_table.val());
            for endpoint in &model.endpoints {
                actual.extend(grad(&endpoint.weight.val()));
                actual.extend(grad1(&endpoint.bias.as_ref().unwrap().val()));
            }
            actual.extend(grad1(&model.initial_logits.val()));
            actual.extend(grad3(&model.transition_logits.val()));
            for gate in &model.gates {
                actual.extend(grad(&gate.weight.val()));
                actual.extend(grad1(&gate.bias.as_ref().unwrap().val()));
            }
            assert_eq!(actual.len(), theta.len());
            // Central FP64 differences: h=1e-5, FP32 tolerance 8e-5*(1+|expected|).
            for index in 0..theta.len() {
                let mut plus = theta.clone(); plus[index] += 1e-5;
                let mut minus = theta.clone(); minus[index] -= 1e-5;
                close(actual[index], (objective(Dense::new(&plus)) - objective(Dense::new(&minus))) / 2e-5, 8e-5);
            }
            let hidden_gradient = grad3(&inputs.hidden);
            for index in 0..2 {
                let mut plus = HIDDEN; plus[index] += 1e-5;
                let mut minus = HIDDEN; minus[index] -= 1e-5;
                close(hidden_gradient[index], (objective(Dense::with_inputs(&theta, plus, SOURCE, LOGITS))
                    - objective(Dense::with_inputs(&theta, minus, SOURCE, LOGITS))) / 2e-5, 8e-5);
            }
            let source_gradient = grad3(&context.values);
            for index in 0..6 {
                let mut plus = SOURCE; plus[index / 2][index % 2] += 1e-5;
                let mut minus = SOURCE; minus[index / 2][index % 2] -= 1e-5;
                close(source_gradient[index], (objective(Dense::with_inputs(&theta, HIDDEN, plus, LOGITS))
                    - objective(Dense::with_inputs(&theta, HIDDEN, minus, LOGITS))) / 2e-5, 8e-5);
            }
            for field in 0..5 {
                let actual = if field == 0 { grad3(&inputs.relation) } else { grad3(&inputs.tokens[field - 1]) };
                for index in 0..3 {
                    // Stop-gradient oracle holds observed forward potentials fixed.
                    let expected = if known[field] { 0.0 } else {
                        let mut plus = LOGITS; plus[field][index] += 1e-5;
                        let mut minus = LOGITS; minus[field][index] -= 1e-5;
                        (objective(Dense::with_inputs(&theta, HIDDEN, SOURCE, plus))
                            - objective(Dense::with_inputs(&theta, HIDDEN, SOURCE, minus))) / 2e-5
                    };
                    close(actual[index], expected, if known[field] { 0.0 } else { 8e-5 });
                }
            }
            assert!(actual[6..30].iter().any(|value| value.abs() > 1e-6), "content tables remain trainable");
            if supervised[0] {
                assert!(grad3(&inputs.relation).iter().any(|value| value.abs() > 1e-5));
                assert!(actual[..6].iter().any(|value| value.abs() > 1e-6));
                assert!(actual[48..].iter().any(|value| value.abs() > 1e-6));
            }
        }
        let model = make_model(&theta, device);
        let (call, _) = fixture(&model, device);
        let supplied = evidence([0; 5], [false, true, false, false, false], device);
        let marginal = call.conditional_log_marginals(&supplied, true).0.slice([0..1, 0..1, 2..3]).sum();
        let gradients = marginal.backward();
        let actual = host(&model.relation_table.val().grad(&gradients).unwrap());
        for index in 0..6 {
            let mut plus = theta.clone(); plus[index] += 1e-5;
            let mut minus = theta.clone(); minus[index] -= 1e-5;
            let known = [false, true, false, false, false];
            close(actual[index], (Dense::new(&plus).marginal(0, [0; 5], known, true)[2]
                - Dense::new(&minus).marginal(0, [0; 5], known, true)[2]) / 2e-5, 8e-5);
        }
    }

    fn identity_case(device: &Device) {
        let mut product = JointCircuitConfig::new(2, 3).with_states(2).init(device);
        product.relation_table = Param::from_tensor(Tensor::zeros([3, 2], device));
        for endpoint in &mut product.endpoints {
            endpoint.weight = Param::from_tensor(Tensor::zeros([2, 2], device));
            endpoint.bias = Some(Param::from_tensor(Tensor::zeros([2], device)));
        }
        let (call, _) = fixture(&product, device);
        let supplied = evidence([0; 5], [false, true, false, false, false], device);
        let product_probability: f64 = GOLD.iter().map(|tuple| (0..5).filter(|&field| field != 1)
            .map(|field| softmax(&LOGITS[field])[tuple[field]]).product::<f64>()).sum();
        let nll = host(&call.joint_nll_from_call(&gold(device), &supplied).0)[0];
        close(nll, -product_probability.ln(), 3e-6);
        assert!(nll > 1.0, "an accidentally retained factorized baseline would give zero");
        let candidate = boolean(vec![true; 5], [1, 1, 5], device);
        let prepared = call.prepared_decisions(&supplied);
        let sampled = prepared.sample(&candidate, &tensor(&[0.1, 0.3, 0.5, 0.7, 0.9], [1, 1, 5], device));
        let delta = host(&prepared.absolute_dependence(&sampled.values, &candidate));
        for field in [0, 2, 3, 4] { close(delta[field], 0.0, 3e-6); }
        assert_eq!(delta[1], f64::INFINITY);
    }

    fn observed_gradients_case(device: &Device) {
        let masks: Vec<[bool; 5]> = (0..5).map(|observed| std::array::from_fn(|field| field == observed))
            .chain([[false, true, true, true, true]]).collect();
        for known in masks {
            let model = make_model(&parameters(), device);
            let (original, context, inputs) = fixture_with_inputs(&model, device);
            let supplied = evidence(GOLD[0], known, device);
            let masked = model.call(inputs.hidden.clone(), inputs.relation.clone(), &inputs.tokens,
                &model.endpoint_tables(&context), &Tensor::ones([1, 1], device), &supplied);
            let extended = original.with_gradient_evidence(&supplied);
            let full = evidence(GOLD[0], [true; 5], device);
            assert_eq!(host(&original.log_evidence(&full)), host(&masked.log_evidence(&full)));
            assert_eq!(host(&original.log_evidence(&full)), host(&extended.log_evidence(&full)));
            let gradients = masked.joint_nll_from_call(&event(&[GOLD[0]], [true; 5], device), &supplied).0.backward();
            for field in 0..5 {
                let input = if field == 0 { &inputs.relation } else { &inputs.tokens[field - 1] };
                let gradient = input.grad(&gradients).map(|gradient| host(&gradient)).unwrap_or_else(|| vec![0.0; 3]);
                if known[field] { assert_eq!(gradient, vec![0.0; 3], "observed field {field}"); }
                else { assert!(gradient.iter().any(|value| value.abs() > 1e-6), "unobserved field {field}"); }
            }
            assert!(host(&model.transition_logits.val().grad(&gradients).unwrap()).iter().any(|value| value.abs() > 1e-7));
        }
        let model = make_model(&parameters(), device);
        let (call, _, inputs) = fixture_with_inputs(&model, device);
        let chosen = evidence(GOLD[0], [true; 5], device);
        let readout = call.relation_given_spans(&chosen).slice([0..1, 0..1, 1..2]).sum();
        let gradients = readout.backward();
        for input in inputs.tokens {
            let gradient = input.grad(&gradients).map(|gradient| host(&gradient)).unwrap_or_else(|| vec![0.0; 3]);
            assert_eq!(gradient, vec![0.0; 3], "chosen endpoints are observed by the differentiable confidence readout");
        }
        assert!(host(&inputs.relation.grad(&gradients).unwrap()).iter().any(|value| value.abs() > 1e-6));
    }

    fn self_excluded_gradients_case(device: &Device) {
        let theta = parameters();
        let dense = Dense::new(&theta);
        for queried in 0..CIRCUIT_FIELDS {
            let mut reference: Option<Vec<f64>> = None;
            for direct in [false, true] {
                let model = make_model(&theta, device);
                let (call, _, inputs) = fixture_with_inputs(&model, device);
                let committed = evidence(GOLD[0], [true; 5], device);
                let masked = call.with_gradient_evidence(&committed);
                let (relation, endpoints) = if direct {
                    call.conditional_log_marginals(&committed, true)
                } else { masked.prepared(&committed).conditional_log_marginals(true) };
                let selected = if queried == 0 { relation } else { endpoints[queried - 1].clone() };
                for (actual, expected) in host(&selected).into_iter()
                    .zip(dense.marginal(queried, GOLD[0], [true; 5], true)) { close(actual, expected, 3e-5); }
                let value = GOLD[0][queried];
                let gradients = (-selected.slice([0..1, 0..1, value..value + 1]).sum()).backward();
                for field in 0..CIRCUIT_FIELDS {
                    let input = if field == 0 { &inputs.relation } else { &inputs.tokens[field - 1] };
                    let actual = input.grad(&gradients).map(|gradient| host(&gradient)).unwrap_or_else(|| vec![0.0; 3]);
                    if field != queried {
                        assert_eq!(actual, vec![0.0; 3], "other observed field {field}, queried {queried}");
                        continue;
                    }
                    assert!(actual.iter().any(|value| value.abs() > 1e-6), "queried field regains its neural gradient");
                    for coordinate in 0..3 {
                        let mut plus = LOGITS; plus[field][coordinate] += 1e-5;
                        let mut minus = LOGITS; minus[field][coordinate] -= 1e-5;
                        let expected = (-Dense::with_inputs(&theta, HIDDEN, SOURCE, plus)
                            .marginal(field, GOLD[0], [true; 5], true)[value]
                            + Dense::with_inputs(&theta, HIDDEN, SOURCE, minus)
                                .marginal(field, GOLD[0], [true; 5], true)[value]) / 2e-5;
                        close(actual[coordinate], expected, 8e-5);
                    }
                }
                let mut parameters = host(&model.relation_table.val().grad(&gradients).unwrap());
                for endpoint in &model.endpoints {
                    parameters.extend(host(&endpoint.weight.val().grad(&gradients).unwrap()));
                    parameters.extend(host(&endpoint.bias.as_ref().unwrap().val().grad(&gradients).unwrap()));
                }
                parameters.extend(host(&model.initial_logits.val().grad(&gradients).unwrap()));
                parameters.extend(host(&model.transition_logits.val().grad(&gradients).unwrap()));
                for gate in &model.gates {
                    parameters.extend(host(&gate.weight.val().grad(&gradients).unwrap()));
                    parameters.extend(host(&gate.bias.as_ref().unwrap().val().grad(&gradients).unwrap()));
                }
                if let Some(reference) = &reference {
                    for (actual, &expected) in parameters.iter().zip(reference) { close(*actual, expected, 1e-6); }
                } else { reference = Some(parameters); }
            }
        }
    }

    #[test]
    fn joint_circuit_self_excluded_readouts_restore_own_gradient_and_mask_other_evidence_cpu() {
        self_excluded_gradients_case(&Device::ndarray().autodiff());
    }

    fn singleton_support_case(device: &Device) {
        let model = make_model(&parameters(), device);
        let (_, context, inputs) = fixture_with_inputs(&model, device);
        let supplied = CircuitEvidence::empty(1, 1, device);
        let call = model.call(inputs.hidden, tensor(&[f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY], [1, 1, 3], device),
            &std::array::from_fn(|_| tensor(&[f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0], [1, 1, 3], device)),
            &model.endpoint_tables(&context), &Tensor::ones([1, 1], device), &supplied);
        let tuple = [1, context.none, context.none, context.none, context.none];
        close(host(&call.log_evidence(&evidence(tuple, [true; 5], device)))[0], 0.0, 3e-6);
        close(host(&call.joint_nll_from_call(&event(&[tuple], [true; 5], device), &supplied).0)[0], 0.0, 3e-6);
        let sample = call.prepared_decisions(&supplied).sample(&boolean(vec![true; 5], [1, 1, 5], device),
            &tensor(&[0.0, 0.25, 0.5, 0.75, 0.9999], [1, 1, 5], device));
        assert_eq!(host_int(&sample.values), tuple.map(|value| value as i64));
        assert_eq!(sample.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true]);
    }

    #[test]
    fn joint_circuit_every_observed_potential_and_chosen_endpoint_readout_has_zero_gradient_cpu() {
        observed_gradients_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_singleton_support_and_none_have_unit_mass_cpu() {
        singleton_support_case(&Device::ndarray().autodiff());
    }

    fn padding_case(device: &Device) {
        let evaluate = |dirty: bool| {
            let model = make_model(&parameters(), device);
            let layout = DocumentLayout::packed(vec![vec![2], vec![2], vec![]], 4);
            let plan = SlotPlan::queries(&layout, &[vec![2], vec![1], vec![]]).unwrap().with_slot_padding(4);
            let source_data: Vec<f64> = (0..3 * 4 * 2).map(|index| {
                let row = index / 8; let token = (index / 2) % 4;
                if dirty && (row == 2 || token >= 2) { if index % 2 == 0 { f64::NAN } else { f64::INFINITY } }
                else { index as f64 / 17.0 - 0.5 }
            }).collect();
            let source = tensor(&source_data, [3, 4, 2], device);
            let context = SourcePointerContext::new(&plan, source.clone(), &[
                SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] },
                SourcePointerDocument { row: 1, document: 0, first_token: 0, text: "xy", token_offsets: &[(0, 1), (1, 2)] },
            ], tensor(&SOURCE[2], [2], device)).unwrap();
            let real = |query: usize| [0, 1, 4].contains(&query);
            let hidden = tensor(&(0..24).map(|index| if dirty && !real(index / 2) { f64::NAN } else { HIDDEN[index % 2] }).collect::<Vec<_>>(), [3, 4, 2], device);
            let relation = tensor(&(0..36).map(|index| if dirty && !real(index / 3) { f64::INFINITY } else { LOGITS[0][index % 3] }).collect::<Vec<_>>(), [3, 4, 3], device);
            let tokens: [Tensor<3>; 4] = std::array::from_fn(|field| tensor(&(0..60).map(|index| {
                let query = index / 5; let token = index % 5;
                if dirty && (!real(query) || (2..4).contains(&token)) { if token % 2 == 0 { f64::NAN } else { f64::NEG_INFINITY } }
                else { LOGITS[field + 1][if token == 4 { 2 } else { token % 2 }] }
            }).collect::<Vec<_>>(), [3, 4, 5], device));
            let tables = model.endpoint_tables(&context);
            // Query 1 is valid but partially known, and has no supervised event.
            let mut supplied_known = vec![false; 60]; supplied_known[6] = true;
            let supplied = CircuitEvidence::from_host(vec![0; 60], supplied_known, 3, 4, device);
            let call = model.call(hidden.clone(), relation.clone(), &tokens, &tables,
                &plan.tensors(device).slot_valid, &supplied);
            let gold = JointGoldEvents::from_host(vec![0, 4, 0, 4],
                vec![1, 0, 1, 1, 4, 1, 0, 1, 1, 4, 2, 0, 0, 4, 1, 2, 0, 0, 4, 1],
                vec![0, 1, 0, 1], vec![true; 10], 2, device);
            let loss = call.joint_nll_from_call(&gold, &supplied).0;
            let value = host(&loss)[0];
            let gradients = loss.backward();
            let source_gradient = host(&source.grad(&gradients).unwrap());
            let hidden_gradient = host(&hidden.grad(&gradients).unwrap());
            let relation_gradient = host(&relation.grad(&gradients).unwrap());
            let token_gradients: Vec<_> = tokens.iter().flat_map(|token| host(&token.grad(&gradients).unwrap())).collect();
            let mut parameter_gradient = host(&model.relation_table.val().grad(&gradients).unwrap());
            for endpoint in &model.endpoints { parameter_gradient.extend(host(&endpoint.weight.val().grad(&gradients).unwrap())); }
            for gate in &model.gates { parameter_gradient.extend(host(&gate.weight.val().grad(&gradients).unwrap())); }
            assert!(source_gradient.iter().chain(&hidden_gradient).chain(&relation_gradient).chain(&token_gradients)
                .chain(&parameter_gradient).all(|value| value.is_finite()));
            for range in [4..8, 12..24] { assert!(source_gradient[range].iter().all(|&value| value == 0.0)); }
            for range in [2..8, 10..24] { assert!(hidden_gradient[range].iter().all(|&value| value == 0.0)); }
            for range in [3..12, 15..36] { assert!(relation_gradient[range].iter().all(|&value| value == 0.0)); }
            for field in 0..4 {
                let gradient = &token_gradients[field * 60..(field + 1) * 60];
                for index in [2, 3, 22, 23] { assert_eq!(gradient[index], 0.0); }
                for range in [5..20, 25..60] { assert!(gradient[range].iter().all(|&value| value == 0.0)); }
            }
            // Padded/unknown/zero-weight queries are omitted before event construction.
            let empty = JointGoldEvents::from_host(vec![], vec![], vec![], vec![], 0, device);
            let (empty_loss, groups) = call.joint_nll_from_call(&empty, &supplied);
            assert_eq!(groups, 0); assert_eq!(host(&empty_loss), vec![0.0]);
            assert!(!empty_loss.is_tracked(), "no graph for absent supervision");
            let logs = call.slot_view(0, 0..1).conditional_log_marginals(&supplied.slot_view(0, 0..1), true);
            for field in 0..4 {
                let values = host(&logs.1[field]);
                assert_eq!(values[2], f64::NEG_INFINITY); assert_eq!(values[3], f64::NEG_INFINITY);
                close(values.iter().map(|value| value.exp()).sum(), 1.0, 3e-5);
            }
            (value, parameter_gradient)
        };
        let (clean_loss, clean_gradients) = evaluate(false);
        let (dirty_loss, dirty_gradients) = evaluate(true);
        close(dirty_loss, clean_loss, 3e-5);
        for (actual, expected) in dirty_gradients.into_iter().zip(clean_gradients) { close(actual, expected, 3e-5); }
    }

    fn impossible_evidence_case(device: &Device) {
        let model = make_model(&parameters(), device);
        let (_, context, inputs) = fixture_with_inputs(&model, device);
        let tables = model.endpoint_tables(&context);
        for case in 0..4 {
            let relation = if case == 0 { tensor(&[0.0, f64::NEG_INFINITY, -1.0], [1, 1, 3], device) }
                else { inputs.relation.clone() };
            let tokens: [Tensor<3>; 4] = std::array::from_fn(|field| tensor(&match (case, field) {
                (1, 0) => [0.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
                (1, 1) => [f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY],
                (2, 0) => [f64::NEG_INFINITY; 3],
                _ => LOGITS[field + 1],
            }, [1, 1, 3], device));
            let supplied = match case {
                0 => evidence([1, 0, 0, 0, 0], [true, false, false, false, false], device),
                1 => evidence([0, 1, 0, 0, 0], [false, true, true, false, false], device),
                2 => CircuitEvidence::empty(1, 1, device),
                _ => evidence([0, i32::MAX as usize, 0, 0, 0], [false, true, false, false, false], device),
            };
            let call = model.call(inputs.hidden.clone(), relation, &tokens, &tables, &Tensor::ones([1, 1], device), &supplied);
            assert_eq!(host(&call.log_evidence(&supplied)), vec![f64::NEG_INFINITY]);
            let prepared = call.prepared_decisions(&supplied);
            let candidate = boolean(vec![true; 5], [1, 1, 5], device);
            let sampled = prepared.sample(&candidate, &tensor(&[0.5; 5], [1, 1, 5], device));
            assert_eq!(sampled.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![false]);
            assert!(host(&prepared.absolute_dependence(&sampled.values, &candidate)).iter().all(|value| *value == f64::INFINITY));
            let (relation, endpoints) = prepared.conditional_log_marginals(false);
            for log in std::iter::once(&relation).chain(endpoints.iter()) {
                assert!(host(log).iter().all(|value| *value == f64::NEG_INFINITY), "no fabricated known-field delta");
            }
            assert_eq!(host(&call.joint_nll_from_call(&gold(device), &supplied).0), vec![f64::INFINITY]);
            if case == 2 {
                let tuple_sum: f64 = (0..243usize).map(|mut code| {
                    let values = std::array::from_fn(|_| { let value = code % 3; code /= 3; value });
                    host(&call.log_evidence(&evidence(values, [true; 5], device)))[0].exp()
                }).sum();
                assert_eq!(tuple_sum, 0.0);
                assert!(host(&call.relation_given_spans(&CircuitEvidence::empty(1, 1, device)))
                    .iter().all(|value| *value == f64::NEG_INFINITY));
            }
        }
        let relation = tensor(&[0.0, f64::NEG_INFINITY, -1.0], [1, 1, 3], device);
        let supplied = CircuitEvidence::empty(1, 1, device);
        let call = model.call(inputs.hidden, relation, &inputs.tokens, &tables, &Tensor::ones([1, 1], device), &supplied);
        let impossible = event(&[[1, 0, 0, 0, 0]], [true, false, false, false, false], device);
        assert_eq!(host(&call.joint_nll_from_call(&impossible, &supplied).0), vec![f64::INFINITY]);
    }

    fn observed_endpoints_case(device: &Device) {
        let model = make_model(&parameters(), device);
        let (_, context, inputs) = fixture_with_inputs(&model, device);
        let tables = model.endpoint_tables(&context);
        for case in 0..6 {
            let relation = match case {
                4 => tensor(&[f64::NEG_INFINITY; 3], [1, 1, 3], device),
                5 => Tensor::full([1, 1, 3], f32::NAN, device),
                _ => inputs.relation.clone(),
            };
            let tokens = std::array::from_fn(|field| match (case, field) {
                (1, 0) => tensor(&[f64::NEG_INFINITY, 0.2, -0.1], [1, 1, 3], device),
                (2, 0) => tensor(&[f64::NEG_INFINITY; 3], [1, 1, 3], device),
                (5, _) => Tensor::full([1, 1, 3], f32::NAN, device),
                _ => inputs.tokens[field].clone(),
            });
            let valid = Tensor::full([1, 1], if case == 5 { 0.0 } else { 1.0 }, device);
            let hidden = if case == 5 { Tensor::full([1, 1, 2], f32::NAN, device) } else { inputs.hidden.clone() };
            let supplied = evidence([0, if case == 3 { i32::MAX as usize } else { 0 }, 1, 1, 2],
                [false, true, true, true, true], device);
            let call = model.call(hidden, relation, &tokens, &tables, &valid, &supplied);
            let prepared = call.prepared_decisions(&supplied);
            let candidate = boolean(vec![true, false, false, false, false], [1, 1, 5], device);
            let uniforms = tensor(&[0.82, 0.2, 0.4, 0.6, 0.8], [1, 1, 5], device);
            let expected = prepared.sample(&candidate, &uniforms);
            let actual = prepared.sample_observed_endpoints(&uniforms);
            assert_eq!(host_int(&actual.values), host_int(&expected.values), "case {case}");
            assert_eq!(actual.valid.to_data(), expected.valid.to_data(), "case {case}");
            let scores = host(&prepared.absolute_dependence(&actual.values, &candidate));
            assert_eq!(scores[0], if case == 0 { 0.0 } else { f64::INFINITY });
            assert!(scores[1..].iter().all(|value| *value == f64::INFINITY));
        }
    }

    #[test]
    fn joint_circuit_dense_fp64_normalization_partial_events_and_conditionals_cpu() {
        enumeration_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_value_major_shared_relation_table_handles_all_axes_cpu() {
        shared_relation_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_direct_nll_stop_gradient_and_fp64_finite_differences_cpu() {
        gradient_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_independent_leaf_limit_is_union_nll_not_zero_cpu() {
        identity_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_padding_and_unknown_rows_have_exact_zero_gradients_cpu() {
        padding_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_empty_support_invalid_evidence_and_impossible_gold_cpu() {
        impossible_evidence_case(&Device::ndarray().autodiff());
    }
    fn inverse_cdf(logs: &[f64], uniform: f64) -> usize {
        let mut cumulative = 0.0;
        let mut last = None;
        for (value, &log) in logs.iter().enumerate() {
            let probability = log.exp();
            if probability > 0.0 {
                last = Some(value);
                cumulative += probability;
                if cumulative > uniform { return value; }
            }
        }
        last.expect("supported oracle distribution")
    }

    fn sampler_case(device: &Device) {
        let theta = parameters();
        let model = make_model(&theta, device);
        let (call, _) = fixture(&model, device);
        let dense = Dense::new(&theta);
        for known in [[false; 5], [false, true, false, false, false], [false, true, true, true, true]] {
            let values = [0, 0, 1, 1, 2];
            let supplied = evidence(values, known, device);
            let prepared = call.prepared_decisions(&supplied);
            assert!(prepared.forward.iter().chain(&prepared.backward).all(|message| !message.is_tracked()));
            for active in [[true; 5], [false, true, true, true, true], [false, true, false, true, false], [false; 5]] {
                let candidate = boolean(active.to_vec(), [1, 1, 5], device);
                for uniforms in [[0.0, 0.15, 0.33, 0.67, 0.99], [0.95, 0.8, 0.5, 0.2, 0.0]] {
                    let sampled = prepared.sample(&candidate, &tensor(&uniforms, [1, 1, 5], device));
                    assert!(!sampled.values.is_autodiff());
                    assert_eq!(sampled.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true]);
                    let mut expected = values;
                    for field in 0..5 { if !known[field] { expected[field] = 0; } }
                    let mut fixed = known;
                    for field in 0..5 {
                        if active[field] && !fixed[field] {
                            expected[field] = inverse_cdf(&dense.marginal(field, expected, fixed, false), uniforms[field]);
                            fixed[field] = true;
                        }
                    }
                    assert_eq!(host_int(&sampled.values), expected.map(|value| value as i64));
                    assert!(dense.mass(expected, fixed) > 0.0);
                    let delta = prepared.absolute_dependence(&sampled.values, &candidate);
                    assert!(!delta.is_tracked());
                    let scores = host(&delta);
                    let selected: [bool; 5] = std::array::from_fn(|field| active[field] && !known[field]);
                    for field in 0..5 {
                        if !selected[field] { assert_eq!(scores[field], f64::INFINITY); continue; }
                        let mut complete = known;
                        let mut without = known;
                        let mut alone = known;
                        for other in 0..5 {
                            complete[other] |= selected[other];
                            without[other] |= selected[other] && other != field;
                        }
                        alone[field] = true;
                        let expected_score = (dense.mass(expected, complete).ln() - dense.mass(expected, without).ln()
                            - dense.mass(expected, alone).ln() + dense.mass(values, known).ln()).abs();
                        close(scores[field], expected_score, 5e-5);
                    }
                }
            }
        }
        // Strict CDF comparison at a boundary, with zero-support classes skipped.
        let scores = tensor(&[0.25f64.ln(), f64::NEG_INFINITY, 0.75f64.ln()], [1, 1, 3], device);
        assert_eq!(host_int(&categorical(&scores, tensor(&[0.25], [1, 1, 1], device)).0), vec![2]);
        assert_eq!(host_int(&categorical(&scores, tensor(&[0.0], [1, 1, 1], device)).0), vec![0]);
        let rounded = tensor(&[f64::NEG_INFINITY, 0.2f64.ln(), 0.7f64.ln()], [1, 1, 3], device);
        assert_eq!(host_int(&categorical(&rounded, tensor(&[0.99], [1, 1, 1], device)).0), vec![2]);
        // Explicitly couple SS and SE: the generic finite-difference fixture can have
        // state-independent normalized endpoint leaves, so it need not exhibit signed PMI.
        let mut dependent=vec![0.0;78];
        for field in 0..2 {dependent[6+field*6..12+field*6].copy_from_slice(&[2.0,-2.0,-1.0,1.0,0.0,0.0]);}
        dependent[36..40].copy_from_slice(&[3.0,-3.0,-3.0,3.0]);
        let dense=Dense::new(&dependent);
        let (call,_)=fixture(&make_model(&dependent,device),device);
        let supplied = CircuitEvidence::empty(1, 1, device);
        let candidate = boolean(vec![false, true, true, false, false], [1, 1, 5], device);
        let mut negative = None;
        for ss in 0..3 { for se in 0..3 {
            let values = [0, ss, se, 0, 0];
            let signed = dense.mass(values, [false, true, true, false, false]).ln()
                - dense.mass(values, [false, true, false, false, false]).ln()
                - dense.mass(values, [false, false, true, false, false]).ln();
            if signed < -0.01 { negative = Some((values, signed)); }
        }}
        let (values, signed) = negative.expect("dependent fixture has negative PMI");
        let proposed = int(values.map(|value| value as i32).to_vec(), [1, 1, 5], device);
        close(host(&call.prepared_decisions(&supplied).absolute_dependence(&proposed, &candidate))[1], -signed, 5e-5);
    }

    fn packing_case(device: &Device) {
        let model = make_model(&parameters(), device);
        let (call, _) = fixture(&model, device);
        let joined = CircuitCall::cat_rows(&[call.clone(), call.clone(), call.clone()]);
        let single = evidence([0; 5], [false, true, false, false, false], device);
        let supplied = CircuitEvidence::cat_rows(&[single.clone(), single.clone(), single.clone()]);
        let targets = JointGoldEvents::from_host_weighted(vec![1, 0, 0, 1],
            [GOLD[0], GOLD[0], GOLD[1], GOLD[1]].concat().into_iter().map(|value| value as i64).collect(),
            vec![1, 0, 0, 1], vec![true; 10], 2, vec![0.2, 0.8], device);
        let (loss, count) = joined.joint_nll_from_call(&targets, &supplied);
        assert_eq!(count, 2);
        close(host(&loss)[0], Dense::new(&parameters()).nll(), 4e-5);
        for value in host(&joined.joint_event_nll(&targets, &supplied)) {
            close(value, Dense::new(&parameters()).nll(), 4e-5);
        }
        let view = joined.slot_view(1, 0..1);
        let view_evidence = supplied.slot_view(1, 0..1);
        close(host(&view.joint_nll_from_call(&gold(device), &view_evidence).0)[0], Dense::new(&parameters()).nll(), 4e-5);
        for (actual, expected) in host(&joined.conditional_log_marginals(&supplied, true).0).into_iter()
            .zip(host(&view.conditional_log_marginals(&view_evidence, true).0).into_iter().cycle()) { close(actual, expected, 1e-6); }
        let gradients = loss.backward();
        let actual = host(&model.relation_table.val().grad(&gradients).unwrap());
        let reference = make_model(&parameters(), device);
        let (reference_call, _) = fixture(&reference, device);
        let gradients = reference_call.joint_nll_from_call(&gold(device), &single).0.backward();
        for (actual, expected) in actual.into_iter().zip(host(&reference.relation_table.val().grad(&gradients).unwrap())) {
            close(actual, expected, 4e-5);
        }
        let uniforms = tensor(&[0.2, 0.4, 0.6, 0.8, 0.1], [1, 1, 5], device);
        let candidates = boolean(vec![true; 5], [1, 1, 5], device);
        let expected = view.prepared_decisions(&view_evidence).sample(&candidates, &uniforms);
        let sample = joined.prepared_decisions(&supplied).sample(
            &Tensor::cat(vec![candidates.clone(), candidates.clone(), candidates], 0),
            &Tensor::cat(vec![uniforms.clone(), uniforms.clone(), uniforms], 0));
        assert_eq!(host_int(&sample.values), host_int(&expected.values).repeat(3));
        // Two documents in one row have disjoint absolute token domains plus NONE.
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![1, 1]], 2), &[vec![1, 1]]).unwrap();
        let context = SourcePointerContext::new(&plan, tensor(&SOURCE[..2].concat(), [1, 2, 2], device), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "a", token_offsets: &[(0, 1)] },
            SourcePointerDocument { row: 0, document: 1, first_token: 1, text: "b", token_offsets: &[(0, 1)] },
        ], tensor(&SOURCE[2], [2], device)).unwrap();
        let packed = model.call(tensor(&HIDDEN.repeat(2), [1, 2, 2], device),
            tensor(&LOGITS[0].repeat(2), [1, 2, 3], device),
            &std::array::from_fn(|field| tensor(&LOGITS[field + 1].repeat(2), [1, 2, 3], device)),
            &model.endpoint_tables(&context), &Tensor::ones([1, 2], device), &CircuitEvidence::empty(1, 2, device));
        let (_, endpoints) = packed.conditional_log_marginals(&CircuitEvidence::empty(1, 2, device), false);
        for endpoint in endpoints {
            let logs = host(&endpoint);
            assert_eq!(logs[1], f64::NEG_INFINITY);
            assert_eq!(logs[3], f64::NEG_INFINITY);
            close(logs[..3].iter().map(|value| value.exp()).sum(), 1.0, 3e-5);
            close(logs[3..].iter().map(|value| value.exp()).sum(), 1.0, 3e-5);
        }
    }

    #[test]
    fn joint_circuit_explicit_uniform_sampler_and_absolute_candidate_dependence_cpu() {
        sampler_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_weighted_groups_views_gradients_and_packed_domains_cpu() {
        packing_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_observed_endpoint_sampling_matches_general_zero_mass_and_padding_cpu() {
        observed_endpoints_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_partial_event_aliases_deduplicate_unknown_coordinates() {
        let device = Device::ndarray().autodiff();
        let targets = JointGoldEvents::from_host(vec![0, 0], vec![1, 0, 1, -7, i64::MAX, 2, 0, 1, 9, -3],
            vec![0, 0], vec![false, true, true, false, false], 1, &device);
        assert_eq!(targets.query.dims(), [1]);
        assert_eq!(host_int(&targets.values), vec![0, 0, 1, 0, 0]);
    }
    #[test]
    #[should_panic(expected = "one query per joint event group")]
    fn joint_circuit_event_groups_reject_mixed_query_owners() {
        JointGoldEvents::from_host(vec![0, 1], vec![0; 10], vec![0, 0], vec![true; 5], 1, &Device::ndarray());
    }
    #[test]
    #[should_panic(expected = "coordinate 3 is outside the field axis")]
    fn joint_circuit_known_gold_coordinates_fail_before_gather() {
        let device = Device::ndarray().autodiff();
        let model = make_model(&parameters(), &device);
        let (call, _) = fixture(&model, &device);
        call.joint_nll_from_call(&event(&[[0, 3, 0, 0, 0]], [true; 5], &device), &CircuitEvidence::empty(1, 1, &device));
    }
    #[test]
    #[should_panic(expected = "outside the query document")]
    fn joint_circuit_known_gold_in_another_packed_document_fails_before_gather() {
        let device = Device::ndarray().autodiff();
        let model = make_model(&parameters(), &device);
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![1, 1]], 2), &[vec![1, 1]]).unwrap();
        let context = SourcePointerContext::new(&plan, tensor(&SOURCE[..2].concat(), [1, 2, 2], &device), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "a", token_offsets: &[(0, 1)] },
            SourcePointerDocument { row: 0, document: 1, first_token: 1, text: "b", token_offsets: &[(0, 1)] },
        ], tensor(&SOURCE[2], [2], &device)).unwrap();
        let supplied = CircuitEvidence::empty(1, 2, &device);
        let call = model.call(tensor(&HIDDEN.repeat(2), [1, 2, 2], &device),
            tensor(&LOGITS[0].repeat(2), [1, 2, 3], &device),
            &std::array::from_fn(|field| tensor(&LOGITS[field + 1].repeat(2), [1, 2, 3], &device)),
            &model.endpoint_tables(&context), &Tensor::ones([1, 2], &device), &supplied);
        call.joint_nll_from_call(&event(&[[0, 1, 0, 0, 0]], [false, true, false, false, false], &device), &supplied);
    }
    #[test]
    #[should_panic(expected = "outside the call query axis")]
    fn joint_circuit_invalid_event_owner_fails_before_gather() {
        let device = Device::ndarray().autodiff();
        let model = make_model(&parameters(), &device);
        let (call, _) = fixture(&model, &device);
        let targets = JointGoldEvents::from_host(vec![1], vec![0; 5], vec![0], vec![true; 5], 1, &device);
        call.joint_nll_from_call(&targets, &CircuitEvidence::empty(1, 1, &device));
    }
    #[test]
    #[should_panic(expected = "must supervise at least one field")]
    fn joint_circuit_unknown_groups_are_not_loss_events() {
        JointGoldEvents::from_host(vec![0], vec![0; 5], vec![0], vec![false; 5], 1, &Device::ndarray());
    }
    #[test]
    #[should_panic(expected = "omit zero-weight groups")]
    fn joint_circuit_zero_weight_groups_are_removed_before_tensors() {
        JointGoldEvents::from_host_weighted(vec![0], vec![0; 5], vec![0], vec![true; 5], 1, vec![0.0], &Device::ndarray());
    }

    fn scalar_logsumexp(values: &[f64]) -> f64 {
        let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if maximum == f64::NEG_INFINITY { maximum }
        else { maximum + values.iter().map(|&value| (value - maximum).exp()).sum::<f64>().ln() }
    }
    fn scalar_messages(call: &CircuitCall, evidence: &CircuitEvidence) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
        let states = call.shape().2;
        let emissions = call.emissions_using(&call.evidence(evidence), true).each_ref().map(host);
        let transitions = call.transitions.each_ref().map(host);
        let mut forward = vec![host(&call.initial)];
        for edge in 0..4 {
            forward.push((0..states).map(|j| scalar_logsumexp(&(0..states).map(|i|
                forward[edge][i] + emissions[edge][i] + transitions[edge][i * states + j]).collect::<Vec<_>>())).collect());
        }
        let mut backward = vec![vec![0.0; states]; CIRCUIT_FIELDS];
        for edge in (0..4).rev() {
            backward[edge] = (0..states).map(|i| scalar_logsumexp(&(0..states).map(|j|
                transitions[edge][i * states + j] + emissions[edge + 1][j] + backward[edge + 1][j]).collect::<Vec<_>>())).collect();
        }
        let log_mass = scalar_logsumexp(&(0..states).map(|i| forward[4][i] + emissions[4][i]).collect::<Vec<_>>());
        (forward, backward, log_mass)
    }
    fn fused_consumers_case(device: &Device) {
        let states = 64;
        let mut model = JointCircuitConfig::new(2, 3).with_states(states).init(device);
        model.initial_logits = Param::from_tensor(tensor(&(0..states).map(|i| (i % 17) as f64 / -9.0).collect::<Vec<_>>(), [states], device));
        model.transition_logits = Param::from_tensor(tensor(&(0..4 * states * states)
            .map(|i| ((i * 13 % 71) as f64 - 35.0) / 11.0).collect::<Vec<_>>(), [4, states, states], device));
        let (call, _, inputs) = fixture_with_inputs(&model, device);
        let supplied = evidence([0; 5], [false, true, false, false, false], device);
        for known in [[false; 5], [false, true, true, true, true], [true; 5]] {
            let e = evidence(GOLD[0], known, device);
            let (forward, backward, log_mass) = scalar_messages(&call, &e);
            let prepared = call.prepared(&e);
            close(host(&call.log_evidence(&e))[0], log_mass, 4e-5);
            close(host(&prepared.log_evidence(false))[0], log_mass, 4e-5);
            assert!(!prepared.log_evidence(true).is_tracked());
            for field in 0..5 {
                for (actual, &expected) in host(&prepared.forward[field]).iter().zip(&forward[field]) { close(*actual, expected, 4e-5); }
                for (actual, &expected) in host(&prepared.backward[field]).iter().zip(&backward[field]) { close(*actual, expected, 4e-5); }
            }
            let relation = call.relation_given_spans(&e);
            let mut spans = known; spans[0] = false;
            let (_, backward, _) = scalar_messages(&call, &evidence(GOLD[0], spans, device));
            let initial = host(&call.initial);
            let weights: Vec<_> = initial.iter().zip(&backward[0]).map(|(a, b)| a + b).collect();
            let normalizer = scalar_logsumexp(&weights);
            let probability = host(&call.leaves[0].log_probability);
            let leaf_normalizer = host(&call.leaves[0].log_normalizer);
            let table = host(&call.leaves[0].table.shifted);
            for (value, actual) in host(&relation).into_iter().enumerate() {
                let expected = probability[value] + scalar_logsumexp(&(0..states).map(|s|
                    weights[s] - normalizer + table[value * states + s] - leaf_normalizer[s]).collect::<Vec<_>>());
                close(actual, expected, 5e-5);
            }
        }
        let denominator = scalar_messages(&call, &supplied).2;
        let numerator = scalar_logsumexp(&GOLD.iter().map(|&tuple|
            scalar_messages(&call, &evidence(tuple, [true; 5], device)).2).collect::<Vec<_>>());
        let prepared_events = call.prepare_events(&gold(device), &supplied);
        let masked = call.with_gradient_evidence(&supplied);
        let loss = masked.joint_event_nll_prepared(&prepared_events, &masked.log_evidence(&supplied));
        close(host(&loss)[0], denominator - numerator, 5e-5);
        let gradients = loss.sum().backward();
        assert!(host(&model.transition_logits.val().grad(&gradients).unwrap()).iter().all(|v| v.is_finite()));
        let observed = inputs.tokens[0].grad(&gradients).map(|v| host(&v)).unwrap_or_else(|| vec![0.0; 3]);
        assert_eq!(observed, vec![0.0; 3], "S64 supplied endpoint gradient stays exactly zero");
        let fixed = evidence(GOLD[0], [false, true, true, true, true], device);
        let prepared = call.prepared_decisions(&fixed);
        let uniforms = tensor(&[0.27, 0.43, 0.61, 0.79, 0.93], [1, 1, 5], device);
        let candidates = boolean(vec![true; 5], [1, 1, 5], device);
        let general = prepared.sample(&candidates, &uniforms);
        let fast = prepared.sample_observed_endpoints(&uniforms);
        assert_eq!(host_int(&general.values), host_int(&fast.values));
        assert_eq!(host(&prepared.absolute_dependence(&general.values, &candidates))[0], 0.0);
        let impossible = evidence([99; 5], [true; 5], device);
        assert_eq!(host(&call.log_evidence(&impossible)), vec![f64::NEG_INFINITY]);
        let (r, endpoints) = call.prepared_decisions(&impossible).conditional_log_marginals(false);
        assert!(host(&r).iter().all(|v| *v == f64::NEG_INFINITY));
        for endpoint in endpoints { assert!(host(&endpoint).iter().all(|v| *v == f64::NEG_INFINITY)); }
        let mut padded = call.clone();
        padded.missing = boolean(vec![true], [1, 1, 1], device);
        let joined = CircuitCall::cat_rows(&[call.clone(), padded]);
        let joined_evidence = CircuitEvidence::cat_rows(&[fixed.clone(), impossible]);
        let (relation, _) = joined.prepared_decisions(&joined_evidence).conditional_log_marginals(false);
        assert!(host(&relation)[3..].iter().all(|v| *v == f64::NEG_INFINITY));
        let sample = joined.prepared_decisions(&joined_evidence).sample(
            &boolean(vec![true; 10], [2, 1, 5], device), &tensor(&[0.3; 10], [2, 1, 5], device));
        assert_eq!(sample.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true, false]);
        // Empty batch/query layouts must not reach broadcasts or empty-grid reductions.
        for [batch, queries] in [[1, 0], [0, 1], [0, 0]] {
            let mut empty = call.clone();
            empty.initial = Tensor::zeros([batch, queries, states], device);
            empty.transitions = std::array::from_fn(|_| Tensor::zeros([batch, queries, states, states], device));
            empty.missing = boolean(Vec::new(), [batch, queries, 1], device);
            empty.query_documents = std::sync::Arc::new(vec![std::sync::Arc::new(Vec::new()); batch]);
            for leaf in &mut empty.leaves {
                leaf.neural_logits = Tensor::zeros([batch, queries, 3], device);
                leaf.log_probability = Tensor::zeros([batch, queries, 3], device);
                leaf.log_normalizer = Tensor::zeros([batch, queries, states], device);
                leaf.log_total_mass = Tensor::zeros([batch, queries, states], device);
            }
            let e = CircuitEvidence::empty(batch, queries, device);
            assert_eq!(empty.log_evidence(&e).dims(), [batch, queries, 1]);
            assert_eq!(empty.relation_given_spans(&e).dims(), [batch, queries, 3]);
            assert_eq!(empty.conditional_log_marginals(&e, true).0.dims(), [batch, queries, 3]);
            let prepared = empty.prepared_decisions(&e);
            let c = boolean(Vec::new(), [batch, queries, 5], device);
            let u = Tensor::zeros([batch, queries, 5], device);
            assert_eq!(prepared.candidates(&c).dims(), [batch, queries, 5]);
            let sample = prepared.sample(&c, &u);
            assert_eq!(sample.values.dims(), [batch, queries, 5]);
            assert_eq!(sample.valid.dims(), [batch, queries, 1]);
            assert_eq!(prepared.sample_observed_endpoints(&u).valid.dims(), [batch, queries, 1]);
            assert_eq!(prepared.absolute_dependence(&sample.values, &c).dims(), [batch, queries, 5]);
        }
    }
    #[test]
    fn joint_circuit_fused_s64_consumers_fp64_messages_events_padding_and_empty_cpu() {
        fused_consumers_case(&Device::ndarray().autodiff());
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn joint_circuit_fused_s64_consumers_fp64_messages_events_padding_and_empty_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        fused_consumers_case(&dre_core::gpu_device().autodiff());
    }
    #[test]
    fn joint_circuit_native_default_has_64_states() {
        assert_eq!(JointCircuitConfig::new(512, 942).states, 64);
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn joint_circuit_fp64_enumeration_partial_nll_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        enumeration_case(&device);
        shared_relation_case(&device);
        sampler_case(&device);
        packing_case(&device);
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn joint_circuit_fp64_direct_nll_stop_gradient_and_padding_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        gradient_case(&device);
        padding_case(&device);
        identity_case(&device);
        observed_gradients_case(&device);
        self_excluded_gradients_case(&device);
        singleton_support_case(&device);
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn joint_circuit_zero_mass_and_observed_endpoint_sampling_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        impossible_evidence_case(&device);
        observed_endpoints_case(&device);
    }
}
