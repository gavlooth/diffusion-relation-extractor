//! Exact five-field Codpula with a shared permutation-equivariant document root.
//!
//! Field order is R, SS, SE, OS, OE. Source-dependent log leaf tables are shared
//! across calls; fused log-products avoid query × position × state allocations.
//! Supervision is a conditional union-event NLL; immutable supplied evidence is
//! separate from revisable predicted soft likelihoods. Observed neural potentials are detached
//! before normalization, while circuit tables and gates remain differentiable.
//! Decisions use exact conditional sampling with explicit indexed uniforms and absolute
//! candidate-subset dependence. Undefined conditionals have zero mass and no valid sample.
//! Relation likelihoods apply to both EMPTY and positive tuples. Endpoint/token-byte
//! likelihoods apply only to positive tuples, retaining unweighted leaf normalizers.
//!
//! The document root uses rho(k|z)=softmax(log rho_old(k)+delta(z,k)).
//! Local backward messages are shared across Z states and M joint draws; masked,
//! balanced compensated slot reductions retain the full evidence partition.
//! Gold constrains simultaneous slot events; unknown slots remain integrated out.
//! Exact supplied raw spans are endpoint blocks, never independent coordinate
//! masks. Their factor applies only to positive relations; EMPTY retains the
//! unconstrained endpoint union. Byte factors stay attached to the caller's heads.
#[path="circuit_document_sum.rs"]
mod document_sum;
#[path="circuit_logflow_trace.rs"]
mod logflow_trace;
pub use crate::circuit_logflow::LogCircuitFlows;
pub use logflow_trace::CountFlowSeeds;

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, TensorData};
use crate::circuit_message::message_step_split;
use crate::circuit_indexed_message::indexed_message_step_split;
use crate::circuit_log::LogValue;
use crate::circuit_leaf_domain::{local_normalizer,normalized_mixture};
use crate::circuit_domain::{LeafDomainLayout,LeafDomains};
use crate::plan::{boolean, int};
use crate::pointer::SourcePointerContext;

pub const CIRCUIT_FIELDS: usize = 5;
/// Only negative NLLs within this numerical window may become probability one.
pub const EVENT_NLL_ROUNDOFF_TOLERANCE: f64 = 1.0e-5;
/// Alternative rows per indexed event contraction tile in training and likelihood terms.
pub const EVENT_TILE_ROWS: usize = 2048;

fn nll_roundoff_with_mask<const D: usize>(value: Tensor<D>) -> (Tensor<D>, Tensor<1, Int>, Tensor<D, Bool>) {
    let roundoff = value.clone().inner().lower_elem(0.0)
        .bool_and(value.clone().inner().greater_equal_elem(-EVENT_NLL_ROUNDOFF_TOLERANCE));
    let count = roundoff.clone().int().sum();
    let invalid = value.clone().inner().lower_elem(-EVENT_NLL_ROUNDOFF_TOLERANCE);
    // Larger violations are invalid events, like undefined conditioning. NaN
    // makes both document training and detached candidate finite checks reject
    // them instead of silently accepting a finite negative loss.
    (value.mask_fill(roundoff.clone(), 0.0).mask_fill(invalid, f32::NAN), count, roundoff)
}
/// Eq. (11) uses a 32×32 gate grid at K64. Odd oracle widths retain a final
/// partial group rather than imposing a divisibility restriction on generic PCs.
pub const CIRCUIT_GATE_GROUP_WIDTH: usize = 2;

#[derive(Config, Debug)]
pub struct JointCircuitConfig {
    pub hidden: usize,
    #[config(default = 64)]
    pub states: usize,
}

impl JointCircuitConfig {
    pub fn init(&self, device: &Device) -> JointCircuit {
        assert!(self.hidden > 0 && self.states > 0);
        let small = Initializer::Normal { mean: 0.0, std: 0.01 / (self.hidden as f64).sqrt() };
        JointCircuit {
            relation_projection: LinearConfig::new(self.hidden, self.states)
                .with_bias(false).with_initializer(small.clone()).init(device),
            endpoints: std::array::from_fn(|_| LinearConfig::new(self.hidden, self.states)
                .with_bias(false).with_initializer(small.clone()).init(device)),
            initial_log_weights: Param::from_tensor(Tensor::full([self.states], -(self.states as f32).ln(), device)),
            transition_log_weights: Param::from_tensor(Tensor::full([self.states, self.states], -(self.states as f32).ln(), device)),
            gates: [
                LinearConfig::new(self.hidden, self.states).with_initializer(Initializer::Zeros).init(device),
                LinearConfig::new(self.hidden, self.states.div_ceil(CIRCUIT_GATE_GROUP_WIDTH).pow(2))
                    .with_initializer(Initializer::Zeros).init(device),
            ],
            states: self.states,
        }
    }
}

#[derive(Module, Debug)]
pub struct JointCircuit {
    /// Shared semantic relation projection, `[H,K]`, independent of inventory size.
    pub relation_projection: Linear,
    pub endpoints: [Linear; 4],
    /// Normalized logarithms of the directly positive intrinsic initial weights.
    pub initial_log_weights: Param<Tensor<1>>,
    /// Normalized log rows, shared across all four heterogeneous fields.
    pub transition_log_weights: Param<Tensor<2>>,
    /// Root mixture and one shared two-axis transition group-gate head.
    pub gates: [Linear; 2],
    states: usize,
}

#[derive(Debug, Clone)]
struct LeafTable {
    /// Raw learned source rows × values × K; never center before query support.
    log_weights: Tensor<3>,
}


impl LeafTable {
    /// Callers remove unknown, missing and out-of-axis coordinates before this selection.
    fn selected(&self, values: Tensor<3, Int>, detached: bool) -> Tensor<3> {
        let [batch, queries, _] = values.dims();
        let [rows, positions, states] = self.log_weights.dims();
        let log_weights = computation(&self.log_weights, detached);
        if rows == 1 {
            // Relation terms are shared across the batch. Select contiguous [R,K]
            // rows directly instead of gathering through a zero-stride expanded view.
            log_weights.reshape([positions, states]).select(0, values.reshape([batch * queries]))
                .reshape([batch, queries, states])
        } else {
            log_weights.gather(1, values.expand([batch, queries, states]))
        }
    }
}
#[derive(Debug, Clone)]
pub struct EndpointTables {
    tables: [LeafTable; 4],
    outside: Tensor<3, Bool>,
    coordinates:std::sync::OnceLock<[Tensor<3,Int>;4]>,
    query_documents: std::sync::Arc<Vec<std::sync::Arc<Vec<Option<usize>>>>>,
    document_ranges: std::sync::Arc<Vec<std::sync::Arc<Vec<(usize, usize)>>>>,
    none: usize,
}

impl EndpointTables {
    /// Select source rows for a different query layout without repeating attached leaf projections.
    pub fn for_rows(&self,rows:&[usize],context:&SourcePointerContext)->Self {
        let device=context.values.device();
        let source_rows=self.tables[0].log_weights.dims()[0];
        let tables=if rows.len()==source_rows&&rows.iter().copied().eq(0..source_rows) {self.tables.clone()}
        else if !rows.is_empty()&&rows.windows(2).all(|pair|pair[1]==pair[0]+1) {
            let range=rows[0]..rows[0]+rows.len();
            self.tables.each_ref().map(|table|LeafTable {
                log_weights:table.log_weights.clone().slice([range.clone()]),
            })
        }else {
            let indices=int(rows.iter().map(|&row|i32::try_from(row).expect("source row fits i32")).collect(),[rows.len()],&device);
            self.tables.each_ref().map(|table|LeafTable {
                log_weights:table.log_weights.clone().select(0,indices.clone()),
            })
        };
        Self {tables,
            outside:context.outside.clone(),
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
    alias_indices: Tensor<1, Int>,
    alias_offsets: Tensor<1, Int>,
    host_query: std::sync::Arc<Vec<i64>>,
    host_values: std::sync::Arc<Vec<i64>>,
    host_group: std::sync::Arc<Vec<i64>>,
    host_known: std::sync::Arc<Vec<bool>>,
    host_owner: std::sync::Arc<Vec<i64>>,
}

impl JointGoldEvents {
    pub fn queries(&self) -> &[i64] { &self.host_query }
    pub fn coordinates(&self) -> &[i64] { &self.host_values }
    pub fn alternative_groups(&self) -> &[i64] { &self.host_group }
    pub fn known_fields(&self) -> &[bool] { &self.host_known }
    /// Owner of every event group.
    pub fn group_owners(&self) -> &[i64] { &self.host_owner }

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
        let (alias_indices,alias_offsets)=crate::circuit_event_reduce::host_layout(
            &selected_group.iter().map(|&group|group as i32).collect::<Vec<_>>(),groups,device);
        Self {
            query: int(indices(&selected_query), [count], device),
            values: int(indices(&selected_values), [count, CIRCUIT_FIELDS], device),
            group: int(indices(&selected_group), [count], device),
            known: boolean(known.clone(), [groups, CIRCUIT_FIELDS], device),
            group_weight: crate::plan::float(group_weight, [groups], device), groups,
            alias_indices,alias_offsets,
            host_query: std::sync::Arc::new(selected_query),
            host_values: std::sync::Arc::new(selected_values),
            host_group: std::sync::Arc::new(selected_group),
            host_known: std::sync::Arc::new(known),
            host_owner: std::sync::Arc::new(owners.into_iter().map(Option::unwrap).collect()),
        }
    }
}

/// Validated immutable event indices, shared by all circuit steps on one query layout.
#[derive(Debug,Clone)]
pub struct PreparedJointGoldEvents {
    gold:JointGoldEvents,
    fields:[PreparedEventField;CIRCUIT_FIELDS],
    conditioning:CircuitEvidence,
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
    unknown:Tensor<2,Bool>,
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

/// Batched detached whole-triplet draws in field order R, SS, SE, OS, OE.
/// Values are `[B,Q,M,5]`; validity is `[B,Q,M]`, including exact evidence and padding.
#[derive(Debug,Clone)]
pub struct CircuitSamples {
    pub values:Tensor<4,Int>,
    pub valid:Tensor<3,Bool>,
    /// Exact supplied inventory indices `[B,Q,M,2]`; -1 for EMPTY.
    pub supplied_span_indices: Option<Tensor<4, Int>>,
}

#[derive(Debug, Clone)]
struct Leaf {
    /// Sanitized potentials from this call only, before its evidence-gradient mask.
    /// Kept to restore the queried field for a self-excluded differentiable readout.
    neural_logits: Tensor<3>,
    /// Base neural terms; value evidence stays separate until compensated addition.
    log_potential: Tensor<3>,
    table: LeafTable,
    domain: std::sync::Arc<LeafDomainLayout>,
    /// Detached maximum and small shifted log-sum are kept separate until readout.
    normalizer_maximum: Tensor<3>,
    /// Shifted log-sum in forward values; carries the full denominator adjoint.
    log_normalizer: Tensor<3>,
    log_total_mass: Tensor<3>,
    coordinates: Tensor<3, Int>,
    /// Accumulated log value evidence; base leaf normalizers remain unweighted.
    evidence_log_weights:Option<Tensor<3>>,
}

impl Leaf {
    fn draw_source(&self) -> crate::circuit_sample::LeafDraw {
        crate::circuit_sample::LeafDraw { table: self.table.log_weights.clone().inner(),
            potential: self.log_potential.clone().inner(), evidence: self.evidence_log_weights.clone().map(|x| x.inner()),
            coordinates: self.coordinates.clone().inner() }
    }
    // Detached callers also supply inner indices/masks: AD metadata would
    // otherwise re-wrap constant float computations and record no-op steps.
    fn unnormalized_emission(&self,value:Tensor<3,Int>,unused:Tensor<3,Bool>,detached:bool)->LogValue<3> {
        let potential=LogValue::from_tensor(computation(&self.log_potential,detached).gather(2,value.clone())
            .mask_fill(unused.clone(),0.0));
        let potential=match &self.evidence_log_weights {
            Some(weights)=>potential+computation(weights,detached).gather(2,value.clone()).mask_fill(unused.clone(),0.0),
            None=>potential,
        };
        potential + self.table.selected(value,detached).mask_fill(unused.clone().expand(self.log_normalizer.dims()),0.0)
            - computation(&self.normalizer_maximum,detached).mask_fill(unused.expand(self.log_normalizer.dims()),0.0)
    }

    fn with_gradient_mask(&self, observed: Option<Tensor<3, Bool>>) -> Self {
        if !self.neural_logits.is_tracked() { return self.clone(); }
        let logits = match observed {
            Some(observed) => self.neural_logits.clone().mask_where(
                observed.expand(self.neural_logits.dims()), self.neural_logits.clone().detach()),
            None => self.neural_logits.clone(),
        };
        let log_potential = logits;
        let (normalizer_maximum, log_normalizer, log_total_mass) =
            local_normalizer(LogValue::from_tensor(log_potential.clone()),self.table.log_weights.clone(),&self.domain.gpu);
        let leaf=Self {neural_logits:self.neural_logits.clone(),log_potential,table:self.table.clone(),domain:self.domain.clone(),
            normalizer_maximum,log_normalizer,log_total_mass,coordinates:self.coordinates.clone(),evidence_log_weights:None};
        match &self.evidence_log_weights {Some(weights)=>leaf.weigh(weights.clone()),None=>leaf}
    }

    fn weigh(&self,log_weights:Tensor<3>)->Self {
        assert_eq!(log_weights.dims(),self.log_potential.dims(),"evidence weights match the leaf axis");
        let weights=match &self.evidence_log_weights {Some(previous)=>previous.clone()+log_weights,None=>log_weights};
        let potential=LogValue::from_tensor(self.log_potential.clone())+weights.clone();
        let (maximum,residual,empty)=local_normalizer(potential,self.table.log_weights.clone(),&self.domain.gpu);
        // Cancel the base coordinates before returning the weighted leaf mass.
        let log_total_mass=((LogValue::from_tensor(maximum)-self.normalizer_maximum.clone())
            +(LogValue::from_tensor(residual)-self.log_normalizer.clone())).value()
            .mask_fill(empty.equal_elem(f32::NEG_INFINITY),f32::NEG_INFINITY);
        Self {log_total_mass,evidence_log_weights:Some(weights),..self.clone()}
    }
}

/// Reusable legal relation sets, one per document rather than one per query.
/// Query runs carry their own document domain, including interleaved slot layouts.
#[derive(Debug, Clone)]
pub struct RelationDomains {
    rows: Vec<Vec<(std::ops::Range<usize>, usize)>>,
    labels: Vec<Vec<usize>>,
    excluded: Vec<Tensor<3, Bool>>,
    shape: [usize; 3],
    leaf_layouts: std::sync::OnceLock<std::sync::Arc<LeafDomains>>,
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
        Ok(Self {rows,labels:sets,excluded,shape:[plan.batch(),plan.slots_per_row(),labels],leaf_layouts:std::sync::OnceLock::new()})
    }

    /// An explicit single-schema domain for mathematical and diagnostic consumers.
    pub fn all(plan: &crate::SlotPlan, labels: usize, no_relation: usize, device: &Device) -> Self {
        let documents = (0..plan.batch()).flat_map(|row|
            (0..plan.documents_in_row(row)).map(move |document|
                (row, document, (0..labels).collect()))).collect::<Vec<_>>();
        Self::new(plan, &documents, labels, no_relation, device).expect("explicit full relation domain")
    }

    /// Explicit full semantic relation support for standalone circuit oracles.
    /// Production supplies its native schema domains instead.
    pub fn all_source(context:&SourcePointerContext,labels:usize,no_relation:usize)->Self {
        assert!(labels>0&&no_relation<labels);let [batch,queries,_]=context.outside.dims();let device=context.values.device();
        let rows=context.slot_documents.iter().map(|owners| {
            let mut ranges=Vec::new();let mut first=0;
            while first<owners.len() {
                let valid=owners[first].is_some();let last=first+owners[first..].iter().take_while(|document|document.is_some()==valid).count();
                ranges.push((first..last,usize::from(valid)));first=last;
            }
            ranges
        }).collect();
        let sets=vec![vec![no_relation],(0..labels).collect::<Vec<_>>()];
        let excluded=sets.iter().map(|allowed|boolean((0..labels).map(|label|allowed.binary_search(&label).is_err()).collect(),[1,1,labels],&device)).collect();
        Self {rows,labels:sets,excluded,shape:[batch,queries,labels],leaf_layouts:std::sync::OnceLock::new()}
    }

    fn leaf_domains(&self,tables:&EndpointTables)->&std::sync::Arc<LeafDomains> {
        assert_eq!(tables.outside.dims()[..2],self.shape[..2]);
        let layouts=self.leaf_layouts.get_or_init(|| {
            let sets=self.labels.iter().map(|values|std::sync::Arc::new(values.iter()
                .map(|&value|i32::try_from(value).expect("relation ID fits i32")).collect::<Vec<_>>())).collect::<Vec<_>>();
            let values=self.rows.iter().flat_map(|ranges|ranges.iter().flat_map(|(range,domain)|
                std::iter::repeat_n(sets[*domain].clone(),range.len()))).collect();
            crate::circuit_domain::source_domains(&tables.query_documents,&tables.document_ranges,
                [self.shape[0],self.shape[1]],tables.none,values,self.shape[2],&tables.outside.device())
        });
        assert_eq!(layouts[1].classes,tables.none+1);
        layouts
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
    initial: LogValue<3>,
    // All four edges share the same contextual transition and row normalizer.
    // Views/concatenation preserve that invariant; it is not shared across queries.
    transitions: [LogValue<4>; 4],
    transition_normalizers: [LogValue<4>; 4],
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
    emissions: [LogValue<3>; CIRCUIT_FIELDS],
    forward: [LogValue<3>; CIRCUIT_FIELDS],
    backward: [LogValue<3>; CIRCUIT_FIELDS],
    log_evidence: LogValue<3>,
    detached: bool,
}

/// Exact raw-span inventory, never independent endpoint coordinate masks.
/// Span order is start token, end token, start byte, end byte. Padded tensor
/// entries beyond a document's inventory are excluded, not weight-one options.
#[derive(Debug, Clone)]
pub struct SuppliedSpans {
    pub spans: Vec<Vec<Vec<[usize; 4]>>>,
    /// Attached conditional byte probabilities given the byte evidence, `[B,Q,Smax]` for each role.
    pub role_log_factors: [Tensor<3>; 2],
    /// The same conditional byte probabilities without byte evidence (the base law).
    pub base_role_log_factors: [Tensor<3>; 2],
    pub no_relation: usize,
}

struct SpanInputs<'a> {
    spans:&'a[Vec<Vec<[usize;4]>>],
    role_log_factors:&'a[Tensor<3>;2],
    no_relation:usize,
}
impl SuppliedSpans {
    /// An inventory whose byte factors carry no byte evidence: they are their own base law.
    pub fn without_byte_evidence(spans:Vec<Vec<Vec<[usize;4]>>>,role_log_factors:[Tensor<3>;2],no_relation:usize)->Self {
        Self {spans,base_role_log_factors:role_log_factors.clone(),role_log_factors,no_relation}
    }
    fn inputs(&self)->SpanInputs<'_> {
        SpanInputs {spans:&self.spans,role_log_factors:&self.role_log_factors,no_relation:self.no_relation}
    }
    fn base_inputs(&self)->SpanInputs<'_> {
        SpanInputs {spans:&self.spans,role_log_factors:&self.base_role_log_factors,no_relation:self.no_relation}
    }
    pub(crate) fn map(&self,f:impl Fn(Tensor<3>)->Tensor<3>)->Self {
        Self {spans:self.spans.clone(),role_log_factors:self.role_log_factors.clone().map(&f),
            base_role_log_factors:self.base_role_log_factors.clone().map(&f),no_relation:self.no_relation}
    }
}

#[derive(Debug,Clone)]
struct SpanMessages {
    /// Role messages retain the supplied-rank axis: `[owners, width, K]`.
    start: [LogValue<3>; 2],
    end: [LogValue<3>; 2],
    tokens: [Tensor<3, Int>; 2],
    weights: [Tensor<2>; 2],
    suffix: [LogValue<3>; 2],
    option_backward: [LogValue<3>; 2],
    positive_backward: LogValue<3>,
    relation: [LogValue<3>; 2],
    message: LogValue<3>,
}

impl SpanMessages {
    fn without_autodiff(&self)->Self {
        Self {start:self.start.each_ref().map(|value|value.clone().inner()),end:self.end.each_ref().map(|value|value.clone().inner()),
            tokens:self.tokens.each_ref().map(|value|value.clone().inner()),weights:self.weights.each_ref().map(|value|value.clone().inner()),
            suffix:self.suffix.each_ref().map(|value|value.clone().inner()),option_backward:self.option_backward.each_ref().map(|value|value.clone().inner()),
            positive_backward:self.positive_backward.clone().inner(),relation:self.relation.each_ref().map(|value|value.clone().inner()),
            message:self.message.clone().inner()}
    }
}

/// The same five-field Codpula coupled by one document mixture. Parameters are
/// supplied by the denoiser; the imported local circuit and its tables are unchanged.
#[derive(Debug, Clone)]
pub struct SharedRootCircuit {
    call: CircuitCall,
    document_logits: Tensor<3>,
    delta: Tensor<4>,
    documents: usize,
    slot_document: Tensor<1, Int>,
    document_present: Tensor<3, Bool>,
    document_sum_plan:std::sync::Arc<document_sum::DocumentSumPlan>,
    supplied: Option<SuppliedSpans>,
    /// Endpoint likelihoods never enter the R=NO_RELATION branch.
    empty_call: Option<CircuitCall>,
    no_relation: Option<usize>,
}

/// Owned once-per-step preparation. Cloned circuit handles keep the immutable
/// source alive without a self-reference; no tensor values are copied.
/// Cavity messages exclude the complete slot factor.
#[derive(Debug)]
pub struct PreparedSharedRoot {
    root: SharedRootCircuit,
    local: SharedLocal,
    empty: SharedLocal,
    relation: Option<[LogValue<3>; 2]>,
    rho: LogValue<4>,
    slot_mass: LogValue<3>,
    root_scores: LogValue<3>,
    partition: LogValue<3>,
    root_prior: LogValue<3>,
    cavity: LogValue<3>,
    offsets: LogValue<3>,
    conditioning_offsets: [Tensor<3>; CIRCUIT_FIELDS],
    spans: Option<SpanMessages>,
    branch_readout: std::sync::OnceLock<BranchReadout>,
    tensor_events: std::sync::OnceLock<TensorEventBank>,
    /// H049 count view: slot branch weights from the count node; `None` is the product root.
    count: Option<CountBranch>,
}

/// H049 count view (design §23). With the count node, slot i is positive with root z with
/// probability ω_i(z) = P(z, C > i) and EMPTY with probability ε_i(z) = P(z, C ≤ i); the
/// positive cavity is `log ω - pos mass`, the EMPTY cavity `log ε - EMPTY mass`, the partition 0.
#[derive(Debug, Clone)]
struct CountBranch {
    /// `[B,Q,1]` log P(C ≤ i) and log P(C > i).
    empty: LogValue<3>,
    positive: LogValue<3>,
    /// `[B,Q,Z]`.
    empty_cavity: LogValue<3>,
}

#[derive(Debug, Clone)]
struct SharedLocal {
    evidence: CircuitEvidence,
    emissions: [LogValue<3>; CIRCUIT_FIELDS],
    backward: [LogValue<3>; CIRCUIT_FIELDS],
}

impl SharedLocal {
    fn without_autodiff(&self)->Self {
        Self {evidence:CircuitEvidence {values:self.evidence.values.clone().inner(),known:self.evidence.known.clone().inner()},
            emissions:self.emissions.each_ref().map(|value|value.clone().inner()),backward:self.backward.each_ref().map(|value|value.clone().inner())}
    }
}

/// Immutable GPU read layouts shared by every raw-event tile in this step.
/// A reshape may compact CUDA-pitched storage; never repeat it per candidate tile.
#[derive(Debug)]
struct TensorEventLeafBank {
    potential: Tensor<1>,
    evidence: Option<Tensor<1>>,
    table: Tensor<2>,
    maximum: Tensor<2>,
    normalizer: Tensor<2>,
    offset: Tensor<2>,
    classes: usize,
    rows: usize,
    positions: usize,
}

impl TensorEventLeafBank {
    fn without_autodiff(&self)->Self {
        Self {potential:self.potential.clone().inner(),evidence:self.evidence.as_ref().map(|x|x.clone().inner()),
            table:self.table.clone().inner(),maximum:self.maximum.clone().inner(),normalizer:self.normalizer.clone().inner(),
            offset:self.offset.clone().inner(),classes:self.classes,rows:self.rows,positions:self.positions}
    }
    fn point(&self,owners:Tensor<1,Int>,values:Tensor<2,Int>,known:Tensor<2,Bool>,hard:Tensor<2,Int>,
        field:usize,queries:usize)->LogValue<3> {
        crate::circuit_event_leaf::event_leaf(self.potential.clone(),self.evidence.clone(),self.table.clone(),
            self.maximum.clone(),self.normalizer.clone(),self.offset.clone(),owners,values,known,hard,
            field,queries,self.classes,self.rows,self.positions)
    }
}

#[derive(Debug)]
struct TensorEventSpanBank {
    start:LogValue<3>,
    end:LogValue<3>,
    tokens:Tensor<3,Int>,
    factors:Tensor<2>,
}

#[derive(Debug)]
struct TensorEventBank {
    leaves: [TensorEventLeafBank; CIRCUIT_FIELDS],
    empty_leaves: Option<[TensorEventLeafBank; CIRCUIT_FIELDS]>,
    spans: Option<[TensorEventSpanBank; 2]>,
    known: Tensor<2, Bool>,
    values: Tensor<2, Int>,
    transition: LogValue<3>,
    transition_normalizer: LogValue<3>,
    slot_mass: LogValue<2>,
    empty_backward: LogValue<2>,
    rho: LogValue<3>,
    cavity: LogValue<2>,
    denominator: LogValue<2>,
    /// H049 count view: cavity of EMPTY records.
    empty_cavity: Option<LogValue<2>>,
}

impl TensorEventBank {
    fn without_autodiff(&self)->Self {
        Self {leaves:self.leaves.each_ref().map(TensorEventLeafBank::without_autodiff),
            empty_leaves:self.empty_leaves.as_ref().map(|leaves|leaves.each_ref().map(TensorEventLeafBank::without_autodiff)),
            spans:self.spans.as_ref().map(|spans|spans.each_ref().map(|span|TensorEventSpanBank {
                start:span.start.clone().inner(),end:span.end.clone().inner(),tokens:span.tokens.clone().inner(),factors:span.factors.clone().inner()})),
            known:self.known.clone().inner(),values:self.values.clone().inner(),transition:self.transition.clone().inner(),
            transition_normalizer:self.transition_normalizer.clone().inner(),slot_mass:self.slot_mass.clone().inner(),
            empty_backward:self.empty_backward.clone().inner(),rho:self.rho.clone().inner(),cavity:self.cavity.clone().inner(),
            denominator:self.denominator.clone().inner(),empty_cavity:self.empty_cavity.clone().map(LogValue::inner)}
    }
}

/// Exact source endpoints and coherent start-major/end-minor pair weights.
/// End-state contractions are shared before expanding any start/end pairs.
#[derive(Debug)]
pub(crate) struct TensorEventRole {
    pub tokens:Tensor<3,Int>,
    pub log_factors:Tensor<2>,
    pub supported:Tensor<2,Bool>,
}

#[derive(Debug)]
struct BranchReadout {
    relation: Tensor<3>,
    positive: [Tensor<3>; 4],
    empty: [Tensor<3>; 4],
    supplied_spans: Option<[Tensor<3>; 2]>,
}

impl BranchReadout {
    fn combined(&self) -> (Tensor<3>, [Tensor<3>; 4]) {
        (self.relation.clone(), std::array::from_fn(|field| {
            let [batch, queries, width] = self.positive[field].dims();
            // Reduce log masses directly: finite rare support must not become
            // impossible merely because its probability underflows in FP32.
            LogValue::from_tensor(Tensor::cat(vec![
                self.positive[field].clone().reshape([batch * queries, 1, width]),
                self.empty[field].clone().reshape([batch * queries, 1, width]),
            ], 1)).logsumexp(1).value().reshape([batch, queries, width])
        }))
    }
}

fn computation<const D: usize>(value: &Tensor<D>, detached: bool) -> Tensor<D> {
    if detached { value.clone().inner() } else { value.clone() }
}

fn repeat_query_values(value:Tensor<3>,copies:usize)->Tensor<3> {
    if copies==1 {return value;}
    let [batch,queries,width]=value.dims();
    value.unsqueeze_dim::<4>(2).expand([batch,queries,copies,width]).reshape([batch,queries*copies,width])
}
fn repeat_query_matrix(value:Tensor<4>,copies:usize)->Tensor<4> {
    if copies==1 {return value;}
    let [batch,queries,from,to]=value.dims();
    value.unsqueeze_dim::<5>(2).expand([batch,queries,copies,from,to]).reshape([batch,queries*copies,from,to])
}
fn repeat_query_indices(value:Tensor<3,Int>,copies:usize)->Tensor<3,Int> {
    if copies==1 {return value;}
    let [batch,queries,width]=value.dims();
    value.unsqueeze_dim::<4>(2).expand([batch,queries,copies,width]).reshape([batch,queries*copies,width])
}
fn repeat_query_mask(value:Tensor<3,Bool>,copies:usize)->Tensor<3,Bool> {
    if copies==1 {return value;}
    let [batch,queries,width]=value.dims();
    value.unsqueeze_dim::<4>(2).expand([batch,queries,copies,width]).reshape([batch,queries*copies,width])
}


fn outside_axis<const D: usize>(indices: &Tensor<D, Int>, length: usize) -> Tensor<D, Bool> {
    indices.clone().lower_elem(0).bool_or(indices.clone().greater_equal_elem(length as i64))
}



/// The coordinate offset has no adjoint. Compute its complete statistic on the
/// inner backend instead of recording a max/mask graph and detaching it later.
fn score_offset<const D:usize>(values:&LogValue<D>,dim:usize)->Tensor<D> {
    let maximum=values.high.clone().inner().max_dim(dim);
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let offset=maximum.mask_fill(absent,0.0);
    if values.device().is_autodiff(){offset.autodiff()}else{offset}
}

/// Center only a combined score on its actual query support. The detached
/// offset is either restored for raw masses or cancels from conditional ratios.
fn centered_scores<const D: usize>(values: LogValue<D>, dim: usize) -> (LogValue<D>, Tensor<D>) {
    let offset=score_offset(&values,dim);
    (values - offset.clone(), offset)
}

fn log_add(left: LogValue<3>, right: LogValue<3>) -> LogValue<3> {
    let [batch, queries, states] = left.dims();
    crate::circuit_event_reduce::axis(LogValue::cat(vec![left.reshape([batch*queries,1,states]),
        right.reshape([batch*queries,1,states])],1),1).reshape([batch,queries,states])
}

/// log(numerator / denominator) with an impossible side giving -infinity, never NaN.
fn log_ratio<const D: usize>(numerator: LogValue<D>, denominator: LogValue<D>) -> Tensor<D> {
    let impossible=numerator.high.clone().equal_elem(f32::NEG_INFINITY).bool_or(denominator.high.clone().equal_elem(f32::NEG_INFINITY));
    (numerator.mask_fill(impossible.clone(),0.0)-denominator.mask_fill(impossible.clone(),0.0)).value().mask_fill(impossible,f32::NEG_INFINITY)
}




/// Inverse CDF in ascending legal coordinate order. The last positive class handles
/// cumulative floating-point roundoff; it is not an argmax or a zero-support fallback.
fn categorical(scores: &Tensor<3>, uniform: Tensor<3>) -> (Tensor<3, Int>, Tensor<3, Bool>) {
    let probability = scores.clone().exp();
    #[cfg(any(test, feature = "cpu-oracle"))]
    if probability.clone().inner().device() == Device::ndarray() {
        let cumulative = probability.clone().cumsum(2);
        return categorical_from_cdf(&probability, cumulative, uniform);
    }
    let (choice, valid, _) = crate::circuit_sample::categorical(probability.inner(), uniform.inner(), false);
    (choice, valid)
}

#[cfg(any(test, feature = "cpu-oracle"))]
fn categorical_from_cdf(probability: &Tensor<3>, cumulative: Tensor<3>, uniform: Tensor<3>)
    -> (Tensor<3, Int>, Tensor<3, Bool>) {
    let [batch, queries, classes] = probability.dims();
    let positive = probability.clone().greater_elem(0.0);
    let coordinates = int((0..classes).map(|value| value as i32).collect(),
        [1, 1, classes], &probability.device()).expand([batch, queries, classes]);
    let after = cumulative.greater(uniform.clone().expand([batch, queries, classes]))
        .bool_and(positive.clone());
    let first = coordinates.clone().mask_fill(after.bool_not(), classes as i64).min_dim(2);
    let last = coordinates.mask_fill(positive.clone().bool_not(), 0).max_dim(2);
    let choice = first.clone().mask_where(first.equal_elem(classes as i64), last);
    let valid = positive.int().sum_dim(2).greater_elem(0)
        .bool_and(uniform.clone().is_finite()).bool_and(uniform.clone().greater_equal_elem(0.0))
        .bool_and(uniform.lower_elem(1.0));
    (choice, valid)
}

/// Invert a categorical CDF and retain the within-bin uniform. This gives an
/// exact hierarchical state/value draw from a single indexed field variate.
fn categorical_residual(scores: &Tensor<3>, uniform: Tensor<3>)
    -> (Tensor<3, Int>, Tensor<3, Bool>, Tensor<3>) {
    let probability = scores.clone().exp();
    #[cfg(any(test, feature = "cpu-oracle"))]
    if probability.clone().inner().device() == Device::ndarray() {
        let cumulative = probability.clone().cumsum(2);
        let (choice, valid) = categorical_from_cdf(&probability, cumulative.clone(), uniform.clone());
        let mass = probability.clone().gather(2, choice.clone());
        let before = (cumulative - probability).gather(2, choice.clone());
        let residual = ((uniform - before) / mass.mask_fill(valid.clone().bool_not(), 1.0))
            .clamp(0.0, 1.0 - f32::EPSILON);
        return (choice, valid, residual);
    }
    crate::circuit_sample::categorical(probability.inner(), uniform.inner(), true)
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
            let terms = self.endpoints[field].forward(values.clone());
            LeafTable { log_weights: terms.mask_fill(missing.clone(), f32::NEG_INFINITY) }
        });
        EndpointTables { tables,coordinates:std::sync::OnceLock::new(),outside: context.outside.clone(),
            query_documents: context.slot_documents.clone(), document_ranges: context.document_ranges.clone(), none: context.none }
    }

    pub fn call(&self, hidden: Tensor<3>, relation_logits: Tensor<3>, token_logits: &[Tensor<3>; 4],
        tables:&EndpointTables,relations:&Tensor<2>,hard_domains:&RelationDomains,valid:&Tensor<2>,gradient_evidence:&CircuitEvidence)->CircuitCall {
        let [batch, queries, hidden_width] = hidden.dims();
        let device = hidden.device();
        assert_eq!(valid.dims(), [batch, queries]);
        assert_eq!(relation_logits.dims()[..2], [batch, queries]);
        assert_eq!(tables.outside.dims()[..2], [batch, queries]);
        assert_eq!(gradient_evidence.known.dims(), [batch, queries, CIRCUIT_FIELDS]);
        assert_eq!(hard_domains.shape,[batch,queries,relation_logits.dims()[2]]);
        assert_eq!(relations.dims(),[relation_logits.dims()[2],hidden_width]);
        let leaf_domains=hard_domains.leaf_domains(tables);
        let missing = valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let hidden = hidden.cast(DType::F32).mask_fill(missing.clone(), 0.0);
        let initial = (LogValue::from_tensor(self.initial_log_weights.val().reshape([1, 1, self.states]))
            + LogValue::from_tensor(self.gates[0].forward(hidden.clone()))).normalized(2);
        let groups = self.states.div_ceil(CIRCUIT_GATE_GROUP_WIDTH);
        let group_index = int((0..self.states).map(|state|
            i32::try_from(state / CIRCUIT_GATE_GROUP_WIDTH).expect("state group fits i32")).collect(),
            [self.states], &device);
        let gate = self.gates[1].forward(hidden).reshape([batch, queries, groups, groups])
            .select(2, group_index.clone()).select(3, group_index);
        // Eq. (11): log(W) + log(G) followed by row normalization. Both W and
        // the contextual modulation are homogeneous across the four edges.
        let transition = LogValue::from_tensor(self.transition_log_weights.val().reshape([1, 1, self.states, self.states]))
            + LogValue::from_tensor(gate);
        let normalizer = transition.clone().logsumexp(3);
        let transitions = std::array::from_fn(|_| transition.clone());
        let transition_normalizers = std::array::from_fn(|_| normalizer.clone());
        // Relation terms belong to this call, not to reusable source endpoint tables.
        // A new semantic inventory may reuse identical source projections.
        let relation = LeafTable {
            log_weights: self.relation_projection.forward(relations.clone().cast(DType::F32)).unsqueeze_dim::<3>(0),
        };
        let endpoint_coordinates=tables.coordinates.get_or_init(||std::array::from_fn(|field| {
            let classes=token_logits[field].dims()[2];
            int((0..classes).map(|value|i32::try_from(value).expect("field axis fits i32")).collect(),[1,1,classes],&device)
        }));
        let relation_count=relations.dims()[0];
        let coordinates:[Tensor<3,Int>;CIRCUIT_FIELDS]=std::array::from_fn(|field|if field==0 {
            int((0..relation_count).map(|value|i32::try_from(value).expect("relation axis fits i32")).collect(),[1,1,relation_count],&device)
        }else{endpoint_coordinates[field-1].clone()});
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
            // The neural field-wide softmax normalizer cancels from Eq. (10).
            // Combine raw energies first: pre-centering either input can erase
            // legal differences before opposing large neural/base terms cancel.
            let log_potential = logits;
            let (normalizer_maximum, log_normalizer, log_total_mass) =
                local_normalizer(LogValue::from_tensor(log_potential.clone()),table.log_weights.clone(),&leaf_domains[field].gpu);
            let coordinates=coordinates[field].clone();
            Leaf {neural_logits,log_potential,table,domain:leaf_domains[field].clone(),normalizer_maximum,log_normalizer,
                log_total_mass,coordinates,evidence_log_weights:None}
        });
        CircuitCall { leaves, initial, transitions, transition_normalizers, missing, query_documents: tables.query_documents.clone(),
            document_ranges: tables.document_ranges.clone(), none: tables.none }
    }
}

impl CircuitCall {
    /// `document_logits` is `[B,D,Z]`, using the existing packed document IDs;
    /// `delta` is `[B,Q,Z,K]`. Missing documents and physical slots have no factor.
    pub fn with_document_root(&self, document_logits: Tensor<3>, delta: Tensor<4>) -> SharedRootCircuit {
        let (batch, queries, states) = self.shape();
        let [b, documents, branches] = document_logits.dims();
        assert_eq!(b, batch);
        assert!(documents > 0 && branches > 0);
        assert_eq!(delta.dims(), [batch, queries, branches, states]);
        let slot_document: Vec<i32> = self.query_documents.iter().enumerate().flat_map(|(row, slots)|
            slots.iter().map(move |&document| {
                if let Some(document) = document { assert!(document < documents); }
                (row * documents + document.unwrap_or(0)) as i32
            })).collect();
        let slot_document = int(slot_document, [batch * queries], &self.initial.device());
        let document_present = if batch * queries == 0 {
            boolean(vec![false; batch * documents], [batch, documents, 1], &self.initial.device())
        } else {
            Tensor::<2>::zeros([batch * documents, 1], &self.initial.device())
                .select_assign(0, slot_document.clone(), self.missing.clone().bool_not().float()
                    .reshape([batch * queries, 1]), IndexingUpdateOp::Add)
                .greater_elem(0.0).reshape([batch, documents, 1])
        };
        SharedRootCircuit {
            call: self.clone(), document_logits, delta, documents,
            slot_document, document_present,
            document_sum_plan:std::sync::Arc::new(document_sum::DocumentSumPlan::new(&self.query_documents,queries,documents,&self.initial.device())),
            supplied: None,
            empty_call: None, no_relation: None,
        }
    }
    /// Untracked readout view with identical values and device. This only drops
    /// autodiff ancestry: leaf normalizers stay reusable, and attached consumers
    /// must continue using the original call.
    pub fn detach(&self) -> Self {
        fn detached<const D:usize>(value:&LogValue<D>)->LogValue<D> {
            LogValue::new(value.high.clone().detach(),value.low.clone().detach())
        }
        Self {
            leaves:self.leaves.each_ref().map(|leaf|Leaf {
                neural_logits:leaf.neural_logits.clone().detach(),
                log_potential:leaf.log_potential.clone().detach(),
                table:LeafTable {log_weights:leaf.table.log_weights.clone().detach()},
                domain:leaf.domain.clone(),
                normalizer_maximum:leaf.normalizer_maximum.clone().detach(),
                log_normalizer:leaf.log_normalizer.clone().detach(),
                log_total_mass:leaf.log_total_mass.clone().detach(),
                coordinates:leaf.coordinates.clone(),
                evidence_log_weights:leaf.evidence_log_weights.as_ref().map(|weights|weights.clone().detach()),
            }),
            initial:detached(&self.initial),
            transitions:self.transitions.each_ref().map(detached),
            transition_normalizers:self.transition_normalizers.each_ref().map(detached),
            missing:self.missing.clone(),query_documents:self.query_documents.clone(),
            document_ranges:self.document_ranges.clone(),none:self.none,
        }
    }
    /// Same circuit values on the underlying GPU backend, with no autodiff
    /// operator/state allocation for inference-only feature evaluation.
    pub fn without_autodiff(&self)->Self {
        let plain=|value:&LogValue<4>|LogValue::new(value.high.clone().inner(),value.low.clone().inner());
        Self {
            leaves:self.leaves.each_ref().map(|leaf|Leaf {
                neural_logits:leaf.neural_logits.clone().inner(),log_potential:leaf.log_potential.clone().inner(),
                table:LeafTable{log_weights:leaf.table.log_weights.clone().inner()},
                domain:leaf.domain.clone(),
                normalizer_maximum:leaf.normalizer_maximum.clone().inner(),log_normalizer:leaf.log_normalizer.clone().inner(),
                log_total_mass:leaf.log_total_mass.clone().inner(),coordinates:leaf.coordinates.clone().inner(),
                evidence_log_weights:leaf.evidence_log_weights.as_ref().map(|weights|weights.clone().inner()),
            }),
            initial:LogValue::new(self.initial.high.clone().inner(),self.initial.low.clone().inner()),
            transitions:self.transitions.each_ref().map(plain),transition_normalizers:self.transition_normalizers.each_ref().map(plain),
            missing:self.missing.clone().inner(),query_documents:self.query_documents.clone(),
            document_ranges:self.document_ranges.clone(),none:self.none,
        }
    }
    /// The same call with every leaf's value evidence removed: the base law p0.
    fn without_evidence(&self)->Self {
        Self {
            leaves:self.leaves.each_ref().map(|leaf|{
                let (_,_,log_total_mass)=local_normalizer(LogValue::from_tensor(leaf.log_potential.clone()),
                    leaf.table.log_weights.clone(),&leaf.domain.gpu);
                Leaf {log_total_mass,evidence_log_weights:None,..leaf.clone()}
            }),
            ..self.clone()
        }
    }

    /// Retain only source/parameter leaf tables, not this call's query-dependent graph.
    pub fn endpoint_tables(&self,context:&SourcePointerContext)->EndpointTables {
        EndpointTables {
            tables:std::array::from_fn(|field|self.leaves[field+1].table.clone()),
            coordinates:std::sync::OnceLock::from(std::array::from_fn(|field|self.leaves[field+1].coordinates.clone())),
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

    fn scaled_emission_using(&self,field:usize,evidence:&CircuitEvidence,detached:bool)->(LogValue<3>,Tensor<3>) {
        let (batch,queries,_)=self.shape();let leaf=&self.leaves[field];
        let known=if detached {evidence.known.clone().inner()}else{evidence.known.clone()};
        let values=if detached {evidence.values.clone().inner()}else{evidence.values.clone()};
        let unknown=known.slice([0..batch,0..queries,field..field+1]).bool_not();
        let value=values.slice([0..batch,0..queries,field..field+1]);
        let outside=outside_axis(&value,leaf.log_potential.dims()[2]);
        let unused=unknown.clone().bool_or(outside.clone());let value=value.mask_fill(unused.clone(),0);
        let selected=leaf.unnormalized_emission(value,unused.clone(),detached);
        // Cancel the observation's detached common scale before chain arithmetic.
        let (selected,offset)=centered_scores(selected,2);
        let selected=selected-computation(&leaf.log_normalizer,detached).mask_fill(unused.expand(leaf.log_normalizer.dims()),0.0);
        let selected=selected.mask_fill(outside.bool_and(unknown.clone().bool_not()).expand(leaf.log_normalizer.dims()),f32::NEG_INFINITY)
            .mask_where(unknown.expand(leaf.log_normalizer.dims()),LogValue::from_tensor(computation(&leaf.log_total_mass,detached)));
        (selected,offset)
    }

    fn scaled_emissions_using(&self,evidence:&CircuitEvidence,detached:bool)
        ->([LogValue<3>;CIRCUIT_FIELDS],[Tensor<3>;CIRCUIT_FIELDS]) {
        let pairs:[(LogValue<3>,Tensor<3>);CIRCUIT_FIELDS]=std::array::from_fn(|field|self.scaled_emission_using(field,evidence,detached));
        (pairs.each_ref().map(|pair|pair.0.clone()),pairs.each_ref().map(|pair|pair.1.clone()))
    }

    /// Event scale cancellation needs only these detached coordinates, not a
    /// second attached emission graph whose normalized outputs are discarded.
    fn conditioning_offsets(&self,evidence:&CircuitEvidence)->[Tensor<3>;CIRCUIT_FIELDS] {
        let (batch,queries,_)=self.shape();
        let autodiff=self.initial.device().is_autodiff();
        std::array::from_fn(|field| {
            let leaf=&self.leaves[field];
            let unknown=evidence.known.clone().inner().slice([0..batch,0..queries,field..field+1]).bool_not();
            let value=evidence.values.clone().inner().slice([0..batch,0..queries,field..field+1]);
            let unused=unknown.bool_or(outside_axis(&value,leaf.log_potential.dims()[2]));
            let value=value.mask_fill(unused.clone(),0);
            let selected=leaf.unnormalized_emission(value,unused,true);
            let offset=score_offset(&selected,2);
            if autodiff {offset.autodiff()}else{offset}
        })
    }


    fn messages_using(&self, emissions: &[LogValue<3>; CIRCUIT_FIELDS], detached: bool) -> ([LogValue<3>; CIRCUIT_FIELDS], [LogValue<3>; CIRCUIT_FIELDS]) {
        let mut forward = Vec::with_capacity(CIRCUIT_FIELDS);
        forward.push(self.initial.computation(detached));
        for field in 0..4 {
            forward.push(message_step_split(forward[field].clone(), emissions[field].clone(),
                self.transitions[field].computation(detached), self.transition_normalizers[field].computation(detached), false));
        }
        (forward.try_into().unwrap(), self.backward_messages_using(emissions, detached))
    }

    fn backward_messages_using(&self, emissions: &[LogValue<3>; CIRCUIT_FIELDS], detached: bool) -> [LogValue<3>; CIRCUIT_FIELDS] {
        let (batch, queries, states) = self.shape();
        let device = self.initial.device();
        let mut backward = vec![LogValue::from_tensor(Tensor::zeros([batch, queries, states], &device)); CIRCUIT_FIELDS];
        for field in (0..4).rev() {
            backward[field] = message_step_split(backward[field + 1].clone(), emissions[field + 1].clone(),
                self.transitions[field].computation(detached), self.transition_normalizers[field].computation(detached), true);
        }
        backward.try_into().unwrap()
    }

    fn marginal_using(&self, field: usize, weights: LogValue<3>, detached: bool) -> Tensor<3> {
        Self::marginal_leaf(&self.leaves[field], weights, detached)
    }

    fn marginal_leaf(leaf: &Leaf, weights: LogValue<3>, detached: bool) -> Tensor<3> {
        let weights = weights.normalized(2);
        let probability = computation(&leaf.log_potential, detached);
        let mixture=normalized_mixture(weights.clone() - computation(&leaf.log_normalizer, detached),
            computation(&leaf.table.log_weights, detached), probability,
            computation(&leaf.normalizer_maximum,detached),&leaf.domain.gpu);
        let Some(evidence)=&leaf.evidence_log_weights else {return mixture;};
        let mass=(weights+computation(&leaf.log_total_mass,detached)).logsumexp(2);
        let absent=mass.high.clone().equal_elem(f32::NEG_INFINITY);let dims=mixture.dims();
        (LogValue::from_tensor(mixture)+computation(evidence,detached)-mass.mask_fill(absent.clone(),0.0))
            .value().mask_fill(absent.expand(dims),f32::NEG_INFINITY)
    }


    fn emission_log_mass(&self, emissions: &[LogValue<3>; CIRCUIT_FIELDS]) -> LogValue<3> {
        let mut forward = self.initial.clone();
        for field in 0..4 {
            forward = message_step_split(forward, emissions[field].clone(), self.transitions[field].clone(),
                self.transition_normalizers[field].clone(), false);
        }
        (forward + emissions[4].clone()).logsumexp(2)
    }

    pub fn log_evidence(&self, evidence: &CircuitEvidence) -> Tensor<3> {
        let evidence = self.evidence(evidence);
        let (batch, queries, _) = self.shape();
        if batch * queries == 0 { return Tensor::zeros([batch, queries, 1], &self.initial.device()); }
        let (emissions, offsets) = self.scaled_emissions_using(&evidence, false);
        let mut mass = self.emission_log_mass(&emissions);
        for offset in offsets { mass = mass + offset; }
        mass.value()
    }

    /// Attached scale-cancelled denominator packed as `[B,Q,2]` high/residual.
    /// Only this payload may feed `joint_event_nll_prepared`, never raw log mass.
    pub fn loss_log_evidence(&self, evidence: &CircuitEvidence) -> Tensor<3> {
        let evidence = self.evidence(evidence);
        let (batch, queries, _) = self.shape();
        if batch * queries == 0 { return Tensor::zeros([batch, queries, 2], &self.initial.device()); }
        self.emission_log_mass(&self.scaled_emissions_using(&evidence, false).0).packed().reshape([batch, queries, 2])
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
            let empty = LogValue::from_tensor(Tensor::zeros([batch, queries, states], &self.initial.device()));
            return PreparedCircuit { call: self, evidence,
                emissions: std::array::from_fn(|_| empty.clone()),
                forward: std::array::from_fn(|_| empty.clone()),
                backward: std::array::from_fn(|_| empty.clone()),
                log_evidence: LogValue::from_tensor(Tensor::zeros([batch, queries, 1], &self.initial.device())), detached };
        }
        let (emissions, _) = self.scaled_emissions_using(&evidence, detached);
        let (forward, backward) = self.messages_using(&emissions, detached);
        let log_evidence = (forward[4].clone() + emissions[4].clone()).logsumexp(2);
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

    /// Condition on continuous value evidence `L_f(v) >= 0`, supplied as `[B,Q,V_f]`
    /// log weights: `P(x | E,L) ∝ P(x | E) ∏_f L_f(x_f)`. `None` leaves a field
    /// unweighted. Repeated weighting multiplies evidence; all-zero log weights
    /// leave the distribution unchanged. No cutoff prunes finite-weight candidates.
    /// Readouts normalize the weighted joint, including self-excluded marginals and
    /// event NLLs. A single finite weight is the exact-evidence limit; all `-∞` is impossible.
    pub fn weighted(&self,log_weights:&[Option<Tensor<3>>;CIRCUIT_FIELDS])->Self {
        let mut call=self.clone();
        for (leaf,weights) in call.leaves.iter_mut().zip(log_weights) {
            if let Some(weights)=weights {*leaf=leaf.weigh(weights.clone());}
        }
        call
    }

    // Query-axis batching keeps source tables shared. Only bounded event rows
    // replicate query-specific potentials/transitions, never the source × K table.
    fn repeat_queries(&self,copies:usize,detached:bool)->Self {
        assert!(copies>0);
        if copies==1&&!detached {return self.clone();}
        let repeat3=|value:&Tensor<3>|repeat_query_values(computation(value,detached),copies);
        let repeat_log3=|value:&LogValue<3>|LogValue::new(repeat3(&value.high),repeat3(&value.low));
        let repeat_log4=|value:&LogValue<4>|LogValue::new(
            repeat_query_matrix(computation(&value.high,detached),copies),
            repeat_query_matrix(computation(&value.low,detached),copies));
        Self {
            leaves:self.leaves.each_ref().map(|leaf|Leaf {
                neural_logits:repeat3(&leaf.neural_logits),log_potential:repeat3(&leaf.log_potential),
                table:LeafTable {log_weights:computation(&leaf.table.log_weights,detached)},
                domain:if copies==1 {leaf.domain.clone()}else{leaf.domain.repeated(copies,&self.initial.device())},
                normalizer_maximum:repeat3(&leaf.normalizer_maximum),log_normalizer:repeat3(&leaf.log_normalizer),
                log_total_mass:repeat3(&leaf.log_total_mass),
                coordinates:if detached{leaf.coordinates.clone().inner()}else{leaf.coordinates.clone()},
                evidence_log_weights:leaf.evidence_log_weights.as_ref().map(repeat3),
            }),
            initial:repeat_log3(&self.initial),transitions:self.transitions.each_ref().map(repeat_log4),
            transition_normalizers:self.transition_normalizers.each_ref().map(repeat_log4),
            missing:repeat_query_mask(if detached{self.missing.clone().inner()}else{self.missing.clone()},copies),
            query_documents:std::sync::Arc::new(self.query_documents.iter().map(|row|
                std::sync::Arc::new(row.iter().flat_map(|&document|std::iter::repeat_n(document,copies)).collect())).collect()),
            document_ranges:self.document_ranges.clone(),none:self.none,
        }
    }

    /// Exact joint whole-triplet draws using `frac(u + m/M)` from this step's
    /// indexed variates. All M draws share source tables and run in one query-axis
    /// batch, not M independent circuit traversals. Exact evidence is kept in every draw.
    pub fn sample_stratified(&self,evidence:&CircuitEvidence,uniforms:&Tensor<3>,samples:usize)->CircuitSamples {
        assert!(samples>0,"at least one stratified circuit sample");
        let (batch,queries,_)=self.shape();let device=self.initial.device();
        assert_eq!(uniforms.dims(),[batch,queries,CIRCUIT_FIELDS]);
        let evidence=self.evidence(evidence);
        if batch*queries==0 {
            return CircuitSamples {values:int(Vec::new(),[batch,queries,samples,CIRCUIT_FIELDS],&device),
                valid:boolean(Vec::new(),[batch,queries,samples],&device), supplied_span_indices:None};
        }
        let call=self.repeat_queries(samples,true);
        let evidence=CircuitEvidence {values:repeat_query_indices(evidence.values.inner(),samples),
            known:repeat_query_mask(evidence.known.inner(),samples)};
        let offsets=Tensor::<1,Int>::arange(0..samples as i64,&device).float().inner()
            .div_scalar(samples as f64).reshape([1,1,samples,1]);
        let shifted=uniforms.clone().inner().unsqueeze_dim::<4>(2)+offsets;
        let draws=(shifted.clone()-shifted.floor()).reshape([batch,queries*samples,CIRCUIT_FIELDS]);
        let sample=call.prepared_decisions(&evidence).sample(&evidence.known.clone().bool_not(),&draws);
        CircuitSamples {values:sample.values.reshape([batch,queries,samples,CIRCUIT_FIELDS]),
            valid:sample.valid.reshape([batch,queries,samples]), supplied_span_indices:None}
    }

    pub fn relation_given_spans(&self, spans: &CircuitEvidence) -> Tensor<3> {
        let (batch, queries, _) = self.shape();
        let mut evidence = self.evidence(spans);
        if batch * queries == 0 { return Tensor::zeros(self.leaves[0].log_potential.dims(), &self.initial.device()); }
        // A sampled/committed relation is never evidence for its own confidence.
        evidence.known = Tensor::cat(vec![Tensor::<3>::zeros([batch, queries, 1], &self.initial.device()).equal_elem(1.0),
            evidence.known.slice([0..batch, 0..queries, 1..CIRCUIT_FIELDS])], 2);
        let call = self.with_gradient_evidence(&evidence);
        let backward = call.backward_messages_using(&call.scaled_emissions_using(&evidence, false).0, false);
        call.marginal_using(0, call.initial.clone() + backward[0].clone(), false)
            .mask_fill(call.missing.clone().expand(call.leaves[0].log_potential.dims()), f32::NEG_INFINITY)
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
        self.joint_event_nll_prepared(&prepared,&self.loss_log_evidence(loss_evidence))
    }

    fn validate_event_coordinates(&self,gold:&JointGoldEvents) {
        let (batch,queries,_)=self.shape();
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
                    assert!((value as usize) < self.leaves[field].log_potential.dims()[2],
                        "joint event group {id}, query {owner}, field {field}: coordinate {value} is outside the field axis");
                    assert!(field == 0 || value as usize == self.none || (first..=last).contains(&(value as usize)),
                        "joint event group {id}, query {owner}, field {field}: coordinate {value} is outside the query document");
                }
            }
        }
    }


    pub fn prepare_events(&self,gold:&JointGoldEvents,loss_evidence:&CircuitEvidence)->PreparedJointGoldEvents {
        let (batch,queries,_)=self.shape();let device=self.initial.device();
        self.validate_event_coordinates(gold);
        let count=gold.host_query.len();
        let supplied=self.evidence(loss_evidence);
        let supplied_known=supplied.known.clone().reshape([batch*queries,CIRCUIT_FIELDS]).select(0,gold.query.clone());
        let supplied_values=supplied.values.clone().reshape([batch*queries,CIRCUIT_FIELDS]).select(0,gold.query.clone());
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
            let outside=outside_axis(&value,self.leaves[field].log_potential.dims()[2]);
            let unused=unknown.clone().bool_or(outside).bool_or(missing.clone());
            PreparedEventField {value:value.mask_fill(unused,-1),unknown}
        });
        PreparedJointGoldEvents {
            gold:gold.clone(),
            conditioning:supplied,
            fields,invalid:compatible.bool_not().bool_or(missing),
            owner:int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device),
            shape:[batch,queries],query_documents:self.query_documents.clone(),
            classes:self.leaves.each_ref().map(|leaf|leaf.log_potential.dims()[2]),none:self.none,
            document_ranges:self.document_ranges.clone(),
        }
    }

    /// Reuse `loss_log_evidence` for the identical immutable conditioning set.
    /// Raw log masses have restored large offsets and are not this contract.
    pub fn joint_event_nll_prepared(&self,prepared:&PreparedJointGoldEvents,loss_log_evidence:&Tensor<3>)->Tensor<1> {
        let (batch,queries,states)=self.shape();let device=self.initial.device();
        assert_eq!(prepared.shape,[batch,queries]);
        assert_eq!(prepared.classes,self.leaves.each_ref().map(|leaf|leaf.log_potential.dims()[2]));
        assert_eq!(prepared.none,self.none);
        assert!(std::sync::Arc::ptr_eq(&prepared.document_ranges,&self.document_ranges)
            ||prepared.document_ranges==self.document_ranges,"prepared events share source documents");
        assert!(std::sync::Arc::ptr_eq(&prepared.query_documents,&self.query_documents)
            ||prepared.query_documents==self.query_documents,
            "prepared events belong to this query layout");
        let gold=&prepared.gold;
        if gold.groups==0 {return Tensor::zeros([0],&device);}
        let count = gold.host_query.len();
        let conditioning_offsets=self.conditioning_offsets(&prepared.conditioning);
        let known=prepared.conditioning.known.clone().reshape([batch*queries,CIRCUIT_FIELDS]);
        let hard=prepared.conditioning.values.clone().reshape([batch*queries,CIRCUIT_FIELDS]);
        let emissions:[LogValue<3>;CIRCUIT_FIELDS]=std::array::from_fn(|field| {
            let leaf=&self.leaves[field];let classes=leaf.log_potential.dims()[2];
            let [rows,positions,_]=leaf.table.log_weights.dims();
            let values=prepared.fields[field].value.clone().mask_fill(prepared.invalid.clone(),-1);
            let selected=crate::circuit_event_leaf::event_leaf(
                leaf.log_potential.clone().reshape([batch*queries*classes]),
                leaf.evidence_log_weights.as_ref().map(|value|value.clone().reshape([batch*queries*classes])),
                leaf.table.log_weights.clone().reshape([rows*positions,states]),
                leaf.normalizer_maximum.clone().reshape([batch*queries,states]),
                leaf.log_normalizer.clone().reshape([batch*queries,states]),
                conditioning_offsets[field].clone().reshape([batch*queries,1]),gold.query.clone(),values,
                known.clone(),hard.clone(),field,queries,classes,rows,positions);
            selected.mask_where(prepared.fields[field].unknown.clone().reshape([count,1,1]).expand([count,1,states]),
                LogValue::from_tensor(leaf.log_total_mass.clone().reshape([batch*queries,states])
                    .select(0,gold.query.clone()).reshape([count,1,states])))
        });
        let mut backward=LogValue::from_tensor(Tensor::zeros([count,1,states],&device));
        for edge in (0..4).rev() {
            backward=indexed_message_step_split(backward,emissions[edge+1].clone(),
                gold.query.clone(),self.transitions[edge].clone().reshape([batch*queries,states,states]),
                self.transition_normalizers[edge].clone().reshape([batch*queries,states,1]));
        }
        let initial=self.initial.clone().reshape([batch*queries,states]).select(0,gold.query.clone()).reshape([count,1,states]);
        let scores=crate::circuit_event_reduce::axis(initial+emissions[0].clone()+backward,2)
            .reshape([count,1]).mask_fill(prepared.invalid.clone(),f32::NEG_INFINITY);
        let numerator=crate::circuit_event_reduce::reduce(scores,gold.alias_indices.clone(),
            gold.alias_offsets.clone(),gold.group.clone()).reshape([gold.groups]);
        assert_eq!(loss_log_evidence.dims(),[batch,queries,2],"prepared event denominator must be loss_log_evidence high/residual");
        let high = loss_log_evidence.clone().slice([0..batch,0..queries,0..1]).reshape([batch*queries]).select(0,prepared.owner.clone());
        let low = loss_log_evidence.clone().slice([0..batch,0..queries,1..2]).reshape([batch*queries]).select(0,prepared.owner.clone());
        let denominator = LogValue::new(high,low);
        let impossible = denominator.high.clone().equal_elem(f32::NEG_INFINITY);
        (denominator.mask_fill(impossible.clone(),0.0)-numerator.mask_fill(impossible.clone(),0.0))
            .value().mask_fill(impossible,f32::INFINITY)
    }

    pub fn slot_view(&self, row: usize, range: std::ops::Range<usize>) -> Self {
        let tables=self.leaves.each_ref().map(|leaf|LeafTable {
            log_weights:if leaf.table.log_weights.dims()[0]==1 {leaf.table.log_weights.clone()}
                else{leaf.table.log_weights.clone().slice([row..row+1])},
        });
        self.slot_view_with_tables(row,range,&tables)
    }

    fn slot_view_with_tables(&self,row:usize,range:std::ops::Range<usize>,tables:&[LeafTable;CIRCUIT_FIELDS])->Self {
        Self {
            leaves: std::array::from_fn(|field| {
                let leaf = &self.leaves[field];
                Leaf { log_potential: leaf.log_potential.clone().slice([row..row + 1, range.clone()]),
                    neural_logits: leaf.neural_logits.clone().slice([row..row + 1, range.clone()]),
                    normalizer_maximum: leaf.normalizer_maximum.clone().slice([row..row + 1, range.clone()]),
                    log_normalizer: leaf.log_normalizer.clone().slice([row..row + 1, range.clone()]),
                    log_total_mass: leaf.log_total_mass.clone().slice([row..row + 1, range.clone()]),
                    table:tables[field].clone(),coordinates:leaf.coordinates.clone(),
                    domain:leaf.domain.select(&(range.clone().map(|query|row*self.shape().1+query).collect::<Vec<_>>()),
                        1,range.len(),tables[field].log_weights.dims()[0],&self.initial.device()),
                    evidence_log_weights:leaf.evidence_log_weights.as_ref().map(|weights|weights.clone().slice([row..row+1,range.clone()])) }
            }),
            initial: self.initial.clone().slice([row..row + 1, range.clone()]),
            transitions: std::array::from_fn(|edge| self.transitions[edge].clone().slice([row..row + 1, range.clone()])),
            transition_normalizers: std::array::from_fn(|edge| self.transition_normalizers[edge].clone().slice([row..row + 1, range.clone()])),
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
                log_potential: Tensor::cat(rows.iter().map(|row| row.leaves[field].log_potential.clone()).collect(), 0),
                normalizer_maximum: Tensor::cat(rows.iter().map(|row| row.leaves[field].normalizer_maximum.clone()).collect(), 0),
                log_normalizer: Tensor::cat(rows.iter().map(|row| row.leaves[field].log_normalizer.clone()).collect(), 0),
                log_total_mass: Tensor::cat(rows.iter().map(|row| row.leaves[field].log_total_mass.clone()).collect(), 0),
                table: if field == 0 { rows[0].leaves[field].table.clone() } else {
                    LeafTable {
                        log_weights: Tensor::cat(rows.iter().map(|row| row.leaves[field].table.log_weights.clone()).collect(), 0),
                    }
                }, coordinates: rows[0].leaves[field].coordinates.clone(),
                domain:LeafDomainLayout::cat_rows(&rows.iter().map(|row|row.leaves[field].domain.as_ref()).collect::<Vec<_>>(),
                    if field==0 {1}else{rows.iter().map(|row|row.shape().0).sum()},&rows[0].initial.device()),
                evidence_log_weights:rows.iter().any(|row|row.leaves[field].evidence_log_weights.is_some()).then(||Tensor::cat(rows.iter().map(|row| {
                    let leaf=&row.leaves[field];leaf.evidence_log_weights.clone()
                        .unwrap_or_else(||Tensor::zeros(leaf.log_potential.dims(),&leaf.log_potential.device()))
                }).collect(),0)),
            }),
            initial: LogValue::cat(rows.iter().map(|row| row.initial.clone()).collect(), 0),
            transitions: std::array::from_fn(|edge| LogValue::cat(rows.iter().map(|row| row.transitions[edge].clone()).collect(), 0)),
            transition_normalizers: std::array::from_fn(|edge| LogValue::cat(rows.iter().map(|row| row.transition_normalizers[edge].clone()).collect(), 0)),
            query_documents: std::sync::Arc::new(rows.iter().flat_map(|row| row.query_documents.iter().cloned()).collect()),
            document_ranges: std::sync::Arc::new(rows.iter().flat_map(|row| row.document_ranges.iter().cloned()).collect()),
            none: rows[0].none,
            missing: Tensor::cat(rows.iter().map(|row| row.missing.clone()).collect(), 0),
        }
    }
}

impl SharedRootCircuit {
    pub fn detach(&self) -> Self {
        Self { call: self.call.detach(), document_logits: self.document_logits.clone().detach(),
            delta: self.delta.clone().detach(), documents: self.documents,
            slot_document: self.slot_document.clone(), document_present: self.document_present.clone(),
            document_sum_plan:self.document_sum_plan.clone(),
            empty_call: self.empty_call.as_ref().map(CircuitCall::detach), no_relation: self.no_relation,
            supplied: self.supplied.as_ref().map(|s| s.map(|x| x.detach())) }
    }
    /// Plain-backend own readout; unlike `detach`, no autodiff dispatch remains.
    pub fn without_autodiff(&self)->Self {
        Self {call:self.call.without_autodiff(),document_logits:self.document_logits.clone().inner(),
            delta:self.delta.clone().inner(),documents:self.documents,slot_document:self.slot_document.clone().inner(),
            document_present:self.document_present.clone().inner(),empty_call:self.empty_call.as_ref().map(CircuitCall::without_autodiff),
            document_sum_plan:self.document_sum_plan.clone(),
            no_relation:self.no_relation,supplied:self.supplied.as_ref().map(|supplied|supplied.map(Tensor::inner))}
    }

    pub fn with_supplied_spans(&self, supplied: Option<SuppliedSpans>) -> Self {
        if let Some(s) = &supplied {
            let (batch, queries, _) = self.call.shape();
            assert_eq!(s.spans.len(), batch);
            assert!(s.no_relation < self.call.leaves[0].log_potential.dims()[2]);
            if let Some(no_relation) = self.no_relation { assert_eq!(s.no_relation, no_relation); }
            let width = s.role_log_factors[0].dims()[2];
            for role in s.role_log_factors.iter().chain(&s.base_role_log_factors) { assert_eq!(role.dims(), [batch, queries, width]); }
            for (row, docs) in s.spans.iter().enumerate() {
                assert_eq!(docs.len(), self.call.document_ranges[row].len());
                for (doc, spans) in docs.iter().enumerate() {
                    assert!(spans.len() <= width);
                    let (first, last) = self.call.document_ranges[row][doc];
                    let mut unique = std::collections::HashSet::new();
                    for span in spans {
                        assert!(first <= span[0] && span[0] <= last && first <= span[1] && span[1] <= last,
                            "supplied span belongs to its document");
                        assert!(unique.insert(*span), "supplied raw spans are unique");
                    }
                }
            }
        }
        Self { supplied, ..self.clone() }
    }

    pub fn zero_coupling(&self) -> Self {
        Self { delta: Tensor::zeros(self.delta.dims(), &self.delta.device()), ..self.clone() }
    }
    pub fn shape(&self) -> (usize, usize, usize) { self.call.shape() }
    pub fn documents(&self) -> usize { self.documents }
    pub fn root_states(&self)->usize {self.document_logits.dims()[2]}
    pub fn slot_documents(&self) -> &[std::sync::Arc<Vec<Option<usize>>>] { &self.call.query_documents }

    /// Relation evidence applies to every tuple. Endpoint (including effective
    /// token/byte) evidence applies only to positive relations. Leaf base
    /// normalizers remain the imported, unweighted normalizers in both branches.
    pub fn weighted(&self, weights: &[Option<Tensor<3>>; CIRCUIT_FIELDS], no_relation: usize) -> Self {
        assert!(no_relation < self.call.leaves[0].log_potential.dims()[2]);
        if let Some(previous) = self.no_relation { assert_eq!(previous, no_relation); }
        if let Some(supplied) = &self.supplied { assert_eq!(supplied.no_relation, no_relation); }
        let call = self.call.weighted(weights);
        let split = self.empty_call.is_some() || weights[1..].iter().any(Option::is_some);
        let empty_call = split.then(|| {
            let mut empty = self.empty_call.as_ref().unwrap_or(&self.call).clone();
            empty.leaves[0] = call.leaves[0].clone();
            empty
        });
        Self { call, empty_call, no_relation: Some(no_relation), ..self.clone() }
    }

    /// Same-step relation-only loss fork. Endpoints retain the exact own
    /// tensors; replacement is based on the unweighted R leaf, not multiplied
    /// onto previous own evidence (including zero-level gold exposure).
    pub(crate) fn relation_fork(&self,base:&Self,weights:Option<Tensor<3>>)->Self {
        assert_eq!(self.shape(),base.shape());
        let relation=match weights {Some(weights)=>base.call.leaves[0].weigh(weights),None=>base.call.leaves[0].clone()};
        let mut fork=self.clone();fork.call.leaves[0]=relation.clone();
        if let Some(empty)=fork.empty_call.as_mut(){empty.leaves[0]=relation;}
        fork
    }



    fn slot_values(&self, document: LogValue<3>) -> LogValue<3> {
        let (batch, queries, _) = self.call.shape();
        let width = document.dims()[2];
        document.reshape([batch * self.documents, width])
            .select(0, self.slot_document.clone()).reshape([batch, queries, width])
    }

    /// Apply the original compensated pair tree to every document together.
    fn document_sum(&self,slots:LogValue<3>)->LogValue<3> {
        self.document_sum_plan.sum(slots,&self.call.missing)
    }

    fn relation_emissions(call:&CircuitCall, no_relation: usize, evidence: &CircuitEvidence,
        emissions: &[LogValue<3>; CIRCUIT_FIELDS],offset:&Tensor<3>) -> [LogValue<3>; 2] {
        let (batch, queries, states) = call.shape();
        let nr = Tensor::<3, Int>::full([batch, queries, 1], no_relation as i64, &call.initial.device());
        let known = evidence.known.clone().slice([0..batch, 0..queries, 0..1]);
        let is_nr = evidence.values.clone().slice([0..batch, 0..queries, 0..1]).equal(nr.clone());
        let active=evidence.known.clone().slice([0..batch,0..queries,1..CIRCUIT_FIELDS]).int().sum_dim(2).greater_elem(0);
        let leaf = &call.leaves[0];
        let empty = (leaf.unnormalized_emission(nr, call.missing.clone(), false)
            - leaf.log_normalizer.clone() - offset.clone())
            .mask_fill(known.clone().bool_and(is_nr.clone().bool_not()).bool_or(active).expand([batch,queries,states]),f32::NEG_INFINITY);
        let classes = leaf.log_potential.dims()[2];
        let excluded = leaf.coordinates.clone().expand([batch, queries, classes]).equal_elem(no_relation as i64);
        let mask = Tensor::zeros([batch, queries, classes], &call.initial.device()).mask_fill(excluded, f32::NEG_INFINITY);
        let positive = LogValue::from_tensor(leaf.weigh(mask).log_total_mass)
            .mask_where(known.clone().expand([batch, queries, states]), emissions[0].clone())
            .mask_fill(known.bool_and(is_nr).expand([batch, queries, states]), f32::NEG_INFINITY);
        [empty, positive]
    }

    /// Use the positive call's centering coordinates in both branches, so
    /// event/conditioning cancellation retains rare hard-evidence scales.
    fn empty_messages(call:&CircuitCall, evidence: &CircuitEvidence, offsets: &[Tensor<3>; CIRCUIT_FIELDS]) -> SharedLocal {
        let (mut emissions, empty_offsets) = call.scaled_emissions_using(evidence, false);
        for field in 0..CIRCUIT_FIELDS {
            emissions[field] = emissions[field].clone() + (empty_offsets[field].clone() - offsets[field].clone());
        }
        let backward = call.backward_messages_using(&emissions, false);
        SharedLocal { evidence: evidence.clone(), emissions, backward }
    }

    fn span_messages(call:&CircuitCall, supplied:SpanInputs<'_>, evidence: &CircuitEvidence,
        emissions: &[LogValue<3>; CIRCUIT_FIELDS], empty_backward: &[LogValue<3>; CIRCUIT_FIELDS],
        offsets:&[Tensor<3>;CIRCUIT_FIELDS]) -> SpanMessages {
        let (batch, queries, states) = call.shape();
        let device = call.initial.device();
        let owners = batch * queries;
        let owner = Tensor::<1, Int>::arange(0..owners as i64, &device);
        let zero = || LogValue::from_tensor(Tensor::zeros([batch, queries, states], &device));
        let absent = || LogValue::from_tensor(Tensor::full([batch, queries, states], f32::NEG_INFINITY, &device));
        let width = supplied.role_log_factors[0].dims()[2];
        // Inventory coordinates are invariant across roles. Upload one rank
        // axis and use -1 only for the fused leaf's absent/missing support.
        let mut starts = Vec::with_capacity(owners * width);
        let mut ends = Vec::with_capacity(owners * width);
        for row in 0..batch { for query in 0..queries { for rank in 0..width {
            let span = call.query_documents[row][query]
                .and_then(|doc| supplied.spans[row][doc].get(rank));
            starts.push(span.map_or(-1, |span| span[0] as i32));
            ends.push(span.map_or(-1, |span| span[1] as i32));
        }}}
        let coordinates = [int(starts, [owners, width], &device), int(ends, [owners, width], &device)];
        let selected: [[LogValue<3>; 2]; 2] = if width == 0 {
            // There are no options to select. Burn cannot broadcast into a zero-width axis.
            let empty = LogValue::from_tensor(Tensor::zeros([owners, 0, states], &device));
            [[empty.clone(), empty.clone()], [empty.clone(), empty]]
        } else {
            let unused = call.missing.clone().reshape([owners, 1]).expand([owners, width]);
            let known = evidence.known.clone().reshape([owners, CIRCUIT_FIELDS]);
            let values = evidence.values.clone().reshape([owners, CIRCUIT_FIELDS]);
            std::array::from_fn(|role| std::array::from_fn(|side| {
                let field = 1 + role * 2 + side;
                let leaf = &call.leaves[field];
                let classes = leaf.log_potential.dims()[2];
                let [rows, positions, _] = leaf.table.log_weights.dims();
                crate::circuit_event_leaf::event_leaf(
                    leaf.log_potential.clone().reshape([owners * classes]),
                    leaf.evidence_log_weights.as_ref().map(|weights| weights.clone().reshape([owners * classes])),
                    leaf.table.log_weights.clone().reshape([rows * positions, states]),
                    leaf.normalizer_maximum.clone().reshape([owners, states]),
                    leaf.log_normalizer.clone().reshape([owners, states]),
                    offsets[field].clone().reshape([owners, 1]), owner.clone(),
                    coordinates[side].clone().mask_fill(unused.clone(), -1), known.clone(), values.clone(),
                    field, queries, classes, rows, positions)
            }))
        };
        // Endpoint inventories are shared by both roles; retain the rank axis
        // through readout instead of slicing and concatenating every option.
        let tokens = if width == 0 { Tensor::<3, Int>::zeros([owners, 0, 2], &device) } else {
            Tensor::cat(coordinates.into_iter().map(|coordinate|
                coordinate.clone().mask_fill(coordinate.lower_elem(0), 0).unsqueeze_dim::<3>(2)).collect(), 2)
        };
        let tokens = [tokens.clone(), tokens];
        let weights = supplied.role_log_factors.each_ref().map(|value| if width == 0 {
            Tensor::zeros([owners, 0], &device)
        } else { value.clone().reshape([owners, width]) });
        let mut suffix = [zero(), zero()];
        let mut option_backward: [LogValue<3>; 2] = std::array::from_fn(|_| LogValue::from_tensor(Tensor::zeros([owners, 0, states], &device)));
        let mut blocks = [absent(), absent()];
        for role in (0..2).rev() {
            let start = 1 + role * 2;
            if role == 0 {
                suffix[role] = message_step_split(blocks[1].clone(), zero(), call.transitions[2].clone(),
                    call.transition_normalizers[2].clone(), true);
            }
            if width > 0 {
                let suffix = suffix[role].clone().reshape([owners, 1, states]);
                let suffix = LogValue::new(suffix.high.expand([owners, width, states]), suffix.low.expand([owners, width, states]));
                let message = selected[role][0].clone() + indexed_message_step_split(suffix, selected[role][1].clone(),
                    owner.clone(), call.transitions[start].clone().reshape([owners, states, states]),
                    call.transition_normalizers[start].clone().reshape([owners, states, 1]))
                    + weights[role].clone().reshape([owners, width, 1]);
                blocks[role] = crate::circuit_event_reduce::axis(message.clone(), 1).reshape([batch, queries, states]);
                option_backward[role] = message;
            }
        }
        let positive_backward = message_step_split(blocks[0].clone(), zero(), call.transitions[0].clone(),
            call.transition_normalizers[0].clone(), true);
        let [empty_relation, positive_relation] = Self::relation_emissions(call,supplied.no_relation, evidence, emissions,&offsets[0]);
        let message = log_add(empty_relation.clone() + empty_backward[0].clone(),
            positive_relation.clone() + positive_backward.clone());
        let [[subject_start, subject_end], [object_start, object_end]] = selected;
        SpanMessages { start: [subject_start, object_start], end: [subject_end, object_end], tokens, weights,
            suffix, option_backward, positive_backward,
            relation: [empty_relation, positive_relation], message }
    }

    pub fn prepared(&self, evidence: &CircuitEvidence) -> PreparedSharedRoot {
        let _phase=dre_core::profile::phase("circuit.prepare",||self.call.initial.device());
        let evidence = self.call.evidence(evidence);
        let (batch, queries, states) = self.call.shape();
        let branches = self.document_logits.dims()[2];
        if batch * queries == 0 {
            let device = self.call.initial.device();
            let empty = LogValue::from_tensor(Tensor::zeros([batch, queries, states], &device));
            let local = SharedLocal { evidence,
                emissions: std::array::from_fn(|_| empty.clone()), backward: std::array::from_fn(|_| empty.clone()) };
            return PreparedSharedRoot { root: self.clone(), empty: local.clone(), local, relation: None,
                rho: LogValue::from_tensor(Tensor::zeros([batch, queries, branches, states], &device)),
                slot_mass: LogValue::from_tensor(Tensor::zeros([batch, queries, branches], &device)),
                root_scores: LogValue::from_tensor(Tensor::zeros([batch, self.documents, branches], &device)),
                partition:LogValue::from_tensor(Tensor::full([batch,self.documents,1],(branches as f32).ln(),&device)),
                root_prior:LogValue::from_tensor(self.document_logits.clone()).normalized(2),
                cavity: LogValue::from_tensor(Tensor::zeros([batch, queries, branches], &device)),
                offsets: LogValue::from_tensor(Tensor::zeros([batch, self.documents, 1], &device)),
                conditioning_offsets: std::array::from_fn(|_| Tensor::zeros([batch, queries, 1], &device)),
                spans: None, branch_readout: std::sync::OnceLock::new(), tensor_events: std::sync::OnceLock::new(), count: None };
        }
        let (emissions, offsets) = self.call.scaled_emissions_using(&evidence, false);
        let backward = self.call.backward_messages_using(&emissions, false);
        let local = SharedLocal { evidence, emissions, backward };
        let empty = if self.empty_call.is_some() { Self::empty_messages(self.empty_call.as_ref().unwrap(),&local.evidence,&offsets) } else { local.clone() };
        let rho = (self.call.initial.clone().reshape([batch, queries, 1, states])
            + self.delta.clone()).normalized(3);
        let spans = self.supplied.as_ref().map(|s| Self::span_messages(&self.call,s.inputs(),&local.evidence,&local.emissions,&empty.backward,&offsets));
        // Canonical EMPTY is semantic; a separate endpoint-weight copy is optional.
        let relation = if spans.is_none() && self.no_relation.is_some() {
            Some(Self::relation_emissions(&self.call,self.no_relation.unwrap(),&local.evidence,&local.emissions,&offsets[0]))
        } else { None };
        self.finish_preparation(local,empty,offsets,rho,spans,relation)
    }

    /// Reuse only endpoint/initial-state work from a relation-only fork of this
    /// same step. All relation emissions, slot masses and document cavities are
    /// rebuilt; own decisions never see the supervised relation likelihood.
    pub(crate) fn prepared_relation_fork(&self,shared:&PreparedSharedRoot)->PreparedSharedRoot {
        let _phase=dre_core::profile::phase("circuit.prepare_relation",||self.call.initial.device());
        assert_eq!(self.shape(),shared.root.shape());
        assert_eq!(self.document_logits.dims(),shared.root.document_logits.dims());
        assert_eq!(self.supplied.is_some(),shared.spans.is_some());
        if self.shape().0*self.shape().1==0 {return self.prepared(&shared.local.evidence);}
        let mut local=shared.local.clone();let mut empty=shared.empty.clone();
        let mut offsets=shared.conditioning_offsets.clone();
        let (relation_emission,relation_offset)=self.call.scaled_emission_using(0,&local.evidence,false);
        local.emissions[0]=relation_emission.clone();empty.emissions[0]=relation_emission;offsets[0]=relation_offset;
        let spans=shared.spans.as_ref().map(|shared| {
            let mut spans=shared.clone();
            spans.relation=Self::relation_emissions(&self.call,self.supplied.as_ref().unwrap().no_relation,
                &local.evidence,&local.emissions,&offsets[0]);
            spans.message=log_add(spans.relation[0].clone()+empty.backward[0].clone(),
                spans.relation[1].clone()+spans.positive_backward.clone());
            spans
        });
        let relation=if spans.is_none()&&self.no_relation.is_some() {
            Some(Self::relation_emissions(&self.call,self.no_relation.unwrap(),&local.evidence,&local.emissions,&offsets[0]))
        }else{None};
        self.finish_preparation(local,empty,offsets,shared.rho.clone(),spans,relation)
    }

    fn finish_preparation(&self,local:SharedLocal,empty:SharedLocal,offsets:[Tensor<3>;CIRCUIT_FIELDS],
        rho:LogValue<4>,spans:Option<SpanMessages>,relation:Option<[LogValue<3>;2]>)->PreparedSharedRoot {
        let (batch,queries,states)=self.shape();let branches=self.document_logits.dims()[2];
        let message = if let Some(spans) = &spans { spans.message.clone() }
            else if let Some(relation) = &relation {
                log_add(relation[0].clone() + empty.backward[0].clone(), relation[1].clone() + local.backward[0].clone())
            } else { local.emissions[0].clone() + local.backward[0].clone() }
            .reshape([batch, queries, 1, states]);
        let slot_mass = (rho.clone() + message).logsumexp(3).reshape([batch, queries, branches]);
        // Count impossible factors separately: subtracting -infinity to form a
        // cavity is undefined, whereas excluding its sole impossible factor is valid.
        let impossible = slot_mass.high.clone().equal_elem(f32::NEG_INFINITY);
        let safe = slot_mass.clone().mask_fill(impossible.clone(), 0.0);
        let total = self.document_sum(safe.clone());
        let counts = self.document_sum(LogValue::from_tensor(impossible.clone().float()));
        let prior = LogValue::from_tensor(self.document_logits.clone()).normalized(2);
        let root_scores = (prior.clone() + total.clone()).mask_fill(counts.high.clone().greater_elem(0.5), f32::NEG_INFINITY);
        let partition=crate::circuit_event_reduce::axis(root_scores.clone(),2);
        let cavity = (self.slot_values(prior.clone() + total) - safe)
            .mask_fill((self.slot_values(counts).value() - impossible.float()).greater_elem(0.5), f32::NEG_INFINITY);
        let mut offset = LogValue::from_tensor(Tensor::zeros([batch, queries, 1], &self.call.initial.device()));
        for field in &offsets { offset = offset + field.clone(); }
        PreparedSharedRoot { root: self.clone(), local, empty, relation, rho, slot_mass, root_scores, partition, root_prior:prior, cavity,
            offsets: self.document_sum(offset), conditioning_offsets: offsets, spans, branch_readout: std::sync::OnceLock::new(),
            tensor_events: std::sync::OnceLock::new(), count: None }
    }

    /// One simultaneous event per supervised slot; all absent/unknown slots are
    /// integrated out. Multiple groups for one owner are ambiguous here and rejected.
    /// Weights belong to the caller's document objective, not inside an event union.
    pub fn joint_event_nll(&self, gold: &JointGoldEvents, evidence: &CircuitEvidence) -> Tensor<2> {
        self.joint_event_nll_with_log_factors(gold, evidence,
            &Tensor::zeros([gold.host_query.len()], &self.call.initial.device()))
    }

    /// Attached conditional-byte/other disjoint event factors, one per canonical
    /// token alternative. Sum disjoint byte alternatives before passing a factor.
    pub fn joint_event_nll_with_log_factors(&self, gold: &JointGoldEvents, evidence: &CircuitEvidence,
        log_factors: &Tensor<1>) -> Tensor<2> {
        self.joint_event_nll_with_log_factors_and_roundoff(gold, evidence, log_factors).0
    }

    /// Document NLL and scalar count of values clamped from [-1e-5,0) to zero.
    /// A larger negative violation is NaN and must follow the nonfinite error path.
    pub fn joint_event_nll_with_log_factors_and_roundoff(&self, gold: &JointGoldEvents,
        evidence: &CircuitEvidence, log_factors: &Tensor<1>) -> (Tensor<2>, Tensor<1, Int>) {
        if gold.groups == 0 {
            return (Tensor::zeros([self.call.shape().0, self.documents], &self.call.initial.device()),
                Tensor::<1, Int>::zeros([1], &self.call.initial.device()));
        }
        self.prepared(evidence).joint_event_nll_with_log_factors_and_roundoff(gold,log_factors)
    }
}

impl PreparedSharedRoot {
    /// Plain-backend view of already computed same-step values. No endpoint
    /// contractions, normalization or document reductions are rerun.
    pub(crate) fn without_autodiff(&self)->Self {
        Self {root:self.root.without_autodiff(),local:self.local.without_autodiff(),empty:self.empty.without_autodiff(),
            relation:self.relation.as_ref().map(|values|values.each_ref().map(|value|value.clone().inner())),
            rho:self.rho.clone().inner(),slot_mass:self.slot_mass.clone().inner(),root_scores:self.root_scores.clone().inner(),
            partition:self.partition.clone().inner(),root_prior:self.root_prior.clone().inner(),cavity:self.cavity.clone().inner(),
            offsets:self.offsets.clone().inner(),conditioning_offsets:self.conditioning_offsets.each_ref().map(|value|value.clone().inner()),
            spans:self.spans.as_ref().map(SpanMessages::without_autodiff),branch_readout:std::sync::OnceLock::new(),
            tensor_events:self.tensor_events.get().map(|bank|std::sync::OnceLock::from(bank.without_autodiff())).unwrap_or_default(),
            count:self.count.as_ref().map(|count|CountBranch {empty:count.empty.clone().inner(),positive:count.positive.clone().inner(),
                empty_cavity:count.empty_cavity.clone().inner()})}
    }

    /// Simultaneous document events against this immutable conditioning set.
    pub fn joint_event_nll(&self,gold:&JointGoldEvents)->Tensor<2> {
        self.joint_event_nll_with_log_factors(gold,&Tensor::zeros([gold.host_query.len()],&self.root.call.initial.device()))
    }

    pub fn joint_event_nll_with_log_factors(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>)->Tensor<2> {
        self.joint_event_nll_with_log_factors_and_roundoff(gold,log_factors).0
    }

    /// Per-event replacement log ratios conditional on each shared document root.
    /// Repeated owners are allowed: these are independent assignment options,
    /// not simultaneous events. Combine at most one selected group per owner.
    /// Together with `root_log_posterior`, their summed log ratios recover the
    /// exact coupled document event objective without rebuilding trial graphs.
    pub fn event_root_log_ratios(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>)->Tensor<2>{
        let (batch,queries,states)=self.root.call.shape();
        let branches=self.root.document_logits.dims()[2];let device=self.root.call.initial.device();
        if gold.groups==0{return Tensor::zeros([0,branches],&device);}
        let owner=int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device);
        let events=self.event_messages(gold,log_factors);
        let mass=crate::circuit_event_reduce::axis(self.rho.clone().reshape([batch*queries,branches,states]).select(0,owner.clone())
            +events.reshape([gold.groups,1,states]),2).reshape([gold.groups,branches]);
        let denominator=self.slot_mass.clone().reshape([batch*queries,branches]).select(0,owner);
        let impossible=denominator.high.clone().equal_elem(f32::NEG_INFINITY);
        (mass.mask_fill(impossible.clone(),0.0)-denominator.mask_fill(impossible.clone(),0.0))
            .value().mask_fill(impossible,f32::NEG_INFINITY)
    }

    /// Evidence-free relation-leaf mass per Codpula state, `[B,Q,S]`: log Σ p0(r | s) over
    /// EMPTY alone (`empty`) or over every positive relation.
    fn base_relation_mass(&self,no_relation:usize,empty:bool)->LogValue<3> {
        let leaf=&self.root.call.leaves[0];let [batch,queries,classes]=leaf.log_potential.dims();
        let is_empty=leaf.coordinates.clone().expand([batch,queries,classes]).equal_elem(no_relation as i64);
        let excluded=if empty {is_empty.bool_not()} else {is_empty};
        let mask=Tensor::zeros([batch,queries,classes],&leaf.log_potential.device()).mask_fill(excluded,f32::NEG_INFINITY);
        LogValue::from_tensor(Leaf {evidence_log_weights:None,..leaf.clone()}.weigh(mask).log_total_mass)
    }
    fn count_no_relation(&self)->usize {
        self.root.no_relation.or_else(||self.root.supplied.as_ref().map(|s|s.no_relation)).expect("the count node needs the EMPTY relation")
    }
    /// Evidence-free positive mass on the slot's legal inventory per Codpula state, `[B,Q,S]`:
    /// log Σ_{x≠EMPTY legal} p0(x | s). Without a supplied inventory every endpoint chain is legal
    /// and this is the positive relation mass. With one, the endpoint chain is restricted to the
    /// supplied spans, so dividing by it normalises each positive leaf on its legal inventory
    /// before evidence: a materialised slot at H then has factor one, as an unmaterialised slot
    /// does, and a slot with no legal positive assignment has mass zero.
    fn base_positive_mass(&self)->LogValue<3> {
        let relation=self.base_relation_mass(self.count_no_relation(),false);
        let Some(supplied)=&self.root.supplied else {return relation;};
        let call=self.root.call.without_evidence();
        let (batch,queries,_)=call.shape();let device=call.initial.device();
        let free=CircuitEvidence {values:Tensor::<3,Int>::zeros([batch,queries,CIRCUIT_FIELDS],&device),
            known:boolean(vec![false;batch*queries*CIRCUIT_FIELDS],[batch,queries,CIRCUIT_FIELDS],&device)};
        let offsets=std::array::from_fn(|_|Tensor::zeros([batch,queries,1],&device));
        let spans=SharedRootCircuit::span_messages(&call,supplied.base_inputs(),&free,&self.local.emissions,&self.empty.backward,&offsets);
        relation+spans.positive_backward
    }
    /// log π(z) per document, `[B,D,Z]` (normalised document-root logits).
    pub fn root_log_prior(&self)->Tensor<3> { self.root_prior.clone().value() }

    /// Per slot and root, `[B,Q,Z]`: the positive and the EMPTY branch's scaled masses with evidence.
    fn count_branch_masses(&self)->(LogValue<3>,LogValue<3>) {
        let (batch,queries,states)=self.root.call.shape();let branches=self.root.document_logits.dims()[2];
        let relation=self.split_relation_messages(self.count_no_relation());
        let positive_backward=self.spans.as_ref().map_or_else(||self.local.backward[0].clone(),|s|s.positive_backward.clone());
        let mass=|message:LogValue<3>|(self.rho.clone()+message.reshape([batch,queries,1,states])).logsumexp(3)
            .reshape([batch,queries,branches]);
        (mass(relation[1].clone()+positive_backward),mass(relation[0].clone()+self.empty.backward[0].clone()))
    }

    /// H049 count-node inputs (design §23) per slot and root, `[B,Q,Z]` each, on the slot's
    /// common scale: `positive` = log Σ_{x≠EMPTY} p(x | z, R≠EMPTY) L(x), the chain conditioned
    /// on a positive relation, and `empty` = log of the EMPTY branch's evidence given z and
    /// R = EMPTY. Both stay attached to the neural graph.
    pub fn count_slot_masses(&self)->(Tensor<3>,Tensor<3>) {
        let (batch,queries,states)=self.root.call.shape();let branches=self.root.document_logits.dims()[2];
        let no_relation=self.count_no_relation();
        let (positive,empty)=self.count_branch_masses();
        let mass=|message:LogValue<3>|(self.rho.clone()+message.reshape([batch,queries,1,states])).logsumexp(3)
            .reshape([batch,queries,branches]);
        (log_ratio(positive,mass(self.base_positive_mass())),
            log_ratio(empty,mass(self.base_relation_mass(no_relation,true))))
    }

    /// H049 count view of this preparation (design §23), for readouts only: slot i is positive
    /// with root z with log probability `positive_roots` = log P(z, C > i | s) and EMPTY with
    /// `empty_roots` = log P(z, C ≤ i | s), both `[B,Q,Z]` from the count node; `document_roots`
    /// `[B,D,Z]` is the count node's root marginal. Every event, marginal and root draw of the
    /// view uses these weights; nothing is attached.
    pub fn with_count(&self,positive_roots:Tensor<3>,empty_roots:Tensor<3>,document_roots:Tensor<3>)->Self {
        let plain=self.without_autodiff();
        let (batch,queries,_)=plain.root.call.shape();
        let (positive_mass,empty_mass)=plain.count_branch_masses();
        let cavity=|roots:Tensor<3>,mass:LogValue<3>|LogValue::from_tensor(log_ratio(LogValue::from_tensor(roots),mass));
        let total=|roots:&Tensor<3>|LogValue::from_tensor(roots.clone()).logsumexp(2).reshape([batch,queries,1]);
        let count=CountBranch {empty:total(&empty_roots),positive:total(&positive_roots),empty_cavity:cavity(empty_roots,empty_mass)};
        let device=plain.root.call.initial.device();
        Self {cavity:cavity(positive_roots,positive_mass),root_scores:LogValue::from_tensor(document_roots),
            partition:LogValue::from_tensor(Tensor::zeros([batch,plain.root.documents,1],&device)),
            branch_readout:std::sync::OnceLock::new(),tensor_events:std::sync::OnceLock::new(),count:Some(count),..plain}
    }
    /// log P(slot EMPTY) and log P(slot positive) from the count view, `[B,Q,1]` each.
    fn count_branch_weights(&self)->Option<(LogValue<3>,LogValue<3>)> {
        self.count.as_ref().map(|count|(count.empty.clone(),count.positive.clone()))
    }

    /// Per-group, per-root positive event mass divided by the owner's evidence-free positive
    /// mass, `[groups,Z]`: the count node's prefix factor for a matched gold slot. Alternatives are
    /// contracted in tiles of at most `row_limit` rows; every row is contracted on its own, so the
    /// tile only bounds transient memory and the number of kernel launches.
    pub fn count_event_factors(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>,row_limit:usize)->Tensor<2> {
        let (batch,queries,states)=self.root.call.shape();
        let branches=self.root.document_logits.dims()[2];let device=self.root.call.initial.device();
        if gold.groups==0{return Tensor::zeros([0,branches],&device);}
        let owner=int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device);
        let rho=self.rho.clone().reshape([batch*queries,branches,states]).select(0,owner.clone());
        let events=self.event_messages_tiled(gold,log_factors,row_limit);
        let mass=crate::circuit_event_reduce::axis(rho.clone()+events.reshape([gold.groups,1,states]),2).reshape([gold.groups,branches]);
        let base=self.base_positive_mass().reshape([batch*queries,states]).select(0,owner);
        let normalizer=crate::circuit_event_reduce::axis(rho+base.reshape([gold.groups,1,states]),2).reshape([gold.groups,branches]);
        log_ratio(mass,normalizer)
    }

    /// Document NLL reusing local messages, root normalization and cavities.
    pub fn joint_event_nll_with_log_factors_and_roundoff(&self,gold:&JointGoldEvents,
        log_factors:&Tensor<1>)->(Tensor<2>,Tensor<1,Int>) {
        let (value,count,_)=self.joint_event_nll_with_log_factors_and_roundoff_mask(gold,log_factors);(value,count)
    }
    fn joint_event_nll_with_log_factors_and_roundoff_mask(&self,gold:&JointGoldEvents,
        log_factors:&Tensor<1>)->(Tensor<2>,Tensor<1,Int>,Tensor<2,Bool>) {
        let _phase=dre_core::profile::phase("circuit.event_partition",||self.root.call.initial.device());
        let root=&self.root;
        let (batch,_,_)=root.call.shape();
        let device=root.call.initial.device();
        if gold.groups==0 {
            return (Tensor::zeros([batch,root.documents],&device),Tensor::<1,Int>::zeros([1],&device),
                boolean(vec![false;batch*root.documents],[batch,root.documents],&device));
        }
        let events=self.event_messages(gold,log_factors);
        let numerator=crate::circuit_event_reduce::axis(self.event_root_scores(gold,events),2);
        let denominator=self.partition.clone();
        let undefined=denominator.high.clone().is_finite().bool_not();
        let nll=(denominator.mask_fill(undefined.clone(),0.0)-numerator.mask_fill(undefined.clone(),0.0))
            .value().mask_fill(undefined,f32::INFINITY);
        nll_roundoff_with_mask(nll.mask_fill(root.document_present.clone().bool_not(),0.0).reshape([batch,root.documents]))
    }

    fn event_root_scores(&self,gold:&JointGoldEvents,events:LogValue<2>)->LogValue<3> {
        let root=&self.root;
        let (batch,queries,states)=root.call.shape();
        let branches=root.document_logits.dims()[2];
        let device=root.call.initial.device();
        let mut owners=std::collections::HashSet::new();
        for &owner in gold.host_owner.iter(){assert!(owners.insert(owner),"one gold event group per slot");}
        let owner=int(gold.host_owner.iter().map(|&q|q as i32).collect(),[gold.groups],&device);
        let event_mass=crate::circuit_event_reduce::axis(self.rho.clone().reshape([batch*queries,branches,states]).select(0,owner.clone())
            +events.reshape([gold.groups,1,states]),2).reshape([gold.groups,branches]);
        let replace=|part:Tensor<3>,event:Tensor<2>|part.reshape([batch*queries,branches])
            .select_assign(0,owner.clone(),event,IndexingUpdateOp::Assign).reshape([batch,queries,branches]);
        let slots=LogValue::new(replace(self.slot_mass.high.clone(),event_mass.high),
            replace(self.slot_mass.low.clone(),event_mass.low));
        let impossible=slots.high.clone().equal_elem(f32::NEG_INFINITY);
        let counts=root.document_sum(LogValue::from_tensor(impossible.clone().float()));
        (self.root_prior.clone()+root.document_sum(slots.mask_fill(impossible,0.0)))
            .mask_fill(counts.high.greater_elem(0.5),f32::NEG_INFINITY)
    }

    /// Raw weighted evidence mass. Absent document cells have identity mass.
    pub fn log_evidence(&self) -> Tensor<2> {
        let _phase=dre_core::profile::phase("circuit.partition",||self.root.call.initial.device());
        let [batch, documents, _] = self.root.document_logits.dims();
        (self.partition.clone() + self.offsets.clone()).value()
            .mask_fill(self.root.document_present.clone().bool_not(), 0.0).reshape([batch, documents])
    }

    /// Absent documents have no posterior, represented by all -infinity.
    pub fn root_log_posterior(&self) -> Tensor<3> {
        let dims = self.root_scores.dims();
        let absent=self.partition.high.clone().equal_elem(f32::NEG_INFINITY);
        (self.root_scores.clone().mask_fill(absent.clone().expand(dims),0.0)
            -self.partition.clone().mask_fill(absent.clone(),0.0)).mask_fill(absent.expand(dims),f32::NEG_INFINITY).value()
            .mask_fill(self.root.document_present.clone().bool_not().expand(dims), f32::NEG_INFINITY)
    }

    fn effective_call(&self) -> CircuitCall {
        let (batch, queries, states) = self.root.call.shape();
        let branches = self.root.document_logits.dims()[2];
        let cavity = self.cavity.clone().reshape([batch, queries, branches, 1]);
        let mut call = self.root.call.clone();
        call.initial = (self.rho.clone() + cavity).logsumexp(2).reshape([batch, queries, states]).normalized(2);
        call
    }
    /// Exact relation marginal using the shared-root cavity and cached backward
    /// messages, without constructing any endpoint marginal or forward chain.
    pub fn conditional_relation_log_marginal(&self)->Tensor<3> {
        if let Some(readout)=self.branch_readout.get() {return readout.relation.clone();}
        let (batch,queries,_)=self.root.call.shape();
        let classes=self.root.call.leaves[0].log_potential.dims()[2];
        if batch*queries==0 {return Tensor::zeros([batch,queries,classes],&self.root.call.initial.device());}
        let call=self.effective_call();
        let evidence=&self.local.evidence;
        let branch=self.spans.as_ref().map(|spans|&spans.relation).or(self.relation.as_ref());
        let (mut relation,undefined)=if let Some(branch)=branch {
            let nr=self.root.no_relation.or_else(||self.root.supplied.as_ref().map(|supplied|supplied.no_relation))
                .expect("branch relation readout declares EMPTY");
            let positive_backward=self.spans.as_ref().map_or_else(||self.local.backward[0].clone(),
                |spans|spans.positive_backward.clone());
            let empty_mass=(call.initial.clone()+branch[0].clone()+self.empty.backward[0].clone()).logsumexp(2);
            let positive_mass=(call.initial.clone()+branch[1].clone()+positive_backward.clone()).logsumexp(2);
            let total=log_add(empty_mass.clone(),positive_mass.clone());
            let undefined=total.high.clone().is_finite().bool_not();
            let total=total.mask_fill(undefined.clone(),0.0);
            let (empty_weight,positive_weight)=match self.count_branch_weights() {
                Some(weights)=>weights,None=>(empty_mass-total.clone(),positive_mass-total),
            };
            let nr_mask=call.leaves[0].coordinates.clone().expand([batch,queries,classes]).equal_elem(nr as i64);
            let positive_relation=LogValue::from_tensor(call.marginal_using(0,
                call.initial.clone()+positive_backward,false).mask_fill(nr_mask.clone(),f32::NEG_INFINITY))
                .normalized(2)+positive_weight;
            (positive_relation.value().mask_where(nr_mask,empty_weight.value().expand([batch,queries,classes])),undefined)
        } else {
            let weights=call.initial.clone()+self.local.backward[0].clone();
            let mass=(weights.clone()+self.local.emissions[0].clone()).logsumexp(2);
            (call.marginal_using(0,weights,false),mass.high.is_finite().bool_not())
        };
        let dims=relation.dims();
        let known=evidence.known.clone().slice([0..batch,0..queries,0..1]).expand(dims);
        let value=evidence.values.clone().slice([0..batch,0..queries,0..1]).expand(dims);
        let unequal=call.leaves[0].coordinates.clone().expand(dims).equal(value).bool_not();
        let fixed=Tensor::zeros(dims,&call.initial.device()).mask_fill(unequal,f32::NEG_INFINITY);
        relation=relation.mask_where(known,fixed);
        relation.mask_fill(undefined.bool_or(call.missing).expand(dims),f32::NEG_INFINITY)
    }


    /// Leave-one-slot root messages supply the initial local mixture; all local
    /// backward tables are reused. Self-exclusion concerns hard field evidence.
    pub fn conditional_log_marginals(&self, exclude_own_field: bool) -> (Tensor<3>, [Tensor<3>; 4]) {
        let _phase=dre_core::profile::phase("circuit.marginals",||self.root.call.initial.device());
        if self.root.call.shape().0 * self.root.call.shape().1 == 0 {
            return self.root.call.prepared(&self.local.evidence).conditional_log_marginals(exclude_own_field);
        }
        if self.spans.is_some() || self.relation.is_some() {
            if !exclude_own_field { return self.branch_readout().combined(); }
            let fields: [Tensor<3>; CIRCUIT_FIELDS] = std::array::from_fn(|field| {
                let (relation, endpoints) = self.branch_marginals(Some(field)).combined();
                if field == 0 { relation } else { endpoints[field - 1].clone() }
            });
            let [relation, ss, se, os, oe] = fields;
            return (relation, [ss, se, os, oe]);
        }
        let call = self.effective_call();
        let mut forward = Vec::with_capacity(CIRCUIT_FIELDS);
        forward.push(call.initial.clone());
        for edge in 0..4 {
            forward.push(message_step_split(forward[edge].clone(), self.local.emissions[edge].clone(),
                call.transitions[edge].clone(), call.transition_normalizers[edge].clone(), false));
        }
        let log_evidence = (forward[4].clone() + self.local.emissions[4].clone()).logsumexp(2);
        PreparedCircuit { call: &call, evidence: self.local.evidence.clone(),
            emissions: self.local.emissions.clone(), forward: forward.try_into().unwrap(),
            backward: self.local.backward.clone(), log_evidence, detached: false }
            .conditional_log_marginals(exclude_own_field)
    }

    fn local_branch_readout(call: &CircuitCall, local: &SharedLocal, relation: LogValue<3>)
        -> (LogValue<3>, [Tensor<3>; 4]) {
        let mut emissions = local.emissions.clone();
        emissions[0] = relation.clone();
        let mut forward = vec![call.initial.clone()];
        for edge in 0..4 {
            forward.push(message_step_split(forward[edge].clone(), emissions[edge].clone(),
                call.transitions[edge].clone(), call.transition_normalizers[edge].clone(), false));
        }
        let mass = (call.initial.clone() + relation + local.backward[0].clone()).logsumexp(2);
        let fields = PreparedCircuit { call, evidence: local.evidence.clone(), emissions,
            forward: forward.try_into().unwrap(), backward: local.backward.clone(),
            log_evidence: mass.clone(), detached: false }.conditional_log_marginals(false).1;
        (mass, fields)
    }

    fn branch_readout(&self) -> &BranchReadout {
        self.branch_readout.get_or_init(|| {
            let (batch, queries, _) = self.root.call.shape();
            if batch * queries == 0 {
                let fields = || std::array::from_fn(|field| Tensor::zeros(self.root.call.leaves[field + 1].log_potential.dims(),
                    &self.root.call.initial.device()));
                return BranchReadout { relation: Tensor::zeros(self.root.call.leaves[0].log_potential.dims(), &self.root.call.initial.device()),
                    positive: fields(), empty: fields(), supplied_spans: self.root.supplied.as_ref().map(|s|
                        std::array::from_fn(|_| Tensor::zeros([batch, queries, s.role_log_factors[0].dims()[2]], &self.root.call.initial.device()))) };
            }
            self.branch_marginals(None)
        })
    }

    /// Joint branch/token log masses, not separately normalized branch marginals.
    /// The NO_RELATION ID must have been declared by weighting or supplied spans.
    pub fn conditional_branch_token_log_marginals(&self) -> ([Tensor<3>; 4], [Tensor<3>; 4]) {
        let readout = self.branch_readout();
        (readout.positive.clone(), readout.empty.clone())
    }

    /// Exact positive-branch role-span log masses, including attached byte factors.
    /// Padded inventory entries have no mass; proposed mode returns None.
    pub fn supplied_positive_span_log_marginals(&self) -> Option<[Tensor<3>; 2]> {
        if self.root.supplied.is_none() { return None; }
        self.branch_readout().supplied_spans.clone()
    }

    fn branch_marginals(&self, exclude: Option<usize>) -> BranchReadout {
        let mut call = self.effective_call();
        let (batch, queries, states) = call.shape();
        let mut empty_call = self.root.empty_call.as_ref().unwrap_or(&call).clone();
        empty_call.initial = call.initial.clone();
        let mut evidence = self.local.evidence.clone();
        if let Some(field) = exclude {
            let channels = int((0..CIRCUIT_FIELDS).map(|f| f as i32).collect(), [1, 1, CIRCUIT_FIELDS], &call.initial.device());
            evidence.known = evidence.known.bool_and(channels.equal_elem(field as i64).bool_not()
                .expand([batch, queries, CIRCUIT_FIELDS]));
            call = call.with_gradient_evidence(&evidence);
            empty_call = empty_call.with_gradient_evidence(&evidence);
        }
        let (local, empty, offsets) = if exclude.is_some() {
            let (emissions, offsets) = call.scaled_emissions_using(&evidence, false);
            let backward = call.backward_messages_using(&emissions, false);
            let local = SharedLocal { evidence: evidence.clone(), emissions, backward };
            let empty = if self.root.empty_call.is_some() { SharedRootCircuit::empty_messages(&empty_call,&evidence,&offsets) } else { local.clone() };
            (local, empty,Some(offsets))
        } else { (self.local.clone(), self.empty.clone(),None) };
        let rebuilt_spans;
        let spans = if exclude.is_some() {
            rebuilt_spans = self.root.supplied.as_ref().map(|s|
                SharedRootCircuit::span_messages(&call,s.inputs(),&evidence,&local.emissions,&empty.backward,offsets.as_ref().unwrap()));
            rebuilt_spans.as_ref()
        } else { self.spans.as_ref() };
        let nr = self.root.no_relation.or_else(|| self.root.supplied.as_ref().map(|s| s.no_relation)).unwrap();
        let relation_emissions = if let Some(spans) = spans { spans.relation.clone() }
            else if exclude.is_some() { SharedRootCircuit::relation_emissions(&call,nr,&evidence,&local.emissions,&offsets.as_ref().unwrap()[0]) }
            else { self.relation.clone().unwrap_or_else(|| {
                let offsets=call.conditioning_offsets(&evidence);
                SharedRootCircuit::relation_emissions(&call,nr,&evidence,&local.emissions,&offsets[0])
            }) };
        let positive_backward = spans.map_or_else(|| local.backward[0].clone(), |s| s.positive_backward.clone());
        let (empty_mass, empty_readout) = Self::local_branch_readout(&empty_call, &empty, relation_emissions[0].clone());
        let positive_mass = (call.initial.clone() + relation_emissions[1].clone() + positive_backward.clone()).logsumexp(2);
        let total = log_add(empty_mass.clone(), positive_mass.clone());
        let undefined = total.high.clone().is_finite().bool_not();
        let total = total.mask_fill(undefined.clone(), 0.0);
        // The count view replaces the product-root branch split by P(C <= i) and P(C > i).
        let (empty_weight, positive_weight, span_offset) = match self.count_branch_weights() {
            Some((empty, positive)) => (empty, positive.clone(), positive_mass.clone() - positive),
            None => (empty_mass - total.clone(), positive_mass - total.clone(), total.clone()),
        };
        let classes = call.leaves[0].log_potential.dims()[2];
        let nr_mask = call.leaves[0].coordinates.clone().expand([batch, queries, classes]).equal_elem(nr as i64);
        let positive_relation = LogValue::from_tensor(call.marginal_using(0,
            call.initial.clone() + positive_backward, false).mask_fill(nr_mask.clone(), f32::NEG_INFINITY))
            .normalized(2) + positive_weight.clone();
        let mut relation = positive_relation.value().mask_where(nr_mask, empty_weight.value().expand([batch, queries, classes]));
        let known = evidence.known.clone().slice([0..batch, 0..queries, 0..1]).expand([batch, queries, classes]);
        let value = evidence.values.clone().slice([0..batch, 0..queries, 0..1]).expand([batch, queries, classes]);
        let unequal = call.leaves[0].coordinates.clone().expand([batch, queries, classes]).equal(value).bool_not();
        let fixed = Tensor::zeros([batch, queries, classes], &call.initial.device()).mask_fill(unequal, f32::NEG_INFINITY);
        relation = relation.mask_where(known, fixed);
        let mut endpoint = Vec::with_capacity(4);
        let mut span_readout = Vec::with_capacity(2);
        if let Some(spans) = spans {
            let zero = || LogValue::from_tensor(Tensor::zeros([batch, queries, states], &call.initial.device()));
            // Both roles share inventory coordinates. Reuse one sparse grouping
            // per side; padded ranks join token zero but retain -infinity mass.
            let choices = spans.start[0].dims()[1];
            let owners = batch * queries;
            let endpoint_groups: [_; 2] = std::array::from_fn(|side| {
                let width = call.leaves[1 + side].log_potential.dims()[2];
                let mut groups = Vec::with_capacity(owners * choices);
                for row in 0..batch { for query in 0..queries { for rank in 0..choices {
                    let coordinate = call.query_documents[row][query]
                        .and_then(|doc| self.root.supplied.as_ref().unwrap().spans[row][doc].get(rank))
                        .map_or(0, |span| span[side]);
                    groups.push(i32::try_from((row * queries + query) * width + coordinate)
                        .expect("endpoint group fits i32"));
                }}}
                let (indices, offsets) = crate::circuit_event_reduce::host_layout(&groups, owners * width, &call.initial.device());
                (indices, offsets, int(groups, [owners * choices], &call.initial.device()))
            });
            let mut forward = message_step_split(call.initial.clone(), relation_emissions[1].clone(),
                call.transitions[0].clone(), call.transition_normalizers[0].clone(), false);
            for role in 0..2 {
                let start = 1 + role * 2;
                let width=call.leaves[start].log_potential.dims()[2];let owners=batch*queries;
                let choices=spans.start[role].dims()[1];
                let mass=if choices==0 {Tensor::zeros([owners,0],&call.initial.device())}else {
                    (crate::circuit_event_reduce::axis(forward.clone().reshape([owners,1,states])
                        +spans.option_backward[role].clone(),2)-span_offset.clone().reshape([owners,1,1]))
                        .value().reshape([owners,choices])
                };
                span_readout.push(if choices == 0 {
                    Tensor::zeros([batch, queries, 0], &call.initial.device())
                } else { mass.clone().reshape([batch, queries, choices]) });
                for side in 0..2 {
                    let logs = if choices == 0 {
                        Tensor::full([owners, width], f32::NEG_INFINITY, &call.initial.device())
                    } else {
                        let (indices, offsets, groups) = &endpoint_groups[side];
                        crate::circuit_event_reduce::reduce(
                            LogValue::from_tensor(mass.clone().reshape([owners * choices, 1])),
                            indices.clone(), offsets.clone(), groups.clone()).value().reshape([owners, width])
                    };
                    endpoint.push(logs.reshape([batch,queries,width]));
                }
                let end_forward=if choices==0 {
                    LogValue::from_tensor(Tensor::full([batch,queries,states],f32::NEG_INFINITY,&call.initial.device()))
                }else {
                    let left=forward.clone().reshape([owners,1,states]);
                    let left=LogValue::new(left.high.expand([owners,choices,states]),left.low.expand([owners,choices,states]));
                    let next=message_step_split(left,spans.start[role].clone(),
                        call.transitions[start].clone().reshape([owners,1,states,states]),
                        call.transition_normalizers[start].clone().reshape([owners,1,states,1]),false)
                        +spans.end[role].clone()+spans.weights[role].clone().reshape([owners,choices,1]);
                    crate::circuit_event_reduce::axis(next,1).reshape([batch,queries,states])
                };
                if role == 0 {
                    forward = message_step_split(end_forward, zero(), call.transitions[2].clone(), call.transition_normalizers[2].clone(), false);
                }
            }
        } else {
            let (_, positive_readout) = Self::local_branch_readout(&call, &local, relation_emissions[1].clone());
            for field in 0..4 {
                endpoint.push((LogValue::from_tensor(positive_readout[field].clone()) + positive_weight.clone()).value());
            }
        }
        let invalid = undefined.bool_or(call.missing.clone());
        let dims = relation.dims();
        relation = relation.mask_fill(invalid.clone().expand(dims), f32::NEG_INFINITY);
        let endpoints: [Tensor<3>; 4] = endpoint.try_into().ok().unwrap();
        let mask = |value: Tensor<3>| { let dims = value.dims(); value.mask_fill(invalid.clone().expand(dims), f32::NEG_INFINITY) };
        let supplied_spans = if self.root.supplied.is_some() {
            let values: [Tensor<3>; 2] = span_readout.try_into().ok().unwrap();
            Some(values.map(|value| if value.dims()[2] == 0 { value } else { mask(value) }))
        } else { None };
        BranchReadout { relation, positive: endpoints.map(&mask),
            empty: std::array::from_fn(|field| mask((LogValue::from_tensor(empty_readout[field].clone()) + empty_weight.clone()).value())),
            supplied_spans }
    }

    pub fn root_states(&self)->usize {self.root.document_logits.dims()[2]}

    /// One indexed contraction for complete, partial and supplied-span events.
    /// Only live alternative rows enter the kernels; owner banks remain shared.
    fn event_messages(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>)->LogValue<2> {
        self.event_messages_tiled(gold,log_factors,EVENT_TILE_ROWS)
    }

    fn event_messages_tiled(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>,row_limit:usize)->LogValue<2> {
        let _phase=dre_core::profile::phase("circuit.event_messages",||self.root.call.initial.device());
        assert!(row_limit>0);
        let call=&self.root.call;let (batch,queries,states)=call.shape();let owners=batch*queries;
        let device=call.initial.device();let count=gold.host_query.len();
        assert_eq!(log_factors.dims(),[count]);
        if gold.groups==0{return LogValue::from_tensor(Tensor::zeros([0,states],&device));}
        let prepared=call.prepare_events(gold,&self.local.evidence);
        let bank=self.tensor_event_bank();
        let branch=self.spans.as_ref().map(|spans|&spans.relation).or(self.relation.as_ref());
        let nr=self.root.no_relation.or_else(||self.root.supplied.as_ref().map(|supplied|supplied.no_relation));
        // Without supplied spans the positive chain below the relation (fields 1..4) depends only on
        // the row's owner and its endpoint values and known flags: rows that differ in their
        // relation (the same endpoints read under several labels, e.g. one entity pair's candidate
        // facts) share it, so it is contracted once per distinct key and gathered back. An invalid
        // row's output is masked below whatever its suffix is, so the suffix ignores validity.
        let shared_suffix=bank.spans.is_none().then(|| {
            let mut keys=std::collections::HashMap::<(i64,[i64;CIRCUIT_FIELDS-1],[bool;CIRCUIT_FIELDS-1]),i32>::new();
            let (mut representatives,mut inverse)=(Vec::new(),Vec::with_capacity(count));
            for index in 0..count {
                let group=gold.host_group[index] as usize;
                let known:[bool;CIRCUIT_FIELDS-1]=std::array::from_fn(|field|gold.host_known[group*CIRCUIT_FIELDS+field+1]);
                let values=std::array::from_fn(|field|if known[field] {gold.host_values[index*CIRCUIT_FIELDS+field+1]} else {-1});
                let next=representatives.len() as i32;
                inverse.push(*keys.entry((gold.host_query[index],values,known)).or_insert_with(||{representatives.push(index as i32);next}));
            }
            let unique=representatives.len();
            let mut pieces=Vec::with_capacity(unique.div_ceil(row_limit));
            for first in (0..unique).step_by(row_limit) {
                let last=(first+row_limit).min(unique);let n=last-first;
                let rows=int(representatives[first..last].to_vec(),[n],&device);
                let owner=gold.query.clone().select(0,rows.clone());
                let mut suffix=LogValue::from_tensor(Tensor::zeros([n,1,states],&device));
                for field in (1..CIRCUIT_FIELDS).rev() {
                    let unknown=prepared.fields[field].unknown.clone().select(0,rows.clone());
                    let values=prepared.fields[field].value.clone().select(0,rows.clone()).mask_fill(unknown.clone(),-1);
                    let selected=bank.leaves[field].point(owner.clone(),values,bank.known.clone(),bank.values.clone(),field,queries);
                    let local=self.local.emissions[field].clone().reshape([owners,states]).select(0,owner.clone()).reshape([n,1,states]);
                    let emission=selected.mask_where(unknown.reshape([n,1,1]).expand([n,1,states]),local);
                    suffix=indexed_message_step_split(suffix,emission,owner.clone(),bank.transition.clone(),bank.transition_normalizer.clone());
                }
                pieces.push(suffix);
            }
            (LogValue::cat(pieces,0),inverse)
        });
        let mut pieces=Vec::with_capacity(count.div_ceil(row_limit));
        for first in (0..count).step_by(row_limit) {
            let last=(first+row_limit).min(count);let n=last-first;
            // These are immutable event identities already owned by the host
            // specification, not sampled candidates or a probability readback.
            // A known relation removes the opposite branch exactly; partial
            // relation events still retain both complete contractions.
            let (need_positive,need_empty)=if branch.is_some() {
                let mut positive=false;let mut empty=false;
                for index in first..last {
                    let group=gold.host_group[index] as usize;
                    if !gold.host_known[group*CIRCUIT_FIELDS] {positive=true;empty=true;}
                    else if gold.host_values[index*CIRCUIT_FIELDS] as usize==nr.unwrap() {empty=true;}
                    else {positive=true;}
                }
                (positive,empty)
            }else{(true,false)};
            let owner=gold.query.clone().slice([first..last]);
            let zero=||LogValue::from_tensor(Tensor::zeros([n,1,states],&device));
            let absent=||LogValue::from_tensor(Tensor::full([n,1,states],f32::NEG_INFINITY,&device));
            let step=|suffix:LogValue<3>,emission:LogValue<3>|
                indexed_message_step_split(suffix,emission,owner.clone(),bank.transition.clone(),bank.transition_normalizer.clone());
            let emission=|field:usize| {
                let leaf=&bank.leaves[field];
                let unused=prepared.fields[field].unknown.clone().slice([first..last])
                    .bool_or(prepared.invalid.clone().slice([first..last]));
                let values=prepared.fields[field].value.clone().slice([first..last]).mask_fill(unused,-1);
                let selected=leaf.point(owner.clone(),values,bank.known.clone(),bank.values.clone(),field,queries);
                let unknown=prepared.fields[field].unknown.clone().slice([first..last]).reshape([n,1,1]).expand([n,1,states]);
                let local=&self.local.emissions[field];
                selected.mask_where(unknown,local.clone().reshape([owners,states]).select(0,owner.clone()).reshape([n,1,states]))
            };
            let relation=emission(0);
            let positive_backward=if !need_positive {absent()}else if let Some(spans)=&bank.spans {
                let mut block=absent();
                for role in (0..2).rev() {
                    let options=&spans[role];let width=options.start.dims()[1];
                    if width==0 {block=absent();continue;}
                    let suffix=if role==1 {zero()}else{step(block,zero())};
                    let tokens=options.tokens.clone().select(0,owner.clone());
                    let selected=|side:usize| {
                        let field=1+role*2+side;
                        let value=prepared.fields[field].value.clone().slice([first..last]);
                        let known=prepared.fields[field].unknown.clone().slice([first..last]).bool_not();
                        let incompatible=known.bool_and(tokens.clone().slice([0..n,0..width,side..side+1])
                            .reshape([n,width]).not_equal(value));
                        let values=if side==0 {options.start.clone()}else{options.end.clone()};
                        values.select(0,owner.clone()).mask_fill(incompatible.unsqueeze_dim::<3>(2).expand([n,width,states]),f32::NEG_INFINITY)
                    };
                    let suffix=LogValue::new(suffix.high.expand([n,width,states]),suffix.low.expand([n,width,states]));
                    let options=selected(0)+step(suffix,selected(1))
                        +options.factors.clone().select(0,owner.clone()).reshape([n,width,1]);
                    block=crate::circuit_event_reduce::axis(options,1);
                }
                step(block,zero())
            }else {
                let (suffix,inverse)=shared_suffix.as_ref().expect("label-free suffix without supplied spans");
                suffix.clone().select(0,int(inverse[first..last].to_vec(),[n],&device))
            };
            let message=if let Some(branch)=branch {
                let known=prepared.fields[0].unknown.clone().slice([first..last]).bool_not().reshape([n,1,1]).expand([n,1,states]);
                let is_empty=prepared.fields[0].value.clone().slice([first..last]).equal_elem(nr.unwrap() as i64)
                    .reshape([n,1,1]).expand([n,1,states]);
                let active=(1..CIRCUIT_FIELDS).map(|field|prepared.fields[field].unknown.clone().slice([first..last]))
                    .reduce(|left,right|left.bool_and(right)).unwrap().bool_not().reshape([n,1,1]).expand([n,1,states]);
                let positive=if need_positive {
                    branch[1].clone().reshape([owners,states]).select(0,owner.clone()).reshape([n,1,states])
                        .mask_where(known.clone(),relation.clone()).mask_fill(known.clone().bool_and(is_empty.clone()),f32::NEG_INFINITY)
                        +positive_backward
                }else{absent()};
                if !need_empty {positive}else {
                    // An observed endpoint is an active canonical value, even
                    // when it is NONE. EMPTY has only inactive endpoints.
                    let empty=branch[0].clone().reshape([owners,states]).select(0,owner.clone()).reshape([n,1,states])
                        .mask_where(known.clone(),relation)
                        .mask_fill(known.bool_and(is_empty.bool_not()).bool_or(active),f32::NEG_INFINITY)
                        +self.empty.backward[0].clone().reshape([owners,states]).select(0,owner.clone()).reshape([n,1,states]);
                    if need_positive {log_add(empty,positive)}else{empty}
                }
            }else{relation+positive_backward};
            pieces.push((message.reshape([n,states])+log_factors.clone().slice([first..last]).reshape([n,1]))
                .mask_fill(prepared.invalid.clone().slice([first..last]).expand([n,states]),f32::NEG_INFINITY));
        }
        dre_core::profile::phase_counts("circuit.event_workload.indexed",&[
            ("groups",gold.groups as u64),("alternatives",count as u64),("row_limit",row_limit as u64),
            ("tiles",pieces.len() as u64),("scored_rows",count as u64),("states",states as u64)]);
        Self::reduce_event_scores(gold,LogValue::cat(pieces,0))
    }



    fn reduce_event_scores(gold:&JointGoldEvents,scores:LogValue<2>)->LogValue<2> {
        crate::circuit_event_reduce::reduce(scores,gold.alias_indices.clone(),gold.alias_offsets.clone(),gold.group.clone())
    }


    /// Independent candidate-event costs under the joint document posterior.
    /// Multiple groups may name the same slot (e.g. M sampled tuple candidates).
    pub fn event_nll(&self, gold: &JointGoldEvents) -> Tensor<1> {
        self.event_nll_with_log_factors(gold,
            &Tensor::zeros([gold.host_query.len()], &self.root.call.initial.device()))
    }

    pub fn event_nll_with_log_factors(&self, gold: &JointGoldEvents, log_factors: &Tensor<1>) -> Tensor<1> {
        self.event_nll_with_log_factors_and_roundoff(gold, log_factors).0
    }

    /// Candidate NLL and scalar roundoff-clamp count. Values below -1e-5 are
    /// invalid (NaN), never probabilities above one or finite negative losses.
    pub fn event_nll_with_log_factors_and_roundoff(&self, gold: &JointGoldEvents, log_factors: &Tensor<1>)
        -> (Tensor<1>, Tensor<1, Int>) {
        let (value,count,_)=self.event_nll_with_log_factors_and_roundoff_mask(gold,log_factors);(value,count)
    }
    fn event_nll_with_log_factors_and_roundoff_mask(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>)
        ->(Tensor<1>,Tensor<1,Int>,Tensor<1,Bool>) {
        if gold.groups == 0 {
            return (Tensor::zeros([0], &self.root.call.initial.device()),
                Tensor::<1, Int>::zeros([1], &self.root.call.initial.device()),
                boolean(vec![],[0],&self.root.call.initial.device()));
        }
        self.event_nll_from_messages_and_roundoff_mask(gold,self.event_messages(gold,log_factors))
    }

    #[cfg(test)]
    fn event_nll_from_messages(&self,gold:&JointGoldEvents,message:LogValue<2>)->(Tensor<1>,Tensor<1,Int>) {
        let (value,count,_)=self.event_nll_from_messages_and_roundoff_mask(gold,message);(value,count)
    }
    fn event_nll_from_messages_and_roundoff_mask(&self,gold:&JointGoldEvents,message:LogValue<2>)
        ->(Tensor<1>,Tensor<1,Int>,Tensor<1,Bool>) {
        let (batch, queries, states) = self.root.call.shape();
        let branches = self.root.document_logits.dims()[2];
        let owner = int(gold.host_owner.iter().map(|&q| q as i32).collect(), [gold.groups], &self.root.call.initial.device());
        let message=message.reshape([gold.groups,1,states]);
        let rho = self.rho.clone().reshape([batch * queries, branches, states]).select(0, owner.clone());
        let mut cavity = self.cavity.clone().reshape([batch * queries, branches]).select(0, owner.clone());
        if let Some(count) = &self.count {
            // Count view: an EMPTY event's root weight is P(z, C <= i), not the positive branch's.
            let mut empty_group = vec![false; gold.groups];
            for (row, &group) in gold.host_group.iter().enumerate() {
                if gold.host_values[row * CIRCUIT_FIELDS] == self.count_no_relation() as i64 { empty_group[group as usize] = true; }
            }
            let empty_group = boolean(empty_group, [gold.groups, 1], &self.root.call.initial.device()).expand([gold.groups, branches]);
            cavity = cavity.mask_where(empty_group, count.empty_cavity.clone().reshape([batch * queries, branches]).select(0, owner.clone()));
        }
        let root_mass=crate::circuit_event_reduce::axis(rho+message,2).reshape([gold.groups,branches,1]);
        let numerator=crate::circuit_event_reduce::axis(root_mass+cavity.reshape([gold.groups,branches,1]),1).reshape([gold.groups,1]);
        let denominator=self.tensor_event_bank().denominator.clone().select(0,owner);
        let undefined = denominator.high.clone().is_finite().bool_not();
        nll_roundoff_with_mask((denominator.mask_fill(undefined.clone(), 0.0) - numerator.mask_fill(undefined.clone(), 0.0))
            .value().mask_fill(undefined, f32::INFINITY).reshape([gold.groups]))
    }

    fn tensor_event_bank(&self) -> &TensorEventBank {
        self.tensor_events.get_or_init(|| {
            let call = &self.root.call;
            let (batch, queries, states) = call.shape();
            let owners = batch * queries;
            let branches = self.root.document_logits.dims()[2];
            let leaves=|source:&CircuitCall|std::array::from_fn(|field| {
                let leaf=&source.leaves[field];let classes=leaf.log_potential.dims()[2];
                let [rows,positions,_]=leaf.table.log_weights.dims();
                TensorEventLeafBank {
                    potential:leaf.log_potential.clone().reshape([owners*classes]),
                    evidence:leaf.evidence_log_weights.as_ref().map(|value|value.clone().reshape([owners*classes])),
                    table:leaf.table.log_weights.clone().reshape([rows*positions,states]),
                    maximum:leaf.normalizer_maximum.clone().reshape([owners,states]),
                    normalizer:leaf.log_normalizer.clone().reshape([owners,states]),
                    offset:self.conditioning_offsets[field].clone().reshape([owners,1]),
                    classes,rows,positions,
                }
            });
            let spans=self.spans.as_ref().map(|spans|std::array::from_fn(|role| {
                TensorEventSpanBank {start:spans.start[role].clone(),end:spans.end[role].clone(),
                    tokens:spans.tokens[role].clone(),factors:spans.weights[role].clone()}
            }));
            TensorEventBank {
                leaves:leaves(call),empty_leaves:self.root.empty_call.as_ref().map(leaves),spans,
                known: self.local.evidence.known.clone().reshape([owners, CIRCUIT_FIELDS]),
                values: self.local.evidence.values.clone().reshape([owners, CIRCUIT_FIELDS]),
                transition: call.transitions[0].clone().reshape([owners, states, states]),
                transition_normalizer: call.transition_normalizers[0].clone().reshape([owners, states, 1]),
                empty_backward: self.empty.backward[0].clone().reshape([owners, states]),
                rho: self.rho.clone().reshape([owners, branches, states]),
                cavity: self.cavity.clone().reshape([owners, branches]),
                slot_mass:self.slot_mass.clone().reshape([owners,branches]),
                denominator: self.root.slot_values(self.partition.clone()).reshape([owners, 1]),
                empty_cavity: self.count.as_ref().map(|count|count.empty_cavity.clone().reshape([owners, branches])),
            }
        })
    }

    // Planning budget for one role's live alias/state arrays: four FP32
    // compensated values (32 bytes) per alias/state. This is not a measurement
    // or a bound on the complete autodiff tape. Transitions remain owner views.
    pub(crate) fn tensor_event_tile_rows(&self, alias_pairs: usize) -> usize {
        const ROLE_WORKING_BYTES: usize = 64 * 1024 * 1024;
        const BYTES_PER_ALIAS_STATE: usize = 32;
        let states = self.root.call.shape().2;
        let row_bytes = alias_pairs.saturating_mul(states).saturating_mul(BYTES_PER_ALIAS_STATE).max(1);
        (ROLE_WORKING_BYTES / row_bytes).max(1)
    }

    /// Contract exact coherent raw aliases. The K² end-state transition depends
    /// on the end alias and record suffix, never on the selected start alias.
    /// Reuse it before forming pairs. Source/supplied masks and stable pair
    /// summation order are unchanged; no per-tile allocation readbacks occur.
    pub(crate) fn tensor_event_evaluation(&self,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,
        roles:&[TensorEventRole;2],valid:&Tensor<1,Bool>,
        no_relation:usize,retain_log_probs:bool,retain_root_ratios:bool)->(Option<Tensor<1>>,Option<Tensor<2>>) {
        let (probability,ratios,_)=self.tensor_event_evaluation_with_roundoff(owners,relations,roles,valid,no_relation,retain_log_probs,retain_root_ratios);
        (probability,ratios)
    }
    pub(crate) fn tensor_event_evaluation_with_roundoff(&self,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,
        roles:&[TensorEventRole;2],valid:&Tensor<1,Bool>,no_relation:usize,retain_log_probs:bool,retain_root_ratios:bool)
        ->(Option<Tensor<1>>,Option<Tensor<2>>,Option<Tensor<1,Bool>>) {
        let call=&self.root.call;
        let (_,queries,states)=call.shape();
        let count=owners.dims()[0];let device=call.initial.device();
        assert_eq!(relations.dims(),[count]);assert_eq!(valid.dims(),[count]);
        if count==0{return (retain_log_probs.then(||Tensor::zeros([0],&device)),
            retain_root_ratios.then(||Tensor::zeros([0,self.root_states()],&device)),
            retain_log_probs.then(||boolean(vec![],[0],&device)));}
        let bank=self.tensor_event_bank();
        let step=|suffix:LogValue<3>,value:LogValue<3>|
            indexed_message_step_split(suffix,value,owners.clone(),bank.transition.clone(),bank.transition_normalizer.clone());
        let zero=||LogValue::from_tensor(Tensor::zeros([count,1,states],&device));
        let relation=bank.leaves[0].point(owners.clone(),relations.clone().reshape([count,1]),
            bank.known.clone(),bank.values.clone(),0,queries);
        let aliases=roles[0].tokens.dims()[1];
        assert!(aliases>0);
        let pairs=aliases.checked_mul(aliases).expect("source alias pair count fits usize");
        let alias_width=(self.tensor_event_tile_rows(1)/count).max(1);
        let mut block=zero();
        for role in (0..2).rev(){
            let options=&roles[role];
            assert_eq!(options.tokens.dims(),[count,aliases,2]);
            assert_eq!(options.log_factors.dims(),[count,pairs]);
            assert_eq!(options.supported.dims(),[count,pairs]);
            let endpoint=|side:usize|options.tokens.clone()
                .slice([0..count,0..aliases,side..side+1]).reshape([count,aliases]);
            let start=bank.leaves[1+role*2].point(owners.clone(),endpoint(0),
                bank.known.clone(),bank.values.clone(),1+role*2,queries);
            let end=bank.leaves[2+role*2].point(owners.clone(),endpoint(1),
                bank.known.clone(),bank.values.clone(),2+role*2,queries);
            let end_live=options.supported.clone().reshape([count,aliases,aliases]).int()
                .sum_dim(1).greater_elem(0).reshape([count,aliases,1]).expand([count,aliases,states]);
            let end=end.mask_fill(end_live.bool_not(),f32::NEG_INFINITY);
            let suffix=if role==1{zero()}else{step(block,zero())};
            let suffix=LogValue::new(suffix.high.expand([count,aliases,states]),
                suffix.low.expand([count,aliases,states]));
            // The only K² alias operation has width A, not A².
            let end=step(suffix,end);
            let mut total=LogValue::from_tensor(Tensor::full([count,1,states],f32::NEG_INFINITY,&device));
            for first in (0..pairs).step_by(alias_width){
                let last=(first+alias_width).min(pairs);let width=last-first;
                let pair=Tensor::<1,Int>::arange(first as i64..last as i64,&device);
                let starts=pair.clone()/aliases as i64;let ends=pair%aliases as i64;
                let start=LogValue::new(start.high.clone().select(1,starts.clone()),start.low.clone().select(1,starts));
                let end=LogValue::new(end.high.clone().select(1,ends.clone()),end.low.clone().select(1,ends));
                // Match the original addition and stable pair reduction order.
                let option=crate::circuit_event_reduce::axis(start+end
                    +options.log_factors.clone().slice([0..count,first..last]).reshape([count,width,1]),1);
                total=log_add(total,option);
            }
            block=total;
        }
        let positive=relation.clone()+step(block,zero());
        let active=bank.known.clone().select(0,owners.clone()).slice([0..count,1..CIRCUIT_FIELDS])
            .int().sum_dim(1).greater_elem(0).reshape([count,1,1]).expand([count,1,states]);
        let empty = (relation + bank.empty_backward.clone().select(0,owners.clone()).reshape([count,1,states]))
            .mask_fill(active,f32::NEG_INFINITY);
        let message = positive.mask_where(relations.clone().equal_elem(no_relation as i64)
            .reshape([count, 1, 1]).expand([count, 1, states]), empty);
        let branches = self.root.document_logits.dims()[2];
        let rho = bank.rho.clone().select(0, owners.clone());
        let root_mass=crate::circuit_event_reduce::axis(rho+message,2).reshape([count,branches]);
        let root_log_ratios=retain_root_ratios.then(|| {
            let slot_mass=bank.slot_mass.clone().select(0,owners.clone());
            let impossible=slot_mass.high.clone().equal_elem(f32::NEG_INFINITY);
            (root_mass.clone().mask_fill(impossible.clone(),0.0)-slot_mass.mask_fill(impossible.clone(),0.0))
                .value().mask_fill(impossible,f32::NEG_INFINITY)
                .mask_fill(valid.clone().bool_not().reshape([count,1]).expand([count,branches]),f32::NEG_INFINITY)
        });
        let mut roundoff=None;
        let log_probs=retain_log_probs.then(|| {
            let mut cavity=bank.cavity.clone().select(0,owners.clone());
            if let Some(empty_cavity)=&bank.empty_cavity {
                let empty=relations.clone().equal_elem(no_relation as i64).reshape([count,1]).expand([count,branches]);
                cavity=cavity.mask_where(empty,empty_cavity.clone().select(0,owners.clone()));
            }
            let numerator=crate::circuit_event_reduce::axis((root_mass+cavity).reshape([count,branches,1]),1).reshape([count,1]);
            let denominator=bank.denominator.clone().select(0,owners.clone());
            let undefined=denominator.high.clone().is_finite().bool_not();
            let nll=(denominator.mask_fill(undefined.clone(),0.0)-numerator.mask_fill(undefined.clone(),0.0))
                .value().mask_fill(undefined,f32::INFINITY).reshape([count]);
            let (value,_,mask)=nll_roundoff_with_mask(nll);roundoff=Some(mask);
            value.neg().mask_fill(valid.clone().bool_not(),f32::NEG_INFINITY)
        });
        (log_probs,root_log_ratios,roundoff)
    }

    /// One full document draw conditioned on simultaneous per-slot union events.
    /// Byte unions enter as one exact factor per token alternative. The returned
    /// indices address the original `gold` alternatives; unknown slots return -1.
    /// Roots are drawn only after every observed slot contributes its event mass.
    pub fn sample_event(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>,
        document_uniforms:&Tensor<2>,slot_uniforms:&Tensor<3>,event_uniforms:&Tensor<1>)
        ->(CircuitSamples,Tensor<1,Int>) {
        if self.root.call.initial.device().is_autodiff() {
            return self.without_autodiff().sample_event(gold,&log_factors.clone().inner(),
                &document_uniforms.clone().inner(),&slot_uniforms.clone().inner(),&event_uniforms.clone().inner());
        }
        let root=&self.root;
        let (batch,queries,_)=root.call.shape();
        let owners=batch*queries;
        let branches=root.document_logits.dims()[2];
        let device=root.call.initial.device();
        assert_eq!(document_uniforms.dims(),[batch,root.documents]);
        assert_eq!(slot_uniforms.dims(),[batch,queries,CIRCUIT_FIELDS]);
        assert_eq!(event_uniforms.dims(),[owners]);
        let count=gold.host_query.len();
        assert_eq!(log_factors.dims(),[count]);
        if gold.groups==0 {
            return (self.sample_stratified(document_uniforms,slot_uniforms,1),
                Tensor::full([owners],-1,&device));
        }
        let known:Vec<bool>=gold.host_group.iter().flat_map(|&group|
            gold.host_known[group as usize*CIRCUIT_FIELDS..(group as usize+1)*CIRCUIT_FIELDS].iter().copied()).collect();
        let single=JointGoldEvents::from_host(gold.host_query.as_ref().clone(),gold.host_values.as_ref().clone(),
            (0..count as i64).collect(),known,count,&device);
        let alternatives=self.event_messages(&single,log_factors);
        let events=Self::reduce_event_scores(gold,alternatives.clone());
        let root_scores=self.event_root_scores(gold,events).normalized(2).value()
            .reshape([batch*root.documents,1,branches]);
        let (z,root_valid)=categorical(&root_scores,document_uniforms.clone().inner().reshape([batch*root.documents,1,1]));
        let z=z.reshape([batch*root.documents,1]).select(0,root.slot_document.clone()).reshape([owners,1,1]);
        let valid=root_valid.reshape([batch*root.documents,1]).select(0,root.slot_document.clone())
            .reshape([owners,1,1]).bool_and(root.call.missing.clone().inner().reshape([owners,1,1]).bool_not());
        self.sample_event_at(gold,single,alternatives,z,valid,slot_uniforms,event_uniforms)
    }

    /// `sample_event` with each document's root given, `roots[row * documents + document]`
    /// (H049: drawn jointly with the count by the count node). Owners without an event draw
    /// from their root-conditional leaf.
    pub fn sample_event_given_roots(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>,roots:&[usize],
        slot_uniforms:&Tensor<3>,event_uniforms:&Tensor<1>)->(CircuitSamples,Tensor<1,Int>) {
        if self.root.call.initial.device().is_autodiff() {
            return self.without_autodiff().sample_event_given_roots(gold,&log_factors.clone().inner(),roots,
                &slot_uniforms.clone().inner(),&event_uniforms.clone().inner());
        }
        let root=&self.root;
        let (batch,queries,_)=root.call.shape();
        let owners=batch*queries;
        let device=root.call.initial.device();
        assert_eq!(roots.len(),batch*root.documents);
        assert!(roots.iter().all(|&z|z<root.document_logits.dims()[2]));
        assert_eq!(slot_uniforms.dims(),[batch,queries,CIRCUIT_FIELDS]);
        assert_eq!(event_uniforms.dims(),[owners]);
        let count=gold.host_query.len();
        assert_eq!(log_factors.dims(),[count]);
        assert!(gold.groups>0,"an evented draw needs at least one event");
        let z=int(roots.iter().map(|&z|z as i32).collect(),[batch*root.documents],&device)
            .select(0,root.slot_document.clone()).reshape([owners,1,1]);
        let valid=root.call.missing.clone().inner().reshape([owners,1,1]).bool_not();
        let known:Vec<bool>=gold.host_group.iter().flat_map(|&group|
            gold.host_known[group as usize*CIRCUIT_FIELDS..(group as usize+1)*CIRCUIT_FIELDS].iter().copied()).collect();
        let single=JointGoldEvents::from_host(gold.host_query.as_ref().clone(),gold.host_values.as_ref().clone(),
            (0..count as i64).collect(),known,count,&device);
        let alternatives=self.event_messages(&single,log_factors);
        self.sample_event_at(gold,single,alternatives,z,valid,slot_uniforms,event_uniforms)
    }

    /// One alternative per evented owner given its root `z` `[owners,1,1]`, then the local draw
    /// conditioned on it; `valid` `[owners,1,1]` marks drawable owners.
    #[allow(clippy::too_many_arguments)]
    fn sample_event_at(&self,gold:&JointGoldEvents,single:JointGoldEvents,alternatives:LogValue<2>,z:Tensor<3,Int>,
        mut valid:Tensor<3,Bool>,slot_uniforms:&Tensor<3>,event_uniforms:&Tensor<1>)->(CircuitSamples,Tensor<1,Int>) {
        let root=&self.root;
        let (batch,queries,states)=root.call.shape();
        let owners=batch*queries;
        let branches=root.document_logits.dims()[2];
        let device=root.call.initial.device();
        let count=gold.host_query.len();
        let owner=gold.query.clone();
        let alternative_mass=crate::circuit_event_reduce::axis(
            self.rho.clone().reshape([owners,branches,states]).select(0,owner.clone())
                +alternatives.reshape([count,1,states]),2).value().reshape([count,branches]);
        let scores=alternative_mass.gather(1,z.clone().reshape([owners,1]).select(0,owner))
            .reshape([count]);
        let mut counts=vec![0usize;owners];
        for &owner in gold.host_query.iter(){counts[owner as usize]+=1;}
        let width=counts.iter().copied().max().unwrap_or(1);
        let mut ordinals=vec![0usize;owners];
        let mut positions=Vec::with_capacity(count);
        let mut indices=vec![count as i32;owners*width];
        for (index,&owner) in gold.host_query.iter().enumerate() {
            let owner=owner as usize;
            let at=owner*width+ordinals[owner];
            ordinals[owner]+=1;
            positions.push(at as i32);
            indices[at]=index as i32;
        }
        let unknown=boolean(counts.iter().map(|&count|count==0).collect(),[owners,1],&device);
        let scores=Tensor::full([owners*width],f32::NEG_INFINITY,&device)
            .select_assign(0,int(positions,[count],&device),scores,IndexingUpdateOp::Assign).reshape([owners,width])
            .mask_fill(unknown.clone().expand([owners,width]),0.0);
        let (choice,event_valid)=categorical(&LogValue::from_tensor(scores.reshape([1,owners,width])).normalized(2).value(),
            event_uniforms.clone().inner().reshape([1,owners,1]));
        valid=valid.bool_and(event_valid.reshape([owners,1,1]));
        let selected=int(indices,[owners,width],&device).gather(1,choice.reshape([owners,1])).reshape([owners]);
        let values=Tensor::cat(vec![single.values.clone(),Tensor::zeros([1,CIRCUIT_FIELDS],&device)],0).select(0,selected.clone())
            .reshape([batch,queries,CIRCUIT_FIELDS]);
        let known=Tensor::cat(vec![single.known.clone(),boolean(vec![false;CIRCUIT_FIELDS],[1,CIRCUIT_FIELDS],&device)],0)
            .select(0,selected.clone()).reshape([batch,queries,CIRCUIT_FIELDS]);
        let conditioning=CircuitEvidence {
            values:self.local.evidence.values.clone().mask_where(known.clone(),values),
            known:self.local.evidence.known.clone().bool_or(known),
        };
        let conditioned=root.prepared(&conditioning);
        let rho=conditioned.rho.clone().inner().reshape([owners,branches,states]);
        let gather=|part:Tensor<3>|part.gather(1,z.clone().expand([owners,1,states]));
        let draw=conditioned.sample_local(LogValue::new(gather(rho.high),gather(rho.low)),valid,
            slot_uniforms.clone().inner().reshape([owners,1,CIRCUIT_FIELDS]),1);
        (draw,selected.mask_fill(unknown.reshape([owners]),-1))
    }

    /// Exact document draws: one Z per document/sample, then local hidden paths
    /// and fields. M is a tensor axis; only selected transition rows [BQ,M,K]
    /// are gathered. No [B,Q,M,K,K] transition copies or M marginal passes.
    pub fn sample_stratified(&self, document_uniforms: &Tensor<2>, slot_uniforms: &Tensor<3>,
        samples: usize) -> CircuitSamples {
        let _phase=dre_core::profile::phase("circuit.sample",||self.root.call.initial.device());
        assert!(samples > 0);
        let call = &self.root.call;
        let (batch, queries, states) = call.shape();
        let documents = self.root.documents;
        let branches = self.root.document_logits.dims()[2];
        let device = call.initial.device();
        assert_eq!(document_uniforms.dims(), [batch, documents]);
        assert_eq!(slot_uniforms.dims(), [batch, queries, CIRCUIT_FIELDS]);
        if batch * queries == 0 {
            return CircuitSamples { values: int(Vec::new(), [batch, queries, samples, CIRCUIT_FIELDS], &device),
                valid: boolean(Vec::new(), [batch, queries, samples], &device), supplied_span_indices:None };
        }
        let shifts = Tensor::<1, Int>::arange(0..samples as i64, &device).float().inner()
            .div_scalar(samples as f64).reshape([1, samples, 1]);
        let doc_u = document_uniforms.clone().inner().reshape([batch * documents, 1, 1]) + shifts.clone();
        let doc_u = doc_u.clone() - doc_u.floor();
        let root_scores = self.root_log_posterior().inner().reshape([batch * documents, 1, branches])
            .expand([batch * documents, samples, branches]);
        let (z, doc_valid) = categorical(&root_scores, doc_u);
        let z = z.reshape([batch * documents, samples]).select(0, self.root.slot_document.clone())
            .reshape([batch * queries, samples, 1]);
        let valid = doc_valid.reshape([batch * documents, samples]).select(0, self.root.slot_document.clone())
            .reshape([batch * queries, samples, 1])
            .bool_and(call.missing.clone().inner().reshape([batch * queries, 1, 1])
                .bool_not().expand([batch * queries, samples, 1]));
        let rho = self.rho.clone().inner().reshape([batch * queries, branches, states]);
        let gather_rho = |part: Tensor<3>| part.gather(1, z.clone().expand([batch * queries, samples, states]));
        let selected_rho = LogValue::new(gather_rho(rho.high), gather_rho(rho.low));
        let uniform = slot_uniforms.clone().inner().reshape([batch * queries, 1, CIRCUIT_FIELDS])
            + shifts;
        let uniform = uniform.clone() - uniform.floor();
        self.sample_local(selected_rho,valid,uniform,samples)
    }

    /// Sample all local paths after one shared root has already been drawn.
    fn sample_local(&self,selected_rho:LogValue<3>,mut valid:Tensor<3,Bool>,
        uniform:Tensor<3>,samples:usize)->CircuitSamples {
        let call=&self.root.call;
        let (batch,queries,states)=call.shape();
        let mut state_scores=selected_rho.clone()
            +(self.local.emissions[0].clone().inner()+self.local.backward[0].clone().inner())
                .reshape([batch*queries,1,states]);
        if self.spans.is_some() || self.relation.is_some() {
            let relation = self.spans.as_ref().map(|s| s.relation.clone()).or_else(|| self.relation.clone()).unwrap();
            let no_relation = self.root.no_relation.or_else(|| self.root.supplied.as_ref().map(|s| s.no_relation)).unwrap();
            return self.sample_branched(selected_rho, valid, uniform, samples, relation, no_relation, false);
        }
        let mut chosen = Vec::with_capacity(CIRCUIT_FIELDS);
        for field in 0..CIRCUIT_FIELDS {
            let u = uniform.clone().slice([0..batch * queries, 0..samples, field..field + 1]);
            let (state, supported, residual) = categorical_residual(&state_scores.clone().normalized(2).value(), u);
            valid = valid.bool_and(supported);
            let (value, value_valid) = crate::circuit_sample::leaf(call.leaves[field].draw_source(), None,
                state.clone(), residual, queries, None, None);
            let known = self.local.evidence.known.clone().inner()
                .slice([0..batch, 0..queries, field..field + 1]).reshape([batch * queries, 1, 1])
                .expand([batch * queries, samples, 1]);
            let supplied = self.local.evidence.values.clone().inner()
                .slice([0..batch, 0..queries, field..field + 1]).reshape([batch * queries, 1, 1])
                .expand([batch * queries, samples, 1]);
            chosen.push(value.mask_where(known.clone(), supplied));
            valid = valid.bool_and(known.bool_or(value_valid));
            if field < 4 {
                let transition = call.transitions[field].clone().inner().reshape([batch * queries, states, states]);
                let gather = |part: Tensor<3>| part.gather(1, state.clone().expand([batch * queries, samples, states]));
                // A row's transition normalizer is common to all next states.
                state_scores = LogValue::new(gather(transition.high), gather(transition.low))
                    + (self.local.emissions[field + 1].clone().inner() + self.local.backward[field + 1].clone().inner())
                        .reshape([batch * queries, 1, states]);
            }
        }
        CircuitSamples { values: Tensor::cat(chosen, 2).reshape([batch, queries, samples, CIRCUIT_FIELDS]),
            valid: valid.reshape([batch, queries, samples]), supplied_span_indices:None }
    }

    /// Structured positive proposals, not exact positive-marginal draws:
    /// q(Z | evidence) p(tuple | Z, evidence, R != EMPTY). One indexed Z is
    /// shared by all slots in a document/sample, as in `sample_stratified`.
    /// Slots with no positive support under that Z are masked invalid. We never
    /// force every document slot positive or independently combine field draws.
    pub fn sample_positive_stratified(&self, document_uniforms: &Tensor<2>, slot_uniforms: &Tensor<3>,
        samples: usize, no_relation: usize) -> CircuitSamples {
        assert!(samples > 0);
        let call = &self.root.call;
        let (batch, queries, states) = call.shape();
        let documents = self.root.documents;
        let branches = self.root.document_logits.dims()[2];
        let device = call.initial.device();
        assert!(no_relation < call.leaves[0].log_potential.dims()[2]);
        if let Some(expected) = self.root.no_relation { assert_eq!(no_relation, expected); }
        if let Some(supplied) = &self.root.supplied { assert_eq!(no_relation, supplied.no_relation); }
        assert_eq!(document_uniforms.dims(), [batch, documents]);
        assert_eq!(slot_uniforms.dims(), [batch, queries, CIRCUIT_FIELDS]);
        if batch * queries == 0 {
            return CircuitSamples { values: int(Vec::new(), [batch, queries, samples, CIRCUIT_FIELDS], &device),
                valid: boolean(Vec::new(), [batch, queries, samples], &device), supplied_span_indices: None };
        }
        let relation = self.split_relation_messages(no_relation);
        let root_scores = self.root_log_posterior().inner().reshape([batch * documents, 1, branches])
            .expand([batch * documents, samples, branches]);
        let shifts = Tensor::<1, Int>::arange(0..samples as i64, &device).float().inner()
            .div_scalar(samples as f64).reshape([1, samples, 1]);
        let doc_u = document_uniforms.clone().inner().reshape([batch * documents, 1, 1]) + shifts.clone();
        let doc_u = doc_u.clone() - doc_u.floor();
        let (z, supported) = categorical(&root_scores, doc_u);
        let z = z.reshape([batch * documents, samples]).select(0, self.root.slot_document.clone())
            .reshape([batch * queries, samples, 1]);
        let valid = supported.reshape([batch * documents, samples]).select(0, self.root.slot_document.clone())
            .reshape([batch * queries, samples, 1])
            .bool_and(call.missing.clone().inner().reshape([batch * queries, 1, 1])
                .bool_not().expand([batch * queries, samples, 1]));
        let rho = self.rho.clone().inner().reshape([batch * queries, branches, states]);
        let gather = |part: Tensor<3>| part.gather(1, z.clone().expand([batch * queries, samples, states]));
        let rho = LogValue::new(gather(rho.high), gather(rho.low));
        let uniform = slot_uniforms.clone().inner().reshape([batch * queries, 1, CIRCUIT_FIELDS]) + shifts;
        let uniform = uniform.clone() - uniform.floor();
        self.sample_branched(rho, valid, uniform, samples, relation, no_relation, true)
    }

    /// EMPTY/positive relation messages, built from the leaf when the call has no split.
    fn split_relation_messages(&self, no_relation: usize) -> [LogValue<3>; 2] {
        let call = &self.root.call;
        let (batch, queries, _) = call.shape();
        self.spans.as_ref().map(|s| s.relation.clone()).or_else(|| self.relation.clone())
            .unwrap_or_else(|| {
                let leaf = &call.leaves[0];
                let unknown = self.local.evidence.known.clone().slice([0..batch, 0..queries, 0..1]).bool_not();
                let value = self.local.evidence.values.clone().slice([0..batch, 0..queries, 0..1]);
                let unused = unknown.bool_or(outside_axis(&value, leaf.log_potential.dims()[2]));
                let offset = score_offset(&leaf.unnormalized_emission(value.mask_fill(unused.clone(), 0), unused, false), 2);
                SharedRootCircuit::relation_emissions(call, no_relation, &self.local.evidence, &self.local.emissions, &offset)
            })
    }

    /// H049: one positive draw per slot given its document's root, as drawn jointly with the
    /// count by the count node. `roots[row * documents + document]`; absent documents are ignored.
    pub fn sample_positive_given_roots(&self, roots: &[usize], slot_uniforms: &Tensor<3>, no_relation: usize) -> CircuitSamples {
        let call = &self.root.call;
        let (batch, queries, states) = call.shape();
        let (documents, branches) = (self.root.documents, self.root.document_logits.dims()[2]);
        let device = call.initial.device();
        assert_eq!(roots.len(), batch * documents);
        assert!(roots.iter().all(|&z| z < branches));
        assert_eq!(slot_uniforms.dims(), [batch, queries, CIRCUIT_FIELDS]);
        if batch * queries == 0 {
            return CircuitSamples { values: int(Vec::new(), [batch, queries, 1, CIRCUIT_FIELDS], &device),
                valid: boolean(Vec::new(), [batch, queries, 1], &device), supplied_span_indices: None };
        }
        let z = int(roots.iter().map(|&z| z as i32).collect(), [batch * documents], &device.clone())
            .inner().select(0, self.root.slot_document.clone().inner()).reshape([batch * queries, 1, 1]);
        let valid = call.missing.clone().inner().reshape([batch * queries, 1, 1]).bool_not();
        let rho = self.rho.clone().inner().reshape([batch * queries, branches, states]);
        let gather = |part: Tensor<3>| part.gather(1, z.clone().expand([batch * queries, 1, states]));
        let rho = LogValue::new(gather(rho.high), gather(rho.low));
        let uniform = slot_uniforms.clone().inner().reshape([batch * queries, 1, CIRCUIT_FIELDS]);
        self.sample_branched(rho, valid, uniform, 1, self.split_relation_messages(no_relation), no_relation, true)
    }

    fn sample_branched(&self, rho: LogValue<3>, mut valid: Tensor<3, Bool>, uniforms: Tensor<3>,
        samples: usize, mut relation: [LogValue<3>; 2], no_relation: usize, positive_only: bool) -> CircuitSamples {
        let call = &self.root.call;
        let empty_call = self.root.empty_call.as_ref().unwrap_or(call);
        let positive_backward = self.spans.as_ref().map_or_else(|| self.local.backward[0].clone(), |s| s.positive_backward.clone());
        let active=self.local.evidence.known.clone().inner().slice([0..self.root.call.shape().0,0..self.root.call.shape().1,1..CIRCUIT_FIELDS])
            .int().sum_dim(2).greater_elem(0);
        relation[0]=relation[0].clone().mask_fill(active.clone().expand(relation[0].dims()),f32::NEG_INFINITY);
        let message = if positive_only { relation[1].clone() + positive_backward.clone() } else {
            log_add(relation[0].clone() + self.empty.backward[0].clone(), relation[1].clone() + positive_backward.clone())
        };
        let (batch, queries, states) = call.shape();
        let rows = batch * queries;
        let device = call.initial.device();
        let expand_message = |message: &LogValue<3>| message.clone().inner().reshape([rows, 1, states]);
        let transition_row = |edge: usize, state: &Tensor<3, Int>| {
            let transition = call.transitions[edge].clone().inner().reshape([rows, states, states]);
            let gather = |part: Tensor<3>| part.gather(1, state.clone().expand([rows, samples, states]));
            LogValue::new(gather(transition.high), gather(transition.low))
        };
        let channel = |field: usize| uniforms.clone().slice([0..rows, 0..samples, field..field + 1]);
        let initial = rho + expand_message(&message);
        let (mut state, supported, residual) = categorical_residual(&initial.normalized(2).value(), channel(0));
        valid = valid.bool_and(supported);
        let selected = |message: &LogValue<3>, state: &Tensor<3, Int>| {
            let message = expand_message(message);
            let gather = |part: Tensor<3>| part.expand([rows, samples, states]).gather(2, state.clone());
            LogValue::new(gather(message.high), gather(message.low))
        };
        let empty_backward = selected(&self.empty.backward[0], &state)
            .mask_fill(active.reshape([rows,1,1]).expand([rows,samples,1]),f32::NEG_INFINITY);
        let positive_backward = selected(&positive_backward, &state);
        let bias = LogValue::cat(vec![empty_backward, positive_backward], 2);
        let supplied = |field: usize| (
            self.local.evidence.known.clone().inner().slice([0..batch, 0..queries, field..field + 1]),
            self.local.evidence.values.clone().inner().slice([0..batch, 0..queries, field..field + 1]));
        let (relation, relation_valid) = crate::circuit_sample::leaf(call.leaves[0].draw_source(), None,
            state.clone(), residual, queries, Some(supplied(0)), Some((bias, no_relation, positive_only)));
        valid = valid.bool_and(relation_valid);
        let positive = relation.clone().equal_elem(no_relation as i64).bool_not();
        let mut chosen = vec![relation];
        if self.spans.is_none() {
            for field in 1..CIRCUIT_FIELDS {
                let prior = transition_row(field - 1, &state);
                let positive_scores = prior.clone() + expand_message(&(self.local.emissions[field].clone() + self.local.backward[field].clone()));
                let empty_scores = prior + expand_message(&(self.empty.emissions[field].clone() + self.empty.backward[field].clone()));
                let scores = empty_scores.mask_where(positive.clone().expand([rows, samples, states]), positive_scores);
                let (next_state, supported, residual) = categorical_residual(&scores.normalized(2).value(), channel(field));
                valid = valid.bool_and(supported);
                let (value, supported) = crate::circuit_sample::leaf(call.leaves[field].draw_source(),
                    Some((empty_call.leaves[field].draw_source(), positive.clone())),
                    next_state.clone(), residual, queries, Some(supplied(field)), None);
                valid = valid.bool_and(supported);
                chosen.push(value);
                state = next_state;
            }
            return CircuitSamples { values: Tensor::cat(chosen, 2).reshape([batch, queries, samples, CIRCUIT_FIELDS]),
                valid: valid.reshape([batch, queries, samples]), supplied_span_indices: None };
        }
        let spans = self.spans.as_ref().unwrap();
        let mut span_indices = Vec::with_capacity(2);
        for role in 0..2 {
            let start = 1 + role * 2;
            let prior = transition_row(start - 1, &state);
            let width=spans.option_backward[role].dims()[1];
            let mut scores=Vec::new();
            let tile=(64*1024*1024/rows.saturating_mul(samples).saturating_mul(states).saturating_mul(32).max(1)).max(1);
            let backward=spans.option_backward[role].clone().inner();
            for first in (0..width).step_by(tile) {
                let last=(first+tile).min(width);let choices=last-first;
                let left=LogValue::new(prior.high.clone().unsqueeze_dim::<4>(2),prior.low.clone().unsqueeze_dim::<4>(2));
                let right=backward.clone().slice([0..rows,first..last]);
                let right=LogValue::new(right.high.unsqueeze_dim::<4>(1),right.low.unsqueeze_dim::<4>(1));
                scores.push(crate::circuit_event_reduce::axis((left+right).reshape([rows*samples,choices,states]),2)
                    .reshape([rows,samples,choices]));
            }
            // An excluded placeholder keeps categorical axes nonzero for EMPTY.
            if scores.is_empty(){scores.push(LogValue::from_tensor(Tensor::full([rows,samples,1],f32::NEG_INFINITY,&device)));}
            let scores=LogValue::cat(scores,2).normalized(2).value();
            let (span, supported, span_residual) = categorical_residual(&scores, channel(start));
            valid = valid.bool_and(positive.clone().bool_not().bool_or(supported));
            span_indices.push(span.clone().mask_fill(positive.clone().bool_not(), -1));
            let option_message = |end: bool, backward: bool| {
                let messages=if width==0 {LogValue::from_tensor(Tensor::full([rows,1,states],f32::NEG_INFINITY,&device))}
                    else if backward {spans.option_backward[role].clone().inner()}
                    else if end {spans.end[role].clone().inner()}else{spans.start[role].clone().inner()};
                let gather = |part: Tensor<3>| part.gather(1, span.clone().expand([rows, samples, states]));
                LogValue::new(gather(messages.high), gather(messages.low))
            };
            let start_positive = prior.clone() + option_message(false, true);
            let start_empty = prior + expand_message(&(self.empty.emissions[start].clone() + self.empty.backward[start].clone()));
            let start_scores = start_empty.mask_where(positive.clone().expand([rows, samples, states]), start_positive);
            let start_uniform = channel(start).mask_where(positive.clone(), span_residual);
            let (start_state, supported, residual) = categorical_residual(&start_scores.normalized(2).value(), start_uniform);
            valid = valid.bool_and(supported);
            let (empty_start, supported) = crate::circuit_sample::leaf(empty_call.leaves[start].draw_source(), None,
                start_state.clone(), residual, queries, Some(supplied(start)), None);
            valid = valid.bool_and(positive.clone().bool_or(supported));
            let token = |side: usize| {
                let tokens=if width==0 {Tensor::<3,Int>::zeros([rows,1,1],&device)}
                    else{spans.tokens[role].clone().inner().slice([0..rows,0..width,side..side+1])};
                tokens.gather(1,span.clone())
            };
            chosen.push(empty_start.mask_where(positive.clone(), token(0)));
            let prior = transition_row(start, &start_state);
            let end_positive = prior.clone() + option_message(true, false) + expand_message(&spans.suffix[role]);
            let end_empty = prior + expand_message(&(self.empty.emissions[start + 1].clone() + self.empty.backward[start + 1].clone()));
            let end_scores = end_empty.mask_where(positive.clone().expand([rows, samples, states]), end_positive);
            let (end_state, supported, residual) = categorical_residual(&end_scores.normalized(2).value(), channel(start + 1));
            valid = valid.bool_and(supported);
            let (empty_end, supported) = crate::circuit_sample::leaf(empty_call.leaves[start + 1].draw_source(), None,
                end_state.clone(), residual, queries, Some(supplied(start + 1)), None);
            valid = valid.bool_and(positive.clone().bool_or(supported));
            chosen.push(empty_end.mask_where(positive.clone(), token(1)));
            state = end_state;
        }
        CircuitSamples { values: Tensor::cat(chosen, 2).reshape([batch, queries, samples, CIRCUIT_FIELDS]),
            valid: valid.reshape([batch, queries, samples]),
            supplied_span_indices: Some(Tensor::cat(span_indices, 2).reshape([batch, queries, samples, 2])) }
    }
}

impl PreparedCircuit<'_> {
    fn log_evidence(&self, detached: bool) -> Tensor<3> {
        self.log_evidence.computation(detached).value()
    }

    pub fn conditional_log_marginals(&self, exclude_own_field: bool) -> (Tensor<3>, [Tensor<3>; 4]) {
        let (batch, queries, _) = self.call.shape();
        if batch * queries == 0 {
            return (Tensor::zeros(self.call.leaves[0].log_potential.dims(), &self.call.initial.device()),
                std::array::from_fn(|field| Tensor::zeros(self.call.leaves[field + 1].log_potential.dims(), &self.call.initial.device())));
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
                let safe = choice.clone().mask_fill(outside_axis(&choice, leaf.log_potential.dims()[2]), 0);
                let selected = leaf.unnormalized_emission(safe, self.call.missing.clone().inner(), true);
                let emission = centered_scores(selected, 2).0 - leaf.log_normalizer.clone().inner();
                let emission = self.emissions[field].clone().inner()
                    .mask_where(active.expand([batch, queries, states]), emission);
                forward = message_step_split(forward, emission, self.call.transitions[field].clone().inner(),
                    self.call.transition_normalizers[field].clone().inner(), false);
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
        let (emissions, _) = self.call.scaled_emissions_using(&complete, true);
        let (forward, backward) = self.call.messages_using(&emissions, true);
        let complete_log = (forward[4].clone() + emissions[4].clone()).logsumexp(2);
        let base_log = self.log_evidence.computation(true);
        let singleton = candidate.clone().int().sum_dim(2).equal_elem(1);
        let mut scores = Vec::with_capacity(CIRCUIT_FIELDS);
        for field in 0..CIRCUIT_FIELDS {
            let active = candidate.clone().slice([0..batch, 0..queries, field..field + 1]);
            let without = (forward[field].clone() + self.emissions[field].clone().inner() + backward[field].clone()).logsumexp(2);
            let alone = (self.forward[field].clone().inner() + emissions[field].clone()
                + self.backward[field].clone().inner()).logsumexp(2);
            let valid = complete_log.clone().is_finite().bool_and(base_log.clone().is_finite())
                .bool_and(without.clone().is_finite()).bool_and(alone.clone().is_finite()).bool_and(active);
            let invalid = valid.bool_not();
            let score = (complete_log.clone().mask_fill(invalid.clone(), 0.0)
                - without.mask_fill(invalid.clone(), 0.0) - alone.mask_fill(invalid.clone(), 0.0)
                + base_log.clone().mask_fill(invalid.clone(), 0.0)).value().abs()
                .mask_fill(singleton.clone(), 0.0).mask_fill(invalid, f32::INFINITY);
            scores.push(score);
        }
        Tensor::cat(scores, 2)
    }
}


#[cfg(test)]
pub(crate) use tests::canonical_completion_fixture;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{SlotPlan, float};
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    include!("joint_circuit_relation_domain_tests.rs");
    include!("joint_circuit_numerics_tests.rs");

    /// Actual binary-relation circuit and independent FP64 count/root/path pushforward.
    /// The two source tokens overlap at their only raw boundary; token NONE
    /// remains a distinct positive value, and C determines the positive prefix.
    pub(crate) fn canonical_completion_fixture(rows:usize,device:&Device)
        ->(SharedRootCircuit,SourcePointerContext,SlotPlan,Vec<f64>) {
        let tracked=device.clone().autodiff();
        let device=&tracked;
        let mut theta=parameters();
        theta[..4].copy_from_slice(&[1.2,-1.1,-0.9,1.3]);
        theta[20..22].copy_from_slice(&[0.1,-0.2]);
        theta[22..26].copy_from_slice(&[1.8,-1.4,-1.2,1.6]);
        let model=make_model(&theta,device);
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&vec![2;rows],2),&vec![vec![2];rows]).unwrap();
        let documents:Vec<_>=(0..rows).map(|row|SourcePointerDocument {
            row,document:0,first_token:0,text:"",token_offsets:&[(0,0),(0,0)],
        }).collect();
        let mut context=SourcePointerContext::new(&plan,tensor(&SOURCE[..2].concat().repeat(rows),[rows,2,2],device),
            &documents,tensor(&SOURCE[2],[2],device)).unwrap();
        context.values=tensor(&SOURCE.concat().repeat(rows),[rows,3,2],device);
        let hidden=tensor(&HIDDEN.repeat(rows*2),[rows,2,2],device);
        let relation=tensor(&LOGITS[0][..2].repeat(rows*2),[rows,2,2],device);
        let tokens=std::array::from_fn(|field|tensor(&LOGITS[field+1].repeat(rows*2),[rows,2,3],device));
        let call=model.call(hidden,relation,&tokens,&model.endpoint_tables(&context),&relation_vectors(&model,2),
            &full_relation_domain(&context,2),&Tensor::ones([rows,2],device),&CircuitEvidence::empty(rows,2,device));
        let pi=[0.3,-0.4];
        let delta=[2.5,-2.5,-2.5,2.5,2.0,-2.0,-2.0,2.0];
        let root=call.with_document_root(tensor(&pi.repeat(rows),[rows,1,2],device),
            tensor(&delta.repeat(rows),[rows,2,2,2],device)).weighted(&[None,None,None,None,None],0);
        let mut logits=LOGITS;logits[0][2]=f64::NEG_INFINITY;
        let mut canonical=[[[0.0f64;17];2];2];
        for slot in 0..2 {for z in 0..2 {
            let mut branch=theta.clone();
            for state in 0..2 {branch[20+state]+=delta[(slot*2+z)*2+state];}
            // Dense enumerates every raw encoding and all 2^5 hidden paths.
            // This reference never calls a production circuit query/normalizer.
            for (values,probability) in Dense::with_inputs(&branch,HIDDEN,SOURCE,logits).entries {
                let code=if values[0]==0 {0}else if values[0]==1 {
                    1+(0..4).map(|field|usize::from(values[field+1]==2)<<field).sum::<usize>()
                }else{continue};
                canonical[slot][z][code]+=probability;
            }
        }}
        let prior=softmax(&pi);
        let probabilities=(0..17).flat_map(|left|(0..17).map({
            let canonical=&canonical;let prior=&prior;
            move |right|(0..2).map(|z|{
                let kappa=[[0.2,0.5,0.3],[0.4,0.15,0.45]];
                match (left>0,right>0){
                    (false,false)=>prior[z]*kappa[z][0],
                    (true,false)=>prior[z]*kappa[z][1]*canonical[0][z][left]/(1.0-canonical[0][z][0]),
                    (true,true)=>prior[z]*kappa[z][2]*canonical[0][z][left]*canonical[1][z][right]
                        /((1.0-canonical[0][z][0])*(1.0-canonical[1][z][0])),
                    (false,true)=>0.0,
                }
            }).sum()
        })).collect();
        (root.without_autodiff(),context.without_autodiff(),plan,probabilities)
    }
    #[cfg(feature="cuda")]
    #[test]
    fn relation_only_readout_matches_full_shared_root_readout_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();
        let (root,_,_,_)=canonical_completion_fixture(2,&device);
        for known in [false,true] {
            let mut evidence=CircuitEvidence::empty(2,2,&device);
            if known {
                evidence.values=int(vec![1,0,0,0,0,0,0,0,0,0].repeat(2),[2,2,5],&device);
                evidence.known=boolean(vec![true,false,false,false,false,false,false,false,false,false].repeat(2),[2,2,5],&device);
            }
            let prepared=root.prepared(&evidence);
            assert!(prepared.branch_readout.get().is_none());
            let actual=host(&prepared.conditional_relation_log_marginal());
            assert!(prepared.branch_readout.get().is_none(),"relation-only query must not build endpoint readouts");
            let expected=host(&prepared.conditional_log_marginals(false).0);
            for (actual,expected) in actual.into_iter().zip(expected) {close(actual,expected,2e-5);}
        }
    }


    const HIDDEN: [f64; 2] = [0.4, -0.6];
    const SOURCE: [[f64; 2]; 3] = [[0.2, -0.8], [0.7, 0.3], [-0.4, 0.5]];
    const RELATIONS: [[f64;2];3] = [[1.0,0.0],[0.0,1.0],[0.3,-0.7]];
    const LOGITS: [[f64; 3]; 5] = [
        [-0.4, 0.6, 0.1], [0.2, -0.3, 0.7], [-0.6, 0.8, 0.2],
        [0.5, 0.1, -0.5], [-0.2, 0.4, 0.9],
    ];
    const GOLD: [[usize; 5]; 2] = [[1, 0, 1, 1, 2], [2, 0, 0, 2, 1]];

    fn host<const D: usize>(value: &Tensor<D>) -> Vec<f64> {
        value.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
    }
    fn host_log<const D:usize>(value:&LogValue<D>)->Vec<f64> {
        host(&value.high).into_iter().zip(host(&value.low)).map(|(high,low)|high+low).collect()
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
    fn log_weights<const D:usize>(values:&[f64],shape:[usize;D],device:&Device)->Tensor<D> {
        // Parameters start as independent leaves, not the normalization graph
        // used to calculate their numeric fixture values.
        let mut normalized=Vec::with_capacity(values.len());
        for row in values.chunks_exact(shape[D-1]) {
            let maximum=row.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let total=row.iter().map(|value|(*value-maximum).exp()).sum::<f64>().ln();
            normalized.extend(row.iter().map(|value|(*value-maximum-total) as f32));
        }
        float(normalized,shape,device).require_grad()
    }
    fn full_relation_domain(context:&SourcePointerContext,count:usize)->RelationDomains {
        RelationDomains::all_source(context,count,0)
    }
    fn relation_vectors(model:&JointCircuit,count:usize)->Tensor<2> {
        let weight=model.relation_projection.weight.val();let hidden=weight.dims()[0];
        let values=(0..count).flat_map(|row|(0..hidden).map(move |column|
            if row<RELATIONS.len()&&column<2{RELATIONS[row][column]}else{0.0})).collect::<Vec<_>>();
        tensor(&values,[count,hidden],&weight.device())
    }
    fn parameters() -> Vec<f64> {
        (0..35).map(|index| (((index * 17 + 11) % 43) as f32 / 19.0 - 1.0) as f64).collect()
    }
    fn make_model(theta: &[f64], device: &Device) -> JointCircuit {
        let mut model = JointCircuitConfig::new(2).with_states(2).init(device);
        let mut cursor = 0;
        let mut take = |size: usize| { let start = cursor; cursor += size; &theta[start..cursor] };
        model.relation_projection.weight = Param::from_tensor(tensor(take(4), [2, 2], device));
        for endpoint in &mut model.endpoints {
            endpoint.weight = Param::from_tensor(tensor(take(4), [2, 2], device));
        }
        model.initial_log_weights = Param::from_tensor(log_weights(take(2), [2], device));
        model.transition_log_weights = Param::from_tensor(log_weights(take(4), [2, 2], device));
        model.gates[0].weight = Param::from_tensor(tensor(take(4), [2, 2], device));
        model.gates[0].bias = Some(Param::from_tensor(tensor(take(2), [2], device)));
        // K2/b2 is a one-cell gate grid, so its common scalar cancels in each row.
        model.gates[1].weight = Param::from_tensor(tensor(take(2), [2, 1], device));
        model.gates[1].bias = Some(Param::from_tensor(tensor(take(1), [1], device)));
        assert_eq!(cursor, theta.len());
        model
    }
    struct Inputs {
        hidden: Tensor<3>,
        definitions: Tensor<2>,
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
            definitions: relation_vectors(model,3),
            hidden: tensor(&HIDDEN, [1, 1, 2], device),
            relation: tensor(&LOGITS[0], [1, 1, 3], device),
            tokens: std::array::from_fn(|field| tensor(&LOGITS[field + 1], [1, 1, 3], device)),
        };
        let call = model.call(inputs.hidden.clone(), inputs.relation.clone(), &inputs.tokens,
            &model.endpoint_tables(&context),&inputs.definitions,&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&CircuitEvidence::empty(1,1,device));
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

    fn grouped_homogeneous_case(device: &Device) {
        let mut model = JointCircuitConfig::new(2).with_states(4).init(device);
        model.relation_projection.weight = Param::from_tensor(tensor(
            &[8.0, 8.0, -8.0, -8.0, -8.0, -8.0, 8.0, 8.0],
            [2, 4], device));
        for endpoint in &mut model.endpoints {
            endpoint.weight = Param::from_tensor(tensor(&[8.0, 8.0, -8.0, -8.0, 0.0, 0.0, 0.0, 0.0], [2, 4], device));
        }
        let boost = 4.0f64.ln();
        model.gates[1].weight = Param::from_tensor(tensor(
            &[boost, 0.0, 0.0, boost, 0.0, 0.0, 0.0, 0.0], [2, 4], device));
        let (_, mut context) = fixture(&model, device);
        context.values = tensor(&[1.0, 0.0, -1.0, 0.0, 0.0, 0.0], [1, 3, 2], device);
        let tables = model.endpoint_tables(&context);
        let logits = tensor(&[0.0, 0.0, f64::NEG_INFINITY], [1, 1, 3], device);
        let tokens = std::array::from_fn(|_| logits.clone());
        let empty = CircuitEvidence::empty(1, 1, device);
        for (context_value, expected_odds) in [(0.0, 1.0), (1.0, 16.0)] {
            let call = model.call(tensor(&[context_value, 0.0], [1, 1, 2], device),
                logits.clone(),&tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&empty);
            // These are partial-event probabilities through the actual circuit, not
            // assertions about gate storage. Each adjacent heterogeneous edge has
            // the same context-sensitive binary cross-odds.
            for edge in 0..4 {
                let mask = std::array::from_fn(|field| field == edge || field == edge + 1);
                let mass = |left, right| {
                    let mut values = [0; 5]; values[edge] = left; values[edge + 1] = right;
                    host(&call.log_evidence(&evidence(values, mask, device)))[0]
                };
                close((mass(0, 0) + mass(1, 1) - mass(0, 1) - mass(1, 0)).exp(), expected_odds, 2e-5);
            }
            if context_value == 1.0 {
                let loss = call.joint_nll_from_call(&event(&[[0; 5]],
                    [true, true, false, false, false], device), &empty).0;
                let gradients = loss.backward();
                let gate_gradient = host(&model.gates[1].weight.val().grad(&gradients).unwrap());
                close(gate_gradient[0], -0.2, 2e-5);
                close(gate_gradient[1], 0.2, 2e-5);
            }
        }
        // Perturb the one learned base table, then read every heterogeneous edge
        // again. A base transition change must propagate to all four consumers.
        model.transition_log_weights = Param::from_tensor(log_weights(&(0..16).map(|index|
            if (index / 4) / 2 == (index % 4) / 2 { 3.0f64.ln() } else { 0.0 }).collect::<Vec<_>>(),
            [4, 4], device));
        let call = model.call(tensor(&[0.0, 0.0], [1, 1, 2], device), logits, &tokens,
            &tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&empty);
        for edge in 0..4 {
            let mask = std::array::from_fn(|field| field == edge || field == edge + 1);
            let mass = |left, right| {
                let mut values = [0; 5]; values[edge] = left; values[edge + 1] = right;
                host(&call.log_evidence(&evidence(values, mask, device)))[0]
            };
            close((mass(0, 0) + mass(1, 1) - mass(0, 1) - mass(1, 0)).exp(), 9.0, 2e-5);
        }
        // A huge common learned base must not erase the contextual Eq. (11)
        // gate. The same cross-odds still hold after base/gate cancellation.
        model.transition_log_weights = Param::from_tensor(log_weights(&[1.0e8;16],[4,4],device));
        let call=model.call(tensor(&[1.0,0.0],[1,1,2],device),
            tensor(&[0.0,0.0,f64::NEG_INFINITY],[1,1,3],device),&tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&empty);
        for edge in 0..4 {
            let mask=std::array::from_fn(|field|field==edge||field==edge+1);
            let mass=|left,right|{
                let mut values=[0;5];values[edge]=left;values[edge+1]=right;
                host(&call.log_evidence(&evidence(values,mask,device)))[0]
            };
            close((mass(0,0)+mass(1,1)-mass(0,1)-mass(1,0)).exp(),16.0,2e-5);
        }
    }

    fn unrestricted_leaves_at_scale_case(device: &Device, scale: f64) {
        let mut model = JointCircuitConfig::new(2).with_states(1).init(device);
        model.relation_projection.weight = Param::from_tensor(tensor(&[-scale, scale], [2, 1], device));
        for endpoint in &mut model.endpoints {
            endpoint.weight = Param::from_tensor(tensor(&[scale, 0.0], [2, 1], device));
        }
        let (_, mut context) = fixture(&model, device);
        context.values = tensor(&[1.0, 0.0, -1.0, 0.0, 0.0, 0.0], [1, 3, 2], device);
        let tables = model.endpoint_tables(&context);
        let relation = tensor(&[scale, -scale, f64::NEG_INFINITY], [1, 1, 3], device);
        let tokens = std::array::from_fn(|_| tensor(&[-scale, scale, f64::NEG_INFINITY], [1, 1, 3], device));
        let hidden = tensor(&[0.0, 0.0], [1, 1, 2], device);
        let empty = CircuitEvidence::empty(1, 1, device);
        let call=model.call(hidden.clone(),relation.clone(),&tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&empty);
        close(host(&call.log_evidence(&empty))[0], 0.0, 2e-5);
        let (r, endpoints) = call.prepared(&empty).conditional_log_marginals(false);
        for marginal in std::iter::once(r).chain(endpoints) {
            let actual = host(&marginal);
            close(actual[0], -2.0f64.ln(), 3e-5);
            close(actual[1], -2.0f64.ln(), 3e-5);
            assert_eq!(actual[2], f64::NEG_INFINITY);
        }
        // Opposing log-scores must retain equal mass and unsaturated adjoints,
        // including at 1e8 where compressed max+ln(sum) loses the entire ln(2).
        let selected = event(&[[0, 1, 0, 0, 0]], [true, true, false, false, false], device);
        let loss = call.joint_nll_from_call(&selected, &empty).0;
        close(host(&loss)[0], 4.0f64.ln(), 3e-5);
        let gradients = loss.backward();
        for (actual, expected) in host(&model.relation_projection.weight.val().grad(&gradients).unwrap()).into_iter()
            .zip([-0.5, 0.5]) { close(actual, expected, 2e-5); }
        close(host(&model.endpoints[0].weight.val().grad(&gradients).unwrap())[0], 1.0, 2e-5);
        for (actual, expected) in host(&relation.grad(&gradients).unwrap()).into_iter()
            .zip([-0.5, 0.5, 0.0]) { close(actual, expected, 2e-5); }
        let coherent_union = event(&[[0; 5], [1, 1, 0, 0, 0]],
            [true, true, false, false, false], device);
        close(host(&call.joint_event_nll(&coherent_union, &empty))[0], 2.0f64.ln(), 3e-5);
        let unsupported = [0, 2, 0, 0, 0];
        let mask = [false, true, false, false, false];
        assert_eq!(host(&call.joint_event_nll(&event(&[unsupported], mask, device), &empty))[0], f64::INFINITY);
        close(host(&call.joint_event_nll(&event(&[[0; 5], unsupported], mask, device), &empty))[0], 2.0f64.ln(), 3e-5);
        let mut absent_tokens = tokens.clone();
        absent_tokens[1] = Tensor::full([1, 1, 3], f32::NEG_INFINITY, device);
        let absent=model.call(hidden,relation,&absent_tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&empty);
        assert_eq!(host(&absent.log_evidence(&empty))[0], f64::NEG_INFINITY);
        assert!(!absent.prepared_decisions(&empty).sample(&boolean(vec![true; 5], [1, 1, 5], device),
            &Tensor::full([1, 1, 5], 0.5, device)).valid.to_data().try_to_vec_as::<bool>().unwrap()[0]);
    }

    fn unrestricted_leaves_case(device: &Device) {
        for scale in [80.0, 1.0e8] { unrestricted_leaves_at_scale_case(device, scale); }
    }

    fn packed_numerical_context(device: &Device) -> SourcePointerContext {
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2, 1]], 3), &[vec![1, 0]]).unwrap();
        SourcePointerContext::new(&plan,
            tensor(&[0.0, 0.0, 1.0, 0.0, 1.0e8, 0.0], [1, 3, 2], device), &[
                SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] },
                SourcePointerDocument { row: 0, document: 1, first_token: 2, text: "x", token_offsets: &[(0, 1)] },
            ], tensor(&[0.0, 0.0], [2], device)).unwrap()
    }

    fn raw_combination_at_values_case(device:&Device,base:[f64;2],neural:[f64;2]) {
        let mut model = JointCircuitConfig::new(2).with_states(1).init(device);
        model.relation_projection.weight = Param::from_tensor(tensor(&base, [2, 1], device));
        for endpoint in &mut model.endpoints {
            endpoint.weight = Param::from_tensor(tensor(&[1.0, 0.0], [2, 1], device));
        }
        let mut context = packed_numerical_context(device);
        // `values` is a concatenation intermediate whose adjoint is consumed by
        // backward. Make the tested source coordinates retained gradient leaves.
        context.values = context.values.detach().require_grad();
        let relation = tensor(&neural, [1, 1, 2], device);
        let tokens = std::array::from_fn(|_| tensor(&[0.0, 0.0, 0.0, f64::NEG_INFINITY], [1, 1, 4], device));
        let empty = CircuitEvidence::empty(1, 1, device);
        let call = model.call(tensor(&[0.0, 0.0], [1, 1, 2], device), relation.clone(), &tokens,
            &model.endpoint_tables(&context),&relation_vectors(&model,2),&full_relation_domain(&context,2),&Tensor::ones([1,1],device),&empty);
        let (r, endpoints) = call.prepared(&empty).conditional_log_marginals(false);
        let normalizer = (1.0 + 1.0f64.exp()).ln();
        for marginal in std::iter::once(r).chain(endpoints) {
            let actual = host(&marginal);
            close(actual[0], -normalizer, 2e-5);
            close(actual[1], 1.0-normalizer, 2e-5);
            assert!(actual[2..].iter().all(|&value| value == f64::NEG_INFINITY));
        }
        let selected = event(&[[1, 1, 0, 0, 0]], [true, true, false, false, false], device);
        let loss = call.joint_nll_from_call(&selected, &empty).0;
        close(host(&loss)[0], 2.0*(normalizer-1.0), 2e-5);
        let gradients = loss.backward();
        let probability = 1.0/(1.0+1.0f64.exp());
        for (actual, expected) in host(&relation.grad(&gradients).unwrap()).into_iter()
            .zip([probability, -probability]) { close(actual, expected, 2e-5); }
        close(host(&model.endpoints[0].weight.val().grad(&gradients).unwrap())[0], -probability, 2e-5);
        let source = host(&context.values.grad(&gradients).unwrap());
        close(source[0], probability, 2e-5);
        close(source[2], -probability, 2e-5);
        assert_eq!(&source[4..6], &[0.0, 0.0], "foreign packed content has no local-normalizer adjoint");
    }
    fn raw_combination_support_case(device:&Device) {
        raw_combination_at_values_case(device,[-1.0e8,0.0],[1.0e8,1.0]);
        raw_combination_at_values_case(device,[0.0,1.0],[1.0e8,1.0e8]);
    }

    fn rare_conditioning_case(device: &Device) {
        for observed in [false, true] {
            let mut model = JointCircuitConfig::new(2).with_states(2).init(device);
            model.relation_projection.weight = Param::from_tensor(tensor(&[0.0; 4], [2, 2], device));
            for endpoint in &mut model.endpoints {
                endpoint.weight = Param::from_tensor(tensor(&[0.0; 4], [2, 2], device));
            }
            let context = packed_numerical_context(device);
            let relation = tensor(&[0.0, 0.0], [1, 1, 2], device);
            let mut tokens = std::array::from_fn(|_| tensor(&[0.0, 0.0, 0.0, f64::NEG_INFINITY], [1, 1, 4], device));
            tokens[0] = tensor(&[-1.0e8, 0.0, f64::NEG_INFINITY, f64::NEG_INFINITY], [1, 1, 4], device);
            let supplied = evidence([0; 5], [false, observed, false, false, false], device);
            let call = model.call(tensor(&[0.0, 0.0], [1, 1, 2], device), relation.clone(), &tokens,
                &model.endpoint_tables(&context),&relation_vectors(&model,2),&full_relation_domain(&context,2),&Tensor::ones([1,1],device),&supplied);
            if observed { close(host(&call.log_evidence(&supplied))[0], -1.0e8, 2e-5); }
            let posterior = host(&call.prepared(&supplied).conditional_log_marginals(false).0);
            for value in posterior { close(value, -2.0f64.ln(), 2e-5); }
            let mask = [true, !observed, false, false, false];
            let target = event(&[[1, 0, 0, 0, 0]], mask, device);
            let prepared = call.prepare_events(&target, &supplied);
            let loss = prepared.weighted_sum(call.joint_event_nll_prepared(&prepared, &call.loss_log_evidence(&supplied)));
            close(host(&loss)[0], if observed { 2.0f64.ln() } else { 1.0e8 }, 2e-5);
            let gradients = loss.backward();
            for (actual, expected) in host(&relation.grad(&gradients).unwrap()).into_iter()
                .zip([0.5, -0.5]) { close(actual, expected, 2e-5); }
            let endpoint_gradient = tokens[0].grad(&gradients).map(|value|host(&value)).unwrap_or_else(||vec![0.0;4]);
            let expected = if observed { [0.0; 4] } else { [-1.0, 1.0, 0.0, 0.0] };
            for (actual, expected) in endpoint_gradient.into_iter().zip(expected) { close(actual, expected, 2e-5); }
            let union = event(&[[0; 5], [1, 0, 0, 0, 0]], mask, device);
            close(host(&call.joint_event_nll(&union, &supplied))[0], if observed { 0.0 } else { 1.0e8 }, 2e-5);
            if observed {
                let candidate = boolean(vec![true, false, false, false, false], [1, 1, 5], device);
                for draw in [0.25, 0.75] {
                    let uniforms = Tensor::full([1, 1, 5], draw, device);
                    let sampled = call.prepared_decisions(&supplied).sample(&candidate, &uniforms);
                    assert_eq!(host_int(&sampled.values)[0], if draw < 0.5 { 0 } else { 1 });
                    assert!(sampled.valid.to_data().try_to_vec_as::<bool>().unwrap()[0]);
                    let endpoints = evidence([0; 5], [false, true, true, true, true], device);
                    let prepared = call.prepared_decisions(&endpoints);
                    let generic = prepared.sample(&candidate, &uniforms);
                    let optimized = prepared.sample_observed_endpoints(&uniforms);
                    assert_eq!(host_int(&generic.values), host_int(&optimized.values));
                    assert_eq!(host_int(&optimized.values)[0], if draw < 0.5 { 0 } else { 1 });
                }
            }
        }
    }

    fn basis_context(hidden:usize,device:&Device)->SourcePointerContext {
        let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]],2),&[vec![1]]).unwrap();
        let source=(0..2*hidden).map(|index|if index/hidden==index%hidden{1.0}else{0.0}).collect::<Vec<_>>();
        let none=(0..hidden).map(|index|if index==2{1.0}else{0.0}).collect::<Vec<_>>();
        SourcePointerContext::new(&plan,tensor(&source,[1,2,hidden],device),&[
            SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],
            tensor(&none,[hidden],device)).unwrap()
    }

    fn internal_rare_paths_case(device:&Device) {
        let scale=1.0e8;
        let mut model=JointCircuitConfig::new(2).with_states(2).init(device);
        model.transition_log_weights=Param::from_tensor(log_weights(&[0.0,-scale,-scale,0.0],[2,2],device));
        model.relation_projection.weight=Param::from_tensor(tensor(&[0.0,-scale,-scale,0.0],[2,2],device));
        for endpoint in &mut model.endpoints {
            endpoint.weight=Param::from_tensor(tensor(&[0.0,-scale,-scale,0.0],[2,2],device));
        }
        model.endpoints[1].weight=Param::from_tensor(tensor(&[-scale,0.0,0.0,-scale],[2,2],device));
        let context=basis_context(2,device);
        let relation=tensor(&[0.0,0.0],[1,1,2],device);
        let tokens=std::array::from_fn(|_|tensor(&[0.0,0.0,f64::NEG_INFINITY],[1,1,3],device));
        let supplied=evidence([0;5],[false,true,true,false,false],device);
        let call=model.call(tensor(&[0.0,0.0],[1,1,2],device),relation,&tokens,
            &model.endpoint_tables(&context),&relation_vectors(&model,2),&full_relation_domain(&context,2),&Tensor::ones([1,1],device),&supplied);
        // Three equally rare paths survive: (R0,OS0), (R0,OS1), (R1,OS1).
        // The middle transition's low state has an ln2 residual which becomes
        // decisive only after the next, opposing observed endpoint emission.
        let (relation,endpoints)=call.prepared(&supplied).conditional_log_marginals(false);
        for (actual,expected) in host(&relation).into_iter().zip([(2.0f64/3.0).ln(),(1.0f64/3.0).ln()]) {
            close(actual,expected,2e-5);
        }
        let object=host(&endpoints[2]);
        close(object[0],(1.0f64/3.0).ln(),2e-5);
        close(object[1],(2.0f64/3.0).ln(),2e-5);
        let candidate=boolean(vec![true,false,false,true,false],[1,1,5],device);
        let decision=call.prepared_decisions(&supplied);
        for (draw,expected) in [(0.6,0),(0.8,1)] {
            let proposal=decision.sample(&candidate,&tensor(&[draw,0.5,0.5,0.4,0.5],[1,1,5],device));
            let values=host_int(&proposal.values);
            assert_eq!(values[0],expected);
            assert_eq!(values[3],expected);
            assert!(proposal.valid.to_data().try_to_vec_as::<bool>().unwrap()[0]);
            let dependence=host(&decision.absolute_dependence(&proposal.values,&candidate));
            close(dependence[0],1.5f64.ln(),2e-5);
            close(dependence[3],1.5f64.ln(),2e-5);
        }
        let loss=call.joint_nll_from_call(&event(&[[1,0,0,0,0]],[true,false,false,false,false],device),&supplied).0;
        close(host(&loss)[0],3.0f64.ln(),2e-5);
        let gradients=loss.backward();
        for (actual,expected) in host(&model.initial_log_weights.val().grad(&gradients).unwrap()).into_iter()
            .zip([2.0/3.0,-2.0/3.0]) {close(actual,expected,2e-5);}
        for (actual,expected) in host(&model.transition_log_weights.val().grad(&gradients).unwrap()).into_iter()
            .zip([-1.0/3.0,1.0/3.0,0.0,0.0]) {close(actual,expected,2e-5);}
    }

    fn anti_aligned_union_offsets_case(device:&Device) {
        let mut model=JointCircuitConfig::new(3).with_states(2).init(device);
        model.initial_log_weights=Param::from_tensor(tensor(&[0.25f64.ln(),0.75f64.ln()],[2],device));
        model.transition_log_weights=Param::from_tensor(log_weights(&[0.0,-80.0,-80.0,0.0],[2,2],device));
        model.relation_projection.weight=Param::from_tensor(tensor(&[0.0;6],[3,2],device));
        for endpoint in &mut model.endpoints {
            endpoint.weight=Param::from_tensor(tensor(&[0.0;6],[3,2],device));
        }
        model.endpoints[0].weight=Param::from_tensor(tensor(&[0.0,0.0,0.0,-80.0,-80.0,0.0],[3,2],device));
        model.endpoints[1].weight=Param::from_tensor(tensor(&[-80.0,0.0,0.0,0.0,0.0,-80.0],[3,2],device));
        let context=basis_context(3,device);
        let mut tokens=std::array::from_fn(|_|tensor(&[0.0,0.0,0.0],[1,1,3],device));
        tokens[0]=tensor(&[-1.0e8,0.0,0.0],[1,1,3],device);
        tokens[1]=tensor(&[0.0,-1.0e8,0.0],[1,1,3],device);
        let empty=CircuitEvidence::empty(1,1,device);
        let call=model.call(tensor(&[0.0;3],[1,1,3],device),tensor(&[0.0;2],[1,1,2],device),&tokens,
            &model.endpoint_tables(&context),&relation_vectors(&model,2),&full_relation_domain(&context,2),&Tensor::ones([1,1],device),&empty);
        let union=event(&[[0,0,0,0,0],[0,1,1,0,0]],[false,true,true,false,false],device);
        let loss=call.joint_nll_from_call(&union,&empty).0;
        close(host(&loss)[0],1.0e8,2e-5);
        let gradients=loss.backward();
        for value in host(&model.initial_log_weights.val().grad(&gradients).unwrap()) {close(value,0.0,2e-5);}
        for (actual,expected) in host(&tokens[0].grad(&gradients).unwrap()).into_iter()
            .zip([-0.75,0.0,0.75]) {close(actual,expected,2e-5);}
        for (actual,expected) in host(&tokens[1].grad(&gradients).unwrap()).into_iter()
            .zip([0.0,-0.25,0.25]) {close(actual,expected,2e-5);}
    }

    #[test]
    fn joint_circuit_internal_rare_paths_preserve_conditional_odds_samples_and_gradients_cpu() {
        internal_rare_paths_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_anti_aligned_rare_union_preserves_responsibility_gradients_cpu() {
        anti_aligned_union_offsets_case(&Device::ndarray().autodiff());
    }

    #[test]
    fn joint_circuit_raw_combination_preserves_legal_and_cross_potential_differences_cpu() {
        raw_combination_support_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_rare_conditioning_marginals_union_nll_gradients_and_samples_cpu() {
        rare_conditioning_case(&Device::ndarray().autodiff());
    }

    #[test]
    fn joint_circuit_eq11_row_sensitive_homogeneous_transition_cpu() {
        grouped_homogeneous_case(&Device::ndarray().autodiff());
    }
    #[test]
    fn joint_circuit_unrestricted_dynamic_range_gradients_union_and_zero_mass_cpu() {
        unrestricted_leaves_case(&Device::ndarray().autodiff());
    }

    #[test]
    fn schema_domain_masks_actual_joint_nll_gradients_and_exact_samples() {
        let device=Device::ndarray().autodiff();
        let mut model=JointCircuitConfig::new(2).with_states(2).init(&device);
        model.relation_projection.weight=Param::from_tensor(Tensor::zeros([2,2],&device));
        for endpoint in &mut model.endpoints {
            endpoint.weight=Param::from_tensor(Tensor::zeros([2,2],&device));
        }
        let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]],2),&[vec![1]]).unwrap();
        let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1])],3,0,&device).unwrap();
        let (_,context,inputs)=fixture_with_inputs(&model,&device);
        let relation=tensor(&[-0.4,0.6,1000.0],[1,1,3],&device);
        let supplied=CircuitEvidence::empty(1,1,&device);
        let call=model.call(inputs.hidden,domains.mask_logits(relation.clone()),&inputs.tokens,
            &model.endpoint_tables(&context),&relation_vectors(&model,3),&domains,&Tensor::ones([1,1],&device),&supplied);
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
    fn linear_without_bias(parameters: &[f64], input: [f64; 2]) -> [f64; 2] {
        std::array::from_fn(|state| input[0] * parameters[state] + input[1] * parameters[2 + state])
    }
    fn linear(parameters: &[f64], input: [f64; 2]) -> [f64; 2] {
        let product = linear_without_bias(parameters, input);
        std::array::from_fn(|state| product[state] + parameters[4 + state])
    }
    struct Dense {
        entries: Vec<([usize; 5], f64)>,
    }
    impl Dense {
        // Independent FP64 enumeration over all 3^5 value tuples and 2^5 state paths.
        // It starts from raw parameters/logits, not circuit messages or normalizers.
        fn new(theta: &[f64]) -> Self { Self::with_inputs(theta, HIDDEN, SOURCE, LOGITS) }
        fn with_inputs(theta: &[f64], hidden: [f64; 2], source: [[f64; 2]; 3], logits: [[f64; 3]; 5]) -> Self {
            Self::with_relations(theta,hidden,source,logits,RELATIONS)
        }
        fn with_relations(theta:&[f64],hidden:[f64;2],source:[[f64;2];3],logits:[[f64;3];5],relations:[[f64;2];3])->Self {
            let factorized: [Vec<f64>; 5] = std::array::from_fn(|field| softmax(&logits[field]));
            let mut leaves = [[[0.0; 3]; 2]; 5];
            for field in 0..5 { for state in 0..2 {
                let terms: [f64; 3] = std::array::from_fn(|value| {
                    if field == 0 { linear_without_bias(&theta[..4],relations[value])[state] }
                        else { linear_without_bias(&theta[4 + (field - 1) * 4..8 + (field - 1) * 4], source[value])[state] }
                });
                let total: f64 = (0..3).map(|value| factorized[field][value] * terms[value].exp()).sum();
                for value in 0..3 { leaves[field][state][value] = factorized[field][value] * terms[value].exp() / total; }
            }}
            let root_gate = linear(&theta[26..32], hidden);
            let initial = softmax(&[theta[20] + root_gate[0], theta[21] + root_gate[1]]);
            let transition_gate = theta[32] * hidden[0] + theta[33] * hidden[1] + theta[34];
            let transitions: [[[f64; 2]; 2]; 4] = std::array::from_fn(|_| std::array::from_fn(|from| {
                softmax(&[theta[22 + from * 2] + transition_gate,
                    theta[23 + from * 2] + transition_gate]).try_into().unwrap()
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
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2], vec![2]], 2),
            &[vec![2], vec![2]]).unwrap();
        let context = SourcePointerContext::new(&plan, tensor(&SOURCE[..2].concat().repeat(2), [2, 2, 2], device), &[
            SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] },
            SourcePointerDocument { row: 1, document: 0, first_token: 0, text: "xy", token_offsets: &[(0, 1), (1, 2)] },
        ], tensor(&SOURCE[2], [2], device)).unwrap();
        let call = model.call(tensor(&HIDDEN.repeat(4), [2, 2, 2], device),
            tensor(&LOGITS[0].repeat(4), [2, 2, 3], device),
            &std::array::from_fn(|field| tensor(&LOGITS[field + 1].repeat(4), [2, 2, 3], device)),
            &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([2,2],device),&CircuitEvidence::empty(2,2,device));
        assert_eq!(call.leaves[0].table.log_weights.dims(), [1, 3, 2]);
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
        assert_eq!(view.leaves[0].table.log_weights.dims(), [1, 3, 2]);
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
                &model.endpoint_tables(&context),&inputs.definitions,&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&supplied);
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
            let mut actual = grad(&model.relation_projection.weight.val());
            for endpoint in &model.endpoints {
                actual.extend(grad(&endpoint.weight.val()));
            }
            actual.extend(grad1(&model.initial_log_weights.val()));
            actual.extend(grad(&model.transition_log_weights.val()));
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
            let definitions_gradient=grad(&inputs.definitions);
            for index in 0..6 {
                let mut plus=RELATIONS;plus[index/2][index%2]+=1e-5;
                let mut minus=RELATIONS;minus[index/2][index%2]-=1e-5;
                close(definitions_gradient[index],
                    (objective(Dense::with_relations(&theta,HIDDEN,SOURCE,LOGITS,plus))
                        -objective(Dense::with_relations(&theta,HIDDEN,SOURCE,LOGITS,minus)))/2e-5,8e-5);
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
            assert!(actual[4..20].iter().any(|value| value.abs() > 1e-6), "content tables remain trainable");
            if supervised[0] {
                assert!(grad3(&inputs.relation).iter().any(|value| value.abs() > 1e-5));
                assert!(actual[..4].iter().any(|value| value.abs() > 1e-6));
                assert!(actual[26..32].iter().any(|value| value.abs() > 1e-6));
            }
        }
        let model = make_model(&theta, device);
        let (call, _) = fixture(&model, device);
        let supplied = evidence([0; 5], [false, true, false, false, false], device);
        let marginal = call.conditional_log_marginals(&supplied, true).0.slice([0..1, 0..1, 2..3]).sum();
        let gradients = marginal.backward();
        let actual = host(&model.relation_projection.weight.val().grad(&gradients).unwrap());
        for index in 0..4 {
            let mut plus = theta.clone(); plus[index] += 1e-5;
            let mut minus = theta.clone(); minus[index] -= 1e-5;
            let known = [false, true, false, false, false];
            close(actual[index], (Dense::new(&plus).marginal(0, [0; 5], known, true)[2]
                - Dense::new(&minus).marginal(0, [0; 5], known, true)[2]) / 2e-5, 8e-5);
        }
    }

    fn identity_case(device: &Device) {
        let mut product = JointCircuitConfig::new(2).with_states(2).init(device);
        product.relation_projection.weight = Param::from_tensor(Tensor::zeros([2, 2], device));
        for endpoint in &mut product.endpoints {
            endpoint.weight = Param::from_tensor(Tensor::zeros([2, 2], device));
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
                &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&supplied);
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
            assert!(host(&model.transition_log_weights.val().grad(&gradients).unwrap()).iter().any(|value| value.abs() > 1e-7));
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
                let mut parameters = host(&model.relation_projection.weight.val().grad(&gradients).unwrap());
                for endpoint in &model.endpoints {
                    parameters.extend(host(&endpoint.weight.val().grad(&gradients).unwrap()));
                }
                parameters.extend(host(&model.initial_log_weights.val().grad(&gradients).unwrap()));
                parameters.extend(host(&model.transition_log_weights.val().grad(&gradients).unwrap()));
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
            &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&supplied);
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
            let call=model.call(hidden.clone(),relation.clone(),&tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),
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
            let mut parameter_gradient = host(&model.relation_projection.weight.val().grad(&gradients).unwrap());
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
            let call=model.call(inputs.hidden.clone(),relation,&tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&supplied);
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
        let call=model.call(inputs.hidden,relation,&inputs.tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,1],device),&supplied);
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
            let call=model.call(hidden,relation,&tokens,&tables,&relation_vectors(&model,3),&full_relation_domain(&context,3),&valid,&supplied);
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
    fn joint_circuit_projected_semantic_relations_handle_all_axes_cpu() {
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
        let mut dependent=vec![0.0;35];
        for field in 0..2 {dependent[4+field*4..8+field*4].copy_from_slice(&[2.0,-2.0,-1.0,1.0]);}
        dependent[22..26].copy_from_slice(&[3.0,-3.0,-3.0,3.0]);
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
        let actual = host(&model.relation_projection.weight.val().grad(&gradients).unwrap());
        let reference = make_model(&parameters(), device);
        let (reference_call, _) = fixture(&reference, device);
        let gradients = reference_call.joint_nll_from_call(&gold(device), &single).0.backward();
        for (actual, expected) in actual.into_iter().zip(host(&reference.relation_projection.weight.val().grad(&gradients).unwrap())) {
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
            &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,2],device),&CircuitEvidence::empty(1,2,device));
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
            &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,2],&device),&supplied);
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
    fn scalar_messages(call: &CircuitCall, evidence: &CircuitEvidence, scaled: bool) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
        let states = call.shape().2;
        let (emissions, offsets) = call.scaled_emissions_using(&call.evidence(evidence), true);
        let offset = if scaled { 0.0 } else { offsets.iter().map(|value|host(value)[0]).sum() };
        let emissions = emissions.each_ref().map(host_log);
        let transitions: [Vec<f64>;4] = std::array::from_fn(|edge| {
            let energy=host_log(&call.transitions[edge]);
            let normalizer=host_log(&call.transition_normalizers[edge]);
            energy.into_iter().enumerate().map(|(index,value)|value-normalizer[index/states]).collect()
        });
        let mut forward = vec![host_log(&call.initial)];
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
        (forward, backward, log_mass + offset)
    }
    fn fused_consumers_case(device: &Device) {
        let states = 64;
        let mut model = JointCircuitConfig::new(2).with_states(states).init(device);
        model.initial_log_weights = Param::from_tensor(log_weights(&(0..states).map(|i| (i % 17) as f64 / -9.0).collect::<Vec<_>>(), [states], device));
        model.transition_log_weights = Param::from_tensor(log_weights(&(0..states * states)
            .map(|i| ((i * 13 % 71) as f64 - 35.0) / 11.0).collect::<Vec<_>>(), [states, states], device));
        let (call, _, inputs) = fixture_with_inputs(&model, device);
        let supplied = evidence([0; 5], [false, true, false, false, false], device);
        for known in [[false; 5], [false, true, true, true, true], [true; 5]] {
            let e = evidence(GOLD[0], known, device);
            let (forward, backward, log_mass) = scalar_messages(&call, &e, true);
            let prepared = call.prepared(&e);
            close(host(&call.log_evidence(&e))[0], scalar_messages(&call, &e, false).2, 4e-5);
            close(host(&prepared.log_evidence(false))[0], log_mass, 4e-5);
            assert!(!prepared.log_evidence(true).is_tracked());
            for field in 0..5 {
                for (actual, &expected) in host_log(&prepared.forward[field]).iter().zip(&forward[field]) { close(*actual, expected, 4e-5); }
                for (actual, &expected) in host_log(&prepared.backward[field]).iter().zip(&backward[field]) { close(*actual, expected, 4e-5); }
            }
            let conditioned=call.evidence(&e);
            let reference_offsets=call.scaled_emissions_using(&conditioned,false).1;
            let offsets=call.conditioning_offsets(&conditioned);
            let bits=|value:&Tensor<3>|value.to_data().try_to_vec_as::<f32>().unwrap()
                .into_iter().map(f32::to_bits).collect::<Vec<_>>();
            for field in 0..CIRCUIT_FIELDS {
                assert_eq!(bits(&offsets[field]),bits(&reference_offsets[field]),"conditioning coordinate bits");
                assert!(!offsets[field].is_tracked(),"conditioning coordinates must not retain ancestry");
            }
            let relation = call.relation_given_spans(&e);
            let detached_relation=call.detach().relation_given_spans(&e);
            assert!(!detached_relation.is_tracked(),"readout-only circuit must not retain parameter ancestry");
            for (actual,expected) in host(&detached_relation).into_iter().zip(host(&relation)) {
                close(actual,expected,5e-5);
            }
            let mut spans = known; spans[0] = false;
            let (_, backward, _) = scalar_messages(&call, &evidence(GOLD[0], spans, device), true);
            let initial = host_log(&call.initial);
            let weights: Vec<_> = initial.iter().zip(&backward[0]).map(|(a, b)| a + b).collect();
            let normalizer = scalar_logsumexp(&weights);
            let probability = host(&call.leaves[0].log_potential);
            let leaf_normalizer = host(&call.leaves[0].log_normalizer);
            let leaf_maximum = host(&call.leaves[0].normalizer_maximum);
            let table = host(&call.leaves[0].table.log_weights);
            for (value, actual) in host(&relation).into_iter().enumerate() {
                let expected = scalar_logsumexp(&(0..states).map(|s|
                    ((probability[value] + table[value * states + s]) - leaf_maximum[s])
                        + (weights[s] - normalizer - leaf_normalizer[s])).collect::<Vec<_>>());
                close(actual, expected, 5e-5);
            }
        }
        let denominator = scalar_messages(&call, &supplied, false).2;
        let numerator = scalar_logsumexp(&GOLD.iter().map(|&tuple|
            scalar_messages(&call, &evidence(tuple, [true; 5], device), false).2).collect::<Vec<_>>());
        let prepared_events = call.prepare_events(&gold(device), &supplied);
        let masked = call.with_gradient_evidence(&supplied);
        let loss = masked.joint_event_nll_prepared(&prepared_events, &masked.loss_log_evidence(&supplied));
        close(host(&loss)[0], denominator - numerator, 5e-5);
        let gradients = loss.sum().backward();
        assert!(host(&model.transition_log_weights.val().grad(&gradients).unwrap()).iter().all(|v| v.is_finite()));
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
            empty.initial = LogValue::from_tensor(Tensor::zeros([batch, queries, states], device));
            empty.transitions = std::array::from_fn(|_| LogValue::from_tensor(Tensor::zeros([batch, queries, states, states], device)));
            empty.transition_normalizers = std::array::from_fn(|_| LogValue::from_tensor(Tensor::zeros([batch, queries, states, 1], device)));
            empty.missing = boolean(Vec::new(), [batch, queries, 1], device);
            empty.query_documents = std::sync::Arc::new(vec![std::sync::Arc::new(Vec::new()); batch]);
            for leaf in &mut empty.leaves {
                leaf.neural_logits = Tensor::zeros([batch, queries, 3], device);
                leaf.log_potential = Tensor::zeros([batch, queries, 3], device);
                leaf.normalizer_maximum = Tensor::zeros([batch, queries, states], device);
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
    #[ignore = "GPU backend; requires DRE_TEST_GPU=1"]
    fn joint_circuit_eq11_unrestricted_leaves_and_zero_mass_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        grouped_homogeneous_case(&device);
        unrestricted_leaves_case(&device);
        raw_combination_support_case(&device);
        rare_conditioning_case(&device);
        internal_rare_paths_case(&device);
        anti_aligned_union_offsets_case(&device);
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

    mod weighted_tests {
        use super::*;

        impl Dense {
            fn weighted_mass(&self,weights:[[f64;3];5],values:[usize;5],known:[bool;5])->f64 {
                self.entries.iter().filter(|(candidate,_)|(0..5).all(|field|!known[field]||candidate[field]==values[field]))
                    .map(|(candidate,probability)|probability*(0..5).map(|field|weights[field][candidate[field]]).product::<f64>()).sum()
            }
            fn weighted_marginal(&self,weights:[[f64;3];5],field:usize,values:[usize;5],mut known:[bool;5],exclude_own:bool)->Vec<f64> {
                if exclude_own {known[field]=false;}
                let denominator=self.weighted_mass(weights,values,known);
                (0..3).map(|value| {
                    if denominator==0.0||(known[field]&&values[field]!=value) {return f64::NEG_INFINITY;}
                    let mut candidate=values;candidate[field]=value;let mut selected=known;selected[field]=true;
                    (self.weighted_mass(weights,candidate,selected)/denominator).ln()
                }).collect()
            }
            fn weighted_event_nll(&self,weights:[[f64;3];5],alternatives:&[[usize;5]],supervised:[bool;5],values:[usize;5],known:[bool;5])->f64 {
                let numerator:f64=self.entries.iter().filter(|(candidate,_)| {
                    (0..5).all(|field|!known[field]||candidate[field]==values[field])
                        &&alternatives.iter().any(|target|(0..5).all(|field|!supervised[field]||candidate[field]==target[field]))
                }).map(|(candidate,probability)|probability*(0..5).map(|field|weights[field][candidate[field]]).product::<f64>()).sum();
                -(numerator/self.weighted_mass(weights,values,known)).ln()
            }
        }
        fn log_weights(weights:[[f64;3];5],device:&Device)->[Option<Tensor<3>>;5] {
            std::array::from_fn(|field|Some(tensor(&weights[field].map(f64::ln),[1,1,3],device)))
        }
        const WEIGHTS:[[[f64;3];5];3]=[
            [[1.0,0.2,3.0],[0.5,1.0,1e-3],[2.0;3],[1e-6,1.0,0.7],[0.3,0.3,1.0]],
            [[1.0,2.061e-9,2.061e-9],[2.061e-9,1.0,2.061e-9],[1.0;3],[2.061e-9,2.061e-9,1.0],[1.0,1.0,2.061e-9]],
            [[1.0;3];5],
        ];

        #[test]
        fn joint_circuit_weighted_evidence_matches_fp64_masses_marginals_events_and_limits_cpu() {
            let device=Device::ndarray().autodiff();let theta=parameters();let model=make_model(&theta,&device);
            let (call,_)=fixture(&model,&device);let dense=Dense::new(&theta);let values=[1,1,0,1,2];
            for weights in WEIGHTS {
                let weighted=call.weighted(&log_weights(weights,&device));
                for mask in 0..32 {
                    let known=std::array::from_fn(|field|mask&(1<<field)!=0);let supplied=evidence(values,known,&device);
                    close(host(&weighted.log_evidence(&supplied))[0],dense.weighted_mass(weights,values,known).ln(),5e-5);
                    let prepared=weighted.prepared(&supplied);
                    for exclude in [false,true] {
                        let (relation,endpoints)=prepared.conditional_log_marginals(exclude);
                        let logs=[relation,endpoints[0].clone(),endpoints[1].clone(),endpoints[2].clone(),endpoints[3].clone()];
                        for field in 0..5 {
                            let actual=host(&logs[field]);
                            for (actual,expected) in actual.iter().copied().zip(dense.weighted_marginal(weights,field,values,known,exclude)) {
                                close(actual,expected,5e-5);
                            }
                            close(actual.iter().map(|value|value.exp()).sum(),1.0,3e-5);
                        }
                    }
                }
                for (alternatives,supervised,known) in [
                    (vec![[0,1,0,1,2],[2,2,1,0,2]],[true;5],[false;5]),
                    (vec![[0,1,0,1,2]],[true;5],[false,true,false,false,false]),
                    (vec![[1,0,2,0,2]],[true,false,false,true,true],[false;5]),
                ] {
                    close(host(&weighted.joint_event_nll(&event(&alternatives,supervised,&device),&evidence(values,known,&device)))[0],
                        dense.weighted_event_nll(weights,&alternatives,supervised,values,known),5e-5);
                }
            }
            let empty=CircuitEvidence::empty(1,1,&device);
            let ones=call.weighted(&log_weights(WEIGHTS[2],&device));
            let (actual,actual_tokens)=ones.conditional_log_marginals(&empty,false);
            let (plain,plain_tokens)=call.conditional_log_marginals(&empty,false);
            for (actual,plain) in [actual].into_iter().chain(actual_tokens).zip([plain].into_iter().chain(plain_tokens)) {
                for (actual,plain) in host(&actual).into_iter().zip(host(&plain)) {close(actual,plain,1e-6);}
            }
            let product=std::array::from_fn(|field|std::array::from_fn(|value|WEIGHTS[0][field][value]*WEIGHTS[1][field][value]));
            let twice=call.weighted(&log_weights(WEIGHTS[0],&device)).weighted(&log_weights(WEIGHTS[1],&device));
            close(host(&twice.log_evidence(&empty))[0],dense.weighted_mass(product,[0;5],[false;5]).ln(),5e-5);
            let target=[2,1,0,2,2];
            for other in [(-40.0f64).exp(),0.0] {
                let weights=std::array::from_fn(|field|std::array::from_fn(|value|if value==target[field] {1.0}else{other}));
                let exact=call.weighted(&log_weights(weights,&device));
                close(host(&exact.log_evidence(&empty))[0],host(&call.log_evidence(&evidence(target,[true;5],&device)))[0],1e-5);
                let draws=exact.sample_stratified(&empty,&tensor(&[0.3;5],[1,1,5],&device),4);
                assert_eq!(host_int(&draws.values),target.map(|value|value as i64).repeat(4));
            }
            let mut zero=WEIGHTS[0];zero[2]=[0.0;3];let impossible=call.weighted(&log_weights(zero,&device));
            assert_eq!(host(&impossible.log_evidence(&empty))[0],f64::NEG_INFINITY);
            let (relation,_)=impossible.prepared(&empty).conditional_log_marginals(false);
            assert!(host(&relation).iter().all(|&value|value==f64::NEG_INFINITY));
            let draws=impossible.sample_stratified(&empty,&tensor(&[0.5;5],[1,1,5],&device),4);
            assert_eq!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![false;4]);
            let joined=CircuitCall::cat_rows(&[call.weighted(&log_weights(WEIGHTS[0],&device)),call.clone()]);
            let masses=host(&joined.log_evidence(&CircuitEvidence::empty(2,1,&device)));
            close(masses[0],dense.weighted_mass(WEIGHTS[0],[0;5],[false;5]).ln(),5e-5);close(masses[1],0.0,3e-6);
            close(host(&joined.slot_view(0,0..1).log_evidence(&empty))[0],masses[0],1e-6);
            let detached=joined.detach();
            assert!(!detached.log_evidence(&CircuitEvidence::empty(2,1,&device)).is_tracked());
            assert_eq!(host(&detached.log_evidence(&CircuitEvidence::empty(2,1,&device))),masses);
        }

        #[test]
        fn joint_circuit_weighted_all_one_evidence_matches_unweighted_values_and_gradients_cpu() {
            let device=Device::ndarray().autodiff();
            let snapshot=|weighted:bool,known:[bool;5],objective:usize| {
                let model=make_model(&parameters(),&device);let (_,context,inputs)=fixture_with_inputs(&model,&device);
                let supplied=evidence(GOLD[0],known,&device);
                let call=model.call(inputs.hidden.clone(),inputs.relation.clone(),&inputs.tokens,&model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),
                    &Tensor::ones([1,1],&device),&supplied);
                let call=if weighted {call.weighted(&log_weights([[1.0;3];5],&device))}else{call};
                let mass=call.log_evidence(&supplied);
                let (relation,tokens)=call.conditional_log_marginals(&supplied,true);
                let nll=call.joint_event_nll(&event(&GOLD,[true;5],&device),&supplied);
                let mut values=host(&mass);values.extend(host(&relation));
                for token in &tokens {values.extend(host(token));}
                values.extend(host(&nll));
                let objective=match objective {
                    0=>mass.sum(),
                    1=>tokens.into_iter().fold(relation.sum(),|sum,token|sum+token.sum()),
                    2=>nll.sum(),
                    _=>unreachable!(),
                };
                let gradients=objective.backward();
                let grad1=|value:&Tensor<1>|value.grad(&gradients).map(|gradient|host(&gradient))
                    .unwrap_or_else(||vec![0.0;value.dims().iter().product()]);
                let grad2=|value:&Tensor<2>|value.grad(&gradients).map(|gradient|host(&gradient))
                    .unwrap_or_else(||vec![0.0;value.dims().iter().product()]);
                let grad3=|value:&Tensor<3>|value.grad(&gradients).map(|gradient|host(&gradient))
                    .unwrap_or_else(||vec![0.0;value.dims().iter().product()]);
                let mut adjoints=grad2(&model.relation_projection.weight.val());
                for endpoint in &model.endpoints {adjoints.extend(grad2(&endpoint.weight.val()));}
                adjoints.extend(grad1(&model.initial_log_weights.val()));adjoints.extend(grad2(&model.transition_log_weights.val()));
                for gate in &model.gates {
                    adjoints.extend(grad2(&gate.weight.val()));adjoints.extend(grad1(&gate.bias.as_ref().unwrap().val()));
                }
                adjoints.extend(grad3(&inputs.hidden));adjoints.extend(grad3(&inputs.relation));
                for token in &inputs.tokens {adjoints.extend(grad3(token));}
                adjoints.extend(grad3(&context.values));
                (values,adjoints)
            };
            for known in [[false;5],[false,true,false,false,false],[true;5]] {for objective in 0..3 {
                let plain=snapshot(false,known,objective);let weighted=snapshot(true,known,objective);
                for (actual,expected) in weighted.0.into_iter().zip(plain.0) {close(actual,expected,3e-6);}
                assert_eq!(weighted.1.len(),plain.1.len());
                for (actual,expected) in weighted.1.into_iter().zip(plain.1) {close(actual,expected,3e-6);}
            }}
        }

        #[test]
        fn joint_circuit_weighted_evidence_gradients_match_fp64_finite_differences_cpu() {
            let device=Device::ndarray().autodiff();let theta=parameters();
            let alternatives=[[0,1,0,1,2],[2,2,1,0,2]];let known=[false,true,false,false,false];let values=[0,1,0,0,0];
            for weights in [WEIGHTS[0],WEIGHTS[1]] {
                let objective=|dense:Dense|dense.weighted_event_nll(weights,&alternatives,[true;5],values,known);
                let model=make_model(&theta,&device);let (_,context,inputs)=fixture_with_inputs(&model,&device);
                let supplied=evidence(values,known,&device);
                let evidence_weights=log_weights(weights,&device).map(|weight|weight.map(Tensor::require_grad));
                let call=model.call(inputs.hidden.clone(),inputs.relation.clone(),&inputs.tokens,&model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),
                    &Tensor::ones([1,1],&device),&supplied).weighted(&evidence_weights);
                let gradients=call.joint_nll_from_call(&event(&alternatives,[true;5],&device),&supplied).0.backward();
                let actual=host(&model.relation_projection.weight.val().grad(&gradients).unwrap());
                for index in 0..4 {
                    let mut plus=theta.clone();plus[index]+=1e-5;let mut minus=theta.clone();minus[index]-=1e-5;
                    close(actual[index],(objective(Dense::new(&plus))-objective(Dense::new(&minus)))/2e-5,8e-5);
                }
                for field in 0..5 {
                    let input=if field==0 {&inputs.relation}else{&inputs.tokens[field-1]};
                    let actual=input.grad(&gradients).map(|gradient|host(&gradient)).unwrap_or_else(||vec![0.0;3]);
                    let weight_gradient=host(&evidence_weights[field].as_ref().unwrap().grad(&gradients).unwrap());
                    for index in 0..3 {
                        let expected=if known[field] {0.0}else {
                            let mut plus=LOGITS;plus[field][index]+=1e-5;let mut minus=LOGITS;minus[field][index]-=1e-5;
                            (objective(Dense::with_inputs(&theta,HIDDEN,SOURCE,plus))-objective(Dense::with_inputs(&theta,HIDDEN,SOURCE,minus)))/2e-5
                        };
                        close(actual[index],expected,if known[field] {0.0}else{8e-5});
                        let mut plus=weights;plus[field][index]*=(1e-5f64).exp();
                        let mut minus=weights;minus[field][index]*=(-1e-5f64).exp();
                        let expected=(Dense::new(&theta).weighted_event_nll(plus,&alternatives,[true;5],values,known)
                            -Dense::new(&theta).weighted_event_nll(minus,&alternatives,[true;5],values,known))/2e-5;
                        close(weight_gradient[index],expected,8e-5);
                    }
                }
                // Rebuilding an observed-field gradient mask must retain its value evidence.
                let marginal=call.conditional_log_marginals(&supplied,true).0;
                for (actual,expected) in host(&marginal).into_iter().zip(Dense::new(&theta).weighted_marginal(weights,0,values,known,true)) {
                    close(actual,expected,5e-5);
                }
            }
        }

        #[test]
        fn joint_circuit_weighted_stratified_batched_triplets_match_fp64_chain_draws_cpu() {
            let device=Device::ndarray().autodiff();let theta=parameters();let model=make_model(&theta,&device);
            let (call,context,inputs)=fixture_with_inputs(&model,&device);let dense=Dense::new(&theta);
            let values=[1,1,0,1,2];let base=[0.95,0.8,0.5,0.2,0.0];
            for weights in WEIGHTS {for known in [[false;5],[false,true,false,false,false],[false,true,true,true,true],[true;5]] {
                let call=call.weighted(&log_weights(weights,&device));let supplied=evidence(values,known,&device);
                for samples in [1,2,4,7] {
                    let draws=call.sample_stratified(&supplied,&tensor(&base,[1,1,5],&device),samples);
                    assert_eq!(draws.values.dims(),[1,1,samples,5]);assert_eq!(draws.valid.dims(),[1,1,samples]);
                    assert_eq!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true;samples]);
                    let actual=host_int(&draws.values);
                    for sample in 0..samples {
                        let mut expected=values;let mut fixed=known;
                        let shifted=std::array::from_fn::<_,5,_>(|field| {
                            let value=base[field] as f32+(sample as f64/samples as f64) as f32;(value-value.floor()) as f64
                        });
                        for field in 0..5 {if !fixed[field] {
                            expected[field]=inverse_cdf(&dense.weighted_marginal(weights,field,expected,fixed,false),shifted[field]);fixed[field]=true;
                        }}
                        assert_eq!(&actual[sample*5..sample*5+5],&expected.map(|value|value as i64));
                        let direct=call.prepared_decisions(&supplied).sample(&boolean(vec![true;5],[1,1,5],&device),
                            &tensor(&shifted,[1,1,5],&device));
                        assert_eq!(&actual[sample*5..sample*5+5],host_int(&direct.values).as_slice());
                    }
                }
            }}
            // Exercise the B,Q,M ordering and padded rows without duplicating source tables per draw.
            let plan=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]],2),&[vec![2]]).unwrap();
            let context=context.for_plan(&plan).unwrap();
            let repeat=|value:Tensor<3>|Tensor::cat(vec![value.clone(),value],1);
            let supplied=CircuitEvidence::empty(1,2,&device);
            let row=model.call(repeat(inputs.hidden),repeat(inputs.relation),&inputs.tokens.map(repeat),
                &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,2],&device),&supplied);
            let mut packed=CircuitCall::cat_rows(&[row.clone(),row]);
            packed.missing=boolean(vec![false,false,false,true],[2,2,1],&device);
            let supplied=CircuitEvidence::empty(2,2,&device);
            let base=tensor(&[0.05,0.2,0.4,0.6,0.8,0.15,0.3,0.5,0.7,0.9,0.25,0.4,0.6,0.8,0.0,0.35,0.5,0.7,0.9,0.1],[2,2,5],&device);
            let draws=packed.sample_stratified(&supplied,&base,4);let actual=host_int(&draws.values);
            assert_eq!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap(),[vec![true;12],vec![false;4]].concat());
            for row in 0..2 {for query in 0..2 {for sample in 0..4 {
                if row==1&&query==1 {continue;}
                let view=packed.slot_view(row,query..query+1);let shifted=base.clone().slice([row..row+1,query..query+1,0..5]).add_scalar(sample as f64/4.0);
                let shifted=shifted.clone()-shifted.floor();
                let direct=view.prepared_decisions(&CircuitEvidence::empty(1,1,&device))
                    .sample(&boolean(vec![true;5],[1,1,5],&device),&shifted);
                let start=((row*2+query)*4+sample)*5;
                assert_eq!(&actual[start..start+5],host_int(&direct.values).as_slice());
            }}}
            let empty=packed.slot_view(0,0..0);
            let draws=empty.sample_stratified(&CircuitEvidence::empty(1,0,&device),&Tensor::zeros([1,0,5],&device),3);
            assert_eq!(draws.values.dims(),[1,0,3,5]);assert_eq!(draws.valid.dims(),[1,0,3]);
        }
    }

    mod shared_root_tests {
        use super::*;
        include!("joint_circuit_shared_root_tests.rs");
        include!("joint_circuit_supplied_span_tests.rs");
        include!("joint_circuit_positive_evidence_tests.rs");
        include!("gpu_raw_alias_tests.rs");

        fn bounded_event_snapshot(device:&Device,mode:usize,event_case:usize,rows:Option<usize>)
            ->(Vec<f64>,Vec<Option<Vec<f64>>>,Vec<i64>) {
            let device=device.clone();
            let model=make_model(&parameters(),&device);
            let (base,context,inputs)=two_slots(&model,&device);
            let mut padded=base.clone();
            padded.missing=boolean(vec![false,true],[1,2,1],&device);
            padded.query_documents=std::sync::Arc::new(vec![std::sync::Arc::new(
                vec![Some(0),if event_case==2 {Some(0)}else{None}])]);
            let transition=padded.transitions[0].clone()
                +tensor(&[0.3,-0.2,-0.1,0.4,-0.4,0.1,0.2,-0.3],[1,2,2,2],&device).detach();
            let normalizer=transition.clone().logsumexp(3);
            padded.transitions=std::array::from_fn(|_|transition.clone());
            padded.transition_normalizers=std::array::from_fn(|_|normalizer.clone());
            // Distinct row tables catch accidental source-row broadcasting.
            for field in 1..CIRCUIT_FIELDS {
                let leaf=&mut padded.leaves[field];
                let [rows,positions,states]=leaf.table.log_weights.dims();
                let shift=(0..rows*positions*states).map(|index|
                    ((field+index*3)%11) as f64/9.0-0.5).collect::<Vec<_>>();
                leaf.table.log_weights=leaf.table.log_weights.clone()+tensor(&shift,[rows,positions,states],&device).detach();
                let (maximum,normalizer,mass)=local_normalizer(LogValue::from_tensor(leaf.log_potential.clone()),leaf.table.log_weights.clone(),&leaf.domain.gpu);
                leaf.normalizer_maximum=maximum;leaf.log_normalizer=normalizer;leaf.log_total_mass=mass;
            }
            let call=CircuitCall::cat_rows(&[base,padded]);
            let weights=root_weights(&device).map(|value|value.map(|value|
                Tensor::cat(vec![value.clone(),value],0).detach().require_grad()));
            let delta=tensor(&[DELTA,DELTA].concat(),[2,2,3,2],&device);
            let pi=tensor(&[PI,PI].concat(),[2,1,3],&device);
            let mut root=call.with_document_root(pi.clone(),delta.clone());
            // Distinct byte aliases share token endpoints: both matching
            // inventory ranks must survive, with their own attached weights.
            let inventory=vec![[0,0,0,1],[0,0,1,2],[1,1,0,1]];
            let role_factors=std::array::from_fn(|role| {
                let values=if role==0 {[0.6f64.ln(),0.25f64.ln(),0.4f64.ln()]}
                    else{[0.7f64.ln(),0.3f64.ln(),0.2f64.ln()]};
                tensor(&values.repeat(4),[2,2,3],&device)
            });
            if mode!=0 {
                // Preserve the positive/EMPTY endpoint-likelihood split.
                root=root.weighted(&weights,0);
                if mode==2 {
                    root=root.with_supplied_spans(Some(SuppliedSpans::without_byte_evidence(
                        vec![vec![inventory.clone()],vec![inventory]],role_factors.clone(),0)));
                }
            }
            let mut conditioning_values=vec![0;20];
            let mut conditioning_known=vec![false;20];
            conditioning_values[0]=1;conditioning_known[0]=true;
            conditioning_values[1]=1;conditioning_known[1]=true;
            conditioning_values[11]=1;conditioning_known[11]=true;
            let conditioning=CircuitEvidence::from_host(conditioning_values,conditioning_known,2,2,&device);
            let known=if event_case==2 {vec![true;6*CIRCUIT_FIELDS]}else if event_case==1 {
                vec![true,true,true,true,true, true,false,false,false,false,
                    true,false,false,false,false, false,true,false,false,false,
                    false,false,false,false,true]
            }else {
                vec![true,true,true,true,true, true,true,true,true,true,
                    true,false,false,false,false, true,true,true,true,true, true,true,true,true,true]
            };
            let mut owners=vec![2,0,2,1,0,2,0];
            let mut coordinates=vec![1,0,0,1,1, 1,0,0,1,1, 2,1,1,0,0, 0,0,0,0,0,
                1,2,2,2,2, 2,1,1,0,0, 2,1,1,0,0];
            let mut groups=vec![0,1,0,2,3,4,1];
            let mut factor_values=vec![0.8f64.ln(),0.6f64.ln(),0.7f64.ln(),0.0,0.9f64.ln(),0.5f64.ln(),0.4f64.ln()];
            if event_case==2 {
                coordinates[3*CIRCUIT_FIELDS]=1; // Complete positive target, not canonical EMPTY.
                owners.push(3);coordinates.extend([1,0,0,1,1]);groups.push(5);
                factor_values.push(0.3f64.ln()); // Host-addressable but physically missing query.
            }
            let gold=JointGoldEvents::from_host(owners,coordinates,groups,known,if event_case==2 {6}else{5},&device);
            let factors=tensor(&factor_values,[factor_values.len()],&device);
            let prepared=root.prepared(&conditioning);
            let message=prepared.event_messages_tiled(&gold,&factors,rows.unwrap_or(gold.queries().len().max(1)));
            let mut values=host_log(&message);
            let (nll,clamps)=prepared.event_nll_from_messages(&gold,message);
            values.extend(host(&nll));
            // Compare the finite event adjoints while explicitly retaining the
            // impossible groups in the forward-value comparison.
            let gradients=nll.clone().mask_fill(nll.is_finite().bool_not(),0.0).sum().backward();
            let mut adjoints=Vec::new();
            macro_rules! record {($value:expr)=> {
                adjoints.push($value.grad(&gradients).map(|value|host(&value)));
            }}
            record!(model.relation_projection.weight.val());
            for endpoint in &model.endpoints {record!(endpoint.weight.val());}
            record!(model.initial_log_weights.val());record!(model.transition_log_weights.val());
            for gate in &model.gates {record!(gate.weight.val());record!(gate.bias.as_ref().unwrap().val());}
            record!(inputs.hidden);record!(inputs.relation);
            for token in &inputs.tokens {record!(token);}
            record!(context.values);record!(delta);record!(pi);record!(factors);
            for weight in &weights {record!(weight.as_ref().unwrap());}
            for factor in &role_factors {record!(factor);}
            (values,adjoints,host_int(&clamps))
        }

        fn check_bounded_event_rows(device:&Device,cases:&[usize]) {
            for mode in 0..3 {for &event_case in cases {
                let reference=bounded_event_snapshot(device,mode,event_case,None);
                assert!(reference.0.iter().any(|value|value.is_infinite()),"fixture exercises impossible groups");
                assert!(reference.0.iter().any(|value|value.is_finite()),"fixture exercises finite groups");
                for rows in [1,3,8,2048] {
                    let actual=bounded_event_snapshot(device,mode,event_case,Some(rows));
                    assert_eq!(actual.0.len(),reference.0.len());
                    for (&actual,&expected) in actual.0.iter().zip(&reference.0) {
                        if expected.is_finite() {close(actual,expected,3e-6);}
                        else {assert_eq!(actual,expected,"impossible event remains impossible");}
                    }
                    assert_eq!(actual.1.len(),reference.1.len());
                    for (actual,expected) in actual.1.iter().zip(&reference.1) {
                        match (actual,expected) {
                            (Some(actual),Some(expected))=>{
                                assert_eq!(actual.len(),expected.len());
                                for (&actual,&expected) in actual.iter().zip(expected) {close(actual,expected,3e-6);}
                            }
                            (None,None)=>{}
                            _=>panic!("event tiling changes gradient presence"),
                        }
                    }
                    assert_eq!(actual.2,reference.2,"roundoff-clamp policy unchanged");
                }
            }}
        }

        #[test]
        #[ignore="CUDA grouped event tiling oracle; requires DRE_TEST_GPU=1"]
        fn shared_root_indexed_event_partial_supplied_tiling_values_gradients_cuda() {
            assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
            check_bounded_event_rows(&dre_core::gpu_device().autodiff(),&[0,1,2]);
        }

        #[test]
        #[ignore="CUDA mathematical event oracle; requires DRE_TEST_GPU=1"]
        fn shared_root_indexed_event_mathematical_values_vjp_cuda() {
            assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
            let device=dre_core::gpu_device().autodiff();
            let definitions=[
                (1usize,vec![([1,0,0,1,1],[true;5]),([2,1,1,0,0],[true;5])]),
                (0,vec![([0;5],[true,false,false,false,false])]),
                (1,vec![([0;5],[false,true,false,false,false])]),
                (0,vec![([1,0,0,0,0],[true,false,false,false,false])]),
            ];
            let cotangent=[1.0,0.7,-0.3,0.2];
            for (supplied,strength) in [(false,-3.0f64),(true,9.0)] {
                let theta=parameters();let model=make_model(&theta,&device);
                let (call,context,inputs)=two_slots(&model,&device);
                let mut weight_values=[[[1.0f64;3];5];2];
                for value in 1..3 {weight_values[0][0][value]=(-strength).exp();}
                for field in 1..5 {for value in 0..3 {if value!=field%2 {weight_values[1][field][value]=(-strength).exp();}}}
                let weights=branch_weights(&weight_values,&device);
                let pi=tensor(&PI,[1,1,3],&device);let delta=tensor(&DELTA,[1,2,3,2],&device);
                let base=call.with_document_root(pi.clone(),delta.clone());
                let own_relation=tensor(&[0.1,-0.2,0.3,-0.4,0.5,-0.6],[1,2,3],&device);
                let mut own_weights=weights.clone();own_weights[0]=Some(own_relation.clone());
                let mut own=base.weighted(&own_weights,0);
                let mut root=own.relation_fork(&base,weights[0].clone());
                if supplied {
                    let inventory=SuppliedSpans::without_byte_evidence(vec![vec![supplied_inventory()]],
                        std::array::from_fn(|role|tensor(&BRANCH_SPAN_WEIGHTS[role].map(f64::ln).repeat(2),[1,2,2],&device)),0);
                    own=own.with_supplied_spans(Some(inventory.clone()));root=root.with_supplied_spans(Some(inventory));
                }
                let oracle=RootOracle::new(&theta,&DELTA,&PI);
                let expected_nll=|oracle:&RootOracle,weights:&[[[f64;3];5];2]| {
                    let denominator=branch_mass(oracle,&[vec![],vec![]],weights,[None,None],supplied);
                    definitions.iter().map(|(owner,alternatives)| {
                        let mut events=[vec![],vec![]];events[*owner]=alternatives.clone();
                        (denominator/branch_mass(oracle,&events,weights,[None,None],supplied)).ln()
                    }).collect::<Vec<_>>()
                };
                let document_events=[definitions[1].1.clone(),definitions[0].1.clone()];
                let objective=|oracle:&RootOracle,weights:&[[[f64;3];5];2]| {
                    let denominator=branch_mass(oracle,&[vec![],vec![]],weights,[None,None],supplied);
                    expected_nll(oracle,weights).iter().zip(cotangent).map(|(value,scale)|value*scale).sum::<f64>()
                        +0.4*(denominator/branch_mass(oracle,&document_events,weights,[None,None],supplied)).ln()
                };
                let mut owners=Vec::new();let mut values=Vec::new();let mut groups=Vec::new();let mut known=Vec::new();
                for (group,(owner,alternatives)) in definitions.iter().enumerate() {
                    known.extend(alternatives[0].1);
                    for (value,_) in alternatives {owners.push(*owner as i64);values.extend(value.map(|v|v as i64));groups.push(group as i64);}
                }
                let gold=JointGoldEvents::from_host(owners,values,groups,known,definitions.len(),&device);
                let own_prepared=own.prepared(&CircuitEvidence::empty(1,2,&device));
                let plain=own_prepared.without_autodiff();assert!(!plain.root_log_posterior().is_tracked());
                let prepared=root.prepared_relation_fork(&own_prepared);
                let nll=prepared.event_nll(&gold);let expected=expected_nll(&oracle,&weight_values);
                for (actual,expected) in host(&nll).into_iter().zip(&expected){close(actual,*expected,8e-5);}
                let split=prepared.event_nll_from_messages(&gold,prepared.event_messages_tiled(&gold,
                    &Tensor::zeros([gold.queries().len()],&device),1)).0;
                for (actual,expected) in host(&split).into_iter().zip(&expected){close(actual,*expected,8e-5);}
                let document_gold=JointGoldEvents::from_host(vec![1,0,1],vec![1,0,0,1,1, 0,0,0,0,0, 2,1,1,0,0],
                    vec![0,1,0],vec![true,true,true,true,true,true,false,false,false,false],2,&device);
                let document_nll=prepared.joint_event_nll(&document_gold);
                close(host(&document_nll)[0],(branch_mass(&oracle,&[vec![],vec![]],&weight_values,[None,None],supplied)
                    /branch_mass(&oracle,&document_events,&weight_values,[None,None],supplied)).ln(),8e-5);
                let ratios=host(&prepared.event_root_log_ratios(&gold,&Tensor::zeros([gold.queries().len()],&device)));
                let denominator=branch_components(&oracle,&[vec![],vec![]],&weight_values,[None,None],supplied);
                for (group,(owner,alternatives)) in definitions.iter().enumerate() {
                    let mut events=[vec![],vec![]];events[*owner]=alternatives.clone();
                    let mass=branch_components(&oracle,&events,&weight_values,[None,None],supplied);
                    for root in 0..3 {close(ratios[group*3+root],(mass[root]/denominator[root]).ln(),8e-5);}
                }
                let gradients=(((nll+split)*0.5*tensor(&cotangent,[4],&device)).sum()+document_nll.sum()*0.4).backward();
                let grad=|value:Tensor<2>|host(&value.grad(&gradients).expect("participating parameter gradient"));
                let mut actual=grad(model.relation_projection.weight.val());
                for endpoint in &model.endpoints {actual.extend(grad(endpoint.weight.val()));}
                actual.extend(host(&model.initial_log_weights.val().grad(&gradients).unwrap()));
                actual.extend(grad(model.transition_log_weights.val()));
                for gate in &model.gates {
                    actual.extend(grad(gate.weight.val()));
                    actual.extend(host(&gate.bias.as_ref().unwrap().val().grad(&gradients).unwrap()));
                }
                assert_eq!(actual.len(),theta.len());
                for index in 0..theta.len() {
                    let mut plus=theta.clone();plus[index]+=1e-5;let mut minus=theta.clone();minus[index]-=1e-5;
                    close(actual[index],(objective(&RootOracle::new(&plus,&DELTA,&PI),&weight_values)
                        -objective(&RootOracle::new(&minus,&DELTA,&PI),&weight_values))/2e-5,7e-4);
                }
                if let Some(gradient)=own_relation.grad(&gradients) {
                    assert!(host(&gradient).iter().all(|&value|value==0.0),"supervised fork leaked into own relation evidence");
                }
                for field in 0..5 {
                    let actual=host(&weights[field].as_ref().unwrap().grad(&gradients).unwrap());
                    for owner in 0..2 {for value in 0..3 {
                        let mut plus=weight_values;let mut minus=weight_values;
                        plus[owner][field][value]*=1e-5f64.exp();minus[owner][field][value]*=(-1e-5f64).exp();
                        close(actual[owner*3+value],(objective(&oracle,&plus)-objective(&oracle,&minus))/2e-5,7e-4);
                    }}
                }
                for (actual,root_logits) in [(host(&pi.grad(&gradients).unwrap()),true),(host(&delta.grad(&gradients).unwrap()),false)] {
                    for index in 0..actual.len() {
                        let mut p=PI;let mut m=PI;let mut dp=DELTA;let mut dm=DELTA;
                        if root_logits {p[index]+=1e-5;m[index]-=1e-5;}else{dp[index]+=1e-5;dm[index]-=1e-5;}
                        close(actual[index],(objective(&RootOracle::new(&theta,&dp,&p),&weight_values)
                            -objective(&RootOracle::new(&theta,&dm,&m),&weight_values))/2e-5,7e-4);
                    }
                }
                for input in [&inputs.hidden,&inputs.relation,&context.values] {
                    assert!(host(&input.grad(&gradients).unwrap()).iter().all(|value|value.is_finite()));
                }
                for input in &inputs.tokens {assert!(host(&input.grad(&gradients).unwrap()).iter().all(|value|value.is_finite()));}
                let empty=JointGoldEvents::from_host(vec![],vec![],vec![],vec![],0,&device);
                assert_eq!(prepared.event_nll(&empty).dims(),[0]);
            }
        }

        #[test]
        fn shared_root_owned_preparation_reuses_candidate_and_document_events_cpu() {
            let device=Device::ndarray().autodiff();
            let prepared={
                let model=make_model(&parameters(),&device);
                let (call,_,_)=two_slots(&model,&device);
                let root=call.weighted(&root_weights(&device)).with_document_root(
                    tensor(&PI,[1,1,3],&device),tensor(&DELTA,[1,2,3,2],&device));
                root.prepared(&CircuitEvidence::empty(1,2,&device))
            };
            let before=host(&prepared.log_evidence());
            let gold=root_gold(&device);
            let factors=tensor(&[0.7f64.ln(),0.8f64.ln(),0.9f64.ln()],[3],&device);
            let reused=prepared.joint_event_nll_with_log_factors_and_roundoff(&gold,&factors);
            let rebuilt=prepared.root.joint_event_nll_with_log_factors_and_roundoff(&gold,&prepared.local.evidence,&factors);
            assert_eq!(host(&reused.0),host(&rebuilt.0));
            assert_eq!(host_int(&reused.1),host_int(&rebuilt.1));
            let candidate=prepared.event_nll_with_log_factors(&gold,&factors);
            assert_eq!(host(&candidate),host(&prepared.event_nll_with_log_factors(&gold,&factors)));
            assert_eq!(before,host(&prepared.log_evidence()),"event replacement does not mutate cached partition");
            let empty=JointGoldEvents::from_host(Vec::new(),Vec::new(),Vec::new(),Vec::new(),0,&device);
            assert_eq!(host(&prepared.joint_event_nll(&empty)),vec![0.0]);
            assert!(host(&prepared.event_nll(&empty)).is_empty());
        }

        #[cfg(feature="cuda")]
        #[test]
        fn shared_root_relation_only_readout_matches_full_readout_vjp_cuda() {
            assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
            let device=dre_core::gpu_device().autodiff();
            for conditioned in [false,true] {
                let mut reference:Option<(Vec<f64>,Vec<(String,Vec<f64>)>)>=None;
                for relation_only in [false,true] {
                    // Every backward owns a fresh model, source and root-gate graph.
                    let model=make_model(&parameters(),&device);
                    let (call,context,inputs)=two_slots(&model,&device);
                    let weights=root_weights(&device);
                    let pi=tensor(&PI,[1,1,3],&device);
                    let delta=tensor(&DELTA,[1,2,3,2],&device);
                    let root=call.with_document_root(pi.clone(),delta.clone()).weighted(&weights,0);
                    let evidence=if conditioned {
                        CircuitEvidence::from_host(vec![0;10],
                            vec![false,true,false,false,false,false,false,false,false,false],1,2,&device)
                    } else {CircuitEvidence::empty(1,2,&device)};
                    let prepared=root.prepared(&evidence);
                    let probabilities=if relation_only {
                        prepared.conditional_relation_log_marginal()
                    } else {prepared.conditional_log_marginals(false).0}.exp();
                    let values=host(&probabilities);
                    // Unequal slot/label cotangents make this nonconstant; a sum
                    // of normalized marginals would hide all relevant VJPs.
                    let objective=(probabilities*tensor(&[0.2,-0.5,0.9,-0.7,0.3,1.1],[1,2,3],&device)).sum();
                    let gradients=objective.backward();
                    let mut derivatives=Vec::<(String,Vec<f64>)>::new();
                    macro_rules! record {
                        ($name:expr,$value:expr) => {{
                            let value=$value;
                            derivatives.push(($name.to_string(),host(&value.grad(&gradients)
                                .expect("participating relation-readout adjoint"))));
                        }};
                    }
                    record!("initial",model.initial_log_weights.val());
                    record!("transition",model.transition_log_weights.val());
                    record!("relation leaf",model.relation_projection.weight.val());
                    for (field,endpoint) in model.endpoints.iter().enumerate() {
                        record!(format!("endpoint leaf {field}"),endpoint.weight.val());
                    }
                    for (gate,parameter) in model.gates.iter().enumerate() {
                        record!(format!("local gate {gate} weight"),parameter.weight.val());
                        record!(format!("local gate {gate} bias"),parameter.bias.as_ref().unwrap().val());
                    }
                    record!("source context",context.values);
                    record!("hidden context",inputs.hidden);
                    record!("relation definitions",inputs.definitions);
                    record!("relation logits",inputs.relation);
                    for (field,input) in inputs.tokens.into_iter().enumerate() {
                        record!(format!("endpoint logits {field}"),input);
                    }
                    record!("document root logits",pi);
                    record!("slot root gates",delta);
                    for (field,weight) in weights.into_iter().enumerate() {
                        record!(format!("soft evidence {field}"),weight.unwrap());
                    }
                    assert!(derivatives.iter().filter(|(name,_)|
                        name=="initial"||name=="transition"||name=="document root logits"||name=="slot root gates")
                        .all(|(_,values)|values.iter().any(|value|value.abs()>1e-7)),
                        "nonconstant shared-root objective exercises intrinsic and root-gate adjoints");
                    if let Some((expected,expected_derivatives))=&reference {
                        for (&actual,&expected) in values.iter().zip(expected) {close(actual,expected,2e-5);}
                        assert_eq!(derivatives.len(),expected_derivatives.len());
                        for ((name,actual),(expected_name,expected)) in derivatives.iter().zip(expected_derivatives) {
                            assert_eq!(name,expected_name);
                            assert_eq!(actual.len(),expected.len());
                            for (&actual,&expected) in actual.iter().zip(expected) {close(actual,expected,2e-5);}
                        }
                    } else {reference=Some((values,derivatives));}
                }
            }
        }

        #[test]
        fn shared_root_cached_event_ratios_recover_coupled_positive_empty_values_and_gradients_cpu(){
            let device=Device::ndarray().autodiff();
            for split_empty in [false,true]{
                let mut values=Vec::new();let mut derivatives=Vec::new();
                for cached in [false,true]{
                    let model=make_model(&parameters(),&device);let (call,_,_)=two_slots(&model,&device);
                    let weights=root_weights(&device);
                    let pi=tensor(&PI,[1,1,3],&device);let delta=tensor(&DELTA,[1,2,3,2],&device);
                    let root=if split_empty{call.with_document_root(pi.clone(),delta.clone()).weighted(&weights,0)}
                        else{call.weighted(&weights).with_document_root(pi.clone(),delta.clone())};
                    let prepared=root.prepared(&CircuitEvidence::empty(1,2,&device));
                    let gold=JointGoldEvents::from_host(vec![0,0,1],
                        [GOLD[0],GOLD[1],[0;5]].concat().into_iter().map(|value|value as i64).collect(),
                        vec![0,0,1],[vec![true;5],vec![true,false,false,false,false]].concat(),2,&device);
                    let factors=tensor(&[0.7f64.ln(),0.8f64.ln(),0.0],[3],&device);
                    let nll=if cached{
                        let ratios=prepared.event_root_log_ratios(&gold,&factors);
                        LogValue::from_tensor(prepared.root_log_posterior()+ratios.sum_dim(0).reshape([1,1,3]))
                            .logsumexp(2).value().neg().reshape([1,1])
                    }else{prepared.joint_event_nll_with_log_factors(&gold,&factors)};
                    values.push(host(&nll));let gradients=nll.sum().backward();
                    derivatives.push(vec![
                        host(&model.relation_projection.weight.val().grad(&gradients).unwrap()),
                        host(&model.transition_log_weights.val().grad(&gradients).unwrap()),
                        host(&pi.grad(&gradients).unwrap()),host(&delta.grad(&gradients).unwrap()),
                    ]);
                }
                close(values[0][0],values[1][0],3e-5);
                for (reference,actual) in derivatives[0].iter().zip(&derivatives[1]){
                    for (&reference,&actual) in reference.iter().zip(actual){close(actual,reference,2e-4);}
                }
            }
        }

        #[test]
        fn shared_root_cached_event_ratios_allow_repeated_owner_assignment_options_cpu(){
            let device=Device::ndarray().autodiff();
            let model=make_model(&parameters(),&device);let (call,_,_)=two_slots(&model,&device);
            let root=call.weighted(&root_weights(&device)).with_document_root(
                tensor(&PI,[1,1,3],&device),tensor(&DELTA,[1,2,3,2],&device));
            let prepared=root.prepared(&CircuitEvidence::empty(1,2,&device));
            let gold=JointGoldEvents::from_host(vec![0,0,0],
                [GOLD[0],GOLD[1],GOLD[0]].concat().into_iter().map(|value|value as i64).collect(),
                vec![0,1,2],vec![true;15],3,&device);
            let ratios=prepared.event_root_log_ratios(&gold,&Tensor::zeros([3],&device));
            let probabilities=LogValue::from_tensor(prepared.root_log_posterior().reshape([1,3])+ratios.clone())
                .logsumexp(1).value().neg().reshape([3]);
            let expected=host(&prepared.event_nll(&gold));let actual=host(&probabilities);
            for (&expected,&actual) in expected.iter().zip(&actual){close(actual,expected,3e-5);}
            let ratios=host(&ratios);assert_eq!(&ratios[..3],&ratios[6..]);
            let empty=JointGoldEvents::from_host(Vec::new(),Vec::new(),Vec::new(),Vec::new(),0,&device);
            assert_eq!(prepared.event_root_log_ratios(&empty,&Tensor::zeros([0],&device)).dims(),[0,3]);
        }
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Controlled CUDA dynamic semantic leaves; requires DRE_TEST_GPU=1"]
    fn joint_circuit_runtime_relations_reuse_source_tables_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();
        let model=make_model(&parameters(),&device);
        let (_,context,inputs)=fixture_with_inputs(&model,&device);
        let tables=model.endpoint_tables(&context);
        let evidence=CircuitEvidence::empty(1,1,&device);
        for count in [2,5,3] {
            let relations=tensor(&(0..count*2).map(|i|((i*7%17) as f64-8.0)/9.0).collect::<Vec<_>>(),[count,2],&device);
            let logits=tensor(&(0..count).map(|i|i as f64/7.0).collect::<Vec<_>>(),[1,1,count],&device);
            let permutation=int((0..count).rev().map(|i|i as i32).collect(),[count],&device);
            let domains=full_relation_domain(&context,count);
            let call=model.call(inputs.hidden.clone(),logits.clone(),&inputs.tokens,&tables,&relations,
                &domains,&Tensor::ones([1,1],&device),&evidence);
            let other=model.call(inputs.hidden.clone(),logits.select(2,permutation.clone()),&inputs.tokens,&tables,
                &relations.select(0,permutation.clone()),&domains,&Tensor::ones([1,1],&device),&evidence);
            let (marginal,endpoints)=call.conditional_log_marginals(&evidence,false);
            let (other_marginal,other_endpoints)=other.conditional_log_marginals(&evidence,false);
            assert_eq!(marginal.dims(),[1,1,count]);
            for (a,b) in host(&marginal.select(2,permutation)).into_iter().zip(host(&other_marginal)) {close(a,b,3e-5);}
            for (a,b) in endpoints.iter().zip(&other_endpoints) {
                for (a,b) in host(a).into_iter().zip(host(b)) {close(a,b,3e-5);}
            }
        }
    }
}

#[cfg(test)]
mod positive_proposal_gpu_smoke {
    use super::*;
    use crate::plan::SlotPlan;
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    #[test]
    #[ignore = "CUDA smoke; requires DRE_TEST_GPU=1"]
    fn gpu_positive_proposals_share_root_and_preserve_joint_support() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device();
        let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]], 2), &[vec![2]]).unwrap();
        let context = SourcePointerContext::new(&plan, Tensor::zeros([1,2,2], &device),
            &[SourcePointerDocument { row:0, document:0, first_token:0, text:"ab", token_offsets:&[(0,1),(1,2)] }],
            Tensor::zeros([2], &device)).unwrap();
        let mut model = JointCircuitConfig::new(2).with_states(2).init(&device);
        model.transition_log_weights = Param::from_tensor(Tensor::from_data(
            TensorData::new(vec![0.0f32,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0], [2,2]), &device));
        let evidence = CircuitEvidence::empty(1,2,&device);
        let relation = Tensor::from_data(TensorData::new(vec![20.0f32,0.0,0.0,20.0,0.0,0.0], [1,2,3]), &device);
        let tokens = std::array::from_fn(|_| Tensor::from_data(TensorData::new(
            vec![0.0f32,0.0,f32::NEG_INFINITY,0.0,0.0,f32::NEG_INFINITY], [1,2,3]), &device));
        let mut call = model.call(Tensor::zeros([1,2,2], &device), relation, &tokens,
            &model.endpoint_tables(&context),&Tensor::zeros([3,2],&device),&RelationDomains::all_source(&context,3,0),&Tensor::ones([1,2],&device),&evidence);
        // Exact sparse support: hidden state cannot switch. Positive label one
        // has all four endpoints at token zero; label two has all at token one.
        // Independent field marginals would admit unsupported crossed tuples.
        for field in 0..CIRCUIT_FIELDS {
            let values = if field == 0 { vec![0.0f32,0.0,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0] }
                else { vec![0.0f32,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY] };
            let leaf = &mut call.leaves[field];
            leaf.table.log_weights = Tensor::from_data(TensorData::new(values, [1,3,2]), &device);
            let (maximum,normalizer,total)=local_normalizer(LogValue::from_tensor(leaf.log_potential.clone()),leaf.table.log_weights.clone(),&leaf.domain.gpu);
            leaf.normalizer_maximum = maximum;
            leaf.log_normalizer = normalizer;
            leaf.log_total_mass = total;
        }
        let delta = Tensor::from_data(TensorData::new(
            vec![0.0f32,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0], [1,2,2,2]), &device);
        let root = call.with_document_root(Tensor::zeros([1,1,2], &device), delta);
        let doc_u = Tensor::full([1,1], 0.17, &device);
        let slot_u = Tensor::full([1,2,5], 0.23, &device);
        for supplied in [false,true] {
            let root = if supplied { root.with_supplied_spans(Some(SuppliedSpans::without_byte_evidence(
                vec![vec![vec![[0,0,0,1],[1,1,0,1]]]],std::array::from_fn(|_|Tensor::zeros([1,2,2], &device)),0))) } else { root.clone() };
            let prepared = root.prepared(&evidence);
            let ordinary = prepared.sample_stratified(&doc_u, &slot_u, 16);
            assert!(ordinary.values.to_data().try_to_vec_as::<i32>().unwrap().chunks_exact(5).all(|tuple|tuple[0]==0));
            let draws = prepared.sample_positive_stratified(&doc_u, &slot_u, 16, 0);
            assert!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&valid|valid));
            let values = draws.values.to_data().try_to_vec_as::<i32>().unwrap();
            for draw in 0..16 {
                let tuple = &values[draw*5..draw*5+5];
                assert!(tuple[0]==1 || tuple[0]==2);
                assert!(tuple[1..].iter().all(|&token|token==tuple[0]-1));
                assert_eq!(tuple, &values[(16+draw)*5..(16+draw)*5+5], "same document/sample shares one Z");
            }
            assert!(values.chunks_exact(5).any(|tuple|tuple[0]==1));
            assert!(values.chunks_exact(5).any(|tuple|tuple[0]==2));
            let replay = prepared.sample_positive_stratified(&doc_u, &slot_u, 16, 0);
            assert_eq!(values, replay.values.to_data().try_to_vec_as::<i32>().unwrap());
            if let Some(indices) = draws.supplied_span_indices {
                let indices = indices.to_data().try_to_vec_as::<i32>().unwrap();
                for (tuple, spans) in values.chunks_exact(5).zip(indices.chunks_exact(2)) {
                    assert_eq!(spans, &[tuple[0]-1,tuple[0]-1]);
                }
            }
            let mut known = vec![false;10]; known[5] = true;
            let conditioned = CircuitEvidence::from_host(vec![0;10], known, 1, 2, &device);
            let masked = root.prepared(&conditioned).sample_positive_stratified(&doc_u, &slot_u, 16, 0);
            assert_eq!(masked.valid.to_data().try_to_vec_as::<bool>().unwrap(), [vec![true;16],vec![false;16]].concat());
        }
    }
}
