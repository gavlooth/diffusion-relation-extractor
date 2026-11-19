//! H049 diffused slot count on slot sets (docs/true_soft_diffusion_design.md §23), shared by
//! extraction's reverse calls and training's forward pairs so both use the same births and removals (D6).
//!
//! Every document keeps a count field (`CountState`). Its slot set is the logical prefix
//! 0..size: the first M = M(c_j) slots carry a state, the others are hidden at H. Rows above M
//! are either phase-2 rows (computed so the clean draw has slots below C*) or the single
//! placeholder that gives a document with M = 0 its root prior. Physical owner order inside a
//! row is document order, then logical slot. Padding owners exist when rows differ in size.
use burn::prelude::*;
use dre_core::DocumentLayout;
use dre_relations::{SlotPlan,SlotTensors,SourcePointerContext};
use dre_relations::count_field::{CountLaw,CountRandom,CountState};
use dre_relations::count_node::{CountEvent,CountInputs,CountPosterior};
use dre_relations::field_state::{FieldAssignment,FieldReference,FieldState};
use dre_relations::joint_circuit::RelationDomains;
use dre_relations::pointer::PointerEndpoint;
use dre_relations::triplet_head::{GpuCandidatePool,SelfCondition,TripletStep};
use crate::train::count_network::{CountInput,CountNetwork};
use std::sync::Arc;

/// Keyed host streams of the count field (`CountRandom` purposes).
pub(crate) const COUNT_DRAW_PURPOSE:usize=1;
pub(crate) const COUNT_BRIDGE_PURPOSE:usize=2;
pub(crate) const COUNT_CORRUPTION_PURPOSE:usize=3;
pub(crate) const COUNT_COMPLETION_PURPOSE:usize=4;
/// Offset of the slot bridge's noise purpose from the clean draw's.
const BRIDGE_PURPOSE_OFFSET:usize=1024;

/// One document's slot set: logical slots 0..size, the first `materialised` with a state.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct SetSize {pub size:usize,pub materialised:usize}
impl SetSize {
    /// The set a count state asks for: its materialised prefix, at least one row.
    pub(crate) fn of(count:&CountState)->Self {let materialised=count.materialised();Self {size:materialised.max(1),materialised}}
}

/// What every slot set of one batch is built from.
pub(crate) struct SetSource<'a> {
    pub layout:&'a DocumentLayout,
    /// Source context of the batch; its own slot rows are replaced.
    pub source:&'a SourcePointerContext,
    /// Legal relation labels per `(row, document)`.
    pub allowed:Vec<(usize,usize,Vec<usize>)>,
    pub labels:usize,
    pub no_relation:usize,
    pub device:Device,
}

pub(crate) struct SlotSets {
    pub plan:SlotPlan,pub slots:SlotTensors,pub context:SourcePointerContext,pub domains:RelationDomains,
    pub reference:FieldReference,pub logical_ids:Vec<usize>,
    /// `[row][document]`.
    pub sizes:Vec<Vec<SetSize>>,
    /// First owner of every document, `[row][document]`.
    first:Vec<Vec<usize>>,
}

impl SetSource<'_> {
    pub(crate) fn sets(&self,sizes:Vec<Vec<SetSize>>)->Result<SlotSets,String> {
        if sizes.iter().flatten().any(|size|size.size==0||size.materialised>size.size) {
            return Err("a slot set needs at least one slot and contains its materialised prefix".into());
        }
        let ids=sizes.iter().map(|row|row.iter().map(|size|(0..size.size).collect()).collect()).collect::<Vec<Vec<Vec<usize>>>>();
        let plan=SlotPlan::logical(self.layout,&ids).map_err(|error|format!("{error:?}"))?;
        let context=self.source.with_plan(&plan)?;
        let domains=RelationDomains::new(&plan,&self.allowed,self.labels,self.no_relation,&self.device)?;
        let queries=plan.slots_per_row();
        let mut first=Vec::with_capacity(sizes.len());let mut flags=vec![false;plan.batch()*queries];
        let mut logical_ids=vec![0;plan.batch()*queries];
        for (row,documents) in sizes.iter().enumerate() {
            let mut offset=0;let mut starts=Vec::with_capacity(documents.len());
            for size in documents {
                starts.push(row*queries+offset);
                for slot in 0..size.size {
                    flags[row*queries+offset+slot]=slot<size.materialised;logical_ids[row*queries+offset+slot]=slot;
                }
                offset+=size.size;
            }
            first.push(starts);
        }
        let reference=FieldReference::new(&plan,&context)?.with_materialised(flags)?;
        Ok(SlotSets {slots:plan.tensors(&self.device),plan,context,domains,reference,logical_ids,sizes,first})
    }
}

impl SlotSets {
    pub(crate) fn owner(&self,row:usize,document:usize,slot:usize)->Option<usize> {
        (slot<self.sizes[row][document].size).then(||self.first[row][document]+slot)
    }
    pub(crate) fn owners(&self)->usize {self.plan.batch()*self.plan.slots_per_row()}
    /// Owners of one document in logical order.
    pub(crate) fn document_owners(&self,row:usize,document:usize)->std::ops::Range<usize> {
        self.first[row][document]..self.first[row][document]+self.sizes[row][document].size
    }
    fn documents(&self)->impl Iterator<Item=(usize,usize)>+'_ {
        self.sizes.iter().enumerate().flat_map(|(row,documents)|(0..documents.len()).map(move |document|(row,document)))
    }
    /// Owners of `previous` whose state continues here: slots materialised in both sets.
    pub(crate) fn state_rows(&self,previous:&Self)->Vec<Option<usize>> {
        let mut rows=vec![None;self.owners()];
        for (row,document) in self.documents() {
            let kept=self.sizes[row][document].materialised.min(previous.sizes[row][document].materialised);
            for slot in 0..kept {rows[self.first[row][document]+slot]=previous.owner(row,document,slot);}
        }
        rows
    }
    /// Owners of `previous` whose proposals continue here: slots present in both sets.
    pub(crate) fn pool_rows(&self,previous:&Self)->Vec<Option<usize>> {
        let mut rows=vec![None;self.owners()];
        for (row,document) in self.documents() {
            for slot in 0..self.sizes[row][document].size {rows[self.first[row][document]+slot]=previous.owner(row,document,slot);}
        }
        rows
    }
    pub(crate) fn hidden_state(&self,source:&SetSource<'_>)->Result<FieldState,String> {
        FieldState::hidden(&self.plan,&self.domains,&self.reference,source.labels,source.no_relation)
    }
    /// This batch on `sizes`, carrying the state of slots materialised in both and the
    /// proposals of slots present in both. Newly present rows start all-hidden at H.
    pub(crate) fn moved(&self,source:&SetSource<'_>,sizes:Vec<Vec<SetSize>>,state:&FieldState,pool:&GpuCandidatePool)
        ->Result<(Self,FieldState,GpuCandidatePool),String> {
        let next=source.sets(sizes)?;
        let state=state.carried(next.hidden_state(source)?,&next.state_rows(self))?;
        let pool=pool.carried(&next.plan,&next.pool_rows(self));
        Ok((next,state,pool))
    }
}

/// The previous call's circuit marginals (design §7, S1 self-conditioning) with the slot sets
/// they were read on. Any later set reads them by logical slot; slots the previous call did not
/// compute read the zero input.
pub(crate) struct PreviousCall {condition:SelfCondition,sizes:Vec<Vec<SetSize>>,first:Vec<Vec<usize>>}
impl PreviousCall {
    pub(crate) fn new(condition:SelfCondition,sets:&SlotSets)->Self {
        Self {condition,sizes:sets.sizes.clone(),first:sets.first.clone()}
    }
    pub(crate) fn on(&self,sets:&SlotSets)->SelfCondition {
        let mut rows=vec![None;sets.owners()];
        for (row,document) in sets.documents() {for slot in 0..sets.sizes[row][document].size {
            rows[sets.first[row][document]+slot]=(slot<self.sizes[row][document].size).then(||self.first[row][document]+slot);
        }}
        self.condition.carried(&rows,sets.plan.batch(),sets.plan.slots_per_row())
    }
}

/// One document's count field and the detached inputs of its count network.
#[derive(Debug,Clone)]
pub(crate) struct DocumentCount {pub state:CountState,pub features:Vec<f32>,pub tokens:usize,pub key:u64}
impl DocumentCount {
    pub(crate) fn hidden(capacity:usize,features:Vec<f32>,tokens:usize,key:u64)->Result<Self,String> {
        Ok(Self {state:CountState::hidden(capacity,Arc::new(CountLaw::prior(capacity,tokens)))?,features,tokens,key})
    }
    pub(crate) fn input(&self)->CountInput<'_> {CountInput {features:&self.features,tokens:self.tokens,summary:self.state.summary()}}
}

/// Count-node inputs of every document at this call: slot masses read from `frame` on `sets`,
/// κ from the count network and the exact count evidence log Z_c. `[row][document]`. The slots read
/// are the set's materialised prefix: M(c_j) of the count state, or the labelled prefix of a
/// partial training document whose count is unobserved (design §24.2).
pub(crate) fn count_inputs(frame:&TripletStep,sets:&SlotSets,counts:&[Vec<DocumentCount>],network:&CountNetwork)
    ->Result<Vec<Vec<CountInputs>>,String> {
    let slots=frame.count_slots(&sets.reference,&sets.logical_ids)?;
    if slots.len()!=counts.len()||slots.iter().zip(counts).any(|(a,b)|a.len()!=b.len()) {return Err("count inputs need one count field per document".into());}
    slots.iter().zip(counts).zip(&sets.sizes).map(|((row,counts),sizes)|row.iter().zip(counts).zip(sizes).map(|((slots,count),size)|{
        if slots.positive.len()!=size.materialised {return Err("count readout differs from the set's materialised slots".into());}
        let kappa=network.kappa(&count.input(),count.state.capacity())?;
        slots.inputs(kappa,count.state.soft_log())
    }).collect()).collect()
}

/// A circuit with the count node read on that same frame: every document's inputs and its
/// unconstrained law P(z, C | s). Phase-two rows change the batch shape, hence float rounding, so
/// whatever combines the count law with the frame's slot factors (the count view, the inclusion
/// readout, the gold diagnostics) takes all three from one `CountedFrame`.
pub(crate) struct CountedFrame {pub frame:TripletStep,pub inputs:Vec<Vec<CountInputs>>,pub posteriors:Vec<Vec<CountPosterior>>}
impl CountedFrame {
    pub(crate) fn new(frame:TripletStep,sets:&SlotSets,counts:&[Vec<DocumentCount>],network:&CountNetwork)->Result<Self,String> {
        let inputs=count_inputs(&frame,sets,counts,network)?;
        let posteriors=inputs.iter().map(|row|row.iter().map(|inputs|inputs.posterior(&CountEvent::unconstrained(inputs.capacity()))).collect())
            .collect();
        Ok(Self{frame,inputs,posteriors})
    }
    /// The frame conditioned on its own count law (`TripletStep::count_view`).
    pub(crate) fn view(&self,sets:&SlotSets)->Result<TripletStep,String> {
        self.frame.count_view(&self.posteriors,&sets.reference,&sets.logical_ids)
    }
}

/// Every document's draw `(z, C*)` from its unconstrained law, keyed by the document and the
/// count's current time.
pub(crate) fn count_draws(posteriors:&[Vec<CountPosterior>],counts:&[Vec<DocumentCount>],seed:u64)
    ->Result<Vec<Vec<(usize,usize)>>,String> {
    posteriors.iter().zip(counts).map(|(row,counts)|row.iter().zip(counts).map(|(posterior,count)|{
        let uniform=CountRandom::new(count.key,seed,COUNT_DRAW_PURPOSE,count.state.time()).uniform();
        posterior.draw(uniform).ok_or_else(||"the count node has no mass".to_string())
    }).collect()).collect()
}

/// Sizes that also hold slots `0..minimum` (phase 2), or `None` when every set already does.
pub(crate) fn extended_sizes(sets:&SlotSets,minimum:&[Vec<usize>])->Option<Vec<Vec<SetSize>>> {
    let sizes=sets.sizes.iter().zip(minimum).map(|(row,minimum)|row.iter().zip(minimum)
        .map(|(size,&minimum)|SetSize {size:size.size.max(minimum),..*size}).collect::<Vec<_>>()).collect::<Vec<_>>();
    (sizes!=sets.sizes).then_some(sizes)
}

/// Births and removals of one reverse call, per document.
#[derive(Debug,Clone,Copy,Default,PartialEq,Eq)]
pub(crate) struct Moves {pub births:usize,pub removals:usize}

/// Reverse one call (design §23, "exact reverse posterior"): draw the clean document given each
/// moving document's `(z, C*)` from `frame`, then `bridge_call` toward it. `choices[row][document]
/// = None` keeps a document unchanged. `purpose` keys the slot draws and bridge noise (with field
/// times); count streams are keyed by time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reverse_call(frame:&TripletStep,sets:&SlotSets,state:&FieldState,pool:&GpuCandidatePool,
    counts:&mut [Vec<DocumentCount>],choices:&[Vec<Option<(usize,usize)>>],keys:&[Vec<u64>],seed:u64,purpose:usize,
    source:&SetSource<'_>)->Result<(SlotSets,FieldState,GpuCandidatePool,Vec<Vec<Moves>>),String> {
    let draws=choices.iter().map(|row|row.iter().map(|choice|choice.unwrap_or((0,0))).collect()).collect::<Vec<Vec<_>>>();
    let assignments=frame.sample_clean_counted(&sets.reference,&draws,keys,&sets.logical_ids,seed,purpose)?;
    let targets=choices.iter().enumerate().map(|(row,documents)|documents.iter().enumerate().map(|(document,choice)|
        choice.map(|(_,count)|CleanTarget{count:Some(count),time:counts[row][document].state.time().saturating_sub(1)})).collect())
        .collect::<Vec<Vec<_>>>();
    bridge_call(sets,state,pool,counts,&targets,&assignments,keys,seed,purpose,source)
}

/// Where one document of `bridge_call` moves: its slots bridge to noise index `time`; with a clean
/// count the count field bridges there too (one step) and the slot set follows its materialised
/// prefix, without one the count and the slot set stay as they are.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct CleanTarget {pub count:Option<usize>,pub time:usize}

/// One Gaussian reverse transition toward a given clean document: bridge each moving document's
/// count (where it has one) to the next time toward its clean count, rebuild the slot sets on the
/// new materialised prefix and bridge every materialised slot toward its clean value.
/// `assignments` holds the clean value of every materialised owner of `sets` (EMPTY at or above
/// the clean count); slots outside `sets` are at or above it, hence EMPTY. Survivors continue
/// their state; newborns bridge from H (their forward marginal); removed slots lose state and
/// proposals. With the model's clean draw this is the reverse call; with the true clean document
/// it draws S_{j-1} from q(S_{j-1} | S_j, X), so (S_j, S_{j-1}) is a forward pair.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bridge_call(sets:&SlotSets,state:&FieldState,pool:&GpuCandidatePool,counts:&mut [Vec<DocumentCount>],
    targets:&[Vec<Option<CleanTarget>>],assignments:&[Option<FieldAssignment>],keys:&[Vec<u64>],seed:u64,purpose:usize,
    source:&SetSource<'_>)->Result<(SlotSets,FieldState,GpuCandidatePool,Vec<Vec<Moves>>),String> {
    if assignments.len()!=sets.owners() {return Err("bridge call needs one clean value per owner".into());}
    let mut sizes=sets.sizes.clone();let mut moves=vec![Vec::new();sets.sizes.len()];let mut times=vec![Vec::new();sets.sizes.len()];
    for (row,documents) in targets.iter().enumerate() {for (document,target) in documents.iter().enumerate() {
        let count=&mut counts[row][document];let time=count.state.time();
        let Some(target)=*target else {moves[row].push(Moves::default());times[row].push(None);continue;};
        let Some(drawn)=target.count else {moves[row].push(Moves::default());times[row].push(Some(target.time));continue;};
        if time==0||target.time+1!=time {return Err("a count bridge moves one step toward the clean count".into());}
        count.state.bridge(drawn,time-1,&mut CountRandom::new(count.key,seed,COUNT_BRIDGE_PURPOSE,time))?;
        let (before,after)=(sets.sizes[row][document].materialised,count.state.materialised());
        moves[row].push(Moves {births:after.saturating_sub(before),removals:before.saturating_sub(after)});
        sizes[row][document]=SetSize::of(&count.state);times[row].push(Some(time-1));
    }}
    let (next,mut next_state,next_pool)=sets.moved(source,sizes,state,pool)?;
    let current=next_state.noise_indices();
    let mut destinations=current.clone();let mut clean=vec![None;next.owners()];
    let empty=FieldAssignment {relation:source.no_relation,endpoints:[PointerEndpoint {token:0,byte_offset:0};4]};
    for (row,documents) in times.iter().enumerate() {for (document,time) in documents.iter().enumerate() {
        let Some(time)=*time else {continue;};
        for slot in 0..next.sizes[row][document].materialised {
            let owner=next.owner(row,document,slot).expect("materialised slot is present");
            destinations[owner]=time;
            clean[owner]=Some(match sets.owner(row,document,slot) {
                Some(previous)=>assignments[previous].clone().ok_or("clean draw missing for a present slot")?,
                // Not in this call, so at or above C*: EMPTY.
                None=>empty.clone(),
            });
        }
    }}
    next_state.bridge(&clean,&next.reference,&destinations,keys,seed,purpose+BRIDGE_PURPOSE_OFFSET)?;
    debug_assert!(next_state.noise_indices().iter().zip(&current).all(|(after,before)|after<=before));
    Ok((next,next_state,next_pool,moves))
}

#[cfg(test)]
#[path="counted_tests.rs"]
mod tests;
