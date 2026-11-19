//! Slot sets and the count node of the soft-masked relation head
//! (docs/soft_masked_diffusion_design.md §B6), shared by extraction's reverse calls and training so
//! both read the count node and the soft mask the same way (D6).
//!
//! A document's slot set is the logical prefix 0..size. The first `rows` slots get a denoiser row:
//! slots below the count's upper limit with a revealed field or a soft mask. Slots above them are
//! phase-two slots (computed so a count draw has slots below C*), the slot of a revealed EMPTY that
//! sets the upper limit, or the single placeholder that gives a document without rows its root
//! prior. Physical owner order inside a row is document order, then logical slot. Padding owners
//! exist when rows differ in size.
use burn::prelude::*;
use dre_core::DocumentLayout;
use dre_relations::{SlotPlan,SlotTensors,SourcePointerContext};
use dre_relations::count_field::CountRandom;
use dre_relations::count_node::{CountEvent,CountInputs,CountPosterior,limit_evidence};
use dre_relations::field_state::{FieldReference,MaskedState};
use dre_relations::joint_circuit::RelationDomains;
use dre_relations::triplet::indexed_uniform;
use dre_relations::triplet_head::{GpuCandidatePool,SoftMask,TRIPLET_STEPS,TripletStep};
use crate::train::count_network::{CountInput,CountNetwork,SUMMARY};

/// Keyed host stream of the count draw (`CountRandom` purpose).
pub(crate) const COUNT_DRAW_PURPOSE:usize=1;
/// Keyed purpose of the reverse call's joint draw (offset by the call) and channel of its reveal marks.
const REVERSE_DRAW_PURPOSE:usize=2048;
const REVEAL_CHANNEL:usize=0x5245_5645;

/// One document's slot set: logical slots 0..size, the first `rows` with a denoiser row.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct SetSize {pub size:usize,pub rows:usize}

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
        if sizes.iter().flatten().any(|size|size.size==0||size.rows>size.size) {
            return Err("a slot set needs at least one slot and contains its rows".into());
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
                    flags[row*queries+offset+slot]=slot<size.rows;logical_ids[row*queries+offset+slot]=slot;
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
    pub(crate) fn documents(&self)->impl Iterator<Item=(usize,usize)>+'_ {
        self.sizes.iter().enumerate().flat_map(|(row,documents)|(0..documents.len()).map(move |document|(row,document)))
    }
    /// Owners of `previous` that continue here: slots present in both sets, by logical slot.
    pub(crate) fn carried_rows(&self,previous:&Self)->Vec<Option<usize>> {
        let mut rows=vec![None;self.owners()];
        for (row,document) in self.documents() {
            for slot in 0..self.sizes[row][document].size {rows[self.first[row][document]+slot]=previous.owner(row,document,slot);}
        }
        rows
    }
    pub(crate) fn hidden_state(&self,source:&SetSource<'_>)->Result<MaskedState,String> {
        MaskedState::hidden(&self.plan,&self.domains,&self.reference,source.labels,source.no_relation)
    }
    /// A soft mask read on `previous` at this set's owners; slots `previous` did not hold have none.
    pub(crate) fn carried_soft_mask(&self,mask:&SoftMask,previous:&Self)->SoftMask {
        mask.carried(&self.carried_rows(previous),self.plan.batch(),self.plan.slots_per_row())
    }
    /// This batch on `sizes`, carrying the revealed values, the soft mask and the proposals of
    /// slots present in both (`MaskedState::carried`). Newly present slots start hidden without a
    /// soft mask, so they get no row.
    pub(crate) fn moved(&self,source:&SetSource<'_>,sizes:Vec<Vec<SetSize>>,state:&MaskedState,pool:&GpuCandidatePool)
        ->Result<(Self,MaskedState,GpuCandidatePool),String> {
        let next=source.sets(sizes)?;
        let rows=next.carried_rows(self);
        let moved=state.carried(next.hidden_state(source)?,&rows)?;
        let pool=pool.carried(&next.plan,&rows);
        Ok((next,moved,pool))
    }
    /// These slots with each document's rows read from `state` (`MaskedState::rows`), carrying
    /// `state` and `pool`: a state without a soft mask has rows only up to its revealed fields.
    pub(crate) fn on_state_rows(&self,source:&SetSource<'_>,state:&MaskedState,pool:&GpuCandidatePool)
        ->Result<(Self,MaskedState,GpuCandidatePool),String> {
        let sizes=self.sizes.iter().enumerate().map(|(row,documents)|documents.iter().enumerate().map(|(document,size)|
            SetSize{size:size.size,rows:self.document_owners(row,document).filter(|&owner|state.rows()[owner]).count()}).collect()).collect();
        self.moved(source,sizes,state,pool)
    }
}

/// One document's detached count-network inputs; the state part is read from the masked state.
#[derive(Debug,Clone)]
pub(crate) struct DocumentCount {pub capacity:usize,pub features:Vec<f32>,pub tokens:usize,pub key:u64}
impl DocumentCount {
    pub(crate) fn new(capacity:usize,features:Vec<f32>,tokens:usize,key:u64)->Self {Self {capacity,features,tokens,key}}
}

/// The count network's state summary of one document (design §B6): ln(1 + lower limit),
/// ln(1 + min(upper limit, Q)) and the fraction of its rows whose relation field is revealed.
pub(crate) fn count_summary(state:&MaskedState,sets:&SlotSets,row:usize,document:usize,capacity:usize)->[f64;SUMMARY] {
    let (lower,upper)=state.count_limits(row,document);
    let size=sets.sizes[row][document];
    let revealed=state.revealed_indices();
    let relations=sets.document_owners(row,document).take(size.rows).filter(|&owner|revealed[owner][0].is_some()).count();
    [(1.0+lower as f64).ln(),(1.0+upper.unwrap_or(capacity).min(capacity) as f64).ln(),
        if size.rows==0 {0.0} else {relations as f64/size.rows as f64}]
}

/// Count-node inputs of every document at this call: slot masses read from `frame` on `sets`
/// (its rows), κ from the count network and the count limits of the revealed relation fields as
/// evidence (0 inside, −∞ outside, design §A9). `[row][document]`.
pub(crate) fn count_inputs(frame:&TripletStep,sets:&SlotSets,state:&MaskedState,counts:&[Vec<DocumentCount>],network:&CountNetwork)
    ->Result<Vec<Vec<CountInputs>>,String> {
    let slots=frame.count_slots(&sets.reference,&sets.logical_ids)?;
    if slots.len()!=counts.len()||slots.iter().zip(counts).any(|(a,b)|a.len()!=b.len()) {return Err("count inputs need one count per document".into());}
    slots.iter().zip(counts).enumerate().map(|(row,(documents,counts))|documents.iter().zip(counts).enumerate().map(|(document,(slots,count))|{
        if slots.positive.len()!=sets.sizes[row][document].rows {return Err("count readout differs from the set's rows".into());}
        let input=CountInput {features:&count.features,tokens:count.tokens,summary:count_summary(state,sets,row,document,count.capacity)};
        let kappa=network.kappa(&input,count.capacity)?;
        let (lower,upper)=state.count_limits(row,document);
        slots.inputs(kappa,limit_evidence(count.capacity,lower,upper))
    }).collect()).collect()
}

/// A circuit with the count node read on that same frame: every document's inputs and its
/// unconstrained law P(z, C | s). Phase-two rows change the batch shape, hence float rounding, so
/// whatever combines the count law with the frame's slot factors (the count view, the inclusion
/// readout, the soft mask, the gold diagnostics) takes all three from one `CountedFrame`.
pub(crate) struct CountedFrame {pub frame:TripletStep,pub inputs:Vec<Vec<CountInputs>>,pub posteriors:Vec<Vec<CountPosterior>>}
impl CountedFrame {
    pub(crate) fn new(frame:TripletStep,sets:&SlotSets,state:&MaskedState,counts:&[Vec<DocumentCount>],network:&CountNetwork)->Result<Self,String> {
        let inputs=count_inputs(&frame,sets,state,counts,network)?;
        let posteriors=inputs.iter().map(|row|row.iter().map(|inputs|inputs.posterior(&CountEvent::unconstrained(inputs.capacity()))).collect())
            .collect();
        Ok(Self{frame,inputs,posteriors})
    }
    /// The frame conditioned on its own count law (`TripletStep::count_view`).
    pub(crate) fn view(&self,sets:&SlotSets)->Result<TripletStep,String> {
        self.frame.count_view(&self.posteriors,&sets.reference,&sets.logical_ids)
    }
    /// The soft mask this call gives the next one (design §B4 step 5) and training's first pass
    /// gives its second (§B3): the count view's circuit marginals of every slot of `sets`.
    pub(crate) fn soft_mask(&self,sets:&SlotSets)->Result<SoftMask,String> {Ok(self.view(sets)?.soft_mask())}
}

/// Every document's draw `(z, C*)` from its unconstrained law, keyed by the document and the call.
pub(crate) fn count_draws(posteriors:&[Vec<CountPosterior>],counts:&[Vec<DocumentCount>],seed:u64,call:usize)
    ->Result<Vec<Vec<(usize,usize)>>,String> {
    posteriors.iter().zip(counts).map(|(row,counts)|row.iter().zip(counts).map(|(posterior,count)|{
        let uniform=CountRandom::new(count.key,seed,COUNT_DRAW_PURPOSE,call).uniform();
        posterior.draw(uniform).ok_or_else(||"the count node has no mass".to_string())
    }).collect()).collect()
}

/// Sizes that also hold slots `0..minimum` (phase 2), or `None` when every set already does.
pub(crate) fn extended_sizes(sets:&SlotSets,minimum:&[Vec<usize>])->Option<Vec<Vec<SetSize>>> {
    let sizes=sets.sizes.iter().zip(minimum).map(|(row,minimum)|row.iter().zip(minimum)
        .map(|(size,&minimum)|SetSize {size:size.size.max(minimum),..*size}).collect::<Vec<_>>()).collect::<Vec<_>>();
    (sizes!=sets.sizes).then_some(sizes)
}

/// Whether a hidden field (`field` of logical slot `slot`) is revealed by reverse call `call`, at
/// time j = K − call: a keyed Bernoulli(1/j) mark, the masked schedule's reveal probability
/// (design §B3, §B4 step 3). Call K − 1 (j = 1) reveals every field left.
pub(crate) fn reveal_mark(seed:u64,key:u64,call:usize,slot:usize,field:usize)->bool {
    f64::from(indexed_uniform(seed,key,call,slot,field,REVEAL_CHANNEL))*((TRIPLET_STEPS-call) as f64)<1.0
}

/// What one reverse call did to one document: fields newly revealed, whether slots above the new
/// count limit left the set (their proposals leave the slot rows), and the count limits after it.
#[derive(Debug,Clone,Copy,PartialEq,Eq)]
pub(crate) struct Reveals {pub revealed:usize,pub trimmed:bool,pub limits:(usize,Option<usize>)}

/// One reverse call (design §B4 steps 2, 3 and 5) from the call's circuit `counted` on `sets`:
/// draw one complete document X̂ given each document's `(z, C*)` (it agrees with every revealed
/// field), reveal each hidden unsupplied field with probability 1/j and its value in X̂, and give
/// the next call this call's circuit marginals as its soft mask. Slots outside `sets` are at or
/// above C*, hence EMPTY in X̂: the first of them below the count's upper limit with a marked field
/// is revealed EMPTY (⊥ endpoints) and becomes the new upper limit; the slots above it are implied
/// EMPTY and need no state. The next set holds every slot up to the upper limit; its rows are the
/// slots of this call below the limit (each has a revealed field or a soft mask, §B6).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reverse_call(counted:&CountedFrame,sets:&SlotSets,state:&MaskedState,pool:&GpuCandidatePool,counts:&[Vec<DocumentCount>],
    draws:&[Vec<(usize,usize)>],keys:&[Vec<u64>],seed:u64,call:usize,source:&SetSource<'_>)
    ->Result<(SlotSets,MaskedState,GpuCandidatePool,Vec<Vec<Reveals>>),String> {
    if call>=TRIPLET_STEPS {return Err("reverse call beyond the schedule".into());}
    let clean=counted.frame.sample_clean_counted(&sets.reference,draws,keys,&sets.logical_ids,seed,REVERSE_DRAW_PURPOSE+call)?;
    let mask=counted.soft_mask(sets)?;
    let known=|owner:usize,field:usize|state.revealed_indices()[owner][field].or(state.supplied_indices()[owner][field]).is_some();
    let mut revealed=state.clone();
    let mut sizes=sets.sizes.clone();let mut beyond=Vec::new();
    let mut reveals=sets.sizes.iter().map(|row|vec![Reveals{revealed:0,trimmed:false,limits:(0,None)};row.len()]).collect::<Vec<_>>();
    for (row,document) in sets.documents() {
        let (key,size,capacity)=(keys[row][document],sets.sizes[row][document],counts[row][document].capacity);
        for (slot,owner) in sets.document_owners(row,document).enumerate() {
            let assignment=clean[owner].as_ref().ok_or("the joint draw misses a slot of the call")?;
            let values=state.canonical_assignment(owner,assignment)?;
            for (field,&value) in values.iter().enumerate() {
                if !known(owner,field)&&reveal_mark(seed,key,call,slot,field) {
                    revealed.reveal(owner,field,value)?;reveals[row][document].revealed+=1;
                }
            }
        }
        let (_,upper)=revealed.count_limits(row,document);
        let limit=upper.unwrap_or(capacity).min(capacity);
        let first=(size.size..limit).find_map(|slot|{
            let fields=(0..5).filter(|&field|reveal_mark(seed,key,call,slot,field)).collect::<Vec<_>>();
            (!fields.is_empty()).then_some((slot,fields))
        });
        let upper=first.as_ref().map(|(slot,_)|*slot).or(upper);
        sizes[row][document]=match upper {
            Some(upper)=>SetSize{size:upper+1,rows:size.size.min(upper)},
            None=>SetSize{size:size.size,rows:size.size},
        };
        reveals[row][document].trimmed=sizes[row][document].size<size.size;
        if let Some((slot,fields))=first {beyond.push((row,document,slot,fields));}
    }
    let (next,state,pool)=sets.moved(source,sizes,&revealed,pool)?;
    let mut state=state.with_soft_mask(next.carried_soft_mask(&mask,sets));
    for (row,document,slot,fields) in beyond {
        let owner=next.owner(row,document,slot).ok_or("the revealed EMPTY slot is outside the next set")?;
        for field in fields {
            state.reveal(owner,field,if field==0 {source.no_relation} else {next.reference.inactive_index(owner)})?;
            reveals[row][document].revealed+=1;
        }
    }
    for (row,document) in next.documents() {reveals[row][document].limits=state.count_limits(row,document);}
    Ok((next,state,pool,reveals))
}

#[cfg(test)]
#[path="counted_tests.rs"]
mod tests;
