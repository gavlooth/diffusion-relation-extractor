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
use dre_relations::triplet_head::{GpuCandidatePool,SoftMask,TRIPLET_STEPS,TripletDenoiser,TripletSourceCache,TripletStep};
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
    /// One denoiser and circuit pass at `state` with each document's count law (design §B4 step 1).
    /// Training's detached first pass and every extraction call build their frame here, so both read
    /// the soft mask (`soft_mask`) as one function of the state (design §D5 T4).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pass(denoiser:&TripletDenoiser,cache:&TripletSourceCache,relations:&Tensor<2>,sets:&SlotSets,state:&MaskedState,
        counts:&[Vec<DocumentCount>],network:&CountNetwork,supplied:Option<&[Vec<Vec<[usize;4]>>]>)->Result<Self,String> {
        let frame=denoiser.step(&sets.plan,&sets.slots,cache,&sets.context,relations,&sets.domains,state,&sets.reference,supplied)?;
        Self::new(frame,sets,state,counts,network)
    }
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
    /// gives its second (§B3): the count view's circuit marginals of every slot of `sets` below the
    /// upper count limit of `state` (only those can get a row; a slot at or above a revealed EMPTY
    /// is EMPTY with probability one and has no marginals of its own, §B6).
    pub(crate) fn soft_mask(&self,sets:&SlotSets,state:&MaskedState)->Result<SoftMask,String> {
        let mut uppers=std::collections::BTreeMap::new();
        let keep=(0..sets.owners()).map(|owner|sets.reference.owner_document(owner).is_some_and(|document|
            uppers.entry(document).or_insert_with(||state.count_limits(document.0,document.1).1).is_none_or(|upper|sets.logical_ids[owner]<upper)))
            .collect::<Vec<_>>();
        Ok(self.view(sets)?.soft_mask().kept(&keep))
    }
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

/// Per document, by (logical slot, field): values of predicted fields a reverse call re-masked (a
/// later reveal of the same field with another value counts as returned changed), and the
/// proposal score each revealed field had when it was revealed (the re-masking diagnostic).
#[derive(Debug,Clone,Default)]
pub(crate) struct Remasked {values:std::collections::BTreeMap<(usize,usize),usize>,scores:std::collections::BTreeMap<(usize,usize),f64>}
impl Remasked {pub(crate) fn new()->Self {Self::default()}}

/// What one reverse call did to one document: the Bernoulli(1/j) marks (n minus the fields
/// already revealed), places left empty because the candidates ran out, fields newly revealed,
/// revealed fields re-masked, newly revealed fields that an earlier call had re-masked with another
/// value (`returned_changed`) or with the same one (`returned_same`), re-masked fields that held a
/// positive value, reveals of EMPTY or ⊥, revealed fields left implied by the revealed EMPTY (their
/// slots leave the set), whether a slot beyond the call's set was marked, whether slots above the
/// new count limit left the set (their proposals leave the slot rows), the count limits after the
/// call, and the dependence score δ of the newly revealed fields below C* (S2 Eq.(12), a
/// diagnostic only): |log P(v_f | other revealed and newly revealed fields) − log P(v_f | revealed
/// fields)| under this call's circuit, summed and its maximum.
#[derive(Debug,Clone,Copy,PartialEq,Default)]
pub(crate) struct Reveals {
    pub marked:usize,pub unfilled:usize,pub revealed:usize,pub remasked:usize,pub returned_changed:usize,pub returned_same:usize,
    pub remasked_positive:usize,pub empty_reveals:usize,pub implied_reveals:usize,
    pub beyond:bool,pub trimmed:bool,pub limits:(usize,Option<usize>),
    pub dependence_fields:usize,pub dependence_sum:f64,pub dependence_max:f64,
    pub scores:crate::extract::RevealScores,
}
impl Reveals {
    /// Count a newly revealed field against the value an earlier call re-masked, if any.
    fn returned(&mut self,old:Option<usize>,value:usize) {
        match old {
            Some(old) if old!=value=>self.returned_changed+=1,
            Some(_)=>self.returned_same+=1,
            None=>{},
        }
    }
}

/// A field competing for one of the n revealed places of the next state (design §B4 step 4).
#[derive(Debug,Clone,Copy,PartialEq)]
enum Candidate {
    /// A revealed predicted field, scored by its exact leave-one-out conditional.
    Kept{owner:usize,field:usize,value:usize},
    /// A hidden field of a slot below C* (positive in X̂) with its value in X̂, scored by its
    /// marginal at this call.
    Offered{owner:usize,field:usize,value:usize},
}

/// A revealed field (`kept`) or a hidden field of a slot below C* with its value in X̂: its
/// score, its logical slot and, for a hidden field, its Bernoulli(1/j) reveal mark.
#[derive(Debug,Clone,Copy,PartialEq)]
pub(crate) struct Place<T> {pub score:f64,pub slot:usize,pub kept:bool,pub marked:bool,pub item:T}

/// One document's next revealed set: the candidates that stay or are revealed, and the slot
/// revealed EMPTY with its marked fields (it implies every slot above it).
#[derive(Debug,Clone,PartialEq)]
pub(crate) struct Selection<T> {pub chosen:Vec<Place<T>>,pub empty:Option<(usize,Vec<usize>)>}

/// One document's next revealed set (design §B4 step 4, §A9) from `candidates` (every revealed
/// predicted field and every hidden field of a slot below C* = `drawn`) and `places` = revealed +
/// marked fields. The count follows the marks, as in the masked reverse: every marked candidate
/// at or above the lower limit `lower` is revealed with its value in X̂, and the lowest slot of
/// C*..`end` with a marked field (`marked(slot, field)` of `fields` fields; inside the set or
/// beyond it) is revealed EMPTY with its marked fields. The revealed fields of the slot that holds
/// the new lower limit stay, and so do those above it that the EMPTY does not imply. The places
/// left go in score order (a revealed value first on equal scores) to the other revealed fields
/// and the hidden fields below the new lower limit; revealed fields left out are re-masked.
/// Confidence then never decides a count limit, so an exact denoiser keeps the count law.
pub(crate) fn select_places<T:Copy>(candidates:Vec<Place<T>>,places:usize,lower:usize,drawn:usize,end:usize,fields:usize,
    marked:impl Fn(usize,usize)->bool)->Selection<T> {
    let empty=(drawn.max(lower)..end).find(|&slot|(0..fields).any(|field|marked(slot,field)))
        .map(|slot|(slot,(0..fields).filter(|&field|marked(slot,field)).collect::<Vec<_>>()));
    let forced=|place:&Place<T>|!place.kept&&place.marked&&place.slot>=lower;
    let held=candidates.iter().filter(|place|forced(place)).fold(lower,|held,place|held.max(place.slot+1));
    let (mut chosen,mut pool)=(Vec::with_capacity(places),Vec::with_capacity(candidates.len()));
    for place in candidates {
        if empty.as_ref().is_some_and(|(slot,_)|place.slot>*slot) {continue;}
        if forced(&place)||(place.kept&&place.slot+1>=held) {chosen.push(place);} else if place.slot<held {pool.push(place);}
    }
    pool.sort_by(|a,b|b.score.total_cmp(&a.score).then(b.kept.cmp(&a.kept)));
    let left=places.saturating_sub(chosen.len()+empty.as_ref().map_or(0,|(_,fields)|fields.len()));
    chosen.extend(pool.into_iter().take(left));
    Selection{chosen,empty}
}

/// One reverse call (design §B4 steps 2–5) from the call's circuit `counted` on `sets`:
/// 1. draw one complete document X̂ given each document's `(z, C*)`; it agrees with every
///    revealed field;
/// 2. mark each hidden unsupplied field with probability 1/j; n = revealed predicted fields +
///    marked fields follows the masked schedule's law;
/// 3. candidates: every revealed predicted field, scored by its exact leave-one-out conditional
///    log P(v_f | other revealed fields, soft masks), and every hidden field of a slot below C*
///    by the marginal log P(X̂_f | revealed fields) of its value in X̂, from this call's circuit;
///    `select_places` reveals the marked fields that move a count limit (X̂'s values below C*,
///    EMPTY at the lowest marked slot from C*, inside the set or beyond it), keeps the revealed
///    fields that hold the lower limit, fills the other places in score order below the new
///    lower limit and re-masks the revealed fields left out. The selected set is jointly
///    possible: every value is part of X̂. No constant beyond K and no new parameter; supplied
///    fields are never candidates;
/// 4. give the next call this call's circuit marginals as its soft mask.
/// A revealed EMPTY beyond the set becomes the new upper limit. The next set holds every slot up
/// to the upper limit; its rows are the slots of this call below the limit (each has a revealed
/// field or a soft mask, §B6).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reverse_call(counted:&CountedFrame,sets:&SlotSets,state:&MaskedState,pool:&GpuCandidatePool,counts:&[Vec<DocumentCount>],
    draws:&[Vec<(usize,usize)>],keys:&[Vec<u64>],seed:u64,call:usize,source:&SetSource<'_>,remasked:&mut [Vec<Remasked>])
    ->Result<(SlotSets,MaskedState,GpuCandidatePool,Vec<Vec<Reveals>>),String> {
    if call>=TRIPLET_STEPS {return Err("reverse call beyond the schedule".into());}
    let phase=|name:&'static str|dre_core::profile::component(name,||source.device.clone());
    let draw_phase=phase("reverse_joint_draw");
    let clean=counted.frame.sample_clean_counted(&sets.reference,draws,keys,&sets.logical_ids,seed,REVERSE_DRAW_PURPOSE+call)?;
    drop(draw_phase);
    // A field revealed at this call has an indicator among this call's marginals; if it is
    // re-masked it keeps the marginal last computed while it was hidden (design §B4 step 5).
    let mask={let _phase=phase("reverse_soft_mask");let mask=counted.soft_mask(sets,state)?;
        let hold=state.revealed_indices().iter().map(|fields|fields.map(|value|value.is_some())).collect::<Vec<_>>();
        match state.soft_mask() {Some(previous)=>mask.held(previous,&hold),None=>mask}};
    let known=|owner:usize,field:usize|state.revealed_indices()[owner][field].or(state.supplied_indices()[owner][field]).is_some();
    // Proposals of the hidden fields of the slots below C* (positive in X̂); X̂'s EMPTY region
    // competes as one candidate.
    let mut proposals=vec![[None;5];sets.owners()];
    for (row,document) in sets.documents() {for owner in sets.document_owners(row,document).take(draws[row][document].1) {
        let values=state.canonical_assignment(owner,clean[owner].as_ref().ok_or("the joint draw misses a slot of the call")?)?;
        for (field,&value) in values.iter().enumerate() {if !known(owner,field) {proposals[owner][field]=Some(value);}}
    }}
    let kappa=counted.inputs.iter().map(|row|row.iter().map(|inputs|inputs.kappa.clone()).collect::<Vec<_>>()).collect::<Vec<_>>();
    // One circuit without hard evidence serves every conditional of this call: the revealed
    // fields' leave-one-out scores and the hidden fields' proposal scores in one contraction,
    // then δ of the newly revealed fields.
    let mut conditional=counted.frame.conditional_scores(&sets.reference,&sets.logical_ids,&kappa)?;
    let proposals=&proposals;
    let changes=(0..sets.owners()).flat_map(|owner|(0..5).filter_map(move |field|
        match (state.revealed_indices()[owner][field],state.supplied_indices()[owner][field],proposals[owner][field]) {
            (Some(_),_,_)=>Some((owner,field,None)),
            (None,None,Some(value))=>Some((owner,field,Some(value))),
            _=>None,
        })).collect::<Vec<_>>();
    let scores={let _phase=phase("reverse_scores");conditional.table(state,&changes)?};
    let mut next_state=state.clone();let mut newly=Vec::new();
    let mut sizes=sets.sizes.clone();let mut beyond=Vec::new();
    let mut reveals=sets.sizes.iter().map(|row|vec![Reveals::default();row.len()]).collect::<Vec<_>>();
    for (row,document) in sets.documents() {
        let (key,size,capacity)=(keys[row][document],sets.sizes[row][document],counts[row][document].capacity);
        let memory=&mut remasked[row][document];let reveal=&mut reveals[row][document];
        let mut candidates=Vec::new();
        for (slot,owner) in sets.document_owners(row,document).enumerate() {for field in 0..5 {
            if let Some(value)=state.revealed_indices()[owner][field] {
                let score=scores[owner][field].ok_or("leave-one-out misses a revealed field")?;
                candidates.push(Place{score,slot,kept:true,marked:false,item:Candidate::Kept{owner,field,value}});
            } else if !known(owner,field) {
                let marked=reveal_mark(seed,key,call,slot,field);
                if marked {reveal.marked+=1;}
                if let Some(value)=proposals[owner][field] {
                    let score=scores[owner][field].ok_or("a hidden field has no proposal score")?;
                    candidates.push(Place{score,slot,kept:false,marked,item:Candidate::Offered{owner,field,value}});
                }
            }
        }}
        let (lower,upper)=state.count_limits(row,document);
        let end=upper.unwrap_or(capacity).min(capacity);
        // Marks of the first marked slot beyond the set count towards n.
        if let Some(slot)=(size.size..end).find(|&slot|(0..5).any(|field|reveal_mark(seed,key,call,slot,field))) {
            reveal.beyond=true;reveal.marked+=(0..5).filter(|&field|reveal_mark(seed,key,call,slot,field)).count();
        }
        let marked=|slot:usize,field:usize|reveal_mark(seed,key,call,slot,field)&&sets.owner(row,document,slot).is_none_or(|owner|!known(owner,field));
        let places=state.revealed_indices()[sets.document_owners(row,document)].iter().flatten().filter(|value|value.is_some()).count()+reveal.marked;
        let kept=candidates.iter().filter(|candidate|candidate.kept).copied().collect::<Vec<_>>();
        let Selection{chosen,empty}=select_places(candidates,places,lower,draws[row][document].1,end,5,marked);
        reveal.unfilled=places-chosen.len()-empty.as_ref().map_or(0,|(_,fields)|fields.len());
        let empty_value=|owner:usize,field:usize|if field==0 {source.no_relation} else {sets.reference.inactive_index(owner)};
        for candidate in &kept {
            let Candidate::Kept{owner,field,..}=candidate.item else {unreachable!("kept candidates are revealed fields")};
            if empty.as_ref().is_some_and(|(slot,_)|candidate.slot>*slot) {continue;}
            let Some(&at)=memory.scores.get(&(sets.logical_ids[owner],field)) else {continue};
            let below=u64::from(candidate.score<at);
            if chosen.contains(candidate) {
                reveal.scores.kept_fields+=1;reveal.scores.kept_reveal_sum+=at;reveal.scores.kept_now_sum+=candidate.score;reveal.scores.kept_lower+=below;
            } else {
                reveal.scores.remasked_fields+=1;reveal.scores.remasked_reveal_sum+=at;reveal.scores.remasked_now_sum+=candidate.score;
                reveal.scores.remasked_lower+=below;
            }
        }
        for candidate in kept.iter().filter(|candidate|!chosen.contains(candidate)) {
            let Candidate::Kept{owner,field,value}=candidate.item else {unreachable!("kept candidates are revealed fields")};
            if empty.as_ref().is_some_and(|(slot,_)|candidate.slot>*slot) {reveal.implied_reveals+=1;continue;}
            next_state.remask(owner,field)?;reveal.remasked+=1;
            if value!=empty_value(owner,field) {reveal.remasked_positive+=1;}
            memory.values.insert((sets.logical_ids[owner],field),value);memory.scores.remove(&(sets.logical_ids[owner],field));
        }
        for chosen in &chosen {
            let Candidate::Offered{owner,field,value}=chosen.item else {continue};
            newly.push((row,document,owner,field,chosen.score));
            next_state.reveal(owner,field,value)?;reveal.revealed+=1;
            if value==empty_value(owner,field) {reveal.empty_reveals+=1;}
            if !(chosen.marked&&chosen.slot>=lower) {reveal.scores.newly_fields+=1;reveal.scores.newly_sum+=chosen.score;}
            memory.scores.insert((sets.logical_ids[owner],field),chosen.score);
            reveal.returned(memory.values.remove(&(sets.logical_ids[owner],field)),value);
        }
        // The EMPTY inside the set is revealed now; beyond it, once the next set holds its slot.
        let first=match empty {
            Some((slot,fields)) if slot<size.size=>{
                let owner=sets.owner(row,document,slot).ok_or("the revealed EMPTY slot is outside the set")?;
                for field in fields {
                    let value=empty_value(owner,field);
                    next_state.reveal(owner,field,value)?;reveal.revealed+=1;reveal.empty_reveals+=1;
                    reveal.returned(memory.values.remove(&(slot,field)),value);memory.scores.remove(&(slot,field));
                }
                None
            }
            beyond=>beyond,
        };
        let (_,upper)=next_state.count_limits(row,document);
        let upper=first.as_ref().map(|(slot,_)|*slot).or(upper);
        sizes[row][document]=match upper {
            Some(upper)=>SetSize{size:upper+1,rows:size.size.min(upper)},
            None=>SetSize{size:size.size,rows:size.size},
        };
        reveal.trimmed=sizes[row][document].size<size.size;
        if let Some((slot,fields))=first {beyond.push((row,document,slot,fields));}
    }
    // δ of the newly revealed fields below C*, read on the same circuit with every chosen field revealed.
    let dependence_phase=phase("reverse_dependence");
    let changes=newly.iter().map(|&(_,_,owner,field,_)|(owner,field,None)).collect::<Vec<_>>();
    let joint=conditional.scores(&next_state,&changes)?;
    for ((row,document,_,_,marginal),joint) in newly.into_iter().zip(joint) {
        let dependence=(joint-marginal).abs();
        let reveal=&mut reveals[row][document];
        reveal.dependence_fields+=1;reveal.dependence_sum+=dependence;reveal.dependence_max=reveal.dependence_max.max(dependence);
    }
    drop(dependence_phase);
    let moved_phase=phase("reverse_moved");
    let (next,state,pool)=sets.moved(source,sizes,&next_state,pool)?;
    drop(moved_phase);
    let mut state=state.with_soft_mask(next.carried_soft_mask(&mask,sets));
    for (row,document,slot,fields) in beyond {
        let owner=next.owner(row,document,slot).ok_or("the revealed EMPTY slot is outside the next set")?;
        let reveal=&mut reveals[row][document];
        for field in fields {
            let value=if field==0 {source.no_relation} else {next.reference.inactive_index(owner)};
            state.reveal(owner,field,value)?;reveal.revealed+=1;reveal.empty_reveals+=1;
            reveal.returned(remasked[row][document].values.remove(&(slot,field)),value);remasked[row][document].scores.remove(&(slot,field));
        }
    }
    for (row,document) in next.documents() {reveals[row][document].limits=state.count_limits(row,document);}
    Ok((next,state,pool,reveals))
}

#[cfg(test)]
#[path="counted_tests.rs"]
mod tests;
