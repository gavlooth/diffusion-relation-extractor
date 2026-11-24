//! Soft-masked annotation state on canonical source-boundary supports (plan §A2, §A4) and its
//! chain evidence.
use std::{collections::BTreeMap, sync::Arc};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use crate::chain_circuit::{ChainDocument,ChainEvidence,FieldEvidence,FieldMarginals,HeldRows};
use crate::relation_domains::RelationDomains;
use crate::plan::{Slot, SlotPlan, SlotTensors, boolean, float, int};
use crate::pointer::{PointerEndpoint, SourcePointerContext, position_features};
use crate::triplet_head::{SoftMask,TripletStep};

#[derive(Debug, Clone)]
pub struct FieldAssignment { pub relation: usize, pub endpoints: [PointerEndpoint; 4] }
#[derive(Debug, Clone)]
pub struct FieldConstraint { pub values: FieldAssignment, pub known: [bool; 5] }

#[derive(Debug, Clone)]
struct DocumentReference {
    boundaries: Vec<usize>,
    pairs: Vec<PointerEndpoint>,
    aliases: Vec<Vec<PointerEndpoint>>,
    lookup: BTreeMap<PointerEndpoint, usize>,
    owners: Tensor<1, Int>,
    canonical: Tensor<1, Int>,
    tokens: Tensor<1, Int>,
    bytes: Tensor<1, Int>,
    weights: Tensor<2>,
}
/// Supports and reverse aliases are immutable and shared across trajectory states.
/// Endpoints are sorted unique raw boundaries, positive NONE, then inactive.
#[derive(Debug, Clone)]
pub struct FieldReference {
    documents: Arc<Vec<DocumentReference>>,
    owner_documents: Arc<Vec<usize>>,
    owners: Arc<Vec<Option<Slot>>>,
    positions: Tensor<3>,
    graph_offsets: Tensor<1, Int>,
    graph_edges: Tensor<1, Int>,
    inactive_indices: Tensor<3, Int>,
    legal: Tensor<3, Bool>,
    counts: Tensor<3>,
    batch: usize,
    queries: usize,
    width: usize,
    classes: usize,
    maximum: usize,
}
impl FieldReference {
    /// Keep the symmetric, nonempty document-local source graph unchanged.
    pub fn new(plan: &SlotPlan, context: &SourcePointerContext) -> Result<Self, String> {
        let batch=plan.batch(); let queries=plan.slots_per_row();
        let width=context.none+1; let classes=context.byte_classes; let device=context.values.device();
        let host_phase=dre_core::profile::phase("field_reference.host",||device.clone());
        let mut documents=Vec::new(); let mut rows=Vec::with_capacity(batch);
        for row in 0..batch {
            let mut row_documents=Vec::new();
            for document in 0..plan.documents_in_row(row) {
                row_documents.push(documents.len());
                let mut boundary_aliases=BTreeMap::<usize,Vec<PointerEndpoint>>::new();
                let (first,last)=plan.document_range(row,document);
                for token in first..=last {
                    let metadata=context.token_offsets[row][token].as_ref().ok_or("missing legal source token")?;
                    for &byte_offset in &metadata.valid_offsets {
                        if byte_offset>=classes { return Err("legal byte offset exceeds pointer classes".into()); }
                        boundary_aliases.entry(metadata.start+byte_offset).or_default().push(PointerEndpoint {token,byte_offset});
                    }
                }
                let boundaries=boundary_aliases.keys().copied().collect::<Vec<_>>();
                let mut aliases=boundary_aliases.into_values().collect::<Vec<_>>();
                for addresses in &mut aliases { addresses.sort_unstable(); addresses.dedup(); }
                aliases.push(vec![PointerEndpoint { token:context.none, byte_offset:0 }]);
                aliases.push(Vec::new());
                let mut pairs=Vec::new(); let mut lookup=BTreeMap::new();
                let mut canonical=Vec::new(); let mut tokens=Vec::new(); let mut bytes=Vec::new(); let mut weights=Vec::new();
                for (index,addresses) in aliases.iter().enumerate() {
                    for &pair in addresses {
                        pairs.push(pair); lookup.insert(pair,index);
                        canonical.push(index as i32); tokens.push(pair.token as i32); bytes.push(pair.byte_offset as i32);
                        weights.push(1.0/addresses.len() as f32);
                    }
                }
                pairs.sort_unstable();
                let count=canonical.len();
                let owner_indices=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|
                    (slot.document==document).then_some((row*queries+query) as i32)).collect::<Vec<_>>();
                let owner_count=owner_indices.len();
                documents.push(DocumentReference { boundaries,pairs,aliases,lookup,
                    owners:int(owner_indices,[owner_count],&device), canonical:int(canonical,[count],&device),
                    tokens:int(tokens,[count],&device), bytes:int(bytes,[count],&device),
                    weights:float(weights,[1,count],&device) });
            }
            rows.push(row_documents);
        }
        if documents.is_empty() { return Err("field state requires a source document".into()); }
        let owners=(0..batch).flat_map(|row|(0..queries).map(move |query|plan.slot(row,query).copied())).collect::<Vec<_>>();
        let owner_documents=owners.iter().map(|slot|slot.map_or(0,|slot|rows[slot.row][slot.document])).collect::<Vec<_>>();
        let maximum=documents.iter().map(|d|d.aliases.len()).max().unwrap();
        let mut legal=vec![false;batch*queries*maximum]; let mut counts=vec![1.0;batch*queries];
        for owner in 0..batch*queries {
            let count=documents[owner_documents[owner]].aliases.len();
            if owners[owner].is_some() { legal[owner*maximum..owner*maximum+count].fill(true); counts[owner]=count as f32; }
            else { legal[owner*maximum+count-1]=true; }
        }
        // SlotPlan ranges enumerate every real logical record once, even after a permutation.
        let query_ranges=(0..batch).map(|row| {
            let mut ranges=vec![Vec::<std::ops::Range<usize>>::new();plan.documents_in_row(row)];
            for (query,slot) in plan.rows()[row].iter().enumerate() {
                let ranges=&mut ranges[slot.document];
                if let Some(last)=ranges.last_mut().filter(|last|last.end==query) { last.end=query+1; }
                else { ranges.push(query..query+1); }
            }
            ranges
        }).collect::<Vec<_>>();
        let document_edges=query_ranges.iter().flatten().map(|ranges| {
            let count=ranges.iter().map(|range|range.len()).sum::<usize>(); count*count
        }).sum::<usize>();
        let padding_edges=batch*queries-plan.slot_count(); let edge_count=document_edges+padding_edges;
        let mut offsets=Vec::with_capacity(batch*queries+1); let mut edges=Vec::with_capacity(edge_count); offsets.push(0);
        let hidden=context.values.dims()[2]; let mut positions=vec![0.0;batch*queries*hidden];
        for row in 0..batch { for query in 0..queries {
            if let Some(slot)=plan.slot(row,query) {
                for (channel,value) in position_features(slot.logical_id,hidden).enumerate() { positions[(row*queries+query)*hidden+channel]=value; }
                edges.extend(query_ranges[row][slot.document].iter().flat_map(|range|range.clone()).map(|other|(row*queries+other) as i32));
            } else { edges.push((row*queries+query) as i32); }
            offsets.push(edges.len() as i32);
        }}
        let inactive_indices=owner_documents.iter().map(|&document|(documents[document].aliases.len()-1) as i32).collect();
        drop(host_phase);
        dre_core::profile::phase_values("field_reference_shape",&[batch as f32,queries as f32,document_edges as f32,padding_edges as f32]);
        // Complete-document rows and private self edges: a symmetric graph.
        let (graph_offsets,graph_edges)=(int(offsets,[batch*queries+1],&device),int(edges,[edge_count],&device));
        Ok(Self { documents:Arc::new(documents),owner_documents:Arc::new(owner_documents),owners:Arc::new(owners),
            positions:float(positions,[batch,queries,hidden],&device),graph_offsets,graph_edges,
            inactive_indices:int(inactive_indices,[batch,queries,1],&device),
            legal:boolean(legal,[batch,queries,maximum],&device),counts:float(counts,[batch,queries,1],&device),
            batch,queries,width,classes,maximum })
    }
    pub fn positions(&self)->Tensor<3> { self.positions.clone() }
    pub fn detached_for(&self,autodiff:bool)->Self {
        let mut result=self.clone();
        result.positions=convert3(self.positions.clone(),autodiff);
        result.counts=convert3(self.counts.clone(),autodiff);
        result
    }
    pub fn slots(&self,slots:&SlotTensors)->SlotTensors {
        SlotTensors { graph_offsets:self.graph_offsets.clone(),graph_edges:self.graph_edges.clone(),..slots.clone() }
    }
    pub fn legal_pairs(&self,owner:usize)->&[PointerEndpoint] { &self.document(owner).pairs }
    pub fn boundaries(&self,owner:usize)->&[usize] { &self.document(owner).boundaries }
    pub fn aliases(&self,owner:usize,canonical:usize)->&[PointerEndpoint] {
        self.document(owner).aliases.get(canonical).map_or(&[],Vec::as_slice)
    }
    pub fn canonical_index(&self,owner:usize,endpoint:PointerEndpoint)->Option<usize> {
        self.owners.get(owner)?.as_ref()?;
        self.document(owner).lookup.get(&endpoint).copied()
    }
    pub fn boundary_index(&self,owner:usize,raw_boundary:usize)->Option<usize> {
        self.boundaries(owner).binary_search(&raw_boundary).ok()
    }
    pub fn none_index(&self,owner:usize)->usize { self.document(owner).boundaries.len() }
    pub fn inactive_index(&self,owner:usize)->usize { self.none_index(owner)+1 }
    pub fn endpoint_support_size(&self,owner:usize)->usize {
        if self.owners[owner].is_some() { self.document(owner).aliases.len() } else { 1 }
    }
    pub fn maximum_support(&self)->usize { self.maximum }
    pub fn owner_document(&self,owner:usize)->Option<(usize,usize)> { self.owners.get(owner)?.map(|slot|(slot.row,slot.document)) }
    pub fn logical_slot(&self,owner:usize)->Option<usize> { self.owners.get(owner)?.map(|slot|slot.logical_id) }
    pub fn endpoint_legal_mask(&self)->Tensor<3,Bool> { self.legal.clone() }
    fn document(&self,owner:usize)->&DocumentReference { &self.documents[self.owner_documents[owner]] }
    fn project(&self,probabilities:Tensor<3>)->(Tensor<3>,Tensor<3>) {
        let device=probabilities.device(); let owners=self.batch*self.queries;
        let probabilities=probabilities.reshape([owners,self.maximum]);
        let mut token=Tensor::<2>::zeros([owners,self.width],&device);
        let mut byte=Tensor::<2>::zeros([owners,self.classes],&device);
        for document in self.documents.iter() {
            let count=document.owners.dims()[0]; if count==0 { continue; }
            let weights=if device.is_autodiff() { document.weights.clone().inner().autodiff().detach() } else { document.weights.clone().inner() };
            let mass=probabilities.clone().select(0,document.owners.clone()).select(1,document.canonical.clone())*weights;
            let tokens=Tensor::<2>::zeros([count,self.width],&device).select_assign(1,document.tokens.clone(),mass.clone(),IndexingUpdateOp::Add);
            let bytes=Tensor::<2>::zeros([count,self.classes],&device).select_assign(1,document.bytes.clone(),mass,IndexingUpdateOp::Add);
            token=token.select_assign(0,document.owners.clone(),tokens,IndexingUpdateOp::Assign);
            byte=byte.select_assign(0,document.owners.clone(),bytes,IndexingUpdateOp::Assign);
        }
        (token.reshape([self.batch,self.queries,self.width]),byte.reshape([self.batch,self.queries,self.classes]))
    }
}
fn convert3(value:Tensor<3>,autodiff:bool)->Tensor<3> {
    if autodiff { value.inner().autodiff().detach() } else { value.inner().detach() }
}

/// Every field of a real slot is revealed with one canonical value or hidden (plan §A2, §A4).
/// Supplied fields are revealed and fixed: never targets, never re-masked. Hidden fields are
/// seen by the denoiser through the soft mask of the previous prediction; revealed fields are
/// the chain's exact evidence. Field order: R, subject start, subject end, object start, object
/// end. Endpoint values are canonical indices of `FieldReference` (boundaries, positive NONE,
/// then inactive ⊥); a revealed EMPTY or ⊥ means the chain stopped at or before that slot.
/// Every revealed predicted field keeps the ψ row of the last call at which it was hidden (its
/// held row, plan §A4 step 5).
#[derive(Debug,Clone)]
pub struct MaskedState {
    pub no_relation:usize,
    labels:usize,
    reference:FieldReference,
    relation_supports:Arc<Vec<Arc<Vec<usize>>>>,
    /// Predicted reveals (training: gold or the model's own draws; extraction: model draws).
    revealed:Vec<[Option<usize>;5]>,
    supplied:Vec<[Option<usize>;5]>,
    /// Revealed and supplied values with a revealed ⊥ endpoint folded into relation EMPTY
    /// (EMPTY implies every endpoint is ⊥).
    conditioning:Vec<[Option<usize>;5]>,
    soft_mask:Option<SoftMask>,
    /// Held log ψ rows `[B,Q,R]` and `[B,Q,T+1]` per endpoint, the byte sums of the calls the
    /// endpoint rows were held at (none at γ = 1), and which fields have one.
    held_relation:Option<Tensor<3>>,
    held_endpoints:Option<[Tensor<3>;4]>,
    held_byte_sums:Option<[Tensor<3>;4]>,
    held:Vec<[bool;5]>,
}

impl MaskedState {
    /// Every field hidden, no soft mask (call 1 and the zero branch of training).
    pub fn hidden(plan:&SlotPlan,domains:&RelationDomains,reference:&FieldReference,labels:usize,no_relation:usize)->Result<Self,String> {
        let batch=plan.batch();let queries=plan.slots_per_row();let owners=batch*queries;
        if labels==0||no_relation>=labels||[batch,queries]!=[reference.batch,reference.queries] { return Err("hidden field support shape mismatch".into()); }
        let mut supports=Vec::<Arc<Vec<usize>>>::with_capacity(owners);let mut distinct=Vec::<Arc<Vec<usize>>>::new();
        for owner in 0..owners {
            let allowed=domains.labels(owner/queries,owner%queries);
            if allowed.is_empty()||!allowed.contains(&no_relation)||allowed.iter().any(|&label|label>=labels) { return Err("field state has no legal EMPTY relation".into()); }
            let support=if let Some(support)=distinct.iter().find(|support|support.as_slice()==allowed) { support.clone() }
                else { let support=Arc::new(allowed.to_vec());distinct.push(support.clone());support };
            supports.push(support);
        }
        let mut state=Self {no_relation,labels,reference:reference.clone(),relation_supports:Arc::new(supports),
            revealed:vec![[None;5];owners],supplied:vec![[None;5];owners],conditioning:vec![[None;5];owners],soft_mask:None,
            held_relation:None,held_endpoints:None,held_byte_sums:None,held:vec![[false;5];owners]};
        state.refresh();Ok(state)
    }
    /// Hidden state with the fields flagged in `reveal` revealed at their canonical value in
    /// `assignments` (an EMPTY assignment reveals ⊥ endpoints).
    #[allow(clippy::too_many_arguments)]
    pub fn revealed(plan:&SlotPlan,domains:&RelationDomains,reference:&FieldReference,labels:usize,no_relation:usize,
        assignments:&[Option<FieldAssignment>],reveal:&[[bool;5]])->Result<Self,String> {
        let mut state=Self::hidden(plan,domains,reference,labels,no_relation)?;
        if assignments.len()!=state.owners()||reveal.len()!=state.owners() { return Err("revealed state needs one assignment and reveal set per owner".into()); }
        for owner in 0..state.owners() {
            if !reveal[owner].iter().any(|&flag|flag) { continue; }
            let assignment=assignments[owner].as_ref().ok_or("a revealed field needs its slot's assignment")?;
            let values=state.canonical_assignment(owner,assignment)?;
            for field in 0..5 { if reveal[owner][field] { state.revealed[owner][field]=Some(values[field]); } }
            state.check_owner(owner)?;
        }
        state.refresh();Ok(state)
    }
    pub fn owners(&self)->usize { self.revealed.len() }
    pub fn reference(&self)->&FieldReference { &self.reference }
    pub fn canonical_relation_supports(&self)->&Arc<Vec<Arc<Vec<usize>>>> { &self.relation_supports }
    /// Canonical values of a whole assignment; EMPTY maps every endpoint to ⊥.
    pub fn canonical_assignment(&self,owner:usize,assignment:&FieldAssignment)->Result<[usize;5],String> {
        if !self.relation_supports[owner].contains(&assignment.relation) { return Err("relation outside legal support".into()); }
        let mut values=[self.reference.inactive_index(owner);5];values[0]=assignment.relation;
        if assignment.relation!=self.no_relation {
            for field in 0..4 { values[field+1]=self.reference.canonical_index(owner,assignment.endpoints[field]).ok_or("endpoint outside legal source aliases")?; }
        }
        Ok(values)
    }
    fn value(&self,owner:usize,field:usize)->Option<usize> { self.supplied[owner][field].or(self.revealed[owner][field]) }
    fn changed_values(&self,owner:usize,change:Option<(usize,Option<usize>)>)->[Option<usize>;5] {
        std::array::from_fn(|field|match change {
            Some((changed,value)) if changed==field=>value,
            _=>self.value(owner,field),
        })
    }
    /// Whether the owner's fields with `change` applied are one possible slot value.
    pub fn possible(&self,owner:usize,change:Option<(usize,Option<usize>)>)->bool {
        self.check_values(owner,&self.changed_values(owner,change)).is_ok()
    }
    /// One owner's revealed and supplied values must be one possible slot value.
    fn check_owner(&self,owner:usize)->Result<(),String> { self.check_values(owner,&self.changed_values(owner,None)) }
    fn check_values(&self,owner:usize,values:&[Option<usize>;5])->Result<(),String> {
        if values.iter().all(Option::is_none) { return Ok(()); }
        if self.reference.owner_document(owner).is_none() { return Err("a padded owner has no fields".into()); }
        let inactive=self.reference.inactive_index(owner);
        let bottom=values[1..].iter().any(|&value|value==Some(inactive));
        let active=values[1..].iter().any(|&value|value.is_some_and(|value|value!=inactive));
        let empty=values[0].map(|relation|relation==self.no_relation);
        if active&&(bottom||empty==Some(true))||bottom&&empty==Some(false) { return Err("revealed fields are not one possible slot value".into()); }
        if active&&!self.relation_supports[owner].iter().any(|&label|label!=self.no_relation) {
            return Err("an active endpoint is incompatible with the legal EMPTY-only relation condition".into());
        }
        Ok(())
    }
    /// Reveal one predicted field. Supplied fields are fixed; a contradiction with the owner's
    /// other revealed fields is an error (draws agree with every revealed field).
    pub fn reveal(&mut self,owner:usize,field:usize,value:usize)->Result<(),String> {
        if owner>=self.owners()||field>=5 { return Err("reveal addresses no field".into()); }
        if self.supplied[owner][field].is_some() { return Err("supplied fields are fixed".into()); }
        let legal=if field==0 { self.relation_supports[owner].contains(&value) } else { value<self.reference.endpoint_support_size(owner) };
        if !legal { return Err("revealed value outside the legal support".into()); }
        let previous=self.revealed[owner][field].replace(value);
        if let Err(error)=self.check_owner(owner) { self.revealed[owner][field]=previous;return Err(error); }
        self.refresh();Ok(())
    }
    /// Hide one predicted field again (learned re-masking, design §B4).
    pub fn remask(&mut self,owner:usize,field:usize)->Result<(),String> {
        if owner>=self.owners()||field>=5 { return Err("remask addresses no field".into()); }
        if self.supplied[owner][field].is_some() { return Err("supplied fields are never re-masked".into()); }
        self.revealed[owner][field]=None;self.refresh();Ok(())
    }
    /// The soft mask read by the denoiser for this state's hidden fields (design §B1).
    pub fn with_soft_mask(mut self,mask:SoftMask)->Self {
        let [batch,queries]=[self.reference.batch,self.reference.queries];
        assert_eq!(mask.relation.dims(),[batch,queries,self.labels],"soft mask differs from the slot set");
        assert_eq!(mask.present.len(),batch*queries,"soft mask differs from the slot set");
        self.soft_mask=Some(mask);self.refresh();self
    }
    pub fn soft_mask(&self)->Option<&SoftMask> { self.soft_mask.as_ref() }
    pub fn with_supplied(mut self,constraints:&[Option<FieldConstraint>],reference:&FieldReference,domains:&RelationDomains)->Result<Self,String> {
        let owners=self.owners();let queries=reference.queries;
        if constraints.len()!=owners||[reference.batch,reference.queries]!=[self.reference.batch,self.reference.queries] { return Err("supplied field shape mismatch".into()); }
        for (owner,constraint) in constraints.iter().enumerate() { if let Some(c)=constraint {
            if reference.owner_document(owner).is_none() { return Err("supplied constraint addresses a padded owner".into()); }
            for field in 0..5 { if c.known[field] {
                let value=if field==0 {
                    if c.values.relation>=self.labels||!domains.labels(owner/queries,owner%queries).contains(&c.values.relation) { return Err("supplied relation outside legal support".into()); }
                    c.values.relation
                } else { reference.canonical_index(owner,c.values.endpoints[field-1]).ok_or("supplied endpoint outside legal source aliases")? };
                if self.value(owner,field).is_some_and(|previous|previous!=value) { return Err("contradictory supplied fields".into()); }
                self.supplied[owner][field]=Some(value);self.revealed[owner][field]=None;
            }}
            self.check_owner(owner)?;
        }}
        self.refresh();Ok(self)
    }
    /// One owner's hard conditioning with `change = (field, value)` applied (`None` hides the
    /// field): revealed and supplied values, a revealed ⊥ endpoint folded into relation EMPTY,
    /// and EMPTY implying every endpoint.
    pub fn owner_conditioning(&self,owner:usize,change:Option<(usize,Option<usize>)>)->[Option<usize>;5] {
        let mut values=self.changed_values(owner,change);
        if values[1..].iter().any(|&value|value.is_some_and(|value|value==self.reference.inactive_index(owner))) { values[0]=Some(self.no_relation); }
        if values[0]==Some(self.no_relation) { values[1..].fill(None); }
        values
    }
    fn refresh(&mut self) {
        for owner in 0..self.owners() { self.conditioning[owner]=self.owner_conditioning(owner,None); }
    }
    /// Predicted reveals per owner; supplied fields excluded.
    pub fn revealed_indices(&self)->&[[Option<usize>;5]] { &self.revealed }
    pub fn supplied_indices(&self)->&[[Option<usize>;5]] { &self.supplied }
    /// The first chain position of `document` revealed EMPTY (a revealed EMPTY relation or ⊥
    /// endpoint): the chain stopped at or before it, so it and every later slot are ∅ (END is
    /// absorbing, plan §A4 step 8). `None`: no such slot.
    pub fn implied_empty_from(&self,document:&ChainDocument)->Option<usize> {
        let queries=self.reference.queries;
        document.slots.iter().position(|&slot|self.conditioning[document.row*queries+slot][0]==Some(self.no_relation))
    }
    /// The chain evidence of every document, in `documents`' order (`ChainCall::documents()`):
    /// revealed and supplied positive values as value sets (a raw boundary's alias tokens, NONE
    /// at the source width), a revealed EMPTY or ⊥ as "stopped by" that slot, any revealed
    /// positive field as "continues through" its slot. Absence and gap constraints are added by
    /// the caller.
    pub fn to_chain_evidence(&self,documents:&[ChainDocument])->Vec<ChainEvidence> {
        let queries=self.reference.queries;
        documents.iter().map(|document|{
            let mut evidence=ChainEvidence::hidden(document.slots.len());
            for (position,&slot) in document.slots.iter().enumerate() {
                let owner=document.row*queries+slot;let values=&self.conditioning[owner];
                if values[0]==Some(self.no_relation) {
                    evidence.stopped_by=Some(evidence.stopped_by.map_or(position,|first|first.min(position)));
                    continue;
                }
                for (field,value) in values.iter().enumerate() {
                    let Some(value)=*value else { continue; };
                    let tokens=if field==0 {vec![value]} else {
                        let mut tokens=self.reference.aliases(owner,value).iter().map(|alias|alias.token).collect::<Vec<_>>();
                        tokens.sort_unstable();tokens.dedup();tokens
                    };
                    evidence.fields[position][field]=FieldEvidence::Values(tokens);
                    evidence.continues_through=Some(evidence.continues_through.map_or(position,|last|last.max(position)));
                }
            }
            evidence
        }).collect()
    }
    /// Store this call's outputs (plan §A4 steps 5 and 9): every hidden field's ψ row becomes
    /// its held row, and the next soft mask is this call's marginals, with each field the call
    /// re-masks reading its leave-one-out law instead (`left_out`: per field index, the rows of
    /// `ChainCall::left_out_marginals` and the owners re-masked there; S1 Algorithm 2 line 6).
    /// Rows of fields that stay revealed are never read (λ is zero at revealed fields).
    pub fn record_call(&mut self,step:&TripletStep,marginals:&FieldMarginals,left_out:&[(usize,FieldMarginals,Vec<usize>)]) {
        let [batch,queries]=[self.reference.batch,self.reference.queries];let owners=batch*queries;
        let device=step.hidden.device();
        let hidden=(0..owners).map(|owner|std::array::from_fn::<bool,5,_>(|field|self.value(owner,field).is_none())).collect::<Vec<_>>();
        let flags=|field:usize|boolean(hidden.iter().map(|fields|fields[field]).collect(),[batch,queries,1],&device);
        let detach=|value:Tensor<3>|value.inner();
        let relation=detach(step.heads.relation_log_potential.clone());
        let endpoints=step.heads.endpoint_log_potential.clone().map(detach);
        let keep=|new:Tensor<3>,old:Option<Tensor<3>>,field:usize|match old {
            Some(old)=>old.mask_where(flags(field).inner().expand(new.dims()),new),
            None=>new,
        };
        self.held_relation=Some(keep(relation,self.held_relation.take(),0));
        let old=self.held_endpoints.take();
        self.held_endpoints=Some(std::array::from_fn(|field|keep(endpoints[field].clone(),old.as_ref().map(|old|old[field].clone()),field+1)));
        let old=self.held_byte_sums.take();
        self.held_byte_sums=step.call.byte_sums().map(|sums|std::array::from_fn(|field|
            keep(detach(sums[field].clone()),old.as_ref().map(|old|old[field].clone()),field+1)));
        for (held,hidden) in self.held.iter_mut().zip(&hidden) { for field in 0..5 { held[field]|=hidden[field]; } }
        let mut next=step.soft_mask(marginals);
        for (field,rows,remasked) in left_out {
            let mut replace=vec![[false;5];owners];
            for &owner in remasked { replace[owner][*field]=true; }
            next=next.with_rows_of(&step.soft_mask(rows),&replace);
        }
        self.soft_mask=Some(next);
    }
    /// Held ψ rows of the revealed predicted fields (never supplied ones), per document in
    /// `documents`' order; `None` before the first recorded call.
    pub fn held_rows(&self,documents:&[ChainDocument])->Option<HeldRows> {
        let queries=self.reference.queries;
        Some(HeldRows {relation:self.held_relation.clone()?,endpoints:self.held_endpoints.clone()?,
            held:documents.iter().map(|document|document.slots.iter().map(|&slot|{
                let owner=document.row*queries+slot;
                std::array::from_fn(|field|self.held[owner][field]&&self.revealed[owner][field].is_some())
            }).collect()).collect(),byte_sums:self.held_byte_sums.clone()})
    }
    fn device(&self)->Device { self.reference.positions.device() }
    fn value_tensor(&self,values:&[[Option<usize>;5]])->(Tensor<3,Int>,Tensor<3,Bool>) {
        let [batch,queries]=[self.reference.batch,self.reference.queries];let device=self.device();
        (int(values.iter().flat_map(|fields|fields.map(|value|value.map_or(-1,|value|value as i32))).collect(),[batch,queries,5],&device),
            boolean(values.iter().flat_map(|fields|fields.map(|value|value.is_some())).collect(),[batch,queries,5],&device))
    }
    /// `[B,Q,5]`: true where a field is revealed or supplied.
    pub fn revealed_mask(&self)->Tensor<3,Bool> {
        let values=(0..self.owners()).map(|owner|std::array::from_fn(|field|self.value(owner,field))).collect::<Vec<_>>();
        self.value_tensor(&values).1
    }
    /// Value embedding inputs of revealed and supplied fields (design §B1), zero for hidden ones:
    /// relation one-hot `[B,Q,R]`, each endpoint's token `[B,Q,T+1]` and byte `[B,Q,4,C]` mass
    /// (aliases of one boundary share its unit mass; NONE is its own token) and ⊥ indicator `[B,Q,4]`.
    pub fn revealed_inputs(&self)->(Tensor<3>,[Tensor<3>;4],Tensor<4>,Tensor<3>) {
        let [batch,queries]=[self.reference.batch,self.reference.queries];let (labels,maximum)=(self.labels,self.reference.maximum);
        let device=self.device();
        if queries==0 {
            return (Tensor::zeros([batch,queries,labels],&device),
                std::array::from_fn(|_|Tensor::zeros([batch,queries,self.reference.width],&device)),
                Tensor::zeros([batch,queries,4,self.reference.classes],&device),
                Tensor::zeros([batch,queries,4],&device));
        }
        let values=(0..self.owners()).map(|owner|std::array::from_fn(|field|self.value(owner,field))).collect::<Vec<_>>();
        let (values,known)=self.value_tensor(&values);
        let relation=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels])
            .equal(values.clone().slice([0..batch,0..queries,0..1])).float()*known.clone().slice([0..batch,0..queries,0..1]).float();
        let endpoints=Tensor::<1,Int>::arange(0..maximum as i64,&device).reshape([1,1,1,maximum])
            .equal(values.slice([0..batch,0..queries,1..5]).unsqueeze_dim::<4>(3)).float()
            *known.slice([0..batch,0..queries,1..5]).float().unsqueeze_dim::<4>(3);
        let mut tokens=Vec::with_capacity(4);let mut bytes=Vec::with_capacity(4);
        for field in 0..4 {
            let (token,byte)=self.reference.project(endpoints.clone().slice([0..batch,0..queries,field..field+1,0..maximum]).reshape([batch,queries,maximum]));
            tokens.push(token);bytes.push(byte.unsqueeze_dim::<4>(2));
        }
        let inactive=endpoints.reshape([batch*queries*4,maximum]).gather(1,self.reference.inactive_indices.clone()
            .reshape([batch*queries,1,1]).expand([batch*queries,4,1]).reshape([batch*queries*4,1])).reshape([batch,queries,4]);
        (relation,tokens.try_into().unwrap(),Tensor::cat(bytes,2),inactive)
    }
    pub fn detached_for(&self,autodiff:bool)->Self {
        let mut result=self.clone();
        result.reference=self.reference.detached_for(autodiff);
        result.soft_mask=self.soft_mask.as_ref().map(|mask|mask.for_device(autodiff));
        result.held_relation=self.held_relation.clone().map(|rows|convert3(rows,autodiff));
        result.held_endpoints=self.held_endpoints.clone().map(|rows|rows.map(|rows|convert3(rows,autodiff)));
        result.held_byte_sums=self.held_byte_sums.clone().map(|rows|rows.map(|rows|convert3(rows,autodiff)));
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pointer::SourcePointerDocument;
    use dre_core::DocumentLayout;

    fn fixture(device:&Device)->(SlotPlan,RelationDomains,FieldReference,Vec<Option<FieldAssignment>>,SourcePointerContext) {
        let layout=DocumentLayout::one_document_per_row(&[2,1],2);
        let plan=SlotPlan::queries(&layout,&[vec![2],vec![1]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([2,2,1],device),&[
            SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]},
            SourcePointerDocument {row:1,document:0,first_token:0,text:"é",token_offsets:&[(0,2)]},
        ],Tensor::zeros([1],device)).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let domains=RelationDomains::new(&plan,&[(0,0,vec![0,2,4]),(1,0,vec![1,4])],5,4,device).unwrap();
        let point=|token,byte_offset|PointerEndpoint {token,byte_offset};
        let a=Some(FieldAssignment {relation:0,endpoints:[point(0,0),point(1,2),point(context.none,0),point(0,1)]});
        let b=Some(FieldAssignment {relation:2,endpoints:[point(1,0),point(0,2),point(context.none,0),point(1,1)]});
        let c=Some(FieldAssignment {relation:1,endpoints:[point(0,0),point(0,2),point(context.none,0),point(0,0)]});
        (plan,domains,reference,vec![a,b,c,None],context)
    }
    fn values<const D:usize>(value:Tensor<D>)->Vec<f32> {value.inner().to_data().try_to_vec_as::<f32>().unwrap()}

    #[test]
    fn canonical_support_deduplicates_aliases_and_keeps_none_inactive_distinct() {
        let device=Device::ndarray();let (_,_,reference,_,_)=fixture(&device);
        assert_eq!(reference.boundaries(0),[0,1,2]);assert_eq!(reference.endpoint_support_size(0),5);
        assert_eq!(reference.aliases(0,1).len(),2);
        assert_eq!(reference.canonical_index(0,PointerEndpoint {token:0,byte_offset:1}),reference.canonical_index(0,PointerEndpoint {token:1,byte_offset:1}));
    }

    /// Chain evidence: revealed positive values as alias-token sets, a revealed ⊥ folded into
    /// EMPTY as "stopped by", any revealed positive field as "continues through"; contradictions
    /// rejected; the gold count never enters.
    #[test]
    fn chain_evidence_follows_revealed_fields_only() {
        let device=Device::ndarray();let (plan,domains,reference,assignments,_)=fixture(&device);
        let documents=[ChainDocument {row:0,slots:vec![0,1]},ChainDocument {row:1,slots:vec![0]}];
        let mut state=MaskedState::hidden(&plan,&domains,&reference,5,4).unwrap();
        assert!(state.to_chain_evidence(&documents).iter().zip([2,1]).all(|(evidence,slots)|*evidence==ChainEvidence::hidden(slots)));
        // Slot 1 of row 0: a revealed active endpoint (byte 1, aliases in tokens 0 and 1).
        let value=state.canonical_assignment(1,assignments[1].as_ref().unwrap()).unwrap();
        state.reveal(1,2,value[2]).unwrap();
        let evidence=state.to_chain_evidence(&documents);
        assert_eq!(evidence[0].continues_through,Some(1));assert_eq!(evidence[0].stopped_by,None);
        assert_eq!(evidence[0].fields[1][2],FieldEvidence::Values(vec![0,1]));
        assert_eq!(evidence[1],ChainEvidence::hidden(1));
        // Contradictions with the owner's revealed fields are rejected and leave it unchanged.
        assert!(state.reveal(1,0,4).is_err());assert!(state.reveal(1,1,reference.inactive_index(1)).is_err());
        assert_eq!(state.revealed_indices()[1],[None,None,Some(value[2]),None,None]);
        state.remask(1,2).unwrap();
        // A revealed ⊥ at slot 0 is EMPTY: stopped by slot 0, which implies the whole tail.
        state.reveal(0,3,reference.inactive_index(0)).unwrap();
        let evidence=state.to_chain_evidence(&documents);
        assert_eq!(evidence[0].stopped_by,Some(0));assert_eq!(evidence[0].continues_through,None);
        assert_eq!(evidence[0].fields,ChainEvidence::hidden(2).fields);
        assert_eq!(state.implied_empty_from(&documents[0]),Some(0));assert_eq!(state.implied_empty_from(&documents[1]),None);
        // NONE is the source-width token.
        let revealed=MaskedState::revealed(&plan,&domains,&reference,5,4,&assignments,&[[true,false,false,true,false],[false;5],[false;5],[false;5]]).unwrap();
        let evidence=revealed.to_chain_evidence(&documents);
        assert_eq!(evidence[0].fields[0][0],FieldEvidence::Values(vec![0]));
        assert_eq!(evidence[0].fields[0][3],FieldEvidence::Values(vec![2]));
        assert_eq!(evidence[0].continues_through,Some(0));
    }

    #[test]
    fn revealed_inputs_are_value_indicators_and_supplied_fields_are_fixed() {
        let device=Device::ndarray();let (plan,domains,reference,assignments,context)=fixture(&device);
        let constraint=FieldConstraint {values:assignments[0].clone().unwrap(),known:[false,true,false,false,false]};
        let mut state=MaskedState::revealed(&plan,&domains,&reference,5,4,&assignments,&[[true,false,false,true,false],[false;5],[false;5],[false;5]]).unwrap()
            .with_supplied(&[Some(constraint),None,None,None],&reference,&domains).unwrap();
        assert!(state.remask(0,1).is_err());assert!(state.reveal(0,1,0).is_err());
        assert_eq!(state.supplied_indices()[0][1],Some(0));assert_eq!(state.revealed_indices()[0][1],None);
        assert_eq!(values(state.revealed_mask().float())[..10],[1.0,1.0,0.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0]);
        let (relation,token,byte,inactive)=state.revealed_inputs();
        assert_eq!(values(relation)[..10],[1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]);
        // Both tokens of "ab" span bytes 0..2, so boundary 0 has two aliases sharing its unit
        // mass; object start is positive NONE: its own token.
        let width=context.none+1;
        assert_eq!(values(token[0].clone())[..width],[0.5,0.5,0.0]);
        assert_eq!(values(token[2].clone())[..width],[0.0,0.0,1.0]);
        assert_eq!(values(token[1].clone())[..width],[0.0;3]);
        assert!((values(byte.sum_dim(3))[..4].iter().sum::<f32>()-2.0).abs()<1e-6);
        assert_eq!(values(inactive)[..4],[0.0;4]);
        state.remask(0,0).unwrap();
        assert_eq!(values(state.revealed_mask().float())[0],0.0);
    }
    #[test]
    fn hidden_state_retains_source_when_document_has_no_slots() {
        let device=Device::ndarray();let layout=DocumentLayout::one_document_per_row(&[2],2);
        let plan=SlotPlan::logical(&layout,&[vec![Vec::<usize>::new()]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,1],&device),&[
            SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        ],Tensor::zeros([1],&device)).unwrap();
        let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1])],2,1,&device).unwrap();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let state=MaskedState::hidden(&plan,&domains,&reference,2,1).unwrap();
        assert_eq!(state.owners(),0);
        assert_eq!(state.revealed_mask().dims(),[1,0,5]);
        let (relation,tokens,bytes,inactive)=state.revealed_inputs();
        assert_eq!(relation.dims(),[1,0,2]);
        assert!(tokens.iter().all(|token|token.dims()==[1,0,3]));
        assert_eq!(bytes.dims(),[1,0,4,2]);
        assert_eq!(inactive.dims(),[1,0,4]);
        assert_eq!(context.slot_documents[0].len(),0);
    }
    #[test]
    fn empty_relation_can_be_remasked_and_the_same_slot_reopened() {
        let device=Device::ndarray();let (plan,domains,reference,assignments,_)=fixture(&device);
        let mut state=MaskedState::hidden(&plan,&domains,&reference,5,4).unwrap();
        state.reveal(0,0,4).unwrap();
        assert_eq!(state.revealed_indices()[0][0],Some(4));
        state.remask(0,0).unwrap();
        assert_eq!(state.revealed_indices()[0][0],None);
        let values=state.canonical_assignment(0,assignments[0].as_ref().unwrap()).unwrap();
        for (field,&value) in values.iter().enumerate() { state.reveal(0,field,value).unwrap(); }
        assert_eq!(state.revealed_indices()[0],values.map(Some));
        assert_eq!(state.owners(),4);
    }
}
