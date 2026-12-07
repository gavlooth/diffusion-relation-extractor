//! Soft-masked annotation state on canonical source-boundary supports (plan §A2, §A4) and its
//! chain evidence.
use std::{cell::RefCell,collections::{BTreeMap,HashMap}, sync::Arc};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use crate::chain_circuit::{CanonicalFieldMarginals,ChainDocument,ChainEvidence,EndpointLogFactors,FieldEvidence,HeldFieldLaws,HeldRows};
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
    addresses: Tensor<1, Int>, // token * classes + byte, in canonical alias order
}
struct SlotPositions {
    hidden: usize,
    rows: BTreeMap<usize, i32>,
    features: Tensor<2>,
}

thread_local! {
    static SLOT_POSITIONS: RefCell<Option<SlotPositions>> = const { RefCell::new(None) };
}

fn slot_positions(owners:&[Option<Slot>],batch:usize,queries:usize,hidden:usize,device:&Device)->Tensor<3> {
    if queries==0 {return Tensor::zeros([batch,queries,hidden],device);}
    let plain=device.clone().without_autodiff();
    let mut ids=owners.iter().flatten().map(|slot|slot.logical_id).collect::<Vec<_>>();
    ids.sort_unstable();
    ids.dedup();
    let positions=SLOT_POSITIONS.with(|cache|{
        let fresh=||SlotPositions{hidden,rows:BTreeMap::new(),features:Tensor::zeros([1,hidden],&plain)};
        let mut cache=cache.borrow_mut();
        let cache=cache.get_or_insert_with(fresh);
        if cache.hidden!=hidden||cache.features.device()!=plain {*cache=fresh();}
        let mut missing=ids.iter().copied().filter(|id|!cache.rows.contains_key(id)).collect::<Vec<_>>();
        // Reuse the current table while logical IDs grow. Replace it when different IDs
        // would retain more unused rows than the current call can use.
        if !missing.is_empty()&&cache.rows.len()+missing.len()>2*ids.len() {
            *cache=fresh();
            missing=ids;
        }
        if !missing.is_empty() {
            let first=cache.rows.len()+1;
            cache.rows.extend(missing.iter().enumerate().map(|(i,&id)|(id,(first+i) as i32)));
            let features=missing.iter().flat_map(|&id|position_features(id,hidden)).collect::<Vec<_>>();
            cache.features=Tensor::cat(vec![cache.features.clone(),float(features,[missing.len(),hidden],&plain)],0);
        }
        let at=int(owners.iter().map(|slot|slot.map_or(0,|slot|cache.rows[&slot.logical_id])).collect(),[owners.len()],&plain);
        cache.features.clone().select(0,at).reshape([batch,queries,hidden])
    });
    if device.is_autodiff(){positions.autodiff()}else{positions}
}

/// Supports and reverse aliases are immutable and shared across trajectory states.
/// Endpoints are sorted unique raw boundaries, positive NONE, then inactive.
#[derive(Debug, Clone)]
pub struct FieldReference {
    documents: Arc<Vec<DocumentReference>>,
    owner_documents: Arc<Vec<usize>>,
    /// Per physical row, the index of each of its documents in `documents`.
    row_documents: Arc<Vec<Vec<usize>>>,
    owners: Arc<Vec<Option<Slot>>>,
    positions: Tensor<3>,
    graph_offsets: Tensor<1, Int>,
    graph_edges: Tensor<1, Int>,
    legal: Tensor<3, Bool>,
    inactive_indices: Tensor<3, Int>,
    counts: Tensor<3>,
    batch: usize,
    queries: usize,
    width: usize,
    classes: usize,
    maximum: usize,
}
impl FieldReference {
    /// Connect each slot to the other slots of its document.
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
                let mut canonical=Vec::new(); let mut addresses=Vec::new();
                for (index,addresses_list) in aliases.iter().enumerate() {
                    for &pair in addresses_list {
                        pairs.push(pair); lookup.insert(pair,index);
                        canonical.push(index as i32);
                        addresses.push((pair.token*classes+pair.byte_offset) as i32);
                    }
                }
                pairs.sort_unstable();
                let count=canonical.len();
                let owner_indices=plan.rows()[row].iter().enumerate().filter_map(|(query,slot)|
                    (slot.document==document).then_some((row*queries+query) as i32)).collect::<Vec<_>>();
                let owner_count=owner_indices.len();
                documents.push(DocumentReference { boundaries,pairs,aliases,lookup,
                    owners:int(owner_indices,[owner_count],&device), canonical:int(canonical,[count],&device),
                    addresses:int(addresses,[count],&device) });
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
            ranges.into_iter().map(|ranges| {
                let count=ranges.iter().map(|range|range.len()).sum::<usize>();
                (ranges,count)
            }).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        let document_edges=query_ranges.iter().flatten().map(|(_,count)| {
            *count*count.saturating_sub(1).max(1)
        }).sum::<usize>();
        let padding_edges=batch*queries-plan.slot_count(); let edge_count=document_edges+padding_edges;
        let mut offsets=Vec::with_capacity(batch*queries+1); let mut edges=Vec::with_capacity(edge_count); offsets.push(0);
        let hidden=context.values.dims()[2];
        for row in 0..batch { for query in 0..queries {
            let own=(row*queries+query) as i32;
            if let Some(slot)=plan.slot(row,query) {
                let (ranges,count)=&query_ranges[row][slot.document];
                if *count==1 { edges.push(own); }
                else {
                    for range in ranges {
                        edges.extend((range.start..range.end.min(query))
                            .chain(range.start.max(query+1)..range.end)
                            .map(|other|(row*queries+other) as i32));
                    }
                }
            } else { edges.push(own); }
            offsets.push(edges.len() as i32);
        }}
        drop(host_phase);
        dre_core::profile::phase_values("field_reference_shape",&[batch as f32,queries as f32,document_edges as f32,padding_edges as f32]);
        // Other-slot edges are symmetric. A private self edge marks an own-only row.
        let (graph_offsets,graph_edges)=(int(offsets,[batch*queries+1],&device),int(edges,[edge_count],&device));
        let positions=slot_positions(&owners,batch,queries,hidden,&device);
        let inactive_indices=int(owner_documents.iter().map(|&document|
            (documents[document].aliases.len()-1) as i32).collect(),[batch,queries,1],&device);
        Ok(Self { documents:Arc::new(documents),owner_documents:Arc::new(owner_documents),row_documents:Arc::new(rows),owners:Arc::new(owners),
            positions,graph_offsets,graph_edges,inactive_indices,
            legal:boolean(legal,[batch,queries,maximum],&device),counts:float(counts,[batch,queries,1],&device),
            batch,queries,width,classes,maximum })
    }
    pub fn positions(&self)->Tensor<3> { self.positions.clone() }
    pub(crate) fn inactive_indices(&self,device:&Device)->Tensor<3,Int> {
        let indices=self.inactive_indices.clone().inner();
        if device.is_autodiff(){indices.autodiff()}else{indices}
    }
    pub fn detached_for(&self,autodiff:bool)->Self {
        let mut result=self.clone();
        result.documents=Arc::new(self.documents.iter().map(|document| DocumentReference {
            owners: convert_int(document.owners.clone(), autodiff),
            canonical: convert_int(document.canonical.clone(), autodiff),
            addresses: convert_int(document.addresses.clone(), autodiff),
            ..document.clone()
        }).collect());
        result.positions=convert3(self.positions.clone(),autodiff);
        result.graph_offsets=convert_int(self.graph_offsets.clone(),autodiff);
        result.graph_edges=convert_int(self.graph_edges.clone(),autodiff);
        result.legal=convert_bool(self.legal.clone(),autodiff);
        result.inactive_indices=convert_int(self.inactive_indices.clone(),autodiff);
        result.counts=convert3(self.counts.clone(),autodiff);
        result
    }
    pub fn slots(&self,slots:&SlotTensors)->SlotTensors {
        SlotTensors { graph_offsets:self.graph_offsets.clone(),graph_edges:self.graph_edges.clone(),..slots.clone() }
    }
    pub fn owner_slot(&self,owner:usize)->Option<Slot> { self.owners.get(owner).copied().flatten() }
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
    /// The index of a physical row's document among this reference's documents.
    pub fn document_index(&self,row:usize,document:usize)->Option<usize> { self.row_documents.get(row)?.get(document).copied() }
    /// The documents of this reference, in row order.
    pub fn document_count(&self)->usize { self.documents.len() }
    /// Sorted unique raw boundaries of one document (by `document_index`).
    pub fn document_boundaries(&self,document:usize)->&[usize] { &self.documents[document].boundaries }
    pub fn logical_slot(&self,owner:usize)->Option<usize> { self.owners.get(owner)?.map(|slot|slot.logical_id) }
    pub fn endpoint_legal_mask(&self)->Tensor<3,Bool> { self.legal.clone() }
    /// Collapse exact alias log masses to raw boundaries within each document, summing each
    /// boundary's aliases in log space. Only real owners are selected; padding and values outside a
    /// document's support are −∞.
    pub(crate) fn canonical_log_mass(&self,aliases:Tensor<4>,inactive:Tensor<3>)->Result<Tensor<3>,String>{
        if aliases.dims()!=[self.batch,self.queries,self.width,self.classes]
            || inactive.dims()!=[self.batch,self.queries,1] {
            return Err("canonical reference differs from the endpoint law".into());
        }
        let device=aliases.device();let owners=self.batch*self.queries;
        // A zero in Burn's reshape copies the corresponding input dimension.
        if owners==0 {
            return Ok(Tensor::full([self.batch,self.queries,self.maximum],f32::NEG_INFINITY,&device));
        }
        let aliases=aliases.reshape([owners,self.width*self.classes]);
        let inactive=inactive.reshape([owners,1]);
        let mut output=Tensor::<2>::full([owners,self.maximum],f32::NEG_INFINITY,&device);
        for doc in self.documents.iter(){
            let count=doc.owners.dims()[0];if count==0{continue;}
            let values=aliases.clone().select(0,doc.owners.clone()).select(1,doc.addresses.clone());
            // Each boundary on its largest alias, so no alias flushes against another boundary's.
            let top=crate::chain_kernels::finite_shift(Tensor::<2>::full([count,self.maximum],f32::NEG_INFINITY,&device)
                .select_assign(1,doc.canonical.clone(),values.clone(),IndexingUpdateOp::Max));
            let shares=(values-top.clone().select(1,doc.canonical.clone())).exp();
            let rows=(crate::chain_kernels::safe_log(Tensor::<2>::zeros([count,self.maximum],&device)
                .select_assign(1,doc.canonical.clone(),shares,IndexingUpdateOp::Add))+top)
                .slice_assign([0..count,doc.aliases.len()-1..doc.aliases.len()],inactive.clone().select(0,doc.owners.clone()));
            output=output.select_assign(0,doc.owners.clone(),rows,IndexingUpdateOp::Assign);
        }
        Ok(output.reshape([self.batch,self.queries,self.maximum]))
    }
    /// Keep one factor per boundary until the byte law reads its legal aliases.
    pub(crate) fn alias_factors(&self,canonical:[Tensor<3>;4])->EndpointLogFactors{
        EndpointLogFactors {canonical,reference:self.clone()}
    }
    pub(crate) fn document_aliases(&self,row:usize,document:usize)->&[Vec<PointerEndpoint>]{
        &self.documents[self.row_documents[row][document]].aliases
    }
    fn document(&self,owner:usize)->&DocumentReference { &self.documents[self.owner_documents[owner]] }
}
fn convert3(value:Tensor<3>,autodiff:bool)->Tensor<3> {
    if autodiff { value.inner().autodiff().detach() } else { value.inner().detach() }
}
fn convert_int<const D:usize>(value:Tensor<D,Int>,autodiff:bool)->Tensor<D,Int> {
    if autodiff { value.inner().autodiff() } else { value.inner() }
}
fn convert_bool<const D:usize>(value:Tensor<D,Bool>,autodiff:bool)->Tensor<D,Bool> {
    if autodiff { value.inner().autodiff() } else { value.inner() }
}

/// Every field of a real slot is revealed with one canonical value or hidden (plan §A2, §A4).
/// Supplied fields are revealed and fixed: never targets, never re-masked. Hidden fields are
/// seen by the denoiser through the soft mask of the previous prediction; revealed fields are
/// the chain's exact evidence. Field order: R, subject start, subject end, object start, object
/// end. Endpoint values are canonical indices of `FieldReference` (boundaries, positive NONE,
/// then inactive ⊥). An EMPTY relation constrains only its own slot.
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
    soft_mask:Option<SoftMask>,
    /// Held log ψ rows `[B,Q,R]` and `[B,Q,T+1]` per endpoint, the byte sums of the calls the
    /// endpoint rows were held at (none at γ = 1), and which fields have one.
    held_relation:Option<Tensor<3>>,
    held_endpoints:Option<[Tensor<3>;4]>,
    /// Conditional byte query `[B,Q,C]` at the last hidden call; the source term is immutable.
    held_byte_queries:Option<[Tensor<3>;4]>,
    held_byte_sums:Option<[Tensor<3>;4]>,
    held:Vec<[bool;5]>,
    /// Supplied mention pairs of each reference document (`FieldReference::document_index`).
    mention_aliases:Vec<Option<Vec<[PointerEndpoint;2]>>>,
}

struct StateRowTransfer<'a> {
    state: &'a MaskedState,
    source: Tensor<1, Int>,
    target: Tensor<1, Int>,
    count: usize,
}

#[derive(Clone, Copy)]
enum RowColumns { Features, SourceWithNone }

fn transfer_state_tensor<const D: usize>(
    transfers: &[StateRowTransfer<'_>],
    dims: [usize; D],
    device: &Device,
    layout: RowColumns,
    field: impl Fn(&MaskedState) -> Option<&Tensor<D>>,
) -> Option<Tensor<D>> {
    let columns = dims[2..].iter().product();
    let mut values = Vec::new();
    let mut indices = Vec::new();
    let plain = device.clone().without_autodiff();
    for transfer in transfers {
        let Some(tensor) = field(transfer.state) else { continue; };
        let old_columns = tensor.dims()[2..].iter().product();
        let picked = tensor.clone().inner().reshape([transfer.state.owners(), old_columns])
            .select(0, transfer.source.clone());
        let picked = if columns == old_columns {
            picked
        } else {
            // Source-token rows retain their trailing NONE when the physical width changes.
            // Canonical features simply use the widest support of the selected documents.
            let none = matches!(layout, RowColumns::SourceWithNone).then(||
                picked.clone().narrow(1, old_columns - 1, 1));
            let special = usize::from(none.is_some());
            let mut pieces = vec![picked.clone().narrow(1, 0, old_columns.min(columns) - special)];
            if old_columns < columns {
                pieces.push(Tensor::zeros([transfer.count, columns - old_columns], (&plain, picked.dtype())));
            }
            pieces.extend(none);
            Tensor::cat(pieces, 1)
        };
        values.push(picked);
        indices.push(transfer.target.clone());
    }
    if values.is_empty() { return None; }
    let result = Tensor::<2>::zeros([dims[0] * dims[1], columns], (&plain, values[0].dtype()))
        .select_assign(0, Tensor::cat(indices, 0), Tensor::cat(values, 0), IndexingUpdateOp::Assign)
        .reshape(dims);
    Some(if device.is_autodiff() { result.autodiff().detach() } else { result })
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
        Ok(Self {no_relation,labels,reference:reference.clone(),relation_supports:Arc::new(supports),
            revealed:vec![[None;5];owners],supplied:vec![[None;5];owners],soft_mask:None,
            held_relation:None,held_endpoints:None,held_byte_queries:None,held_byte_sums:None,held:vec![[false;5];owners],
            mention_aliases:vec![None;reference.documents.len()]})
    }
    /// Re-index existing rows by (physical source row, document, creation rank), not by the
    /// previous padded stride. Births and padding have neither observations nor held/soft rows.
    pub fn expanded(&self,plan:&SlotPlan,domains:&RelationDomains,reference:&FieldReference)->Result<Self,String> {
        let old=&self.reference;
        if (reference.batch,reference.width,reference.classes)!=(old.batch,old.width,old.classes)
            || old.documents.len()!=reference.documents.len()
            || old.documents.iter().zip(reference.documents.iter()).any(|(a,b)|a.boundaries!=b.boundaries||a.aliases!=b.aliases) {
            return Err("slot growth cannot change source boundary supports".into());
        }
        let mut next=Self::hidden(plan,domains,reference,self.labels,self.no_relation)?;
        let mut by_id:HashMap<_,_>=old.owners.iter().enumerate()
            .filter_map(|(owner,slot)|slot.map(|id|(id,owner))).collect();
        let mut map=vec![vec![None;reference.queries];reference.batch];
        let (mut src,mut dst)=(Vec::with_capacity(by_id.len()),Vec::with_capacity(by_id.len()));
        for (owner,slot) in reference.owners.iter().enumerate() {
            let Some(id)=slot else {continue;};
            if plan.slot(id.row,owner%reference.queries)!=Some(id) {return Err("slot plan and reference disagree".into());}
            let Some(prior)=by_id.remove(id) else {continue;};
            if next.relation_supports[owner]!=self.relation_supports[prior] {return Err("slot growth changed legal relation support".into());}
            next.supplied[owner]=self.supplied[prior];
            next.revealed[owner]=self.revealed[prior];
            next.held[owner]=self.held[prior];
            next.check_owner(owner)?;
            map[id.row][owner%reference.queries]=Some(prior%old.queries);
            src.push(prior as i32);dst.push(owner as i32);
        }
        if !by_id.is_empty() {return Err("slot growth removed a materialized ID".into());}
        next.soft_mask=self.soft_mask.as_ref().map(|mask|mask.remap(&map));
        if self.held_relation.is_some() {
            let n=src.len();let device=self.device();
            let src=int(src,[n],&device);let dst=int(dst,[n],&device);
            let remap=|tensor:Tensor<3>| {
                let channels=tensor.dims()[2];
                let output=Tensor::<2>::zeros([next.owners(),channels],&tensor.device());
                let output=if n==0 {output} else {
                    let rows=tensor.reshape([self.owners(),channels]).select(0,src.clone());
                    output.select_assign(0,dst.clone(),rows,IndexingUpdateOp::Assign)
                };
                output.reshape([reference.batch,reference.queries,channels])
            };
            let relation=self.held_relation.clone().map(&remap);
            let endpoints=self.held_endpoints.clone().map(|a|a.map(&remap));
            let sums=self.held_byte_sums.clone().map(|a|a.map(&remap));
            let bytes=self.held_byte_queries.clone().map(|a|a.map(&remap));
            next.held_relation=relation;next.held_endpoints=endpoints;next.held_byte_sums=sums;
            next.held_byte_queries=bytes;
        }
        next.mention_aliases=self.mention_aliases.clone();
        Ok(next)
    }

    /// Gather or join document rows, using (source row, destination row) pairs for each state.
    /// Existing logical slots keep their values and saved laws. Newborn and padding storage is zero.
    pub fn from_document_rows(
        plan: &SlotPlan,
        domains: &RelationDomains,
        reference: &FieldReference,
        labels: usize,
        no_relation: usize,
        inputs: &[(&Self, &[(usize, usize)])],
    ) -> Result<Self, String> {
        let mut next = Self::hidden(plan, domains, reference, labels, no_relation)?;
        let device = next.device();
        let plain = device.clone().without_autodiff();
        let [batch, queries] = [reference.batch, reference.queries];
        let mut occupied = vec![false; batch];
        let mut present = vec![false; next.owners()];
        let mut transfers = Vec::with_capacity(inputs.len());
        for &(state, rows) in inputs {
            let old = &state.reference;
            if (old.classes, state.labels, state.no_relation) != (reference.classes, labels, no_relation) {
                return Err("document rows must share the byte and relation axes".into());
            }
            let (mut source, mut target) = (Vec::new(), Vec::new());
            for &(from, to) in rows {
                if from >= old.batch || to >= batch || std::mem::replace(&mut occupied[to], true) {
                    return Err("invalid or duplicate destination document row".into());
                }
                let old_docs = &old.row_documents[from];
                let new_docs = &reference.row_documents[to];
                let same_support = old_docs.len() == new_docs.len() && old_docs.iter().zip(new_docs).all(|(&a, &b)| {
                    let old=&old.documents[a];let new=&reference.documents[b];
                    old.boundaries == new.boundaries
                        && old.aliases[..old.boundaries.len()] == new.aliases[..new.boundaries.len()]
                });
                if !same_support { return Err("document row changed its endpoint supports".into()); }
                for (&a, &b) in old_docs.iter().zip(new_docs) {
                    next.mention_aliases[b] = state.mention_aliases[a].clone().map(|mut mentions| {
                        for point in mentions.iter_mut().flatten() {
                            if point.token == old.width - 1 { point.token = reference.width - 1; }
                        }
                        mentions
                    });
                }
                let first = from * old.queries;
                let old_slots = &old.owners[first..first + old.queries];
                for (query, old_slot) in old_slots.iter().map_while(Option::as_ref).enumerate() {
                    let a = first + query;
                    let b = to * queries + query;
                    if plan.slot(to, query).is_none_or(|slot| {
                        (old_slot.document, old_slot.logical_id) != (slot.document, slot.logical_id)
                            || state.relation_supports[a] != next.relation_supports[b]
                    }) {
                        return Err("document row changed the identity or support of an existing slot".into());
                    }
                    next.revealed[b] = state.revealed[a];
                    next.supplied[b] = state.supplied[a];
                    next.held[b] = state.held[a];
                    present[b] = state.soft_mask.as_ref().is_some_and(|mask| mask.present[a]);
                    source.push(a as i32);
                    target.push(b as i32);
                }
            }
            let count = source.len();
            if count > 0 {
                transfers.push(StateRowTransfer { state, source: int(source, [count], &plain),
                    target: int(target, [count], &plain), count });
            }
        }
        let held = |channels, field: fn(&Self) -> Option<&Tensor<3>>| {
            transfer_state_tensor(&transfers, [batch, queries, channels], &device, RowColumns::Features, field)
        };
        next.held_relation = held(labels, |state| state.held_relation.as_ref());
        let fields = |channels, layout, field: fn(&Self) -> Option<&[Tensor<3>; 4]>| {
            // Both the held and the resulting layouts have all four endpoint laws together.
            transfer_state_tensor(&transfers, [batch, queries, channels], &device, layout, |state| field(state).map(|p| &p[0]))
                .map(|first| {
                    let at = |i| transfer_state_tensor(&transfers, [batch, queries, channels], &device, layout,
                        |state| field(state).map(|p| &p[i])).expect("the four held endpoint laws have the same owners");
                    [first, at(1), at(2), at(3)]
                })
        };
        next.held_endpoints = fields(reference.width, RowColumns::SourceWithNone, |state| state.held_endpoints.as_ref());
        next.held_byte_queries = fields(reference.classes, RowColumns::Features, |state| state.held_byte_queries.as_ref());
        next.held_byte_sums = fields(reference.width, RowColumns::SourceWithNone, |state| state.held_byte_sums.as_ref());
        if let Some(first) = transfers.iter().find_map(|part| part.state.soft_mask.as_ref()) {
            if transfers.iter().filter_map(|part| part.state.soft_mask.as_ref())
                .any(|mask| mask.input_closed != first.input_closed)
            {
                return Err("document rows have different soft input settings".into());
            }
            let soft = |channels, layout, field: &dyn Fn(&SoftMask) -> &Tensor<3>| {
                transfer_state_tensor(&transfers, [batch, queries, channels], &device, layout,
                    |state| state.soft_mask.as_ref().map(field)).expect("a transferred soft mask")
            };
            next.soft_mask = Some(SoftMask {
                relation: soft(labels, RowColumns::Features, &|mask| &mask.relation),
                evidence_relation: soft(labels, RowColumns::Features, &|mask| &mask.evidence_relation),
                evidence_canonical: std::array::from_fn(|i| soft(reference.maximum, RowColumns::Features, &|mask| &mask.evidence_canonical[i])),
                token: std::array::from_fn(|i| soft(reference.width, RowColumns::SourceWithNone, &|mask| &mask.token[i])),
                inactive: soft(4, RowColumns::Features, &|mask| &mask.inactive),
                entropy: soft(5, RowColumns::Features, &|mask| &mask.entropy),
                byte: transfer_state_tensor(&transfers, [batch, queries, 4, reference.classes], &device, RowColumns::Features,
                    |state| state.soft_mask.as_ref().map(|mask| &mask.byte)).expect("a transferred soft mask"),
                endpoint_interactions: transfer_state_tensor(
                    &transfers, [batch, queries, 4, first.endpoint_interactions.dims()[3]], &device, RowColumns::Features,
                    |state| state.soft_mask.as_ref().map(|mask| &mask.endpoint_interactions),
                ).expect("transferred soft endpoint interactions"),
                present: Arc::new(present),
                input_closed: first.input_closed,
            });
        }
        Ok(next)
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
        Ok(state)
    }
    pub fn owners(&self)->usize { self.revealed.len() }
    pub fn reference(&self)->&FieldReference { &self.reference }
    pub fn allows_relation(&self,owner:usize,label:usize)->bool { self.relation_supports[owner].contains(&label) }
    /// Canonical values of a whole assignment; EMPTY maps every endpoint to ⊥.
    pub fn canonical_assignment(&self,owner:usize,assignment:&FieldAssignment)->Result<[usize;5],String> {
        if !self.allows_relation(owner,assignment.relation) { return Err("relation outside legal support".into()); }
        let mut values=[self.reference.inactive_index(owner);5];values[0]=assignment.relation;
        if assignment.relation!=self.no_relation {
            for field in 0..4 { values[field+1]=self.reference.canonical_index(owner,assignment.endpoints[field]).ok_or("endpoint outside legal source aliases")?; }
        }
        Ok(values)
    }
    fn value(&self,owner:usize,field:usize)->Option<usize> { self.supplied[owner][field].or(self.revealed[owner][field]) }
    pub fn owner_conditioning(&self,owner:usize)->[Option<usize>;5] {
        std::array::from_fn(|field|self.value(owner,field))
    }
    /// One owner's revealed and supplied values must be one possible slot value.
    fn check_owner(&self,owner:usize)->Result<(),String> {
        let values=self.owner_conditioning(owner);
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
        Ok(())
    }
    /// Hide one predicted field again (learned re-masking, design §B4).
    pub fn remask(&mut self,owner:usize,field:usize)->Result<(),String> {
        if owner>=self.owners()||field>=5 { return Err("remask addresses no field".into()); }
        if self.supplied[owner][field].is_some() { return Err("supplied fields are never re-masked".into()); }
        self.revealed[owner][field]=None;Ok(())
    }
    /// The soft mask read by the denoiser for this state's hidden fields (design §B1).
    pub fn with_soft_mask(mut self,mask:SoftMask)->Self {
        self.set_soft_mask(mask);self
    }
    pub fn set_soft_mask(&mut self,mask:SoftMask) {
        self.check_soft_mask(&mask);
        self.soft_mask=Some(mask);
    }
    /// `mask` for the owners of the physical `rows`; every other owner keeps its soft mask (no
    /// soft mask when the state has none): a row that is not advanced stays unchanged.
    pub fn set_soft_mask_rows(&mut self,mask:SoftMask,rows:&[usize]) {
        self.check_soft_mask(&mask);
        let queries=self.reference.queries;
        let take=(0..self.owners()).map(|owner|rows.contains(&(owner/queries))).collect::<Vec<_>>();
        self.soft_mask=Some(if take.iter().all(|&take|take) {mask} else {match &self.soft_mask {
            Some(old)=>old.with_owners_of(&mask,&take),
            None=>mask.kept(&take),
        }});
    }
    fn check_soft_mask(&self,mask:&SoftMask) {
        let [batch,queries]=[self.reference.batch,self.reference.queries];
        assert_eq!(mask.relation.dims(),[batch,queries,self.labels],"soft mask differs from the slot set");
        assert_eq!(mask.present.len(),batch*queries,"soft mask differs from the slot set");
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
        Ok(self)
    }
    /// Set one document's mention pairs used by every supplied positive slot of it.
    pub fn with_supplied_mentions(&mut self,document:usize,mentions:Option<Vec<[PointerEndpoint;2]>>)->Result<(),String> {
        let reference=self.reference.documents.get(document).ok_or("supplied mentions address no source document")?;
        if let Some(aliases)=&mentions {
            if aliases.iter().flatten().any(|address|address.token>=self.reference.width-1 || !reference.lookup.contains_key(address)) {
                return Err("supplied mention is outside its source support".into());
            }
        }
        self.mention_aliases[document]=mentions.map(|mut a|{a.sort_unstable();a.dedup();a});
        Ok(())
    }
    /// One document's supplied mention pairs (`FieldReference::document_index`).
    pub fn supplied_endpoint_mentions(&self,document:usize)->Option<&[[PointerEndpoint;2]]> {
        self.mention_aliases.get(document)?.as_deref()
    }
    /// Predicted reveals per owner; supplied fields excluded.
    pub fn revealed_indices(&self)->&[[Option<usize>;5]] { &self.revealed }
    pub fn supplied_indices(&self)->&[[Option<usize>;5]] { &self.supplied }
    /// All hard observations, including explicitly inactive endpoints, are local to their slot.
    pub fn to_chain_evidence(&self,documents:&[ChainDocument])->Vec<ChainEvidence> {
        let queries=self.reference.queries;
        documents.iter().map(|document|{
            let mut evidence=ChainEvidence::hidden(document.slots.len());
            for (position,&slot) in document.slots.iter().enumerate() {
                let owner=document.row*queries+slot;let values=self.owner_conditioning(owner);
                for (field,value) in values.iter().enumerate() {
                    let Some(value)=*value else { continue; };
                    evidence.fields[position][field]=if field==0 {FieldEvidence::Values(vec![value])}
                    else if value==self.reference.inactive_index(owner) {
                        FieldEvidence::Values(vec![self.reference.width]) // null after the positive NONE coordinate
                    } else {FieldEvidence::EndpointValues(self.reference.aliases(owner,value).to_vec())};
                }
            }
            evidence.supplied_endpoint_mentions=self.reference.document_index(document.row,document.source_document)
                .and_then(|index|self.mention_aliases[index].clone());
            evidence
        }).collect()
    }

    /// Store this call's outputs for the owners of the physical `rows` (plan §A4 steps 5 and 9):
    /// every hidden field's ψ row becomes its held row, and the next soft mask is this call's
    /// marginals, with each field the call re-masks reading its leave-one-out law instead
    /// (`left_out`: per field index, the rows of the canonical held-row leave-one-out and the
    /// owners re-masked there; S1 Algorithm 2 line 6). Other rows keep their held rows and soft
    /// mask. Rows of fields that stay revealed are never read (λ is zero at revealed fields).
    pub fn record_call(&mut self,step:&TripletStep,marginals:&CanonicalFieldMarginals,left_out:&[HeldFieldLaws],rows:&[usize]) {
        let [batch,queries]=[self.reference.batch,self.reference.queries];let owners=batch*queries;
        let device=step.hidden.device();
        let hidden=(0..owners).map(|owner|std::array::from_fn::<bool,5,_>(|field|
            rows.contains(&(owner/queries.max(1)))&&self.value(owner,field).is_none())).collect::<Vec<_>>();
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
        let old=self.held_byte_queries.take();
        self.held_byte_queries=Some(std::array::from_fn(|field|keep(byte_query(step,field),
            old.as_ref().map(|old|old[field].clone()),field+1)));
        let old=self.held_byte_sums.take();
        self.held_byte_sums=step.call.byte_sums().map(|sums|std::array::from_fn(|field|
            keep(detach(sums[field].clone()),old.as_ref().map(|old|old[field].clone()),field+1)));
        for (held,hidden) in self.held.iter_mut().zip(&hidden) { for field in 0..5 { held[field]|=hidden[field]; } }
        let next=step.replace_soft_mask_rows(step.soft_mask(marginals,&self.reference),left_out,&self.reference)
            .expect("recorded replacement rows match the call");
        self.set_soft_mask_rows(next,rows);
    }
    /// Per-document held rows for the current step's circuit. When no field has ever been
    /// revealed, every flag is false; no prior-call tensor is required on the first draw.
    pub fn held_rows(&self,step:&TripletStep)->HeldRows {
        let queries=self.reference.queries;
        HeldRows {
            relation:self.held_relation.clone().unwrap_or_else(||step.heads.relation_log_potential.clone().inner()),
            endpoints:self.held_endpoints.clone().unwrap_or_else(||step.heads.endpoint_log_potential.clone().map(Tensor::inner)),
            byte_queries:self.held_byte_queries.clone().unwrap_or_else(||std::array::from_fn(|field|byte_query(step,field))),
            held:step.call.documents().iter().map(|document|document.slots.iter().map(|&slot|{
                let owner=document.row*queries+slot;
                std::array::from_fn(|field|self.held[owner][field]&&self.revealed[owner][field].is_some())
            }).collect()).collect(),
            byte_sums:self.held_byte_sums.clone().or_else(||step.call.byte_sums()),
        }
    }
    fn device(&self)->Device { self.reference.positions.device() }
    /// `[B,Q,5]`: true where a field is revealed or supplied.
    pub fn revealed_mask(&self)->Tensor<3,Bool> {
        let [batch,queries]=[self.reference.batch,self.reference.queries];
        let flags=(0..self.owners()).flat_map(|owner|(0..5).map(move |field|self.value(owner,field).is_some()));
        boolean(flags.collect(),[batch,queries,5],&self.device())
    }
    /// Value embedding inputs of revealed and supplied fields (design §B1), zero for hidden ones:
    /// relation one-hot `[B,Q,R]`, each endpoint's token `[B,Q,T+1]` and byte `[B,Q,4,C]` mass
    /// (aliases of one boundary share its unit mass; NONE is its own token) and ⊥ indicator `[B,Q,4]`.
    /// Built directly by sparse alias scatter without materializing `[B,Q,4,maximum]`.
    pub fn revealed_inputs(&self)->(Tensor<3>,[Tensor<3>;4],Tensor<4>,Tensor<3>) {
        let [batch,queries]=[self.reference.batch,self.reference.queries];
        let (labels,width,classes)=(self.labels,self.reference.width,self.reference.classes);
        let device=self.device();
        if queries==0 {
            return (Tensor::zeros([batch,queries,labels],&device),
                std::array::from_fn(|_|Tensor::zeros([batch,queries,width],&device)),
                Tensor::zeros([batch,queries,4,classes],&device),
                Tensor::zeros([batch,queries,4],&device));
        }
        let owners=self.owners();
        let mut rel_idx=Vec::new();
        let mut tok_idx:[Vec<i32>;4]=Default::default();
        let mut tok_val:[Vec<f32>;4]=Default::default();
        let mut byte_idx=Vec::new();
        let mut byte_val=Vec::new();
        let mut inactive=vec![0.0f32;owners*4];
        for owner in 0..owners {
            if let Some(rel)=self.value(owner,0) {
                rel_idx.push((owner*labels+rel) as i32);
            }
            let inactive_id=self.reference.inactive_index(owner);
            for field in 0..4 {
                let Some(canonical)=self.value(owner,field+1) else { continue; };
                if canonical==inactive_id {
                    inactive[owner*4+field]=1.0;
                    continue;
                }
                let aliases=self.reference.aliases(owner,canonical);
                if aliases.is_empty() { continue; }
                let share=1.0/aliases.len() as f32;
                let tok_base=owner*width;
                let byte_base=(owner*4+field)*classes;
                for &alias in aliases {
                    tok_idx[field].push((tok_base+alias.token) as i32);
                    tok_val[field].push(share);
                    byte_idx.push((byte_base+alias.byte_offset) as i32);
                    byte_val.push(share);
                }
            }
        }
        let relation=if rel_idx.is_empty() {
            Tensor::zeros([batch,queries,labels],&device)
        } else {
            let count=rel_idx.len();
            Tensor::<1>::zeros([owners*labels],&device)
                .select_assign(0,int(rel_idx,[count],&device),Tensor::ones([count],&device),IndexingUpdateOp::Assign)
                .reshape([batch,queries,labels])
        };
        let tokens:[Tensor<3>;4]=std::array::from_fn(|field|{
            let count=tok_idx[field].len();
            if count==0 {
                Tensor::zeros([batch,queries,width],&device)
            } else {
                let idx=std::mem::take(&mut tok_idx[field]);
                let val=std::mem::take(&mut tok_val[field]);
                Tensor::<1>::zeros([owners*width],&device)
                    .select_assign(0,int(idx,[count],&device),float(val,[count],&device),IndexingUpdateOp::Add)
                    .reshape([batch,queries,width])
            }
        });
        let bytes=if byte_idx.is_empty() {
            Tensor::zeros([batch,queries,4,classes],&device)
        } else {
            let count=byte_idx.len();
            Tensor::<1>::zeros([owners*4*classes],&device)
                .select_assign(0,int(byte_idx,[count],&device),float(byte_val,[count],&device),IndexingUpdateOp::Add)
                .reshape([batch,queries,4,classes])
        };
        (relation,tokens,bytes,float(inactive,[batch,queries,4],&device))
    }
    pub fn detached_for(&self,autodiff:bool)->Self {
        let mut result=self.clone();
        result.reference=self.reference.detached_for(autodiff);
        result.soft_mask=self.soft_mask.as_ref().map(|mask|mask.for_device(autodiff));
        result.held_relation=self.held_relation.clone().map(|rows|convert3(rows,autodiff));
        result.held_endpoints=self.held_endpoints.clone().map(|rows|rows.map(|rows|convert3(rows,autodiff)));
        result.held_byte_queries=self.held_byte_queries.clone().map(|rows|rows.map(|rows|convert3(rows,autodiff)));
        result.held_byte_sums=self.held_byte_sums.clone().map(|rows|rows.map(|rows|convert3(rows,autodiff)));
        result
    }
}

fn byte_query(step:&TripletStep,field:usize)->Tensor<3> {
    let query=step.heads.byte_conditionals.queries.clone().inner();
    let [batch,slots,_]=step.hidden.dims();let classes=query.dims()[2];
    query.slice([field..field+1]).reshape([batch,slots,classes])
}

/// Sum disagreement probabilities on full, mutually exclusive canonical outcomes.
/// Every hard observation is a point mass (exactly zero disagreement); padding isn't a draw.
/// Per owner, read once; summed per chain document on the host.
fn content_change_rows(state:&MaskedState,relation:Tensor<3>,endpoints:[Tensor<3>;4])->Result<Tensor<2>,String> {
    let r=state.reference();
    if relation.dims()!=[r.batch,r.queries,state.labels]
        || endpoints.iter().any(|p|p.dims()!=[r.batch,r.queries,r.maximum]) {
        return Err("canonical marginal support differs from the state".into());
    }
    let device=relation.device();
    let excluded=boolean((0..state.owners()).flat_map(|i|std::array::from_fn::<_,5,_>(|field|
        state.value(i,field).is_some()||r.owners[i].is_none())).collect(),[r.batch,r.queries,5],&device);
    let collisions=std::iter::once(relation).chain(endpoints).map(|p|p.inner().square().sum_dim(2)).collect();
    Ok((Tensor::cat(collisions,2).neg()+1.0).clamp_min(0.0).mask_fill(excluded.inner(),0.0)
        .sum_dim(2).reshape([r.batch,r.queries]))
}

impl TripletStep {
    /// Expected changes between two independent draws from the current pre-opening joint, per
    /// chain document. The unit of comparison is a canonical field value, not a token, byte
    /// alias or padding.
    pub fn content_changes(&self,state:&MaskedState)->Result<Vec<f64>,String> {
        let documents=self.call.documents();
        if documents.iter().all(|document|document.slots.is_empty()) {return Ok(vec![0.0;documents.len()]);}
        let laws=self.own_canonical_marginals(state,state.reference())?;
        self.content_changes_from_marginals(state,&laws)
    }

    /// Read content change from the canonical marginals of this call and state.
    pub fn content_changes_from_marginals(&self,state:&MaskedState,laws:&CanonicalFieldMarginals)->Result<Vec<f64>,String> {
        let documents=self.call.documents();
        if documents.iter().all(|document|document.slots.is_empty()) {return Ok(vec![0.0;documents.len()]);}
        let changes=self.content_change_rows_from_marginals(state,laws)?;
        let owners=changes.into_data().try_to_vec_as::<f64>().map_err(|e|format!("cannot read content change: {e}"))?;
        documents.iter().map(|document|{
            let total=document.slots.iter().map(|&slot|owners[document.row*state.reference.queries+slot]).sum::<f64>();
            if total.is_finite() {Ok(total)} else {Err("nonfinite content-change expectation".into())}
        }).collect()
    }

    /// Canonical field changes per physical slot `[B,Q]`, on the plain device.
    pub fn content_change_rows_from_marginals(&self,state:&MaskedState,laws:&CanonicalFieldMarginals)->Result<Tensor<2>,String> {
        content_change_rows(state,laws.log_relation.clone().exp(),laws.log_endpoints.clone().map(Tensor::exp))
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
    fn sparse_soft_mask_rows_match_dense_feedback_cpu() {
        let device=Device::ndarray();
        let (_,_,reference,_,mut context)=fixture(&device);
        let (batch,queries,owners)=(2,2,4);
        let width=context.none+1;
        let classes=context.byte_classes;
        let support=reference.maximum_support();
        context.values=float(vec![0.3,-1.7,0.0,2.1,0.8,0.0],[batch,width,1],&device);
        let marginals=|changed:bool| {
            let relations=(0..owners).flat_map(|owner| {
                let mut weights=[0.0f32;5];
                for (value,weight) in weights.iter_mut().enumerate() {
                    if reference.owner_slot(owner).is_some(){
                        *weight=(1+owner+(value+usize::from(changed))%5) as f32;
                    }
                }
                let sum=weights.iter().sum::<f32>().max(1.0);
                weights.map(|weight|(weight/sum).ln())
            }).collect();
            let endpoints=std::array::from_fn::<_,4,_>(|field| {
                let mut aliases=vec![f32::NEG_INFINITY;owners*width*classes];
                let mut inactive=vec![f32::NEG_INFINITY;owners];
                for (owner,inactive) in inactive.iter_mut().enumerate() {
                    if reference.owner_slot(owner).is_none(){continue;}
                    let points=reference.legal_pairs(owner);
                    let weights=(0..points.len()).map(|i|(1+(i+field+usize::from(changed))%points.len()) as f32)
                        .collect::<Vec<_>>();
                    let sum=weights.iter().sum::<f32>();
                    let mass=if owner==2&&field==3&&changed {1.0f32} else if changed {0.24} else {0.09};
                    *inactive=mass.ln();
                    for (&point,weight) in points.iter().zip(weights) {
                        aliases[(owner*width+point.token)*classes+point.byte_offset]=((1.0-mass)*weight/sum).ln();
                    }
                }
                let aliases=float(aliases,[batch,queries,width,classes],&device);
                let canonical=reference.canonical_log_mass(aliases.clone(),float(inactive,[batch,queries,1],&device)).unwrap();
                (canonical,aliases)
            });
            CanonicalFieldMarginals {
                log_relation:float(relations,[batch,queries,5],&device),
                log_endpoints:endpoints.clone().map(|(log,_)|log),
                log_aliases:endpoints.map(|(_,aliases)|aliases),
            }
        };
        let first=SoftMask::from_canonical(&marginals(false),&reference,&context);
        let revised=marginals(true);
        let dense=SoftMask::from_canonical(&revised,&reference,&context);
        let requests=[&[2,0][..],&[1,2],&[0],&[2,1],&[0,2]];
        let mut flags=vec![[false;5];owners];
        let laws=requests.iter().enumerate().map(|(field,&selected)| {
            for &owner in selected { flags[owner][field]=true; }
            let at=int(selected.iter().map(|&owner|owner as i32).collect(),[selected.len()],&device);
            let log_mass=if field==0 {
                revised.log_relation.clone().reshape([owners,5]).select(0,at)
            } else {
                revised.log_endpoints[field-1].clone().reshape([owners,support]).select(0,at)
            };
            let log_aliases=(field!=0).then(||{
                let raw=values(revised.log_aliases[field-1].clone());
                let max=selected.iter().map(|&owner|reference.legal_pairs(owner).len()).max().unwrap();
                let mut masses=Vec::new();
                for &owner in selected {
                    let start=masses.len();
                    masses.extend(reference.legal_pairs(owner).iter()
                        .map(|&point|raw[(owner*width+point.token)*classes+point.byte_offset]));
                    masses.resize(start+max,f32::NEG_INFINITY);
                }
                float(masses,[selected.len(),max],&device)
            });
            HeldFieldLaws{field,owners:selected.to_vec(),log_mass,log_aliases}
        }).collect::<Vec<_>>();
        let expected=first.with_rows_of(&dense,&flags);
        let actual=first.replace_canonical_rows(&laws,&reference,&context).unwrap();
        let compare=|name:&str,a:Vec<f32>,b:Vec<f32>|{
            assert_eq!(a.len(),b.len(),"{name}");
            for (index,(a,b)) in a.into_iter().zip(b).enumerate() {
                assert!(a==b||(a-b).abs()<=1e-5,"{name}[{index}] = {a}, expected {b}");
            }
        };
        compare("relation",values(actual.relation),values(expected.relation));
        compare("relation evidence",values(actual.evidence_relation),values(expected.evidence_relation));
        compare("inactive",values(actual.inactive),values(expected.inactive));
        compare("byte",values(actual.byte),values(expected.byte));
        compare("endpoint interaction",values(actual.endpoint_interactions),values(expected.endpoint_interactions));
        compare("entropy",values(actual.entropy),values(expected.entropy));
        for (a,b) in actual.token.into_iter().zip(expected.token) {compare("token",values(a),values(b));}
        for (a,b) in actual.evidence_canonical.into_iter().zip(expected.evidence_canonical) {
            compare("endpoint evidence",values(a),values(b));
        }
        assert_eq!(actual.present,expected.present);
    }

    #[test]
    fn wave4b_slot_positions_follow_logical_ids_and_zero_padding_cpu() {
        let device=Device::cpu();
        let slot=|logical_id|Some(Slot{row:0,document:0,logical_id});
        for owners in [[slot(5),None,slot(0)],[slot(0),slot(5),slot(20)],[None,slot(20),slot(0)]] {
            let expected=owners.iter().flat_map(|owner|owner.map_or_else(||vec![0.0;4],
                |slot|position_features(slot.logical_id,4).collect())).collect::<Vec<_>>();
            assert_eq!(values(slot_positions(&owners,1,3,4,&device)),expected);
        }
    }

    #[test]
    fn wave4b_compacted_state_moves_the_none_column_and_keeps_canonical_support_cpu() {
        let device=Device::cpu();
        let (plan,domains,reference,assignments,context)=fixture(&device);
        let mut state=MaskedState::revealed(&plan,&domains,&reference,5,4,&assignments,
            &[[false;5],[false;5],[true;5],[false;5]]).unwrap();
        let old_none=PointerEndpoint{token:context.none,byte_offset:0};
        let start=PointerEndpoint{token:0,byte_offset:0};
        state.mention_aliases[1]=Some(vec![[start,old_none]]);
        let token=float(vec![0.,0.,0.,0.,0.,0.,0.4,0.,0.6,0.,0.,0.],[2,2,3],&device);
        state.held_endpoints=Some(std::array::from_fn(|_|token.clone()));
        state.held_byte_sums=Some(std::array::from_fn(|_|token.clone()));
        state.set_soft_mask(SoftMask {
            relation:Tensor::zeros([2,2,5],&device),evidence_relation:Tensor::zeros([2,2,5],&device),
            evidence_canonical:std::array::from_fn(|_|Tensor::zeros([2,2,reference.maximum_support()],&device)),
            token:std::array::from_fn(|_|token.clone()),
            inactive:Tensor::zeros([2,2,4],&device),byte:Tensor::zeros([2,2,4,context.byte_classes],&device),
            endpoint_interactions: Tensor::ones([2,2,4,1],&device)*0.25,
            entropy:Tensor::zeros([2,2,5],&device),present:Arc::new(vec![true,true,true,false]),input_closed:false,
        });
        let layout=DocumentLayout::one_document_per_row(&[1],1);
        let small=SlotPlan::queries(&layout,&[vec![1]]).unwrap();
        let compact=SourcePointerContext::new_padded(&small,Tensor::zeros([1,1,1],&device),
            &[SourcePointerDocument{row:0,document:0,first_token:0,text:"é",token_offsets:&[(0,2)]}],
            Tensor::zeros([1],&device),context.byte_classes).unwrap();
        let small_ref=FieldReference::new(&small,&compact).unwrap();
        let small_domains=RelationDomains::new(&small,&[(0,0,vec![1,4])],5,4,&device).unwrap();
        let moved=MaskedState::from_document_rows(&small,&small_domains,&small_ref,5,4,&[(&state,&[(1,0)])]).unwrap();
        assert_eq!(moved.owner_conditioning(0),state.owner_conditioning(2));
        assert_eq!(moved.mention_aliases[0],Some(vec![[start,PointerEndpoint{token:compact.none,byte_offset:0}]]));
        for token in [&moved.held_endpoints.as_ref().unwrap()[0],&moved.held_byte_sums.as_ref().unwrap()[0],
            &moved.soft_mask().unwrap().token[0]] {
            assert_eq!(values(token.clone()),[0.4,0.6]);
        }
        assert_eq!(values(moved.soft_mask().unwrap().endpoint_interactions.clone().reshape([1,1,4])),[0.25;4]);
        let round_trip=MaskedState::from_document_rows(&plan,&domains,&reference,5,4,&[(&moved,&[(0,1)])]).unwrap();
        assert_eq!(round_trip.owner_conditioning(2),state.owner_conditioning(2));
        assert_eq!(round_trip.mention_aliases[1],state.mention_aliases[1]);
        assert_eq!(values(round_trip.soft_mask().unwrap().token[0].clone()),values(token));
    }

    #[test]
    fn canonical_support_deduplicates_aliases_and_keeps_none_inactive_distinct() {
        let device=Device::ndarray();let (_,_,reference,_,_)=fixture(&device);
        assert_eq!(reference.boundaries(0),[0,1,2]);assert_eq!(reference.endpoint_support_size(0),5);
        assert_eq!(reference.aliases(0,1).len(),2);
        assert_eq!(reference.canonical_index(0,PointerEndpoint {token:0,byte_offset:1}),reference.canonical_index(0,PointerEndpoint {token:1,byte_offset:1}));
    }

    /// Evidence preserves exact canonical endpoints and distinguishes local null from hidden.
    #[test]
    fn chain_evidence_follows_revealed_fields_only() {
        let device=Device::ndarray();let (plan,domains,reference,assignments,_)=fixture(&device);
        let documents=[ChainDocument {row:0,source_document:0,slots:vec![0,1]},ChainDocument {row:1,source_document:0,slots:vec![0]}];
        let mut state=MaskedState::hidden(&plan,&domains,&reference,5,4).unwrap();
        assert!(state.to_chain_evidence(&documents).iter().zip([2,1]).all(|(evidence,slots)|*evidence==ChainEvidence::hidden(slots)));
        // Slot 1 of row 0: a revealed active endpoint (byte 1, aliases in tokens 0 and 1).
        let value=state.canonical_assignment(1,assignments[1].as_ref().unwrap()).unwrap();
        state.reveal(1,2,value[2]).unwrap();
        let evidence=state.to_chain_evidence(&documents);
        assert_eq!(evidence[0].fields[1][2],FieldEvidence::EndpointValues(reference.aliases(1,value[2]).to_vec()));
        assert_eq!(evidence[1],ChainEvidence::hidden(1));
        // Contradictions with the owner's revealed fields are rejected and leave it unchanged.
        assert!(state.reveal(1,0,4).is_err());assert!(state.reveal(1,1,reference.inactive_index(1)).is_err());
        assert_eq!(state.revealed_indices()[1],[None,None,Some(value[2]),None,None]);
        state.remask(1,2).unwrap();
        // A revealed ⊥ observation is local and leaves the next slot hidden.
        state.reveal(0,3,reference.inactive_index(0)).unwrap();
        let evidence=state.to_chain_evidence(&documents);
        assert_eq!(evidence[0].fields[0][3],FieldEvidence::Values(vec![reference.width]));
        assert_eq!(evidence[0].fields[1],ChainEvidence::hidden(1).fields[0]);
        // NONE is the source-width token.
        let revealed=MaskedState::revealed(&plan,&domains,&reference,5,4,&assignments,&[[true,false,false,true,false],[false;5],[false;5],[false;5]]).unwrap();
        let evidence=revealed.to_chain_evidence(&documents);
        assert_eq!(evidence[0].fields[0][0],FieldEvidence::Values(vec![0]));
        assert_eq!(evidence[0].fields[0][3],FieldEvidence::EndpointValues(vec![PointerEndpoint{token:2,byte_offset:0}]));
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

    #[test]
    fn growth_remaps_by_creation_rank_not_old_physical_stride() {
        let device=Device::ndarray();let (plan,domains,reference,assignments,context)=fixture(&device);
        let mut empty=assignments[0].clone().unwrap();empty.relation=4;
        let constraint=Some(FieldConstraint{values:empty,known:[true,false,false,false,false]});
        let mut state=MaskedState::hidden(&plan,&domains,&reference,5,4).unwrap()
            .with_supplied(&[constraint,None,None,None],&reference,&domains).unwrap();
        assert!(state.reveal(0,1,0).is_err());
        let conflicting=Some(FieldConstraint{values:assignments[0].clone().unwrap(),known:[false,true,false,false,false]});
        assert!(state.clone().with_supplied(&[conflicting,None,None,None],&reference,&domains).is_err());
        state.reveal(1,0,4).unwrap();state.reveal(2,3,0).unwrap();
        let row=float(vec![10.,11.,12.,99.],[2,2,1],&device);
        state.held[1][0]=true;state.held[2][3]=true;
        state.held_relation=Some(row.clone());state.held_endpoints=Some(std::array::from_fn(|_|row.clone()));
        state.held_byte_sums=Some(std::array::from_fn(|_|row.clone()));
        state.held_byte_queries=Some(std::array::from_fn(|_|row.clone()));
        let layout=DocumentLayout::one_document_per_row(&[2,1],2);
        let new=SlotPlan::logical(&layout,&[vec![vec![1,2,0]],vec![vec![1,0]]]).unwrap();
        let new_ref=FieldReference::new(&new,&context.with_plan(&new).unwrap()).unwrap();
        let new_domains=RelationDomains::new(&new,&[(0,0,vec![0,2,4]),(1,0,vec![1,4])],5,4,&device).unwrap();
        let mut next=state.expanded(&new,&new_domains,&new_ref).unwrap();
        // R0 IDs: 1 (predicted EMPTY), 2 (birth), 0 (supplied EMPTY).
        // R1 IDs: 1 (birth), 0 (existing), padding.
        assert_eq!(next.revealed[0][0],Some(4));assert_eq!(next.supplied[2][0],Some(4));
        assert_eq!(next.revealed[4][3],Some(0));
        for owner in [1,3,5] {assert_eq!(next.revealed[owner],[None;5]);assert_eq!(next.held[owner],[false;5]);}
        assert!(next.held[0][0]&&next.held[4][3]);
        for rows in [next.held_relation.as_ref().unwrap(),&next.held_endpoints.as_ref().unwrap()[2],
            &next.held_byte_sums.as_ref().unwrap()[2],&next.held_byte_queries.as_ref().unwrap()[2]] {
            assert_eq!(values(rows.clone()),[11.,0.,10.,0.,12.,0.]);
        }
        assert!(next.remask(2,0).is_err());next.remask(0,0).unwrap();next.reveal(0,0,2).unwrap();
        assert!(next.expanded(&plan,&domains,&reference).is_err()); // dropping an ID is not expansion
    }

    #[test]
    fn content_uncertainty_counts_none_and_inactive_once_but_not_supplied_or_padding() {
        let device=Device::ndarray();let (plan,domains,reference,assignments,_)=fixture(&device);
        let constraint=Some(FieldConstraint{values:assignments[0].clone().unwrap(),known:[false,true,false,false,false]});
        let state=MaskedState::hidden(&plan,&domains,&reference,5,4).unwrap()
            .with_supplied(&[constraint,None,None,None],&reference,&domains).unwrap();
        // Row0 slot1: a 50/50 fact vs EMPTY, with all four endpoints NONE if positive.
        // Row1 slot0: certain EMPTY/⊥, whose endpoint support is one boundary shorter.
        let relation=float(vec![1.,0.,0.,0.,0., 0.5,0.,0.,0.,0.5, 0.,0.,0.,0.,1., 0.,0.,0.,0.,0.],[2,2,5],&device);
        let endpoints=std::array::from_fn(|field|{
            let mut rows=vec![1.,0.,0.,0.,0., 0.,0.,0.,0.5,0.5, 0.,0.,0.,1.,0., 0.,0.,0.,0.,0.];
            // Give the supplied row a deliberate disagreement to ensure the exclusion,
            // rather than the marginal's own certainty, is responsible for its zero.
            if field==0 {rows[0]=0.5;rows[1]=0.5;}
            float(rows,[2,2,5],&device)
        });
        assert_eq!(values(content_change_rows(&state,relation,endpoints).unwrap()),[0.0,2.5,0.0,0.0]);
    }
}
