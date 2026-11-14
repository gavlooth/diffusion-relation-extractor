//! Revisable annotation state and source-legal ignorance references shared by training and extraction.
use std::sync::Arc;
use burn::module::Param;
use burn::nn::Initializer;
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, softmax};
use crate::joint_circuit::RelationDomains;
use crate::plan::{SlotPlan, SlotTensors, boolean, float, int};
use crate::pointer::{PointerEndpoint, SourcePointerContext, position_features};

#[derive(Debug, Clone)]
pub struct FieldAssignment {
    pub relation: usize,
    pub endpoints: [PointerEndpoint; 4],
}
#[derive(Debug, Clone)]
pub struct FieldCorruption {
    /// Selected values may be incorrect; this never marks a field supplied/exact.
    pub values: FieldAssignment,
    pub shown: [bool; 5],
    pub sharpness: [f32; 5],
}
#[derive(Debug, Clone)]
pub struct FieldConstraint {
    pub values: FieldAssignment,
    pub known: [bool; 5],
}
#[derive(Debug, Clone)]
struct DocumentReference {
    pairs: Vec<PointerEndpoint>,
    token: Vec<f32>,
    byte: Vec<f32>,
}
/// References are stored per document, not copied into nine slot-state tensors.
#[derive(Debug, Clone)]
pub struct FieldReference {
    documents: Arc<Vec<DocumentReference>>,
    owner_documents: Arc<Vec<usize>>,
    indices: Tensor<1, Int>,
    token: Tensor<2>,
    byte: Tensor<2>,
    positions: Tensor<3>,
    graph_offsets: Tensor<1, Int>,
    graph_edges: Tensor<1, Int>,
    active: Tensor<3, Bool>,
    batch: usize,
    queries: usize,
    width: usize,
    classes: usize,
}
impl FieldReference {
    /// Build source references and the head's nonempty, duplicate-free symmetric CSR.
    /// Every real slot reads every slot of its own document once; padding reads only itself.
    /// These are construction preconditions of the shared CPU/CUDA attention interface:
    /// CUDA's key/value adjoint uses outgoing rows as incoming rows, and CPU masks are Boolean.
    pub fn new(plan: &SlotPlan, context: &SourcePointerContext) -> Result<Self, String> {
        let batch = plan.batch(); let queries = plan.slots_per_row();
        let width = context.none + 1; let classes = context.byte_classes;
        let device = context.values.device();
        let host_phase=dre_core::profile::phase("field_reference.host",||device.clone());
        let mut documents = Vec::new(); let mut rows = Vec::with_capacity(batch);
        for row in 0..batch {
            let mut row_documents = Vec::new();
            for document in 0..plan.documents_in_row(row) {
                row_documents.push(documents.len());
                let mut pairs = Vec::new();
                let (first, last) = plan.document_range(row, document);
                for token in first..=last {
                    let metadata = context.token_offsets[row][token].as_ref().ok_or("missing legal source token")?;
                    for &byte_offset in &metadata.valid_offsets { pairs.push(PointerEndpoint { token, byte_offset }); }
                }
                pairs.push(PointerEndpoint { token: context.none, byte_offset: 0 });
                let mut token = vec![0.0; width]; let mut byte = vec![0.0; classes];
                let mass = 1.0 / pairs.len() as f32;
                for pair in &pairs { token[pair.token] += mass; byte[pair.byte_offset] += mass; }
                documents.push(DocumentReference { pairs, token, byte });
            }
            rows.push(row_documents);
        }
        if documents.is_empty() { return Err("field state requires a source document".into()); }
        let owner_documents = (0..batch).flat_map(|row| {
            let rows = &rows;
            (0..queries).map(move |query| plan.slot(row, query).map_or(0, |slot| rows[row][slot.document]))
        }).collect::<Vec<_>>();
        let token_values=documents.iter().flat_map(|d|d.token.iter().copied()).collect();
        let byte_values=documents.iter().flat_map(|d|d.byte.iter().copied()).collect();
        let indices=owner_documents.iter().map(|&d|d as i32).collect();
        // SlotPlan's private rows contain each logical slot once, and permute_slots
        // rejects omissions/repetitions. These disjoint ranges therefore enumerate each
        // physical slot once per owning document: expanding them for every member
        // constructs both orientations once (including one self edge), without a scan.
        let query_ranges=(0..batch).map(|row|{
            let mut ranges=vec![Vec::<std::ops::Range<usize>>::new();plan.documents_in_row(row)];
            for (query,slot) in plan.rows()[row].iter().enumerate(){
                let ranges=&mut ranges[slot.document];
                if let Some(last)=ranges.last_mut().filter(|last|last.end==query){last.end=query+1;}
                else{ranges.push(query..query+1);}
            }
            ranges
        }).collect::<Vec<_>>();
        let document_edges=query_ranges.iter().flatten().map(|ranges|{
            let count=ranges.iter().map(|range|range.len()).sum::<usize>();count*count
        }).sum::<usize>();
        let padding_edges=batch*queries-plan.slot_count();
        let edge_count=document_edges+padding_edges;
        let mut offsets=Vec::with_capacity(batch*queries+1);let mut edges=Vec::with_capacity(edge_count);offsets.push(0);
        let hidden=context.values.dims()[2];let mut positions=vec![0.0;batch*queries*hidden];
        for row in 0..batch { for query in 0..queries {
            if let Some(slot) = plan.slot(row, query) {
                for (channel,value) in position_features(slot.logical_id,hidden).enumerate(){positions[(row*queries+query)*hidden+channel]=value;}
                edges.extend(query_ranges[row][slot.document].iter().flat_map(|range|range.clone()).map(|other|(row*queries+other) as i32));
            } else {
                // Fused CSR attention requires a nonempty row even for physical
                // padding. A private self-edge cannot send to or receive from
                // a valid slot and preserves the base SlotPlan invariant.
                edges.push((row * queries + query) as i32);
            }
            offsets.push(edges.len() as i32);
        }}
        let active=(0..batch).flat_map(|row|(0..queries).map(move |query|plan.slot(row,query).is_some())).collect();
        drop(host_phase);
        dre_core::profile::phase_values("field_reference_shape",&[batch as f32,queries as f32,document_edges as f32,padding_edges as f32]);
        let _upload_phase=dre_core::profile::phase("field_reference.upload",||device.clone());
        let token=float(token_values,[documents.len(),width],&device);
        let byte=float(byte_values,[documents.len(),classes],&device);
        let indices=int(indices,[batch*queries],&device);
        Ok(Self { documents: Arc::new(documents), owner_documents: Arc::new(owner_documents), indices, token, byte,
            graph_offsets: int(offsets, [batch * queries + 1], &device), graph_edges: int(edges, [edge_count], &device),
            positions:float(positions,[batch,queries,hidden],&device),
            active:boolean(active,[batch,queries,1],&device),
            batch, queries, width, classes })
    }
    pub fn token_marginal(&self) -> Tensor<3> {
        self.token.clone().select(0, self.indices.clone()).reshape([self.batch, self.queries, self.width])
    }
    pub fn byte_marginal(&self) -> Tensor<3> {
        self.byte.clone().select(0, self.indices.clone()).reshape([self.batch, self.queries, self.classes])
    }
    pub fn positions(&self)->Tensor<3>{self.positions.clone()}
    pub fn detached_for(&self,autodiff:bool)->Self{
        let mut result=self.clone();
        result.token=if autodiff{self.token.clone().inner().autodiff().detach()}else{self.token.clone().inner().detach()};
        result.byte=if autodiff{self.byte.clone().inner().autodiff().detach()}else{self.byte.clone().inner().detach()};
        result.positions=if autodiff{self.positions.clone().inner().autodiff().detach()}else{self.positions.clone().inner().detach()};
        result
    }
    /// Preserve all source masks/axes while replacing only the document-local CSR graph.
    pub fn slots(&self, slots: &SlotTensors) -> SlotTensors {
        SlotTensors { graph_offsets: self.graph_offsets.clone(), graph_edges: self.graph_edges.clone(), ..slots.clone() }
    }
    pub fn legal_pairs(&self, owner: usize) -> &[PointerEndpoint] {
        &self.documents[self.owner_documents[owner]].pairs
    }
}

#[derive(Debug, Clone)]
struct ExactFields {
    values: Tensor<3, Int>,
    reference: FieldReference,
}

#[derive(Debug, Clone)]
pub struct FieldState {
    pub relation: Tensor<3>,
    /// Positive-branch marginals: positive NONE is an entry; inactive EMPTY is not.
    pub token: [Tensor<3>; 4],
    pub byte: Tensor<4>,
    pub absent: Tensor<3, Bool>,
    /// Number of own-prediction advances actually applied to each slot.
    pub input_depth: Tensor<2, Int>,
    exact: Option<ExactFields>,
    pub no_relation: usize,
}
impl FieldState {
    pub fn hidden(plan: &SlotPlan, domains: &RelationDomains, reference: &FieldReference, labels: usize, no_relation: usize) -> Result<Self, String> {
        let batch=plan.batch();let queries=plan.slots_per_row();let device=reference.token.device();
        if labels==0||no_relation>=labels||[batch,queries]!=[reference.batch,reference.queries]{return Err("hidden field support shape mismatch".into());}
        for row in 0..batch{for query in 0..queries{if plan.slot(row,query).is_some(){
            let allowed=domains.labels(row,query);
            if allowed.is_empty()||!allowed.contains(&no_relation){return Err("field state has no legal EMPTY relation".into());}
        }}}
        let relation_values=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]);
        let relation=softmax(domains.mask_logits(Tensor::zeros([batch,queries,labels],&device)),2)
            .mask_where(reference.active.clone().bool_not().expand([batch,queries,labels]),relation_values.equal_elem(no_relation as i64).float().expand([batch,queries,labels]));
        let positive=relation.clone().slice([0..batch,0..queries,no_relation..no_relation+1]).neg()+1.0;
        let token=reference.token_marginal()*positive.clone();
        let byte=reference.byte_marginal().unsqueeze_dim::<4>(2).expand([batch,queries,4,reference.classes])*positive.unsqueeze_dim::<4>(2);
        Ok(Self{relation,token:std::array::from_fn(|_|token.clone()),byte,
            absent:Tensor::<3,Bool>::full([batch,queries,9],true,&device),
            input_depth:Tensor::zeros([batch,queries],&device),exact:None,no_relation})
    }
    /// Upload only indexed values/sharpness/absence; form full-support mixtures on the device.
    pub fn from_shown(plan: &SlotPlan, domains: &RelationDomains, reference: &FieldReference, labels: usize,
        no_relation: usize, corruptions: &[Option<FieldCorruption>]) -> Result<Self, String> {
        let batch=plan.batch();let queries=plan.slots_per_row();let owners=batch*queries;
        if corruptions.len()!=owners{return Err("field corruption shape mismatch".into());}
        let mut state=Self::hidden(plan,domains,reference,labels,no_relation)?;
        let mut values=vec![0;owners*9];let mut sharpness=vec![0.0;owners*5];let mut absent=vec![true;owners*9];
        for (owner,corruption) in corruptions.iter().enumerate(){if let Some(c)=corruption{
            if plan.slot(owner/queries,owner%queries).is_none(){return Err("corruption addresses a padded slot".into());}
            if c.sharpness.iter().any(|a|!a.is_finite()||!(0.0..=1.0).contains(a)){return Err("invalid corruption sharpness".into());}
            if c.shown[0]{
                if !domains.labels(owner/queries,owner%queries).contains(&c.values.relation){return Err("corrupt relation outside legal support".into());}
                values[owner*9]=c.values.relation as i32;sharpness[owner*5]=c.sharpness[0];absent[owner*9]=false;
            }
            for field in 0..4{if c.shown[field+1]{
                let endpoint=c.values.endpoints[field];
                if !reference.legal_pairs(owner).contains(&endpoint){return Err("corrupt endpoint outside legal token/byte pairs".into());}
                values[owner*9+field+1]=endpoint.token as i32;values[owner*9+field+5]=endpoint.byte_offset as i32;
                sharpness[owner*5+field+1]=c.sharpness[field+1];absent[owner*9+field+1]=false;absent[owner*9+field+5]=false;
            }}
        }}
        let device=reference.token.device();let indices=int(values,[batch,queries,9],&device);
        let sharpness=float(sharpness,[batch,queries,5],&device);
        let a=sharpness.clone().slice([0..batch,0..queries,0..1]);
        let selected=indices.clone().slice([0..batch,0..queries,0..1]);
        let values=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]);
        state.relation=state.relation*(a.clone().neg()+1.0)+values.equal(selected).float()*a;
        let positive=state.inactive().neg()+1.0;
        let token_reference=reference.token_marginal();let byte_reference=reference.byte_marginal();
        let token_values=Tensor::<1,Int>::arange(0..reference.width as i64,&device).reshape([1,1,reference.width]);
        let byte_values=Tensor::<1,Int>::arange(0..reference.classes as i64,&device).reshape([1,1,reference.classes]);
        let mut bytes=Vec::with_capacity(4);
        for field in 0..4{
            let a=sharpness.clone().slice([0..batch,0..queries,field+1..field+2]);
            let token=indices.clone().slice([0..batch,0..queries,field+1..field+2]);
            let byte=indices.clone().slice([0..batch,0..queries,field+5..field+6]);
            state.token[field]=(token_reference.clone()*(a.clone().neg()+1.0)+token_values.clone().equal(token).float()*a.clone())*positive.clone();
            bytes.push(((byte_reference.clone()*(a.clone().neg()+1.0)+byte_values.clone().equal(byte).float()*a)*positive.clone()).unsqueeze_dim::<4>(2));
        }
        state.byte=Tensor::cat(bytes,2);state.absent=boolean(absent,[batch,queries,9],&device);Ok(state)
    }
    pub(crate) fn predicted(relation: Tensor<3>, token: [Tensor<3>; 4], bytes: Tensor<4>, no_relation: usize) -> Self {
        let [batch, queries, _] = relation.dims(); let device = relation.device();
        let detach3 = |x: Tensor<3>| if device.is_autodiff() { x.autodiff().detach() } else { x.detach() };
        Self { relation: detach3(relation), token: token.map(detach3), byte: if device.is_autodiff() { bytes.autodiff().detach() } else { bytes.detach() },
            absent: Tensor::<3,Bool>::full([batch,queries,9],false,&device),
            input_depth:Tensor::zeros([batch,queries],&device),exact:None,no_relation }
    }
    /// Change only the autodiff wrapper, never retain a prior pass's tape.
    pub fn detached_for(&self,autodiff:bool)->Self{
        let convert=|x:Tensor<3>|if autodiff{x.inner().autodiff().detach()}else{x.inner().detach()};
        let mut result=self.clone();result.relation=convert(self.relation.clone());result.token=self.token.clone().map(convert);
        result.byte=if autodiff{self.byte.clone().inner().autodiff().detach()}else{self.byte.clone().inner().detach()};
        if let Some(exact)=&mut result.exact{
            exact.reference.token=if autodiff{exact.reference.token.clone().inner().autodiff().detach()}else{exact.reference.token.clone().inner().detach()};
            exact.reference.byte=if autodiff{exact.reference.byte.clone().inner().autodiff().detach()}else{exact.reference.byte.clone().inner().detach()};
        }
        result
    }
    pub fn inactive(&self) -> Tensor<3> {
        let [batch, queries, _] = self.relation.dims();
        self.relation.clone().slice([0..batch, 0..queries, self.no_relation..self.no_relation + 1])
    }
    pub fn confidence(&self) -> Tensor<3> {
        let [batch, queries, _] = self.relation.dims(); let classes = self.byte.dims()[3]; let e = self.inactive();
        let maximum = |p: Tensor<3>| { let m = p.max_dim(2); m.clone().mask_where(e.clone().greater(m), e.clone()) };
        let mut values = vec![self.relation.clone().max_dim(2)];
        values.extend(self.token.iter().cloned().map(&maximum));
        for field in 0..4 { values.push(maximum(self.byte.clone().slice([0..batch, 0..queries, field..field + 1, 0..classes]).reshape([batch, queries, classes]))); }
        Tensor::cat(values, 2)
    }
    /// Entropy includes inactive EMPTY separately from positive-branch NONE.
    pub fn entropy(&self)->Tensor<3>{
        let [batch,queries,_]=self.relation.dims();let classes=self.byte.dims()[3];
        let entropy=|p:Tensor<3>|{
            let logs=p.clone().mask_fill(p.clone().equal_elem(0.0),1.0).log();
            (p*logs).sum_dim(2).neg()
        };
        let inactive=entropy(self.inactive());let mut fields=vec![entropy(self.relation.clone())];
        fields.extend(self.token.iter().cloned().map(|p|entropy(p)+inactive.clone()));
        for field in 0..4{
            fields.push(entropy(self.byte.clone().slice([0..batch,0..queries,field..field+1,0..classes])
                .reshape([batch,queries,classes]))+inactive.clone());
        }
        Tensor::cat(fields,2)
    }
    pub fn advance(&mut self, prediction: &Self, eta: f32) -> Result<(), String> {
        if !eta.is_finite() || !(0.0..=1.0).contains(&eta) || self.no_relation != prediction.no_relation
            || self.relation.dims() != prediction.relation.dims() || self.byte.dims() != prediction.byte.dims()
            || self.token.iter().zip(&prediction.token).any(|(a, b)| a.dims() != b.dims()) { return Err("field advance shape or damping mismatch".into()); }
        if eta==0.0{return Ok(());}
        self.relation = self.relation.clone() * (1.0 - eta) + prediction.relation.clone() * eta;
        for field in 0..4 { self.token[field] = self.token[field].clone() * (1.0 - eta) + prediction.token[field].clone() * eta; }
        self.byte = self.byte.clone() * (1.0 - eta) + prediction.byte.clone() * eta;
        let [batch, queries, _] = self.relation.dims();
        self.absent = Tensor::<3,Bool>::full([batch,queries,9],false,&self.relation.device());
        self.input_depth = self.input_depth.clone() + 1;
        self.apply_exact();
        Ok(())
    }
    /// S1's own-prediction half advances only sampled-hidden fields, not softly shown fields.
    pub fn advance_hidden(&mut self,prediction:&Self,eta:f32,reference:&FieldReference)->Result<(),String>{
        if eta==0.0{return self.advance(prediction,eta);}
        let previous=self.clone();self.advance(prediction,eta)?;
        let [batch,queries,labels]=self.relation.dims();let width=self.token[0].dims()[2];let classes=self.byte.dims()[3];
        let mixed_positive=self.inactive().neg()+1.0;let old_positive=previous.inactive().neg()+1.0;
        let shown_relation=previous.absent.clone().slice([0..batch,0..queries,0..1]).bool_not();
        self.relation=self.relation.clone().mask_where(shown_relation.expand([batch,queries,labels]),previous.relation.clone());
        let positive=self.inactive().neg()+1.0;
        let old_zero=old_positive.clone().equal_elem(0.0);let mix_zero=mixed_positive.clone().equal_elem(0.0);
        let old_denominator=old_positive.mask_fill(old_zero.clone(),1.0);let mix_denominator=mixed_positive.mask_fill(mix_zero.clone(),1.0);
        let token_reference=reference.token_marginal();let byte_reference=reference.byte_marginal();let mut bytes=Vec::with_capacity(4);
        for field in 0..4{
            let shown=previous.absent.clone().slice([0..batch,0..queries,field+1..field+2]).bool_not();
            let old=(previous.token[field].clone()/old_denominator.clone()).mask_where(old_zero.clone().expand([batch,queries,width]),token_reference.clone());
            let mixed=(self.token[field].clone()/mix_denominator.clone()).mask_where(mix_zero.clone().expand([batch,queries,width]),token_reference.clone());
            self.token[field]=mixed.mask_where(shown.clone().expand([batch,queries,width]),old)*positive.clone();
            let old=(previous.byte.clone().slice([0..batch,0..queries,field..field+1,0..classes]).reshape([batch,queries,classes])/old_denominator.clone())
                .mask_where(old_zero.clone().expand([batch,queries,classes]),byte_reference.clone());
            let mixed=(self.byte.clone().slice([0..batch,0..queries,field..field+1,0..classes]).reshape([batch,queries,classes])/mix_denominator.clone())
                .mask_where(mix_zero.clone().expand([batch,queries,classes]),byte_reference.clone());
            bytes.push((mixed.mask_where(shown.expand([batch,queries,classes]),old)*positive.clone()).unsqueeze_dim::<4>(2));
        }
        self.byte=Tensor::cat(bytes,2);self.apply_exact();Ok(())
    }
    pub fn with_supplied(mut self, constraints: &[Option<FieldConstraint>], reference: &FieldReference, domains: &RelationDomains) -> Result<Self, String> {
        let [batch, queries, labels] = self.relation.dims();
        if constraints.len()!=batch*queries||[batch,queries]!=[reference.batch,reference.queries]{return Err("supplied field shape mismatch".into());}
        let mut values=vec![-1;batch*queries*9];let mut any=false;
        for (owner,constraint) in constraints.iter().enumerate(){if let Some(c)=constraint{
            if c.known[0]{
                if c.values.relation>=labels||!domains.labels(owner/queries,owner%queries).contains(&c.values.relation){return Err("supplied relation outside slot legal support".into());}
                values[owner*9]=c.values.relation as i32;any=true;
            }
            for field in 0..4{if c.known[field+1]{
                let endpoint=c.values.endpoints[field];
                if !reference.legal_pairs(owner).contains(&endpoint){return Err("supplied endpoint outside legal support".into());}
                values[owner*9+field+1]=endpoint.token as i32;values[owner*9+field+5]=endpoint.byte_offset as i32;any=true;
            }}
        }}
        if any{
            self.exact=Some(ExactFields{values:int(values,[batch,queries,9],&self.relation.device()),reference:reference.clone()});
            self.apply_exact();
        }
        Ok(self)
    }
    fn apply_exact(&mut self) {
        let Some(exact)=self.exact.as_ref()else{return};
        let indices=exact.values.clone();let reference=exact.reference.clone();
        let [batch,queries,labels]=self.relation.dims();let device=self.relation.device();
        let index=|field|indices.clone().slice([0..batch,0..queries,field..field+1]);
        let exact_relation=index(0);let old_positive=self.inactive().neg()+1.0;
        let relation_values=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]);
        self.relation=self.relation.clone().mask_where(exact_relation.clone().greater_equal_elem(0).expand([batch,queries,labels]),relation_values.equal(exact_relation).float());
        let positive=self.inactive().neg()+1.0;let width=self.token[0].dims()[2];let classes=self.byte.dims()[3];
        let missing=old_positive.clone().equal_elem(0.0);let denominator=old_positive.mask_fill(missing.clone(),1.0);
        let token_reference=reference.token_marginal();let byte_reference=reference.byte_marginal();
        let token_values=Tensor::<1,Int>::arange(0..width as i64,&device).reshape([1,1,width]);
        let byte_values=Tensor::<1,Int>::arange(0..classes as i64,&device).reshape([1,1,classes]);
        let mut bytes=Vec::with_capacity(4);
        for field in 0..4{
            let t=index(field+1);let b=index(field+5);
            let conditional=(self.token[field].clone()/denominator.clone()).mask_where(missing.clone().expand([batch,queries,width]),token_reference.clone());
            self.token[field]=(conditional*positive.clone()).mask_where(t.clone().greater_equal_elem(0).expand([batch,queries,width]),token_values.clone().equal(t).float()*positive.clone());
            let conditional=(self.byte.clone().slice([0..batch,0..queries,field..field+1,0..classes]).reshape([batch,queries,classes])/denominator.clone())
                .mask_where(missing.clone().expand([batch,queries,classes]),byte_reference.clone());
            bytes.push((conditional*positive.clone()).mask_where(b.clone().greater_equal_elem(0).expand([batch,queries,classes]),byte_values.clone().equal(b).float()*positive.clone()).unsqueeze_dim::<4>(2));
        }
        self.byte=Tensor::cat(bytes,2);self.absent=self.absent.clone().bool_and(indices.lower_elem(0));
    }
    pub(crate) fn exact_indices(&self) -> Option<Tensor<3,Int>> { self.exact.as_ref().map(|exact|exact.values.clone()) }
    pub(crate) fn exact_mask(&self) -> Tensor<3,Bool> {
        self.exact_indices().map(|values|values.greater_equal_elem(0)).unwrap_or_else(||Tensor::<3,Bool>::full(self.absent.dims(),false,&self.relation.device()))
    }
}

#[derive(Module, Debug)]
pub struct SoftFieldParameters {
    pub scale: Param<Tensor<1>>,
    pub slope: Param<Tensor<1>>,
    pub threshold: Param<Tensor<1>>,
    pub strength: Param<Tensor<1>>,
}
impl SoftFieldParameters {
    pub fn new(device: &Device) -> Self {
        Self { scale: Initializer::Constant { value: 9.0f64.ln() }.init([3], device),
            slope: Initializer::Constant { value: 8.0f64.exp_m1().ln() }.init([3], device),
            threshold: Initializer::Constant { value: 0.5 }.init([3], device),
            strength: Initializer::Constant { value: 0.5f64.ln() }.init([3], device) }
    }
    fn families(values: Tensor<1>, batch: usize, queries: usize) -> Tensor<3> {
        Tensor::cat(vec![values.clone().slice([0..1]).reshape([1, 1, 1]).expand([batch, queries, 1]),
            values.clone().slice([1..2]).reshape([1, 1, 1]).expand([batch, queries, 4]),
            values.slice([2..3]).reshape([1, 1, 1]).expand([batch, queries, 4])], 2)
    }
    pub fn visibility(&self, state: &FieldState) -> Tensor<3> {
        let [batch, queries, _] = state.relation.dims();
        let raw = self.slope.val(); let slope = (raw.clone().abs().neg().exp() + 1.0).log() + raw.clamp_min(0.0);
        let rho = Self::families(sigmoid(self.scale.val()), batch, queries)
            * sigmoid(Self::families(slope, batch, queries) * (state.confidence() - Self::families(self.threshold.val(), batch, queries)));
        rho.mask_fill(state.absent.clone(), 0.0).mask_fill(state.exact_mask(), 1.0)
    }
    pub fn strengths(&self, batch: usize, queries: usize) -> Tensor<3> {
        Self::families(sigmoid(self.strength.val()) * 9.0, batch, queries)
    }
}
