//! Document-separated latent tuple slots. Output capacity never depends on gold or an entity inventory.
use std::fmt;
use burn::prelude::*;
use dre_core::DocumentLayout;
/// Positions outside the union of requested source ranges, without cross-document pooling.
pub(crate) fn source_union_missing(batch:usize,tokens:usize,
    ranges:impl IntoIterator<Item=(usize,usize,usize)>,device:&Device)->Tensor<3,Bool> {
    let mut difference=vec![0isize;batch*(tokens+1)];
    for (row,start,end) in ranges {
        assert!(row<batch&&start<=end&&end<=tokens,"source range is outside its physical row");
        difference[row*(tokens+1)+start]+=1;difference[row*(tokens+1)+end]-=1;
    }
    let mut missing=Vec::with_capacity(batch*tokens);
    for row in 0..batch {
        let mut count=0isize;
        for token in 0..tokens {count+=difference[row*(tokens+1)+token];missing.push(count==0);}
    }
    boolean(missing,[batch,tokens,1],device)
}
pub const DISTANCE_BUCKETS:usize=14;
pub fn distance_bucket(distance:usize)->usize {if distance<=4{distance}else{((usize::BITS-distance.leading_zeros()) as usize+2).min(DISTANCE_BUCKETS-1)}}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]
pub struct TokenSpan {pub start:usize,pub end:usize}
impl TokenSpan {pub fn new(start:usize,end:usize)->Self{Self{start,end}}pub fn len(&self)->usize{self.end.saturating_sub(self.start)}pub fn is_empty(&self)->bool{self.end<=self.start}}
pub fn raw_covers_to_tokens(covers:impl Iterator<Item=(usize,usize)>,start:usize,end:usize)->Option<TokenSpan>{
    if start>=end{return None;}let mut overlap=covers.enumerate().filter(|&(_, (a,b))|if a==b{start<=a&&a<end}else{a<end&&b>start});
    let first=overlap.next()?.0;Some(TokenSpan::new(first,overlap.last().map_or(first,|(i,_)|i)+1))
}
/// Source-known annotation identity, never an inference pair inventory.
#[derive(Debug,Clone,PartialEq)]
pub struct GoldRelation {pub row:usize,pub document:usize,pub subject:usize,pub object:usize,pub label:usize,pub evidence:Option<TokenSpan>}
/// Annotation metadata only; no admission inventory or pair enumeration consumes it.
#[derive(Debug,Clone,PartialEq)]
pub struct Entity {pub mentions:Vec<TokenSpan>,pub entity_type:Option<usize>,pub confidence:f32}
impl Entity {pub fn provided(mentions:Vec<TokenSpan>)->Self{Self{mentions,entity_type:None,confidence:1.0}}}
#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]pub struct Slot {pub row:usize,pub document:usize,pub logical_id:usize}
#[derive(Debug,Clone,PartialEq,Eq)]pub enum PlanError {RowCount{expected:usize,found:usize},DocumentCount{row:usize,expected:usize,found:usize},EmptyDocument{row:usize,document:usize},DuplicateLogicalId{row:usize,document:usize}}
impl fmt::Display for PlanError {fn fmt(&self,f:&mut fmt::Formatter<'_>)->fmt::Result{write!(f,"invalid tuple slot plan: {self:?}")}}
impl std::error::Error for PlanError {}
pub fn query_axis_bucket(queries:usize)->usize{if queries==0{0}else{queries.max(64).checked_next_power_of_two().expect("query axis fits usize")}}
/// S2's decoding block: 32 chain positions (Table 4 "Block 32" for LLaDA-1.0, LLaDA-2.0, Dream;
/// A.3.2 Table 11 and A.3.4 Table 12 "block length 32"). The canvas grows by whole blocks (H054).
pub const BLOCK_POSITIONS:usize=32;
/// How a document's computed chain ends (H054). `Cap`: the document has its full capacity
/// (`query_count` slots) and the stop is forced at the last boundary. `Open { edge }`: the canvas
/// holds chain positions `0..edge` (slot·5 + field), a whole number of blocks inside the cap; the
/// last computed slot's positions from `edge` on are unobserved (no evidence, no soft evidence),
/// and the mass alive at the last boundary is the outcome "the list continues past the canvas",
/// never a stop.
#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)]
pub enum CanvasEnd {Cap,Open{edge:usize}}
impl CanvasEnd {
    /// The canvas of `blocks` blocks of `block` positions for a document of `cap` slots: its slot
    /// count ⌈edge / 5⌉ and its end; at or past the cap the cap itself.
    pub fn canvas(blocks:usize,block:usize,cap:usize)->(usize,CanvasEnd){
        assert!(blocks>0&&block>0&&cap>0,"a canvas holds at least one block of a document with slots");
        let edge=blocks*block;let fields=crate::chain_circuit::CHAIN_FIELDS;
        if edge>=cap*fields{(cap,CanvasEnd::Cap)}else{(edge.div_ceil(fields),CanvasEnd::Open{edge})}
    }
    /// The fewest blocks holding chain position slot·5, the relation field of slot `slot` (the
    /// training canvas: `slot` is the one after the drawn placement, an exhaustive document's END).
    pub fn holding(slot:usize,block:usize,cap:usize)->(usize,CanvasEnd){
        Self::canvas((slot*crate::chain_circuit::CHAIN_FIELDS+1).div_ceil(block),block,cap)
    }
    /// Blocks of `block` positions that hold `cap` slots: 40 for 256 slots of 32-position blocks.
    pub fn cap_blocks(block:usize,cap:usize)->usize{(cap*crate::chain_circuit::CHAIN_FIELDS).div_ceil(block)}
    /// Whether chain position slot·5 + field lies on the canvas.
    pub fn holds(self,slot:usize,field:usize)->bool{match self{CanvasEnd::Cap=>true,CanvasEnd::Open{edge}=>slot*crate::chain_circuit::CHAIN_FIELDS+field<edge}}
}
#[derive(Debug,Clone)]
pub struct SlotPlan {batch:usize,tokens:usize,slots_per_row:usize,rows:Vec<Vec<Slot>>,document_ranges:Vec<Vec<(usize,usize)>>,ends:Vec<Vec<CanvasEnd>>}
impl SlotPlan {
    pub fn queries(layout:&DocumentLayout,counts:&[Vec<usize>])->Result<Self,PlanError>{
        Self::logical(layout,&counts.iter().map(|row|row.iter().map(|&count|(0..count).collect()).collect()).collect::<Vec<Vec<Vec<usize>>>>())
    }
    /// Slots with the given logical IDs per document, in that physical order. IDs key the
    /// slot's position features and RNG streams, so a slot keeps them when others open or close.
    pub fn logical(layout:&DocumentLayout,ids:&[Vec<Vec<usize>>])->Result<Self,PlanError>{
        let lengths=layout.documents_per_row();if ids.len()!=lengths.len(){return Err(PlanError::RowCount{expected:lengths.len(),found:ids.len()});}
        let mut rows=Vec::with_capacity(lengths.len());let mut ranges=Vec::with_capacity(lengths.len());
        for (row,(documents,ids)) in lengths.iter().zip(ids).enumerate(){
            if documents.len()!=ids.len(){return Err(PlanError::DocumentCount{row,expected:documents.len(),found:ids.len()});}
            let mut position=0;let mut slots=Vec::new();let mut row_ranges=Vec::new();
            for (document,(&tokens,ids)) in documents.iter().zip(ids).enumerate(){
                if tokens==0{return Err(PlanError::EmptyDocument{row,document});}
                if ids.iter().collect::<std::collections::BTreeSet<_>>().len()!=ids.len(){return Err(PlanError::DuplicateLogicalId{row,document});}
                row_ranges.push((position,position+tokens-1));position+=tokens;slots.extend(ids.iter().map(|&logical_id|Slot{row,document,logical_id}));
            }rows.push(slots);ranges.push(row_ranges);
        }
        let ends=ranges.iter().map(|row:&Vec<(usize,usize)>|vec![CanvasEnd::Cap;row.len()]).collect();
        Ok(Self{batch:layout.batch(),tokens:layout.tokens(),slots_per_row:rows.iter().map(Vec::len).max().unwrap_or(0),rows,document_ranges:ranges,ends})
    }
    pub fn with_slot_padding(mut self,slots:usize)->Self{assert!(slots>=self.slots_per_row,"padding cannot remove tuple capacity");self.slots_per_row=slots;self}
    /// Every document's canvas end per row (H054); a plan starts with every document at its cap.
    pub fn with_canvas_ends(mut self,ends:Vec<Vec<CanvasEnd>>)->Self{
        assert!(ends.len()==self.batch&&ends.iter().zip(&self.document_ranges).all(|(e,r)|e.len()==r.len()),"one canvas end per document");
        self.ends=ends;self
    }
    pub fn canvas_end(&self,row:usize,document:usize)->CanvasEnd{self.ends[row][document]}
    /// Physically reorder complete logical records; IDs and their keyed RNG do not change.
    pub fn permute_slots(&self,permutations:&[Vec<usize>])->Result<Self,String>{
        if permutations.len()!=self.batch{return Err("slot permutation row count differs".into());}
        let mut reordered=self.clone();
        for (row,indices) in permutations.iter().enumerate(){
            let mut sorted=indices.clone();sorted.sort_unstable();
            if sorted!=(0..self.rows[row].len()).collect::<Vec<_>>(){return Err("slot permutation must cover every real logical slot once".into());}
            reordered.rows[row]=indices.iter().map(|&index|self.rows[row][index]).collect();
        }
        Ok(reordered)
    }
    pub fn batch(&self)->usize{self.batch}pub fn tokens(&self)->usize{self.tokens}pub fn slots_per_row(&self)->usize{self.slots_per_row}
    pub fn slot_count(&self)->usize{self.rows.iter().map(Vec::len).sum()}
    pub fn rows(&self)->&[Vec<Slot>]{&self.rows}pub fn slot(&self,row:usize,query:usize)->Option<&Slot>{self.rows.get(row)?.get(query)}
    pub fn documents_in_row(&self,row:usize)->usize{self.document_ranges[row].len()}
    pub fn document_range(&self,row:usize,document:usize)->(usize,usize){self.document_ranges[row][document]}
    pub fn try_document_range(&self,row:usize,document:usize)->Option<(usize,usize)>{self.document_ranges.get(row)?.get(document).copied()}
    /// Upload contiguous CSR metadata with one private self edge per physical slot.
    /// FieldReference replaces it with complete-document rows before the denoising head.
    pub fn tensors(&self,device:&Device)->SlotTensors{
        let n=self.batch*self.slots_per_row;let mut valid=vec![0.0;n];let mut first=vec![0i32;n];let mut last=vec![self.tokens as i32-1;n];
        for (row,slots) in self.rows.iter().enumerate(){for (query,slot) in slots.iter().enumerate(){let flat=row*self.slots_per_row+query;let range=self.document_range(row,slot.document);valid[flat]=1.0;first[flat]=range.0 as i32;last[flat]=range.1 as i32;}}
        let offsets=int((0..=n).map(|i|i as i32).collect(),[n+1],device);let edges=int((0..n).map(|i|i as i32).collect(),[n],device);
        SlotTensors{batch:self.batch,slots_per_row:self.slots_per_row,tokens:self.tokens,
            slot_valid:float(valid,[self.batch,self.slots_per_row],device),slot_first:int(first,[self.batch,self.slots_per_row],device),slot_last:int(last,[self.batch,self.slots_per_row],device),
            graph_offsets:offsets,graph_edges:edges}
    }
}
/// Attention CSR rows must be nonempty and duplicate-free, stay within their physical batch
/// row, and give padding only a private self edge. `graph_*` row i lists the keys query i reads;
/// every graph is symmetric (complete same-document rows), so row i also lists the queries that
/// read key i, which the key/value backward walks. Keep metadata contiguous: kernels index
/// offsets/edges flat. FieldReference constructs the head's instance.
#[derive(Debug,Clone)]
pub struct SlotTensors {pub batch:usize,pub slots_per_row:usize,pub tokens:usize,pub slot_valid:Tensor<2>,pub slot_first:Tensor<2,Int>,pub slot_last:Tensor<2,Int>,pub graph_offsets:Tensor<1,Int>,pub graph_edges:Tensor<1,Int>}
impl SlotTensors {
    pub fn outside_document(&self,range:std::ops::Range<usize>)->Tensor<3,Bool>{document_key_mask(self.slot_first.clone().slice([0..self.batch,range.clone()]),self.slot_last.clone().slice([0..self.batch,range]),self.tokens)}
    pub fn without_autodiff(&self)->Self{Self{batch:self.batch,slots_per_row:self.slots_per_row,tokens:self.tokens,slot_valid:self.slot_valid.clone().inner(),slot_first:self.slot_first.clone().inner(),slot_last:self.slot_last.clone().inner(),graph_offsets:self.graph_offsets.clone().inner(),graph_edges:self.graph_edges.clone().inner()}}
}
pub(crate) fn document_key_mask(first:Tensor<2,Int>,last:Tensor<2,Int>,tokens:usize)->Tensor<3,Bool>{
    let [batch,queries]=first.dims();let coordinates=Tensor::<1,Int>::arange(0..tokens as i64,&first.device()).reshape([1,1,tokens]).expand([batch,queries,tokens]);
    coordinates.clone().lower(first.unsqueeze_dim::<3>(2)).bool_or(coordinates.greater(last.unsqueeze_dim::<3>(2)))
}
pub(crate) fn float<const D:usize>(values:Vec<f32>,shape:[usize;D],device:&Device)->Tensor<D>{Tensor::from_data(TensorData::new(values,shape),device)}
pub(crate) fn int<const D:usize>(values:Vec<i32>,shape:[usize;D],device:&Device)->Tensor<D,Int>{Tensor::from_data(TensorData::new(values,shape),device)}
pub(crate) fn boolean<const D:usize>(values:Vec<bool>,shape:[usize;D],device:&Device)->Tensor<D,Bool>{Tensor::from_data(TensorData::new(values,shape),device)}

#[cfg(test)]mod tests {
    use super::*;
    #[test]fn triplet_plan_padding_keeps_documents_separate_cpu(){let device=Device::ndarray();let layout=DocumentLayout::packed(vec![vec![2,3],vec![1]],5);let plan=SlotPlan::queries(&layout,&[vec![3,2],vec![1]]).unwrap().with_slot_padding(8);assert_eq!(plan.rows()[0].len(),5);assert_eq!(plan.document_range(0,1),(2,4));let tensors=plan.tensors(&device);let outside=tensors.outside_document(0..8).to_data().try_to_vec_as::<bool>().unwrap();assert_eq!(&outside[..5],&[false,false,true,true,true]);assert_eq!(tensors.slot_valid.to_data().try_to_vec::<f32>().unwrap().iter().sum::<f32>(),6.0);}
    #[test]
    fn empty_slot_canvas_keeps_its_document_and_zero_query_axis_cpu(){
        let device=Device::ndarray();
        let layout=DocumentLayout::one_document_per_row(&[2],2);
        let plan=SlotPlan::logical(&layout,&[vec![Vec::<usize>::new()]]).unwrap();
        assert_eq!(plan.documents_in_row(0),1);assert_eq!(plan.slot_count(),0);assert_eq!(plan.slots_per_row(),0);
        let tensors=plan.tensors(&device);
        assert_eq!(tensors.slot_valid.dims(),[1,0]);
        assert_eq!(tensors.graph_offsets.to_data().try_to_vec::<i64>().unwrap(),[0]);
        assert_eq!(tensors.graph_edges.dims(),[0]);
    }
}
