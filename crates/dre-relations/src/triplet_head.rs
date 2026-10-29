//! Whole-source, whole-triplet recurrent denoising. Discrete feedback is detached host state.
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu, sigmoid, log_softmax};
use dre_core::{BatchLayout,Precision,project};
use crate::read::mixed_matmul;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::joint_circuit::{CircuitEvidence, JointCircuit, JointCircuitConfig, JointGoldEvents, RelationDomains, SharedRootCircuit, SuppliedSpans};
use crate::plan::{SlotPlan, SlotTensors, float, int, boolean};
use crate::pointer::{PointerEndpoint, PointerHead, SourcePointerContext, position_features};
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};
use crate::triplet::{TripletCandidate, TripletFeedback, TripletValue, RawSpan, remask_count, UnaryRemask, indexed_uniform};

pub const TRIPLET_ROUNDS: usize = 10;
pub const TRIPLET_FEEDBACK: usize = 8;
pub const TRIPLET_DRAWS: usize = 16;
pub const DOCUMENT_STATES: usize = 16;
pub const FEEDBACK_FLOOR: f64 = 0.05;

#[derive(Config, Debug)]
pub struct TripletDenoiserConfig {
    #[config(default = "Precision::Fp32")] pub precision:Precision,
    #[config(default = 512)] pub hidden: usize,
    #[config(default = 8)] pub heads: usize,
    #[config(default = 64)] pub head_dim: usize,
    #[config(default = 512)] pub graph_hidden: usize,
    #[config(default = 942)] pub labels: usize,
    #[config(default = 64)] pub circuit_states: usize,
    #[config(default = 64)] pub slot_chunk: usize,
}
impl TripletDenoiserConfig {
    pub fn query_count(tokens:usize)->usize {256usize.max(tokens.div_ceil(2)).next_power_of_two()}
    pub fn init(&self, device:&Device)->TripletDenoiser {
        assert!(self.hidden>1 && self.labels>0 && self.slot_chunk>0);
        let h=self.hidden;
        let square=||LinearConfig::new(h,h).init(device);
        let field=||LinearConfig::new(h,h).with_bias(false).init(device);
        let embedding=Initializer::Normal {mean:0.0,std:0.02};
        let sparse=SparseGlobalAttentionConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim);
        TripletDenoiser {
            evidence_source:square(), evidence_start_key:square(), evidence_end_key:square(),
            relation_labels:embedding.init([self.labels,h],device), relation_mask:embedding.init([h],device),
            evidence_start_mask:embedding.init([h],device), evidence_end_mask:embedding.init([h],device),
            relation_field:field(),subject_field:field(),object_field:field(), evidence_start_field:field(),evidence_end_field:field(),
            step_embedding:EmbeddingConfig::new(TRIPLET_ROUNDS,h).init(device), query_norm:RmsNormConfig::new(h).init(device),
            sparse_global_attention_1:SparseGlobalAttention1::new(&sparse,device),
            graph:GraphMixerConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim).with_graph_hidden(self.graph_hidden).with_precision(self.precision).init(device),
            sparse_global_attention_2:SparseGlobalAttention2::new(&sparse,device), head_norm:RmsNormConfig::new(h).init(device),
            relation_head:LinearConfig::new(h,self.labels).init(device), evidence_start_query:square(), evidence_end_query:square(),
            pointer_head:PointerHead::new(h,device), joint_circuit:JointCircuitConfig::new(h,self.labels).with_states(self.circuit_states).init(device),
            source_query:embedding.init([h],device), source_query_position:field(),
            span_input:LinearConfig::new(3*h+8,h).init(device),
            tuple_input:LinearConfig::new(5*h+8,h).init(device),
            tuple_output:LinearConfig::new(h,h).with_initializer(Initializer::Zeros).init(device),
            confidence:LinearConfig::new(4,1).init(device),
            root_input:LinearConfig::new(2*h+DOCUMENT_STATES,h).init(device),
            root_output:LinearConfig::new(h,self.circuit_states).with_initializer(Initializer::Zeros).init(device),
            root_prior:LinearConfig::new(h,DOCUMENT_STATES).with_initializer(Initializer::Zeros).init(device),
            remask_energy:LinearConfig::new(4,1).with_initializer(Initializer::Zeros).init(device),
            hidden:h,labels:self.labels,states:self.circuit_states,slot_chunk:self.slot_chunk,mixed:self.precision==Precision::Bf16Mixed,
        }
    }
}

#[derive(Module, Debug)]
pub struct TripletDenoiser {
    pub evidence_source:Linear,pub evidence_start_key:Linear,pub evidence_end_key:Linear,
    pub relation_labels:Param<Tensor<2>>,pub relation_mask:Param<Tensor<1>>,
    pub evidence_start_mask:Param<Tensor<1>>,pub evidence_end_mask:Param<Tensor<1>>,
    pub relation_field:Linear,pub subject_field:Linear,pub object_field:Linear,
    pub evidence_start_field:Linear,pub evidence_end_field:Linear,
    pub step_embedding:Embedding,pub query_norm:RmsNorm,
    pub sparse_global_attention_1:SparseGlobalAttention1,pub graph:GraphMixer,pub sparse_global_attention_2:SparseGlobalAttention2,
    pub head_norm:RmsNorm,pub relation_head:Linear,pub evidence_start_query:Linear,pub evidence_end_query:Linear,
    pub pointer_head:PointerHead,pub joint_circuit:JointCircuit,
    pub source_query:Param<Tensor<1>>,pub source_query_position:Linear,
    pub span_input:Linear,pub tuple_input:Linear,pub tuple_output:Linear,pub confidence:Linear,
    pub root_input:Linear,pub root_output:Linear,pub root_prior:Linear,pub remask_energy:Linear,
    hidden:usize,labels:usize,states:usize,slot_chunk:usize,mixed:bool,
}

#[derive(Debug,Clone)]
pub struct TripletSourceCache {
    pub early_bank:SourceBank,pub final_bank:SourceBank,
    pub document_values:Tensor<2>,pub document_offsets:Vec<usize>,pub evidence_start_keys:Tensor<3>,pub evidence_end_keys:Tensor<3>,
    pub token_priors:Option<[Tensor<2>;2]>,
    pub span_prior:Option<(crate::span_prior::SpanPrior,crate::span_prior::SpanPriorCache)>,
}
#[derive(Debug,Clone)]
pub struct TripletEpisode {
    pub chosen:Vec<Option<TripletCandidate>>,
    pub feedback:Vec<TripletFeedback>,
    pub hard_visible:Vec<bool>,
    pub round:usize,
    pub no_relation:usize,
    pub document_keys:Vec<Vec<u64>>,
    pub logical_ids:Vec<usize>,
    pub field_entropy:Vec<[f64;5]>,
}
#[derive(Debug,Clone,Default)]
pub struct RoundFeedback {pub invalid_draws:usize,pub total_draws:usize}

/// Sparse raw-coordinate likelihood factors. Baseline applies to every unlisted legal byte.
#[derive(Debug,Clone)]
struct ByteEvidence {baseline:f64, weights:std::collections::BTreeMap<(usize,usize),f64>}
impl ByteEvidence {
    fn log_weights(&self,token:usize,classes:usize)->Vec<f32> {
        (0..classes).map(|byte|self.weights.get(&(token,byte)).copied().unwrap_or(self.baseline).ln() as f32).collect()
    }
}
#[derive(Debug,Clone)]
pub struct TripletRound {
    pub circuit:SharedRootCircuit,pub supplied:CircuitEvidence,
    pub hidden:Tensor<3>,pub relation_logits:Tensor<3>,pub token_logits:[Tensor<3>;4],pub byte_queries:[Tensor<3>;4],
    pub evidence_start:Tensor<3>,pub evidence_end:Tensor<3>,pub remask_energy:Tensor<2>,
    context:SourcePointerContext,byte_evidence:Vec<[ByteEvidence;4]>,
    supplied_spans:Option<SuppliedSpans>,
}

impl TripletDenoiser {
    pub fn labels(&self)->usize {self.labels}
    pub fn max_refinement_steps(&self)->usize {TRIPLET_ROUNDS}
    pub fn prepare(&self,h_early:Tensor<3>,h_final:Tensor<3>,layout:&BatchLayout)->TripletSourceCache {
        let missing=layout.valid.clone().lower_elem(0.5);
        let early=h_early.mask_fill(missing.clone(),0.0);
        let final_=h_final.mask_fill(missing.clone(),0.0);
        let mut document_means=Vec::new();let mut document_offsets=Vec::new();
        for (row,lengths) in layout.host.documents_per_row().iter().enumerate() {
            document_offsets.push(document_means.len());let mut first=0;
            for &length in lengths {document_means.push(final_.clone().slice([row..row+1,first..first+length]).mean_dim(1).reshape([1,self.hidden]));first+=length;}
        }
        let document_values=project(&self.evidence_source,Tensor::cat(document_means,0),self.mixed);
        TripletSourceCache {
            early_bank:self.sparse_global_attention_1.project_bank(early),
            final_bank:self.sparse_global_attention_2.project_bank(final_.clone()),
            document_values,document_offsets,
            evidence_start_keys:project(&self.evidence_start_key,final_.clone(),self.mixed).mask_fill(missing.clone(),0.0),
            evidence_end_keys:project(&self.evidence_end_key,final_,self.mixed).mask_fill(missing,0.0),
            token_priors:None,span_prior:None,
        }
    }
    pub fn initial_state(&self,plan:&SlotPlan,no_relation:usize)->TripletEpisode {
        assert!(no_relation<self.labels);
        let count=plan.batch()*plan.slots_per_row();
        TripletEpisode {chosen:vec![None;count],feedback:(0..count).map(|_|TripletFeedback::from_candidates(&[],TRIPLET_FEEDBACK).expect("empty feedback")).collect(),hard_visible:vec![false;count],round:0,no_relation,
            document_keys:(0..plan.batch()).map(|row|(0..plan.documents_in_row(row)).map(|document|document as u64).collect()).collect(),
            logical_ids:(0..count).map(|owner|plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).map_or(0,|slot|slot.logical_id)).collect(),field_entropy:vec![[0.0;5];count]}
    }
    /// Features are source-grounded and evaluated only for requested spans; no span Cartesian grid.
    pub fn span_representations(&self,cache:&TripletSourceCache,context:&SourcePointerContext,spans:&[[usize;6]])->Tensor<2> {
        let h=self.hidden;let device=context.values.device();
        if spans.is_empty(){return Tensor::zeros([0,h],&device);}
        let mut features=Vec::with_capacity(spans.len());
        let shared=cache.span_prior.as_ref().map(|(encoder,source)|{
            use burn::tensor::IndexingUpdateOp;
            let mut owners=Vec::new();let mut intervals=Vec::new();
            for (index,&[row,query,start,end,_,_]) in spans.iter().enumerate() {
                if start<context.none&&end<context.none {
                    owners.push(index as i32);
                    intervals.push(crate::span_prior::SpanInterval {row,document:context.slot_documents[row][query].expect("span in source document"),token_start:start,token_end:end+1});
                }
            }
            let result=Tensor::zeros([spans.len(),h],&device);
            if owners.is_empty(){result}else{let n=owners.len();result.select_assign(0,int(owners,[n],&device),
                encoder.span_representations(source,&intervals).expect("validated source spans"),IndexingUpdateOp::Assign)}
        });
        for (index,&[row,_query,start,end,start_byte,end_byte]) in spans.iter().enumerate() {
            let a=context.values.clone().slice([row..row+1,start..start+1]).reshape([1,h]);
            let b=context.values.clone().slice([row..row+1,end..end+1]).reshape([1,h]);
            let lo=start.min(end);let hi=start.max(end).min(context.none);
            let interior=if let Some(shared)=&shared {shared.clone().slice([index..index+1])}
                else if lo<context.none {context.h_final.clone().slice([row..row+1,lo..hi+1]).mean_dim(1).reshape([1,h])}else{Tensor::zeros([1,h],&device)};
            let geometry=vec![(end as f32-start as f32)/(context.none.max(1) as f32),start_byte as f32,end_byte as f32,
                (end_byte as f32-start_byte as f32), (start as f32)/(context.none.max(1) as f32),(end as f32)/(context.none.max(1) as f32),
                (start==end) as u8 as f32,1.0];
            features.push(Tensor::cat(vec![a,b,interior,float(geometry,[1,8],&device)],1));
        }
        silu(self.span_input.forward(Tensor::cat(features,0)))
    }
    #[cfg(test)]
    fn tuple_embedding(&self,cache:&TripletSourceCache,context:&SourcePointerContext,row:usize,query:usize,candidate:&TripletCandidate,slot:Tensor<2>,no_relation:usize)->Tensor<2> {
        let h=self.hidden;let device=context.values.device();
        let (subject,object,relation)=match &candidate.value {
            TripletValue::Empty=>(Tensor::zeros([1,h],&device),Tensor::zeros([1,h],&device),no_relation),
            TripletValue::Fact{relation,..}=>{
                let spans=[[row,query,candidate.tokens[0],candidate.tokens[1],candidate.byte_offsets[0],candidate.byte_offsets[1]],
                    [row,query,candidate.tokens[2],candidate.tokens[3],candidate.byte_offsets[2],candidate.byte_offsets[3]]];
                let encoded=self.span_representations(cache,context,&spans);
                (encoded.clone().slice([0..1]),encoded.slice([1..2]),*relation)
            }
        };
        let relation=self.relation_labels.val().slice([relation..relation+1]);
        let document=context.slot_documents[row][query].expect("tuple belongs to real source slot");
        let index=cache.document_offsets[row]+document;
        let source=cache.document_values.clone().slice([index..index+1]);
        let geometry=float(candidate.tokens.iter().map(|&x|x as f32/context.none.max(1) as f32)
            .chain(candidate.byte_offsets.iter().map(|&x|x as f32)).collect(),[1,8],&device);
        silu(self.tuple_input.forward(Tensor::cat(vec![subject,relation,object,slot,source,geometry],1)))
    }
    fn tuple_embeddings(&self,cache:&TripletSourceCache,context:&SourcePointerContext,slots:&Tensor<3>,
        records:&[(usize,TripletCandidate)],no_relation:usize)->Tensor<2> {
        let [batch,queries,h]=slots.dims();let n=records.len();let device=slots.device();
        if n==0{return Tensor::zeros([0,h],&device);}
        let mut spans=Vec::with_capacity(2*n);let mut empty=Vec::with_capacity(n);let mut relations=Vec::with_capacity(n);
        let mut source_indices=Vec::with_capacity(n);let mut owners=Vec::with_capacity(n);let mut geometry=Vec::with_capacity(n*8);
        for &(owner,candidate) in records {
            let row=owner/queries;let query=owner%queries;let document=context.slot_documents[row][query].expect("tuple belongs to source");
            let is_empty=candidate.value==TripletValue::Empty;
            let relation=match candidate.value{TripletValue::Empty=>no_relation,TripletValue::Fact{relation,..}=>relation};
            for role in 0..2 {spans.push([row,query,if is_empty{context.none}else{candidate.tokens[role*2]},if is_empty{context.none}else{candidate.tokens[role*2+1]},candidate.byte_offsets[role*2],candidate.byte_offsets[role*2+1]]);}
            empty.push(is_empty);relations.push(relation as i32);source_indices.push((cache.document_offsets[row]+document) as i32);owners.push(owner as i32);
            geometry.extend(candidate.tokens.iter().map(|&x|x as f32/context.none.max(1) as f32).chain(candidate.byte_offsets.iter().map(|&x|x as f32)));
        }
        let span=self.span_representations(cache,context,&spans).reshape([n,2,h]).mask_fill(boolean(empty,[n,1,1],&device),0.0);
        let subject=span.clone().slice([0..n,0..1]).reshape([n,h]);let object=span.slice([0..n,1..2]).reshape([n,h]);
        let relation=self.relation_labels.val().select(0,int(relations,[n],&device));
        let slot=slots.clone().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
        let source=cache.document_values.clone().select(0,int(source_indices,[n],&device));
        silu(self.tuple_input.forward(Tensor::cat(vec![subject,relation,object,slot,source,float(geometry,[n,8],&device)],1)))
    }
    pub fn round(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        domains:&RelationDomains,state:&TripletEpisode,supplied_spans:Option<&[Vec<Vec<[usize;4]>>]>)->Result<TripletRound,String> {
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);let device=context.values.device();
        if state.round>=TRIPLET_ROUNDS || state.feedback.len()!=batch*queries {return Err("triplet state shape or round mismatch".into());}
        let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let mut position=vec![0.0;batch*queries*h];
        for row in 0..batch {
            for (q,slot) in plan.rows()[row].iter().enumerate(){
                for (c,value) in position_features(slot.logical_id,h).enumerate(){position[(row*queries+q)*h+c]=value;}}}
        let identity=self.source_query_position.forward(float(position,[batch,queries,h],&device))+self.source_query.val().reshape([1,1,h]);
        use burn::tensor::IndexingUpdateOp;
        let mut confidence_features=Vec::with_capacity(batch*queries*4);
        let mut records=Vec::new();let mut weights=Vec::new();let mut hard_records=Vec::new();
        for owner in 0..batch*queries {
            let feedback=&state.feedback[owner];
            confidence_features.extend([(state.field_entropy[owner].iter().sum::<f64>()/5.0) as f32,feedback.retained_mass as f32,feedback.entropy as f32,state.round as f32/9.0]);
            for (candidate,&weight) in feedback.candidates.iter().zip(&feedback.weights){records.push((owner,*candidate));weights.push(weight as f32);}
            if state.hard_visible[owner] {if let Some(candidate)=state.chosen[owner]{hard_records.push((owner,candidate));}}
        }
        let mut aggregate=Tensor::zeros([batch*queries,h],&device);
        for (tile,weights) in records.chunks(512).zip(weights.chunks(512)) {
            let n=tile.len();let owners=int(tile.iter().map(|(owner,_)|*owner as i32).collect(),[n],&device);
            let values=self.tuple_embeddings(cache,context,&identity,tile,state.no_relation)*float(weights.to_vec(),[n,1],&device);
            aggregate=aggregate.select_assign(0,owners,values,IndexingUpdateOp::Add);
        }
        let mut hard=self.relation_mask.val().reshape([1,h]).expand([batch*queries,h]);
        for tile in hard_records.chunks(512) {let n=tile.len();
            hard=hard.select_assign(0,int(tile.iter().map(|(owner,_)|*owner as i32).collect(),[n],&device),
                self.tuple_embeddings(cache,context,&identity,tile,state.no_relation),IndexingUpdateOp::Assign);
        }
        let cap=float(state.hard_visible.iter().zip(&state.chosen).map(|(visible,chosen)|if *visible&&chosen.is_some(){1.0}else{0.5}).collect(),[batch*queries,1],&device);
        let confidence_features=float(confidence_features,[batch*queries,4],&device);
        let confidence=sigmoid(self.confidence.forward(confidence_features.clone()))*cap;
        let tuple_input=self.tuple_output.forward(tensor_slerp_keyed(hard,aggregate,confidence,&state.logical_ids)).reshape([batch,queries,h]);
        // Original masked query assembly is retained exactly at zero new-input residual.
        let relation=project(&self.relation_field,self.relation_mask.val().reshape([1,1,h]),self.mixed);
        let pointer_masks=self.pointer_head.masks.val();
        let subject=project(&self.subject_field,(pointer_masks.clone().slice([0..1])+pointer_masks.clone().slice([1..2])).reshape([1,1,h])*0.5,self.mixed);
        let object=project(&self.object_field,(pointer_masks.clone().slice([2..3])+pointer_masks.slice([3..4])).reshape([1,1,h])*0.5,self.mixed);
        let evidence=project(&self.evidence_start_field,self.evidence_start_mask.val().reshape([1,1,h]),self.mixed)
            +project(&self.evidence_end_field,self.evidence_end_mask.val().reshape([1,1,h]),self.mixed);
        let step=self.step_embedding.forward(Tensor::<2,Int>::full([batch,queries],state.round as i64,&device));
        let query=self.query_norm.forward(identity+relation+subject+object+evidence+step+tuple_input).mask_fill(invalid.clone(),0.0);
        let ranges:Vec<_>=(0..queries).step_by(self.slot_chunk).map(|start|start..(start+self.slot_chunk).min(queries)).collect();
        let early=Tensor::cat(ranges.iter().map(|range|self.sparse_global_attention_1.forward(query.clone().slice([0..batch,range.clone()]),&cache.early_bank,slots.outside_document(range.clone()))).collect(),1);
        let mixed=self.graph.forward(early,slots).mask_fill(invalid.clone(),0.0);
        let hidden=Tensor::cat(ranges.iter().map(|range|self.head_norm.forward(self.sparse_global_attention_2.forward(mixed.clone().slice([0..batch,range.clone()]),&cache.final_bank,slots.outside_document(range.clone())))).collect(),1).mask_fill(invalid.clone(),0.0);
        let mut pointer=self.pointer_head.features(hidden.clone(),context,0..queries);
        if let Some(priors)=&cache.token_priors {
            for field in 0..4 {pointer.token[field]=(pointer.token[field].clone()+priors[field%2].clone().unsqueeze_dim::<3>(1))
                .mask_fill(context.outside.clone(),f32::NEG_INFINITY);}
        }
        let relation_logits=domains.mask_logits(project(&self.relation_head,hidden.clone(),self.mixed));
        let evidence_start=(mixed_matmul(project(&self.evidence_start_query,hidden.clone(),self.mixed),cache.evidence_start_keys.clone().swap_dims(1,2),self.mixed)/(h as f64).sqrt()).mask_fill(slots.outside_document(0..queries),f32::NEG_INFINITY).mask_fill(invalid.clone(),0.0);
        let evidence_end=(mixed_matmul(project(&self.evidence_end_query,hidden.clone(),self.mixed),cache.evidence_end_keys.clone().swap_dims(1,2),self.mixed)/(h as f64).sqrt()).mask_fill(slots.outside_document(0..queries),f32::NEG_INFINITY).mask_fill(invalid,0.0);
        let supplied=CircuitEvidence {values:Tensor::zeros([batch,queries,5],&device),known:boolean(vec![false;batch*queries*5],[batch,queries,5],&device)};
        let tables=self.joint_circuit.endpoint_tables(context);
        let call=self.joint_circuit.call(hidden.clone(),relation_logits.clone(),&pointer.token,&tables,&slots.slot_valid,&supplied);
        let documents=(0..batch).map(|row|plan.documents_in_row(row)).max().unwrap_or(0);
        let mut summaries=Vec::new();let mut per_slot=Vec::new();
        for row in 0..batch {let mut row_summary=Vec::new();
            for document in 0..documents {let ids:Vec<i32>=plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document).map(|(q,_)|q as i32).collect();
                let summary=if ids.is_empty(){Tensor::zeros([1,1,h],&device)}else{let count=ids.len();hidden.clone().slice([row..row+1]).select(1,int(ids,[count],&device)).mean_dim(1)};
                row_summary.push(summary);
            }summaries.push(Tensor::cat(row_summary,1));
            for q in 0..queries {let doc=plan.slot(row,q).map(|slot|slot.document).unwrap_or(0);per_slot.push(summaries.last().unwrap().clone().slice([0..1,doc..doc+1]));}}
        let summary=Tensor::cat(summaries,0);let slot_summary=Tensor::cat(per_slot,1).reshape([batch,queries,h]);
        let codes=float((0..DOCUMENT_STATES).flat_map(|z|(0..DOCUMENT_STATES).map(move |c|if z==c {1.0+z as f32/DOCUMENT_STATES as f32}else{0.0})).collect(),[1,1,DOCUMENT_STATES,DOCUMENT_STATES],&device).expand([batch,queries,DOCUMENT_STATES,DOCUMENT_STATES]);
        let context_features=Tensor::cat(vec![hidden.clone(),slot_summary],2).unsqueeze_dim::<4>(2).expand([batch,queries,DOCUMENT_STATES,2*h]);
        let delta=self.root_output.forward(silu(self.root_input.forward(Tensor::cat(vec![context_features,codes],3))));
        debug_assert_eq!(delta.dims(),[batch,queries,DOCUMENT_STATES,self.states]);
        let circuit=call.with_document_root(self.root_prior.forward(summary),delta);
        let mut round=TripletRound {circuit,supplied,hidden,relation_logits,token_logits:pointer.token,byte_queries:pointer.byte_queries,
            evidence_start,evidence_end,remask_energy:self.remask_energy.forward(confidence_features.reshape([batch,queries,4])).reshape([batch,queries]),
            context:context.clone(),byte_evidence:vec![std::array::from_fn(|_|ByteEvidence {baseline:1.0,weights:Default::default()});batch*queries],supplied_spans:None};
        let weights=round.feedback_weights(state,self.labels)?;
        round.circuit=round.circuit.weighted(&weights);
        if let Some(spans)=supplied_spans {
            let supplied=round.prepare_supplied_spans(spans,state.no_relation)?;
            round.circuit=round.circuit.with_supplied_spans(Some(supplied.clone()));
            round.supplied_spans=Some(supplied);
        }
        Ok(round)
    }
}

/// Direction interpolation and norm interpolation are separate. Every branch has finite derivatives.
pub fn tensor_slerp(left:Tensor<2>,right:Tensor<2>,fraction:Tensor<2>,identity:u64)->Tensor<2> {
    let identities=(0..left.dims()[0]).map(|row|identity as usize+row).collect::<Vec<_>>();
    tensor_slerp_keyed(left,right,fraction,&identities)
}
fn tensor_slerp_keyed(left:Tensor<2>,right:Tensor<2>,fraction:Tensor<2>,identities:&[usize])->Tensor<2> {
    let [rows,width]=left.dims();assert!(width>1);let device=left.device();
    let ln=left.clone().square().sum_dim(1).clamp_min(1e-24).sqrt();let rn=right.clone().square().sum_dim(1).clamp_min(1e-24).sqrt();
    let l=left/ln.clone().clamp_min(1e-12);let r=right/rn.clone().clamp_min(1e-12);
    let dot=(l.clone()*r.clone()).sum_dim(1).clamp(-1.0,1.0);
    let angle=dot.clone().clamp(-0.999999,0.999999).acos();
    let normal=(l.clone()*((fraction.clone().neg()+1.0)*angle.clone()).sin()+r.clone()*(fraction.clone()*angle.clone()).sin())/angle.sin().clamp_min(1e-12);
    let parallel=l.clone()*(fraction.clone().neg()+1.0)+r.clone()*fraction.clone();
    let axis=float(identities.iter().flat_map(|&identity|(0..width).map(move |c|(c==identity%width) as u8 as f32)).collect(),[rows,width],&device);
    let alternate=float(identities.iter().flat_map(|&identity|(0..width).map(move |c|(c==(identity+1)%width) as u8 as f32)).collect(),[rows,width],&device);
    let orthogonal=axis.clone()-l.clone()*(axis*l.clone()).sum_dim(1);
    let alternate=alternate.clone()-l.clone()*(alternate*l.clone()).sum_dim(1);
    let orthogonal=orthogonal.clone().mask_where(orthogonal.clone().square().sum_dim(1).lower_elem(1e-10).expand([rows,width]),alternate);
    let orthogonal=orthogonal.clone()/orthogonal.square().sum_dim(1).clamp_min(1e-24).sqrt();
    let antipodal=l.clone()*(fraction.clone()*std::f64::consts::PI).cos()+orthogonal*(fraction.clone()*std::f64::consts::PI).sin();
    let direction=normal.mask_where(dot.clone().greater_elem(0.9995).expand([rows,width]),parallel)
        .mask_where(dot.lower_elem(-0.9999999).expand([rows,width]),antipodal)
        .mask_where(ln.clone().lower_equal_elem(1e-12).expand([rows,width]),r)
        .mask_where(rn.clone().lower_equal_elem(1e-12).expand([rows,width]),l);
    let direction=direction.clone()/direction.square().sum_dim(1).clamp_min(1e-24).sqrt();
    direction*(ln*(fraction.clone().neg()+1.0)+rn*fraction)
}

impl TripletRound {
    fn feedback_weights(&mut self,state:&TripletEpisode,relations:usize)->Result<[Option<Tensor<3>>;5],String> {
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,h]=self.hidden.dims();let width=self.context.none+1;let device=self.hidden.device();
        if state.feedback.iter().all(|feedback|feedback.candidates.is_empty()){return Ok(std::array::from_fn(|_|None));}
        let mut relation_weights=Vec::with_capacity(batch*queries*relations);
        for (owner,feedback) in state.feedback.iter().enumerate(){
            // Only R is a categorical leaf here; endpoint token-byte factors are built below.
            let mut masses=vec![0.0f64;relations];
            for candidate in &feedback.candidates {
                let relation=match candidate.value{TripletValue::Empty=>state.no_relation,TripletValue::Fact{relation,..}=>relation};
                if relation>=relations{return Err("feedback relation is outside the full label domain".into());}
                masses[relation]+=candidate.probability;
            }
            let maximum=masses.iter().copied().fold(0.0,f64::max);
            relation_weights.extend(masses.into_iter().map(|mass|if maximum==0.0{0.0}else{
                (FEEDBACK_FLOOR+(1.0-FEEDBACK_FLOOR)*(mass/maximum).min(1.0)).ln() as f32
            }));
            for field in 0..4 {
                let mut mass=std::collections::BTreeMap::<(usize,usize),f64>::new();
                for candidate in &feedback.candidates {if matches!(candidate.value,TripletValue::Fact{..}){
                    *mass.entry((candidate.tokens[field],candidate.byte_offsets[field])).or_default()+=candidate.probability;
                }}
                let maximum=mass.values().copied().fold(0.0,f64::max);
                if maximum>0.0 {self.byte_evidence[owner][field]=ByteEvidence {baseline:FEEDBACK_FLOOR,
                    weights:mass.into_iter().map(|(value,p)|(value,FEEDBACK_FLOOR+(1.0-FEEDBACK_FLOOR)*(p/maximum).min(1.0))).collect()};}
            }
        }
        let mut result:[Option<Tensor<3>>;5]=std::array::from_fn(|_|None);
        result[0]=Some(float(relation_weights,[batch,queries,relations],&device));
        for field in 0..4 {
            let mut baseline=Vec::with_capacity(batch*queries*width);
            let mut owners=Vec::new();let mut sources=Vec::new();let mut coordinates=Vec::new();let mut byte_weights=Vec::new();
            for owner in 0..batch*queries {
                let evidence=&self.byte_evidence[owner][field];
                baseline.extend(std::iter::repeat_n(evidence.baseline.ln() as f32,width));
                let tokens:std::collections::BTreeSet<_>=evidence.weights.keys().map(|&(token,_)|token).collect();
                for token in tokens {
                    owners.push(owner as i32);sources.push(((owner/queries)*width+token) as i32);
                    coordinates.push((owner*width+token) as i32);
                    byte_weights.extend(evidence.log_weights(token,self.context.byte_classes));
                }
            }
            let n=owners.len();let mut effective=float(baseline,[batch*queries*width],&device);
            if n>0 {
                let query=self.byte_queries[field].clone().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
                let logits=crate::pointer::conditional_byte_logits_selected(query,&self.context,int(sources,[n],&device));
                let weighted=log_softmax(logits,1)+float(byte_weights,[n,self.context.byte_classes],&device);
                let values=stable_logsumexp(weighted,1).reshape([n]);
                effective=effective.select_assign(0,int(coordinates,[n],&device),values,IndexingUpdateOp::Assign);
            }
            result[field+1]=Some(effective.reshape([batch,queries,width]));
        }
        Ok(result)
    }
    fn byte_log_distribution(&self,owner:usize,field:usize,token:usize)->Tensor<2> {
        let [batch,queries,h]=self.hidden.dims();assert!(owner<batch*queries);
        let device=self.hidden.device();
        let query=self.byte_queries[field].clone().reshape([batch*queries,h]).slice([owner..owner+1]);
        let source=int(vec![((owner/queries)*(self.context.none+1)+token) as i32],[1],&device);
        let logits=crate::pointer::conditional_byte_logits_selected(query,&self.context,source);
        log_softmax(log_softmax(logits,1)+float(self.byte_evidence[owner][field].log_weights(token,self.context.byte_classes),[1,self.context.byte_classes],&device),1)
    }
    fn sample_bytes(&self,coordinates:&[i32],valid:&[bool],state:&TripletEpisode,seed:u64,round:usize,logical_ids:&[usize])->Result<Vec<[usize;4]>,String> {
        let [batch,queries,h]=self.hidden.dims();let draws=batch*queries*TRIPLET_DRAWS;let device=self.hidden.device();
        let mut bytes=vec![[0usize;4];draws];
        if self.supplied_spans.is_some(){return Ok(bytes);}
        for field in 0..4 {
            let mut needed=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
            for draw in 0..draws {
                if !valid[draw]||coordinates[draw*5] as usize==state.no_relation{continue;}
                needed.entry((draw/TRIPLET_DRAWS,coordinates[draw*5+field+1] as usize)).or_default().push(draw);
            }
            let entries:Vec<_>=needed.into_iter().collect();
            for tile in entries.chunks(256) {
                let n=tile.len();let owners=tile.iter().map(|((owner,_),_)|*owner as i32).collect();
                let sources=tile.iter().map(|((owner,token),_)|((owner/queries)*(self.context.none+1)+token) as i32).collect();
                let query=self.byte_queries[field].clone().inner().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
                let plain=self.context.without_autodiff();
                let logits=crate::pointer::conditional_byte_logits_selected(query,&plain,int(sources,[n],&device));
                let weights=tile.iter().flat_map(|((owner,token),_)|self.byte_evidence[*owner][field].log_weights(*token,self.context.byte_classes)).collect();
                let probability=log_softmax(log_softmax(logits,1)+float(weights,[n,self.context.byte_classes],&device).inner(),1).exp()
                    .to_data().try_to_vec::<f32>().map_err(|e|format!("{e:?}"))?;
                for (index,((owner,_),draws)) in tile.iter().enumerate() {
                    let document=self.context.slot_documents[owner/queries][owner%queries].ok_or("byte sample belongs to padding")?;
                    for &draw in draws {
                        let uniform=indexed_uniform(seed,state.document_keys[owner/queries][document],round,logical_ids[*owner],draw%TRIPLET_DRAWS,field+8) as f64;
                        let mut total=0.0;let mut selected=None;let mut last=None;
                        for (byte,&p) in probability[index*self.context.byte_classes..(index+1)*self.context.byte_classes].iter().enumerate() {
                            if p>0.0 {last=Some(byte);total+=p as f64;if uniform<total{selected=Some(byte);break;}}
                        }
                        bytes[draw][field]=selected.or(last).ok_or("conditional byte draw has zero legal mass")?;
                    }
                }
            }
        }
        Ok(bytes)
    }
    fn prepare_supplied_spans(&self,spans:&[Vec<Vec<[usize;4]>>],no_relation:usize)->Result<SuppliedSpans,String> {
        let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();
        if spans.len()!=batch{return Err("supplied span rows differ from source".into());}
        let maximum=spans.iter().flat_map(|row|row.iter().map(Vec::len)).max().unwrap_or(0).max(1);
        let mut roles=[Vec::new(),Vec::new()];
        for row in 0..batch {
            if spans[row].len()!=self.context.document_ranges[row].len(){return Err("supplied span documents differ from source".into());}
            for query in 0..queries {
                let document=self.context.slot_documents[row][query];
                for role in 0..2 {
                    for index in 0..maximum {
                        let score=match document.and_then(|document|spans[row][document].get(index)) {
                            Some(&[start,end,start_byte,end_byte])=>{
                                let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
                                if self.context.coherent_span(row,query,point(start,start_byte),point(end,end_byte)).is_none(){return Err("supplied span is not coherent legal source evidence".into());}
                                self.byte_log_distribution(row*queries+query,role*2,start).slice([0..1,start_byte..start_byte+1]).reshape([1])
                                    +self.byte_log_distribution(row*queries+query,role*2+1,end).slice([0..1,end_byte..end_byte+1]).reshape([1])
                            }
                            None=>Tensor::full([1],f32::NEG_INFINITY,&device),
                        };
                        roles[role].push(score);
                    }
                }
            }
        }
        Ok(SuppliedSpans {spans:spans.to_vec(),role_log_factors:roles.map(|scores|Tensor::cat(scores,0).reshape([batch,queries,maximum])),no_relation})
    }
    /// Selected raw point probabilities share each (owner,field,token) byte
    /// distribution. Rows are tiled; only requested offsets leave the tile.
    fn raw_byte_point_log_probs(&self,points:&[[usize;4]])->Tensor<1> {
        let [batch,queries,h]=self.hidden.dims();let device=self.hidden.device();
        let classes=self.context.byte_classes;let source_width=self.context.none+1;
        if points.is_empty(){return Tensor::zeros([0],&device);}
        let mut cursor=0;let mut values=Vec::new();
        while cursor<points.len() {
            let field=points[cursor][0];assert!(field<4);
            let first_point=cursor;let mut rows=Vec::with_capacity(256);
            while cursor<points.len()&&points[cursor][0]==field&&rows.len()<256 {
                let owner=points[cursor][1];let token=points[cursor][2];let start=cursor;
                assert!(owner<batch*queries&&token<source_width);
                while cursor<points.len()&&points[cursor][..3]==[field,owner,token] {cursor+=1;}
                rows.push((owner,token,start..cursor));
            }
            let n=rows.len();let selected_points=cursor-first_point;
            let owners=int(rows.iter().map(|&(owner,_,_)|owner as i32).collect(),[n],&device);
            let sources=int(rows.iter().map(|&(owner,token,_)|((owner/queries)*source_width+token) as i32).collect(),[n],&device);
            let query=self.byte_queries[field].clone().reshape([batch*queries,h]).select(0,owners);
            let logits=crate::pointer::conditional_byte_logits_selected(query,&self.context,sources);
            let weights=rows.iter().flat_map(|&(owner,token,_)|self.byte_evidence[owner][field].log_weights(token,classes)).collect();
            let weighted=log_softmax(log_softmax(logits,1)+float(weights,[n,classes],&device),1);
            let mut offsets=Vec::with_capacity(selected_points);
            for (row,(_,_,range)) in rows.iter().enumerate() {
                for point in &points[range.clone()] {assert!(point[3]<classes);offsets.push((row*classes+point[3]) as i32);}
            }
            values.push(weighted.reshape([n*classes]).select(0,int(offsets,[selected_points],&device)));
        }
        Tensor::cat(values,0)
    }

    fn raw_log_factors(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<1> {
        use burn::tensor::IndexingUpdateOp;
        let count=gold.query.dims()[0];let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();
        assert_eq!(byte_alternatives.len(),count,"byte aliases align canonical token alternatives");
        if count==0{return Tensor::zeros([0],&device);}
        // These are detached host identities already held by JointGoldEvents.
        // Filter exact supplied aliases BEFORE projection/dedup of unknown bytes.
        let mut inactive=vec![false;count];let mut alias_events=Vec::new();
        let mut references=Vec::<[usize;5]>::new();
        let mut role_sources:[Vec<i32>;2]=std::array::from_fn(|_|Vec::new());
        let mut role_groups:[Vec<i32>;2]=std::array::from_fn(|_|Vec::new());
        for (event,alternatives) in byte_alternatives.iter().enumerate() {
            let group=gold.alternative_groups()[event] as usize;
            let known=&gold.known_fields()[group*5+1..group*5+5];
            if !known.iter().any(|&value|value){inactive[event]=true;continue;} // EMPTY/R-only union.
            let owner=gold.queries()[event] as usize;let row=owner/queries;let query=owner%queries;
            assert!(owner<batch*queries&&!alternatives.is_empty(),"raw event needs coherent byte alternatives");
            let tokens:[usize;4]=std::array::from_fn(|field|gold.coordinates()[event*5+field+1] as usize);
            let inventory=self.supplied_spans.as_ref().map(|supplied|{
                let document=self.context.slot_documents[row][query].expect("event in source document");
                &supplied.spans[row][document]
            });
            if let (Some(supplied),Some(inventory))=(&self.supplied_spans,inventory) {
                for role in 0..2 {
                    let width=supplied.role_log_factors[role].dims()[2];
                    for (index,span) in inventory.iter().enumerate() {
                        if span[0]==tokens[role*2]&&span[1]==tokens[role*2+1] {
                            role_sources[role].push((owner*width+index) as i32);
                            role_groups[role].push((event*2+role) as i32);
                        }
                    }
                }
            }
            let mut distinct=std::collections::BTreeSet::new();
            for &bytes in alternatives {
                if inventory.is_some_and(|inventory|(0..2).any(|role|!inventory.contains(
                    &[tokens[role*2],tokens[role*2+1],bytes[role*2],bytes[role*2+1]]))){continue;}
                let projected:[usize;4]=std::array::from_fn(|field|if known[field]{bytes[field]}else{0});
                if !distinct.insert(projected){continue;}
                let alias=alias_events.len();alias_events.push(event as i32);
                for field in 0..4 {if known[field]{references.push([field,owner,tokens[field],bytes[field],alias]);}}
            }
        }
        // Sort once to share every requested distribution and byte point across
        // matching candidates/aliases. No [source,byte,K] Cartesian expansion.
        references.sort_unstable();
        let mut points=Vec::<[usize;4]>::new();
        let mut point_indices=Vec::with_capacity(references.len());let mut alias_indices=Vec::with_capacity(references.len());
        for reference in &references {
            let point=[reference[0],reference[1],reference[2],reference[3]];
            if points.last()!=Some(&point){points.push(point);}
            point_indices.push((points.len()-1) as i32);alias_indices.push(reference[4] as i32);
        }
        drop(references);
        let logsum_segments=|scores:Tensor<1>,groups:Vec<i32>,segments:usize|->Tensor<1>{
            if groups.is_empty(){return Tensor::full([segments],f32::NEG_INFINITY,&device);}
            let n=groups.len();let groups=int(groups,[n],&device);
            let maximum=Tensor::<1>::full([segments],f32::NEG_INFINITY,&device)
                .select_assign(0,groups.clone(),scores.clone().detach(),IndexingUpdateOp::Max);
            let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
            let center=maximum.mask_fill(absent.clone(),0.0);
            let shifted=scores-center.clone().select(0,groups.clone());
            let total=Tensor::<1>::zeros([segments],&device).select_assign(0,groups,shifted.exp(),IndexingUpdateOp::Add);
            // One is solely an undefined-group arithmetic guard, not added
            // probability mass. Empty groups are restored to exact -infinity.
            (total.mask_fill(absent.clone(),1.0).log()+center).mask_fill(absent,f32::NEG_INFINITY)
        };
        let aliases=alias_events.len();let reference_count=point_indices.len();
        let alias_scores=if reference_count==0{Tensor::zeros([aliases],&device)}else{
            let point_scores=self.raw_byte_point_log_probs(&points)
                .select(0,int(point_indices,[reference_count],&device));
            Tensor::<1>::zeros([aliases],&device).select_assign(0,int(alias_indices,[reference_count],&device),point_scores,IndexingUpdateOp::Add)
        };
        let numerator=logsum_segments(alias_scores,alias_events,count);
        let (denominator,missing)=if let Some(supplied)=&self.supplied_spans {
            let mut scores=Vec::new();let mut groups=Vec::new();
            for role in 0..2 {
                let indices=std::mem::take(&mut role_sources[role]);let n=indices.len();
                if n==0{continue;}
                scores.push(supplied.role_log_factors[role].clone().reshape([batch*queries*supplied.role_log_factors[role].dims()[2]])
                    .select(0,int(indices,[n],&device)));
                groups.append(&mut role_groups[role]);
            }
            let scores=if scores.is_empty(){Tensor::zeros([0],&device)}else{Tensor::cat(scores,0)};
            let roles=logsum_segments(scores,groups,count*2).reshape([count,2]);
            let absent=roles.clone().equal_elem(f32::NEG_INFINITY);
            let missing=absent.clone().float().sum_dim(1).greater_elem(0.0).reshape([count]);
            (roles.mask_fill(absent,0.0).sum_dim(1).reshape([count]),missing)
        }else{(Tensor::zeros([count],&device),boolean(vec![false;count],[count],&device))};
        let absent=numerator.clone().equal_elem(f32::NEG_INFINITY).bool_or(missing);
        (numerator.mask_fill(absent.clone(),0.0)-denominator.mask_fill(absent.clone(),0.0))
            .mask_fill(absent,f32::NEG_INFINITY).mask_fill(boolean(inactive,[count],&device),0.0)
    }
    pub fn raw_event_nll(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<1> {
        self.circuit.prepared(&self.supplied).event_nll_with_log_factors(gold,&self.raw_log_factors(gold,byte_alternatives))
    }
    pub fn document_raw_event_nll(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<2> {
        self.circuit.joint_event_nll_with_log_factors(gold,&self.supplied,&self.raw_log_factors(gold,byte_alternatives))
    }
}

fn stable_logsumexp<const D:usize>(values:Tensor<D>,axis:usize)->Tensor<D> {
    let maximum=values.clone().detach().max_dim(axis);
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let maximum=maximum.mask_fill(absent.clone(),0.0);
    ((values-maximum.clone()).exp().sum_dim(axis).log()+maximum).mask_fill(absent,f32::NEG_INFINITY)
}


impl TripletDenoiser {
    /// One batched shared-root draw, then conditional legal bytes. No gold enters this method.
    pub fn advance(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,seed:u64,round_index:usize)->Result<RoundFeedback,String> {
        let [batch,queries,_]=round.hidden.dims();let device=round.hidden.device();
        if state.round!=round_index{return Err("feedback round identity mismatch".into());}
        let documents=state.document_keys.iter().map(Vec::len).max().unwrap_or(0);
        let mut roots=vec![0.5f32;batch*documents];let mut uniforms=vec![0.5f32;batch*queries*5];
        let logical_ids=&state.logical_ids;
        for row in 0..batch {
            for document in 0..state.document_keys[row].len(){roots[row*documents+document]=indexed_uniform(seed,state.document_keys[row][document],round_index,0,0,0) as f32;}
            for q in 0..queries {if let Some(document)=context.slot_documents[row][q] {
                let logical=logical_ids[row*queries+q];
                for field in 0..5 {uniforms[(row*queries+q)*5+field]=indexed_uniform(seed,state.document_keys[row][document],round_index,logical,0,field+1) as f32;}
            }}
        }
        let detached=round.circuit.detach();
        let draws=detached.prepared(&round.supplied).sample_stratified(&float(roots,[batch,documents],&device),&float(uniforms,[batch,queries,5],&device),TRIPLET_DRAWS);
        let (relation,endpoint)=detached.prepared(&round.supplied).conditional_log_marginals(false);
        for (field,logs) in std::iter::once(relation).chain(endpoint).enumerate() {
            let probability=logs.clone().exp();
            let entropy=(probability.clone()*logs.mask_fill(probability.equal_elem(0.0),0.0)).sum_dim(2).neg().reshape([batch*queries])
                .to_data().try_to_vec::<f32>().map_err(|e|format!("{e:?}"))?;
            for (owner,value) in entropy.into_iter().enumerate(){state.field_entropy[owner][field]=value as f64;}
        }
        let coordinates=draws.values.to_data().try_to_vec_as::<i32>().map_err(|e|format!("{e:?}"))?;
        let valid=draws.valid.to_data().try_to_vec::<bool>().map_err(|e|format!("{e:?}"))?;
        let supplied_indices=draws.supplied_span_indices.as_ref().map(|indices|indices.to_data().try_to_vec_as::<i32>().map_err(|e|format!("{e:?}"))).transpose()?;
        let sampled_bytes=round.sample_bytes(&coordinates,&valid,state,seed,round_index,&logical_ids)?;
        let mut candidates=vec![Vec::<TripletCandidate>::new();batch*queries];
        let mut chosen=vec![None;batch*queries];let mut report=RoundFeedback::default();
        for owner in 0..batch*queries {let row=owner/queries;let q=owner%queries;
            let Some(document)=context.slot_documents[row][q] else{continue};
            for sample in 0..TRIPLET_DRAWS {
                report.total_draws+=1;
                if !valid[owner*TRIPLET_DRAWS+sample] {report.invalid_draws+=1;continue;}
                let offset=(owner*TRIPLET_DRAWS+sample)*5;
                let relation=coordinates[offset] as usize;
                let tokens:[usize;4]=std::array::from_fn(|field|coordinates[offset+field+1] as usize);
                let mut bytes=[0usize;4];
                if relation!=state.no_relation {
                    if let (Some(supplied),Some(indices))=(&round.supplied_spans,&supplied_indices) {
                        for role in 0..2 {
                            let index=indices[(owner*TRIPLET_DRAWS+sample)*2+role];
                            if index<0{return Err("positive supplied draw has no exact span identity".into());}
                            let span=supplied.spans[row][document][index as usize];
                            bytes[role*2]=span[2];bytes[role*2+1]=span[3];
                        }
                    } else {bytes=sampled_bytes[owner*TRIPLET_DRAWS+sample];}
                }
                let value=if relation==state.no_relation {Some(TripletValue::Empty)}else {
                    let endpoint=|field:usize|PointerEndpoint{token:tokens[field],byte_offset:bytes[field]};
                    context.coherent_span(row,q,endpoint(0),endpoint(1)).zip(context.coherent_span(row,q,endpoint(2),endpoint(3)))
                        .map(|(s,o)|TripletValue::Fact{subject:RawSpan{start:s.0,end:s.1},relation,object:RawSpan{start:o.0,end:o.1}})
                };
                let Some(value)=value else{report.invalid_draws+=1;continue};
                let (tokens,bytes)=match value {
                    TripletValue::Empty=>([0;4],[0;4]),
                    TripletValue::Fact{subject,object,..}=>{
                        let s=context.span_endpoints(row,document,subject.start,subject.end)[0];
                        let o=context.span_endpoints(row,document,object.start,object.end)[0];
                        ([s[0].token,s[1].token,o[0].token,o[1].token],[s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset])
                    }
                };
                let candidate=TripletCandidate{value,tokens,byte_offsets:bytes,probability:0.0};
                if sample==0 {chosen[owner]=Some(candidate.clone());}
                candidates[owner].push(candidate);
            }
        }
        // Events are scored in original slot coordinates. The root implementation shares local transitions.
        let mut owners=Vec::new();let mut values=Vec::new();let mut groups=Vec::new();let mut known=Vec::new();let mut aliases=Vec::new();let mut mapping=Vec::new();
        for (owner,list) in candidates.iter_mut().enumerate() {
            list.sort_by(|a,b|a.value.cmp(&b.value).then(a.tokens.cmp(&b.tokens)).then(a.byte_offsets.cmp(&b.byte_offsets)));
            list.dedup_by(|a,b|a.value==b.value);
            for (index,candidate) in list.iter().enumerate(){
                let group=mapping.len();mapping.push((owner,index));
                let relation=match candidate.value {TripletValue::Empty=>state.no_relation,TripletValue::Fact{relation,..}=>relation};
                known.extend([true,relation!=state.no_relation,relation!=state.no_relation,relation!=state.no_relation,relation!=state.no_relation]);
                let mut addressed=std::collections::BTreeMap::<[i64;5],std::collections::BTreeSet<[usize;4]>>::new();
                match candidate.value {
                    TripletValue::Empty=>{addressed.insert([relation as i64,0,0,0,0],Default::default());}
                    TripletValue::Fact{subject,object,..}=>{
                        let row=owner/queries;let document=context.slot_documents[row][owner%queries].unwrap();
                        for s in context.span_endpoints(row,document,subject.start,subject.end) {
                            for o in context.span_endpoints(row,document,object.start,object.end) {
                                addressed.entry([relation as i64,s[0].token as i64,s[1].token as i64,o[0].token as i64,o[1].token as i64]).or_default()
                                    .insert([s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset]);
                            }
                        }
                    }
                }
                for (tokens,bytes) in addressed {
                    owners.push(owner as i64);groups.push(group as i64);values.extend(tokens);aliases.push(bytes.into_iter().collect());
                }
            }
        }
        if !mapping.is_empty(){
            let gold=JointGoldEvents::from_host(owners,values,groups,known,mapping.len(),&device);
            let nll=round.raw_event_nll(&gold,&aliases).inner().to_data().try_to_vec::<f32>().map_err(|e|format!("{e:?}"))?;
            for ((owner,index),nll) in mapping.into_iter().zip(nll){candidates[owner][index].probability=(-(nll as f64)).exp();}
        }
        for (owner,item) in chosen.iter_mut().enumerate(){if let Some(candidate)=item {if let Some(scored)=candidates[owner].iter().find(|x|x.value==candidate.value&&x.tokens==candidate.tokens&&x.byte_offsets==candidate.byte_offsets){candidate.probability=scored.probability;}}}
        state.chosen=chosen;
        state.feedback=candidates.iter().map(|list|TripletFeedback::from_candidates(list,TRIPLET_FEEDBACK)).collect::<Result<_,_>>()?;
        state.round+=1;
        if state.round<TRIPLET_ROUNDS {
            let energies=round.remask_energy.clone().inner().to_data().try_to_vec::<f32>().map_err(|e|format!("{e:?}"))?;
            state.hard_visible.fill(false);
            for row in 0..batch {for document in 0..state.document_keys[row].len() {
                let mut owners:Vec<_>=(0..queries).filter(|&q|context.slot_documents[row][q]==Some(document)).map(|q|row*queries+q).collect();
                owners.sort_unstable_by_key(|&owner|state.logical_ids[owner]);
                let count=remask_count(owners.len(),state.round,TRIPLET_ROUNDS)?;
                let costs:Vec<_>=owners.iter().map(|&owner|energies[owner] as f64).collect();
                let dp=UnaryRemask::new(&costs,count)?;
                let variates:Vec<_>=owners.iter().map(|&owner|indexed_uniform(seed,state.document_keys[row][document],state.round,state.logical_ids[owner],0,21) as f64).collect();
                let selected=dp.sample(&(0..owners.len()).collect::<Vec<_>>(),indexed_uniform(seed,state.document_keys[row][document],state.round,0,0,20) as f64,&variates,0.1)?;
                for (index,&owner) in owners.iter().enumerate(){state.hard_visible[owner]=!selected.slots.contains(&index);}
            }}
        }
        Ok(report)
    }
}

impl TripletDenoiser {
    /// Public evidence is conditioned on the selected exact tuple without a second tuple pass.
    pub fn evidence_for_candidates(&self,cache:&TripletSourceCache,context:&SourcePointerContext,round:&TripletRound,
        candidates:&[Option<TripletCandidate>],no_relation:usize)->(Tensor<3>,Tensor<3>) {
        let [batch,queries,h]=round.hidden.dims();assert_eq!(candidates.len(),batch*queries);
        use burn::tensor::IndexingUpdateOp;
        let device=round.hidden.device();
        let records:Vec<_>=candidates.iter().enumerate().filter_map(|(owner,candidate)|candidate.as_ref()
            .filter(|_|context.slot_documents[owner/queries][owner%queries].is_some()).map(|candidate|(owner,*candidate))).collect();
        let mut tuple=Tensor::zeros([batch*queries,h],&device);
        for tile in records.chunks(512) {let n=tile.len();
            tuple=tuple.select_assign(0,int(tile.iter().map(|(owner,_)|*owner as i32).collect(),[n],&device),
                self.tuple_embeddings(cache,context,&round.hidden,tile,no_relation),IndexingUpdateOp::Assign);
        }
        let feature=round.hidden.clone()+self.tuple_output.forward(tuple).reshape([batch,queries,h]);
        let outside=context.outside.clone().slice([0..batch,0..queries,0..context.none]);
        let start=(mixed_matmul(project(&self.evidence_start_query,feature.clone(),self.mixed),cache.evidence_start_keys.clone().swap_dims(1,2),self.mixed)/(h as f64).sqrt()).mask_fill(outside.clone(),f32::NEG_INFINITY);
        let end=(mixed_matmul(project(&self.evidence_end_query,feature,self.mixed),cache.evidence_end_keys.clone().swap_dims(1,2),self.mixed)/(h as f64).sqrt()).mask_fill(outside,f32::NEG_INFINITY);
        (start,end)
    }
}

#[cfg(test)]
#[path = "triplet_head_tests.rs"]
mod tests;
