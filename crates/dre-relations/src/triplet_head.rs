//! Whole-source, whole-triplet recurrent denoising. Discrete feedback is detached host state.
use std::sync::{Arc,OnceLock};
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu,log_softmax};
use dre_core::{BatchLayout,Precision,project};
use crate::read::mixed_matmul;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::joint_circuit::{CircuitEvidence, CircuitSamples, JointCircuit, JointCircuitConfig, JointGoldEvents, PreparedSharedRoot, RelationDomains, SharedRootCircuit, SuppliedSpans};
use crate::plan::{SlotPlan, SlotTensors, float, int, boolean};
use crate::pointer::{PointerEndpoint, PointerHead, SourcePointerContext, position_features};
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};
use crate::triplet::{TripletCandidate,TripletValue,RawSpan,ContinuousSlotEvidence,FieldCenter,CONTINUOUS_FIELDS,indexed_uniform,probability_with_roundoff};
#[path = "terminal_decode.rs"]
mod terminal_decode;

pub const TRIPLET_ROUNDS: usize = 10;
pub const TRIPLET_DRAWS: usize = 16;
pub const DOCUMENT_STATES: usize = 16;
/// Fixed signed log-likelihood bounds: exploration must not become exclusion.
pub const EVIDENCE_POSITIVE_CAP: f64 = 9.0;
pub const EVIDENCE_NEGATIVE_CAP: f64 = 3.0;

#[derive(Module, Debug)]
pub struct EvidenceStrength {
    pub input: Linear,
    pub output: Linear,
}
impl EvidenceStrength {
    fn new(hidden: usize, device: &Device) -> Self {
        Self { input: LinearConfig::new(hidden + 8, 32).init(device),
            output: LinearConfig::new(32, 1).with_initializer(Initializer::Zeros).init(device) }
    }
    fn forward(&self, hidden: Tensor<3>, metadata: Tensor<3>) -> Tensor<3> {
        let [batch,queries,h]=hidden.dims();let [owners,fields,_]=metadata.dims();
        debug_assert_eq!(owners,batch*queries);
        let weight=self.input.weight.val();
        // Project the slot hidden once per family, not once per endpoint field.
        let mut base=hidden.reshape([owners,h]).matmul(weight.clone().slice([0..h,0..32]));
        if let Some(bias)=&self.input.bias{base=base+bias.val().reshape([1,32]);}
        let features=metadata.reshape([owners*fields,8])
            .matmul(weight.slice([h..h+8,0..32])).reshape([owners,fields,32]);
        let features=silu(base.reshape([owners,1,32])+features).reshape([owners*fields,32]);
        let z=self.output.forward(features);
        // Shifted softsign: (-3,9), exactly zero at z=0, continuous derivative.
        let shifted=z-1.0;
        let radius=(EVIDENCE_POSITIVE_CAP+EVIDENCE_NEGATIVE_CAP)*0.5;
        let midpoint=(EVIDENCE_POSITIVE_CAP-EVIDENCE_NEGATIVE_CAP)*0.5;
        (shifted.clone() / (shifted.abs() + 1.0) * radius + midpoint).reshape([batch,queries,fields])
    }
}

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
            scoring_output:LinearConfig::new(h,1).with_initializer(Initializer::Zeros).init(device),
            evidence_output:LinearConfig::new(h,h).with_initializer(Initializer::Zeros).init(device),
            field_gates:Initializer::Zeros.init([CONTINUOUS_FIELDS],device),
            chosen_gate:Initializer::Constant{value:1.0}.init([1],device),
            feedback_context_input:LinearConfig::new(h+40,32).init(device),
            feedback_context_output:LinearConfig::new(32,10).with_initializer(Initializer::Zeros).init(device),
            relation_strength:EvidenceStrength::new(h,device),
            token_strength:EvidenceStrength::new(h,device),
            byte_strength:EvidenceStrength::new(h,device),
            root_input:LinearConfig::new(2*h+DOCUMENT_STATES,h).init(device),
            root_output:LinearConfig::new(h,self.circuit_states).with_initializer(Initializer::Zeros).init(device),
            root_prior:LinearConfig::new(h,DOCUMENT_STATES).with_initializer(Initializer::Zeros).init(device),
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
    pub span_input:Linear,pub tuple_input:Linear,pub tuple_output:Linear,pub evidence_output:Linear,pub scoring_output:Linear,
    pub root_input:Linear,pub root_output:Linear,pub root_prior:Linear,
    pub field_gates:Param<Tensor<1>>,pub chosen_gate:Param<Tensor<1>>,
    pub feedback_context_input:Linear,pub feedback_context_output:Linear,
    pub relation_strength:EvidenceStrength,pub token_strength:EvidenceStrength,pub byte_strength:EvidenceStrength,
    hidden:usize,labels:usize,states:usize,slot_chunk:usize,mixed:bool,
}

#[derive(Debug,Clone)]
pub struct TripletSourceCache {
    pub early_bank:SourceBank,pub final_bank:SourceBank,
    pub document_values:Tensor<2>,pub document_offsets:Vec<usize>,pub evidence_start_keys:Tensor<3>,pub evidence_end_keys:Tensor<3>,
    pub token_priors:Option<[Tensor<2>;4]>,
    pub span_prior:Option<(crate::span_prior::SpanPrior,crate::span_prior::SpanPriorCache)>,
}
#[derive(Debug,Clone)]
pub struct TripletEpisode {
    pub chosen:Vec<Option<TripletCandidate>>,
    /// Inference proposal history, deduplicated by raw tuple identity per owner.
    /// Alternatives have no circuit probability until selected for feedback/export.
    /// Gold supervision is passed to the scorer separately and never inserted here.
    pub candidates:Vec<Vec<TripletCandidate>>,
    pub continuous:Vec<ContinuousSlotEvidence>,
    /// Exact previous weighted probabilities, detached before persistence.
    pub previous_marginals:Option<([Tensor<3>;5],Tensor<4>)>,
    pub previous_hidden:Option<Tensor<3>>,
    pub field_maximum:Vec<[f64;CONTINUOUS_FIELDS]>,
    pub root_summary:Vec<[f64;2]>,
    pub round:usize,
    pub no_relation:usize,
    pub document_keys:Vec<Vec<u64>>,
    pub logical_ids:Vec<usize>,
    pub field_entropy:Vec<[f64;CONTINUOUS_FIELDS]>,
    relation_gold:Vec<Option<(usize,f32)>>,
    slot_documents:Vec<Option<usize>>,queries:usize,
}
#[derive(Debug,Clone,Default)]
pub struct RoundFeedback{pub invalid_draws:usize,pub total_draws:usize,pub probability_clamps:usize}

impl TripletEpisode{
    fn retain_candidate(&mut self,owner:usize,mut candidate:TripletCandidate){
        candidate.probability=None;
        let pool=&mut self.candidates[owner];
        match pool.binary_search_by_key(&candidate.value,|entry|entry.value){
            Ok(index)=>pool[index]=candidate,
            Err(index)=>pool.insert(index,candidate),
        }
    }
    /// Explicit training-only R evidence. Unknown/unselected owners are None; endpoints stay own draws.
    pub fn set_relation_gold(&mut self,labels:&[Option<usize>],seed:u64)->Result<(),String>{
        if labels.len()!=self.chosen.len(){return Err("gold relation owner shape mismatch".into());}
        for (owner,&label) in labels.iter().enumerate(){
            self.relation_gold[owner]=match (label,self.slot_documents[owner]){
                (Some(label),Some(document))=>{
                    let u=indexed_uniform(seed,self.document_keys[owner/self.queries][document],self.round,self.logical_ids[owner],0,30);
                    Some((label,if u<0.25{0.0}else{(u-0.25)/0.75}))
                }
                _=>None,
            };
        }
        Ok(())
    }
    fn persist_marginals(&mut self,round:&TripletRound,relation:Tensor<3>,positive:[Tensor<3>;4],bytes:Tensor<4>,root_log:Tensor<3>,chosen:Vec<Option<TripletCandidate>>)->Result<(),String>{
        let [batch,queries,_]=round.hidden.dims();let classes=round.context.byte_classes;
        let absent=relation.clone().slice([0..batch,0..queries,self.no_relation..self.no_relation+1]);
        let mut entropy=Vec::with_capacity(CONTINUOUS_FIELDS);let mut maximum=Vec::with_capacity(CONTINUOUS_FIELDS);
        for field in 0..CONTINUOUS_FIELDS{
            let probability=if field==0{relation.clone()}else if field<5{positive[field-1].clone()}else{
                bytes.clone().slice([0..batch,0..queries,field-5..field-4,0..classes]).reshape([batch,queries,classes])
            };
            let logs=probability.clone().mask_fill(probability.clone().equal_elem(0.0),1.0).log();
            let mut uncertainty=(probability.clone()*logs).sum_dim(2).neg();let mut maxima=probability.max_dim(2);
            if field!=0{
                uncertainty=uncertainty-absent.clone()*absent.clone().mask_fill(absent.clone().equal_elem(0.0),1.0).log();
                maxima=maxima.clone().mask_where(absent.clone().greater(maxima),absent.clone());
            }
            entropy.push(uncertainty);maximum.push(maxima);
        }
        let documents=root_log.dims()[1];let root_probability=root_log.clone().exp();
        let root_entropy=(root_probability.clone()*root_log.mask_fill(root_probability.clone().equal_elem(0.0),0.0)).sum_dim(2).neg();
        let field_count=batch*queries*CONTINUOUS_FIELDS*2;
        let root_count=batch*documents*2;
        let packed=Tensor::cat(vec![Tensor::cat(vec![Tensor::cat(entropy,2),Tensor::cat(maximum,2)],2).reshape([field_count]),
            Tensor::cat(vec![root_entropy,root_probability.max_dim(2)],2).reshape([root_count])],0);
        let statistics=dre_core::profile::host_readback("triplet_feedback_statistics",||
            packed.to_data().try_to_vec::<f32>()).map_err(|e|format!("{e:?}"))?;
        for owner in 0..batch*queries{
            for field in 0..CONTINUOUS_FIELDS{
                self.field_entropy[owner][field]=statistics[owner*CONTINUOUS_FIELDS*2+field] as f64;
                self.field_maximum[owner][field]=statistics[owner*CONTINUOUS_FIELDS*2+CONTINUOUS_FIELDS+field] as f64;
            }
            if let Some(document)=self.slot_documents[owner]{
                let index=field_count+((owner/queries)*documents+document)*2;
                self.root_summary[owner]=[statistics[index] as f64,statistics[index+1] as f64];
            }
            self.continuous[owner].observe(chosen[owner].as_ref(),self.no_relation);
        }
        let training=round.hidden.device().is_autodiff();
        let store=|tensor:Tensor<3>|if training{tensor.autodiff().detach()}else{tensor};
        self.previous_marginals=Some(([store(relation),store(positive[0].clone()),store(positive[1].clone()),store(positive[2].clone()),store(positive[3].clone())],
            if training{bytes.autodiff().detach()}else{bytes}));
        self.previous_hidden=Some(round.hidden.clone().detach());self.chosen=chosen;self.round+=1;Ok(())
    }
}

#[derive(Debug,Clone,Default)]
struct ByteEvidence{centers:std::collections::BTreeMap<usize,std::collections::BTreeSet<usize>>}
#[derive(Debug)]
pub struct TripletRound {
    pub circuit:SharedRootCircuit,pub supplied:CircuitEvidence,
    pub hidden:Tensor<3>,pub relation_logits:Tensor<3>,pub token_logits:[Tensor<3>;4],pub byte_queries:[Tensor<3>;4],
    pub feedback_strengths:Tensor<3>,
    pub field_gates:Tensor<3>,pub chosen_gate:Tensor<3>,
    context:SourcePointerContext,byte_evidence:Vec<[ByteEvidence;4]>,
    supplied_spans:Option<SuppliedSpans>,
    no_relation:usize,
    /// Detached circuit weighted only by the model's own draws. Present when gold relation
    /// exposure changed `circuit`; draws, persisted history and decisions never see gold.
    own_circuit:Option<SharedRootCircuit>,
    prepared:OnceLock<Arc<PreparedSharedRoot>>,
    decisions:OnceLock<Arc<PreparedSharedRoot>>,
}

impl Clone for TripletRound{
    fn clone(&self)->Self{
        // A clone may be used for a circuit intervention before its first loss.
        // Never carry the original round's prepared messages into that clone.
        Self{circuit:self.circuit.clone(),supplied:self.supplied.clone(),hidden:self.hidden.clone(),
            relation_logits:self.relation_logits.clone(),token_logits:self.token_logits.clone(),byte_queries:self.byte_queries.clone(),
            feedback_strengths:self.feedback_strengths.clone(),
            field_gates:self.field_gates.clone(),chosen_gate:self.chosen_gate.clone(),context:self.context.clone(),
            byte_evidence:self.byte_evidence.clone(),supplied_spans:self.supplied_spans.clone(),no_relation:self.no_relation,
            own_circuit:self.own_circuit.clone(),
            prepared:OnceLock::new(),decisions:OnceLock::new()}
    }
}

impl TripletDenoiser {
    pub fn labels(&self)->usize {self.labels}
    fn strengths_for_state(&self,hidden:Tensor<3>,state:&TripletEpisode,log_domains:Tensor<3>)->Tensor<3>{
        let [batch,queries,_]=hidden.dims();let device=hidden.device();
        let mut strengths=Vec::with_capacity(3);
        for (range,network) in [(0..1,&self.relation_strength),(1..5,&self.token_strength),(5..9,&self.byte_strength)]{
            let fields=range.len();
            let mut metadata=Vec::with_capacity(batch*queries*fields*7);
            let mut enabled=Vec::with_capacity(batch*queries*fields);
            for owner in 0..batch*queries {for field in range.clone() {
                let evidence=&state.continuous[owner];
                metadata.extend([evidence.repeats[field] as f32,state.round as f32,
                    state.field_maximum[owner][field] as f32,state.field_entropy[owner][field] as f32,
                    state.chosen[owner].map_or(0.0,|chosen|chosen.probability.expect("feedback candidate has evaluated probability") as f32),
                    state.root_summary[owner][0] as f32,state.root_summary[owner][1] as f32]);
                // Gold exposure levels belong only to supervised relation weights,
                // never to the strength used for the model's own draws.
                let active=evidence.centers[field].is_some()||(field==0&&state.relation_gold[owner].is_some());
                enabled.push((!evidence.exact_known[field]&&active) as u8 as f32);
            }}
            let metadata=Tensor::cat(vec![float(metadata,[batch*queries,fields,7],&device),
                log_domains.clone().slice([0..batch,0..queries,range]).reshape([batch*queries,fields,1])],2);
            strengths.push(network.forward(hidden.clone(),metadata)
                *float(enabled,[batch,queries,fields],&device));
        }
        Tensor::cat(strengths,2)
    }
    fn feedback_context(&self,hidden:Tensor<3>,state:&TripletEpisode,log_domains:Tensor<3>)->Tensor<3>{
        let [batch,queries,_]=hidden.dims();let device=hidden.device();
        let mut metadata=Vec::with_capacity(batch*queries*31);
        for owner in 0..batch*queries{
            metadata.extend(state.continuous[owner].repeats.iter().map(|&count|count.min(3) as f32/3.0));
            metadata.extend(state.field_maximum[owner].iter().map(|&x|x as f32));
            metadata.extend(state.field_entropy[owner].iter().map(|&x|x as f32));
            metadata.push(state.round as f32/(TRIPLET_ROUNDS-1) as f32);
            metadata.push(state.chosen[owner].map_or(0.0,|chosen|chosen.probability.expect("feedback candidate has evaluated probability") as f32));
            metadata.extend(state.root_summary[owner].map(|x|x as f32));
        }
        self.feedback_context_output.forward(silu(self.feedback_context_input.forward(
            Tensor::cat(vec![hidden,float(metadata,[batch,queries,31],&device),log_domains],2))))
    }
    fn feedback_log_domains(&self,state:&TripletEpisode,context:&SourcePointerContext,domains:&RelationDomains)->Tensor<3>{
        let batch=context.slot_documents.len();let queries=state.queries;let device=context.values.device();
        let document_byte_max:Vec<Vec<f32>>=(0..batch).map(|row|(0..context.document_ranges[row].len()).map(|document|{
            context.token_offsets[row].iter().filter_map(Option::as_ref).filter(|token|token.document==document)
                .map(|token|token.valid_offsets.len().saturating_sub(1).max(1)).max().unwrap_or(1) as f32
        }).collect()).collect();
        let mut values=Vec::with_capacity(batch*queries*CONTINUOUS_FIELDS);
        for row in 0..batch{for query in 0..queries{
            let Some(document)=context.slot_documents[row][query]else{values.extend([0.0;CONTINUOUS_FIELDS]);continue};
            let (first,last)=context.document_ranges[row][document];
            values.push((domains.labels(row,query).len().saturating_sub(1).max(1) as f32).ln());
            values.extend([(last-first+1) as f32;4].map(f32::ln));
            for field in 0..4{
                let points=match state.continuous[row*queries+query].centers[field+5]{
                    Some(FieldCenter::Boundary(raw))=>context.endpoints(row,document,raw),_=>Vec::new(),
                };
                let value=if points.is_empty(){document_byte_max[row][document].ln()}else{
                    points.iter().map(|point|(context.token_offsets[row][point.token].as_ref().unwrap().valid_offsets.len().saturating_sub(1).max(1) as f32).ln()).sum::<f32>()/points.len() as f32
                };
                values.push(value);
            }
        }}
        float(values,[batch,queries,CONTINUOUS_FIELDS],&device)
    }
    pub fn prepare(&self,h_early:Tensor<3>,h_final:Tensor<3>,layout:&BatchLayout)->TripletSourceCache {
        let _phase=dre_core::profile::phase("denoiser.prepare",||h_final.device());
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
        TripletEpisode{chosen:vec![None;count],continuous:vec![ContinuousSlotEvidence::default();count],round:0,no_relation,
            candidates:(0..count).map(|owner|if plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).is_some(){
                vec![TripletCandidate {value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:None}]
            }else{Vec::new()}).collect(),
            document_keys:(0..plan.batch()).map(|row|(0..plan.documents_in_row(row)).map(|document|document as u64).collect()).collect(),
            logical_ids:(0..count).map(|owner|plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).map_or(0,|slot|slot.logical_id)).collect(),
            field_entropy:vec![[0.0;CONTINUOUS_FIELDS];count],field_maximum:vec![[0.0;CONTINUOUS_FIELDS];count],root_summary:vec![[0.0;2];count],
            previous_marginals:None,previous_hidden:None,relation_gold:vec![None;count],
            slot_documents:(0..count).map(|owner|plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).map(|slot|slot.document)).collect(),queries:plan.slots_per_row()}
    }
    /// Real tokens use owning-document coordinates; NONE is the fixed coordinate 1.
    fn token_coordinates<const N:usize>(context:&SourcePointerContext,row:usize,query:usize,tokens:[usize;N])->[f32;N]{
        let range=context.slot_documents[row][query].map(|document|context.document_ranges[row][document]);
        tokens.map(|token|if token==context.none{1.0}else{
            let (first,last)=range.expect("real token belongs to a source document");
            (token-first) as f32/(last-first+1) as f32
        })
    }
    /// Features are source-grounded and evaluated only for requested spans; no span Cartesian grid.
    pub fn span_representations(&self,cache:&TripletSourceCache,context:&SourcePointerContext,spans:&[[usize;6]])->Tensor<2> {
        let h=self.hidden;let device=context.values.device();
        let _phase=dre_core::profile::phase("denoiser.spans",||device.clone());
        if spans.is_empty(){return Tensor::zeros([0,h],&device);}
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
        let count=spans.len();let width=context.none+1;
        let indices=|end:bool|int(spans.iter().map(|span|(span[0]*width+span[if end{3}else{2}]) as i32).collect(),[count],&device);
        let values=context.values.clone().reshape([context.values.dims()[0]*width,h]);
        let a=values.clone().select(0,indices(false));let b=values.select(0,indices(true));
        let interior=shared.unwrap_or_else(||{
            let mut pooled=Vec::with_capacity(count);
            for &[row,_,start,end,_,_] in spans{
                let lo=start.min(end);let hi=start.max(end).min(context.none);
                pooled.push(if lo<context.none{context.h_final.clone().slice([row..row+1,lo..hi+1]).mean_dim(1).reshape([1,h])}
                    else{Tensor::zeros([1,h],&device)});
            }
            Tensor::cat(pooled,0)
        });
        let mut geometry=Vec::with_capacity(count*8);
        for &[row,query,start,end,start_byte,end_byte] in spans{
            let [start_position,end_position]=Self::token_coordinates(context,row,query,[start,end]);
            geometry.extend([end_position-start_position,start_byte as f32,end_byte as f32,
                end_byte as f32-start_byte as f32,start_position,end_position,(start==end) as u8 as f32,1.0]);
        }
        silu(self.span_input.forward(Tensor::cat(vec![a,b,interior,float(geometry,[count,8],&device)],1)))
    }
    /// One source-grounded address for a raw span, independent of its pointer alias.
    fn tuple_span(context:&SourcePointerContext,row:usize,query:usize,raw:RawSpan)->[usize;6]{
        let document=context.slot_documents[row][query].expect("tuple belongs to source");
        let mut covered=context.token_offsets[row].iter().enumerate().filter_map(|(token,metadata)|metadata.as_ref()
            .filter(|metadata|metadata.document==document&&metadata.start<raw.end&&raw.start<metadata.end).map(|_|token));
        if let Some(first)=covered.next(){
            let last=covered.last().unwrap_or(first);
            let start=context.token_offsets[row][first].as_ref().unwrap();let end=context.token_offsets[row][last].as_ref().unwrap();
            [row,query,first,last,raw.start.saturating_sub(start.start),raw.end.saturating_sub(end.start)]
        }else{
            let endpoints=context.span_endpoints(row,document,raw.start,raw.end)[0];
            [row,query,endpoints[0].token,endpoints[1].token,endpoints[0].byte_offset,endpoints[1].byte_offset]
        }
    }
    fn tuple_embeddings(&self,cache:&TripletSourceCache,context:&SourcePointerContext,slots:&Tensor<3>,
        records:&[(usize,TripletCandidate)],no_relation:usize)->Tensor<2> {
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,h]=slots.dims();let n=records.len();let device=slots.device();
        let _phase=dre_core::profile::phase("denoiser.tuple",||device.clone());
        if n==0{return Tensor::zeros([0,h],&device);}
        let mut spans=Vec::with_capacity(2*n);let mut span_rows=Vec::with_capacity(2*n);let mut relations=Vec::with_capacity(n);
        let mut source_indices=Vec::with_capacity(n);let mut owners=Vec::with_capacity(n);let mut geometry=Vec::with_capacity(n*8);
        for (index,&(owner,candidate)) in records.iter().enumerate() {
            let row=owner/queries;let query=owner%queries;let document=context.slot_documents[row][query].expect("tuple belongs to source");
            let relation=match candidate.value{TripletValue::Empty=>no_relation,TripletValue::Fact{relation,..}=>relation};
            let raw=match candidate.value{TripletValue::Empty=>None,TripletValue::Fact{subject,object,..}=>Some([subject,object])};
            for role in 0..2{
                if let Some(raw)=raw{
                    span_rows.push((index*2+role) as i32);
                    spans.push(Self::tuple_span(context,row,query,raw[role]));
                }
            }
            relations.push(relation as i32);source_indices.push((cache.document_offsets[row]+document) as i32);owners.push(owner as i32);
            if raw.is_some(){
                let subject=spans[spans.len()-2];let object=spans[spans.len()-1];
                geometry.extend(Self::token_coordinates(context,row,query,[subject[2],subject[3],object[2],object[3]]));
                geometry.extend([subject[4],subject[5],object[4],object[5]].map(|byte|byte as f32));
            }else{geometry.extend([0.0;8]);}
        }
        let span=if spans.is_empty(){
            // Keep the original explicit zero adjoint (and optimizer clock)
            // for the span projection when every tuple is EMPTY. One masked
            // NONE row suffices; no per-EMPTY neural span work is required.
            let owner=records[0].0;
            self.span_representations(cache,context,&[[owner/queries,owner%queries,context.none,context.none,0,0]])
                .mask_fill(boolean(vec![true],[1,1],&device),0.0).expand([n*2,h])
        }else{let count=spans.len();
            Tensor::zeros([n*2,h],&device).select_assign(0,int(span_rows,[count],&device),
                self.span_representations(cache,context,&spans),IndexingUpdateOp::Assign)
        }.reshape([n,2,h]);
        let subject=span.clone().slice([0..n,0..1]).reshape([n,h]);let object=span.slice([0..n,1..2]).reshape([n,h]);
        let relation=self.relation_labels.val().select(0,int(relations,[n],&device));
        let slot=slots.clone().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
        let source=cache.document_values.clone().select(0,int(source_indices,[n],&device));
        silu(self.tuple_input.forward(Tensor::cat(vec![subject,relation,object,slot,source,float(geometry,[n,8],&device)],1)))
    }
    /// Shared uncalibrated whole-triplet scores, not circuit probabilities.
    ///
    /// Factor the existing tuple projection: source/owner/relation terms are
    /// computed once, and repeated raw spans share their neural projection
    /// within tiles of at most 512 rows. Never materialize [all candidates, 5H + 8].
    pub fn score_candidates(&self,cache:&TripletSourceCache,context:&SourcePointerContext,hidden:&Tensor<3>,
        records:&[(usize,TripletCandidate)],no_relation:usize)->Tensor<1>{
        let [batch,queries,h]=hidden.dims();let device=hidden.device();
        if records.is_empty(){return Tensor::zeros([0],&device);}
        let weight=self.tuple_input.weight.val();
        let slots=hidden.clone().reshape([batch*queries,h]).matmul(weight.clone().slice([3*h..4*h,0..h]));
        let sources=cache.document_values.clone().matmul(weight.clone().slice([4*h..5*h,0..h]));
        let relations=self.relation_labels.val().matmul(weight.clone().slice([h..2*h,0..h]));
        let mut scores=Vec::with_capacity(records.len().div_ceil(512));
        let mut addresses=std::collections::BTreeMap::new();
        for tile in records.chunks(512){
            let n=tile.len();
            let mut spans=Vec::new();let mut span_keys=std::collections::BTreeMap::new();
            let mut role_indices=[Vec::with_capacity(n),Vec::with_capacity(n)];
            let mut owners=Vec::with_capacity(n);let mut documents=Vec::with_capacity(n);
            let mut labels=Vec::with_capacity(n);let mut geometry=Vec::with_capacity(n*8);
            for &(owner,candidate) in tile{
                let row=owner/queries;let query=owner%queries;
                let document=context.slot_documents[row][query].expect("candidate belongs to source");
                owners.push(owner as i32);documents.push((cache.document_offsets[row]+document) as i32);
                let raw=match candidate.value{
                    TripletValue::Empty=>{labels.push(no_relation as i32);None},
                    TripletValue::Fact {subject,relation,object}=>{labels.push(relation as i32);Some([subject,object])},
                };
                for role in 0..2{
                    let Some(raw)=raw else{role_indices[role].push(0i32);continue};
                    let key=(row,document,raw[role]);
                    let index=*span_keys.entry(key).or_insert_with(||{
                        let span=*addresses.entry(key).or_insert_with(||Self::tuple_span(context,row,query,raw[role]));
                        spans.push(span);spans.len() as i32
                    });
                    role_indices[role].push(index);
                }
                if raw.is_some(){
                    let subject=spans[(*role_indices[0].last().unwrap()-1) as usize];
                    let object=spans[(*role_indices[1].last().unwrap()-1) as usize];
                    geometry.extend(Self::token_coordinates(context,row,query,[subject[2],subject[3],object[2],object[3]]));
                    geometry.extend([subject[4],subject[5],object[4],object[5]].map(|offset|offset as f32));
                }else{geometry.extend([0.0;8]);}
            }
            // Index zero is the exact EMPTY representation. Shared raw spans
            // are encoded once, but projected only for roles that request them.
            let span=if spans.is_empty(){
                // Preserve explicit zero span adjoints/optimizer clocks for an
                // all-EMPTY tile, matching the recurrent tuple representation.
                let owner=tile[0].0;
                self.span_representations(cache,context,&[[owner/queries,owner%queries,context.none,context.none,0,0]])
                    .mask_fill(boolean(vec![true],[1,1],&device),0.0)
            }else{self.span_representations(cache,context,&spans)};
            let mut roles=Vec::with_capacity(2);
            for role in 0..2{
                let mut unique=role_indices[role].clone();unique.sort_unstable();unique.dedup();unique.retain(|&index|index!=0);
                let projected=if unique.is_empty(){span.clone()}else{
                    let count=unique.len();
                    let encoded=span.clone().select(0,int(unique.iter().map(|&index|index-1).collect(),[count],&device));
                    let start=role*2*h;
                    Tensor::cat(vec![Tensor::zeros([1,h],&device),encoded.matmul(weight.clone().slice([start..start+h,0..h]))],0)
                };
                let selected:Vec<_>=role_indices[role].iter().map(|index|if *index==0{0}else{unique.binary_search(index).unwrap() as i32+1}).collect();
                roles.push(projected.select(0,int(selected,[n],&device)));
            }
            let mut tuple=roles.remove(0)+roles.remove(0)
                +relations.clone().select(0,int(labels,[n],&device))
                +slots.clone().select(0,int(owners,[n],&device))
                +sources.clone().select(0,int(documents,[n],&device))
                +float(geometry,[n,8],&device).matmul(weight.clone().slice([5*h..5*h+8,0..h]));
            if let Some(bias)=&self.tuple_input.bias{tuple=tuple+bias.val().reshape([1,h]);}
            scores.push(self.scoring_output.forward(silu(tuple)).reshape([n]));
        }
        Tensor::cat(scores,0)
    }
    fn root_summaries(plan:&SlotPlan,hidden:&Tensor<3>)->(Tensor<3>,Tensor<3>){
        let [batch,queries,h]=hidden.dims();let device=hidden.device();
        let documents=(0..batch).map(|row|plan.documents_in_row(row)).max().unwrap_or(0);
        let mut summaries=Vec::new();let mut per_slot=Vec::with_capacity(batch*queries);
        for row in 0..batch{
            let mut row_summary=Vec::new();
            for document in 0..documents{
                let ids:Vec<i32>=plan.rows()[row].iter().enumerate().filter(|(_,slot)|slot.document==document).map(|(query,_)|query as i32).collect();
                let summary=if ids.is_empty(){Tensor::zeros([1,1,h],&device)}else{
                    let count=ids.len();hidden.clone().slice([row..row+1]).select(1,int(ids,[count],&device)).mean_dim(1)};
                row_summary.push(summary);
            }
            summaries.push(Tensor::cat(row_summary,1));
            for query in 0..queries{
                let document=plan.slot(row,query).map(|slot|slot.document).unwrap_or(0);
                per_slot.push((row*documents+document) as i32);
            }
        }
        let summary=Tensor::cat(summaries,0);
        let slots=summary.clone().reshape([batch*documents,h]).select(0,int(per_slot,[batch*queries],&device)).reshape([batch,queries,h]);
        (summary,slots)
    }
    fn root_delta(&self,hidden:Tensor<3>,slot_summary:Tensor<3>)->Tensor<4>{
        let [batch,queries,h]=hidden.dims();let device=hidden.device();
        let weight=self.root_input.weight.val();
        let mut base=Tensor::cat(vec![hidden,slot_summary],2).reshape([batch*queries,2*h])
            .matmul(weight.clone().slice([0..2*h,0..h])).reshape([batch,queries,1,h]);
        if let Some(bias)=&self.root_input.bias{base=base+bias.val().reshape([1,1,1,h]);}
        let scale=float((0..DOCUMENT_STATES).map(|z|1.0+z as f32/DOCUMENT_STATES as f32).collect(),[DOCUMENT_STATES,1],&device);
        let code=(weight.slice([2*h..2*h+DOCUMENT_STATES,0..h])*scale).reshape([1,1,DOCUMENT_STATES,h]);
        // A rank-4 matmul can materialize BQ copies of the RHS on CUDA.
        // Both learned root projections remain rank 2.
        self.root_output.forward(silu(base+code).reshape([batch*queries*DOCUMENT_STATES,h]))
            .reshape([batch,queries,DOCUMENT_STATES,self.states])
    }
    pub fn round(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        domains:&RelationDomains,state:&TripletEpisode,supplied_spans:Option<&[Vec<Vec<[usize;4]>>]>)->Result<TripletRound,String> {
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);let device=context.values.device();
        let _phase=dre_core::profile::phase("denoiser.round",||device.clone());
        if state.round>=TRIPLET_ROUNDS||state.continuous.len()!=batch*queries{return Err("triplet state shape or round mismatch".into());}
        let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let mut position=vec![0.0;batch*queries*h];
        for row in 0..batch {
            for (q,slot) in plan.rows()[row].iter().enumerate(){
                for (c,value) in position_features(slot.logical_id,h).enumerate(){position[(row*queries+q)*h+c]=value;}}}
        let identity=self.source_query_position.forward(float(position,[batch,queries,h],&device))+self.source_query.val().reshape([1,1,h]);
        use burn::tensor::IndexingUpdateOp;
        let log_domains=self.feedback_log_domains(state,context,domains);
        let conditioning=self.feedback_context(state.previous_hidden.clone().unwrap_or_else(||identity.clone()),state,log_domains.clone());
        let gates=self.field_gates.val().reshape([1,1,CONTINUOUS_FIELDS])
            +conditioning.clone().slice([0..batch,0..queries,0..9]);
        let mut neural=Tensor::zeros([batch,queries,h],&device);
        if let Some((fields,bytes))=&state.previous_marginals{
            neural=neural+fields[0].clone().matmul(self.relation_labels.val().unsqueeze_dim::<3>(0))
                *gates.clone().slice([0..batch,0..queries,0..1]);
            for field in 0..4{
                let expected=fields[field+1].clone().matmul(context.values.clone());
                neural=neural+expected*gates.clone().slice([0..batch,0..queries,field+1..field+2]);
                let byte=bytes.clone().slice([0..batch,0..queries,field..field+1,0..context.byte_classes])
                    .reshape([batch,queries,context.byte_classes]).matmul(context.offset_features.clone().unsqueeze_dim::<3>(0));
                neural=neural+byte*gates.clone().slice([0..batch,0..queries,field+5..field+6]);
            }
        }
        let records:Vec<_>=state.chosen.iter().enumerate().filter_map(|(owner,candidate)|candidate.map(|candidate|(owner,candidate))).collect();
        let mut tuple=Tensor::zeros([batch*queries,h],&device);
        for tile in records.chunks(256){let n=tile.len();
            tuple=tuple.select_assign(0,int(tile.iter().map(|(owner,_)|*owner as i32).collect(),[n],&device),
                self.tuple_embeddings(cache,context,&identity,tile,state.no_relation),IndexingUpdateOp::Assign);
        }
        let chosen_strength=self.chosen_gate.val().reshape([1,1,1])+conditioning.slice([0..batch,0..queries,9..10]);
        let chosen_present=float(state.chosen.iter().map(|candidate|candidate.is_some() as u8 as f32).collect(),[batch,queries,1],&device);
        let tuple_input=self.tuple_output.forward(tuple).reshape([batch,queries,h])*chosen_strength.clone()*chosen_present;
        // Original masked query assembly is retained exactly at zero new-input residual.
        let relation=project(&self.relation_field,self.relation_mask.val().reshape([1,1,h]),self.mixed);
        let pointer_masks=self.pointer_head.masks.val();
        let subject=project(&self.subject_field,(pointer_masks.clone().slice([0..1])+pointer_masks.clone().slice([1..2])).reshape([1,1,h])*0.5,self.mixed);
        let object=project(&self.object_field,(pointer_masks.clone().slice([2..3])+pointer_masks.slice([3..4])).reshape([1,1,h])*0.5,self.mixed);
        let evidence=project(&self.evidence_start_field,self.evidence_start_mask.val().reshape([1,1,h]),self.mixed)
            +project(&self.evidence_end_field,self.evidence_end_mask.val().reshape([1,1,h]),self.mixed);
        let step=self.step_embedding.forward(Tensor::<2,Int>::full([batch,queries],state.round as i64,&device));
        let query=self.query_norm.forward(identity+relation+subject+object+evidence+step+neural+tuple_input).mask_fill(invalid.clone(),0.0);
        let ranges:Vec<_>=(0..queries).step_by(self.slot_chunk).map(|start|start..(start+self.slot_chunk).min(queries)).collect();
        let early=Tensor::cat(ranges.iter().map(|range|self.sparse_global_attention_1.forward(query.clone().slice([0..batch,range.clone()]),&cache.early_bank,slots.outside_document(range.clone()))).collect(),1);
        let mixed=self.graph.forward(early,slots).mask_fill(invalid.clone(),0.0);
        let hidden=Tensor::cat(ranges.iter().map(|range|self.head_norm.forward(self.sparse_global_attention_2.forward(mixed.clone().slice([0..batch,range.clone()]),&cache.final_bank,slots.outside_document(range.clone())))).collect(),1).mask_fill(invalid.clone(),0.0);
        let mut pointer=self.pointer_head.features(hidden.clone(),context,0..queries);
        if let Some(priors)=&cache.token_priors {
            for field in 0..4{pointer.token[field]=(pointer.token[field].clone()+priors[field].clone().unsqueeze_dim::<3>(1))
                .mask_fill(context.outside.clone(),f32::NEG_INFINITY);}
        }
        let relation_logits=domains.mask_logits(project(&self.relation_head,hidden.clone(),self.mixed));
        let supplied=CircuitEvidence {values:Tensor::zeros([batch,queries,5],&device),known:boolean(vec![false;batch*queries*5],[batch,queries,5],&device)};
        let tables=self.joint_circuit.endpoint_tables(context);
        let call=self.joint_circuit.call(hidden.clone(),relation_logits.clone(),&pointer.token,&tables,&slots.slot_valid,&supplied);
        let (summary,slot_summary)=Self::root_summaries(plan,&hidden);
        // Split the root input's exact affine map before broadcasting over Z.
        // Only the H-dimensional result, not the 2H source context, is repeated.
        let delta=self.root_delta(hidden.clone(),slot_summary);
        debug_assert_eq!(delta.dims(),[batch,queries,DOCUMENT_STATES,self.states]);
        let circuit=call.with_document_root(self.root_prior.forward(summary),delta);
        let feedback_strengths=self.strengths_for_state(hidden.clone(),state,log_domains);
        let mut round=TripletRound{circuit,supplied,hidden,relation_logits,token_logits:pointer.token,byte_queries:pointer.byte_queries,
            feedback_strengths,field_gates:gates,chosen_gate:chosen_strength,context:context.clone(),byte_evidence:vec![std::array::from_fn(|_|ByteEvidence::default());batch*queries],
            supplied_spans:None,no_relation:state.no_relation,own_circuit:None,prepared:OnceLock::new(),decisions:OnceLock::new()};
        let base=round.circuit.clone();
        let weights=round.feedback_weights(state,self.labels)?;
        round.circuit=base.weighted(&weights,state.no_relation);
        if state.relation_gold.iter().any(Option::is_some) {
            let mut own=weights.map(|weight|weight.map(|weight|weight.detach()));
            own[0]=round.relation_weights(state,self.labels,false)?.map(|weight|weight.detach());
            round.own_circuit=Some(base.detach().weighted(&own,state.no_relation));
        }
        if let Some(spans)=supplied_spans {
            let supplied=round.prepare_supplied_spans(spans,state.no_relation)?;
            round.circuit=round.circuit.with_supplied_spans(Some(supplied.clone()));
            round.own_circuit=round.own_circuit.map(|own|own.with_supplied_spans(Some(supplied.clone())));
            round.supplied_spans=Some(supplied);
        }
        Ok(round)
    }
}


impl TripletRound {
    /// Reuse exact same-round attached messages across every loss. Circuit and
    /// supplied evidence are finalized by round() before this cache is accessed.
    fn prepared_arc(&self)->&Arc<PreparedSharedRoot>{
        self.prepared.get_or_init(||Arc::new(self.circuit.prepared(&self.supplied)))
    }
    pub fn prepared(&self)->&PreparedSharedRoot{self.prepared_arc().as_ref()}
    fn decisions_arc(&self)->&Arc<PreparedSharedRoot>{
        self.decisions.get_or_init(||{
            if !self.hidden.device().is_autodiff()&&self.own_circuit.is_none(){return self.prepared_arc().clone();}
            let evidence=CircuitEvidence{values:self.supplied.values.clone().inner(),known:self.supplied.known.clone().inner()};
            Arc::new(self.own_circuit.as_ref().unwrap_or(&self.circuit).detach().prepared(&evidence))
        })
    }
    /// Matching, advance and duplicate decisions share one non-autodiff message
    /// graph. No decision-only computation is recorded on the training tape.
    pub fn prepared_decisions(&self)->&PreparedSharedRoot{self.decisions_arc().as_ref()}
    pub fn without_autodiff(&self)->Self{
        let decisions=self.decisions_arc().clone();
        Self{circuit:self.own_circuit.as_ref().unwrap_or(&self.circuit).detach(),supplied:CircuitEvidence{values:self.supplied.values.clone().inner(),known:self.supplied.known.clone().inner()},
            hidden:self.hidden.clone().inner(),relation_logits:self.relation_logits.clone().inner(),token_logits:self.token_logits.clone().map(Tensor::inner),
            byte_queries:self.byte_queries.clone().map(Tensor::inner),feedback_strengths:self.feedback_strengths.clone().inner(),
            field_gates:self.field_gates.clone().inner(),chosen_gate:self.chosen_gate.clone().inner(),
            context:self.context.without_autodiff(),byte_evidence:self.byte_evidence.clone(),
            supplied_spans:self.supplied_spans.as_ref().map(|spans|SuppliedSpans{spans:spans.spans.clone(),role_log_factors:spans.role_log_factors.clone().map(Tensor::inner),no_relation:spans.no_relation}),
            no_relation:self.no_relation,own_circuit:None,prepared:OnceLock::from(decisions.clone()),decisions:OnceLock::from(decisions)}
    }
    fn byte_log_weights(&self,field:usize,rows:&[(usize,usize)])->Tensor<2>{
        let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();let classes=self.context.byte_classes;
        let n=rows.len();let mut center=Vec::with_capacity(n*classes);
        for &(owner,token) in rows{
            center.extend((0..classes).map(|byte|self.byte_evidence[owner][field].centers.get(&token).is_some_and(|offsets|offsets.contains(&byte))));
        }
        let owners=int(rows.iter().map(|&(owner,_)|owner as i32).collect(),[n],&device);
        let penalty=self.feedback_strengths.clone().slice([0..batch,0..queries,field+5..field+6]).reshape([batch*queries]).select(0,owners);
        penalty.neg().reshape([n,1]).expand([n,classes]).mask_fill(boolean(center,[n,classes],&device),0.0)
    }
    /// Relation-field evidence weights. With `include_gold`, training-only gold centers replace own
    /// centers on exposed slots; their strength is detached so learned strength is trained only by
    /// the model's own draws, which is the evidence it receives at inference.
    fn relation_weights(&self,state:&TripletEpisode,relations:usize,include_gold:bool)->Result<Option<Tensor<3>>,String>{
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let device=self.hidden.device();
        let gold=|owner:usize|if include_gold{state.relation_gold[owner]}else{None};
        let active=|owner:usize|{
            let evidence=&state.continuous[owner];
            if evidence.exact_known[0]{return false;}
            if let Some((_,level))=gold(owner){return level>0.0;}
            evidence.centers[0].is_some()&&evidence.repeats[0]>0
        };
        if !(0..owners).any(active){return Ok(None);}
        let has_gold=state.relation_gold.iter().any(Option::is_some);
        let mut centers=Vec::with_capacity(owners);let mut levels=if has_gold{Vec::with_capacity(owners)}else{Vec::new()};
        for owner in 0..owners{
            let center=gold(owner).map(|(label,_)|label).or_else(||match state.continuous[owner].centers[0]{Some(FieldCenter::Relation(label))=>Some(label),_=>None});
            if center.is_some_and(|label|label>=relations){return Err("continuous relation center outside label domain".into());}
            centers.push(center.unwrap_or(0) as i32);
            if has_gold{levels.push(if active(owner){gold(owner).map_or(1.0,|(_,level)|level)}else{0.0});}
        }
        let known_center=Tensor::<1,Int>::arange(0..relations as i64,&device).reshape([1,1,relations]).equal(int(centers,[batch,queries,1],&device));
        let mut strength=self.feedback_strengths.clone().slice([0..batch,0..queries,0..1]);
        if has_gold{
            strength=strength*float(levels,[batch,queries,1],&device);
        }
        if include_gold&&has_gold{
            if state.relation_gold.iter().all(Option::is_some){
                strength=strength.detach();
            }else{
                let exposed=state.relation_gold.iter().map(Option::is_some).collect();
                strength=strength.clone().mask_where(boolean(exposed,[batch,queries,1],&device),strength.detach());
            }
        }
        Ok(Some(strength.neg().expand([batch,queries,relations]).mask_fill(known_center,0.0)))
    }
    fn feedback_weights(&mut self,state:&TripletEpisode,relations:usize)->Result<[Option<Tensor<3>>;5],String>{
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,h]=self.hidden.dims();let owners=batch*queries;let width=self.context.none+1;let device=self.hidden.device();
        let active=|owner:usize,field:usize|{
            let evidence=&state.continuous[owner];
            if evidence.exact_known[field]{return false;}
            evidence.centers[field].is_some()&&evidence.repeats[field]>0
        };
        let mut result=std::array::from_fn(|_|None);
        result[0]=self.relation_weights(state,relations,true)?;
        if !(0..owners).any(|owner|(1..CONTINUOUS_FIELDS).any(|field|active(owner,field))){return Ok(result);}
        for field in 0..4{
            let token_active=(0..owners).any(|owner|active(owner,field+1));
            let byte_active=(0..owners).any(|owner|active(owner,field+5));
            let mut center_tokens=Vec::new();
            for owner in 0..owners{
                let row=owner/queries;let query=owner%queries;
                let Some(document)=self.context.slot_documents[row][query]else{continue};
                if let Some(FieldCenter::Boundary(raw))=state.continuous[owner].centers[field+1]{
                    for point in self.context.endpoints(row,document,raw){center_tokens.push((owner*width+point.token) as i32);}
                }
                if let Some(FieldCenter::Boundary(raw))=state.continuous[owner].centers[field+5]{
                    for point in self.context.endpoints(row,document,raw){self.byte_evidence[owner][field].centers.entry(point.token).or_default().insert(point.byte_offset);}
                }
            }
            if !token_active&&!byte_active{continue;}
            let token_weight=if token_active{
                center_tokens.sort_unstable();center_tokens.dedup();let n=center_tokens.len();
                let center=Tensor::<1>::zeros([owners*width],&device).select_assign(0,int(center_tokens,[n],&device),Tensor::<1>::ones([n],&device),IndexingUpdateOp::Assign)
                    .reshape([batch,queries,width]).equal_elem(1.0);
                let strength=self.feedback_strengths.clone().slice([0..batch,0..queries,field+1..field+2]);
                strength.neg().expand([batch,queries,width]).mask_fill(center,0.0)
            }else{Tensor::zeros([batch,queries,width],&device)};
            let mut effective=if byte_active{
                self.feedback_strengths.clone().slice([0..batch,0..queries,field+5..field+6])
                    .neg().expand([batch,queries,width]).reshape([owners*width])
            }else{Tensor::zeros([owners*width],&device)};
            if byte_active{
                let evidence=&self.byte_evidence;
                let rows:Vec<_>=(0..owners).flat_map(|owner|evidence[owner][field].centers.keys().copied().map(move |token|(owner,token))).collect();
                for tile in rows.chunks(256){
                    let n=tile.len();let ids=int(tile.iter().map(|&(owner,_)|owner as i32).collect(),[n],&device);
                    let sources=int(tile.iter().map(|&(owner,token)|((owner/queries)*width+token) as i32).collect(),[n],&device);
                    let query=self.byte_queries[field].clone().reshape([owners,h]).select(0,ids);
                    let logits=crate::pointer::conditional_byte_logits_selected(query,&self.context,sources);
                    let weighted=log_softmax(logits,1)+self.byte_log_weights(field,tile);
                    effective=effective.select_assign(0,int(tile.iter().map(|&(owner,token)|(owner*width+token) as i32).collect(),[n],&device),
                        stable_logsumexp(weighted,1).reshape([n]),IndexingUpdateOp::Assign);
                }
            }
            result[field+1]=Some(token_weight+effective.reshape([batch,queries,width]));
        }
        Ok(result)
    }
    fn sample_bytes(&self,coordinates:&[i32],valid:&[bool],state:&TripletEpisode,seed:u64,round:usize,logical_ids:&[usize])->Result<Vec<[usize;4]>,String> {
        let [batch,queries,h]=self.hidden.dims();let draws=batch*queries*TRIPLET_DRAWS;let device=self.hidden.device();
        let mut bytes=vec![[0usize;4];draws];
        if self.supplied_spans.is_some(){return Ok(bytes);}
        let plain=self.context.without_autodiff();
        // Bound each conditional table to 1 MiB (or one byte-domain row).
        // Keep those FP32 tables on device; only exact FP64-CDF choices leave.
        let tile_rows=(262_144/self.context.byte_classes.max(1)).clamp(1,4096);
        let mut choices=Vec::new();let mut destinations=Vec::new();
        for field in 0..4 {
            let mut needed=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
            for draw in 0..draws {
                if !valid[draw]||coordinates[draw*5] as usize==state.no_relation{continue;}
                needed.entry((draw/TRIPLET_DRAWS,coordinates[draw*5+field+1] as usize)).or_default().push(draw);
            }
            let entries:Vec<_>=needed.into_iter().collect();
            for tile in entries.chunks(tile_rows) {
                let n=tile.len();let owners=tile.iter().map(|((owner,_),_)|*owner as i32).collect();
                let sources=tile.iter().map(|((owner,token),_)|((owner/queries)*(self.context.none+1)+token) as i32).collect();
                let query=self.byte_queries[field].clone().inner().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
                let logits=crate::pointer::conditional_byte_logits_selected(query,&plain,int(sources,[n],&device));
                let rows:Vec<_>=tile.iter().map(|((owner,token),_)|(*owner,*token)).collect();
                let probability=log_softmax(log_softmax(logits,1)+self.byte_log_weights(field,&rows).inner(),1).exp();
                let count:usize=tile.iter().map(|(_,draws)|draws.len()).sum();
                let mut selected_rows=Vec::with_capacity(count);let mut uniforms=Vec::with_capacity(count);
                for (index,((owner,_),draws)) in tile.iter().enumerate() {
                    let document=self.context.slot_documents[owner/queries][owner%queries].ok_or("byte sample belongs to padding")?;
                    for &draw in draws {
                        selected_rows.push(index as i32);
                        uniforms.push(indexed_uniform(seed,state.document_keys[owner/queries][document],round,logical_ids[*owner],draw%TRIPLET_DRAWS,field+8));
                        destinations.push(draw*4+field);
                    }
                }
                choices.push(crate::byte_contraction::selected_byte_choices(probability,float(uniforms,[count],&device),int(selected_rows,[count],&device)));
            }
        }
        if !choices.is_empty(){
            let selected=dre_core::profile::host_readback("triplet_conditional_byte_choices",||
                Tensor::cat(choices,0).to_data().try_to_vec_as::<i32>()).map_err(|e|format!("{e:?}"))?;
            for (destination,byte) in destinations.into_iter().zip(selected){
                if byte<0{return Err("conditional byte draw has zero legal mass".into());}
                bytes[destination/4][destination%4]=byte as usize;
            }
        }
        Ok(bytes)
    }
    fn prepare_supplied_spans(&self,spans:&[Vec<Vec<[usize;4]>>],no_relation:usize)->Result<SuppliedSpans,String>{
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();
        if spans.len()!=batch{return Err("supplied span rows differ from source".into());}
        let mut spans=spans.to_vec();
        for documents in &mut spans {for inventory in documents {inventory.sort_unstable();inventory.dedup();}}
        let maximum=spans.iter().flat_map(|row|row.iter().map(Vec::len)).max().unwrap_or(0).max(1);
        let mut points=std::collections::BTreeSet::new();let mut slots=Vec::new();
        for row in 0..batch{
            if spans[row].len()!=self.context.document_ranges[row].len(){return Err("supplied span documents differ from source".into());}
            for query in 0..queries{let Some(document)=self.context.slot_documents[row][query]else{continue};
                for (index,&[start,end,start_byte,end_byte]) in spans[row][document].iter().enumerate(){
                    if self.context.coherent_span(row,query,PointerEndpoint{token:start,byte_offset:start_byte},PointerEndpoint{token:end,byte_offset:end_byte}).is_none(){return Err("supplied span is not coherent legal source evidence".into());}
                    for role in 0..2{
                        let a=[role*2,row*queries+query,start,start_byte];let b=[role*2+1,row*queries+query,end,end_byte];
                        points.insert(a);points.insert(b);slots.push((role,(row*queries+query)*maximum+index,a,b));
                    }
                }
            }
        }
        let points:Vec<_>=points.into_iter().collect();let lookup:std::collections::BTreeMap<_,_>=points.iter().enumerate().map(|(index,&point)|(point,index as i32)).collect();
        let probabilities=self.raw_byte_point_log_probs(&points);
        let roles=std::array::from_fn(|role|{
            let selected:Vec<_>=slots.iter().filter(|(r,_,_,_)|*r==role).collect();let n=selected.len();
            let result=Tensor::full([batch*queries*maximum],f32::NEG_INFINITY,&device);
            if n==0{return result.reshape([batch,queries,maximum]);}
            let a=int(selected.iter().map(|(_,_,a,_)|lookup[a]).collect(),[n],&device);
            let b=int(selected.iter().map(|(_,_,_,b)|lookup[b]).collect(),[n],&device);
            result.select_assign(0,int(selected.iter().map(|(_,index,_,_)|*index as i32).collect(),[n],&device),
                probabilities.clone().select(0,a)+probabilities.clone().select(0,b),IndexingUpdateOp::Assign).reshape([batch,queries,maximum])
        });
        Ok(SuppliedSpans{spans,role_log_factors:roles,no_relation})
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
            let selected:Vec<_>=rows.iter().map(|&(owner,token,_)|(owner,token)).collect();
            let weighted=log_softmax(log_softmax(logits,1)+self.byte_log_weights(field,&selected),1);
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
        self.prepared().event_nll_with_log_factors(gold,&self.raw_log_factors(gold,byte_alternatives))
    }
    pub fn raw_event_nll_with_roundoff(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->(Tensor<1>,Tensor<1,Int>){
        self.prepared().event_nll_with_log_factors_and_roundoff(gold,&self.raw_log_factors(gold,byte_alternatives))
    }
    pub fn document_raw_event_nll(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<2> {
        self.prepared().joint_event_nll_with_log_factors(gold,&self.raw_log_factors(gold,byte_alternatives))
    }
    /// Exact root-conditional event replacement factors for cached matching.
    pub fn raw_event_root_log_ratios(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<2>{
        self.prepared().event_root_log_ratios(gold,&self.raw_log_factors(gold,byte_alternatives))
    }
    pub fn token_event_root_log_ratios(&self,gold:&JointGoldEvents)->Tensor<2>{
        self.prepared().event_root_log_ratios(gold,&Tensor::zeros([gold.queries().len()],&self.hidden.device()))
    }
    #[cfg(test)]
    fn byte_log_distribution(&self,owner:usize,field:usize,token:usize)->Tensor<2>{
        let points:Vec<_>=(0..self.context.byte_classes).map(|byte|[field,owner,token,byte]).collect();
        self.raw_byte_point_log_probs(&points).reshape([1,self.context.byte_classes])
    }
    fn proposed_byte_marginals(&self,token_logs:&[Tensor<3>;4])->Tensor<4>{
        let [batch,queries,h]=self.hidden.dims();let owners=batch*queries;
        let classes=self.context.byte_classes;let width=self.context.none+1;let device=self.hidden.device();
        let scale=(h as f64).sqrt();
        // Keep the original per-field matmuls and concatenate only their C-wide
        // outputs, not four H-wide copies of every query.
        let query=Tensor::cat(self.byte_queries.iter().map(|query|query.clone().reshape([owners,h])
            .matmul(self.context.offset_features.clone().swap_dims(0,1)).div_scalar(scale)).collect(),0).reshape([4,owners,classes]);
        let source=self.context.values.clone().reshape([batch*width,h])
            .matmul(self.context.offset_features.clone().swap_dims(0,1)).div_scalar(scale).reshape([batch,width,classes]);
        let token_mass=Tensor::cat(token_logs.to_vec(),0).reshape([4,owners,width]).exp();
        let mut starts=vec![-2i64;batch*width];
        for row in 0..batch{for (token,metadata) in self.context.token_offsets[row].iter().enumerate(){
            if let Some(metadata)=metadata{
                starts[row*width+token]=metadata.start as i64;
            }
        }}
        let mut bounds=Vec::with_capacity(owners*2);let mut centers=vec![-1i64;4*owners];
        for owner in 0..owners{
            let row=owner/queries;let query=owner%queries;
            if let Some(document)=self.context.slot_documents[row][query]{
                let (first,last)=self.context.document_ranges[row][document];bounds.extend([first as i64,last as i64]);
            }else{bounds.extend([0,-1]);}
            for field in 0..4{for (&token,offsets) in &self.byte_evidence[owner][field].centers{
                let metadata=self.context.token_offsets[row][token].as_ref().expect("predicted center in source");
                for &byte in offsets{
                    let raw=(metadata.start+byte) as i64;
                    debug_assert!(centers[field*owners+owner]<0||centers[field*owners+owner]==raw,"one raw boundary per field");
                    centers[field*owners+owner]=raw;
                }
            }}
        }
        let penalty=self.feedback_strengths.clone().slice([0..batch,0..queries,5..9])
            .permute([2,0,1]).reshape([4,owners,1]).expand([4,owners,width]);
        // Raw source bytes stay 64-bit; this contraction adds no 2 GiB text cap.
        let integers=|values:Vec<i64>,shape:[usize;2]|Tensor::<2,Int>::from_data(TensorData::new(values,shape),(&device,burn::tensor::DType::I64));
        crate::byte_contraction::contract(query,source,token_mass,penalty,self.context.byte_outside.clone().float(),
            integers(centers,[4,owners]),integers(starts,[batch,width]),integers(bounds,[owners,2]))
            .sum_dim(2).reshape([4,batch,queries,classes]).permute([1,2,0,3])
    }
    /// Positive joint mass is contracted directly, never renormalized to one.
    /// Supplied spans retain their exact sparse inventory reduction.
    fn positive_byte_marginals(&self,token_logs:&[Tensor<3>;4],span_logs:Option<&[Tensor<3>;2]>)->Tensor<4>{
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let classes=self.context.byte_classes;let device=self.hidden.device();
        let _phase=dre_core::profile::phase("denoiser.byte_marginals",||device.clone());
        let (Some(supplied),Some(span_logs))=(&self.supplied_spans,span_logs)else{return self.proposed_byte_marginals(token_logs)};
        let mut fields=Vec::with_capacity(4);
        for field in 0..4{
            let role=field/2;let maximum=span_logs[role].dims()[2];let mut source=Vec::new();let mut destination=Vec::new();
            for owner in 0..owners{let row=owner/queries;let query=owner%queries;let Some(document)=self.context.slot_documents[row][query]else{continue};
                for (index,span) in supplied.spans[row][document].iter().enumerate(){
                    source.push((owner*maximum+index) as i32);destination.push((owner*classes+span[2+field%2]) as i32);
                }
            }
            let n=source.len();
            let probability=if n==0{Tensor::zeros([owners,classes],&device)}else{
                let values=span_logs[role].clone().exp().reshape([owners*maximum]).select(0,int(source,[n],&device));
                Tensor::zeros([owners*classes],&device).scatter(0,int(destination,[n],&device),values,IndexingUpdateOp::Add).reshape([owners,classes])
            };
            fields.push(probability.reshape([batch,queries,1,classes]));
        }
        Tensor::cat(fields,2)
    }
    #[cfg(test)]
    fn byte_mass_tile(&self,field:usize,rows:&[(usize,usize)],token_mass:&Tensor<1>,query_logits:&Tensor<2>,source_logits:&Tensor<2>,first_owner:usize,owner_count:usize)->Tensor<2>{
        use burn::tensor::IndexingUpdateOp;
        let batch=self.hidden.dims()[0];let queries=self.hidden.dims()[1];let device=self.hidden.device();let n=rows.len();let classes=self.context.byte_classes;let width=self.context.none+1;
        let owners=int(rows.iter().map(|&(owner,_)|owner as i32).collect(),[n],&device);
        let sources=int(rows.iter().map(|&(owner,token)|((owner/queries)*width+token) as i32).collect(),[n],&device);
        let valid=self.context.byte_outside.clone().reshape([batch*width,classes]).select(0,sources.clone()).bool_not();
        let logits=(query_logits.clone().select(0,owners)+source_logits.clone().select(0,sources)).mask_fill(valid.bool_not(),f32::NEG_INFINITY);
        let probability=log_softmax(log_softmax(logits,1)+self.byte_log_weights(field,rows),1).exp();
        let mass=token_mass.clone().select(0,int(rows.iter().map(|&(owner,token)|(owner*width+token) as i32).collect(),[n],&device)).reshape([n,1]);
        let index=int(rows.iter().map(|&(owner,_)|(owner-first_owner) as i32).collect(),[n,1],&device).expand([n,classes]);
        Tensor::zeros([owner_count,classes],&device).scatter(0,index,probability*mass,IndexingUpdateOp::Add)
    }
    /// Exact positive-joint byte marginals; EMPTY has no endpoint value.
    #[cfg(test)]
    fn positive_byte_marginals_reference(&self,token_logs:&[Tensor<3>;4],span_logs:Option<&[Tensor<3>;2]>)->Tensor<4>{
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let classes=self.context.byte_classes;let device=self.hidden.device();let width=self.context.none+1;
        let _phase=dre_core::profile::phase("denoiser.byte_marginals",||device.clone());
        let h=self.hidden.dims()[2];let scale=(h as f64).sqrt();
        let source_logits=if self.supplied_spans.is_some()&&span_logs.is_some(){None}else{
            Some(self.context.values.clone().reshape([batch*width,h]).matmul(self.context.offset_features.clone().swap_dims(0,1))/scale)
        };
        // Target 1 MiB per conditional table; one full legal byte-domain row is the minimum unit.
        let tile_rows=(262_144/classes.max(1)).clamp(1,4096);
        let mut fields=Vec::with_capacity(4);
        for field in 0..4{
            let probability=if let (Some(supplied),Some(span_logs))=(&self.supplied_spans,span_logs){
                let role=field/2;let maximum=span_logs[role].dims()[2];let mut source=Vec::new();let mut destination=Vec::new();
                for owner in 0..owners{let row=owner/queries;let query=owner%queries;let Some(document)=self.context.slot_documents[row][query]else{continue};
                    for (index,span) in supplied.spans[row][document].iter().enumerate(){source.push((owner*maximum+index) as i32);destination.push((owner*classes+span[2+field%2]) as i32);}
                }
                let n=source.len();
                if n==0{Tensor::zeros([owners,classes],&device)}else{
                    let values=span_logs[role].clone().exp().reshape([owners*maximum]).select(0,int(source,[n],&device));
                    Tensor::zeros([owners*classes],&device).scatter(0,int(destination,[n],&device),values,IndexingUpdateOp::Add).reshape([owners,classes])
                }
            }else{
                let token_mass=token_logs[field].clone().exp().reshape([owners*width]);let mut blocks=Vec::with_capacity(owners.div_ceil(64));
                let query_logits=self.byte_queries[field].clone().reshape([owners,h]).matmul(self.context.offset_features.clone().swap_dims(0,1))/scale;
                let source_logits=source_logits.as_ref().expect("proposed byte contraction has source projections");
                for first_owner in (0..owners).step_by(64){
                    let last_owner=(first_owner+64).min(owners);let count=last_owner-first_owner;
                    let mut output=Tensor::zeros([count,classes],&device);let mut rows=Vec::with_capacity(tile_rows);
                    for owner in first_owner..last_owner{
                        let row=owner/queries;let query=owner%queries;let Some(document)=self.context.slot_documents[row][query]else{continue};
                        let (first,last)=self.context.document_ranges[row][document];
                        for token in (first..=last).chain(std::iter::once(self.context.none)){
                            rows.push((owner,token));
                            if rows.len()==tile_rows{output=output+self.byte_mass_tile(field,&rows,&token_mass,&query_logits,source_logits,first_owner,count);rows.clear();}
                        }
                    }
                    if !rows.is_empty(){output=output+self.byte_mass_tile(field,&rows,&token_mass,&query_logits,source_logits,first_owner,count);}
                    blocks.push(output);
                }
                Tensor::cat(blocks,0)
            };
            fields.push(probability.reshape([batch,queries,1,classes]));
        }
        Tensor::cat(fields,2)
    }
}


fn stable_logsumexp<const D:usize>(values:Tensor<D>,axis:usize)->Tensor<D> {
    let maximum=values.clone().detach().max_dim(axis);
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let maximum=maximum.mask_fill(absent.clone(),0.0);
    ((values-maximum.clone()).exp().sum_dim(axis).log()+maximum).mask_fill(absent,f32::NEG_INFINITY)
}

/// Pack integral sampler outputs into one download without changing their order
/// or categorical values. Bool-to-int conversion supports native and U8 storage.
fn read_draws(draws:&CircuitSamples)->Result<(Vec<i32>,Vec<bool>,Option<Vec<i32>>),String>{
    let [batch,queries,samples,fields]=draws.values.dims();let count=batch*queries*samples;
    let mut parts=vec![draws.values.clone().reshape([count*fields]),draws.valid.clone().int().reshape([count])];
    if let Some(indices)=&draws.supplied_span_indices{parts.push(indices.clone().reshape([count*2]));}
    let packed=Tensor::cat(parts,0);
    let mut values=dre_core::profile::host_readback("triplet_joint_draws",||
        packed.to_data().try_to_vec_as::<i32>()).map_err(|error|format!("{error:?}"))?;
    let spans=draws.supplied_span_indices.as_ref().map(|_|values.split_off(count*(fields+1)));
    let valid=values.split_off(count*fields).into_iter().map(|value|value!=0).collect();
    Ok((values,valid,spans))
}

#[cfg(test)]
fn draw_validity(data:&TensorData)->Result<Vec<bool>,String>{
    data.try_to_vec_as::<bool>().map_err(|error|format!("{error:?}"))
}
fn keep_first_valid(chosen:&mut Option<TripletCandidate>,candidate:TripletCandidate){if chosen.is_none(){*chosen=Some(candidate);}}


impl TripletDenoiser {
    /// Fresh own joint proposals. Gold-conditioned loss circuits never enter history.
    fn propose(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,seed:u64,round_index:usize)
        ->Result<(Vec<Option<TripletCandidate>>,RoundFeedback),String>{
        let [batch,queries,_]=round.hidden.dims();
        if state.round!=round_index||round.no_relation!=state.no_relation{return Err("feedback round or relation identity mismatch".into());}
        let sampling=round.without_autodiff();let device=sampling.hidden.device();
        let documents=state.document_keys.iter().map(Vec::len).max().unwrap_or(0);
        let mut roots=vec![0.5f32;batch*documents];let mut uniforms=vec![0.5f32;batch*queries*5];
        for row in 0..batch{
            for document in 0..state.document_keys[row].len(){roots[row*documents+document]=indexed_uniform(seed,state.document_keys[row][document],round_index,0,0,0);}
            for query in 0..queries{if let Some(document)=context.slot_documents[row][query]{
                for field in 0..5{uniforms[(row*queries+query)*5+field]=indexed_uniform(seed,state.document_keys[row][document],round_index,state.logical_ids[row*queries+query],0,field+1);}
            }}
        }
        let prepared=sampling.prepared();
        let draws=prepared.sample_stratified(&float(roots,[batch,documents],&device),&float(uniforms,[batch,queries,5],&device),TRIPLET_DRAWS);
        let (coordinates,valid,supplied_indices)=read_draws(&draws)?;
        let sampled_bytes=sampling.sample_bytes(&coordinates,&valid,state,seed,round_index,&state.logical_ids)?;
        let mut chosen=vec![None;batch*queries];let mut report=RoundFeedback::default();
        for owner in 0..batch*queries{
            let row=owner/queries;let query=owner%queries;let Some(document)=context.slot_documents[row][query]else{continue};
            if let Some(candidate)=state.chosen[owner]{state.retain_candidate(owner,candidate);}
            state.retain_candidate(owner,TripletCandidate {value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:None});
            for sample in 0..TRIPLET_DRAWS{
                report.total_draws+=1;let draw=owner*TRIPLET_DRAWS+sample;
                if !valid[draw]{report.invalid_draws+=1;continue;}
                let relation=coordinates[draw*5] as usize;let tokens:[usize;4]=std::array::from_fn(|field|coordinates[draw*5+field+1] as usize);let mut bytes=[0usize;4];
                if relation!=state.no_relation{
                    if let (Some(supplied),Some(indices))=(&sampling.supplied_spans,&supplied_indices){
                        for role in 0..2{
                            let index=indices[draw*2+role];if index<0{return Err("positive supplied draw has no exact span identity".into());}
                            let span=supplied.spans[row][document][index as usize];bytes[role*2]=span[2];bytes[role*2+1]=span[3];
                        }
                    }else{bytes=sampled_bytes[draw];}
                }
                let value=if relation==state.no_relation{Some(TripletValue::Empty)}else{
                    let point=|field:usize|PointerEndpoint{token:tokens[field],byte_offset:bytes[field]};
                    context.coherent_span(row,query,point(0),point(1)).zip(context.coherent_span(row,query,point(2),point(3)))
                        .map(|(s,o)|TripletValue::Fact{subject:RawSpan{start:s.0,end:s.1},relation,object:RawSpan{start:o.0,end:o.1}})
                };
                let Some(value)=value else{report.invalid_draws+=1;continue};
                let (tokens,byte_offsets)=match value{
                    TripletValue::Empty=>([0;4],[0;4]),
                    TripletValue::Fact{subject,object,..}=>{
                        let s=context.span_endpoints(row,document,subject.start,subject.end)[0];let o=context.span_endpoints(row,document,object.start,object.end)[0];
                        ([s[0].token,s[1].token,o[0].token,o[1].token],[s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset])
                    }
                };
                let candidate=TripletCandidate{value,tokens,byte_offsets,probability:None};
                state.retain_candidate(owner,candidate);
                keep_first_valid(&mut chosen[owner],candidate);
            }
        }
        let mut records:Vec<_>=chosen.iter().enumerate().filter_map(|(owner,candidate)|candidate.map(|candidate|(owner,candidate))).collect();
        report.probability_clamps+=sampling.candidate_probabilities(&mut records)?;
        for (owner,candidate) in records{chosen[owner]=Some(candidate);}
        Ok((chosen,report))
    }
    /// Retain all valid proposals while preserving first-valid stochastic feedback.
    pub fn advance(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,seed:u64,round_index:usize)->Result<RoundFeedback,String>{
        let (chosen,report)=self.propose(round,context,state,seed,round_index)?;
        let sampling=round.without_autodiff();let prepared=sampling.prepared();
        let (relation_log,_)=prepared.conditional_log_marginals(false);
        let (positive_log,_)=prepared.conditional_branch_token_log_marginals();
        let span_log=prepared.supplied_positive_span_log_marginals();
        let bytes=sampling.positive_byte_marginals(&positive_log,span_log.as_ref());
        state.persist_marginals(round,relation_log.exp(),positive_log.map(|log|log.exp()),bytes,prepared.root_log_posterior(),chosen)?;
        Ok(report)
    }
}

impl TripletRound {
    /// Evaluate exact raw circuit probabilities, separately from MLP scores.
    /// Call only for selected recurrent feedback or final published records;
    /// history alternatives are ranked without this expensive contraction.
    pub fn candidate_probabilities(&self,records:&mut [(usize,TripletCandidate)])->Result<usize,String>{
        let mut clamps=0;
        for tile in records.chunks_mut(512){clamps+=self.candidate_probability_tile(tile)?;}
        Ok(clamps)
    }
    fn candidate_probability_tile(&self,records:&mut [(usize,TripletCandidate)])->Result<usize,String>{
        let [_,queries,_]=self.hidden.dims();let device=self.hidden.device();let context=&self.context;
        let mut event_owners=Vec::new();let mut values=Vec::new();let mut groups=Vec::new();let mut known=Vec::new();let mut aliases=Vec::new();
        for (group,&(owner,candidate)) in records.iter().enumerate(){
            let relation=match candidate.value{TripletValue::Empty=>self.no_relation,TripletValue::Fact{relation,..}=>relation};
            known.extend([true,relation!=self.no_relation,relation!=self.no_relation,relation!=self.no_relation,relation!=self.no_relation]);
            let mut addressed=std::collections::BTreeMap::<[i64;5],std::collections::BTreeSet<[usize;4]>>::new();
            match candidate.value{
                TripletValue::Empty=>{addressed.insert([relation as i64,0,0,0,0],Default::default());}
                TripletValue::Fact{subject,object,..}=>{
                    let row=owner/queries;let document=context.slot_documents[row][owner%queries].unwrap();
                    let subjects=context.span_endpoints(row,document,subject.start,subject.end);
                    let objects=context.span_endpoints(row,document,object.start,object.end);
                    for s in subjects{for o in &objects{
                        addressed.entry([relation as i64,s[0].token as i64,s[1].token as i64,o[0].token as i64,o[1].token as i64]).or_default()
                            .insert([s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset]);
                    }}
                }
            }
            for (tokens,bytes) in addressed{event_owners.push(owner as i64);groups.push(group as i64);values.extend(tokens);aliases.push(bytes.into_iter().collect());}
        }
        if records.is_empty(){return Ok(0);}
        let gold=JointGoldEvents::from_host(event_owners,values,groups,known,records.len(),&device);
        let (nll,count)=self.prepared_decisions().event_nll_with_log_factors_and_roundoff(&gold,&self.raw_log_factors(&gold,&aliases));
        let mut clamps=dre_core::profile::host_readback("triplet_probability_clamps",||
            count.to_data().try_to_vec_as::<i32>()).map_err(|e|format!("{e:?}"))?[0] as usize;
        let nll=dre_core::profile::host_readback("triplet_candidate_nll",||
            nll.to_data().try_to_vec::<f32>()).map_err(|e|format!("{e:?}"))?;
        for ((_,candidate),value) in records.iter_mut().zip(nll){
            let (probability,clamped)=probability_with_roundoff((-(value as f64)).exp())?;
            clamps+=usize::from(clamped);candidate.probability=Some(probability);
        }
        Ok(clamps)
    }
}

impl TripletDenoiser {
    /// Final fresh draws plus the exact positive raw mode, all proposal-only.
    /// No positive-union/EMPTY branch decision or unused next-round marginals.
    pub fn finish(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,seed:u64)->Result<RoundFeedback,String> {
        if state.round+1!=TRIPLET_ROUNDS||round.no_relation!=state.no_relation {
            return Err("terminal round or relation identity mismatch".into());
        }
        let round_index=state.round;
        let (chosen,report)=self.propose(round,context,state,seed,round_index)?;
        let decisions=round.without_autodiff();
        for (owner,candidate) in decisions.exact_positive_candidates()?.into_iter().enumerate(){
            if let Some(candidate)=candidate{state.retain_candidate(owner,candidate);}
        }
        // Final selection is document-aware shared scoring in the consumer.
        state.chosen=chosen;state.round+=1;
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
        let feature=round.hidden.clone()+self.evidence_output.forward(tuple).reshape([batch,queries,h]);
        let outside=context.outside.clone().slice([0..batch,0..queries,0..context.none]);
        let start=(mixed_matmul(project(&self.evidence_start_query,feature.clone(),self.mixed),cache.evidence_start_keys.clone().swap_dims(1,2),self.mixed)/(h as f64).sqrt()).mask_fill(outside.clone(),f32::NEG_INFINITY);
        let end=(mixed_matmul(project(&self.evidence_end_query,feature,self.mixed),cache.evidence_end_keys.clone().swap_dims(1,2),self.mixed)/(h as f64).sqrt()).mask_fill(outside,f32::NEG_INFINITY);
        (start,end)
    }
}

#[cfg(test)]
#[path = "triplet_head_tests.rs"]
mod tests;
