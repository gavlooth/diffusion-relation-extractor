//! Whole-source recurrent denoising with GPU-resident sampled tuple inventories.
//! Every round consumes one supplied semantic inventory `[R,H]`; learned tensor
//! shapes depend on H and circuit state width, never on relation IDs or R.
use std::sync::{Arc,OnceLock};
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{silu,log_softmax};
use dre_core::{BatchLayout,Precision,project};
use crate::read::mixed_matmul;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::field_state::{FieldReference, FieldState, SoftFieldParameters};
use crate::joint_circuit::{CircuitEvidence, JointCircuit, JointCircuitConfig, JointGoldEvents, PreparedSharedRoot, RelationDomains, SharedRootCircuit, SuppliedSpans};
use crate::plan::{SlotPlan, SlotTensors, float, int, boolean};
use crate::pointer::{PointerEndpoint, PointerHead, SourcePointerContext, position_features};
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};
use crate::triplet::{TripletCandidate,TripletValue,RawSpan,CONTINUOUS_FIELDS,indexed_uniform,probability_with_roundoff};
use crate::gpu_sampling::{GpuSamplingSource,GpuByteProjection};
#[path = "gpu_pool.rs"]
mod gpu_pool;
pub use gpu_pool::{CompactIndices,GpuCandidatePool,GpuCompactRecords,GpuFinalScores,GpuPoolScores};
#[path = "gpu_byte_evidence.rs"]
mod gpu_byte_evidence;
#[path = "gpu_scorer_replay.rs"]
pub(crate) mod gpu_scorer_replay;
use gpu_scorer_replay::GpuScorerReplay;
#[path = "pair_context.rs"]
mod pair_context;
use pair_context::SourcePrefix;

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
    #[config(default = 64)] pub circuit_states: usize,
    #[config(default = 64)] pub slot_chunk: usize,
}
impl TripletDenoiserConfig {
    pub fn query_count(tokens:usize)->usize {256usize.max(tokens.div_ceil(2)).next_power_of_two()}
    pub fn init(&self, device:&Device)->TripletDenoiser {
        assert!(self.hidden>1 && self.slot_chunk>0);
        let h=self.hidden;
        let square=||LinearConfig::new(h,h).init(device);
        let field=||LinearConfig::new(h,h).with_bias(false).init(device);
        let embedding=Initializer::Normal {mean:0.0,std:0.02};
        let sparse=SparseGlobalAttentionConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim);
        let step_embedding = EmbeddingConfig::new(TRIPLET_ROUNDS,h).init(device);
        let step_bias = Param::from_tensor(step_embedding.weight.val().slice([0..1]).reshape([h]).detach());
        TripletDenoiser {
            evidence_source:square(), evidence_start_key:square(), evidence_end_key:square(),
            relation_mask:embedding.init([h],device),
            evidence_start_mask:embedding.init([h],device), evidence_end_mask:embedding.init([h],device),
            relation_field:field(),subject_field:field(),object_field:field(), evidence_start_field:field(),evidence_end_field:field(),
            step_embedding, step_bias, soft_fields:SoftFieldParameters::new(device),
            graph_interaction:Initializer::Zeros.init([1],device), query_norm:RmsNormConfig::new(h).init(device),
            sparse_global_attention_1:SparseGlobalAttention1::new(&sparse,device),
            graph:GraphMixerConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim).with_graph_hidden(self.graph_hidden).with_precision(self.precision).init(device),
            sparse_global_attention_2:SparseGlobalAttention2::new(&sparse,device), head_norm:RmsNormConfig::new(h).init(device),
            relation_head:{
                let mut layer=field();
                layer.bias=Some(Initializer::Zeros.init([h],device));
                layer
            }, evidence_start_query:square(), evidence_end_query:square(),
            pointer_head:PointerHead::new(h,device), joint_circuit:JointCircuitConfig::new(h).with_states(self.circuit_states).init(device),
            source_query:embedding.init([h],device), source_query_position:field(),
            span_input:LinearConfig::new(3*h+8,h).init(device),
            tuple_input:{
                let mut layer=LinearConfig::new(5*h+8,4*h).init(device);
                layer.weight=layer.weight.map(|weight|{
                    let weight=Tensor::cat(vec![weight,Tensor::zeros([1,4*h],device)],0).detach();
                    if device.is_autodiff(){weight.require_grad()}else{weight}
                });
                layer
            },
            tuple_hidden:LinearConfig::new(4*h,h).init(device),
            pair_context_input:LinearConfig::new(3*h,4*h).with_bias(false).with_initializer(Initializer::Zeros).init(device),
            scoring_output:LinearConfig::new(h,1).with_initializer(Initializer::Zeros).init(device),
            evidence_output:LinearConfig::new(h,h).with_initializer(Initializer::Zeros).init(device),
            field_gates:Initializer::Zeros.init([CONTINUOUS_FIELDS],device),
            feedback_context_input:LinearConfig::new(h+40,32).init(device),
            feedback_context_output:LinearConfig::new(32,CONTINUOUS_FIELDS).with_initializer(Initializer::Zeros).init(device),
            relation_strength:EvidenceStrength::new(h,device),
            token_strength:EvidenceStrength::new(h,device),
            byte_strength:EvidenceStrength::new(h,device),
            root_input:LinearConfig::new(2*h+DOCUMENT_STATES,h).init(device),
            root_output:LinearConfig::new(h,self.circuit_states).with_initializer(Initializer::Zeros).init(device),
            root_prior:LinearConfig::new(h,DOCUMENT_STATES).with_initializer(Initializer::Zeros).init(device),
            hidden:h,states:self.circuit_states,slot_chunk:self.slot_chunk,mixed:self.precision==Precision::Bf16Mixed,
        }
    }
}

#[derive(Module, Debug)]
pub struct TripletDenoiser {
    pub evidence_source:Linear,pub evidence_start_key:Linear,pub evidence_end_key:Linear,
    pub relation_mask:Param<Tensor<1>>,
    pub evidence_start_mask:Param<Tensor<1>>,pub evidence_end_mask:Param<Tensor<1>>,
    pub relation_field:Linear,pub subject_field:Linear,pub object_field:Linear,
    pub evidence_start_field:Linear,pub evidence_end_field:Linear,
    pub step_embedding:Embedding,pub query_norm:RmsNorm,
    pub step_bias:Param<Tensor<1>>,pub soft_fields:SoftFieldParameters,pub graph_interaction:Param<Tensor<1>>,
    pub sparse_global_attention_1:SparseGlobalAttention1,pub graph:GraphMixer,pub sparse_global_attention_2:SparseGlobalAttention2,
    pub head_norm:RmsNorm,pub relation_head:Linear,pub evidence_start_query:Linear,pub evidence_end_query:Linear,
    pub pointer_head:PointerHead,pub joint_circuit:JointCircuit,
    pub source_query:Param<Tensor<1>>,pub source_query_position:Linear,
    pub span_input:Linear,pub tuple_input:Linear,pub tuple_hidden:Linear,pub evidence_output:Linear,pub scoring_output:Linear,
    pub pair_context_input:Linear,
    pub root_input:Linear,pub root_output:Linear,pub root_prior:Linear,
    pub field_gates:Param<Tensor<1>>,
    pub feedback_context_input:Linear,pub feedback_context_output:Linear,
    pub relation_strength:EvidenceStrength,pub token_strength:EvidenceStrength,pub byte_strength:EvidenceStrength,
    hidden:usize,states:usize,slot_chunk:usize,mixed:bool,
}

#[derive(Debug,Clone)]
pub struct TripletSourceCache {
    pub early_bank:SourceBank,pub final_bank:SourceBank,
    pub document_values:Tensor<2>,pub document_offsets:Vec<usize>,pub evidence_start_keys:Tensor<3>,pub evidence_end_keys:Tensor<3>,
    pub token_priors:Option<[Tensor<2>;4]>,
    pub span_prior:Option<(crate::span_prior::SpanPrior,crate::span_prior::SpanPriorCache)>,
    byte_source:OnceLock<Tensor<3>>,
    source_h_final:Tensor<3>,
    source_prefix:OnceLock<SourcePrefix>,
}
impl TripletSourceCache {
    fn source_prefix(&self,context:&SourcePointerContext)->&SourcePrefix {
        self.source_prefix.get_or_init(||SourcePrefix::new(self.source_h_final.clone(),context.document_ranges.iter().map(|ranges|ranges.as_slice())))
    }
}
#[derive(Debug,Clone)]
pub struct TripletEpisode {
    pub pool:GpuCandidatePool,
    /// Own exact marginals are detached GPU state, never training gold.
    pub previous_marginals:Option<([Tensor<3>;5],Tensor<4>)>,
    pub previous_hidden:Option<Tensor<3>>,
    pub field_maximum:Tensor<3>,
    pub field_entropy:Tensor<3>,
    pub repeats:Tensor<3>,
    pub root_summary:Tensor<3>,
    /// Mean own-circuit marginal maximum across the nine fields, not joint P.
    pub circuit_confidence:Tensor<3>,
    pub round:usize,
    pub no_relation:usize,
    pub document_keys:Vec<Vec<u64>>,
    pub logical_ids:Vec<usize>,
    relation_gold:Vec<Option<(usize,f32)>>,
    slot_documents:Vec<Option<usize>>,queries:usize,
}
#[derive(Debug,Clone)]
pub struct RoundFeedback {
    pub invalid_draws:Tensor<1,Int>,
    pub total_draws:usize,
    pub probability_clamps:usize,
}

impl TripletEpisode {
    /// Training-only relation evidence never enters own proposal/feedback state.
    pub fn set_relation_gold(&mut self,labels:&[Option<usize>],seed:u64)->Result<(),String>{
        if labels.len()!=self.pool.owners(){return Err("gold relation owner shape mismatch".into());}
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
    fn persist_marginals(&mut self,round:&TripletRound,relation:Tensor<3>,positive:[Tensor<3>;4],
        bytes:Tensor<4>,root_log:Tensor<3>) {
        let [batch,queries,_]=round.hidden.dims();let classes=round.context.byte_classes;
        let absent=relation.clone().slice([0..batch,0..queries,self.no_relation..self.no_relation+1]);
        let mut entropy=Vec::with_capacity(CONTINUOUS_FIELDS);let mut maximum=Vec::with_capacity(CONTINUOUS_FIELDS);
        let mut overlaps=Vec::with_capacity(CONTINUOUS_FIELDS);
        for field in 0..CONTINUOUS_FIELDS {
            let probability=if field==0{relation.clone()}else if field<5{positive[field-1].clone()}else{
                bytes.clone().slice([0..batch,0..queries,field-5..field-4,0..classes]).reshape([batch,queries,classes])
            };
            let logs=probability.clone().mask_fill(probability.clone().equal_elem(0.0),1.0).log();
            let mut uncertainty=(probability.clone()*logs).sum_dim(2).neg();let mut maxima=probability.clone().max_dim(2);
            if field!=0 {
                uncertainty=uncertainty-absent.clone()*absent.clone().mask_fill(absent.clone().equal_elem(0.0),1.0).log();
                maxima=maxima.clone().mask_where(absent.clone().greater(maxima),absent.clone());
            }
            let overlap=if let Some((previous,previous_bytes))=&self.previous_marginals {
                let prior=if field<5 {previous[field].clone()}else{
                    previous_bytes.clone().slice([0..batch,0..queries,field-5..field-4,0..classes]).reshape([batch,queries,classes])
                };
                (prior.inner()*probability).sum_dim(2)
            }else{Tensor::zeros([batch,queries,1],&relation.device())};
            overlaps.push(overlap);entropy.push(uncertainty);maximum.push(maxima);
        }
        let documents=root_log.dims()[1];let root_probability=root_log.clone().exp();
        let root_entropy=(root_probability.clone()*root_log.mask_fill(root_probability.clone().equal_elem(0.0),0.0)).sum_dim(2).neg();
        let indices:Vec<_>=(0..batch*queries).map(|owner|((owner/queries)*documents+self.slot_documents[owner].unwrap_or(0)) as i32).collect();
        let training=round.hidden.device().is_autodiff();
        let store=|tensor:Tensor<3>|if training{tensor.autodiff().detach()}else{tensor.detach()};
        self.root_summary=store(Tensor::cat(vec![root_entropy,root_probability.max_dim(2)],2).reshape([batch*documents,2])
            .select(0,int(indices,[batch*queries],&relation.device())).reshape([batch,queries,2]));
        self.field_entropy=store(Tensor::cat(entropy,2));self.field_maximum=store(Tensor::cat(maximum,2));
        let overlap=Tensor::cat(overlaps,2);
        self.repeats=store((self.repeats.clone().inner()+1.0)*overlap);
        self.circuit_confidence=self.field_maximum.clone().mean_dim(2).detach();
        self.previous_marginals=Some(([store(relation),store(positive[0].clone()),store(positive[1].clone()),
            store(positive[2].clone()),store(positive[3].clone())],if training{bytes.autodiff().detach()}else{bytes.detach()}));
        self.previous_hidden=Some(round.hidden.clone().detach());
        self.round+=1;
    }
}
#[derive(Debug)]
pub struct TripletRound {
    pub circuit:SharedRootCircuit,pub supplied:CircuitEvidence,
    /// Runtime semantic inventory, including EMPTY, in this call's relation order.
    pub relations:Tensor<2>,
    pub hidden:Tensor<3>,pub relation_logits:Tensor<3>,pub token_logits:[Tensor<3>;4],pub byte_queries:[Tensor<3>;4],
    pub feedback_strengths:Tensor<3>,
    pub field_gates:Tensor<3>,
    context:SourcePointerContext,byte_log_evidence:Option<Tensor<3>>,
    byte_source:Tensor<3>,
    byte_projection:OnceLock<Arc<GpuByteProjection>>,
    supplied_spans:Option<SuppliedSpans>,
    no_relation:usize,
    /// Own circuit excludes scheduled gold relation exposure. The MLP reads
    /// exact logP from its cached plain-backend view, not a feature VJP.
    own_circuit:Option<SharedRootCircuit>,
    supervised_relation_exposure:bool,
    prepared:OnceLock<Arc<PreparedSharedRoot>>,
    own_prepared:OnceLock<Arc<PreparedSharedRoot>>,
    decisions:OnceLock<Arc<PreparedSharedRoot>>,
    read_only:OnceLock<Arc<TripletRound>>,
    scorer_replay:OnceLock<GpuScorerReplay>,
}

impl Clone for TripletRound{
    fn clone(&self)->Self{
        // A clone may be used for a circuit intervention before its first loss.
        // Never carry the original round's prepared messages into that clone.
        Self{circuit:self.circuit.clone(),supplied:self.supplied.clone(),hidden:self.hidden.clone(),relations:self.relations.clone(),
            relation_logits:self.relation_logits.clone(),token_logits:self.token_logits.clone(),byte_queries:self.byte_queries.clone(),
            feedback_strengths:self.feedback_strengths.clone(),
            field_gates:self.field_gates.clone(),context:self.context.clone(),
            byte_log_evidence:self.byte_log_evidence.clone(),supplied_spans:self.supplied_spans.clone(),no_relation:self.no_relation,
            own_circuit:self.own_circuit.clone(),
            supervised_relation_exposure:self.supervised_relation_exposure,
            byte_source:self.byte_source.clone(),byte_projection:OnceLock::new(),
            prepared:OnceLock::new(),own_prepared:OnceLock::new(),decisions:OnceLock::new(),read_only:OnceLock::new(),scorer_replay:OnceLock::new()}
    }
}

impl TripletDenoiser {
    fn strengths_for_state(&self,hidden:Tensor<3>,state:&TripletEpisode,log_domains:Tensor<3>)->Tensor<3>{
        let [batch,queries,_]=hidden.dims();let owners=batch*queries;
        let active=state.pool.valid.clone().slice([0..owners,0..1]).float().reshape([batch,queries,1]);
        let mut strengths=Vec::with_capacity(3);
        for (range,network) in [(0..1,&self.relation_strength),(1..5,&self.token_strength),(5..9,&self.byte_strength)] {
            let fields=range.len();
            let slice=|tensor:&Tensor<3>|tensor.clone().slice([0..batch,0..queries,range.clone()]).reshape([owners,fields,1]);
            let scalar=|tensor:&Tensor<3>|tensor.clone().reshape([owners,1,1]).expand([owners,fields,1]);
            let metadata=Tensor::cat(vec![slice(&state.repeats),Tensor::full([owners,fields,1],state.round as f32,&hidden.device()),
                slice(&state.field_maximum),slice(&state.field_entropy),scalar(&state.circuit_confidence),
                scalar(&state.root_summary.clone().slice([0..batch,0..queries,0..1])),
                scalar(&state.root_summary.clone().slice([0..batch,0..queries,1..2])),slice(&log_domains)],2);
            let enabled=if state.round>0{active.clone()}else{
                let gold=state.relation_gold.iter().map(|gold|if range.start==0&&gold.is_some(){1.0}else{0.0}).collect();
                float(gold,[batch,queries,1],&hidden.device())
            };
            let enabled=if hidden.device().is_autodiff(){enabled.autodiff()}else{enabled};
            strengths.push(network.forward(hidden.clone(),metadata)*enabled);
        }
        Tensor::cat(strengths,2)
    }
    fn feedback_context(&self,hidden:Tensor<3>,state:&TripletEpisode,log_domains:Tensor<3>)->Tensor<3>{
        let [batch,queries,_]=hidden.dims();
        let metadata=Tensor::cat(vec![state.repeats.clone().clamp_max(3.0)/3.0,state.field_maximum.clone(),state.field_entropy.clone(),
            Tensor::full([batch,queries,1],state.round as f32/(TRIPLET_ROUNDS-1) as f32,&hidden.device()),
            state.circuit_confidence.clone(),state.root_summary.clone()],2);
        self.feedback_context_output.forward(silu(self.feedback_context_input.forward(Tensor::cat(vec![hidden,metadata,log_domains],2))))
    }
    fn feedback_log_domains(&self,state:&TripletEpisode,context:&SourcePointerContext,domains:&RelationDomains)->Tensor<3>{
        let batch=context.slot_documents.len();let queries=state.queries;let device=context.values.device();
        let mut values=Vec::with_capacity(batch*queries*CONTINUOUS_FIELDS);
        for row in 0..batch {for query in 0..queries {
            let Some(document)=context.slot_documents[row][query]else{values.extend([0.0;CONTINUOUS_FIELDS]);continue};
            let (first,last)=context.document_ranges[row][document];
            values.push((domains.labels(row,query).len().saturating_sub(1).max(1) as f32).ln());
            values.extend([(last-first+1) as f32;4].map(f32::ln));
            let byte_count=context.token_offsets[row].iter().filter_map(Option::as_ref).filter(|token|token.document==document)
                .map(|token|token.valid_offsets.len().saturating_sub(1).max(1)).max().unwrap_or(1) as f32;
            values.extend([byte_count.ln();4]);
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
            source_h_final:final_.clone(),source_prefix:OnceLock::new(),
            evidence_start_keys:project(&self.evidence_start_key,final_.clone(),self.mixed).mask_fill(missing.clone(),0.0),
            evidence_end_keys:project(&self.evidence_end_key,final_,self.mixed).mask_fill(missing,0.0),
            token_priors:None,span_prior:None,byte_source:OnceLock::new(),
        }
    }
    pub fn initial_state(&self,plan:&SlotPlan,no_relation:usize)->TripletEpisode {
        let device=self.source_query.val().device();
        let count=plan.batch()*plan.slots_per_row();let shape=[plan.batch(),plan.slots_per_row(),CONTINUOUS_FIELDS];
        TripletEpisode{pool:GpuCandidatePool::new(plan,no_relation,&self.source_query.val().inner().device()),round:0,no_relation,
            document_keys:(0..plan.batch()).map(|row|(0..plan.documents_in_row(row)).map(|document|document as u64).collect()).collect(),
            logical_ids:(0..count).map(|owner|plan.slot(owner/plan.slots_per_row(),owner%plan.slots_per_row()).map_or(0,|slot|slot.logical_id)).collect(),
            field_entropy:Tensor::zeros(shape,&device),field_maximum:Tensor::zeros(shape,&device),repeats:Tensor::zeros(shape,&device),
            root_summary:Tensor::zeros([plan.batch(),plan.slots_per_row(),2],&device),circuit_confidence:Tensor::zeros([plan.batch(),plan.slots_per_row(),1],&device),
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
    /// The shared H-dimensional tuple feature feeds both score and evidence heads.
    fn tuple_features(&self,features:Tensor<2>,pair_context:Tensor<2>)->Tensor<2>{
        silu(self.tuple_hidden.forward(silu(self.tuple_input.forward(features)+pair_context)))
    }
    fn native_pair_projection(&self,cache:&TripletSourceCache,context:&SourcePointerContext,
        records:&[(usize,TripletCandidate)],no_relation:usize)->pair_context::PairProjection {
        let n=records.len();let queries=context.slot_documents[0].len();let device=context.values.device();
        let mut spans=std::collections::BTreeMap::new();let mut ids=Vec::with_capacity(n*2);let mut addresses=Vec::with_capacity(n*8);
        for &(owner,candidate) in records {
            let row=owner/queries;let query=owner%queries;
            let (relation,tokens)=match candidate.value {
                TripletValue::Empty=>(no_relation,[0;4]),
                TripletValue::Fact{subject,relation,object}=>{
                    let a=Self::tuple_span(context,row,query,subject);let b=Self::tuple_span(context,row,query,object);
                    (relation,[a[2],a[3],b[2],b[3]])
                }
            };
            addresses.extend([row,owner,0,relation,tokens[0],tokens[1],tokens[2],tokens[3]].map(|v|v as i32));
            for role in 0..2 {
                let id=if relation==no_relation{0}else{
                    let next=spans.len()+1;*spans.entry((row,tokens[role*2],tokens[role*2+1])).or_insert(next)
                };
                ids.push(id as i32);
            }
        }
        pair_context::project_pairs(cache.source_prefix(context),&self.pair_context_input.weight.val(),
            &int(addresses,[n,8],&device),&boolean(vec![true;n],[n],&device),&int(ids,[n,2],&device),spans.len()+1,no_relation)
    }
    fn tuple_embeddings(&self,cache:&TripletSourceCache,context:&SourcePointerContext,round:&TripletRound,
        records:&[(usize,TripletCandidate)],no_relation:usize,pair_context:Tensor<2>)->Tensor<2> {
        use burn::tensor::IndexingUpdateOp;
        let slots=&round.hidden;let [batch,queries,h]=slots.dims();let n=records.len();let device=slots.device();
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
        let relation=round.relations.clone().select(0,int(relations,[n],&device));
        let slot=slots.clone().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
        let source=cache.document_values.clone().select(0,int(source_indices,[n],&device));
        let logp=round.candidate_log_probs(records).reshape([n,1]);
        let possible=logp.clone().not_equal_elem(f32::NEG_INFINITY);
        self.tuple_features(Tensor::cat(vec![subject,relation,object,slot,source,float(geometry,[n,8],&device),
            logp.mask_fill(possible.clone().bool_not(),0.0)],1),pair_context).mask_fill(possible.bool_not(),0.0)
    }
    /// Score public complete tuples through the same compact replay as the pool.
    /// Host records are source annotations or final public records, never proposals
    /// downloaded for selection. Gold rows do not enter persistent episode state.
    pub fn score_candidates(&self,cache:&TripletSourceCache,context:&SourcePointerContext,round:&TripletRound,
        records:&[(usize,TripletCandidate)],no_relation:usize)->Tensor<1>{
        assert_eq!(no_relation,round.no_relation);
        self.score_record_union(cache,context,round,None,records).supervised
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
        relations:&Tensor<2>,domains:&RelationDomains,state:&TripletEpisode,supplied_spans:Option<&[Vec<Vec<[usize;4]>>]>)->Result<TripletRound,String> {
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);let device=context.values.device();
        let _phase=dre_core::profile::phase("denoiser.round",||device.clone());
        if state.round>=TRIPLET_ROUNDS||state.pool.owners()!=batch*queries{return Err("triplet state shape or round mismatch".into());}
        let [labels,relation_hidden]=relations.dims();
        if labels==0||relation_hidden!=h||state.no_relation>=labels {
            return Err("runtime relation inventory shape or EMPTY index mismatch".into());
        }
        if let Some((fields,_))=&state.previous_marginals {
            if fields[0].dims()!=[batch,queries,labels] {
                return Err("recurrent relation inventory shape mismatch".into());
            }
        }
        let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let mut position=vec![0.0;batch*queries*h];
        for row in 0..batch {
            for (q,slot) in plan.rows()[row].iter().enumerate(){
                for (c,value) in position_features(slot.logical_id,h).enumerate(){position[(row*queries+q)*h+c]=value;}}}
        let identity=self.source_query_position.forward(float(position,[batch,queries,h],&device))+self.source_query.val().reshape([1,1,h]);
        let log_domains=self.feedback_log_domains(state,context,domains);
        let conditioning=self.feedback_context(state.previous_hidden.clone().unwrap_or_else(||identity.clone()),state,log_domains.clone());
        let gates=self.field_gates.val().reshape([1,1,CONTINUOUS_FIELDS])
            +conditioning.clone().slice([0..batch,0..queries,0..9]);
        let mut neural=Tensor::zeros([batch,queries,h],&device);
        if let Some((fields,bytes))=&state.previous_marginals{
            neural=neural+fields[0].clone().matmul(relations.clone().unsqueeze_dim::<3>(0))
                *gates.clone().slice([0..batch,0..queries,0..1]);
            for field in 0..4{
                let expected=context.products.expected(fields[field+1].clone(),context.values.clone());
                neural=neural+expected*gates.clone().slice([0..batch,0..queries,field+1..field+2]);
                let byte=bytes.clone().slice([0..batch,0..queries,field..field+1,0..context.byte_classes])
                    .reshape([batch,queries,context.byte_classes]).matmul(context.offset_features.clone().unsqueeze_dim::<3>(0));
                neural=neural+byte*gates.clone().slice([0..batch,0..queries,field+5..field+6]);
            }
        }
        // Original masked query assembly is retained exactly at zero new-input residual.
        let relation=project(&self.relation_field,self.relation_mask.val().reshape([1,1,h]),self.mixed);
        let pointer_masks=self.pointer_head.masks.val();
        let subject=project(&self.subject_field,(pointer_masks.clone().slice([0..1])+pointer_masks.clone().slice([1..2])).reshape([1,1,h])*0.5,self.mixed);
        let object=project(&self.object_field,(pointer_masks.clone().slice([2..3])+pointer_masks.slice([3..4])).reshape([1,1,h])*0.5,self.mixed);
        let evidence=project(&self.evidence_start_field,self.evidence_start_mask.val().reshape([1,1,h]),self.mixed)
            +project(&self.evidence_end_field,self.evidence_end_mask.val().reshape([1,1,h]),self.mixed);
        let step=self.step_embedding.forward(Tensor::<2,Int>::full([batch,queries],state.round as i64,&device));
        let query=self.query_norm.forward(identity+relation+subject+object+evidence+step+neural).mask_fill(invalid.clone(),0.0);
        let mut round=self.from_query(plan,slots,cache,context,relations,domains,query,state.no_relation,None)?;
        round.feedback_strengths=self.strengths_for_state(round.hidden.clone(),state,log_domains);
        round.field_gates=gates;
        round.supervised_relation_exposure=state.relation_gold.iter().any(Option::is_some);
        let base=round.circuit.clone();
        let weights=round.feedback_weights(state,labels)?;
        // Own weighting/preparation has one evaluation path regardless of
        // scheduled supervision. Gold is a separate loss-only circuit fork.
        let own=base.weighted(&weights,state.no_relation);
        round.own_circuit=Some(own.clone());
        round.circuit=if round.supervised_relation_exposure {
            own.relation_fork(&base,round.relation_weights(state,labels,true)?)
        }else{own};
        if let Some(spans)=supplied_spans {
            let supplied=round.prepare_supplied_spans(spans,state.no_relation)?;
            round.circuit=round.circuit.with_supplied_spans(Some(supplied.clone()));
            round.own_circuit=round.own_circuit.map(|own|own.with_supplied_spans(Some(supplied.clone())));
            round.supplied_spans=Some(supplied);
        }
        Ok(round)
    }

    fn from_query(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,query:Tensor<3>,no_relation:usize,interaction:Option<Tensor<1>>)->Result<TripletRound,String>{
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);let device=context.values.device();
        let labels=relations.dims()[0];let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let ranges:Vec<_>=(0..queries).step_by(self.slot_chunk).map(|start|start..(start+self.slot_chunk).min(queries)).collect();
        let early=Tensor::cat(ranges.iter().map(|range|self.sparse_global_attention_1.forward(query.clone().slice([0..batch,range.clone()]),&cache.early_bank,slots.outside_document(range.clone()))).collect(),1);
        let mixed=match interaction {
            Some(gamma)=>self.graph.forward_with_interaction(early,slots,gamma),
            None=>self.graph.forward(early,slots),
        }.mask_fill(invalid.clone(),0.0);
        let hidden=Tensor::cat(ranges.iter().map(|range|self.head_norm.forward(self.sparse_global_attention_2.forward(mixed.clone().slice([0..batch,range.clone()]),&cache.final_bank,slots.outside_document(range.clone())))).collect(),1).mask_fill(invalid,0.0);
        let mut pointer=self.pointer_head.features(hidden.clone(),context,0..queries);
        if let Some(priors)=&cache.token_priors {
            for field in 0..4{pointer.token[field]=(pointer.token[field].clone()+priors[field].clone().unsqueeze_dim::<3>(1))
                .mask_fill(context.outside.clone(),f32::NEG_INFINITY);}
        }
        let relation_logits=domains.mask_logits(project(&self.relation_head,hidden.clone(),self.mixed)
            .reshape([batch*queries,h]).matmul(relations.clone().swap_dims(0,1))
            .div_scalar((h as f64).sqrt()).reshape([batch,queries,labels]));
        let supplied=CircuitEvidence {values:Tensor::zeros([batch,queries,5],&device),known:boolean(vec![false;batch*queries*5],[batch,queries,5],&device)};
        let tables=self.joint_circuit.endpoint_tables(context);
        let call=self.joint_circuit.call(hidden.clone(),relation_logits.clone(),&pointer.token,&tables,relations,domains,&slots.slot_valid,&supplied);
        let (summary,slot_summary)=Self::root_summaries(plan,&hidden);
        let delta=self.root_delta(hidden.clone(),slot_summary);
        let circuit=call.with_document_root(self.root_prior.forward(summary),delta);
        let source_projection=||context.values.clone().reshape([batch*(context.none+1),h])
            .matmul(context.offset_features.clone().swap_dims(0,1)).div_scalar((h as f64).sqrt())
            .reshape([batch,context.none+1,context.byte_classes]);
        let byte_source=if device.is_autodiff(){source_projection()}else{cache.byte_source.get_or_init(source_projection).clone()};
        Ok(TripletRound{circuit,supplied,hidden,relations:relations.clone(),relation_logits,token_logits:pointer.token,byte_queries:pointer.byte_queries,
            feedback_strengths:Tensor::zeros([batch,queries,9],&device),field_gates:Tensor::zeros([batch,queries,9],&device),context:context.clone(),byte_log_evidence:None,
            byte_source,byte_projection:OnceLock::new(),supervised_relation_exposure:false,supplied_spans:None,no_relation,
            own_circuit:None,prepared:OnceLock::new(),own_prepared:OnceLock::new(),decisions:OnceLock::new(),read_only:OnceLock::new(),scorer_replay:OnceLock::new()})
    }

    /// Shared denoising operation: no step/noise input and no sampled commitment.
    pub fn step(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&FieldState,reference:&FieldReference,
        supplied_spans:Option<&[Vec<Vec<[usize;4]>>]>)->Result<TripletRound,String>{
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);let device=context.values.device();
        if state.relation.dims()!=[batch,queries,relations.dims()[0]]||relations.dims()[1]!=h
            ||state.no_relation>=relations.dims()[0]||state.byte.dims()!=[batch,queries,4,context.byte_classes]
            ||state.token.iter().any(|field|field.dims()!=[batch,queries,context.none+1]){
            return Err("soft state/source/inventory shape mismatch".into());
        }
        let visibility=self.soft_fields.visibility(state);
        let field_visibility=|field|visibility.clone().slice([0..batch,0..queries,field..field+1]);
        let identity=self.source_query_position.forward(reference.positions())+self.source_query.val().reshape([1,1,h]);
        let relation_rho=field_visibility(0);
        let relation=project(&self.relation_field,
            self.relation_mask.val().reshape([1,1,h])*(relation_rho.clone().neg()+1.0)
                +state.relation.clone().matmul(relations.clone().unsqueeze_dim::<3>(0))*relation_rho,self.mixed);
        let masks=self.pointer_head.masks.val();let e=state.inactive();
        let mut endpoints=Vec::with_capacity(4);
        for field in 0..4{
            let rho=field_visibility(field+1);
            let expected=context.products.expected(state.token[field].clone(),context.values.clone())
                +e.clone()*self.pointer_head.none.val().reshape([1,1,h]);
            let bytes=state.byte.clone().slice([0..batch,0..queries,field..field+1,0..context.byte_classes])
                .reshape([batch,queries,context.byte_classes]).matmul(context.offset_features.clone().unsqueeze_dim::<3>(0));
            endpoints.push(masks.clone().slice([field..field+1]).reshape([1,1,h])*(rho.clone().neg()+1.0)
                +expected*rho+bytes*field_visibility(field+5));
        }
        let subject=project(&self.subject_field,(endpoints[0].clone()+endpoints[1].clone())*0.5,self.mixed);
        let object=project(&self.object_field,(endpoints[2].clone()+endpoints[3].clone())*0.5,self.mixed);
        let evidence=project(&self.evidence_start_field,self.evidence_start_mask.val().reshape([1,1,h]),self.mixed)
            +project(&self.evidence_end_field,self.evidence_end_mask.val().reshape([1,1,h]),self.mixed);
        let query=self.query_norm.forward(identity+relation+subject+object+evidence+self.step_bias.val().reshape([1,1,h]))
            .mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2),0.0);
        let document_slots=reference.slots(slots);
        let mut step=self.from_query(plan,&document_slots,cache,context,relations,domains,query,state.no_relation,Some(self.graph_interaction.val()))?;
        // Exact supplied components are conditioned once, never added again as soft evidence.
        let strengths=(self.soft_fields.strengths(batch,queries)*visibility).mask_fill(state.exact_mask(),0.0);
        let exact=state.exact_indices();
        let strength=|field|strengths.clone().slice([0..batch,0..queries,field..field+1]);
        let token_reference=reference.token_marginal();let byte_reference=reference.byte_marginal();
        let positive=e.neg()+1.0;let owners=batch*queries;let classes=context.byte_classes;let width=context.none+1;
        let mut byte_weights=(state.byte.clone()-byte_reference.unsqueeze_dim::<4>(2)*positive.clone().unsqueeze_dim::<4>(2))
            *strengths.clone().slice([0..batch,0..queries,5..9]).reshape([batch,queries,4,1]);
        if let Some(indices)=&exact{
            let values=Tensor::<1,Int>::arange(0..classes as i64,&device).reshape([1,1,classes]);let mut fields=Vec::with_capacity(4);
            for field in 0..4{
                let selected=indices.clone().slice([0..batch,0..queries,field+5..field+6]);
                let hard=Tensor::zeros([batch,queries,classes],&device).mask_fill(values.clone().not_equal(selected.clone()),f32::NEG_INFINITY);
                let soft=byte_weights.clone().slice([0..batch,0..queries,field..field+1,0..classes]).reshape([batch,queries,classes]);
                fields.push(soft.mask_where(selected.greater_equal_elem(0).expand([batch,queries,classes]),hard).unsqueeze_dim::<4>(2));
            }
            byte_weights=Tensor::cat(fields,2);
        }
        let byte_weights=byte_weights.reshape([owners,4,classes]);step.byte_log_evidence=Some(byte_weights.clone());
        let projection=step.byte_projection();
        let effective=gpu_byte_evidence::integrate(projection.query.clone(),projection.source.clone(),byte_weights.permute([1,0,2]),
            context.byte_outside.clone().float(),context.outside.clone().float().reshape([owners,width]));
        let mut weights=std::array::from_fn(|_|None);
        let mut relation_weights=(state.relation.clone()-1.0)*strength(0);
        if let Some(indices)=&exact{
            let selected=indices.clone().slice([0..batch,0..queries,0..1]);let labels=relations.dims()[0];
            let values=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]);
            let hard=Tensor::zeros([batch,queries,labels],&device).mask_fill(values.not_equal(selected.clone()),f32::NEG_INFINITY);
            relation_weights=relation_weights.mask_where(selected.greater_equal_elem(0).expand([batch,queries,labels]),hard);
        }
        weights[0]=Some(relation_weights);
        for field in 0..4{
            let mut token_weights=(state.token[field].clone()-token_reference.clone()*positive.clone())*strength(field+1);
            if let Some(indices)=&exact{
                let selected=indices.clone().slice([0..batch,0..queries,field+1..field+2]);
                let values=Tensor::<1,Int>::arange(0..width as i64,&device).reshape([1,1,width]);
                let hard=Tensor::zeros([batch,queries,width],&device).mask_fill(values.not_equal(selected.clone()),f32::NEG_INFINITY);
                token_weights=token_weights.mask_where(selected.greater_equal_elem(0).expand([batch,queries,width]),hard);
            }
            weights[field+1]=Some(token_weights+effective.clone().slice([field..field+1,0..owners,0..width]).reshape([batch,queries,width]));
        }
        step.circuit=step.circuit.weighted(&weights,state.no_relation);
        if let Some(spans)=supplied_spans{
            let supplied=step.prepare_supplied_spans(spans,state.no_relation)?;
            step.circuit=step.circuit.with_supplied_spans(Some(supplied.clone()));step.supplied_spans=Some(supplied);
        }
        Ok(step)
    }
}


impl TripletRound {
    /// Exact circuit predictions, detached from the denoising pass and without sampling side effects.
    pub fn predicted_state(&self)->FieldState{
        let sampling=self.read_only_own();let prepared=sampling.prepared();
        let (relation_log,_)=prepared.conditional_log_marginals(false);
        let (positive_log,_)=prepared.conditional_branch_token_log_marginals();
        let span_log=prepared.supplied_positive_span_log_marginals();
        let bytes=sampling.positive_byte_marginals(&positive_log,span_log.as_ref());
        let attached_device=self.hidden.device().is_autodiff();
        let convert=|x:Tensor<3>|if attached_device{x.autodiff()}else{x};
        FieldState::predicted(convert(relation_log.exp()),positive_log.map(|log|convert(log.exp())),
            if attached_device{bytes.autodiff()}else{bytes},self.no_relation)
    }

    pub fn byte_projection(&self)->&GpuByteProjection {
        self.byte_projection.get_or_init(|| {
            let [batch,queries,h]=self.hidden.dims();let owners=batch*queries;
            let query=Tensor::cat(self.byte_queries.iter().map(|query|query.clone().reshape([owners,h])
                .matmul(self.context.offset_features.clone().swap_dims(0,1)).div_scalar((h as f64).sqrt())).collect(),0)
                .reshape([4,owners,self.context.byte_classes]);
            Arc::new(GpuByteProjection{query,source:self.byte_source.clone()})
        }).as_ref()
    }
    /// Replace a diagnostic/intervention circuit before evaluation without
    /// retaining own-message caches from the original circuit.
    pub fn replace_circuit(&mut self,circuit:SharedRootCircuit) {
        // Identity weighting registers the branch label without conditioning
        // away EMPTY or changing this circuit's full event measure.
        self.circuit=circuit.weighted(&[None,None,None,None,None],self.no_relation);
        self.own_circuit=None;self.supervised_relation_exposure=false;
        self.prepared=OnceLock::new();self.own_prepared=OnceLock::new();self.decisions=OnceLock::new();self.read_only=OnceLock::new();self.scorer_replay=OnceLock::new();
    }
    fn own_prepared_arc(&self)->&Arc<PreparedSharedRoot> {
        self.own_prepared.get_or_init(||Arc::new(self.own_circuit.as_ref().unwrap_or(&self.circuit).prepared(&self.supplied)))
    }
    /// Reuse exact same-round attached messages across every loss. Circuit and
    /// supplied evidence are finalized by round() before this cache is accessed.
    fn prepared_arc(&self)->&Arc<PreparedSharedRoot>{
        if !self.supervised_relation_exposure{return self.own_prepared_arc();}
        self.prepared.get_or_init(||Arc::new(self.circuit.prepared_relation_fork(self.own_prepared_arc().as_ref())))
    }
    pub fn prepared(&self)->&PreparedSharedRoot{self.prepared_arc().as_ref()}
    /// The differentiable own circuit remains available for likelihood APIs;
    /// scorer features use `read_only_own` before doing any raw-event work.
    pub fn prepared_own(&self)->&PreparedSharedRoot {self.own_prepared_arc().as_ref()}
    fn decisions_arc(&self)->&Arc<PreparedSharedRoot>{
        self.decisions.get_or_init(||{
            if !self.hidden.device().is_autodiff(){return self.own_prepared_arc().clone();}
            Arc::new(self.own_prepared_arc().without_autodiff())
        })
    }
    /// Matching, advance and duplicate decisions share one non-autodiff message
    /// graph. No decision-only computation is recorded on the training tape.
    pub fn prepared_decisions(&self)->&PreparedSharedRoot{self.decisions_arc().as_ref()}
    fn read_only_own(&self)->&TripletRound {
        if !self.hidden.device().is_autodiff()&&!self.supervised_relation_exposure{return self;}
        self.read_only.get_or_init(||Arc::new(self.without_autodiff())).as_ref()
    }
    fn scorer_replay(&self,model:&TripletDenoiser,cache:&TripletSourceCache,context:&SourcePointerContext)->&GpuScorerReplay {
        self.scorer_replay.get_or_init(||GpuScorerReplay::new(model,cache,context,&self.hidden,&self.relations,self.no_relation))
    }
    pub fn without_autodiff(&self)->Self{
        let decisions=self.decisions_arc().clone();
        let projection=self.byte_projection();
        Self{circuit:self.own_circuit.as_ref().unwrap_or(&self.circuit).without_autodiff(),supplied:CircuitEvidence{values:self.supplied.values.clone().inner(),known:self.supplied.known.clone().inner()},
            hidden:self.hidden.clone().inner(),relations:self.relations.clone().inner(),relation_logits:self.relation_logits.clone().inner(),token_logits:self.token_logits.clone().map(Tensor::inner),
            byte_queries:self.byte_queries.clone().map(Tensor::inner),feedback_strengths:self.feedback_strengths.clone().inner(),
            field_gates:self.field_gates.clone().inner(),
            context:self.context.without_autodiff(),byte_log_evidence:self.byte_log_evidence.clone().map(Tensor::inner),
            byte_source:self.byte_source.clone().inner(),byte_projection:OnceLock::from(Arc::new(GpuByteProjection {
                query:projection.query.clone().inner(),source:projection.source.clone().inner()})),
            supplied_spans:self.supplied_spans.as_ref().map(|spans|SuppliedSpans{spans:spans.spans.clone(),role_log_factors:spans.role_log_factors.clone().map(Tensor::inner),no_relation:spans.no_relation}),
            no_relation:self.no_relation,own_circuit:None,supervised_relation_exposure:false,prepared:OnceLock::from(decisions.clone()),
            own_prepared:OnceLock::from(decisions.clone()),decisions:OnceLock::from(decisions),read_only:OnceLock::new(),scorer_replay:OnceLock::new()}
    }
    fn relation_weights(&self,state:&TripletEpisode,relations:usize,include_gold:bool)->Result<Option<Tensor<3>>,String>{
        let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();
        let strength=self.feedback_strengths.clone().slice([0..batch,0..queries,0..1]);
        let mut weights=if let Some((previous,_))=&state.previous_marginals {
            strength.clone()*(previous[0].clone()-1.0)
        }else{Tensor::zeros([batch,queries,relations],&device)};
        if include_gold&&state.relation_gold.iter().any(Option::is_some) {
            if state.relation_gold.iter().flatten().any(|(label,_)|*label>=relations){return Err("gold relation outside label domain".into());}
            let labels=int(state.relation_gold.iter().map(|gold|gold.map_or(0,|(label,_)|label as i32)).collect(),[batch,queries,1],&device);
            let levels=float(state.relation_gold.iter().map(|gold|gold.map_or(0.0,|(_,level)|level)).collect(),[batch,queries,1],&device);
            let center=Tensor::<1,Int>::arange(0..relations as i64,&device).reshape([1,1,relations]).equal(labels);
            let gold=(strength.detach()*levels).neg().expand([batch,queries,relations]).mask_fill(center,0.0);
            let exposed=boolean(state.relation_gold.iter().map(Option::is_some).collect(),[batch,queries,1],&device);
            weights=weights.mask_where(exposed,gold);
        }
        Ok(Some(weights))
    }
    fn feedback_weights(&mut self,state:&TripletEpisode,relations:usize)->Result<[Option<Tensor<3>>;5],String>{
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;let width=self.context.none+1;let classes=self.context.byte_classes;
        let mut result=std::array::from_fn(|_|None);result[0]=self.relation_weights(state,relations,false)?;
        let Some((previous,bytes))=&state.previous_marginals else{return Ok(result)};
        let weights=((bytes.clone()-1.0)*self.feedback_strengths.clone().slice([0..batch,0..queries,5..9]).reshape([batch,queries,4,1]))
            .reshape([owners,4,classes]);
        self.byte_log_evidence=Some(weights.clone());
        let projection=self.byte_projection();
        let effective=gpu_byte_evidence::integrate(projection.query.clone(),projection.source.clone(),weights.permute([1,0,2]),self.context.byte_outside.clone().float(),
            self.context.outside.clone().float().reshape([owners,width]));
        for field in 0..4 {
            let token=self.feedback_strengths.clone().slice([0..batch,0..queries,field+1..field+2])*(previous[field+1].clone()-1.0);
            result[field+1]=Some(token+effective.clone().slice([field..field+1,0..owners,0..width]).reshape([batch,queries,width]));
        }
        Ok(result)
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
    /// Host event identities use the same full-inventory conditioning dedup and
    /// grouped byte adjoints as compact GPU records.
    fn raw_byte_point_log_probs(&self,points:&[[usize;4]])->Tensor<1> {
        let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();let count=points.len();
        if count==0{return Tensor::zeros([0],&device);}
        let width=self.context.none+1;let classes=self.context.byte_classes;
        assert!(points.iter().all(|point|point[0]<4&&point[1]<batch*queries&&point[2]<width&&point[3]<classes));
        let column=|field|int(points.iter().map(|point|point[field] as i32).collect(),[count],&device);
        self.byte_projection().point_log_probs(&self.context,column(1),column(0),column(2),column(3),
            Tensor::<1,Int>::ones([count],&device).not_equal_elem(0),self.byte_log_evidence.as_ref())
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
            let n=groups.len();
            let (indices,offsets)=crate::circuit_event_reduce::host_layout(&groups,segments,&device);
            crate::circuit_event_reduce::reduce(crate::circuit_log::LogValue::from_tensor(scores.reshape([n,1])),
                indices,offsets,int(groups,[n],&device)).value().reshape([segments])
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
    /// Attached exact likelihood for selected compact raw tuples. The source
    /// index is immutable microbatch metadata shared with pool scoring.
    pub fn selected_raw_tuple_nll(&self,sampling:&GpuSamplingSource,owners:&Tensor<1,Int>,
        relations:&Tensor<1,Int>,raw_spans:&Tensor<2,Int>)->Tensor<1> {
        let count=owners.dims()[0];let device=self.hidden.device();
        if count==0{return Tensor::zeros([0],&device);}
        sampling.raw_event_log_probs(self.prepared(),owners,relations,raw_spans,
            &owners.clone().greater_equal_elem(0),self.byte_projection(),&self.context,
            self.byte_log_evidence.as_ref(),self.no_relation).neg()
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
    fn proposed_byte_marginals(&self,token_logs:&[Tensor<3>;4])->Tensor<4>{
        let [batch,queries,_]=self.hidden.dims();let owners=batch*queries;
        let classes=self.context.byte_classes;let width=self.context.none+1;let device=self.hidden.device();
        let projection=self.byte_projection();
        let query=projection.query.clone();let source=projection.source.clone();
        let token_mass=Tensor::cat(token_logs.to_vec(),0).reshape([4,owners,width]).exp();
        let mut bounds=Vec::with_capacity(owners*2);
        for owner in 0..owners {
            let row=owner/queries;let query=owner%queries;
            if let Some(document)=self.context.slot_documents[row][query] {
                let (first,last)=self.context.document_ranges[row][document];bounds.extend([first as i64,last as i64]);
            }else{bounds.extend([0,-1]);}
        }
        let weights=self.byte_log_evidence.clone().unwrap_or_else(||Tensor::zeros([owners,4,classes],&device)).permute([1,0,2]);
        let bounds=Tensor::<2,Int>::from_data(TensorData::new(bounds,[owners,2]),(&device,burn::tensor::DType::I64));
        crate::byte_contraction::contract(query,source,token_mass,weights,self.context.byte_outside.clone().float(),bounds)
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
}


#[cfg(all(test,feature="cuda"))]
fn stable_logsumexp<const D:usize>(values:Tensor<D>,axis:usize)->Tensor<D> {
    let maximum=values.clone().detach().max_dim(axis);
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let maximum=maximum.mask_fill(absent.clone(),0.0);
    ((values-maximum.clone()).exp().sum_dim(axis).log()+maximum).mask_fill(absent,f32::NEG_INFINITY)
}

impl TripletDenoiser {
    fn propose(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,seed:u64,round_index:usize)->Result<RoundFeedback,String>{
        let [batch,queries,_]=round.hidden.dims();
        if state.round!=round_index||round.no_relation!=state.no_relation{return Err("feedback round or relation identity mismatch".into());}
        let sampling=round.read_only_own();let device=sampling.hidden.device();
        let documents=state.document_keys.iter().map(Vec::len).max().unwrap_or(0);
        let mut roots=vec![0.5f32;batch*documents];let mut uniforms=vec![0.5f32;batch*queries*5];
        let mut byte_uniforms=vec![0.5f32;batch*queries*TRIPLET_DRAWS*4];let mut total=0;
        for row in 0..batch {
            for document in 0..state.document_keys[row].len(){roots[row*documents+document]=indexed_uniform(seed,state.document_keys[row][document],round_index,0,0,0);}
            for query in 0..queries {if let Some(document)=context.slot_documents[row][query] {
                let owner=row*queries+query;total+=TRIPLET_DRAWS;
                for field in 0..5 {uniforms[owner*5+field]=indexed_uniform(seed,state.document_keys[row][document],round_index,state.logical_ids[owner],0,field+1);}
                for draw in 0..TRIPLET_DRAWS {for field in 0..4 {
                    byte_uniforms[(owner*TRIPLET_DRAWS+draw)*4+field]=indexed_uniform(seed,state.document_keys[row][document],round_index,state.logical_ids[owner],draw,field+8);
                }}
            }}
        }
        let draws=sampling.prepared().sample_positive_stratified(&float(roots,[batch,documents],&device),
            &float(uniforms,[batch,queries,5],&device),TRIPLET_DRAWS,state.no_relation);
        let source=state.pool.sampling_source(&sampling.context,sampling.supplied_spans.as_ref().map(|supplied|supplied.spans.as_slice()))?;
        let proposals=source.sample(&draws,sampling.byte_projection(),&sampling.context,
            &float(byte_uniforms,[batch,queries,TRIPLET_DRAWS,4],&device),sampling.byte_log_evidence.as_ref());
        let invalid=(proposals.valid.clone().int().sum().neg()+total as i64).reshape([1]);
        let (feature_tokens,feature_bytes)=source.canonical_span_addresses(&proposals.raw_spans);
        state.pool.append_canonical(proposals,feature_tokens,feature_bytes);
        Ok(RoundFeedback{invalid_draws:invalid,total_draws:total,probability_clamps:0})
    }
    /// Append all valid own proposals and persist detached circuit marginals.
    /// Retained candidates are neither scored nor assigned exact history logP.
    pub fn advance(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,
        seed:u64,round_index:usize)->Result<RoundFeedback,String>{
        let report=self.propose(round,context,state,seed,round_index)?;
        let sampling=round.read_only_own();let prepared=sampling.prepared();
        let (relation_log,_)=prepared.conditional_log_marginals(false);
        let (positive_log,_)=prepared.conditional_branch_token_log_marginals();
        let span_log=prepared.supplied_positive_span_log_marginals();
        let bytes=sampling.positive_byte_marginals(&positive_log,span_log.as_ref());
        state.persist_marginals(round,relation_log.exp(),positive_log.map(|log|log.exp()),bytes,prepared.root_log_posterior());
        Ok(report)
    }
}

impl TripletRound {
    /// Public probabilities are downloaded only for final published records;
    /// exact current own logP also enters the shared MLP as a tensor feature.
    pub fn candidate_probabilities(&self,records:&mut [(usize,TripletCandidate)])->Result<usize,String>{
        if records.is_empty(){return Ok(0);}
        let own=self.read_only_own();
        let (gold,aliases)=own.candidate_events(records);
        let (nll,count)=own.prepared_decisions().event_nll_with_log_factors_and_roundoff(&gold,&own.raw_log_factors(&gold,&aliases));
        // Two base-65536 digits preserve the exact integer count even beyond
        // FP32's consecutive-integer range, in the same probability readback.
        let upper=count.clone()/65536;let lower=count-upper.clone()*65536;
        let packed=Tensor::cat(vec![upper.float(),lower.float(),nll],0);
        let values=dre_core::profile::host_readback("triplet_candidate_probability",||
            packed.to_data().try_to_vec::<f32>()).map_err(|error|format!("{error:?}"))?;
        let mut clamps=(values[0] as usize)*65536+values[1] as usize;
        for ((_,candidate),&value) in records.iter_mut().zip(&values[2..]){
            let (probability,clamped)=probability_with_roundoff((-(value as f64)).exp())?;
            clamps+=usize::from(clamped);candidate.probability=Some(probability);
        }
        Ok(clamps)
    }
    fn candidate_events(&self,records:&[(usize,TripletCandidate)])->(JointGoldEvents,Vec<Vec<[usize;4]>>) {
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
        (JointGoldEvents::from_host(event_owners,values,groups,known,records.len(),&device),aliases)
    }
    /// Exact current own event feature, evaluated read-only before any event
    /// graph is built. MLP input weights learn; this feature has no circuit VJP.
    pub fn candidate_log_probs(&self,records:&[(usize,TripletCandidate)])->Tensor<1> {
        if records.is_empty(){return Tensor::zeros([0],&self.hidden.device());}
        let own=self.read_only_own();
        let (gold,aliases)=own.candidate_events(records);
        let logp=own.prepared_own().event_nll_with_log_factors(&gold,&own.raw_log_factors(&gold,&aliases)).neg();
        if self.hidden.device().is_autodiff(){logp.autodiff().detach()}else{logp}
    }
}

impl TripletDenoiser {
    /// The final round adds the same sixteen proposals. There is no exhaustive
    /// raw mode and no next-round marginal work after the final inventory.
    pub fn finish(&self,round:&TripletRound,context:&SourcePointerContext,cache:&TripletSourceCache,state:&mut TripletEpisode,
        seed:u64)->Result<(RoundFeedback,GpuPoolScores),String> {
        let report=self.finish_inventory(round,context,state,seed)?;
        let scores=self.score_candidate_pool(cache,context,round,&state.pool);
        Ok((report,scores))
    }
    /// Seal inference history before constructing the loss-only gold union.
    /// Training scores that union once; extraction scores the retained pool.
    pub fn finish_inventory(&self,round:&TripletRound,context:&SourcePointerContext,state:&mut TripletEpisode,
        seed:u64)->Result<RoundFeedback,String>{
        if state.round+1!=TRIPLET_ROUNDS||round.no_relation!=state.no_relation{return Err("terminal round or relation identity mismatch".into());}
        let round_index=state.round;
        let report=self.propose(round,context,state,seed,round_index)?;
        state.round+=1;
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
        let pairs=if records.is_empty(){None}else{Some(self.native_pair_projection(cache,context,&records,no_relation))};
        for (tile_index,tile) in records.chunks(512).enumerate() {let n=tile.len();let first=tile_index*512;
            let pairs=pairs.as_ref().expect("nonempty evidence records");
            let projected=pairs.values.clone().select(0,pairs.ids.clone().slice([first..first+n]));
            tuple=tuple.select_assign(0,int(tile.iter().map(|(owner,_)|*owner as i32).collect(),[n],&device),
                self.tuple_embeddings(cache,context,round,tile,no_relation,projected),IndexingUpdateOp::Assign);
        }
        let feature=round.hidden.clone()+self.evidence_output.forward(tuple).reshape([batch,queries,h]);
        let outside=context.outside.clone().slice([0..batch,0..queries,0..context.none]);
        let score=|query:Tensor<3>,keys:Tensor<3>| {
            if self.mixed {
                context.products.scores(query.cast(burn::tensor::DType::BF16),keys.cast(burn::tensor::DType::BF16)).cast(burn::tensor::DType::F32)
            } else { context.products.scores(query,keys) }
        };
        let start=(score(project(&self.evidence_start_query,feature.clone(),self.mixed),cache.evidence_start_keys.clone())/(h as f64).sqrt()).mask_fill(outside.clone(),f32::NEG_INFINITY);
        let end=(score(project(&self.evidence_end_query,feature,self.mixed),cache.evidence_end_keys.clone())/(h as f64).sqrt()).mask_fill(outside,f32::NEG_INFINITY);
        (start,end)
    }
}

#[cfg(test)]
#[path = "triplet_head_tests.rs"]
mod tests;
