//! Soft-masked denoising (docs/soft_masked_diffusion_design.md §B1, §B2) and exact circuit
//! proposal/readout operations. Each step reads one masked state and document-local slots.
use std::sync::{Arc,OnceLock};
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid,silu,softplus};
use dre_core::{BatchLayout,Precision,project};
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::field_state::{FieldReference, MaskedState};
use crate::joint_circuit::{CircuitEvidence, JointCircuit, JointCircuitConfig, JointGoldEvents, PreparedSharedRoot, RelationDomains, SharedRootCircuit, SuppliedSpans};
use crate::plan::{SlotPlan, SlotTensors, float, int, boolean};
use crate::pointer::{PointerEndpoint, PointerHead, SourcePointerContext};
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};
use crate::triplet::{TripletCandidate,TripletValue,RawSpan,indexed_uniform,probability_with_roundoff};
use crate::gpu_sampling::{CanonicalByteEvidence,GpuSamplingSource,GpuByteProjection};
#[path = "gpu_pool.rs"]
mod gpu_pool;
pub use gpu_pool::{CompactIndices,GpuCandidatePool,GpuCompactRecords,GpuPoolScores};
#[path = "gpu_byte_evidence.rs"]
pub(crate) mod gpu_byte_evidence;
#[path = "pair_context.rs"]
mod pair_context;
use pair_context::SourcePrefix;
#[path = "triplet_completion.rs"]
mod triplet_completion;
#[path = "triplet_logflow.rs"]
mod triplet_logflow;
#[path = "triplet_count.rs"]
mod triplet_count;
#[path = "leave_one_out.rs"]
mod leave_one_out;
pub use triplet_count::CountSlots;
pub use leave_one_out::{Change,ConditionalScores};

/// K, the number of masked-diffusion calls (owner 2026-11-16).
pub const TRIPLET_STEPS: usize = 12;
pub const TRIPLET_DRAWS: usize = 40;
pub const OUTPUT_DRAWS: usize = 160;
pub const DOCUMENT_STATES: usize = 16;
pub fn output_draws(call:usize)->usize {
    assert!(call<TRIPLET_STEPS);
    let base=OUTPUT_DRAWS/TRIPLET_STEPS;let extra=OUTPUT_DRAWS%TRIPLET_STEPS;
    base+usize::from(call>=TRIPLET_STEPS-extra)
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
/// Initial S1 Eq.(3) scalars (ω_s, ω_a, ω_b) per family (relation, endpoint), design §B1.
/// ω_s = 0.5, the midpoint from which Adam moves either way; it departs from S1's 1e-6
/// (`transparency_head.py:23–33`, init_scale 0 through logit with eps 1e-6), which assumes
/// ~10⁵ steps at rate 1e-2 to travel the 13.8 logits; this run has ~2,000 left (2026-11-20).
/// ω_a = −10/LB, ω_b = LB/2 by S1 App. B.2's rule, LB the 5% quantile of −H of the first-pass
/// soft masks, measured per family at the converted start-7992 (one-update probe at step 7993,
/// `soft_mask_entropy_bound`, 2026-11-20): relation LB = −3.3 (50 fields), endpoint LB = −1.8
/// (204 fields); S1's GPT-2 value was LB = −1.5.
pub const SOFT_MASK_INITIAL:[[f64;3];2]=[[0.5,10.0/3.3,-1.65],[0.5,10.0/1.8,-0.9]];
impl TripletDenoiserConfig {
    pub fn query_count(tokens:usize)->usize {256usize.max(tokens.div_ceil(2)).next_power_of_two()}
    pub fn init(&self, device:&Device)->TripletDenoiser {
        assert!(self.hidden>1 && self.slot_chunk>0);
        let h=self.hidden;
        let square=||LinearConfig::new(h,h).init(device);
        let field=||LinearConfig::new(h,h).with_bias(false).init(device);
        // Raw parameters of SOFT_MASK_INITIAL: ω_s = σ(scale), ω_a = softplus, ω_b = −softplus.
        let scalar=|value:f64|Initializer::Constant {value}.init([1],device);
        let soft_mask=|[scale,steepness,centre]:[f64;3]|[scalar((scale/(1.0-scale)).ln()),scalar(steepness.exp_m1().ln()),
            scalar((-centre).exp_m1().ln())];
        let embedding=Initializer::Normal {mean:0.0,std:0.02};
        let sparse=SparseGlobalAttentionConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim);
        let step_bias = Initializer::Normal {mean:0.0,std:0.02}.init([h],device);
        TripletDenoiser {
            evidence_source:square(), evidence_start_key:square(), evidence_end_key:square(),
            relation_mask:embedding.init([h],device),
            inactive_endpoint:embedding.init([4,h],device),
            evidence_start_mask:embedding.init([h],device), evidence_end_mask:embedding.init([h],device),
            relation_field:field(),subject_field:field(),object_field:field(), evidence_start_field:field(),evidence_end_field:field(),
            soft_mask_relation:soft_mask(SOFT_MASK_INITIAL[0]),soft_mask_endpoint:soft_mask(SOFT_MASK_INITIAL[1]),
            soft_evidence:Initializer::Zeros.init([2],device),
            step_bias,
            graph_interaction:Initializer::Constant { value:0.1 }.init([1],device), query_norm:RmsNormConfig::new(h).init(device),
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
            evidence_output:LinearConfig::new(h,h).with_initializer(Initializer::Zeros).init(device),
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
    pub inactive_endpoint:Param<Tensor<2>>,
    pub evidence_start_mask:Param<Tensor<1>>,pub evidence_end_mask:Param<Tensor<1>>,
    pub relation_field:Linear,pub subject_field:Linear,pub object_field:Linear,
    /// S1 Eq.(3) soft-mask strength per family (relation, endpoint): raw (scale, steepness,
    /// offset) with ω_s = σ(scale), ω_a = softplus(steepness), ω_b = −softplus(offset).
    pub soft_mask_relation:[Param<Tensor<1>>;3],pub soft_mask_endpoint:[Param<Tensor<1>>;3],
    /// Soft-evidence strength κ per family (relation, endpoint), design §B2 item 3 (owner requirement).
    pub soft_evidence:Param<Tensor<1>>,
    pub evidence_start_field:Linear,pub evidence_end_field:Linear,
    pub query_norm:RmsNorm,
    pub step_bias:Param<Tensor<1>>,pub graph_interaction:Param<Tensor<1>>,
    pub sparse_global_attention_1:SparseGlobalAttention1,pub graph:GraphMixer,pub sparse_global_attention_2:SparseGlobalAttention2,
    pub head_norm:RmsNorm,pub relation_head:Linear,pub evidence_start_query:Linear,pub evidence_end_query:Linear,
    pub pointer_head:PointerHead,pub joint_circuit:JointCircuit,
    pub source_query:Param<Tensor<1>>,pub source_query_position:Linear,
    pub span_input:Linear,pub tuple_input:Linear,pub tuple_hidden:Linear,pub evidence_output:Linear,
    pub pair_context_input:Linear,
    pub root_input:Linear,pub root_output:Linear,pub root_prior:Linear,
    hidden:usize,states:usize,slot_chunk:usize,mixed:bool,
}

#[derive(Debug,Clone)]
struct EvidenceSourceCache {
    document_values:Tensor<2>,
    start_keys:Tensor<3>,
    end_keys:Tensor<3>,
}

#[derive(Debug,Clone)]
pub struct TripletSourceCache {
    pub early_bank:SourceBank,pub final_bank:SourceBank,
    document_offsets:Vec<usize>,
    pub token_priors:Option<[Tensor<2>;4]>,
    pub span_prior:Option<(crate::span_prior::SpanPrior,crate::span_prior::SpanPriorCache)>,
    byte_source:OnceLock<Tensor<3>>,
    source_h_final:Tensor<3>,
    document_lengths:Vec<Vec<usize>>,
    source_missing:Tensor<3,Bool>,
    evidence:OnceLock<EvidenceSourceCache>,
    source_prefix:OnceLock<SourcePrefix>,
    sampling:OnceLock<Arc<GpuSamplingSource>>,
}
impl TripletSourceCache {
    fn source_prefix(&self,context:&SourcePointerContext)->&SourcePrefix {
        self.source_prefix.get_or_init(||SourcePrefix::new(self.source_h_final.clone(),context.document_ranges.iter().map(|ranges|ranges.as_slice())))
    }
    /// The sampling index is per slot owner; a new slot set (H048) builds its own.
    pub fn reset_slot_metadata(&mut self) { self.sampling=OnceLock::new(); }
}
#[derive(Debug,Clone)]
pub struct StepFeedback {
    pub invalid_draws:Tensor<1,Int>,
    /// Mutually exclusive random-draw rejections: token/byte support, raw
    /// boundary/order/document, supplied inventory, unavailable positive draw.
    pub rejection_counts:Tensor<1,Int>,
    /// Valid distinct positive (slot, raw tuple) events after this step.
    pub valid_unique_candidates:Tensor<1,Int>,
    pub modal_attempts:usize,
    pub valid_modal_proposals:Tensor<1,Int>,
    pub total_draws:usize,
    pub probability_clamps:usize,
}

#[derive(Debug)]
pub struct TripletStep {
    pub circuit:SharedRootCircuit,pub supplied:CircuitEvidence,
    /// Runtime semantic inventory, including EMPTY, in this call's relation order.
    pub relations:Tensor<2>,
    pub hidden:Tensor<3>,pub relation_logits:Tensor<3>,pub token_logits:[Tensor<3>;4],pub byte_queries:[Tensor<3>;4],
    /// `[B,Q,5]`: 1 where the field is revealed or supplied.
    pub revealed:Tensor<3>,
    /// `[B,Q,5]` S1 strength λ the query used; zero on revealed fields and without a soft mask.
    pub soft_mask_strength:Option<Tensor<3>>,
    context:SourcePointerContext,byte_log_evidence:Option<CanonicalByteEvidence>,
    sampling_source:Arc<GpuSamplingSource>,
    conditioning:Option<Arc<Vec<[Option<usize>;5]>>>,
    /// The call's circuit before any field weight, and the soft-evidence unary `[B,Q,·]` per field
    /// it adds on hidden fields: the leave-one-out queries re-weight it without hard evidence.
    unweighted:Option<SharedRootCircuit>,unary:Option<[Tensor<3>;5]>,
    flow_reference:Option<FieldReference>,
    flow_relation_supports:Option<Arc<Vec<Arc<Vec<usize>>>>>,
    byte_source:Tensor<3>,
    byte_projection:OnceLock<Arc<GpuByteProjection>>,
    supplied_spans:Option<SuppliedSpans>,
    no_relation:usize,
    prepared:OnceLock<Arc<PreparedSharedRoot>>,
    decisions:OnceLock<Arc<PreparedSharedRoot>>,
    read_only:OnceLock<Arc<TripletStep>>,
}

impl Clone for TripletStep{
    fn clone(&self)->Self{
        // A clone may be used for a circuit intervention before its first loss.
        // Never carry the original step's prepared messages into that clone.
        Self{circuit:self.circuit.clone(),supplied:self.supplied.clone(),hidden:self.hidden.clone(),relations:self.relations.clone(),
            relation_logits:self.relation_logits.clone(),token_logits:self.token_logits.clone(),byte_queries:self.byte_queries.clone(),
            revealed:self.revealed.clone(),soft_mask_strength:self.soft_mask_strength.clone(),context:self.context.clone(),
            byte_log_evidence:self.byte_log_evidence.clone(),supplied_spans:self.supplied_spans.clone(),no_relation:self.no_relation,
            sampling_source:self.sampling_source.clone(),
            conditioning:self.conditioning.clone(),unweighted:self.unweighted.clone(),unary:self.unary.clone(),flow_reference:self.flow_reference.clone(),
            flow_relation_supports:self.flow_relation_supports.clone(),
            byte_source:self.byte_source.clone(),byte_projection:OnceLock::new(),
            prepared:OnceLock::new(),decisions:OnceLock::new(),read_only:OnceLock::new()}
    }
}

impl TripletDenoiser {
    pub fn prepare(&self,h_early:Tensor<3>,h_final:Tensor<3>,layout:&BatchLayout)->TripletSourceCache {
        let _phase=dre_core::profile::phase("denoiser.prepare",||h_final.device());
        let missing=layout.valid.clone().lower_elem(0.5);
        let early=h_early.mask_fill(missing.clone(),0.0);
        let final_=h_final.mask_fill(missing.clone(),0.0);
        let mut documents=0;
        let document_offsets=layout.host.documents_per_row().iter().map(|lengths|{
            let offset=documents;documents+=lengths.len();offset
        }).collect();
        TripletSourceCache {
            early_bank:self.sparse_global_attention_1.project_bank(early),
            final_bank:self.sparse_global_attention_2.project_bank(final_.clone()),
            document_offsets,document_lengths:layout.host.documents_per_row().to_vec(),
            source_h_final:final_,source_missing:missing,evidence:OnceLock::new(),source_prefix:OnceLock::new(),
            token_priors:None,span_prior:None,byte_source:OnceLock::new(),sampling:OnceLock::new(),
        }
    }
    /// Matching and reverse prefixes never consume evidence features. Keep their
    /// source projections off those paths and preserve the original mean order.
    fn evidence_source_cache<'a>(&self,cache:&'a TripletSourceCache)->&'a EvidenceSourceCache {
        cache.evidence.get_or_init(|| {
            let mut means=Vec::new();
            for (row,lengths) in cache.document_lengths.iter().enumerate() {
                let mut first=0;
                for &length in lengths {
                    means.push(cache.source_h_final.clone().slice([row..row+1,first..first+length])
                        .mean_dim(1).reshape([1,self.hidden]));
                    first+=length;
                }
            }
            EvidenceSourceCache {
                document_values:project(&self.evidence_source,Tensor::cat(means,0),self.mixed),
                start_keys:project(&self.evidence_start_key,cache.source_h_final.clone(),self.mixed)
                    .mask_fill(cache.source_missing.clone(),0.0),
                end_keys:project(&self.evidence_end_key,cache.source_h_final.clone(),self.mixed)
                    .mask_fill(cache.source_missing.clone(),0.0),
            }
        })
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
    /// The H-dimensional tuple feature conditions the public evidence-span head.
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
    fn tuple_embeddings(&self,cache:&TripletSourceCache,context:&SourcePointerContext,step:&TripletStep,
        records:&[(usize,TripletCandidate)],no_relation:usize,pair_context:Tensor<2>)->Tensor<2> {
        use burn::tensor::IndexingUpdateOp;
        let slots=&step.hidden;let [batch,queries,h]=slots.dims();let n=records.len();let device=slots.device();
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
        let relation=step.relations.clone().select(0,int(relations,[n],&device));
        let slot=slots.clone().reshape([batch*queries,h]).select(0,int(owners,[n],&device));
        let source=self.evidence_source_cache(cache).document_values.clone().select(0,int(source_indices,[n],&device));
        let logp=step.candidate_log_probs(records).reshape([n,1]);
        let possible=logp.clone().not_equal_elem(f32::NEG_INFINITY);
        self.tuple_features(Tensor::cat(vec![subject,relation,object,slot,source,float(geometry,[n,8],&device),
            logp.mask_fill(possible.clone().bool_not(),0.0)],1),pair_context).mask_fill(possible.bool_not(),0.0)
    }
    /// Document summaries average the slots that carry a state (all real slots unless the
    /// H049 phase-2 reference names the materialised ones), so unmaterialised rows never move the root.
    fn root_summaries(plan:&SlotPlan,hidden:&Tensor<3>,materialised:Option<&[bool]>)->(Tensor<3>,Tensor<3>){
        let [batch,queries,h]=hidden.dims();let device=hidden.device();
        let documents=(0..batch).map(|row|plan.documents_in_row(row)).max().unwrap_or(0);
        let mut summaries=Vec::new();let mut per_slot=Vec::with_capacity(batch*queries);
        for row in 0..batch{
            let mut row_summary=Vec::new();
            for document in 0..documents{
                let ids:Vec<i32>=plan.rows()[row].iter().enumerate().filter(|(query,slot)|slot.document==document
                    &&materialised.is_none_or(|flags|flags[row*queries+query])).map(|(query,_)|query as i32).collect();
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

    fn from_query(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,query:Tensor<3>,no_relation:usize,interaction:Option<Tensor<1>>,
        supplied_spans:Option<&[Vec<Vec<[usize;4]>>]>,materialised:Option<&[bool]>)->Result<TripletStep,String>{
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
        let (summary,slot_summary)=Self::root_summaries(plan,&hidden,materialised);
        let delta=self.root_delta(hidden.clone(),slot_summary);
        let circuit=call.with_document_root(self.root_prior.forward(summary),delta);
        let source_projection=||context.values.clone().reshape([batch*(context.none+1),h])
            .matmul(context.offset_features.clone().swap_dims(0,1)).div_scalar((h as f64).sqrt())
            .reshape([batch,context.none+1,context.byte_classes]);
        let byte_source=if device.is_autodiff(){source_projection()}else{cache.byte_source.get_or_init(source_projection).clone()};
        if cache.sampling.get().is_none(){
            let _=cache.sampling.set(Arc::new(GpuSamplingSource::new(context,supplied_spans)?));
        }
        Ok(TripletStep{circuit,supplied,hidden,relations:relations.clone(),relation_logits,token_logits:pointer.token,byte_queries:pointer.byte_queries,
            revealed:Tensor::zeros([batch,queries,5],&device),soft_mask_strength:None,context:context.clone(),byte_log_evidence:None,
            sampling_source:cache.sampling.get().expect("initialized source metadata").clone(),
            conditioning:None,unweighted:None,unary:None,flow_reference:None,flow_relation_supports:None,
            byte_source,byte_projection:OnceLock::new(),supplied_spans:None,no_relation,
            prepared:OnceLock::new(),decisions:OnceLock::new(),read_only:OnceLock::new()})
    }

    /// One denoiser and circuit pass at a masked state, the same in training and extraction.
    /// Query (design §B1): a revealed or supplied field reads its value embedding E_f(v); a
    /// hidden field reads (1 − λ_f) E_MASK,f + λ_f Σ_v m_f(v) E_f(v) with the state's soft mask m
    /// and λ from S1 Eq.(3); no soft mask is pure E_MASK. Circuit (§B2): revealed and supplied
    /// fields are exact hard evidence; hidden fields are summed by the circuit.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,
        supplied_spans:Option<&[Vec<Vec<[usize;4]>>]>)->Result<TripletStep,String>{
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);
        let (labels,width,classes)=(relations.dims()[0],context.none+1,context.byte_classes);
        if state.owners()!=batch*queries||relations.dims()[1]!=h||state.no_relation>=labels {
            return Err("masked state/source/inventory shape mismatch".into());
        }
        let device=context.values.device();let no_relation=state.no_relation;
        let revealed=state.revealed_mask().float();
        let column=|value:&Tensor<3>,field:usize|value.clone().slice([0..batch,0..queries,field..field+1]);
        // Detached values on this step's device kind (a first pass may run without autodiff).
        let mask=state.soft_mask().map(|mask|mask.for_device(device.is_autodiff()));let mask=mask.as_ref();
        let lambda=match mask {
            Some(mask)=>{
                if mask.relation.dims()!=[batch,queries,labels]||mask.byte.dims()!=[batch,queries,4,classes]
                    ||mask.token.iter().any(|token|token.dims()!=[batch,queries,width]) {
                    return Err("soft mask differs from the slot set".into());
                }
                let present=float(mask.present.iter().map(|&present|if present {1.0} else {0.0}).collect(),[batch,queries,1],&device);
                let entropy=mask.entropy.clone();
                let lambda=Tensor::cat(vec![soft_mask_strength(&self.soft_mask_relation,entropy.clone().slice([0..batch,0..queries,0..1])),
                    soft_mask_strength(&self.soft_mask_endpoint,entropy.slice([0..batch,0..queries,1..5]))],2);
                Some(lambda*present*(revealed.clone().neg()+1.0))
            }
            None=>None,
        };
        let strength=|field:usize|lambda.as_ref().map_or_else(||Tensor::<3>::zeros([batch,queries,1],&device),|lambda|column(lambda,field));
        let (relation_value,token_value,byte_value,inactive_value)=state.revealed_inputs();
        let identity=self.source_query_position.forward(reference.positions())+self.source_query.val().reshape([1,1,h]);
        // A hidden field's E_MASK weight is (1 − r)(1 − λ) = 1 − r − λ, since λ = 0 where r = 1.
        let (r,l)=(column(&revealed,0),strength(0));
        let relation_mass=match mask {Some(mask)=>relation_value*r.clone()+mask.relation.clone()*l.clone(),None=>relation_value*r.clone()};
        let relation=project(&self.relation_field,self.relation_mask.val().reshape([1,1,h])*((r+l).neg()+1.0)
            +relation_mass.matmul(relations.clone().unsqueeze_dim::<3>(0)),self.mixed);
        let masks=self.pointer_head.masks.val();
        let mut endpoints=Vec::with_capacity(4);
        for field in 0..4{
            let (r,l)=(column(&revealed,field+1),strength(field+1));
            let byte=|bytes:&Tensor<4>|bytes.clone().slice([0..batch,0..queries,field..field+1,0..classes]).reshape([batch,queries,classes]);
            let (mut token,mut bytes,mut inactive)=(token_value[field].clone()*r.clone(),byte(&byte_value)*r.clone(),column(&inactive_value,field)*r.clone());
            if let Some(mask)=mask {
                // ⊥ under the soft mask is EMPTY: the endpoint's inactive mass is P_m(EMPTY).
                token=token+mask.token[field].clone()*l.clone();bytes=bytes+byte(&mask.byte)*l.clone();
                inactive=inactive+column(&mask.relation,no_relation)*l.clone();
            }
            endpoints.push(masks.clone().slice([field..field+1]).reshape([1,1,h])*((r+l).neg()+1.0)
                +context.products.expected(token,context.values.clone())
                +inactive*self.inactive_endpoint.val().slice([field..field+1]).reshape([1,1,h])
                +bytes.matmul(context.offset_features.clone().unsqueeze_dim::<3>(0)));
        }
        let subject=project(&self.subject_field,(endpoints[0].clone()+endpoints[1].clone())*0.5,self.mixed);
        let object=project(&self.object_field,(endpoints[2].clone()+endpoints[3].clone())*0.5,self.mixed);
        let evidence=project(&self.evidence_start_field,self.evidence_start_mask.val().reshape([1,1,h]),self.mixed)
            +project(&self.evidence_end_field,self.evidence_end_mask.val().reshape([1,1,h]),self.mixed);
        let query=identity+relation+subject+object+evidence+self.step_bias.val().reshape([1,1,h]);
        let query=self.query_norm.forward(query)
            .mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2),0.0);
        let document_slots=reference.slots(slots);
        let mut step=self.from_query(plan,&document_slots,cache,context,relations,domains,query,no_relation,
            Some(self.graph_interaction.val()),supplied_spans,reference.materialised())?;
        // Revealed and supplied fields: exact indicator evidence (S2 App. F.1 Eq.(22)).
        let owners=batch*queries;
        let (mut relation_weights,pair_weights)=state.hard_evidence();let maximum=pair_weights.dims()[3];
        let byte_weights=step.sampling_source.canonical_byte_evidence(pair_weights.reshape([owners,4,maximum]));
        let projection=step.byte_projection();
        let effective=gpu_byte_evidence::integrate(projection.query.clone(),projection.source.clone(),
            byte_weights.log_weights.clone().permute([1,0,2]),byte_weights.source_aliases.clone(),byte_weights.owner_ranges.clone(),
            context.byte_outside.clone().float(),context.outside.clone().float().reshape([owners,width]));
        step.byte_log_evidence=Some(byte_weights);
        let mut endpoint_weights:[Tensor<3>;4]=std::array::from_fn(|field|effective.clone().slice([field..field+1,0..owners,0..width]).reshape([batch,queries,width]));
        // Soft evidence (design §B2 item 3): the exact product of the per-field unaries m_f^{κλ_f}.
        let unary=match (mask,&lambda) {
            (Some(mask),Some(lambda))=>Some(soft_evidence_unary(mask,lambda.clone(),self.soft_evidence.val(),no_relation)),
            _=>None,
        };
        if let Some(unary)=&unary {
            relation_weights=relation_weights+unary[0].clone();
            for (field,weights) in endpoint_weights.iter_mut().enumerate() {*weights=weights.clone()+unary[field+1].clone();}
        }
        let mut weights=std::array::from_fn(|_|None);
        weights[0]=Some(relation_weights);
        for (field,endpoint) in endpoint_weights.into_iter().enumerate() {weights[field+1]=Some(endpoint);}
        step.unweighted=Some(step.circuit.clone());step.unary=unary;
        step.circuit=step.circuit.weighted(&weights,no_relation);
        step.revealed=revealed;step.soft_mask_strength=lambda;
        step.conditioning=state.canonical_conditioning().map(|fields|Arc::new(fields.to_vec()));
        step.flow_reference=Some(reference.clone());
        step.flow_relation_supports=Some(state.canonical_relation_supports().clone());
        if let Some(spans)=supplied_spans{
            let supplied=step.prepare_supplied_spans(spans,no_relation)?;
            step.circuit=step.circuit.with_supplied_spans(Some(supplied.clone()));step.supplied_spans=Some(supplied);
        }
        Ok(step)
    }
    /// The soft-mask path's scalars: the six S1 Eq.(3) scalars and the soft-evidence strengths.
    pub fn soft_mask_ids(&self)->Vec<burn::module::ParamId> {
        self.soft_mask_relation.iter().chain(&self.soft_mask_endpoint).map(|parameter|parameter.id)
            .chain(std::iter::once(self.soft_evidence.id)).collect()
    }
}

/// Soft evidence of design §B2 item 3: log u_f(v) = κ_fam λ_f log m_f(v) on every field, the
/// exact product of the per-field unaries. λ is zero on revealed and supplied fields and on owners
/// without a soft row, so the term vanishes there and wherever the soft mask is closed. An
/// endpoint's ⊥ mass is P_m(EMPTY), and ⊥ is reached only through the relation's EMPTY value, so
/// the four endpoints' ⊥ factors go on that entry, as hard evidence sends EMPTY to ⊥; tokens take
/// their own log mass. A value without mass under m lies outside the guess's support and gets the
/// neutral factor (log u = 0). Returns the relation `[B,Q,R]` and four endpoint `[B,Q,T+1]` terms.
pub fn soft_evidence_unary(mask:&SoftMask,lambda:Tensor<3>,kappa:Tensor<1>,no_relation:usize)->[Tensor<3>;5] {
    let [batch,queries,labels]=mask.relation.dims();
    let column=|field:usize|lambda.clone().slice([0..batch,0..queries,field..field+1]);
    let log=|p:Tensor<3>|{let zero=p.clone().lower_equal_elem(0.0);p.clamp_min(f32::MIN_POSITIVE).log().mask_fill(zero,0.0)};
    let (relation_kappa,endpoint_kappa)=(kappa.clone().slice([0..1]).reshape([1,1,1]),kappa.slice([1..2]).reshape([1,1,1]));
    let empty=log(mask.relation.clone().slice([0..batch,0..queries,no_relation..no_relation+1]));
    let bottoms=(1..5).map(column).reduce(|a,b|a+b).expect("four endpoints");
    let onehot=Tensor::<1,Int>::arange(0..labels as i64,&mask.relation.device()).reshape([1,1,labels]).equal_elem(no_relation as i64).float();
    let relation=log(mask.relation.clone())*column(0)*relation_kappa+onehot*(empty*bottoms*endpoint_kappa.clone());
    let [subject_start,subject_end,object_start,object_end]:[Tensor<3>;4]=
        std::array::from_fn(|field|log(mask.token[field].clone())*column(field+1)*endpoint_kappa.clone());
    [relation,subject_start,subject_end,object_start,object_end]
}

/// (ω_s, ω_a, ω_b) of S1 Eq.(3) from the raw parameters: ω_s = σ(scale) ∈ [0,1],
/// ω_a = softplus ≥ 0, ω_b = −softplus ≤ 0 (S1 App. B.1), each `[1]`.
pub fn soft_mask_scalars(parameters:&[Param<Tensor<1>>;3])->[Tensor<1>;3] {
    [sigmoid(parameters[0].val()),softplus(parameters[1].val(),1.0),softplus(parameters[2].val(),1.0).neg()]
}

/// λ(H) = ω_s σ(ω_a(−H − ω_b)) of S1 Eq.(3), elementwise on entropies.
pub fn soft_mask_strength(parameters:&[Param<Tensor<1>>;3],entropy:Tensor<3>)->Tensor<3> {
    let [scale,steepness,centre]=soft_mask_scalars(parameters).map(|value|value.reshape([1,1,1]));
    sigmoid((entropy.neg()-centre)*steepness)*scale
}

/// S1's soft mask (design §B1): the circuit marginals of a prediction, as relation probabilities
/// `[B,Q,R]` including EMPTY (every endpoint's ⊥ mass), the endpoints' positive-branch token
/// `[B,Q,T+1]` and byte `[B,Q,4,C]` masses, each field's entropy `[B,Q,5]` and the owners that
/// carry one. Detached; training's first pass and extraction's previous call build it with the
/// same `TripletStep::soft_mask`.
#[derive(Debug,Clone)]
pub struct SoftMask {pub relation:Tensor<3>,pub token:[Tensor<3>;4],pub byte:Tensor<4>,pub entropy:Tensor<3>,pub present:Arc<Vec<bool>>}
impl SoftMask {
    /// The rows of another slot set: `rows[owner]` names the owner of `self` read there; `None`
    /// carries no soft mask.
    pub fn carried(&self,rows:&[Option<usize>],batch:usize,queries:usize)->Self {
        assert_eq!(rows.len(),batch*queries,"one row per owner of the slot set");
        let device=self.relation.device();
        let [old_batch,old_queries,labels]=self.relation.dims();let old=old_batch*old_queries;
        let width=self.token[0].dims()[2];let classes=self.byte.dims()[3];
        let index=int(rows.iter().map(|row|row.unwrap_or(0) as i32).collect(),[rows.len()],&device);
        let keep=float(rows.iter().map(|row|if row.is_some() {1.0} else {0.0}).collect(),[rows.len(),1],&device);
        let take=|value:Tensor<2>|value.select(0,index.clone())*keep.clone();
        Self {relation:take(self.relation.clone().reshape([old,labels])).reshape([batch,queries,labels]),
            token:self.token.clone().map(|token|take(token.reshape([old,width])).reshape([batch,queries,width])),
            byte:take(self.byte.clone().reshape([old,4*classes])).reshape([batch,queries,4,classes]),
            entropy:take(self.entropy.clone().reshape([old,5])).reshape([batch,queries,5]),
            present:Arc::new(rows.iter().map(|row|row.is_some_and(|old|self.present[old])).collect())}
    }
    /// No soft mask for every owner whose flag is false.
    pub fn kept(&self,keep:&[bool])->Self {
        let [batch,queries,_]=self.relation.dims();
        self.carried(&keep.iter().enumerate().map(|(owner,&kept)|kept.then_some(owner)).collect::<Vec<_>>(),batch,queries)
    }
    /// This mask with `previous`'s row for every field flagged in `hold` (`[owner][field]`, same
    /// slot set) where `previous` has one: a field revealed at the call that computed `self` has
    /// an indicator there, so a re-masked field keeps the marginal last computed while it was
    /// hidden (design §B4 step 5). The endpoint's ⊥ mass stays the relation row's EMPTY.
    pub fn held(&self,previous:&SoftMask,hold:&[[bool;5]])->Self {
        let [batch,queries,labels]=self.relation.dims();let owners=batch*queries;
        assert!(hold.len()==owners&&previous.present.len()==owners,"one hold flag set per owner of the slot set");
        let device=self.relation.device();
        let flags=|field:usize|float(hold.iter().zip(previous.present.iter())
            .map(|(hold,&present)|if hold[field]&&present {1.0} else {0.0}).collect(),[batch,queries,1],&device);
        let mix=|new:Tensor<3>,old:Tensor<3>,flag:Tensor<3>|new*(flag.clone().neg()+1.0)+old*flag;
        let token=std::array::from_fn(|field|mix(self.token[field].clone(),previous.token[field].clone(),flags(field+1)));
        let classes=self.byte.dims()[3];
        let byte_flags=Tensor::cat((1..5).map(|field|flags(field).reshape([batch,queries,1,1])).collect(),2);
        let byte=self.byte.clone()*(byte_flags.clone().neg()+1.0).expand([batch,queries,4,classes])
            +previous.byte.clone()*byte_flags.expand([batch,queries,4,classes]);
        let entropy_flags=Tensor::cat((0..5).map(flags).collect(),2);
        Self {relation:mix(self.relation.clone(),previous.relation.clone(),flags(0).expand([batch,queries,labels])),token,byte,
            entropy:mix(self.entropy.clone(),previous.entropy.clone(),entropy_flags),present:self.present.clone()}
    }
    /// The same values on this device kind, never on a gradient path.
    pub fn for_device(&self,autodiff:bool)->Self {
        fn lift<const D:usize>(value:Tensor<D>,autodiff:bool)->Tensor<D> {
            if autodiff {value.inner().autodiff().detach()} else {value.inner()}
        }
        Self {relation:lift(self.relation.clone(),autodiff),token:self.token.clone().map(|token|lift(token,autodiff)),
            byte:lift(self.byte.clone(),autodiff),entropy:lift(self.entropy.clone(),autodiff),present:self.present.clone()}
    }
}

impl TripletStep {
    /// This call's circuit marginals (its count view's, where one is used) as the next soft mask:
    /// detached, present on every real owner. Entropies are over each field's circuit support:
    /// the relation inventory incl. EMPTY, and {⊥} ∪ source tokens incl. NONE for an endpoint
    /// (the circuit's endpoint variable; the byte choice inside a token is not counted).
    pub fn soft_mask(&self)->SoftMask {
        let (relation,token,byte)=self.marginals();
        fn finite<const D:usize>(value:Tensor<D>)->Tensor<D> {let value=value.inner();value.clone().mask_fill(value.is_finite().bool_not(),0.0)}
        let (relation,token,byte)=(finite(relation),token.map(finite),finite(byte));
        let [batch,queries,_]=relation.dims();
        let entropy=|p:Tensor<3>|(p.clone()*p.clamp_min(1e-30).log()).sum_dim(2).neg();
        let empty=relation.clone().slice([0..batch,0..queries,self.no_relation..self.no_relation+1]);
        let mut entropies=vec![entropy(relation.clone())];
        entropies.extend(token.iter().map(|token|entropy(Tensor::cat(vec![empty.clone(),token.clone()],2))));
        let present=self.context.slot_documents.iter().flat_map(|row|row.iter().map(Option::is_some)).collect();
        SoftMask {relation,token,byte,entropy:Tensor::cat(entropies,2),present:Arc::new(present)}
    }
    /// Detached marginal diagnostics for modal proposals, never the diffusion state.
    fn marginals(&self)->(Tensor<3>,[Tensor<3>;4],Tensor<4>){
        let sampling=self.read_only_own();let prepared=sampling.prepared();
        let (relation_log,_)=prepared.conditional_log_marginals(false);
        let (positive_log,_)=prepared.conditional_branch_token_log_marginals();
        let span_log=prepared.supplied_positive_span_log_marginals();
        let bytes=sampling.positive_byte_marginals(&positive_log,span_log.as_ref());
        (relation_log.exp(),positive_log.map(Tensor::exp),bytes)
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
        self.prepared=OnceLock::new();self.decisions=OnceLock::new();self.read_only=OnceLock::new();
    }
    /// Reuse exact same-step attached messages across all event losses.
    fn prepared_arc(&self)->&Arc<PreparedSharedRoot>{
        self.prepared.get_or_init(||Arc::new(self.circuit.prepared(&self.supplied)))
    }
    pub fn prepared(&self)->&PreparedSharedRoot{self.prepared_arc().as_ref()}
    fn decisions_arc(&self)->&Arc<PreparedSharedRoot>{
        self.decisions.get_or_init(||{
            if !self.hidden.device().is_autodiff(){return self.prepared_arc().clone();}
            Arc::new(self.prepared_arc().without_autodiff())
        })
    }
    /// Matching, advance and duplicate decisions share one non-autodiff message
    /// graph. No decision-only computation is recorded on the training tape.
    pub fn prepared_decisions(&self)->&PreparedSharedRoot{self.decisions_arc().as_ref()}
    fn read_only_own(&self)->&TripletStep {
        if !self.hidden.device().is_autodiff(){return self;}
        self.read_only.get_or_init(||Arc::new(self.without_autodiff())).as_ref()
    }
    pub fn without_autodiff(&self)->Self{
        let decisions=self.decisions_arc().clone();
        let projection=self.byte_projection();
        Self{circuit:self.circuit.without_autodiff(),supplied:CircuitEvidence{values:self.supplied.values.clone().inner(),known:self.supplied.known.clone().inner()},
            hidden:self.hidden.clone().inner(),relations:self.relations.clone().inner(),relation_logits:self.relation_logits.clone().inner(),token_logits:self.token_logits.clone().map(Tensor::inner),
            byte_queries:self.byte_queries.clone().map(Tensor::inner),
            revealed:self.revealed.clone().inner(),soft_mask_strength:self.soft_mask_strength.clone().map(Tensor::inner),
            context:self.context.without_autodiff(),byte_log_evidence:self.byte_log_evidence.as_ref().map(CanonicalByteEvidence::without_autodiff),
            sampling_source:self.sampling_source.clone(),
            conditioning:self.conditioning.clone(),unweighted:self.unweighted.as_ref().map(SharedRootCircuit::without_autodiff),
            unary:self.unary.clone().map(|unary|unary.map(Tensor::inner)),
            flow_reference:self.flow_reference.as_ref().map(|reference|reference.detached_for(false)),
            flow_relation_supports:self.flow_relation_supports.clone(),
            byte_source:self.byte_source.clone().inner(),byte_projection:OnceLock::from(Arc::new(GpuByteProjection {
                query:projection.query.clone().inner(),source:projection.source.clone().inner()})),
            supplied_spans:self.supplied_spans.as_ref().map(|spans|spans.map(Tensor::inner)),
            no_relation:self.no_relation,prepared:OnceLock::from(decisions.clone()),
            decisions:OnceLock::from(decisions),read_only:OnceLock::new()}
    }
    /// Supplied inventories retain exact aliases, each with ordered tokens and increasing raw bytes.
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
        let roles=|probabilities:Tensor<1>|->[Tensor<3>;2] {std::array::from_fn(|role|{
            let selected:Vec<_>=slots.iter().filter(|(r,_,_,_)|*r==role).collect();let n=selected.len();
            let result=Tensor::full([batch*queries*maximum],f32::NEG_INFINITY,&device);
            if n==0{return result.reshape([batch,queries,maximum]);}
            let a=int(selected.iter().map(|(_,_,a,_)|lookup[a]).collect(),[n],&device);
            let b=int(selected.iter().map(|(_,_,_,b)|lookup[b]).collect(),[n],&device);
            result.select_assign(0,int(selected.iter().map(|(_,index,_,_)|*index as i32).collect(),[n],&device),
                probabilities.clone().select(0,a)+probabilities.clone().select(0,b),IndexingUpdateOp::Assign).reshape([batch,queries,maximum])
        })};
        let role_log_factors=roles(self.raw_byte_point_log_probs(&points));
        let base_role_log_factors=roles(self.byte_point_log_probs(&points,None));
        Ok(SuppliedSpans{spans,role_log_factors,base_role_log_factors,no_relation})
    }
    /// Host event identities use the same full-inventory conditioning dedup and
    /// grouped byte adjoints as compact GPU records.
    fn raw_byte_point_log_probs(&self,points:&[[usize;4]])->Tensor<1> {
        self.byte_point_log_probs(points,self.byte_log_evidence.as_ref())
    }
    /// Conditional byte log probabilities of exact points given `evidence` (None: the base law).
    fn byte_point_log_probs(&self,points:&[[usize;4]],evidence:Option<&CanonicalByteEvidence>)->Tensor<1> {
        let [batch,queries,_]=self.hidden.dims();let device=self.hidden.device();let count=points.len();
        if count==0{return Tensor::zeros([0],&device);}
        let width=self.context.none+1;let classes=self.context.byte_classes;
        assert!(points.iter().all(|point|point[0]<4&&point[1]<batch*queries&&point[2]<width&&point[3]<classes));
        let column=|field|int(points.iter().map(|point|point[field] as i32).collect(),[count],&device);
        self.byte_projection().point_log_probs(&self.context,column(1),column(0),column(2),column(3),
            Tensor::<1,Int>::ones([count],&device).not_equal_elem(0),evidence)
    }

    /// Byte factors for physical token/byte encodings, without canonical alias closure.
    /// Use `raw_event_nll` for canonical boundary events instead.
    pub fn raw_log_factors(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<1> {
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
            // The supplied-span ratio below cancels a union only after all four
            // endpoint tokens are fixed. Unknown canonical zeros are not evidence.
            assert!(self.supplied_spans.is_none()||known.iter().all(|&value|value),
                "partial raw endpoint events are unsupported with supplied span inventories; specify all four endpoints or a relation-only event");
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
    /// Exact canonical raw-event likelihood, including partial supplied inventory events.
    pub fn raw_event_nll(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<1> {
        let (gold,bytes)=self.canonical_raw_events(gold,byte_alternatives).expect("valid canonical event metadata");
        let factors=self.raw_log_factors(&gold,&bytes);
        self.prepared().event_nll_with_log_factors(&gold,&factors)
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
    /// Joint document NLL with the same supplied-span event contract as `raw_event_nll`.
    pub fn document_raw_event_nll(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<2> {
        let (gold,bytes)=self.canonical_raw_events(gold,byte_alternatives).expect("valid canonical document event metadata");
        let factors=self.raw_log_factors(&gold,&bytes);
        self.prepared().joint_event_nll_with_log_factors(&gold,&factors)
    }
    /// Exact root-conditional event replacement factors for cached matching.
    /// Uses the same supplied-span event contract as `raw_event_nll`.
    pub fn raw_event_root_log_ratios(&self,gold:&JointGoldEvents,byte_alternatives:&[Vec<[usize;4]>])->Tensor<2>{
        let (gold,bytes)=self.canonical_raw_events(gold,byte_alternatives).expect("valid canonical root event metadata");
        let factors=self.raw_log_factors(&gold,&bytes);
        self.prepared().event_root_log_ratios(&gold,&factors)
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
        let evidence=self.byte_log_evidence.as_ref().expect("current step has canonical byte evidence");
        let weights=evidence.log_weights.clone().permute([1,0,2]);
        let bounds=Tensor::<2,Int>::from_data(TensorData::new(bounds,[owners,2]),(&device,burn::tensor::DType::I64));
        crate::byte_contraction::contract(query,source,token_mass,weights,evidence.source_aliases.clone(),evidence.owner_ranges.clone(),self.context.byte_outside.clone().float(),bounds)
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


#[cfg(test)]
fn stable_logsumexp<const D:usize>(values:Tensor<D>,axis:usize)->Tensor<D> {
    let maximum=values.clone().detach().max_dim(axis);
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let maximum=maximum.mask_fill(absent.clone(),0.0);
    ((values-maximum.clone()).exp().sum_dim(axis).log()+maximum).mask_fill(absent,f32::NEG_INFINITY)
}

impl TripletDenoiser {
    pub fn propose(&self,step:&TripletStep,context:&SourcePointerContext,pool:&mut GpuCandidatePool,
        document_keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,step_index:usize,final_step:bool)->Result<StepFeedback,String>{
        self.propose_with_draws(step,context,pool,document_keys,logical_ids,seed,step_index,final_step,output_draws(step_index))
    }
    pub fn propose_with_draws(&self,step:&TripletStep,context:&SourcePointerContext,pool:&mut GpuCandidatePool,
        document_keys:&[Vec<u64>],logical_ids:&[usize],seed:u64,step_index:usize,final_step:bool,draw_count:usize)->Result<StepFeedback,String>{
        if draw_count==0{return Err("proposal draw count must be positive".into());}
        let [batch,queries,_]=step.hidden.dims();
        if pool.owners()!=batch*queries||document_keys.len()!=batch||logical_ids.len()!=batch*queries {
            return Err("proposal source/slot shape mismatch".into());
        }
        let sampling=step.read_only_own();let device=sampling.hidden.device();
        let documents=document_keys.iter().map(Vec::len).max().unwrap_or(0);
        let mut roots=vec![0.5f32;batch*documents];let mut uniforms=vec![0.5f32;batch*queries*5];
        let mut byte_uniforms=vec![0.5f32;batch*queries*draw_count*4];let mut total=0;
        for row in 0..batch {
            for document in 0..document_keys[row].len(){roots[row*documents+document]=indexed_uniform(seed,document_keys[row][document],step_index,0,0,0);}
            for query in 0..queries {if let Some(document)=context.slot_documents[row][query] {
                let owner=row*queries+query;total+=draw_count;
                for field in 0..5 {uniforms[owner*5+field]=indexed_uniform(seed,document_keys[row][document],step_index,logical_ids[owner],0,field+1);}
                for draw in 0..draw_count {for field in 0..4 {
                    byte_uniforms[(owner*draw_count+draw)*4+field]=indexed_uniform(seed,document_keys[row][document],step_index,logical_ids[owner],draw,field+8);
                }}
            }}
        }
        let draws=sampling.prepared().sample_positive_stratified(&float(roots,[batch,documents],&device),
            &float(uniforms,[batch,queries,5],&device),draw_count,step.no_relation);
        let source=pool.sampling_source(&sampling.context,sampling.supplied_spans.as_ref().map(|supplied|supplied.spans.as_slice()))?;
        let proposals=source.sample(&draws,sampling.byte_projection(),&sampling.context,
            &float(byte_uniforms,[batch,queries,draw_count,4],&device),sampling.byte_log_evidence.as_ref());
        let active=boolean(context.slot_documents.iter().flat_map(|row|row.iter()).map(Option::is_some).collect(),[batch*queries,1],&device);
        let rejection_counts=Tensor::cat((1..=4).map(|code|proposals.rejection_reasons.clone()
            .equal_elem(code).bool_and(active.clone()).int().sum().reshape([1])).collect(),0);
        let invalid=rejection_counts.clone().sum().reshape([1]);
        let (feature_tokens,feature_bytes)=source.canonical_span_addresses(&proposals.raw_spans);
        let modal=if final_step{
            let (relation,token,byte)=sampling.marginals();
            let mut fields=vec![relation.argmax(2).reshape([batch*queries,1,1])];
            fields.extend(token.map(|p|p.argmax(2).reshape([batch*queries,1,1])));
            let coordinates=Tensor::cat(fields,2);
            let bytes=byte.argmax(3).reshape([batch*queries,1,4]);
            let valid=coordinates.clone().slice([0..batch*queries,0..1,0..1]).reshape([batch*queries,1])
                .not_equal_elem(step.no_relation as i64).bool_and(active);
            let proposal=source.from_endpoints(coordinates,bytes,valid,&sampling.context);
            let (tokens,bytes)=source.canonical_span_addresses(&proposal.raw_spans);
            Some((proposal,tokens,bytes))
        }else{None};
        let valid_modal_proposals=modal.as_ref().map(|(proposal,_,_)|proposal.valid.clone().int().sum().reshape([1]))
            .unwrap_or_else(||Tensor::zeros([1],&device));
        pool.append_canonical(proposals,feature_tokens,feature_bytes);
        if let Some((proposal,tokens,bytes))=modal{pool.append_canonical(proposal,tokens,bytes);}
        let valid_unique_candidates=(pool.valid.clone().int().sum()-(total/draw_count) as i64).reshape([1]);
        Ok(StepFeedback{invalid_draws:invalid,rejection_counts,total_draws:total,probability_clamps:0,
            valid_unique_candidates,modal_attempts:if final_step{total/draw_count}else{0},valid_modal_proposals})
    }
}


impl TripletStep {
    /// Download exact current circuit event probabilities for published records.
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
    /// Exact circuit event logP also supplies a detached evidence-span feature.
    pub fn candidate_log_probs(&self,records:&[(usize,TripletCandidate)])->Tensor<1> {
        if records.is_empty(){return Tensor::zeros([0],&self.hidden.device());}
        let own=self.read_only_own();
        let (gold,aliases)=own.candidate_events(records);
        let logp=own.prepared().event_nll_with_log_factors(&gold,&own.raw_log_factors(&gold,&aliases)).neg();
        if self.hidden.device().is_autodiff(){logp.autodiff().detach()}else{logp}
    }
}


impl TripletDenoiser {
    /// Public evidence is conditioned on the selected exact tuple without a second tuple pass.
    pub fn evidence_for_candidates(&self,cache:&TripletSourceCache,context:&SourcePointerContext,step:&TripletStep,
        candidates:&[Option<TripletCandidate>],no_relation:usize)->(Tensor<3>,Tensor<3>) {
        let [batch,queries,h]=step.hidden.dims();assert_eq!(candidates.len(),batch*queries);
        use burn::tensor::IndexingUpdateOp;
        let device=step.hidden.device();
        let records:Vec<_>=candidates.iter().enumerate().filter_map(|(owner,candidate)|candidate.as_ref()
            .filter(|_|context.slot_documents[owner/queries][owner%queries].is_some()).map(|candidate|(owner,*candidate))).collect();
        let mut tuple=Tensor::zeros([batch*queries,h],&device);
        let pairs=if records.is_empty(){None}else{Some(self.native_pair_projection(cache,context,&records,no_relation))};
        for (tile_index,tile) in records.chunks(512).enumerate() {let n=tile.len();let first=tile_index*512;
            let pairs=pairs.as_ref().expect("nonempty evidence records");
            let projected=pairs.values.clone().select(0,pairs.ids.clone().slice([first..first+n]));
            tuple=tuple.select_assign(0,int(tile.iter().map(|(owner,_)|*owner as i32).collect(),[n],&device),
                self.tuple_embeddings(cache,context,step,tile,no_relation,projected),IndexingUpdateOp::Assign);
        }
        let feature=step.hidden.clone()+self.evidence_output.forward(tuple).reshape([batch,queries,h]);
        let outside=context.outside.clone().slice([0..batch,0..queries,0..context.none]);
        let score=|query:Tensor<3>,keys:Tensor<3>| {
            if self.mixed {
                context.products.scores(query.cast(burn::tensor::DType::BF16),keys.cast(burn::tensor::DType::BF16)).cast(burn::tensor::DType::F32)
            } else { context.products.scores(query,keys) }
        };
        let source=self.evidence_source_cache(cache);
        let start=(score(project(&self.evidence_start_query,feature.clone(),self.mixed),source.start_keys.clone())/(h as f64).sqrt()).mask_fill(outside.clone(),f32::NEG_INFINITY);
        let end=(score(project(&self.evidence_end_query,feature,self.mixed),source.end_keys.clone())/(h as f64).sqrt()).mask_fill(outside,f32::NEG_INFINITY);
        (start,end)
    }
}

#[cfg(test)]
#[path = "triplet_head_tests.rs"]
pub(crate) mod tests;
