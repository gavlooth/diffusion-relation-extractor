//! The denoiser network of the faithful head (`docs/faithful_head_plan.md` §A2): one pass at a
//! masked state gives, for every slot, the Eq.(10) potentials of its five fields, the Eq.(11)
//! transition gates, the stop gate of the boundary before it and (at a document's first slot) the
//! gates of ρ and s₀, plus the soft evidence of hidden fields. The chain circuit
//! (`chain_circuit`) reads these outputs; the network never sees a circuit quantity other than the
//! soft mask of its input.
use std::sync::Arc;
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use burn::tensor::activation::{gelu,log_softmax,sigmoid,softplus};
use dre_core::{BatchLayout,Precision,project};
use crate::chain_circuit::{ByteConditionals,ChainCall,ChainCircuit,ChainCircuitConfig,FieldLogFactors,FieldMarginals,HeadOutputs};
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::field_state::{FieldReference, MaskedState};
use crate::plan::{SlotPlan, SlotTensors, int};
use crate::pointer::{ByteProjection, PointerHead, SourcePointerContext};
use crate::relation_domains::RelationDomains;
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};

/// K, the number of masked-diffusion calls (owner 2026-11-16).
pub const TRIPLET_STEPS: usize = 12;
/// S1's soft-mask support: the top 3 values of each field's marginal, renormalised (S1 §4,
/// App. C.3 k = 3; App. C.8; decision 17).
pub const SOFT_MASK_TOP_K: usize = 3;

/// Per-document H062 count masses and the operational canvas limit supplied by the caller.
#[derive(Debug,Clone)]
pub struct CountPriorInput {
    pub row:usize,
    pub document:usize,
    pub total_count_log_masses:Vec<f32>,
    pub max_slots:usize,
}

impl CountPriorInput {
    /// Build the H070 prior from the source identity, source language, raw UTF-8 byte length, and
    /// an explicit caller-selected operational slot limit.
    pub fn h070_document(row:usize,document:usize,source:&str,language:&str,raw_utf8_bytes:usize,max_slots:usize)
        ->Result<Self,String>{
        Ok(Self{row,document,total_count_log_masses:crate::slot_born::h070_total_count_log_masses(
            source,language,raw_utf8_bytes,max_slots)?,max_slots})
    }
}

/// Normalized missing-fact law for one pre-opening document state.
#[derive(Debug,Clone)]
pub struct MissingCountDistribution {
    pub row:usize,
    pub document:usize,
    pub n_hat:usize,
    pub max_slots:usize,
    /// `log q(m)` for `m = 0..=max_slots - existing_slots`, truncated only by prior support.
    pub log_probabilities:Tensor<1>,
}

#[derive(Config, Debug)]
pub struct TripletDenoiserConfig {
    #[config(default = "Precision::Fp32")] pub precision:Precision,
    #[config(default = 512)] pub hidden: usize,
    #[config(default = 8)] pub heads: usize,
    #[config(default = 64)] pub head_dim: usize,
    #[config(default = 512)] pub graph_hidden: usize,
    /// Latent states S of the chain (S2 A.1: 1,024; decision 1).
    #[config(default = 1024)] pub circuit_states: usize,
    /// Eq.(11) gate groups per axis G (S2 Table 5: 32).
    #[config(default = 32)] pub gate_groups: usize,
    #[config(default = 64)] pub slot_chunk: usize,
    /// Mean fact count of the exhaustive training documents, which sets the initial constant
    /// stop hazard 1/(1 + mean) of a fresh chain (plan §B4). The converter writes the measured
    /// value; the default only builds fixture models.
    #[config(default = 1.0)] pub mean_facts: f64,
}
/// Initial S1 Eq.(3) scalars (ω_s, ω_a, ω_b) per family (relation, endpoint), design §B1.
/// ω_s = 10⁻⁶: S1 App. B.2 "the scale value, s, is initialized close to 0 at the start (slightly
/// larger due to the sigmoid reparameterization ...). This ensures that the model only adds
/// SM-feedback if it learns that this is optimal"; the number is S1's code
/// (`transparency_head.py:23–33`, init_scale 0 through the logit with eps 10⁻⁶). The converter
/// writes it into a converted bundle (plan §B4).
/// ω_a = −10/LB, ω_b = LB/2 by S1 App. B.2's rule, LB the 5% quantile of −H of the first-pass
/// soft masks, measured per family at the converted start-7992 (one-update probe at step 7993,
/// `soft_mask_entropy_bound`, 2026-11-20): relation LB = −3.3 (50 fields), endpoint LB = −1.8
/// (204 fields); S1's GPT-2 value was LB = −1.5.
pub const SOFT_MASK_INITIAL:[[f64;3];2]=[[1e-6,10.0/3.3,-1.65],[1e-6,10.0/1.8,-0.9]];
impl TripletDenoiserConfig {
    pub fn query_count(tokens:usize)->usize {256usize.max(tokens.div_ceil(2)).next_power_of_two()}
    pub fn init(&self, device:&Device)->TripletDenoiser {
        assert!(self.hidden>1 && self.slot_chunk>0 && self.gate_groups>0);
        let h=self.hidden;let groups=self.gate_groups;
        let field=||LinearConfig::new(h,h).with_bias(false).init(device);
        // Raw parameters of SOFT_MASK_INITIAL: ω_s = σ(scale), ω_a = softplus, ω_b = −softplus.
        let scalar=|value:f64|Initializer::Constant {value}.init([1],device);
        let soft_mask=|[scale,steepness,centre]:[f64;3]|[scalar((scale/(1.0-scale)).ln()),scalar(steepness.exp_m1().ln()),
            scalar((-centre).exp_m1().ln())];
        let embedding=Initializer::Normal {mean:0.0,std:0.02};
        let sparse=SparseGlobalAttentionConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim);
        // Zero gate outputs give W, s and ρ themselves (Eq.(11) with G = 1).
        let gate=|width:usize|LinearConfig::new(h,width).with_initializer(Initializer::Zeros).init(device);
        TripletDenoiser {
            relation_mask:embedding.init([h],device),
            inactive_endpoint:embedding.init([4,h],device),
            relation_field:field(),subject_field:field(),object_field:field(),
            soft_mask_relation:soft_mask(SOFT_MASK_INITIAL[0]),soft_mask_endpoint:soft_mask(SOFT_MASK_INITIAL[1]),
            soft_evidence:Initializer::Zeros.init([2],device),
            step_bias:Initializer::Normal {mean:0.0,std:0.02}.init([h],device),
            graph_interaction:Initializer::Constant { value:0.1 }.init([1],device), query_norm:RmsNormConfig::new(h).init(device),
            sparse_global_attention_1:SparseGlobalAttention1::new(&sparse,device),
            graph:GraphMixerConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim).with_graph_hidden(self.graph_hidden).with_precision(self.precision).init(device),
            sparse_global_attention_2:SparseGlobalAttention2::new(&sparse,device), head_norm:RmsNormConfig::new(h).init(device),
            relation_head:{
                let mut layer=field();
                layer.bias=Some(Initializer::Zeros.init([h],device));
                layer
            },
            pointer_head:PointerHead::new(h,device),
            chain_circuit:ChainCircuitConfig::new(h).with_states(self.circuit_states).with_gate_groups(groups).init(self.mean_facts,device),
            gate_head:GateHead {transition:gate(groups*groups),stop:gate(groups),initial:gate(groups+1)},
            source_query:embedding.init([h],device), source_query_position:field(),
            count_first:LinearConfig::new(2*h+2,512).init(device),
            count_second:LinearConfig::new(512,512).init(device),
            count_output:LinearConfig::new(512,1).with_initializer(Initializer::Zeros).init(device),
            hidden:h,slot_chunk:self.slot_chunk,mixed:self.precision==Precision::Bf16Mixed,
        }
    }
}

/// The per-slot decisions of Eq.(11) (owner 2026-11-20: "per slot desicions"): from each slot's
/// final hidden state, a G×G log-gate grid on the edges into and inside the slot, G stop log-gates
/// on the boundary before it, and G ρ gates plus one s₀ gate read at a document's first slot.
/// Its own parameter group at 10⁻³ outside the global clip (S2 Table 5 "Router LR").
#[derive(Module, Debug)]
pub struct GateHead {
    pub transition:Linear,
    pub stop:Linear,
    pub initial:Linear,
}

#[derive(Module, Debug)]
pub struct TripletDenoiser {
    pub relation_mask:Param<Tensor<1>>,
    pub inactive_endpoint:Param<Tensor<2>>,
    pub relation_field:Linear,pub subject_field:Linear,pub object_field:Linear,
    /// S1 Eq.(3) soft-mask strength per family (relation, endpoint): raw (scale, steepness,
    /// offset) with ω_s = σ(scale), ω_a = softplus(steepness), ω_b = −softplus(offset).
    pub soft_mask_relation:[Param<Tensor<1>>;3],pub soft_mask_endpoint:[Param<Tensor<1>>;3],
    /// Soft-evidence strength κ per family (relation, endpoint), owner requirement (2026-11-02):
    /// the factor m_f^{κλ_f} after normalisation, signed, starting at 0 (decision 3).
    pub soft_evidence:Param<Tensor<1>>,
    pub query_norm:RmsNorm,
    pub step_bias:Param<Tensor<1>>,pub graph_interaction:Param<Tensor<1>>,
    pub sparse_global_attention_1:SparseGlobalAttention1,pub graph:GraphMixer,pub sparse_global_attention_2:SparseGlobalAttention2,
    pub head_norm:RmsNorm,pub relation_head:Linear,
    pub pointer_head:PointerHead,pub chain_circuit:ChainCircuit,pub gate_head:GateHead,
    pub source_query:Param<Tensor<1>>,pub source_query_position:Linear,
    pub count_first:Linear,pub count_second:Linear,pub count_output:Linear,
    hidden:usize,slot_chunk:usize,mixed:bool,
}

/// Source banks and the span prior's endpoint potentials, prepared once per batch.
#[derive(Debug,Clone)]
pub struct TripletSourceCache {
    pub early_bank:SourceBank,pub final_bank:SourceBank,
    /// The span prior's per-token endpoint log potentials `[B,T+1]` per endpoint field
    /// (encoder audit: the mention head's interval scores as an Eq.(10) channel on the endpoints).
    pub token_priors:Option<[Tensor<2>;4]>,
}

/// One network and circuit call at a masked state.
#[derive(Debug,Clone)]
pub struct TripletStep {
    pub heads:HeadOutputs,
    pub call:ChainCall,
    pub hidden:Tensor<3>,
    /// `[B,Q,5]`: 1 where the field is revealed or supplied.
    pub revealed:Tensor<3>,
    /// `[B,Q,5]` S1 strength λ of hidden fields with a soft mask; zero elsewhere.
    pub soft_mask_strength:Option<Tensor<3>>,
    pub missing_count_laws:Option<Vec<MissingCountDistribution>>,
    pub context:SourcePointerContext,
    pub no_relation:usize,
}

impl TripletDenoiser {
    pub fn prepare(&self,h_early:Tensor<3>,h_final:Tensor<3>,layout:&BatchLayout)->TripletSourceCache {
        let _phase=dre_core::profile::phase("denoiser.prepare",||h_final.device());
        let missing=layout.valid.clone().lower_elem(0.5);
        TripletSourceCache {
            early_bank:self.sparse_global_attention_1.project_bank(h_early.mask_fill(missing.clone(),0.0)),
            final_bank:self.sparse_global_attention_2.project_bank(h_final.mask_fill(missing,0.0)),
            token_priors:None,
        }
    }

    /// The network on a query: per-slot hidden states, Eq.(10) potentials and Eq.(11) gates.
    #[allow(clippy::too_many_arguments)]
    fn heads(&self,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,query:Tensor<3>,no_relation:usize)->(Tensor<3>,HeadOutputs){
        let [batch,queries,h]=query.dims();let device=context.values.device();
        if queries==0 {
            let hidden=Tensor::zeros([batch,0,h],&device);
            let classes=context.byte_classes;
            let byte_source=(context.values.clone().reshape([batch*(context.none+1),h])
                .matmul(context.offset_features.clone().transpose())/(h as f64).sqrt())
                .reshape([batch,context.none+1,classes]);
            let byte_queries=Tensor::zeros([4,0,classes],&device);
            let groups=self.gate_head.stop.weight.val().dims()[1];
            return (hidden,HeadOutputs {
                relations:relations.clone(),
                relation_log_potential:Tensor::zeros([batch,0,relations.dims()[0]],&device),
                endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([batch,0,context.none+1],&device)),
                byte_conditionals:ByteConditionals {queries:byte_queries,source:byte_source},
                transition_log_gates:Tensor::zeros([batch,0,groups,groups],&device),
                stop_log_gates:Tensor::zeros([batch,0,groups],&device),
                initial_log_gates:Tensor::zeros([batch,0,groups+1],&device),
                virtual_evidence:None,
            });
        }
        let labels=relations.dims()[0];let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let ranges:Vec<_>=(0..queries).step_by(self.slot_chunk).map(|start|start..(start+self.slot_chunk).min(queries)).collect();
        let early=Tensor::cat(ranges.iter().map(|range|self.sparse_global_attention_1.forward(query.clone().slice([0..batch,range.clone()]),&cache.early_bank,slots.outside_document(range.clone()))).collect(),1);
        let mixed=self.graph.forward_with_interaction(early,slots,self.graph_interaction.val()).mask_fill(invalid.clone(),0.0);
        let hidden=Tensor::cat(ranges.iter().map(|range|self.head_norm.forward(self.sparse_global_attention_2.forward(mixed.clone().slice([0..batch,range.clone()]),&cache.final_bank,slots.outside_document(range.clone())))).collect(),1).mask_fill(invalid,0.0);
        let mut pointer=self.pointer_head.features(hidden.clone(),context,0..queries);
        if let Some(priors)=&cache.token_priors {
            for field in 0..4{pointer.token[field]=(pointer.token[field].clone()+priors[field].clone().unsqueeze_dim::<3>(1))
                .mask_fill(context.outside.clone(),f32::NEG_INFINITY);}
        }
        // EMPTY is END's deterministic leaf: the network gives it no potential (plan §A1.2).
        let empty=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]).equal_elem(no_relation as i64);
        let relation_log_potential=domains.mask_logits(project(&self.relation_head,hidden.clone(),self.mixed)
            .reshape([batch*queries,h]).matmul(relations.clone().swap_dims(0,1))
            .div_scalar((h as f64).sqrt()).reshape([batch,queries,labels])).mask_fill(empty.expand([batch,queries,labels]),f32::NEG_INFINITY);
        let projection=ByteProjection::new(&pointer.byte_queries,context);
        let groups=self.gate_head.stop.weight.val().dims()[1];
        let heads=HeadOutputs {
            relations:relations.clone(),relation_log_potential,endpoint_log_potential:pointer.token,
            byte_conditionals:ByteConditionals {queries:projection.query,source:projection.source},
            transition_log_gates:self.gate_head.transition.forward(hidden.clone()).reshape([batch,queries,groups,groups]),
            stop_log_gates:self.gate_head.stop.forward(hidden.clone()),
            initial_log_gates:self.gate_head.initial.forward(hidden.clone()),
            virtual_evidence:None,
        };
        (hidden,heads)
    }
}

/// The network's outputs at one masked state, before the circuit call.
pub(crate) struct NetworkOutputs {
    pub heads:HeadOutputs,pub hidden:Tensor<3>,pub revealed:Tensor<3>,pub soft_mask_strength:Option<Tensor<3>>,
}
impl TripletDenoiser {
    /// One denoiser and circuit pass at a masked state, the same in training and extraction.
    /// Query (S1 §3.1 Eq.(3)): a revealed or supplied field reads its value embedding E_f(v); a
    /// hidden field reads (1 − λ_f) E_MASK,f + λ_f Σ_v μ_f(v) E_f(v), μ_f the state's top-3 soft
    /// mask and λ_f from the entropy of the full marginal; no soft mask is pure E_MASK. Circuit:
    /// revealed and supplied fields are exact evidence; hidden fields with a soft mask carry the
    /// soft evidence m_f^{κλ_f} of the full marginal after normalisation (decision 3).
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,temperature:f32)
        ->Result<TripletStep,String>{
        let outputs=self.outputs(plan,slots,cache,context,relations,domains,state,reference)?;
        let call=self.chain_circuit.call(context,&outputs.heads,temperature);
        Ok(TripletStep {heads:outputs.heads,call,hidden:outputs.hidden,revealed:outputs.revealed,
            soft_mask_strength:outputs.soft_mask_strength,missing_count_laws:None,
            context:context.clone(),no_relation:state.no_relation})
    }
    /// One production call plus the normalized H070 missing-count law for every document.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_count_inputs(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,
        context:&SourcePointerContext,relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,
        reference:&FieldReference,temperature:f32,priors:&[CountPriorInput])->Result<TripletStep,String>{
        let mut step=self.step(plan,slots,cache,context,relations,domains,state,reference,temperature)?;
        step.missing_count_laws=Some(self.missing_count_laws(plan,context,state,&step,priors)?);
        Ok(step)
    }

    fn missing_count_laws(&self,plan:&SlotPlan,context:&SourcePointerContext,state:&MaskedState,
        step:&TripletStep,priors:&[CountPriorInput])->Result<Vec<MissingCountDistribution>,String>{
        let expected= (0..plan.batch()).map(|row|plan.documents_in_row(row)).sum::<usize>();
        if priors.len()!=expected {return Err(format!("one count prior is required per document: expected {expected}, found {}",priors.len()));}
        let device=context.values.device();let h=self.hidden;
        let chain_docs=step.call.documents();
        let chain_evidence=state.to_chain_evidence(chain_docs);
        let marginals=if chain_docs.is_empty(){None}else{Some(step.call.marginals(&chain_evidence))};
        let empty_values=marginals.as_ref().map(|marginals|marginals.empty.clone().inner().to_data().try_to_vec_as::<f32>()
            .map_err(|error|format!("cannot read pre-opening EMPTY marginals: {error}"))).transpose()?;
        let empty_width=marginals.as_ref().map(|marginals|marginals.empty.dims()[1]).unwrap_or(0);
        let mut output=Vec::with_capacity(priors.len());
        let mut seen=std::collections::BTreeSet::new();
        for prior in priors {
            if prior.row>=plan.batch()||prior.document>=plan.documents_in_row(prior.row)
                ||!seen.insert((prior.row,prior.document)) {
                return Err("count prior identifies a missing or repeated document".into());
            }
            let slot_indices=plan.rows()[prior.row].iter().enumerate().filter_map(|(query,slot)|
                (slot.document==prior.document).then_some(query)).collect::<Vec<_>>();
            if slot_indices.len()>prior.max_slots {
                return Err(format!("document ({},{}) already exceeds its operational slot limit",prior.row,prior.document));
            }
            let chain_index=chain_docs.iter().position(|document|document.row==prior.row&&document.slots==slot_indices);
            let n_hat=if let (Some(chain_index),Some(empty_values))=(chain_index,empty_values.as_ref()) {
                let empty_sum=slot_indices.iter().enumerate().map(|(position,_)|empty_values[chain_index*empty_width+position]).sum::<f32>();
                ((slot_indices.len() as f32-empty_sum).max(0.0)).round() as usize
            }else{0};
            let remaining=prior.max_slots-slot_indices.len();
            let support=prior.total_count_log_masses.len().saturating_sub(n_hat).min(remaining+1);
            if support==0{return Err(format!("count prior for ({},{}) has no mass on legal support",prior.row,prior.document));}
            let (first,last)=plan.document_range(prior.row,prior.document);
            let document=context.h_final.clone().slice([prior.row..prior.row+1,first..last+1,0..h])
                .mean_dim(1).reshape([1,h]);
            let slot=if slot_indices.is_empty(){Tensor::zeros([1,h],&device)}else{
                Tensor::cat(slot_indices.iter().map(|&query|step.hidden.clone()
                    .slice([prior.row..prior.row+1,query..query+1,0..h])).collect(),1).mean_dim(1).reshape([1,h])
            };
            let pooled=Tensor::cat(vec![document,slot],1).expand([support,2*h]);
            let count_features=crate::plan::float((0..support).flat_map(|missing|[
                n_hat as f32/prior.max_slots.max(1) as f32,missing as f32/prior.max_slots.max(1) as f32
            ]).collect::<Vec<_>>(),[support,2],&device);
            let features=Tensor::cat(vec![pooled,count_features],1);
            let residual=self.count_output.forward(gelu(self.count_second.forward(gelu(self.count_first.forward(features)))))
                .reshape([support]);
            let prior_logits=Tensor::<1>::from_floats(&prior.total_count_log_masses[n_hat..n_hat+support],&device);
            let log_probabilities=log_softmax(prior_logits+residual,0);
            output.push(MissingCountDistribution {row:prior.row,document:prior.document,n_hat,max_slots:prior.max_slots,log_probabilities});
        }
        Ok(output)
    }
    /// The network half of `step`: the query from the masked state and the head outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn outputs(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference)
        ->Result<NetworkOutputs,String>{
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
                let present=Tensor::<1>::from_floats(mask.present.iter().map(|&present|if present {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device)
                    .reshape([batch,queries,1]);
                let entropy=mask.entropy.clone();
                let lambda=Tensor::cat(vec![soft_mask_strength(&self.soft_mask_relation,entropy.clone().slice([0..batch,0..queries,0..1])),
                    soft_mask_strength(&self.soft_mask_endpoint,entropy.slice([0..batch,0..queries,1..5]))],2);
                Some(lambda*present*(revealed.clone().neg()+1.0))
            }
            None=>None,
        };
        // The sign-test path (decision 3) closes the input mixture and keeps λ as evidence strength.
        let input=lambda.as_ref().filter(|_|!mask.is_some_and(|mask|mask.input_closed));
        let strength=|field:usize|input.map_or_else(||Tensor::<3>::zeros([batch,queries,1],&device),|lambda|column(lambda,field));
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
                token=token+mask.token[field].clone()*l.clone();bytes=bytes+byte(&mask.byte)*l.clone();
                inactive=inactive+column(&mask.inactive,field)*l.clone();
            }
            endpoints.push(masks.clone().slice([field..field+1]).reshape([1,1,h])*((r+l).neg()+1.0)
                +context.products.expected(token,context.values.clone())
                +inactive*self.inactive_endpoint.val().slice([field..field+1]).reshape([1,1,h])
                +bytes.matmul(context.offset_features.clone().unsqueeze_dim::<3>(0)));
        }
        let subject=project(&self.subject_field,(endpoints[0].clone()+endpoints[1].clone())*0.5,self.mixed);
        let object=project(&self.object_field,(endpoints[2].clone()+endpoints[3].clone())*0.5,self.mixed);
        let query=identity+relation+subject+object+self.step_bias.val().reshape([1,1,h]);
        let query=self.query_norm.forward(query)
            .mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2),0.0);
        let (hidden,mut heads)=self.heads(&reference.slots(slots),cache,context,relations,domains,query,no_relation);
        heads.virtual_evidence=match (mask,&lambda) {
            (Some(mask),Some(lambda))=>Some(soft_evidence_factors(mask,lambda.clone(),self.soft_evidence.val(),no_relation)),
            _=>None,
        };
        Ok(NetworkOutputs {heads,hidden,revealed,soft_mask_strength:lambda})
    }
    /// The soft-mask path's scalars: the six S1 Eq.(3) scalars and the soft-evidence strengths.
    pub fn soft_mask_ids(&self)->Vec<burn::module::ParamId> {
        self.soft_mask_relation.iter().chain(&self.soft_mask_endpoint).map(|parameter|parameter.id)
            .chain(std::iter::once(self.soft_evidence.id)).collect()
    }
}

/// log m with zero mass mapped to 0: a value outside the guess's support gets the neutral factor.
fn neutral_log<const D:usize>(p:Tensor<D>)->Tensor<D> {
    let zero=p.clone().lower_equal_elem(0.0);
    p.clamp_min(f32::MIN_POSITIVE).log().mask_fill(zero,0.0)
}

/// Soft evidence after Eq.(10)'s normalisation (plan §A2.5 (ii), decision 3): the factor
/// m_f(v)^{κ_fam λ_f} of the FULL marginal on every hidden field with a soft mask, κ per family.
/// λ is zero on revealed and supplied fields, so the factor vanishes there. EMPTY's factor is the
/// relation's EMPTY mass and every endpoint's ⊥ factor the same mass (⊥ is EMPTY's endpoint).
pub fn soft_evidence_factors(mask:&SoftMask,lambda:Tensor<3>,kappa:Tensor<1>,no_relation:usize)->FieldLogFactors {
    let [batch,queries,labels]=mask.marginal_relation.dims();
    let column=|field:usize|lambda.clone().slice([0..batch,0..queries,field..field+1]);
    let (relation_kappa,endpoint_kappa)=(kappa.clone().slice([0..1]).reshape([1,1,1]),kappa.slice([1..2]).reshape([1,1,1]));
    let empty=neutral_log(mask.marginal_empty.clone().unsqueeze_dim::<3>(2));
    let positive=Tensor::<1,Int>::arange(0..labels as i64,&mask.marginal_relation.device()).reshape([1,1,labels])
        .not_equal_elem(no_relation as i64).float();
    let relation_strength=column(0)*relation_kappa;
    let endpoint_strength=lambda.clone().slice([0..batch,0..queries,1..5])*endpoint_kappa.clone();
    FieldLogFactors {
        relation:neutral_log(mask.marginal_relation.clone())*positive*relation_strength.clone(),
        relation_empty:(empty.clone()*relation_strength).reshape([batch,queries]),
        endpoints:std::array::from_fn(|field|neutral_log(mask.marginal_token[field].clone())*column(field+1)*endpoint_kappa.clone()),
        endpoint_missing:empty*endpoint_strength,
    }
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

/// S1's soft mask of a hidden field from the circuit's exact marginals (training: the detached
/// first pass at the same state; extraction: the previous call). The network input reads μ, the
/// top-3 values of each field's marginal renormalised (decision 17): the relation over the
/// inventory with EMPTY at its index, an endpoint over ⊥ (the EMPTY mass), source tokens and
/// NONE, with the expected byte class inside the chosen tokens. λ reads the entropy of the full
/// marginal (S1 Eq.(3)); the soft evidence reads the full marginal (decision 3). Detached.
#[derive(Debug,Clone)]
pub struct SoftMask {
    /// μ `[B,Q,R]`, EMPTY at its inventory index.
    pub relation:Tensor<3>,
    /// μ `[B,Q,T+1]` per endpoint field (⊥ excluded).
    pub token:[Tensor<3>;4],
    /// μ of ⊥ `[B,Q,4]`.
    pub inactive:Tensor<3>,
    /// Σ_t μ(t) P(c | t) `[B,Q,4,C]`.
    pub byte:Tensor<4>,
    /// Entropy of each field's full marginal `[B,Q,5]`.
    pub entropy:Tensor<3>,
    /// Full marginals: relation `[B,Q,R]` (EMPTY at its index), endpoint tokens `[B,Q,T+1]`
    /// joint with "the slot holds a fact", and P(EMPTY) `[B,Q]`.
    pub marginal_relation:Tensor<3>,
    pub marginal_token:[Tensor<3>;4],
    pub marginal_empty:Tensor<2>,
    pub present:Arc<Vec<bool>>,
    /// Only the soft-evidence sign test (decision 3) sets this: the network input reads E_MASK
    /// while λ still sets the evidence strength.
    pub input_closed:bool,
}

/// μ = the top-`SOFT_MASK_TOP_K` entries of `p` along the last axis, renormalised, as a dense
/// tensor, and their indices.
fn top_mass(p:Tensor<3>)->(Tensor<3>,Tensor<3,Int>) {
    let width=p.dims()[2];let k=SOFT_MASK_TOP_K.min(width);
    let (values,indices)=p.clone().topk_with_indices(k,2);
    let total=values.clone().sum_dim(2).clamp_min(f32::MIN_POSITIVE);
    let values=values/total;
    (p.zeros_like().scatter(2,indices.clone(),values,IndexingUpdateOp::Add),indices)
}

fn entropy(p:Tensor<3>)->Tensor<3> {(p.clone()*p.clamp_min(1e-30).log()).sum_dim(2).neg()}

impl SoftMask {
    /// The soft mask of a call's marginals, with its byte conditionals for the bytes inside μ's
    /// tokens. Every real owner carries one.
    pub fn from_marginals(marginals:&FieldMarginals,bytes:&ByteConditionals,context:&SourcePointerContext,no_relation:usize)->Self {
        fn finite<const D:usize>(value:Tensor<D>)->Tensor<D> {let value=value.inner();value.clone().mask_fill(value.is_finite().bool_not(),0.0)}
        let empty=finite(marginals.empty.clone());let [batch,queries]=empty.dims();
        let empty3=empty.clone().unsqueeze_dim::<3>(2);
        let positive=finite(marginals.relation.clone());let labels=positive.dims()[2];
        let relation_full=positive.slice_assign([0..batch,0..queries,no_relation..no_relation+1],empty3.clone());
        let (relation,_)=top_mass(relation_full.clone());
        let tokens=marginals.endpoints.clone().map(finite);let width=tokens[0].dims()[2];
        let query=bytes.queries.clone().inner();let source=bytes.source.clone().inner();
        let classes=source.dims()[2];let outside=context.byte_outside.clone().inner();
        let mut entropies=vec![entropy(relation_full.clone())];
        let mut token_mu=Vec::with_capacity(4);let mut inactive=Vec::with_capacity(4);let mut byte=Vec::with_capacity(4);
        for (field,token) in tokens.iter().enumerate() {
            let full=Tensor::cat(vec![empty3.clone(),token.clone()],2);
            entropies.push(entropy(full.clone()));
            let (mu,indices)=top_mass(full);
            inactive.push(mu.clone().slice([0..batch,0..queries,0..1]));
            let mu=mu.slice([0..batch,0..queries,1..width+1]);
            // P(c | t) at μ's tokens (index 0 of the concatenation is ⊥, which has no byte).
            let k=indices.dims()[2];
            let picked=(indices-1).clamp_min(0);
            let weights=mu.clone().gather(2,picked.clone());
            let rows=picked.reshape([batch,queries*k]).unsqueeze_dim::<3>(2).expand([batch,queries*k,classes]);
            let logits=source.clone().gather(1,rows.clone()).reshape([batch,queries,k,classes])
                +query.clone().slice([field..field+1]).reshape([batch,queries,1,classes]);
            let logits=logits.mask_fill(outside.clone().gather(1,rows).reshape([batch,queries,k,classes]),f32::NEG_INFINITY);
            let conditional=finite(log_softmax(logits,3).exp());
            byte.push((conditional*weights.unsqueeze_dim::<4>(3)).sum_dim(2));
            token_mu.push(mu);
        }
        let present=context.slot_documents.iter().flat_map(|row|row.iter().map(Option::is_some)).collect();
        debug_assert_eq!(relation.dims(),[batch,queries,labels]);
        Self {relation,token:token_mu.try_into().expect("four endpoints"),inactive:Tensor::cat(inactive,2),byte:Tensor::cat(byte,2),
            entropy:Tensor::cat(entropies,2),marginal_relation:relation_full,marginal_token:tokens,marginal_empty:empty,
            present:Arc::new(present),input_closed:false}
    }
    /// No soft mask for every owner whose flag is false (S1 Algorithm 1's coin per document).
    pub fn kept(&self,keep:&[bool])->Self {
        let [batch,queries,_]=self.relation.dims();
        assert_eq!(keep.len(),batch*queries,"one flag per owner");
        let device=self.relation.device();
        let flags=Tensor::<1>::from_floats(keep.iter().map(|&kept|if kept {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device);
        let f3=flags.clone().reshape([batch,queries,1]);
        Self {relation:self.relation.clone()*f3.clone(),token:self.token.clone().map(|token|token*f3.clone()),
            inactive:self.inactive.clone()*f3.clone(),byte:self.byte.clone()*flags.clone().reshape([batch,queries,1,1]),
            entropy:self.entropy.clone()*f3.clone(),marginal_relation:self.marginal_relation.clone()*f3.clone(),
            marginal_token:self.marginal_token.clone().map(|token|token*f3.clone()),
            marginal_empty:self.marginal_empty.clone()*flags.reshape([batch,queries]),
            present:Arc::new(self.present.iter().zip(keep).map(|(&present,&kept)|present&&kept).collect()),input_closed:self.input_closed}
    }
    /// This mask with `other`'s rows for every field flagged in `replace` (`[owner][field]`): a
    /// re-masked field reads this call's leave-one-out law of it (plan §A4 step 6; S1 Algorithm 2
    /// line 6, sm with the current p).
    pub fn with_rows_of(&self,other:&SoftMask,replace:&[[bool;5]])->Self {
        let [batch,queries,labels]=self.relation.dims();let owners=batch*queries;
        assert!(replace.len()==owners&&other.present.len()==owners,"one flag set per owner of the slot set");
        let device=self.relation.device();
        let flags=|field:usize|Tensor::<1>::from_floats(replace.iter().zip(other.present.iter())
            .map(|(replace,&present)|if replace[field]&&present {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device).reshape([batch,queries,1]);
        let mix=|new:Tensor<3>,old:Tensor<3>,flag:Tensor<3>|new*(flag.clone().neg()+1.0)+old*flag;
        let classes=self.byte.dims()[3];let width=self.token[0].dims()[2];
        let endpoint_flags=Tensor::cat((1..5).map(flags).collect(),2);
        let byte_flags=endpoint_flags.clone().unsqueeze_dim::<4>(3).expand([batch,queries,4,classes]);
        Self {relation:mix(self.relation.clone(),other.relation.clone(),flags(0).expand([batch,queries,labels])),
            token:std::array::from_fn(|field|mix(self.token[field].clone(),other.token[field].clone(),flags(field+1).expand([batch,queries,width]))),
            inactive:mix(self.inactive.clone(),other.inactive.clone(),endpoint_flags),
            byte:self.byte.clone()*(byte_flags.clone().neg()+1.0)+other.byte.clone()*byte_flags,
            entropy:mix(self.entropy.clone(),other.entropy.clone(),Tensor::cat((0..5).map(flags).collect(),2)),
            marginal_relation:mix(self.marginal_relation.clone(),other.marginal_relation.clone(),flags(0).expand([batch,queries,labels])),
            marginal_token:std::array::from_fn(|field|mix(self.marginal_token[field].clone(),other.marginal_token[field].clone(),
                flags(field+1).expand([batch,queries,width]))),
            // EMPTY's mass belongs to the relation row and to every ⊥: it goes with the relation.
            marginal_empty:mix(self.marginal_empty.clone().unsqueeze_dim::<3>(2),other.marginal_empty.clone().unsqueeze_dim::<3>(2),flags(0))
                .reshape([batch,queries]),
            present:self.present.clone(),input_closed:self.input_closed}
    }
    /// The same values on this device kind, never on a gradient path.
    pub fn for_device(&self,autodiff:bool)->Self {
        fn lift<const D:usize>(value:Tensor<D>,autodiff:bool)->Tensor<D> {
            if autodiff {value.inner().autodiff().detach()} else {value.inner()}
        }
        Self {relation:lift(self.relation.clone(),autodiff),token:self.token.clone().map(|token|lift(token,autodiff)),
            inactive:lift(self.inactive.clone(),autodiff),byte:lift(self.byte.clone(),autodiff),entropy:lift(self.entropy.clone(),autodiff),
            marginal_relation:lift(self.marginal_relation.clone(),autodiff),marginal_token:self.marginal_token.clone().map(|token|lift(token,autodiff)),
            marginal_empty:lift(self.marginal_empty.clone(),autodiff),present:self.present.clone(),input_closed:self.input_closed}
    }
    /// The soft-evidence sign test's input path (decision 3): same mask, input mixture closed.
    pub fn with_input_closed(mut self)->Self {self.input_closed=true;self}
}

impl TripletStep {
    /// The next soft mask from this call's marginals.
    pub fn soft_mask(&self,marginals:&FieldMarginals)->SoftMask {
        SoftMask::from_marginals(marginals,&self.heads.byte_conditionals,&self.context,self.no_relation)
    }
    /// log P(byte class | token) of endpoint points `[field, owner, token, class]` under this
    /// call's byte conditionals (the factor ψ(t,b) = ψ(t)·P(b|t) folds into the leaf), attached.
    pub fn byte_log_probs(&self,points:&[[usize;4]])->Tensor<1> {
        let device=self.hidden.device();let count=points.len();
        if count==0 {return Tensor::zeros([0],&device);}
        let [batch,queries,_]=self.hidden.dims();
        let query=self.heads.byte_conditionals.queries.clone();let source=self.heads.byte_conditionals.source.clone();
        let [_,owners,classes]=query.dims();let width=source.dims()[1];
        assert!(owners==batch*queries&&points.iter().all(|point|point[0]<4&&point[1]<owners&&point[2]<width&&point[3]<classes));
        let column=|value:&dyn Fn(&[usize;4])->usize|int(points.iter().map(|point|value(point) as i32).collect(),[count],&device);
        let query_rows=column(&|point|point[0]*owners+point[1]);
        let source_rows=column(&|point|(point[1]/queries)*width+point[2]);
        let logits=query.reshape([4*owners,classes]).select(0,query_rows)+source.reshape([batch*width,classes]).select(0,source_rows.clone());
        let outside=self.context.byte_outside.clone().reshape([batch*width,classes]).select(0,source_rows);
        let log=log_softmax(logits.mask_fill(outside,f32::NEG_INFINITY),1);
        log.gather(1,column(&|point|point[3]).reshape([count,1])).reshape([count])
    }
}

#[cfg(test)]
#[path = "triplet_head_tests.rs"]
pub(crate) mod tests;
