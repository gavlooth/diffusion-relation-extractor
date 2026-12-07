//! The denoiser network of the faithful head (`docs/faithful_head_plan.md` §A2): one pass at a
//! masked state gives, for every slot, the Eq.(10) potentials of its five fields, the Eq.(11)
//! transition gates and (at a document’s first slot) the gates of ρ, plus the soft
//! evidence of hidden fields. The chain circuit
//! (`chain_circuit`) reads these outputs. The revision head reads that call's circuit scores
//! to decide which predicted fields become soft again.
use std::{collections::BTreeMap,sync::Arc};
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu,log_softmax,sigmoid,softplus};
use dre_core::{BatchLayout,Precision,project};
use dre_grassmann_flow::{GrassmannFlow,GrassmannFlowConfig,GrassmannInvariants};
use crate::chain_circuit::{ByteConditionals,ChainCall,ChainCircuit,ChainCircuitConfig,FieldLogFactors,HeadOutputs,ChainEvidence,FieldEvidence};
use crate::chain_circuit::{CHAIN_FIELDS,ChainDocument,ConditionPass,HeldFieldLaws,HeldRows,ProjectedChainSource};
#[cfg(test)]
use crate::chain_circuit::FieldMarginals;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::field_state::{FieldReference, MaskedState};
use crate::count_features::{COUNT_CONDITIONING_WIDTH,COUNT_GROUPS,COUNT_SCALARS,COUNT_SCALAR_GROUPS,CountContext,StateMeasures,count_conditioning,count_relation_features,count_scalars,state_measures};
use crate::plan::{SlotPlan, SlotTensors, int};
use crate::pointer::{ByteProjection, PointerHead, PreparedPointerSource, SourcePointerContext};
use crate::relation_domains::RelationDomains;
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};
/// Learned attention-pooling heads for document tokens and materialized slots (replaces R05 flat means).
pub const COUNT_POOL_HEADS:usize=4;
/// Units of each pooled-state projection of the count network (document, slots), generous per AGENTS.md.
pub const COUNT_POOLED_WIDTH:usize=256;
/// Inputs of `count_first`: the two pooled projections, document conditioning, ln(1+n̂), and the gated state scalars.
pub const COUNT_FIRST_INPUTS:usize=2*COUNT_POOLED_WIDTH+COUNT_CONDITIONING_WIDTH+1+COUNT_SCALARS;
/// Fourier input width and learned latent dimension of the missing-count value MLP (replaces R04 7-feature basis).
pub const COUNT_VALUE_DIM:usize=64;
pub const COUNT_LATENT:usize=64;

/// Per-document H070 count prior, the operational canvas limit supplied by the caller, and the
/// pass's context for the count network's state inputs (level, call, previous measures; H095).
#[derive(Debug,Clone)]
pub struct CountPriorInput {
    pub row:usize,
    pub document:usize,
    pub prior:crate::slot_born::CountPrior,
    pub max_slots:usize,
    pub context:CountContext,
}

impl CountPriorInput {
    /// Build the H070 prior from the source identity, source language, raw UTF-8 byte length, and
    /// an explicit caller-selected operational slot limit; the context starts at level 1, call 0.
    pub fn h070_document(row:usize,document:usize,source:&str,language:&str,raw_utf8_bytes:usize,max_slots:usize)
        ->Result<Self,String>{
        Ok(Self{row,document,prior:crate::slot_born::CountPrior::h070(source,language,raw_utf8_bytes)?,max_slots,
            context:CountContext{level:1.0,..CountContext::default()}})
    }
}

/// Normalized missing-fact law for one pre-opening document state.
#[derive(Debug,Clone)]
pub struct MissingCountDistribution {
    pub row:usize,
    pub document:usize,
    pub n_hat:usize,
    /// Σ P(EMPTY) over the document's slots in the pre-opening pass; n̂ = round(slots - this).
    pub empty_mass:f64,
    /// slots - Σ P(EMPTY), unrounded: the expected filled slots the baseline conditions on (H108).
    pub filled:f64,
    pub max_slots:usize,
    /// The state measures the law read (H095): the caller carries them to the next pass.
    pub measures:StateMeasures,
    /// `log q(m)` for `m = 0..=max_slots - existing_slots`.
    pub log_probabilities:Tensor<1>,
}

/// What one document's missing-count law reads at a pre-opening pass. Given these, the law depends
/// only on the three count layers, so they can be kept and the law recomputed (`count_fit`).
#[derive(Debug,Clone)]
pub struct CountLawInput {
    pub row:usize,
    pub document:usize,
    pub n_hat:usize,
    pub empty_mass:f64,
    /// slots - Σ P(EMPTY), unrounded (n̂ is its rounding): the baseline's n.
    pub filled:f64,
    pub max_slots:usize,
    /// The document's slots at the pass.
    pub slots:usize,
    /// P(EMPTY) of each of the document's slots at the pass (empty when the pass has no posterior).
    pub slot_empty:Vec<f32>,
    /// The state measures, their change since the previous pass, and the network's scalar inputs (`count_scalars`).
    pub measures:StateMeasures,
    pub change:StateMeasures,
    pub scalars:Vec<f32>,
    /// Concatenated attention pools of the document's source and relay states and of its
    /// current slot states, followed by the document conditioning. Archived frames may omit the
    /// conditioning values, whose contribution is then zero.
    pub pooled:Tensor<2>,
    /// The baseline's log weights of the missing count `m` on the legal support: the posterior of
    /// the H070 prior's count given `filled` survivors at the pass's level (H108, `CountPrior::missing_log_weights`).
    pub prior_log_masses:Vec<f64>,
}

/// The prior log mass of padding past a row's support in a batched count law: exact zero probability after softmax.
const COUNT_PADDING_LOG_MASS:f32=f32::NEG_INFINITY;
const REMASK_BASE_FEATURES_PER_FIELD:usize=7;
const REMASK_FEATURES_PER_FIELD:usize=REMASK_BASE_FEATURES_PER_FIELD+2;

enum RemaskOwners<'a> {
    None,
    All,
    Selected(&'a [usize]),
}

fn held_remask_features(log_p:f64)->[f32;2] {
    // Keep arbitrarily small probabilities finite while retaining their ordering on the log scale.
    if log_p==f64::NEG_INFINITY {return [-1.0,0.0];}
    if log_p>=0.0 {return [0.0,0.0];}
    let p=log_p.exp();
    let q=-log_p.exp_m1();
    if q<=0.0 {return [0.0,0.0];}
    [(log_p/(1.0-log_p)) as f32,(-p*log_p-q*q.ln()) as f32]
}

fn complete_held_fact(state:&MaskedState,owner:usize,no_relation:usize)->Option<[usize;CHAIN_FIELDS]> {
    let [Some(relation),Some(ss),Some(se),Some(os),Some(oe)]=state.owner_conditioning(owner) else{return None;};
    if relation==no_relation {return None;}
    let bytes=state.reference().boundaries(owner);
    let (ss,se,os,oe)=(*bytes.get(ss)?,*bytes.get(se)?,*bytes.get(os)?,*bytes.get(oe)?);
    (ss<se&&os<oe).then_some([relation,ss,se,os,oe])
}

/// Log of one plus the number of other slots holding the same directed fact.
fn held_fact_repeats(documents:&[ChainDocument],state:&MaskedState,queries:usize,no_relation:usize)->Vec<f32> {
    let mut feature=vec![0.0;state.owners()];
    for document in documents {
        let facts=document.slots.iter().filter_map(|&slot|{
            let owner=document.row*queries+slot;
            complete_held_fact(state,owner,no_relation).map(|key|(owner,key))
        }).collect::<Vec<_>>();
        let mut multiplicity=BTreeMap::new();
        for &(_,key) in &facts {*multiplicity.entry(key).or_insert(0usize)+=1;}
        for (owner,key) in facts {feature[owner]=(multiplicity[&key] as f32).ln();}
    }
    feature
}

fn held_log_margin(log_held:f32,log_other:f32)->Result<f32,String> {
    match (log_held,log_other) {
        (f32::NEG_INFINITY,other) if other.is_finite()=>Ok(-1.0),
        (held,f32::NEG_INFINITY) if held.is_finite()=>Ok(1.0),
        (held,other) if held.is_finite()&&other.is_finite()=>{
            let margin=f64::from(held)-f64::from(other);
            Ok((margin/(1.0+margin.abs())) as f32)
        }
        _=>Err("held replacement law has no finite canonical value".into()),
    }
}

fn held_margin_pairs(step:&TripletStep,state:&MaskedState,pass:&ConditionPass,held:&HeldRows,
    selected:Option<&[usize]>,retain_for:Option<&[bool]>)->Result<(Vec<Option<(f32,f32)>>,Vec<HeldFieldLaws>),String>{
    let [batch,queries,_]=step.hidden.dims();
    let device=step.hidden.device();
    let _component=dre_core::profile::component("held_runner_up_features",||device.clone());
    let documents=step.call.documents();
    let mut features=vec![None;batch*queries*CHAIN_FIELDS];
    let selected=selected.map(|owners|{
        let mut selected=vec![false;batch*queries];
        for &owner in owners {selected[owner]=true;}
        selected
    });
    let mut requested=documents.iter().map(|document|vec![[None;CHAIN_FIELDS];document.slots.len()]).collect::<Vec<_>>();
    for (d,((document,flags),requested)) in documents.iter().zip(&held.held).zip(&mut requested).enumerate() {
        let retain=retain_for.is_some_and(|eligible|eligible[d]);
        for ((&slot,flags),requested) in document.slots.iter().zip(flags).zip(requested) {
            let owner=document.row*queries+slot;
            if selected.as_ref().is_some_and(|selected|!selected[owner]) {continue;}
            for field in 0..CHAIN_FIELDS {
                let value=state.revealed_indices()[owner][field];
                if flags[field] {
                    requested[field]=Some(value.ok_or("held field has no predicted value")?);
                } else if retain {
                    // A prediction without a saved law can still reopen and
                    // needs a replacement law without contributing a held feature.
                    requested[field]=value;
                }
            }
        }
    }
    let (pairs,laws)=pass.held_value_and_runner_up_log_masses(&requested,held,state.reference(),retain_for.is_some())?;
    for (((document,requested),flags),pairs) in documents.iter().zip(&requested).zip(&held.held).zip(&pairs) {
        for (((&slot,requested),flags),pairs) in document.slots.iter().zip(requested).zip(flags).zip(pairs) {
            let owner=document.row*queries+slot;
            for field in 0..CHAIN_FIELDS {
                if !flags[field] || requested[field].is_none() {continue;}
                features[owner*CHAIN_FIELDS+field]=Some(pairs[field].ok_or("missing held margin pair")?);
            }
        }
    }
    Ok((features,laws))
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

fn fresh_count_output(device:&Device)->Linear {
    let mut layer=LinearConfig::new(512,COUNT_LATENT).with_bias(false)
        .with_initializer(Initializer::Normal {mean:0.0,std:1e-2}).init(device);
    layer.bias=Some(Initializer::Zeros.init([COUNT_LATENT],device));
    layer
}

impl TripletDenoiserConfig {
    pub fn init(&self, device:&Device)->TripletDenoiser {
        self.init_with_relay_width(self.hidden,device)
    }

    pub fn init_with_relay_width(&self, relay_width:usize,device:&Device)->TripletDenoiser {
        assert!(self.hidden>1 && self.slot_chunk>0 && self.gate_groups>0);
        let h=self.hidden;let groups=self.gate_groups;
        let field=||LinearConfig::new(h,h).with_bias(false).init(device);
        // Raw parameters of SOFT_MASK_INITIAL: ω_s = σ(scale), ω_a = softplus, ω_b = −softplus.
        let scalar=|value:f64|Initializer::Constant {value}.init([1],device);
        let soft_mask=|[scale,steepness,centre]:[f64;3]|[scalar((scale/(1.0-scale)).ln()),scalar(steepness.exp_m1().ln()),
            scalar((-centre).exp_m1().ln())];
        let embedding=Initializer::Normal {mean:0.0,std:0.02};
        let sparse=SparseGlobalAttentionConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim)
            .with_precision(self.precision);
        // The fresh band correction starts at one hundredth of its log score.
        let span_pair_initial=0.01f64;
        let span_pair_raw=span_pair_initial+(-(-span_pair_initial).exp_m1()).ln();
        // Zero gate outputs give W and ρ themselves (Eq.(11) with G = 1).
        let gate=|width:usize|LinearConfig::new(h,width).with_initializer(Initializer::Zeros).init(device);
        let mut denoiser=TripletDenoiser {
            relation_mask:embedding.init([h],device),
            inactive_endpoint:embedding.init([4,h],device),
            // Extra adaptation (AGENTS.md "Faithful first"): replace the averaged R19 linear
            // field projections with a generous 3-layer MLP over all five un-averaged field
            // embeddings plus revealed, strength, supplied and entropy scalars (5H + 20 -> 2H -> 2H -> H)
            // so start/end identity and cross-field conditioning survive into the slot query.
            field_query_in:LinearConfig::new(5*h+4*CHAIN_FIELDS,2*h).init(device),
            field_query_mid:LinearConfig::new(2*h,2*h).init(device),
            field_query_out:LinearConfig::new(2*h,h).init(device),
            endpoint_interaction_out:LinearConfig::new(endpoint_interaction_width(h),h)
                .with_bias(false).with_initializer(Initializer::Zeros).init(device),
            slot_contrast:LinearConfig::new(2*h,h).init(device),
            soft_mask_relation:soft_mask(SOFT_MASK_INITIAL[0]),soft_mask_endpoint:soft_mask(SOFT_MASK_INITIAL[1]),
            soft_evidence:Initializer::Zeros.init([2],device),
            span_pair_strength:Initializer::Constant {value:span_pair_raw}.init([2],device),
            span_pair_oob_before:Initializer::Zeros.init([2],device),
            span_pair_oob_wide:Initializer::Zeros.init([2],device),
            step_bias:Initializer::Normal {mean:0.0,std:0.02}.init([h],device),
            query_norm:RmsNormConfig::new(h).init(device),
            sparse_global_attention_1:SparseGlobalAttention1::new(&sparse,device),
            graph:GraphMixerConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim).with_graph_hidden(self.graph_hidden).with_precision(self.precision).init(device),
            relay_readout:LinearConfig::new(4*relay_width,h).init(device),
            sparse_global_attention_2:SparseGlobalAttention2::new(&sparse,device),
            graph_final:GraphMixerConfig::new().with_hidden(h).with_heads(self.heads).with_head_dim(self.head_dim).with_graph_hidden(self.graph_hidden).with_precision(self.precision).init(device),
            grassmann_flow:{
                let gf_heads=if h>=64 && h%4==0 {4} else if h>=4 && h%2==0 {2} else {1};
                let head_dim=h/gf_heads;
                let gf_rank=if head_dim>=16 && head_dim%8==0 {8}
                    else if head_dim>=8 && head_dim%4==0 {4}
                    else if head_dim>=4 && head_dim%2==0 {2}
                    else {head_dim};
                let gf_subspaces=head_dim/gf_rank;
                GrassmannFlowConfig::new()
                    .with_hidden(h)
                    .with_heads(gf_heads)
                    .with_subspaces(gf_subspaces)
                    .with_rank(gf_rank)
                    .with_zero_init_output(true)
                    .with_precision(self.precision)
                    .init(device)
            },
            head_norm:RmsNormConfig::new(h).init(device),
            relation_head:{
                let mut layer=field();
                layer.bias=Some(Initializer::Zeros.init([h],device));
                layer
            },
            pointer_head:PointerHead::new(h,device).with_precision(self.precision),
            chain_circuit:ChainCircuitConfig::new(h)
                .with_states(self.circuit_states).with_gate_groups(groups).with_precision(self.precision)
                .init(device),
            gate_head:GateHead {transition:gate(groups*groups),initial:gate(groups)},
            source_query_position:field(),
            // Generous learned count head (replaces R04 fixed 7-feature basis and R05 flat means):
            // 4-head learned attention pooling over document tokens and slots -> 256-wide projections,
            // 512-wide state MLP -> 64-dim latent scored against a learned 64 -> 256 -> 64 count-value MLP.
            // A small final weight exposes both state and count-value layers to first-update gradients.
            count_doc_pool:LinearConfig::new(h,COUNT_POOL_HEADS).init(device),
            count_slot_pool:LinearConfig::new(h,COUNT_POOL_HEADS).init(device),
            count_document:LinearConfig::new(COUNT_POOL_HEADS*h,COUNT_POOLED_WIDTH).init(device),
            count_slot:LinearConfig::new(COUNT_POOL_HEADS*h,COUNT_POOLED_WIDTH).init(device),
            count_first:LinearConfig::new(COUNT_FIRST_INPUTS,512).init(device),
            count_second:LinearConfig::new(512,512).init(device),
            count_output:fresh_count_output(device),
            count_value_in:LinearConfig::new(COUNT_VALUE_DIM,256).init(device),
            count_value_out:LinearConfig::new(256,COUNT_LATENT).init(device),
            count_gates:Initializer::Zeros.init([COUNT_GROUPS],device),
            // H139, extra adaptation: two layers of twice the slot width let each decision
            // combine context and the circuit evidence from all five annotation fields.
            remask_in:{
                let old_width=h+CHAIN_FIELDS*REMASK_BASE_FEATURES_PER_FIELD;
                let new_width=h+CHAIN_FIELDS*REMASK_FEATURES_PER_FIELD;
                let mut layer=LinearConfig::new(old_width,2*h).init(device);
                let extra=Tensor::zeros([new_width-old_width,2*h],device);
                layer.weight=layer.weight.map(|weight|Tensor::cat(vec![weight.detach(),extra],0).detach()).set_require_grad(true);
                layer
            },
            remask_hidden:LinearConfig::new(2*h,2*h).init(device),
            // H145: small Normal(0, 1e-2) weight with exact zero bias keeps initial logits near zero
            // while giving remask_hidden and remask_in immediate nonzero gradients on update 1.
            remask_out:{
                let mut layer=LinearConfig::new(2*h,CHAIN_FIELDS)
                    .with_initializer(Initializer::Normal { mean: 0.0, std: 1e-2 })
                    .init(device);
                if let Some(bias)=layer.bias.take() {
                    layer.bias=Some(bias.map(|value|value.zeros_like()).set_require_grad(true));
                }
                layer
            },
            hidden:h,slot_chunk:self.slot_chunk,mixed:self.precision==Precision::Bf16Mixed,
        };
        // H155: seed the fresh readout so task gradients reach the learned flow on its first update.
        // The zero bias and the checkpoint's trained projection both retain their meaning.
        let shape=denoiser.grassmann_flow.output.weight.dims();
        denoiser.grassmann_flow.output.weight=Initializer::Normal {mean:0.0,std:1e-2}.init(shape,device);
        denoiser
    }
}

/// The per-slot decisions of Eq.(11) (owner 2026-11-20: "per slot desicions"): from each slot's
/// final hidden state, a G×G transition log-gate grid and G initial-state gates.
/// Its own parameter group at 10⁻³ outside the global clip (S2 Table 5 "Router LR").
#[derive(Module, Debug)]
pub struct GateHead {
    pub transition:Linear,
    pub initial:Linear,
}

#[derive(Module, Debug)]
pub struct TripletDenoiser {
    pub relation_mask:Param<Tensor<1>>,
    pub inactive_endpoint:Param<Tensor<2>>,
    pub field_query_in:Linear,pub field_query_mid:Linear,pub field_query_out:Linear,
    /// Projects the joint token and offset moment into a residual endpoint embedding.
    pub endpoint_interaction_out:Linear,
    /// Leave-one-out document slot contrast (2H -> H) before SparseGlobalAttention1 so each slot
    /// sees its own field state contrasted against the other slots in its document before reading
    /// the source text (breaks duplicate slot collapse at O(Q·H) cost).
    pub slot_contrast:Linear,
    /// S1 Eq.(3) soft-mask strength per family (relation, endpoint): raw (scale, steepness,
    /// offset) with ω_s = σ(scale), ω_a = softplus(steepness), ω_b = −softplus(offset).
    pub soft_mask_relation:[Param<Tensor<1>>;3],pub soft_mask_endpoint:[Param<Tensor<1>>;3],
    /// Soft-evidence raw strength parameter per family (relation, endpoint), owner requirement
    /// (2026-11-02): effective strength κ = 9·σ(raw − offset) ∈ (0, 9) (D2/D3), giving the factor
    /// m_f^{κλ_f} after normalisation; starts at 0.0 (κ = ln 2, weighted by λ).
    pub soft_evidence:Param<Tensor<1>>,
    /// Raw start-conditioned end-bias strength per role. Softplus gives the positive
    /// multiplier of SpanPrior's banded `[B, T, max_width]` interval scores.
    pub span_pair_strength:Param<Tensor<1>>,
    /// Per-role fallback if the proposed end precedes its start.
    pub span_pair_oob_before:Param<Tensor<1>>,
    /// Per-role fallback for spans wider than the band and for NONE or inactive starts.
    pub span_pair_oob_wide:Param<Tensor<1>>,
    pub query_norm:RmsNorm,
    pub step_bias:Param<Tensor<1>>,
    pub sparse_global_attention_1:SparseGlobalAttention1,pub graph:GraphMixer,
    /// Projects the encoder's 4-stream persistent global document relays `[docs, R, 4, H] -> [docs, R, H]`
    /// so SparseGlobalAttention2 reads each document's 16 global relays alongside its source tokens.
    pub relay_readout:Linear,
    pub sparse_global_attention_2:SparseGlobalAttention2,
    /// Second cross-slot mixer after SparseGlobalAttention2 so slots see each other's h_final + relay
    /// reads before emitting field potentials and circuit gates (reduces duplicate slot collisions).
    pub graph_final:GraphMixer,
    /// Single Multi-Subspace Grassmann Flow layer over each document's active slots (zero-init
    /// residual output projection so contribution can be measured cleanly from v19 parity).
    pub grassmann_flow:GrassmannFlow,
    pub head_norm:RmsNorm,pub relation_head:Linear,
    pub pointer_head:PointerHead,pub chain_circuit:ChainCircuit,pub gate_head:GateHead,
    pub source_query_position:Linear,
    /// The count network: 4-head attention pooling over document tokens and slots, generous
    /// projections and 512-wide state MLP, learned count-value MLP, and scalar group gates.
    pub count_doc_pool:Linear,pub count_slot_pool:Linear,
    pub count_document:Linear,pub count_slot:Linear,
    pub count_first:Linear,pub count_second:Linear,pub count_output:Linear,
    pub count_value_in:Linear,pub count_value_out:Linear,
    pub count_gates:Param<Tensor<1>>,
    pub remask_in:Linear,pub remask_hidden:Linear,pub remask_out:Linear,
    hidden:usize,slot_chunk:usize,mixed:bool,
}

/// Source banks and the span prior's endpoint potentials, prepared once per batch.
#[derive(Debug,Clone)]
pub struct TripletSourceCache {
    pub early_bank:SourceBank,pub final_bank:SourceBank,
    pub relay_slots_per_document:usize,pub relay_docs_per_row:usize,
    /// Projected document relays `[docs, R, H]` and flat document start index per physical row,
    /// reused by `count_doc_pool` at zero extra projection cost.
    pub projected_relays:Option<Tensor<3>>,
    pub doc_offsets:Vec<usize>,
    /// The span prior's per-token endpoint log potentials `[B,T+1]` per endpoint field
    /// (encoder audit: the mention head's interval scores as an Eq.(10) channel on the endpoints).
    pub token_priors:Option<[Tensor<2>;4]>,
    /// Banded width-W interval scores `[B, T, W]` preserving exact `(start, end)` pairing.
    pub span_band:Option<Tensor<3>>,
    /// Frozen predictions share the source projections across calls.
    pub prepared_extraction:Option<PreparedExtractionSource>,
}

impl TripletSourceCache {
    /// Gather or repeat one-document source rows while keeping the physical token width.
    pub fn select_rows(&self,rows:&[usize])->Self {
        assert!(self.doc_offsets.iter().copied().eq(0..self.doc_offsets.len()),"each source row has one document");
        if rows.iter().copied().eq(0..self.doc_offsets.len()) {return self.clone();}
        let device=self.early_bank.key.device();
        let at=int(rows.iter().map(|&row|row as i32).collect(),[rows.len()],&device);
        let bank=|bank:&SourceBank|SourceBank{key:bank.key.clone().select(0,at.clone()),value:bank.value.clone().select(0,at.clone())};
        Self {early_bank:bank(&self.early_bank),final_bank:bank(&self.final_bank),
            relay_slots_per_document:self.relay_slots_per_document,relay_docs_per_row:self.relay_docs_per_row,
            projected_relays:self.projected_relays.as_ref().map(|p|p.clone().select(0,at.clone())),
            doc_offsets:(0..rows.len()).collect(),
            token_priors:self.token_priors.as_ref().map(|p|p.each_ref().map(|t|t.clone().select(0,at.clone()))),
            span_band:self.span_band.as_ref().map(|p|p.clone().select(0,at)),
            prepared_extraction:None}
    }

    pub fn without_autodiff(&self)->Self {
        Self {early_bank:self.early_bank.without_autodiff(),final_bank:self.final_bank.without_autodiff(),
            relay_slots_per_document:self.relay_slots_per_document,relay_docs_per_row:self.relay_docs_per_row,
            projected_relays:self.projected_relays.clone().map(Tensor::inner),doc_offsets:self.doc_offsets.clone(),
            token_priors:self.token_priors.clone().map(|p|p.map(Tensor::inner)),
            span_band:self.span_band.clone().map(Tensor::inner),prepared_extraction:self.prepared_extraction.clone()}
    }
}

type CountDocument = (usize,usize,(usize,usize));

#[derive(Debug,Clone)]
pub struct PreparedExtractionSource {
    tables:ProjectedChainSource,
    count_documents:Vec<CountDocument>,
    count_pool:Tensor<2>,
    pointer:PreparedPointerSource,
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
    /// The posterior of the step's own state that the count law read (`step_with_count_inputs`),
    /// kept for the soft mask built from the same state (`own_canonical_marginals`).
    pub own_posterior:Option<crate::chain_circuit::EvidencePosterior>,
    /// Attached pre-opening revision logits, in physical slot order, for auxiliary supervision.
    pub remask_logits:Option<Tensor<3>>,
    pub doc_relays:Option<Tensor<3>>,
    pub doc_offsets:Vec<usize>,
    pub context:SourcePointerContext,
    pub no_relation:usize,
    pub document_legal_labels:Vec<Vec<usize>>,
}

impl TripletDenoiser {
    pub fn prepare(&self,h_early:Tensor<3>,h_final:Tensor<3>,relays_final:Option<Tensor<4>>,layout:&BatchLayout)->TripletSourceCache {
        let _phase=dre_core::profile::phase("denoiser.prepare",||h_final.device());
        let missing=layout.valid.clone().lower_elem(0.5);
        let early_bank=self.sparse_global_attention_1.project_bank(h_early.mask_fill(missing.clone(),0.0));
        let clean_final=h_final.mask_fill(missing,0.0);
        let mut doc_offsets=Vec::with_capacity(layout.host.batch());
        let mut cursor_offset=0usize;
        for row_docs in layout.host.documents_per_row() {doc_offsets.push(cursor_offset);cursor_offset+=row_docs.len();}
        let (final_source,relay_slots_per_document,relay_docs_per_row,projected_relays)=if let Some(relays)=relays_final {
            let [relay_capacity,relay_slots,streams,relay_width]=relays.dims();
            let docs=layout.host.document_count();
            let h=self.hidden;
            assert!(docs<=relay_capacity,"encoder relays must cover every document in the layout");
            assert_eq!(streams,4,"encoder relays have 4 oHC streams");
            assert_eq!(streams*relay_width,self.relay_readout.weight.dims()[0],"raw encoder relay width must match relay readout");
            let device=clean_final.device();
            // The encoder puts real documents first and pads the document axis for execution.
            let relays=if docs<relay_capacity {relays.narrow(0,0,docs)}else{relays};
            let projected=project(&self.relay_readout,relays.reshape([docs*relay_slots,streams*relay_width]),self.mixed)
                .reshape([docs,relay_slots,h]);
            let docs_per_row=layout.host.documents_per_row().iter().map(Vec::len).max().unwrap_or(0);
            let mut cursor=0usize;
            let mut row_relays=Vec::with_capacity(layout.host.batch());
            for row_docs in layout.host.documents_per_row() {
                let count=row_docs.len();
                let mut row_tensor=if count>0 {
                    projected.clone().slice([cursor..cursor+count,0..relay_slots,0..h]).reshape([1,count*relay_slots,h])
                } else {
                    Tensor::zeros([1,0,h],&device)
                };
                cursor+=count;
                if count<docs_per_row {
                    row_tensor=Tensor::cat(vec![row_tensor,Tensor::zeros([1,(docs_per_row-count)*relay_slots,h],&device)],1);
                }
                row_relays.push(row_tensor);
            }
            let packed_relays=Tensor::cat(row_relays,0);
            (Tensor::cat(vec![clean_final,packed_relays],1),relay_slots,docs_per_row,Some(projected))
        } else {
            (clean_final,0,0,None)
        };
        TripletSourceCache {
            early_bank,
            final_bank:self.sparse_global_attention_2.project_bank(final_source),
            relay_slots_per_document,
            relay_docs_per_row,
            projected_relays,
            doc_offsets,
            token_priors:None,
            span_band:None,
            prepared_extraction:None,
        }
    }

    /// Prepare projections for calls that use this source, relation inventory, and prior order.
    pub fn prepare_extraction_source(&self,cache:&mut TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,priors:&[CountPriorInput])->Result<(),String> {
        cache.prepared_extraction=None;
        if context.values.device().is_autodiff() || relations.device().is_autodiff() {return Ok(());}
        let count_documents=priors.iter().map(|prior| {
            let range=context.document_ranges.get(prior.row).and_then(|row|row.get(prior.document)).copied()
                .ok_or("count prior identifies a missing document")?;
            Ok((prior.row,prior.document,range))
        }).collect::<Result<Vec<_>,String>>()?;
        let count_pool=self.count_document_pool(context,&cache.projected_relays,&cache.doc_offsets,&count_documents);
        let tables=self.chain_circuit.project_source(context,relations);
        let pointer=ByteProjection::prepare_source(&self.pointer_head,context);
        cache.prepared_extraction=Some(PreparedExtractionSource{tables,count_documents,count_pool,pointer});
        Ok(())
    }

    fn slot_hidden(&self,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        reference:&FieldReference,query:Tensor<3>)->Tensor<3>{
        let [batch,queries,_]=query.dims();
        if queries==0 {return query;}
        let invalid=slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
        let ranges:Vec<_>=(0..queries).step_by(self.slot_chunk).map(|start|start..(start+self.slot_chunk).min(queries)).collect();
        let outside_chunks:Vec<_>=ranges.iter().map(|range|context.attention_outside.clone().slice([0..batch,range.clone()])).collect();
        let early=Tensor::cat(ranges.iter().zip(&outside_chunks).map(|(range,outside)|self.sparse_global_attention_1.forward(query.clone().slice([0..batch,range.clone()]),&cache.early_bank,outside.clone())).collect(),1);
        let mixed=self.graph.forward(early,slots).mask_fill(invalid.clone(),0.0);
        let relay_outside=if cache.relay_slots_per_document>0 {
            let r=cache.relay_slots_per_document;let docs=cache.relay_docs_per_row;
            Some(context.relay_documents_outside.clone().unsqueeze_dim::<4>(3)
                .expand([batch,queries,docs,r]).reshape([batch,queries,docs*r]))
        } else { None };
        let attended=Tensor::cat(ranges.iter().zip(outside_chunks).map(|(range,outside)|{
            let mask=match &relay_outside {
                Some(relay)=>Tensor::cat(vec![outside,relay.clone().slice([0..batch,range.clone()])],2),
                None=>outside,
            };
            self.sparse_global_attention_2.forward(mixed.clone().slice([0..batch,range.clone()]),&cache.final_bank,mask)
        }).collect(),1).mask_fill(invalid.clone(),0.0);
        let after_graph=self.graph_final.forward(attended,slots).mask_fill(invalid.clone(),0.0);
        let after_grassmann=self.apply_document_grassmann_flow(after_graph,reference,false).0;
        self.head_norm.forward(after_grassmann).mask_fill(invalid,0.0)
    }

    /// Circuit leaf potentials and gates after the shared slot network.
    #[allow(clippy::too_many_arguments)]
    fn project_heads(&self,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,hidden:Tensor<3>,
        packed_source:&crate::document_product::PreparedDocumentSource<'_>,start_embeddings:[Tensor<3>;2],start_revealed:[Tensor<3>;2],start_token_revealed:[Tensor<3>;2],no_relation:usize)->HeadOutputs{
        let [batch,queries,h]=hidden.dims();let device=context.values.device();
        let owned;
        let pointer_source=match &cache.prepared_extraction {
            Some(prepared)=>&prepared.pointer,
            None=>{
                owned=ByteProjection::prepare_source(&self.pointer_head,context);
                &owned
            }
        };
        let groups=self.gate_head.initial.weight.val().dims()[1];
        let labels=relations.dims()[0];
        if queries==0 {
            let byte_queries=Tensor::zeros([4,0,context.byte_classes],&device);
            return HeadOutputs {
                relations:relations.clone(),no_relation,
                relation_log_potential:Tensor::zeros([batch,0,labels],&device),
                endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([batch,0,context.none+1],&device)),
                byte_conditionals:ByteConditionals {queries:byte_queries,source:pointer_source.byte_logits.clone()},
                transition_log_gates:Tensor::zeros([batch,0,groups,groups],&device),
                initial_log_gates:Tensor::zeros([batch,0,groups],&device),
                virtual_evidence:None,
            };
        }
        let mut pointer=self.pointer_head.features(hidden.clone(),context,packed_source,start_embeddings,start_revealed.clone(),cache.token_priors.as_ref(),pointer_source);
        if let Some(band)=&cache.span_band {
            let tokens=context.none;
            let max_width=band.dims()[2].min(tokens);
            if max_width>0 {
                let strengths=softplus(self.span_pair_strength.val(),1.0);
                let before=self.span_pair_oob_before.val();
                let wide=self.span_pair_oob_wide.val();
                let band_slice=if band.dims()[2]==max_width {band.clone()} else {band.clone().slice([0..batch,0..tokens,0..max_width])};
                let legal_ends=context.outside.clone().slice([0..batch,0..queries,0..tokens]).bool_not()
                    .bool_and(context.query_missing.clone().bool_not().expand([batch,queries,tokens]));
                for role in 0..2 {
                    let start_field=role*2;
                    let end_field=role*2+1;
                    let predicted=log_softmax(pointer.token[start_field].clone(),2)
                        .mask_fill(context.query_missing.clone(),f32::NEG_INFINITY);
                    let fixed=start_revealed[role].clone().equal_elem(1.0).expand([batch,queries,tokens+1]);
                    let start_log=predicted.mask_where(fixed,start_token_revealed[role].clone().log());
                    let outside=Tensor::cat(vec![before.clone().slice([role..role+1]),wide.clone().slice([role..role+1])],0);
                    let end_bias=crate::span_band::banded_span_bias(start_log,band_slice.clone(),outside,legal_ends.clone());
                    let scaled=end_bias*strengths.clone().slice([role..role+1]).reshape([1,1,1]);
                    let full=Tensor::cat(vec![scaled,Tensor::zeros([batch,queries,1],&device)],2);
                    pointer.token[end_field]=(pointer.token[end_field].clone()+full)
                        .mask_fill(context.outside.clone(),f32::NEG_INFINITY)
                        .mask_fill(context.query_missing.clone(),0.0);
                }
            }
        }
        // EMPTY is an ordinary per-slot relation value, not an absorbing chain terminator.
        let relation_log_potential=domains.mask_logits(project(&self.relation_head,hidden.clone(),self.mixed)
            .reshape([batch*queries,h]).matmul(relations.clone().swap_dims(0,1))
            .div_scalar((h as f64).sqrt()).reshape([batch,queries,labels]));
        let projection=ByteProjection::new(&pointer.byte_queries,context,pointer_source);
        HeadOutputs {
            relations:relations.clone(),no_relation,relation_log_potential,endpoint_log_potential:pointer.token,
            byte_conditionals:ByteConditionals {queries:projection.query,source:projection.source},
            transition_log_gates:project(&self.gate_head.transition,hidden.clone(),self.mixed).reshape([batch,queries,groups,groups]),
            initial_log_gates:project(&self.gate_head.initial,hidden.clone(),self.mixed),
            virtual_evidence:None,
        }
    }

    /// Runs the single Multi-Subspace Grassmann Flow layer strictly per document (zero cross-document
    /// leakage in packed batch rows) via one batched `forward_bidirectional` call.
    fn apply_document_grassmann_flow(
        &self,
        x:Tensor<3>,
        reference:&FieldReference,
        record_invariants:bool,
    )->(Tensor<3>,Option<GrassmannInvariants>) {
        let [batch,queries,h]=x.dims();
        let total=batch*queries;
        if total==0 {
            return (x,record_invariants.then(GrassmannInvariants::default));
        }
        let mut doc_groups:std::collections::BTreeMap<(usize,usize),Vec<usize>>=std::collections::BTreeMap::new();
        for row in 0..batch {
            for q in 0..queries {
                let flat=row*queries+q;
                if let Some(slot)=reference.owner_slot(flat) {
                    doc_groups.entry((row,slot.document)).or_default().push(flat);
                }
            }
        }
        if doc_groups.is_empty() {
            return (x,record_invariants.then(GrassmannInvariants::default));
        }
        let num_docs=doc_groups.len();
        let max_slots=doc_groups.values().map(Vec::len).max().unwrap_or(0);
        let device=x.device();
        let mut gather_idx=vec![0i64;num_docs*max_slots];
        let mut valid_mask=vec![false;num_docs*max_slots];
        let mut inv_idx=vec![(num_docs*max_slots) as i64;total]; // trailing zero row for inactive slots
        for (doc_i,slots) in doc_groups.values().enumerate() {
            for (pos,&flat) in slots.iter().enumerate() {
                let packed=doc_i*max_slots+pos;
                gather_idx[packed]=flat as i64;
                valid_mask[packed]=true;
                inv_idx[flat]=packed as i64;
            }
        }
        let flat_x=x.clone().reshape([total,h]);
        let gather=Tensor::<1,Int>::from_data(burn::tensor::TensorData::new(gather_idx,[num_docs*max_slots]),&device);
        let mask=crate::plan::boolean(valid_mask,[num_docs,max_slots],&device);
        let doc_slots=flat_x.select(0,gather).reshape([num_docs,max_slots,h]);
        let (flowed,inv)=if record_invariants {
            let (f,i)=self.grassmann_flow.forward_bidirectional_with_invariants(doc_slots.clone(),Some(mask));
            (f,Some(i))
        } else {
            (self.grassmann_flow.forward_bidirectional(doc_slots.clone(),Some(mask)),None)
        };
        let delta=(flowed-doc_slots).reshape([num_docs*max_slots,h]);
        let delta_padded=Tensor::cat(vec![delta,Tensor::zeros([1,h],&device)],0);
        let inv_scatter=Tensor::<1,Int>::from_data(burn::tensor::TensorData::new(inv_idx,[total]),&device);
        let scattered=delta_padded.select(0,inv_scatter).reshape([batch,queries,h]);
        (x+scattered,inv)
    }

    /// Measures geometric invariants (`max_orthonormality_error`, `mean_chordal_overlap`,
    /// `mean_principal_cos2`) of the single GrassmannFlow layer on a slot state tensor.
    pub fn grassmann_invariants(&self,slot_states:Tensor<3>,reference:&FieldReference)->GrassmannInvariants {
        self.apply_document_grassmann_flow(slot_states,reference,true).1.unwrap_or_default()
    }
}

/// The network's outputs at one masked state, before the circuit call.
pub(crate) struct NetworkOutputs {
    pub heads:HeadOutputs,pub hidden:Tensor<3>,pub revealed:Tensor<3>,pub soft_mask_strength:Option<Tensor<3>>,
}
impl TripletDenoiser {
    /// Reinitialize the count network under `device`'s current seed, keeping its parameter IDs.
    /// The output starts near the prior, with nonzero gradients into both count projections.
    pub fn reset_count_network(&mut self,device:&Device){
        fn keep<const D:usize>(old:Param<Tensor<D>>,fresh:Tensor<D>)->Param<Tensor<D>>{
            old.map(|old|fresh.detach().set_require_grad(old.is_require_grad()))
        }
        fn renew(old:Linear,fresh:Linear)->Linear{
            Linear{weight:keep(old.weight,fresh.weight.val()),
                bias:old.bias.zip(fresh.bias).map(|(old,fresh)|keep(old,fresh.val()))}
        }
        let h=self.hidden;
        self.count_doc_pool=renew(self.count_doc_pool.clone(),LinearConfig::new(h,COUNT_POOL_HEADS).init(device));
        self.count_slot_pool=renew(self.count_slot_pool.clone(),LinearConfig::new(h,COUNT_POOL_HEADS).init(device));
        self.count_document=renew(self.count_document.clone(),LinearConfig::new(COUNT_POOL_HEADS*h,COUNT_POOLED_WIDTH).init(device));
        self.count_slot=renew(self.count_slot.clone(),LinearConfig::new(COUNT_POOL_HEADS*h,COUNT_POOLED_WIDTH).init(device));
        self.count_first=renew(self.count_first.clone(),LinearConfig::new(COUNT_FIRST_INPUTS,512).init(device));
        self.count_second=renew(self.count_second.clone(),LinearConfig::new(512,512).init(device));
        self.count_output=renew(self.count_output.clone(),fresh_count_output(device));
        self.count_value_in=renew(self.count_value_in.clone(),LinearConfig::new(COUNT_VALUE_DIM,256).init(device));
        self.count_value_out=renew(self.count_value_out.clone(),LinearConfig::new(256,COUNT_LATENT).init(device));
        self.count_gates=keep(self.count_gates.clone(),Tensor::zeros([COUNT_GROUPS],device));
    }
    /// One denoiser and circuit pass at a masked state, the same in training and extraction.
    /// Query (S1 §3.1 Eq.(3)): a revealed or supplied field reads its value embedding E_f(v); a
    /// hidden field reads (1 − λ_f) E_MASK,f + λ_f Σ_v μ_f(v) E_f(v), μ_f the state's full-support soft
    /// mask and λ_f from the entropy of the full marginal; no soft mask is pure E_MASK. Circuit:
    /// revealed and supplied fields are exact evidence; hidden fields with a soft mask carry the
    /// soft evidence m_f^{κλ_f} of the full marginal after normalisation (decision 3).
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,temperature:f32)
        ->Result<TripletStep,String>{
        self.step_at(plan,slots,cache,context,relations,domains,state,reference,temperature,false,None)
    }

    /// Run the same content pass with soft input and evidence suppressed for selected fields.
    #[allow(clippy::too_many_arguments)]
    pub fn step_without_field_feedback(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,
        context:&SourcePointerContext,relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,
        reference:&FieldReference,temperature:f32,excluded:&[[bool;CHAIN_FIELDS]])->Result<TripletStep,String>{
        self.step_at(plan,slots,cache,context,relations,domains,state,reference,temperature,false,Some(excluded))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_at(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,temperature:f32,
        detached_predictions:bool,excluded_feedback:Option<&[[bool;CHAIN_FIELDS]]>)
        ->Result<TripletStep,String>{
        let _component=dre_core::profile::component("triplet_network",||context.values.device());
        let detached=(detached_predictions&&context.values.device().is_autodiff()).then(||(self.valid(),context.without_autodiff()));
        let prediction=detached.as_ref().map(|(model,context)|(model,context));
        let outputs=self.outputs(plan,slots,cache,context,relations,domains,state,reference,prediction,excluded_feedback)?;
        let projected=cache.prepared_extraction.as_ref().map(|source|&source.tables);
        let call=if let Some((plain,plain_context))=prediction {
            plain.chain_circuit.call_with_source_and_hidden(plain_context,&outputs.heads,temperature,projected,&outputs.hidden.clone().inner())
        }else{
            self.chain_circuit.call_with_source_and_hidden(context,&outputs.heads,temperature,projected,&outputs.hidden)
        };
        Ok(TripletStep {heads:outputs.heads,call,hidden:outputs.hidden,revealed:outputs.revealed,
            soft_mask_strength:outputs.soft_mask_strength,missing_count_laws:None,own_posterior:None,remask_logits:None,
            doc_relays:cache.projected_relays.clone(),doc_offsets:cache.doc_offsets.clone(),
            context:context.clone(),no_relation:state.no_relation,
            document_legal_labels:domains.document_label_counts().to_vec()})
    }
    /// One production call plus the normalized H070 missing-count law for every document.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_count_inputs(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,
        context:&SourcePointerContext,relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,
        reference:&FieldReference,temperature:f32,priors:&[CountPriorInput],train_remasking:bool)->Result<(TripletStep,Option<ConditionPass>),String>{
        let owners = if train_remasking && state.revealed_indices().iter().flatten().any(Option::is_some) {
            RemaskOwners::All
        } else {
            RemaskOwners::None
        };
        self.step_with_count_and_remask(plan,slots,cache,context,relations,domains,state,reference,temperature,priors,owners)
    }

    /// Train revision on the given physical owners (`row * slots_per_row + slot`) in increasing
    /// order. Returned revision logits have the original slot layout with zeros elsewhere.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_count_inputs_for_remask_owners(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,
        context:&SourcePointerContext,relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,
        reference:&FieldReference,temperature:f32,priors:&[CountPriorInput],owners:&[usize])->Result<(TripletStep,Option<ConditionPass>),String>{
        if owners.windows(2).any(|pair| pair[0] >= pair[1]) || owners.last().is_some_and(|&owner| owner >= state.owners()) {
            return Err("revision owners must be distinct, increasing, and inside the slot layout".into());
        }
        let owners = match owners.len() {
            0 => RemaskOwners::None,
            count if count == state.owners() => RemaskOwners::All,
            _ => RemaskOwners::Selected(owners),
        };
        self.step_with_count_and_remask(plan,slots,cache,context,relations,domains,state,reference,temperature,priors,owners)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_with_count_and_remask(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,
        context:&SourcePointerContext,relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,
        reference:&FieldReference,temperature:f32,priors:&[CountPriorInput],owners:RemaskOwners<'_>)->Result<(TripletStep,Option<ConditionPass>),String>{
        let mut step=self.step_at(plan,slots,cache,context,relations,domains,state,reference,temperature,true,None)?;
        let chain_docs=step.call.documents();
        let pass=if !chain_docs.is_empty() {
            let _component=dre_core::profile::component("triplet_own_posterior",||context.values.device());
            let pass=step.call.condition_pass(&state.to_chain_evidence(chain_docs));
            step.own_posterior=Some(pass.evidence_posterior());
            step.remask_logits = match owners {
                RemaskOwners::None => None,
                RemaskOwners::All => Some(self.remask_logits(&step,state,&pass,&state.held_rows(&step))?),
                RemaskOwners::Selected(owners) => Some(self.remask_logits_at(&step,state,&pass,&state.held_rows(&step),Some(owners),None)?.0),
            };
            Some(pass)
        }else{None};
        step.missing_count_laws={let _component=dre_core::profile::component("triplet_count_laws",||context.values.device());
            Some(self.missing_count_laws(plan,context,&step,state,priors,None,cache.prepared_extraction.as_ref())?)};
        Ok((step,pass))
    }

    /// H139 auxiliary error prediction. Read the temperature-one circuit and the existing slot
    /// state, with gradients only to the revision layers.
    pub fn remask_logits(&self,step:&TripletStep,state:&MaskedState,pass:&ConditionPass,held:&HeldRows)
        ->Result<Tensor<3>,String>{
        Ok(self.remask_logits_at(step,state,pass,held,None,None)?.0)
    }

    /// Retain the held field laws for the predictions that the revision decision may reopen.
    pub fn remask_logits_with_held_laws(&self,step:&TripletStep,state:&MaskedState,pass:&ConditionPass,held:&HeldRows,eligible:&[bool])
        ->Result<(Tensor<3>,Vec<HeldFieldLaws>),String>{
        if eligible.len()!=step.call.documents().len() {return Err("revision documents differ from the call".into());}
        self.remask_logits_at(step,state,pass,held,None,Some(eligible))
    }

    /// Train revision parameters from a detached pass, for the selected physical owners.
    pub fn remask_logits_for_owners(&self,step:&TripletStep,state:&MaskedState,pass:&ConditionPass,held:&HeldRows,
        owners:&[usize])->Result<Tensor<3>,String>{
        if owners.windows(2).any(|pair|pair[0]>=pair[1]) || owners.last().is_some_and(|&owner|owner>=state.owners()) {
            return Err("revision owners must be distinct, increasing, and inside the slot layout".into());
        }
        Ok(self.remask_logits_at(step,state,pass,held,Some(owners),None)?.0)
    }

    fn remask_logits_at(&self,step:&TripletStep,state:&MaskedState,pass:&ConditionPass,held:&HeldRows,
        owners:Option<&[usize]>,retain_for:Option<&[bool]>)->Result<(Tensor<3>,Vec<HeldFieldLaws>),String>{
        let _component=dre_core::profile::component("field_remask_logits",||step.hidden.device().without_autodiff());
        if owners.is_some_and(<[usize]>::is_empty) {
            let [batch,queries,_]=step.hidden.dims();
            return Ok((Tensor::zeros([batch,queries,CHAIN_FIELDS],&self.remask_in.weight.val().device()),Vec::new()));
        }
        let (scores,laws)=held_margin_pairs(step,state,pass,held,owners,retain_for)?;
        Ok((self.remask_logits_from_pairs(step,state,owners,scores)?,laws))
    }

    fn remask_logits_from_pairs(&self,step:&TripletStep,state:&MaskedState,
        owners:Option<&[usize]>,scores:Vec<Option<(f32,f32)>>)->Result<Tensor<3>,String>{
        let [batch,queries,_]=step.hidden.dims();
        let device=step.hidden.device().without_autodiff();
        let output_device=self.remask_in.weight.val().device();
        let dims=[batch,queries,CHAIN_FIELDS];
        let supplied=crate::plan::float(state.supplied_indices().iter().flatten()
            .map(|value|u8::from(value.is_some()) as f32).collect(),dims,&device);
        let revealed=step.revealed.clone().inner();
        let strength=step.soft_mask_strength.as_ref().map_or_else(||Tensor::zeros(dims,&device),
            |strength|strength.clone().inner());
        let entropy=state.soft_mask().map_or_else(||Tensor::zeros(dims,&device),|mask|{
            mask.entropy.clone().inner()*(revealed.clone().neg()+1.0)
        });
        let mut log_probability=vec![0.0;batch*queries*CHAIN_FIELDS];
        let mut event_entropy=log_probability.clone();
        let mut has_held_law=log_probability.clone();
        let mut repeats=log_probability.clone();
        let mut margin=log_probability.clone();
        let repeats_by_owner=held_fact_repeats(step.call.documents(),state,queries,step.no_relation);
        for (i,pair) in scores.into_iter().enumerate() {
            if let Some((held,other))=pair {
                let [log_p,entropy]=held_remask_features(f64::from(held));
                log_probability[i]=log_p;
                event_entropy[i]=entropy;
                has_held_law[i]=1.0;
                repeats[i]=repeats_by_owner[i/CHAIN_FIELDS];
                margin[i]=held_log_margin(held,other)?;
            }
        }
        let floats=|values|crate::plan::float(values,dims,&device);
        let features=Tensor::cat(vec![step.hidden.clone().inner(),revealed,supplied,strength,entropy,
            floats(log_probability),floats(event_entropy),floats(has_held_law),floats(repeats),floats(margin)],2);
        let selected = owners.map(|owners| {
            let count = owners.len();
            let indices = int(owners.iter().map(|&owner| owner as i32).collect(), [count], &device);
            (count, indices)
        });
        let features = if let Some((count, indices)) = &selected {
            let width = features.dims()[2];
            features.reshape([batch*queries,width]).select(0,indices.clone()).reshape([1,*count,width])
        } else {
            features
        };
        let features=if output_device.is_autodiff(){features.autodiff().detach()}else{features};
        let hidden=gelu(project(&self.remask_in,features,self.mixed));
        let hidden=gelu(project(&self.remask_hidden,hidden,self.mixed));
        let logits=project(&self.remask_out,hidden,self.mixed);
        Ok(if let Some((count, indices)) = selected {
            let indices=if output_device.is_autodiff(){indices.autodiff()}else{indices};
            Tensor::zeros([batch*queries,CHAIN_FIELDS],(&output_device,logits.dtype()))
                .select_assign(0,indices,logits.reshape([count,CHAIN_FIELDS]),burn::tensor::IndexingUpdateOp::Assign)
                .reshape(dims)
        } else {
            logits
        })
    }

    /// The same count laws with n̂ replaced per document (`n_hats[i]` for `priors[i]`): a read-only
    /// counterfactual for traces (H078 T1-A). The EMPTY mass reported stays the actual one.
    pub fn counterfactual_count_laws(&self,plan:&SlotPlan,context:&SourcePointerContext,step:&TripletStep,state:&MaskedState,
        priors:&[CountPriorInput],n_hats:&[usize])->Result<Vec<MissingCountDistribution>,String>{
        if n_hats.len()!=priors.len(){return Err("one counterfactual n_hat is required per count prior".into());}
        self.missing_count_laws(plan,context,step,state,priors,Some(n_hats),None)
    }

    fn missing_count_laws(&self,plan:&SlotPlan,context:&SourcePointerContext,step:&TripletStep,state:&MaskedState,
        priors:&[CountPriorInput],n_hat_override:Option<&[usize]>,prepared:Option<&PreparedExtractionSource>)
        ->Result<Vec<MissingCountDistribution>,String>{
        let inputs=self.count_law_inputs_at(plan,context,step,state,priors,n_hat_override,prepared)?;
        if inputs.is_empty(){return Ok(Vec::new());}
        let log_probabilities=self.count_log_probabilities(&inputs,&context.values.device());
        Ok(inputs.into_iter().enumerate().map(|(index,input)|{
            let support=input.prior_log_masses.len();
            MissingCountDistribution{row:input.row,document:input.document,n_hat:input.n_hat,empty_mass:input.empty_mass,filled:input.filled,
                max_slots:input.max_slots,measures:input.measures,
                log_probabilities:log_probabilities.clone().slice([index..index+1,0..support]).reshape([support])}
        }).collect())
    }

    /// What the count law reads at a pre-opening pass (`step` from `step_with_count_inputs`), one
    /// entry per prior in its order: the inputs of `count_log_probabilities`.
    pub fn count_law_inputs(&self,plan:&SlotPlan,context:&SourcePointerContext,step:&TripletStep,state:&MaskedState,
        priors:&[CountPriorInput])->Result<Vec<CountLawInput>,String>{
        self.count_law_inputs_at(plan,context,step,state,priors,None,None)
    }

    fn count_document_pool(&self,context:&SourcePointerContext,doc_relays:&Option<Tensor<3>>,
        doc_offsets:&[usize],documents:&[CountDocument])->Tensor<2> {
        let device=context.values.device();
        let h=self.hidden;
        let n_docs=documents.len();
        if n_docs==0 {return Tensor::zeros([0,COUNT_POOL_HEADS*h],&device);}
        let [h_batch,h_tokens,_]=context.h_final.dims();
        let relay_width=doc_relays.as_ref().map_or(0,|relays|relays.dims()[1]);
        let flat_doc_bank=match doc_relays {
            Some(relays)=>{
                let [total_docs,r,_]=relays.dims();
                Tensor::cat(vec![
                    context.h_final.clone().reshape([h_batch*h_tokens,h]),
                    relays.clone().reshape([total_docs*r,h]),
                ],0)
            }
            None=>context.h_final.clone().reshape([h_batch*h_tokens,h]),
        };
        let relay_base=h_batch*h_tokens;
        let max_doc_items=documents.iter().map(|&(_,_,(first,last))|last+1-first+relay_width).max().unwrap_or(1);
        let mut doc_indices=vec![0i32;n_docs*max_doc_items];
        let mut doc_padded=vec![true;n_docs*max_doc_items];
        for (doc_i,&(row,document,(first,last))) in documents.iter().enumerate() {
            let row_base=row*h_tokens;
            let mut pos=doc_i*max_doc_items;
            for tok in first..=last {
                doc_indices[pos]=(row_base+tok) as i32;
                doc_padded[pos]=false;
                pos+=1;
            }
            if relay_width>0 {
                let flat_doc=doc_offsets[row]+document;
                let r_start=relay_base+flat_doc*relay_width;
                for r_i in 0..relay_width {
                    doc_indices[pos]=(r_start+r_i) as i32;
                    doc_padded[pos]=false;
                    pos+=1;
                }
            }
        }
        let doc_items=flat_doc_bank.select(0,int(doc_indices,[n_docs*max_doc_items],&device)).reshape([n_docs,max_doc_items,h]);
        let doc_scores=project(&self.count_doc_pool,doc_items.clone(),self.mixed).swap_dims(1,2);
        let doc_mask=crate::plan::boolean(doc_padded,[n_docs,1,max_doc_items],&device).expand([n_docs,COUNT_POOL_HEADS,max_doc_items]);
        let doc_weights=burn::tensor::activation::softmax(doc_scores.mask_fill(doc_mask,f32::NEG_INFINITY),2);
        doc_weights.matmul(doc_items).reshape([n_docs,COUNT_POOL_HEADS*h])
    }

    fn count_law_inputs_at(&self,plan:&SlotPlan,context:&SourcePointerContext,step:&TripletStep,state:&MaskedState,
        priors:&[CountPriorInput],n_hat_override:Option<&[usize]>,prepared:Option<&PreparedExtractionSource>)
        ->Result<Vec<CountLawInput>,String>{
        let expected= (0..plan.batch()).map(|row|plan.documents_in_row(row)).sum::<usize>();
        if priors.len()!=expected {return Err(format!("one count prior is required per document: expected {expected}, found {}",priors.len()));}
        let device=context.values.device();let h=self.hidden;
        let chain_docs=step.call.documents();
        let [_,queries,labels]=step.heads.relation_log_potential.dims();
        let posterior=step.own_posterior.as_ref();
        let mut owner_documents=vec![priors.len() as i32;plan.batch()*queries];
        let mut geometry=Vec::with_capacity(priors.len());
        let mut seen=std::collections::BTreeSet::new();
        for (index,prior) in priors.iter().enumerate() {
            if prior.row>=plan.batch()||prior.document>=plan.documents_in_row(prior.row)
                ||!seen.insert((prior.row,prior.document)) {
                return Err("count prior identifies a missing or repeated document".into());
            }
            let slot_indices=plan.rows()[prior.row].iter().enumerate().filter_map(|(query,slot)|
                (slot.document==prior.document).then_some(query)).collect::<Vec<_>>();
            if slot_indices.len()>prior.max_slots {
                return Err(format!("document ({},{}) already exceeds its operational slot limit",prior.row,prior.document));
            }
            let in_chain=chain_docs.iter().any(|document|
                document.row==prior.row&&document.source_document==prior.document&&document.slots==slot_indices);
            if in_chain {
                for &slot in &slot_indices {owner_documents[prior.row*queries+slot]=index as i32;}
            }
            let legal_labels=step.document_legal_labels.get(prior.row).and_then(|row|row.get(prior.document)).copied()
                .ok_or("count prior identifies a missing relation domain")?;
            geometry.push((slot_indices,in_chain,legal_labels));
        }
        let slot_features=match posterior {
            Some(posterior) if queries>0&&!priors.is_empty()=>Some(count_relation_features(
                posterior.relation_probabilities(),&owner_documents,priors.len(),step.no_relation)?),
            _=>None,
        };
        let mut meta=Vec::with_capacity(priors.len());
        for (index,(prior,(slot_indices,in_chain,legal_labels))) in priors.iter().zip(geometry).enumerate() {
            let (slot_empty,collision)=match &slot_features {
                Some((empty,collisions)) if in_chain=>(slot_indices.iter().map(|&slot|empty[prior.row*queries+slot]).collect::<Vec<_>>(),collisions[index]),
                _=>(Vec::new(),0.0),
            };
            let (n_hat,empty_mass,filled)=if in_chain&&slot_features.is_some() {
                let empty_sum=slot_empty.iter().sum::<f32>();
                let filled=(slot_indices.len() as f32-empty_sum).max(0.0);
                // Simplification R06 (design choice): H108 plugs fractional expected occupancy into the negative-binomial survivor posterior as if it were observed count evidence; it does not marginalize over latent occupied-slot counts.
                (filled.round() as usize,f64::from(empty_sum),f64::from(filled))
            }else{(0,0.0,0.0)};
            let (n_hat,filled)=n_hat_override.map_or((n_hat,filled),|n_hats|(n_hats[index],n_hats[index] as f64));
            let remaining=prior.max_slots-slot_indices.len();
            // H108: the forward process's posterior of the missing count at this pass's level.
            let prior_log_masses=prior.prior.missing_log_weights(filled,prior.context.level,remaining)?;
            let range=plan.document_range(prior.row,prior.document);
            meta.push((prior,slot_indices,slot_empty,n_hat,empty_mass,filled,prior_log_masses,range,legal_labels,collision));
        }
        let n_docs=meta.len();
        if n_docs==0 {return Ok(Vec::new());}
        let documents=meta.iter().map(|(prior,_,_,_,_,_,_,range,..)|(prior.row,prior.document,*range));
        let doc_pooled=match prepared {
            Some(prepared) if documents.clone().eq(prepared.count_documents.iter().copied())=>prepared.count_pool.clone(),
            _=>self.count_document_pool(context,&step.doc_relays,&step.doc_offsets,&documents.collect::<Vec<_>>()),
        };
        let nonempty:Vec<usize>=meta.iter().enumerate().filter_map(|(i,(_,slots,..))|(!slots.is_empty()).then_some(i)).collect();
        let slot_pooled_batch=(!nonempty.is_empty()).then(||{
            let n_nonempty=nonempty.len();
            let max_slots=nonempty.iter().map(|&i|meta[i].1.len()).max().unwrap_or(1);
            let slots_per_row=plan.slots_per_row();
            let flat_hidden=step.hidden.clone().reshape([plan.batch()*slots_per_row,h]);
            let mut slot_indices_flat=vec![0i32;n_nonempty*max_slots];
            let mut slot_padded=vec![true;n_nonempty*max_slots];
            for (k,&doc_i) in nonempty.iter().enumerate() {
                let row_base=meta[doc_i].0.row*slots_per_row;
                for (j,&q) in meta[doc_i].1.iter().enumerate() {
                    slot_indices_flat[k*max_slots+j]=(row_base+q) as i32;
                    slot_padded[k*max_slots+j]=false;
                }
            }
            let slot_items=flat_hidden.select(0,int(slot_indices_flat,[n_nonempty*max_slots],&device)).reshape([n_nonempty,max_slots,h]);
            let slot_scores=project(&self.count_slot_pool,slot_items.clone(),self.mixed).swap_dims(1,2);
            let slot_mask=crate::plan::boolean(slot_padded,[n_nonempty,1,max_slots],&device).expand([n_nonempty,COUNT_POOL_HEADS,max_slots]);
            let slot_weights=burn::tensor::activation::softmax(slot_scores.mask_fill(slot_mask,f32::NEG_INFINITY),2);
            slot_weights.matmul(slot_items).reshape([n_nonempty,COUNT_POOL_HEADS*h])
        });
        let mut nonempty_pos=vec![None;n_docs];
        for (k,&doc_i) in nonempty.iter().enumerate() {nonempty_pos[doc_i]=Some(k);}
        let mut output=Vec::with_capacity(n_docs);
        for (doc_i,(prior,slot_indices,slot_empty,n_hat,empty_mass,filled,prior_log_masses,range,legal_labels,collision)) in meta.into_iter().enumerate() {
            let document=doc_pooled.clone().slice([doc_i..doc_i+1,0..COUNT_POOL_HEADS*h]);
            let slot=match (nonempty_pos[doc_i],&slot_pooled_batch) {
                (Some(k),Some(batch))=>batch.clone().slice([k..k+1,0..COUNT_POOL_HEADS*h]),
                _=>Tensor::zeros([1,COUNT_POOL_HEADS*h],&device),
            };
            // The state inputs (H095), by the one shared function: owners are the row's slots in the state.
            let owners=slot_indices.iter().map(|&query|prior.row*plan.slots_per_row()+query).collect::<Vec<_>>();
            let measures=state_measures(state,&owners,&slot_empty,prior.context.previous.as_ref());
            let change=prior.context.previous.map_or(StateMeasures::default(),|previous|measures.minus(previous));
            let scalars=count_scalars(&measures,&change,&prior.context).to_vec();
            let observed=owners.iter().map(|&owner|state.owner_conditioning(owner)).collect::<Vec<_>>();
            let extra=count_conditioning(range.1+1-range.0,legal_labels,labels,&observed,&slot_empty,collision);
            let conditioning=crate::plan::float(extra.to_vec(),[1,COUNT_CONDITIONING_WIDTH],&device);
            output.push(CountLawInput{row:prior.row,document:prior.document,n_hat,empty_mass,filled,max_slots:prior.max_slots,
                slots:slot_indices.len(),pooled:Tensor::cat(vec![document,slot,conditioning],1),slot_empty,measures,change,scalars,prior_log_masses});
        }
        Ok(output)
    }

    /// The missing-count laws of a batch of inputs, one row each: `log q(m)` for `m` on the row's
    /// legal support (`prior_log_masses.len()` entries), then padding that carries no mass. Training,
    /// extraction and the count fit (`count_fit`) all compute the law here.
    pub fn count_log_probabilities(&self,inputs:&[CountLawInput],device:&Device)->Tensor<2>{
        self.count_log_probabilities_masked(inputs,device,None)
    }

    /// `count_log_probabilities` with the count fit's dropout on the two pooled projections
    /// (`pooled_mask` `[B, 2 COUNT_POOLED_WIDTH]`); `None` everywhere else.
    pub fn count_log_probabilities_masked(&self,inputs:&[CountLawInput],device:&Device,pooled_mask:Option<Tensor<2>>)->Tensor<2>{
        if inputs.is_empty() { return Tensor::zeros([0,0],device); }
        let (batch,width,h)=(inputs.len(),inputs.iter().map(|input|input.prior_log_masses.len()).max().unwrap_or(0),self.hidden);
        let pool_in=COUNT_POOL_HEADS*h;
        let pooled_width=2*pool_in;
        let mut pools=Vec::with_capacity(batch);
        let mut extra=Vec::with_capacity(batch);
        for input in inputs {
            let [rows,width]=input.pooled.dims();
            assert_eq!(rows,1,"a count input describes one document");
            let conditioning=if width==pooled_width {
                Tensor::zeros([1,COUNT_CONDITIONING_WIDTH],device)
            } else {
                assert_eq!(width,pooled_width+COUNT_CONDITIONING_WIDTH,"invalid count input width");
                input.pooled.clone().slice([0..1,pooled_width..width])
            };
            pools.push(input.pooled.clone().slice([0..1,0..pooled_width]));
            extra.push(conditioning);
        }
        let pooled=Tensor::cat(pools,0);
        let extra=Tensor::cat(extra,0);
        let projected=Tensor::cat(vec![project(&self.count_document,pooled.clone().slice([0..batch,0..pool_in]),self.mixed),
            project(&self.count_slot,pooled.slice([0..batch,pool_in..2*pool_in]),self.mixed)],1);
        let projected=match pooled_mask {Some(mask)=>projected*mask,None=>projected};
        // n̂ enters on a log scale of its own; the operational ceiling bounds the support only and
        // never rescales what the residual reads.
        let n_hat=crate::plan::float(inputs.iter().map(|input|(input.n_hat as f32).ln_1p()).collect::<Vec<_>>(),[batch,1],device);
        let groups=Tensor::<1,Int>::from_data(TensorData::new(COUNT_SCALAR_GROUPS.iter().map(|&group|group as i64).collect::<Vec<_>>(),[COUNT_SCALARS]),device);
        let gates=sigmoid(self.count_gates.val()).select(0,groups).reshape([1,COUNT_SCALARS]);
        let scalars=crate::plan::float(inputs.iter().flat_map(|input|input.scalars.iter().copied()).collect::<Vec<_>>(),[batch,COUNT_SCALARS],device)*gates;
        // Generous state vector scored against the learned Fourier count-value MLP (replaces R04 fixed basis).
        let first=gelu(project(&self.count_first,Tensor::cat(vec![projected,extra,n_hat,scalars],1),self.mixed));
        let second=gelu(project(&self.count_second,first,self.mixed));
        let state=project(&self.count_output,second,self.mixed);
        let fourier=crate::plan::float((0..width).flat_map(|missing|crate::pointer::position_features(missing,COUNT_VALUE_DIM)).collect::<Vec<_>>(),
            [width,COUNT_VALUE_DIM],device);
        let value_embeddings=project(&self.count_value_out,gelu(project(&self.count_value_in,fourier,self.mixed)),self.mixed);
        let residual=state.matmul(value_embeddings.transpose());
        let prior_logits=crate::plan::float(inputs.iter().flat_map(|input|(0..width).map(|missing|
            input.prior_log_masses.get(missing).map_or(COUNT_PADDING_LOG_MASS,|&mass|mass as f32))).collect::<Vec<_>>(),[batch,width],device);
        log_softmax(prior_logits+residual,1)
    }
    /// The network half of `step`: the query from the masked state and the head outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn outputs(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,
        predictions:Option<(&Self,&SourcePointerContext)>,excluded_feedback:Option<&[[bool;CHAIN_FIELDS]]>)
        ->Result<NetworkOutputs,String>{
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);
        let (labels,width,classes)=(relations.dims()[0],context.none+1,context.byte_classes);
        if state.owners()!=batch*queries||relations.dims()[1]!=h||state.no_relation>=labels {
            return Err("masked state/source/inventory shape mismatch".into());
        }
        let device=context.values.device();let no_relation=state.no_relation;
        if excluded_feedback.is_some_and(|fields|fields.len()!=batch*queries) {
            return Err("feedback exclusions differ from the slot set".into());
        }
        let excluded_feedback=excluded_feedback.map(|fields|
            crate::plan::boolean(fields.iter().flatten().copied().collect(),[batch,queries,CHAIN_FIELDS],&device));
        let suppress=|values:Tensor<3>|match &excluded_feedback {
            Some(excluded)=>values.mask_fill(excluded.clone(),0.0),
            None=>values,
        };
        let revealed=state.revealed_mask().float();
        let column=|value:&Tensor<3>,field:usize|value.clone().slice([0..batch,0..queries,field..field+1]);
        let (relation_value,token_value,byte_value,inactive_value)=state.revealed_inputs();
        let closed=column(&relation_value,no_relation).equal_elem(1.0)
            .bool_or(inactive_value.clone().equal_elem(1.0).any_dim(2));
        // Detached values on this step's device kind (a first pass may run without autodiff).
        let mask=state.soft_mask().map(|mask|mask.for_device(device.is_autodiff()));let mask=mask.as_ref();
        let lambda=match mask {
            Some(mask)=>{
                if mask.relation.dims()!=[batch,queries,labels]||mask.byte.dims()!=[batch,queries,4,classes]
                    ||mask.token.iter().any(|token|token.dims()!=[batch,queries,width])
                    ||mask.endpoint_interactions.dims()!=[batch,queries,4,endpoint_interaction_width(h)] {
                    return Err("soft mask differs from the slot set".into());
                }
                let present=Tensor::<1>::from_floats(mask.present.iter().map(|&present|if present {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device)
                    .reshape([batch,queries,1]);
                let entropy=mask.entropy.clone();
                let lambda=Tensor::cat(vec![soft_mask_strength(&self.soft_mask_relation,entropy.clone().slice([0..batch,0..queries,0..1])),
                    soft_mask_strength(&self.soft_mask_endpoint,entropy.slice([0..batch,0..queries,1..5]))],2);
                Some(suppress((lambda*present*(revealed.clone().neg()+1.0)).mask_fill(closed,0.0)))
            }
            None=>None,
        };
        // The sign-test path (decision 3) closes the input mixture and keeps λ as evidence strength.
        let input=lambda.as_ref().filter(|_|!mask.is_some_and(|mask|mask.input_closed));
        let strength=|field:usize|input.map_or_else(||Tensor::<3>::zeros([batch,queries,1],&device),|lambda|column(lambda,field));
        let identity=self.source_query_position.forward(reference.positions());
        // A hidden field's E_MASK weight is (1 − r)(1 − λ) = 1 − r − λ, since λ = 0 where r = 1.
        let (r,l)=(column(&revealed,0),strength(0));
        let relation_mass=match mask {Some(mask)=>relation_value*r.clone()+mask.relation.clone()*l.clone(),None=>relation_value*r.clone()};
        let relation=self.relation_mask.val().reshape([1,1,h])*((r+l).neg()+1.0)
            +relation_mass.matmul(relations.clone().unsqueeze_dim::<3>(0));
        let packed_source=context.products.prepare(context.values.clone());
        let masks=self.pointer_head.masks.val();
        let revealed_interactions=revealed_endpoint_interactions(state,reference,context);
        let rank=endpoint_interaction_width(h);
        let mut endpoints=Vec::with_capacity(4);
        for field in 0..4{
            let (r,l)=(column(&revealed,field+1),strength(field+1));
            let byte=|bytes:&Tensor<4>|bytes.clone().slice([0..batch,0..queries,field..field+1,0..classes]).reshape([batch,queries,classes]);
            let (mut token,mut bytes,mut inactive)=(token_value[field].clone()*r.clone(),byte(&byte_value)*r.clone(),column(&inactive_value,field)*r.clone());
            let interaction=|moments:&Tensor<4>|moments.clone().narrow(2,field,1).reshape([batch,queries,rank]);
            let mut joint=interaction(&revealed_interactions)*r.clone();
            if let Some(mask)=mask {
                token=token+mask.token[field].clone()*l.clone();bytes=bytes+byte(&mask.byte)*l.clone();
                inactive=inactive+column(&mask.inactive,field)*l.clone();
                joint=joint+interaction(&mask.endpoint_interactions)*l.clone();
            }
            endpoints.push(masks.clone().slice([field..field+1]).reshape([1,1,h])*((r+l).neg()+1.0)
                +packed_source.expected(token)
                +inactive*self.inactive_endpoint.val().slice([field..field+1]).reshape([1,1,h])
                +bytes.matmul(context.offset_features.clone().unsqueeze_dim::<3>(0))
                +project(&self.endpoint_interaction_out,joint,self.mixed));
        }
        let [s0,s1,o0,o1]:[Tensor<3>;4]=endpoints.try_into().expect("four endpoint embeddings");
        let start_embeddings=[s0.clone(),o0.clone()];
        let start_revealed=[column(&revealed,1),column(&revealed,3)];
        let start_token_revealed=[token_value[0].clone(),token_value[2].clone()];
        let input_lambda=input.cloned().unwrap_or_else(||Tensor::zeros([batch,queries,5],&device));
        let supplied=crate::plan::boolean(state.supplied_indices().iter().flatten().map(Option::is_some).collect(),
            [batch,queries,CHAIN_FIELDS],&device).float();
        let entropy=suppress(mask.filter(|mask|!mask.input_closed)
            .map_or_else(||Tensor::zeros([batch,queries,CHAIN_FIELDS],&device),|mask|mask.entropy.clone()));
        let field_input=Tensor::cat(vec![relation,s0,s1,o0,o1,revealed.clone(),input_lambda,supplied,entropy],2);
        let field_query=project(&self.field_query_out,
            gelu(project(&self.field_query_mid,
                gelu(project(&self.field_query_in,field_input,self.mixed)),
            self.mixed)),
        self.mixed);
        let contrast=if queries>0 {
            let mut doc_offsets=Vec::with_capacity(batch);let mut doc_count=0usize;
            for row in 0..batch {doc_offsets.push(doc_count);doc_count+=plan.documents_in_row(row);}
            let mut counts=vec![0usize;doc_count];
            let mut owner_doc=vec![doc_count as i32;batch*queries];
            let mut real_mask=vec![0.0f32;batch*queries];
            for row in 0..batch {
                for q in 0..queries {
                    if let Some(slot)=reference.owner_slot(row*queries+q) {
                        let doc=doc_offsets[row]+slot.document;
                        owner_doc[row*queries+q]=doc as i32;
                        real_mask[row*queries+q]=1.0;
                        counts[doc]+=1;
                    }
                }
            }
            let other_scale=owner_doc.iter().map(|&doc|if (doc as usize)<doc_count&&counts[doc as usize]>1 {
                1.0/(counts[doc as usize]-1) as f32
            } else {0.0}).collect::<Vec<_>>();
            let owner_idx=int(owner_doc,[batch*queries],&device);
            let real_t=crate::plan::float(real_mask,[batch*queries,1],&device);
            let scale_t=crate::plan::float(other_scale,[batch*queries,1],&device);
            let flat=field_query.clone().reshape([batch*queries,h])*real_t;
            let doc_sum=Tensor::<2>::zeros([doc_count+1,h],&device)
                .select_assign(0,owner_idx.clone(),flat.clone(),burn::tensor::IndexingUpdateOp::Add);
            let other_mean=((doc_sum.select(0,owner_idx)-flat)*scale_t).reshape([batch,queries,h]);
            project(&self.slot_contrast,Tensor::cat(vec![field_query.clone(),field_query.clone()-other_mean],2),self.mixed)
        } else {
            Tensor::zeros([batch,0,h],&device)
        };
        let query=identity+field_query+contrast+self.step_bias.val().reshape([1,1,h]);
        let query=self.query_norm.forward(query)
            .mask_fill(slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2),0.0);
        let hidden=self.slot_hidden(&reference.slots(slots),cache,context,reference,query);
        let plain_domains=predictions.map(|_|domains.without_autodiff());
        let mut heads=if let Some((model,context))=predictions {
            model.project_heads(&cache.without_autodiff(),context,&relations.clone().inner(),plain_domains.as_ref().unwrap(),hidden.clone().inner(),
                &packed_source.without_autodiff(),start_embeddings.map(Tensor::inner),start_revealed.map(Tensor::inner),
                start_token_revealed.map(Tensor::inner),no_relation)
        }else{
            self.project_heads(cache,context,relations,domains,hidden.clone(),
                &packed_source,start_embeddings,start_revealed,start_token_revealed,no_relation)
        };
        heads.virtual_evidence=match (mask,&lambda) {
            (Some(mask),Some(lambda)) if queries>0=>Some(if let Some((model,_))=predictions {
                soft_evidence_factors(&mask.for_device(false),reference,plain_domains.as_ref().unwrap(),&revealed.clone().inner(),
                    lambda.clone().inner(),soft_evidence_strength(model.soft_evidence.val()),no_relation)?
            }else{
                soft_evidence_factors(mask,reference,domains,&revealed,lambda.clone(),soft_evidence_strength(self.soft_evidence.val()),no_relation)?
            }),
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

/// Keep true support for the normalizer and give legal zeros finite factors below that support.
struct EvidenceLogs {
    finite:Tensor<3,Bool>,
    has_mass:Tensor<3,Bool>,
    values:Tensor<3>,
    invalid:Tensor<3,Bool>,
}

fn evidence_logs(log:&Tensor<3>,legal:&Tensor<3,Bool>)->EvidenceLogs {
    let finite=log.clone().is_finite().bool_and(legal.clone());
    let has_mass=finite.clone().any_dim(2);
    let zero=log.clone().equal_elem(f32::NEG_INFINITY).bool_and(legal.clone());
    let row_min=log.clone().mask_fill(finite.clone().bool_not(),f32::INFINITY).min_dim(2)
        .mask_fill(has_mass.clone().bool_not(),0.0);
    let floor=row_min.clone()-std::f32::consts::LN_2;
    let unrepresentable=zero.clone().any_dim(2).bool_and(has_mass.clone())
        .bool_and(floor.clone().equal(row_min).bool_or(floor.clone().is_finite().bool_not()));
    let invalid=legal.clone().bool_and(finite.clone().bool_not()).bool_and(zero.clone().bool_not())
        .any_dim(2).bool_or(unrepresentable);
    let values=log.clone().mask_fill(finite.clone().bool_not(),0.0)
        .mask_where(zero.bool_and(has_mass.clone().expand(log.dims())),floor.expand(log.dims()));
    EvidenceLogs{finite,has_mass,values,invalid}
}

/// The shifted log weights and their log-sum-exp, with zero row totals on empty support.
fn reference_log_parts(log:Tensor<3>,finite:&Tensor<3,Bool>,has_mass:&Tensor<3,Bool>)
    ->(Tensor<3>,Tensor<3>,Tensor<3>) {
    let log=log.mask_fill(finite.clone().bool_not(),f32::NEG_INFINITY);
    let shift=log.clone().max_dim(2).mask_fill(has_mass.clone().bool_not(),0.0).detach();
    let shifted=log-shift.clone();
    let log_sum=shifted.clone().exp().sum_dim(2).mask_fill(has_mass.clone().bool_not(),1.0).log();
    (shifted,log_sum,shift)
}

/// Return A(alpha)-A(0) on the true positive reference support, including its derivative at zero.
fn renyi_shift(conditional:Tensor<3>,finite:&Tensor<3,Bool>,has_mass:&Tensor<3,Bool>,alpha:Tensor<3>)->Tensor<3> {
    let conditional=conditional.mask_fill(finite.clone().bool_not(),0.0);
    let log_sum=|log| {
        let (_,sum,shift)=reference_log_parts(log,finite,has_mass);
        sum+shift
    };
    log_sum(conditional.clone()+conditional.clone()*alpha)-log_sum(conditional)
}

fn relation_evidence(law:EvidenceLogs,legal:Tensor<3,Bool>,positive:Tensor<3,Bool>,active:Tensor<3,Bool>,
    alpha:Tensor<3>,weighted:Tensor<3>)
    ->Tensor<3> {
    let shape=law.values.dims();
    let finite_positive=law.finite.bool_and(positive.clone());
    let has_positive=finite_positive.clone().any_dim(2);
    // The presence log mass is shift + sum. Form the conditional in the shifted
    // coordinates so even a very small presence retains its identity distribution.
    let (shifted,sum,_)=reference_log_parts(law.values.clone(),&finite_positive,&has_positive);
    let conditional=shifted-sum;
    let centre=renyi_shift(conditional,&finite_positive,&has_positive,alpha.clone())
        .expand(shape).mask_fill(positive.bool_not(),0.0);
    (weighted-centre).mask_fill(legal.bool_and(active.expand(shape)).bool_not(),0.0)
}

// Simplification R15 (design choice): the owner requires soft evidence, and this implementation applies it after Eq.(10) leaf normalization; hidden-field guesses can therefore reweight the joint partition instead of only changing that field's locally normalized leaf.
/// Soft evidence after Eq. (10) (H146, H156). The relation contributes presence once.
/// Positive relation identities and endpoint values are centered within their positive law.
pub fn soft_evidence_factors(mask:&SoftMask,reference:&FieldReference,domains:&RelationDomains,revealed:&Tensor<3>,
    lambda:Tensor<3>,kappa:Tensor<1>,no_relation:usize)->Result<FieldLogFactors,String> {
    let [batch,queries,labels]=mask.relation.dims();
    let device=lambda.device();
    let column=|field:usize|lambda.clone().slice([0..batch,0..queries,field..field+1]);
    let (relation_kappa,endpoint_kappa)=(kappa.clone().slice([0..1]).reshape([1,1,1]),kappa.slice([1..2]).reshape([1,1,1]));
    let present=crate::plan::boolean(mask.present.iter().enumerate()
        .map(|(owner,&present)|present&&reference.owner_slot(owner).is_some()).collect(),[batch,queries,1],&device);
    let active=|field:usize|present.clone().bool_and(revealed.clone().slice([0..batch,0..queries,field..field+1]).equal_elem(0.0));
    let legal_relations=domains.mask_logits(Tensor::zeros([batch,queries,labels],&device)).equal_elem(0.0);
    let classes=Tensor::<1,Int>::arange(0..labels as i64,&device).reshape([1,1,labels]);
    let positive=legal_relations.clone().bool_and(classes.not_equal_elem(no_relation as i64).expand([batch,queries,labels]));
    // An EMPTY-only domain cannot receive a presence or an identity correction.
    let active_relation=active(0).bool_and(positive.clone().any_dim(2));
    let relation=evidence_logs(&mask.evidence_relation,&legal_relations);
    let relation_alpha=column(0)*relation_kappa;
    let relation_weighted=relation.values.clone()*relation_alpha.clone();
    let bad_weights=|weights:&Tensor<3>,legal:&Tensor<3,Bool>|weights.clone().is_finite().bool_not()
        .bool_and(legal.clone()).any_dim(2);
    let invalid_relation=relation.invalid.clone().bool_or(relation.has_mass.clone().bool_not())
        .bool_or(bad_weights(&relation_weighted,&legal_relations)).bool_and(active_relation.clone());
    let maximum=reference.maximum_support();
    let inactive=reference.inactive_indices(&device);
    let positions=Tensor::<1,Int>::arange(0..maximum as i64,&device).reshape([1,1,maximum]);
    let legal_endpoints=positions.expand([batch,queries,maximum]).lower(inactive.expand([batch,queries,maximum]));
    let endpoints=mask.evidence_canonical.each_ref().map(|log|evidence_logs(log,&legal_endpoints));
    let weighted_endpoints=endpoints.iter().enumerate().map(|(field,law)| {
        let alpha=column(field+1)*endpoint_kappa.clone();
        let weighted=law.values.clone()*alpha.clone();
        let invalid=law.invalid.clone().bool_or(bad_weights(&weighted,&legal_endpoints)).bool_and(active(field+1));
        (alpha,weighted,invalid)
    }).collect::<Vec<_>>();
    let endpoint_factors=std::array::from_fn(|field|{
        let (alpha,weighted,invalid)=&weighted_endpoints[field];
        let law=&endpoints[field];
        let enabled=active(field+1).bool_and(law.has_mass.clone());
        let centre=renyi_shift(mask.evidence_canonical[field].clone(),&law.finite,&law.has_mass,alpha.clone());
        (weighted.clone()-centre).mask_fill(enabled.expand([batch,queries,maximum])
            .bool_and(legal_endpoints.clone()).bool_not(),0.0)
            .mask_fill(invalid.clone().expand([batch,queries,maximum]).bool_and(legal_endpoints.clone()),f32::NAN)
    });
    // Keep an invalid legal factor nonfinite on the device so it cannot become ordinary
    // neutral evidence. The call's output checks report a nonfinite law when it is read.
    let invalid_relation=invalid_relation.expand([batch,queries,labels]).bool_and(legal_relations.clone());
    Ok(FieldLogFactors {
        relation:relation_evidence(relation,legal_relations,positive,active_relation,relation_alpha,relation_weighted)
            .mask_fill(invalid_relation,f32::NAN),
        endpoints:reference.alias_factors(endpoint_factors),
    })
}

/// Bounded non-negative soft-evidence strength κ = 9·σ(raw − offset) ∈ (0, 9) per family (D2/D3):
/// starts at κ(0) = ln 2 like softplus(0), while preventing runaway κ from turning soft
/// evidence into hard exclusion (`docs/references/soft_diffusion.md` Review).
pub const SOFT_EVIDENCE_CAP:f32=9.0;
pub fn soft_evidence_strength(raw:Tensor<1>)->Tensor<1> {
    let offset=(f64::from(SOFT_EVIDENCE_CAP)/std::f64::consts::LN_2-1.0).ln();
    sigmoid(raw-offset)*SOFT_EVIDENCE_CAP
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

// Square-root width keeps the moment cheap while retaining several source and offset channels.
pub(crate) fn endpoint_interaction_width(hidden:usize)->usize {
    let root=hidden.isqrt();
    root+usize::from(root*root!=hidden)
}

fn endpoint_interaction_basis(tokens:&Tensor<2>,offsets:&Tensor<2>,token:Vec<i32>,byte:Vec<i32>)->Tensor<2> {
    let count=token.len();
    let device=tokens.device();
    tokens.clone().select(0,int(token,[count],&device))*offsets.clone().select(0,int(byte,[count],&device))
}

/// Keep only the exact moment of token channels times offset channels. Invalid aliases, NONE
/// and inactive have no interaction. Chunk legal aliases so no slot carries a hidden vector
/// for each token/offset pair.
fn soft_endpoint_interactions(log_aliases:&[Tensor<4>;4],context:&SourcePointerContext)->Tensor<4>{
    let [batch,queries,width,classes]=log_aliases[0].dims();
    let rank=endpoint_interaction_width(context.values.dims()[2]);
    let tokens=context.values.clone().inner().narrow(2,0,rank);
    let device=tokens.device();
    if queries==0 {return Tensor::zeros([batch,0,4,rank],&device);}
    let offsets=context.offset_features.clone().inner().narrow(1,0,rank);
    // At most 32 MiB for one FP32 gathered mass array at production query counts.
    let tile=(32*1024*1024/(queries*std::mem::size_of::<f32>())).max(1);
    let rows=(0..batch).map(|row|{
        let tokens=tokens.clone().narrow(0,row,1).reshape([width,rank]);
        let logs=log_aliases.each_ref().map(|value|value.clone().inner().narrow(0,row,1).reshape([queries,width*classes]));
        let mut moments=std::array::from_fn::<_,4,_>(|_|Tensor::zeros([queries,rank],&device));
        let aliases=context.token_offsets[row].iter().enumerate().flat_map(|(token,metadata)|
            metadata.iter().flat_map(move |metadata|metadata.valid_offsets.iter().map(move |&byte|(token,byte))))
            .collect::<Vec<_>>();
        for points in aliases.chunks(tile) {
            let at=int(points.iter().map(|&(token,byte)|(token*classes+byte) as i32).collect(),[points.len()],&device);
            let basis=endpoint_interaction_basis(&tokens,&offsets,
                points.iter().map(|&(token,_)|token as i32).collect(),
                points.iter().map(|&(_,byte)|byte as i32).collect());
            for (moment,law) in moments.iter_mut().zip(&logs) {
                *moment=moment.clone()+law.clone().select(1,at.clone()).exp().matmul(basis.clone());
            }
        }
        Tensor::stack::<3>(moments.into_iter().collect(),1)
    }).collect();
    Tensor::stack::<4>(rows,0)
}

fn revealed_endpoint_interactions(state:&MaskedState,reference:&FieldReference,context:&SourcePointerContext)->Tensor<4>{
    let [batch,queries,_]=reference.positions().dims();
    let width=context.none+1;
    let rank=endpoint_interaction_width(context.values.dims()[2]);
    let offsets=context.offset_features.clone().narrow(1,0,rank);
    let device=offsets.device();
    if queries==0 {return Tensor::zeros([batch,0,4,rank],&device);}
    let tokens=context.values.clone().narrow(2,0,rank).reshape([batch*width,rank]);
    let mut moment=Tensor::<2>::zeros([batch*queries*4,rank],&device);
    let points=(0..state.owners()).flat_map(|owner|(0..4).flat_map(move |field|{
        let value=state.supplied_indices()[owner][field+1].or(state.revealed_indices()[owner][field+1]);
        let aliases=value.map_or(&[] as &[crate::pointer::PointerEndpoint],|value|reference.aliases(owner,value));
        aliases.iter().filter(move |point|point.token!=context.none).map(move |point|
            ((owner*4+field) as i32,(owner/queries*width+point.token) as i32,point.byte_offset as i32,1.0/aliases.len() as f32))
    })).collect::<Vec<_>>();
    // A tile holds one FP32 feature row per selected alias, then scatters the moments.
    let tile=(32*1024*1024/(rank*std::mem::size_of::<f32>())).max(1);
    for points in points.chunks(tile) {
        let count=points.len();
        let targets=int(points.iter().map(|&(owner,..)|owner).collect(),[count],&device);
        let basis=endpoint_interaction_basis(&tokens,&offsets,
            points.iter().map(|&(_,token,..)|token).collect(),
            points.iter().map(|&(_,_,byte,_)|byte).collect());
        let share=crate::plan::float(points.iter().map(|&(..,mass)|mass).collect(),[count,1],&device);
        moment=moment.select_assign(0,targets,basis*share,burn::tensor::IndexingUpdateOp::Add);
    }
    moment.reshape([batch,queries,4,rank])
}

/// Full legal canonical distributions from the circuit. Alias probabilities
/// also determine the token and byte moments of the expected input embedding;
/// entropy and virtual evidence both read the canonical (alias-summed) law.
#[derive(Debug,Clone)]
pub struct SoftMask {
    /// μ `[B,Q,R]`, EMPTY at its inventory index.
    pub relation:Tensor<3>,
    /// Exact relation log μ `[B,Q,R]`, including −∞ for zero mass.
    pub evidence_relation:Tensor<3>,
    /// The soft evidence's conditional positive log μ `[B,Q,canonical]` per endpoint field:
    /// raw boundaries and positive NONE, with −∞ at zero mass.
    pub evidence_canonical:[Tensor<3>;4],
    /// μ `[B,Q,T+1]` per endpoint field (⊥ excluded).
    pub token:[Tensor<3>;4],
    /// μ of ⊥ `[B,Q,4]`.
    pub inactive:Tensor<3>,
    /// Σ_t μ(t) P(c | t) `[B,Q,4,C]`.
    pub byte:Tensor<4>,
    /// Joint moments of legal token and byte aliases `[B,Q,4,rank]`.
    pub(crate) endpoint_interactions:Tensor<4>,
    /// Entropy of each field's full marginal `[B,Q,5]`.
    pub entropy:Tensor<3>,
    pub present:Arc<Vec<bool>>,
    /// Only the soft-evidence sign test (decision 3) sets this: the network input reads E_MASK
    /// while λ still sets the evidence strength.
    pub input_closed:bool,
}

/// −Σ μ log μ `[B,Q,1]` of a log law; values outside its support add nothing.
fn entropy(log:Tensor<3>)->Tensor<3> {
    let safe=log.clone().mask_fill(log.clone().equal_elem(f32::NEG_INFINITY),0.0);
    (log.exp()*safe).sum_dim(2).neg()
}

fn endpoint_mask_law(canonical:Tensor<3>,inactive_indices:Tensor<3,Int>)->(Tensor<3>,Tensor<3>,Tensor<3>) {
    let [batch,queries,support]=canonical.dims();
    let device=canonical.device();
    let inactive=canonical.clone().gather(2,inactive_indices.clone());
    let entropy=entropy(canonical.clone());
    let columns=Tensor::<1,Int>::arange(0..support as i64,&device)
        .reshape([1,1,support]).expand([batch,queries,support]);
    let positive=canonical.mask_fill(columns.equal(inactive_indices.expand([batch,queries,support])),f32::NEG_INFINITY);
    let finite=positive.clone().is_finite();
    let has_positive=finite.clone().any_dim(2);
    let (shifted,sum,_)=reference_log_parts(positive,&finite,&has_positive);
    (inactive,shifted-sum,entropy)
}

/// Exact input moments of selected endpoint rows from their legal alias probabilities.
fn endpoint_mask_rows(
    owners:&[usize], log_aliases:Tensor<2>, reference:&FieldReference, context:&SourcePointerContext,
) -> (Tensor<1,Int>,Tensor<2>,Tensor<2>,Tensor<2>) {
    use burn::tensor::IndexingUpdateOp;
    let [_,width,hidden]=context.values.dims();
    let classes=context.byte_classes;
    let rank=endpoint_interaction_width(hidden);
    let device=log_aliases.device();
    let mut groups=BTreeMap::<(usize,usize),Vec<(usize,usize)>>::new();
    for (index,&owner) in owners.iter().enumerate() {
        let document=reference.owner_document(owner).expect("a replacement owner has a source document");
        groups.entry(document).or_default().push((index,owner));
    }
    let source=context.values.clone().inner().narrow(2,0,rank);
    let offsets=context.offset_features.clone().inner().narrow(1,0,rank);
    let mut order=Vec::with_capacity(owners.len());
    let mut tokens=Vec::with_capacity(groups.len());
    let mut bytes=Vec::with_capacity(groups.len());
    let mut interactions=Vec::with_capacity(groups.len());
    for ((row,_),entries) in groups {
        let count=entries.len();
        let aliases=reference.legal_pairs(entries[0].1);
        let real=aliases.partition_point(|point|point.token<context.none);
        let at=int(entries.iter().map(|&(index,_)|index as i32).collect(),[count],&device);
        let probabilities=log_aliases.clone().narrow(1,0,aliases.len()).select(0,at).exp();
        let token=int(aliases.iter().map(|point|point.token as i32).collect(),[aliases.len()],&device);
        tokens.push(Tensor::<2>::zeros([count,width],&device)
            .select_assign(1,token,probabilities.clone(),IndexingUpdateOp::Add));
        let mut byte=Tensor::<2>::zeros([count,classes],&device);
        let mut interaction=Tensor::<2>::zeros([count,rank],&device);
        // The source is shared by these owners. A tile holds at most 32 MiB of FP32 alias mass.
        let tile=(32*1024*1024/(count*std::mem::size_of::<f32>())).max(1);
        let source=source.clone().narrow(0,row,1).reshape([width,rank]);
        for (index,points) in aliases[..real].chunks(tile).enumerate() {
            let share=probabilities.clone().narrow(1,index*tile,points.len());
            let offsets_at=points.iter().map(|point|point.byte_offset as i32).collect::<Vec<_>>();
            byte=byte.select_assign(1,int(offsets_at.clone(),[points.len()],&device),share.clone(),IndexingUpdateOp::Add);
            let basis=endpoint_interaction_basis(&source,&offsets,
                points.iter().map(|point|point.token as i32).collect(),offsets_at);
            interaction=interaction+share.matmul(basis);
        }
        bytes.push(byte);
        interactions.push(interaction);
        order.extend(entries.into_iter().map(|(_,owner)|owner as i32));
    }
    (int(order,[owners.len()],&device),Tensor::cat(tokens,0),Tensor::cat(bytes,0),Tensor::cat(interactions,0))
}

impl SoftMask {
    /// The soft mask of a call's log marginals, with its byte conditionals for the bytes inside μ's
    /// tokens. Every real owner carries one.
    pub fn from_canonical(marginals:&crate::chain_circuit::CanonicalFieldMarginals,reference:&FieldReference,context:&SourcePointerContext)->Self {
        let log_relation=marginals.log_relation.clone().inner();let [batch,queries,_]=log_relation.dims();
        let width=context.none+1;let classes=context.byte_classes;let device=log_relation.device();
        let indices=reference.inactive_indices(&device);
        let mut token=Vec::with_capacity(4);let mut byte=Vec::with_capacity(4);let mut inactive=Vec::with_capacity(4);
        let mut evidence_canonical=Vec::with_capacity(4);
        let mut entropies=vec![entropy(log_relation.clone())];
        for field in 0..4 {
            let aliases=marginals.log_aliases[field].clone().inner().exp();
            token.push(aliases.clone().sum_dim(3).reshape([batch,queries,width]));
            let bytes=if context.none==0 {Tensor::zeros([batch,queries,1,classes],&device)}else{
                aliases.slice([0..batch,0..queries,0..context.none,0..classes]).sum_dim(2)
            };
            byte.push(bytes);
            let (null,conditional,uncertainty)=endpoint_mask_law(marginals.log_endpoints[field].clone().inner(),indices.clone());
            inactive.push(null);
            entropies.push(uncertainty);
            evidence_canonical.push(conditional);
        }
        let log_inactive=Tensor::cat(inactive,2);
        Self {relation:log_relation.clone().exp(),evidence_relation:log_relation,
            evidence_canonical:evidence_canonical.try_into().expect("four endpoints"),
            token:token.try_into().expect("four endpoints"),inactive:log_inactive.exp(),
            byte:Tensor::cat(byte,2),
            endpoint_interactions:soft_endpoint_interactions(&marginals.log_aliases,context),
            entropy:Tensor::cat(entropies,2),present:Arc::new(context.slot_documents.iter().flat_map(|row|row.iter().map(Option::is_some)).collect()),input_closed:false}
    }

    /// Remap physical rows after births. None is a newborn or padding and has no evidence.
    pub fn remap(&self,old_for_new:&[Vec<Option<usize>>])->Self {
        let [batch,old_queries,_]=self.relation.dims();assert_eq!(old_for_new.len(),batch);
        let queries=old_for_new.first().map_or(0,Vec::len);assert!(old_for_new.iter().all(|row|row.len()==queries));
        let device=self.relation.device();
        let indices=int(old_for_new.iter().enumerate().flat_map(|(row,map)|map.iter().map(move |old| {
            assert!(old.is_none_or(|old|old<old_queries));(row*old_queries+old.unwrap_or(0)) as i32
        })).collect(),[batch*queries],&device);
        let missing=crate::plan::boolean(old_for_new.iter().flatten().map(Option::is_none).collect(),[batch,queries,1],&device);
        let gather=|value:Tensor<3>| {
            let classes=value.dims()[2];
            if old_queries==0 {Tensor::zeros([batch,queries,classes],&device)}else{
                value.reshape([batch*old_queries,classes]).select(0,indices.clone()).reshape([batch,queries,classes])
                    .mask_fill(missing.clone().expand([batch,queries,classes]),0.0)
            }
        };
        let classes=self.byte.dims()[3];let rank=self.endpoint_interactions.dims()[3];
        Self {relation:gather(self.relation.clone()),evidence_relation:gather(self.evidence_relation.clone()),
            evidence_canonical:self.evidence_canonical.clone().map(gather),
            token:self.token.clone().map(gather),inactive:gather(self.inactive.clone()),
            byte:gather(self.byte.clone().reshape([batch,old_queries,4*classes])).reshape([batch,queries,4,classes]),
            endpoint_interactions:gather(self.endpoint_interactions.clone().reshape([batch,old_queries,4*rank])).reshape([batch,queries,4,rank]),
            entropy:gather(self.entropy.clone()),
            present:Arc::new(old_for_new.iter().enumerate().flat_map(|(row,map)|map.iter().map(move |old|
                old.is_some_and(|old|self.present[row*old_queries+old]))).collect()),input_closed:self.input_closed}
    }

    /// No soft mask for every owner whose flag is false (S1 Algorithm 1's coin per document).
    pub fn kept(&self,keep:&[bool])->Self {
        let [batch,queries,_]=self.relation.dims();
        assert_eq!(keep.len(),batch*queries,"one flag per owner");
        let device=self.relation.device();
        let flags=Tensor::<1>::from_floats(keep.iter().map(|&kept|if kept {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device);
        let f3=flags.clone().reshape([batch,queries,1]);
        let keep_logs=|logs:Tensor<3>| {
            let dims=logs.dims();
            logs.mask_fill(f3.clone().equal_elem(0.0).expand(dims),0.0)
        };
        Self {relation:self.relation.clone()*f3.clone(),evidence_relation:keep_logs(self.evidence_relation.clone()),
            evidence_canonical:self.evidence_canonical.clone().map(keep_logs),
            token:self.token.clone().map(|token|token*f3.clone()),
            inactive:self.inactive.clone()*f3.clone(),
            byte:self.byte.clone()*flags.clone().reshape([batch,queries,1,1]),
            endpoint_interactions:self.endpoint_interactions.clone()*flags.reshape([batch,queries,1,1]),
            entropy:self.entropy.clone()*f3,
            present:Arc::new(self.present.iter().zip(keep).map(|(&present,&kept)|present&&kept).collect()),input_closed:self.input_closed}
    }
    /// Replace the selected owners' fields from their exact leave-one-out laws.
    pub(crate) fn replace_canonical_rows(mut self,laws:&[crate::chain_circuit::HeldFieldLaws],reference:&FieldReference,
        context:&SourcePointerContext)->Result<Self,String>{
        use burn::tensor::IndexingUpdateOp;
        let [batch,queries,labels]=self.relation.dims();
        let owners_count=batch*queries;
        let device=self.relation.device();
        for law in laws {
            let field=law.field;
            let owners=&law.owners;
            if owners.is_empty(){continue;}
            let count=owners.len();
            if field>=CHAIN_FIELDS || owners.iter().any(|&owner|owner>=owners_count||reference.owner_slot(owner).is_none()){
                return Err("soft mask replacement addresses no live field".into());
            }
            let support=if field==0 {labels} else {reference.maximum_support()};
            if law.log_mass.dims()!=[count,support]{
                return Err("soft mask replacement has different canonical support".into());
            }
            let log=law.log_mass.clone().inner().reshape([count,1,support]);
            let at=int(owners.iter().map(|&owner|owner as i32).collect(),[count],&device);
            let replace=|current:Tensor<3>,values:Tensor<2>,at:Tensor<1,Int>| {
                let [_,_,width]=current.dims();
                current.reshape([owners_count,width]).select_assign(0,at,values,IndexingUpdateOp::Assign)
                    .reshape([batch,queries,width])
            };
            let fields=int(owners.iter().map(|&owner|(owner*CHAIN_FIELDS+field) as i32).collect(),[count],&device);
            let uncertainty=if field==0 {
                let logs=log.clone().reshape([count,support]);
                self.relation=replace(self.relation,logs.clone().exp(),at.clone());
                self.evidence_relation=replace(self.evidence_relation,logs,at);
                entropy(log)
            } else {
                let endpoint=field-1;
                let aliases=law.log_aliases.as_ref().ok_or("endpoint replacement has no alias law")?;
                let [alias_rows,alias_width]=aliases.dims();
                if alias_rows!=count || owners.iter().any(|&owner|reference.legal_pairs(owner).len()>alias_width) {
                    return Err("soft mask replacement has different alias support".into());
                }
                let inactive=int(owners.iter().map(|&owner|reference.inactive_index(owner) as i32).collect(),[count,1,1],&device);
                let (inactive,conditional,uncertainty)=endpoint_mask_law(log,inactive);
                self.evidence_canonical[endpoint]=replace(self.evidence_canonical[endpoint].clone(),
                    conditional.reshape([count,support]),at.clone());
                let endpoint_rows=int(owners.iter().map(|&owner|(owner*4+endpoint) as i32).collect(),[count],&device);
                self.inactive=self.inactive.reshape([owners_count*4,1])
                    .select_assign(0,endpoint_rows,inactive.exp().reshape([count,1]),IndexingUpdateOp::Assign)
                    .reshape([batch,queries,4]);

                let (at,token,byte,interaction)=endpoint_mask_rows(owners,aliases.clone().inner(),reference,context);
                self.token[endpoint]=replace(self.token[endpoint].clone(),token,at.clone());
                let at=at*4+endpoint as i32;
                let classes=self.byte.dims()[3];
                let rank=self.endpoint_interactions.dims()[3];
                self.byte=self.byte.reshape([owners_count*4,classes])
                    .select_assign(0,at.clone(),byte,IndexingUpdateOp::Assign).reshape([batch,queries,4,classes]);
                self.endpoint_interactions=self.endpoint_interactions.reshape([owners_count*4,rank])
                    .select_assign(0,at,interaction,IndexingUpdateOp::Assign).reshape([batch,queries,4,rank]);
                uncertainty
            };
            self.entropy=self.entropy.reshape([owners_count*CHAIN_FIELDS,1])
                .select_assign(0,fields,uncertainty.reshape([count,1]),IndexingUpdateOp::Assign)
                .reshape([batch,queries,CHAIN_FIELDS]);
        }
        Ok(self)
    }

    /// Take `other`'s soft feedback only on the selected owner-fields.
    pub fn with_rows_of(&self,other:&SoftMask,replace:&[[bool;5]])->Self {
        let [batch,queries,labels]=self.relation.dims();let owners=batch*queries;
        assert!(replace.len()==owners&&other.present.len()==owners,"one flag set per owner of the slot set");
        let device=self.relation.device();
        let flags=|field:usize|Tensor::<1>::from_floats(replace.iter().zip(other.present.iter())
            .map(|(replace,&present)|if replace[field]&&present {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device).reshape([batch,queries,1]);
        let mix=|new:Tensor<3>,old:Tensor<3>,flag:Tensor<3>|new*(flag.clone().neg()+1.0)+old*flag;
        let classes=self.byte.dims()[3];let width=self.token[0].dims()[2];
        let endpoint_flags=Tensor::cat((1..5).map(flags).collect(),2);
        let flags4=endpoint_flags.clone().unsqueeze_dim::<4>(3);
        let byte_flags=flags4.clone().expand([batch,queries,4,classes]);
        let choose_logs=|old:&Tensor<3>,new:&Tensor<3>,field| {
            old.clone().mask_where(flags(field).equal_elem(1.0).expand(old.dims()),new.clone())
        };
        Self {relation:mix(self.relation.clone(),other.relation.clone(),flags(0).expand([batch,queries,labels])),
            evidence_relation:choose_logs(&self.evidence_relation,&other.evidence_relation,0),
            evidence_canonical:std::array::from_fn(|f|choose_logs(&self.evidence_canonical[f],&other.evidence_canonical[f],f+1)),
            token:std::array::from_fn(|field|mix(self.token[field].clone(),other.token[field].clone(),flags(field+1).expand([batch,queries,width]))),
            inactive:mix(self.inactive.clone(),other.inactive.clone(),endpoint_flags),
            byte:self.byte.clone()*(byte_flags.clone().neg()+1.0)+other.byte.clone()*byte_flags,
            endpoint_interactions:self.endpoint_interactions.clone()*(flags4.clone().neg()+1.0)+other.endpoint_interactions.clone()*flags4,
            entropy:mix(self.entropy.clone(),other.entropy.clone(),Tensor::cat((0..5).map(flags).collect(),2)),
            present:self.present.clone(),input_closed:self.input_closed}
    }
    /// This mask with every owner flagged in `take` read from `other`, its presence included:
    /// rows that record a new soft mask beside rows that keep theirs.
    pub fn with_owners_of(&self,other:&SoftMask,take:&[bool])->Self {
        let [batch,queries,_]=self.relation.dims();
        assert!(take.len()==batch*queries&&other.present.len()==take.len(),"one flag per owner of the slot set");
        let device=self.relation.device();
        let flags=Tensor::<1>::from_floats(take.iter().map(|&take|if take {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device);
        let f3=flags.clone().reshape([batch,queries,1]);
        let mix=|old:&Tensor<3>,new:&Tensor<3>|old.clone()*(f3.clone().neg()+1.0)+new.clone()*f3.clone();
        let f4=flags.reshape([batch,queries,1,1]);
        let choose_logs=|old:&Tensor<3>,new:&Tensor<3>| {
            old.clone().mask_where(f3.clone().equal_elem(1.0).expand(old.dims()),new.clone())
        };
        Self {relation:mix(&self.relation,&other.relation),evidence_relation:choose_logs(&self.evidence_relation,&other.evidence_relation),
            evidence_canonical:std::array::from_fn(|f|choose_logs(&self.evidence_canonical[f],&other.evidence_canonical[f])),
            token:std::array::from_fn(|f|mix(&self.token[f],&other.token[f])),inactive:mix(&self.inactive,&other.inactive),
            byte:self.byte.clone()*(f4.clone().neg()+1.0)+other.byte.clone()*f4.clone(),
            endpoint_interactions:self.endpoint_interactions.clone()*(f4.clone().neg()+1.0)+other.endpoint_interactions.clone()*f4,
            entropy:mix(&self.entropy,&other.entropy),
            present:Arc::new(self.present.iter().zip(other.present.iter()).zip(take).map(|((&old,&new),&take)|if take {new} else {old}).collect()),
            input_closed:self.input_closed}
    }
    /// The same values on this device kind, never on a gradient path.
    pub fn for_device(&self,autodiff:bool)->Self {
        fn lift<const D:usize>(value:Tensor<D>,autodiff:bool)->Tensor<D> {
            if autodiff {value.inner().autodiff().detach()} else {value.inner()}
        }
        Self {relation:lift(self.relation.clone(),autodiff),evidence_relation:lift(self.evidence_relation.clone(),autodiff),
            evidence_canonical:self.evidence_canonical.clone().map(|p|lift(p,autodiff)),
            token:self.token.clone().map(|token|lift(token,autodiff)),
            inactive:lift(self.inactive.clone(),autodiff),
            byte:lift(self.byte.clone(),autodiff),endpoint_interactions:lift(self.endpoint_interactions.clone(),autodiff),
            entropy:lift(self.entropy.clone(),autodiff),
            present:self.present.clone(),input_closed:self.input_closed}
    }
    /// The soft-evidence sign test's input path (decision 3): same mask, input mixture closed.
    pub fn with_input_closed(mut self)->Self {self.input_closed=true;self}
}

impl TripletStep {
    /// The canonical laws of `state`'s own evidence on this call: from the kept pre-opening
    /// posterior when it is of the same evidence, else from a fresh sweep.
    pub fn own_canonical_marginals(&self,state:&MaskedState,reference:&FieldReference)
        ->Result<crate::chain_circuit::CanonicalFieldMarginals,String>{
        let evidence=state.to_chain_evidence(self.call.documents());
        match &self.own_posterior {
            Some(posterior) if posterior.evidence()==evidence.as_slice()=>self.call.canonical_marginals(posterior,reference),
            _=>self.call.canonical_field_marginals(&evidence,reference),
        }
    }
    /// The next soft mask from this call's marginals.
    pub fn soft_mask(&self,marginals:&crate::chain_circuit::CanonicalFieldMarginals,reference:&FieldReference)->SoftMask {
        SoftMask::from_canonical(marginals,reference,&self.context)
    }
    /// Feed revised fields back from compact canonical and alias laws of this call.
    pub fn replace_soft_mask_rows(&self,feedback:SoftMask,laws:&[crate::chain_circuit::HeldFieldLaws],
        reference:&FieldReference)->Result<SoftMask,String>{
        feedback.replace_canonical_rows(laws,reference,&self.context)
    }
    /// One token+byte representation at `slot` of `condition` as a slot query of that condition
    /// (`ChainCall::slot_queries`): the representation's fields joined with the slot's. Alias
    /// unions are summed by the caller.
    pub fn assignment_query(&self,condition:&ChainEvidence,slot:usize,assignment:crate::field_state::FieldAssignment)
        ->Result<crate::chain_circuit::SlotQuery,String> {
        let own=condition.fields.get(slot).ok_or("assignment outside call")?;
        let mut target=ChainEvidence::hidden(1);
        target.fields[0][0]=FieldEvidence::Values(vec![assignment.relation]);
        if assignment.relation!=self.no_relation {
            for (field,endpoint) in assignment.endpoints.iter().enumerate() {
                if endpoint.token>self.context.none{return Err("assignment endpoint outside source".into());}
                target.fields[0][field+1]=FieldEvidence::EndpointValues(vec![*endpoint]);
            }
        }
        let mut alone=ChainEvidence::hidden(1);
        alone.fields[0]=own.clone();
        let joint=crate::chain_circuit::conjunction(&target,&alone).fields.swap_remove(0);
        Ok(crate::chain_circuit::SlotQuery{slot,evidence:joint,condition:own.clone()})
    }
}

#[cfg(test)]
#[path = "triplet_head_tests.rs"]
pub(crate) mod tests;
