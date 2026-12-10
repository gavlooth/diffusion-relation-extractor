//! The denoiser network of the faithful head (`docs/faithful_head_plan.md` §A2): one pass at a
//! masked state gives, for every slot, the Eq.(10) potentials of its five fields, the Eq.(11)
//! transition gates and (at a document’s first slot) the gates of ρ, plus the soft
//! evidence of hidden fields. The chain circuit
//! (`chain_circuit`) reads these outputs. The keep network reads a slot's final hidden state and
//! its drawn proposals and decides which offered fields a reverse call keeps.
use std::sync::Arc;
use burn::module::Param;
use burn::nn::{Gru, GruConfig, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use burn::tensor::activation::{gelu,log_softmax,sigmoid,softplus};
use dre_core::{BatchLayout,Precision,project};
use dre_grassmann_flow::{GrassmannFlow,GrassmannFlowConfig,GrassmannInvariants};
use crate::chain_circuit::{ByteConditionals,ChainCall,ChainCircuit,ChainCircuitConfig,FieldLogFactors,HeadOutputs,ChainEvidence,FieldEvidence};
use crate::chain_circuit::{CHAIN_FIELDS,CanonicalFieldMarginals,ConditionPass,ProjectedChainSource};
#[cfg(test)]
use crate::chain_circuit::FieldMarginals;
use crate::graph::{GraphMixer, GraphMixerConfig};
use crate::field_state::{FieldReference, MaskedState};
use crate::count_features::{COUNT_CONDITIONING_WIDTH,COUNT_GROUPS,COUNT_SCALARS,COUNT_SCALAR_GROUPS,CountContext,StateMeasures,count_conditioning,count_relation_features,count_scalars,state_measures};
use crate::plan::{SlotPlan, SlotTensors, TokenSpan, float, int, raw_covers_to_tokens};
use crate::pointer::{ByteProjection, PointerHead, PreparedPointerSource, SourcePointerContext};
use crate::relation_domains::RelationDomains;
use crate::sparse_global_attention::{SourceBank, SparseGlobalAttention1, SparseGlobalAttention2, SparseGlobalAttentionConfig};
/// Learned attention-pooling heads for document tokens and materialized slots (replaces R05 flat means).
pub const COUNT_POOL_HEADS:usize=4;
/// Units of each pooled-state projection of the count network (document, slots), generous per AGENTS.md.
pub const COUNT_POOLED_WIDTH:usize=256;
/// Inputs of `count_first`: pooled projections, document conditioning, log expected occupancy, and gated state scalars.
pub const COUNT_FIRST_INPUTS:usize=2*COUNT_POOLED_WIDTH+COUNT_CONDITIONING_WIDTH+1+COUNT_SCALARS;
/// Fourier input width and learned latent dimension of the missing-count value MLP (replaces R04 7-feature basis).
pub const COUNT_VALUE_DIM:usize=64;
pub const COUNT_LATENT:usize=64;

/// What the document count prior reads of a document: its source and language rows in the H070
/// tables (`None` outside them) and the natural log of its raw UTF-8 byte length.
#[derive(Debug,Clone,Copy,PartialEq)]
pub struct DocumentCountKey {
    pub source:Option<usize>,
    pub language:Option<usize>,
    pub log_bytes:f64,
}

impl DocumentCountKey {
    pub fn new(source:&str,language:&str,raw_utf8_bytes:usize)->Self {
        Self{source:crate::slot_born::h070_source_row(source),language:crate::slot_born::h070_language_row(language),
            log_bytes:(raw_utf8_bytes.max(1) as f64).ln()}
    }
}

/// A document's location, prior key, operational slot limit, and count context for this pass.
#[derive(Debug,Clone)]
pub struct CountPriorInput {
    pub row:usize,
    pub document:usize,
    pub key:DocumentCountKey,
    pub max_slots:usize,
    pub context:CountContext,
}

impl CountPriorInput {
    /// The context begins at level 1 on call 0, before any slots exist.
    pub fn new(row:usize,document:usize,source:&str,language:&str,raw_utf8_bytes:usize,max_slots:usize)->Self {
        Self{row,document,key:DocumentCountKey::new(source,language,raw_utf8_bytes),max_slots,
            context:CountContext{level:1.0,..CountContext::default()}}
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
    /// Learned total-count mean and dispersion, in that order, for the pressure report.
    pub prior_parameters:Tensor<1>,
    /// `log q(m)` for `m = 0..=max_slots - existing_slots`.
    pub log_probabilities:Tensor<1>,
}

/// What one document's missing-count law reads at a pre-opening pass. Given these, the law depends
/// only on the count network, so the law can be recomputed from them.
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
    /// current slot states, followed by the document conditioning.
    pub pooled:Tensor<2>,
    pub level:f64,
    pub key:DocumentCountKey,
}

impl CountLawInput {
    /// The missing counts the document can still open, `0..=max_slots - slots`: the law's support.
    pub fn support(&self)->usize {self.max_slots-self.slots+1}
}

/// The prior log mass of padding past a row's support in a batched count law: exact zero probability after softmax.
const COUNT_PADDING_LOG_MASS:f32=f32::NEG_INFINITY;

/// With survivor count n and noise level t, thinning the learned NegBin(k, q) total count gives
/// missing counts NegBin(k + n, t*q). Each increment is log(weight[m+1] / weight[m]).
fn missing_count_prior_logits(prior:&Tensor<2>,filled:Tensor<2>,inputs:&[CountLawInput],width:usize,device:&Device)->Tensor<2> {
    let batch=inputs.len();
    let zero=Tensor::zeros([batch,1],device);
    if width==1 {return zero;}
    let mean=prior.clone().narrow(1,0,1);
    let dispersion=prior.clone().narrow(1,1,1);
    let log_ratio=burn::tensor::activation::log_sigmoid(mean.log()-dispersion.clone().log());
    // At level zero only count zero is legal. Use a finite increment before applying that mask.
    let log_level=float(inputs.iter().map(|input|if input.level==0.0 {0.0} else {input.level.ln() as f32}).collect(),[batch,1],device);
    let before=float((0..width-1).map(|missing|missing as f32).collect(),[1,width-1],device);
    let increments=(dispersion+filled+before.clone()).log()-(before+1.0).log()+log_ratio+log_level;
    let logits=Tensor::cat(vec![zero,increments.cumsum(1)],1);
    let outside=inputs.iter().flat_map(|input|(0..width).map(move |missing|
        missing>=input.support() || (input.level==0.0 && missing!=0))).collect();
    logits.mask_fill(crate::plan::boolean(outside,[batch,width],device),COUNT_PADDING_LOG_MASS)
}
/// Units of the keep network's first digest layer (generous per AGENTS.md "Faithful first"; sized by judgement).
pub const KEEP_DIGEST:usize=1024;
/// Units of the keep network's digest output, of each slot's recurrent state and of each hidden
/// layer of its decision (sized by judgement under the same rule).
pub const KEEP_WIDTH:usize=512;
/// Units each kind of the keep network's scalar inputs is widened to before the digest, by two
/// GELU layers of its own (H170: so no kind sets the size of another; sized by judgement,
/// generously: the widest kind has 17 inputs).
pub const KEEP_SCALAR_WIDTH:usize=256;
/// The keep network's scalar inputs per slot, by kind, each read through a fixed transform with no
/// constant chosen by hand and no stored statistic (H170): a log probability `lp` as the pair
/// `exp(lp), ln(1 + |lp|)` (the floor of about -87 reads as 4.48), entropies and counts as
/// `ln(1 + x)`, flags and previous decisions as they are, and zeros where a field is not offered.
/// Flags: per field whether it is held, whether it is offered, and the slot's decision on it at its
/// latest earlier ordinary call (1 kept, -1 deferred, 0 not offered); whether the drawn relation is
/// EMPTY; whether both spans are drawn.
pub const KEEP_FLAGS:usize=3*CHAIN_FIELDS+2;
/// Per offered field, the circuit's log probability of its drawn value alone (floored, as the label's
/// tie rule reads it) as a pair: first the five `exp`, then the five `ln(1 + |lp|)`.
pub const KEEP_DRAWN:usize=2*CHAIN_FIELDS;
/// Per field `ln(1 + entropy)` of its marginal, then the five `exp` and five `ln(1 + |lp|)` of the
/// log of its largest probability, then the pair of the log probability that the slot is EMPTY.
pub const KEEP_MARGINALS:usize=3*CHAIN_FIELDS+2;
/// The call's next noise level as `ln(1 + (-log2 level))`, then `ln(1 + x)` of the count of offered
/// fields, both span lengths in tokens, their distance and the number of slots of the same
/// trajectory that already hold the drawn fact.
pub const KEEP_COUNTS:usize=6;
/// Whether two or more fields are offered; the pair of the circuit's log probability of the offered
/// drawn values together given the held ones; its difference from the sum of the unfloored log
/// probabilities of each drawn value alone, as its sign and `ln(1 + |x|)` (zeros without a joint).
pub const KEEP_JOINT:usize=5;
/// The kinds in column order, each with its width.
pub const KEEP_KINDS:[(&str,usize);5]=[("flags",KEEP_FLAGS),("drawn_log_probabilities",KEEP_DRAWN),
    ("marginal_summaries",KEEP_MARGINALS),("lengths_counts_level",KEEP_COUNTS),("joint_evidence",KEEP_JOINT)];
pub const KEEP_SCALARS:usize=KEEP_FLAGS+KEEP_DRAWN+KEEP_MARGINALS+KEEP_COUNTS+KEEP_JOINT;
/// The scalar kinds `keep_slot_scalars` packs on the host, before and after the marginal summaries
/// read on the device: the flags and drawn log probabilities, then the counts and the joint evidence.
pub const KEEP_HOST_BEFORE:usize=KEEP_FLAGS+KEEP_DRAWN;
pub const KEEP_HOST_AFTER:usize=KEEP_COUNTS+KEEP_JOINT;
/// The kind of `KEEP_KINDS` whose first column is the call's next noise level.
const KEEP_LEVEL_KIND:usize=3;
/// The column of the both-spans flag among the scalars.
pub const KEEP_BOTH_SPANS:usize=3*CHAIN_FIELDS+1;
/// The `hidden`-wide vector blocks of the keep inputs: the slot's final hidden state, the drawn
/// relation's vector, the mean of the encoder's final states over the drawn subject tokens and over
/// the drawn object tokens. The network forms the spans' product and difference itself.
pub const KEEP_VECTORS:[&str;4]=["slot_state","relation","subject_span","object_span"];
/// Inputs of the keep network for hidden width `hidden`: the vector blocks, then the scalars by kind.
pub const fn keep_input_width(hidden:usize)->usize {KEEP_VECTORS.len()*hidden+KEEP_SCALARS}
/// The column ranges of the keep network's input groups: each vector block, then each kind of scalar.
pub fn keep_input_groups(hidden:usize)->Vec<(&'static str,std::ops::Range<usize>)> {
    let mut start=0;
    KEEP_VECTORS.iter().map(|&name|(name,hidden)).chain(KEEP_KINDS).map(|(name,width)|{
        start+=width;
        (name,start-width..start)
    }).collect()
}
/// The hidden width of keep inputs `width` columns wide (the inverse of `keep_input_width`).
pub fn keep_input_hidden(width:usize)->usize {
    assert_eq!((width-KEEP_SCALARS)%KEEP_VECTORS.len(),0,"keep inputs of {width} columns");
    (width-KEEP_SCALARS)/KEEP_VECTORS.len()
}
/// The column of the call's next noise level among keep inputs of hidden width `hidden`.
pub fn keep_level_column(hidden:usize)->usize {keep_input_groups(hidden)[KEEP_VECTORS.len()+KEEP_LEVEL_KIND].1.start}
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
/// Initial S1 Eq.(3) scalars (ω_s, ω_a, ω_b) per family (relation, endpoint).
/// Extra adaptation for relation feedback (design §B1): start the scale at σ(0), where its
/// derivative ω_s(1 − ω_s) is largest. S1 App. B.2 starts near zero for fine-tuning, but the
/// H163 relation scale stayed too small to pass useful feedback. The endpoint scale keeps S1's
/// `language/transparency_head.py` start (logit of zero with eps 10⁻⁶).
/// ω_a = −10/LB, ω_b = LB/2 by S1 App. B.2's rule, LB the 5% quantile of −H of the first-pass
/// soft masks, measured per family at the converted start-7992 (one-update probe at step 7993,
/// `soft_mask_entropy_bound`, 2026-11-20): relation LB = −3.3 (50 fields), endpoint LB = −1.8
/// (204 fields); S1's GPT-2 value was LB = −1.5.
pub const SOFT_MASK_INITIAL:[[f64;3];2]=[[0.5,10.0/3.3,-1.65],[1e-6,10.0/1.8,-0.9]];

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
            // Start at unit temperature (S2 App. A.1): at full visibility the log evidence
            // enters at its own scale. Invert softplus so κ starts at one.
            soft_evidence:Initializer::Constant {value:1.0_f64.exp_m1().ln()}.init([2],device),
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
            count_prior_sources:Param::from_tensor(float(crate::slot_born::H070_SOURCE_TERMS.iter().flatten().map(|&v|v as f32).collect(),
                [crate::slot_born::H070_SOURCE_TERMS.len(),3],device)),
            count_prior_languages:Param::from_tensor(float(crate::slot_born::H070_LANGUAGE_TERMS.iter().map(|&v|v as f32).collect(),
                [crate::slot_born::H070_LANGUAGE_TERMS.len()],device)),
            count_prior_length:Param::from_tensor(float(crate::slot_born::H070_LENGTH_TERMS.iter().map(|&v|v as f32).collect(),[3],device)),
            count_slot:LinearConfig::new(COUNT_POOL_HEADS*h,COUNT_POOLED_WIDTH).init(device),
            count_first:LinearConfig::new(COUNT_FIRST_INPUTS,512).init(device),
            count_second:LinearConfig::new(512,512).init(device),
            count_output:fresh_count_output(device),
            count_value_in:LinearConfig::new(COUNT_VALUE_DIM,256).init(device),
            count_value_out:LinearConfig::new(256,COUNT_LATENT).init(device),
            count_gates:Initializer::Zeros.init([COUNT_GROUPS],device),
            keep_network:KeepNetwork::new(h,self.precision==Precision::Bf16Mixed,device),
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

// ARCHITECTURAL DEVIATION (extra adaptation; owner 2026-12-08: "you have to mark the mlp as an
// architectural derivation desicion"): S2 Algorithm 3 keeps the proposals whose dependence is
// below a fixed threshold. This network replaces that threshold (H165). Since H168 it carries one
// recurrent state per slot across the calls of a trajectory and reads the text of the guess it
// judges (owner, 2026-12-09: "add it along generus mlp. i thik gru is better here"; AGENTS.md:
// "gru is an mlp + memory, so mlp is implied"). Since H170 each kind of scalar input is read at its
// own scale and the network reads the circuit's joint probability of the drawn values (owner,
// 2026-12-09: "why don't we project them up ?").
/// The keep network. Per slot and call, from the inputs of `keep_inputs`:
/// - each of the four `hidden`-wide vector blocks (slot state, relation vector, subject span, object
///   span) goes through its own `RmsNorm`, the head's normalisation; the spans' product and absolute
///   difference are formed from the normalised subject and object and are not normalised again, so
///   their size carries meaning (zeros unless both spans are drawn);
/// - each kind of scalar (`KEEP_KINDS`, already read through its fixed transform) is widened by two
///   GELU layers of its own to `KEEP_SCALAR_WIDTH`, so no kind sets the size of another;
/// - the concatenation goes through the digest, `KEEP_DIGEST` then `KEEP_WIDTH` units;
/// - one GRU cell (its own gates) takes the digest into the slot's state, started from the learned
///   `initial` vector when the slot opens;
/// - the decision reads the slot's state, the mean of the other slots' states of the same trajectory
///   before this call's update, and the digest, through two hidden layers of `KEEP_WIDTH` units, and
///   gives one logit per field, with no activation;
/// - the set check (H171) reads the same features as the field output plus a candidate field
///   mask, through two GELU layers of `KEEP_WIDTH` units, and gives one logit for the set.
/// The hidden layers use GELU. H171 uses the width of the field decision for the set check.
/// A positive field logit says the drawn value is more likely right than wrong. The inputs carry no gradient,
/// so its loss reaches no other parameter, and its state is never an input of the denoiser or the
/// circuit. Its own parameter group at the gate head's rate, outside the clip.
#[derive(Module, Debug)]
pub struct KeepNetwork {
    pub slot_norm:RmsNorm,
    pub relation_norm:RmsNorm,
    pub subject_norm:RmsNorm,
    pub object_norm:RmsNorm,
    /// Per kind of scalar (`KEEP_KINDS`), its first and second widening layer.
    pub widen_first:[Linear;KEEP_KINDS.len()],
    pub widen_second:[Linear;KEEP_KINDS.len()],
    pub digest_first:Linear,
    pub digest_second:Linear,
    pub memory:Gru,
    /// The state of a slot that has not yet been read.
    pub initial:Param<Tensor<1>>,
    pub decision_first:Linear,
    pub decision_second:Linear,
    pub decision_output:Linear,
    pub set_check_first:Linear,
    pub set_check_second:Linear,
    pub set_check_output:Linear,
    /// H172: one reopen logit per field from the decision features, zero at the start; a positive
    /// logit hides a held unsupplied field again at the end of an ordinary call.
    pub reopen_output:Linear,
    hidden:usize,
    mixed:bool,
}

/// The field logits, updated states and the decision features shared with the set check.
pub struct KeepStep {
    pub logits:Tensor<2>,
    /// `[N, 5]` reopen logits (H172).
    pub reopen:Tensor<2>,
    pub state:Tensor<2>,
    decided:Tensor<2>,
}

impl KeepStep {
    /// Store the states from this call in the same slot rows that were read.
    pub fn store_states(self,states:Tensor<2>,rows:Tensor<1,Int>)->Tensor<2> {
        states.select_assign(0,rows,self.state,IndexingUpdateOp::Assign)
    }
}

/// The mask kept on an ordinary call, all ranked prefixes of positive fields with their set logits,
/// and `chain`: bit `mask` set for every prefix of all the offered fields ranked by field logit
/// (none for a slot with one offered field), the set examples the training records.
#[derive(Debug,Default)]
pub struct KeepDecision {
    pub kept:usize,
    pub prefixes:Vec<(usize,f32)>,
    pub chain:u32,
}

/// One call's read of the keep network on the host: per slot its field logits, updated state, set
/// logits of the ranked prefixes, reopen logits and the offered fields' ranks
/// (`KeepNetwork::read_call`), and its decision.
pub struct KeepRead {
    values:Vec<f32>,
    pub decisions:Vec<KeepDecision>,
}

impl KeepRead {
    const STRIDE:usize=4*CHAIN_FIELDS+KEEP_WIDTH;
    fn row(&self,slot:usize)->&[f32] {&self.values[slot*Self::STRIDE..(slot+1)*Self::STRIDE]}
    /// The field logits of slot `slot`.
    pub fn logits(&self,slot:usize)->&[f32] {&self.row(slot)[..CHAIN_FIELDS]}
    /// The updated recurrent state of slot `slot`.
    pub fn state(&self,slot:usize)->&[f32] {&self.row(slot)[CHAIN_FIELDS..CHAIN_FIELDS+KEEP_WIDTH]}
    /// The reopen logits of slot `slot` (H172).
    pub fn reopen(&self,slot:usize)->&[f32] {&self.row(slot)[2*CHAIN_FIELDS+KEEP_WIDTH..3*CHAIN_FIELDS+KEEP_WIDTH]}
}

/// Bit `f` is set when field `f` has an offered value.
pub fn offered_field_mask<T>(fields:&[Option<T>;CHAIN_FIELDS])->usize {
    fields.iter().enumerate().fold(0,|mask,(field,value)|mask|(usize::from(value.is_some())<<field))
}

/// The offered fields in rank order as the growing masks of their prefixes, each with whether its
/// last field's logit is positive. `ranks[f]` is the place of offered field `f`, read back from the
/// device (`KeepNetwork::read_call`, the one definition of the order: larger logit first, ties in
/// field order); `None` when the ranks of the offered fields are not a permutation.
fn ranked_prefixes(logits:&[f32],ranks:&[f32],offered:usize)->Option<Vec<(usize,bool)>> {
    let count=offered.count_ones() as usize;
    let mut order=[CHAIN_FIELDS;CHAIN_FIELDS];
    for field in (0..CHAIN_FIELDS).filter(|&field|offered>>field&1!=0) {
        let place=ranks[field] as usize;
        if place>=count||order[place]!=CHAIN_FIELDS {return None;}
        order[place]=field;
    }
    Some(order[..count].iter().scan(0usize,|mask,&field|{*mask|=1<<field;Some((*mask,logits[field]>0.0))}).collect())
}

/// Test oracle for the device ranking of `read_call`: the offered fields sorted on the host by
/// decreasing logit, ties (signed zeros included) in field order, as the growing masks of their prefixes.
#[cfg(test)]
fn ranked_offered_prefixes(logits:&[f32],offered:usize)->impl Iterator<Item=(usize,bool)>+'_ {
    let mut fields:[usize;CHAIN_FIELDS]=std::array::from_fn(|field|field);
    fields.sort_by(|&a,&b|logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    fields.into_iter().filter(move |&field|offered>>field&1!=0)
        .scan(0usize,move |mask,field|{*mask|=1<<field;Some((*mask,logits[field]>0.0))})
}

#[cfg(test)]
fn ranked_keep_prefixes(logits:&[f32],offered:usize)->impl Iterator<Item=usize>+'_ {
    ranked_offered_prefixes(logits,offered).take_while(|&(_,positive)|positive).map(|(mask,_)|mask)
}

fn kept_prefix(prefixes:&[(usize,f32)])->usize {
    prefixes.iter().take_while(|(_,logit)|*logit>0.0).last().map_or(0,|&(mask,_)|mask)
}

impl KeepNetwork {
    pub fn new(hidden:usize,mixed:bool,device:&Device)->Self {
        let norm=|width:usize|RmsNormConfig::new(width).init(device);
        Self {
            slot_norm:norm(hidden),relation_norm:norm(hidden),subject_norm:norm(hidden),object_norm:norm(hidden),
            widen_first:std::array::from_fn(|kind|LinearConfig::new(KEEP_KINDS[kind].1,KEEP_SCALAR_WIDTH).init(device)),
            widen_second:std::array::from_fn(|_|LinearConfig::new(KEEP_SCALAR_WIDTH,KEEP_SCALAR_WIDTH).init(device)),
            digest_first:LinearConfig::new(6*hidden+KEEP_KINDS.len()*KEEP_SCALAR_WIDTH,KEEP_DIGEST).init(device),
            digest_second:LinearConfig::new(KEEP_DIGEST,KEEP_WIDTH).init(device),
            memory:GruConfig::new(KEEP_WIDTH,KEEP_WIDTH,true).init(device),
            initial:Initializer::Zeros.init([KEEP_WIDTH],device),
            decision_first:LinearConfig::new(3*KEEP_WIDTH,KEEP_WIDTH).init(device),
            decision_second:LinearConfig::new(KEEP_WIDTH,KEEP_WIDTH).init(device),
            // Both outputs start at zero. A fresh network keeps nothing on an ordinary call.
            decision_output:LinearConfig::new(KEEP_WIDTH,CHAIN_FIELDS).with_initializer(Initializer::Zeros).init(device),
            set_check_first:LinearConfig::new(KEEP_WIDTH+CHAIN_FIELDS,KEEP_WIDTH).init(device),
            set_check_second:LinearConfig::new(KEEP_WIDTH,KEEP_WIDTH).init(device),
            set_check_output:LinearConfig::new(KEEP_WIDTH,1).with_initializer(Initializer::Zeros).init(device),
            // Zero at the start: a fresh network reopens nothing.
            reopen_output:LinearConfig::new(KEEP_WIDTH,CHAIN_FIELDS).with_initializer(Initializer::Zeros).init(device),
            hidden,mixed,
        }
    }

    /// One call of `inputs` `[N, keep_input_width]` (detached on this network's device) with the
    /// slots' states before the call `previous` `[N,KEEP_WIDTH]`. `groups[i]` names the trajectory
    /// of row `i` (the others' mean is taken within a group).
    pub fn step(&self,inputs:Tensor<2>,previous:Tensor<2>,groups:&[usize])->KeepStep {
        let others=others_mean(previous.clone(),groups);
        self.step_with(inputs,previous,others)
    }

    /// `step` with the mean of the other slots' states given (`[N,KEEP_WIDTH]`).
    pub fn step_with(&self,inputs:Tensor<2>,previous:Tensor<2>,others:Tensor<2>)->KeepStep {
        let inputs=if self.digest_first.weight.val().device().is_autodiff() {inputs.autodiff().detach()} else {inputs};
        let mixed=self.mixed;
        let hidden=self.hidden;
        // Each vector block on its own scale; the spans' product and difference from the normalised spans.
        let norms=[&self.slot_norm,&self.relation_norm,&self.subject_norm,&self.object_norm];
        let mut blocks=norms.iter().enumerate().map(|(block,norm)|norm.forward(inputs.clone().narrow(1,block*hidden,hidden))).collect::<Vec<_>>();
        let scalars=inputs.narrow(1,KEEP_VECTORS.len()*hidden,KEEP_SCALARS);
        let (product,difference)=span_pair(blocks[2].clone(),blocks[3].clone(),scalars.clone().narrow(1,KEEP_BOTH_SPANS,1));
        blocks.extend([product,difference]);
        // Each kind of scalar widened by its own layers.
        let mut at=0;
        for (kind,&(_,width)) in KEEP_KINDS.iter().enumerate() {
            let read=scalars.clone().narrow(1,at,width);
            blocks.push(gelu(project(&self.widen_second[kind],gelu(project(&self.widen_first[kind],read,mixed)),mixed)));
            at+=width;
        }
        let digest=gelu(project(&self.digest_second,gelu(project(&self.digest_first,Tensor::cat(blocks,1),mixed)),mixed));
        let rows=digest.dims()[0];
        let state=self.memory.forward(digest.clone().unsqueeze_dim::<3>(1),Some(previous)).reshape([rows,KEEP_WIDTH]);
        let decision=Tensor::cat(vec![state.clone(),others,digest],1);
        let decided=gelu(project(&self.decision_first,decision,mixed));
        let decided=gelu(project(&self.decision_second,decided,mixed));
        // No activation on the logits.
        KeepStep {logits:project(&self.decision_output,decided.clone(),mixed),reopen:project(&self.reopen_output,decided.clone(),mixed),state,decided}
    }

    /// One set logit per (row in `read`, candidate field mask).
    pub fn check_sets(&self,read:&KeepStep,candidates:&[(usize,usize)])->Tensor<2> {
        let count=candidates.len();
        let device=read.decided.device();
        let rows=int(candidates.iter().map(|&(row,_)|row as i32).collect(),[count],&device);
        let masks=float(candidates.iter().flat_map(|&(_,mask)|
            (0..CHAIN_FIELDS).map(move |field|(mask>>field&1) as f32)).collect(),[count,CHAIN_FIELDS],&device);
        let features=Tensor::cat(vec![read.decided.clone().select(0,rows),masks],1);
        let checked=gelu(project(&self.set_check_first,features,self.mixed));
        let checked=gelu(project(&self.set_check_second,checked,self.mixed));
        project(&self.set_check_output,checked,self.mixed)
    }

    /// Rank the positive offered fields, ties in field order. Keep the longest prefix for which
    /// every prefix through it has a positive set logit. A slot with one offered field is decided
    /// by that field's logit alone and has no ranked prefixes. Two device reads: the reference
    /// `read_call` is checked against.
    #[cfg(test)]
    pub fn keep_decisions<'a>(&self,read:&KeepStep,offered:&[usize],field_logits:impl ExactSizeIterator<Item=&'a [f32]>)
        ->Result<Vec<KeepDecision>,String> {
        if offered.len()!=read.logits.dims()[0]||offered.len()!=field_logits.len() {
            return Err("keep decisions require one mask and field logit row per slot".into());
        }
        let mut candidates=Vec::new();
        // Per slot: the kept mask of a one-field slot, or the number of its ranked prefixes and its chain.
        let mut decided=Vec::with_capacity(offered.len());
        for (row,(&offered,logits)) in offered.iter().zip(field_logits).enumerate() {
            if logits.len()!=CHAIN_FIELDS||logits.iter().enumerate().any(|(field,logit)|offered>>field&1!=0&&logit.is_nan()) {
                return Err("invalid field keep logit".into());
            }
            if offered.count_ones()==1 {
                decided.push(Err(if logits[offered.trailing_zeros() as usize]>0.0 {offered} else {0}));
                continue;
            }
            let start=candidates.len();
            candidates.extend(ranked_keep_prefixes(logits,offered).map(|mask|(row,mask)));
            let chain=ranked_offered_prefixes(logits,offered).fold(0u32,|bits,(mask,_)|bits|1<<mask);
            decided.push(Ok((candidates.len()-start,chain)));
        }
        let logits=if candidates.is_empty() {Vec::new()} else {
            self.check_sets(read,&candidates).into_data().try_to_vec_as::<f32>()
                .map_err(|error|format!("cannot read set keep logits: {error}"))?
        };
        if logits.iter().any(|logit|logit.is_nan()) {return Err("invalid set keep logit".into());}
        let mut scored=candidates.into_iter().zip(logits).map(|((_,mask),logit)|(mask,logit));
        Ok(decided.into_iter().map(|decided|match decided {
            Ok((count,chain))=>{
                let prefixes=scored.by_ref().take(count).collect::<Vec<_>>();
                KeepDecision{kept:kept_prefix(&prefixes),prefixes,chain}
            }
            Err(kept)=>KeepDecision{kept,..KeepDecision::default()},
        }).collect())
    }

    /// One call's keep decisions with the field logits and updated states, from one forward and
    /// one device readback: the offered fields are ranked on the device by field logit (ties in
    /// field order) and the set check scores every prefix of the ranking, so the host needs no
    /// second pass. The decisions are those of the two-pass rule (`keep_decisions`).
    pub fn read_call(&self,read:&KeepStep,offered:&[usize])->Result<KeepRead,String> {
        let [rows,_]=read.logits.dims();
        if offered.len()!=rows {return Err("keep decisions require one offered mask per slot".into());}
        if rows==0 {return Ok(KeepRead{values:Vec::new(),decisions:Vec::new()});}
        let device=read.logits.device();
        let fields=CHAIN_FIELDS;
        let mask=float(offered.iter().flat_map(|&offered|(0..fields).map(move |field|(offered>>field&1) as f32)).collect(),[rows,fields],&device);
        // rank[f]: the offered fields before f, by larger logit, then by lower field index. This is
        // the only definition of the order; the host reads it back with the other values.
        let logits=read.logits.clone();
        let mine=logits.clone().reshape([rows,fields,1]).expand([rows,fields,fields]);
        let other=logits.clone().reshape([rows,1,fields]).expand([rows,fields,fields]);
        let lower=float((0..fields*fields).map(|at|f32::from(u8::from(at%fields<at/fields))).collect(),[1,fields,fields],&device)
            .expand([rows,fields,fields]);
        let before=other.clone().greater(mine.clone()).float()+other.equal(mine).float()*lower;
        let offered_other=mask.clone().reshape([rows,1,fields]).expand([rows,fields,fields]);
        let rank=(before*offered_other.clone()).sum_dim(2).reshape([rows,fields]);
        // Prefix k holds the offered fields of rank at most k.
        let steps=float((0..fields).map(|k|k as f32).collect(),[1,fields,1],&device).expand([rows,fields,fields]);
        let prefixes=(rank.clone().reshape([rows,1,fields]).expand([rows,fields,fields]).lower_equal(steps).float()*offered_other)
            .reshape([rows*fields,fields]);
        let width=read.decided.dims()[1];
        let decided=read.decided.clone().reshape([rows,1,width]).expand([rows,fields,width]).reshape([rows*fields,width]);
        let checked=gelu(project(&self.set_check_first,Tensor::cat(vec![decided,prefixes],1),self.mixed));
        let checked=gelu(project(&self.set_check_second,checked,self.mixed));
        let set=project(&self.set_check_output,checked,self.mixed).reshape([rows,fields]);
        let values=Tensor::cat(vec![logits,read.state.clone(),set,read.reopen.clone(),rank],1).into_data().try_to_vec_as::<f32>()
            .map_err(|error|format!("cannot read keep logits, states, set and reopen logits and ranks: {error}"))?;
        let stride=KeepRead::STRIDE;
        let mut decisions=Vec::with_capacity(rows);
        for (&offered,row) in offered.iter().zip(values.chunks_exact(stride)) {
            let (logits,set,ranks)=(&row[..fields],&row[fields+KEEP_WIDTH..2*fields+KEEP_WIDTH],&row[3*fields+KEEP_WIDTH..]);
            if logits.iter().enumerate().any(|(field,logit)|offered>>field&1!=0&&logit.is_nan()) {return Err("invalid field keep logit".into());}
            decisions.push(if offered.count_ones()==1 {
                KeepDecision{kept:if logits[offered.trailing_zeros() as usize]>0.0 {offered} else {0},..KeepDecision::default()}
            } else {
                let ranked=ranked_prefixes(logits,ranks,offered).ok_or("invalid keep field ranks")?;
                let prefixes=ranked.iter().zip(set).take_while(|((_,positive),_)|*positive).map(|(&(mask,_),&logit)|(mask,logit)).collect::<Vec<_>>();
                if prefixes.iter().any(|(_,logit)|logit.is_nan()) {return Err("invalid set keep logit".into());}
                KeepDecision{kept:kept_prefix(&prefixes),chain:ranked.iter().fold(0u32,|bits,&(mask,_)|bits|1<<mask),prefixes}
            });
        }
        Ok(KeepRead{values,decisions})
    }

    /// The states before a call as `[N,KEEP_WIDTH]` for a plain-device network: a stored state, or
    /// the learned initial vector for a slot not yet read.
    pub fn previous_states(&self,states:&[Option<&[f32]>])->Tensor<2> {
        let initial=self.initial.val();
        let device=initial.device();
        let rows=states.len();
        let mut values=Vec::with_capacity(rows*KEEP_WIDTH);
        let mut fresh=Vec::with_capacity(rows);
        for state in states {
            match state {
                Some(state)=>{values.extend_from_slice(state);fresh.push(0.0f32);}
                None=>{values.resize(values.len()+KEEP_WIDTH,0.0);fresh.push(1.0);}
            }
        }
        float(values,[rows,KEEP_WIDTH],&device)+float(fresh,[rows,1],&device)*initial.reshape([1,KEEP_WIDTH])
    }
}

/// The mean of the other rows' states within each row's group: `states[i]` is excluded from the
/// mean of row `i`; a row alone in its group sees zeros.
pub fn others_mean(states:Tensor<2>,groups:&[usize])->Tensor<2> {
    let [rows,width]=states.dims();
    assert_eq!(groups.len(),rows,"one group per state row");
    let device=states.device();
    let count=groups.iter().copied().max().map_or(0,|group|group+1);
    let mut sizes=vec![0usize;count];
    for &group in groups {sizes[group]+=1;}
    let at=int(groups.iter().map(|&group|group as i32).collect(),[rows],&device);
    let totals=Tensor::<2>::zeros([count,width],&device).select_assign(0,at.clone(),states.clone(),IndexingUpdateOp::Add).select(0,at);
    let scale=float(groups.iter().map(|&group|if sizes[group]>1 {1.0/(sizes[group]-1) as f32} else {0.0}).collect(),[rows,1],&device);
    (totals-states)*scale
}

/// The spans' product and absolute difference from the normalised subject and object `[N,H]`, not
/// normalised again; zeros on the rows whose `both` `[N,1]` is 0 (not both spans drawn).
pub fn span_pair(subject:Tensor<2>,object:Tensor<2>,both:Tensor<2>)->(Tensor<2>,Tensor<2>) {
    (subject.clone()*object.clone()*both.clone(),(subject-object).abs()*both)
}

/// One slot's call inputs of the keep network.
#[derive(Debug,Clone,Copy,PartialEq)]
pub struct KeepSlotInput {
    /// The slot's row in the step's hidden states (`row * queries + query`).
    pub owner:usize,
    /// The call's drawn values for the slot: the relation, then the four canonical endpoint indices.
    pub drawn:[usize;CHAIN_FIELDS],
    pub next_level:f64,
    pub held:[bool;CHAIN_FIELDS],
    /// Log probability of the drawn value alone for each offered field.
    pub offered:[Option<f64>;CHAIN_FIELDS],
    /// The slot's decision on each field at its latest earlier ordinary call: 1 kept, -1 deferred, 0 not offered.
    pub previous:[f32;CHAIN_FIELDS],
    /// Other slots of the same trajectory that already hold the drawn fact.
    pub duplicates:usize,
    /// With two or more offered fields: the circuit's log probability of their drawn values together
    /// given the held values, the other slots free (one event per slot on the draw's condition pass).
    pub joint:Option<f64>,
}

/// `exp(lp)` and `ln(1 + |lp|)` of a log probability floored at `keep_log_floor`: the floor reads as
/// about 4.48 and probabilities near 1 stay resolved.
pub fn log_probability_pair(log:f64)->[f32;2] {
    let log=log.max(keep_log_floor());
    [log.exp() as f32,log.abs().ln_1p() as f32]
}

/// One slot's scalar inputs read on the host, through their fixed transforms: the flags and the
/// drawn log probabilities (`KEEP_HOST_BEFORE`), then the counts and the joint evidence
/// (`KEEP_HOST_AFTER`, the call's next noise level first: `keep_level_column`); the marginal
/// summaries, between them in column order, are read on the device. `spans` are the drawn subject
/// and object span lengths in tokens where drawn, and `distance` the tokens between them.
pub fn keep_slot_scalars(slot:&KeepSlotInput,empty:bool,spans:[Option<usize>;2],distance:usize)
    ->([f32;KEEP_HOST_BEFORE],[f32;KEEP_HOST_AFTER]) {
    let flag=|value:bool|if value {1.0f32} else {0.0};
    let ln_1p=|count:usize|(count as f32).ln_1p();
    let mut first=[0.0f32;KEEP_HOST_BEFORE];
    for field in 0..CHAIN_FIELDS {
        first[field]=flag(slot.held[field]);
        first[CHAIN_FIELDS+field]=flag(slot.offered[field].is_some());
        first[2*CHAIN_FIELDS+field]=slot.previous[field];
        if let Some(log)=slot.offered[field] {
            let [probability,size]=log_probability_pair(f64::from(offered_log_probability(log)));
            first[KEEP_FLAGS+field]=probability;
            first[KEEP_FLAGS+CHAIN_FIELDS+field]=size;
        }
    }
    first[3*CHAIN_FIELDS]=flag(empty);
    first[KEEP_BOTH_SPANS]=flag(spans.iter().all(Option::is_some));
    let [present,probability,size,sign,together]=slot.joint.map_or([0.0;KEEP_JOINT],|joint|{
        let [probability,size]=log_probability_pair(joint);
        let together=joint-slot.offered.iter().flatten().sum::<f64>();
        let sign=if together>0.0 {1.0} else if together<0.0 {-1.0} else {0.0};
        [1.0,probability,size,sign,together.abs().ln_1p() as f32]
    });
    let second=[(-slot.next_level.log2()).ln_1p() as f32,ln_1p(slot.offered.iter().flatten().count()),ln_1p(spans[0].unwrap_or(0)),
        ln_1p(spans[1].unwrap_or(0)),ln_1p(distance),ln_1p(slot.duplicates),present,probability,size,sign,together];
    (first,second)
}

/// The mean of `h_final` `[B,T,H]` over each token range `(row, first, end)` (`end` exclusive),
/// `[spans.len(), H]`; a missing or empty range gives zeros.
pub fn pool_spans(h_final:Tensor<3>,spans:&[Option<(usize,usize,usize)>])->Tensor<2> {
    let [batch,tokens,hidden]=h_final.dims();
    let device=h_final.device();
    let rows=spans.len();
    let (mut gathered,mut segment,mut inverse)=(Vec::new(),Vec::new(),vec![0.0f32;rows]);
    for (index,span) in spans.iter().enumerate() {
        let Some(&(row,first,end))=span.as_ref().filter(|(_,first,end)|first<end) else {continue;};
        gathered.extend((first..end).map(|token|(row*tokens+token) as i32));
        segment.extend(std::iter::repeat_n(index as i32,end-first));
        inverse[index]=1.0/(end-first) as f32;
    }
    if gathered.is_empty() {return Tensor::zeros([rows,hidden],&device);}
    let count=gathered.len();
    let values=h_final.reshape([batch*tokens,hidden]).select(0,int(gathered,[count],&device));
    Tensor::<2>::zeros([rows,hidden],&device).select_assign(0,int(segment,[count],&device),values,IndexingUpdateOp::Add)
        *float(inverse,[rows,1],&device)
}

/// A drawn endpoint pair as a token range of its packed row: both endpoints index the document's
/// sorted raw byte boundaries (`FieldReference::boundaries`), the half-open byte span maps to
/// tokens by `raw_covers_to_tokens` (its zero-width rule included) and the document's offset in
/// the packed row is added. `None` where an endpoint is NONE or inactive or no token covers the span.
fn drawn_span(context:&SourcePointerContext,reference:&FieldReference,owner:usize,pair:[usize;2],
    found:&mut std::collections::BTreeMap<(usize,usize,usize,usize),Option<TokenSpan>>)->Option<(usize,TokenSpan)> {
    let (row,document)=reference.owner_document(owner)?;
    let boundaries=reference.boundaries(owner);
    let (start,end)=(*boundaries.get(pair[0])?,*boundaries.get(pair[1])?);
    let (first,last)=context.document_ranges[row][document];
    let span=(*found.entry((row,first,start,end)).or_insert_with(||{
        let covers=context.token_offsets[row][first..=last].iter().map(|token|{
            let token=token.as_ref().expect("a document token has its raw cover");
            (token.start,token.end)
        });
        raw_covers_to_tokens(covers,start,end)
    }))?;
    Some((row,TokenSpan::new(first+span.start,first+span.end)))
}

/// The keep network's inputs `[N, keep_input_width(hidden)]` for the listed slots of `step`, off
/// the graph on the step's plain device: `relations` is the runtime relation-vector tensor
/// `[labels, hidden]`, `marginals` the call's canonical field marginals.
pub fn keep_inputs(step:&TripletStep,reference:&FieldReference,relations:&Tensor<2>,marginals:&CanonicalFieldMarginals,
    slots:&[KeepSlotInput])->Result<Tensor<2>,String> {
    let [batch,queries,hidden]=step.hidden.dims();
    if relations.dims()[1]!=hidden || step.context.h_final.dims()[2]!=hidden {
        return Err("keep inputs need relation and source vectors of the hidden width".into());
    }
    let device=step.hidden.device().without_autodiff();
    let rows=slots.len();
    let owners=int(slots.iter().map(|slot|slot.owner as i32).collect(),[rows],&device);
    let states=step.hidden.clone().inner().reshape([batch*queries,hidden]).select(0,owners.clone());
    let relation=relations.clone().inner().select(0,int(slots.iter().map(|slot|slot.drawn[0] as i32).collect(),[rows],&device));
    // The drawn spans in tokens; a slot drawn EMPTY has none.
    let mut found=std::collections::BTreeMap::new();
    let spans=slots.iter().map(|slot|{
        if slot.drawn[0]==step.no_relation {return [None,None];}
        [[1,2],[3,4]].map(|pair|drawn_span(&step.context,reference,slot.owner,[slot.drawn[pair[0]],slot.drawn[pair[1]]],&mut found))
    }).collect::<Vec<_>>();
    let pooled=|side:usize|pool_spans(step.context.h_final.clone().inner(),
        &spans.iter().map(|spans|spans[side].map(|(row,span)|(row,span.start,span.end))).collect::<Vec<_>>());
    let (subject,object)=(pooled(0),pooled(1));
    let floor=keep_log_floor() as f32;
    let law=|log:&Tensor<3>|{
        let [batch,queries,support]=log.dims();
        log.clone().inner().reshape([batch*queries,support]).select(0,owners.clone())
    };
    // The marginal summaries: ln(1 + entropy), and each log probability as its pair.
    let laws=std::iter::once(&marginals.log_relation).chain(&marginals.log_endpoints).map(law).collect::<Vec<_>>();
    let entropies=Tensor::cat(laws.iter().map(|log|entropy(log.clone().unsqueeze_dim::<3>(0)).reshape([rows,1])).collect(),1);
    let largest=Tensor::cat(laws.iter().map(|log|log.clone().max_dim(1).clamp_min(floor)).collect(),1);
    let empty=laws[0].clone().narrow(1,step.no_relation,1).clamp_min(floor);
    let size=|log:Tensor<2>|(log.abs()+1.0).log();
    let marginal=Tensor::cat(vec![(entropies+1.0).log(),largest.clone().exp(),size(largest),empty.clone().exp(),size(empty)],1);
    let tokens=|span:Option<(usize,TokenSpan)>|span.map(|(_,span)|span.len());
    let (mut first,mut second)=(Vec::with_capacity(rows*KEEP_HOST_BEFORE),Vec::with_capacity(rows*KEEP_HOST_AFTER));
    for (slot,spans) in slots.iter().zip(&spans) {
        let distance=match (spans[0],spans[1]) {
            (Some((_,subject)),Some((_,object)))=>object.start.saturating_sub(subject.end).max(subject.start.saturating_sub(object.end)),
            _=>0,
        };
        let (flags,counts)=keep_slot_scalars(slot,slot.drawn[0]==step.no_relation,[tokens(spans[0]),tokens(spans[1])],distance);
        first.extend(flags);
        second.extend(counts);
    }
    // Column order: `KEEP_VECTORS`, then the scalar kinds of `KEEP_KINDS` (`keep_input_groups`).
    Ok(Tensor::cat(vec![states,relation,subject,object,float(first,[rows,KEEP_HOST_BEFORE],&device),marginal,
        float(second,[rows,KEEP_HOST_AFTER],&device)],1))
}

/// The log of the smallest positive `f32`: no positive `f32` probability lies below it.
fn keep_log_floor()->f64 {f64::from(f32::MIN_POSITIVE).ln()}

/// The log probability of an offered field's drawn value alone as the keep network reads it
/// (`KeepSlotInput::offered`): floored at `keep_log_floor` and rounded to `f32`. The keep label's
/// tie rule (H169, `KeepExamples::record`) compares the same values.
pub fn offered_log_probability(log:f64)->f32 {log.max(keep_log_floor()) as f32}

/// Binary cross-entropy of keep logits against `labels` (1 right, 0 wrong), weighted by `weights`.
/// Unknown fields have zero weight; the sets of a slot share a total weight of its number of
/// offered fields. Written as `-log_sigmoid((2 label - 1) logit)`, whose derivative at a logit of
/// zero, where every fresh network starts, is `0.5 - label` (H170).
pub fn keep_loss(logits:Tensor<2>,labels:Tensor<2>,weights:Tensor<2>)->Tensor<1> {
    let signs=labels*2.0-1.0;
    (burn::tensor::activation::log_sigmoid(logits*signs).neg()*weights).sum()
}

/// One term of `keep_loss` on the host, for diagnostics: the binary cross-entropy of a keep
/// `logit` whose label is `right`, as `max(w, 0) + ln(1 + e^-|w|)` with `w` the logit signed
/// towards the wrong label (finite for every finite logit).
pub fn keep_loss_term(logit:f64,right:bool)->f64 {
    let wrong=if right {-logit} else {logit};
    wrong.max(0.0)+(-wrong.abs()).exp().ln_1p()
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
    /// Raw soft-evidence strength per family (relation, endpoint). Each field's visibility λ
    /// multiplies the learned κ before the circuit applies and normalizes its evidence (D3).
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
    /// The document count prior's terms, learned from the H070 values (`slot_born::H070_*`): per
    /// source row (mean, log dispersion, calibration), per language, and (length mean, scale, slope).
    pub count_prior_sources:Param<Tensor<2>>,pub count_prior_languages:Param<Tensor<1>>,pub count_prior_length:Param<Tensor<1>>,
    pub count_first:Linear,pub count_second:Linear,pub count_output:Linear,
    pub count_value_in:Linear,pub count_value_out:Linear,
    pub count_gates:Param<Tensor<1>>,
    pub keep_network:KeepNetwork,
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
    /// One denoiser and circuit pass at a masked state, the same in training and extraction.
    /// Query (S1 §3.1 Eq.(3)): a revealed or supplied field reads its value embedding E_f(v); a
    /// hidden field reads (1 − λ_f) E_MASK,f + λ_f Σ_v μ_f(v) E_f(v), μ_f the state's full-support soft
    /// mask and λ_f from the entropy of the full marginal; no soft mask is pure E_MASK. Circuit:
    /// revealed and supplied fields are exact evidence; hidden fields with a soft mask carry the
    /// soft evidence m_f^{κλ_f} of the full marginal after normalisation (decision 3).
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference)
        ->Result<TripletStep,String>{
        self.step_at(plan,slots,cache,context,relations,domains,state,reference,false)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_at(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,
        detached_predictions:bool)
        ->Result<TripletStep,String>{
        let _component=dre_core::profile::component("triplet_network",||context.values.device());
        let detached=(detached_predictions&&context.values.device().is_autodiff()).then(||(self.valid(),context.without_autodiff()));
        let prediction=detached.as_ref().map(|(model,context)|(model,context));
        let outputs=self.outputs(plan,slots,cache,context,relations,domains,state,reference,prediction)?;
        let projected=cache.prepared_extraction.as_ref().map(|source|&source.tables);
        let call=if let Some((plain,plain_context))=prediction {
            plain.chain_circuit.call_with_source_and_hidden(plain_context,&outputs.heads,projected,&outputs.hidden.clone().inner())
        }else{
            self.chain_circuit.call_with_source_and_hidden(context,&outputs.heads,projected,&outputs.hidden)
        };
        Ok(TripletStep {heads:outputs.heads,call,hidden:outputs.hidden,revealed:outputs.revealed,
            soft_mask_strength:outputs.soft_mask_strength,missing_count_laws:None,own_posterior:None,
            doc_relays:cache.projected_relays.clone(),doc_offsets:cache.doc_offsets.clone(),
            context:context.clone(),no_relation:state.no_relation,
            document_legal_labels:domains.document_label_counts().to_vec()})
    }
    /// One production call plus the normalized H070 missing-count law for every document.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_count_inputs(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,
        context:&SourcePointerContext,relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,
        reference:&FieldReference,priors:&[CountPriorInput])->Result<(TripletStep,Option<ConditionPass>),String>{
        let mut step=self.step_at(plan,slots,cache,context,relations,domains,state,reference,true)?;
        let chain_docs=step.call.documents();
        let pass=if !chain_docs.is_empty() {
            let _component=dre_core::profile::component("triplet_own_posterior",||context.values.device());
            let pass=step.call.condition_pass(&state.to_chain_evidence(chain_docs));
            step.own_posterior=Some(pass.evidence_posterior());
            Some(pass)
        }else{None};
        step.missing_count_laws={let _component=dre_core::profile::component("triplet_count_laws",||context.values.device());
            Some(self.missing_count_laws(plan,context,&step,state,priors,None,cache.prepared_extraction.as_ref())?)};
        Ok((step,pass))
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
        let (log_probabilities,prior_parameters)=self.count_log_probabilities_and_prior(&inputs,&context.values.device());
        Ok(inputs.into_iter().enumerate().map(|(index,input)|{
            let support=input.support();
            MissingCountDistribution{row:input.row,document:input.document,n_hat:input.n_hat,empty_mass:input.empty_mass,filled:input.filled,
                max_slots:input.max_slots,measures:input.measures,prior_parameters:prior_parameters.clone().narrow(0,index,1).reshape([2]),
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
            if slot_indices.len()>prior.max_slots || (prior.max_slots-slot_indices.len()).checked_add(1).is_none() {
                return Err(format!("document ({},{}) already exceeds its operational slot limit",prior.row,prior.document));
            }
            if !(0.0..=1.0).contains(&prior.context.level) {return Err("diffusion level must be in [0,1]".into());}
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
            let owners=slot_indices.iter().map(|&query|prior.row*plan.slots_per_row()+query).collect::<Vec<_>>();
            let measures=state_measures(state,&owners,&slot_empty,prior.context.previous.as_ref());
            // Simplification R06 (design choice): H108 plugs the expected occupancy into the thinning
            // posterior as the survivor count. Only the opening decision reads its rounded value.
            let filled=measures.answer_expected;
            let (n_hat,filled)=n_hat_override.map_or((filled.round() as usize,filled),|n_hats|(n_hats[index],n_hats[index] as f64));
            let range=plan.document_range(prior.row,prior.document);
            meta.push((prior,slot_indices,slot_empty,n_hat,measures,filled,range,legal_labels,collision,owners));
        }
        let n_docs=meta.len();
        if n_docs==0 {return Ok(Vec::new());}
        let documents=meta.iter().map(|(prior,_,_,_,_,_,range,..)|(prior.row,prior.document,*range));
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
        for (doc_i,(prior,slot_indices,slot_empty,n_hat,measures,filled,range,legal_labels,collision,owners)) in meta.into_iter().enumerate() {
            let document=doc_pooled.clone().slice([doc_i..doc_i+1,0..COUNT_POOL_HEADS*h]);
            let slot=match (nonempty_pos[doc_i],&slot_pooled_batch) {
                (Some(k),Some(batch))=>batch.clone().slice([k..k+1,0..COUNT_POOL_HEADS*h]),
                _=>Tensor::zeros([1,COUNT_POOL_HEADS*h],&device),
            };
            let change=prior.context.previous.map_or(StateMeasures::default(),|previous|measures.minus(previous));
            let scalars=count_scalars(&measures,&change,&prior.context).to_vec();
            let observed=owners.iter().map(|&owner|state.owner_conditioning(owner)).collect::<Vec<_>>();
            let extra=count_conditioning(range.1+1-range.0,legal_labels,labels,&observed,&slot_empty,collision);
            let conditioning=crate::plan::float(extra.to_vec(),[1,COUNT_CONDITIONING_WIDTH],&device);
            output.push(CountLawInput{row:prior.row,document:prior.document,n_hat,empty_mass:measures.empty_mass,filled,max_slots:prior.max_slots,
                slots:slot_indices.len(),pooled:Tensor::cat(vec![document,slot,conditioning],1),slot_empty,measures,change,scalars,
                level:prior.context.level,key:prior.key});
        }
        Ok(output)
    }

    /// The missing-count laws of a batch of inputs, one row each: `log q(m)` for `m` on the row's
    /// legal support, then padding that carries no mass. Training
    /// and extraction compute the law here.
    pub fn count_log_probabilities(&self,inputs:&[CountLawInput],device:&Device)->Tensor<2>{
        self.count_log_probabilities_and_prior(inputs,device).0
    }

    /// `[N, 2]`: each document's total-count prior (mean μ0, dispersion k) from the learned H070
    /// terms: log μ0 = source mean + language term + slope · (ln bytes − length mean) / length scale
    /// + calibration, k = exp(log dispersion). A source or language outside the tables reads the
    /// mean of the known rows.
    pub fn document_count_prior(&self,keys:impl ExactSizeIterator<Item=DocumentCountKey>,device:&Device)->Tensor<2> {
        let batch=keys.len();
        let sources=self.count_prior_sources.val();
        let languages=self.count_prior_languages.val();
        let [source_rows,_]=sources.dims();
        let [language_rows]=languages.dims();
        let keys=keys.collect::<Vec<_>>();
        let weights=|rows:usize,pick:fn(&DocumentCountKey)->Option<usize>|float(keys.iter().flat_map(|key|(0..rows).map(move |row|
            match pick(key) {Some(at)=>f32::from(u8::from(at==row)),None=>1.0/rows as f32})).collect(),[batch,rows],device);
        let source=weights(source_rows,|key|key.source).matmul(sources);
        let language=weights(language_rows,|key|key.language).matmul(languages.reshape([language_rows,1]));
        let length=self.count_prior_length.val().reshape([1,3]);
        let log_bytes=float(keys.iter().map(|key|key.log_bytes as f32).collect(),[batch,1],device);
        let standardized=(log_bytes-length.clone().narrow(1,0,1))/length.clone().narrow(1,1,1);
        let log_mean=source.clone().narrow(1,0,1)+language+standardized*length.narrow(1,2,1)+source.clone().narrow(1,2,1);
        Tensor::cat(vec![log_mean.exp(),source.narrow(1,1,1).exp()],1)
    }

    fn count_log_probabilities_and_prior(&self,inputs:&[CountLawInput],device:&Device)->(Tensor<2>,Tensor<2>){
        if inputs.is_empty() { return (Tensor::zeros([0,0],device),Tensor::zeros([0,2],device)); }
        let (batch,width,h)=(inputs.len(),inputs.iter().map(CountLawInput::support).max().unwrap(),self.hidden);
        let pool_in=COUNT_POOL_HEADS*h;
        let pooled_width=2*pool_in;
        let mut pools=Vec::with_capacity(batch);
        let mut extra=Vec::with_capacity(batch);
        for input in inputs {
            let width=pooled_width+COUNT_CONDITIONING_WIDTH;
            assert_eq!(input.pooled.dims(),[1,width],"invalid count input shape");
            pools.push(input.pooled.clone().slice([0..1,0..pooled_width]));
            extra.push(input.pooled.clone().slice([0..1,pooled_width..width]));
        }
        let pooled=Tensor::cat(pools,0);
        let extra=Tensor::cat(extra,0);
        let document=project(&self.count_document,pooled.clone().slice([0..batch,0..pool_in]),self.mixed);
        let slot=project(&self.count_slot,pooled.slice([0..batch,pool_in..2*pool_in]),self.mixed);
        let prior=self.document_count_prior(inputs.iter().map(|input|input.key),device);
        let filled=crate::plan::float(inputs.iter().map(|input|input.filled as f32).collect::<Vec<_>>(),[batch,1],device);
        let groups=Tensor::<1,Int>::from_data(TensorData::new(COUNT_SCALAR_GROUPS.iter().map(|&group|group as i64).collect::<Vec<_>>(),[COUNT_SCALARS]),device);
        let gates=sigmoid(self.count_gates.val()).select(0,groups).reshape([1,COUNT_SCALARS]);
        let scalars=crate::plan::float(inputs.iter().flat_map(|input|input.scalars.iter().copied()).collect::<Vec<_>>(),[batch,COUNT_SCALARS],device)*gates;
        // Generous state vector scored against the learned Fourier count-value MLP (replaces R04 fixed basis).
        let first=gelu(project(&self.count_first,Tensor::cat(vec![document,slot,extra,filled.clone().log1p(),scalars],1),self.mixed));
        let second=gelu(project(&self.count_second,first,self.mixed));
        let state=project(&self.count_output,second,self.mixed);
        let fourier=crate::plan::float((0..width).flat_map(|missing|crate::pointer::position_features(missing,COUNT_VALUE_DIM)).collect::<Vec<_>>(),
            [width,COUNT_VALUE_DIM],device);
        let value_embeddings=project(&self.count_value_out,gelu(project(&self.count_value_in,fourier,self.mixed)),self.mixed);
        let residual=state.matmul(value_embeddings.transpose());
        let prior_logits=missing_count_prior_logits(&prior,filled,inputs,width,device);
        (log_softmax(prior_logits+residual,1),prior)
    }
    /// The network half of `step`: the query from the masked state and the head outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn outputs(&self,plan:&SlotPlan,slots:&SlotTensors,cache:&TripletSourceCache,context:&SourcePointerContext,
        relations:&Tensor<2>,domains:&RelationDomains,state:&MaskedState,reference:&FieldReference,
        predictions:Option<(&Self,&SourcePointerContext)>)
        ->Result<NetworkOutputs,String>{
        let (batch,queries,h)=(plan.batch(),plan.slots_per_row(),self.hidden);
        let (labels,width,classes)=(relations.dims()[0],context.none+1,context.byte_classes);
        if state.owners()!=batch*queries||relations.dims()[1]!=h||state.no_relation>=labels {
            return Err("masked state/source/inventory shape mismatch".into());
        }
        let device=context.values.device();let no_relation=state.no_relation;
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
                let present=Tensor::<1>::from_floats(mask.present.iter().flatten().map(|&present| if present { 1.0f32 } else { 0.0 }).collect::<Vec<_>>().as_slice(), &device)
                    .reshape([batch, queries, CHAIN_FIELDS]);
                let entropy=mask.entropy.clone();
                let lambda=Tensor::cat(vec![soft_mask_strength(&self.soft_mask_relation,entropy.clone().slice([0..batch,0..queries,0..1])),
                    soft_mask_strength(&self.soft_mask_endpoint,entropy.slice([0..batch,0..queries,1..5]))],2);
                Some((lambda*present*(revealed.clone().neg()+1.0)).mask_fill(closed,0.0))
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
        let entropy=mask.filter(|mask|!mask.input_closed)
            .map_or_else(||Tensor::zeros([batch,queries,CHAIN_FIELDS],&device),|mask|mask.entropy.clone());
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
    let present=crate::plan::boolean(mask.present.iter().enumerate().flat_map(|(owner,fields)|
        fields.map(|present|present&&reference.owner_slot(owner).is_some())).collect(),[batch,queries,CHAIN_FIELDS],&device);
    let active=|field:usize|{
        let at=[0..batch,0..queries,field..field+1];
        present.clone().slice(at.clone()).bool_and(revealed.clone().slice(at).equal_elem(0.0))
    };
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

/// Learned positive multiplier of the soft log evidence. Visibility controls how much of it
/// the current call receives. For finite log factors, every legal alternative remains revisable.
pub fn soft_evidence_strength(raw:Tensor<1>)->Tensor<1> {
    softplus(raw,1.0)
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
    /// Which fields have feedback rather than a pure E_MASK input.
    pub present:Arc<Vec<[bool;CHAIN_FIELDS]>>,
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
            entropy:Tensor::cat(entropies,2),present:Arc::new(context.slot_documents.iter().flat_map(|row|row.iter().map(|slot| [slot.is_some(); CHAIN_FIELDS])).collect()),input_closed:false}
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
                old.map_or([false; CHAIN_FIELDS], |old|self.present[row*old_queries+old]))).collect()),input_closed:self.input_closed}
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
            present:Arc::new(self.present.iter().zip(keep).map(|(&present,&kept)| if kept { present } else { [false; CHAIN_FIELDS] }).collect()),input_closed:self.input_closed}
    }
    /// Take `other`'s soft feedback only on the selected owner-fields.
    pub fn with_rows_of(&self,other:&SoftMask,replace:&[[bool;5]])->Self {
        let [batch,queries,labels]=self.relation.dims();let owners=batch*queries;
        assert!(replace.len()==owners&&other.present.len()==owners,"one flag set per owner of the slot set");
        let device=self.relation.device();
        let flags=|field:usize|Tensor::<1>::from_floats(replace.iter().zip(other.present.iter())
            .map(|(replace,&present)|if replace[field]&&present[field] {1.0f32} else {0.0}).collect::<Vec<_>>().as_slice(),&device).reshape([batch,queries,1]);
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
            present:Arc::new(self.present.iter().zip(other.present.iter()).zip(replace).map(|((old, new), fields)|
                std::array::from_fn(|field| old[field] || fields[field] && new[field])).collect()),input_closed:self.input_closed}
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
