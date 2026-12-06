//! Codpula Eq.(9) for intrinsic ρ and the five edge families, in S2 F.2 Eq.(27) form: each sum node
//! n with children c moves as ω′(n,c) ∝ ω(n,c)·(ω(n,c)·ρ_n + αF⁺(n,c)) / (ω(n,c)·ρ_n + αF⁻(n,c)),
//! all in log space, with T = 1/ρ_n and ρ_n the probability that a generative traversal of the
//! current circuit reaches n (`ChainCall::reach` of the all-hidden call). Each edge family counts
//! transitions from its own source states. EMPTY traverses neither endpoint arm.
//!
//! Updates add their flows Σ_d w(t_d)·F_d, reach Σ_d ρ_d, documents and target variables to a
//! pending sum; once the pending target variables reach the phase's accumulation threshold (S2
//! Table 5, `config::CIRCUIT_ACCUMULATION`) one Eq.(9) step uses the per-sequence averages
//! F_B = ΣF/D and ρ̄ = Σρ/D (S2 F.2: the batch average with example weights w(t)), so the step
//! does not grow with the number of documents. F_B of each step goes through Anemone momentum 0.9
//! with bias correction over steps (S2 A.1; Anemone §5.1), each channel separately; the step α
//! follows S2 Table 5's schedule at the update that takes the step (`circuit_step_at`). The
//! pending sums live in `CircuitMomentum`, so a stop and resume gives the same steps. Flows are
//! never clipped.
use std::path::Path;
use burn::module::{Module,Param};
use burn::prelude::*;
use burn::store::{BurnpackStore,ModuleSnapshot};
use dre_relations::chain_circuit::{CHAIN_FIELDS,ChainCircuit,ChainFlows,FlowSet};
use crate::RelationExtractor;

pub const CIRCUIT_MOMENTUM_FILE:&str="circuit_momentum.bpk";

fn any(value:Tensor<1,Bool>)->bool {
    dre_core::profile::host_readback("circuit_optimizer.validity",||value.into_scalar::<bool>())
}

fn invalid_log<const D:usize>(value:&Tensor<D>)->Tensor<1,Bool> {
    value.clone().is_nan().bool_or(value.clone().equal_elem(f32::INFINITY)).any()
}

fn invalid_flow<const D:usize>(value:&Tensor<D>)->Tensor<1,Bool> {
    value.clone().is_finite().bool_not().bool_or(value.clone().lower_elem(0.0)).any()
}

fn invalid_set(set:&FlowSet)->Tensor<1,Bool> {
    invalid_flow(&set.initial).bool_or(invalid_flow(&set.transition))
}

/// Expected edge counts must be finite and nonnegative.
fn invalid_flows(flows:&ChainFlows,reach:&FlowSet,states:usize)->Result<Tensor<1,Bool>,String> {
    let sets=[&flows.positive,&flows.negative,reach];
    if !sets.iter().all(|set|set.initial.dims()==[states]&&set.transition.dims()==[CHAIN_FIELDS,states,states]) {
        return Err("invalid chain flow shapes".into());
    }
    Ok(invalid_set(&flows.positive).bool_or(invalid_set(&flows.negative)).bool_or(invalid_set(reach)))
}

fn add_set(left:FlowSet,right:FlowSet)->FlowSet {
    FlowSet {initial:left.initial+right.initial,transition:left.transition+right.transition}
}

fn scale_set(set:FlowSet,factor:f64)->FlowSet {
    FlowSet {initial:set.initial*factor,transition:set.transition*factor}
}

/// One update's Eq.(9) input: the flows Σ_d w(t_d)·F_d of both channels, the reach Σ_d ρ_d and
/// the numbers of documents and target variables they come from.
pub struct UpdateFlows {pub flows:ChainFlows,pub reach:FlowSet,pub documents:usize,pub targets:usize}

impl UpdateFlows {
    /// `normalised` are the loss backward's flows, which carry the update's 1/Σ_d n_d.
    pub fn new(normalised:ChainFlows,normaliser:f64,reach:FlowSet,documents:usize,targets:usize)->Self {
        let flows=ChainFlows {positive:scale_set(normalised.positive,normaliser),negative:scale_set(normalised.negative,normaliser)};
        Self {flows,reach,documents,targets}
    }
}

/// Flows, reach and counts add without a further average.
fn add_flows(total:&mut Option<UpdateFlows>,next:UpdateFlows) {
    *total=Some(match total.take() {
        Some(previous)=>UpdateFlows {
            flows:ChainFlows {positive:add_set(previous.flows.positive,next.flows.positive),
                negative:add_set(previous.flows.negative,next.flows.negative)},
            reach:add_set(previous.reach,next.reach),documents:previous.documents+next.documents,
            targets:previous.targets+next.targets},
        None=>next,
    });
}

/// Check each draw's flows and their microbatch sum in one download. Invalid draws must
/// still be detected when adding them would hide the error.
pub(super) fn sum_microbatch_flows(
    draws:impl IntoIterator<Item=UpdateFlows>,states:usize,
)->Result<Option<UpdateFlows>,String> {
    let mut total=None;
    let mut invalid:Option<Tensor<1,Bool>>=None;
    let mut summed=false;
    for next in draws {
        let next_invalid=invalid_flows(&next.flows,&next.reach,states)?;
        invalid=Some(match invalid {Some(previous)=>previous.bool_or(next_invalid),None=>next_invalid});
        summed|=total.is_some();
        add_flows(&mut total,next);
    }
    if let (Some(mut invalid),Some(total))=(invalid,total.as_ref()) {
        if summed {
            invalid=invalid.bool_or(invalid_flows(&total.flows,&total.reach,states)?);
        }
        if any(invalid) {return Err("non-finite or negative chain flow".into());}
    }
    Ok(total)
}

/// Merge one microbatch already checked by `sum_microbatch_flows`.
pub(super) fn merge_validated_flows(total:&mut Option<UpdateFlows>,next:UpdateFlows) {
    add_flows(total,next);
}

fn logadd<const D:usize>(left:Tensor<D>,right:Tensor<D>)->Tensor<D> {
    let maximum=left.clone().max_pair(right.clone());
    let zero=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let difference=(left-right).abs().mask_fill(zero,f32::INFINITY);
    maximum+difference.neg().exp().log1p()
}

fn logsum(value:Tensor<2>,dim:usize)->Tensor<2> {
    let maximum=value.clone().max_dim(dim);
    let maximum=maximum.clone().mask_fill(maximum.equal_elem(f32::NEG_INFINITY),0.0);
    (value-maximum.clone()).exp().sum_dim(dim).log()+maximum
}

/// The least log weight an updated child of positive weight keeps: ln 2⁻¹⁴⁹ ≈ −103.28, the log of the
/// smallest positive f32. S2 F.2 has no floor: by Prop. 3.1 (i) ω′ > 0 for every finite step, so in
/// exact arithmetic a child is never deleted. With F⁺ = 0 < F⁻ at a small reach the rule gives
/// ω′ ≈ ω²ρ/(αF⁻): the log weight about doubles each step, and in f32 it runs to −∞ (an exact zero,
/// a deleted edge, or an infinite stop logit) after about 122 steps in a row. Below ln 2⁻¹⁴⁹ the
/// weight is 0 in f32 wherever it is exponentiated, so it can only matter through log-space sums;
/// the floor keeps such a child at the least weight f32 holds, positive as Prop. 3.1 (i) requires.
/// A child already below the floor is not raised (its own log weight is its floor), and a child of
/// zero weight (−∞, structurally absent) stays absent.
fn least_log_weight()->f32 {f64::from(f32::from_bits(1)).ln() as f32}

/// One Eq.(27) step on normalised log rows `[n,c]` with log flows and log reach ρ_n `[n,1]`.
///
/// ω′ ∝ ω·r with r = (ωρ + αF⁺)/(ωρ + αF⁻). As S2 F.2 states, "Rows with zero batch flow are left
/// unchanged; unreachable nodes are also left unchanged": a row whose reach is 0 in f32 (every way in
/// below about e^-103) keeps its weights bit for bit, even where the momentum or a document's evidence
/// gives it flow. Updated children keep at least `least_log_weight`, or their own log weight below it.
fn update_rows(weights:Tensor<2>,positive:Tensor<2>,negative:Tensor<2>,reach:Tensor<2>,alpha:f64)->Tensor<2> {
    if alpha==0.0{return weights;}
    let dims=weights.dims();
    let no_weight=weights.clone().equal_elem(f32::NEG_INFINITY);
    let has_flow=positive.clone().equal_elem(f32::NEG_INFINITY).bool_not()
        .bool_or(negative.clone().equal_elem(f32::NEG_INFINITY).bool_not());
    let unreachable=reach.clone().equal_elem(f32::NEG_INFINITY);
    // log(ωρ + αF), never exponentiating ω, ρ or the flows themselves; on reached rows ωρ > 0 wherever
    // ω > 0, so both logs are finite there, and log(ωρ) = −∞ only at ω = 0, whose child keeps its zero.
    let base=weights.clone()+reach.expand(dims);
    let numerator=logadd(base.clone(),positive+alpha.ln());
    let denominator=logadd(base,negative+alpha.ln());
    let proposal=weights.clone()+(numerator-denominator).mask_fill(no_weight,0.0);
    let normalized=proposal.clone()-logsum(proposal,1);
    let floored=normalized.max_pair(weights.clone().clamp_max(least_log_weight()));
    let unchanged=has_flow.any_dim(1).bool_not().bool_or(unreachable).expand(dims);
    floored.mask_where(unchanged,weights)
}

/// Eq.(27) on log weights `[n,c]`, linear flows `[n,c]` and linear reach ρ_n `[n,1]`.
fn update_family(weights:Tensor<2>,positive:Tensor<2>,negative:Tensor<2>,reach:Tensor<2>,alpha:f64)->Tensor<2> {
    update_rows(weights,positive.log(),negative.log(),reach.log(),alpha)
}

/// Anemone momentum buffers of the two flow channels and reach ρ_n (WP-2.5: synchronized EMA so
/// ρ_n stays in phase with positive/negative flows) plus the number of Eq.(9) steps folded in,
/// with the pending sums of the updates since the last step; saved with every bundle
/// (`CIRCUIT_MOMENTUM_FILE`), zero for a converted model.
#[derive(Module,Debug)]
pub struct CircuitMomentum {
    pub positive:FlowBuffers<3>,pub negative:FlowBuffers<3>,pub reach:FlowBuffers<2>,
    /// `[1]` Eq.(9) steps folded in, T.
    pub steps:Param<Tensor<1>>,
    pub pending:PendingFlows,
}
/// Flows Σ_d w(t_d)·F_d, reach Σ_d ρ_d and `[2]` counts (documents, target variables) of the
/// updates since the last Eq.(9) step.
#[derive(Module,Debug)]
pub struct PendingFlows {
    pub positive:FlowBuffers<3>,pub negative:FlowBuffers<3>,pub reach:FlowBuffers<2>,pub counts:Param<Tensor<1>>,
}
#[derive(Module,Debug)]
pub struct FlowBuffers<const D:usize> {
    pub initial:Param<Tensor<1>>,pub transition:Param<Tensor<D>>,
}
fn constant<const D:usize>(value:Tensor<D>)->Param<Tensor<D>> {Param::from_tensor(value).set_require_grad(false)}
impl<const D:usize> FlowBuffers<D> {
    fn zeros(states:usize,shape:[usize;D],device:&Device)->Self {
        Self {initial:constant(Tensor::zeros([states],device)),transition:constant(Tensor::zeros(shape,device))}
    }
    /// F_m ← β F_m + (1 − β) F.
    fn folded(&self,(initial,transition):(Tensor<1>,Tensor<D>),beta:f64)->Self {
        Self {initial:constant(self.initial.val()*beta+initial.inner_value()*(1.0-beta)),
            transition:constant(self.transition.val()*beta+transition.inner_value()*(1.0-beta))}
    }
    fn added(&self,initial:Tensor<1>,transition:Tensor<D>)->Self {
        Self {initial:constant(self.initial.val()+initial.inner_value()),
            transition:constant(self.transition.val()+transition.inner_value())}
    }
    /// The buffers divided by `divisor`.
    fn divided(&self,divisor:f64)->(Tensor<1>,Tensor<D>) {
        (self.initial.val()/divisor,self.transition.val()/divisor)
    }
}
fn flow_set((initial,transition):(Tensor<1>,Tensor<3>))->FlowSet { FlowSet {initial,transition} }

/// Source state occupancy for each intrinsic transition family.
#[derive(Clone,Debug)]
pub struct CircuitReach { pub initial:Tensor<1>, pub transition:Tensor<2> }

impl CircuitReach {
    fn from_flows(flows:&FlowSet)->Self {
        let [edges,states,_]=flows.transition.dims();
        Self {initial:flows.initial.clone(),transition:flows.transition.clone().sum_dim(2).reshape([edges,states])}
    }
}

impl PendingFlows {
    fn zeros(states:usize,device:&Device)->Self {
        let pairs=[CHAIN_FIELDS,states,states];
        Self {positive:FlowBuffers::zeros(states,pairs,device),negative:FlowBuffers::zeros(states,pairs,device),
            reach:FlowBuffers::zeros(states,[CHAIN_FIELDS,states],device),counts:constant(Tensor::zeros([2],device))}
    }
}
/// Flow tensors and the buffers live on the plain (non-autodiff) device.
trait InnerValue {fn inner_value(self)->Self;}
impl<const D:usize> InnerValue for Tensor<D> {
    fn inner_value(self)->Self {if self.is_autodiff() {self.inner()} else {self}}
}
/// One Eq.(9) step's input: the bias-corrected momentum flows and the per-sequence reach ρ̄.
pub struct CircuitStep {pub flows:ChainFlows,pub reach:CircuitReach}
/// What one update did: its target variables, the pending target variables with it, and the
/// step they took once they reached the threshold.
pub struct Accumulation {
    pub targets:usize,pub pending_targets:usize,pub completed_steps:u64,pub step:Option<CircuitStep>,
}
impl CircuitMomentum {
    pub fn zeros(states:usize,device:&Device)->Self {
        let pairs=[CHAIN_FIELDS,states,states];
        Self {positive:FlowBuffers::zeros(states,pairs,device),negative:FlowBuffers::zeros(states,pairs,device),
            reach:FlowBuffers::zeros(states,[CHAIN_FIELDS,states],device),
            steps:constant(Tensor::zeros([1],device)),pending:PendingFlows::zeros(states,device)}
    }
    pub fn steps(&self)->u64 {
        dre_core::profile::host_readback("circuit_momentum.steps",||self.steps.val().into_scalar::<f32>()) as u64
    }
    /// Zero momentum, T = 0 and nothing pending, on the same device.
    pub fn cleared(&self)->Self {Self::zeros(self.positive.initial.dims()[0],&self.steps.val().device())}
    /// Adds one update to the pending sums. Once they hold `threshold` target variables, F_B and
    /// ρ̄ are their per-sequence averages, F_B is folded into the momentum and the pending sums
    /// are cleared.
    pub fn accumulate(&self,update:&UpdateFlows,threshold:usize)->(Self,Accumulation) {
        let device=self.steps.val().device();
        let states=self.positive.initial.dims()[0];
        let counts=self.pending.counts.val()+Tensor::<1>::from_floats([update.documents as f32,update.targets as f32],&device);
        let steps=self.steps.val();
        let next_steps=steps.clone()+1.0;
        let host=dre_core::profile::host_readback("circuit_momentum.counts",||{
            Tensor::cat(vec![counts.clone(),steps,next_steps.clone()],0).into_data().to_vec::<f32>()
                .expect("f32 circuit counts")
        });
        let (documents,pending_targets)=(f64::from(host[0]),host[1] as usize);
        let completed_steps=host[2] as u64;
        let positive=self.pending.positive.added(update.flows.positive.initial.clone(),update.flows.positive.transition.clone());
        let negative=self.pending.negative.added(update.flows.negative.initial.clone(),update.flows.negative.transition.clone());
        let reach=CircuitReach::from_flows(&update.reach);
        let reach=self.pending.reach.added(reach.initial,reach.transition);
        if pending_targets<threshold {
            let pending=PendingFlows {positive,negative,reach,counts:constant(counts)};
            let next=Self {positive:self.positive.clone(),negative:self.negative.clone(),reach:self.reach.clone(),
                steps:self.steps.clone(),pending};
            return (next,Accumulation {targets:update.targets,pending_targets,completed_steps,step:None});
        }
        let beta=crate::config::CIRCUIT_FLOW_MOMENTUM;
        let folded_positive=self.positive.folded(positive.divided(documents),beta);
        let folded_negative=self.negative.folded(negative.divided(documents),beta);
        let folded_reach=self.reach.folded(reach.divided(documents),beta);
        let scale=1.0-beta.powi((completed_steps+1) as i32);
        let (initial,transition)=folded_reach.divided(scale);
        let step=CircuitStep {flows:ChainFlows {positive:flow_set(folded_positive.divided(scale)),negative:flow_set(folded_negative.divided(scale))},
            reach:CircuitReach {initial,transition}};
        let next=Self {positive:folded_positive,negative:folded_negative,reach:folded_reach,
            steps:constant(next_steps),
            pending:PendingFlows::zeros(states,&device)};
        (next,Accumulation {targets:update.targets,pending_targets,completed_steps:host[3] as u64,step:Some(step)})
    }
    pub fn save(&self,directory:&Path)->Result<(),String> {
        let mut store=BurnpackStore::from_file(directory.join(CIRCUIT_MOMENTUM_FILE)).overwrite(true);
        self.save_into(&mut store).map_err(|error|format!("circuit momentum save: {error:?}"))
    }
    pub fn load(directory:&Path,states:usize,device:&Device)->Result<Self,String> {
        let mut momentum=Self::zeros(states,device);
        let mut store=BurnpackStore::from_file(directory.join(CIRCUIT_MOMENTUM_FILE));
        let result=momentum.load_from(&mut store).map_err(|error|format!("circuit momentum load: {error:?}"))?;
        if !result.errors.is_empty()||!result.missing.is_empty()||!result.unused.is_empty()||!result.skipped.is_empty() {
            return Err(format!("circuit momentum load: {result}"));
        }
        Ok(momentum)
    }
}

/// Prepared entirely against pre-update weights; preparing never mutates the model. Applying
/// after the neural step installs these validated tensors once.
#[derive(Debug)]
pub struct CircuitUpdate {
    initial:Tensor<1>,transition:Tensor<3>,
}

fn replace<const D:usize>(parameter:Param<Tensor<D>>,value:Tensor<D>)->Param<Tensor<D>> {
    let id=parameter.id;
    parameter.map(|old|{
        let mut value=if old.is_autodiff(){Tensor::from_inner(value)}else{value};
        if let Some(strategy)=old.gradient_checkpointing_strategy(){value=value.with_gradient_checkpointing_strategy(strategy);}
        value=value.set_require_grad(old.is_require_grad());
        if old.is_distributed(){value=value.set_distributed(id);}
        value
    })
}

impl CircuitUpdate {
    pub fn apply(self,mut model:RelationExtractor)->RelationExtractor {
        self.apply_to_circuit(&mut model.denoiser.chain_circuit);
        model
    }
    pub fn apply_to_circuit(self,circuit:&mut ChainCircuit) {
        circuit.initial=replace(circuit.initial.clone(),self.initial);
        circuit.transition=replace(circuit.transition.clone(),self.transition);
    }
}

/// One Eq.(27) step of ρ and W with bias-corrected momentum flows and reach ρ̄.
pub fn prepare_circuit_update(circuit:&ChainCircuit,step:&CircuitStep,alpha:f64)->Result<CircuitUpdate,String> {
    if !alpha.is_finite()||alpha<0.0{return Err("invalid Eq.(9) step".into());}
    let states=circuit.states();
    let pairs_shape=[CHAIN_FIELDS,states,states];
    for flows in [&step.flows.positive,&step.flows.negative] {
        if flows.initial.dims()!=[states] || flows.transition.dims()!=pairs_shape {
            return Err("invalid chain flow shapes".into());
        }
    }
    if step.reach.initial.dims()!=[states] || step.reach.transition.dims()!=[CHAIN_FIELDS,states] {
        return Err("invalid chain reach shapes".into());
    }
    let flow_error=invalid_set(&step.flows.positive).bool_or(invalid_set(&step.flows.negative))
        .bool_or(invalid_flow(&step.reach.initial)).bool_or(invalid_flow(&step.reach.transition));
    let initial=circuit.initial.val().inner_value();let transition=circuit.transition.val().inner_value();
    let weight_error=invalid_log(&initial).bool_or(invalid_log(&transition));
    let errors=dre_core::profile::host_readback("circuit_optimizer.inputs",||{
        Tensor::cat(vec![flow_error,weight_error],0).into_data().try_to_vec_as::<bool>()
            .expect("circuit input validity")
    });
    if errors[0] {return Err("non-finite or negative chain flow".into());}
    if errors[1] {
        return Err("non-finite intrinsic chain weights".into());
    }
    let (p,n,r)=(&step.flows.positive,&step.flows.negative,&step.reach);
    let row=|value:Tensor<1>|{let width=value.dims()[0];value.inner_value().reshape([1,width])};
    let initial=update_family(initial.reshape([1,states]),row(p.initial.clone()),row(n.initial.clone()),
        r.initial.clone().inner_value().sum().reshape([1,1]),alpha);
    let rows=|weights:Tensor<3>|weights.inner_value().reshape([CHAIN_FIELDS*states,states]);
    let transition=update_family(rows(transition),rows(p.transition.clone()),rows(n.transition.clone()),
        r.transition.clone().inner_value().reshape([CHAIN_FIELDS*states,1]),alpha).reshape(pairs_shape);
    if alpha!=0.0&&any(invalid_log(&initial).bool_or(invalid_log(&transition))) {
        return Err("non-finite chain Eq.(9) update".into());
    }
    Ok(CircuitUpdate {initial:initial.reshape([states]),transition})
}

#[cfg(test)]
mod tests {
    use super::*;
    const ALPHA:f64=0.2;
    fn tensor<const D:usize>(values:&[f32],shape:[usize;D])->Tensor<D>{
        Tensor::from_data(TensorData::new(values.to_vec(),shape),&Device::ndarray())
    }
    fn host<const D:usize>(value:Tensor<D>)->Vec<f32>{value.into_data().to_vec::<f32>().unwrap()}
    fn flow(values:&[f32])->Tensor<2>{tensor(&values.iter().map(|&x|if x==0.0{f32::NEG_INFINITY}else{x.ln()}).collect::<Vec<_>>(),[1,values.len()])}
    fn close(actual:&[f32],expected:&[f64],tolerance:f64){for (&a,&e) in actual.iter().zip(expected){assert!((a as f64-e).abs()<tolerance,"{a} != {e}");}}
    fn set(states:usize,scale:f32)->FlowSet {
        let values=|n:usize,offset:usize|tensor(&(0..n).map(|i|scale*(1.0+((i+offset)%5) as f32)).collect::<Vec<_>>(),[n]);
        FlowSet {initial:values(states,0),transition:values(CHAIN_FIELDS*states*states,1).reshape([CHAIN_FIELDS,states,states])}
    }

    fn update(positive:f32,negative:f32,documents:usize,targets:usize)->UpdateFlows {
        UpdateFlows {flows:ChainFlows {positive:set(2,positive),negative:set(2,negative)},reach:set(2,2.5*documents as f32),documents,targets}
    }
    fn bits(set:&FlowSet)->Vec<u32> {
        host(set.initial.clone()).into_iter().chain(host(set.transition.clone())).map(f32::to_bits).collect()
    }

    /// S2 F.2 Eq.(27): ω′ ∝ ω(ωρ + αF⁺)/(ωρ + αF⁻) with T = 1/ρ, ρ the row sum of the reach.
    #[test]
    fn eq27_matches_the_hand_formula_with_t_one_over_reach_cpu(){
        let weights=[0.2f64,0.3,0.5];let plus=[0.7,0.1,0.2];let minus=[0.1,0.8,0.4];let reach=[0.25,0.5,0.75];
        let rho:f64=reach.iter().sum();
        let expected:Vec<_>=(0..3).map(|i|weights[i]*(weights[i]*rho+ALPHA*plus[i])/(weights[i]*rho+ALPHA*minus[i])).collect();
        let sum:f64=expected.iter().sum();
        let actual=update_family(tensor(&weights.map(|w|w.ln() as f32),[1,3]),tensor(&plus.map(|x|x as f32),[1,3]),
            tensor(&minus.map(|x|x as f32),[1,3]),tensor(&[rho as f32],[1,1]),ALPHA);
        close(&host(actual),&expected.iter().map(|w|(w/sum).ln()).collect::<Vec<_>>(),2e-6);
    }

    #[test]
    fn alpha_zero_and_zero_flow_are_bit_exact_noops_cpu(){
        let values=[-1000.0f32,-0.0];let weights=tensor(&values,[1,2]);let zero=flow(&[0.0,0.0]);
        for (alpha,plus,minus) in [(0.0,flow(&[1.0,2.0]),flow(&[2.0,1.0])),(ALPHA,zero.clone(),zero)] {
            let actual=host(update_rows(weights.clone(),plus,minus,tensor(&[0.0],[1,1]),alpha));
            assert_eq!(actual.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),values.map(f32::to_bits));
        }
    }

    #[test]
    fn unreachable_rows_without_flow_and_zero_weights_stay_exact_cpu(){
        let values=[-0.0f32,-1000.0];let weights=tensor(&values,[1,2]);let reach=tensor(&[f32::NEG_INFINITY],[1,1]);
        let unchanged=update_rows(weights,flow(&[0.0,0.0]),flow(&[0.0,0.0]),reach,ALPHA);
        assert_eq!(host(unchanged).iter().map(|x|x.to_bits()).collect::<Vec<_>>(),values.map(f32::to_bits));
        let zero=update_rows(tensor(&[0.0,f32::NEG_INFINITY],[1,2]),flow(&[0.5,0.2]),flow(&[0.4,0.1]),tensor(&[0.0],[1,1]),ALPHA);
        assert_eq!(host(zero),vec![0.0,f32::NEG_INFINITY]);
    }

    /// The rule's log weights in f64 at reach ρ, normalised.
    fn rule(weights:&[f64],plus:&[f64],minus:&[f64],rho:f64)->Vec<f64> {
        let w:Vec<f64>=(0..weights.len()).map(|i|weights[i].ln()+(weights[i]*rho+ALPHA*plus[i]).ln()-(weights[i]*rho+ALPHA*minus[i]).ln()).collect();
        let top=w.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        let total=top+w.iter().map(|x|(x-top).exp()).sum::<f64>().ln();
        w.into_iter().map(|x|x-total).collect()
    }

    /// S2 F.2: "unreachable nodes are also left unchanged". Transition rows whose
    /// reach is 0 in f32 keep their weights bit for bit, whatever their flows.
    #[test]
    fn eq27_leaves_an_unreachable_row_unchanged_cpu(){
        let unreachable=tensor(&[f32::NEG_INFINITY],[1,1]);
        let transition=tensor(&[0.2f32.ln(),0.3f32.ln(),0.5f32.ln()],[1,3]);
        let binary=tensor(&[0.3f32.ln(),0.7f32.ln()],[1,2]);
        for (weights,plus,minus) in [(transition,flow(&[0.5,0.0,0.0]),flow(&[0.0,0.3,0.0])),(binary,flow(&[0.0,0.4]),flow(&[0.6,0.2]))] {
            let actual=update_rows(weights.clone(),plus,minus,unreachable.clone(),ALPHA);
            assert_eq!(host(actual).iter().map(|x|x.to_bits()).collect::<Vec<_>>(),host(weights).iter().map(|x|x.to_bits()).collect::<Vec<_>>());
        }
    }

    /// 200 Eq.(27) steps in a row at a small reach with F⁺ = 0 < F⁻ for one child of a transition row:
    /// the first step is the rule's value; the child's log weight, which about doubles each step and
    /// would reach −∞ near the 122nd, stays at ln 2⁻¹⁴⁹; a child already below that keeps its own
    /// weight; a structurally absent child stays absent; the row stays normalised.
    #[test]
    fn two_hundred_steps_of_one_flow_sign_keep_a_transition_child_positive_cpu(){
        let rho=1e-6f64;let reach=tensor(&[rho.ln() as f32],[1,1]);
        let (plus,minus)=([0.5f64,0.0,0.0,0.0],[0.0f64,0.3,0.1,0.0]);
        let (flow_plus,flow_minus)=(flow(&plus.map(|x|x as f32)),flow(&minus.map(|x|x as f32)));
        let mut weights=tensor(&[0.4f32.ln(),0.6f32.ln(),-500.0,f32::NEG_INFINITY],[1,4]);
        for step in 0..200 {
            weights=update_rows(weights,flow_plus.clone(),flow_minus.clone(),reach.clone(),ALPHA);
            let w=host(weights.clone());
            if step==0 {close(&w[..2],&rule(&[0.4,0.6],&plus[..2],&minus[..2],rho),1e-3);}
            assert!(w[..3].iter().all(|x|x.is_finite())&&w[3]==f32::NEG_INFINITY,"step {step}: {w:?}");
            close(&[w[..3].iter().map(|x|x.exp()).sum::<f32>()],&[1.0],1e-6);
        }
        let w=host(weights);
        assert_eq!((w[1],w[2]),(least_log_weight(),-500.0));
    }

    /// T12 (Eq.(9) part): at T = 0 the bias-corrected momentum flow is the step's own flow; at
    /// T = 1 it is the (1 − β)-weighted mean, corrected by 1 − β². T counts Eq.(9) steps.
    #[test]
    fn momentum_bias_correction_starts_at_the_flow_itself_cpu(){
        let device=Device::ndarray();let momentum=CircuitMomentum::zeros(2,&device);
        let first=update(1.0,2.0,1,1);
        let (momentum,taken)=momentum.accumulate(&first,1);
        let corrected=taken.step.expect("a step at the threshold").flows;
        close(&host(corrected.positive.transition.clone()),&host(first.flows.positive.transition.clone()).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-6);
        close(&host(corrected.negative.initial.clone()),&host(first.flows.negative.initial.clone()).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-6);
        let second=update(3.0,1.0,1,1);
        let (momentum,taken)=momentum.accumulate(&second,1);
        assert_eq!(momentum.steps(),2);
        let beta=crate::config::CIRCUIT_FLOW_MOMENTUM;
        let expected:Vec<f64>=host(first.flows.positive.initial.clone()).iter().zip(host(second.flows.positive.initial.clone()))
            .map(|(&a,b)|(beta*(1.0-beta)*a as f64+(1.0-beta)*b as f64)/(1.0-beta*beta)).collect();
        let taken_step=taken.step.expect("a step");
        close(&host(taken_step.flows.positive.initial),&expected,1e-5);
        let expected_reach:Vec<f64>=host(first.reach.initial.clone()).iter().zip(host(second.reach.initial.clone()))
            .map(|(&a,b)|(beta*(1.0-beta)*a as f64+(1.0-beta)*b as f64)/(1.0-beta*beta)).collect();
        close(&host(taken_step.reach.initial),&expected_reach,1e-5);
    }

    /// S2 Table 5's accumulation: no step below the threshold, one step at it on the per-sequence
    /// averages ΣF/D and Σρ/D, the pending sums cleared; a save and load between the two updates
    /// gives the same step bit for bit.
    #[test]
    fn accumulation_steps_at_the_threshold_and_survives_a_stop_and_resume_cpu(){
        use dre_core::profile::host_readback_counts;
        let device=Device::ndarray();
        let (first,second)=(update(1.0,2.0,2,6),update(3.0,1.0,3,5));
        let before=host_readback_counts();
        let (held,taken)=CircuitMomentum::zeros(2,&device).accumulate(&first,10);
        assert_eq!(host_readback_counts().since(before).calls,1);
        assert!(taken.step.is_none());assert_eq!((taken.targets,taken.pending_targets,held.steps()),(6,6,0));
        assert_eq!(taken.completed_steps,held.steps());
        let before=host_readback_counts();
        let (after,taken)=held.accumulate(&second,10);
        assert_eq!(host_readback_counts().since(before).calls,1);
        assert_eq!((taken.targets,taken.pending_targets,after.steps()),(5,11,1));
        assert_eq!(taken.completed_steps,after.steps());
        let step=taken.step.expect("a step at the threshold");
        let average=|a:Tensor<1>,b:Tensor<1>|host(a+b).iter().map(|&x|f64::from(x)/5.0).collect::<Vec<_>>();
        close(&host(step.flows.positive.initial.clone()),&average(first.flows.positive.initial.clone(),second.flows.positive.initial.clone()),1e-6);
        close(&host(step.flows.negative.initial.clone()),&average(first.flows.negative.initial.clone(),second.flows.negative.initial.clone()),1e-6);
        close(&host(step.reach.initial.clone()),&average(first.reach.initial.clone(),second.reach.initial.clone()),1e-6);
        assert_eq!(host(after.pending.counts.val()),vec![0.0,0.0]);
        assert!(host(after.pending.reach.transition.val()).iter().all(|&x|x==0.0));
        let directory=std::env::temp_dir().join(format!("dre-circuit-momentum-{}",std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        held.save(&directory).unwrap();
        let resumed=CircuitMomentum::load(&directory,2,&device).unwrap();
        std::fs::remove_dir_all(&directory).unwrap();
        let (resumed_after,resumed_taken)=resumed.accumulate(&second,10);
        assert_eq!(resumed_taken.completed_steps,resumed_after.steps());
        let resumed_step=resumed_taken.step.expect("the same step after a resume");
        for (a,b) in [(&step.flows.positive,&resumed_step.flows.positive),(&step.flows.negative,&resumed_step.flows.negative)] {
            assert_eq!(bits(a),bits(b));
        }
        assert_eq!(host(step.reach.initial).into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            host(resumed_step.reach.initial).into_iter().map(f32::to_bits).collect::<Vec<_>>());
        assert_eq!(host(step.reach.transition).into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            host(resumed_step.reach.transition).into_iter().map(f32::to_bits).collect::<Vec<_>>());
        assert_eq!(resumed_after.steps(),1);
    }

    #[test]
    fn flow_readback_checks_each_contribution_and_sum_cpu(){
        use dre_core::profile::host_readback_counts;
        let error="non-finite or negative chain flow";
        let before=host_readback_counts();
        let sum=sum_microbatch_flows([update(1.0,2.0,2,6),update(3.0,1.0,3,5)],2).unwrap().unwrap();
        assert_eq!(host_readback_counts().since(before).calls,1);
        assert_eq!((sum.documents,sum.targets,host(sum.flows.positive.initial)),(5,11,vec![4.0,8.0]));
        assert_eq!(sum_microbatch_flows([update(-1.0,2.0,2,6),update(3.0,1.0,3,5)],2)
            .err().as_deref(),Some(error));
        let large=||{
            let mut value=update(1.0,1.0,1,1);
            value.flows.positive.initial=tensor(&[f32::MAX;2],[2]);
            value
        };
        assert!(sum_microbatch_flows([large()],2).is_ok());
        assert_eq!(sum_microbatch_flows([large(),large()],2).err().as_deref(),Some(error));
    }

    #[test]
    fn chain_update_checks_flows_and_weights_before_step_cpu(){
        use dre_core::profile::host_readback_counts;
        let device=Device::ndarray();
        let mut circuit=dre_relations::chain_circuit::ChainCircuitConfig::new(2).with_states(2).with_gate_groups(2).init(&device);
        let make_step=|positive|{
            let value=update(positive,1.0,1,1);
            CircuitStep {flows:value.flows,reach:CircuitReach::from_flows(&value.reach)}
        };
        let before=host_readback_counts();
        assert!(prepare_circuit_update(&circuit,&make_step(1.0),ALPHA).is_ok());
        assert_eq!(host_readback_counts().since(before).calls,2);
        circuit.initial=constant(tensor(&[f32::NAN,0.0],[2]));
        assert_eq!(prepare_circuit_update(&circuit,&make_step(-1.0),ALPHA).err().as_deref(),
            Some("non-finite or negative chain flow"));
        assert_eq!(prepare_circuit_update(&circuit,&make_step(1.0),ALPHA).err().as_deref(),
            Some("non-finite intrinsic chain weights"));
    }

    /// At the change from circuit-first to joint the pending flows, the momentum and T are dropped;
    /// the same phase again changes nothing.
    #[test]
    fn a_phase_change_drops_pending_flows_momentum_and_steps_cpu(){
        use crate::config::{TrainConfig,TrainingPhase};
        let device=Device::ndarray();
        let (stepped,_)=CircuitMomentum::zeros(2,&device).accumulate(&update(1.0,2.0,2,6),5);
        let (mut momentum,taken)=stepped.accumulate(&update(3.0,1.0,1,3),10);
        assert_eq!((momentum.steps(),taken.pending_targets),(1,3));
        let mut train=TrainConfig::new();
        assert!(crate::train::production_loop::enter_phase(&mut train,&mut momentum,TrainingPhase::CircuitFirst,40).is_none());
        assert_eq!(momentum.steps(),1);
        let record=crate::train::production_loop::enter_phase(&mut train,&mut momentum,TrainingPhase::Joint,40).expect("a phase change");
        assert_eq!((record["dropped_circuit_steps"].as_u64(),train.phase,train.optimizer.schedule_start),(Some(1),TrainingPhase::Joint,40));
        assert_eq!(momentum.steps(),0);
        assert_eq!(host(momentum.pending.counts.val()),vec![0.0,0.0]);
        assert!(host(momentum.positive.transition.val()).iter().all(|&x|x==0.0));
    }

    /// Rows stay normalised (Prop. 3.1 (i)); scaling the documents scales both ΣF and Σρ, so the
    /// per-sequence step is unchanged.
    #[test]
    fn chain_step_keeps_rows_normalised_and_does_not_grow_with_documents_cpu(){
        let device=Device::ndarray();
        let circuit=dre_relations::chain_circuit::ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(&device);
        let step=|documents:usize|{
            let scale=documents as f32;
            let update=UpdateFlows {flows:ChainFlows {positive:set(4,scale),negative:set(4,1.5*scale)},reach:set(4,2.0*scale),
                documents,targets:documents};
            let (_,taken)=CircuitMomentum::zeros(4,&device).accumulate(&update,1);
            prepare_circuit_update(&circuit,&taken.step.expect("a step"),ALPHA).unwrap()
        };
        let (one,many)=(step(1),step(1440));
        for row in host(one.transition.clone().exp()).chunks(4) {close(&[row.iter().sum()],&[1.0],1e-5);}
        close(&[host(one.initial.clone().exp()).iter().sum()],&[1.0],1e-5);
        close(&host(many.transition),&host(one.transition).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-5);
        close(&host(many.initial),&host(one.initial).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-5);
    }

    #[test]
    fn replacement_keeps_parameter_identity_and_autodiff_context_cpu(){
        let device=Device::ndarray().autodiff();
        let old=Param::from_tensor(Tensor::from_floats([0.0,-1000.0],&device));
        let id=old.id;let strategy=old.val().gradient_checkpointing_strategy();
        let updated=replace(old,tensor(&[-1000.0,0.0],[2]));
        assert_eq!(updated.id,id);assert!(updated.val().is_require_grad());
        assert_eq!(updated.val().gradient_checkpointing_strategy(),strategy);
        assert_eq!(host(updated.val()),vec![-1000.0,0.0]);
    }

    #[test]
    fn wave5a_intrinsic_edge_updates_are_independent_and_row_stochastic_cpu() {
        const S:usize=8;
        let device=Device::cpu().autodiff();
        let mut circuit=dre_relations::chain_circuit::ChainCircuitConfig::new(4).with_states(S).with_gate_groups(2).init(&device);
        let id=circuit.transition.id;
        let current=host(circuit.transition.val());
        let at=|edge,source,target|(edge*S+source)*S+target;
        let mut positive=vec![0.0_f32;CHAIN_FIELDS*S*S];
        let mut negative=positive.clone();
        let mut reach=vec![0.0_f32;CHAIN_FIELDS*S];
        for edge in 0..CHAIN_FIELDS {
            positive[at(edge,edge,0)]=0.1*(edge+1) as f32;
            negative[at(edge,edge,1)]=0.15*(edge+1) as f32;
            reach[edge*S+edge]=0.2*(edge+1) as f32;
        }
        let pairs=|values:Vec<f32>|FlowSet { initial:Tensor::zeros([S],&device),
            transition:Tensor::from_data(TensorData::new(values,[CHAIN_FIELDS,S,S]),&device) };
        let step=CircuitStep {flows:ChainFlows {positive:pairs(positive.clone()),negative:pairs(negative.clone())},
            reach:CircuitReach { initial:Tensor::ones([S],&device),
                transition:Tensor::from_data(TensorData::new(reach.clone(),[CHAIN_FIELDS,S]),&device) }};
        prepare_circuit_update(&circuit,&step,ALPHA).unwrap().apply_to_circuit(&mut circuit);
        assert_eq!(circuit.transition.id,id);
        let actual=host(circuit.transition.val());
        for edge in 0..CHAIN_FIELDS {
            for source in 0..S {
                let offset=at(edge,source,0);
                let row=&actual[offset..offset+S];
                close(&[row.iter().map(|value|value.exp()).sum()],&[1.0],2e-6);
                if edge!=source {
                    assert_eq!(row,&current[offset..offset+S]);
                    continue;
                }
                let plus:Vec<_>=positive[offset..offset+S].iter().copied().map(f64::from).collect();
                let minus:Vec<_>=negative[offset..offset+S].iter().copied().map(f64::from).collect();
                close(row,&rule(&[1.0/S as f64;S],&plus,&minus,f64::from(reach[edge*S+source])),2e-6);
            }
        }
    }
}
