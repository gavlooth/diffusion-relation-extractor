//! Codpula Eq.(9) for the chain's intrinsic weights ω: ρ, the shared transition W, the per-state
//! stop weights s(z) and the slot-0 stop s₀ (plan §A3.3). Dual flows F⁺ (targets ∧ condition)
//! and F⁻ (condition) of every update go through Anemone momentum 0.9 with bias correction
//! (S2 A.1; Anemone §5.1), applied to each channel separately; the step α follows S2 Table 5's
//! schedule for the training phase (`OptimizerConfig::circuit_step_at`).
//!
//! Each sum node n with children c moves as ω′(n,c) ∝ ω(n,c)·(ω(n,c)·TD(n) + αF⁺(n,c)) /
//! (ω(n,c)·TD(n) + αF⁻(n,c)), all in log space, with TD(n) = Σ_c F⁻(n,c) the node's expected
//! visits under the condition: the tied W sums flows and visits over all of its edges, and the
//! step does not grow with the number of documents whose flows are summed. A two-child stop node
//! is the row (stop, continue) of logit s(z). Flows of physical microbatches add; they are never
//! clipped.
use std::path::Path;
use burn::module::{Module,Param};
use burn::prelude::*;
use burn::store::{BurnpackStore,ModuleSnapshot};
use dre_relations::chain_circuit::{ChainCircuit,ChainFlows,FlowSet};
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

/// Expected edge counts must be finite and nonnegative.
pub fn validate_flows(flows:&ChainFlows,states:usize)->Result<(),String> {
    for set in [&flows.positive,&flows.negative] {
        if set.initial.dims()!=[states]||set.transition.dims()!=[states,states]||set.stop.dims()!=[states]
            ||set.cont.dims()!=[states]||set.stop_initial.dims()!=[2] {
            return Err("invalid chain flow shapes".into());
        }
    }
    let invalid=[&flows.positive,&flows.negative].into_iter().map(|set|invalid_flow(&set.initial).bool_or(invalid_flow(&set.transition))
        .bool_or(invalid_flow(&set.stop)).bool_or(invalid_flow(&set.cont)).bool_or(invalid_flow(&set.stop_initial)))
        .reduce(|a,b|a.bool_or(b)).expect("two channels");
    if any(invalid) {return Err("non-finite or negative chain flow".into());}
    Ok(())
}

fn add_set(left:FlowSet,right:FlowSet)->FlowSet {
    FlowSet {initial:left.initial+right.initial,transition:left.transition+right.transition,stop:left.stop+right.stop,
        cont:left.cont+right.cont,stop_initial:left.stop_initial+right.stop_initial}
}

/// Flows of physical microbatches add, without a further average.
pub fn accumulate_flows(total:&mut Option<ChainFlows>,next:ChainFlows,states:usize)->Result<(),String> {
    validate_flows(&next,states)?;
    *total=Some(match total.take() {
        Some(previous)=>ChainFlows {positive:add_set(previous.positive,next.positive),negative:add_set(previous.negative,next.negative)},
        None=>next,
    });
    Ok(())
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

/// One Eq.(9) step on normalised log rows `[n,c]` with log flows and log TD `[n,1]`.
fn update_rows(weights:Tensor<2>,positive:Tensor<2>,negative:Tensor<2>,reach:Tensor<2>,alpha:f64)
    ->Result<Tensor<2>,String> {
    let no_reach=reach.clone().equal_elem(f32::NEG_INFINITY);
    let no_weight=weights.clone().equal_elem(f32::NEG_INFINITY);
    let inactive=no_reach.clone().bool_or(no_weight);
    let has_flow=positive.clone().equal_elem(f32::NEG_INFINITY).bool_not()
        .bool_or(negative.clone().equal_elem(f32::NEG_INFINITY).bool_not());
    if any(inactive.clone().bool_and(has_flow.clone()).any()) {
        return Err("invalid chain flow: nonzero flow at a structurally zero visit count or weight".into());
    }
    if alpha==0.0{return Ok(weights);}
    let unchanged=no_reach.bool_or(has_flow.any_dim(1).bool_not()).expand(weights.dims());
    // log(ω·TD) + log(1 + αF/(ω·TD)), never exponentiating ω, TD or the flows themselves.
    let base=(weights.clone()+reach).mask_fill(inactive,0.0);
    let delta=logadd(base.clone(),positive+alpha.ln())-logadd(base,negative+alpha.ln());
    let proposal=weights.clone()+delta;
    let normalized=proposal.clone()-logsum(proposal,1);
    let updated=normalized.mask_where(unchanged,weights);
    if any(invalid_log(&updated)){return Err("non-finite chain Eq.(9) update".into());}
    Ok(updated)
}

/// Eq.(9) on the rows of one node family: log weights `[n,c]`, linear flows `[n,c]`.
fn update_family(weights:Tensor<2>,positive:Tensor<2>,negative:Tensor<2>,alpha:f64)->Result<Tensor<2>,String> {
    let (positive,negative)=(positive.log(),negative.log());
    let reach=logsum(negative.clone(),1);
    update_rows(weights,positive,negative,reach,alpha)
}

/// A stop node's row (log s, log(1 − s)) from its logit, and back.
fn stop_rows(logit:Tensor<1>)->Tensor<2> {
    let n=logit.dims()[0];
    Tensor::cat(vec![burn::tensor::activation::log_sigmoid(logit.clone()).reshape([n,1]),
        burn::tensor::activation::log_sigmoid(logit.neg()).reshape([n,1])],1)
}
fn stop_logit(rows:Tensor<2>)->Tensor<1> {
    let n=rows.dims()[0];
    (rows.clone().slice([0..n,0..1])-rows.slice([0..n,1..2])).reshape([n])
}

/// Anemone momentum buffers of the two flow channels and the number of updates folded in;
/// saved with every bundle (`CIRCUIT_MOMENTUM_FILE`), zero for a converted model.
#[derive(Module,Debug)]
pub struct CircuitMomentum {
    pub positive:MomentumSet,pub negative:MomentumSet,
    /// `[1]` updates folded in, T.
    pub updates:Param<Tensor<1>>,
}
#[derive(Module,Debug)]
pub struct MomentumSet {
    pub initial:Param<Tensor<1>>,pub transition:Param<Tensor<2>>,pub stop:Param<Tensor<1>>,
    pub cont:Param<Tensor<1>>,pub stop_initial:Param<Tensor<1>>,
}
fn constant<const D:usize>(value:Tensor<D>)->Param<Tensor<D>> {Param::from_tensor(value).set_require_grad(false)}
impl MomentumSet {
    fn zeros(states:usize,device:&Device)->Self {
        Self {initial:constant(Tensor::zeros([states],device)),transition:constant(Tensor::zeros([states,states],device)),
            stop:constant(Tensor::zeros([states],device)),cont:constant(Tensor::zeros([states],device)),
            stop_initial:constant(Tensor::zeros([2],device))}
    }
    /// F_m ← β F_m + (1 − β) F.
    fn folded(&self,flows:&FlowSet,beta:f64)->Self {
        let mix=|old:Tensor<1>,new:Tensor<1>|constant(old*beta+new.inner_value()*(1.0-beta));
        Self {initial:mix(self.initial.val(),flows.initial.clone()),
            transition:constant(self.transition.val()*beta+flows.transition.clone().inner_value()*(1.0-beta)),
            stop:mix(self.stop.val(),flows.stop.clone()),cont:mix(self.cont.val(),flows.cont.clone()),
            stop_initial:mix(self.stop_initial.val(),flows.stop_initial.clone())}
    }
    /// F_m / (1 − β^T): the bias-corrected flows.
    fn corrected(&self,scale:f64)->FlowSet {
        FlowSet {initial:self.initial.val()/scale,transition:self.transition.val()/scale,stop:self.stop.val()/scale,
            cont:self.cont.val()/scale,stop_initial:self.stop_initial.val()/scale}
    }
}
/// Flow tensors and the buffers live on the plain (non-autodiff) device.
trait InnerValue {fn inner_value(self)->Self;}
impl<const D:usize> InnerValue for Tensor<D> {
    fn inner_value(self)->Self {if self.is_autodiff() {self.inner()} else {self}}
}
impl CircuitMomentum {
    pub fn zeros(states:usize,device:&Device)->Self {
        Self {positive:MomentumSet::zeros(states,device),negative:MomentumSet::zeros(states,device),
            updates:constant(Tensor::zeros([1],device))}
    }
    pub fn updates(&self)->u64 {
        dre_core::profile::host_readback("circuit_momentum.updates",||self.updates.val().into_scalar::<f32>()) as u64
    }
    /// Fold one update's flows in; returns the new buffers and the bias-corrected flows.
    pub fn fold(&self,flows:&ChainFlows)->(Self,ChainFlows) {
        let beta=crate::config::CIRCUIT_FLOW_MOMENTUM;
        let updates=self.updates()+1;
        let next=Self {positive:self.positive.folded(&flows.positive,beta),negative:self.negative.folded(&flows.negative,beta),
            updates:constant(self.updates.val()+1.0)};
        let scale=1.0-beta.powi(updates as i32);
        let corrected=ChainFlows {positive:next.positive.corrected(scale),negative:next.negative.corrected(scale)};
        (next,corrected)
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
    initial:Tensor<1>,transition:Tensor<2>,stop:Tensor<1>,stop_initial:Tensor<1>,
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
        circuit.stop=replace(circuit.stop.clone(),self.stop);
        circuit.stop_initial=replace(circuit.stop_initial.clone(),self.stop_initial);
    }
}

/// One Eq.(9) step of ρ, W, s and s₀ with the bias-corrected momentum flows.
pub fn prepare_circuit_update(circuit:&ChainCircuit,flows:&ChainFlows,alpha:f64)->Result<CircuitUpdate,String> {
    if !alpha.is_finite()||alpha<0.0{return Err("invalid Eq.(9) step".into());}
    let states=circuit.states();
    validate_flows(flows,states)?;
    let initial=circuit.initial.val().inner();let transition=circuit.transition.val().inner();
    let stop=circuit.stop.val().inner();let stop_initial=circuit.stop_initial.val().inner();
    if any(invalid_log(&initial).bool_or(invalid_log(&transition)).bool_or(stop.clone().is_finite().bool_not().any())
        .bool_or(stop_initial.clone().is_finite().bool_not().any())) {
        return Err("non-finite intrinsic chain weights".into());
    }
    let (p,n)=(&flows.positive,&flows.negative);
    let row=|value:Tensor<1>|{let width=value.dims()[0];value.inner_value().reshape([1,width])};
    let pair=|stop:Tensor<1>,cont:Tensor<1>|{let width=stop.dims()[0];
        Tensor::cat(vec![stop.inner_value().reshape([width,1]),cont.inner_value().reshape([width,1])],1)};
    let initial=update_family(initial.reshape([1,states]),row(p.initial.clone()),row(n.initial.clone()),alpha)?.reshape([states]);
    let transition=update_family(transition,p.transition.clone().inner_value(),n.transition.clone().inner_value(),alpha)?;
    let stop=stop_logit(update_family(stop_rows(stop),pair(p.stop.clone(),p.cont.clone()),pair(n.stop.clone(),n.cont.clone()),alpha)?);
    let stop_initial=stop_logit(update_family(stop_rows(stop_initial),row(p.stop_initial.clone()),row(n.stop_initial.clone()),alpha)?);
    Ok(CircuitUpdate {initial,transition,stop,stop_initial})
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
        FlowSet {initial:values(states,0),transition:values(states*states,1).reshape([states,states]),stop:values(states,2),
            cont:values(states,3),stop_initial:values(2,4)}
    }

    #[test]
    fn eq9_matches_the_positive_weight_ratio_cpu(){
        let weights=[0.2f64,0.3,0.5];let plus=[0.7,0.1,0.2];let minus=[0.1,0.8,0.4];let visits:f64=minus.iter().sum();
        let expected:Vec<_>=(0..3).map(|i|weights[i]*(weights[i]*visits+ALPHA*plus[i])/(weights[i]*visits+ALPHA*minus[i])).collect();
        let sum:f64=expected.iter().sum();
        let actual=update_family(tensor(&weights.map(|w|w.ln() as f32),[1,3]),tensor(&plus.map(|x|x as f32),[1,3]),
            tensor(&minus.map(|x|x as f32),[1,3]),ALPHA).unwrap();
        close(&host(actual),&expected.iter().map(|w|(w/sum).ln()).collect::<Vec<_>>(),2e-6);
    }

    #[test]
    fn alpha_zero_and_zero_flow_are_bit_exact_noops_cpu(){
        let values=[-1000.0f32,-0.0];let weights=tensor(&values,[1,2]);let zero=flow(&[0.0,0.0]);
        for (alpha,plus,minus) in [(0.0,flow(&[1.0,2.0]),flow(&[2.0,1.0])),(ALPHA,zero.clone(),zero)] {
            let actual=host(update_rows(weights.clone(),plus,minus,tensor(&[0.0],[1,1]),alpha).unwrap());
            assert_eq!(actual.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),values.map(f32::to_bits));
        }
    }

    #[test]
    fn unreachable_rows_stay_exact_and_nonzero_flow_is_rejected_cpu(){
        let values=[-0.0f32,-1000.0];let weights=tensor(&values,[1,2]);let reach=tensor(&[f32::NEG_INFINITY],[1,1]);
        let unchanged=host(update_rows(weights.clone(),flow(&[0.0,0.0]),flow(&[0.0,0.0]),reach.clone(),ALPHA).unwrap());
        assert_eq!(unchanged.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),values.map(f32::to_bits));
        assert!(update_rows(weights,flow(&[0.0,1.0]),flow(&[0.0,0.0]),reach,ALPHA).is_err());
    }

    /// T12 (Eq.(9) part): at T = 0 the bias-corrected momentum flow is the update's own flow; at
    /// T = 1 it is the (1 − β)-weighted mean, corrected by 1 − β².
    #[test]
    fn momentum_bias_correction_starts_at_the_flow_itself_cpu(){
        let device=Device::ndarray();let momentum=CircuitMomentum::zeros(2,&device);
        let first=ChainFlows {positive:set(2,1.0),negative:set(2,2.0)};
        let (momentum,corrected)=momentum.fold(&first);
        close(&host(corrected.positive.transition.clone()),&host(first.positive.transition.clone()).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-6);
        close(&host(corrected.negative.stop_initial.clone()),&host(first.negative.stop_initial.clone()).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-6);
        let second=ChainFlows {positive:set(2,3.0),negative:set(2,1.0)};
        let (momentum,corrected)=momentum.fold(&second);
        assert_eq!(momentum.updates(),2);
        let beta=crate::config::CIRCUIT_FLOW_MOMENTUM;
        let expected:Vec<f64>=host(first.positive.initial.clone()).iter().zip(host(second.positive.initial.clone()))
            .map(|(&a,b)|(beta*(1.0-beta)*a as f64+(1.0-beta)*b as f64)/(1.0-beta*beta)).collect();
        close(&host(corrected.positive.initial),&expected,1e-5);
    }

    /// Rows stay normalised (Prop. 3.1 (i)); scaling every flow by the number of documents leaves
    /// the step unchanged; stop logits move toward the positive channel's stop share.
    #[test]
    fn chain_step_keeps_rows_normalised_and_does_not_grow_with_documents_cpu(){
        let device=Device::ndarray();
        let circuit=dre_relations::chain_circuit::ChainCircuitConfig::new(2).with_states(4).with_gate_groups(2).init(2.0,&device);
        let flows=ChainFlows {positive:set(4,1.0),negative:set(4,1.5)};
        let one=prepare_circuit_update(&circuit,&flows,ALPHA).unwrap();
        let many=prepare_circuit_update(&circuit,&ChainFlows {positive:set(4,1440.0),negative:set(4,2160.0)},ALPHA).unwrap();
        for row in host(one.transition.clone().exp()).chunks(4) {close(&[row.iter().sum()],&[1.0],1e-5);}
        close(&[host(one.initial.clone().exp()).iter().sum()],&[1.0],1e-5);
        close(&host(many.transition),&host(one.transition).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-5);
        close(&host(many.stop),&host(one.stop.clone()).iter().map(|&x|x as f64).collect::<Vec<_>>(),1e-5);
        assert!(host(one.stop).iter().all(|x|x.is_finite()));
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
}
