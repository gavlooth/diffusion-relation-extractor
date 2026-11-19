//! Codpula Eq. (9), replacing intrinsic circuit AdamW, with no momentum or EMA.
//!
//! Only the initial distribution and four-use tied transition are intrinsic. Runtime
//! leaves, contextual gates and the document root remain ordinary neural AdamW.
//! Flow channels are already logical-document-normalized by the objective; physical
//! microbatches are added, never averaged again or gradient-clipped.
use burn::module::Param;
use burn::prelude::*;
use dre_relations::joint_circuit::{JointCircuit,LogCircuitFlows};
use crate::RelationExtractor;

pub const CIRCUIT_REACH_POLICY:&str="base_chain_d0_initial_d_next_dW_tied_rho_sum_d0_through_d3_times_channel_chain_weight";

fn any(value:Tensor<1,Bool>)->bool {
    dre_core::profile::host_readback("circuit_optimizer.validity",||value.into_scalar::<bool>())
}

fn invalid_log<const D:usize>(value:&Tensor<D>)->Tensor<1,Bool> {
    value.clone().is_nan().bool_or(value.clone().equal_elem(f32::INFINITY)).any()
}

/// Finite log masses and -infinity (true zero) are the only valid flow values.
/// A negative *log* mass is valid: it denotes a positive flow smaller than one.
pub fn validate_circuit_flows(flows:&LogCircuitFlows,states:usize)->Result<(),String> {
    if flows.initial_positive.dims()!=[states]||flows.initial_negative.dims()!=[states]
        ||flows.transition_positive.dims()!=[states,states]||flows.transition_negative.dims()!=[states,states] {
        return Err("invalid circuit logflow shapes".into());
    }
    let invalid=invalid_log(&flows.initial_positive).bool_or(invalid_log(&flows.initial_negative))
        .bool_or(invalid_log(&flows.transition_positive)).bool_or(invalid_log(&flows.transition_negative));
    if any(invalid){return Err("non-finite circuit logflow: only finite log masses and -infinity zero are valid".into());}
    Ok(())
}

pub fn accumulate_circuit_flows(total:&mut Option<LogCircuitFlows>,next:LogCircuitFlows,states:usize)->Result<(),String> {
    validate_circuit_flows(&next,states)?;
    *total=Some(match total.take(){Some(previous)=>previous.add(next),None=>next});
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

/// Base-chain top-down activation of one chain, not an evidence/context posterior. The tied
/// transition's parent reach is the SUM of its four uses (not their average).
fn transition_log_reach(initial:Tensor<1>,transition:&Tensor<2>)->Tensor<1> {
    let states=initial.dims()[0];
    let mut depth=initial;
    let mut reach=depth.clone();
    for _ in 1..4 {
        depth=logsum(depth.reshape([states,1])+transition.clone(),0).reshape([states]);
        reach=logadd(reach,depth.clone());
    }
    reach
}

fn update_rows(weights:Tensor<2>,positive:Tensor<2>,negative:Tensor<2>,reach:Tensor<2>,alpha:f64)
    ->Result<Tensor<2>,String> {
    let no_reach=reach.clone().equal_elem(f32::NEG_INFINITY);
    let no_weight=weights.clone().equal_elem(f32::NEG_INFINITY);
    let inactive=no_reach.clone().bool_or(no_weight);
    let has_flow=positive.clone().equal_elem(f32::NEG_INFINITY).bool_not()
        .bool_or(negative.clone().equal_elem(f32::NEG_INFINITY).bool_not());
    if any(inactive.clone().bool_and(has_flow.clone()).any()) {
        return Err("invalid circuit logflow: nonzero flow at structurally zero base reach or weight".into());
    }
    if alpha==0.0{return Ok(weights);}
    let unchanged=no_reach.bool_or(has_flow.any_dim(1).bool_not()).expand(weights.dims());
    // log(omega*rho) + log(1 + alpha*F/(omega*rho)), evaluated
    // without ever exponentiating omega, rho, eta or the flows themselves.
    // Subtract the two log-adds BEFORE adding log omega, retaining finite
    // log weights even when ordinary FP32 probabilities underflow to zero.
    let base=(weights.clone()+reach).mask_fill(inactive,0.0);
    let delta=logadd(base.clone(),positive+alpha.ln())-logadd(base,negative+alpha.ln());
    let proposal=weights.clone()+delta;
    let normalized=proposal.clone()-logsum(proposal,1);
    let updated=normalized.mask_where(unchanged,weights);
    if any(invalid_log(&updated)){return Err("non-finite circuit Eq9 update".into());}
    Ok(updated)
}

/// Prepared entirely against pre-update weights. Preparing never mutates either
/// model or optimizer; discard it on a failed numerical attempt. Applying after
/// the neural step only installs these already-validated tensors once.
#[derive(Debug)]
pub struct CircuitUpdate {
    initial:Option<Tensor<1>>,
    transition:Option<Tensor<2>>,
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
        self.apply_to_circuit(&mut model.denoiser.joint_circuit);
        model
    }

    pub fn apply_to_circuit(self,circuit:&mut JointCircuit) {
        if let Some(initial)=self.initial{circuit.initial_log_weights=replace(circuit.initial_log_weights.clone(),initial);}
        if let Some(transition)=self.transition{circuit.transition_log_weights=replace(circuit.transition_log_weights.clone(),transition);}
    }
}

pub fn prepare_circuit_update(circuit:&JointCircuit,flows:Option<&LogCircuitFlows>,alpha:f64)->Result<CircuitUpdate,String> {
    if !alpha.is_finite()||alpha<0.0{return Err("invalid circuit Eq9 alpha".into());}
    let Some(flows)=flows else{return Ok(CircuitUpdate{initial:None,transition:None});};
    let initial=circuit.initial_log_weights.val().inner();
    let transition=circuit.transition_log_weights.val().inner();
    let states=initial.dims()[0];
    validate_circuit_flows(flows,states)?;
    if any(invalid_log(&initial).bool_or(invalid_log(&transition))){return Err("non-finite intrinsic circuit log weights".into());}
    // Eq.(9)'s preconditioner is the reach of the chains the channels sum. Every chain enters the
    // initial row of both channels once with its objective coefficient c_o (Σ_k F_a^± = 2Σ_o c_o),
    // so the weighted chain count is C = (ΣF_a^+ + ΣF_a^-)/4 and the reach of the rows is C times
    // one chain's base reach. With one chain's reach alone, αF/(ρω) grows with K, the slot count
    // and every coefficient, and α becomes a jump to the channel ratio instead of a step.
    let chains=logsum(logadd(flows.initial_positive.clone().inner(),flows.initial_negative.clone().inner())
        .reshape([1,states]),1)-4.0f64.ln();
    let reach=transition_log_reach(initial.clone(),&transition).reshape([states,1])+chains.clone();
    let initial=update_rows(initial.reshape([1,states]),flows.initial_positive.clone().inner().reshape([1,states]),
        flows.initial_negative.clone().inner().reshape([1,states]),chains,alpha)?.reshape([states]);
    let transition=update_rows(transition,flows.transition_positive.clone().inner(),flows.transition_negative.clone().inner(),
        reach,alpha)?;
    if alpha==0.0{return Ok(CircuitUpdate{initial:None,transition:None});}
    Ok(CircuitUpdate{initial:Some(initial),transition:Some(transition)})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CIRCUIT_DUAL_FLOW_ALPHA as CIRCUIT_ALPHA;
    fn tensor<const D:usize>(values:&[f32],shape:[usize;D])->Tensor<D>{
        Tensor::from_data(TensorData::new(values.to_vec(),shape),&Device::ndarray())
    }
    fn host<const D:usize>(value:Tensor<D>)->Vec<f32>{value.into_data().to_vec::<f32>().unwrap()}
    fn flow(values:&[f32])->Tensor<2>{tensor(&values.iter().map(|&x|if x==0.0{f32::NEG_INFINITY}else{x.ln()}).collect::<Vec<_>>(),[1,values.len()])}
    fn close(actual:&[f32],expected:&[f64],tolerance:f64){for (&a,&e) in actual.iter().zip(expected){assert!((a as f64-e).abs()<tolerance,"{a} != {e}");}}

    #[test]
    fn eq9_matches_independent_positive_weight_ratio_cpu(){
        let weights=[0.2f64,0.3,0.5];let plus=[0.7,0.1,0.2];let minus=[0.1,0.8,0.4];let rho=0.125;
        let expected:Vec<_>=(0..3).map(|i|weights[i]*(1.0+CIRCUIT_ALPHA*plus[i]/(rho*weights[i]))
            /(1.0+CIRCUIT_ALPHA*minus[i]/(rho*weights[i]))).collect();
        let sum:f64=expected.iter().sum();
        let actual=update_rows(tensor(&weights.map(|w|w.ln() as f32),[1,3]),flow(&plus.map(|x|x as f32)),
            flow(&minus.map(|x|x as f32)),tensor(&[(rho as f32).ln()],[1,1]),CIRCUIT_ALPHA).unwrap();
        close(&host(actual),&expected.iter().map(|w|(w/sum).ln()).collect::<Vec<_>>(),2e-6);
    }

    #[test]
    fn equal_signed_gradient_does_not_make_dual_channels_equivalent_cpu(){
        let weights=tensor(&[0.25f32.ln(),0.75f32.ln()],[1,2]);let reach=tensor(&[0.0],[1,1]);
        let first=update_rows(weights.clone(),flow(&[2.0,1.0]),flow(&[1.0,2.0]),reach.clone(),CIRCUIT_ALPHA).unwrap();
        let offset=update_rows(weights,flow(&[12.0,11.0]),flow(&[11.0,12.0]),reach,CIRCUIT_ALPHA).unwrap();
        assert!((host(first)[0]-host(offset)[0]).abs()>0.05);
    }

    #[test]
    fn alpha_zero_and_zero_flow_are_bit_exact_noops_cpu(){
        let values=[-1000.0f32,-0.0];let weights=tensor(&values,[1,2]);let zero=flow(&[0.0,0.0]);
        for (alpha,plus,minus) in [(0.0,flow(&[1.0,2.0]),flow(&[2.0,1.0])),(CIRCUIT_ALPHA,zero.clone(),zero)] {
            let actual=host(update_rows(weights.clone(),plus,minus,tensor(&[0.0],[1,1]),alpha).unwrap());
            assert_eq!(actual.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),values.map(f32::to_bits));
        }
    }

    #[test]
    fn logspace_preserves_underflowed_weights_and_tiny_reach_cpu(){
        let actual=host(update_rows(tensor(&[-10000.0,0.0],[1,2]),flow(&[1.0,1.0]),flow(&[2.0,1.0]),
            tensor(&[-20000.0],[1,1]),CIRCUIT_ALPHA).unwrap());
        assert!(actual.iter().all(|x|x.is_finite()));
        assert!((actual[0]-(-10000.0-std::f32::consts::LN_2)).abs()<0.004);
        assert_eq!(actual[0].exp(),0.0);
    }

    #[test]
    fn finite_logflows_below_probability_range_still_change_eq9_cpu(){
        let weights=tensor(&[-1000.0,0.0],[1,2]);
        let positive=tensor(&[-1000.0+2.0f32.ln(),f32::NEG_INFINITY],[1,2]);
        let negative=tensor(&[-1000.0,f32::NEG_INFINITY],[1,2]);
        let actual=host(update_rows(weights,positive,negative,tensor(&[0.0],[1,1]),CIRCUIT_ALPHA).unwrap());
        let expected=-1000.0+(1.0f64+2.0*CIRCUIT_ALPHA).ln()-(1.0+CIRCUIT_ALPHA).ln();
        assert!((actual[0] as f64-expected).abs()<0.0001);
        assert!(actual[0]>-1000.0);
    }

    #[test]
    fn four_use_contextual_normalizer_oracle_has_exact_paper_update_cpu(){
        // K4 group-gated fixture: independent enumeration gives each A-row
        // F+=[11/8,11/8,1/8,1/8], F-=[9/8,9/8,3/8,3/8].
        let actual=update_rows(tensor(&[0.25f32.ln();4],[1,4]),flow(&[11.0/8.0,11.0/8.0,1.0/8.0,1.0/8.0]),
            flow(&[9.0/8.0,9.0/8.0,3.0/8.0,3.0/8.0]),tensor(&[0.0],[1,1]),CIRCUIT_ALPHA).unwrap();
        close(&host(actual.exp()),&[2193.0/8404.0,2193.0/8404.0,2009.0/8404.0,2009.0/8404.0],2e-7);
    }

    /// The step of one unit-weight chain is the paper's update with one chain's base reach, and the
    /// same per-chain channels summed over 1440 chains (as K=12 times 120 slots) give the same step.
    #[test]
    fn eq9_step_does_not_grow_with_the_chain_weight_of_the_channels_cpu(){
        let device=Device::ndarray();
        let circuit=dre_relations::joint_circuit::JointCircuitConfig::new(2).with_states(2).init(&device);
        let (initial,transition)=(circuit.initial_log_weights.val().inner(),circuit.transition_log_weights.val().inner());
        let mut unit=LogCircuitFlows::zero(&device,2);
        unit.initial_positive=flow(&[1.2,0.8]).reshape([2]);unit.initial_negative=flow(&[0.9,1.1]).reshape([2]);
        unit.transition_positive=flow(&[1.0,0.5,0.2,0.3]).reshape([2,2]);
        unit.transition_negative=flow(&[0.8,0.7,0.25,0.25]).reshape([2,2]);
        let one=prepare_circuit_update(&circuit,Some(&unit),CIRCUIT_ALPHA).unwrap();
        let reach=transition_log_reach(initial.clone(),&transition).reshape([2,1]);
        let paper=|value:Tensor<2>|host(value).iter().map(|&x|x as f64).collect::<Vec<_>>();
        close(&host(one.transition.clone().unwrap()),&paper(update_rows(transition,unit.transition_positive.clone(),
            unit.transition_negative.clone(),reach,CIRCUIT_ALPHA).unwrap()),1e-6);
        close(&host(one.initial.clone().unwrap()),&paper(update_rows(initial.reshape([1,2]),unit.initial_positive.clone().reshape([1,2]),
            unit.initial_negative.clone().reshape([1,2]),tensor(&[0.0],[1,1]),CIRCUIT_ALPHA).unwrap()),1e-6);
        let weight=1440.0f32.ln();
        let many=LogCircuitFlows {initial_positive:unit.initial_positive.clone()+weight,initial_negative:unit.initial_negative.clone()+weight,
            transition_positive:unit.transition_positive.clone()+weight,transition_negative:unit.transition_negative.clone()+weight};
        let scaled=prepare_circuit_update(&circuit,Some(&many),CIRCUIT_ALPHA).unwrap();
        close(&host(scaled.transition.unwrap()),&paper(one.transition.unwrap().reshape([1,4])),1e-5);
        close(&host(scaled.initial.unwrap()),&paper(one.initial.unwrap().reshape([1,2])),1e-5);
    }

    #[test]
    fn tied_reach_sums_all_four_preupdate_base_chain_uses_cpu(){
        let initial=tensor(&[0.8f32.ln(),0.2f32.ln()],[2]);
        let transition=tensor(&[0.9f32.ln(),0.1f32.ln(),0.4f32.ln(),0.6f32.ln()],[2,2]);
        let actual=host(transition_log_reach(initial,&transition).exp());
        let mut d=[0.8,0.2];let mut expected=d;
        for _ in 1..4{d=[d[0]*0.9+d[1]*0.4,d[0]*0.1+d[1]*0.6];for i in 0..2{expected[i]+=d[i];}}
        close(&actual,&expected,1e-6);assert!((actual.iter().sum::<f32>()-4.0).abs()<1e-6);
    }

    #[test]
    fn unreachable_rows_stay_exact_and_nonzero_flow_is_rejected_cpu(){
        let values=[-0.0f32,-1000.0];let weights=tensor(&values,[1,2]);let reach=tensor(&[f32::NEG_INFINITY],[1,1]);
        let unchanged=host(update_rows(weights.clone(),flow(&[0.0,0.0]),flow(&[0.0,0.0]),reach.clone(),CIRCUIT_ALPHA).unwrap());
        assert_eq!(unchanged.iter().map(|x|x.to_bits()).collect::<Vec<_>>(),values.map(f32::to_bits));
        assert!(update_rows(weights,flow(&[0.0,1.0]),flow(&[0.0,0.0]),reach,CIRCUIT_ALPHA).is_err());
    }

    #[test]
    fn physical_microbatch_flows_add_without_an_extra_average_cpu(){
        let mut first=LogCircuitFlows::zero(&Device::ndarray(),2);first.initial_positive=tensor(&[0.2f32.ln(),0.0],[2]);
        let mut total=None;accumulate_circuit_flows(&mut total,first.clone(),2).unwrap();
        accumulate_circuit_flows(&mut total,first,2).unwrap();
        close(&host(total.unwrap().initial_positive.exp()),&[0.4,2.0],1e-6);
    }

    #[test]
    fn invalid_logflow_representations_are_rejected_without_a_candidate_cpu(){
        for invalid in [f32::NAN,f32::INFINITY]{
            let mut flows=LogCircuitFlows::zero(&Device::ndarray(),2);flows.initial_negative=tensor(&[invalid,f32::NEG_INFINITY],[2]);
            let mut total=None;assert!(accumulate_circuit_flows(&mut total,flows,2).is_err());assert!(total.is_none());
        }
        let mut valid=LogCircuitFlows::zero(&Device::ndarray(),2);valid.initial_positive=tensor(&[-100000.0,2.0],[2]);
        validate_circuit_flows(&valid,2).unwrap();
    }

    #[test]
    fn failed_transition_preparation_never_applies_partial_initial_update_cpu(){
        let device=Device::ndarray();
        let circuit=dre_relations::joint_circuit::JointCircuitConfig::new(2).with_states(2).init(&device);
        let initial_before=host(circuit.initial_log_weights.val());
        let transition_before=host(circuit.transition_log_weights.val());
        let mut flows=LogCircuitFlows::zero(&device,2);
        flows.initial_positive=tensor(&[0.0,f32::NEG_INFINITY],[2]);
        flows.transition_negative=tensor(&[f32::NAN,0.0,0.0,0.0],[2,2]);
        assert!(prepare_circuit_update(&circuit,Some(&flows),CIRCUIT_ALPHA).is_err());
        assert_eq!(host(circuit.initial_log_weights.val()),initial_before);
        assert_eq!(host(circuit.transition_log_weights.val()),transition_before);
        flows.transition_negative=tensor(&[f32::NEG_INFINITY;4],[2,2]);
        let zero=prepare_circuit_update(&circuit,Some(&flows),0.0).unwrap();
        assert!(zero.initial.is_none()&&zero.transition.is_none());
        for invalid in [-0.1,f64::NAN,f64::INFINITY]{
            assert!(prepare_circuit_update(&circuit,Some(&flows),invalid).is_err());
        }
        let candidate=prepare_circuit_update(&circuit,Some(&flows),CIRCUIT_ALPHA).unwrap();
        assert_ne!(host(candidate.initial.unwrap()),initial_before);
        assert_eq!(host(circuit.initial_log_weights.val()),initial_before);
        assert_eq!(host(circuit.transition_log_weights.val()),transition_before);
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
