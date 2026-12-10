use super::*;
use dre_core::DocumentLayout;
use crate::chain_circuit::{ChainDocument,RELATION};
use crate::field_state::{FieldConstraint,FieldReference,MaskedState};
use crate::plan::float;
use crate::pointer::PointerEndpoint;
use crate::field_state::FieldAssignment;

fn values<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {tensor.clone().inner().to_data().try_to_vec_as::<f32>().unwrap()}
fn close_named(name:&str,actual:&[f32],expected:&[f32],tolerance:f32) {
    assert_eq!(actual.len(),expected.len(),"{name} shape");
    for (index,(&a,&b)) in actual.iter().zip(expected).enumerate() {
        if a.is_finite()&&b.is_finite(){
            assert!((a-b).abs()<=tolerance*(1.0+b.abs()),"{name}[{index}]: {a} != {b}; actual={actual:?}, expected={expected:?}");
        }else{assert_eq!(a,b,"{name}[{index}]");}
    }
}
fn set<const D:usize>(parameter:&mut Param<Tensor<D>>,value:Tensor<D>) {
    let device=value.device();
    *parameter=parameter.clone().map(|_|if device.is_autodiff(){value.detach().require_grad()}else{value});
}
struct Fixture {head:TripletDenoiser,plan:SlotPlan,cache:TripletSourceCache,context:SourcePointerContext,
    domains:RelationDomains,reference:FieldReference,hidden:MaskedState,relations:Tensor<2>}
const LABELS:usize=3;const NO_RELATION:usize=2;const GROUPS:usize=2;
fn fixture(device:&Device)->Fixture {
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float((0..LABELS*2).map(|i|((i*7%13) as f32-6.0)/7.0).collect(),[LABELS,2],device);
    Fixture {head,plan,cache,context,domains,reference,hidden,relations}
}

fn grounding_fixture(device:&Device,precision:Precision)->Fixture {
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(2).with_precision(precision).init(device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[3],3),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let features=float(vec![1.0,0.2,0.3,0.4,-0.5,1.0,0.7,0.1,0.2,-0.4,0.8,0.4],[1,3,4],device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"abcdef",
            token_offsets:&[(0,2),(2,4),(4,6)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float((0..LABELS*4).map(|i|((i*7%13) as f32-6.0)/7.0).collect(),[LABELS,4],device);
    Fixture {head,plan,cache,context,domains,reference,hidden,relations}
}

#[test]
fn wave5b_joint_endpoint_interaction_distinguishes_crossed_aliases_cpu() {
    let device=Device::cpu();
    let Fixture{head,context,reference,mut hidden,..}=grounding_fixture(&device,Precision::Fp32);
    let width=context.none+1;
    let classes=context.byte_classes;
    let laws=|a:usize,b:usize|->[Tensor<4>;4]{
        let mut mass=vec![0.0;2*width*classes];
        mass[a]=0.5;
        mass[classes+b]=0.5;
        let law=float(mass,[1,2,width,classes],&device).log();
        std::array::from_fn(|_|law.clone())
    };
    let same=laws(0,2);
    let crossed=laws(2,0);
    for axis in [2,3] {
        assert_eq!(values(&same[0].clone().exp().sum_dim(axis)),values(&crossed[0].clone().exp().sum_dim(axis)));
    }
    let left=soft_endpoint_interactions(&same,&context);
    let right=soft_endpoint_interactions(&crossed,&context);
    assert!(values(&left).iter().zip(values(&right)).any(|(a,b)|(a-b).abs()>1e-3));
    let centre=reference.boundary_index(0,2).unwrap();
    hidden.reveal(0,1,centre).unwrap();
    let revealed=revealed_endpoint_interactions(&hidden,&reference,&context);
    close_named("revealed aliases and their soft law",&values(&revealed)[..2],&values(&right)[..2],1e-6);
    assert!(values(&head.endpoint_interaction_out.weight.val()).iter().all(|&weight|weight==0.0));
}

#[test]
fn wave5b_field_query_reads_supplied_and_entropy_and_clears_closed_strength_cpu() {
    let device=Device::cpu();
    device.seed(41);
    let mut fixture=grounding_fixture(&device,Precision::Fp32);
    let hidden=4;
    let extra=5*hidden+2*CHAIN_FIELDS;
    let width=5*hidden+4*CHAIN_FIELDS;
    let mut weights=vec![0.0;width*2*hidden];
    weights[extra*2*hidden]=2.0;
    weights[(extra+CHAIN_FIELDS)*2*hidden+1]=-2.0;
    set(&mut fixture.head.field_query_in.weight,float(weights,[width,2*hidden],&device));
    let base=fixture.run(&fixture.hidden);
    let mask=fixture.soft_mask(&fixture.marginals(),&base.heads.byte_conditionals);
    let mut revealed=fixture.hidden.clone();
    revealed.reveal(0,0,0).unwrap();
    let supplied=fixture.hidden.clone().with_supplied(&[Some(FieldConstraint{
        values:FieldAssignment{relation:0,endpoints:[PointerEndpoint{token:0,byte_offset:0};4]},
        known:[true,false,false,false,false],
    }),None],&fixture.reference,&fixture.domains).unwrap();
    let changed=|a:&Tensor<3>,b:&Tensor<3>|values(a).iter().zip(values(b)).any(|(a,b)|(a-b).abs()>1e-5);
    assert!(changed(&fixture.run(&revealed).hidden,&fixture.run(&supplied).hidden));
    let read=fixture.run(&fixture.hidden.clone().with_soft_mask(mask.clone()));
    let mut higher=mask.clone();
    higher.entropy=higher.entropy.clone()+0.75;
    assert!(changed(&read.hidden,&fixture.run(&fixture.hidden.clone().with_soft_mask(higher)).hidden));
    let mut closed=fixture.hidden.clone();
    closed.reveal(0,0,NO_RELATION).unwrap();
    let strengths=values(fixture.run(&closed.with_soft_mask(mask)).soft_mask_strength.as_ref().unwrap());
    assert_eq!(&strengths[..CHAIN_FIELDS],&[0.0;CHAIN_FIELDS]);
    assert!(strengths[CHAIN_FIELDS..].iter().all(|&strength|strength>0.0));
}

#[test]
fn wave5b_mixed_head_keeps_pointer_gates_and_count_logs_in_f32_cpu() {
    use burn::tensor::DType;
    let device=Device::cpu();
    let Fixture{head,plan,cache,context,domains,reference,hidden,relations}=grounding_fixture(&device,Precision::Bf16Mixed);
    let prior=[CountPriorInput::new(0,0,"klue","en",30,4)];
    let (step,_)=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,
        &hidden,&reference,&prior).unwrap();
    for tensor in step.heads.endpoint_log_potential.iter().chain([&step.heads.relation_log_potential,
        &step.heads.initial_log_gates,&step.heads.byte_conditionals.queries,&step.heads.byte_conditionals.source]){
        assert_eq!(tensor.dtype(),DType::F32);
        assert!(values(tensor).iter().all(|value|value.is_finite()));
    }
    let logs=&step.missing_count_laws.as_ref().unwrap()[0].log_probabilities;
    assert_eq!(logs.dtype(),DType::F32);
    assert!(values(logs).iter().all(|value|value.is_finite()));
}
impl Fixture {
    fn run(&self,state:&MaskedState)->NetworkOutputs {
        let device=self.context.values.device();
        self.head.outputs(&self.plan,&self.plan.tensors(&device),&self.cache,&self.context,&self.relations,&self.domains,
            state,&self.reference,None).unwrap()
    }
    /// Exact-looking marginals of a toy call: relation masses joint with "the slot holds a fact",
    /// endpoint masses over the source width, and P(EMPTY); each field's full law sums to one.
    fn marginals(&self)->FieldMarginals {
        let device=self.context.values.device();let width=self.context.none+1;
        // Slot 0: EMPTY 0.1; slot 1: EMPTY 0.4. Relation positive labels 0, 1.
        let relation=float(vec![0.6,0.3,0.1, 0.5,0.1,0.4],[1,2,LABELS],&device);
        let empty=float(vec![0.1,0.4],[1,2],&device);
        let endpoint=|field:usize|{
            let rows:Vec<f32>=(0..2).flat_map(|slot|{let positive=if slot==0 {0.9} else {0.6};
                let mut row=vec![0.0f32;width];
                for (token,share) in [(0,0.5),(1,0.3),(width-1,0.2)] {row[(token+field)%width]+=positive*share;}
                row}).collect();
            Tensor::cat(vec![float(rows,[1,2,width],&device),empty.clone().reshape([1,2,1])],2)
        };
        FieldMarginals {relation,endpoints:std::array::from_fn(endpoint),empty,
            log_evidence:Tensor::zeros([1],&device)}
    }
}

#[test]
fn h157_split_oob_starts_with_small_positive_strength_cpu() {
    let device=Device::ndarray().autodiff();
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).init(&device);
    let raw=head.span_pair_strength.val();
    let strength=softplus(raw.clone(),1.0);
    close_named("initial strength",&values(&strength),&[0.01;2],f32::EPSILON);
    assert_eq!(values(&head.span_pair_oob_before.val()),[0.0;2]);
    assert_eq!(values(&head.span_pair_oob_wide.val()),[0.0;2]);
    let gradients=strength.sum().backward();
    let expected=-(-0.01f32).exp_m1();
    let gradient=raw.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    close_named("strength adjoint",&gradient,&[expected;2],f32::EPSILON);
}

#[test]
fn content_changes_reuses_canonical_marginals_cpu() {
    let device=Device::cpu();
    let Fixture{head,plan,cache,context,domains,reference,mut hidden,relations}=fixture(&device);
    hidden.reveal(0,0,0).unwrap();
    let prior=[CountPriorInput::new(0,0,"klue","en",100,4)];
    let step=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,
        &domains,&hidden,&reference,&prior).unwrap().0;
    let marginals=step.own_canonical_marginals(&hidden,&reference).unwrap();
    let expected=step.content_changes(&hidden).unwrap();
    assert!(expected[0]>0.0);
    assert_eq!(step.content_changes_from_marginals(&hidden,&marginals).unwrap(),expected);

    let empty_plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![0]]).unwrap();
    let empty_context=context.with_plan(&empty_plan).unwrap();
    let empty_domains=RelationDomains::all(&empty_plan,LABELS,NO_RELATION,&device);
    let empty_reference=FieldReference::new(&empty_plan,&empty_context).unwrap();
    let empty_state=MaskedState::hidden(&empty_plan,&empty_domains,&empty_reference,LABELS,NO_RELATION).unwrap();
    let empty=head.step(&empty_plan,&empty_plan.tensors(&device),&cache,&empty_context,&relations,
        &empty_domains,&empty_state,&empty_reference).unwrap();
    assert_eq!(empty.content_changes(&empty_state).unwrap(),[0.0]);
    let empty_marginals=empty.own_canonical_marginals(&empty_state,&empty_reference).unwrap();
    for endpoint in &empty_marginals.log_endpoints {
        assert_eq!(endpoint.dims(),[1,0,empty_reference.maximum_support()]);
    }
    assert_eq!(empty.content_changes_from_marginals(&empty_state,&empty_marginals).unwrap(),[0.0]);
}

#[test]
fn speed_refine_count_features_read_relation_without_alias_sums_cpu() {
    let device=Device::cpu();
    let Fixture{head,plan,cache,context,domains,reference,mut hidden,relations}=fixture(&device);
    hidden.reveal(0,0,0).unwrap();
    let priors=[CountPriorInput::new(0,0,"klue","en",30,4)];
    let (step,_)=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,
        &domains,&hidden,&reference,&priors).unwrap();
    let posterior=step.own_posterior.as_ref().unwrap();
    let dense=step.call.field_marginals(posterior);
    let (empty,collisions)=count_relation_features(dense.relation,&[0,0],1,NO_RELATION).unwrap();
    let inputs=head.count_law_inputs(&plan,&context,&step,&hidden,&priors).unwrap();
    assert_eq!(inputs[0].slot_empty,empty);
    let observed=(0..hidden.owners()).map(|slot|hidden.owner_conditioning(slot)).collect::<Vec<_>>();
    let expected=count_conditioning(2,LABELS,LABELS,&observed,&empty,collisions[0]);
    let pooled=values(&inputs[0].pooled);
    assert_eq!(&pooled[pooled.len()-COUNT_CONDITIONING_WIDTH..],&expected);
    assert_eq!(values(&head.count_log_probabilities(&inputs,&device)),
        values(&step.missing_count_laws.as_ref().unwrap()[0].log_probabilities));
}

#[test]
fn speed_refine_physical_slot_rows_match_full_and_ragged_prefixes_cpu() {
    let device=Device::cpu().autodiff();
    let Fixture{head,plan,cache,context,domains,reference,hidden,relations}=fixture(&device);
    let mut call=head.step(&plan,&plan.tensors(&device),&cache,&context,&relations,
        &domains,&hidden,&reference).unwrap().call;
    // Exercise the common one-document-per-row mappings and a non-prefix layout.
    call.rows=2;
    call.queries=2;
    call.potentials=call.potentials.map(|scores| {
        let classes=scores.dims()[2];
        scores.expand([2,2,classes])
    });
    let upstream=float(vec![1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0],[2,2,2],&device);
    for last_slots in [vec![0,1],vec![0],vec![1],vec![]] {
        call.documents=vec![ChainDocument{row:0,source_document:0,slots:vec![0,1]},
            ChainDocument{row:1,source_document:0,slots:last_slots}];
        call.counts=call.documents.iter().map(|document|document.slots.len()).collect();
        let data=vec![0.5,-0.5,2.0,-2.0,3.0,-3.0,f32::NAN,f32::INFINITY];
        let data=if call.counts[1]==2 {let mut data=data;data[6]=4.0;data[7]=-4.0;data} else {data};
        let input=float(data.clone(),[2,2,2],&device).require_grad();
        let mut expected=vec![f32::NEG_INFINITY;8];
        let mut expected_gradient=vec![0.0;8];
        let gradient=values(&upstream);
        for (row,document) in call.documents.iter().enumerate() {
            for (slot,&physical) in document.slots.iter().enumerate() {
                let source=2*(2*row+slot);
                let target=2*(2*document.row+physical);
                expected[target..target+2].copy_from_slice(&data[source..source+2]);
                expected_gradient[source..source+2].copy_from_slice(&gradient[target..target+2]);
            }
        }
        let output=call.to_rows_with_fill(input.clone(),f32::NEG_INFINITY);
        assert_eq!(values(&output),expected);
        let output=call.to_rows_with_fill(input.clone(),0.0);
        let gradients=(output*upstream.clone()).sum().backward();
        assert_eq!(values(&input.grad(&gradients).unwrap()),expected_gradient);
    }
}

#[test]
fn prepared_extraction_source_matches_fresh_tables_and_count_pools_cpu() {
    let device=Device::cpu();
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).init(&device);
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,1],vec![1]],3),&device);
    let source=float((0..12).map(|i|(i as f32 * 0.3).sin()).collect(),[2,3,2],&device);
    let relays=float((0..48).map(|i|(i as f32 * 0.2).cos()).collect(),[3,2,4,2],&device);
    let relations=float(vec![0.1,-0.2,0.3,0.7,-0.8,0.6],[3,2],&device);
    let source_plan=SlotPlan::queries(&layout.host,&[vec![1,1],vec![1]]).unwrap();
    let source_context=SourcePointerContext::new(&source_plan,source.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"é",token_offsets:&[(0,2)]},
        crate::pointer::SourcePointerDocument{row:1,document:0,first_token:0,text:"c",token_offsets:&[(0,1)]},
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,Some(relays),&layout);
    let priors=[(1,0),(0,1),(0,0)].map(|(row,document)|{
        let mut prior=CountPriorInput::new(row,document,"klue","en",100,5);
        prior.context.level=0.5;
        prior
    });
    let mut prepared=cache.clone();
    head.prepare_extraction_source(&mut prepared,&source_context,&relations,&priors).unwrap();
    let frozen=prepared.prepared_extraction.as_ref().unwrap();
    for counts in [vec![vec![2,0],vec![1]],vec![vec![0,1],vec![2]]] {
        let plan=SlotPlan::queries(&layout.host,&counts).unwrap();
        let context=source_context.with_plan(&plan).unwrap();
        let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,&device);
        let reference=FieldReference::new(&plan,&context).unwrap();
        let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
        let slots=plan.tensors(&device);
        let run=|cache:&TripletSourceCache|head.step_with_count_inputs(&plan,&slots,cache,&context,&relations,
            &domains,&state,&reference,&priors).unwrap().0;
        let fresh=run(&cache);
        let cached=run(&prepared);
        assert_eq!(fresh.call.documents(),cached.call.documents());
        for (fresh,cached) in fresh.call.tables.iter().zip(&cached.call.tables) {
            assert_eq!(values(fresh),values(cached));
        }
        let evidence=state.to_chain_evidence(fresh.call.documents());
        assert_eq!(values(&fresh.call.log_evidence(&evidence)),values(&cached.call.log_evidence(&evidence)));
        let fresh_count=head.count_law_inputs(&plan,&context,&fresh,&state,&priors).unwrap();
        let cached_count=head.count_law_inputs_at(&plan,&context,&cached,&state,&priors,None,Some(frozen)).unwrap();
        for (fresh,cached) in fresh_count.iter().zip(cached_count) {
            assert_eq!(values(&fresh.pooled),values(&cached.pooled));
            assert_eq!(fresh.measures,cached.measures);
        }
    }
}

/// T14: one row of potentials and gates for every slot; EMPTY has a potential and ⊥
/// is no endpoint value; zero gate outputs at initialisation.
fn head_shapes(device:&Device) {
    let fixture=fixture(device);let outputs=fixture.run(&fixture.hidden);let heads=&outputs.heads;
    let width=fixture.context.none+1;
    assert_eq!(heads.relation_log_potential.dims(),[1,2,LABELS]);
    let relation=values(&heads.relation_log_potential);
    for slot in 0..2 {
        assert!(relation[slot*LABELS+NO_RELATION].is_finite(),"ordinary EMPTY potential");
        assert!(relation[slot*LABELS..slot*LABELS+NO_RELATION].iter().all(|v|v.is_finite()));
    }
    for endpoint in &heads.endpoint_log_potential {assert_eq!(endpoint.dims(),[1,2,width],"tokens and NONE, no ⊥");}
    assert_eq!(heads.transition_log_gates.dims(),[1,2,GROUPS,GROUPS]);
    assert_eq!(heads.initial_log_gates.dims(),[1,2,GROUPS]);
    for gates in [values(&heads.transition_log_gates),values(&heads.initial_log_gates)] {
        assert!(gates.iter().all(|&gate|gate==0.0),"zero gates give W and ρ");
    }
    assert!(heads.virtual_evidence.is_none()&&outputs.soft_mask_strength.is_none(),"call 1 has no soft input");
    assert_eq!(heads.byte_conditionals.queries.dims()[..2],[4,2]);
}
#[test]
fn head_shapes_cube_cpu() {head_shapes(&Device::cpu());}

#[test]
fn h149_wiring_step_matches_shared_circuit_at_zero_residual_cpu() {
    let device=Device::cpu();
    let mut fixture=fixture(&device);
    set(fixture.head.gate_head.transition.bias.as_mut().unwrap(),float(vec![0.4,-0.5,-0.2,0.3],[4],&device));
    let step=fixture.head.step(&fixture.plan,&fixture.plan.tensors(&device),&fixture.cache,&fixture.context,
        &fixture.relations,&fixture.domains,&fixture.hidden,&fixture.reference).unwrap();
    let typed=&step.call;
    let mut shared=fixture.head.chain_circuit.call(&fixture.context,&step.heads);
    assert_eq!(typed.gates.dims(),[1,2,5,GROUPS,GROUPS]);
    assert_eq!(values(&typed.gates),values(&shared.gates.clone().expand([1,2,5,GROUPS,GROUPS])));
    let states=fixture.head.chain_circuit.states();
    let shared_weights=shared.log_transition.clone().unsqueeze_dim::<3>(0).expand([5,states,states]);
    assert_eq!(values(typed.role_log_transitions.as_ref().unwrap()),values(&shared_weights));
    shared.role_log_transitions=None;

    let condition=[ChainEvidence::hidden(2)];
    let mut target=condition.clone();
    target[0].fields[0][RELATION]=FieldEvidence::Values(vec![0]);
    target[0].fields[0][1]=FieldEvidence::EndpointValues(vec![PointerEndpoint{token:0,byte_offset:0}]);
    target[0].fields[1][RELATION]=FieldEvidence::Values(vec![1]);
    target[0].fields[1][4]=FieldEvidence::EndpointValues(vec![PointerEndpoint{token:1,byte_offset:1}]);
    close_named("typed warm-start event",&values(&typed.event_nll(&target,&condition)),
        &values(&shared.event_nll(&target,&condition)),1e-6);
}

#[test]
fn h149_wiring_step_differentiates_neural_gates_and_excludes_intrinsic_weights_cpu() {
    let device=Device::cpu().autodiff();
    let mut fixture=fixture(&device);
    set(&mut fixture.head.chain_circuit.endpoint_projection[0].weight,
        float(vec![1.0,1.2,-1.0,-0.8,-0.4,-0.3,0.5,0.6],[2,4],&device));
    let step=fixture.head.step(&fixture.plan,&fixture.plan.tensors(&device),&fixture.cache,&fixture.context,
        &fixture.relations,&fixture.domains,&fixture.hidden,&fixture.reference).unwrap();
    let condition=[ChainEvidence::hidden(2)];
    let mut target=condition.clone();
    target[0].fields[0][RELATION]=FieldEvidence::Values(vec![0]);
    target[0].fields[0][1]=FieldEvidence::EndpointValues(vec![PointerEndpoint{token:0,byte_offset:0}]);
    let loss=step.call.event_nll(&target,&condition);
    assert!(values(&loss)[0].is_finite());
    let gradients=loss.sum().backward();
    let circuit=&fixture.head.chain_circuit;
    let gates=circuit.transition_gate_delta.bias.as_ref().unwrap().grad(&gradients).expect("typed gate gradient");
    assert!(circuit.transition.grad(&gradients).is_none());
    let gradient=values(&gates);
    assert!(gradient.iter().all(|value|value.is_finite()));
    assert!(gradient.iter().any(|value|value.abs()>1e-5));
}

/// μ preserves the complete field marginal, EMPTY/⊥ included;
/// λ reads the entropy of the full marginal; the byte expectation stays inside μ's tokens.
fn full_support_soft_mask(device:&Device) {
    let fixture=fixture(device);let outputs=fixture.run(&fixture.hidden);
    let marginals=fixture.marginals();
    let mask=fixture.soft_mask(&marginals,&outputs.heads.byte_conditionals);
    let relation=values(&mask.relation);
    // Slot 0 full law (0.6, 0.3, EMPTY 0.1): all three kept; slot 1 (0.5, 0.1, 0.4): all three kept.
    close_named("relation μ",&relation,&[0.6,0.3,0.1,0.5,0.1,0.4],1e-6);
    let width=fixture.context.none+1;
    for field in 0..4 {
        let token=values(&mask.token[field]);let inactive=values(&mask.inactive);
        for slot in 0..2 {
            let row=&token[slot*width..(slot+1)*width];
            let kept=row.iter().filter(|&&v|v>0.0).count()+usize::from(inactive[slot*4+field]>0.0);
            assert_eq!(kept,row.iter().filter(|&&v|v>0.0).count()+1,"inactive mass is retained");
            close_named("μ sums to one",&[row.iter().sum::<f32>()+inactive[slot*4+field]],&[1.0],1e-5);
        }
        let bytes=values(&mask.byte);let classes=fixture.context.byte_classes;
        let mass:f32=bytes[field*classes..(field+1)*classes].iter().sum();
        // NONE has no byte inside a token; every real token of μ carries its whole mass.
        assert!(mass>0.0&&mass<=row_mass(&token[..width])+1e-5,"byte expectation stays inside μ's tokens");
        // Slot 0 retains positive 0.9 and inactive 0.1 without truncation.
        close_named("inactive μ",&[inactive[field]],&[0.1],1e-6);
    }
    let full=|p:&[f32]|-p.iter().filter(|&&v|v>0.0).map(|&v|v*v.ln()).sum::<f32>();
    close_named("relation entropy of the full law",&values(&mask.entropy)[..1],&[full(&[0.6,0.3,0.1])],1e-5);
    let soft=fixture.hidden.clone().with_soft_mask(mask.clone());
    let read=fixture.run(&soft);
    let entropy=values(&mask.entropy);
    // Compare λ/ω_s so the tolerance also checks the small initial endpoint weights.
    let (expected,scales):(Vec<f32>,Vec<f64>)=entropy.iter().enumerate().map(|(index,&h)|{
        let [scale,steepness,centre]=SOFT_MASK_INITIAL[usize::from(index%5>0)];
        ((1.0/(1.0+(-steepness*(-(h as f64)-centre)).exp())) as f32,scale)}).unzip();
    let relative=values(read.soft_mask_strength.as_ref().unwrap()).iter().zip(&scales).map(|(&lambda,&scale)|(lambda as f64/scale) as f32)
        .collect::<Vec<_>>();
    close_named("λ is S1 Eq.(3) at the initialisation",&relative,&expected,1e-4);
}
fn row_mass(row:&[f32])->f32 {row.iter().sum()}
#[test]
fn full_support_soft_mask_cube_cpu() {full_support_soft_mask(&Device::cpu());}

#[test]
fn relation_soft_mask_starts_with_a_trainable_scale_cpu() {
    let device=Device::ndarray().autodiff();
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).init(&device);
    let relation=&head.soft_mask_relation;
    let [scale,_,centre]=soft_mask_scalars(relation);
    assert_eq!(values(&scale),[0.5]);
    let entropy=centre.neg().detach().reshape([1,1,1]);
    let strength=soft_mask_strength(relation,entropy);
    assert_eq!(values(&strength),[0.25]);
    let gradients=strength.sum().backward();
    let gradient=relation[0].grad(&gradients).expect("relation scale gradient");
    assert_eq!(values(&gradient),[0.125]);
}

#[test]
fn soft_evidence_strength_keeps_growing_cpu() {
    let device=Device::ndarray().autodiff();
    let raw=float(vec![12.0,13.0],[2],&device).require_grad();
    let strength=soft_evidence_strength(raw.clone());
    let strengths=values(&strength);
    assert!(strengths[1]>strengths[0]&&strengths[0]>=12.0);
    let gradients=strength.sum().backward();
    let gradient=values(&raw.grad(&gradients).expect("soft evidence gradient"));
    assert!(gradient.iter().all(|&slope|slope.is_finite()&&slope>0.0));
}

/// A hidden field receives a mask or a soft mixture. A revealed field reads its value. Closing
/// the mixture for the sign test still lets the circuit read soft evidence from the full law.
fn two_pass_input_and_soft_evidence(device:&Device) {
    let mut fixture=fixture(device);
    // Give the endpoint mixture enough weight to check its evidence factors.
    set(&mut fixture.head.soft_mask_endpoint[0],float(vec![0.0],[1],device));
    let mut marginals=fixture.marginals();
    // Slot 0 has no NONE mass; slot 1 has positive NONE mass. The source tokens
    // share the boundary between "aé" and "x".
    marginals.endpoints[0]=float(vec![0.6,0.3,0.0,0.1, 0.3,0.1,0.2,0.4],[1,2,4],device);
    let base=fixture.run(&fixture.hidden);
    let mask=fixture.soft_mask(&marginals,&base.heads.byte_conditionals);
    let soft=fixture.hidden.clone().with_soft_mask(mask.clone());
    let read=fixture.run(&soft);
    assert!(values(&read.hidden).iter().zip(values(&base.hidden)).any(|(a,b)|(a-b).abs()>1e-6),"the soft mask is read");
    let closed=fixture.run(&fixture.hidden.clone().with_soft_mask(mask.clone().with_input_closed()));
    close_named("closed input is pure E_MASK",&values(&closed.hidden),&values(&base.hidden),1e-6);
    assert!(closed.soft_mask_strength.is_some()&&closed.heads.virtual_evidence.is_some(),"λ stays the evidence strength");
    let factors=read.heads.virtual_evidence.clone().unwrap();
    let lambda0=values(read.soft_mask_strength.as_ref().unwrap());
    let relation_reference=|alpha0:f32,alpha1:f32| {
        [[0.6f64,0.3,0.1],[0.5,0.1,0.4]].into_iter().zip([alpha0,alpha1]).flat_map(|(m,alpha)| {
            let alpha=f64::from(alpha);
            let positive=m[0]+m[1];
            let centre=m[..2].iter().map(|&m|(m/positive).powf(1.0+alpha)).sum::<f64>().ln();
            [((alpha*m[0].ln())-centre) as f32,((alpha*m[1].ln())-centre) as f32,(alpha*m[2].ln()) as f32]
        }).collect::<Vec<_>>()
    };
    close_named("κ starts at unit strength",&values(&factors.relation),&relation_reference(lambda0[0],lambda0[5]),1e-5);
    set(&mut fixture.head.soft_evidence,float(vec![0.5,-0.25],[2],device));
    let kappa=|x:f32| x.exp().ln_1p();
    let (kr,ke)=(kappa(0.5),kappa(-0.25));
    let read=fixture.run(&soft);let lambda=values(read.soft_mask_strength.as_ref().unwrap());
    let factors=read.heads.virtual_evidence.unwrap();
    let relation=values(&factors.relation);
    close_named("relation factor",&relation,&relation_reference(kr*lambda[0],kr*lambda[5]),1e-5);
    let endpoint=values(&factors.endpoints.canonical[0]);
    let canonical=values(&fixture.canonical(&marginals,&base.heads.byte_conditionals).log_endpoints[0].clone().exp());
    let support=fixture.reference.maximum_support();
    for slot in 0..2 {
        let inactive_idx=fixture.reference.inactive_index(slot);
        let alpha=ke*lambda[slot*5+1];
        let pos_total:f32=(0..support).filter(|&i|i!=inactive_idx).map(|i|canonical[slot*support+i]).sum();
        let pos_masses:Vec<f32>=(0..support).map(|i|if i==inactive_idx||pos_total==0.0 {0.0} else {canonical[slot*support+i]/pos_total}).collect();
        let min_pos_log=pos_masses.iter().copied().filter(|&m|m>0.0).map(f32::ln).fold(0.0f32,f32::min);
        let renyi_log_z=pos_masses.iter().copied().filter(|&m|m>0.0).map(|m|m.powf(1.0+alpha)).sum::<f32>().ln();
        for point in fixture.reference.legal_pairs(slot) {
            let index=fixture.reference.canonical_index(slot,*point).unwrap();
            let mass=pos_masses[index];
            let log_m=if mass==0.0 {min_pos_log-std::f32::consts::LN_2} else {mass.ln()};
            let expected=alpha*log_m-renyi_log_z;
            let actual=endpoint[slot*support+index];
            close_named("canonical byte factor",&[actual],&[expected],1e-5);
        }
        let boundary=fixture.reference.boundary_index(slot,3).unwrap();
        assert_eq!(fixture.reference.aliases(slot,boundary).len(),2);
    }
    let mut revealed=soft.clone();revealed.reveal(0,0,1).unwrap();
    assert_eq!(values(fixture.run(&revealed).soft_mask_strength.as_ref().unwrap())[0],0.0,"a revealed field reads its value");
    let absent=fixture.hidden.clone().with_soft_mask(mask.kept(&[false,true]));
    let lambda=values(fixture.run(&absent).soft_mask_strength.as_ref().unwrap());
    assert!(lambda[..5].iter().all(|v|*v==0.0)&&lambda[5..].iter().all(|v|*v>0.0),"no soft mask is pure E_MASK");
    let released = mask.kept(&[false,true]).with_rows_of(&mask, &[[false,true,true,false,false],[false;5]]);
    let released_input = fixture.run(&fixture.hidden.clone().with_soft_mask(released));
    let lambda = values(released_input.soft_mask_strength.as_ref().unwrap());
    assert_eq!([lambda[0], lambda[3], lambda[4]], [0.0; 3]);
    assert!(lambda[1..3].iter().chain(&lambda[5..]).all(|&strength| strength > 0.0));
    let factors = released_input.heads.virtual_evidence.unwrap();
    assert!(values(&factors.relation)[..fixture.relations.dims()[0]].iter().all(|&factor| factor == 0.0));
    let replaced=mask.kept(&[false,true]).with_rows_of(&mask,&[[true;5],[false;5]]);
    close_named("replaced rows read the other mask",&values(&replaced.relation),&values(&mask.relation),0.0);
}
#[test]
fn two_pass_input_and_soft_evidence_cube_cpu() {two_pass_input_and_soft_evidence(&Device::cpu());}

/// Messages between slots stay inside their document; a supplied field of one document never
/// moves another document's slots.
fn graph_messages_respect_documents(device:&Device) {
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],4),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2,1]]).unwrap().with_slot_padding(5);
    let source=float((0..16).map(|i|(i as f32*0.3).sin()).collect(),[1,4,4],device);
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"cd",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,None,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let assignment=FieldAssignment{relation:1,endpoints:[point(0,0),point(0,1),point(1,0),point(1,1)]};
    let changed=hidden.clone().with_supplied(&[Some(FieldConstraint{values:assignment,known:[true,false,false,false,false]}),
        None,None,None,None],&reference,&domains).unwrap();
    let definitions=float(vec![1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0],[3,4],device);
    let slots=plan.tensors(device);
    let run=|state:&MaskedState|head.outputs(&plan,&slots,&cache,&context,&definitions,&domains,state,&reference,None).unwrap();
    let a=values(&run(&hidden).hidden);let b=values(&run(&changed).hidden);
    assert!(a[4..8].iter().zip(&b[4..8]).any(|(a,b)|(a-b).abs()>1e-6),"a slot reads another slot of its document");
    close_named("document boundaries hold",&a[8..],&b[8..],5e-6);

}
#[test]
fn graph_messages_respect_documents_cube_cpu() {graph_messages_respect_documents(&Device::cpu());}

/// T11: the attached pass's revealed fields carry no gradient on their potentials; hidden target
/// fields do (S2 A.1 "gradients on observed evidence are masked").
fn revealed_potentials_get_no_gradient(device:&Device) {
    let device=device.clone().autodiff();
    let fixture=fixture(&device);
    let mut state=fixture.hidden.clone();state.reveal(0,0,1).unwrap();
    let mut heads=fixture.run(&state).heads;
    let leaf=|value:Tensor<3>|value.detach().require_grad();
    heads.relation_log_potential=leaf(heads.relation_log_potential);
    heads.endpoint_log_potential=heads.endpoint_log_potential.map(leaf);
    let call=fixture.head.chain_circuit.call(&fixture.context,&heads);
    let condition=state.to_chain_evidence(call.documents());
    let mut target=condition.clone();
    target[0].fields[0][1]=crate::chain_circuit::FieldEvidence::Values(vec![0]);
    target[0].fields[1][0]=crate::chain_circuit::FieldEvidence::Values(vec![0]);
    let gradients=call.event_nll(&target,&condition).sum().backward();
    let relation=values(&heads.relation_log_potential.grad(&gradients).expect("relation potential gradient"));
    assert!(relation[..LABELS].iter().all(|&g|g==0.0),"the revealed relation of slot 0 has no gradient: {relation:?}");
    assert!(relation[LABELS..].iter().any(|&g|g!=0.0),"the hidden target relation of slot 1 learns");
    let subject=values(&heads.endpoint_log_potential[0].grad(&gradients).expect("endpoint potential gradient"));
    let width=fixture.context.none+1;
    assert!(subject[..width].iter().any(|&g|g!=0.0),"the hidden target subject start of slot 0 learns");
}
#[test]
fn revealed_potentials_get_no_gradient_cube_cpu() {revealed_potentials_get_no_gradient(&Device::cpu());}

/// T10: on the toy chain, App. E's bound L·Eq.(7) ≤ ELBO (S2 Eq.(17)–(21)) with L = n, the
/// document's fixed variable count: n·E_t[w(t)(−log p(x₀^{M_t} | x_t))] by quadrature over t and
/// exact enumeration over masks is at least −log p(x₀), for an exhaustive document (five fields and
/// local EMPTY) and a partial one (five fields and a checked-negative event). Training weighs by w(t) alone (Eq.(7));
/// L belongs to the bound and drops out as in S2.
#[test]
fn eq7_bounds_the_target_likelihood_on_the_toy_chain() {
    use crate::chain_circuit::{ChainEvidence,FieldEvidence,TupleSet};
    use crate::chain_oracle::Toy;
    let toy=Toy::random(7,2,2,1,3,2,false);
    let fact=[1,0,1,1,0];
    // Each variable adds its evidence to a document's evidence.
    type Variable=Box<dyn Fn(&mut ChainEvidence)>;
    for exhaustive in [true,false] {
        let mut variables=(0..5).map(|field|Box::new(move |evidence:&mut ChainEvidence|
            evidence.fields[0][field]=FieldEvidence::Values(vec![fact[field]])) as Variable).collect::<Vec<_>>();
        variables.push(if exhaustive {Box::new(|evidence:&mut ChainEvidence|evidence.fields[1][0]=FieldEvidence::Values(vec![0]))} else {
            let negative=TupleSet {relations:vec![2],subjects:vec![[crate::pointer::PointerEndpoint {token:0,byte_offset:0};2]],objects:vec![[crate::pointer::PointerEndpoint {token:1,byte_offset:0};2]]};
            Box::new(move |evidence:&mut ChainEvidence|{evidence.absent=vec![negative.clone()];})
        });
        let n=variables.len();
        let evidence=|revealed:&dyn Fn(usize)->bool|{let mut evidence=ChainEvidence::hidden(2);
            for (index,variable) in variables.iter().enumerate() { if revealed(index) {variable(&mut evidence);} }
            evidence};
        let hidden=ChainEvidence::hidden(2);
        let full=toy.tree_log_mass(&evidence(&|_|true),&hidden);
        // Mask terms grouped by size: Σ over masks of size k of −log p(x₀^M | x₀^{¬M}).
        let mut by_size=vec![0.0;n+1];
        for mask in 0..1usize<<n {
            let condition=evidence(&|index|mask>>index&1==0);
            by_size[mask.count_ones() as usize]+=toy.tree_log_mass(&condition,&hidden)-full;
        }
        let points=4000;
        let bound=(0..points).map(|index|{let t=(index as f64+0.5)/points as f64;
            (1..=n).map(|k|t.powi(k as i32)*(1.0-t).powi((n-k) as i32)*by_size[k]).sum::<f64>()*n as f64/t}).sum::<f64>()/points as f64;
        assert!(full.is_finite()&&bound>=-full-1e-6,"Eq.(7) bound {bound} below −log p(x₀) {}",-full);
    }
}

/// Compare the circuit's token/byte marginal with the independently computed complete endpoint
/// potential ψ(t)·P(b|t), including NONE's single outcome.
fn bytes_follow_the_joint(device:&Device) {
    use crate::chain_circuit::ChainEvidence;
    let fixture=fixture(device);let step=fixture.head.step(&fixture.plan,&fixture.plan.tensors(device),
        &fixture.cache,&fixture.context,&fixture.relations,&fixture.domains,&fixture.hidden,&fixture.reference).unwrap();
    let call=&step.call;let states=call.log_initial.dims()[0];let groups=GROUPS;let block=states/groups;let width=fixture.context.none+1;let classes=fixture.context.byte_classes;
    let aliases=values(&call.canonical_field_marginals(&[ChainEvidence::hidden(2)],&fixture.reference).unwrap().log_aliases[0].clone().exp());
    let outside=values(&fixture.context.byte_outside.clone().float());
    let outside=&outside;
    let pairs=(0..fixture.context.none).flat_map(|t|(0..classes).filter(move |&b|outside[t*classes+b]<0.5).map(move |b|(t,b))).collect::<Vec<_>>();
    let queries=values(&step.heads.byte_conditionals.queries);
    let source=values(&step.heads.byte_conditionals.source);
    let mut log_byte=Vec::with_capacity(pairs.len());
    for t in 0..fixture.context.none {
        let logits:Vec<_>=pairs.iter().filter(|(token,_)|*token==t)
            .map(|&(_,b)|f64::from(queries[b])+f64::from(source[t*classes+b])).collect();
        let max=logits.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        let z=max+logits.iter().map(|&x|(x-max).exp()).sum::<f64>().ln();
        log_byte.extend(logits.into_iter().map(|x|x-z));
    }
    let drawn:Vec<_>=pairs.iter().map(|&(t,b)|f64::from(aliases[t*classes+b]))
        .chain([f64::from(aliases[fixture.context.none*classes])]).collect();
    // Independent f64 sum over the relation and endpoint latent states. All later
    // hidden fields sum to one; local EMPTY cannot emit a positive endpoint.
    let initial=values(&call.log_initial);let initial_gates=values(&call.initial_gates);
    let mut rho=(0..states).map(|z|(f64::from(initial[z])+f64::from(initial_gates[z])).exp()).collect::<Vec<_>>();
    let total=rho.iter().sum::<f64>();for value in &mut rho {*value/=total;}
    let relation_potential=values(&call.potentials[0]);let relation_table=values(&call.tables[0]);
    for z in 0..states {let weights=(0..LABELS).map(|r|(f64::from(relation_potential[r])+f64::from(relation_table[r*states+z])).exp()).collect::<Vec<_>>();
        rho[z]*=weights.iter().enumerate().filter(|(r,_)|*r!=NO_RELATION).map(|(_,v)|v).sum::<f64>()/weights.iter().sum::<f64>();}
    let weights=values(&call.role_log_transitions.as_ref().unwrap().clone().narrow(0,1,1));
    let gates=values(&call.gates.clone().narrow(2,1,1));let mut entry=vec![0.0;states];
    for from in 0..states {let row=(0..states).map(|to|(f64::from(weights[from*states+to])+f64::from(gates[(from/block)*groups+to/block])).exp()).collect::<Vec<_>>();
        let total=row.iter().sum::<f64>();for to in 0..states {entry[to]+=rho[from]*row[to]/total;}}
    let table=values(&call.tables[1]);let psi=values(&step.heads.endpoint_log_potential[0]);
    let normalizer=(0..states).map(|z|pairs.iter().enumerate().map(|(i,&(t,_))|
        (f64::from(psi[t])+log_byte[i]+f64::from(table[t*states+z])).exp()).sum::<f64>()
        +(f64::from(psi[width-1])+f64::from(table[(width-1)*states+z])).exp()).collect::<Vec<_>>();
    let expected=pairs.iter().enumerate().map(|(i,&(t,_))|(0..states).map(|z|entry[z]
        *(f64::from(psi[t])+log_byte[i]+f64::from(table[t*states+z])).exp()/normalizer[z]).sum::<f64>())
        .chain([ (0..states).map(|z|entry[z]*(f64::from(psi[width-1])+f64::from(table[(width-1)*states+z])).exp()/normalizer[z]).sum::<f64>() ]).collect::<Vec<_>>();
    for (actual,expected) in drawn.iter().zip(&expected){assert!((actual-expected).abs()<2e-5,"{actual} vs {expected}");}
    assert_eq!(drawn.len(),expected.len());
}
#[test]
fn bytes_follow_the_joint_cube_cpu() {bytes_follow_the_joint(&Device::cpu());}

/// Soft evidence reads the circuit's log masses. A legal value whose probability lies below f32's
/// range (e^-300) keeps that log mass: it ends below a value of probability about 1e-3 instead of
/// taking the neutral factor of an impossible value, and EMPTY on a confident positive slot stays
/// penalised. Every legal value keeps a finite, negative factor.
fn underflowed_legal_values_stay_below_unlikely_ones(device:&Device) {
    use crate::chain_circuit::ChainEvidence;
    let fixture=fixture(device);
    let mut heads=fixture.run(&fixture.hidden).heads;
    let (far,unlikely)=(-300.0f32,1e-3f32.ln());
    // Slot 0: relation 0 sure, relation 1 at about 1e-3, EMPTY far below. Slot 1: relation 1 far below.
    heads.relation_log_potential=float(vec![0.0,unlikely,far, 0.0,far,0.0],[1,2,LABELS],device);
    // Subject start: slot 1's second token far below its first.
    let width=fixture.context.none+1;
    heads.endpoint_log_potential[0]=float(vec![0.0,unlikely,unlikely, 0.0,far,unlikely],[1,2,width],device);
    let call=fixture.head.chain_circuit.call(&fixture.context,&heads);
    let marginals=call.canonical_field_marginals(&[ChainEvidence::hidden(2)],&fixture.reference).unwrap();
    let mask=SoftMask::from_canonical(&marginals,&fixture.reference,&fixture.context);
    let factors=soft_evidence_factors(&mask,&fixture.reference,&fixture.domains,&Tensor::zeros([1,2,5],device),
        Tensor::ones([1,2,5],device),Tensor::ones([2],device),NO_RELATION).unwrap();
    let relation=values(&factors.relation);
    let unlikely_factor=relation[1];
    assert!(unlikely_factor>1e-5f32.ln()&&unlikely_factor<1e-1f32.ln(),"slot 0's relation 1 is unlikely, not impossible: {unlikely_factor}");
    assert!(relation[LABELS+1]< -250.0,"an underflowed legal relation keeps its log mass: {} (relation 1 at about 1e-3: {unlikely_factor})",relation[LABELS+1]);
    assert!(relation[NO_RELATION]< -250.0,"EMPTY on a confident positive slot stays penalised once in relation: {}",relation[NO_RELATION]);
    let endpoint=values(&factors.endpoints.canonical[0]);
    let support=fixture.reference.maximum_support();
    let legal=fixture.reference.legal_pairs(1).iter().map(|point|
        endpoint[support+fixture.reference.canonical_index(1,*point).unwrap()]).collect::<Vec<_>>();
    assert!(legal.iter().all(|f|f.is_finite()),"every legal endpoint value is finite: {legal:?}");
    assert!(legal.iter().any(|&f|f< -250.0),"slot 1's far token keeps its log mass: {legal:?}");
    assert!(relation.iter().all(|f|f.is_finite())&&endpoint.iter().all(|f|f.is_finite()),"finite factors");
}
#[test]
fn underflowed_legal_values_stay_below_unlikely_ones_cube_cpu() {underflowed_legal_values_stay_below_unlikely_ones(&Device::cpu());}

/// Eq. (11)'s gates are invariant to a constant added to one source group's row (it cancels in the
/// normaliser n): rows moved by ±100, beyond f32's exponential range, give the same law.
fn shifted_gate_rows_keep_the_law(device:&Device) {
    use crate::chain_circuit::ChainEvidence;
    let fixture=fixture(device);
    let heads=fixture.run(&fixture.hidden).heads;
    let base=[0.4f32,-0.7,1.1,0.2, -0.3,0.9,0.0,-1.2];
    let law=|shift:[f32;4]|{
        let mut heads=heads.clone();
        // `[slot, source group, target group]`: both entries of a source group's row move together.
        heads.transition_log_gates=float((0..8).map(|i|base[i]+shift[i/GROUPS]).collect(),[1,2,GROUPS,GROUPS],device);
        let marginals=fixture.head.chain_circuit.call(&fixture.context,&heads).marginals(&[ChainEvidence::hidden(2)]);
        std::iter::once(marginals.relation).chain(marginals.endpoints).flat_map(|law|values(&law)).collect::<Vec<_>>()
    };
    let reference=law([0.0;4]);
    for shift in [[100.0;4],[-100.0;4],[100.0,-100.0,-100.0,100.0]] {
        let shifted=law(shift);
        assert!(shifted.iter().all(|p|p.is_finite()),"rows moved by {shift:?}: {shifted:?}");
        close_named("the law under shifted gate rows",&shifted,&reference,1e-5);
    }
}
#[test]
fn shifted_gate_rows_keep_the_law_cube_cpu() {shifted_gate_rows_keep_the_law(&Device::cpu());}
#[test]
fn zero_slot_document_reaches_the_production_denoiser_cpu() {
    let device=Device::cpu();
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(&device);
    head.count_output.weight=head.count_output.weight.clone().map(|weight|weight.zeros_like());
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::logical(&layout.host,&[vec![Vec::<usize>::new()]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float(vec![0.0,0.1,0.2,0.3,0.4,0.5],[LABELS,2],&device);
    let prior=CountPriorInput::new(0,0,"klue","en",100,2);
    let step=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,&[prior]).unwrap().0;
    assert_eq!(step.hidden.dims(),[1,0,2]);
    assert_eq!(step.call.documents().len(),1);
    assert!(step.call.documents()[0].slots.is_empty());
    let distribution=&step.missing_count_laws.as_ref().unwrap()[0];
    assert_eq!(distribution.n_hat,0);
    let probabilities=values(&distribution.log_probabilities.clone().exp());
    let parameters=values(&distribution.prior_parameters);
    let prior=crate::slot_born::CountPrior{mean:f64::from(parameters[0]),dispersion:f64::from(parameters[1])};
    let weights=prior.missing_log_weights(0.0,1.0,2).unwrap();
    let expected=crate::slot_born::MissingCountLaw::from_log_masses(&weights,0,2,None).unwrap();
    assert!(probabilities.iter().zip(expected.probabilities()).all(|(&actual,&expected)|(f64::from(actual)-expected).abs()<1e-6));
}

#[test]
fn production_count_residual_changes_empty_canvas_birth_decision_cpu() {
    fn linear(input:usize,output:usize,weights:Vec<f32>,device:&Device)->Linear {
        Linear {weight:Param::from_tensor(float(weights,[input,output],device)),
            bias:Some(Param::from_tensor(Tensor::zeros([output],device)))}
    }
    let device=Device::cpu();
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::logical(&layout.host,&[vec![Vec::<usize>::new()]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,None,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float(vec![0.0,0.1,0.2,0.3,0.4,0.5],[LABELS,2],&device);
    let prior=CountPriorInput::new(0,0,"klue","en",100,2);
    // The first Fourier sine is zero at count 0 and positive at counts 1 and 2. Route it to the
    // first latent coordinate so the negative state bias lowers both nonzero count probabilities.
    let value_width=head.count_value_in.weight.dims()[1];
    let mut value_in=vec![0.0;COUNT_VALUE_DIM*value_width];
    let mut value_out=vec![0.0;value_width*COUNT_LATENT];
    value_in[0]=1.0;value_out[0]=1.0;
    head.count_value_in=linear(COUNT_VALUE_DIM,value_width,value_in,&device);
    head.count_value_out=linear(value_width,COUNT_LATENT,value_out,&device);
    let output_weights=vec![0.0;512*COUNT_LATENT];
    head.count_output=linear(512,COUNT_LATENT,output_weights.clone(),&device);
    let base=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,std::slice::from_ref(&prior)).unwrap().0;
    let base_log=base.missing_count_laws.as_ref().unwrap()[0].log_probabilities.clone().into_data()
        .convert::<f64>().to_vec::<f64>().unwrap();
    head.count_output=linear(512,COUNT_LATENT,output_weights,&device);
    head.count_output.bias=Some(Param::from_tensor(float((0..COUNT_LATENT).map(|k|if k==0 {-100.0} else {0.0}).collect(),[COUNT_LATENT],&device)));
    let changed=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,std::slice::from_ref(&prior)).unwrap().0;
    let distribution=&changed.missing_count_laws.as_ref().unwrap()[0];
    let changed_log=distribution.log_probabilities.clone().into_data().convert::<f64>().to_vec::<f64>().unwrap();
    let parameters=values(&distribution.prior_parameters);
    let total=crate::slot_born::CountPrior{mean:f64::from(parameters[0]),dispersion:f64::from(parameters[1])};
    let prior_log=total.missing_log_weights(0.0,1.0,2).unwrap();
    let base_law=crate::slot_born::MissingCountLaw::from_log_masses(&prior_log,0,2,None).unwrap();
    assert!(base_log.iter().zip(base_law.probabilities()).all(|(actual,expected)|(actual.exp()-expected).abs()<1e-6));
    let changed_law=crate::slot_born::MissingCountLaw::from_log_masses(&changed_log,0,2,None).unwrap();
    let base_decision=crate::slot_born::opening_decision(&base_law,0,0,2,1.0).unwrap();
    let changed_decision=crate::slot_born::opening_decision(&changed_law,0,0,2,1.0).unwrap();
    assert!(base_decision.openings>0);
    assert_eq!((changed_decision.openings,changed_decision.tail_cut),(0,0));
    assert!(changed_log.iter().zip(&prior_log).any(|(actual,prior)|(actual-prior).abs()>1e-3));
    // The ceiling bounds the support only: the same counts read the same residual.
    let wider=CountPriorInput::new(0,0,"klue","en",100,4);
    let wide=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,std::slice::from_ref(&wider)).unwrap().0;
    let wide_log=wide.missing_count_laws.as_ref().unwrap()[0].log_probabilities.clone().into_data()
        .convert::<f64>().to_vec::<f64>().unwrap();
    assert_eq!(wide_log.len(),5);
    for m in 1..3 {assert!(((wide_log[m]-wide_log[0])-(changed_log[m]-changed_log[0])).abs()<1e-4,"count {m}");}
    assert_eq!(plan.batch(),1);
}

#[test]
fn wave4b_soft_mask_remaps_log_laws_and_hides_newborns(){
    let device=Device::ndarray();
    let t=|columns:usize|float((1..=4*columns).map(|x|x as f32).collect(),[2,2,columns],&device);
    let mask=SoftMask {relation:t(3),evidence_relation:t(3),token:std::array::from_fn(|_|t(2)),inactive:t(4),
        byte:t(8).reshape([2,2,4,2]),endpoint_interactions:t(8).reshape([2,2,4,2]),evidence_canonical:std::array::from_fn(|_|t(3)),
        entropy:t(5),present:Arc::new(vec![[true; 5], [true; 5], [true; 5], [false; 5]]),input_closed:true};
    let remapped=mask.remap(&[vec![Some(1),None,Some(0)],vec![None,Some(0),None]]);
    assert_eq!(&*remapped.present,&[[true; 5], [false; 5], [true; 5], [false; 5], [true; 5], [false; 5]]);assert!(remapped.input_closed);
    for (old,new) in [(mask.relation,remapped.relation),(mask.evidence_relation,remapped.evidence_relation),(mask.inactive,remapped.inactive),
        (mask.entropy,remapped.entropy),
        (mask.byte.reshape([2,2,8]),remapped.byte.reshape([2,3,8])),
        (mask.endpoint_interactions.reshape([2,2,8]),remapped.endpoint_interactions.reshape([2,3,8]))].into_iter()
        .chain(mask.token.into_iter().zip(remapped.token))
        .chain(mask.evidence_canonical.into_iter().zip(remapped.evidence_canonical)){
        let width=old.dims()[2];let old=values(&old);let new=values(&new);
        for (owner,source) in [Some(1),None,Some(0),None,Some(2),None].into_iter().enumerate(){
            let actual=&new[owner*width..(owner+1)*width];
            match source {Some(source)=>assert_eq!(actual,&old[source*width..(source+1)*width]),None=>assert!(actual.iter().all(|v|*v==0.0))}
        }
    }
}

#[test]
fn h146_soft_evidence_renyi_centering_and_zero_floor_ndarray() {
    let device=Device::ndarray();
    // 1. The factor inputs put legal zeros strictly below the smallest positive log mass,
    // while keeping all-inf rows neutral (0.0) and finite rows exact.
    let logs=float(vec![0.6f32.ln(),0.4f32.ln(),f32::NEG_INFINITY, f32::NEG_INFINITY,f32::NEG_INFINITY,f32::NEG_INFINITY],[1,2,3],&device);
    let legal=crate::plan::boolean(vec![true;6],[1,2,3],&device);
    let floored=values(&evidence_logs(&logs,&legal).values);
    close_named("finite preserved",&floored[..2],&[0.6f32.ln(),0.4f32.ln()],1e-6);
    close_named("legal zero below min",&[floored[2]],&[0.4f32.ln()-std::f32::consts::LN_2],1e-6);
    assert!(floored[2].is_finite()&&floored[2]<floored[1],"legal zero stays finite (D2) and below positive mass");
    close_named("empty row neutral",&floored[3..],&[0.0,0.0,0.0],1e-6);

    // 2. Rényi centering: at fixed point P(v|s) = m^+(v), Σ_v m^+(v) exp(centered(v)) == 1.0 identically,
    // while misaligned P(v|s) != m^+(v) produces multiplier != 1.0 (D3 post-normalization reweighting preserved),
    // and alpha == 0 vanishes identically.
    let fixture=fixture(&device);
    let marginals=fixture.marginals();
    let bytes=ByteConditionals {
        queries:Tensor::zeros([4,2,fixture.context.byte_classes],&device),
        source:Tensor::zeros([1,fixture.context.none+1,fixture.context.byte_classes],&device),
    };
    let mask=fixture.soft_mask(&marginals,&bytes);
    let revealed=Tensor::zeros([1,2,5],&device);
    let zero_factors=soft_evidence_factors(&mask,&fixture.reference,&fixture.domains,&revealed,
        Tensor::zeros([1,2,5],&device),Tensor::ones([2],&device),NO_RELATION).unwrap();
    assert!(values(&zero_factors.relation).iter().all(|&v|v==0.0));
    assert!(values(&zero_factors.endpoints.canonical[0]).iter().all(|&v|v==0.0));

    let factors=soft_evidence_factors(&mask,&fixture.reference,&fixture.domains,&revealed,
        Tensor::ones([1,2,5],&device)*0.8,float(vec![1.2,2.5],[2],&device),NO_RELATION).unwrap();
    let pos=values(&mask.evidence_canonical[0].clone().exp());
    let support=fixture.reference.maximum_support();
    let endpoint=values(&factors.endpoints.canonical[0]);
    for slot in 0..2 {
        let canonical_factor=&endpoint[slot*support..(slot+1)*support];
        let fixed_point_mult:f32=(0..support).map(|i|pos[slot*support+i]*canonical_factor[i].exp()).sum();
        close_named("Rényi fixed-point multiplier == 1",&[fixed_point_mult],&[1.0],1e-5);
        // Peaked P concentrated on the argmax of m^+ gets multiplier > 1 (D3 reweighting intact!).
        let best=(0..support).max_by(|&a,&b|pos[slot*support+a].total_cmp(&pos[slot*support+b])).unwrap();
        assert!(canonical_factor[best].exp()>1.0,"aligned latent state gets >1 reweighting (D3): {}",canonical_factor[best].exp());
    }
}

fn h156_byte_inputs(fixture:&Fixture)->ByteConditionals {
    let device=fixture.context.values.device();
    ByteConditionals {
        queries:Tensor::zeros([4,2,fixture.context.byte_classes],&device),
        source:Tensor::zeros([1,fixture.context.none+1,fixture.context.byte_classes],&device),
    }
}

fn h156_circuit_heads(fixture:&Fixture,log_potential:Tensor<3>,empty:usize,factors:FieldLogFactors)->HeadOutputs {
    let device=log_potential.device();
    let labels=log_potential.dims()[2];
    let width=fixture.context.none+1;
    HeadOutputs {
        relations:Tensor::zeros([labels,2],&device),
        relation_log_potential:log_potential,
        no_relation:empty,
        endpoint_log_potential:std::array::from_fn(|_|Tensor::zeros([1,2,width],&device)
            .mask_fill(fixture.context.outside.clone(),f32::NEG_INFINITY)),
        byte_conditionals:h156_byte_inputs(fixture),
        transition_log_gates:Tensor::zeros([1,2,GROUPS,GROUPS],&device),
        initial_log_gates:Tensor::zeros([1,2,GROUPS],&device),
        virtual_evidence:Some(factors),
    }
}

#[test]
fn h156_renyi_preserves_uniform_relation_presence_cpu() {
    let device=Device::ndarray();
    let fixture=fixture(&device);
    let mut mask=fixture.soft_mask(&fixture.marginals(),&h156_byte_inputs(&fixture));
    let lambda=float(vec![0.5,0.0,0.0,0.0,0.0].repeat(2),[1,2,5],&device);
    let revealed=Tensor::zeros([1,2,5],&device);
    let evidence=[ChainEvidence::hidden(2)];
    for positives in [20usize,50] {
        let half=0.5f32.ln();
        let mut row=vec![half-(positives as f32).ln();positives];
        row.push(half);
        let log_mass=float(row.repeat(2),[1,2,positives+1],&device);
        mask.relation=log_mass.clone().exp();
        mask.evidence_relation=log_mass.clone();
        let domains=RelationDomains::all(&fixture.plan,positives+1,positives,&device);
        let factors=soft_evidence_factors(&mask,&fixture.reference,&domains,&revealed,lambda.clone(),
            Tensor::ones([2],&device),positives).unwrap();
        close_named("uniform identity has no leftover weight",&values(&factors.relation),
            &vec![0.5*half;2*(positives+1)],2e-6);
        let heads=h156_circuit_heads(&fixture,log_mass,positives,factors);
        let call=fixture.head.chain_circuit.call(&fixture.context,&heads);
        let posterior=call.evidence_posterior(&evidence);
        close_named("half EMPTY from the conditioned circuit",&values(&call.field_marginals(&posterior).empty),
            &[0.5,0.5],4e-6);
    }
}

#[test]
fn h156_zero_alpha_is_neutral_with_nonuniform_gradients_cpu() {
    let device=Device::ndarray().autodiff();
    let fixture=fixture(&device);
    let mask=fixture.soft_mask(&fixture.marginals(),&h156_byte_inputs(&fixture)).for_device(true);
    let alpha=Tensor::<3>::zeros([1,2,5],&device).require_grad();
    let revealed=float([0.0;5].into_iter().chain([1.0;5]).collect(),[1,2,5],&device);
    let factors=soft_evidence_factors(&mask,&fixture.reference,&fixture.domains,&revealed,alpha.clone(),
        Tensor::ones([2],&device),NO_RELATION).unwrap();
    assert!(values(&factors.relation).iter().all(|&value|value==0.0));
    assert!(factors.endpoints.canonical.iter().all(|field|values(field).iter().all(|&value|value==0.0)));
    let width=fixture.reference.maximum_support();
    let probabilities=values(&mask.evidence_canonical[0].clone().exp());
    let (best,&mass)=probabilities[..width].iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap();
    let mean_log=probabilities[..width].iter().copied().filter(|&p|p>0.0)
        .map(|p|f64::from(p)*f64::from(p).ln()).sum::<f64>();
    let expected_endpoint=(f64::from(mass).ln()-mean_log) as f32;
    let expected_relation=(0.6f64.ln()-(2.0/3.0)*((2.0f64/3.0).ln())-(1.0/3.0)*((1.0f64/3.0).ln())) as f32;
    let objective=factors.relation.slice([0..1,0..2,0..1]).sum()
        +factors.endpoints.canonical[0].clone().slice([0..1,0..2,best..best+1]).sum();
    let gradients=values(&alpha.grad(&objective.backward()).unwrap());
    assert!(expected_relation.abs()>0.01&&expected_endpoint.abs()>0.01);
    close_named("zero-alpha adjoints",&gradients,&[expected_relation,expected_endpoint,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],2e-6);
}

#[test]
fn h156_extreme_relation_tail_and_legal_zero_stay_recoverable_cpu() {
    use crate::chain_circuit::ChainUniforms;
    let device=Device::ndarray();
    let fixture=fixture(&device);
    let mut mask=fixture.soft_mask(&fixture.marginals(),&h156_byte_inputs(&fixture));
    let inf=f32::NEG_INFINITY;
    let half=0.5f32.ln();
    let log=float(vec![half,-2000.0,inf,half,inf, inf,inf,inf,0.0,inf],[1,2,5],&device);
    mask.relation=log.clone().exp();
    mask.evidence_relation=log;
    let withheld=mask.kept(&[false,true]);
    assert_eq!(&values(&withheld.evidence_relation)[..5],&[0.0;5]);
    let restored=withheld.with_owners_of(&mask,&[true,false]);
    assert_eq!(values(&restored.evidence_relation),values(&mask.evidence_relation));
    let domains=RelationDomains::new(&fixture.plan,&[(0,0,vec![0,1,2,3])],5,3,&device).unwrap();
    let lambda=float(vec![0.5,0.0,0.0,0.0,0.0].repeat(2),[1,2,5],&device);
    let revealed=Tensor::zeros([1,2,5],&device);
    let empty_only=RelationDomains::new(&fixture.plan,&[(0,0,vec![3])],5,3,&device).unwrap();
    let neutral=soft_evidence_factors(&mask,&fixture.reference,&empty_only,&revealed,lambda.clone(),
        Tensor::ones([2],&device),3).unwrap();
    assert_eq!(values(&neutral.relation),vec![0.0;10]);
    let factor=soft_evidence_factors(&mask,&fixture.reference,&domains,&revealed,lambda.clone(),
        Tensor::ones([2],&device),3).unwrap();
    let row=values(&factor.relation);
    assert!(row[2].is_finite()&&row[2]<row[1]&&row[1]< -999.0);
    close_named("true zero stays below the finite tail",&[row[1]-row[2]],&[0.5*std::f32::consts::LN_2],2e-4);
    assert_eq!(row[4],0.0);
    let floor=-0.5*std::f32::consts::LN_2;
    close_named("all-positive-zero branch",&row[5..],&[floor,floor,floor,0.0,0.0],1e-6);

    // At a fresh call the two rare values have comparable base mass.
    let base=float(vec![-3000.0,0.0,0.0,-3000.0,inf, 0.0,0.0,0.0,0.0,inf],[1,2,5],&device);
    let evidence=[ChainEvidence::hidden(2)];
    let heads=h156_circuit_heads(&fixture,base.clone(),3,factor.clone());
    let call=fixture.head.chain_circuit.call(&fixture.context,&heads);
    let pass=call.condition_pass(&evidence);
    let marginals=values(&call.field_marginals(&pass.evidence_posterior()).relation);
    assert!(marginals[1]>0.1&&marginals[2]>0.1);
    assert_eq!(marginals[4],0.0);
    let mut seen=[false;2];
    for seed in 0..16 {
        let draw=call.sample(&pass,&ChainUniforms::from_seed(seed,call.documents()));
        let relation=draw.documents[0].facts[0][0];
        assert!((1..=2).contains(&relation));
        seen[relation-1]=true;
        if seen==[true,true] {break;}
    }
    assert_eq!(seen,[true,true]);
    for (logs,strength) in [(float(vec![half,-1e38,-2.0,half,inf].repeat(2),[1,2,5],&device),9.0),
        (Tensor::full([1,2,5],inf,&device),1.0)] {
        mask.evidence_relation=logs;
        let factors=soft_evidence_factors(&mask,&fixture.reference,&domains,&revealed,lambda.clone(),
            Tensor::ones([2],&device)*strength,3).unwrap();
        for row in values(&factors.relation).chunks_exact(5) {
            assert!(row[..4].iter().all(|value|value.is_nan()));
            assert_eq!(row[4],0.0);
        }
    }
}

impl Fixture {
    /// Independent synthetic token-to-canonical collapse for testing the input mixture, as the
    /// circuit's log laws.
    fn canonical(&self,marginals:&FieldMarginals,bytes:&ByteConditionals)->crate::chain_circuit::CanonicalFieldMarginals {
        let [batch,queries,_]=marginals.relation.dims();let width=self.context.none+1;let classes=self.context.byte_classes;
        let maximum=self.reference.maximum_support();let device=self.context.values.device();
        let query=values(&bytes.queries);let source=values(&bytes.source);let outside=values(&self.context.byte_outside.clone().float());
        let mut aliases=Vec::new();let mut endpoints=Vec::new();
        for field in 0..4 {
            let masses=values(&marginals.endpoints[field]);let mut pointer=vec![0.0;batch*queries*width*classes];let mut canonical=vec![0.0;batch*queries*maximum];
            for owner in 0..batch*queries {
                let row=owner/queries;
                for token in 0..width {
                    let mass=masses[owner*(width+1)+token];
                    let logits=(0..classes).map(|byte|if token==self.context.none {if byte==0 {0.0}else{f32::NEG_INFINITY}}else if outside[(row*width+token)*classes+byte]>0.5 {f32::NEG_INFINITY}else{query[(field*batch*queries+owner)*classes+byte]+source[(row*width+token)*classes+byte]}).collect::<Vec<_>>();
                    let top=logits.iter().copied().fold(f32::NEG_INFINITY,f32::max);let total=logits.iter().map(|x|(x-top).exp()).sum::<f32>();
                    for byte in 0..classes {let value=mass*(logits[byte]-top).exp()/total;pointer[(owner*width+token)*classes+byte]=value;
                        if value>0.0 {let endpoint=crate::pointer::PointerEndpoint {token,byte_offset:byte};let index=self.reference.canonical_index(owner,endpoint).unwrap();canonical[owner*maximum+index]+=value;}
                    }
                }
                canonical[owner*maximum+self.reference.inactive_index(owner)]+=masses[owner*(width+1)+width];
            }
            aliases.push(float(pointer,[batch,queries,width,classes],&device).log());endpoints.push(float(canonical,[batch,queries,maximum],&device).log());
        }
        crate::chain_circuit::CanonicalFieldMarginals {log_relation:marginals.relation.clone().log(),
            log_endpoints:endpoints.try_into().unwrap(),log_aliases:aliases.try_into().unwrap()}
    }
    fn soft_mask(&self,marginals:&FieldMarginals,bytes:&ByteConditionals)->SoftMask {
        SoftMask::from_canonical(&self.canonical(marginals,bytes),&self.reference,&self.context)
    }
}

/// H112 tests[0], H108 (a2) check 2: the batched f32 tensor law against the f64 scalar reference,
/// on a batch mixing documents, levels, real n and capacities, compared as probabilities within
/// 1e-6 (as the other count-law tests compare). With a zeroed output layer it is the
/// normalised baseline; with a nonzero residual it is log_softmax(baseline +
/// residual), the residual read as the law on a flat baseline; a positive missing count at level
/// zero keeps zero mass.
#[test]
fn level_conditioned_count_law_batched_f32_equals_f64_reference_cpu() {
    let device=Device::cpu();
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(&device);
    // The learned prior starts at the frozen H070 values: the f64 reference reads the same tables.
    let rows=[("redocred","en",3000usize,7.4f64,0.03f64,12usize),("klue","ko",900,0.0,1.0,4),("redfm","de",400,2.6,0.5,0),
        ("sredfm","en",6000,41.86,0.0009,30),("webred","en",1200,3.0,0.0,5)];
    let input=|&(source,language,bytes,filled,level,max_slots):&(&str,&str,usize,f64,f64,usize),flat:bool|CountLawInput{row:0,document:0,
        n_hat:0,empty_mass:0.0,filled,max_slots,slots:0,
        slot_empty:Vec::new(),measures:Default::default(),change:Default::default(),scalars:vec![0.7;crate::count_features::COUNT_SCALARS],
        pooled:Tensor::<2>::ones([1,2*COUNT_POOL_HEADS*2+COUNT_CONDITIONING_WIDTH],&device)*0.3,
        level:if flat {1.0} else {level},key:DocumentCountKey::new(source,language,bytes)};
    let h070=|source:&str,language:&str,bytes:usize|{
        use crate::slot_born::{H070_LANGUAGE_TERMS,H070_LENGTH_TERMS,H070_SOURCE_TERMS,h070_language_row,h070_source_row};
        let [mean,dispersion,calibration]=H070_SOURCE_TERMS[h070_source_row(source).unwrap()];
        let [length_mean,scale,slope]=H070_LENGTH_TERMS;
        let eta=mean+H070_LANGUAGE_TERMS[h070_language_row(language).unwrap()]+slope*((bytes as f64).ln()-length_mean)/scale+calibration;
        crate::slot_born::CountPrior{mean:eta.exp(),dispersion:dispersion.exp()}
    };
    let priors=rows.iter().map(|&(source,language,bytes,..)|h070(source,language,bytes)).collect::<Vec<_>>();
    let baselines=rows.iter().zip(&priors).map(|(&(_,_,_,n,t,remaining),prior)|prior.missing_log_weights(n,t,remaining).unwrap()).collect::<Vec<_>>();
    // A language outside the table reads the mean of the known language terms.
    let unknown=values(&head.document_count_prior([DocumentCountKey::new("redocred","xx",3000)].into_iter(),&device));
    let mean_language=crate::slot_born::H070_LANGUAGE_TERMS.iter().sum::<f64>()/crate::slot_born::H070_LANGUAGE_TERMS.len() as f64;
    let english=h070("redocred","en",3000);
    let expected_mean=english.mean*(mean_language-crate::slot_born::H070_LANGUAGE_TERMS[4]).exp();
    assert!((f64::from(unknown[0])/expected_mean-1.0).abs()<1e-5 && (f64::from(unknown[1])/english.dispersion-1.0).abs()<1e-5,"{unknown:?}");
    let law=|head:&TripletDenoiser,flat:bool|{
        let inputs=rows.iter().map(|row|input(row,flat)).collect::<Vec<_>>();
        let width=baselines.iter().map(Vec::len).max().unwrap();
        let values=head.count_log_probabilities(&inputs,&device)
            .into_data().convert::<f64>().to_vec::<f64>().unwrap();
        baselines.iter().enumerate().map(|(row,w)|values[row*width..row*width+w.len()].to_vec()).collect::<Vec<_>>()
    };
    let log_softmax=|logits:&[f64]|{let top=logits.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        let total=logits.iter().map(|l|(l-top).exp()).sum::<f64>().ln()+top;logits.iter().map(|l|l-total).collect::<Vec<_>>()};
    let compare=|actual:&[Vec<f64>],expected:&[Vec<f64>]|{
        let mut worst=0.0f64;
        for (a,e) in actual.iter().zip(expected) {
            assert_eq!(a.len(),e.len());
            for (a,e) in a.iter().zip(e) {
                if e.is_finite() {worst=worst.max((a.exp()-e.exp()).abs());} else {assert!(a.exp()==0.0,"a count without mass got mass");}
            }
        }
        worst
    };
    head.count_output.weight=head.count_output.weight.clone().map(|weight|weight.zeros_like());
    let zero=compare(&law(&head,false),&baselines.iter().map(|b|log_softmax(b)).collect::<Vec<_>>());
    assert!(zero<1e-6,"zero residual: {zero}");
    // At level one every allowed residual can be recovered up to a row constant by subtracting the baseline.
    let output=(0..512*COUNT_LATENT).map(|i|((i*37%101) as f32-50.0)/5000.0).collect::<Vec<_>>();
    head.count_output.weight=Param::from_tensor(float(output,[512,COUNT_LATENT],&device));
    let read_at_one=law(&head,true);
    let residuals=rows.iter().zip(&read_at_one).zip(&priors).map(|((&(_,_,_,n,_,remaining),logs),prior)|logs.iter()
        .zip(prior.missing_log_weights(n,1.0,remaining).unwrap()).map(|(log,baseline)|log-baseline).collect::<Vec<_>>()).collect::<Vec<_>>();
    let expected=baselines.iter().zip(&residuals).map(|(b,r)|log_softmax(&b.iter().zip(r).map(|(b,r)|b+r).collect::<Vec<_>>())).collect::<Vec<_>>();
    let residual=compare(&law(&head,false),&expected);
    assert!(residual<1e-6,"nonzero residual: {residual}");
    assert!(residuals.iter().any(|r|r.iter().any(|v|(v-r[0]).abs()>1e-4)),"the residual changes the law");
    println!("H112_TENSOR {}",serde_json::json!({"rows":rows.len(),"zero_residual_worst":zero,"nonzero_residual_worst":residual}));
}

#[test]
fn head_count_law_reads_document_conditioning_cpu() {
    let device=Device::cpu();
    device.seed(160);
    let Fixture{head,plan,cache,context,reference,relations,..}=fixture(&device);
    let output=values(&head.count_output.weight.val());
    assert!(output.iter().all(|weight|weight.is_finite()));
    assert!(output.iter().any(|&weight|weight!=0.0));
    let domains=RelationDomains::new(&plan,&[(0,0,vec![0,NO_RELATION])],LABELS,NO_RELATION,&device).unwrap();
    let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let priors=[CountPriorInput::new(0,0,"klue","en",100,4)];
    let step=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,
        &domains,&state,&reference,&priors).unwrap().0;
    let mut inputs=head.count_law_inputs(&plan,&context,&step,&state,&priors).unwrap();
    let recorded=inputs.remove(0);
    let end=recorded.pooled.dims()[1];
    let pooled_width=2*COUNT_POOL_HEADS*2;
    let data=values(&recorded.pooled);
    assert_eq!(end,pooled_width+COUNT_CONDITIONING_WIDTH);
    assert!((data[pooled_width]-3.0_f32.ln()).abs()<1e-7);
    assert_eq!(data[pooled_width+1],0.5);
    assert!(data[pooled_width+2]>0.0);
    assert_eq!(data[pooled_width+3],0.0);
    assert_eq!(recorded.scalars.len(),COUNT_SCALARS);
    let recomputed=values(&head.count_log_probabilities(&[recorded],&device));
    assert_eq!(recomputed,values(&step.missing_count_laws.as_ref().unwrap()[0].log_probabilities));
}

#[test]
fn wave4b_call_zero_uses_the_document_relation_domain_size_cpu() {
    let device=Device::cpu();
    let Fixture{head,cache,context,relations,..}=fixture(&device);
    let layout=DocumentLayout::one_document_per_row(&[2],2);
    let plan=SlotPlan::queries(&layout,&[vec![0]]).unwrap();
    let context=context.with_plan(&plan).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    let slots=plan.tensors(&device);
    let prior=[CountPriorInput::new(0,0,"klue","en",100,4)];
    let first=(0..LABELS).find(|&label|label!=NO_RELATION).unwrap();
    let capture=|allowed|{
        let domains=RelationDomains::new(&plan,&[(0,0,allowed)],LABELS,NO_RELATION,&device).unwrap();
        let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
        let (step,_)=head.step_with_count_inputs(&plan,&slots,&cache,&context,&relations,&domains,
            &state,&reference,&prior).unwrap();
        let inputs=head.count_law_inputs(&plan,&context,&step,&state,&prior).unwrap();
        values(&inputs[0].pooled)
    };
    let narrow=capture(vec![NO_RELATION,first]);
    let wide=capture((0..LABELS).collect());
    let domain_index=2*COUNT_POOL_HEADS*head.hidden+1;
    assert_eq!(narrow[domain_index],1.0/(LABELS-1) as f32);
    assert_eq!(wide[domain_index],1.0);
    assert_eq!(narrow[..domain_index],wide[..domain_index]);
    assert_eq!(narrow[domain_index+1..],wide[domain_index+1..]);
}

#[test]
fn wave4b_preopening_predictions_are_plain_and_count_features_remain_attached_cpu() {
    let device=Device::cpu().autodiff();
    let Fixture{head,plan,cache,context,domains,reference,hidden,relations}=fixture(&device);
    let slots=plan.tensors(&device);
    let prior=[CountPriorInput::new(0,0,"klue","en",100,4)];
    let (pre,pass)=head.step_with_count_inputs(&plan,&slots,&cache,&context,&relations,&domains,&hidden,&reference,&prior).unwrap();
    let attached=head.step(&plan,&slots,&cache,&context,&relations,&domains,&hidden,&reference).unwrap();
    assert!(pre.hidden.device().is_autodiff());
    assert!(!pre.heads.relation_log_potential.device().is_autodiff());
    assert!(attached.heads.relation_log_potential.device().is_autodiff());
    assert!(pre.missing_count_laws.as_ref().unwrap()[0].log_probabilities.device().is_autodiff());
    assert_eq!(values(&pre.heads.relation_log_potential),values(&attached.heads.relation_log_potential));
    let actual=pass.unwrap().canonical_marginals(&reference).unwrap();
    let expected=attached.own_canonical_marginals(&hidden,&reference).unwrap();
    close_named("detached pre-opening relation law",&values(&actual.log_relation),&values(&expected.log_relation),1e-6);
}

#[test]
fn h155_init_fresh_flow_contribution_gradients_and_document_isolation_cpu() {
    let device=Device::ndarray().autodiff();
    device.seed(155);
    let h=8usize;
    let mut head=TripletDenoiserConfig::new().with_hidden(h).with_heads(2).with_head_dim(4)
        .with_graph_hidden(16).with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(4).init(&device);
    // Two documents packed into one batch row (doc 0: 2 slots, doc 1: 2 slots) to test strict isolation.
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],4),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2,2]]).unwrap();
    let features=Tensor::<3>::random([1,4,h],burn::tensor::Distribution::Normal(0.0,1.0),&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"cd",token_offsets:&[(0,1),(1,2)]},
    ],head.pointer_head.none.val()).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();

    let slot_states=Tensor::<3>::random([1,4,h],burn::tensor::Distribution::Normal(0.0,1.0),&device);
    let weights=head.grassmann_flow.output.weight.val();
    let rms=weights.square().mean().sqrt().into_scalar::<f32>();
    assert!((0.007..0.013).contains(&rms),"fresh output weight RMS {rms}");
    assert!(values(&head.grassmann_flow.output.bias.as_ref().unwrap().val()).iter().all(|&x|x==0.0));
    let fresh=head.apply_document_grassmann_flow(slot_states.clone(),&reference,false).0;
    assert!((fresh.clone()-slot_states.clone()).abs().max().into_scalar::<f32>()>0.0);
    let grads=fresh.square().mean().backward();
    let upstream=head.grassmann_flow.value_proj.weight.grad(&grads).expect("first value projection gradient");
    let magnitude=upstream.square().sum().into_scalar::<f32>();
    assert!(magnitude.is_finite()&&magnitude>0.0);

    // A checkpoint with a zero readout still gives the identity and the same invariants.
    set(&mut head.grassmann_flow.output.weight,Tensor::zeros([3*h,h],&device));
    let (y_zero,inv_opt)=head.apply_document_grassmann_flow(slot_states.clone(),&reference,true);
    let inv=inv_opt.unwrap();
    assert!(inv.max_orthonormality_error<1e-5,"orthonormality error: {}",inv.max_orthonormality_error);
    let id_err=(y_zero-slot_states.clone()).abs().max().into_scalar::<f32>();
    assert!(id_err<1e-6,"zero-init GrassmannFlow must be exact identity, got {id_err}");

    // 2. Activate output projection to verify measurable contribution, strict packed-doc isolation, and gradients.
    let active_w=Tensor::<2>::random([3*h,h],burn::tensor::Distribution::Normal(0.0,0.1),&device);
    set(&mut head.grassmann_flow.output.weight,active_w);
    let (y_active,_)=head.apply_document_grassmann_flow(slot_states.clone(),&reference,false);
    let contrib=(y_active.clone()-slot_states.clone()).abs().mean().into_scalar::<f32>();
    assert!(contrib>1e-4,"active GrassmannFlow must contribute meaningfully, got {contrib}");

    // Perturb only doc 1's slots (indices 2..4); doc 0's slots (indices 0..2) must be bit-for-bit unchanged.
    let perturb=Tensor::cat(vec![Tensor::<3>::zeros([1,2,h],&device),Tensor::<3>::full([1,2,h],10.0,&device)],1);
    let (y_pert,_)=head.apply_document_grassmann_flow(slot_states+perturb,&reference,false);
    let doc0_leak=(y_active.clone().slice([0..1,0..2,0..h])-y_pert.slice([0..1,0..2,0..h])).abs().max().into_scalar::<f32>();
    assert!(doc0_leak<1e-5,"packed doc 1 leaked into doc 0: {doc0_leak}");

    // Verify finite gradients reach init_skew, query_proj, write_gate, and output.
    let grads=y_active.powf_scalar(2.0).mean().backward();
    let skew_g=head.grassmann_flow.init_skew.grad(&grads).expect("init_skew grad")
        .powf_scalar(2.0).sum().sqrt().into_scalar::<f32>();
    let gate_g=head.grassmann_flow.write_gate.weight.grad(&grads).expect("write_gate grad")
        .powf_scalar(2.0).sum().sqrt().into_scalar::<f32>();
    assert!(skew_g.is_finite()&&skew_g>0.0,"init_skew grad must be finite & nonzero: {skew_g}");
    assert!(gate_g.is_finite()&&gate_g>0.0,"write_gate grad must be finite & nonzero: {gate_g}");
    println!("GRASSMANN_LAYER_CHECK ortho={:.2e} chord={:.4} cos2={:.4} contrib={:.4} doc0_leak={:.2e} skew_g={:.4}",
        inv.max_orthonormality_error,inv.mean_chordal_overlap,inv.mean_principal_cos2,contrib,doc0_leak,skew_g);
}

/// The keep network reads the encoder's states over the tokens of a drawn span: both endpoints index
/// the document's sorted raw byte boundaries, the half-open byte span maps to tokens by the
/// zero-width rule of `raw_covers_to_tokens`, and a document later in a packed row is offset by its
/// first token. An endpoint that is NONE and a span with no bytes read nothing.
#[test]
fn keep_spans_follow_raw_boundaries_to_tokens_with_the_zero_width_rule_and_the_packed_offset_cpu() {
    use crate::pointer::SourcePointerDocument;
    let device=Device::cpu();
    let layout=DocumentLayout::packed(vec![vec![2,4]],6);
    let plan=SlotPlan::queries(&layout,&[vec![1,1]]).unwrap();
    let documents=[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        // The second token is a zero-width byte-fallback piece at byte 2.
        SourcePointerDocument{row:0,document:1,first_token:2,text:"uvwxyz",token_offsets:&[(0,2),(2,2),(2,5),(5,6)]}];
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,6,3],&device),&documents,Tensor::zeros([3],&device)).unwrap();
    let reference=FieldReference::new(&plan,&context).unwrap();
    assert_eq!(reference.boundaries(1),[0,1,2,3,4,5,6],"boundary indices are byte offsets here");
    let mut found=std::collections::BTreeMap::new();
    let mut span=|owner:usize,pair:[usize;2]|drawn_span(&context,&reference,owner,pair,&mut found);
    // Bytes [2,5) of the second document cover the zero-width piece and the piece holding bytes 2..5.
    assert_eq!(span(1,[2,5]),Some((0,TokenSpan::new(3,5))));
    assert_eq!(span(1,[0,1]),Some((0,TokenSpan::new(2,3))));
    assert_eq!(span(0,[0,2]),Some((0,TokenSpan::new(0,2))));
    // No bytes, a reversed pair and a NONE endpoint (the index after the last boundary) read nothing.
    assert_eq!(span(1,[3,3]),None);
    assert_eq!(span(1,[5,2]),None);
    assert_eq!(span(1,[reference.none_index(1),5]),None);
}

#[test]
fn pool_spans_gives_the_mean_of_each_token_range_and_zeros_for_none_cpu() {
    let device=Device::cpu();
    // Two rows of three tokens, width two.
    let states=float(vec![1.0,2.0, 3.0,4.0, 5.0,6.0,  10.0,20.0, 30.0,40.0, 50.0,60.0],[2,3,2],&device);
    let pooled=pool_spans(states,&[Some((0,0,2)),None,Some((1,1,3)),Some((0,2,2)),Some((0,0,3))]);
    assert_eq!(values(&pooled),[2.0,3.0, 0.0,0.0, 40.0,50.0, 0.0,0.0, 3.0,4.0]);
}

/// The mean over the other slots of a slot's own group: a slot never sees itself or another group,
/// and a slot alone in its group sees zeros.
#[test]
fn others_mean_stays_inside_its_group_cpu() {
    let device=Device::cpu();
    let states=float(vec![1.0,2.0, 3.0,4.0, 5.0,6.0, 7.0,8.0],[4,2],&device);
    let others=others_mean(states,&[0,0,1,0]);
    assert_eq!(values(&others),[5.0,6.0, 4.0,5.0, 0.0,0.0, 2.0,3.0]);
}

#[test]
fn keeping_stops_at_the_first_rejected_ranked_prefix_cpu() {
    let masks=|logits:&[f32]|ranked_keep_prefixes(logits,0b01111).collect::<Vec<_>>();
    let none=masks(&[0.0,-0.1,-1.0,0.0,9.0]);
    assert!(none.is_empty(),"the unoffered field cannot enter a prefix");
    assert_eq!(kept_prefix(&[]),0);

    let ranked=masks(&[3.0,1.0,3.0,-1.0,9.0]);
    assert_eq!(ranked,[0b00001,0b00101,0b00111],"equal field logits follow field order");
    let chain=ranked_offered_prefixes(&[3.0,1.0,3.0,-1.0,9.0],0b01111).collect::<Vec<_>>();
    assert_eq!(chain,[(0b00001,true),(0b00101,true),(0b00111,true),(0b01111,false)],"the chain goes on past the positive fields");
    let score=|logits:[f32;3]|ranked.iter().copied().zip(logits).collect::<Vec<_>>();
    assert_eq!(kept_prefix(&score([-1.0,1.0,1.0])),0);
    assert_eq!(kept_prefix(&score([1.0,1.0,-1.0])),0b00101);
    assert_eq!(kept_prefix(&score([1.0,0.0,1.0])),0b00001);
}

/// The decisions of one forward and one readback (`read_call`) are those of the two-pass rule on
/// random inputs and outputs, ties included: fields 1 and 2 share their output column, so their
/// logits are equal on every row. The seed gives a draw in which some slots keep a set and some
/// reject their prefixes (11 and 22 of the 64), so both paths are compared.
#[test]
fn one_readback_keep_decisions_equal_the_two_pass_decisions_cpu() {
    use burn::tensor::Distribution;
    let device=Device::cpu();
    device.seed(13);
    let hidden=4;
    let rows=64;
    let mut keep=KeepNetwork::new(hidden,false,&device);
    let weight=Tensor::<2>::random([KEEP_WIDTH,CHAIN_FIELDS],Distribution::Normal(0.0,0.05),&device);
    let shared=weight.clone().narrow(1,1,1);
    let weight=Tensor::cat(vec![weight.clone().narrow(1,0,2),shared,weight.narrow(1,3,2)],1);
    keep.decision_output.weight=Param::from_tensor(weight);
    keep.decision_output.bias=Some(Param::from_tensor(float(vec![0.02,0.01,0.01,-0.01,0.0],[CHAIN_FIELDS],&device)));
    keep.set_check_output.weight=Param::from_tensor(Tensor::random([KEEP_WIDTH,1],Distribution::Normal(0.0,0.05),&device));
    let inputs=Tensor::<2>::random([rows,keep_input_width(hidden)],Distribution::Normal(0.0,1.0),&device);
    let previous=Tensor::<2>::random([rows,KEEP_WIDTH],Distribution::Normal(0.0,1.0),&device);
    let read=keep.step(inputs,previous,&(0..rows).map(|row|row/8).collect::<Vec<_>>());
    let offered=(0..rows).map(|row|(row*7+3)%(1<<CHAIN_FIELDS)).collect::<Vec<_>>();
    let logits=values(&read.logits);
    let two_pass=keep.keep_decisions(&read,&offered,logits.chunks_exact(CHAIN_FIELDS)).unwrap();
    let one=keep.read_call(&read,&offered).unwrap();
    assert!(one.decisions.iter().any(|decision|decision.kept.count_ones()>1),"some slot keeps a set");
    assert!(one.decisions.iter().any(|decision|decision.kept==0&&!decision.prefixes.is_empty()),"some slot rejects its prefixes");
    for (row,(a,b)) in one.decisions.iter().zip(&two_pass).enumerate() {
        assert_eq!((a.kept,a.chain),(b.kept,b.chain),"row {row}");
        assert_eq!(a.prefixes.len(),b.prefixes.len(),"row {row}");
        for (&(mask,logit),&(other_mask,other)) in a.prefixes.iter().zip(&b.prefixes) {
            assert_eq!(mask,other_mask,"row {row}");
            assert!((logit-other).abs()<1e-5,"row {row}: {logit} against {other}");
        }
        assert_eq!(one.logits(row),&logits[row*CHAIN_FIELDS..(row+1)*CHAIN_FIELDS]);
    }
    assert_eq!(one.state(3),&values(&read.state)[3*KEEP_WIDTH..4*KEEP_WIDTH]);
}

/// The device ranking `read_call` reads back is the order of the host oracle on its edge cases:
/// ties and signed zeros in field order, one offered field, all five, a subset; a NaN logit on an
/// offered field is an error.
#[test]
fn read_call_ranks_ties_signed_zeros_and_subsets_like_the_host_oracle_cpu() {
    use burn::tensor::Distribution;
    let device=Device::cpu();
    let hidden=4;
    let mut keep=KeepNetwork::new(hidden,false,&device);
    keep.set_check_output.weight=Param::from_tensor(Tensor::random([KEEP_WIDTH,1],Distribution::Normal(0.0,0.05),&device));
    let all=(1<<CHAIN_FIELDS)-1;
    let cases:[([f32;CHAIN_FIELDS],usize);7]=[
        ([1.0,1.0,1.0,1.0,1.0],all),
        ([0.0,-0.0,0.0,-0.0,0.5],all),
        ([-0.0,0.0,2.0,2.0,-1.0],0b01011),
        ([3.0,-2.0,1.0,0.5,4.0],all),
        ([0.7,0.0,0.0,0.0,0.0],0b00001),
        ([-0.3,0.2,-0.3,0.2,0.0],0b10110),
        ([2.0,2.0,-1.0,3.0,3.0],0b11011)];
    let rows=cases.len();
    let inputs=Tensor::<2>::random([rows,keep_input_width(hidden)],Distribution::Normal(0.0,1.0),&device);
    let mut read=keep.step(inputs,keep.previous_states(&vec![None;rows]),&vec![0;rows]);
    let logits=cases.iter().flat_map(|(logits,_)|logits.iter().copied()).collect::<Vec<_>>();
    read.logits=float(logits.clone(),[rows,CHAIN_FIELDS],&device);
    let offered=cases.iter().map(|&(_,offered)|offered).collect::<Vec<_>>();
    let one=keep.read_call(&read,&offered).unwrap();
    let oracle=keep.keep_decisions(&read,&offered,logits.chunks_exact(CHAIN_FIELDS)).unwrap();
    for (row,((logits,offered),(a,b))) in cases.iter().zip(one.decisions.iter().zip(&oracle)).enumerate() {
        let chain=if offered.count_ones()==1 {0} else {ranked_offered_prefixes(logits,*offered).fold(0u32,|bits,(mask,_)|bits|1<<mask)};
        assert_eq!((a.kept,a.chain),(b.kept,chain),"row {row}");
        assert_eq!(a.prefixes.iter().map(|&(mask,_)|mask).collect::<Vec<_>>(),b.prefixes.iter().map(|&(mask,_)|mask).collect::<Vec<_>>(),"row {row}");
    }
    assert_eq!(one.decisions[0].chain,(1<<0b00001)|(1<<0b00011)|(1<<0b00111)|(1<<0b01111)|(1<<all),"equal logits keep field order");
    let mut nan=logits.clone();nan[2]=f32::NAN;
    read.logits=float(nan,[rows,CHAIN_FIELDS],&device);
    assert!(keep.read_call(&read,&offered).is_err(),"a NaN logit on an offered field is an error");
}

#[test]
fn a_fresh_keep_network_keeps_nothing_cpu() {
    let device=Device::cpu();
    let hidden=2;
    let keep=KeepNetwork::new(hidden,false,&device);
    let input=Tensor::<2>::zeros([1,keep_input_width(hidden)],&device);
    let read=keep.step(input,keep.previous_states(&[None]),&[0]);
    let logits=values(&read.logits);
    assert_eq!(logits,[0.0;CHAIN_FIELDS]);
    let offered=(1<<CHAIN_FIELDS)-1;
    assert_eq!(values(&keep.check_sets(&read,&[(0,offered)])),[0.0]);
    let decisions=keep.keep_decisions(&read,&[offered],logits.chunks_exact(CHAIN_FIELDS)).unwrap();
    assert_eq!(decisions[0].kept,0);
    assert!(decisions[0].prefixes.is_empty());
    let positive=[1.0;CHAIN_FIELDS];
    let checked=keep.keep_decisions(&read,&[offered],std::iter::once(&positive[..])).unwrap();
    assert_eq!(checked[0].prefixes.len(),CHAIN_FIELDS);
    assert_eq!(checked[0].kept,0,"zero set logits reject even prefixes of positive fields");
    let one=0b00100;
    for (logit,kept) in [(1.0,one),(-1.0,0)] {
        let mut logits=[-1.0;CHAIN_FIELDS];
        logits[2]=logit;
        let alone=keep.keep_decisions(&read,&[one],std::iter::once(&logits[..])).unwrap();
        assert_eq!((alone[0].kept,alone[0].prefixes.len()),(kept,0),"one offered field is decided by its own logit");
    }
}

/// H170: the keep loss as `-log_sigmoid((2 label - 1) logit)` is the clamp-and-abs form's value on
/// random logits and labels, and its derivative at a logit of zero is `0.5 - label`; a field whose
/// label is unknown adds neither loss nor gradient.
#[test]
fn keep_loss_is_the_binary_cross_entropy_with_derivative_half_minus_label_at_zero_cpu() {
    use burn::tensor::Distribution;
    let device=Device::cpu();
    let logits=Tensor::<2>::random([64,CHAIN_FIELDS],Distribution::Normal(0.0,4.0),&device);
    let labels=Tensor::<2>::random([64,CHAIN_FIELDS],Distribution::Bernoulli(0.5),&device);
    let known=Tensor::<2>::random([64,CHAIN_FIELDS],Distribution::Bernoulli(0.7),&device);
    let clamped=((logits.clone().clamp_min(0.0)-logits.clone()*labels.clone()+(logits.clone().abs().neg().exp()+1.0).log())*known.clone()).sum();
    let (old,new)=(values(&clamped)[0],values(&keep_loss(logits,labels,known))[0]);
    assert!((old-new).abs()<=1e-5*old.abs().max(1.0),"{old} against {new}");
    let attached=device.clone().autodiff();
    let zero=Tensor::<2>::zeros([1,4],&attached).require_grad();
    let labels=float(vec![1.0,0.0,1.0,0.0],[1,4],&attached);
    let known=float(vec![1.0,1.0,0.0,0.0],[1,4],&attached);
    let grads=keep_loss(zero.clone(),labels,known).backward();
    let gradient=values(&zero.grad(&grads).unwrap());
    assert!(gradient.iter().zip([-0.5,0.5,0.0,0.0]).all(|(a,b)|(a-b).abs()<1e-6),"{gradient:?}");
}

/// H170: each kind of scalar is read through its fixed transform. A log probability at the floor
/// reads as `exp` 0 and `ln(1 + |lp|)` 4.48; flags and previous decisions stay as they are whatever
/// the other columns hold; a field that is not offered has zeros in both drawn columns; the EMPTY
/// flag says whether the drawn relation is EMPTY; the joint evidence is absent with one offered field.
#[test]
fn keep_scalars_read_each_kind_at_its_own_scale_cpu() {
    let [probability,size]=log_probability_pair(-87.3);
    assert!(probability<1e-37,"{probability}");
    assert!((size-4.48).abs()<0.01,"{size}");
    assert_eq!(log_probability_pair(-f64::INFINITY),log_probability_pair(-1e9),"a zero probability reads as the floor");
    let [near_one,small]=log_probability_pair(-1e-3);
    assert!((near_one-0.999).abs()<1e-4&&small<1.1e-3,"probabilities near 1 stay resolved: {near_one} {small}");
    let slot=KeepSlotInput{owner:0,drawn:[3,0,1,2,4],next_level:0.25,held:[true,false,false,false,false],
        offered:[None,Some(-200.0),Some(-0.5),None,None],previous:[0.0,-1.0,1.0,0.0,0.0],duplicates:3,joint:Some(-0.75)};
    let (first,second)=keep_slot_scalars(&slot,false,[Some(2),Some(4)],7);
    // Flags: held, offered, previous decisions, EMPTY, both spans.
    assert_eq!(&first[..KEEP_FLAGS],&[1.0,0.0,0.0,0.0,0.0, 0.0,1.0,1.0,0.0,0.0, 0.0,-1.0,1.0,0.0,0.0, 0.0,1.0]);
    let drawn=&first[KEEP_FLAGS..];
    assert_eq!((drawn[0],drawn[3],drawn[4],drawn[5],drawn[8],drawn[9]),(0.0,0.0,0.0,0.0,0.0,0.0),"fields not offered read zeros");
    assert!(drawn[1]<1e-37,"{}",drawn[1]);
    assert!((drawn[6]-4.48).abs()<0.01,"a log below the floor reads as the floor: {}",drawn[6]);
    assert!((drawn[2]-(-0.5f32).exp()).abs()<1e-6&&(drawn[7]-1.5f32.ln()).abs()<1e-6);
    // The compressed halving count, counts and lengths as ln(1 + x), then joint evidence.
    let expected=[3.0f32.ln(),2.0f32.ln_1p(),2.0f32.ln_1p(),4.0f32.ln_1p(),7.0f32.ln_1p(),3.0f32.ln_1p()];
    assert!(second[..KEEP_COUNTS].iter().zip(expected).all(|(a,b)|(a-b).abs()<1e-6),"{second:?}");
    let together=-0.75-(-200.5);
    assert!(second[KEEP_COUNTS]==1.0&&(second[KEEP_COUNTS+1]-(-0.75f32).exp()).abs()<1e-6&&(second[KEEP_COUNTS+2]-1.75f32.ln()).abs()<1e-6);
    assert!(second[KEEP_COUNTS+3]==1.0&&(second[KEEP_COUNTS+4]-(together as f32).ln_1p()).abs()<1e-5,"{second:?}");
    // The flags are the same whatever the other columns hold.
    let other=KeepSlotInput{offered:[None,Some(-1e-6),Some(-87.0),None,None],next_level:1.0,duplicates:200,joint:None,..slot};
    let (flags,counts)=keep_slot_scalars(&other,false,[Some(2),Some(4)],7);
    assert_eq!(&flags[..KEEP_FLAGS],&first[..KEEP_FLAGS]);
    assert_eq!(counts[0],0.0,"level one is zero halvings");
    for (level,halvings) in [(0.5,1.0f64),(0.125,3.0),(2.0f64.powi(-200),200.0)] {
        let (_,counts)=keep_slot_scalars(&KeepSlotInput{next_level:level,..slot},false,[None,None],0);
        assert_eq!(counts[0],halvings.ln_1p() as f32,"level {level}");
    }
    assert_eq!(&counts[KEEP_COUNTS..],&[0.0;KEEP_JOINT],"no joint, no joint evidence");
    // A slot drawn EMPTY: the flag is set, and no span is drawn.
    let empty=KeepSlotInput{offered:[Some(-0.1),None,None,None,None],held:[false;CHAIN_FIELDS],joint:None,..slot};
    let (flags,_)=keep_slot_scalars(&empty,true,[None,None],0);
    assert_eq!((flags[3*CHAIN_FIELDS],flags[KEEP_BOTH_SPANS]),(1.0,0.0));
    let groups=keep_input_groups(8);
    assert_eq!(groups.last().unwrap().1.end,keep_input_width(8));
    assert!(groups.windows(2).all(|pair|pair[0].1.end==pair[1].1.start));
}

/// The packed keep inputs follow the one layout (`keep_input_groups`): the host-packed scalar runs
/// and the device's marginal summaries fill the scalar kinds in order, the level column is where
/// `keep_slot_scalars` puts the call's next noise level, and the hidden width is recovered from
/// the input width.
#[test]
fn packed_keep_columns_follow_the_input_layout_cpu() {
    for hidden in [2,8,512] {
        let groups=keep_input_groups(hidden);
        let vectors=KEEP_VECTORS.len()*hidden;
        let width=|range:&std::ops::Range<usize>|range.end-range.start;
        let kinds=&groups[KEEP_VECTORS.len()..];
        assert_eq!(groups[KEEP_VECTORS.len()].1.start,vectors);
        assert_eq!(width(&kinds[0].1)+width(&kinds[1].1),KEEP_HOST_BEFORE,"flags and drawn log probabilities are packed on the host first");
        assert_eq!(width(&kinds[2].1),KEEP_MARGINALS,"then the marginal summaries");
        assert_eq!(width(&kinds[3].1)+width(&kinds[4].1),KEEP_HOST_AFTER,"then counts and joint evidence");
        assert_eq!(keep_level_column(hidden),vectors+KEEP_HOST_BEFORE+KEEP_MARGINALS,"the level is the first host-packed column after the marginals");
        assert_eq!(keep_input_hidden(keep_input_width(hidden)),hidden);
    }
    let slot=KeepSlotInput{owner:0,drawn:[3,0,1,2,4],next_level:0.125,held:[false;CHAIN_FIELDS],
        offered:[None;CHAIN_FIELDS],previous:[0.0;CHAIN_FIELDS],duplicates:0,joint:None};
    let (_,after)=keep_slot_scalars(&slot,false,[None,None],0);
    assert_eq!(after[0],3.0f64.ln_1p() as f32,"the level column holds ln(1 + halvings)");
}

/// H170: the spans' product and absolute difference come from the normalised spans and are not
/// normalised again; a row without both spans gives zeros.
#[test]
fn span_product_and_difference_keep_their_size_and_vanish_without_both_spans_cpu() {
    let device=Device::cpu();
    let subject=float(vec![2.0,-1.0, 3.0,0.5],[2,2],&device);
    let object=float(vec![0.5,4.0, 0.0,0.0],[2,2],&device);
    let (product,difference)=span_pair(subject,object,float(vec![1.0,0.0],[2,1],&device));
    assert_eq!(values(&product),[1.0,-4.0, 0.0,0.0]);
    assert_eq!(values(&difference),[1.5,5.0, 0.0,0.0]);
}
