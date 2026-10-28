use super::*;
use burn::module::Param;
fn fact(subject:(usize,usize),object:(usize,usize),relation:usize,index:usize)->Option<FactLocation>{
    Some(FactLocation{document:0,subject,object,relation,document_bytes:100,source_index:index})
}
fn features(rows:usize,device:&Device)->FactOutputFeatures{
    let zeros=|width|Tensor::<2>::zeros([rows,width],device);
    FactOutputFeatures{query_hidden:zeros(2),relation_probabilities:tensor(vec![0.0,0.6,0.4].repeat(rows),rows,3,device),
        span_probabilities:Tensor::ones([rows,2],device),none_probabilities:zeros(2),byte_probabilities:Tensor::ones([rows,4],device),
        entropies:zeros(11),local_energy:zeros(3),energy_terms:zeros(dre_relations::fact_output::FACT_ENERGY_TERMS),geometry:zeros(3),
        selected_relation:tensor(vec![0.0,1.0,0.0].repeat(rows),rows,3,device),
        selected_relation_probability:Tensor::full([rows,1],0.6,device)}
}
fn fixed_policy(device:&Device,subject_agreement:bool)->(OutputSelection,DuplicateFactDetector){
    let mut policy=OutputSelection::new(2,3,device);let mut duplicate=DuplicateFactDetector::new(2,3,device);
    let mut weights=vec![0.0;ADMISSION_FEATURES*ADMISSION_OUTPUTS];
    if subject_agreement{weights[(3*SELECTION_EMBEDDING+1)*ADMISSION_OUTPUTS+3]=10.0;}
    policy.admission.weight=Param::from_tensor(tensor(weights,ADMISSION_FEATURES,ADMISSION_OUTPUTS,device));
    policy.admission.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,0.0,0.0,if subject_agreement{-5.0}else{1.0},0.0],device)));
    policy.representative.weight=Param::from_tensor(Tensor::zeros([representative_feature_width(2,3),1],device));
    policy.representative.bias=Some(Param::from_tensor(Tensor::zeros([1],device)));
    duplicate.output.weight=Param::from_tensor(Tensor::zeros([LEARNED_OUTPUT_WIDTH,1],device));
    duplicate.output.bias=Some(Param::from_tensor(Tensor::full([1],20.0,device)));
    (policy,duplicate)
}
#[test]
fn relation_compatible_admission_cannot_bridge_place_and_date_of_death(){
    let device=Device::ndarray();let (policy,duplicate)=fixed_policy(&device,false);
    // The old graph could join 0--1--2 even though 2 is date rather than place.
    let locations=[fact((0,4),(30,35),1,0),fact((5,9),(30,35),1,1),fact((5,9),(50,60),2,2)];
    let base=Tensor::zeros([3,9],&device);let fact=features(3,&device);
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(1)];3],probabilities:&[0.8;3],eligible:&[true;3],accepted:&[true;3]},None).unwrap();
    assert_eq!(result.representative_for,vec![Some(0),Some(0),Some(2)]);
    assert_eq!(result.comparisons,1,"incompatible native relations never enter the admission network");
}
#[test]
fn high_duplicate_probability_cannot_replace_group_subject_evidence(){
    let device=Device::ndarray();let (policy,duplicate)=fixed_policy(&device,true);
    let locations=[fact((0,4),(30,35),1,0),fact((5,9),(30,35),1,1),fact((10,14),(30,35),1,2)];
    let base=Tensor::zeros([3,9],&device);let fact=features(3,&device);
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(2)],[Some(0),Some(2)],[Some(1),Some(2)]],
        probabilities:&[0.8;3],eligible:&[true;3],accepted:&[true;3]},None).unwrap();
    assert_eq!(result.representative_for,vec![Some(0),Some(0),Some(2)]);
    assert_eq!(result.admissions.len(),1,"a high pair-equivalence output is not the group action");
    // Predicted IDs are not hard truth: a differently identified alias can still be admitted
    // by another trained parameter point, with exactly the same decoder and source inputs.
    let (policy,_)=fixed_policy(&device,false);
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(2)],[Some(0),Some(2)],[Some(1),Some(2)]],
        probabilities:&[0.8;3],eligible:&[true;3],accepted:&[true;3]},None).unwrap();
    assert_eq!(result.representatives.len(),1);
}
#[test]
fn admission_uses_the_entire_group_not_a_positive_edge_to_its_last_member(){
    let device=Device::ndarray();let (mut policy,duplicate)=fixed_policy(&device,false);
    let mut weights=vec![0.0;ADMISSION_FEATURES*ADMISSION_OUTPUTS];
    weights[(3*SELECTION_EMBEDDING+1)*ADMISSION_OUTPUTS+3]=10.0;
    weights[(3*SELECTION_EMBEDDING+4)*ADMISSION_OUTPUTS+3]=7.0;
    policy.admission.weight=Param::from_tensor(tensor(weights,ADMISSION_FEATURES,ADMISSION_OUTPUTS,&device));
    policy.admission.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,0.0,0.0,-6.0,0.0],&device)));
    // A and B are exactly grounded aliases with split predicted IDs. C shares B's
    // predicted ID, but not A's, and its source grounding is a different subject.
    let locations=[fact_location((0,4),0),fact_location((0,4),1),fact_location((10,14),2)];
    let base=Tensor::zeros([3,9],&device);let fact=features(3,&device);
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(2)],[Some(1),Some(2)],[Some(1),Some(2)]],
        probabilities:&[0.8;3],eligible:&[true;3],accepted:&[true;3]},None).unwrap();
    assert_eq!(result.representative_for,vec![Some(0),Some(0),Some(2)]);
    // With B alone the same learned point admits C; membership in A+B changes the
    // group evidence, without an ID equality rule or a pairwise-closure operation.
    let locations=[locations[1],locations[2]];let base=Tensor::zeros([2,9],&device);let fact=features(2,&device);
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(1),Some(2)];2],probabilities:&[0.8;2],eligible:&[true;2],accepted:&[true;2]},None).unwrap();
    assert_eq!(result.representatives.len(),1);
}
#[test]
fn representative_utility_can_keep_better_grounding_over_fact_only_winner(){
    let device=Device::ndarray();let (mut policy,duplicate)=fixed_policy(&device,false);
    let width=representative_feature_width(2,3);
    let mut weights=vec![0.0;width];weights[2]=4.0;weights[9]=1.0;
    policy.representative.weight=Param::from_tensor(tensor(weights,width,1,&device));
    // Subject source representation is a utility feature; Fact still accepts both facts.
    let mut values=vec![0.0;18];values[2]=1.0;
    let base=tensor(values,2,9,&device);let fact=features(2,&device);
    let locations=[fact_location((0,4),0),fact_location((5,9),1)];
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(1)];2],probabilities:&[0.6,0.95],eligible:&[true;2],accepted:&[true;2]},None).unwrap();
    assert_eq!(result.representative_for,vec![Some(0),Some(0)]);
}
fn fact_location(subject:(usize,usize),index:usize)->Option<FactLocation>{fact(subject,(30,35),1,index)}
#[test]
fn actual_group_losses_train_equivalence_admission_and_utility_without_unknown_gradients(){
    let device=Device::ndarray().autodiff();device.seed(812);
    let policy=OutputSelection::new(2,3,&device);let duplicate=DuplicateFactDetector::new(2,3,&device);
    let base=tensor((0..36).map(|index|index as f32/29.0-0.4).collect(),4,9,&device).require_grad();
    let fact=features(4,&device);let locations=[fact_location((0,4),0),fact_location((5,9),1),fact_location((10,14),2),fact_location((15,19),3)];
    let source=[SourceTarget{subject:Some(0),object:Some(1),valid:Some(true)},SourceTarget{subject:Some(0),object:Some(1),valid:Some(true)},
        SourceTarget{subject:Some(2),object:Some(1),valid:Some(false)},SourceTarget::default()];
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(1)];4],probabilities:&[0.8;4],eligible:&[true;4],accepted:&[true;4]},Some(&source)).unwrap();
    assert!(result.loss.targets.labels.contains(&0.0));assert!(result.loss.targets.labels.contains(&1.0));
    let loss=result.loss.targets.prepare(&device).bce(Tensor::cat(result.loss.logits,0));
    assert!(loss.clone().into_scalar::<f32>().is_finite());let gradients=loss.backward();
    for weight in [policy.projection.weight.val(),policy.admission.weight.val(),policy.representative.weight.val(),duplicate.output.weight.val(),duplicate.mlp.first.weight.val()] {
        let values=weight.grad(&gradients).expect("actual selection loss parameter gradient").to_data().try_to_vec_as::<f32>().unwrap();
        assert!(values.iter().all(|value|value.is_finite()));assert!(values.iter().any(|value|value.abs()>1e-8));
    }
    let values=base.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    assert!(values[..27].iter().any(|value|value.abs()>1e-8));assert!(values[27..].iter().all(|&value|value==0.0));
}
#[test]
fn all_unknown_group_targets_leave_policy_parameters_without_gradient(){
    let device=Device::ndarray().autodiff();let policy=OutputSelection::new(2,3,&device);let duplicate=DuplicateFactDetector::new(2,3,&device);
    let base=Tensor::zeros([2,9],&device).require_grad();let fact=features(2,&device);
    let locations=[fact_location((0,4),0),fact_location((5,9),1)];
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(1)];2],probabilities:&[0.8;2],eligible:&[true;2],accepted:&[true;2]},Some(&[SourceTarget::default();2])).unwrap();
    assert!(result.loss.logits.is_empty());assert!(result.loss.targets.weights.is_empty());
    let gradients=Tensor::<1>::ones([1],&device).require_grad().sum().backward();
    assert!(policy.admission.weight.val().grad(&gradients).is_none());assert!(policy.representative.weight.val().grad(&gradients).is_none());
    assert!(duplicate.output.weight.val().grad(&gradients).is_none());assert!(base.grad(&gradients).is_none());
}
#[test]
fn unknown_group_member_masks_later_assertion_and_endpoint_equivalence(){
    let device=Device::ndarray().autodiff();let (policy,duplicate)=fixed_policy(&device,false);
    let base=Tensor::zeros([3,9],&device).require_grad();let fact=features(3,&device);
    let locations=[fact_location((0,4),0),fact_location((5,9),1),fact_location((10,14),2)];
    let known=SourceTarget{subject:Some(0),object:Some(1),valid:Some(true)};
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(1)];3],probabilities:&[0.8;3],eligible:&[true;3],accepted:&[true;3]},
        Some(&[known,SourceTarget::default(),known])).unwrap();
    assert_eq!(result.representatives.len(),1,"the actual model still admits the unknown member");
    assert_eq!(result.loss.targets.labels,vec![1.0,1.0],"only known per-candidate utility remains; group unknowns are not negatives");
}

#[test]
fn cached_f32_admission_matches_the_differentiable_neural_scorer(){
    let device=Device::ndarray();device.seed(9031);let policy=OutputSelection::new(2,3,&device);let duplicate=DuplicateFactDetector::new(2,3,&device);
    let base=tensor((0..36).map(|index|((index*17)%31) as f32/37.0-0.3).collect(),4,9,&device);
    let embeddings=policy.embeddings(&duplicate,base);let values=embeddings.to_data().try_to_vec_as::<f32>().unwrap();
    let location=fact_location((0,4),0).unwrap();let ids=[Some(0),Some(1)];
    let mut group=Group::new(0,&values[..SELECTION_EMBEDDING],location,ids,0.8,None);
    group.add(1,&values[SELECTION_EMBEDDING..2*SELECTION_EMBEDDING],fact_location((5,9),1).unwrap(),ids,0.7,None);
    let scorer=HostAdmission::new(&policy.admission).unwrap();
    let mut expected=Vec::new();let mut features=Vec::new();let mut summaries=Vec::new();
    for row in 2..4{
        let evidence=group.features(fact_location((10*row,10*row+4),row).unwrap(),ids,0.6);
        let mean=group.mean();expected.extend(scorer.score(&values[row*SELECTION_EMBEDDING..(row+1)*SELECTION_EMBEDDING],&mean,&evidence,[0,1,2,3,4]));
        features.extend(evidence);summaries.extend(mean);
    }
    let actual=policy.admission_logits(embeddings.slice([2..4]),tensor(summaries,2,SELECTION_EMBEDDING,&device),
        tensor(features,2,GROUP_FEATURES,&device)).to_data().try_to_vec_as::<f32>().unwrap();
    for (&actual,&expected) in actual.iter().zip(&expected){
        assert!((actual-expected).abs()<=3e-5+3e-5*expected.abs(),"cached CPU and differentiable admission logits differ: {actual} != {expected}");
    }
}

#[test]
fn grouped_prefix_cache_preserves_forward_values_and_source_mean_gradients(){
    let device=Device::ndarray().autodiff();
    let values=(0..4*SELECTION_EMBEDDING).map(|index|((index*7)%19) as f32/13.0-0.5).collect::<Vec<_>>();
    let embeddings=tensor(values.clone(),4,SELECTION_EMBEDDING,&device).require_grad();
    let mut host=Vec::new();for row in values.chunks_exact(SELECTION_EMBEDDING){host.push(0.0);host.extend_from_slice(row);}
    let location=fact_location((0,4),0).unwrap();let ids=[Some(0),Some(1)];
    let mut first=Group::new(0,&values[..SELECTION_EMBEDDING],location,ids,0.8,None);
    first.add(2,&values[2*SELECTION_EMBEDDING..3*SELECTION_EMBEDDING],location,ids,0.8,None);
    let mut second=Group::new(1,&values[SELECTION_EMBEDDING..2*SELECTION_EMBEDDING],location,ids,0.8,None);
    second.add(3,&values[3*SELECTION_EMBEDDING..4*SELECTION_EMBEDDING],location,ids,0.8,None);
    let expected=first.mean();let (prefixes,offsets)=group_prefixes(embeddings.clone(),&[first,second],&host);
    assert_eq!(offsets,vec![0,2]);
    assert_eq!(prefixes.clone().slice([1..2]).to_data().try_to_vec_as::<f32>().unwrap(),expected);
    let gradients=(prefixes.clone().slice([1..2]).sum()+prefixes.slice([2..3]).sum()).backward();
    let gradient=embeddings.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    for (row,expected) in [0.5,1.0,0.5,0.0].into_iter().enumerate(){
        assert!(gradient[row*SELECTION_EMBEDDING..(row+1)*SELECTION_EMBEDDING].iter().all(|&actual|(actual-expected).abs()<1e-6));
    }
}

#[test]
fn selected_native_label_and_its_posterior_drive_actual_representative_utility(){
    let device=Device::ndarray().autodiff();let (mut policy,duplicate)=fixed_policy(&device,false);
    let prefix=representative_v6_feature_width(2,3);let width=representative_feature_width(2,3);
    let mut weights=vec![0.0;width];weights[prefix+1]=2.0;weights[prefix+2]=-3.0;weights[prefix+3]=5.0;
    policy.representative.weight=Param::from_tensor(tensor(weights,width,1,&device));
    let base=Tensor::zeros([2,9],&device).require_grad();let mut fact=features(2,&device);
    // Both rows have the same global argmax (label 1), energy and geometry. Row 1
    // nevertheless judges selected label 2 with its own posterior, not max=0.6.
    fact.selected_relation=tensor(vec![0.0,1.0,0.0,0.0,0.0,1.0],2,3,&device).require_grad();
    fact.selected_relation_probability=tensor(vec![0.6,0.4],2,1,&device).require_grad();
    let locations=[fact_location((0,4),0),Some(FactLocation{relation:2,..fact_location((0,4),1).unwrap()})];
    let source=[SourceTarget{subject:Some(0),object:Some(1),valid:Some(true)};2];
    let result=select_outputs(&policy,&duplicate,SelectionInputs{base:&base,fact:&fact,locations:&locations,
        entity_ids:&[[Some(0),Some(1)];2],probabilities:&[0.8;2],eligible:&[true;2],accepted:&[true;2]},Some(&source)).unwrap();
    let logits=Tensor::cat(result.loss.logits,0);
    assert_eq!(logits.to_data().try_to_vec_as::<f32>().unwrap(),vec![5.0,-1.0],
        "the actual utility must use selected identity plus selected, not maximum, posterior");
    let gradients=result.loss.targets.prepare(&device).bce(logits).backward();
    let weight_gradient=policy.representative.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    assert!(weight_gradient[prefix+1]!=0.0&&weight_gradient[prefix+2]!=0.0&&weight_gradient[prefix+3]!=0.0);
    assert!(fact.selected_relation.grad(&gradients).is_none());assert!(fact.selected_relation_probability.grad(&gradients).is_none());
}

#[test]
fn representative_v6_zero_expansion_preserves_forward_and_new_columns_can_learn(){
    let device=Device::ndarray().autodiff();let policy=OutputSelection::new(2,3,&device);
    let prefix=representative_v6_feature_width(2,3);let width=representative_feature_width(2,3);
    let weight=policy.representative.weight.val();
    assert!(weight.clone().slice([prefix..width]).to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
    let mut legacy=policy.representative.clone();
    legacy.weight=Param::from_tensor(weight.slice([0..prefix]).inner().autodiff());
    let base=tensor((0..18).map(|index|index as f32/19.0-0.3).collect(),2,9,&device);
    let fact=features(2,&device);let locations=[fact_location((0,4),0),fact_location((0,4),1)];
    let inputs=SelectionInputs{base:&base,fact:&fact,locations:&locations,entity_ids:&[[Some(0),Some(1)];2],
        probabilities:&[0.7;2],eligible:&[true;2],accepted:&[true;2]};
    let packed=utility_input(&inputs,indices(0..2,&device),vec![0.7;2]);
    let actual=policy.representative.forward(packed.clone());
    let expected=legacy.forward(packed.slice([0..2,0..prefix]));
    assert_eq!(actual.to_data().try_to_vec_as::<f32>().unwrap(),expected.to_data().try_to_vec_as::<f32>().unwrap());
    let gradients=actual.sum().backward();
    let gradient=policy.representative.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
    assert!(gradient[prefix+1]!=0.0&&gradient[prefix+3]!=0.0,"zero input columns remain trainable");
    // The same expansion used for weights also preserves nonzero Adam history exactly.
    let moment=tensor((0..prefix).map(|index|index as f32/17.0).collect(),prefix,1,&device);
    let expanded=expand_representative_v6_input(moment.clone(),2,3).to_data().try_to_vec_as::<f32>().unwrap();
    assert_eq!(&expanded[..prefix],moment.to_data().try_to_vec_as::<f32>().unwrap());
    assert_eq!(&expanded[prefix..],&[0.0;4]);
}
