//! CPU-only EXP004 ranking values, gradients and RNG continuation against independent host references.
use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::{OntologyConfig,RelationExtractorConfig,TextConfig};
use diffusion_relation_extractor::guidance::energy_training_losses;
use dre_core::DocumentLayout;
use dre_relations::{Candidates,DocumentEntities,Entity,GoldRelation,RelationTargets,SlotPlan,TokenSpan};
use dre_relations::energy_guidance::{EnergyGuidance,EnergyGuidanceConfig,EnergyTopology};
use dre_relations::factor_constraints::{Anchor,ConstraintRule,OntologyConstraints,Rule,Scope};
use dre_relations::training::TargetEligibility;
use rand::{Rng,SeedableRng,rngs::StdRng};

#[derive(Clone)]
struct Parameters { local:Vec<f64>,bias:Vec<f64>,pair:Vec<f64>,rules:Vec<f64> }

fn fixture() -> (RelationExtractorConfig,SlotPlan,RelationTargets,Vec<f32>,Vec<f32>,Parameters) {
    let mut config=RelationExtractorConfig::for_tokenizer(
        TextConfig::new("unused.model".into(),"0".repeat(64),16),
        OntologyConfig::new(vec!["NO_RELATION".into(),"toy:a".into(),"toy:b".into()],"NO_RELATION".into()));
    config.train.energy_rank_margin=0.7;
    config.guidance.constraint_specs=vec![OntologyConstraints {version:1,namespace:"toy".into(),candidates:vec![],notes:vec![],rules:vec![
        ConstraintRule {id:"reverse".into(),hard:false,source:"test".into(),exceptions:vec![],rule:Rule::Antisymmetric {label:"toy:a".into()}},
        ConstraintRule {id:"exclude".into(),hard:false,source:"test".into(),exceptions:vec![],rule:Rule::MutualExclusion {labels:vec!["toy:a".into(),"toy:b".into()],scope:Scope::Subject}},
        ConstraintRule {id:"functional".into(),hard:false,source:"test".into(),exceptions:vec![],rule:Rule::Cardinality {label:"toy:a".into(),anchor:Anchor::Subject,maximum:1}},
    ]}];
    let entities=|count|DocumentEntities {entities:(0..count).map(|i|Entity::provided(vec![TokenSpan::new(i,i+1)])).collect()};
    // The last row is execution padding, not a document or an RNG stream.
    let plan=SlotPlan::new(&DocumentLayout::packed(vec![vec![3,2],vec![2],vec![]],5),
        &[vec![entities(3),entities(2)],vec![entities(2)],vec![]],&Candidates::AllOrderedPairs).unwrap();
    let mut eligibility=TargetEligibility::none(&plan);
    eligibility.relation[0]=true;
    eligibility.relation[plan.slots_per_row()]=true;
    let gold=vec![
        GoldRelation {row:0,document:0,subject:0,object:1,label:1,evidence:None},
        GoldRelation {row:0,document:0,subject:0,object:1,label:2,evidence:None},
    ];
    let targets=RelationTargets::new_with_eligibility(&plan,&gold,3,0,0.1,eligibility).unwrap();
    let n=plan.batch()*plan.slots_per_row();
    let context=(0..n*2).map(|i|(i as f32*0.13).sin()*0.3).collect();
    let proposal=(0..n).flat_map(|i|match i%3 {0=>[0.2,0.3,0.5],1=>[0.4,0.25,0.35],_=>[0.1,0.6,0.3]}).collect();
    let promoted=|values:Vec<f32>|values.into_iter().map(f64::from).collect();
    let parameters=Parameters {
        local:promoted(vec![0.1,-0.2,0.3,-0.4,0.2,0.1]),bias:promoted(vec![0.02,-0.03,0.04]),
        pair:promoted(vec![0.1,-0.2,0.3,0.4,0.1,-0.3,-0.2,0.5,0.2]),rules:promoted(vec![-0.07,0.09,0.11]),
    };
    (config,plan,targets,context,proposal,parameters)
}

fn model(device:&Device,p:&Parameters)->EnergyGuidance {
    let mut model=EnergyGuidanceConfig::new(2,3).init(device);
    let values=|v:&[f64]|v.iter().map(|&x|x as f32).collect::<Vec<_>>();
    model.local.weight=Param::from_tensor(Tensor::from_data(TensorData::new(values(&p.local),[2,3]),device));
    model.local.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(values(&p.bias),[3]),device)));
    model.interaction.weight=Param::from_tensor(Tensor::from_data(TensorData::new(values(&p.pair),[3,3]),device));
    model.rule_weights=Param::from_tensor(Tensor::from_data(TensorData::new(values(&p.rules),[3]),device));
    model
}
fn host<const D:usize>(tensor:Tensor<D>)->Vec<f64> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
}
fn close(actual:&[f64],expected:&[f64]) {
    assert_eq!(actual.len(),expected.len());
    for (i,(&a,&e)) in actual.iter().zip(expected).enumerate() {
        assert!((a-e).abs()<=2e-6+3e-4*e.abs(),"entry {i}: {a} != {e}");
    }
}
fn rngs()->Vec<StdRng> {
    [13u64,17,19].into_iter().enumerate().map(|(i,seed)| {
        let mut rng=StdRng::seed_from_u64(seed);
        for _ in 0..[5,3,7][i] {let _=rng.random::<u64>();}
        rng
    }).collect()
}
fn document_flats(plan:&SlotPlan)->Vec<Vec<usize>> {
    let mut documents=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
    for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
        documents.entry((row,slot.document)).or_default().push(row*plan.slots_per_row()+query);
    }}
    documents.into_values().collect()
}

// Independent per-document host law: no batched corruption helper, tensor energy or soft-factor
// compiler is called by this reference. Unknown rows retain detached model context, not negatives.
fn reference_graphs(plan:&SlotPlan,targets:&RelationTargets,proposal:&[f32],rngs:&mut[StdRng])
    ->(Vec<f64>,Vec<f64>,Vec<bool>) {
    let n=plan.batch()*plan.slots_per_row();let labels=3;
    let mut gold=vec![0.0;n*labels];let mut known=vec![false;n];
    for flat in 0..n {
        known[flat]=targets.relation_weight(flat)>0.0&&targets.eligibility().is_none_or(|mask|mask.relation[flat]);
        if !known[flat]&&targets.eligibility().is_some() {
            for r in 0..labels {gold[flat*labels+r]=f64::from(proposal[flat*labels+r]);}
        }else{
            let set=targets.labels(flat);
            for &r in set {gold[flat*labels+r]=f64::from(1.0/set.len() as f32);}
        }
    }
    let mut negative=gold.clone();let mut eligible=Vec::new();
    for (flats,rng) in document_flats(plan).iter().zip(rngs) {
        let choices=flats.iter().copied().filter(|&flat|known[flat]
            &&gold[flat*labels..(flat+1)*labels].iter().any(|&p|p>0.0)
            &&gold[flat*labels..(flat+1)*labels].contains(&0.0)).collect::<Vec<_>>();
        eligible.push(!choices.is_empty());
        if choices.is_empty(){continue;}
        let flat=choices[rng.random_range(0..choices.len())];
        let alternatives=(0..labels).filter(|&r|gold[flat*labels+r]==0.0).collect::<Vec<_>>();
        let weights=alternatives.iter().map(|&r|f64::from(proposal[flat*labels+r].max(0.0))).collect::<Vec<_>>();
        let total=weights.iter().sum::<f64>();
        let selected=if total>0.0&&total.is_finite() {
            let draw=rng.random::<f64>()*total;let mut cumulative=0.0;
            alternatives[weights.iter().position(|&weight|{cumulative+=weight;cumulative>draw}).unwrap_or(alternatives.len()-1)]
        }else{alternatives[rng.random_range(0..alternatives.len())]};
        negative[flat*labels..(flat+1)*labels].fill(0.0);negative[flat*labels+selected]=1.0;
    }
    (gold,negative,eligible)
}

fn reference_energies(plan:&SlotPlan,x:&[f64],z:&[f64],p:&Parameters)->Vec<f64> {
    let labels=3;let width=2;let m=plan.slots_per_row();
    document_flats(plan).iter().map(|flats| {
        let mut energy=0.0;let mut features=[0.0;3];
        for (offset,&i) in flats.iter().enumerate() {
            for r in 0..labels {
                let local=p.bias[r]+(0..width).map(|h|x[i*width+h]*p.local[h*labels+r]).sum::<f64>();
                energy+=local*z[i*labels+r];
            }
            let left=&plan.rows()[i/m][i%m];
            for &j in &flats[offset+1..] {
                let right=&plan.rows()[j/m][j%m];
                if left.subject==right.subject||left.subject==right.object||left.object==right.subject||left.object==right.object {
                    for r in 0..labels {for q in 0..labels {
                        energy+=z[i*labels+r]*0.5*(p.pair[r*labels+q]+p.pair[q*labels+r])*z[j*labels+q];
                    }}
                }
                if left.subject==right.object&&left.object==right.subject {features[0]+=z[i*labels+1]*z[j*labels+1];}
                if left.subject==right.subject {
                    features[1]+=z[i*labels+1]*z[j*labels+2]+z[i*labels+2]*z[j*labels+1];
                    if left.object!=right.object {features[2]+=z[i*labels+1]*z[j*labels+1];}
                }
            }
        }
        energy+features.iter().zip(&p.rules).map(|(&value,&weight)|value*weight).sum::<f64>()
    }).collect()
}
fn reference_losses(plan:&SlotPlan,x:&[f64],gold:&[f64],negative:&[f64],eligible:&[bool],p:&Parameters,margin:f64)->Vec<f64> {
    reference_energies(plan,x,gold,p).into_iter().zip(reference_energies(plan,x,negative,p)).zip(eligible)
        .map(|((good,bad),&known)|if known {
            let value=margin+good-bad;
            if value>0.0 {value+(-value).exp().ln_1p()} else {value.exp().ln_1p()}
        }else{0.0}).collect()
}
fn finite_difference(values:&[f64],evaluate:impl Fn(&[f64])->f64)->Vec<f64> {
    (0..values.len()).map(|i| {
        let mut positive=values.to_vec();let mut negative=values.to_vec();
        positive[i]+=1e-6;negative[i]-=1e-6;(evaluate(&positive)-evaluate(&negative))/2e-6
    }).collect()
}

#[test]
fn exp004_batched_energy_matches_independent_document_values_gradients_and_rng() {
    let (config,plan,targets,x,proposal,p)=fixture();let device=Device::ndarray().autodiff();
    let model=model(&device,&p);let [b,m]=[plan.batch(),plan.slots_per_row()];
    let context=Tensor::<3>::from_data(TensorData::new(x.clone(),[b,m,2]),&device).require_grad();
    let proposal_tensor=Tensor::<3>::from_data(TensorData::new(proposal.clone(),[b,m,3]),&device).require_grad();
    let mut actual_rngs=rngs();let mut expected_rngs=actual_rngs.clone();
    let (gold,negative,eligible)=reference_graphs(&plan,&targets,&proposal,&mut expected_rngs);
    assert_eq!(eligible,vec![true,false,true]);
    let promoted=x.into_iter().map(f64::from).collect::<Vec<_>>();
    let expected=reference_losses(&plan,&promoted,&gold,&negative,&eligible,&p,config.train.energy_rank_margin);
    let local=model.local.forward(context.clone());
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    let losses=energy_training_losses(&model,&config,local,&plan,&domains,&targets,proposal_tensor.clone(),&mut actual_rngs).unwrap();
    close(&host(losses.clone()),&expected);
    for (actual,expected) in actual_rngs.iter_mut().zip(&mut expected_rngs) {assert_eq!(actual.random::<u64>(),expected.random::<u64>());}
    let gradients=losses.sum().div_scalar(7.0).backward();
    let objective=|parameters:&Parameters,input:&[f64]|reference_losses(&plan,input,&gold,&negative,&eligible,parameters,config.train.energy_rank_margin).iter().sum::<f64>()/7.0;
    close(&host(context.grad(&gradients).unwrap()),&finite_difference(&promoted,|values|objective(&p,values)));
    close(&host(model.local.weight.val().grad(&gradients).unwrap()),&finite_difference(&p.local,|values| {
        let mut changed=p.clone();changed.local=values.to_vec();objective(&changed,&promoted)
    }));
    close(&host(model.local.bias.as_ref().unwrap().val().grad(&gradients).unwrap()),&finite_difference(&p.bias,|values| {
        let mut changed=p.clone();changed.bias=values.to_vec();objective(&changed,&promoted)
    }));
    close(&host(model.interaction.weight.val().grad(&gradients).unwrap()),&finite_difference(&p.pair,|values| {
        let mut changed=p.clone();changed.pair=values.to_vec();objective(&changed,&promoted)
    }));
    close(&host(model.rule_weights.val().grad(&gradients).unwrap()),&finite_difference(&p.rules,|values| {
        let mut changed=p.clone();changed.rules=values.to_vec();objective(&changed,&promoted)
    }));
    assert!(host(model.rule_weights.val().grad(&gradients).unwrap()).iter().all(|value|value.abs()>1e-8),
        "every retained structural coefficient must have real ranking supervision");
    assert!(proposal_tensor.grad(&gradients).is_none(),"proposal context must stay detached");
    let context_gradient=host(context.grad(&gradients).unwrap());
    for flat in &document_flats(&plan)[1] {assert_eq!(&context_gradient[flat*2..(flat+1)*2],&[0.0,0.0]);}
}

#[test]
fn exp004_batched_energy_unknown_only_is_constant_zero_without_parameter_gradients_or_rng_draws() {
    let (config,plan,_,x,proposal,p)=fixture();let device=Device::ndarray().autodiff();
    let targets=RelationTargets::new_with_eligibility(&plan,&[],3,0,0.1,TargetEligibility::none(&plan)).unwrap();
    let model=model(&device,&p);let [b,m]=[plan.batch(),plan.slots_per_row()];
    let context=Tensor::<3>::from_data(TensorData::new(x,[b,m,2]),&device).require_grad();
    let proposal=Tensor::<3>::from_data(TensorData::new(proposal,[b,m,3]),&device).require_grad();
    let mut actual_rngs=rngs();let mut expected_rngs=actual_rngs.clone();
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    let loss=energy_training_losses(&model,&config,model.local.forward(context.clone()),&plan,&domains,&targets,proposal.clone(),&mut actual_rngs).unwrap();
    assert_eq!(host(loss.clone()),vec![0.0;3]);assert!(!loss.is_tracked());
    for (actual,expected) in actual_rngs.iter_mut().zip(&mut expected_rngs) {assert_eq!(actual.random::<u64>(),expected.random::<u64>());}
    let anchor=Tensor::<1>::ones([1],&device).require_grad();
    let gradients=(loss.sum()+anchor.sum()).backward();
    assert!(model.local.weight.val().grad(&gradients).is_none(),"unknown-only rank must not create a local-weight Adam entry");
    assert!(model.local.bias.as_ref().unwrap().val().grad(&gradients).is_none());
    assert!(model.interaction.weight.val().grad(&gradients).is_none());
    assert!(model.rule_weights.val().grad(&gradients).is_none());
    assert!(context.grad(&gradients).is_none());assert!(proposal.grad(&gradients).is_none());
}

#[test]
fn energy_disabled_rank_is_constant_zero_without_parameter_gradients_or_rng_draws(){
    let (mut config,plan,targets,x,proposal,p)=fixture();config.guidance.energy_enabled=false;
    let device=Device::ndarray().autodiff();let model=model(&device,&p);
    let [b,m]=[plan.batch(),plan.slots_per_row()];
    let context=Tensor::<3>::from_data(TensorData::new(x,[b,m,2]),&device).require_grad();
    let proposal=Tensor::<3>::from_data(TensorData::new(proposal,[b,m,3]),&device).require_grad();
    let mut actual_rngs=rngs();let mut expected_rngs=actual_rngs.clone();
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    let loss=energy_training_losses(&model,&config,model.local.forward(context.clone()),&plan,&domains,&targets,proposal.clone(),&mut actual_rngs).unwrap();
    assert_eq!(host(loss.clone()),vec![0.0;3]);assert!(!loss.is_tracked());
    for (actual,expected) in actual_rngs.iter_mut().zip(&mut expected_rngs){assert_eq!(actual.random::<u64>(),expected.random::<u64>());}
    let anchor=Tensor::<1>::ones([1],&device).require_grad();
    let gradients=(loss.sum()+anchor.sum()).backward();
    assert!(model.local.weight.val().grad(&gradients).is_none());
    assert!(model.local.bias.as_ref().unwrap().val().grad(&gradients).is_none());
    assert!(model.interaction.weight.val().grad(&gradients).is_none());
    assert!(model.rule_weights.val().grad(&gradients).is_none());
    assert!(context.grad(&gradients).is_none());assert!(proposal.grad(&gradients).is_none());
}

