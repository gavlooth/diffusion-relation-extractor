#[cfg(feature = "cuda")]
use burn::module::Param;
#[cfg(feature = "cuda")]
use burn::prelude::*;
#[cfg(feature = "cuda")]
use burn::tensor::TensorData;
use dre_core::DocumentLayout;
#[cfg(feature = "cuda")]
use dre_core::gpu_device;
use dre_relations::{Candidates, DocumentEntities, Entity, SlotPlan, TokenSpan};
use dre_relations::energy_guidance::*;
use rand::{SeedableRng, rngs::StdRng};

fn plan() -> SlotPlan {
    let entities = |n| DocumentEntities { entities: (0..n).map(|i| Entity::provided(vec![TokenSpan::new(i,i+1)])).collect() };
    SlotPlan::new(&DocumentLayout::packed(vec![vec![3,2],vec![2]],5),
        &[vec![entities(3),entities(2)],vec![entities(2)]], &Candidates::AllOrderedPairs).unwrap()
}
#[cfg(feature = "cuda")]
fn host<const D:usize>(x: Tensor<D>) -> Vec<f64> { x.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect() }
#[cfg(feature = "cuda")]
fn close(actual: &[f64], expected: &[f64]) {
    let rms = (expected.iter().map(|x| x*x).sum::<f64>() / expected.len() as f64).sqrt();
    for (i,(&a,&b)) in actual.iter().zip(expected).enumerate() {
        assert!((a-b).abs() <= 1e-5*rms.max(1e-3)+1e-4*b.abs(), "{i}: {a} != {b}");
    }
}
#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn energy_gradient_finite_difference_and_autodiff() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let plan = plan();
    let topology = EnergyTopology::from_plan(&plan,&device);
    let model = EnergyGuidanceConfig::new(2,3).init(&device);
    let (b,m) = (plan.batch(),plan.slots_per_row());
    let x: Vec<f32> = (0..b*m*2).map(|i| (i as f32 * 0.31).sin()).collect();
    let z: Vec<f32> = (0..b*m*3).map(|i| 0.2 + (i%3) as f32 * 0.13).collect();
    let context = Tensor::from_data(TensorData::new(x.clone(),[b,m,2]),&device).require_grad();
    let state = Tensor::from_data(TensorData::new(z.clone(),[b,m,3]),&device).require_grad();
    let w = host(model.local.weight.val());
    let bias = host(model.local.bias.as_ref().unwrap().val());
    let pair = host(model.interaction.weight.val());
    let reference = |values: &[f64]| {
        let mut result = vec![0.0;topology.documents.len()];
        for (row,slots) in plan.rows().iter().enumerate() {
            for (k,slot) in slots.iter().enumerate() {
                let i=row*m+k;
                let d=topology.documents.iter().position(|key| *key==(row,slot.document)).unwrap();
                for r in 0..3 {
                    let local=bias[r]+(0..2).map(|h| x[i*2+h] as f64*w[h*3+r]).sum::<f64>();
                    result[d]+=local*values[i*3+r];
                }
                for &j in plan.neighbors(i).iter().filter(|&&j| j>i) {
                    for r in 0..3 { for s in 0..3 {
                        result[d]+=values[i*3+r]*0.5*(pair[r*3+s]+pair[s*3+r])*values[j*3+s];
                    }}
                }
            }
        }
        result
    };
    let values: Vec<f64> = z.into_iter().map(f64::from).collect();
    let energy=model.forward(context.clone(),state.clone(),&topology);
    close(&host(energy.clone()),&reference(&values));
    let gradient=host(model.gradient(context.clone(),state.clone(),&topology));
    let mut finite=vec![0.0;values.len()];
    for i in 0..values.len() {
        let mut plus=values.clone(); let mut minus=values.clone();
        plus[i]+=1e-6; minus[i]-=1e-6;
        finite[i]=(reference(&plus).iter().sum::<f64>()-reference(&minus).iter().sum::<f64>())/2e-6;
    }
    close(&gradient,&finite);
    let grads=energy.sum().backward();
    close(&host(state.grad(&grads).unwrap()),&finite);
    assert!(host(context.grad(&grads).unwrap()).iter().any(|x| x.abs()>1e-6));
    let logits=Tensor::<3>::zeros([b,m,3],&device);
    let corrected=host(model.correct_logits(context,state,logits,&topology,0.2));
    let expected: Vec<_> = finite.chunks(3).flat_map(|g| { let e:Vec<_>=g.iter().map(|x|(-0.2*x).exp()).collect(); let s:f64=e.iter().sum(); e.into_iter().map(move |x| x/s) }).collect();
    close(&corrected,&expected);
    println!("energy: independent f64 sums, central differences, autodiff and correction agree");
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn energy_rank_loss_decreases_on_toy_set() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device=gpu_device().autodiff();
    let plan=plan(); let topology=EnergyTopology::from_plan(&plan,&device);
    let (b,m)=(plan.batch(),plan.slots_per_row());
    let mut model=EnergyGuidanceConfig::new(2,3).init(&device);
    model.local.weight=Param::from_tensor(Tensor::zeros([2,3],&device));
    model.local.bias=Some(Param::from_tensor(Tensor::zeros([3],&device)));
    model.interaction.weight=Param::from_tensor(Tensor::zeros([3,3],&device));
    let context=Tensor::<3>::zeros([b,m,2],&device);
    let graph=|label| { let mut values=vec![0.0;b*m*3]; for (row,slots) in plan.rows().iter().enumerate() {for k in 0..slots.len(){values[(row*m+k)*3+label]=1.0;}} Tensor::from_data(TensorData::new(values,[b,m,3]),&device) };
    let gold=graph(1); let negative=graph(2);
    let eligible=Tensor::<1>::ones([topology.documents.len()],&device);
    let loss=|model:&EnergyGuidance| energy_rank_loss(model.forward(context.clone(),gold.clone(),&topology),model.forward(context.clone(),negative.clone(),&topology),eligible.clone(),1.0);
    let initial=host(loss(&model))[0];
    for _ in 0..30 {
        let grads=loss(&model).backward();
        let bias=model.local.bias.as_ref().unwrap().val();
        model.local.bias=Some(Param::from_tensor((bias.clone()-bias.grad(&grads).unwrap().mul_scalar(0.05)).detach()));
        let w=model.interaction.weight.val();
        model.interaction.weight=Param::from_tensor((w.clone()-w.grad(&grads).unwrap().mul_scalar(0.05)).detach());
    }
    let final_loss=host(loss(&model))[0];
    assert!(final_loss<initial*0.1,"rank loss {initial} -> {final_loss}");
    assert_eq!(model.rerank(context,&[negative,gold],&topology,None),vec![1;topology.documents.len()]);
    println!("energy_rank_loss: {initial:.6} -> {final_loss:.6}");
}

#[test]
fn energy_corruption_respects_unknown_and_multilabel_targets() {
    let plan=plan(); let labels=3; let n=plan.batch()*plan.slots_per_row();
    let mut gold=vec![0.0;n*labels]; let proposal=vec![1.0;n*labels]; let mut known=vec![false;n];
    gold[0]=0.5;gold[1]=0.5;known[0]=true;
    let mut rng=StdRng::seed_from_u64(42);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,labels,0,&Device::ndarray());
    let (negative,eligible)=corrupt_plausible_graph(&plan,&domains,&gold,&proposal,&known,labels,&mut rng);
    assert_eq!(&negative[..3],&[0.0,0.0,1.0]);
    assert_eq!(&negative[3..],&gold[3..]);
    assert_eq!(eligible,vec![1.0,0.0,0.0]);
}

#[test]
fn energy_corruption_never_uses_foreign_labels_even_with_zero_native_proposal_mass() {
    let plan=plan(); let labels=4; let n=plan.batch()*plan.slots_per_row();
    let documents=plan.rows().iter().enumerate().flat_map(|(row,slots)| {
        let mut documents=Vec::new();
        for slot in slots {
            if documents.last().is_none_or(|(_,document,_)|*document!=slot.document) {
                documents.push((row,slot.document,vec![0,1]));
            }
        }
        documents
    }).collect::<Vec<_>>();
    let domains=dre_relations::joint_circuit::RelationDomains::new(&plan,&documents,labels,0,&Device::ndarray()).unwrap();
    let mut gold=vec![0.0;n*labels]; let mut known=vec![false;n]; let mut proposal=vec![0.0;n*labels];
    gold[1]=1.0;known[0]=true;proposal[2]=1.0;
    let original=gold.clone();
    let (negative,eligible)=corrupt_plausible_graph(&plan,&domains,&gold,&proposal,&known,labels,&mut StdRng::seed_from_u64(31));
    assert_eq!(&negative[..4],&[1.0,0.0,0.0,0.0]);
    assert_eq!(&negative[4..],&original[4..],"unknown pairs stay untouched");
    assert_eq!(eligible,vec![1.0,0.0,0.0]);
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn soft_constraint_energy_features_match_f64_gradient() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device=gpu_device().autodiff();
    let factors=SoftConstraintFactors::new(&[
        SoftFactor{document:0,left:0,right:None,feature:0},
        SoftFactor{document:0,left:1,right:Some(2),feature:1},
        SoftFactor{document:0,left:0,right:Some(3),feature:2},
        SoftFactor{document:0,left:1,right:Some(3),feature:3},
    ],1,4,&device);
    let z=Tensor::<3>::from_data(TensorData::new(vec![0.2,0.8,0.7,0.3],[1,2,2]),&device).require_grad();
    let weights=Tensor::<1>::from_floats([0.3,-0.2,0.8,0.4],&device).require_grad();
    let values=host(z.clone());let w=host(weights.clone());
    let reference=|x:&[f64]|w[0]*x[0]+w[1]*x[1]*x[2]+w[2]*x[0]*x[3]+w[3]*x[1]*x[3];
    let finite:Vec<_>=(0..4).map(|i|{let mut p=values.clone();let mut m=values.clone();p[i]+=1e-6;m[i]-=1e-6;(reference(&p)-reference(&m))/2e-6}).collect();
    let energy=factors.energy(z.clone(),weights.clone());
    close(&host(energy.clone()),&[reference(&values)]);
    close(&host(factors.gradient(z.clone(),weights.clone())),&finite);
    let grads=energy.backward();
    close(&host(z.grad(&grads).unwrap()),&finite);
    close(&host(weights.grad(&grads).unwrap()),&[values[0],values[1]*values[2],values[0]*values[3],values[1]*values[3]]);
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn grouped_soft_factor_reductions_preserve_documents_and_weight_adjoints() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let terms: Vec<_> = (0..4099).map(|i| SoftFactor {
        document: (i * 7 % 3),
        left: i % 8,
        right: (i % 3 != 0).then_some((i * 3 + 1) % 8),
        feature: i % 4,
    }).collect();
    let factors = SoftConstraintFactors::new(&terms, 4, 8, &device);
    let values: Vec<f32> = (0..8).map(|i| (i+1) as f32 / 16.0).collect();
    let w = [0.3f32,-0.2,0.8,0.4];
    let z = Tensor::<3>::from_data(TensorData::new(values.clone(), [1,4,2]), &device).require_grad();
    let weights = Tensor::<1>::from_floats(w, &device).require_grad();
    let mut reference = vec![0.0f64; 4];
    let mut dz = vec![0.0f64; 8];
    let mut dw = vec![0.0f64; 4];
    for term in &terms {
        let left = f64::from(values[term.left]);
        let right = term.right.map_or(1.0, |index| f64::from(values[index]));
        let weight = f64::from(w[term.feature]);
        reference[term.document] += weight * left * right;
        dz[term.left] += weight * right;
        if let Some(index) = term.right { dz[index] += weight * left; }
        dw[term.feature] += left * right;
    }
    let output = factors.energy(z.clone(), weights.clone());
    close(&host(output.clone()), &reference);
    close(&host(factors.gradient(z.clone(), weights.clone())), &dz);
    let gradients = output.sum().backward();
    close(&host(z.grad(&gradients).unwrap()), &dz);
    close(&host(weights.grad(&gradients).unwrap()), &dw);
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn discrete_ranking_matches_dense_one_hot_and_independent_f64() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let plan = plan();
    let (b,m,r) = (plan.batch(),plan.slots_per_row(),7);
    let mut model = EnergyGuidanceConfig::new(2,r).init(&device);
    model.rule_weights = Param::from_tensor(Tensor::from_floats([0.3,-0.2,0.8,0.4],&device));
    let x: Vec<_> = (0..b*m*2).map(|i| (i as f32 * 0.31).sin()).collect();
    let context = Tensor::from_data(TensorData::new(x.clone(),[b,m,2]),&device);
    let w = host(model.local.weight.val());
    let bias = host(model.local.bias.as_ref().unwrap().val());
    let pair = host(model.interaction.weight.val());
    let weights = host(model.rule_weights.val());
    let topology = EnergyTopology::from_plan(&plan,&device);
    let terms: Vec<_> = (0..67).map(|i| {
        let d = i % topology.documents.len();
        let (row,doc) = topology.documents[d];
        let k = plan.rows()[row].iter().position(|s| s.document == doc).unwrap();
        let left = (row*m+k)*r+i%r;
        SoftFactor { document:d, left, right:(i%3 != 0).then_some((row*m+k)*r+(i+2)%r), feature:i%4 }
    }).collect();
    let factors = SoftConstraintFactors::new(&terms,topology.documents.len(),b*m*r,&device);
    let candidates: Vec<Vec<_>> = (0..8).map(|seed| (0..b*m).map(|i| (i*3+seed)%r).collect()).collect();
    let counts: Vec<Vec<_>> = candidates.iter().map(|labels| {
        let mut counts = vec![[0u64;4];topology.documents.len()];
        for term in &terms {
            if labels[term.left/r] == term.left%r && term.right.is_none_or(|v| labels[v/r] == v%r) {
                counts[term.document][term.feature] += 1;
            }
        }
        counts
    }).collect();
    let actual = model.discrete_energies(context.clone(),&candidates.iter().map(Vec::as_slice).collect::<Vec<_>>(),&topology,&counts);
    let expanded: Vec<_> = candidates.iter().map(|labels| {
        let mut values = vec![0.0;b*m*r];
        for (i,&label) in labels.iter().enumerate() { values[i*r+label] = 1.0; }
        Tensor::from_data(TensorData::new(values,[b,m,r]),&device)
    }).collect();
    assert_eq!(model.rerank(context.clone(),&expanded,&topology,Some(&factors)),select_energy_candidates(&actual));
    for (labels,actual) in candidates.iter().zip(actual) {
        let mut one_hot = vec![0.0;b*m*r];
        for (i,&label) in labels.iter().enumerate() { one_hot[i*r+label] = 1.0; }
        let dense = model.forward_with_factors(context.clone(),
            Tensor::from_data(TensorData::new(one_hot,[b,m,r]),&device),&topology,&factors);
        let mut reference = vec![0.0;topology.documents.len()];
        for (row,slots) in plan.rows().iter().enumerate() { for (k,slot) in slots.iter().enumerate() {
            let i = row*m+k;
            let d = topology.documents.iter().position(|key| *key == (row,slot.document)).unwrap();
            let a = labels[i];
            reference[d] += bias[a]+(0..2).map(|h| f64::from(x[i*2+h])*w[h*r+a]).sum::<f64>();
            for &j in plan.neighbors(i).iter().filter(|&&j|j > i) {
                reference[d] += 0.5*(pair[a*r+labels[j]]+pair[labels[j]*r+a]);
            }
        }}
        for term in &terms {
            let active = labels[term.left/r] == term.left%r
                && term.right.is_none_or(|v| labels[v/r] == v%r);
            if active { reference[term.document] += weights[term.feature]; }
        }
        close(&actual,&host(dense));
        close(&actual,&reference);
    }
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn final_categorical_ranking_counterexamples_match_expanded_across_threads() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    use rayon::prelude::*;
    let device = gpu_device();
    let document = DocumentEntities { entities: (0..8).map(|i|
        Entity::provided(vec![TokenSpan::new(i,i+1)])).collect() };
    let plan = SlotPlan::new(&DocumentLayout::one_document_per_row(&[8],8),
        &[vec![document]],&Candidates::Supplied(vec![vec![(1..8).map(|i|(0,i)).collect()]])).unwrap();
    let topology = EnergyTopology::from_plan(&plan,&device);
    let mut model = EnergyGuidanceConfig::new(2,2).init(&device);
    model.local.weight = Param::from_tensor(Tensor::from_data(TensorData::new(vec![1.0,0.0,0.0,1.0],[2,2]),&device));
    model.local.bias = Some(Param::from_tensor(Tensor::zeros([2],&device)));
    model.interaction.weight = Param::from_tensor(Tensor::zeros([2,2],&device));
    model.rule_weights = Param::from_tensor(Tensor::from_floats([0.1,0.0,0.0,0.0],&device));
    let terms: Vec<_> = (0..7).map(|i| SoftFactor { document:0,left:i*2,right:None,feature:0 }).collect();
    let factors = SoftConstraintFactors::new(&terms,1,14,&device);
    let candidates = [vec![0;7],vec![1;7]];
    let categorical: Vec<_> = candidates.iter().map(Vec::as_slice).collect();
    let expanded: Vec<_> = candidates.iter().map(|labels| {
        let values = labels.iter().flat_map(|&label|if label == 0 {[1.0,0.0]} else {[0.0,1.0]}).collect::<Vec<_>>();
        Tensor::from_data(TensorData::new(values,[1,7,2]),&device)
    }).collect();
    let run = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
        (0..2).into_par_iter().map(|case| {
            let values = if case == 0 {
                vec![16_777_216.0,0.5,1.0,0.0,-16_777_216.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
            } else {
                vec![0.0,0.7,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]
            };
            let context = Tensor::from_data(TensorData::new(values,[1,7,2]),&device);
            let counts = if case == 0 {vec![vec![[0;4]],vec![[0;4]]]}
                else {vec![vec![[7,0,0,0]],vec![[0;4]]]};
            let scores = model.discrete_energies(context.clone(),&categorical,&topology,&counts);
            let selected = select_energy_candidates(&scores);
            let expanded_selected = model.rerank(context,&expanded,&topology,(case == 1).then_some(&factors));
            assert_eq!(selected,expanded_selected);
            assert_eq!(selected,vec![1]);
            if case == 0 { assert_eq!(scores,vec![vec![1.0],vec![0.5]]); }
            else { assert_eq!(scores[0],vec![7.0*f64::from(0.1f32)]); }
            (scores,selected)
        }).collect::<Vec<_>>()
    });
    assert_eq!(run(1),run(4));
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn soft_graph_ranking_preserves_fractional_bilinear_polynomial() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let plan = plan();
    let topology = EnergyTopology::from_plan(&plan,&device);
    let (b,m) = (plan.batch(),plan.slots_per_row());
    let mut model = EnergyGuidanceConfig::new(2,2).init(&device);
    model.local.weight = Param::from_tensor(Tensor::zeros([2,2],&device));
    model.local.bias = Some(Param::from_tensor(Tensor::zeros([2],&device)));
    model.interaction.weight = Param::from_tensor(Tensor::from_data(
        TensorData::new(vec![1.0,0.0,0.0,0.0],[2,2]),&device));
    let candidates: Vec<_> = [0.36f32,0.35].into_iter().map(|p|
        Tensor::from_data(TensorData::new([p,1.0-p].repeat(b*m),[b,m,2]),&device)).collect();
    // Both candidates have the same argmax. Their true pair terms are p², not one-hot zeros.
    assert_eq!(model.rerank(Tensor::zeros([b,m,2],&device),&candidates,&topology,None),
        vec![1;topology.documents.len()]);
}
