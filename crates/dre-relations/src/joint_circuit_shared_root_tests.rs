// This module is included inside joint_circuit::tests to share the independent
// raw-parameter FP64 reference and the original local circuit fixture.
fn two_slots(model: &JointCircuit, device: &Device) -> (CircuitCall, SourcePointerContext, Inputs) {
    two_slots_with_relations(model, device, &relation_vectors(model, 3))
}
fn two_slots_with_relations(model: &JointCircuit, device: &Device, relations: &Tensor<2>)
    -> (CircuitCall, SourcePointerContext, Inputs) {
    let (_, context, mut inputs) = fixture_with_inputs(model, device);
    inputs.definitions = relations.clone();
    let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]], 2), &[vec![2]]).unwrap();
    let context = context.for_plan(&plan).unwrap();
    let repeat = |x: Tensor<3>| Tensor::cat(vec![x.clone(), x], 1);
    let call = model.call(repeat(inputs.hidden.clone()), repeat(inputs.relation.clone()),
        &inputs.tokens.clone().map(repeat),&model.endpoint_tables(&context),relations,&full_relation_domain(&context,relations.dims()[0]),
        &Tensor::ones([1, 2], device), &CircuitEvidence::empty(1, 2, device));
    (call, context, inputs)
}

fn batched_two_slots(model:&JointCircuit,rows:usize,device:&Device)->CircuitCall {
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&vec![2;rows],2),&vec![vec![2];rows]).unwrap();
    let documents:Vec<_>=(0..rows).map(|row|crate::pointer::SourcePointerDocument {
        row,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)],
    }).collect();
    let mut context=SourcePointerContext::new(&plan,
        tensor(&SOURCE[..2].concat().repeat(rows),[rows,2,2],device),&documents,tensor(&SOURCE[2],[2],device)).unwrap();
    context.values=tensor(&SOURCE.concat().repeat(rows),[rows,3,2],device);
    let hidden=tensor(&HIDDEN.repeat(rows*2),[rows,2,2],device);
    let relation=tensor(&LOGITS[0].repeat(rows*2),[rows,2,3],device);
    let tokens=std::array::from_fn(|field|tensor(&LOGITS[field+1].repeat(rows*2),[rows,2,3],device));
    model.call(hidden,relation,&tokens,&model.endpoint_tables(&context),&relation_vectors(model,3),
        &full_relation_domain(&context,3),&Tensor::ones([rows,2],device),&CircuitEvidence::empty(rows,2,device))
}
const PI: [f64; 3] = [0.4, -0.7, 0.2];
const DELTA: [f64; 12] = [0.7, -0.3, -0.5, 0.8, 0.2, -0.6, -0.4, 0.9, 0.6, -0.2, -0.7, 0.3];
const WEIGHT: [[f64; 3]; 5] = [[0.7, 1.2, 0.4], [1.1, 0.3, 0.8], [0.6, 1.4, 0.5], [0.4, 0.9, 1.3], [1.2, 0.6, 0.2]];
fn root_weights(device: &Device) -> [Option<Tensor<3>>; 5] {
    std::array::from_fn(|f| Some(tensor(&[WEIGHT[f].map(f64::ln), WEIGHT[f].map(f64::ln)].concat(), [1, 2, 3], device)))
}
fn root_gold(device: &Device) -> JointGoldEvents {
    JointGoldEvents::from_host(vec![0, 0, 1], [GOLD[0], GOLD[1], GOLD[1]].concat().into_iter().map(|x| x as i64).collect(),
        vec![0, 0, 1], vec![true; 10], 2, device)
}
struct RootOracle {
    local: Vec<Vec<Dense>>,
    prior: Vec<f64>,
}
impl RootOracle {
    fn new(theta: &[f64], delta: &[f64], pi: &[f64]) -> Self {
        Self::with_logits(theta, delta, pi, LOGITS)
    }
    fn with_logits(theta: &[f64], delta: &[f64], pi: &[f64], logits: [[f64; 3]; 5]) -> Self {
        Self::with_relations(theta, delta, pi, logits, RELATIONS)
    }
    fn with_relations(theta: &[f64], delta: &[f64], pi: &[f64], logits: [[f64; 3]; 5], relations: [[f64; 2]; 3]) -> Self {
        let local = (0..2).map(|q| (0..pi.len()).map(|z| {
            let mut branch = theta.to_vec();
            for k in 0..2 { branch[20 + k] += delta[(q * pi.len() + z) * 2 + k]; }
            Dense::with_relations(&branch, HIDDEN, SOURCE, logits, relations)
        }).collect()).collect();
        Self { local, prior: softmax(pi) }
    }
    fn mass(&self, events: &[Vec<([usize; 5], [bool; 5])>; 2], weighted: bool) -> f64 {
        self.prior.iter().enumerate().map(|(z, p)| p * (0..2).map(|q| {
            self.local[q][z].entries.iter().filter(|(x, _)| events[q].is_empty() || events[q].iter()
                .any(|(v, known)| (0..5).all(|f| !known[f] || v[f] == x[f])))
                .map(|(x, p)| p * if weighted { (0..5).map(|f| WEIGHT[f][x[f]]).product::<f64>() } else { 1.0 }).sum::<f64>()
        }).product::<f64>()).sum()
    }
    fn nll(&self) -> f64 {
        let events = [GOLD.iter().map(|&v| (v, [true; 5])).collect(), vec![(GOLD[1], [true; 5])]];
        (self.mass(&[vec![], vec![]], true) / self.mass(&events, true)).ln()
    }
}
fn root_oracle_case(device: &Device) {
    let theta = parameters();
    let model = make_model(&theta, device);
    let (call, _, _) = two_slots(&model, device);
    let call = call.weighted(&root_weights(device));
    let root = call.with_document_root(tensor(&PI, [1, 1, 3], device), tensor(&DELTA, [1, 2, 3, 2], device));
    let empty = CircuitEvidence::empty(1, 2, device);
    let prepared = root.prepared(&empty);
    let oracle = RootOracle::new(&theta, &DELTA, &PI);
    let mass = oracle.mass(&[vec![], vec![]], true);
    close(host(&prepared.log_evidence())[0].exp(), mass, 5e-6);
    close(host(&root.joint_event_nll(&root_gold(device), &empty))[0], oracle.nll(), 2e-5);
    let (relation, tokens) = prepared.conditional_log_marginals(false);
    for (f, actual) in std::iter::once(relation).chain(tokens).enumerate() {
        for q in 0..2 { for v in 0..3 {
            let mut events = [vec![], vec![]];
            let mut values = [0; 5]; values[f] = v;
            let mut known = [false; 5]; known[f] = true;
            events[q].push((values, known));
            close(host(&actual)[q * 3 + v].exp(), oracle.mass(&events, true) / mass, 5e-6);
        }}
    }
    // Complete tuple probabilities sum all local paths and document states.
    for q in 0..2 { for code in 0..243usize {
        let mut n = code;
        let v = std::array::from_fn::<_, 5, _>(|_| { let x = n % 3; n /= 3; x });
        let gold = JointGoldEvents::from_host(vec![q as i64], v.map(|x| x as i64).to_vec(), vec![0], vec![true; 5], 1, device);
        let mut events = [vec![], vec![]]; events[q].push((v, [true; 5]));
        close((-host(&prepared.event_nll(&gold))[0]).exp(), oracle.mass(&events, true) / mass, 5e-6);
    }}
    // The event at slot zero leaves slot one genuinely unknown/integrated out.
    let partial = JointGoldEvents::from_host(vec![0], GOLD[0].map(|x| x as i64).to_vec(), vec![0], vec![true; 5], 1, device);
    close(host(&root.joint_event_nll(&partial, &empty))[0], host(&prepared.event_nll(&partial))[0], 2e-6);
}
#[test]
fn shared_root_fp64_masses_marginals_events_cpu() { root_oracle_case(&Device::ndarray().autodiff()); }

#[test]
fn shared_root_fp64_gradients_cpu() {
    let device = Device::ndarray().autodiff(); let theta = parameters();
    let model = make_model(&theta, &device);
    let relations = relation_vectors(&model, 3);
    let (call, _, _) = two_slots_with_relations(&model, &device, &relations);
    let weights = root_weights(&device);
    let delta = tensor(&DELTA, [1, 2, 3, 2], &device); let pi = tensor(&PI, [1, 1, 3], &device);
    let root = call.weighted(&weights).with_document_root(pi.clone(), delta.clone());
    let gradients = root.joint_event_nll(&root_gold(&device), &CircuitEvidence::empty(1, 2, &device)).sum().backward();
    let grad1 = |v: &Tensor<1>| v.grad(&gradients).map(|g| host(&g)).unwrap_or_else(|| vec![0.0; v.dims()[0]]);
    let grad2 = |v: &Tensor<2>| v.grad(&gradients).map(|g| host(&g)).unwrap_or_else(|| vec![0.0; v.dims().iter().product()]);
    let mut actual = grad2(&model.relation_projection.weight.val());
    for endpoint in &model.endpoints { actual.extend(grad2(&endpoint.weight.val())); }
    actual.extend(grad1(&model.initial_logits.val())); actual.extend(grad2(&model.transition_logits.val()));
    for gate in &model.gates { actual.extend(grad2(&gate.weight.val())); actual.extend(grad1(&gate.bias.as_ref().unwrap().val())); }
    for i in 0..theta.len() {
        let mut plus = theta.clone(); plus[i] += 1e-5; let mut minus = theta.clone(); minus[i] -= 1e-5;
        close(actual[i], (RootOracle::new(&plus, &DELTA, &PI).nll() - RootOracle::new(&minus, &DELTA, &PI).nll()) / 2e-5, 2e-4);
    }
    // Definition vectors and the shared projection both participate in the
    // same independent FP64 finite-difference oracle, including the EMPTY row.
    for (i, actual) in host(&relations.grad(&gradients).expect("supplied relation adjoints")).into_iter().enumerate() {
        let mut plus = RELATIONS; plus[i / 2][i % 2] += 1e-5;
        let mut minus = RELATIONS; minus[i / 2][i % 2] -= 1e-5;
        close(actual, (RootOracle::with_relations(&theta, &DELTA, &PI, LOGITS, plus).nll()
            - RootOracle::with_relations(&theta, &DELTA, &PI, LOGITS, minus).nll()) / 2e-5, 2e-4);
    }
    for (i, actual) in host(&delta.grad(&gradients).unwrap()).into_iter().enumerate() {
        let mut plus = DELTA; plus[i] += 1e-5; let mut minus = DELTA; minus[i] -= 1e-5;
        close(actual, (RootOracle::new(&theta, &plus, &PI).nll() - RootOracle::new(&theta, &minus, &PI).nll()) / 2e-5, 2e-4);
    }
    for (i, actual) in host(&pi.grad(&gradients).unwrap()).into_iter().enumerate() {
        let mut plus = PI; plus[i] += 1e-5; let mut minus = PI; minus[i] -= 1e-5;
        close(actual, (RootOracle::new(&theta, &DELTA, &plus).nll() - RootOracle::new(&theta, &DELTA, &minus).nll()) / 2e-5, 2e-4);
    }
    assert!(host(&delta.grad(&gradients).unwrap()).iter().any(|x| x.abs() > 1e-5));
}

#[test]
fn shared_root_zero_residual_none_parity_and_gradients_cpu() {
    let device = Device::ndarray().autodiff(); let theta = parameters();
    for weighted in [false, true] {
        let model = make_model(&theta, &device);
        let relations = relation_vectors(&model, 3);
        let (base, context, inputs) = two_slots_with_relations(&model, &device, &relations);
        let call = if weighted { base.weighted(&root_weights(&device)) } else { base.weighted(&[None, None, None, None, None]) };
        let pi = tensor(&(0..16).map(|z| z as f64 / 8.0 - 0.5).collect::<Vec<_>>(), [1, 1, 16], &device);
        let root = call.with_document_root(pi.clone(), Tensor::zeros([1, 2, 16, 2], &device));
        let evidence = CircuitEvidence::empty(1, 2, &device); let gold = root_gold(&device);
        close(host(&root.prepared(&evidence).log_evidence())[0], host(&call.log_evidence(&evidence)).iter().sum(), 2e-6);
        let (r, t) = root.prepared(&evidence).conditional_log_marginals(false);
        let (br, bt) = call.prepared(&evidence).conditional_log_marginals(false);
        for (a, b) in std::iter::once(r).chain(t).zip(std::iter::once(br).chain(bt)) {
            for (a, b) in host(&a).into_iter().zip(host(&b)) { close(a, b, 2e-6); }
        }
        let root_loss = root.joint_event_nll(&gold, &evidence).sum();
        let old_loss = call.joint_event_nll(&gold, &evidence).sum();
        close(host(&root_loss)[0], host(&old_loss)[0], 2e-6);
        let root_grad = root_loss.backward();
        // Burn consumes a tape once: the legacy comparison must have its own
        // independently rebuilt forward graph, not shared intermediate nodes.
        let old_model = make_model(&theta, &device);
        let old_relations = relation_vectors(&old_model, 3);
        let (old_call, old_context, old_inputs) = two_slots_with_relations(&old_model, &device, &old_relations);
        let old_call = if weighted { old_call.weighted(&root_weights(&device)) } else { old_call };
        let old_grad = old_call.joint_event_nll(&gold, &evidence).sum().backward();
        macro_rules! parity { ($v:expr,$old:expr) => {{ let v = $v; let old = $old;
            let a = v.grad(&root_grad).map(|g| host(&g)).unwrap_or_else(|| vec![0.0; v.dims().iter().product()]);
            let b = old.grad(&old_grad).map(|g| host(&g)).unwrap_or_else(|| vec![0.0; old.dims().iter().product()]);
            for (a,b) in a.into_iter().zip(b) { close(a,b,3e-6); } }}; }
        parity!(model.relation_projection.weight.val(),old_model.relation_projection.weight.val());
        parity!(relations,old_relations);
        parity!(model.initial_logits.val(),old_model.initial_logits.val());
        parity!(model.transition_logits.val(),old_model.transition_logits.val());
        for (a,b) in model.endpoints.iter().zip(&old_model.endpoints) { parity!(a.weight.val(),b.weight.val()); }
        for (a,b) in model.gates.iter().zip(&old_model.gates) {
            parity!(a.weight.val(),b.weight.val()); parity!(a.bias.as_ref().unwrap().val(),b.bias.as_ref().unwrap().val());
        }
        parity!(inputs.hidden,old_inputs.hidden); parity!(inputs.relation,old_inputs.relation);
        for (a,b) in inputs.tokens.into_iter().zip(old_inputs.tokens) { parity!(a,b); }
        parity!(context.values,old_context.values);
        for x in host(&pi.grad(&root_grad).unwrap()) { close(x, 0.0, 2e-6); }
    }
}

fn root_layout_case(device: &Device) {
    let device = device.clone(); let model = make_model(&parameters(), &device);
    let (call, _, _) = two_slots(&model, &device);
    let call = call.weighted(&root_weights(&device));
    let delta = tensor(&DELTA, [1, 2, 3, 2], &device); let pi = tensor(&PI, [1, 1, 3], &device);
    let root = call.with_document_root(pi.clone(), delta.clone()); let evidence = CircuitEvidence::empty(1, 2, &device);
    let u = tensor(&[0.11,0.27,0.43,0.59,0.83, 0.79,0.63,0.47,0.31,0.13], [1,2,5], &device);
    let du = tensor(&[0.37], [1,1], &device);
    let original = root.prepared(&evidence).sample_stratified(&du, &u, 16);
    let reversed = int(vec![1,0], [2], &device);
    // Restore one physical row while retaining each complete slot record.
    let mut swapped = call.clone();
    swapped.initial = swapped.initial.select(1,reversed.clone());
    swapped.leaves = swapped.leaves.map(|mut l| { l.log_potential=l.log_potential.select(1,reversed.clone()); l.neural_logits=l.neural_logits.select(1,reversed.clone());
        l.normalizer_maximum=l.normalizer_maximum.select(1,reversed.clone());l.log_normalizer=l.log_normalizer.select(1,reversed.clone());l.log_total_mass=l.log_total_mass.select(1,reversed.clone());
        l.evidence_log_weights=l.evidence_log_weights.map(|w|w.select(1,reversed.clone()));l });
    swapped.transitions=swapped.transitions.map(|x|x.select(1,reversed.clone())); swapped.transition_normalizers=swapped.transition_normalizers.map(|x|x.select(1,reversed.clone()));
    let swapped = swapped.with_document_root(pi.clone(), delta.clone().select(1,reversed.clone()));
    let draws=swapped.prepared(&evidence).sample_stratified(&du,&u.clone().select(1,reversed.clone()),16);
    assert_eq!(host_int(&draws.values),host_int(&original.values.clone().select(1,reversed.clone())));
    let (a,_) = root.prepared(&evidence).conditional_log_marginals(false);let (b,_) = swapped.prepared(&evidence).conditional_log_marginals(false);
    for (a,b) in host(&a.select(1,reversed)).into_iter().zip(host(&b)) {close(a,b,2e-6);}
    let mut padded=call.clone();padded.missing=boolean(vec![false,true],[1,2,1],&device);
    let padded=padded.with_document_root(pi.clone(),delta.clone());
    let p=padded.prepared(&evidence).sample_stratified(&du,&u,16);
    assert_eq!(p.valid.to_data().try_to_vec_as::<bool>().unwrap(),[vec![true;16],vec![false;16]].concat());
    let one=call.slot_view(0,0..1).with_document_root(pi.clone(),delta.clone().slice([0..1,0..1]));
    close(host(&padded.prepared(&evidence).log_evidence())[0],host(&one.prepared(&CircuitEvidence::empty(1,1,&device)).log_evidence())[0],2e-6);
    let empty=call.slot_view(0,0..0).with_document_root(pi,delta.slice([0..1,0..0]));
    let prepared=empty.prepared(&CircuitEvidence::empty(1,0,&device));
    assert_eq!(host(&prepared.log_evidence()),vec![0.0]);
    assert!(host(&prepared.root_log_posterior()).iter().all(|x|*x==f64::NEG_INFINITY));
    let empty_draws=prepared.sample_stratified(&du,&Tensor::zeros([1,0,5],&device),16);
    assert_eq!(empty_draws.values.to_data().shape().as_slice(),&[1,0,16,5]);
    assert_eq!(empty_draws.valid.to_data().shape().as_slice(),&[1,0,16]);
    let impossible=root.weighted(&[Some(Tensor::full([1,2,3],f32::NEG_INFINITY,&device)),None,None,None,None],0);
    assert!(host(&impossible.prepared(&evidence).log_evidence())[0].is_infinite());
    assert!(impossible.prepared(&evidence).sample_stratified(&du,&u,16).valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x|!*x));
}

#[test]
fn shared_root_slot_permutation_padding_empty_and_impossible_cpu() {
    root_layout_case(&Device::ndarray().autodiff());
}

fn shared_root_admission_body(device: &Device) {
    root_oracle_case(device);
    root_layout_case(device);
}

#[test]
fn shared_root_cuda_admission_body_cpu() {
    shared_root_admission_body(&Device::cpu().autodiff());
}

#[test]
#[ignore = "CUDA GPU window required; DRE_TEST_GPU=1"]
fn shared_root_fp64_oracle_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    shared_root_admission_body(&dre_core::gpu_device().autodiff());
}

#[test]
fn shared_root_binary_full_joint_distribution_and_draws_cpu() {
    let device = Device::ndarray().autodiff();
    let theta = parameters();
    let model = make_model(&theta, &device);
    let (_, context, inputs) = two_slots(&model, &device);
    let logits = LOGITS.map(|mut row| { row[2] = f64::NEG_INFINITY; row });
    let repeat = |v: Tensor<3>| Tensor::cat(vec![v.clone(), v], 1);
    let call = model.call(repeat(inputs.hidden), repeat(tensor(&logits[0], [1,1,3], &device)),
        &std::array::from_fn(|f| repeat(tensor(&logits[f+1], [1,1,3], &device))),
        &model.endpoint_tables(&context),&relation_vectors(&model,3),&full_relation_domain(&context,3),&Tensor::ones([1,2],&device),&CircuitEvidence::empty(1,2,&device));
    let empty = CircuitEvidence::empty(1,2,&device);
    for zero in [false, true] {
        let delta = if zero { [0.0;12] } else { DELTA };
        let root = call.with_document_root(tensor(&PI,[1,1,3],&device),tensor(&delta,[1,2,3,2],&device));
        let oracle = RootOracle::with_logits(&theta,&delta,&PI,logits);
        let mut total = 0.0;
        for left in 0..32usize { for right in 0..32usize {
            let tuple = |code:usize| std::array::from_fn::<_,5,_>(|f| (code>>f)&1);
            let a=tuple(left);let b=tuple(right);
            let gold=JointGoldEvents::from_host(vec![0,1],[a,b].concat().into_iter().map(|v|v as i64).collect(),
                vec![0,1],vec![true;10],2,&device);
            let actual=(-host(&root.joint_event_nll(&gold,&empty))[0]).exp();
            close(actual,oracle.mass(&[vec![(a,[true;5])],vec![(b,[true;5])]],false),5e-6);
            if zero { close(actual,host(&call.joint_event_nll(&gold,&empty)).iter().map(|n|(-n).exp()).product(),5e-6); }
            total+=actual;
        }}
        close(total,1.0,2e-6);
        // Joint relation-pair frequencies exercise shared Z, not independently
        // drawn slot posteriors. All five indexed channels are independently keyed.
        let p=root.prepared(&empty);
        let mut rng=1234567u64;let mut uniform=||{rng=rng.wrapping_mul(6364136223846793005).wrapping_add(1);((rng>>40) as f64+0.5)/(1u64<<24) as f64};
        let mut counts=[[0;2];2];
        for _ in 0..128 {
            let du=tensor(&[uniform()],[1,1],&device);
            let u=tensor(&(0..10).map(|_|uniform()).collect::<Vec<_>>(),[1,2,5],&device);
            let draws=p.sample_stratified(&du,&u,16);
            assert!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|x|*x));
            let values=host_int(&draws.values);
            for m in 0..16 {counts[values[m*5] as usize][values[(16+m)*5] as usize]+=1;}
        }
        for a in 0..2 {for b in 0..2 {
            let events=[vec![([a,0,0,0,0],[true,false,false,false,false])],vec![([b,0,0,0,0],[true,false,false,false,false])]];
            close(counts[a][b] as f64/2048.0,oracle.mass(&events,false),0.035);
        }}
    }
}

#[test]
fn shared_root_document_reduction_preserves_compensated_residual_cpu() {
    let device=Device::cpu().autodiff();
    let documents=vec![std::sync::Arc::new(vec![Some(0);3])];
    let plan=super::super::document_sum::DocumentSumPlan::new(&documents,3,1,&device);
    let missing=boolean(vec![false;3],[1,3,1],&device);
    let reduce=|slots:LogValue<3>|plan.sum(slots,&missing);
    let high=tensor(&[1.0e8,1.0,-1.0e8],[1,3,1],&device);
    let sum=reduce(LogValue::from_tensor(high.clone()));
    close(host_log(&sum)[0],1.0,0.0);
    let gradients=sum.value().sum().backward();
    assert_eq!(host(&high.grad(&gradients).unwrap()),vec![1.0;3]);
    for order in [[0,2,1],[1,0,2],[2,1,0]] {
        let slots=high.clone().select(1,int(order.to_vec(),[3],&device));
        close(host_log(&reduce(LogValue::from_tensor(slots)))[0],1.0,0.0);
    }
}

#[test]
#[ignore="Registered local Vulkan shared-root sampler check; requires DRE_TEST_GPU=1"]
fn shared_root_union_sampler_fixed_root_matches_exact_alternative_law_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let model=make_model(&parameters(),&device);
    let rows=1024;
    let call=batched_two_slots(&model,rows,&device);
    let fixed=[f64::NEG_INFINITY,0.0,f64::NEG_INFINITY];
    let root=call.with_document_root(tensor(&fixed.repeat(rows),[rows,1,3],&device),
        tensor(&DELTA.repeat(rows),[rows,2,3,2],&device));
    let prepared=root.prepared(&CircuitEvidence::empty(rows,2,&device));
    let gold=JointGoldEvents::from_host((0..rows).flat_map(|row|[2*row as i64,2*row as i64]).collect(),
        (0..rows).flat_map(|_|GOLD[0].into_iter().chain(GOLD[1]).map(|x|x as i64)).collect(),
        (0..rows).flat_map(|row|[row as i64,row as i64]).collect(),vec![true;rows*5],rows,&device);
    let mut rng=0x1234_5678u64;
    let mut random=||{rng=rng.wrapping_mul(6364136223846793005).wrapping_add(1);((rng>>40) as f64+0.5)/(1u64<<24) as f64};
    let slots=tensor(&(0..rows*10).map(|_|random()).collect::<Vec<_>>(),[rows,2,5],&device);
    let uniforms:Vec<_>=(0..rows).flat_map(|row|[(row as f64+0.5)/rows as f64,0.5]).collect();
    let (draws,selected)=prepared.sample_event(&gold,&tensor(&[0.3f64.ln(),0.9f64.ln()].repeat(rows),[rows*2],&device),
        &Tensor::full([rows,1],0.5,&device),&slots,&tensor(&uniforms,[rows*2],&device));
    assert!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&valid|valid));
    let oracle=RootOracle::new(&parameters(),&DELTA,&fixed);
    let probability=|tuple:[usize;5]|oracle.local[0][1].entries.iter().filter(|(value,_)|*value==tuple).map(|(_,p)|p).sum::<f64>();
    let first=0.3*probability(GOLD[0]);
    let threshold=first/(first+0.9*probability(GOLD[1]));
    let selected=host_int(&selected);
    let values=host_int(&draws.values);
    let mut counts=[0usize;3];
    for row in 0..rows {
        let alternative=usize::from(uniforms[row*2]>=threshold);
        assert_eq!(selected[row*2],(row*2+alternative) as i64);
        assert_eq!(selected[row*2+1],-1,"unknown slots are sampled, not filled with EMPTY");
        assert_eq!(&values[row*10..row*10+5],&GOLD[alternative].map(|x|x as i64));
        counts[values[row*10+5] as usize]+=1;
    }
    for relation in 0..3 {
        let expected=oracle.local[1][1].entries.iter().filter(|(value,_)|value[0]==relation).map(|(_,p)|p).sum::<f64>();
        close(counts[relation] as f64/rows as f64,expected,0.05);
    }
}

#[test]
fn shared_root_completion_updates_root_from_observed_slot_cpu() {
    let device=Device::cpu().autodiff();
    let model=make_model(&parameters(),&device);
    let rows=2048;
    let batch=64;
    assert_eq!(rows%batch,0);
    let call=batched_two_slots(&model,batch,&device);
    let root=call.with_document_root(tensor(&PI.repeat(batch),[batch,1,3],&device),
        tensor(&DELTA.repeat(batch),[batch,2,3,2],&device));
    let prepared=root.prepared(&CircuitEvidence::empty(batch,2,&device));
    let mask=[true,false,false,false,false];
    let gold=JointGoldEvents::from_host((0..batch).map(|row|2*row as i64).collect(),vec![0;batch*5],
        (0..batch as i64).collect(),mask.repeat(batch),batch,&device);
    let mut rng=0x4567_89abu64;
    let mut random=||{rng=rng.wrapping_mul(6364136223846793005).wrapping_add(1);((rng>>40) as f64+0.5)/(1u64<<24) as f64};
    let uniforms=(0..rows*10).map(|_|random()).collect::<Vec<_>>();
    let mut counts=[0usize;3];
    // The same independent document draws use one cached CPU circuit batch.
    // Generate the complete stream first; neither seed nor global strata restart.
    for first in (0..rows).step_by(batch) {
        let slots=tensor(&uniforms[first*10..(first+batch)*10],[batch,2,5],&device);
        let documents=tensor(&(first..first+batch).map(|row|(row as f64+0.5)/rows as f64)
            .collect::<Vec<_>>(),[batch,1],&device);
        let (draws,_)=prepared.sample_event(&gold,&Tensor::zeros([batch],&device),&documents,&slots,
            &Tensor::full([batch*2],0.5,&device));
        assert!(draws.valid.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&valid|valid));
        let values=host_int(&draws.values);
        for row in 0..batch {
            assert_eq!(values[row*10],0);
            counts[values[row*10+5] as usize]+=1;
        }
    }
    assert_eq!(counts.iter().sum::<usize>(),rows);
    let oracle=RootOracle::new(&parameters(),&DELTA,&PI);
    let observed=[vec![([0;5],mask)],vec![]];
    let denominator=oracle.mass(&observed,false);
    for relation in 0..3 {
        let mut event=observed.clone();
        event[1].push(([relation,0,0,0,0],mask));
        close(counts[relation] as f64/rows as f64,oracle.mass(&event,false)/denominator,0.04);
    }
}

#[test]
fn canonical_alias_completion_entropy_integrates_incoherent_encodings_cpu() {
    let device=Device::cpu().autodiff();
    let model=make_model(&parameters(),&device);
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![1]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
        &[crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"",token_offsets:&[(0,0),(0,0)]}],
        Tensor::zeros([2],&device)).unwrap();
    let definitions=relation_vectors(&model,3);
    let call=model.call(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,3],&device),
        &std::array::from_fn(|_|Tensor::zeros([1,1,3],&device)),&model.endpoint_tables(&context),
        &definitions,&full_relation_domain(&context,3),&Tensor::ones([1,1],&device),&CircuitEvidence::empty(1,1,&device));
    let weights=std::array::from_fn(|field|Some(if field==0 {
        tensor(&[f64::NEG_INFINITY,0.0,f64::NEG_INFINITY],[1,1,3],&device)
    }else{tensor(&[0.0,0.0,f64::NEG_INFINITY],[1,1,3],&device)}));
    let root=call.weighted(&weights).with_document_root(Tensor::zeros([1,1,1],&device),Tensor::zeros([1,1,1,2],&device));
    let prepared=root.prepared(&CircuitEvidence::empty(1,1,&device));
    // Byte zero is the only legal byte on both zero-width source tokens.
    // Both tokens encode boundary zero independently at every endpoint,
    // including reversed indices and non-emittable zero-width spans.
    let values:Vec<i64>=(0..16).flat_map(|code|[1,code&1,(code>>1)&1,(code>>2)&1,(code>>3)&1]).collect();
    let event=JointGoldEvents::from_host(vec![0;16],values.clone(),vec![0;16],vec![true;5],1,&device);
    close(host(&prepared.joint_event_nll(&event))[0],0.0,2e-5);
    let encoded=JointGoldEvents::from_host(vec![0],values[..5].to_vec(),vec![0],vec![true;5],1,&device);
    assert!(host(&prepared.joint_event_nll(&encoded))[0]>0.1,"encoding entropy is not canonical completion entropy");
}
