fn combined_rare_endpoint_case(device: &Device) {
    let positive = tensor(&[-200.0, f64::NEG_INFINITY, -1.0, f64::NEG_INFINITY], [1, 1, 4], device);
    let empty = tensor(&[-201.0, -2.0, -2.0, f64::NEG_INFINITY], [1, 1, 4], device);
    let readout = BranchReadout {
        relation: Tensor::zeros([1, 1, 1], device),
        positive: std::array::from_fn(|_| positive.clone()),
        empty: std::array::from_fn(|_| empty.clone()), supplied_spans: None,
    };
    let (_, endpoints) = readout.combined();
    let actual = host(&endpoints[0]);
    close(actual[0], -200.0 + (1.0 + (-1.0f64).exp()).ln(), 2e-6);
    close(actual[1], -2.0, 2e-6);
    close(actual[2], ((-1.0f64).exp() + (-2.0f64).exp()).ln(), 2e-6);
    assert_eq!(actual[3], f64::NEG_INFINITY, "absent support stays absent");
    let gradients = endpoints[0].clone().slice([0..1, 0..1, 0..3]).sum().backward();
    let p = host(&positive.grad(&gradients).unwrap());
    let e = host(&empty.grad(&gradients).unwrap());
    let responsibility = 1.0 / (1.0 + (-1.0f64).exp());
    for coordinate in [0, 2] {
        close(p[coordinate], responsibility, 2e-5);
        close(e[coordinate], 1.0 - responsibility, 2e-5);
    }
    close(p[1], 0.0, 2e-5); close(e[1], 1.0, 2e-5);
    close(p[3], 0.0, 2e-5); close(e[3], 0.0, 2e-5);
}

fn supplied_rare_endpoint_case(device: &Device) {
    let build_root = || {
        let model = make_model(&[0.0; 35], device);
        let (_, context) = fixture(&model, device);
        let supplied = evidence([1, 0, 0, 0, 0], [true, false, false, false, false], device);
        let call = model.call(Tensor::zeros([1, 1, 2], device), Tensor::zeros([1, 1, 3], device),
            &std::array::from_fn(|_| Tensor::zeros([1, 1, 3], device)), &model.endpoint_tables(&context),
            &relation_vectors(&model, 3), &full_relation_domain(&context, 3), &Tensor::ones([1, 1], device), &supplied);
        let root = call.with_document_root(Tensor::zeros([1, 1, 1], device), Tensor::zeros([1, 1, 1, 2], device));
        (root, supplied)
    };
    for scores in [[-200.0, -201.0, 0.0], [-0.4, -1.1, 0.2]] {
        let (root, supplied) = build_root();
        // Two distinct raw spans share start token zero; a fourth tensor rank
        // is padding, not an option, even with a large finite supplied factor.
        let factors = tensor(&[scores[0], scores[1], scores[2], 1.0e8], [1, 1, 4], device);
        let root = root.with_supplied_spans(Some(SuppliedSpans::without_byte_evidence(
            vec![vec![vec![[0, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 1]]]],
            [factors.clone(), Tensor::zeros([1, 1, 4], device)], 0)));
        let prepared = root.prepared(&supplied);
        let (positive, _) = prepared.conditional_branch_token_log_marginals();
        let normalizer = scalar_logsumexp(&scores);
        let start_zero = scalar_logsumexp(&scores[..2]) - normalizer;
        let end_one = scalar_logsumexp(&scores[1..]) - normalizer;
        for (field, expected) in [
            [start_zero, scores[2] - normalizer, f64::NEG_INFINITY],
            [scores[0] - normalizer, end_one, f64::NEG_INFINITY],
            [(2.0f64 / 3.0).ln(), (1.0f64 / 3.0).ln(), f64::NEG_INFINITY],
            [(1.0f64 / 3.0).ln(), (2.0f64 / 3.0).ln(), f64::NEG_INFINITY],
        ].into_iter().enumerate() {
            for (actual, expected) in host(&positive[field]).into_iter().zip(expected) { close(actual, expected, 3e-5); }
        }
        let ranks = host(&prepared.supplied_positive_span_log_marginals().unwrap()[0]);
        assert_eq!(ranks[3], f64::NEG_INFINITY);
        let combined = prepared.conditional_log_marginals(false).1;
        close(host(&combined[0])[0], start_zero, 3e-5);
        let gradients = positive[0].clone().slice([0..1, 0..1, 0..1]).sum().backward();
        let actual = host(&factors.grad(&gradients).unwrap());
        let pair_normalizer = scalar_logsumexp(&scores[..2]);
        for rank in 0..3 {
            let conditional = if rank < 2 { (scores[rank] - pair_normalizer).exp() } else { 0.0 };
            close(actual[rank], conditional - (scores[rank] - normalizer).exp(), 3e-5);
        }
        close(actual[3], 0.0, 3e-5);
    }
    let (root, supplied) = build_root();
    let empty = root.with_supplied_spans(Some(SuppliedSpans::without_byte_evidence(
        vec![vec![vec![]]], std::array::from_fn(|_| Tensor::zeros([1, 1, 0], device)), 0)));
    let prepared = empty.prepared(&supplied);
    for endpoint in prepared.conditional_branch_token_log_marginals().0 {
        assert!(host(&endpoint).into_iter().all(|mass| mass == f64::NEG_INFINITY));
    }
}

/// A strict supplied inventory whose legal positive mass b(z) is below one. Each positive leaf
/// is normalised on its legal inventory before evidence, so at H a materialised slot's count
/// factor (positive against EMPTY) is one, exactly as for an unmaterialised slot: a forced
/// birth gives the same root law whether the born slot was computed or not. The gold factors
/// of the legal positive tuples sum to one per root, and an empty inventory has no positive mass.
fn supplied_count_factor_case(device: &Device) {
    let model = make_model(&parameters(), device);
    let (call, _) = fixture(&model, device);
    let root = call.with_document_root(tensor(&[0.3, -0.2], [1, 1, 2], device), tensor(&[0.2, -0.4, 0.1, 0.5], [1, 1, 2, 2], device))
        .weighted(&[None, None, None, None, None], 0);
    let none = CircuitEvidence::empty(1, 1, device);
    let inventory = |spans: Vec<[usize; 4]>| {
        let width = spans.len();
        root.with_supplied_spans(Some(SuppliedSpans::without_byte_evidence(vec![vec![spans]],
            std::array::from_fn(|_| Tensor::zeros([1, 1, width], device)), 0)))
    };
    let factor = |prepared: &PreparedSharedRoot| {
        let (positive, empty) = prepared.count_slot_masses();
        host(&positive).into_iter().zip(host(&empty)).map(|(p, e)| p - e).collect::<Vec<_>>()
    };
    let open = factor(&root.prepared(&none));
    let strict = inventory(vec![[0, 0, 0, 1]]).prepared(&none);
    let legal = factor(&strict);
    for (open, legal) in open.iter().zip(&legal) {
        close(*open, 0.0, 3e-5);
        close(*legal, 0.0, 3e-5);
    }
    // The legal mass really is below one: the evidence-free relation-positive denominator
    // used before would give the strict slot a factor log b(z) < 0.
    let relation = strict.base_relation_mass(0, false);
    let [batch, queries, states] = relation.dims();
    let branches = 2;
    let mass = |message: LogValue<3>| host(&(strict.rho.clone() + message.reshape([batch, queries, 1, states])).logsumexp(3)
        .reshape([batch, queries, branches]).value());
    let b = mass(strict.base_positive_mass()).into_iter().zip(mass(relation)).map(|(legal, all)| legal - all).collect::<Vec<_>>();
    assert!(b.iter().all(|&b| b < -0.1), "the strict inventory keeps legal positive mass below one: {b:?}");
    // Both sides of a forced birth (C = 1 forced): slot 0 materialised with the circuit's factor,
    // or unmaterialised with factor one, give the same root law.
    let (positive, empty) = strict.count_slot_masses();
    let (positive, empty) = (host(&positive), host(&empty));
    let kappa = vec![vec![-1.2, -0.4, -2.0], vec![-0.3, -1.6, -1.9]];
    let forced = vec![f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY];
    let prior = host(&strict.root_log_prior());
    let law = |positive: Vec<Vec<f64>>, empty: Vec<Vec<f64>>| crate::count_node::CountInputs {
        root: prior.clone(), kappa: kappa.clone(), count_evidence: forced.clone(), positive, empty, unmaterialised: 0.0,
    }.posterior(&crate::count_node::CountEvent::unconstrained(2)).roots();
    let materialised = law(vec![positive.clone()], vec![empty.clone()]);
    let unmaterialised = law(Vec::new(), Vec::new());
    for (a, b) in materialised.iter().zip(&unmaterialised) { close(*a, *b, 3e-5); }
    // Gold factors of the legal positive tuples (relations 1 and 2 on span a) sum to one per root.
    let mut total = [f64::NEG_INFINITY; 2];
    for relation in [1i64, 2] {
        let event = JointGoldEvents::from_host(vec![0], vec![relation, 0, 0, 0, 0], vec![0], vec![true; 5], 1, device);
        let values = host(&strict.count_event_factors(&event, &Tensor::zeros([1], device), crate::joint_circuit::EVENT_TILE_ROWS));
        for z in 0..2 { total[z] = crate::count_node::log_add(total[z], values[z]); }
    }
    for value in total { close(value, 0.0, 3e-5); }
    // An empty inventory leaves no legal positive assignment.
    let (positive, _) = inventory(Vec::new()).prepared(&none).count_slot_masses();
    assert!(host(&positive).into_iter().all(|mass| mass == f64::NEG_INFINITY));
}

#[test]
fn supplied_inventory_count_factor_is_normalised_on_legal_spans_cpu() {
    supplied_count_factor_case(&Device::cpu().autodiff());
}

#[test]
fn math003_combined_endpoint_log_masses_cpu() {
    combined_rare_endpoint_case(&Device::ndarray().autodiff());
}

#[test]
fn math003_supplied_endpoint_log_masses_cpu() {
    supplied_rare_endpoint_case(&Device::cpu().autodiff());
}

#[test]
#[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
fn math003_endpoint_log_masses_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    combined_rare_endpoint_case(&device);
    supplied_rare_endpoint_case(&device);
}
