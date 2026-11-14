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
        let root = root.with_supplied_spans(Some(SuppliedSpans {
            spans: vec![vec![vec![[0, 0, 0, 1], [0, 1, 0, 1], [1, 1, 0, 1]]]],
            no_relation: 0, role_log_factors: [factors.clone(), Tensor::zeros([1, 1, 4], device)],
        }));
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
    let empty = root.with_supplied_spans(Some(SuppliedSpans {
        spans: vec![vec![vec![]]], no_relation: 0,
        role_log_factors: std::array::from_fn(|_| Tensor::zeros([1, 1, 0], device)),
    }));
    let prepared = empty.prepared(&supplied);
    for endpoint in prepared.conditional_branch_token_log_marginals().0 {
        assert!(host(&endpoint).into_iter().all(|mass| mass == f64::NEG_INFINITY));
    }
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
