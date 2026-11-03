// Included in joint_circuit::tests; no GPU fixture or model forward is needed.
#[test]
fn relation_domains_follow_document_ids_after_cross_document_slot_permutation_cpu() {
    let device = Device::ndarray();
    let layout = DocumentLayout::packed(vec![vec![1, 2, 1], vec![2, 1]], 4);
    let original = SlotPlan::queries(&layout, &[vec![3, 1, 2], vec![1, 2]]).unwrap()
        .with_slot_padding(8);
    let permutations = vec![vec![0, 3, 1, 4, 2, 5], vec![2, 0, 1]];
    let permuted = original.permute_slots(&permutations).unwrap();
    let schemas = vec![vec![vec![0, 1], vec![0, 2], vec![0, 3]],
        vec![vec![0, 3], vec![0, 1, 2]]];
    let metadata = vec![(0, 0, vec![0, 1]), (0, 1, vec![0, 2]), (0, 2, vec![0, 3]),
        (1, 0, vec![0, 3]), (1, 1, vec![0, 1, 2])];
    let base = RelationDomains::new(&original, &metadata, 4, 0, &device).unwrap();
    let domains = RelationDomains::new(&permuted, &metadata, 4, 0, &device).unwrap();
    let all = RelationDomains::all(&permuted, 4, 0, &device);
    let masked = host(&domains.mask_logits(Tensor::zeros([2, 8, 4], &device)));
    let full = host(&all.mask_logits(Tensor::zeros([2, 8, 4], &device)));
    for row in 0..2 {
        for query in 0..8 {
            let expected: &[usize] = permuted.slot(row, query)
                .map_or(&[0], |slot| schemas[row][slot.document].as_slice());
            assert_eq!(domains.labels(row, query), expected);
            if let Some(&previous) = permutations[row].get(query) {
                assert_eq!(domains.labels(row, query), base.labels(row, previous));
            }
            for label in 0..4 {
                let at = (row * 8 + query) * 4 + label;
                assert_eq!(masked[at].is_finite(), expected.contains(&label));
                assert_eq!(full[at].is_finite(), permuted.slot(row, query).is_some() || label == 0);
            }
        }
    }
}

fn semantic_relation_domains_dynamic_inventory_case(device: &Device) {
    let projection = [0.7, -0.4];
    let vectors = [[1.0, 0.0], [0.0, 1.0], [-0.5, 0.75], [1.2, -0.3]];
    let neural = [0.2, -0.3, 0.6, -0.7];
    let mut model = JointCircuitConfig::new(2).with_states(1).init(device);
    model.relation_projection.weight = Param::from_tensor(tensor(&projection, [2, 1], device));
    for endpoint in &mut model.endpoints {
        endpoint.weight = Param::from_tensor(tensor(&[0.0; 2], [2, 1], device));
    }
    let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2]], 2), &[vec![1]]).unwrap();
    let empty = CircuitEvidence::empty(1, 1, device);
    // Reuse weights, but rebuild source projections for each independent backward.
    for count in [2, 4] {
        let permutations = [(0..count).collect::<Vec<_>>(),
            std::iter::once(0).chain((1..count).rev()).collect::<Vec<_>>()];
        for permutation in permutations {
            let context = SourcePointerContext::new(&plan,
                tensor(&[1.0, 0.0, 0.0, 1.0], [1, 2, 2], device),
                &[SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "ab", token_offsets: &[(0, 1), (1, 2)] }],
                tensor(&[0.0; 2], [2], device)).unwrap();
            let tables = model.endpoint_tables(&context);
            let allowed = permutation.iter().enumerate()
                .filter_map(|(index, &semantic)| (count == 2 || semantic != 1).then_some(index))
                .collect::<Vec<_>>();
            let selected = permutation.iter().position(|&semantic| semantic == count - 1).unwrap();
            let relations = tensor(&permutation.iter().flat_map(|&semantic| vectors[semantic]).collect::<Vec<_>>(),
                [count, 2], device);
            let logits = tensor(&permutation.iter().map(|&semantic| neural[semantic]).collect::<Vec<_>>(),
                [1, 1, count], device);
            let tokens = std::array::from_fn(|_| tensor(&[0.0, 0.0, f64::NEG_INFINITY], [1, 1, 3], device));
            let domains = RelationDomains::new(&plan, &[(0, 0, allowed.clone())], count, 0, device).unwrap();
            let call = model.call(tensor(&[0.0; 2], [1, 1, 2], device), logits.clone(), &tokens,
                &tables, &relations, &domains, &Tensor::ones([1, 1], device), &empty);
            // Independent scalar FP64 oracle for the one-state relation leaf.
            let scores = permutation.iter().map(|&semantic| neural[semantic]
                + vectors[semantic][0] * projection[0] + vectors[semantic][1] * projection[1]).collect::<Vec<_>>();
            let mass = allowed.iter().map(|&index| scores[index].exp()).sum::<f64>();
            let probabilities = (0..count).map(|index| if allowed.contains(&index) {
                scores[index].exp() / mass
            } else { 0.0 }).collect::<Vec<_>>();
            let (marginal, _) = call.prepared(&empty).conditional_log_marginals(false);
            assert_eq!(marginal.dims(), [1, 1, count]);
            for (actual, &expected) in host(&marginal).into_iter().zip(&probabilities) {
                close(actual, expected.ln(), 3e-5);
            }
            let gold = JointGoldEvents::from_host(vec![0], vec![selected as i64, 0, 0, 0, 0],
                vec![0], vec![true, false, false, false, false], 1, device);
            let loss = call.joint_event_nll(&gold, &empty);
            close(host(&loss)[0], -probabilities[selected].ln(), 3e-5);
            let gradients = loss.sum().backward();
            let adjoints = probabilities.iter().enumerate()
                .map(|(index, &probability)| probability - if index == selected { 1.0 } else { 0.0 }).collect::<Vec<_>>();
            for (actual, &expected) in host(&logits.grad(&gradients).unwrap()).into_iter().zip(&adjoints) {
                close(actual, expected, 3e-5);
            }
            let vector_adjoints = host(&relations.grad(&gradients).unwrap());
            let weight_adjoints = host(&model.relation_projection.weight.val().grad(&gradients).unwrap());
            for column in 0..2 {
                let mut expected_weight = 0.0;
                for index in 0..count {
                    close(vector_adjoints[index * 2 + column], adjoints[index] * projection[column], 3e-5);
                    expected_weight += adjoints[index] * vectors[permutation[index]][column];
                }
                close(weight_adjoints[column], expected_weight, 3e-5);
            }
        }
    }
}

#[test]
fn semantic_relation_domains_dynamic_inventory_fp64_cpu() {
    semantic_relation_domains_dynamic_inventory_case(&Device::ndarray().autodiff());
}

#[test]
#[ignore = "CUDA GPU window required; DRE_TEST_GPU=1"]
fn semantic_relation_domains_dynamic_inventory_fp64_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    semantic_relation_domains_dynamic_inventory_case(&dre_core::gpu_device().autodiff());
}
