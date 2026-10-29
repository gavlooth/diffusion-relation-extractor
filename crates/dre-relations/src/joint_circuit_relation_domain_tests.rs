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
