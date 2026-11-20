//! CPU checks of the objective's host parts. The bound (T10) and the gradient mask (T11) are
//! tested on the chain in `dre_relations::triplet_head::tests`; the groups (T12) in
//! `production_loop`'s tests.
use super::*;

fn example() -> (ProductionExample, RelationExtractorConfig) {
    super::super::exp004_tests::example()
}

/// n_d, the batch normaliser's count: five fields per labelled fact plus END on an exhaustive
/// document with free capacity; a partial document adds the variable c only with facts or known negatives.
#[test]
fn target_variables_count_fields_and_the_extra_variable_cpu() {
    let (mut example, config) = example();
    assert!(exhaustive_source(&example.record.source));
    let facts = gold_identities(&example, &config).unwrap().len();
    assert_eq!(facts, 1);
    assert_eq!(target_variables(&example, &config).unwrap(), 5 * facts + 1);
    example.record.source = "redfm".into();
    assert_eq!(target_variables(&example, &config).unwrap(), 5 * facts + 1);
    example.record.relations.clear();
    let without = target_variables(&example, &config).unwrap();
    assert_eq!(without, usize::from(has_negatives(&example, &config).unwrap()));
}

#[test]
fn absent_products_are_disjoint_from_gold_and_each_other() {
    let gold = GoldTriplet { label: 3, alternatives: vec![
        RawAlternative { tokens: [3, 1, 2, 5, 6], bytes: [0; 4] },
    ]};
    let sets = vec![
        TupleSet { relations: vec![3], subjects: vec![[1, 2], [7, 8]], objects: vec![[5, 6], [9, 10]] },
        TupleSet { relations: vec![3], subjects: vec![[1, 2]], objects: vec![[9, 10], [11, 12]] },
        TupleSet { relations: vec![4], subjects: vec![[1, 2]], objects: vec![[5, 6]] },
    ];
    let result = disjoint_absence(sets, std::slice::from_ref(&gold));
    let mut seen = BTreeSet::new();
    for set in &result {
        assert_eq!(set.relations.len(), 1);
        assert_eq!(set.subjects.len(), 1);
        for &object in &set.objects {
            assert!(seen.insert((set.relations[0], set.subjects[0], object)), "overlapping absent tuple");
            assert!(!(set.relations[0] == 3 && set.subjects[0] == [1, 2] && object == [5, 6]), "absent intersects fact");
        }
    }
    assert_eq!(seen.len(), 5);
}

/// The fresh draws are keyed by the document, never by packing: the same document at another
/// row or with another neighbour draws the same time, coin and masks.
#[test]
fn time_and_masks_are_keyed_by_the_document_cpu() {
    let (example, _) = example();
    let key = source_key(&example, 3, 7, 11);
    assert_eq!(key, source_key(&example, 3, 7, 11));
    assert_ne!(key, source_key(&example, 4, 7, 11));
    let times = (0..4096u64).map(|seed| f64::from(indexed_uniform(seed, key, 0, 0, 0, TIME_PURPOSE))).collect::<Vec<_>>();
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    assert!((mean - 0.5).abs() < 0.02 && times.iter().all(|t| (0.0..1.0).contains(t)), "t is uniform on [0,1): mean {mean}");
}

/// The first pass sees x_t as extraction would (contract D6): a partial document whose variable c
/// is revealed gives the loss its gap constraint and known negatives, but the first pass's
/// condition is the state's own evidence, with no label constraint; hidden fields reach only the
/// target.
#[test]
fn first_pass_condition_is_the_extraction_form_of_the_state_cpu() {
    let mut state = ChainEvidence::hidden(4);
    state.fields[0][0] = FieldEvidence::Values(vec![3]);
    state.continues_through = Some(0);
    let mut exhaustive_state = ChainEvidence::hidden(3);
    exhaustive_state.fields[0][1] = FieldEvidence::Values(vec![1]);
    exhaustive_state.continues_through = Some(0);
    let fact = RawAlternative { tokens: [3, 1, 2, 5, 6], bytes: [0; 4] };
    let set = TupleSet { relations: vec![3], subjects: vec![[1, 2]], objects: vec![[5, 6]] };
    let negative = TupleSet { relations: vec![4], subjects: vec![[1, 2]], objects: vec![[5, 6]] };
    // Partial: one fact at slot 0 with its object start hidden, c revealed. Exhaustive: one fact
    // with its relation hidden, END hidden.
    let mut partial_hidden = vec![false; 6];
    partial_hidden[3] = true;
    let mut exhaustive_hidden = vec![false; 6];
    exhaustive_hidden[0] = true;
    exhaustive_hidden[5] = true;
    let draw = |hidden: Vec<bool>| DocumentDraw { positions: vec![0], alternatives: vec![fact.clone()], hidden, extra: true, time: 0.5, soft_mask: true };
    let states = vec![state.clone(), exhaustive_state.clone()];
    let events = rollout_events(states.clone(), &[draw(partial_hidden), draw(exhaustive_hidden)], &[false, true],
        &[vec![set.clone()], vec![set.clone()]], &[vec![negative.clone()], Vec::new()]);
    assert_eq!(events.first, states);
    assert!(events.first.iter().all(|evidence| evidence.gap_constraint.is_none() && evidence.absent.is_empty()));
    let mut condition = state.clone();
    condition.gap_constraint = Some(GapConstraint { facts: vec![set], positions: vec![0] });
    condition.absent = vec![negative];
    assert_eq!(events.condition, vec![condition.clone(), exhaustive_state.clone()]);
    let mut target = condition;
    target.fields[0][3] = FieldEvidence::Values(vec![5]);
    let mut exhaustive_target = exhaustive_state;
    exhaustive_target.fields[0][0] = FieldEvidence::Values(vec![3]);
    exhaustive_target.stopped_by = Some(1);
    assert_eq!(events.target, vec![target, exhaustive_target]);
}

/// The width limit of the span prior's intervals sets the normaliser of L_span.
#[test]
fn scored_intervals_follow_the_width_limit_cpu() {
    assert_eq!(scored_intervals(3, 28), 6);
    assert_eq!(scored_intervals(5, 2), 9);
    assert_eq!(scored_intervals(0, 28), 0);
}

/// Decision 3's sign measurement (plan §B5 step 7, §A2.5): on the same frames (document, update,
/// seed: the same time, masks, alignment and draws), the gradient of the soft-evidence strength κ
/// with S1's soft input open and with it closed (E_MASK at the hidden fields while λ keeps acting
/// as the evidence strength). Gradient descent moves κ against the gradient: if κ's descent
/// direction is negative only while the soft input is open, the guess m enters twice (as input and
/// as circuit evidence) and κ < 0 cancels the double count. Only frames whose document drew the
/// soft mask (coin p_sm) carry κ; the others are counted and left out. Real model and documents:
/// DRE_SIGN_BUNDLE (a training bundle), DRE_SIGN_RECORDS (prepared JSONL), DRE_SIGN_DOCUMENTS,
/// DRE_SIGN_UPDATES (frames per document).
#[test]
#[ignore = "reads a real bundle and prepared records (DRE_SIGN_*) on the GPU"]
fn soft_evidence_strength_gradient_sign_with_the_soft_input_closed_and_open_gpu() {
    use std::io::BufRead;
    let variable = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} names the measured input"));
    let plain = dre_core::gpu_device(); let device = plain.clone().autodiff();
    let bundle = crate::train::checkpoint_bundle::load_bundle(std::path::Path::new(&variable("DRE_SIGN_BUNDLE")), &device).unwrap();
    let (model, config, tokenizer) = (bundle.model, bundle.config, bundle.tokenizer);
    let labels = crate::schema_domain::native_label_indices(&config.ontology).unwrap();
    let documents: usize = variable("DRE_SIGN_DOCUMENTS").parse().unwrap();
    let updates: usize = variable("DRE_SIGN_UPDATES").parse().unwrap();
    let file = std::fs::File::open(variable("DRE_SIGN_RECORDS")).unwrap();
    let examples = std::io::BufReader::new(file).lines().map(|line| line.unwrap()).filter(|line| !line.trim().is_empty())
        .filter_map(|line| crate::train::production_data::prepare_example(serde_json::from_str(&line).unwrap(), &tokenizer, &labels,
            config.encoder.max_tokens).unwrap())
        .filter(|example| target_variables(example, &config).is_ok_and(|n| n > 0)).take(documents).collect::<Vec<_>>();
    assert_eq!(examples.len(), documents, "enough scored documents");
    let pad = tokenizer.special_id("<pad>").unwrap();
    let inventory = model.prepare_relation_inventory(&tokenizer, &config.ontology.relations, &device).unwrap();
    let limits = crate::train::production_loop::ProductionOptions::default().packing_limits(&config);
    let kappa = |objective: &JointObjective| objective.gradients.as_ref().and_then(|grads| grads.get::<1>(model.denoiser.soft_evidence.id))
        .map_or([0.0; 2], |gradient| { let values = host(gradient); [f64::from(values[0]), f64::from(values[1])] });
    let (mut frames, mut unmasked) = (Vec::new(), 0usize);
    let mut sums = [[0.0f64; 2]; 2];
    let mut descent_negative = [[0usize; 2]; 2];
    for (index, example) in examples.iter().enumerate() {
        let single = std::slice::from_ref(example);
        let plan = triplet_plans(single, &limits).unwrap();
        assert_eq!(plan.len(), 1, "one document, one microbatch");
        for update in 0..updates {
            let mut measured = [[0.0f64; 2]; 2]; let mut soft = [0.0f32; 2];
            for (closed, gradient) in [false, true].into_iter().zip(&mut measured) {
                CLOSED_SOFT_INPUT.with(|cell| cell.set(closed));
                device.seed(crate::train::production_loop::seed(config.train.sampling_seed, update, index));
                let objective = objective(&model, &config, single, &plan[0], update, config.train.sampling_seed, 0, pad, &inventory, &device).unwrap();
                soft[usize::from(closed)] = host(objective.denoising_metrics.clone().inner())[super::DenoisingMetric::SoftMaskedDocuments as usize];
                *gradient = kappa(&objective);
                assert!(gradient.iter().all(|value| value.is_finite()), "κ's gradient is finite");
            }
            CLOSED_SOFT_INPUT.with(|cell| cell.set(false));
            assert_eq!(soft[0], soft[1], "both passes read the same frame");
            if soft[0] == 0.0 { unmasked += 1; continue; }
            for (state, gradient) in measured.iter().enumerate() {
                for family in 0..2 {
                    sums[state][family] += gradient[family];
                    descent_negative[state][family] += usize::from(gradient[family] > 0.0);
                }
            }
            frames.push(serde_json::json!({"document": example.record.id, "update": update,
                "open": {"relation": measured[0][0], "endpoint": measured[0][1]},
                "closed": {"relation": measured[1][0], "endpoint": measured[1][1]}}));
        }
    }
    let measured = frames.len().max(1) as f64;
    let summary = serde_json::json!({"kind": "soft_evidence_sign", "frames": frames.len(), "frames_without_soft_mask": unmasked,
        "mean_gradient": {"open": {"relation": sums[0][0] / measured, "endpoint": sums[0][1] / measured},
            "closed": {"relation": sums[1][0] / measured, "endpoint": sums[1][1] / measured}},
        "frames_where_descent_lowers_kappa": {"open": {"relation": descent_negative[0][0], "endpoint": descent_negative[0][1]},
            "closed": {"relation": descent_negative[1][0], "endpoint": descent_negative[1][1]}},
        "semantics": "gradient of the objective with respect to κ (per family); descent lowers κ where the gradient is positive",
        "per_frame": frames});
    eprintln!("{summary}");
    assert!(summary["frames"].as_u64().unwrap() > 0, "at least one frame drew the soft mask");
}
