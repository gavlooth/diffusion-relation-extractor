use super::*;
use crate::pointer::SourcePointerDocument;
use crate::SlotPlan;
use burn::module::{ModuleVisitor, Param};

fn host<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap()
}
fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        if actual.is_finite() && expected.is_finite() {
            assert!((actual - expected).abs() <= 3e-5 + 2e-4 * expected.abs(), "{actual} != {expected}");
        } else { assert_eq!(actual, expected); }
    }
}
fn small_head(device: &Device, width: usize) -> MentionHead {
    MentionHeadConfig::new(width).with_source_hidden(4).with_heads(1).with_head_dim(4)
        .with_scorer_width(12).with_width_embedding(3).with_feedforward_hidden(8).with_span_chunk(3).init(device)
}
fn context(device: &Device, text: &str, offsets: &[(usize, usize)]) -> (BatchLayout, SourcePointerContext) {
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[offsets.len()], offsets.len()), device);
    let plan = SlotPlan::queries(&layout.host, &[vec![1]]).unwrap();
    let source = Tensor::zeros([1, offsets.len(), 4], device);
    let context = SourcePointerContext::new(&plan, source,
        &[SourcePointerDocument { row: 0, document: 0, first_token: 0, text, token_offsets: offsets }],
        Tensor::zeros([4], device)).unwrap();
    (layout, context)
}

#[test]
fn mention_enumeration_matches_every_span_oracle_with_packing_and_overlaps_cpu() {
    let layout = DocumentLayout::packed(vec![vec![4, 2], vec![3], vec![]], 8);
    for max_width in 1..=10 {
        let spans = enumerate_mention_spans(&layout, max_width);
        let mut oracle = Vec::new();
        for (row, documents) in layout.documents_per_row().iter().enumerate() {
            let mut offset = 0;
            for (document, &length) in documents.iter().enumerate() {
                for start in offset..offset + length {
                    for end in start + 1..=offset + length {
                        if end - start <= max_width {
                            oracle.push(MentionSpan { row, document, token_start: start, token_end: end });
                        }
                    }
                }
                offset += length;
            }
        }
        assert_eq!(spans, oracle);
        assert_eq!(spans.iter().collect::<BTreeSet<_>>().len(), spans.len());
    }
    let spans = enumerate_mention_spans(&layout, 4);
    for (start, end) in [(0, 4), (0, 3), (1, 4), (1, 2)] {
        assert!(spans.contains(&MentionSpan { row: 0, document: 0, token_start: start, token_end: end }));
    }
    assert!(!spans.iter().any(|span| span.row == 0 && span.token_start < 4 && span.token_end > 4));
}

#[test]
fn mention_prefix_means_match_direct_oracle_and_do_not_mix_documents_cpu() {
    let device = Device::ndarray().autodiff();
    let layout = DocumentLayout::packed(vec![vec![4, 3]], 8);
    let source = float((0..32).map(|index| (index as f32 - 7.0) / 13.0).collect(), [1, 8, 4], &device).require_grad();
    let spans = enumerate_mention_spans(&layout, 4);
    let features = span_features(source.clone().reshape([8, 4]), document_prefix(source.clone(), &layout), 8, &spans);
    let values = host(&source); let actual = host(&features);
    for (index, span) in spans.iter().enumerate() {
        for channel in 0..4 {
            assert_eq!(actual[index * 12 + channel], values[span.token_start * 4 + channel]);
            assert_eq!(actual[index * 12 + 4 + channel], values[(span.token_end - 1) * 4 + channel]);
            let interior = if span.token_end - span.token_start > 2 {
                (span.token_start + 1..span.token_end - 1).map(|token| values[token * 4 + channel]).sum::<f32>()
                    / (span.token_end - span.token_start - 2) as f32
            } else { 0.0 };
            close(&[actual[index * 12 + 8 + channel]], &[interior]);
        }
    }
    let selected = spans.iter().position(|span| span.token_start == 4 && span.token_end == 7).unwrap();
    let gradients = features.slice([selected..selected + 1, 8..12]).sum().backward();
    let gradient = host(&source.grad(&gradients).unwrap());
    for token in 0..8 { close(&gradient[token * 4..token * 4 + 4], &[if token == 5 { 1.0 } else { 0.0 }; 4]); }
}

#[test]
fn mention_top_k_ties_are_raw_offset_ordered_deduplicated_and_document_local_cpu() {
    let layout = DocumentLayout::packed(vec![vec![60, 1]], 61);
    let candidate = |start, document| ScoredMention { span: MentionSpan { row: 0, document, token_start: if document == 0 { start } else { 60 },
        token_end: if document == 0 { start + 1 } else { 61 } }, raw_start: start, raw_end: start + 1, start_byte: 0, end_byte: 1, score: 2.0 };
    let mut values: Vec<_> = (0..60).rev().map(|start| candidate(start, 0)).collect();
    let mut duplicate = candidate(0, 0); duplicate.span.token_end = 2; values.push(duplicate);
    values.push(candidate(0, 1));
    let selected = select_top_mentions(values.clone(), &layout, 0.1, 2.0);
    assert_eq!(selected.len(), 33);
    assert_eq!(selected[..32].iter().map(|value| value.raw_start).collect::<Vec<_>>(), (0..32).collect::<Vec<_>>());
    assert_eq!(selected[0].span.token_end, 1);
    assert_eq!(selected[32].span.document, 1);
    values.reverse();
    assert_eq!(selected, select_top_mentions(values.clone(), &layout, 0.1, 2.0));
    let signed_zeros = (0..60).rev().map(|start| {
        let mut value = candidate(start, 0); value.score = if start % 2 == 0 { -0.0 } else { 0.0 }; value
    }).collect();
    assert_eq!(select_top_mentions(signed_zeros, &layout, 0.1, 0.0).iter().map(|value| value.raw_start).collect::<Vec<_>>(),
        (0..32).collect::<Vec<_>>());
    assert!(select_top_mentions(values.clone(), &layout, 0.1, 2.01).is_empty());
    assert_eq!(select_top_mentions(values, &layout, 0.75, 0.0).len(), 46);
}

#[test]
fn mention_exhaustive_and_partial_losses_have_exact_values_and_unknown_zero_gradients_cpu() {
    let device = Device::ndarray().autodiff();
    let (layout, context) = context(&device, "abcd", &[(0, 2), (2, 4)]);
    let spans = enumerate_mention_spans(&layout.host, 1);
    for source in ["redocred", "redfm", "sredfm", "klue", "webred"] {
        let complete = source == "redocred";
        let logits = float(vec![0.0, if complete { 0.0 } else { f32::NAN }], [2], &device).require_grad();
        let bytes = Tensor::full([2, context.byte_classes], -(3.0f64).ln(), &device).require_grad();
        let output = MentionOutput { spans: spans.clone(), logits: logits.clone(), start_byte_log_probs: bytes.clone(), end_byte_log_probs: bytes.clone() };
        let targets = build_mention_targets(&spans, &context,
            &[MentionGoldDocument { row: 0, document: 0, source, gold_spans: &[(0, 1)], weight: 1.0 }],
            &[0.0, if complete { 0.0 } else { f32::NAN }], 7);
        assert_eq!(targets.positive_intervals, 1);
        assert_eq!(targets.negative_intervals, usize::from(complete));
        let loss = mention_loss(&output, &targets);
        close(&host(&loss.bce), &[(2.0f32).ln()]);
        close(&host(&loss.byte), &[2.0 * (3.0f32).ln()]);
        let gradients = loss.total.backward();
        close(&host(&logits.grad(&gradients).unwrap()), &if complete { [-0.25, 0.25] } else { [-0.5, 0.0] });
        let byte_gradient = host(&bytes.grad(&gradients).unwrap());
        assert!(byte_gradient[..context.byte_classes].iter().any(|value| value.abs() > 0.0));
        assert!(byte_gradient[context.byte_classes..].iter().all(|&value| value == 0.0));
    }
}

#[test]
fn mention_equivalent_bytes_marginalize_without_contradictory_interval_targets_cpu() {
    let device = Device::ndarray().autodiff();
    let (layout, context) = context(&device, "éX", &[(0, 0), (0, 2), (2, 3)]);
    let spans = enumerate_mention_spans(&layout.host, 3);
    let targets = build_mention_targets(&spans, &context,
        &[MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &[(0, 2), (0, 2), (1, 2), (2, 2)], weight: 1.0 }],
        &vec![0.0; spans.len()], 3);
    assert_eq!(targets.unavailable_mentions, 2); // invalid UTF-8 start and empty raw span
    assert_eq!(targets.documents[0].byte_mentions.len(), 1);
    let reps = &targets.documents[0].byte_mentions[0];
    assert_eq!(reps.len(), context.span_endpoints(0, 0, 0, 2).len());
    for target in reps { assert!(targets.documents[0].positive.contains(&target.interval)); }
    assert!(targets.documents[0].negative.iter().all(|index| !targets.documents[0].positive.contains(index)));
    let count = spans.len();
    let output = MentionOutput { spans, logits: Tensor::zeros([count], &device),
        start_byte_log_probs: Tensor::full([count, context.byte_classes], -2.0, &device),
        end_byte_log_probs: Tensor::full([count, context.byte_classes], -3.0, &device) };
    close(&host(&mention_loss(&output, &targets).byte), &[5.0]);
}

#[test]
fn mention_empty_complete_documents_sample_32_negatives_and_partial_empty_is_zero_cpu() {
    let device = Device::ndarray();
    let offsets: Vec<_> = (0..50).map(|token| (token, token + 1)).collect();
    let (layout, context) = context(&device, &"a".repeat(50), &offsets);
    let spans = enumerate_mention_spans(&layout.host, 1);
    let scores: Vec<_> = (0..spans.len()).map(|index| index as f32).collect();
    let complete = build_mention_targets(&spans, &context,
        &[MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &[], weight: 1.0 }], &scores, 25);
    assert_eq!(complete.negative_intervals, 32);
    assert!((34..50).all(|index| complete.documents[0].negative.contains(&index)));
    let repeated = build_mention_targets(&spans, &context,
        &[MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &[], weight: 1.0 }], &scores, 25);
    assert_eq!(complete.documents[0].negative, repeated.documents[0].negative);
    let partial = build_mention_targets(&spans, &context,
        &[MentionGoldDocument { row: 0, document: 0, source: "redfm", gold_spans: &[], weight: 1.0 }], &scores, 25);
    let output = MentionOutput { spans, logits: Tensor::full([50], f32::NAN, &device),
        start_byte_log_probs: Tensor::full([50, 2], f32::NAN, &device), end_byte_log_probs: Tensor::full([50, 2], f32::NAN, &device) };
    assert_eq!(host(&mention_loss(&output, &partial).total), vec![0.0]);
}

#[test]
fn mention_negative_sampling_survives_physical_regrouping_cpu() {
    let device = Device::ndarray();
    let offsets: Vec<_> = (0..50).map(|token| (token, token + 1)).collect();
    let text = "a".repeat(50);
    let (one, context_one) = context(&device, &text, &offsets);
    let packed = BatchLayout::new(DocumentLayout::packed(vec![vec![3, 50]], 53), &device);
    let plan = SlotPlan::queries(&packed.host, &[vec![0, 1]]).unwrap();
    let context_two = SourcePointerContext::new(&plan, Tensor::zeros([1, 53, 4], &device), &[
        SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "xyz", token_offsets: &[(0, 1), (1, 2), (2, 3)] },
        SourcePointerDocument { row: 0, document: 1, first_token: 3, text: &text, token_offsets: &offsets },
    ], Tensor::zeros([4], &device)).unwrap();
    let spans_one = enumerate_mention_spans(&one.host, 1); let spans_two = enumerate_mention_spans(&packed.host, 1);
    let a = build_mention_targets(&spans_one, &context_one, &[MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &[], weight: 1.0 }], &vec![0.0; spans_one.len()], 99);
    let b = build_mention_targets(&spans_two, &context_two, &[MentionGoldDocument { row: 0, document: 1, source: "redocred", gold_spans: &[], weight: 1.0 }], &vec![0.0; spans_two.len()], 99);
    let a: Vec<_> = a.documents[0].negative.iter().map(|&index| spans_one[index].token_start).collect();
    let b: Vec<_> = b.documents[0].negative.iter().map(|&index| spans_two[index].token_start - 3).collect();
    assert_eq!(a, b);
}

#[test]
fn mention_byte_decoding_uses_inside_piece_utf8_offsets_and_preserves_raw_text_cpu() {
    let device = Device::ndarray();
    for (text, start, end) in [("αβγ", 2, 4), ("e\u{301}x", 1, 3), ("éx", 0, 2)] {
        let original = text.to_owned();
        let (layout, context) = context(&device, text, &[(0, text.len())]);
        let spans = enumerate_mention_spans(&layout.host, 1);
        let logits = |selected| {
            let values = (0..context.byte_classes).map(|index| if index == selected { 7.0 } else { -3.0 }).collect();
            log_softmax(float(values, [1, context.byte_classes], &device).mask_fill(
                context.byte_outside.clone().slice([0..1, 0..1]).reshape([1, context.byte_classes]), f32::NEG_INFINITY), 1)
        };
        let output = MentionOutput { spans, logits: Tensor::full([1], 10.0, &device),
            start_byte_log_probs: logits(start), end_byte_log_probs: logits(end) };
        let mut head = small_head(&device, 1); head.score_threshold = -100.0;
        let decoded = head.decode(&output, &context, &layout).unwrap();
        let offsets = text.char_indices().count() + 1;
        assert_eq!(decoded.len(), 4.min(offsets * (offsets - 1) / 2));
        assert_eq!((decoded[0].raw_start, decoded[0].raw_end), (start, end));
        assert!(decoded.iter().all(|mention| text.get(mention.raw_start..mention.raw_end).is_some()));
        assert_eq!(text, original);
    }
}

fn packed_fixture(device: &Device, dirty: bool) -> (BatchLayout, Tensor<3>, SourcePointerContext) {
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![3, 2], vec![1]], 7), device);
    let plan = SlotPlan::queries(&layout.host, &[vec![1, 1], vec![1]]).unwrap();
    let source = float((0..56).map(|index| {
        let row = index / 28; let token = index / 4 % 7;
        if token < if row == 0 { 5 } else { 1 } { (index as f32 * 0.21).sin() }
        else if dirty { if index % 2 == 0 { f32::NAN } else { f32::INFINITY } } else { 0.0 }
    }).collect(), [2, 7, 4], device).require_grad();
    let context = SourcePointerContext::new(&plan, source.clone(), &[
        SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "abé", token_offsets: &[(0, 1), (1, 2), (2, 4)] },
        SourcePointerDocument { row: 0, document: 1, first_token: 3, text: "xy", token_offsets: &[(0, 1), (1, 2)] },
        SourcePointerDocument { row: 1, document: 0, first_token: 0, text: "z", token_offsets: &[(0, 1)] },
    ], Tensor::zeros([4], device)).unwrap();
    (layout, source, context)
}

struct ParameterGradients<'a> { gradients: &'a burn::tensor::Gradients, values: Vec<Option<Vec<f32>>> }
impl ModuleVisitor for ParameterGradients<'_> {
    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
        self.values.push(parameter.val().grad(self.gradients).map(|gradient| host(&gradient)));
    }
}

#[test]
fn mention_h2_dirty_padding_outputs_and_gradients_match_and_reach_encoder_and_byte_queries_cpu() {
    let device = Device::ndarray().autodiff(); device.seed(20261023);
    let head = small_head(&device, 3);
    let run = |dirty| {
        let (layout, input, context) = packed_fixture(&device, dirty);
        let output = head.forward(input.clone(), &layout, &context);
        let scores = host(&output.logits);
        let targets = build_mention_targets(&output.spans, &context, &[
            MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &[(1, 4)], weight: 1.0 },
            MentionGoldDocument { row: 0, document: 1, source: "redfm", gold_spans: &[(0, 1)], weight: 1.0 },
            MentionGoldDocument { row: 1, document: 0, source: "redocred", gold_spans: &[], weight: 1.0 },
        ], &scores, 91);
        let priors = output.token_priors(&layout);
        let loss = mention_loss(&output, &targets).total + (priors[0].clone().sum() + priors[1].clone().sum()) * 0.01;
        assert!(host(&loss)[0].is_finite());
        let gradients = loss.backward();
        let input_gradient = host(&input.grad(&gradients).unwrap());
        assert!(input_gradient.iter().all(|value| value.is_finite()));
        assert!(input_gradient[..20].iter().any(|value| value.abs() > 1e-7));
        for (row, valid) in [(0, 5), (1, 1)] {
            assert!(input_gradient[row * 28 + valid * 4..(row + 1) * 28].iter().all(|&value| value == 0.0));
        }
        for projection in [&head.start_byte_query, &head.end_byte_query, &head.span_to_byte] {
            let values = host(&projection.weight.val().grad(&gradients).expect("byte projection gradient"));
            assert!(values.iter().all(|value| value.is_finite()));
            assert!(values.iter().any(|value| value.abs() > 1e-8));
        }
        let mut parameters = ParameterGradients { gradients: &gradients, values: Vec::new() }; head.visit(&mut parameters);
        (scores, host(&output.start_byte_log_probs), host(&output.end_byte_log_probs), input_gradient, parameters.values)
    };
    let clean = run(false); let dirty = run(true);
    close(&dirty.0, &clean.0); close(&dirty.1, &clean.1); close(&dirty.2, &clean.2); close(&dirty.3, &clean.3);
    for (dirty, clean) in dirty.4.iter().zip(&clean.4) {
        match (dirty, clean) { (Some(dirty), Some(clean)) => close(dirty, clean), (None, None) => {}, _ => panic!("gradient presence changed") }
    }
}

#[test]
fn mention_attention_has_no_cross_document_output_or_gradient_cpu() {
    let device = Device::ndarray().autodiff(); let head = small_head(&device, 3);
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![3, 2]], 5), &device);
    let source = float((0..20).map(|index| (index as f32 * 0.13).cos()).collect(), [1, 5, 4], &device).require_grad();
    let packed = head.mention_features(source.clone(), &layout);
    let separate = head.mention_features(source.clone().slice([0..1, 0..3]),
        &BatchLayout::new(DocumentLayout::one_document_per_row(&[3], 3), &device));
    close(&host(&packed.clone().slice([0..1, 0..3])), &host(&separate));
    let gradients = packed.slice([0..1, 0..3]).powf_scalar(2.0).sum().backward();
    let gradient = host(&source.grad(&gradients).unwrap());
    assert!(gradient[..12].iter().any(|value| value.abs() > 1e-8));
    assert!(gradient[12..].iter().all(|&value| value == 0.0));
}

#[test]
fn mention_all_span_priors_match_logmeanexp_and_leave_none_and_padding_zero_cpu() {
    let device = Device::ndarray().autodiff();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![3, 1]], 6), &device);
    let spans = enumerate_mention_spans(&layout.host, 2);
    let logits = float((0..spans.len()).map(|index| index as f32 - 3.0).collect(), [spans.len()], &device).require_grad();
    let output = MentionOutput { spans: spans.clone(), logits: logits.clone(), start_byte_log_probs: Tensor::zeros([spans.len(), 1], &device), end_byte_log_probs: Tensor::zeros([spans.len(), 1], &device) };
    let priors = output.token_priors(&layout); let scores = host(&logits);
    for role in 0..2 {
        let actual = host(&priors[role]);
        for token in 0..7 {
            let values: Vec<_> = spans.iter().enumerate().filter(|(_, span)| if role == 0 { span.token_start == token } else { span.token_end - 1 == token }).map(|(index, _)| scores[index] as f64).collect();
            let expected = if values.is_empty() { 0.0 } else { (values.iter().map(|value| value.exp()).sum::<f64>() / values.len() as f64).ln() as f32 };
            close(&[actual[token]], &[expected]);
        }
    }
    let gradients = (priors[0].clone().sum() + priors[1].clone().sum()).backward();
    assert!(host(&logits.grad(&gradients).unwrap()).iter().all(|value| value.is_finite() && *value > 0.0));
    let head = small_head(&device, 2);
    for strength in head.prior_strengths() { close(&host(&strength), &[0.1]); }
}

#[test]
fn mention_inventory_deduplicates_exact_mentions_counts_width_tails_and_rejects_validation_cpu() {
    let device = Device::ndarray();
    let (layout, context) = context(&device, "abcd", &[(0, 1), (1, 2), (2, 3), (3, 4)]);
    let gold = [(0, 4), (0, 4), (1, 3)];
    let inventory = measure_gold_mentions(&context, &[MentionInventoryDocument { row: 0, document: 0, source: "redocred", language: "en", split: "train", gold_spans: &gold }], "tokenizer-sha", "data-sha").unwrap();
    assert_eq!(inventory.pooled.unique_mentions, 2);
    assert_eq!(inventory.pooled.width_max, Some(4));
    assert_eq!(inventory.recommended_max_width, Some(4));
    assert_eq!(inventory.recommended_rho, Some(0.75));
    let mut builder = MentionInventoryBuilder::new("tokenizer-sha", "data-sha").unwrap();
    builder.observe("redocred", "en", "train", "abcd", &[(0, 1), (1, 2), (2, 3), (3, 4)], &gold).unwrap();
    assert_eq!(inventory, builder.finish());
    let spans = enumerate_mention_spans(&layout.host, 2);
    let targets = build_mention_targets(&spans, &context, &[MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &gold, weight: 1.0 }], &vec![0.0; spans.len()], 0);
    assert_eq!(targets.beyond_width_mentions, 1);
    assert_eq!(targets.unavailable_mentions, 1);
    let mut builder = MentionInventoryBuilder::new("tokenizer-sha", "data-sha").unwrap();
    assert!(builder.observe("redocred", "en", "validation", "a", &[(0, 1)], &[(0, 1)]).is_err());
    builder.observe("redocred", "en", "train", "é", &[(0, 2)], &[(1, 2)]).unwrap();
    let impossible = builder.finish();
    assert_eq!(impossible.pooled.unavailable_mentions, 1);
    assert_eq!(impossible.recommended_max_width, None);
}

#[test]
fn mention_inventory_uses_overall_and_stratum_tails_and_all_small_strata_cpu() {
    let mut builder = MentionInventoryBuilder::new("exact-tokenizer", "train-shards").unwrap();
    for _ in 0..1000 {
        builder.observe("redocred", "en", "train", "a", &[(0, 1)], &[(0, 1)]).unwrap();
    }
    builder.observe("redocred", "en", "train", "abcdefghij",
        &(0..10).map(|token| (token, token + 1)).collect::<Vec<_>>(), &[(0, 10)]).unwrap();
    builder.observe("redfm", "ko", "train", "abcdefg",
        &(0..7).map(|token| (token, token + 1)).collect::<Vec<_>>(), &[(0, 7)]).unwrap();
    let inventory = builder.finish();
    assert_eq!(inventory.pooled.width_p999, Some(7));
    assert_eq!(inventory.pooled.width_max, Some(10));
    assert_eq!(inventory.recommended_max_width, Some(7));
    assert_eq!(inventory.recommended_rho, Some(1.5));
    let large = inventory.strata.iter().find(|stratum| stratum.source == "redocred").unwrap();
    assert_eq!(large.distribution.unique_mentions, 1001);
    assert_eq!(large.distribution.width_p999, Some(1));
}

#[test]
fn mention_mixed_source_loss_is_document_normalized_not_interval_count_normalized_cpu() {
    let device = Device::ndarray();
    let spans = (0..4).map(|token| MentionSpan { row: 0, document: usize::from(token > 0), token_start: token, token_end: token + 1 }).collect();
    let output = MentionOutput { spans, logits: float(vec![0.0, 2.0, 2.0, 2.0], [4], &device),
        start_byte_log_probs: Tensor::zeros([4, 1], &device), end_byte_log_probs: Tensor::zeros([4, 1], &device) };
    let targets = MentionTargets { documents: vec![
        MentionDocumentTargets { row: 0, document: 0, weight: 1.0, positive: vec![0], negative: vec![], byte_mentions: vec![],ranking_rivals:vec![] },
        MentionDocumentTargets { row: 0, document: 1, weight: 3.0, positive: vec![1, 2, 3], negative: vec![], byte_mentions: vec![],ranking_rivals:vec![] },
    ], positive_intervals: 4, ..Default::default() };
    let expected = ((2.0f64).ln() + 3.0 * (1.0 + (-2.0f64).exp()).ln()) / 4.0;
    close(&host(&mention_loss(&output, &targets).total), &[expected as f32]);
}

#[test]
fn mention_empty_packed_bank_has_no_fallback_or_nonfinite_padding_loss_cpu() {
    let device = Device::ndarray();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![]], 4), &device);
    let plan = SlotPlan::queries(&layout.host, &[vec![]]).unwrap();
    let source = Tensor::full([1, 4, 4], f32::NAN, &device);
    let context = SourcePointerContext::new(&plan, source.clone(), &[], Tensor::zeros([4], &device)).unwrap();
    let head = small_head(&device, 3);
    let output = head.forward(source, &layout, &context);
    assert!(output.spans.is_empty());
    assert_eq!(output.logits.dims(), [0]);
    assert!(head.decode(&output, &context, &layout).unwrap().is_empty());
    for prior in output.token_priors(&layout) { assert_eq!(host(&prior), vec![0.0; 5]); }
    assert_eq!(host(&mention_loss(&output, &MentionTargets::default()).total), vec![0.0]);
}

#[test]
fn mention_import_byte_query_means_have_fresh_ids_and_trainable_gradients_cpu() {
    let device = Device::ndarray().autodiff(); let pointer = PointerHead::new(4, &device);
    let mut head = small_head(&device, 2); head.initialize_byte_queries(&pointer);
    close(&host(&head.start_byte_query.weight.val()), &host(&((pointer.subject_start_byte_query.weight.val() + pointer.object_start_byte_query.weight.val()) / 2.0)));
    close(&host(&head.end_byte_query.weight.val()), &host(&((pointer.subject_end_byte_query.weight.val() + pointer.object_end_byte_query.weight.val()) / 2.0)));
    assert_ne!(head.start_byte_query.weight.id, pointer.subject_start_byte_query.weight.id);
    assert_ne!(head.end_byte_query.weight.id, pointer.object_end_byte_query.weight.id);
    let gradients = (head.start_byte_query.weight.val().sum() + head.end_byte_query.weight.val().sum()).backward();
    assert!(head.start_byte_query.weight.val().grad(&gradients).is_some());
    assert!(pointer.subject_start_byte_query.weight.val().grad(&gradients).is_none());
}

#[test]
fn mention_complete_positive_documents_use_four_negatives_half_hard_cpu() {
    let device = Device::ndarray();
    let offsets: Vec<_> = (0..50).map(|token| (token, token + 1)).collect();
    let (layout, context) = context(&device, &"a".repeat(50), &offsets);
    let spans = enumerate_mention_spans(&layout.host, 1);
    let scores = (0..50).map(|token| token as f32).collect::<Vec<_>>();
    let targets = build_mention_targets(&spans, &context,
        &[MentionGoldDocument { row: 0, document: 0, source: "redocred", gold_spans: &[(0, 1)], weight: 1.0 }],
        &scores, 711);
    assert_eq!(targets.documents[0].positive, vec![0]);
    assert_eq!(targets.negative_intervals, 4);
    assert!(targets.documents[0].negative.contains(&49));
    assert!(targets.documents[0].negative.contains(&48));
    assert!(!targets.documents[0].negative.contains(&0));
}

#[test]
fn mention_decode_reports_typed_nonfinite_errors_but_ignores_illegal_byte_classes_cpu() {
    let device = Device::ndarray();
    let (layout, context) = context(&device, "é", &[(0, 2)]);
    let head = small_head(&device, 1);
    let output = MentionOutput {
        spans: enumerate_mention_spans(&layout.host, 1),
        logits: float(vec![1.0], [1], &device),
        start_byte_log_probs: float(vec![-0.5, f32::NEG_INFINITY, -1.0], [1, 3], &device),
        end_byte_log_probs: float(vec![-1.0, f32::NEG_INFINITY, -0.5], [1, 3], &device),
    };
    assert!(head.decode(&output, &context, &layout).is_ok());
    for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = output.clone(); bad.logits = float(vec![nonfinite], [1], &device);
        assert_eq!(head.decode(&bad, &context, &layout), Err(MentionDecodeError::Nonfinite));
        let mut bad = output.clone();
        bad.start_byte_log_probs = float(vec![-0.5, f32::NEG_INFINITY, nonfinite], [1, 3], &device);
        assert_eq!(head.decode(&bad, &context, &layout), Err(MentionDecodeError::Nonfinite));
        let mut bad = output.clone();
        bad.end_byte_log_probs = float(vec![-1.0, f32::NEG_INFINITY, nonfinite], [1, 3], &device);
        assert_eq!(head.decode(&bad, &context, &layout), Err(MentionDecodeError::Nonfinite));
    }
    let mut bad = output;
    bad.spans[0].token_start = 2;
    assert!(matches!(head.decode(&bad, &context, &layout), Err(MentionDecodeError::InvalidSource(_))));
}

#[test]
fn mention_joint_interval_byte_ranking_has_exact_gradients_and_masks_unknown_rivals_cpu() {
    let device=Device::ndarray().autodiff();
    let spans=(0..3).map(|token|MentionSpan {row:0,document:0,token_start:token,token_end:token+1}).collect();
    // The positive has the better interval score but worse decoded grounding score: 2-2-2 < 1+0+0.
    let logits=float(vec![2.0,1.0,f32::NAN],[3],&device).require_grad();
    let starts=float(vec![-2.0,-7.0,0.0,-8.0,f32::NAN,f32::NAN],[3,2],&device).require_grad();
    let ends=float(vec![-9.0,-2.0,-8.0,0.0,f32::NAN,f32::NAN],[3,2],&device).require_grad();
    let output=MentionOutput {spans,logits:logits.clone(),start_byte_log_probs:starts.clone(),end_byte_log_probs:ends.clone()};
    let targets=MentionTargets {documents:vec![MentionDocumentTargets {row:0,document:0,weight:1.0,
        positive:vec![0],negative:vec![1],byte_mentions:vec![vec![MentionByteTarget {interval:0,start_byte:0,end_byte:1}]],
        ranking_rivals:vec![MentionByteTarget {interval:1,start_byte:0,end_byte:1}]}],positive_intervals:1,negative_intervals:1,
        ..Default::default()};
    let loss=mention_loss(&output,&targets);
    close(&host(&loss.ranking),&[(1.0f32+3.0f32.exp()).ln()]);
    let gradients=loss.ranking.backward();let probability=1.0/(1.0+(-3.0f32).exp());
    close(&host(&logits.grad(&gradients).unwrap()),&[-probability,probability,0.0]);
    close(&host(&starts.grad(&gradients).unwrap()),&[-probability,0.0,probability,0.0,0.0,0.0]);
    close(&host(&ends.grad(&gradients).unwrap()),&[0.0,-probability,0.0,probability,0.0,0.0]);
}

#[test]
fn mention_joint_ranking_recovers_a_gold_byte_proposal_excluded_by_actual_document_top_k_cpu() {
    let device=Device::ndarray().autodiff();let offsets=(0..40).map(|token|(token,token+1)).collect::<Vec<_>>();
    let (layout,context)=context(&device,&"a".repeat(40),&offsets);
    let mut head=small_head(&device,1);head.rho=0.0;
    let logits=float((0..40).map(|token|if token==39 {2.0}else{3.0}).collect(),[40],&device).require_grad();
    let starts=Tensor::full([40,2],-(2.0f64).ln(),&device).require_grad();
    let ends=Tensor::full([40,2],-(2.0f64).ln(),&device).require_grad();
    let output=MentionOutput {spans:enumerate_mention_spans(&layout.host,1),logits:logits.clone(),
        start_byte_log_probs:starts.clone(),end_byte_log_probs:ends.clone()};
    let before=head.decode(&output,&context,&layout).unwrap();assert_eq!(before.len(),32);
    assert!(!before.iter().any(|candidate|candidate.raw_start==39));
    let targets=head.build_targets_seeded(&output,&context,&[MentionGoldDocument {row:0,document:0,source:"redocred",
        gold_spans:&[(39,40)],weight:1.0}],&[7]).unwrap();
    assert_eq!(targets.documents[0].byte_mentions[0][0].interval,39,"top-K cannot remove the positive loss row");
    assert_eq!(targets.documents[0].ranking_rivals.len(),32,"ranking uses the unchanged proposal budget");
    let loss=mention_loss(&output,&targets);assert!(host(&loss.ranking)[0]>0.0);
    let gradients=loss.ranking.backward();
    let improved=MentionOutput {spans:output.spans.clone(),
        logits:logits.clone()-logits.grad(&gradients).unwrap()*2.0,
        start_byte_log_probs:log_softmax(starts.clone()-starts.grad(&gradients).unwrap()*2.0,1),
        end_byte_log_probs:log_softmax(ends.clone()-ends.grad(&gradients).unwrap()*2.0,1)};
    assert!(head.decode(&improved,&context,&layout).unwrap().iter().any(|candidate|(candidate.raw_start,candidate.raw_end)==(39,40)));
    let partial=head.build_targets_seeded(&output,&context,&[MentionGoldDocument {row:0,document:0,source:"redfm",
        gold_spans:&[(39,40)],weight:1.0}],&[7]).unwrap();
    assert!(partial.documents[0].ranking_rivals.is_empty(),"unannotated byte alternatives in partial sources remain unknown");
    assert_eq!(host(&mention_loss(&output,&partial).ranking),vec![0.0]);
}

#[test]
fn mention_joint_rival_budget_matches_true_document_length_above_minimum_cpu() {
    let device=Device::ndarray();let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![7,74]],81),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1,1]]).unwrap();
    let first_offsets=(0..7).map(|token|(token,token+1)).collect::<Vec<_>>();
    let second_offsets=(0..74).map(|token|(token,token+1)).collect::<Vec<_>>();
    let first="b".repeat(7);let second="a".repeat(74);
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,81,4],&device),&[
        SourcePointerDocument {row:0,document:0,first_token:0,text:&first,token_offsets:&first_offsets},
        SourcePointerDocument {row:0,document:1,first_token:7,text:&second,token_offsets:&second_offsets},
    ],Tensor::zeros([4],&device)).unwrap();
    let mut head=small_head(&device,1);head.rho=0.45;
    let output=MentionOutput {spans:enumerate_mention_spans(&layout.host,1),logits:Tensor::full([81],3.0,&device),
        start_byte_log_probs:Tensor::full([81,2],-(2.0f64).ln(),&device),
        end_byte_log_probs:Tensor::full([81,2],-(2.0f64).ln(),&device)};
    let decoded=head.decode(&output,&context,&layout).unwrap();
    assert_eq!(decoded.iter().filter(|candidate|candidate.span.document==0).count(),7);
    assert_eq!(decoded.iter().filter(|candidate|candidate.span.document==1).count(),34);
    let targets=head.build_targets_seeded(&output,&context,&[
        MentionGoldDocument {row:0,document:0,source:"redocred",gold_spans:&[],weight:1.0},
        MentionGoldDocument {row:0,document:1,source:"redocred",gold_spans:&[(73,74)],weight:1.0},
    ],&[3,7]).unwrap();
    assert_eq!(targets.documents[0].ranking_rivals.len(),7,"available alternatives still bound the minimum32 budget");
    let rivals=&targets.documents[1].ranking_rivals;
    assert_eq!(rivals.len(),34,"ceil(0.45*74)=34, not ceil(0.45*73)=33");
    assert_eq!(rivals.iter().map(|target|output.spans[target.interval].token_start).collect::<Vec<_>>(),
        (7..41).collect::<Vec<_>>(),"existing joint-score ordering and document isolation are unchanged");
    assert_eq!(mention_loss(&output,&targets).ranking_rivals,34);
}

#[test]
fn mention_same_interval_wrong_byte_rival_trains_grounding_not_interval_classification_cpu() {
    let device=Device::ndarray().autodiff();let (layout,context)=context(&device,"abcd",&[(0,4)]);
    let head=small_head(&device,1);
    let logits=float(vec![5.0],[1],&device).require_grad();
    let starts=float(vec![3.0,0.0,0.0,0.0,0.0],[1,5],&device).require_grad();
    let ends=float(vec![0.0,4.0,0.0,0.0,1.0],[1,5],&device).require_grad();
    let output=MentionOutput {spans:enumerate_mention_spans(&layout.host,1),logits:logits.clone(),
        start_byte_log_probs:log_softmax(starts.clone(),1),end_byte_log_probs:log_softmax(ends.clone(),1)};
    let targets=head.build_targets_seeded(&output,&context,&[MentionGoldDocument {row:0,document:0,source:"redocred",
        gold_spans:&[(0,4)],weight:1.0}],&[17]).unwrap();
    assert!(targets.documents[0].ranking_rivals.iter().any(|rival|rival.interval==0&&rival.start_byte==0&&rival.end_byte==1));
    let gradients=mention_loss(&output,&targets).ranking.backward();
    close(&host(&logits.grad(&gradients).unwrap()),&[0.0]);
    let gradient=host(&ends.grad(&gradients).unwrap());
    assert!(gradient[4]<0.0&&gradient[1]>0.0,"the byte projections must prefer the exact longer source interval");
}
