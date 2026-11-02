//! Current-head conversion gates only. No historical model or inference branch
//! is linked; the masked-source arithmetic below is a test-only reference.
use super::*;
use burn::module::ParamId;
use burn::prelude::*;
use burn::store::ModuleSnapshot;
use burn::store::burn_pack::Reader as BurnpackReader;
use burn::tensor::activation::{gelu, softmax, softplus};
use dre_core::{BatchLayout, DocumentLayout, Precision, project};
use dre_relations::{SlotPlan, SourcePointerContext, SourcePointerDocument};
use dre_relations::joint_circuit::{CircuitCall, CircuitEvidence, RelationDomains};
use dre_relations::span_prior::SpanPrior;
use dre_relations::triplet_head::{TripletDenoiser, TripletDenoiserConfig, TripletSourceCache};
use std::path::PathBuf;

fn position_features(position: usize, hidden: usize) -> impl Iterator<Item = f32> {
    (0..hidden).map(move |channel| {
        let angle = position as f64 / 10000.0f64.powf((2 * (channel / 2)) as f64 / hidden as f64);
        if channel % 2 == 0 { angle.sin() as f32 } else { angle.cos() as f32 }
    })
}

fn floats<const D: usize>(values: Vec<f32>, shape: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}
fn integers<const D: usize>(values: Vec<i32>, shape: [usize; D], device: &Device) -> Tensor<D, Int> {
    Tensor::from_data(TensorData::new(values, shape), device)
}
fn unknown(batch: usize, queries: usize, device: &Device) -> CircuitEvidence {
    CircuitEvidence { values: Tensor::zeros([batch, queries, 5], device), known:
        Tensor::from_data(TensorData::new(vec![false; batch * queries * 5], [batch, queries, 5]), device) }
}
fn compare<const D: usize>(name: &str, actual: Tensor<D>, expected: Tensor<D>, tolerance: f32) -> f32 {
    assert_eq!(actual.dims(), expected.dims(), "{name} shape");
    let actual = actual.to_data().try_to_vec_as::<f32>().unwrap();
    let expected = expected.to_data().try_to_vec_as::<f32>().unwrap();
    let mut maximum: f32 = 0.0;
    for (index, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        if a == f32::NEG_INFINITY && b == f32::NEG_INFINITY { continue; }
        assert!(a.is_finite() && b.is_finite(), "{name}[{index}] nonfinite: {a}, {b}");
        maximum = maximum.max((a - b).abs());
        assert!((a - b).abs() <= tolerance * (1.0 + b.abs()), "{name}[{index}]: {a} != {b}, tolerance {tolerance}");
    }
    maximum
}
fn normalized_log_marginals(name: &str, logs: Tensor<3>) -> f32 {
    let values = logs.to_data().try_to_vec_as::<f32>().unwrap();
    assert!(values.iter().all(|value| value.is_finite() || *value == f32::NEG_INFINITY),
        "{name} contains NaN or positive infinity");
    let sums = logs.exp().sum_dim(2).to_data().try_to_vec_as::<f32>().unwrap();
    sums.into_iter().map(|mass| {
        let error = (mass - 1.0).abs();
        assert!(error <= 2e-3, "{name} is not normalized: {mass}");
        error
    }).fold(0.0, f32::max)
}

fn source_query_count(source: &Value, tokens: usize) -> usize {
    let profile = &source["denoiser"]["source_queries"];
    let positive = |key: &str| profile[key].as_u64().filter(|value| *value > 0).expect("positive source query profile");
    let count = (tokens as u128 * u128::from(positive("density_numerator")))
        .div_ceil(u128::from(positive("density_denominator")));
    usize::try_from(count).unwrap().max(usize::try_from(positive("minimum")).unwrap())
}
fn options_for_source(source: &Value) -> ProductionOptions {
    let mut options = ProductionOptions::default();
    options.precision = serde_json::from_value(source["encoder"]["precision"].clone()).unwrap();
    options.learning_rate = source["train"]["optimizer"]["learning_rate"].as_f64().unwrap();
    options.warmup_steps = usize::try_from(source["train"]["optimizer"]["warmup_steps"].as_u64().unwrap()).unwrap();
    options.slot_chunk = usize::try_from(source["denoiser"]["slot_chunk"].as_u64().unwrap()).unwrap();
    options
}

/// One-document, all-source interval calculation copied from the old H2 math,
/// independently of SpanPrior::forward/token_priors. No mention decoder/bank.
fn source_prior_reference(prior: &SpanPrior, final_source: Tensor<3>, layout: &BatchLayout,
    max_width: usize, span_chunk: usize) -> [Tensor<2>; 2] {
    let [batch, tokens, hidden] = final_source.dims(); let device = final_source.device();
    assert_eq!(batch, 1); assert_eq!(layout.host.documents_per_row(), &[vec![tokens]]);
    let missing = layout.valid.clone().equal_elem(0.0);
    let source = final_source.mask_fill(missing.clone(), 0.0);
    let attended = prior.attention.forward(prior.attention_norm.forward(source.clone()), layout);
    let source = (source + attended).mask_fill(missing.clone(), 0.0);
    let update = prior.feedforward.forward(prior.feedforward_norm.forward(source.clone()), layout);
    let source = (source + update).mask_fill(missing, 0.0);
    let prefix = Tensor::cat(vec![Tensor::zeros([1, 1, hidden], &device), source.clone().cumsum(1)], 1)
        .reshape([tokens + 1, hidden]);
    let source = source.reshape([tokens, hidden]);
    let spans: Vec<_> = (0..tokens).flat_map(|start| (start + 1..=tokens.min(start.saturating_add(max_width)))
        .map(move |end| (start, end))).collect();
    let mut scores = Vec::new();
    for tile in spans.chunks(span_chunk) {
        let count = tile.len();
        let indices = |values| integers(values, [count], &device);
        let start = source.clone().select(0, indices(tile.iter().map(|&(start, _)| start as i32).collect()));
        let end = source.clone().select(0, indices(tile.iter().map(|&(_, end)| (end - 1) as i32).collect()));
        let lower = prefix.clone().select(0, indices(tile.iter().map(|&(start, _)| (start + 1) as i32).collect()));
        let upper = prefix.clone().select(0, indices(tile.iter().map(|&(start, end)| (end - 1).max(start + 1) as i32).collect()));
        let divisor = floats(tile.iter().map(|&(start, end)| (end - start).saturating_sub(2).max(1) as f32).collect(), [count, 1], &device);
        let width = prior.width_embedding.forward(integers(tile.iter().map(|&(start, end)| (end - start - 1) as i32).collect(), [count, 1], &device))
            .reshape([count, prior.width_embedding.weight.val().dims()[1]]);
        let features = Tensor::cat(vec![start, end, (upper - lower) / divisor, width], 1);
        let first = prior.first_norm.forward(gelu(prior.first.forward(features)));
        let second = prior.second_norm.forward(gelu(prior.second.forward(first)));
        scores.push(prior.output.forward(second).reshape([count]));
    }
    let scores = Tensor::cat(scores, 0);
    let strengths = [softplus(prior.start_prior_strength.val(), 1.0),
        softplus(prior.end_prior_strength.val(), 1.0)];
    std::array::from_fn(|endpoint| {
        let mut columns = Vec::with_capacity(tokens + 1);
        for token in 0..=tokens {
            let group: Vec<_> = spans.iter().enumerate().filter_map(|(index, &(start, end))|
                ((if endpoint == 0 { start } else { end - 1 }) == token).then_some(index as i32)).collect();
            if group.is_empty() { columns.push(Tensor::zeros([1, 1], &device)); continue; }
            let count = group.len(); let values = scores.clone().select(0, integers(group, [count], &device));
            let maximum = values.clone().max();
            let reduced = ((values - maximum.clone()).exp().sum()).log() + maximum - (count as f64).ln();
            columns.push(reduced.reshape([1, 1]));
        }
        Tensor::cat(columns, 1) * strengths[endpoint].clone().reshape([1, 1])
    })
}

struct InitialReference { hidden: Tensor<3>, relation: Tensor<3>, tokens: [Tensor<3>; 4], circuit: CircuitCall, evidence: CircuitEvidence }
/// Reconstruct the original initial SOURCE query from the imported named
/// tensors: masked fields, original projection/addition sites, self graph, S1/S2.
/// This does NOT call the new head's round/query assembly or weighted(all-one).
fn initial_source_reference(head: &TripletDenoiser, plan: &SlotPlan, cache: &TripletSourceCache,
    context: &SourcePointerContext, domains: &RelationDomains, hidden_width: usize, slot_chunk: usize,
    precision: Precision, priors: &[Tensor<2>; 2]) -> InitialReference {
    let (batch, queries, h) = (plan.batch(), plan.slots_per_row(), hidden_width); let device = context.values.device();
    let slots = plan.tensors(&device); let invalid = slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
    let mut positions = vec![0.0; batch * queries * h];
    for (row, logical) in plan.rows().iter().enumerate() {
        let mut document = None; let mut position = 0;
        for (query, slot) in logical.iter().enumerate() {
            if document != Some(slot.document) { document = Some(slot.document); position = 0; }
            for (channel, value) in position_features(position, h).enumerate() { positions[(row * queries + query) * h + channel] = value; }
            position += 1;
        }
    }
    let pairs = (head.source_query_position.forward(floats(positions, [batch, queries, h], &device))
        + head.source_query.val().reshape([1, 1, h])).mask_fill(invalid.clone(), 0.0);
    let mixed = precision == Precision::Bf16Mixed;
    let masks = head.pointer_head.masks.val();
    let subject = ((masks.clone().slice([0..1]) + masks.clone().slice([1..2])).reshape([1, 1, h]) / 2.0)
        .expand([batch, queries, h]).mask_fill(invalid.clone(), 0.0);
    let object = ((masks.clone().slice([2..3]) + masks.slice([3..4])).reshape([1, 1, h]) / 2.0)
        .expand([batch, queries, h]).mask_fill(invalid.clone(), 0.0);
    let relation_mask = head.relation_mask.val().reshape([1, 1, h]).expand([batch, queries, h]);
    let mut query = pairs + project(&head.relation_field, relation_mask, mixed);
    query = query + project(&head.subject_field, subject, mixed);
    query = query + project(&head.object_field, object, mixed);
    query = query + project(&head.evidence_start_field, head.evidence_start_mask.val().reshape([1, 1, h]).expand([batch, queries, h]), mixed);
    query = query + project(&head.evidence_end_field, head.evidence_end_mask.val().reshape([1, 1, h]).expand([batch, queries, h]), mixed);
    query = query + head.step_embedding.forward(Tensor::<2, Int>::zeros([batch, queries], &device));
    let query = head.query_norm.forward(query).mask_fill(invalid.clone(), 0.0);
    let ranges: Vec<_> = (0..queries).step_by(slot_chunk).map(|start| start..(start + slot_chunk).min(queries)).collect();
    let early = Tensor::cat(ranges.iter().map(|range| head.sparse_global_attention_1.forward(
        query.clone().slice([0..batch, range.clone()]), &cache.early_bank, slots.outside_document(range.clone()))).collect(), 1);
    let graph = head.graph.forward(early, &slots).mask_fill(invalid.clone(), 0.0);
    let hidden = Tensor::cat(ranges.iter().map(|range| head.head_norm.forward(head.sparse_global_attention_2.forward(
        graph.clone().slice([0..batch, range.clone()]), &cache.final_bank, slots.outside_document(range.clone())))).collect(), 1)
        .mask_fill(invalid, 0.0);
    // Independent old pointer-head arithmetic, including start-conditioned ends.
    let query_missing = slots.slot_valid.clone().lower_elem(0.5).unsqueeze_dim::<3>(2);
    let pointer_hidden = hidden.clone().mask_fill(query_missing.clone(), 0.0);
    let keys = context.values.clone().swap_dims(1, 2);
    let score = |layer: &burn::nn::Linear, query: Tensor<3>| (layer.forward(query).matmul(keys.clone()) / (h as f64).sqrt())
        .mask_fill(context.outside.clone(), f32::NEG_INFINITY);
    let subject_start = score(&head.pointer_head.subject_start_query, pointer_hidden.clone());
    let subject_embedding = softmax(subject_start.clone(), 2).mask_fill(query_missing.clone(), 0.0).matmul(context.values.clone());
    let subject_end = score(&head.pointer_head.subject_end_query, pointer_hidden.clone() + subject_embedding);
    let object_start = score(&head.pointer_head.object_start_query, pointer_hidden.clone());
    let object_embedding = softmax(object_start.clone(), 2).mask_fill(query_missing.clone(), 0.0).matmul(context.values.clone());
    let object_end = score(&head.pointer_head.object_end_query, pointer_hidden + object_embedding);
    let mut token = [subject_start, subject_end, object_start, object_end].map(|logits| logits.mask_fill(query_missing.clone(), 0.0));
    for field in 0..4 { token[field] = (token[field].clone() + priors[field % 2].clone().unsqueeze_dim::<3>(1))
        .mask_fill(context.outside.clone(), f32::NEG_INFINITY); }
    let relation = domains.mask_logits(project(&head.relation_head, hidden.clone(), mixed));
    let evidence = unknown(batch, queries, &device);
    let tables = head.joint_circuit.endpoint_tables(context);
    let circuit = head.joint_circuit.call(hidden.clone(), relation.clone(), &token, &tables, &slots.slot_valid, &evidence);
    InitialReference { hidden, relation, tokens: token, circuit, evidence }
}

#[test]
fn conversion_profile_explicitly_targets_radius24_without_model_allocation_cpu() {
    let base = RelationExtractorConfig::for_tokenizer(TextConfig::new("tokenizer.model".into(), "0".repeat(64), 128), OntologyConfig::synthetic());
    let mut raw = serde_json::to_value(base).unwrap();
    raw.as_object_mut().unwrap().remove("local_attention_radius");
    raw["encoder"]["backbone"]["local_attention"]["radius"]=128.into();
    raw["encoder"]["backbone"]["relay_attention"]["radius"]=128.into();
    raw["span_prior"]["radius"]=128.into();
    raw["model"] = super::super::triplet_import::V10_MODEL.into();
    raw["learned_output_policy"] = super::super::triplet_import::V10_POLICY.into();
    raw["mention_head"] = raw["span_prior"].clone();
    raw["mention_head"]["byte_alternatives"] = 4.into(); raw["mention_head"]["rho"] = 1.5.into(); raw["mention_head"]["score_threshold"] = (-0.3).into();
    raw["denoiser"]["source_queries"] = serde_json::json!({"minimum":64,"density_numerator":10,"density_denominator":29});
    let options = options_for_source(&raw); let converted = config_from_v10(&raw, &options).unwrap();
    assert_eq!(converted.encoder.precision, options.precision);
    assert_eq!(converted.local_attention_radius,24);
    assert!(serde_json::to_value(&converted).unwrap()["encoder"]["backbone"]["local_attention"].get("radius").is_none());
    assert_eq!(converted.train.optimizer.learning_rate, options.learning_rate);
    assert_eq!(converted.train.optimizer.warmup_steps, options.warmup_steps);
    assert_eq!(converted.span_prior.max_width as u64, raw["mention_head"]["max_width"].as_u64().unwrap());
    assert!(converted.encoder.max_tokens > 512, "fixture must exercise documents longer than the old training default");
    assert_eq!(converted.train.max_document_tokens, converted.encoder.max_tokens, "imported training must accept every document the encoder accepts");
    assert_eq!(source_query_count(&raw, 12), 64); assert_eq!(source_query_count(&raw, 512), 177);
    let mut wrong = options.clone(); wrong.learning_rate *= 2.0; assert!(config_from_v10(&raw, &wrong).is_err());
    let mut wrong = options.clone(); wrong.warmup_steps += 1; assert!(config_from_v10(&raw, &wrong).is_err());
}

#[test]
fn tiny_initial_source_arithmetic_matches_current_head_prefix_cpu() {
    let device = Device::ndarray(); device.seed(20261102);
    let head = TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4).with_graph_hidden(8)
        .with_labels(3).with_circuit_states(2).with_slot_chunk(2).init(&device);
    let prior = dre_relations::span_prior::SpanPriorConfig::new(2).with_source_hidden(4).with_scorer_width(8)
        .with_width_embedding(3).with_heads(1).with_head_dim(4).with_feedforward_hidden(8).init(&device);
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[4], 4), &device);
    let early = floats((0..16).map(|value| (value as f32 * 0.17).sin()).collect(), [1, 4, 4], &device);
    let final_ = floats((0..16).map(|value| (value as f32 * 0.13).cos()).collect(), [1, 4, 4], &device);
    let output = prior.forward(final_.clone(), &layout);
    let raw_priors = output.token_priors(&layout); let strengths = prior.endpoint_prior_strengths();
    let current_priors: [Tensor<2>; 4] = std::array::from_fn(|field| raw_priors[field % 2].clone() * strengths[field].clone().reshape([1, 1]));
    let reference_priors = source_prior_reference(&prior, final_.clone(), &layout, 2, 4096);
    for field in 0..4 { compare("tiny original H2 priors", current_priors[field].clone(), reference_priors[field % 2].clone(), 2e-5); }
    let new_plan = SlotPlan::queries(&layout.host, &[vec![4]]).unwrap();
    let old_plan = SlotPlan::queries(&layout.host, &[vec![2]]).unwrap();
    let documents = [SourcePointerDocument { row:0, document:0, first_token:0, text:"abcd", token_offsets:&[(0,1),(1,2),(2,3),(3,4)] }];
    let context = SourcePointerContext::new(&new_plan, final_.clone(), &documents, head.pointer_head.none.val()).unwrap();
    let old_context = SourcePointerContext::new(&old_plan, final_.clone(), &documents, head.pointer_head.none.val()).unwrap();
    let mut cache = head.prepare(early, final_, &layout); cache.token_priors = Some(current_priors);
    cache.span_prior = Some((prior, output.cache));
    let domains = RelationDomains::all(&new_plan, 3, 2, &device); let old_domains = RelationDomains::all(&old_plan, 3, 2, &device);
    let current = head.round(&new_plan, &new_plan.tensors(&device), &cache, &context, &domains, &head.initial_state(&new_plan, 2), None).unwrap();
    let old = initial_source_reference(&head, &old_plan, &cache, &old_context, &old_domains, 4, 2, Precision::Fp32, &reference_priors);
    compare("tiny hidden", current.hidden.clone().slice([0..1,0..2]), old.hidden, 3e-5);
    compare("tiny relation", current.relation_logits.clone().slice([0..1,0..2]), old.relation, 3e-5);
    let (a, aa) = current.circuit.prepared(&current.supplied).conditional_log_marginals(false);
    let (b, bb) = old.circuit.prepared(&old.evidence).conditional_log_marginals(false);
    compare("tiny relation marginal", a.slice([0..1,0..2]), b, 5e-5);
    for field in 0..4 {
        compare("tiny pointer logits", current.token_logits[field].clone().slice([0..1,0..2]), old.tokens[field].clone(), 3e-5);
        compare("tiny pointer marginal", aa[field].clone().slice([0..1,0..2]), bb[field].clone(), 5e-5);
    }
}

struct Scratch(PathBuf);
impl Drop for Scratch { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// Run ONLY inside a Main-authorized exclusive GPU window, on the frozen step9646
/// copy. The test is compiled on CPU but never constructs a full CPU model.
/// After independent initial-call parity, execute advance, a complete continuous-feedback
/// round and its next advance. This is not a short training or quality gate.
#[test]
#[ignore = "requires an exclusive CUDA window and DRE_V10_BUNDLE frozen checkpoint copy"]
fn real_v10_checkpoint_import_preserves_encoder_and_initial_source_call_cuda() {
    assert!(cfg!(feature = "cuda"), "build this ignored gate with --features cuda");
    assert_eq!(std::env::var("BURN_DEVICE").as_deref(), Ok("cuda"), "full checkpoint gate must not fall back to CPU");
    let source = PathBuf::from(std::env::var_os("DRE_V10_BUNDLE").expect("DRE_V10_BUNDLE is mandatory"));
    let raw: Value = serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    let resume: Value = serde_json::from_slice(&std::fs::read(source.join("resume.json")).unwrap()).unwrap();
    assert_eq!(resume["next_step"].as_u64(), Some(9646), "run this gate on the frozen step-9646 copy, not a moving live checkpoint");
    let options = options_for_source(&raw); let config = config_from_v10(&raw, &options).unwrap();
    let device = dre_core::gpu_device();
    let mut model = config.init(&device).unwrap();
    let scratch = Scratch(std::env::temp_dir().join(format!("dre-v10-triplet-parity-{}", ParamId::new().val())));
    std::fs::create_dir(&scratch.0).unwrap();
    let imported = super::super::triplet_import::import_v10(&source, &mut model, &config.train.optimizer, &scratch.0).unwrap();
    assert_eq!(imported.manifest.tensors.iter().filter(|tensor| tensor.disposition == super::super::triplet_import::TensorDisposition::TransferredExactly).count(), 628);
    assert_eq!(imported.manifest.tensors.iter().filter(|tensor| tensor.disposition == super::super::triplet_import::TensorDisposition::Dropped).count(), 91);
    assert_eq!(imported.manifest.tensors.iter().filter(|tensor| tensor.disposition == super::super::triplet_import::TensorDisposition::NewlyInitialized).count(), 42);
    // Independently read the ORIGINAL source encoder, not model.encoder.clone().
    let mut tensors = BurnpackReader::from_file_exact(source.join("model.bpk")).unwrap().into_tensors().unwrap();
    tensors.retain(|tensor| tensor.name.starts_with("encoder.")); assert!(!tensors.is_empty());
    for tensor in &mut tensors { tensor.name = tensor.name.strip_prefix("encoder.").unwrap().to_owned(); }
    let mut encoder = config.encoder.init(&device).unwrap();
    let applied = encoder.apply(tensors, None, None, false);
    assert!(applied.is_success() && applied.missing.is_empty() && applied.unused.is_empty() && applied.skipped.is_empty(), "independent encoder snapshot load must be complete");
    let (tokenizer, _) = dre_text::SentencePieceTokenizer::load(&source.join("tokenizer.json")).unwrap();
    let text = "Alice met Bob in 東京.";
    let tokenized = crate::text::TokenizedSource::new(&tokenizer, dre_text::SourceText::from_bytes(text.as_bytes()).unwrap()).unwrap();
    assert!(!tokenized.is_empty()); let tokens = tokenized.len();
    let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens], tokens), &device);
    let ids = integers(tokenized.ids().iter().map(|&id|id as i32).collect(), [1,tokens], &device);
    let expected = encoder.forward(&ids, &layout); let actual = model.encode(&ids, &layout);
    let early_error = compare("imported encoder h_early", actual.h_early.clone(), expected.h_early, 0.0);
    let final_error = compare("imported encoder h_final", actual.h_final.clone(), expected.h_final, 0.0);
    drop(encoder);
    let max_width = usize::try_from(raw["mention_head"]["max_width"].as_u64().unwrap()).unwrap();
    let span_chunk = usize::try_from(raw["mention_head"]["span_chunk"].as_u64().unwrap()).unwrap();
    let reference_priors = source_prior_reference(&model.mention_head, actual.h_final.clone(), &layout, max_width, span_chunk);
    let prior = model.prepare_source_prior(actual.h_final.clone(), &layout);
    let priors = model.source_token_priors(&prior, &layout);
    for field in 0..4 { compare("imported original H2 prior", priors[field].clone(), reference_priors[field % 2].clone(), 5e-5); }
    let old_queries = source_query_count(&raw, tokens);
    let new_queries = TripletDenoiserConfig::query_count(tokens);
    assert_eq!(new_queries, 256, "tiny source must exercise current production Q256"); assert!(old_queries <= new_queries);
    let old_plan = SlotPlan::queries(&layout.host, &[vec![old_queries]]).unwrap();
    let new_plan = SlotPlan::queries(&layout.host, &[vec![new_queries]]).unwrap();
    let offsets: Vec<_> = tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect();
    let documents = [SourcePointerDocument {row:0,document:0,first_token:0,text,token_offsets:&offsets}];
    let old_context = SourcePointerContext::new(&old_plan, actual.h_final.clone(), &documents, model.denoiser.pointer_head.none.val()).unwrap();
    let context = SourcePointerContext::new(&new_plan, actual.h_final.clone(), &documents, model.denoiser.pointer_head.none.val()).unwrap();
    let mut cache = model.denoiser.prepare(actual.h_early, actual.h_final, &layout);
    cache.token_priors = Some(priors); cache.span_prior = Some((model.mention_head.clone(), prior.cache));
    let domains = RelationDomains::all(&new_plan, config.denoiser.labels, config.no_relation_label(), &device);
    let old_domains = RelationDomains::all(&old_plan, config.denoiser.labels, config.no_relation_label(), &device);
    let slots = new_plan.tensors(&device);
    let mut episode = model.denoiser.initial_state(&new_plan, config.no_relation_label());
    episode.document_keys[0][0] = 0x9646_2026;
    let current = model.denoiser.round(&new_plan, &slots, &cache, &context, &domains, &episode, None).unwrap();
    let reference = initial_source_reference(&model.denoiser, &old_plan, &cache, &old_context, &old_domains,
        config.denoiser.hidden, options.slot_chunk, config.denoiser.precision, &reference_priors);
    let hidden_error = compare("imported initial hidden", current.hidden.clone().slice([0..1,0..old_queries]), reference.hidden, 1e-4);
    let relation_error = compare("imported initial relation logits", current.relation_logits.clone().slice([0..1,0..old_queries]), reference.relation, 1e-4);
    let (relation, endpoints) = current.circuit.prepared(&current.supplied).conditional_log_marginals(false);
    let (old_relation, old_endpoints) = reference.circuit.prepared(&reference.evidence).conditional_log_marginals(false);
    let relation_marginal_error = compare("imported relation marginal", relation.slice([0..1,0..old_queries]), old_relation, 2e-4);
    let pointer_errors: Vec<_> = (0..4).map(|field| compare("imported pointer logits", current.token_logits[field].clone().slice([0..1,0..old_queries]), reference.tokens[field].clone(), 1e-4)).collect();
    let pointer_marginal_errors: Vec<_> = (0..4).map(|field| compare("imported pointer marginals", endpoints[field].clone().slice([0..1,0..old_queries]), old_endpoints[field].clone(), 2e-4)).collect();
    let (first_feedback, _) = model.denoiser.advance(&current, &context, &cache, &mut episode, config.train.sampling_seed, 0)
        .expect("real imported checkpoint must complete initial advance");
    assert_eq!(first_feedback.total_draws, new_queries * dre_relations::triplet_head::TRIPLET_DRAWS);
    let first_invalid=first_feedback.invalid_draws.clone().to_data().try_to_vec_as::<i64>().unwrap()[0] as usize;
    assert!(first_invalid < first_feedback.total_draws);
    assert_eq!(episode.round, 1);
    assert!(episode.previous_tuple.as_ref().expect("GPU complete-tuple mixture").to_data()
        .try_to_vec_as::<f32>().unwrap().iter().all(|value|value.is_finite()));
    let feedback_round = model.denoiser.round(&new_plan, &slots, &cache, &context, &domains, &episode, None)
        .expect("real imported checkpoint must consume full continuous feedback");
    assert!(feedback_round.hidden.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value| value.is_finite()));
    let (feedback_relation, feedback_endpoints) = feedback_round.circuit.prepared(&feedback_round.supplied)
        .conditional_log_marginals(false);
    let feedback_relation_error = normalized_log_marginals("feedback relation", feedback_relation);
    let feedback_endpoint_errors: Vec<_> = feedback_endpoints.into_iter()
        .map(|logs| normalized_log_marginals("feedback endpoint", logs)).collect();
    let (second_feedback, _) = model.denoiser.advance(&feedback_round, &context, &cache, &mut episode, config.train.sampling_seed, 1)
        .expect("real imported checkpoint must score and save feedback-round events");
    assert_eq!(second_feedback.total_draws, new_queries * dre_relations::triplet_head::TRIPLET_DRAWS);
    let second_invalid=second_feedback.invalid_draws.clone().to_data().try_to_vec_as::<i64>().unwrap()[0] as usize;
    assert!(second_invalid < second_feedback.total_draws);
    assert_eq!(episode.round, 2);
    eprintln!("{}", serde_json::json!({"kind":"real_v10_initial_parity","source":source,"source_step":imported.manifest.source_optimizer_steps,
        "tokens":tokens,"old_queries":old_queries,"new_queries":new_queries,"encoder_h_early_error":early_error,"encoder_h_final_error":final_error,
        "hidden_error":hidden_error,"relation_logit_error":relation_error,"relation_marginal_error":relation_marginal_error,
        "pointer_logit_errors":pointer_errors,"pointer_marginal_errors":pointer_marginal_errors,"precision":config.denoiser.precision,
        "feedback_rounds_completed":episode.round,"advance_draws":[first_feedback.total_draws,second_feedback.total_draws],
        "invalid_draws":[first_invalid,second_invalid],
        "feedback_relation_normalization_error":feedback_relation_error,"feedback_endpoint_normalization_errors":feedback_endpoint_errors}));
}
