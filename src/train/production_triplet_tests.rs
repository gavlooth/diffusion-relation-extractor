//! GPU regressions of the actual production rollout and CPU independent FP64 event arithmetic.
use super::*;
use burn::module::{ModuleMapper,ModuleVisitor,Param};
use dre_relations::triplet::{RawSpan,TripletCandidate,TripletValue};
use dre_relations::triplet_head::{TripletDenoiser,TripletDenoiserConfig};

fn alternative(tokens:[usize;5],bytes:[usize;4])->RawAlternative{RawAlternative{tokens,bytes}}
fn relation_vectors(count:usize,hidden:usize,device:&Device)->Tensor<2>{
    Tensor::from_data(TensorData::new((0..count*hidden).map(|index|
        ((index+1) as f32*0.37).sin()).collect::<Vec<_>>(),[count,hidden]),device)
}
fn fixture(device:&Device,states:usize)->(TripletDenoiser,SlotPlan,BatchLayout,SourcePointerContext){
    device.seed(1507);
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(states).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2]],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new(vec![0.2f32;8],[1,2,4]),device);
    let context=SourcePointerContext::new_padded(&plan,source,&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],head.pointer_head.none.val(),4).unwrap();
    (head,plan,layout,context)
}
fn raw_alternatives(context:&SourcePointerContext,subject:(usize,usize),object:(usize,usize),label:usize)->Vec<RawAlternative>{
    let mut result=BTreeSet::new();
    for s in context.span_endpoints(0,0,subject.0,subject.1){
        for o in context.span_endpoints(0,0,object.0,object.1){
            let fields=[s[0],s[1],o[0],o[1]];
            result.insert(alternative([label,fields[0].token,fields[1].token,fields[2].token,fields[3].token],
                fields.map(|field|field.byte_offset)));
        }
    }
    result.into_iter().collect()
}

fn compare_terminal_link_mentions(text:&str,covers:&[(usize,usize)],spans:[(usize,usize);2],expected:[(usize,usize);2]){
    use dre_relations::same_entity::{LinkBatch,SameEntityLinkerConfig};
    let device=Device::ndarray();device.seed(1609);
    let (mut example,_)=super::super::exp004_tests::example();
    example.record.text=text.into();example.record.entities.truncate(2);
    for (entity,&(start,end)) in example.record.entities.iter_mut().zip(&spans){
        entity.mentions.truncate(1);entity.mentions[0].start=start;entity.mentions[0].end=end;
        entity.mentions[0].text=text[start..end].into();
    }
    let layout=DocumentLayout::one_document_per_row(&[covers.len()],covers.len());
    let plan=SlotPlan::queries(&layout,&[vec![2]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new((0..covers.len()*4).map(|i|i as f32*0.17-0.5).collect::<Vec<_>>(),
        [1,covers.len(),4]),&device);
    let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text,token_offsets:covers}],Tensor::zeros([4],&device)).unwrap();
    let document=Document{example:0,row:0,document:0,first_token:0,queries:0..2};
    let sampled=spans.into_iter().collect();
    let (training,identities)=terminal_link_mentions(&example.record,&document,&context,sampled).unwrap();
    let inference=crate::extract::final_link_mentions(&dre_text::SourceText::new(text),covers,&spans).unwrap();
    assert_eq!(identities,vec![Some(0),Some(1)]);
    for mentions in [&training,&inference]{
        assert_eq!(mentions.iter().map(|mention|(mention.token_start,mention.token_end)).collect::<Vec<_>>(),expected);
    }
    assert_eq!(training,inference,"the same raw mentions must select identical source features");
    let training=LinkBatch::within_documents(training).unwrap();let inference=LinkBatch::within_documents(inference).unwrap();
    let linker=SameEntityLinkerConfig::new().with_source_hidden(4).init(&device).valid();
    assert_eq!(linker.forward(source.clone(),&training,None).to_data(),linker.forward(source,&inference,None).to_data());
}

#[test]
fn terminal_link_mentions_match_on_adjacent_token_edges_cpu(){
    compare_terminal_link_mentions("ab",&[(0,1),(1,2)],[(0,1),(1,2)],[(0,1),(1,2)]);
}
#[test]
fn terminal_link_mentions_match_on_normalization_overlapping_covers_cpu(){
    compare_terminal_link_mentions("e\u{301}x",&[(0,3),(0,3),(3,4)],[(0,3),(3,4)],[(0,2),(2,3)]);
}
#[test]
fn terminal_link_mentions_match_on_byte_fallback_covers_cpu(){
    compare_terminal_link_mentions("🙂x",&[(0,0),(0,0),(0,4),(4,5)],[(0,4),(4,5)],[(0,3),(3,4)]);
}

#[test]
fn redfm_terminal_link_targets_use_canonical_entities_without_expanding_ratings_cpu(){
    use dre_relations::same_entity::{LinkBatch,LinkTarget,link_targets};
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../../tests/fixtures/relation_native.json")).unwrap();
    let native=&fixture["records"][0];
    let record=crate::data::convert(&native["native"],"redfm","ar","validation",&Default::default()).unwrap();
    assert_eq!(record.entities[1].source_id.as_deref(),Some("Q37156"));
    assert_eq!(record.entities[3].source_id.as_deref(),Some("Q37156"));
    let spans:Vec<_>=[1,3].map(|index|{let span=&record.entities[index].mentions[0];(span.start,span.end)}).into();
    let device=Device::ndarray();let covers=[(0,record.text.len())];
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[1],1),&[vec![2]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,1,4],&device),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:&record.text,token_offsets:&covers}],Tensor::zeros([4],&device)).unwrap();
    let document=Document{example:0,row:0,document:0,first_token:0,queries:0..2};
    let sampled=spans.iter().copied().collect();
    let (mentions,identities)=terminal_link_mentions(&record,&document,&context,sampled).unwrap();
    let links=LinkBatch::within_documents(mentions).unwrap();
    assert_eq!(link_targets(&links,&identities),vec![LinkTarget::Same]);
    assert_eq!(super::super::head_targets::entity_identity(&record,std::iter::once(spans[0])).known(),Some(1));
    assert_eq!(super::super::head_targets::entity_identity(&record,std::iter::once(spans[1])).known(),Some(3));
    assert_eq!(record.relation_judgement(0,1,"redfm:manufacturer"),Some(true));
    assert_eq!(record.relation_judgement(0,3,"redfm:manufacturer"),None,"canonical aliases do not expand mention-level ratings");
    assert_eq!(record.relation_judgement(3,0,"redfm:manufacturer"),None);
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA native validation regression; requires DRE_TEST_GPU=1"]
fn shared_span_native_validation_is_proposed_only_gpu(){
    use crate::extract::ExtractionMode;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(1613);
    let (mut example,config)=super::super::exp004_tests::example();
    example.record.split="validation".into();
    let mut alias=example.record.entities[0].clone();alias.id=example.record.entities.len();
    example.record.entities.push(alias);example.entities.push(example.entities[0].clone());
    example.record.validate().unwrap();
    let mut model=tiny_model_with_width(&config,&device,64);
    model.denoiser.relation_head.weight=model.denoiser.relation_head.weight.clone()
        .map(|value|Tensor::zeros(value.dims(),&device));
    model.denoiser.scoring_output.weight=model.denoiser.scoring_output.weight.clone()
        .map(|value|Tensor::zeros(value.dims(),&device));
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let report=crate::eval::production_validation::extraction_validation(&model,&config,&[example.clone()],
        tokenizer,&device).expect("native validation evaluates only proposed entities");
    assert_eq!(report["selection_eligible"],true);
    assert_eq!(report["selection_mode"],"proposed_entities");
    assert_eq!(report["counts"],serde_json::json!([0,0,1]));
    assert_eq!(report["modes"].as_object().unwrap().len(),1);
    assert!(report["modes"].get("provided_entities").is_none());
    let proposed=&report["modes"]["proposed_entities"];
    assert_eq!(proposed["status"],"complete");assert_eq!(proposed["documents_evaluated"],1);
    assert_eq!(proposed["documents_skipped"],0);assert_eq!(proposed["failures"],serde_json::json!([]));
    assert_eq!(proposed["per_round"].as_array().unwrap().len(),10);
    assert_eq!(proposed["refinement"]["slots"],256);
    assert_eq!(proposed["refinement"]["mean_executed_rounds"],10.0);
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let error=crate::eval::production_validation::extraction_diagnostics(&model,&config,&[example],
        tokenizer,ExtractionMode::ProvidedEntities,&device).unwrap_err();
    assert!(error.contains("selected provided_entities evaluation is incomplete"));
    assert!(error.contains("provided mention belongs to multiple clusters"));
}

#[test]
fn complete_event_matching_is_global_multilabel_and_rejects_overflow_cpu(){
    assert_eq!(match_complete_costs(&[vec![1.0,2.0],vec![1.1,100.0]]).unwrap(),vec![1,0]);
    assert_eq!(match_complete_costs(&[vec![2.0,0.0,3.0],vec![0.0,2.0,3.0]]).unwrap(),vec![1,0]);
    assert!(match_complete_costs(&[vec![0.0],vec![1.0]]).is_err());
    assert!(match_complete_costs(&[vec![f64::NAN]]).is_err());
    assert!(match_complete_costs(&[]).unwrap().is_empty());
}
#[test]
fn alias_union_preserves_byte_alternatives_and_empty_is_relation_only_cpu(){
    let mut events=RawEvents::default();
    let first=alternative([1,0,0,1,1],[0,1,0,1]);let second=alternative([1,0,0,1,1],[1,2,0,1]);
    events.push(0,&[first.clone(),second,first],false);
    events.push(1,&[alternative([0,9,9,9,9],[9;4])],true);
    assert_eq!(events.group_count,2);assert_eq!(events.owners,vec![0,1]);
    assert_eq!(events.bytes,vec![vec![[0,1,0,1],[1,2,0,1]],vec![]]);
    assert_eq!(&events.known[5..],&[true,false,false,false,false]);assert_eq!(&events.values[5..],&[0;5]);
    assert_eq!(events.tensors(&Device::ndarray()).groups,2);
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA event comparison; requires DRE_TEST_GPU=1"]
fn batched_matching_costs_equal_per_candidate_reference_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device();
    let (head, plan, layout, context) = fixture(&device, 2);
    let cache = head.prepare(context.h_final.clone(), context.h_final.clone(), &layout);
    let slots = plan.tensors(&device);
    let domains = dre_relations::joint_circuit::RelationDomains::all(&plan, 2, 0, &device);
    let round = head.round(&plan, &slots, &cache, &context, &relation_vectors(2,4,&device), &domains,
        &head.initial_state(&plan, 0), None).unwrap();
    let mut aliases = raw_alternatives(&context, (0, 1), (1, 2), 1);
    aliases.extend(raw_alternatives(&context, (1, 2), (1, 2), 1));
    let targets = vec![
        GoldTriplet { label: 1, alternatives: aliases, evidence: vec![] },
        GoldTriplet { label: 1, alternatives: raw_alternatives(&context, (1, 2), (0, 1), 1), evidence: vec![] },
    ];
    let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..2 };
    let detached = round.without_autodiff();
    let mut all = RawEvents::default();
    let mut expected = Vec::new();
    for target in &targets {
        for query in document.queries.clone() {
            let mut one = RawEvents::default();
            one.push(query, &target.alternatives, false);
            expected.push(host(detached.raw_event_nll(&one.tensors(&device), &one.bytes))[0]);
            all.push(query, &target.alternatives, false);
        }
    }
    let actual = host(detached.raw_event_nll(&all.tensors(&device), &all.bytes));
    // Batching changes only independent row packing, not the reduction within an
    // event. Allow 2e-5 for backend reduction scheduling of split log coordinates.
    for (&actual, &expected) in actual.iter().zip(&expected) {
        assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
    }
    // Marginal event costs are proposal information, not the final shared-scorer
    // assignment objective. The coupled host identity is exercised below.
    assert_eq!(actual.len(), targets.len() * document.queries.len());
}


#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA token-event comparison; requires DRE_TEST_GPU=1"]
fn weighted_token_document_loss_preserves_cached_pointer_mix_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device();
    let (head, plan, layout, context) = fixture(&device, 2);
    let cache = head.prepare(context.h_final.clone(), context.h_final.clone(), &layout);
    let round = head.round(&plan, &plan.tensors(&device), &cache, &context, &relation_vectors(2,4,&device),
        &dre_relations::joint_circuit::RelationDomains::all(&plan, 2, 0, &device),
        &head.initial_state(&plan, 0), None).unwrap();
    let mut events = RawEvents::default();
    events.push(0, &raw_alternatives(&context, (0, 1), (1, 2), 1), false);
    let tensors = events.tensors(&device);
    let raw = round.document_raw_event_nll(&tensors, &events.bytes);
    let token = round.circuit.joint_event_nll(&tensors, &round.supplied);
    for pointer_weight in [0.0, 0.25, 1.0, 2.0] {
        let expected = host(token.clone() + (raw.clone() - token.clone()) * pointer_weight);
        let actual = host(weighted_document_nll(&round, &events, pointer_weight));
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
        }
    }
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA scorer comparison; requires DRE_TEST_GPU=1"]
fn shared_scorer_relative_labels_match_host_loss_and_train_reused_mlp_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    device.seed(5101);
    let (example, config) = rollout_fixture();
    let mut model = tiny_model(&config, &device);
    // Nonzero trained output weights must pass the objective's adjoint through
    // both shared tuple hidden layers, not a separate scorer-only network.
    model.denoiser.scoring_output.weight = model.denoiser.scoring_output.weight.clone()
        .map(|value| Tensor::full(value.dims(), 0.2, &device).require_grad());
    let tokens = example.tokenized.len();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]], tokens), &device);
    let plan = SlotPlan::queries(&layout.host, &[vec![2]]).unwrap();
    let source = Tensor::<3>::full([1, tokens, 4], 0.2, &device);
    let offsets = example.tokenized.tokens().iter().map(|token|
        (token.raw.start(), token.raw.end())).collect::<Vec<_>>();
    let context = SourcePointerContext::new(&plan, source.clone(), &[SourcePointerDocument {
        row: 0, document: 0, first_token: 0, text: &example.record.text, token_offsets: &offsets,
    }], model.denoiser.pointer_head.none.val()).unwrap();
    let cache = model.denoiser.prepare(source.clone(), source, &layout);
    let state = model.denoiser.initial_state(&plan, config.no_relation_label());
    let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..2 };
    let targets = gold_triplets(&example, &config, &context, &document).unwrap();
    let history = state.pool.coordinates.clone().to_data();
    let documents = [document];
    let gold = [targets];
    let examples = [example];
    let supervision = scorer_examples(&context, &documents, &gold, &examples, 2);
    assert_eq!(state.pool.coordinates.to_data(), history, "training-only gold must not enter history");
    let domains = dre_relations::joint_circuit::RelationDomains::all(&plan, config.ontology.labels.len(),
        config.no_relation_label(), &device);
    let mut frame = model.denoiser.round(&plan, &plan.tensors(&device), &cache, &context, &relation_vectors(2,4,&device), &domains, &state, None).unwrap();
    frame.hidden = Tensor::<3>::full([1, 2, 4], 0.3, &device).require_grad();
    let scores = model.denoiser.score_candidates(&cache, &context, &frame,
        &supervision.records, config.no_relation_label());
    let loss = candidate_score_loss(scores.clone(), &supervision, &[vec![0]], 1);
    let values = host(scores.inner());
    let document = &supervision.documents[0];
    let positive = document.positive.iter().map(|target| target.iter().map(|indices|
        host_log_union(indices.iter().map(|&index| values[index] as f64))
            - (indices.len() as f64).ln()).collect()).collect();
    let host_objective = MatchingDocument {
        posterior: vec![0.0], raw: vec![vec![vec![0.0]; 2]], token: vec![vec![vec![0.0]; 2]],
        raw_empty: vec![vec![0.0]; 2], token_empty: vec![vec![0.0]; 2],
        positive, empty: document.empty.iter().map(|&index| values[index] as f64).collect(),
        exhaustive: document.exhaustive,
    };
    let expected = host_objective.objective(&[0], 1.0, 0.7, 1.0);
    assert!((host(loss.clone().inner())[0] as f64 - expected).abs() < 2e-5);
    let gradients = GradientsParams::from_grads(loss.backward(), &model);
    for gradient in [
        gradients.get::<2>(model.denoiser.tuple_input.weight.id),
        gradients.get::<2>(model.denoiser.tuple_hidden.weight.id),
        gradients.get::<2>(model.denoiser.scoring_output.weight.id),
        gradients.get::<2>(model.denoiser.pair_context_input.weight.id),
    ] {
        let values = host(gradient.expect("shared scorer parameter gradient"));
        assert!(values.iter().all(|value| value.is_finite()));
        assert!(values.iter().any(|value| value.abs() > 1e-9));
    }
    // Even a zero output scalar must learn from this relative objective before
    // the shared hidden layers can receive a nonzero adjoint.
    // Use an independent forward graph: the first backward consumed the
    // source context's pointer-NONE graph as well as the scorer's intermediates.
    device.seed(5101);
    let mut model = tiny_model(&config, &device);
    model.denoiser.scoring_output.weight = model.denoiser.scoring_output.weight.clone()
        .map(|value| Tensor::zeros(value.dims(), &device).require_grad());
    let source = Tensor::<3>::full([1, tokens, 4], 0.2, &device);
    let context = SourcePointerContext::new(&plan, source.clone(), &[SourcePointerDocument {
        row: 0, document: 0, first_token: 0, text: &examples[0].record.text, token_offsets: &offsets,
    }], model.denoiser.pointer_head.none.val()).unwrap();
    let cache = model.denoiser.prepare(source.clone(), source, &layout);
    let mut frame = model.denoiser.round(&plan, &plan.tensors(&device), &cache, &context, &relation_vectors(2,4,&device), &domains, &state, None).unwrap();
    frame.hidden = Tensor::<3>::full([1, 2, 4], 0.3, &device).require_grad();
    let scores = model.denoiser.score_candidates(&cache, &context, &frame,
        &supervision.records, config.no_relation_label());
    let gradients = GradientsParams::from_grads(
        candidate_score_loss(scores, &supervision, &[vec![0]], 1).backward(), &model);
    let scalar = host(gradients.get::<2>(model.denoiser.scoring_output.weight.id)
        .expect("zero output scalar must learn from relative labels"));
    assert!(scalar.iter().all(|value| value.is_finite()));
    assert!(scalar.iter().any(|value| value.abs() > 1e-9));
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA matching-root reuse comparison; requires DRE_TEST_GPU=1"]
fn final_union_matching_reuses_raw_roots_values_decisions_and_gradients_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5381);
    let (mut example,mut config)=rollout_fixture();
    // Two distinct source aliases plus a repeated annotation encoding. Raw
    // event union must sum the two aliases exactly once, never average them.
    let alias=example.record.entities[2].mentions[0].clone();
    example.record.entities[0].mentions.extend([alias.clone(),alias]);
    let mut model=tiny_model(&config,&device);
    model.denoiser.scoring_output.weight=model.denoiser.scoring_output.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.2,&device).require_grad());
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.03,&device).require_grad());
    let tokens=example.tokenized.len();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]],tokens),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new((0..tokens*4)
        .map(|index|(index as f32*0.13).sin()).collect::<Vec<_>>(),[1,tokens,4]),&device).require_grad();
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets,
    }],model.denoiser.pointer_head.none.val()).unwrap();
    let cache=model.denoiser.prepare(source.clone(),source.clone(),&layout);
    let state=model.denoiser.initial_state(&plan,config.no_relation_label());
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,config.ontology.labels.len(),
        config.no_relation_label(),&device);
    let frame=model.denoiser.round(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(2,4,&device),&domains,&state,None).unwrap();
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let gold=[gold_triplets(&example,&config,&context,&documents[0]).unwrap()];
    let examples=[example];
    let supervision=scorer_examples(&context,&documents,&gold,&examples,2);
    assert!(supervision.documents[0].positive[0].iter().all(|aliases|aliases.len()==2));
    // Initial matching goes through the complete raw evaluator before any MLP
    // or source-span scorer cache is requested.
    let initial_roots=frame.candidate_root_log_ratios(&state.pool,&supervision.records);
    assert!(!initial_roots.is_tracked());
    let branches=initial_roots.dims()[1];
    let (initial_raw,initial_empty)=matching_raw_roots(&supervision,&host(initial_roots.clone()),branches,branches);
    let union=model.denoiser.score_record_union(&cache,&context,&frame,Some(&state.pool),&supervision.records);
    let roots=union.supervised_root_log_ratios.as_ref().unwrap();
    assert!(!roots.is_tracked(),"matching root readout never enters supervised backward");
    assert!(union.supervised.is_tracked(),"shared supervised MLP scores remain attached");
    let records=supervision.records.len();
    let packed=host(Tensor::cat(vec![roots.clone(),union.supervised.clone().inner().reshape([records,1])],1));
    let (raw,raw_empty)=matching_raw_roots(&supervision,&packed,branches,branches+1);
    let own=frame.without_autodiff();let plain=own.hidden.device();
    let mut events=RawEvents::default();
    for target in &gold[0]{for owner in 0..2{events.push(owner,&target.alternatives,false);}}
    let mut empty_events=RawEvents::default();
    for owner in 0..2{empty_events.push(owner,&[alternative([config.no_relation_label(),0,0,0,0],[0;4])],true);}
    let read=|events:&RawEvents,raw|{
        let tensors=events.tensors(&plain);
        host(if raw{own.raw_event_root_log_ratios(&tensors,&events.bytes)}
            else{own.token_event_root_log_ratios(&tensors)})
            .chunks_exact(branches).map(|row|row.iter().copied().map(f64::from).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let reference_raw=read(&events,true);let reference_empty=read(&empty_events,true);
    for (actual,expected) in raw.iter().chain(&raw_empty).flatten()
        .zip(reference_raw.iter().chain(&reference_empty).flatten()){
        assert!((actual-expected).abs()<3e-5*(1.0+expected.abs()),"{actual} != {expected}");
    }
    for (actual,expected) in initial_raw.iter().chain(&initial_empty).flatten()
        .zip(reference_raw.iter().chain(&reference_empty).flatten()){
        assert!((actual-expected).abs()<3e-5*(1.0+expected.abs()),"initial {actual} != {expected}");
    }
    let document=&supervision.documents[0];
    let positive:Vec<Vec<f64>>=document.positive.iter().map(|target|target.iter().map(|indices|
        host_log_union(indices.iter().map(|&index|f64::from(packed[index*(branches+1)+branches])))
            -(indices.len() as f64).ln()).collect()).collect();
    let empty:Vec<f64>=document.empty.iter().map(|&index|f64::from(packed[index*(branches+1)+branches])).collect();
    let token=read(&events,false);let token_empty=read(&empty_events,false);
    let posterior=host(own.prepared().root_log_posterior()).into_iter().map(f64::from).collect::<Vec<_>>();
    let data=|raw:Vec<Vec<f64>>,raw_empty:Vec<Vec<f64>>|MatchingDocument{
        posterior:posterior.clone(),raw:vec![raw],raw_empty,token:vec![token.clone()],token_empty:token_empty.clone(),
        positive:positive.clone(),empty:empty.clone(),exhaustive:true,
    };
    let reference=data(reference_raw,reference_empty);let reused=data(raw,raw_empty);
    let initial_reused=data(initial_raw,initial_empty);
    let mut actual_assignment=None;let mut reference_assignment=None;
    for pointer in [0.4,1.0]{for empty_weight in [0.0,0.7]{
        config.train.pointer_loss_weight=pointer;config.train.empty_loss_weight=empty_weight;
        let scorer=config.train.candidate_score_loss_weight/ROUND_WEIGHT;
        for query in 0..2{
            let expected=reference.objective(&[query],pointer,empty_weight,scorer);
            let actual=reused.objective(&[query],pointer,empty_weight,scorer);
            assert!((actual-expected).abs()<3e-5*(1.0+expected.abs()));
            let expected=reference.objective(&[query],pointer,empty_weight,0.0);
            let actual=initial_reused.objective(&[query],pointer,empty_weight,0.0);
            assert!((actual-expected).abs()<3e-5*(1.0+expected.abs()));
        }
        let event_costs=(0..2).map(|query|{
            let raw=-host_log_union(posterior.iter().zip(&reference.raw[0][query]).map(|(&a,&b)|a+b));
            if pointer==1.0{raw}else{
                let token=-host_log_union(posterior.iter().zip(&reference.token[0][query]).map(|(&a,&b)|a+b));
                token+(raw-token)*pointer
            }
        }).collect::<Vec<_>>();
        let initial_costs=vec![event_costs.clone()];
        let expected_initial=improve_assignment(&initial_costs,match_complete_costs(&initial_costs).unwrap(),
            |assignment|reference.objective(assignment,pointer,empty_weight,0.0));
        let actual_initial=matching(&config,&frame,&documents,&gold,&examples,2,
            &supervision,&initial_roots,None).unwrap();
        assert_eq!(actual_initial,vec![expected_initial]);
        let costs=vec![event_costs.iter().enumerate().map(|(query,&event)|
            event+host_softplus(empty[query]-positive[0][query])*scorer).collect::<Vec<_>>()];
        let initial=match_complete_costs(&costs).unwrap();
        let expected=improve_assignment(&costs,initial,|assignment|reference.objective(assignment,pointer,empty_weight,scorer));
        let actual=matching(&config,&frame,&documents,&gold,&examples,2,
            &supervision,roots,Some(&union.supervised)).unwrap();
        assert_eq!(actual,vec![expected.clone()]);
        actual_assignment=Some(actual);reference_assignment=Some(vec![expected]);
    }}
    let actual=actual_assignment.unwrap();let expected=reference_assignment.unwrap();
    let actual_events=assigned_events(&documents,&gold,&actual,&examples,2,config.no_relation_label());
    let expected_events=assigned_events(&documents,&gold,&expected,&examples,2,config.no_relation_label());
    let objective=|assignment:&[Vec<usize>],events:&AssignedEvents|
        document_event_loss(&frame,events,&documents,1,config.train.pointer_loss_weight,config.train.empty_loss_weight)
            +candidate_score_loss(union.supervised.clone(),&supervision,assignment,1)*config.train.candidate_score_loss_weight;
    let difference=objective(&actual,&actual_events)-objective(&expected,&expected_events);
    assert!(host(difference.clone().inner())[0].abs()<3e-5);
    let gradients=difference.backward();
    let source_gradient=host(source.grad(&gradients).expect("source VJP participates"));
    assert!(source_gradient.iter().all(|value|value.is_finite()&&value.abs()<3e-5));
    let gradients=GradientsParams::from_grads(gradients,&model);
    for id in [model.denoiser.tuple_input.weight.id,model.denoiser.tuple_hidden.weight.id,
        model.denoiser.pair_context_input.weight.id,model.denoiser.scoring_output.weight.id,
        model.denoiser.joint_circuit.transition_logits.id]{
        let values=host(gradients.get::<2>(id).expect("matching-equivalent objective VJP participates"));
        assert!(values.iter().all(|value|value.is_finite()&&value.abs()<3e-5));
    }
}

// Independent stable FP64 arithmetic, not the detached matcher's implementation.
fn reference_softplus(value: f64) -> f64 {
    value.max(0.0) + (-value.abs()).exp().ln_1p()
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn relative_false_pool_single_group_matches_previous_mean_and_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    for real_entities in [false, true] {
        let scores = Tensor::<2>::from_data(TensorData::new(
            vec![-40.0f32, -20.0, 100.0, 8.0, 7.0, f32::NEG_INFINITY], [2, 3]), &device).require_grad();
        let known = Tensor::<2, Bool>::from_data(TensorData::new(
            vec![false, true, false, false, true, false], [2, 3]), &device);
        let real = if real_entities { known.clone() } else {
            Tensor::<2, Int>::zeros([2,3], &device).equal_elem(1)
        };
        let loss = false_score_loss(scores.clone(), known, real);
        let expected = (reference_softplus(20.0) + reference_softplus(-1.0)) / 2.0;
        assert!((f64::from(host(loss.clone().inner())[0]) - expected).abs() < 2e-6);
        let gradients = host(scores.grad(&loss.backward()).unwrap());
        let expected = [0.5 / (1.0 + (-20.0f64).exp()), 0.5 / (1.0 + 1.0f64.exp())];
        for (owner, &expected) in expected.iter().enumerate() {
            assert!((f64::from(gradients[owner*3+1])-expected).abs()<1e-6);
            assert!((f64::from(gradients[owner*3])+expected).abs()<1e-6);
        }
        assert_eq!(gradients[2], 0.0, "unknown finite alternatives are not false");
        assert_eq!(gradients[5], 0.0, "masked invalid pool rows are graph safe");
    }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn relative_false_pool_owner_shifts_preserve_group_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let mut observed = Vec::new();
    for shift in [[0.0f32, 0.0], [11.0, -7.0]] {
        let values = [1.5f32, -0.3, 80.0, -2.0, 0.5, -90.0].iter().enumerate()
            .map(|(index, &value)| value + shift[index / 3]).collect::<Vec<_>>();
        let scores = Tensor::<2>::from_data(TensorData::new(values, [2, 3]), &device).require_grad();
        let known = Tensor::<2, Bool>::from_data(TensorData::new(
            vec![false, true, false, false, true, false], [2, 3]), &device);
        let real = Tensor::<2, Bool>::from_data(TensorData::new(
            vec![false, true, false, false, false, false], [2, 3]), &device);
        let loss = false_score_loss(scores.clone(), known, real);
        let value = host(loss.clone().inner())[0];
        let gradients = host(scores.grad(&loss.backward()).unwrap());
        assert_eq!(gradients[2], 0.0); assert_eq!(gradients[5], 0.0);
        for owner in 0..2 { assert!(gradients[owner*3..owner*3+3].iter().sum::<f32>().abs() < 2e-6); }
        observed.push((value, gradients));
    }
    assert!((observed[0].0 - observed[1].0).abs() < 2e-6);
    for (&before, &after) in observed[0].1.iter().zip(&observed[1].1) { assert!((before-after).abs() < 2e-6); }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn relative_false_pool_all_unknown_is_graph_safe_zero_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let scores = Tensor::<2>::from_data(TensorData::new(vec![8.0f32, f32::NEG_INFINITY], [1,2]), &device).require_grad();
    let known = Tensor::<2, Int>::zeros([1,2], &device).equal_elem(1);
    let loss = false_score_loss(scores.clone(), known.clone(), known);
    assert_eq!(host(loss.clone().inner()), vec![0.0]);
    assert_eq!(host(scores.grad(&loss.backward()).unwrap()), vec![0.0,0.0]);
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn relative_false_pool_real_entity_gradient_keeps_half_with_many_other_rows_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    // One document, two owners: the real-entity false row has its own EMPTY;
    // all 256 other-false rows compete with the second owner's EMPTY.
    let width = 257;
    let scores = Tensor::<2>::zeros([2,width], &device).require_grad();
    let mut known = vec![false;2*width];
    known[1] = true;
    known[width+1..].fill(true);
    let mut real = vec![false;2*width];
    real[1] = true;
    let loss = false_score_loss(scores.clone(),
        Tensor::from_data(TensorData::new(known,[2,width]), &device),
        Tensor::from_data(TensorData::new(real,[2,width]), &device));
    assert!((f64::from(host(loss.clone().inner())[0])-std::f64::consts::LN_2).abs()<1e-6);
    let gradients = host(scores.grad(&loss.backward()).unwrap());
    let sigmoid = 0.5;
    assert!((gradients[1]/sigmoid-0.5).abs()<1e-6,
        "the real-entity row receives half the document's loss weight");
    assert!((gradients[width+1..].iter().sum::<f32>()/sigmoid-0.5).abs()<1e-6);
    assert!((gradients[0]+0.25).abs()<1e-6);
    assert!((gradients[width]+0.25).abs()<1e-6);
    assert!(gradients[2..width].iter().all(|&gradient|gradient==0.0));
    for &gradient in &gradients[width+1..] {
        assert!((gradient-0.25/(width-1) as f32).abs()<1e-7);
    }
}

#[test]
fn relative_scorer_matched_gold_learns_above_empty_not_absolute_labels_cpu() {
    let device = Device::ndarray().autodiff();
    let examples = ScorerExamples { records: vec![], documents: vec![ScorerDocument {
        positive: vec![vec![vec![0], vec![2]]], empty: vec![1, 3],
        exhaustive: true,
    }] };
    // Both scores are positive; only their ordering matters. The spare slot,
    // including its training-only unassigned gold alias, has no scorer target.
    let scores = Tensor::<1>::from_data(TensorData::new(vec![5.0f32, 7.0, -8.0, -9.0], [4]), &device)
        .require_grad();
    let loss = candidate_score_loss(scores.clone(), &examples, &[vec![0]], 1);
    assert!((f64::from(host(loss.clone().inner())[0]) - reference_softplus(2.0)).abs() < 2e-6);
    let gradients = host(scores.grad(&loss.backward()).unwrap());
    assert!(gradients[0] < 0.0 && gradients[1] > 0.0);
    assert!((gradients[0] + gradients[1]).abs() < 2e-6);
    assert_eq!(&gradients[2..], &[0.0, 0.0]);
}

#[test]
fn relative_scorer_empty_only_documents_have_graph_safe_zero_without_labels_cpu() {
    let device = Device::ndarray().autodiff();
    for exhaustive in [false, true] {
        let examples = ScorerExamples { records: vec![], documents: vec![ScorerDocument {
            positive: vec![], empty: vec![1, 0], exhaustive,
        }] };
        let scores = Tensor::<1>::from_data(TensorData::new(vec![-8.0f32, 20.0], [2]), &device).require_grad();
        let loss = candidate_score_loss(scores.clone(), &examples, &[vec![]], 1);
        assert_eq!(host(loss.clone().inner()), vec![0.0]);
        assert_eq!(host(scores.grad(&loss.backward()).expect("empty loss stays graph-safe")), vec![0.0, 0.0]);
    }
}


#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA coverage value and gradient comparison; requires DRE_TEST_GPU=1"]
fn batched_coverage_matches_per_target_values_and_all_parameter_adjoints_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    use burn::tensor::activation::log_softmax;
    struct Collect<'a> { gradients: &'a GradientsParams, values: Vec<Option<Vec<f32>>> }
    impl ModuleVisitor for Collect<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.values.push(self.gradients.get::<D>(param.id).map(host));
        }
    }
    let device = dre_core::gpu_device().autodiff();
    let mut outputs = Vec::new();
    let mut adjoints = Vec::new();
    for previous in [true, false] {
        let (head, plan, layout, context) = fixture(&device, 2);
        let cache = head.prepare(context.h_final.clone(), context.h_final.clone(), &layout);
        let round = head.round(&plan, &plan.tensors(&device), &cache, &context, &relation_vectors(2,4,&device),
            &dre_relations::joint_circuit::RelationDomains::all(&plan, 2, 0, &device),
            &head.initial_state(&plan, 0), None).unwrap();
        let document = |first, last| Document {
            example: 0, row: 0, document: 0, first_token: 0, queries: first..last,
        };
        let documents = [document(0, 2), document(0, 0), document(0, 1)];
        let target = |subject, object| GoldTriplet { label: 1,
            alternatives: raw_alternatives(&context, subject, object, 1), evidence: vec![] };
        let gold = [vec![target((0, 1), (1, 2)), target((1, 2), (0, 1))], vec![],
            vec![target((0, 1), (1, 2))]];
        let assignments = [vec![0, 1], vec![], vec![0]];
        let loss = if previous {
            let mut loss = Tensor::zeros([1], &device);
            for ((document, targets), queries) in documents.iter().zip(&gold).zip(&assignments) {
                if targets.is_empty() { continue; }
                let mut value = Tensor::zeros([1], &device);
                for (target, &query) in targets.iter().zip(queries) {
                    for field in 0..4 {
                        let values = target.alternatives.iter().map(|event| event.tokens[field + 1] as i32)
                            .collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
                        let count = values.len();
                        let indices = Tensor::<1, Int>::from_data(TensorData::new(values, [count]), &device);
                        let logits = round.token_logits[field].clone()
                            .slice([document.row..document.row + 1,
                                document.queries.start + query..document.queries.start + query + 1]);
                        value = value - log_union(log_softmax(logits, 2).select(2, indices).flatten::<1>(0, 2));
                    }
                }
                loss = loss + value * (ROUND_WEIGHT / (4 * targets.len() * 3) as f64);
            }
            loss
        } else {
            coverage_loss(&round, &documents, &gold, &assignments, 3)
        };
        outputs.push(host(loss.clone().inner()));
        let gradients = GradientsParams::from_grads(loss.backward(), &head);
        let mut collect = Collect { gradients: &gradients, values: Vec::new() };
        head.visit(&mut collect);
        adjoints.push(collect.values);
        assert_eq!(host(coverage_loss(&round, &documents, &[vec![], vec![], vec![]],
            &[vec![], vec![], vec![]], 3).inner()), vec![0.0]);
    }
    // Only independent target/field sums and zero-padded alias reductions are
    // regrouped; finite FP32 reduction order can differ by a few ulps.
    assert!((outputs[0][0] - outputs[1][0]).abs() < 2e-5);
    for (previous, batched) in adjoints[0].iter().zip(&adjoints[1]) {
        match (previous, batched) {
            (None, None) => {},
            (Some(previous), Some(batched)) => for (&a, &b) in previous.iter().zip(batched) {
                assert!(a.is_finite() && b.is_finite());
                assert!((a - b).abs() < 3e-5 * (1.0 + a.abs()), "{a} != {b}");
            },
            _ => panic!("coverage parameter gradient presence changed"),
        }
    }
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA round metrics; requires DRE_TEST_GPU=1"]
fn packed_feedback_metric_means_match_two_downloads_exactly_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device();
    let (head, plan, layout, context) = fixture(&device, 2);
    let cache = head.prepare(context.h_final.clone(), context.h_final.clone(), &layout);
    let mut round = head.round(&plan, &plan.tensors(&device), &cache, &context, &relation_vectors(2,4,&device),
        &dre_relations::joint_circuit::RelationDomains::all(&plan, 2, 0, &device),
        &head.initial_state(&plan, 0), None).unwrap();
    let values = |shift| Tensor::from_data(TensorData::new(
        (0..18).map(|index| (index as f32 - shift) / 7.0).collect::<Vec<_>>(), [1, 2, 9]), &device);
    round.feedback_strengths = values(3.0);
    round.field_gates = values(-1.0);
    let valid = Tensor::from_data(TensorData::new(vec![1.0f32, 0.0], [1, 2, 1]), &device);
    let before = dre_core::profile::host_readback_counts();
    let mut expected = Vec::new();
    for tensor in [round.feedback_strengths.clone(),round.field_gates.clone()] {
        let fields = tensor.dims()[2];
        expected.extend(host((tensor.inner() * valid.clone()).sum_dim(0).sum_dim(1).reshape([fields])));
    }
    assert_eq!(dre_core::profile::host_readback_counts().since(before).calls, 3);
    let before = dre_core::profile::host_readback_counts();
    let actual = feedback_metric_means(&round, valid, 1);
    assert_eq!(dre_core::profile::host_readback_counts().since(before).calls, 1);
    assert_eq!(actual, expected);
}

#[test]
fn duplicate_relation_row_gather_preserves_candidate_order_values_and_adjoints_cpu() {
    let device = Device::ndarray().autodiff();
    let rows = [(1, 2, [0; 4]), (0, 1, [0; 4]), (1, 2, [0; 4])];
    let mut outputs = Vec::new();
    let mut adjoints = Vec::new();
    for scalar in [true, false] {
        let probabilities = Tensor::<3>::from_data(TensorData::new(
            (0..24).map(|index| index as f32 / 17.0).collect::<Vec<_>>(), [2, 3, 4]), &device).require_grad();
        let selected = if scalar {
            Tensor::cat(rows.iter().map(|&(row, query, _)| probabilities.clone()
                .slice([row..row + 1, query..query + 1]).reshape([1, 4])).collect(), 0)
        } else {
            duplicate_relation_rows(&probabilities, &rows)
        };
        outputs.push(host(selected.clone().inner()));
        let gradients = selected.square().sum().backward();
        adjoints.push(host(probabilities.grad(&gradients).unwrap()));
    }
    assert_eq!(outputs[0], outputs[1]);
    // Gather's scatter adjoint can regroup additions at repeated source rows.
    for (&old, &new) in adjoints[0].iter().zip(&adjoints[1]) {
        assert!((old - new).abs() < 1e-6, "{old} != {new}");
    }
}

#[test]
fn inner_duplicate_features_preserve_values_and_detector_adjoints_without_source_graph_cpu() {
    let device = Device::ndarray().autodiff();
    let mut detector = dre_relations::duplicate_fact::DuplicateFactDetector::new(2, &device);
    detector.output.weight = Param::from_tensor(Tensor::full(
        [dre_relations::duplicate_fact::DUPLICATE_PAIR_WIDTH, 1], 0.1, &device));
    let rows = [(1, 2, [0, 1, 2, 3]), (0, 1, [1, 2, 0, 0])];
    let mut outputs = Vec::new();
    let mut adjoints = Vec::new();
    for original in [true, false] {
        let source = Tensor::<3>::from_data(TensorData::new(
            (0..16).map(|index| (index as f32 - 8.0) / 11.0).collect::<Vec<_>>(), [2, 4, 2]), &device).require_grad();
        let hidden = Tensor::<3>::from_data(TensorData::new(
            (0..12).map(|index| (index as f32 - 4.0) / 7.0).collect::<Vec<_>>(), [2, 3, 2]), &device).require_grad();
        let probabilities = Tensor::<2>::from_data(TensorData::new(
            vec![0.2f32, 0.5, 0.3, 0.7, 0.1, 0.2], [2, 3]), &device).require_grad();
        let relations=relation_vectors(3,2,&device).require_grad();
        let base = if original {
            crate::extract::terminal_duplicate_base(source.clone(), hidden.clone(), &rows, probabilities.clone(),relations.clone()).detach()
        } else {
            detached_duplicate_base(source.clone(), hidden.clone(), &rows, probabilities.clone(),relations.clone())
        };
        assert!(!base.is_tracked());
        outputs.push(host(base.clone().inner()));
        let indices = |value| Tensor::<1, Int>::from_data(TensorData::new(vec![value], [1]), &device);
        let gradients = detector.forward(base, indices(0i32), indices(1i32),
            Tensor::zeros([1, dre_relations::duplicate_fact::DUPLICATE_GEOMETRY_FEATURES], &device))
            .square().sum().backward();
        assert!(source.grad(&gradients).is_none());
        assert!(hidden.grad(&gradients).is_none());
        assert!(probabilities.grad(&gradients).is_none());
        assert!(relations.grad(&gradients).is_none());
        adjoints.push([host(detector.unary.weight.val().grad(&gradients).unwrap()),
            host(detector.pair.weight.val().grad(&gradients).unwrap()),
            host(detector.output.weight.val().grad(&gradients).unwrap())]);
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(adjoints[0], adjoints[1]);
}
struct DocumentLossFixture {
    round: dre_relations::triplet_head::TripletRound,
    documents: Vec<Document>,
    root_logits: Tensor<3>,
    root_delta: Tensor<4>,
    relation_logits: Tensor<3>,
}

// A real production round with analytically enumerable leaves: endpoint tokens
// are uniform over two source tokens plus NONE, bytes over offsets zero and one.
// The two local states emit positives with probability 0.8 and 0.2 respectively.
fn document_loss_fixture(device:&Device, counts:&[Vec<usize>], coupled:bool)->DocumentLossFixture {
    device.seed(5099);
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(device)
        .map(&mut ZeroParameters);
    let mut head=head;
    head.joint_circuit.relation_projection.weight=Param::from_tensor(Tensor::from_data(TensorData::new(
        vec![0.2f32.ln(),0.8f32.ln(),0.8f32.ln(),0.2f32.ln(),0.0,0.0,0.0,0.0],[4,2]),device));
    let relations=Tensor::from_data(TensorData::new(vec![1.0f32,0.0,0.0,0.0,0.0,1.0,0.0,0.0],[2,4]),device);
    let tokens=counts.iter().map(|row|vec![2;row.len()]).collect::<Vec<_>>();
    let width=tokens.iter().map(|row|row.iter().sum::<usize>()).max().unwrap();
    let layout=BatchLayout::new(DocumentLayout::packed(tokens,width),device);
    let plan=SlotPlan::queries(&layout.host,counts).unwrap();
    let batch=plan.batch();let slots=plan.slots_per_row();
    let capacity=counts.iter().map(Vec::len).max().unwrap();
    let mut documents=Vec::new();
    for (row,counts) in counts.iter().enumerate() {
        let mut first=0;
        for (document,&count) in counts.iter().enumerate() {
            documents.push(Document{example:documents.len(),row,document,first_token:document*2,queries:first..first+count});
            first+=count;
        }
    }
    let offsets=[(0,1),(1,2)];
    let sources=documents.iter().map(|document|SourcePointerDocument{row:document.row,document:document.document,
        first_token:document.first_token,text:"ab",token_offsets:&offsets}).collect::<Vec<_>>();
    let source=Tensor::<3>::zeros([batch,width,4],device);
    let context=SourcePointerContext::new_padded(&plan,source,&sources,head.pointer_head.none.val(),4).unwrap();
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let slot_tensors=plan.tensors(device);
    let mut round=head.round(&plan,&slot_tensors,&cache,&context,&relations,
        &dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,device),
        &head.initial_state(&plan,0),None).unwrap();
    let relation_logits=Tensor::<3>::zeros([batch,slots,2],device).require_grad();
    let root_logits=Tensor::<3>::from_data(TensorData::new(
        [0.4f32.ln(),0.6f32.ln()].repeat(batch*capacity),[batch,capacity,2]),device).require_grad();
    let delta=if coupled {[0.9f32.ln(),0.1f32.ln(),0.1f32.ln(),0.9f32.ln()]}else{[0.0;4]};
    let root_delta=Tensor::<4>::from_data(TensorData::new(delta.repeat(batch*slots),[batch,slots,2,2]),device).require_grad();
    let call=head.joint_circuit.call(round.hidden.clone(),relation_logits.clone(),&round.token_logits,
        &head.joint_circuit.endpoint_tables(&context),&relations,&dre_relations::joint_circuit::RelationDomains::all_source(&context,2,0),
        &slot_tensors.slot_valid,&round.supplied);
    round.replace_circuit(call.with_document_root(root_logits.clone(),root_delta.clone()).weighted(&[None,None,None,None,None],0));
    DocumentLossFixture{round,documents,root_logits,root_delta,relation_logits}
}

fn document_loss_targets(fixture:&DocumentLossFixture,sources:&[&str],counts:&[usize])->AssignedEvents {
    let (example,_)=super::super::exp004_tests::example();
    let examples=sources.iter().zip(counts).map(|(&source,&count)|{
        let mut example=example.clone();example.record.source=source.into();
        if count==0 {example.record.relations.clear();}
        example
    }).collect::<Vec<_>>();
    let gold=fixture.documents.iter().zip(counts).map(|(document,&count)|{
        (0..count).map(|index|{
            let first=document.first_token;let (subject,object)=if index==0 {(first,first+1)}else{(first+1,first)};
            GoldTriplet{label:1,alternatives:vec![alternative([1,subject,subject,object,object],[0,1,0,1])],evidence:vec![]}
        }).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let assignments=counts.iter().map(|&count|(0..count).collect::<Vec<_>>()).collect::<Vec<_>>();
    assigned_events(&fixture.documents,&gold,&assignments,&examples,fixture.round.hidden.dims()[1],0)
}

// Independent FP64 enumeration over document and first local states. Remaining
// local transitions sum to one; raw pointer factors are root-independent here.
#[allow(clippy::too_many_arguments)]
fn document_loss_reference(fixture:&DocumentLossFixture,gold:&[usize],empty:&[usize],
    root:&[f64],delta:&[f64],relation:&[f64],pointer_weight:f64,empty_weight:f64,logical_documents:usize)->f64 {
    let softmax=|a:f64,b:f64|{let p=1.0/(1.0+(b-a).exp());[p,1.0-p]};
    let slots=fixture.round.hidden.dims()[1];let capacity=fixture.round.circuit.documents();
    fixture.documents.iter().zip(gold).zip(empty).map(|((document,&gold),&empty)|{
        let index=(document.row*capacity+document.document)*2;
        let prior=softmax(root[index],root[index+1]);
        let mut positive=0.0;let mut full=0.0;
        for z in 0..2 {
            let probability=|query:usize|{
                let owner=document.row*slots+document.queries.start+query;
                let state=softmax(delta[owner*4+z*2],delta[owner*4+z*2+1]);
                let emit=|k:usize|{
                    let base=if k==0 {[0.2f64,0.8]}else{[0.8,0.2]};
                    softmax(relation[owner*2]+base[0].ln(),relation[owner*2+1]+base[1].ln())[1]
                };
                state[0]*emit(0)+state[1]*emit(1)
            };
            let p=(0..gold).map(probability).product::<f64>();
            positive+=prior[z]*p;
            full+=prior[z]*p*(gold..gold+empty).map(|q|1.0-probability(q)).product::<f64>();
        }
        let positive_nll= -positive.ln()+gold as f64*4.0*(3.0f64.ln()+pointer_weight*2.0f64.ln());
        let conditional=if empty==0 {0.0}else{empty_weight*(positive/full).ln()/empty as f64};
        (positive_nll/gold.max(1) as f64+conditional)*ROUND_WEIGHT/logical_documents.max(1) as f64
    }).sum()
}

fn reference_gradient(values:&[f64],evaluate:impl Fn(&[f64])->f64)->Vec<f64> {
    (0..values.len()).map(|index|{
        let mut plus=values.to_vec();let mut minus=values.to_vec();
        plus[index]+=1e-5;minus[index]-=1e-5;
        (evaluate(&plus)-evaluate(&minus))/2e-5
    }).collect()
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA root oracle; requires DRE_TEST_GPU=1"]
fn redocred_empty_rebalance_is_invariant_to_independent_spare_capacity_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    for spare in [0,1,3,7] {
        let fixture=document_loss_fixture(&device,&[vec![2+spare]],false);
        let targets=document_loss_targets(&fixture,&["redocred"],&[2]);
        for pointer_weight in [0.0,0.25,1.0,2.0] {for empty_weight in [0.0,0.25,1.0,2.0] {
            let expected=ROUND_WEIGHT*(2.0f64.ln()+4.0*(3.0f64.ln()+pointer_weight*2.0f64.ln())
                +if spare==0 {0.0}else{empty_weight*2.0f64.ln()});
            let actual=host(document_event_loss(&fixture.round,&targets,&fixture.documents,1,pointer_weight,empty_weight).inner())[0];
            assert!((f64::from(actual)-expected).abs()<2e-5,"{spare} spare, pointer {pointer_weight}, EMPTY {empty_weight}: {actual} != {expected}");
        }}
        if spare==0 {continue;}
        let empty_only=document_event_loss(&fixture.round,&targets,&fixture.documents,1,1.0,0.7)
            -document_event_loss(&fixture.round,&targets,&fixture.documents,1,1.0,0.0);
        let gradients=empty_only.backward();
        let relation=host(fixture.relation_logits.grad(&gradients).unwrap());
        assert!(relation.iter().all(|value|value.is_finite()));
        assert!(relation[..4].iter().all(|value|value.abs()<2e-6),"independent positives must not acquire an EMPTY adjoint");
        let total=relation[4..].chunks_exact(2).map(|pair|f64::from(pair[1])).sum::<f64>();
        // Each state has Bernoulli variance .16, so d[-log(.5)]/d positive-logit=.32.
        assert!((total-ROUND_WEIGHT*0.7*0.32).abs()<2e-6,"EMPTY aggregate gradient grew with {spare} spare slots: {total}");
    }
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA root oracle; requires DRE_TEST_GPU=1"]
fn redocred_empty_rebalance_uses_coupled_root_conditional_and_adjoints_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let fixture=document_loss_fixture(&device,&[vec![3]],true);
    let targets=document_loss_targets(&fixture,&["redocred"],&[1]);
    let root=host(fixture.root_logits.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
    let delta=host(fixture.root_delta.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
    let relation=host(fixture.relation_logits.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
    let reference=|root:&[f64],delta:&[f64],relation:&[f64]|document_loss_reference(
        &fixture,&[1],&[2],root,delta,relation,0.4,0.7,1);
    let loss=document_event_loss(&fixture.round,&targets,&fixture.documents,1,0.4,0.7);
    let actual=f64::from(host(loss.clone().inner())[0]);
    assert!((actual-reference(&root,&delta,&relation)).abs()<2e-5);
    let p_positive=0.4*0.74+0.6*0.26;
    let p_full=0.4*0.74*0.26f64.powi(2)+0.6*0.26*0.74f64.powi(2);
    let conditional= -(p_full/p_positive).ln()/2.0;
    let independent= -(0.4*0.26+0.6*0.74f64).ln();
    assert!((conditional-independent).abs()>0.1,"the oracle must distinguish conditional joint EMPTY from marginal slot losses");
    let positive_only=f64::from(host(document_event_loss(&fixture.round,&targets,&fixture.documents,1,0.4,0.0).inner())[0]);
    assert!((actual-positive_only-ROUND_WEIGHT*0.7*conditional).abs()<2e-5);
    let gradients=loss.backward();
    let expected=[
        reference_gradient(&root,|values|reference(values,&delta,&relation)),
        reference_gradient(&delta,|values|reference(&root,values,&relation)),
        reference_gradient(&relation,|values|reference(&root,&delta,values)),
    ];
    let actual=[host(fixture.root_logits.grad(&gradients).unwrap()),
        host(fixture.root_delta.grad(&gradients).unwrap()),host(fixture.relation_logits.grad(&gradients).unwrap())];
    assert!(actual[0].iter().any(|value|value.abs()>1e-5),"shared-root posterior must remain attached");
    for (actual,expected) in actual.iter().zip(expected) {for (&actual,expected) in actual.iter().zip(expected) {
        assert!(actual.is_finite());assert!((f64::from(actual)-expected).abs()<3e-5,"{actual} != FP64 adjoint {expected}");
    }}
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA root oracle; requires DRE_TEST_GPU=1"]
fn redocred_empty_rebalance_mixed_packed_documents_and_zero_cases_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let fixture=document_loss_fixture(&device,&[vec![4,3,2],vec![3,1,0]],true);
    let gold=[2,1,0,0,1,0];let empty=[2,0,2,0,0,0];
    let targets=document_loss_targets(&fixture,&["redocred","webred","redocred","redfm","redocred","redocred"],&gold);
    let root=host(fixture.root_logits.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
    let delta=host(fixture.root_delta.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
    let relation=host(fixture.relation_logits.clone().inner()).into_iter().map(f64::from).collect::<Vec<_>>();
    let reference=|relation:&[f64]|document_loss_reference(&fixture,&gold,&empty,&root,&delta,relation,1.0,0.6,6);
    let loss=document_event_loss(&fixture.round,&targets,&fixture.documents,6,1.0,0.6);
    let actual=f64::from(host(loss.clone().inner())[0]);
    assert!(actual.is_finite());assert!((actual-reference(&relation)).abs()<3e-5,"{actual} != mixed packed FP64 reference");
    let gradients=loss.backward();
    let actual=host(fixture.relation_logits.grad(&gradients).unwrap());
    for (actual,expected) in actual.into_iter().zip(reference_gradient(&relation,reference)) {
        assert!(actual.is_finite());assert!((f64::from(actual)-expected).abs()<3e-5);
    }
    // A standalone zero-positive exhaustive document still learns EMPTY; each
    // supported partial source has zero loss and no invented spare-slot target.
    for source in ["redocred","webred","redfm","sredfm","klue"] {
        let fixture=document_loss_fixture(&device,&[vec![3]],true);
        let targets=document_loss_targets(&fixture,&[source],&[0]);
        let loss=document_event_loss(&fixture.round,&targets,&fixture.documents,1,1.0,0.6);
        let value=host(loss.clone().inner())[0];
        if source=="redocred" {
            assert!(value.is_finite()&&value>0.0);
            let gradients=loss.backward();
            let values=host(fixture.relation_logits.grad(&gradients).unwrap());
            assert!(values.iter().all(|value|value.is_finite()));
            assert!(values.iter().any(|value|value.abs()>1e-5),"zero-positive exhaustive document must learn");
            assert_eq!(host(document_event_loss(&fixture.round,&targets,&fixture.documents,1,1.0,0.0).inner()),vec![0.0]);
        } else {assert_eq!(value,0.0,"{source} must not invent EMPTY supervision");}
    }
}
#[test]
fn relation_gold_selection_alternates_logical_documents_not_physical_rows_cpu(){
    let target=||GoldTriplet{label:1,alternatives:vec![alternative([1,0,0,1,1],[0,1,0,1])],evidence:vec![]};
    let docs=[Document{example:0,row:1,document:0,first_token:0,queries:0..2},
        Document{example:1,row:0,document:0,first_token:0,queries:0..2}];
    assert_eq!(training_relation_labels(&docs,&[vec![target()],vec![target()]],&[vec![1],vec![0]],2,2,0,0),
        vec![None,None,None,Some(1)]);
    assert_eq!(training_relation_labels(&docs,&[vec![target()],vec![target()]],&[vec![1],vec![0]],2,2,1,0),
        vec![Some(1),None,None,None]);
    assert_eq!(training_relation_labels(&docs,&[vec![target()],vec![target()]],&[vec![1],vec![0]],2,2,0,1),
        vec![Some(1),None,None,None]);
}
#[test]
fn tuple_complement_is_stable_near_one_and_does_not_force_empty_cpu(){
    let device=Device::ndarray().autodiff();
    let values=[1e-8f32,0.7,10.0];let nll=Tensor::<1>::from_data(TensorData::new(values.to_vec(),[3]),&device).require_grad();
    let loss=tuple_complement_nll(nll.clone());
    for (actual,input) in host(loss.clone().inner()).into_iter().zip(values){
        let complement= -(-f64::from(input)).exp_m1();let expected= -complement.ln();
        assert!((f64::from(actual)-expected).abs()<2e-5,"{actual} != FP64 {expected}");
    }
    let gradients=loss.sum().backward();let gradients=host(nll.grad(&gradients).unwrap());
    assert!(gradients.iter().all(|value|value.is_finite()&&*value<0.0));
    assert!((gradients[0]/-1e8-1.0).abs()<1e-5);
    assert!(host(tuple_complement_nll(Tensor::<1>::zeros([1],&device)).inner())[0].is_infinite());
    let logits=Tensor::<1>::from_data(TensorData::new(vec![2.0f32,1.0,0.0],[3]),&device).require_grad();
    let wrong=burn::tensor::activation::log_softmax(logits.clone(),0).slice([0..1]).neg();
    let gradients=tuple_complement_nll(wrong).sum().backward();let gradients=host(logits.grad(&gradients).unwrap());
    assert!(gradients[0]>0.0&&gradients[1]<0.0&&gradients[2]<0.0);
    assert!(gradients[1].abs()>gradients[2].abs(),"a rival nonempty tuple must remain available, not be relabeled EMPTY");
}

struct ZeroParameters;
impl ModuleMapper for ZeroParameters{
    fn map_float<const D:usize>(&mut self,param:Param<Tensor<D>>)->Param<Tensor<D>>{
        param.map(|value|Tensor::zeros(value.dims(),&value.device()))
    }
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA shared-root gradient; requires DRE_TEST_GPU=1"]
fn shared_root_with_multiple_local_states_has_nonzero_gradient_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();let (head,plan,layout,context)=fixture(&device,2);
    let slots=plan.tensors(&device);let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let round=head.round(&plan,&slots,&cache,&context,&relation_vectors(2,4,&device),&domains,&head.initial_state(&plan,0),None).unwrap();
    let mut events=RawEvents::default();events.push(0,&raw_alternatives(&context,(0,1),(1,2),1),false);
    let gradients=round.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum().backward();
    let values=host(head.root_output.weight.val().grad(&gradients).expect("root output must be attached"));
    assert!(values.iter().all(|value|value.is_finite()));assert!(values.iter().any(|value|value.abs()>1e-9));
}

fn span_prior(device:&Device)->dre_relations::span_prior::SpanPrior{
    span_prior_with_width(device,4)
}
fn span_prior_with_width(device:&Device,width:usize)->dre_relations::span_prior::SpanPrior{
    dre_relations::span_prior::SpanPriorConfig::new(2).with_source_hidden(width).with_scorer_width(2*width)
        .with_width_embedding(3).with_heads(1).with_head_dim(width)
        .with_feedforward_hidden(2*width).with_span_chunk(3).init(device)
}
fn tiny_model(config:&RelationExtractorConfig,device:&Device)->RelationExtractor{
    tiny_model_with_width(config,device,4)
}
fn tiny_model_with_width(config:&RelationExtractorConfig,device:&Device,width:usize)->RelationExtractor{
    use dre_encoder::{Encoder,EncoderConfig,FactorizedEmbeddingConfig,Backbone15,BackboneStage,StageOperator};
    let base=EncoderConfig::new();
    let encoder=Encoder{embedding:FactorizedEmbeddingConfig::new().with_vocab_size(config.text.vocab_size)
        .with_embedding_dim(width).with_d_model(width).init(device),stream_init:base.stream_init.with_d_model(width).init(device),
        backbone:Backbone15{stages:(0..15).map(|_|BackboneStage{
            ohc:base.backbone.ohc.clone().with_d_model(width).init(device),
            operator:StageOperator::SwiGlu(base.backbone.swiglu.clone().with_d_model(width).with_d_ff(2*width).init(device))}).collect(),
            early_readout:base.backbone.readout.clone().with_d_model(width).init(device),
            final_readout:base.backbone.readout.clone().with_d_model(width).init(device),
            relay_init:base.backbone.relay_init.clone().with_d_model(width).init(device)},max_tokens:4096};
    let model=RelationExtractor{encoder,denoiser:TripletDenoiserConfig::new().with_hidden(width).with_heads(1).with_head_dim(width)
        .with_graph_hidden(2*width).with_circuit_states(2).with_slot_chunk(2).init(device),
        relation_definition_projection:burn::nn::Linear {weight:Param::from_tensor(Tensor::eye(width,device)),bias:None},
        mention_head:span_prior_with_width(device,width),duplicate_fact_detector:dre_relations::DuplicateFactDetector::new(width,device),
        same_entity_linker:dre_relations::SameEntityLinkerConfig::new().with_source_hidden(width).init(device)};
    struct Materialize;
    impl ModuleVisitor for Materialize{fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){let _=param.val();}}
    model.visit(&mut Materialize);model
}
fn rollout_fixture()->(ProductionExample,RelationExtractorConfig){
    let (mut example,mut config)=super::super::exp004_tests::example();
    example.gold[0].evidence=Some(example.entities[0][0]);
    config.train.freeze_encoder=false;
    (example,config)
}
fn execute_rollout(model:&RelationExtractor,config:&RelationExtractorConfig,examples:&[ProductionExample],
    lifecycle:GradientLifecycle,device:&Device)->JointObjective{
    let tokens=examples[0].tokenized.len();
    let width=model.denoiser.relation_mask.val().dims()[0];
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]],tokens),device);
    let physical=PlannedMicrobatch{placement:vec![vec![0]],tokens,slots_per_row:2,oversized_document:false};
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=|phase:f32|Tensor::<3>::from_data(TensorData::new((0..tokens*width)
        .map(|index|(index as f32*0.17+phase).sin()).collect::<Vec<_>>(),[1,tokens,width]),device).require_grad();
    let encoded=dre_encoder::EncoderOutput{h_early:source(0.1),h_final:source(0.7),relays_final:Tensor::zeros([1,16,4,width],device)};
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let relations=model.encode_relations(&tokenizer,&config.ontology.relations,device).unwrap();
    device.seed(5017);
    rollout(model,config,examples,&physical,0,5017,0,layout,plan,encoded,relations,tokens,lifecycle).unwrap()
}
struct CompareGradients<'a>{expected:&'a GradientsParams,actual:&'a GradientsParams}
impl ModuleVisitor for CompareGradients<'_>{
    fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
        match(self.expected.get::<D>(param.id),self.actual.get::<D>(param.id)){
            (None,None)=>{},
            (Some(expected),Some(actual))=>for (a,b) in host(actual).into_iter().zip(host(expected)){
                assert!(a.is_finite()&&b.is_finite());assert!((a-b).abs()<5e-5*(1.0+b.abs()),"{}: {a} != {b}",param.id.val());
            },
            _=>panic!("gradient presence differs for {}",param.id.val()),
        }
    }
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA streaming/retained gradient oracle; requires DRE_TEST_GPU=1"]
fn actual_production_rollout_streaming_matches_retained_full_objective_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5021);
    let (example,config)=rollout_fixture();let mut model=tiny_model_with_width(&config,&device,64);let examples=[example];
    model.denoiser.scoring_output.weight=model.denoiser.scoring_output.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.2,&device).require_grad());
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.03,&device).require_grad());
    let mut streaming=execute_rollout(&model,&config,&examples,GradientLifecycle::Streaming,&device);
    let mut retained=execute_rollout(&model,&config,&examples,GradientLifecycle::Retained,&device);
    assert!((host(streaming.total.inner())[0]-host(retained.total.inner())[0]).abs()<2e-5);
    let streamed_metrics=host(streaming.joint_round_metrics.inner());let retained_metrics=host(retained.joint_round_metrics.inner());
    for (a,b) in streamed_metrics.iter().zip(&retained_metrics){assert!((a-b).abs()<2e-5);}
    assert!(streamed_metrics.chunks_exact(JOINT_METRIC_WIDTH).all(|row|row[1]==2.0&&row[10]==2.0&&row[4]>0.0&&row[9]>0.0));
    for (actual,expected) in streaming.source_adjoints.take().unwrap().into_iter().zip(retained.source_adjoints.take().unwrap()){
        for (a,b) in host(actual).into_iter().zip(host(expected)){assert!((a-b).abs()<5e-5*(1.0+b.abs()));}
    }
    for (a,b) in host(streaming.relation_adjoint.take().unwrap()).into_iter()
        .zip(host(retained.relation_adjoint.take().unwrap())){
        assert!((a-b).abs()<5e-5*(1.0+b.abs()),"streamed definition VJP {a} != {b}");
    }
    let actual=streaming.gradients.take().unwrap();let expected=retained.gradients.take().unwrap();
    model.visit(&mut CompareGradients{expected:&expected,actual:&actual});
    assert!(host(actual.get::<2>(model.denoiser.root_output.weight.id).unwrap()).iter().any(|value|value.abs()>1e-9));
    assert!(host(actual.get::<2>(model.mention_head.first.weight.id).unwrap()).iter().any(|value|value.abs()>1e-9));
    assert!(host(actual.get::<2>(model.denoiser.pair_context_input.weight.id).expect("pair-context projection gradient"))
        .iter().any(|value|value.abs()>1e-9));
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA frozen-source prior gradients; requires DRE_TEST_GPU=1"]
fn actual_production_rollout_trains_four_source_priors_with_frozen_encoder_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5023);
    let (example,mut config)=rollout_fixture();config.train.freeze_encoder=true;let model=tiny_model_with_width(&config,&device,64);
    let mut result=execute_rollout(&model,&config,&[example],GradientLifecycle::Streaming,&device);
    assert!(result.source_adjoints.is_none());let gradients=result.gradients.take().unwrap();
    assert!(result.relation_adjoint.is_none());
    assert!(gradients.get::<2>(model.encoder.embedding.table.weight.id).is_none(),
        "frozen shared encoder receives neither source nor definition gradients");
    for id in [model.mention_head.start_prior_strength.id,model.mention_head.end_prior_strength.id,
        model.mention_head.object_start_prior_strength.id,model.mention_head.object_end_prior_strength.id]{
        let values=host(gradients.get::<1>(id).expect("each endpoint prior strength must train while encoder is frozen"));
        assert!(values.iter().all(|value|value.is_finite()));
    }
    assert!(host(gradients.get::<2>(model.mention_head.first.weight.id).unwrap()).iter().any(|value|value.abs()>1e-9));
}

fn source_pool(plan: &SlotPlan, context: &SourcePointerContext, values: &[TripletValue])
    -> dre_relations::triplet_head::GpuCandidatePool {
    let device = context.h_final.device();
    let owners = plan.batch() * plan.slots_per_row();
    let width = values.len();
    let mut pool = dre_relations::triplet_head::GpuCandidatePool::new(plan, 0, &device);
    let (mut coordinates, mut bytes, mut raw) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..owners { for value in values {
        match *value {
            TripletValue::Empty => { coordinates.extend([0i32;5]); bytes.extend([0i32;4]); raw.extend([0i64;4]); }
            TripletValue::Fact { subject, relation, object } => {
                let s = context.span_endpoints(0, 0, subject.start, subject.end)[0];
                let o = context.span_endpoints(0, 0, object.start, object.end)[0];
                let endpoints = [s[0],s[1],o[0],o[1]];
                coordinates.push(relation as i32); coordinates.extend(endpoints.map(|endpoint|endpoint.token as i32));
                bytes.extend(endpoints.map(|endpoint|endpoint.byte_offset as i32));
                raw.extend([subject.start as i64, subject.end as i64, object.start as i64, object.end as i64]);
            }
        }
    }}
    pool.coordinates = Tensor::from_data(TensorData::new(coordinates,[owners,width,5]),&device);
    pool.byte_offsets = Tensor::from_data(TensorData::new(bytes,[owners,width,4]),&device);
    pool.raw_spans = Tensor::from_data(TensorData::new(raw,[owners,width,4]),(&device,burn::tensor::DType::I64));
    pool.valid = Tensor::from_data(TensorData::new(vec![true;owners*width],[owners,width]),&device);
    pool
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn source_false_groups_match_host_identities_and_train_known_false_scores_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let (original,original_config)=super::super::exp004_tests::example();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![1]],1),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::<3>::zeros([1,1,4],&device),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:&original.record.text,token_offsets:&[(0,original.record.text.len())],
    }],Tensor::<1>::zeros([4],&device)).unwrap();
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let a=RawSpan{start:1,end:4};let b=RawSpan{start:14,end:18};
    let values=[
        TripletValue::Empty,
        TripletValue::Fact{subject:RawSpan{start:0,end:5},relation:1,object:b},
        TripletValue::Fact{subject:RawSpan{start:0,end:2},relation:2,object:b},
        TripletValue::Fact{subject:RawSpan{start:3,end:5},relation:1,object:b},
        TripletValue::Fact{subject:a,relation:1,object:b},
        TripletValue::Fact{subject:a,relation:2,object:b},
        TripletValue::Fact{subject:RawSpan{start:2,end:3},relation:1,object:b},
        TripletValue::Fact{subject:RawSpan{start:19,end:24},relation:1,object:b},
        TripletValue::Fact{subject:RawSpan{start:4,end:5},relation:1,object:b},
        TripletValue::Fact{subject:a,relation:2,object:RawSpan{start:13,end:19}},
        TripletValue::Fact{subject:a,relation:1,object:RawSpan{start:15,end:17}},
        TripletValue::Fact{subject:RawSpan{start:0,end:5},relation:3,object:b},
        TripletValue::Fact{subject:b,relation:1,object:a},
        TripletValue::Fact{subject:RawSpan{start:0,end:4},relation:1,object:b},
    ];
    let width=values.len();let mut pool=source_pool(&plan,&context,&values);
    let mut valid=vec![true;2*width];valid[2]=false;
    pool.valid=Tensor::from_data(TensorData::new(valid.clone(),[2,width]),&device);
    for source in ["sredfm","redfm","klue","webred","redocred"] {for ambiguous in [false,true] {
        let mut example=original.clone();let mut config=original_config.clone();
        example.record.source=source.into();example.output_schema=source.into();
        let foreign=if source=="redocred"{"webred:foreign"}else{"redocred:foreign"};
        config.ontology.labels=vec!["NO_RELATION".into(),format!("{source}:r"),format!("{source}:other"),foreign.into()];
        super::super::exp004_tests::refresh_schemas(&mut config);
        example.record.relations[0].label=config.ontology.labels[1].clone();
        example.record.relations[0].metadata=serde_json::json!({"candidate_label":config.ontology.labels[1]});
        let mut negative=example.record.relations[0].clone();
        negative.subject=1;negative.object=0;negative.label="NO_RELATION".into();
        example.record.relations.push(negative);
        let mut alias=example.record.entities[2].mentions[0].clone();alias.start=0;alias.end=4;alias.text="Alic".into();
        example.record.entities[2].mentions.push(alias);
        if ambiguous {
            let mut duplicate=example.record.entities[1].clone();duplicate.id=example.record.entities.len();
            example.record.entities.push(duplicate);
        }
        let truth=source_truth(&documents,std::slice::from_ref(&example),&config,2,&device).unwrap();
        let (known_false,real_entity_false)=source_false_masks(&pool,&truth[0]);
        let mask=known_false.to_data().try_to_vec_as::<bool>().unwrap();
        let real=real_entity_false.to_data().try_to_vec_as::<bool>().unwrap();
        for owner in 0..2 {for (index,value) in values.iter().enumerate() {
            let expected=match value {TripletValue::Empty=>false,
                TripletValue::Fact{subject,relation,object}=>super::super::head_targets::fact_target(
                    &example.record,&config,source,*relation,Some((subject.start,subject.end)),
                    Some((object.start,object.end)),None).value==Some(false)};
            assert_eq!(mask[owner*width+index],expected&&valid[owner*width+index],
                "{source} ambiguity={ambiguous}, owner={owner}, {value:?}");
            let exact=match value {TripletValue::Empty=>false,
                TripletValue::Fact{subject,object,..}=>{
                    use super::super::head_targets::{entity_identity,EntityIdentity};
                    matches!(entity_identity(&example.record,std::iter::once((subject.start,subject.end))),EntityIdentity::Known(_))
                        &&matches!(entity_identity(&example.record,std::iter::once((object.start,object.end))),EntityIdentity::Known(_))
                }};
            assert_eq!(real[owner*width+index],expected&&valid[owner*width+index]&&exact,
                "{source} ambiguity={ambiguous}, owner={owner}, real-entity {value:?}");
        }}
        if source!="redocred" {
            assert!(mask[width+1]&&mask[width+2]&&mask[width+3]&&mask[width+9]);
            for index in [0,4,6,7,8,10,11,13] {assert!(!mask[width+index],"{source} unknown or exact {index}");}
            // An explicit NO_RELATION record rates the reverse pair only where the source defines it.
            assert_eq!(mask[width+12],matches!(source,"klue"|"webred")&&!ambiguous,"{source} rated reverse pair");
        }
        let scores=Tensor::<2>::zeros([2,width],&device).require_grad();
        let loss=pool_score_loss(scores.clone(),pool.valid.clone(),&pool,&truth,1);
        assert!((host(loss.clone())[0] as f64-std::f64::consts::LN_2).abs()<1e-6,
            "false proposals retain one document's average loss regardless of their count");
        let adjoints=host(scores.grad(&loss.backward()).unwrap());
        let real_count=real.iter().filter(|&&known|known).count();
        let other_count=mask.iter().zip(&real).filter(|(known,exact)|**known&&!**exact).count();
        let groups=usize::from(real_count>0)+usize::from(other_count>0);
        let scale=|index:usize|if !mask[index] {0.0} else {
            0.5/(groups*if real[index]{real_count}else{other_count}) as f32
        };
        for owner in 0..2 {
            let expected_empty=-(1..width).map(|index|scale(owner*width+index)).sum::<f32>();
            assert!((adjoints[owner*width]-expected_empty).abs()<1e-6,"own EMPTY gradient");
            for index in 1..width {
                let expected=scale(owner*width+index);
                assert!((adjoints[owner*width+index]-expected).abs()<1e-6,
                    "{source} ambiguity={ambiguous}, owner={owner}, score={index}");
            }
        }
    }}
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn uploaded_source_truth_matches_native_judgements_and_partial_complement_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(20261015);
    let (mut example,mut config)=super::super::exp004_tests::example();
    example.record.source="webred".into();example.output_schema="webred".into();
    config.ontology.labels=vec!["NO_RELATION".into(),"webred:P1".into(),"webred:P2".into()];
    super::super::exp004_tests::refresh_schemas(&mut config);
    example.record.relations[0].label="webred:P1".into();
    example.record.relations[0].metadata=serde_json::json!({"candidate_label":"webred:P1"});
    let tokens=example.tokenized.len();let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]],tokens),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(64).with_slot_chunk(2).init(&device);
    let source=Tensor::<3>::full([1,tokens,4],0.2,&device).require_grad();
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{row:0,document:0,first_token:0,
        text:&example.record.text,token_offsets:&offsets}],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    let state=head.initial_state(&plan,0);
    let a=&example.record.entities[0].mentions[0];let b=&example.record.entities[1].mentions[0];
    let a=RawSpan{start:a.start,end:a.end};let b=RawSpan{start:b.start,end:b.end};
    let values=[TripletValue::Empty,
        TripletValue::Fact{subject:b,relation:1,object:a},
        TripletValue::Fact{subject:b,relation:2,object:a},
        TripletValue::Fact{subject:a,relation:1,object:b},
        TripletValue::Fact{subject:RawSpan{start:0,end:1},relation:1,object:b}];
    let mut pool=source_pool(&plan,&context,&values);
    pool.valid=Tensor::from_data(TensorData::new(vec![true,false,false,false,false,true,true,true,true,true],[2,5]),&device);
    pool.coordinates=pool.coordinates.mask_fill(pool.valid.clone().bool_not().unsqueeze_dim::<3>(2)
        .expand([2,5,5]),-1);
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let initial=source_truth(&documents,&[example.clone()],&config,2,&device).unwrap();
    assert!(source_false_masks(&pool,&initial[0]).0.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&known|!known));
    let mut rating=example.record.relations[0].clone();rating.subject=1;rating.object=0;rating.label="NO_RELATION".into();
    example.record.relations.push(rating);
    let round=head.round(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(3,4,&device),&domains,&state,None).unwrap();
    let rated=source_truth(&documents,&[example.clone()],&config,2,&device).unwrap();
    assert_eq!(source_false_masks(&pool,&rated[0]).0.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![false,false,false,false,false,false,true,false,false,false]);
    let unsupported_scores=Tensor::<2>::from_data(TensorData::new(
        vec![0.0f32,f32::NEG_INFINITY,f32::NEG_INFINITY,f32::NEG_INFINITY,f32::NEG_INFINITY,
            0.0,f32::NEG_INFINITY,0.0,0.0,0.0],[2,5]),&device);
    let score_valid=Tensor::<2,Bool>::from_data(TensorData::new(
        vec![true,false,false,false,false,true,false,true,true,true],[2,5]),&device);
    assert_eq!(host(pool_score_loss(unsupported_scores,score_valid,&pool,&rated,1)),vec![0.0],
        "historically retained tuples outside current circuit support never enter loss arithmetic");
    let mut events=partial_negative_events(&context,&documents,&rated,&[vec![0]],&[1],2,1);
    // Unretained impossible coordinates must never reach an event evaluator.
    // This row is deliberately outside every source/byte address domain.
    events.owners=Tensor::cat(vec![events.owners,Tensor::<1,Int>::ones([1],&device)],0);
    events.values=Tensor::cat(vec![events.values,tuple_table(&[[usize::MAX/4,usize::MAX/4+1,0,1,1]],&device)],0);
    events.weights=Tensor::cat(vec![events.weights,Tensor::full([1],99.0,&device)],0);
    events.group_count+=1;
    let actual_loss=partial_negative_tuple_loss(&round,&pool,&events);
    let actual=host(actual_loss.clone())[0];
    let actual_gradient=actual_loss.backward();
    let actual_source=host(source.grad(&actual_gradient).expect("selected source gradient"));
    let actual_relation=host(head.joint_circuit.relation_projection.weight.val().grad(&actual_gradient).expect("selected relation gradient"));
    // Rebuild an independent attached graph for the mathematical alias-union
    // oracle; a second backward must not reuse the consumed round tape.
    let reference_source=source.clone().detach().require_grad();
    let reference_context=SourcePointerContext::new(&plan,reference_source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],head.pointer_head.none.val()).unwrap();
    let reference_cache=head.prepare(reference_source.clone(),reference_source.clone(),&layout);
    let reference_round=head.round(&plan,&plan.tensors(&device),&reference_cache,&reference_context,&relation_vectors(3,4,&device),&domains,&state,None).unwrap();
    let mut reference=RawEvents::default();
    reference.push(1,&raw_alternatives(&reference_context,(b.start,b.end),(a.start,a.end),1),false);
    let expected_loss=tuple_complement_nll(reference_round.raw_event_nll(&reference.tensors(&device),&reference.bytes))*ROUND_WEIGHT;
    let expected=host(expected_loss.clone())[0];
    assert!(actual.is_finite()&&actual>0.0);assert!((actual-expected).abs()<5e-5*expected+1e-7);
    let expected_gradient=expected_loss.backward();
    for (name,actual,expected) in [
        ("source",actual_source,host(reference_source.grad(&expected_gradient).expect("oracle source gradient"))),
        ("relation",actual_relation,host(head.joint_circuit.relation_projection.weight.val().grad(&expected_gradient).expect("oracle relation gradient"))),
    ] {
        assert!(actual.iter().all(|value|value.is_finite()),"{name} finite");
        assert!(expected.iter().any(|value|value.abs()>1e-10),"{name} participating");
        for (&a,&e) in actual.iter().zip(&expected) {
            assert!((a-e).abs()<5e-4*(1.0+e.abs()),"{name}: {a} != {e}");
        }
    }
    let matched=partial_negative_events(&context,&documents,&rated,&[vec![1]],&[1],2,1);
    let empty_loss=partial_negative_tuple_loss(&round,&pool,&matched);
    assert!(!empty_loss.is_tracked(),"empty selection builds no zero-contribution graph");
    assert_eq!(host(empty_loss),vec![0.0]);
    for source in ["webred","redocred","klue","redfm","sredfm"] {
        for ambiguous in [false,true] {
            let mut current=example.clone();current.record.source=source.into();
            if ambiguous {
                let mut duplicate=current.record.entities[0].clone();duplicate.id=current.record.entities.len();
                current.record.entities.push(duplicate);
            }
            let truth=source_truth(&documents,&[current.clone()],&config,2,&device).unwrap();
            let mask=source_false_masks(&pool,&truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap();
            for (index,value) in values.iter().enumerate() {
                let expected=match value { TripletValue::Empty=>false,
                    TripletValue::Fact{subject,relation,object}=>super::super::head_targets::fact_target(
                        &current.record,&config,"webred",*relation,Some((subject.start,subject.end)),
                        Some((object.start,object.end)),None).value==Some(false) };
                assert_eq!(mask[5+index],expected,"{source} ambiguity={ambiguous}, {value:?}");
            }
        }
    }
    let mut negative_only=example.clone();negative_only.record.relations.retain(|relation|relation.label=="NO_RELATION");
    let truth=source_truth(&documents,&[negative_only],&config,2,&device).unwrap();
    assert!(source_false_masks(&pool,&truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap()[6]);
    let mut multilabel=example.clone();let mut co_label=multilabel.record.relations[0].clone();
    co_label.label="webred:P2".into();co_label.metadata=serde_json::json!({"candidate_label":"webred:P2"});
    multilabel.record.relations.push(co_label);
    let truth=source_truth(&documents,&[multilabel],&config,2,&device).unwrap();
    assert!(!source_false_masks(&pool,&truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap()[8],
        "another gold fact or co-label is never a source-false alternative");
    let mut all_unknown=example;all_unknown.record.relations.clear();
    let truth=source_truth(&documents,&[all_unknown],&config,2,&device).unwrap();
    assert!(source_false_masks(&pool,&truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap().iter().all(|&known|!known));
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn audited_webred_negative_only_predicate_supervises_tuple_and_scorer_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let (original, mut config) = super::super::exp004_tests::example();
    config.ontology = OntologyConfig::from_native_labels(
        ["NO_RELATION", "webred:P1198", "webred:P3000"].into_iter().map(str::to_owned).collect()).unwrap();
    (config.output_schemas, config.default_output_schema) = crate::schema_domain::schemas_for_ontology(&config.ontology).unwrap();
    let negative_label = crate::schema_domain::native_label_index(&config, "webred", "webred:P1198").unwrap();
    let other_label = crate::schema_domain::native_label_index(&config, "webred", "webred:P3000").unwrap();
    let mut record = original.record;
    record.source = "webred".into();
    record.relations[0].label = "NO_RELATION".into();
    record.relations[0].metadata = serde_json::json!({"candidate_label":"webred:P1198","num_pos_raters":0,"num_raters":2});
    let (_, tokenizer) = TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let labels = crate::schema_domain::native_label_indices(&config.ontology).unwrap();
    let example = crate::train::production_data::prepare_example(record.clone(), &tokenizer, &labels, 4096).unwrap().unwrap();
    assert_eq!(example.record, record);
    assert!(example.gold.iter().all(|gold|gold.label == config.no_relation_label()));
    assert!(source_has_known_targets(&example));
    assert_eq!(record.relation_judgement(0, 1, "webred:P1198"), Some(false));
    assert_eq!(record.relation_judgement(0, 1, "webred:P3000"), None);
    assert_eq!(record.relation_judgement(1, 0, "webred:P1198"), None);

    let tokens = example.tokenized.len();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]], tokens), &device);
    let plan = SlotPlan::queries(&layout.host, &[vec![2]]).unwrap();
    let head = TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(64).with_slot_chunk(2).init(&device);
    let source = Tensor::<3>::full([1, tokens, 4], 0.2, &device).require_grad();
    let offsets = example.tokenized.tokens().iter().map(|token|(token.raw.start(), token.raw.end())).collect::<Vec<_>>();
    let context = SourcePointerContext::new(&plan, source.clone(), &[SourcePointerDocument {
        row:0, document:0, first_token:0, text:&example.record.text, token_offsets:&offsets,
    }], head.pointer_head.none.val()).unwrap();
    let documents = [Document { example:0, row:0, document:0, first_token:0, queries:0..2 }];
    let gold = gold_triplets(&example, &config, &context, &documents[0]).unwrap();
    assert!(gold.is_empty(), "a rated-negative predicate never becomes a positive fact");
    let events = assigned_events(&documents, &[gold], &[vec![]], std::slice::from_ref(&example), 2, config.no_relation_label());
    assert_eq!(events.positive.group_count, 0);
    assert_eq!(events.empty_counts, vec![0]);
    assert!(events.with_empty.is_none(), "partial negative annotation does not force spare owners to EMPTY");
    let truth = source_truth(&documents, std::slice::from_ref(&example), &config, 2, &device).unwrap();
    assert_eq!(truth[0].positive.dims()[0], 0);
    assert_eq!(truth[0].negative_values.len(), 1);
    assert_eq!(truth[0].negative_values[0][4], negative_label);
    assert!(!truth[0].exhaustive);
    let a = &example.record.entities[0].mentions[0]; let b = &example.record.entities[1].mentions[0];
    let a = RawSpan { start:a.start, end:a.end }; let b = RawSpan { start:b.start, end:b.end };
    let pool = source_pool(&plan, &context, &[
        TripletValue::Empty,
        TripletValue::Fact { subject:a, relation:negative_label, object:b },
        TripletValue::Fact { subject:a, relation:other_label, object:b },
        TripletValue::Fact { subject:b, relation:negative_label, object:a },
    ]);
    assert_eq!(source_false_masks(&pool, &truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![false, true, false, false, false, true, false, false]);
    let scores = Tensor::<2>::zeros([2, 4], &device).require_grad();
    let scorer_loss = pool_score_loss(scores.clone(), pool.valid.clone(), &pool, &truth, 1);
    assert!((host(scorer_loss.clone())[0] as f64 - std::f64::consts::LN_2).abs() < 1e-6);
    let gradients = scorer_loss.backward();
    let adjoints = host(scores.grad(&gradients).unwrap());
    for owner in 0..2 {
        assert!(adjoints[owner * 4] < 0.0 && adjoints[owner * 4 + 1] > 0.0);
        assert_eq!(&adjoints[owner * 4 + 2..owner * 4 + 4], &[0.0, 0.0]);
    }
    let negatives = partial_negative_events(&context, &documents, &truth, &[vec![]], &[1], 2, 1);
    assert_eq!(negatives.group_count, 2, "each unmatched owner retains only the rated false tuple");
    let domains = crate::schema_domain::relation_domains(&config, &plan, &[(0, 0, "webred")], &device).unwrap();
    let cache = head.prepare(source.clone(), source, &layout);
    let state = head.initial_state(&plan, config.no_relation_label());
    let round = head.round(&plan, &plan.tensors(&device), &cache, &context,
        &relation_vectors(config.ontology.labels.len(), 4, &device), &domains, &state, None).unwrap();
    let tuple_loss = partial_negative_tuple_loss(&round, &pool, &negatives);
    let value = host(tuple_loss)[0];
    assert!(value.is_finite() && value > 0.0, "retained rated-only predicates must contribute their tuple complement loss");
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn checked_training_negatives_penalize_only_the_exact_assertion_gpu() {
    use super::super::checked_training_negatives::{CheckedTrainingNegatives, tests as checked};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let (mut example, config) = checked::partial_example();
    let original = example.record.clone();
    let label = crate::schema_domain::native_label_index(&config, "redfm", "redfm:instance of").unwrap();
    let positive_label = crate::schema_domain::native_label_index(&config, "redfm", "redfm:country").unwrap();
    let fixture = checked::file(&checked::body(&example));
    let mut input = CheckedTrainingNegatives::load(&fixture.0, &config).unwrap();
    let tokens = example.tokenized.len();
    let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]], tokens), &device);
    let plan = SlotPlan::queries(&layout.host, &[vec![2]]).unwrap();
    let head = TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(64).with_slot_chunk(2).init(&device);
    let source = Tensor::<3>::full([1, tokens, 4], 0.2, &device).require_grad();
    let offsets = example.tokenized.tokens().iter().map(|token|(token.raw.start(), token.raw.end())).collect::<Vec<_>>();
    let context = SourcePointerContext::new(&plan, source.clone(), &[SourcePointerDocument {
        row:0, document:0, first_token:0, text:&original.text, token_offsets:&offsets,
    }], head.pointer_head.none.val()).unwrap();
    let documents = [Document { example:0, row:0, document:0, first_token:0, queries:0..2 }];
    let a = RawSpan { start:1, end:4 }; let b = RawSpan { start:14, end:18 };
    let pool = source_pool(&plan, &context, &[
        TripletValue::Empty,
        TripletValue::Fact { subject:a, relation:positive_label, object:b },
        TripletValue::Fact { subject:a, relation:label, object:b },
        TripletValue::Fact { subject:b, relation:label, object:a },
    ]);
    let before = source_truth(&documents, std::slice::from_ref(&example), &config, 2, &device).unwrap();
    assert_eq!(source_false_masks(&pool, &before[0]).0.to_data().try_to_vec_as::<bool>().unwrap(), vec![false;8]);
    input.attach(&mut example, &config).unwrap();
    assert_eq!(example.record, original);
    let after = source_truth(&documents, std::slice::from_ref(&example), &config, 2, &device).unwrap();
    assert_eq!(source_false_masks(&pool, &after[0]).0.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![false,false,true,false,false,false,true,false]);
    let scores = Tensor::<2>::zeros([2,4], &device).require_grad();
    let loss = pool_score_loss(scores.clone(), pool.valid.clone(), &pool, &after, 1);
    let gradients = loss.backward();
    let adjoints = host(scores.grad(&gradients).unwrap());
    for owner in 0..2 {
        assert!(adjoints[owner*4] < 0.0 && adjoints[owner*4+2] > 0.0);
        assert_eq!(adjoints[owner*4+1], 0.0);
        assert_eq!(adjoints[owner*4+3], 0.0);
    }
    let negatives = partial_negative_events(&context, &documents, &after, &[vec![0]], &[1], 2, 1);
    assert_eq!(negatives.group_count, 1);
    let domains = crate::schema_domain::relation_domains(&config, &plan, &[(0,0,"redfm")], &device).unwrap();
    let cache = head.prepare(source.clone(), source, &layout);
    let state = head.initial_state(&plan, config.no_relation_label());
    let round = head.round(&plan, &plan.tensors(&device), &cache, &context,
        &relation_vectors(config.ontology.labels.len(),4,&device), &domains, &state, None).unwrap();
    let tuple_loss = host(partial_negative_tuple_loss(&round, &pool, &negatives))[0];
    assert!(tuple_loss.is_finite() && tuple_loss > 0.0);
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA terminal auxiliary gradient isolation; requires DRE_TEST_GPU=1"]
fn actual_terminal_duplicate_loss_detaches_the_complete_base_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5027);
    let (mut example,config)=rollout_fixture();let model=tiny_model(&config,&device);
    let mut alias=example.record.entities[0].mentions[0].clone();alias.start=0;alias.end=5;alias.text="Alice".into();
    example.record.entities[0].mentions.push(alias);
    let mut second=example.record.relations[0].clone();second.object=2;example.record.relations.push(second);
    let tokens=example.tokenized.len();let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]],tokens),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=Tensor::<3>::full([1,tokens,4],0.2,&device).require_grad();
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{row:0,document:0,first_token:0,
        text:&example.record.text,token_offsets:&offsets}],model.denoiser.pointer_head.none.val()).unwrap();
    let cache=model.denoiser.prepare(source.clone(),source.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let state=model.denoiser.initial_state(&plan,0);
    let round=model.denoiser.round(&plan,&plan.tensors(&device),&cache,&context,&relation_vectors(2,4,&device),&domains,&state,None).unwrap();
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let targets=[gold_triplets(&example,&config,&context,&documents[0]).unwrap()];
    let inventory=source_auxiliary_inventory(&[example],&config,&documents,&context,&targets,&[vec![0,1]]).unwrap();
    let (_,duplicate,counts,positive)=terminal_auxiliaries(&model,&context,&round,&inventory,1);
    assert!(positive[0]>0&&positive[0]<counts[0],"source facts retain both duplicate and safe distinct-fact labels");
    assert!(counts[0]>0);
    let gradients=duplicate.backward();assert!(source.grad(&gradients).is_none());
    let gradients=GradientsParams::from_grads(gradients,&model);
    struct NoGradient<'a>(&'a GradientsParams);
    impl ModuleVisitor for NoGradient<'_>{
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){assert!(self.0.get::<D>(param.id).is_none());}
    }
    model.denoiser.visit(&mut NoGradient(&gradients));
    struct DetectorGradient<'a>{gradients:&'a GradientsParams,nonzero:bool}
    impl ModuleVisitor for DetectorGradient<'_>{
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
            if let Some(gradient)=self.gradients.get::<D>(param.id){
                let values=host(gradient);assert!(values.iter().all(|value|value.is_finite()));
                self.nonzero|=values.iter().any(|value|value.abs()>1e-9);
            }
        }
    }
    let mut observed=DetectorGradient{gradients:&gradients,nonzero:false};
    model.duplicate_fact_detector.visit(&mut observed);assert!(observed.nonzero);
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA matching oracle; requires DRE_TEST_GPU=1"]
fn coupled_primary_matching_host_cache_equals_direct_scorer_and_circuit_objective_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let fixture = document_loss_fixture(&device, &[vec![3]], true);
    let gold = vec![vec![
        GoldTriplet { label: 1, alternatives: vec![alternative([1,0,0,1,1], [0,1,0,1])], evidence: vec![] },
        GoldTriplet { label: 1, alternatives: vec![
            alternative([1,1,1,0,0], [0,1,0,1]), alternative([1,1,1,0,0], [0,1,0,1]),
        ], evidence: vec![] },
    ]];
    let mut events=RawEvents::default();
    for target in &gold[0]{for owner in 0..3{events.push(owner,&target.alternatives,false);}}
    let mut empty = RawEvents::default();
    for query in 0..3 { empty.push(query, &[alternative([0;5], [0;4])], true); }
    let read = |events: &RawEvents, raw| {
        let events_tensor = events.tensors(&device);
        host(if raw { fixture.round.raw_event_root_log_ratios(&events_tensor, &events.bytes) }
            else { fixture.round.token_event_root_log_ratios(&events_tensor) })
            .chunks_exact(2).map(|row| row.iter().map(|&value| value as f64).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let raw = read(&events, true);
    let token = read(&events, false);
    let values = vec![0.9f32, -1.7, 0.3, -0.4, 0.8, 1.2, -0.7, 0.2, 2.1, -1.4, 0.6, 1.7, 4.0, -2.0];
    let scores = Tensor::<1>::from_data(TensorData::new(values.clone(), [values.len()]), &device);
    let mut supervision = ScorerExamples { records: vec![], documents: vec![ScorerDocument {
        positive: vec![vec![vec![3, 4], vec![5, 6], vec![7, 8]],
            vec![vec![9], vec![10], vec![11]]],
        empty: vec![0, 1, 2], exhaustive: true,
    }] };
    let positive = supervision.documents[0].positive.iter().map(|target| target.iter().map(|indices|
        host_log_union(indices.iter().map(|&index| f64::from(values[index])))
            - (indices.len() as f64).ln()).collect()).collect();
    let mut data = MatchingDocument {
        posterior: host(fixture.round.prepared().root_log_posterior()).into_iter().map(f64::from).collect(),
        raw: raw.chunks_exact(3).map(<[_]>::to_vec).collect(),
        token: token.chunks_exact(3).map(<[_]>::to_vec).collect(),
        raw_empty: read(&empty, true), token_empty: read(&empty, false),
        positive, empty: values[..3].iter().copied().map(f64::from).collect(), exhaustive: true,
    };
    let (mut example, _) = super::super::exp004_tests::example();
    let logical_documents = 2;
    let scorer_weight = 0.1;
    for source in ["redocred", "webred"] {
        example.record.source = source.into();
        data.exhaustive = source == "redocred";
        supervision.documents[0].exhaustive = data.exhaustive;
        for known_false in [false, true] {
            // Detached matching intentionally omits this assignment-independent
            // constant. Account for it explicitly, not by inventing new labels.
            let negative = if known_false {
                (reference_softplus(f64::from(values[12] - values[0]))
                    + reference_softplus(f64::from(values[13] - values[2]))) / 2.0
            } else { 0.0 };
            let pool_scores = Tensor::<2>::from_data(TensorData::new(
                vec![values[0], values[12], values[1], 0.0, values[2], values[13]], [3,2]), &device);
            let false_mask = Tensor::<2, Bool>::from_data(TensorData::new(
                vec![false,known_false,false,false,false,known_false], [3,2]), &device);
            for first in 0..3 { for second in 0..3 {
                if first == second { continue; }
                let assignment = vec![vec![first, second]];
                let targets = assigned_events(&fixture.documents, &gold, &assignment, &[example.clone()], 3, 0);
                for pointer_weight in [0.4, 1.0] { for empty_weight in [0.0, 0.7] {
                    let direct = document_event_loss(&fixture.round, &targets, &fixture.documents,
                        logical_documents, pointer_weight, empty_weight)
                        + (candidate_score_loss(scores.clone(), &supervision, &assignment, logical_documents)
                            + false_score_loss(pool_scores.clone(), false_mask.clone(), false_mask.clone()) / logical_documents as f64) * scorer_weight;
                    let direct = f64::from(host(direct.inner())[0]);
                    let cached = (data.objective(&assignment[0], pointer_weight, empty_weight, scorer_weight / ROUND_WEIGHT)
                        * ROUND_WEIGHT + negative * scorer_weight) / logical_documents as f64;
                    assert!((direct - cached).abs() < 3e-5 * (1.0 + direct.abs()),
                        "source={source}, negative={known_false}, assignment={:?}, pointer={pointer_weight}, empty={empty_weight}: {direct} != {cached}",
                        assignment[0]);
                }}
            }}
        }
    }
}

#[test]
fn primary_assignment_refinement_improves_moves_swaps_and_rejects_nonfinite_cpu() {
    let costs = vec![vec![0.0, 0.1, 0.2], vec![0.1, 0.0, 0.2]];
    let objective = |assignment: &[usize]| match assignment {
        [0, 1] => 4.0, [1, 0] => 2.0, [1, 2] => 0.0, [2, 1] => f64::NAN, _ => 5.0,
    };
    assert_eq!(improve_assignment(&costs, vec![0, 1], objective), vec![1, 2]);
    let data = |positive, empty| MatchingDocument {
        posterior: vec![0.0], raw: vec![vec![vec![0.0]; 2]], token: vec![vec![vec![0.0]; 2]],
        raw_empty: vec![vec![0.0]; 2], token_empty: vec![vec![0.0]; 2],
        positive: vec![positive], empty, exhaustive: true,
    };
    let first = data(vec![0.0, 0.0], vec![8.0, -8.0]);
    assert_eq!(improve_assignment(&[vec![0.0, 0.1]], vec![0],
        |assignment| first.objective(assignment, 1.0, 1.0, 1.0)), vec![1],
        "gold must beat its own EMPTY, not an absolute zero or a spare-slot score");
    let changed = data(vec![30.0, -30.0], vec![8.0, -8.0]);
    assert_eq!(improve_assignment(&[vec![0.0, 0.1]], vec![1],
        |assignment| changed.objective(assignment, 1.0, 1.0, 1.0)), vec![0],
        "shared scorer scores affect matching, not only supervised reporting");
    let shifted = data(vec![35.0, -43.0], vec![13.0, -21.0]);
    for query in 0..2 {
        assert!((changed.objective(&[query], 1.0, 1.0, 1.0)
            - shifted.objective(&[query], 1.0, 1.0, 1.0)).abs() < 1e-12,
            "detached matching must share the scorer's per-owner shift symmetry");
    }
    assert_eq!(improve_assignment(&[vec![0.0, 0.1]], vec![1],
        |assignment| shifted.objective(assignment, 1.0, 1.0, 1.0)), vec![0]);
}

#[test]
fn positive_alias_pool_preserves_relative_loss_and_differentiates_all_aliases_cpu() {
    let device = Device::ndarray().autodiff();
    let values = [-0.4f32, 0.8, 1.3];
    let mut observed = Vec::new();
    for aliases in [vec![0, 1], vec![0, 1, 0, 1]] {
        let scores = Tensor::<1>::from_data(TensorData::new(values.to_vec(), [3]), &device).require_grad();
        let pooled = f64::from(host(pooled_score(&scores, &aliases).inner())[0]);
        let expected = ((f64::from(values[0]).exp() + f64::from(values[1]).exp()) / 2.0).ln();
        assert!((pooled - expected).abs() < 1e-6);
        let examples = ScorerExamples { records: vec![], documents: vec![ScorerDocument {
            positive: vec![vec![aliases]], empty: vec![2], exhaustive: false,
        }] };
        let loss = candidate_score_loss(scores.clone(), &examples, &[vec![0]], 1);
        let value = host(loss.clone().inner())[0];
        assert!((f64::from(value) - reference_softplus(f64::from(values[2]) - expected)).abs() < 2e-6);
        let gradients = host(scores.grad(&loss.backward()).unwrap());
        assert!(gradients[..2].iter().all(|value| *value < 0.0), "every alias learns above EMPTY");
        assert!(gradients[2] > 0.0);
        assert!((gradients.iter().sum::<f32>()).abs() < 2e-6);
        assert!((f64::from(gradients[1] / gradients[0]) - 1.2f64.exp()).abs() < 2e-5);
        observed.push((value, gradients));
    }
    assert!((observed[0].0 - observed[1].0).abs() < 1e-6);
    for (&single, &duplicated) in observed[0].1.iter().zip(&observed[1].1) {
        assert!((single - duplicated).abs() < 1e-6);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "Controlled CUDA smoke; requires DRE_TEST_GPU=1"]
fn gpu_sampled_pool_real_rollout_and_extraction() {
    use burn::optim::SgdConfig;
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let plain = dre_core::gpu_device();
    let device = plain.clone().autodiff();
    device.seed(5183);
    let relative_scores=Tensor::<2>::from_data(TensorData::new(
        vec![-40.0f32,-20.0,100.0,8.0,7.0,f32::NEG_INFINITY],[2,3]),&device).require_grad();
    let known_false=Tensor::<2,Bool>::from_data(TensorData::new(
        vec![false,true,false,false,true,false],[2,3]),&device);
    let relative_loss=false_score_loss(relative_scores.clone(),known_false.clone(),known_false);
    let relative_gradients=host(relative_scores.grad(&relative_loss.backward()).unwrap());
    assert!(relative_gradients[1]>0.49 && relative_gradients[0]< -0.49,
        "known false must compete with its own EMPTY even when both energies are negative");
    assert_eq!(relative_gradients[2],0.0,"unknown finite alternatives are never false");
    assert_eq!(relative_gradients[5],0.0,"invalid padded candidates remain graph-safe");
    let (example, config) = rollout_fixture();
    assert!(!config.train.freeze_encoder);
    // Production CUDA attention requires head_dim=64; keep one supported head
    // and a short real source rather than weakening the kernel contract.
    let mut model = tiny_model_with_width(&config, &device, 64);
    // Exercise the trained-scorer regime: a zero fresh output scalar would block
    // tuple-input gradients on its first update even though the scalar learns.
    model.denoiser.scoring_output.weight = model.denoiser.scoring_output.weight.clone()
        .map(|value| Tensor::full(value.dims(), 0.2, &device).require_grad());
    // A trained nonzero projection must traverse attached local means back into
    // the round-local source leaf, not just learn its own fresh zero weight.
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.01,&device).require_grad());
    // Bound only this explicit rollout plan. The saved production update checks
    // native outer packing; extraction below still uses the native query policy.
    let slots = 4;
    let physical = PlannedMicrobatch { placement: vec![vec![0]], tokens: example.tokenized.len(),
        slots_per_row: slots, oversized_document: false };
    let (tokenizer, _) = dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let pad = tokenizer.special_id("<pad>").unwrap();
    // CUDA TensorData can defer its device read until first access. Copy now,
    // before SGD can update/reuse that device storage, to own a stable snapshot.
    let before = model.denoiser.scoring_output.weight.val().inner().to_data()
        .as_slice::<f32>().unwrap().to_vec();
    let examples = [example.clone()];
    let (ids, layout, tokens) = physical_input_data(&examples, &physical, pad, true, &device);
    let input = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, physical.tokens]), &device);
    let encoded = model.encode(&input, &layout);
    let relations=model.encode_relations(&tokenizer,&config.ontology.relations,&device).unwrap();
    let plan = SlotPlan::queries(&layout.host, &[vec![slots]]).unwrap();
    let mut result = rollout(&model, &config, &examples, &physical, 0, 5183, 0,
        layout, plan, encoded, relations, tokens, GradientLifecycle::Streaming).unwrap();
    let total = host(result.total.inner())[0];
    assert!(total.is_finite() && total > 0.0);
    let metrics = host(result.joint_round_metrics.inner());
    assert_eq!(metrics.len(), ROUNDS * JOINT_METRIC_WIDTH);
    for (index, round) in metrics.chunks_exact(JOINT_METRIC_WIDTH).enumerate() {
        assert!(round.iter().all(|value|value.is_finite()));
        assert_eq!(round[3], (slots * dre_relations::triplet_head::TRIPLET_DRAWS) as f32);
        assert!(round[0] > 0.0, "circuit supervision remains active every round");
        if index + 1 == ROUNDS {
            assert!(round[5] > 0.0, "final own-EMPTY-relative scorer loss is active");
        } else {
            assert_eq!(round[5], 0.0, "no intermediate scorer loss");
        }
    }
    for adjoint in result.source_adjoints.take().expect("freeze=false source adjoints") {
        let values = host(adjoint);
        assert!(values.iter().all(|value|value.is_finite()));
        assert!(values.iter().any(|value|value.abs()>1e-9));
    }
    let gradients = result.gradients.take().expect("actual ten-round production backward");
    for (name, gradient) in [
        ("scoring_output", gradients.get::<2>(model.denoiser.scoring_output.weight.id)),
        ("tuple_input", gradients.get::<2>(model.denoiser.tuple_input.weight.id)),
        ("tuple_hidden", gradients.get::<2>(model.denoiser.tuple_hidden.weight.id)),
        ("pair_context_input", gradients.get::<2>(model.denoiser.pair_context_input.weight.id)),
        ("relation_head", gradients.get::<2>(model.denoiser.relation_head.weight.id)),
        ("relation_projection", gradients.get::<2>(model.denoiser.joint_circuit.relation_projection.weight.id)),
        ("relation_definition_projection", gradients.get::<2>(model.relation_definition_projection.weight.id)),
        ("definition_encoder", gradients.get::<2>(model.encoder.embedding.table.weight.id)),
    ] {
        let values = host(gradient.unwrap_or_else(||panic!("{name} gradient")));
        assert!(values.iter().all(|value|value.is_finite()), "{name} gradient must be finite");
        assert!(values.iter().any(|value|value.abs()>1e-9), "{name} must train");
    }
    struct GradientSummary<'a> { gradients: &'a GradientsParams, values: Vec<Tensor<1>> }
    impl ModuleVisitor for GradientSummary<'_> {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if let Some(value) = self.gradients.get::<D>(parameter.id) {
                let elements = value.dims().iter().product::<usize>();
                self.values.push(value.clone().is_finite().int().sum().equal_elem(elements as i64).float());
                self.values.push(value.abs().sum());
            }
        }
    }
    let mut summary = GradientSummary { gradients: &gradients, values: Vec::new() };
    model.visit(&mut summary);
    assert!(!summary.values.is_empty());
    for pair in host(Tensor::cat(summary.values,0)).chunks_exact(2) {
        assert_eq!(pair[0],1.0,"every actual parameter adjoint must be finite");
        assert!(pair[1].is_finite());
    }
    let mut encoder_summary = GradientSummary { gradients: &gradients, values: Vec::new() };
    model.encoder.visit(&mut encoder_summary);
    assert!(!encoder_summary.values.is_empty(),"freeze=false must train the real encoder");
    assert!(host(Tensor::cat(encoder_summary.values,0)).chunks_exact(2).any(|pair|pair[1]>1e-9));
    model = SgdConfig::new().init().step(1e-3, model, gradients);
    let after = model.denoiser.scoring_output.weight.val().inner().to_data()
        .as_slice::<f32>().unwrap().to_vec();
    assert_ne!(after, before, "the real SGD step must update the scorer weight");
    let mut extractor = crate::extract::Extractor::new(config.clone(), model.valid(), tokenizer, plain).unwrap();
    extractor.record_round_readouts = true;
    let entities = example.record.entities.iter().enumerate().map(|(index,entity)|crate::extract::EntityMentions {
        id:format!("e{index}"), mentions:entity.mentions.iter().map(|mention|crate::extract::SpanInput {
            start_byte:mention.start,end_byte:mention.end }).collect(),
    }).collect::<Vec<_>>();
    let extraction = extractor.extract(&example.record.id, example.record.text.as_bytes(), &entities).unwrap();
    assert_eq!(extraction.slot_steps.len(), triplet_slot_count(&example));
    assert_eq!(extraction.refinement.rounds.len(), ROUNDS);
    assert_eq!(extraction.round_readouts.len(), 1);
    assert_eq!(extraction.round_readouts[0].round, ROUNDS);
    assert!(extraction.step_checks.iter().all(|check|check.source_unchanged && check.input_ids_unchanged));
    crate::extract::verify_grounding(&extraction.output, &dre_text::SourceText::new(&example.record.text)).unwrap();
    assert!(extraction.slots.iter().all(|slot|slot.raw_score.is_finite() && (0.0..=1.0).contains(&slot.raw_score)));
    // An empty supplied inventory is a real EMPTY-only domain, not a request to
    // fabricate a positive proposal so a smoke assertion can pass.
    let empty = extractor.extract(&example.record.id, example.record.text.as_bytes(), &[]).unwrap();
    assert!(empty.output.relations.is_empty() && empty.output.entities.is_empty());
    // Exercise learned-link/duplicate preparation, not only supplied identities.
    extractor.capture_diagnostics=true;
    let proposed=extractor.extract_mode(&example.record.id,example.record.text.as_bytes(),None,
        crate::extract::ExtractionMode::ProposedEntities).unwrap();
    crate::extract::verify_grounding(&proposed.output,&dre_text::SourceText::new(&example.record.text)).unwrap();
    let diagnostics=proposed.diagnostics.expect("learned final diagnostics");
    assert!(diagnostics.same_entity_links.iter().chain(&diagnostics.duplicate_links)
        .all(|&(_,_,p)|p.is_finite()&&(0.0..=1.0).contains(&p)));
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA regression; requires DRE_TEST_GPU=1"]
fn semantic_definition_encoder_dynamic_inventory_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5393);
    let (_,config)=rollout_fixture();let model=tiny_model_with_width(&config,&device,64);
    assert!(model.relation_definition_projection.bias.is_none());
    assert_eq!(host(model.relation_definition_projection.weight.val().inner()),
        (0..64*64).map(|index|if index/64==index%64 {1.0}else{0.0}).collect::<Vec<f32>>());
    assert_eq!(model.parameter_inventory().relation_definition_projection,64*64);
    assert_eq!(model.parameter_inventory().total,model.num_params());
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let mut definitions=config.ontology.relations.clone();
    definitions.push(crate::ontology::RelationDefinition::new("unseen:headquarters".into(),
        "Headquarters location".into(),"The subject organization has its headquarters in the object location.".into()));
    let mut alias=definitions[1].clone();alias.id="another-native-alias".into();definitions.push(alias);
    let vectors=model.encode_relations(&tokenizer,&definitions,&device).unwrap();
    assert_eq!(vectors.dims(),[4,64]);
    let values=host(vectors.clone().inner());
    for row in values.chunks_exact(64){
        assert!(row.iter().all(|value|value.is_finite()));
        let rms=(row.iter().map(|value|value*value).sum::<f32>()/64.0).sqrt();
        assert!((rms-0.02).abs()<1e-5,"definition RMS {rms}");
    }
    for (&left,&right) in values[64..128].iter().zip(&values[192..256]){
        assert!((left-right).abs()<1e-6,"IDs do not enter definition text");
    }
    let order=[2usize,0,3,1];
    let permuted=order.map(|index|definitions[index].clone());
    let reordered=host(model.encode_relations(&tokenizer,&permuted,&device).unwrap().inner());
    for (row,&original) in order.iter().enumerate(){
        for (&a,&b) in reordered[row*64..(row+1)*64].iter().zip(&values[original*64..(original+1)*64]){
            assert!((a-b).abs()<1e-6,"definition encoding is permutation equivariant");
        }
    }
    let smaller=model.encode_relations(&tokenizer,&definitions[..2],&device).unwrap();
    assert_eq!(smaller.dims(),[2,64],"same weights accept a different runtime R");
    for (&a,&b) in host(smaller.inner()).iter().zip(&values[..128]){
        assert!((a-b).abs()<1e-6,"unrelated definitions do not change existing vectors");
    }
    let alone=host(model.encode_relations(&tokenizer,&definitions[1..2],&device).unwrap().inner());
    for (&a,&b) in alone.iter().zip(&values[64..128]){
        assert!((a-b).abs()<1e-6,"packed neighbors do not enter a definition's encoding");
    }
    let coefficients=Tensor::<2>::from_data(TensorData::new((0..256)
        .map(|index|((index+1) as f32*0.13).cos()).collect::<Vec<_>>(),[4,64]),&device);
    let gradients=(vectors*coefficients).sum().backward();
    for (name,gradient) in [
        ("definition encoder",model.encoder.embedding.table.weight.val().grad(&gradients)),
        ("relation definition projection",model.relation_definition_projection.weight.val().grad(&gradients)),
    ]{
        let gradient=host(gradient.unwrap_or_else(||panic!("{name} receives definition-only gradients")));
        assert!(gradient.iter().all(|value|value.is_finite()),"{name} gradient is finite");
        assert!(gradient.iter().any(|value|value.abs()>1e-9),"{name} gradient is nonzero");
    }
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA production rollout regression; requires DRE_TEST_GPU=1"]
fn semantic_streamed_pair_context_and_definition_adjoints_real_production_rollout_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5399);
    let (example,base_config)=rollout_fixture();let mut model=tiny_model_with_width(&base_config,&device,64);
    model.denoiser.scoring_output.weight=model.denoiser.scoring_output.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.2,&device).require_grad());
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.01,&device).require_grad());
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let pad=tokenizer.special_id("<pad>").unwrap();let examples=[example];
    let physical=PlannedMicrobatch{placement:vec![vec![0]],tokens:examples[0].tokenized.len(),
        slots_per_row:2,oversized_document:false};
    let execute=|config:&RelationExtractorConfig,lifecycle:GradientLifecycle|{
        let (ids,layout,tokens)=physical_input_data(&examples,&physical,pad,true,&device);
        let input=Tensor::<2,Int>::from_data(TensorData::new(ids,[1,physical.tokens]),&device);
        // Execute the real shared source encoder, then isolate the definition
        // encoder's parameter path. Source output adjoints are still exercised.
        let encoded=model.encode(&input,&layout);
        let encoded=dre_encoder::EncoderOutput{
            h_early:encoded.h_early.detach().require_grad(),
            h_final:encoded.h_final.detach().require_grad(),
            relays_final:encoded.relays_final.detach(),
        };
        let relations=model.encode_relations(&tokenizer,&config.ontology.relations,&device).unwrap();
        let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
        rollout(&model,config,&examples,&physical,0,5399,0,layout,plan,encoded,relations,tokens,lifecycle).unwrap()
    };
    for count in [2,3]{
        let mut config=base_config.clone();
        if count==3{
            config.ontology.labels.push("redocred:headquarters".into());
            config.ontology.relations.push(crate::ontology::RelationDefinition::new("redocred:headquarters".into(),
                "Headquarters location".into(),"The subject organization has its headquarters in the object location.".into()));
            super::super::exp004_tests::refresh_schemas(&mut config);
        }
        let mut streaming=execute(&config,GradientLifecycle::Streaming);
        let mut retained=execute(&config,GradientLifecycle::Retained);
        let loss=host(streaming.total.inner())[0];let expected=host(retained.total.inner())[0];
        assert!(loss.is_finite()&&loss>0.0);assert!((loss-expected).abs()<1e-3*(1.0+expected.abs()));
        let adjoint=host(streaming.relation_adjoint.take().expect("all-round definition adjoint"));
        let oracle=host(retained.relation_adjoint.take().expect("retained definition oracle"));
        assert_eq!(adjoint.len(),count*64);
        assert!(adjoint.iter().any(|value|value.abs()>1e-9));
        for (&a,&b) in adjoint.iter().zip(&oracle){
            assert!(a.is_finite()&&b.is_finite());assert!((a-b).abs()<1e-3*(1.0+b.abs()));
        }
        let source=streaming.source_adjoints.take().expect("streamed local-context source adjoints");
        let source_oracle=retained.source_adjoints.take().expect("retained local-context source oracle");
        for (actual,expected) in source.into_iter().zip(source_oracle){
            let actual=host(actual);let expected=host(expected);
            assert!(actual.iter().any(|value|value.abs()>1e-9));
            for (&a,&b) in actual.iter().zip(&expected){
                assert!(a.is_finite()&&b.is_finite());
                assert!((a-b).abs()<1e-3*(1.0+b.abs()),"attached local-context source VJP: {a} != {b}");
            }
        }
        let actual=streaming.gradients.take().unwrap();let expected=retained.gradients.take().unwrap();
        for (name,id) in [
            ("definition encoder",model.encoder.embedding.table.weight.id),
            ("relation definition projection",model.relation_definition_projection.weight.id),
            ("circuit relation projection",model.denoiser.joint_circuit.relation_projection.weight.id),
            ("final scorer",model.denoiser.scoring_output.weight.id),
            ("scorer input",model.denoiser.tuple_input.weight.id),
            ("scorer hidden",model.denoiser.tuple_hidden.weight.id),
            ("pair context input",model.denoiser.pair_context_input.weight.id),
        ]{
            let actual=host(actual.get::<2>(id).unwrap_or_else(||panic!("{name} must receive gradients")));
            let expected=host(expected.get::<2>(id).unwrap());
            assert!(actual.iter().any(|value|value.abs()>1e-9),"{name} participates");
            for (&a,&b) in actual.iter().zip(&expected){
                assert!(a.is_finite()&&b.is_finite());assert!((a-b).abs()<1e-3*(1.0+b.abs()),"{name}: {a} != {b}");
            }
        }
        let metrics=host(streaming.joint_round_metrics.inner());
        for (round,row) in metrics.chunks_exact(JOINT_METRIC_WIDTH).enumerate(){
            assert!(row[0]>0.0,"actual circuit loss is active in every round");
            if round+1==ROUNDS {assert!(row[5]>0.0,"real final scorer loss");}
            else {assert_eq!(row[5],0.0);}
        }
        config.train.freeze_encoder=true;
        let mut frozen=execute(&config,GradientLifecycle::Streaming);
        assert!(frozen.relation_adjoint.is_none());
        assert!(frozen.source_adjoints.is_none(),"freeze suppresses source surrogates, not projection training");
        assert!(frozen.gradients.take().unwrap().get::<2>(model.encoder.embedding.table.weight.id).is_none(),
            "freeze suppresses the definition encoder surrogate");
    }
}
