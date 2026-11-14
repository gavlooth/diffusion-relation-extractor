//! GPU regressions of the actual production rollout and CPU independent FP64 event arithmetic.
use super::*;
use burn::module::{ModuleMapper,ModuleVisitor,Param};
use dre_relations::triplet::{RawSpan,TripletValue};
use dre_relations::triplet_head::{TripletDenoiser,TripletDenoiserConfig};

#[test]
fn wrong_relation_requires_positive_legal_support_and_retains_tie_order(){
    assert_eq!(most_probable_other_relation(&[0],&[1.0,0.0,0.0],0),None);
    assert_eq!(most_probable_other_relation(&[0,1,2],&[1.0,0.0,0.0],0),None);
    assert_eq!(most_probable_other_relation(&[0,1,2],&[0.9,0.05,0.05],0),Some(2));
    assert_eq!(most_probable_other_relation(&[0,1],&[0.1,0.2,0.7],0),Some(1));
}

#[test]
fn training_target_exposure_partial_and_no_spares_cpu(){
    let (example,_)=super::super::exp004_tests::example();
    let sources=["webred","redfm","sredfm","klue","redocred","redocred"];
    let counts=[1,0,1,0,2,1];
    let examples=sources.iter().map(|&source|{
        let mut example=example.clone();example.record.source=source.into();example
    }).collect::<Vec<_>>();
    let documents=(0..sources.len()).map(|row|Document{
        example:row,row,document:0,first_token:0,queries:0..2,
    }).collect::<Vec<_>>();
    let gold=counts.iter().map(|&count|(0..count).map(|_|GoldTriplet{
        label:1,alternatives:vec![alternative([1,0,0,1,1],[0;4])],evidence:vec![],
    }).collect::<Vec<_>>()).collect::<Vec<_>>();
    let assignments=counts.iter().map(|&count|(0..count).collect::<Vec<_>>()).collect::<Vec<_>>();
    let events=assigned_events(&documents,&gold,&assignments,&examples,2,0);
    assert_eq!(events.empty_counts,[0,0,0,0,0,1]);
    let mut metric=[0.0;JOINT_METRIC_WIDTH];
    let depths=[0,0,1,1,2,2,3,3,2,2,3,3];
    for (index,document) in documents.iter().enumerate(){
        record_training_target_metrics(&mut metric,document,sources[index],
            [gold[index].len(),events.empty_counts[index]],&depths,2,1.0,&[],1);
    }
    let field=|index:usize|&metric[TRAINING_TARGET_METRIC_START+index*TRAINING_TARGET_CELLS
        ..TRAINING_TARGET_METRIC_START+(index+1)*TRAINING_TARGET_CELLS];
    assert_eq!(field(0),[0.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0],
        "eligible documents without spare slots remain in the denominator");
    assert_eq!(field(1),[0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0]);
    assert_eq!(field(2).iter().sum::<f32>(),5.0);
    assert_eq!(field(3).iter().sum::<f32>(),1.0,"zero weighted loss does not erase targets");
    assert_eq!(field(4).iter().sum::<f32>(),0.0);
    assert_eq!(field(2).iter().chain(field(3)).sum::<f32>(),events.constrained_slots() as f32);
}

#[test]
fn training_target_exposure_packed_microbatches_and_padding_cpu(){
    let documents=[
        Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        Document{example:1,row:0,document:1,first_token:2,queries:2..4},
        Document{example:2,row:1,document:0,first_token:0,queries:0..1},
        Document{example:3,row:1,document:1,first_token:2,queries:1..3},
    ];
    let counts=[[1,1],[2,0],[0,1],[1,1]];
    let noise=[1.0,0.7,1.0,0.9];
    let depths=[0,99,3,99,2,1,99,99];
    // Padding contains conspicuous values: it must never become a document or a loss.
    let losses=[0.125,0.0,900.0,901.0,0.25,0.5,902.0,903.0];
    let mut packed=[0.0;JOINT_METRIC_WIDTH];
    let mut accumulated=[0.0;JOINT_METRIC_WIDTH];
    for (index,document) in documents.iter().enumerate(){
        record_training_target_metrics(&mut packed,document,"redocred",counts[index],
            &depths,4,noise[index],&losses,4);
        let mut micro=[0.0;JOINT_METRIC_WIDTH];
        let local=Document{example:index,row:0,document:0,first_token:0,queries:0..document.queries.len()};
        record_training_target_metrics(&mut micro,&local,"redocred",counts[index],
            &[depths[document.row*4+document.queries.start];4],4,noise[index],
            &[losses[document.row*4+document.document]],1);
        for (sum,value) in accumulated.iter_mut().zip(micro){*sum+=value;}
    }
    assert_eq!(packed,accumulated,"physical placement does not change attached-pass attribution");
    let field=|index:usize|&packed[TRAINING_TARGET_METRIC_START+index*TRAINING_TARGET_CELLS
        ..TRAINING_TARGET_METRIC_START+(index+1)*TRAINING_TARGET_CELLS];
    assert_eq!(field(0).iter().sum::<f32>(),4.0);
    assert_eq!(field(1).iter().sum::<f32>(),3.0);
    assert_eq!(field(2),[1.0,0.0,0.0,0.0,0.0,1.0,0.0,2.0]);
    assert_eq!(field(3),[1.0,0.0,1.0,0.0,0.0,1.0,0.0,0.0]);
    assert_eq!(field(4),[0.125,0.0,0.25,0.0,0.0,0.5,0.0,0.0]);
    assert_eq!(field(4).iter().sum::<f32>(),0.875);
}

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
fn hidden_step(head:&TripletDenoiser,plan:&SlotPlan,cache:&dre_relations::triplet_head::TripletSourceCache,
    context:&SourcePointerContext,relations:&Tensor<2>,domains:&dre_relations::joint_circuit::RelationDomains,
    no_relation:usize)->dre_relations::triplet_head::TripletStep{
    let reference=FieldReference::new(plan,context).unwrap();
    let state=FieldState::hidden(plan,domains,&reference,relations.dims()[0],no_relation).unwrap();
    head.step(plan,&plan.tensors(&context.h_final.device()),cache,context,relations,domains,&state,&reference,None).unwrap()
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
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(1609);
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

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA source mention regression; requires DRE_TEST_GPU=1"]
fn terminal_link_mentions_match_on_adjacent_token_edges_gpu(){
    compare_terminal_link_mentions("ab",&[(0,1),(1,2)],[(0,1),(1,2)],[(0,1),(1,2)]);
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA source mention regression; requires DRE_TEST_GPU=1"]
fn terminal_link_mentions_match_on_normalization_overlapping_covers_gpu(){
    compare_terminal_link_mentions("e\u{301}x",&[(0,3),(0,3),(3,4)],[(0,3),(3,4)],[(0,2),(2,3)]);
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA source mention regression; requires DRE_TEST_GPU=1"]
fn terminal_link_mentions_match_on_byte_fallback_covers_gpu(){
    compare_terminal_link_mentions("🙂x",&[(0,0),(0,0),(0,4),(4,5)],[(0,4),(4,5)],[(0,3),(3,4)]);
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA source identity regression; requires DRE_TEST_GPU=1"]
fn redfm_terminal_link_targets_use_canonical_entities_without_expanding_ratings_gpu(){
    use dre_relations::same_entity::{LinkBatch,LinkTarget,link_targets};
    let fixture:serde_json::Value=serde_json::from_str(include_str!("../../tests/fixtures/relation_native.json")).unwrap();
    let native=&fixture["records"][0];
    let record=crate::data::convert(&native["native"],"redfm","ar","validation",&Default::default()).unwrap();
    assert_eq!(record.entities[1].source_id.as_deref(),Some("Q37156"));
    assert_eq!(record.entities[3].source_id.as_deref(),Some("Q37156"));
    let spans:Vec<_>=[1,3].map(|index|{let span=&record.entities[index].mentions[0];(span.start,span.end)}).into();
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();let covers=[(0,record.text.len())];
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
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let report=crate::eval::production_validation::extraction_validation(&model,&config,&[example.clone()],
        tokenizer,&device).expect("native validation evaluates only proposed entities");
    assert_eq!(report["selection_eligible"],true);
    assert_eq!(report["selection_mode"],"proposed_entities");
    assert_eq!(report["counts"],serde_json::json!([0,0,1]));
    assert_eq!(report["modes"].as_object().unwrap().len(),1);
    assert!(report["modes"].get("provided_entities").is_none());
    let proposed=&report["modes"]["proposed_entities"];
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let mut diagnostic=crate::extract::Extractor::new(config.clone(),model.clone(),tokenizer,device.clone()).unwrap();
    diagnostic.record_step_readouts=true;
    let definitions=model.encode_relations(&diagnostic.tokenizer,&config.ontology.relations,&device).unwrap();
    let (measured,likelihood)=diagnostic.extract_proposed_with_gold_likelihood(&example,&definitions).unwrap();
    assert!(likelihood.unavailable.is_none(),"labeled fixture forms exact clean gold events");
    assert_eq!(likelihood.joint_nll.len(),dre_relations::triplet_head::TRIPLET_STEPS);
    assert!(likelihood.joint_nll.iter().all(|value|value.is_finite()));
    assert!(measured.step_readouts.iter().all(|step|step.facts.iter().all(|fact|!fact.emitted)));
    eprintln!("labeled_first_last_inference {}",serde_json::json!({
        "source_id":example.record.id,"source_sha256":example.record.sha256(),
        "controlled_model":"tiny64 zero relation compatibility; inference only, no training or quality claim",
        "native_first_last":proposed["per_step"],"exact_gold_likelihood":likelihood,
        "same_frame_emitted_counts":measured.step_readouts.iter().map(|step|
            (step.step,step.facts.iter().filter(|fact|fact.emitted).count())).collect::<Vec<_>>()}));
    assert_eq!(proposed["status"],"complete");assert_eq!(proposed["documents_evaluated"],1);
    assert_eq!(proposed["documents_skipped"],0);assert_eq!(proposed["failures"],serde_json::json!([]));
    assert_eq!(proposed["per_step"].as_array().unwrap().len(),2);
    assert_eq!(proposed["refinement"]["slots"],256);
    assert_eq!(proposed["refinement"]["mean_executed_steps"],dre_relations::triplet_head::TRIPLET_STEPS as f64);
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
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA event comparison; requires DRE_TEST_GPU=1"]
fn batched_matching_costs_equal_per_candidate_reference_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device();
    let (head, plan, layout, context) = fixture(&device, 2);
    let cache = head.prepare(context.h_final.clone(), context.h_final.clone(), &layout);
    let domains = dre_relations::joint_circuit::RelationDomains::all(&plan, 2, 0, &device);
    let step = hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let mut aliases = raw_alternatives(&context, (0, 1), (1, 2), 1);
    aliases.extend(raw_alternatives(&context, (1, 2), (1, 2), 1));
    let targets = vec![
        GoldTriplet { label: 1, alternatives: aliases, evidence: vec![] },
        GoldTriplet { label: 1, alternatives: raw_alternatives(&context, (1, 2), (0, 1), 1), evidence: vec![] },
    ];
    let document = Document { example: 0, row: 0, document: 0, first_token: 0, queries: 0..2 };
    let detached = step.without_autodiff();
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
    // Marginal event costs are proposal information; coupled root matching is
    // exercised separately against the direct document objective below.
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
    let step = hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),
        &dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device),0);
    let mut events = RawEvents::default();
    events.push(0, &raw_alternatives(&context, (0, 1), (1, 2), 1), false);
    let tensors = events.tensors(&device);
    let raw = step.document_raw_event_nll(&tensors, &events.bytes);
    let token = step.prepared().joint_event_nll(&tensors);
    for pointer_weight in [0.0, 0.25, 1.0, 2.0] {
        let expected = host(token.clone() + (raw.clone() - token.clone()) * pointer_weight);
        let actual = host(weighted_document_nll(&step, &events, pointer_weight));
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 2e-5, "{actual} != {expected}");
        }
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
        let step = hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),
            &dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device),0);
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
                        let logits = step.token_logits[field].clone()
                            .slice([document.row..document.row + 1,
                                document.queries.start + query..document.queries.start + query + 1]);
                        value = value - log_union(log_softmax(logits, 2).select(2, indices).flatten::<1>(0, 2));
                    }
                }
                loss = loss + value / (4 * targets.len() * 3) as f64;
            }
            loss
        } else {
            coverage_loss(&step, &documents, &gold, &assignments, 3)
        };
        outputs.push(host(loss.clone().inner()));
        let gradients = GradientsParams::from_grads(loss.backward(), &head);
        let mut collect = Collect { gradients: &gradients, values: Vec::new() };
        head.visit(&mut collect);
        adjoints.push(collect.values);
        assert_eq!(host(coverage_loss(&step, &documents, &[vec![], vec![], vec![]],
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
#[ignore="Controlled CUDA step metrics; requires DRE_TEST_GPU=1"]
fn packed_evidence_strength_and_visibility_means_match_direct_downloads_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device();
    let (head, plan, layout, context) = fixture(&device, 2);
    let cache = head.prepare(context.h_final.clone(), context.h_final.clone(), &layout);
    let mut step = hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),
        &dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device),0);
    let values = |shift| Tensor::from_data(TensorData::new(
        (0..18).map(|index| (index as f32 - shift) / 7.0).collect::<Vec<_>>(), [1, 2, 9]), &device);
    step.evidence_strengths = values(3.0);
    step.visibility = values(-1.0);
    let valid = Tensor::from_data(TensorData::new(vec![1.0f32, 0.0], [1, 2, 1]), &device);
    let before = dre_core::profile::host_readback_counts();
    let mut expected = Vec::new();
    for tensor in [step.evidence_strengths.clone(),step.visibility.clone()] {
        let fields = tensor.dims()[2];
        expected.extend(host((tensor.inner() * valid.clone()).sum_dim(0).sum_dim(1).reshape([fields])));
    }
    assert_eq!(dre_core::profile::host_readback_counts().since(before).calls, 3);
    let before = dre_core::profile::host_readback_counts();
    let actual = feedback_metric_means(&step, valid, 1);
    assert_eq!(dre_core::profile::host_readback_counts().since(before).calls, 1);
    assert_eq!(actual, expected);
}

#[test]
fn duplicate_raw_aliases_share_training_and_extraction_features_cpu() {
    let device=Device::ndarray();
    let (mut example,config)=super::super::exp004_tests::example();
    example.record.text="ab".into();example.record.entities.truncate(2);
    for (entity,(start,end)) in example.record.entities.iter_mut().zip([(1,2),(0,1)]) {
        entity.mentions.truncate(1);entity.mentions[0].start=start;entity.mentions[0].end=end;
        entity.mentions[0].text=example.record.text[start..end].into();
    }
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2]],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new(vec![1.0f32,2.0,3.0,4.0],[1,2,2]),&device);
    let offsets=[(0,1),(1,2)];
    let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&offsets}],Tensor::zeros([2],&device)).unwrap();
    let document=Document{example:0,row:0,document:0,first_token:0,queries:0..1};
    let aliases=[alternative([1,0,1,0,0],[1,1,0,1]),alternative([1,1,1,0,0],[0,1,0,1])];
    let legal=raw_alternatives(&context,(1,2),(0,1),1);
    assert!(aliases.iter().all(|alias|legal.contains(alias)),"both boundary addresses are legal");
    let hidden=Tensor::<3>::from_data(TensorData::new(vec![7.0f32,8.0],[1,1,2]),&device);
    let probabilities=Tensor::<2>::from_floats([[0.25,0.75]],&device);
    let relations=Tensor::<2>::from_floats([[2.0,0.0],[0.0,2.0]],&device);
    let mut bases=Vec::new();let mut retained=Vec::new();
    for alias in aliases {
        let target=GoldTriplet{label:1,alternatives:vec![alias],evidence:Vec::new()};
        let candidates=gold_candidates(&context,&document,&target);
        retained.push(candidates[0].tokens);
        let inventory=source_auxiliary_inventory(std::slice::from_ref(&example),&config,std::slice::from_ref(&document),
            &context,&[vec![target]],&[vec![0]]).unwrap();
        let extraction=crate::extract::extraction_duplicate_rows(&dre_text::SourceText::new("ab"),&offsets,
            candidates.iter().map(|candidate|{
                let TripletValue::Fact{subject,object,..}=candidate.value else{unreachable!()};
                (0,[(subject.start,subject.end),(object.start,object.end)])
            })).unwrap();
        assert_eq!(inventory[0].rows,extraction);
        let training=detached_duplicate_base(source.clone(),hidden.clone(),&inventory[0].rows,probabilities.clone(),relations.clone());
        let inference=crate::extract::terminal_duplicate_base(source.clone(),hidden.clone(),&extraction,probabilities.clone(),relations.clone());
        let values=|base:Tensor<2>|base.to_data().try_to_vec::<f32>().unwrap();
        let training=values(training);assert_eq!(training,values(inference));bases.push(training);
    }
    assert_ne!(retained[0],retained[1],"the training representatives really differ");
    assert_eq!(bases[0],bases[1],"pointer aliases cannot change duplicate input features");
    assert_eq!(bases[0],vec![7.0,8.0,3.0,4.0,1.0,2.0,0.5,1.5],
        "the b mention excludes the preceding token's boundary alias, and roles remain directed");
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA duplicate-feature noninterference; requires DRE_TEST_GPU=1"]
fn duplicate_content_features_preserve_circuit_state_and_other_losses_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(5127);
    let (mut example,config)=super::super::exp004_tests::example();
    example.record.text="ab".into();example.record.entities.truncate(2);
    for (entity,(start,end)) in example.record.entities.iter_mut().zip([(1,2),(0,1)]) {
        entity.mentions.truncate(1);entity.mentions[0].start=start;entity.mentions[0].end=end;
        entity.mentions[0].text=example.record.text[start..end].into();
    }
    let model=tiny_model(&config,&device).valid();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2]],2),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new((0..8).map(|i|i as f32*0.2).collect::<Vec<_>>(),[1,2,4]),&device);
    let offsets=[(0,1),(1,2)];
    let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:"ab",token_offsets:&offsets}],model.denoiser.pointer_head.none.val()).unwrap();
    let cache=model.denoiser.prepare(source.clone(),source.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let step=hidden_step(&model.denoiser,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let mut gold=vec![gold_triplets(&example,&config,&context,&documents[0]).unwrap()];
    gold[0][0].evidence=vec![(0,1)];
    let assignments=[vec![0]];
    let examples=[example];
    let inventory=source_auxiliary_inventory(&examples,&config,&documents,&context,&gold,&assignments).unwrap();
    let assigned=assigned_events(&documents,&gold,&assignments,&examples,2,0);
    let empty=TripletCandidate{value:TripletValue::Empty,tokens:[0;4],byte_offsets:[0;4],probability:None};
    let candidate=gold_candidates(&context,&documents[0],&gold[0][0])[0];
    let records=[(0,candidate),(0,empty)];
    let a=RawSpan{start:0,end:1};let b=RawSpan{start:1,end:2};
    let pool=source_pool(&plan,&context,&[TripletValue::Empty,candidate.value,
        TripletValue::Fact{subject:a,relation:1,object:b},
        TripletValue::Fact{subject:a,relation:1,object:RawSpan{start:0,end:2}}]);
    let truth=source_truth(&documents,&examples,&config,2,&device).unwrap();
    let partial=PartialNegativeEvents{group_count:1,
        owners:Tensor::<1,Int>::from_data(TensorData::new(vec![1i32],[1]),&device),
        values:tuple_table(&[[0,1,1,2,1]],&device),weights:Tensor::ones([1],&device),document_groups:vec![0..1]};
    let snapshot=||{
        let scores=step.candidate_log_probs(&records).to_data().try_to_vec::<f32>().unwrap();
        let ([positive,empty],_)=document_event_losses(&step,&assigned,&documents,1,0.7,1.3);
        let (entity,_,_,_)=terminal_auxiliaries(&model,&context,&step,&inventory,1);
        let losses=Tensor::cat(vec![positive,empty,coverage_loss(&step,&documents,&gold,&assignments,1),
            evidence_loss(&model,&config,&cache,&context,&step,&documents,&gold,&assignments,1),entity,
            partial_negative_tuple_loss(&step,&pool,&partial),source_false_tuple_loss(&step,&pool,&truth,&partial,1)],0).to_data();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let mut state=FieldState::hidden(&plan,&domains,&reference,2,0).unwrap();
        state.advance(&step.predicted_state(),0.5).unwrap();
        (scores.clone(),scores[0]-scores[1],losses,state)
    };
    let (scores,odds,losses,state)=snapshot();
    // The old alias pools both tokens for b; the corrected content pool uses h1.
    // This reference exists only in this test, never as a selectable feature path.
    let old_subject=source.clone().mean_dim(1).reshape([1,4]);
    let corrected=detached_duplicate_base(source.clone(),step.hidden.clone(),&inventory[0].rows,
        duplicate_relation_rows(&duplicate_relation_probabilities(&step),&inventory[0].rows),step.relations.clone());
    assert_ne!(old_subject.to_data(),corrected.slice([0..1,4..8]).to_data());
    let (after_scores,after_odds,after_losses,after_state)=snapshot();
    assert_eq!(scores,after_scores,"duplicate input construction cannot alter circuit event logP");
    assert_eq!(odds,after_odds,"EMPTY-relative circuit log odds stay exact");
    assert_eq!(losses,after_losses,"positive/EMPTY, coverage, evidence, linker and negative losses stay exact");
    assert_eq!(state.relation.to_data(),after_state.relation.to_data());
    assert_eq!(state.byte.to_data(),after_state.byte.to_data());
    assert_eq!(state.absent.to_data(),after_state.absent.to_data());
    assert_eq!(state.input_depth.to_data(),after_state.input_depth.to_data());
    for (before,after) in state.token.into_iter().zip(after_state.token){assert_eq!(before.to_data(),after.to_data());}
}

#[cfg(feature="cuda")]
fn duplicate_test_row(row:usize,query:usize,tokens:[usize;4])->DuplicateRow {
    DuplicateRow::from_raw_spans(row,0,0,query,"abcd",[(0,1),(1,2),(2,3),(3,4)].into_iter(),
        [(tokens[0],tokens[1]+1),(tokens[2],tokens[3]+1)]).unwrap()
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA duplicate gather regression; requires DRE_TEST_GPU=1"]
fn duplicate_relation_row_gather_preserves_candidate_order_values_and_adjoints_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let rows = [duplicate_test_row(1,2,[0;4]),duplicate_test_row(0,1,[0;4]),duplicate_test_row(1,2,[0;4])];
    let mut outputs = Vec::new();
    let mut adjoints = Vec::new();
    for scalar in [true, false] {
        let probabilities = Tensor::<3>::from_data(TensorData::new(
            (0..24).map(|index| index as f32 / 17.0).collect::<Vec<_>>(), [2, 3, 4]), &device).require_grad();
        let selected = if scalar {
            Tensor::cat(rows.iter().map(|entry| probabilities.clone()
                .slice([entry.row..entry.row + 1, entry.query..entry.query + 1]).reshape([1, 4])).collect(), 0)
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

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA duplicate detector regression; requires DRE_TEST_GPU=1"]
fn inner_duplicate_features_preserve_values_and_detector_adjoints_without_source_graph_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let mut detector = dre_relations::duplicate_fact::DuplicateFactDetector::new(2, &device);
    detector.output.weight = Param::from_tensor(Tensor::full(
        [dre_relations::duplicate_fact::DUPLICATE_PAIR_WIDTH, 1], 0.1, &device));
    let rows = [duplicate_test_row(1,2,[0,1,2,3]),duplicate_test_row(0,1,[1,2,0,0])];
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
    step: dre_relations::triplet_head::TripletStep,
    documents: Vec<Document>,
    root_logits: Tensor<3>,
    root_delta: Tensor<4>,
    relation_logits: Tensor<3>,
}

// A real production step with analytically enumerable leaves: endpoint tokens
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
    let mut step=hidden_step(&head,&plan,&cache,&context,&relations,
        &dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,device),0);
    let relation_logits=Tensor::<3>::zeros([batch,slots,2],device).require_grad();
    let root_logits=Tensor::<3>::from_data(TensorData::new(
        [0.4f32.ln(),0.6f32.ln()].repeat(batch*capacity),[batch,capacity,2]),device).require_grad();
    let delta=if coupled {[0.9f32.ln(),0.1f32.ln(),0.1f32.ln(),0.9f32.ln()]}else{[0.0;4]};
    let root_delta=Tensor::<4>::from_data(TensorData::new(delta.repeat(batch*slots),[batch,slots,2,2]),device).require_grad();
    let call=head.joint_circuit.call(step.hidden.clone(),relation_logits.clone(),&step.token_logits,
        &head.joint_circuit.endpoint_tables(&context),&relations,&dre_relations::joint_circuit::RelationDomains::all_source(&context,2,0),
        &slot_tensors.slot_valid,&step.supplied);
    step.replace_circuit(call.with_document_root(root_logits.clone(),root_delta.clone()).weighted(&[None,None,None,None,None],0));
    DocumentLossFixture{step,documents,root_logits,root_delta,relation_logits}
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
    assigned_events(&fixture.documents,&gold,&assignments,&examples,fixture.step.hidden.dims()[1],0)
}

// Independent FP64 enumeration over document and first local states. Remaining
// local transitions sum to one; raw pointer factors are root-independent here.
#[allow(clippy::too_many_arguments)]
fn document_loss_reference(fixture:&DocumentLossFixture,gold:&[usize],empty:&[usize],
    root:&[f64],delta:&[f64],relation:&[f64],pointer_weight:f64,empty_weight:f64,logical_documents:usize)->f64 {
    let softmax=|a:f64,b:f64|{let p=1.0/(1.0+(b-a).exp());[p,1.0-p]};
    let slots=fixture.step.hidden.dims()[1];let capacity=fixture.step.circuit.documents();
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
        (positive_nll/gold.max(1) as f64+conditional)/logical_documents.max(1) as f64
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
            let expected=2.0f64.ln()+4.0*(3.0f64.ln()+pointer_weight*2.0f64.ln())
                +if spare==0 {0.0}else{empty_weight*2.0f64.ln()};
            let actual=host(document_event_loss(&fixture.step,&targets,&fixture.documents,1,pointer_weight,empty_weight).inner())[0];
            assert!((f64::from(actual)-expected).abs()<2e-5,"{spare} spare, pointer {pointer_weight}, EMPTY {empty_weight}: {actual} != {expected}");
        }}
        if spare==0 {continue;}
        let empty_only=document_event_loss(&fixture.step,&targets,&fixture.documents,1,1.0,0.7)
            -document_event_loss(&fixture.step,&targets,&fixture.documents,1,1.0,0.0);
        let gradients=empty_only.backward();
        let relation=host(fixture.relation_logits.grad(&gradients).unwrap());
        assert!(relation.iter().all(|value|value.is_finite()));
        assert!(relation[..4].iter().all(|value|value.abs()<2e-6),"independent positives must not acquire an EMPTY adjoint");
        let total=relation[4..].chunks_exact(2).map(|pair|f64::from(pair[1])).sum::<f64>();
        // Each state has Bernoulli variance .16, so d[-log(.5)]/d positive-logit=.32.
        assert!((total-0.7*0.32).abs()<2e-6,"EMPTY aggregate gradient grew with {spare} spare slots: {total}");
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
    let loss=document_event_loss(&fixture.step,&targets,&fixture.documents,1,0.4,0.7);
    let actual=f64::from(host(loss.clone().inner())[0]);
    assert!((actual-reference(&root,&delta,&relation)).abs()<2e-5);
    let p_positive=0.4*0.74+0.6*0.26;
    let p_full=0.4*0.74*0.26f64.powi(2)+0.6*0.26*0.74f64.powi(2);
    let conditional= -(p_full/p_positive).ln()/2.0;
    let independent= -(0.4*0.26+0.6*0.74f64).ln();
    assert!((conditional-independent).abs()>0.1,"the oracle must distinguish conditional joint EMPTY from marginal slot losses");
    let positive_only=f64::from(host(document_event_loss(&fixture.step,&targets,&fixture.documents,1,0.4,0.0).inner())[0]);
    assert!((actual-positive_only-0.7*conditional).abs()<2e-5);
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
    let ([positive,weighted_empty],empty_documents)=document_event_losses(
        &fixture.step,&targets,&fixture.documents,6,1.0,0.6);
    let by_document=host(empty_documents.unwrap().inner());
    let empty_total=f64::from(host(weighted_empty.clone().inner())[0]);
    assert!((by_document.iter().copied().map(f64::from).sum::<f64>()-empty_total).abs()<3e-5);
    for index in [1,3,4,5]{
        assert_eq!(by_document[index],0.0,"partial sources and eligible documents without spare slots contribute no EMPTY loss");
    }
    let loss=positive+weighted_empty;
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
        let loss=document_event_loss(&fixture.step,&targets,&fixture.documents,1,1.0,0.6);
        let value=host(loss.clone().inner())[0];
        if source=="redocred" {
            assert!(value.is_finite()&&value>0.0);
            let gradients=loss.backward();
            let values=host(fixture.relation_logits.grad(&gradients).unwrap());
            assert!(values.iter().all(|value|value.is_finite()));
            assert!(values.iter().any(|value|value.abs()>1e-5),"zero-positive exhaustive document must learn");
            assert_eq!(host(document_event_loss(&fixture.step,&targets,&fixture.documents,1,1.0,0.0).inner()),vec![0.0]);
        } else {assert_eq!(value,0.0,"{source} must not invent EMPTY supervision");}
    }
}
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA tuple complement regression; requires DRE_TEST_GPU=1"]
fn tuple_complement_is_stable_near_one_and_does_not_force_empty_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let values=[1e-8f32,0.7,10.0];let nll=Tensor::<1>::from_data(TensorData::new(values.to_vec(),[3]),&device).require_grad();
    let loss=tuple_complement_nll(nll.clone());
    for (actual,input) in host(loss.clone().inner()).into_iter().zip(values){
        let complement= -(-f64::from(input)).exp_m1();let expected= -complement.ln();
        assert!((f64::from(actual)-expected).abs()<2e-5,"{actual} != FP64 {expected}");
    }
    let gradients=loss.sum().backward();let gradients=host(nll.grad(&gradients).unwrap());
    assert!(gradients.iter().all(|value|value.is_finite()&&*value<0.0));
    assert!((gradients[0]/-1e8-1.0).abs()<1e-5);
    let endpoints=host(tuple_complement_nll(Tensor::<1>::from_data(
        TensorData::new(vec![f32::INFINITY,0.0],[2]),&device)).inner());
    assert_eq!(endpoints,[0.0,f32::INFINITY],"P=0 has zero complement loss; P=1 has positive infinite loss, never NaN");
    let rare=[20.0f32,40.0,80.0];
    let rare_nll=Tensor::<1>::from_data(TensorData::new(rare.to_vec(),[3]),&device).require_grad();
    let stable=tuple_complement_nll(rare_nll.clone());
    let direct=host(rare_nll.clone().inner().neg().exp().neg().log1p().neg());
    let actual=host(stable.clone().inner());
    eprintln!("rare_complement_gpu direct_log1p={direct:?} stable={actual:?}");
    for (&actual,&input) in actual.iter().zip(&rare){
        let p=(-f64::from(input)).exp();let expected=-(-p).ln_1p();
        assert!(actual>0.0 && (f64::from(actual)/expected-1.0).abs()<2e-6,
            "representable positive event retains its complement loss: {actual} vs {expected}");
    }
    let rare_gradients=stable.sum().backward();let rare_gradients=host(rare_nll.grad(&rare_gradients).unwrap());
    for (&actual,&input) in rare_gradients.iter().zip(&rare){
        let p=(-f64::from(input)).exp();let expected=-p/(1.0-p);
        assert!((f64::from(actual)/expected-1.0).abs()<2e-6,"rare event gradient {actual} vs {expected}");
    }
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
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let step=hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let mut events=RawEvents::default();events.push(0,&raw_alternatives(&context,(0,1),(1,2),1),false);
    let gradients=step.document_raw_event_nll(&events.tensors(&device),&events.bytes).sum().backward();
    let values=host(head.root_output.weight.val().grad(&gradients).expect("root output must be attached"));
    assert!(values.iter().all(|value|value.is_finite()));assert!(values.iter().any(|value|value.abs()>1e-9));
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
    let raw_width=width+1;
    let encoder=Encoder{embedding:FactorizedEmbeddingConfig::new().with_vocab_size(config.text.vocab_size)
        .with_embedding_dim(width).with_d_model(raw_width).init(device),stream_init:base.stream_init.with_d_model(raw_width).init(device),
        backbone:Backbone15{stages:(0..15).map(|_|BackboneStage{
            ohc:base.backbone.ohc.clone().with_d_model(raw_width).init(device),
            operator:StageOperator::SwiGlu(base.backbone.swiglu.clone().with_d_model(raw_width).with_d_ff(2*width).init(device))}).collect(),
            early_readout:base.backbone.readout.clone().with_d_model(raw_width).init(device),
            final_readout:base.backbone.readout.clone().with_d_model(raw_width).init(device),
            relay_init:base.backbone.relay_init.clone().with_d_model(raw_width).init(device)},max_tokens:4096};
    let model=RelationExtractor{encoder,denoiser:TripletDenoiserConfig::new().with_hidden(width).with_heads(1).with_head_dim(width)
        .with_graph_hidden(2*width).with_circuit_states(2).with_slot_chunk(2).init(device),
        encoder_bank_projection:burn::nn::LinearConfig::new(raw_width-width,width).with_bias(false).init(device),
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
#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA streaming/retained gradient oracle; requires DRE_TEST_GPU=1"]
fn actual_production_rollout_streaming_matches_retained_full_objective_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(5021);
    let (example,config)=rollout_fixture();let mut model=tiny_model_with_width(&config,&device,64);let examples=[example];
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.03,&device).require_grad());
    model.denoiser.evidence_output.weight=model.denoiser.evidence_output.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.02,&device).require_grad());
    device.sync().unwrap();
    profile::memory_phase("gradient_oracle.streaming_before",&device,||json!({"documents":1,"queries":2,"hidden":64}).to_string());
    let started=std::time::Instant::now();
    let mut streaming=execute_rollout(&model,&config,&examples,GradientLifecycle::Streaming,&device);
    device.sync().unwrap();let streaming_seconds=started.elapsed().as_secs_f64();
    profile::memory_phase("gradient_oracle.streaming_after",&device,||"{}".into());
    struct HostGradients<'a>{gradients:&'a GradientsParams,values:BTreeMap<u64,Option<Vec<f32>>>}
    impl ModuleVisitor for HostGradients<'_>{
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
            self.values.insert(param.id.val(),self.gradients.get::<D>(param.id).map(host));
        }
    }
    let streamed_loss=host(streaming.total.clone().inner())[0];
    let streamed_metrics=host(streaming.denoising_metrics.clone().inner());
    let streamed_source=streaming.source_adjoints.take().unwrap().map(host);
    let streamed_relation=host(streaming.relation_adjoint.take().unwrap());
    let gradients=streaming.gradients.take().unwrap();
    let mut streamed_parameters=HostGradients{gradients:&gradients,values:BTreeMap::new()};
    model.visit(&mut streamed_parameters);let streamed_parameters=streamed_parameters.values;
    drop(gradients);drop(streaming);device.sync().unwrap();
    profile::memory_phase("gradient_oracle.retained_before",&device,||"{}".into());
    let started=std::time::Instant::now();
    let mut retained=execute_rollout(&model,&config,&examples,GradientLifecycle::Retained,&device);
    device.sync().unwrap();let retained_seconds=started.elapsed().as_secs_f64();
    profile::memory_phase("gradient_oracle.retained_after",&device,||"{}".into());
    eprintln!("{{\"kind\":\"gradient_oracle_cost\",\"streaming_seconds\":{streaming_seconds},\"retained_seconds\":{retained_seconds},\"documents\":1,\"queries\":2,\"hidden\":64,\"order\":\"streaming first; its device results released before retained; sampled live bytes are not peak live\"}}");
    assert!((streamed_loss-host(retained.total.inner())[0]).abs()<2e-5);
    let retained_metrics=host(retained.denoising_metrics.inner());
    for (a,b) in streamed_metrics.iter().zip(&retained_metrics){assert!((a-b).abs()<2e-5);}
    assert!(streamed_metrics.chunks_exact(JOINT_METRIC_WIDTH).all(|row|row[1]==2.0&&row[10]==2.0&&row[4]>0.0&&row[9]>0.0));
    for (actual,expected) in streamed_source.into_iter().zip(retained.source_adjoints.take().unwrap()){
        for (a,b) in actual.into_iter().zip(host(expected)){assert!((a-b).abs()<5e-5*(1.0+b.abs()));}
    }
    for (a,b) in streamed_relation.into_iter().zip(host(retained.relation_adjoint.take().unwrap())){
        assert!((a-b).abs()<5e-5*(1.0+b.abs()),"streamed definition VJP {a} != {b}");
    }
    let gradients=retained.gradients.take().unwrap();
    let mut retained_parameters=HostGradients{gradients:&gradients,values:BTreeMap::new()};
    model.visit(&mut retained_parameters);
    for (id,actual) in streamed_parameters{
        match(actual,retained_parameters.values.remove(&id).unwrap()){
            (Some(actual),Some(expected))=>for (a,b) in actual.into_iter().zip(expected){
                assert!(a.is_finite()&&b.is_finite());assert!((a-b).abs()<5e-5*(1.0+b.abs()),"parameter {id}");
            },
            (None,None)=>{},
            _=>panic!("gradient presence differs for {id}"),
        }
    }
    for id in [model.denoiser.root_output.weight.id,model.mention_head.first.weight.id,model.denoiser.pair_context_input.weight.id]{
        assert!(host(gradients.get::<2>(id).expect("attached projection gradient")).iter().any(|value|value.abs()>1e-9));
    }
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
fn source_false_masks_match_host_identities_and_boundary_errors_gpu() {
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
    let step=hidden_step(&head,&plan,&cache,&context,&relation_vectors(3,4,&device),&domains,0);
    let rated=source_truth(&documents,&[example.clone()],&config,2,&device).unwrap();
    assert_eq!(source_false_masks(&pool,&rated[0]).0.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![false,false,false,false,false,false,true,false,false,false]);
    let mut events=partial_negative_events(&context,&documents,&rated,&[vec![0]],&[1],2,1);
    // Unretained impossible coordinates must never reach an event evaluator.
    // This row is deliberately outside every source/byte address domain.
    events.owners=Tensor::cat(vec![events.owners,Tensor::<1,Int>::ones([1],&device)],0);
    events.values=Tensor::cat(vec![events.values,tuple_table(&[[usize::MAX/4,usize::MAX/4+1,0,1,1]],&device)],0);
    events.weights=Tensor::cat(vec![events.weights,Tensor::full([1],99.0,&device)],0);
    events.group_count+=1;
    let actual_loss=partial_negative_tuple_loss(&step,&pool,&events);
    let actual=host(actual_loss.clone())[0];
    let actual_gradient=actual_loss.backward();
    let actual_source=host(source.grad(&actual_gradient).expect("selected source gradient"));
    let actual_relation=host(head.joint_circuit.relation_projection.weight.val().grad(&actual_gradient).expect("selected relation gradient"));
    // Rebuild an independent attached graph for the mathematical alias-union
    // oracle; a second backward must not reuse the consumed step tape.
    let reference_source=source.clone().detach().require_grad();
    let reference_context=SourcePointerContext::new(&plan,reference_source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],head.pointer_head.none.val()).unwrap();
    let reference_cache=head.prepare(reference_source.clone(),reference_source.clone(),&layout);
    let reference_step=hidden_step(&head,&plan,&reference_cache,&reference_context,&relation_vectors(3,4,&device),&domains,0);
    let mut reference=RawEvents::default();
    reference.push(1,&raw_alternatives(&reference_context,(b.start,b.end),(a.start,a.end),1),false);
    let expected_loss=tuple_complement_nll(reference_step.raw_event_nll(&reference.tensors(&device),&reference.bytes));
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
    let empty_loss=partial_negative_tuple_loss(&step,&pool,&matched);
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
fn audited_webred_negative_only_predicate_supervises_tuple_complement_gpu() {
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
    let negatives = partial_negative_events(&context, &documents, &truth, &[vec![]], &[1], 2, 1);
    assert_eq!(negatives.group_count, 2, "each unmatched owner retains only the rated false tuple");
    let domains = crate::schema_domain::relation_domains(&config, &plan, &[(0, 0, "webred")], &device).unwrap();
    let cache = head.prepare(source.clone(), source, &layout);
    let step = hidden_step(&head,&plan,&cache,&context,
        &relation_vectors(config.ontology.labels.len(),4,&device),&domains,config.no_relation_label());
    assert_eq!(host(source_false_tuple_loss(&step,&pool,&truth,&negatives,1)),vec![0.0],
        "explicit negative-only tuple events are not charged twice");
    let tuple_loss = partial_negative_tuple_loss(&step, &pool, &negatives);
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
    let negatives = partial_negative_events(&context, &documents, &after, &[vec![0]], &[1], 2, 1);
    assert_eq!(negatives.group_count, 1);
    let domains = crate::schema_domain::relation_domains(&config, &plan, &[(0,0,"redfm")], &device).unwrap();
    let cache = head.prepare(source.clone(), source, &layout);
    let step = hidden_step(&head,&plan,&cache,&context,
        &relation_vectors(config.ontology.labels.len(),4,&device),&domains,config.no_relation_label());
    let tuple_loss = host(partial_negative_tuple_loss(&step, &pool, &negatives))[0];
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
    let step=hidden_step(&model.denoiser,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let targets=[gold_triplets(&example,&config,&context,&documents[0]).unwrap()];
    let inventory=source_auxiliary_inventory(&[example],&config,&documents,&context,&targets,&[vec![0,1]]).unwrap();
    let (_,duplicate,counts,positive)=terminal_auxiliaries(&model,&context,&step,&inventory,1);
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
fn coupled_primary_matching_host_cache_equals_direct_circuit_objective_gpu() {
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
        host(if raw { fixture.step.raw_event_root_log_ratios(&events_tensor, &events.bytes) }
            else { fixture.step.token_event_root_log_ratios(&events_tensor) })
            .chunks_exact(2).map(|row| row.iter().map(|&value| value as f64).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let raw = read(&events, true);
    let token = read(&events, false);
    let mut data = MatchingDocument {
        posterior: host(fixture.step.prepared().root_log_posterior()).into_iter().map(f64::from).collect(),
        raw: raw.chunks_exact(3).map(<[_]>::to_vec).collect(),
        token: token.chunks_exact(3).map(<[_]>::to_vec).collect(),
        raw_empty: read(&empty, true), token_empty: read(&empty, false),
        exhaustive: true,
    };
    let (mut example, _) = super::super::exp004_tests::example();
    let logical_documents = 2;
    for source in ["redocred", "webred"] {
        example.record.source = source.into();
        data.exhaustive = source == "redocred";
            for first in 0..3 { for second in 0..3 {
                if first == second { continue; }
                let assignment = vec![vec![first, second]];
                let targets = assigned_events(&fixture.documents, &gold, &assignment, &[example.clone()], 3, 0);
                for pointer_weight in [0.4, 1.0] { for empty_weight in [0.0, 0.7] {
                    let direct = document_event_loss(&fixture.step, &targets, &fixture.documents,
                        logical_documents, pointer_weight, empty_weight);
                    let direct = f64::from(host(direct.inner())[0]);
                    let cached = data.objective(&assignment[0], pointer_weight, empty_weight)
                        / logical_documents as f64;
                    assert!((direct - cached).abs() < 3e-5 * (1.0 + direct.abs()),
                        "source={source}, assignment={:?}, pointer={pointer_weight}, empty={empty_weight}: {direct} != {cached}",
                        assignment[0]);
                }}
            }}
    }
}

#[test]
fn primary_assignment_refinement_improves_moves_swaps_and_rejects_nonfinite_cpu() {
    let costs = vec![vec![0.0, 0.1, 0.2], vec![0.1, 0.0, 0.2]];
    let objective = |assignment: &[usize]| match assignment {
        [0, 1] => 4.0, [1, 0] => 2.0, [1, 2] => 0.0, [2, 1] => f64::NAN, _ => 5.0,
    };
    assert_eq!(improve_assignment(&costs, vec![0, 1], objective), vec![1, 2]);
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
    let (example, config) = rollout_fixture();
    assert!(!config.train.freeze_encoder);
    // Production CUDA attention requires head_dim=64; keep one supported head
    // and a short real source rather than weakening the kernel contract.
    let mut model = tiny_model_with_width(&config, &device, 64);
    // A trained nonzero projection must traverse attached local means back into
    // the step-local source leaf, not just learn its own fresh zero weight.
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.01,&device).require_grad());
    model.denoiser.evidence_output.weight=model.denoiser.evidence_output.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.02,&device).require_grad());
    // Bound only this explicit rollout plan. The saved production update checks
    // native outer packing; extraction below still uses the native query policy.
    let slots = 4;
    let physical = PlannedMicrobatch { placement: vec![vec![0]], tokens: example.tokenized.len(),
        slots_per_row: slots, oversized_document: false };
    let (tokenizer, _) = dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let pad = tokenizer.special_id("<pad>").unwrap();
    // CUDA TensorData can defer its device read until first access. Copy now,
    // before SGD can update/reuse that device storage, to own a stable snapshot.
    let before = model.denoiser.relation_head.weight.val().inner().to_data()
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
    let metrics = host(result.denoising_metrics.inner());
    assert_eq!(metrics.len(), JOINT_METRIC_VALUES);
    for pass in metrics.chunks_exact(JOINT_METRIC_WIDTH) {
        assert!(pass.iter().all(|value|value.is_finite()));
        assert_eq!(pass[3], (slots * dre_relations::triplet_head::TRIPLET_DRAWS) as f32);
        assert!(pass[0] > 0.0, "clean circuit supervision remains active");
        assert!((0.0..=1.0).contains(&pass[5]), "corruption noise is recorded");
    }
    for adjoint in result.source_adjoints.take().expect("freeze=false source adjoints") {
        let values = host(adjoint);
        assert!(values.iter().all(|value|value.is_finite()));
        assert!(values.iter().any(|value|value.abs()>1e-9));
    }
    let gradients = result.gradients.take().expect("actual corrupted-state production backward");
    for (name, gradient) in [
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
    let after = model.denoiser.relation_head.weight.val().inner().to_data()
        .as_slice::<f32>().unwrap().to_vec();
    assert_ne!(after, before, "the real SGD step must update the circuit relation head");
    let mut extractor = crate::extract::Extractor::new(config.clone(), model.valid(), tokenizer, plain).unwrap();
    extractor.record_step_readouts = true;
    let entities = example.record.entities.iter().enumerate().map(|(index,entity)|crate::extract::EntityMentions {
        id:format!("e{index}"), mentions:entity.mentions.iter().map(|mention|crate::extract::SpanInput {
            start_byte:mention.start,end_byte:mention.end }).collect(),
    }).collect::<Vec<_>>();
    let extraction = extractor.extract(&example.record.id, example.record.text.as_bytes(), &entities).unwrap();
    assert_eq!(extraction.slot_steps.len(), triplet_slot_count(&example));
    assert_eq!(extraction.refinement.steps.len(), dre_relations::triplet_head::TRIPLET_STEPS);
    assert_eq!(extraction.step_readouts.len(), 2);
    assert_eq!(extraction.step_readouts[0].step, 1);
    assert_eq!(extraction.step_readouts[1].step, dre_relations::triplet_head::TRIPLET_STEPS);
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
    model.denoiser.pair_context_input.weight=model.denoiser.pair_context_input.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.01,&device).require_grad());
    model.denoiser.evidence_output.weight=model.denoiser.evidence_output.weight.clone()
        .map(|value|Tensor::full(value.dims(),0.02,&device).require_grad());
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
        let adjoint=host(streaming.relation_adjoint.take().expect("denoising definition adjoint"));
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
            ("tuple input",model.denoiser.tuple_input.weight.id),
            ("tuple hidden",model.denoiser.tuple_hidden.weight.id),
            ("pair context input",model.denoiser.pair_context_input.weight.id),
        ]{
            let actual=host(actual.get::<2>(id).unwrap_or_else(||panic!("{name} must receive gradients")));
            let expected=host(expected.get::<2>(id).unwrap());
            assert!(actual.iter().any(|value|value.abs()>1e-9),"{name} participates");
            for (&a,&b) in actual.iter().zip(&expected){
                assert!(a.is_finite()&&b.is_finite());assert!((a-b).abs()<1e-3*(1.0+b.abs()),"{name}: {a} != {b}");
            }
        }
        let metrics=host(streaming.denoising_metrics.inner());
        assert_eq!(metrics.len(), JOINT_METRIC_VALUES);
        for row in metrics.chunks_exact(JOINT_METRIC_WIDTH){
            assert!(row[0]>0.0,"actual clean-target circuit loss is active");
            assert!((0.0..=1.0).contains(&row[5]),"corruption noise is recorded");
        }
        config.train.freeze_encoder=true;
        let mut frozen=execute(&config,GradientLifecycle::Streaming);
        assert!(frozen.relation_adjoint.is_none());
        assert!(frozen.source_adjoints.is_none(),"freeze suppresses source surrogates, not projection training");
        assert!(frozen.gradients.take().unwrap().get::<2>(model.encoder.embedding.table.weight.id).is_none(),
            "freeze suppresses the definition encoder surrogate");
    }
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA clean-target corruption regression; requires DRE_TEST_GPU=1"]
fn softened_correct_and_wrong_fields_remain_in_clean_target_loss_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    for wrong in [false,true]{for field in 0..5{
        let (head,plan,layout,context)=fixture(&device,2);
        let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
        let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
        let reference=FieldReference::new(&plan,&context).unwrap();
        let alternatives=raw_alternatives(&context,(0,1),(1,2),1);
        let clean=&alternatives[0];
        let mut values=FieldAssignment{relation:1,endpoints:std::array::from_fn(|endpoint|
            dre_relations::PointerEndpoint{token:clean.tokens[endpoint+1],byte_offset:clean.bytes[endpoint]})};
        if wrong{
            if field==0{values.relation=0;}else{
                values.endpoints[field-1]=*reference.legal_pairs(0).iter()
                    .find(|endpoint|endpoint.token!=clean.tokens[field]).unwrap();
            }
        }
        let mut state=FieldState::from_shown(&plan,&domains,&reference,2,0,&[
            Some(FieldCorruption{values,shown:[true;5],sharpness:[0.65;5]}),None]).unwrap();
        let before=host(state.relation.clone());
        let prediction=head.step(&plan,&plan.tensors(&device),&cache,&context,
            &relation_vectors(2,4,&device),&domains,&state,&reference,None).unwrap().predicted_state();
        advance_training_hidden(&mut state,&prediction,&reference,&[true,true]).unwrap();
        assert_eq!(&host(state.relation.clone())[..2],&before[..2],
            "own predictions do not replace softly shown fields");
        let step=head.step(&plan,&plan.tensors(&device),&cache,&context,
            &relation_vectors(2,4,&device),&domains,&state,&reference,None).unwrap();
        let (mut example,_)=rollout_fixture();example.record.source="webred".into();
        let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
        let gold=[vec![GoldTriplet{label:1,alternatives,evidence:vec![]}]];
        let targets=assigned_events(&documents,&gold,&[vec![0]],&[example],2,0);
        assert!(targets.positive.known.iter().all(|&known|known),
            "softly shown and wrong fields remain included in the complete clean target");
        assert_eq!(targets.empty_counts,vec![0]);
        let loss=document_event_loss(&step,&targets,&documents,1,1.0,0.7);
        let expected=step.raw_event_nll(&targets.positive.tensors(&device),&targets.positive.bytes).sum();
        let value=host(loss.clone().inner())[0];
        assert!(value.is_finite()&&value>0.0,"wrong={wrong}, field={field} retains a clean denoising target");
        assert!((value-host(expected.inner())[0]).abs()<2e-5);
        let gradients=loss.backward();
        let parameter=match field{
            0=>&head.relation_head.weight,
            1=>&head.pointer_head.subject_start_query.weight,
            2=>&head.pointer_head.subject_end_query.weight,
            3=>&head.pointer_head.object_start_query.weight,
            4=>&head.pointer_head.object_end_query.weight,
            _=>unreachable!(),
        };
        let gradient=host(parameter.val().grad(&gradients)
            .expect("clean-target loss trains the field's projection parameters"));
        assert!(gradient.iter().all(|value|value.is_finite()));
        assert!(gradient.iter().any(|value|value.abs()>1e-9),"wrong={wrong}, field={field} must still train");
    }}
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA partial-unknown corruption regression; requires DRE_TEST_GPU=1"]
fn partial_unknown_spare_slots_are_not_corrupted_empty_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let (head,plan,layout,context)=fixture(&device,2);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let first=hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let gold=[vec![GoldTriplet{label:1,alternatives:raw_alternatives(&context,(0,1),(1,2),1),evidence:vec![]}]];
    let (mut example,_)=rollout_fixture();
    for source in ["webred","redfm","sredfm","klue"]{
        example.record.source=source.into();
        for step in 0..32{
            let keys=vec![vec![source_key(&example,step,7,8209)]];
            let (corruptions,_,_)=training_corruptions(&plan,&domains,&reference,&first,&documents,
                &gold,&[vec![0]],std::slice::from_ref(&example),&keys,8209,step,0).unwrap();
            assert!(corruptions[0].is_some()&&corruptions[1].is_none(),"{source} step {step}");
            let state=FieldState::from_shown(&plan,&domains,&reference,2,0,&corruptions).unwrap();
            assert!(state.absent.to_data().try_to_vec_as::<bool>().unwrap()[9..].iter().all(|&absent|absent));
            assert_eq!(host(state.inactive())[1],0.5,"unknown is legal-support ignorance, not EMPTY");
            let targets=assigned_events(&documents,&gold,&[vec![0]],std::slice::from_ref(&example),2,0);
            assert_eq!(targets.empty_counts,vec![0]);
            assert_eq!(targets.constrained_slots(),1);
        }
        let keys=vec![vec![source_key(&example,0,7,8209)]];
        let (corruptions,_,_)=training_corruptions(&plan,&domains,&reference,&first,&documents,
            &[vec![]],&[vec![]],std::slice::from_ref(&example),&keys,8209,0,0).unwrap();
        assert!(corruptions.iter().all(Option::is_none),"negative-only partial labels never imply EMPTY");
    }
    example.record.source="redocred".into();
    let (corruptions,_,_)=training_corruptions(&plan,&domains,&reference,&first,&documents,&gold,
        &[vec![0]],&[example],&[vec![91]],8209,3,0).unwrap();
    let spare=corruptions[1].as_ref().expect("only an exhaustive unmatched slot has an EMPTY target");
    assert!(spare.values.relation==0||spare.shown[0],
        "an exhaustive EMPTY target may be wrong only when its relation was sampled shown");
    assert_eq!(&spare.shown[1..],&[false;4],"EMPTY never invents endpoint observations");
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA indexed corruption resume regression; requires DRE_TEST_GPU=1"]
fn resumed_indexed_corruptions_ignore_mutable_rng_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let (head,plan,layout,context)=fixture(&device,2);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let first=hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let gold=[vec![GoldTriplet{label:1,alternatives:raw_alternatives(&context,(0,1),(1,2),1),evidence:vec![]}]];
    let (example,_)=rollout_fixture();
    let mut all_hidden=false;let mut shown=false;let mut own_prediction=false;
    for step in 0..64{
        let keys=vec![vec![source_key(&example,step,19,8219)]];
        let draw=||training_corruptions(&plan,&domains,&reference,&first,&documents,&gold,
            &[vec![0]],std::slice::from_ref(&example),&keys,8219,step,0).unwrap();
        let (before,enabled,noise)=draw();
        device.seed(9000+step as u64);
        let _=host(Tensor::<1>::random([17],burn::tensor::Distribution::Default,&device));
        let (resumed,resumed_enabled,resumed_noise)=draw();
        assert_eq!(enabled,resumed_enabled);assert_eq!(noise,resumed_noise);
        let depths=training_input_depths(&plan,&documents,&keys,8219,step,&enabled);
        let resumed_depths=training_input_depths(&plan,&documents,&keys,8219,step,&resumed_enabled);
        assert_eq!(depths,resumed_depths,"resume preserves the dedicated prefix stream");
        assert!(depths.iter().zip(&enabled).all(|(&depth,&enabled)|if enabled{(1..dre_relations::triplet_head::TRIPLET_STEPS).contains(&depth)}else{depth==0}));
        all_hidden|=noise[0]==1.0;own_prediction|=enabled[0];
        for (before,after) in before.iter().zip(&resumed){
            match (before,after){
                (Some(before),Some(after))=>{
                    assert_eq!(before.values.relation,after.values.relation);
                    assert_eq!(before.values.endpoints,after.values.endpoints);
                    assert_eq!(before.shown,after.shown);assert_eq!(before.sharpness,after.sharpness);
                    shown|=before.shown.iter().any(|&value|value);
                    if noise[0]==1.0{assert_eq!(before.shown,[false;5]);}
                },
                (None,None)=>{},
                _=>panic!("resumed target corruption eligibility changed"),
            }
        }
        let make_state=|corruptions:&[_]|{
            let mut state=FieldState::from_shown(&plan,&domains,&reference,2,0,corruptions).unwrap();
            advance_training_hidden(&mut state,&first.predicted_state(),&reference,&enabled).unwrap();state
        };
        let before=make_state(&before);let after=make_state(&resumed);
        assert_eq!(before.relation.to_data(),after.relation.to_data());
        assert_eq!(before.byte.to_data(),after.byte.to_data());
        assert_eq!(before.absent.to_data(),after.absent.to_data());
        for (before,after) in before.token.into_iter().zip(after.token){assert_eq!(before.to_data(),after.to_data());}
    }
    assert!(all_hidden&&shown&&own_prediction,"indexed fixtures cover hidden, shown and own-prediction cases");
}

#[test]
fn indexed_input_depths_ignore_document_packing(){
    let packed=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2,3]],5),&[vec![2,2]]).unwrap();
    let separate=SlotPlan::queries(&DocumentLayout::packed(vec![vec![2],vec![3]],3),&[vec![2],vec![2]]).unwrap().with_slot_padding(4);
    let documents=[
        Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        Document{example:1,row:0,document:1,first_token:2,queries:2..4}];
    let repacked=[
        Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        Document{example:1,row:1,document:0,first_token:0,queries:0..2}];
    let mut counts=[0;4];
    for update in 0..128{
        let a=training_input_depths(&packed,&documents,&[vec![101,202]],8219,update,&[true;4]);
        let b=training_input_depths(&separate,&repacked,&[vec![101],vec![202]],8219,update,&[true;8]);
        assert_eq!(&a[..2],&b[..2]);assert_eq!(&a[2..4],&b[4..6]);
        for depth in a{counts[depth]+=1;}
    }
    assert_eq!(counts[0],0);assert!(counts[1..].iter().all(|&count|count>0));
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA shared reverse-prefix regression; requires DRE_TEST_GPU=1"]
fn training_prefixes_match_extraction_and_preserve_completed_documents_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();device.seed(8219);
    let (head,plan,layout,context)=fixture(&device,2);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let relations=relation_vectors(2,4,&device);let slots=plan.tensors(&device);
    let mut extracted=FieldState::hidden(&plan,&domains,&reference,2,0).unwrap();
    let mut training=extracted.clone();
    for depth in 1..dre_relations::triplet_head::TRIPLET_STEPS{
        let prediction=head.step(&plan,&slots,&cache,&context,&relations,&domains,&extracted,&reference,None).unwrap().predicted_state();
        extracted.advance(&prediction,0.5).unwrap();
        if depth==1{advance_training_hidden(&mut training,&prediction,&reference,&[true,true]).unwrap();}
        else{training.advance(&prediction,0.5).unwrap();}
        for (actual,expected) in [(&training.relation,&extracted.relation)]
            .into_iter().chain(training.token.iter().zip(&extracted.token)){
            for (a,b) in host(actual.clone()).into_iter().zip(host(expected.clone())){
                assert!((a-b).abs()<5e-6,"depth {depth}: training/extraction state {a} != {b}");
            }
        }
        assert_eq!(training.byte.to_data(),extracted.byte.to_data());
        assert_eq!(training.absent.to_data(),extracted.absent.to_data());
        assert_eq!(training.input_depth.to_data(),extracted.input_depth.to_data());
        assert_eq!(training.input_depth.clone().reshape([2]).to_data().try_to_vec_as::<i64>().unwrap(),vec![depth as i64;2]);
    }
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let mut seen=BTreeSet::new();
    for update in 0..64{
        let depths=training_input_depths(&plan,&documents,&[vec![917]],8219,update,&[true,true]);
        assert_eq!(depths[0],depths[1]);seen.insert(depths[0]);
        assert_eq!(training_input_depths(&plan,&documents,&[vec![917]],8219,update,&[false,false]),vec![0,0]);
    }
    assert_eq!(seen,(1..dre_relations::triplet_head::TRIPLET_STEPS).collect());
    let previous=training.clone();training.advance(&extracted,0.5).unwrap();
    keep_training_documents(&mut training,previous.clone(),&[false,false]);
    assert_eq!(training.input_depth.to_data(),previous.input_depth.to_data());
    let mut mixed=FieldState::hidden(&plan,&domains,&reference,2,0).unwrap();
    for depth in 1..dre_relations::triplet_head::TRIPLET_STEPS{
        let before=mixed.clone();mixed.advance(&extracted,0.5).unwrap();
        keep_training_documents(&mut mixed,before,&[false,true]);
        assert_eq!(mixed.input_depth.clone().reshape([2]).to_data().try_to_vec_as::<i64>().unwrap(),vec![0,depth as i64]);
    }
    assert_eq!(training.relation.to_data(),previous.relation.to_data());
    assert_eq!(training.byte.to_data(),previous.byte.to_data());
    assert_eq!(training.absent.to_data(),previous.absent.to_data());
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA circuit-only matching inventory regression; requires DRE_TEST_GPU=1"]
fn matching_inventory_unites_aliases_and_matches_direct_circuit_roots_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let (head,plan,layout,context)=fixture(&device,2);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,&device);
    let step=hidden_step(&head,&plan,&cache,&context,&relation_vectors(2,4,&device),&domains,0);
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let mut aliases=raw_alternatives(&context,(0,1),(1,2),1);
    aliases.extend(raw_alternatives(&context,(1,2),(0,1),1));
    aliases.push(aliases[0].clone());
    let gold=[vec![GoldTriplet{label:1,alternatives:aliases,evidence:vec![]}]];
    let (example,mut config)=rollout_fixture();let examples=[example];
    let pool=dre_relations::triplet_head::GpuCandidatePool::new(&plan,0,&device);
    let before=pool.coordinates.to_data();
    let inventory=matching_inventory(&context,&documents,&gold,2);
    assert!(inventory.documents[0].positive[0].iter().all(|aliases|aliases.len()==2));
    assert_eq!(pool.coordinates.to_data(),before,"matching annotations never enter the proposal pool");
    let roots=step.candidate_root_log_ratios(&pool,&inventory.records);
    let branches=roots.dims()[1];
    let (raw,raw_empty)=matching_raw_roots(&inventory,&host(roots.clone()),branches);
    let mut events=RawEvents::default();let mut empty=RawEvents::default();
    for owner in 0..2{
        events.push(owner,&gold[0][0].alternatives,false);
        empty.push(owner,&[alternative([0;5],[0;4])],true);
    }
    let read=|events:&RawEvents,raw|{
        let tensors=events.tensors(&device);
        host(if raw{step.raw_event_root_log_ratios(&tensors,&events.bytes)}
            else{step.token_event_root_log_ratios(&tensors)})
            .chunks_exact(branches).map(|row|row.iter().copied().map(f64::from).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let direct_raw=read(&events,true);let direct_empty=read(&empty,true);
    for (&actual,&expected) in raw.iter().chain(&raw_empty).flatten()
        .zip(direct_raw.iter().chain(&direct_empty).flatten()){
        assert!((actual-expected).abs()<3e-5*(1.0+expected.abs()));
    }
    let data=MatchingDocument{posterior:host(step.prepared().root_log_posterior()).into_iter().map(f64::from).collect(),
        raw:vec![direct_raw],token:vec![read(&events,false)],raw_empty:direct_empty,
        token_empty:read(&empty,false),exhaustive:true};
    for pointer in [0.4,1.0]{for empty_weight in [0.0,0.7]{
        config.train.pointer_loss_weight=pointer;config.train.empty_loss_weight=empty_weight;
        let expected=(0..2).min_by(|&a,&b|data.objective(&[a],pointer,empty_weight)
            .total_cmp(&data.objective(&[b],pointer,empty_weight))).unwrap();
        let assignment=matching(&config,&step,&documents,&gold,&examples,2,&inventory,&roots).unwrap();
        assert_eq!(assignment,vec![vec![expected]]);
        let targets=assigned_events(&documents,&gold,&assignment,&examples,2,0);
        let actual=host(document_event_loss(&step,&targets,&documents,1,pointer,empty_weight))[0];
        assert!((f64::from(actual)-data.objective(&assignment[0],pointer,empty_weight)).abs()<3e-5);
    }}
}

#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA boundary-mask circuit gradients; requires DRE_TEST_GPU=1"]
fn source_boundary_mask_trains_exact_complement_without_unknown_or_duplicate_targets_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(8231);
    let (mut example,mut config)=rollout_fixture();
    example.record.source="webred".into();example.output_schema="webred".into();
    config.ontology.labels=vec!["NO_RELATION".into(),"webred:P1".into(),"webred:P2".into()];
    super::super::exp004_tests::refresh_schemas(&mut config);
    example.record.relations[0].label="webred:P1".into();
    example.record.relations[0].metadata=serde_json::json!({"candidate_label":"webred:P1"});
    let tokens=example.tokenized.len();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]],tokens),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(&device);
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,3,0,&device);
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let forward=||{
        let source=Tensor::<3>::from_data(TensorData::new((0..tokens*4)
            .map(|index|(index as f32*0.19).sin()).collect::<Vec<_>>(),[1,tokens,4]),&device).require_grad();
        let context=SourcePointerContext::new(&plan,source.clone(),&[SourcePointerDocument{
            row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets,
        }],head.pointer_head.none.val()).unwrap();
        let cache=head.prepare(source.clone(),source.clone(),&layout);
        let step=hidden_step(&head,&plan,&cache,&context,&relation_vectors(3,4,&device),&domains,0);
        (source,context,step)
    };
    let (source,context,step)=forward();
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2}];
    let a=RawSpan{start:1,end:4};let b=RawSpan{start:14,end:18};let wrong=RawSpan{start:0,end:5};
    let mut pool=source_pool(&plan,&context,&[
        TripletValue::Empty,
        TripletValue::Fact{subject:wrong,relation:1,object:b},
        TripletValue::Fact{subject:a,relation:1,object:b},
        TripletValue::Fact{subject:a,relation:2,object:b},
    ]);
    let truth=source_truth(&documents,std::slice::from_ref(&example),&config,2,&device).unwrap();
    let partial=partial_negative_events(&context,&documents,&truth,&[vec![0]],&[1],2,1);
    assert_eq!(partial.group_count,0);
    assert_eq!(source_false_masks(&pool,&truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![false,true,false,false,false,true,false,false]);
    let loss=source_false_tuple_loss(&step,&pool,&truth,&partial,1);
    let value=host(loss.clone().inner())[0];
    assert!(value.is_finite()&&value>0.0,"legal source-false event has nonzero complement loss: {value}");
    let valid_before=pool.valid.clone().int().sum().to_data();
    pool.append(dre_relations::gpu_sampling::GpuTupleProposals{coordinates:pool.coordinates.clone(),
        byte_offsets:pool.byte_offsets.clone(),raw_spans:pool.raw_spans.clone(),valid:pool.valid.clone(),
        rejection_reasons:Tensor::zeros(pool.valid.dims(),&device)});
    assert_eq!(pool.valid.clone().int().sum().to_data(),valid_before,"duplicate proposals never add targets");
    assert!((host(source_false_tuple_loss(&step,&pool,&truth,&partial,1).inner())[0]-value).abs()<2e-6);
    let gradients=loss.backward();
    let actual_source=host(source.grad(&gradients).expect("boundary loss source gradient"));
    let actual_relation=host(head.joint_circuit.relation_projection.weight.val().grad(&gradients).unwrap());
    assert!(actual_source.iter().any(|value|value.abs()>1e-10));
    assert!(actual_relation.iter().any(|value|value.abs()>1e-10));
    let (source,context,step)=forward();
    let mut events=RawEvents::default();
    let aliases=raw_alternatives(&context,(wrong.start,wrong.end),(b.start,b.end),1);
    for owner in 0..2{events.push(owner,&aliases,false);}
    let expected=tuple_complement_nll(step.raw_event_nll(&events.tensors(&device),&events.bytes)).mean();
    assert!((host(expected.clone().inner())[0]-value).abs()<3e-5);
    let gradients=expected.backward();
    for (actual,expected) in [
        (actual_source,host(source.grad(&gradients).unwrap())),
        (actual_relation,host(head.joint_circuit.relation_projection.weight.val().grad(&gradients).unwrap())),
    ]{
        for (&actual,&expected) in actual.iter().zip(&expected){
            assert!(actual.is_finite()&&expected.is_finite());
            assert!((actual-expected).abs()<5e-4*(1.0+expected.abs()),"{actual} != boundary-only adjoint {expected}");
        }
    }
}

/// Frozen per-document reduction/exclusion order from the pre-batching implementation.
#[cfg(feature="cuda")]
fn source_false_tuple_loss_reference(step:&dre_relations::TripletStep,pool:&dre_relations::triplet_head::GpuCandidatePool,
    truth:&[SourceTruth],partial:&PartialNegativeEvents,logical_documents:usize)->Tensor<1>{
    let device=step.hidden.device();let width=pool.capacity();
    let explicit=Tensor::cat(vec![partial.owners.clone().cast(burn::tensor::IntDType::I64).reshape([partial.group_count,1]),
        partial.values.clone()],1);
    let mut loss=Tensor::zeros([1],&device);
    for document in truth{
        let (known,real)=source_false_masks(pool,document);let values=pool_values(pool,document);
        let count=document.owners*width;
        let owners=Tensor::<1,Int>::arange(document.first_owner as i64..(document.first_owner+document.owners) as i64,&device)
            .reshape([document.owners,1]).expand([document.owners,width]).reshape([count]);
        let duplicate=table_membership::<6>(Tensor::cat(vec![owners.clone().cast(burn::tensor::IntDType::I64).reshape([count,1]),values.clone()],1),&explicit)
            .reshape([document.owners,width]);
        let selected=dre_relations::triplet_head::CompactIndices::from_mask(known.bool_and(duplicate.bool_not()));
        if selected.count==0{continue;}
        let indices=selected.indices;let n=selected.count;
        let rows=values.select(0,indices.clone());let owners=owners.select(0,indices.clone());
        let relations=rows.clone().slice([0..n,4..5]).reshape([n]).cast(burn::tensor::IntDType::I32);
        let losses=tuple_complement_nll(step.selected_raw_tuple_nll(pool.sampling_source_for_step(step),&owners,&relations,&rows.slice([0..n,0..4])));
        let real=real.reshape([count]).select(0,indices);let other=real.clone().bool_not();
        let real_count=real.clone().float().sum();let other_count=other.clone().float().sum();
        let groups=real_count.clone().greater_elem(0.0).float()+other_count.clone().greater_elem(0.0).float();
        loss=loss+(losses.clone().mask_fill(real.bool_not(),0.0).sum()/real_count.clamp_min(1.0)
            +losses.mask_fill(other.bool_not(),0.0).sum()/other_count.clamp_min(1.0))/groups.clamp_min(1.0);
    }
    loss/logical_documents.max(1) as f64
}

#[cfg(feature="cuda")]
fn source_false_parity_ontology()->OntologyConfig{
    OntologyConfig::from_native_labels(["NO_RELATION","webred:P1198","webred:P3000","redocred:P17","redocred:P19"]
        .into_iter().map(str::to_owned).collect()).expect("audited native definitions for the source-loss parity fixture")
}



#[cfg(feature="cuda")]
#[test]
#[ignore="Controlled CUDA flat compaction/loss/source-and-parameter adjoint parity; requires DRE_TEST_GPU=1"]
fn batched_source_false_matches_reference_with_explicit_groups_padding_and_gradients_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();device.seed(18234);
    let (original,mut config)=rollout_fixture();
    config.ontology=source_false_parity_ontology();
    super::super::exp004_tests::refresh_schemas(&mut config);
    let label=|schema:&str,name:&str|crate::schema_domain::native_label_index(&config,schema,name).expect("audited native fixture class");
    let (w1,w2,r1,r2)=(label("webred","webred:P1198"),label("webred","webred:P3000"),label("redocred","redocred:P17"),label("redocred","redocred:P19"));
    let mut web=original.clone();web.record.source="webred".into();web.output_schema="webred".into();
    web.record.relations[0].label="webred:P1198".into();web.gold[0].label=w1;
    let mut negative=web.record.relations[0].clone();negative.label="NO_RELATION".into();
    negative.metadata=serde_json::json!({"candidate_label":"webred:P3000","num_pos_raters":0,"num_raters":2});web.record.relations.push(negative);
    let mut red=original;red.record.source="redocred".into();red.output_schema="redocred".into();
    red.record.relations[0].label="redocred:P17".into();red.gold[0].label=r1;
    let mut unknown=web.clone();unknown.record.relations.clear();unknown.gold.clear();unknown.candidate_pairs.clear();
    let examples=[web,red,unknown];let tokens=examples[0].tokenized.len();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens];3],tokens),&device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2],vec![3],vec![1]]).unwrap();
    let slots=plan.slots_per_row();
    let documents=[Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        Document{example:1,row:1,document:0,first_token:0,queries:0..3},
        Document{example:2,row:2,document:0,first_token:0,queries:0..1}];
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(&device);
    let domains=crate::schema_domain::relation_domains(&config,&plan,&[(0,0,"webred"),(1,0,"redocred"),(2,0,"webred")],&device).unwrap();
    let offsets=examples[0].tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let a=RawSpan{start:1,end:4};let b=RawSpan{start:14,end:18};let wrong=RawSpan{start:0,end:5};
    struct Collect<'a>{gradients:&'a GradientsParams,values:BTreeMap<u64,Option<Vec<f32>>>}
    impl ModuleVisitor for Collect<'_>{
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
            self.values.insert(param.id.val(),self.gradients.get::<D>(param.id).map(host));
        }
    }
    let evaluate=|reference:bool|{
        let source=Tensor::<3>::from_data(TensorData::new((0..3*tokens*4).map(|index|(index as f32*0.19).sin())
            .collect::<Vec<_>>(),[3,tokens,4]),&device).require_grad();
        let descriptions=examples.iter().enumerate().map(|(row,example)|SourcePointerDocument{
            row,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}).collect::<Vec<_>>();
        let context=SourcePointerContext::new(&plan,source.clone(),&descriptions,head.pointer_head.none.val()).unwrap();
        let cache=head.prepare(source.clone(),source.clone(),&layout);
        let step=hidden_step(&head,&plan,&cache,&context,&relation_vectors(config.ontology.labels.len(),4,&device),&domains,0);
        let mut pool=source_pool(&plan,&context,&[TripletValue::Empty,
            TripletValue::Fact{subject:wrong,relation:w1,object:b},TripletValue::Fact{subject:a,relation:w1,object:b},
            TripletValue::Fact{subject:a,relation:w2,object:b},TripletValue::Fact{subject:b,relation:w1,object:a},
            TripletValue::Fact{subject:a,relation:r1,object:b},TripletValue::Fact{subject:a,relation:r2,object:b},
            TripletValue::Fact{subject:wrong,relation:r2,object:b}]);
        let width=pool.capacity();let mut valid=vec![true;plan.batch()*slots*width];valid[width+3]=false;
        pool.valid=Tensor::from_data(TensorData::new(valid,[plan.batch()*slots,width]),&device);
        let truth=source_truth(&documents,&examples,&config,slots,&device).unwrap();
        let partial=partial_negative_events(&context,&documents,&truth,&[vec![0],vec![0],Vec::new()],&[2,3,1],slots,7);
        assert_eq!(partial.document_groups.len(),3);assert_eq!(partial.document_groups[0].len(),1);
        assert!(partial.document_groups[1].is_empty()&&partial.document_groups[2].is_empty());
        let loss=if reference{source_false_tuple_loss_reference(&step,&pool,&truth,&partial,7)}
            else{source_false_tuple_loss(&step,&pool,&truth,&partial,7)};
        let value=host(loss.clone().inner())[0];let gradients=loss.backward();
        let source_gradient=host(source.grad(&gradients).expect("source false source adjoint"));
        let parameters=GradientsParams::from_grads(gradients,&head);
        let mut visitor=Collect{gradients:&parameters,values:BTreeMap::new()};head.visit(&mut visitor);
        (value,source_gradient,visitor.values)
    };
    let (expected,expected_source,expected_parameters)=evaluate(true);
    let (actual,actual_source,actual_parameters)=evaluate(false);
    // FP32 indexed sums and batched event contractions change reduction order,
    // not masks/events/weights; compare finite scalar and every adjoint, not bits.
    let close=|actual:f32,expected:f32|{
        assert!(actual.is_finite()&&expected.is_finite());
        assert!((actual-expected).abs()<=1e-7+2e-4*expected.abs(),"{actual} != {expected}");
    };
    assert!(expected>0.0);close(actual,expected);
    assert!(expected_source.iter().any(|value|value.abs()>1e-9));
    for (&actual,&expected) in actual_source.iter().zip(&expected_source){close(actual,expected);}
    assert_eq!(actual_parameters.len(),expected_parameters.len());
    let mut nonzero=0;
    for (id,expected) in expected_parameters{
        let actual=actual_parameters.get(&id).expect("same parameter ids");
        assert_eq!(actual.is_some(),expected.is_some(),"same active parameters (AdamW decay eligibility)");
        if let (Some(actual),Some(expected))=(actual,expected){
            assert_eq!(actual.len(),expected.len());
            nonzero+=usize::from(expected.iter().any(|value|value.abs()>1e-9));
            for (&actual,&expected) in actual.iter().zip(&expected){close(actual,expected);}
        }
    }
    assert!(nonzero>0,"parameter adjoints were actually compared");
}
