//! Opt-in CUDA proof of the actual production objective and extraction path.
use super::*;
use burn::nn::Initializer;
use crate::extract::{EntityMentions,Extractor,SpanInput};

fn nonzero_module_gradient(module:&impl Module,gradients:&GradientsParams)->bool {
    struct Check<'a> {gradients:&'a GradientsParams,nonzero:bool}
    impl ModuleVisitor for Check<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if let Some(gradient)=self.gradients.get::<D>(param.id) {
                let values=gradient.to_data().try_to_vec_as::<f32>().unwrap();
                assert!(values.iter().all(|value|value.is_finite()));
                self.nonzero|=values.iter().any(|value|*value!=0.0);
            }
        }
    }
    let mut check=Check {gradients,nonzero:false};module.visit(&mut check);check.nonzero
}

#[test]
#[ignore = "real CUDA learned-policy training/extraction; requires DRE_TEST_GPU=1"]
fn learned_policy_production_updates_and_grounded_extraction_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let (files,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let mut base=RelationExtractorConfig::for_tokenizer(TextConfig::new(files.model_file_name(),tokenizer.model_sha256_hex(),tokenizer.vocab_size()),
        OntologyConfig::new(vec!["NO_RELATION".into(),"redocred:r".into()],"NO_RELATION".into()));
    base.encoder.embedding.embedding_dim=16;
    base.encoder.backbone.lngram.routes=1;base.encoder.backbone.lngram.bits_per_route=2;base.encoder.backbone.lngram.memory_dim=4;
    base.encoder.backbone.swiglu.d_ff=1024;
    base.denoiser.source_queries.minimum=2;base.denoiser.source_queries.density_numerator=1;base.denoiser.source_queries.density_denominator=4096;
    base.guidance.constraint_specs.clear();base.guidance.energy_enabled=false;base.train.energy_rank_weight=0.0;
    base.encoder.backbone=base.encoder.backbone.clone().with_shared_operator_settings();
    base.mention_head=Some(dre_relations::mention_head::MentionHeadConfig::new(8));
    let config=base;
    let entity=|id,start,text:&str,kind:&str|crate::data::Entity {id,
        mentions:vec![crate::data::Span {start,end:start+text.len(),text:text.into(),annotation_surfaceform:None}],
        entity_type:kind.into(),source_id:None};
    let record=crate::data::Record {id:"learned-policy-smoke".into(),text:"AB".into(),
        entities:vec![entity(0,0,"A","PER"),entity(1,1,"B","ORG")],
        relations:vec![crate::data::Relation {subject:0,object:1,label:"redocred:r".into(),
            evidence:Vec::new(),evidence_granularity:None,metadata:serde_json::Value::Null}],
        language:"en".into(),source:"redocred".into(),split:"train".into(),licence:"fixture".into(),
        annotation_quality:"human".into(),text_origin:"released_raw_text".into(),
        source_id:None,source_title:None,converter_version:"learned-policy-smoke".into()};
    record.validate().unwrap();
    let labels=config.ontology.labels.iter().cloned().enumerate().map(|(index,label)|(label,index)).collect();
    let example=super::super::production_data::prepare_example(record,&tokenizer,&labels,4096).unwrap().unwrap();
    let frozen=serde_json::to_vec(&example.record).unwrap();
    let plain=gpu_device();let device=plain.clone().autodiff();device.seed(20261026);
    let mut model=config.init(&device).unwrap();model.visit(&mut InitializeParameters);
    // These source-independent fixture weights expose all legal short spans and distinct groups.
    // No annotated span, entity ID or relation is inserted into the production bank.
    let head=model.mention_head.as_mut().unwrap();
    head.output.weight=Initializer::Zeros.init(head.output.weight.val().dims(),&device);
    head.output.bias=Some(Initializer::Constant {value:20.0}.init([1],&device));
    model.same_entity_linker.output.weight=Initializer::Zeros.init(model.same_entity_linker.output.weight.val().dims(),&device);
    model.same_entity_linker.output.bias=Some(Initializer::Constant {value:-10.0}.init([1],&device));
    model.denoiser.relation_head.weight=Initializer::Zeros.init(model.denoiser.relation_head.weight.val().dims(),&device);
    model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_floats([0.0,8.0],&device)));
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();
    let mut seen=[false;3];let mut consumed=0u64;
    for step in 0..2 {
        let started=Instant::now();device.seed(seed(20261026,step,0));
        let limits=ProductionOptions::default().packing_limits(&config);
        let plans=phase2_plans(std::slice::from_ref(&example),&config,&limits,step,20261026).unwrap();
        assert_eq!(plans.len(),1);
        let objective=phase2_objective(&model,&config,std::slice::from_ref(&example),&plans[0],step,20261026,consumed,0,3,1,&device).unwrap();
        let total=objective.total.clone();
        let losses=host(Tensor::cat(vec![total.clone().inner(),objective.joint_nll.inner(),objective.mention.inner(),
            objective.duplicate_fact.inner(),objective.refinement_action.inner(),objective.refinement_baseline.inner()],0));
        assert!(losses.iter().all(|value|value.is_finite()));
        let rounds=host(objective.joint_round_metrics.inner().reshape([JOINT_METRIC_VALUES]));
        let gradients=GradientsParams::from_grads(total.backward(),&model);
        for (seen,nonzero) in seen.iter_mut().zip([nonzero_module_gradient(&model.mention_selection,&gradients),
            nonzero_module_gradient(&model.output_selection,&gradients),nonzero_module_gradient(&model.denoiser.refinement_actions,&gradients)]) {*seen|=nonzero;}
        let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);
        assert!(norm.is_finite()&&norm>0.0);
        model=optimizer.step(1e-4,model,gradients);consumed+=objective.tokens as u64;
        assert_eq!(serde_json::to_vec(&example.record).unwrap(),frozen);
        eprintln!("{}",json!({"kind":"learned_policy_cuda_update","step":step+1,"losses":losses,
            "gradient_norm":norm,"new_module_nonzero_gradients":seen,"rounds":joint_round_report(&rounds.iter().map(|&value|f64::from(value)).collect::<Vec<_>>().try_into().unwrap()),
            "seconds":started.elapsed().as_secs_f64(),"tokens":objective.tokens,"slots":objective.slots}));
    }
    assert!(seen.into_iter().all(|value|value),"every new policy module must receive real nonzero production gradients");
    let (_,tokenizer)=TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
    let extractor=Extractor::new(config.clone(),model.valid(),tokenizer,plain).unwrap();
    let provided=[EntityMentions {id:"a".into(),mentions:vec![SpanInput {start_byte:0,end_byte:1}]},
        EntityMentions {id:"b".into(),mentions:vec![SpanInput {start_byte:1,end_byte:2}]}];
    for mode in [ExtractionMode::ProposedEntities,ExtractionMode::ProvidedEntities] {
        let supplied=matches!(mode,ExtractionMode::ProvidedEntities).then_some(provided.as_slice());
        let extraction=extractor.extract_mode("learned-policy-smoke",b"AB",supplied,mode).unwrap();
        crate::extract::verify_grounding(&extraction.output,&dre_text::SourceText::new("AB")).unwrap();
        assert!(extraction.output.relations.iter().all(|relation|relation.predicate_id=="redocred:r"));
        eprintln!("{}",json!({"kind":"learned_policy_cuda_extraction","mode":mode,
            "counts":crate::eval::modes::extraction_counts(&example,&extraction,&config),"steps":extraction.step_checks.len()}));
    }
}
