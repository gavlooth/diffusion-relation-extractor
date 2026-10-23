//! CPU acceptance of the actual A5 objective, discrete bank substitution, and replayable streams.
use super::*;
use crate::mentions_first::{PredictedEntity,PredictedEntityBank,MentionBankCounts};
use dre_relations::same_entity::LinkBatch;

fn host_bank(example:&ProductionExample,device:&Device)->(Vec<PackedDocument>,SourcePointerContext,PredictedEntityBank) {
    let tokens=example.tokenized.len();let layout=DocumentLayout::one_document_per_row(&[tokens],tokens);
    let spans=[(1,4),(14,18)];
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let source=SlotPlan::queries(&layout,&[vec![2]]).unwrap();
    let context=SourcePointerContext::new_padded(&source,Tensor::zeros([1,tokens,4],device),
        &[SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],Tensor::zeros([4],device),32).unwrap();
    let entities=spans.iter().map(|&(start,end)| {
        let [start,end]=context.span_endpoints(0,0,start,end)[0];Entity::provided(vec![dre_relations::TokenSpan::new(start.token,end.token+1)])
    }).collect();
    let documents=vec![vec![DocumentEntities {entities}]];
    let plan=SlotPlan::new(&layout,&documents,&Candidates::AllOrderedPairs).unwrap();
    let bank=PredictedEntityBank {documents,entities:spans.iter().enumerate().map(|(entity,&span)|PredictedEntity {
        row:0,document:0,entity,id:format!("predicted_{entity}"),mentions:vec![span]}).collect(),mentions:Vec::new(),
        linked_entities_before_cap:vec![vec![2]],
        link_batch:LinkBatch::within_documents(Vec::new()).unwrap(),link_logits:Tensor::zeros([0],device),plan,counts:MentionBankCounts::default()};
    (vec![PackedDocument {example:0,row:0,document:0,first_token:0,queries:0..2,provided:false}],context,bank)
}

#[test]
fn exp004_a5_predicted_bank_inputs_never_include_missing_gold_or_gold_metadata_cpu() {
    let (example,_)=super::super::exp004_tests::example();let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let step=(0..100).find(|&step|!refinement_rng::gold_bank(&example,17,step,0,0)).unwrap();
    let mut result=JointObjective::zero_rounds(&device,0,10);
    let (inputs,supplied)=mixed_bank(std::slice::from_ref(&example),&documents,&context,&bank,17,step,0,0,&mut result);
    assert_eq!(result.proposed_documents,1);assert_eq!(result.provided_documents,0);
    assert_eq!(inputs[0][0].entities.len(),2,"the missing gold Bob is not inserted into predicted episodes");
    assert!(supplied.iter().all(|entity|entity.facts.is_none()&&entity.id.starts_with("predicted_")));
    let signature=supplied.iter().map(|entity|(entity.entity,entity.id.clone(),entity.mentions.clone())).collect::<Vec<_>>();
    let mut changed=example.clone();changed.record.entities.reverse();changed.record.relations.clear();changed.gold.clear();
    let (_,replayed)=mixed_bank(&[changed],&documents,&context,&bank,17,step,0,0,&mut JointObjective::zero_rounds(&device,0,10));
    assert_eq!(signature,replayed.iter().map(|entity|(entity.entity,entity.id.clone(),entity.mentions.clone())).collect::<Vec<_>>(),
        "released annotations may change loss labels, never predicted bank features");
    let gold_step=(0..100).find(|&step|refinement_rng::gold_bank(&example,17,step,0,0)).unwrap();
    let (gold,_)=mixed_bank(&[example],&documents,&context,&bank,17,gold_step,0,0,&mut JointObjective::zero_rounds(&device,0,10));
    assert_eq!(gold[0][0].entities.len(),3,"only designated episodes substitute the legal gold bank");
}

#[test]
fn exp004_a5_partial_pairs_and_proposal_failures_remain_unknown_cpu() {
    let (mut example,config)=super::super::exp004_tests::example();example.record.source="klue".into();
    example.gold.retain(|gold|gold.label!=config.no_relation_label());let device=Device::ndarray();
    let (documents,context,bank)=host_bank(&example,&device);
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:0,document:0,entity:entity.entity,id:entity.id.clone(),mentions:entity.mentions.clone(),facts:None}).collect::<Vec<_>>();
    let documents=pair_documents(&documents,&bank.plan);
    let observed=bank_observations(&bank.plan,&context,&supplied).unwrap();
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&bank.plan,&context,&supplied,&observed,
        &mut JointObjective::zero_rounds(&device,0,10)).annotations;
    assert_eq!(targets.labels(0),&[1]);assert_eq!(targets.relation_weight(1),0.0,"unrated reverse pair is not NO_RELATION");
    let mut shifted=supplied.clone();shifted[0].mentions.insert(0,(0,5));
    let observed=bank_observations(&bank.plan,&context,&shifted).unwrap();
    let targets=pair_targets(&config,std::slice::from_ref(&example),&documents,&bank.plan,&context,&shifted,&observed,
        &mut JointObjective::zero_rounds(&device,0,10));
    assert_eq!(targets.annotations.labels(0),&[1],"a linked bank entity still contains a legitimate gold alias");
    assert_eq!(targets.coupling.relation_weight(0),0.0,"an unannotated supplied byte span is not a gold coupling target, even inside the same token interval");
    let mut missed=supplied;missed[1].mentions=vec![(0,5)];
    let mut result=JointObjective::zero_rounds(&device,0,10);
    let observed=bank_observations(&bank.plan,&context,&missed).unwrap();
    let targets=pair_targets(&config,&[example],&documents,&bank.plan,&context,&missed,&observed,&mut result).annotations;
    assert!((0..2).all(|query|targets.relation_weight(query)==0.0));assert_eq!(result.unavailable,1);
}

#[test]
fn exp004_a5_dropped_entity_makes_gold_unavailable_even_when_no_pair_survives_cpu() {
    let (example,config)=super::super::exp004_tests::example();let device=Device::ndarray();
    let (documents,context,mut bank)=host_bank(&example,&device);
    bank.documents[0][0].entities.truncate(1);bank.entities.truncate(1);
    let layout=DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len());
    let plan=SlotPlan::new(&layout,&bank.documents,&Candidates::AllOrderedPairs).unwrap();
    let documents=pair_documents(&documents,&plan);
    let supplied=bank.entities.iter().map(|entity|ProvidedEntity {row:0,document:0,entity:entity.entity,id:entity.id.clone(),
        mentions:entity.mentions.clone(),facts:None}).collect::<Vec<_>>();
    let mut result=JointObjective::zero_rounds(&device,0,10);
    let targets=pair_targets(&config,&[example.clone()],&documents,&plan,&context,&supplied,&[],&mut result).annotations;
    assert_eq!(plan.slot_count(),0);assert_eq!(targets.tensors(&device).weights.dims(),[1,0]);
    assert_eq!(result.unavailable,example.record.relations.len());
    assert_eq!(result.supervised,0,"dropping a gold endpoint must not generate a negative relation target");
}

#[test]
fn exp004_a5_pair_padding_is_independent_for_unequal_rows_and_reuses_128_slot_shapes_cpu() {
    let device=Device::ndarray();
    let layout=DocumentLayout::packed(vec![vec![3],vec![3],vec![]],3);
    let document=|count|DocumentEntities {entities:(0..count).map(|_|Entity::provided(vec![dre_relations::TokenSpan::new(0,1)])).collect()};
    let banks=vec![vec![document(32)],vec![document(2)],vec![]];
    let plans=(0..2).map(|row|pair_row_plan(&layout,&banks,row).unwrap()).collect::<Vec<_>>();
    assert_eq!(plans.iter().map(SlotPlan::slots_per_row).collect::<Vec<_>>(),vec![1024,128]);
    let real=plans.iter().map(SlotPlan::slot_count).sum::<usize>();
    let padded=plans.iter().map(SlotPlan::slots_per_row).sum::<usize>();
    assert_eq!(real,994);assert!(padded<real+2*dre_relations::PAIR_SLOT_GRANULE);
    assert_eq!(dre_relations::pair_axis_bucket(0),0);
    assert_eq!(dre_relations::pair_axis_bucket(128),128);
    assert_eq!(dre_relations::pair_axis_bucket(129),256);
    assert_eq!(plans[1].tensors(&device).slot_valid.dims()[1],128);
    assert_eq!(pair_row_plan(&layout,&banks,2).unwrap().slots_per_row(),0,"empty execution rows allocate no pair slots");
}

#[test]
fn exp004_a5_bank_mix_and_global_action_streams_replay_across_retry_resume_cpu() {
    let (example,mut config)=super::super::exp004_tests::example();config.denoiser.refinement_steps=10;
    config.train.refinement_exploration_probability=0.5;
    let device=Device::ndarray();let (documents,_,bank)=host_bank(&example,&device);
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[example.tokenized.len()],example.tokenized.len()),&[vec![2]]).unwrap();
    let before=refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&plan,23,7,0,3,&device);
    let after=refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&bank.plan,23,7,3,10,&device);
    let mut unrelated=StdRng::seed_from_u64(123);
    for _ in 0..100 {let _:u64=rand::Rng::random(&mut unrelated);}
    assert_eq!(host(before.clone()),host(refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&plan,23,7,0,3,&device)));
    assert_eq!(host(after),host(refinement_rng::window_flips(&config,std::slice::from_ref(&example),&documents,&bank.plan,23,7,3,10,&device)));
    assert_eq!(before.dims()[0],2,"no outcome stream crosses the layout change");
    let mut counts=[0;2];
    for occurrence in 0..4096 {
        let early=refinement_rng::gold_bank(&example,17,23,occurrence,999_999);
        let late=refinement_rng::gold_bank(&example,17,23,occurrence,1_000_000);
        assert!(!late||early);counts[0]+=usize::from(early);counts[1]+=usize::from(late);
        assert_eq!(early,refinement_rng::gold_bank(&example,17,23,occurrence,999_999));
    }
    assert!((1900..2200).contains(&counts[0]));assert!((900..1150).contains(&counts[1]));
}

fn any_gradient(module:&impl Module,gradients:&GradientsParams)->bool {
    struct Visitor<'a> {gradients:&'a GradientsParams,nonzero:bool}
    impl ModuleVisitor for Visitor<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            if let Some(gradient)=self.gradients.get::<D>(param.id) {
                let values=host(gradient);assert!(values.iter().all(|value|value.is_finite()));
                self.nonzero|=values.iter().any(|&value|value!=0.0);
            }
        }
    }
    let mut visitor=Visitor {gradients,nonzero:false};module.visit(&mut visitor);visitor.nonzero
}

fn full_fixture(device:&Device)->(ProductionExample,RelationExtractorConfig,RelationExtractor,PlannedMicrobatch) {
    device.seed(9401);let (mut example,mut old)=super::super::exp004_tests::example();
    old.encoder.backbone.lngram.routes=1;old.encoder.backbone.lngram.bits_per_route=2;old.encoder.backbone.lngram.memory_dim=4;
    old.denoiser.source_queries.minimum=2;old.denoiser.source_queries.density_numerator=1;old.denoiser.source_queries.density_denominator=4096;
    old.denoiser.circuit_states=2;old.guidance.energy_enabled=false;old.train.energy_rank_weight=0.0;
    // The same three committed updates all exercise the seven-call supplied relation layout.
    example.record.id=(0..10000).map(|index|format!("a5-cpu-updates-{index}")).find(|id| {
        let mut candidate=example.clone();candidate.record.id=id.clone();(0..3).all(|step|refinement_rng::gold_bank(&candidate,17,step,0,0))
    }).unwrap();
    let mention=dre_relations::mention_head::MentionHeadConfig::new(2).with_score_threshold(1e9);
    let config=old.grow_a4(mention,0).unwrap();
    let encoder=old.encoder.init(device).unwrap();let (encoder,_)=encoder.grow_a4(&old.encoder,device).unwrap();
    let mut model=config.init(device).unwrap();model.encoder=encoder;
    model.pairs=pair_parameters_for_phase(model.pairs,2);
    // Retained spans are absent in this fixture, so the predicted bank cannot accidentally grow pair count.
    model.refinement_decider.acceptance_output.bias=Some(Param::from_tensor(Tensor::full([8],-1000.0,device)));
    model.visit(&mut InitializeParameters);
    let physical=PlannedMicrobatch {placement:vec![vec![0]],tokens:example.tokenized.len(),slots_per_row:2,oversized_document:false};
    (example,config,model,physical)
}

fn forward(model:&RelationExtractor,config:&RelationExtractorConfig,example:&ProductionExample,physical:&PlannedMicrobatch,
    step:usize,consumed:u64,device:&Device)->JointObjective {
    device.seed(seed(17,step,0));
    phase2_objective(model,config,std::slice::from_ref(example),physical,step,17,consumed,0,3,1,device).unwrap()
}

#[test]
fn exp004_a5_pair_rollouts_keep_second_source_row_documents_and_gradients_cpu() {
    let device=Device::ndarray().autodiff();let (first,config,model,mut physical)=full_fixture(&device);
    let mut second=first.clone();
    second.record.id=(0..10000).map(|index|format!("a5-second-row-{index}")).find(|id| {
        let mut candidate=second.clone();candidate.record.id=id.clone();
        refinement_rng::gold_bank(&candidate,17,0,1,0)
    }).unwrap();
    physical.placement=vec![vec![0],vec![1],vec![],vec![]];
    let objective=phase2_objective(&model,&config,&[first,second],&physical,0,17,0,0,3,2,&device).unwrap();
    assert_eq!(objective.provided_documents,2);assert_eq!(objective.proposed_documents,0);
    assert_eq!(objective.slots,16,"four source queries plus two independent six-pair gold rows");
    assert_eq!(objective.unavailable,0);
    assert!(host(objective.total.clone())[0].is_finite());
    let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
    assert!(any_gradient(&model.encoder,&gradients));
    assert!(any_gradient(&model.denoiser,&gradients));
    assert!(any_gradient(&model.fact_output_decider,&gradients));
}

#[test]
fn exp004_a5_training_updates_are_finite_replay_and_train_new_blocks_cpu() {
    let device=Device::ndarray().autodiff();let (example,config,mut model,physical)=full_fixture(&device);
    let mut optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();let mut consumed=0;
    for step in 0..2 {
        let objective=forward(&model,&config,&example,&physical,step,consumed,&device);
        let losses=host(Tensor::cat(vec![objective.total.clone(),objective.relation.clone(),objective.pointer.clone(),objective.mention.clone()],0));
        assert!(losses.iter().all(|value|value.is_finite())&&losses.iter().all(|&value|value>0.0),"{losses:?}");
        assert_eq!(objective.acceptance_known.len(),10);assert_eq!(objective.outcome_known[2],[[0;6];2]);
        assert!((0..3).all(|round|objective.acceptance_known[round][0]==0&&objective.acceptance_known[round][3]==0));
        assert!((3..10).all(|round|objective.acceptance_known[round][1..3]==[0;2]));
        let gradients=GradientsParams::from_grads(objective.total.backward(),&model);
        assert!(any_gradient(model.mention_head.as_ref().unwrap(),&gradients));assert!(any_gradient(&model.denoiser,&gradients));
        for index in dre_encoder::A5_NEW_BLOCKS {
            let block=&model.encoder.backbone.stages[index];
            assert!(any_gradient(&block.ohc,&gradients),"new wrapper {} learns on the first call",index+1);
            if step>0 {assert!(any_gradient(&block.operator,&gradients),"new operator {} learns after its first update",index+1);}
        }
        let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);assert!(norm.is_finite()&&norm>0.0);
        consumed+=objective.tokens as u64;
        model=optimizer.step(1e-4,model,gradients);
    }
    // Reconstruct the module from its saved record, rather than sharing the uninterrupted module's tensors.
    let record=model.clone().into_record();let mut resumed=config.init(&device).unwrap().load_record(record);
    resumed.pairs=pair_parameters_for_phase(resumed.pairs,2);
    let path=std::env::temp_dir().join(format!("dre-a5-training-optimizer-{}.burnpack",std::process::id()));
    optimizer.save(&path).unwrap();
    let restored_optimizer:ModuleOptimizer=AdamWConfig::new().with_weight_decay(0.0).init();
    let mut restored_optimizer=restored_optimizer.load(&path).unwrap();
    let first=forward(&model,&config,&example,&physical,2,consumed,&device);
    let expected=host(first.total.clone());
    let replay=forward(&model,&config,&example,&physical,2,consumed,&device);
    assert_eq!(expected,host(replay.total),"a discarded nonfinite attempt must not advance any objective RNG stream");
    let restored=forward(&resumed,&config,&example,&physical,2,consumed,&device);
    assert_eq!(expected,host(restored.total.clone()),"resumed model and committed token clock reproduce the next objective");
    let gradients=GradientsParams::from_grads(first.total.backward(),&model);
    let (gradients,_,norm)=clip_and_split(&model,gradients,&HashSet::new(),1.0);assert!(norm.is_finite());
    model=optimizer.step(1e-4,model,gradients);
    let restored_gradients=GradientsParams::from_grads(restored.total.backward(),&resumed);
    let (restored_gradients,_,norm)=clip_and_split(&resumed,restored_gradients,&HashSet::new(),1.0);assert!(norm.is_finite());
    resumed=restored_optimizer.step(1e-4,resumed,restored_gradients);
    assert_eq!(fingerprint(&model),fingerprint(&resumed),"restored Adam moments and RNG streams reproduce every updated tensor");
    // Burn reads saved optimizer tensors lazily; retain the backing file through the replayed update.
    std::fs::remove_file(path).unwrap();
    model.mention_head.as_mut().unwrap().output.bias=Some(Param::from_tensor(Tensor::full([1],f32::NAN,&device)));
    let invalid=forward(&model,&config,&example,&physical,3,consumed,&device);
    assert!(host(invalid.total)[0].is_nan(),"nonfinite mention decoding reaches the existing objective recovery rather than returning an unrelated decode error");
    assert_eq!(invalid.supervised,0);
}

fn fingerprint(model:&RelationExtractor)->Vec<u8> {
    use sha2::{Digest,Sha256};
    struct Visitor(Sha256);
    impl ModuleVisitor for Visitor {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            for value in host(param.val()) {self.0.update(value.to_le_bytes());}
        }
    }
    let mut visitor=Visitor(Sha256::new());model.visit(&mut visitor);visitor.0.finalize().to_vec()
}
