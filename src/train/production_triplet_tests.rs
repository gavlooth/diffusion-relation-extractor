//! GPU regressions of the actual production rollout and CPU independent FP64 event arithmetic.
use super::*;
use burn::module::{ModuleVisitor,Param};
use dre_relations::triplet::{RawSpan,TripletValue};
use dre_relations::triplet_head::{TripletDenoiser,TripletDenoiserConfig};

fn test_count_scorer<'a>(step:&'a dre_relations::TripletStep,plan:&SlotPlan,context:&'a SourcePointerContext)->count::TupleScorer<'a>{
    let reference=FieldReference::new(plan,context).unwrap();
    let ids=(0..plan.batch()*plan.slots_per_row()).map(|owner|reference.logical_slot(owner).unwrap_or(0)).collect::<Vec<_>>();
    let slots=step.count_slots(&reference,&ids).unwrap();
    let roots=step.prepared().root_states();
    let inputs=slots.iter().map(|row|row.iter().map(|slots|{
        let capacity=slots.owners.len();let log=-((capacity+1) as f64).ln();
        slots.inputs(vec![vec![log;capacity+1];roots],vec![0.0;capacity+1]).unwrap()
    }).collect()).collect();
    count::TupleScorer::new(step,context,inputs,&reference,&ids)
}

#[test]
fn indexed_training_draws_cover_all_times_and_ignore_packing_cpu(){
    let packed=[Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        Document{example:1,row:0,document:1,first_token:2,queries:2..4}];
    let separate=[Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        Document{example:1,row:1,document:0,first_token:0,queries:0..2}];
    let mut times=[[0usize;TRAINING_TIMES];2];
    for seed in 0..4096u64{
        let a=training_draws(&packed,&[vec![101,202]],seed,0.8);
        let b=training_draws(&separate,&[vec![101],vec![202]],seed,0.8);
        assert_eq!(a,b);
        for draw in a{
            assert!((1..=TRAINING_TIMES).contains(&draw.target));
            assert!(!(draw.soft_mask&&draw.target==TRAINING_TIMES),"every field is hidden at j = K: no soft input");
            times[usize::from(draw.soft_mask)][draw.target-1]+=1;
        }
    }
    let total=times.iter().flatten().sum::<usize>() as f64;
    for target in 0..TRAINING_TIMES {
        let share=(times[0][target]+times[1][target]) as f64/total;
        assert!((share-1.0/TRAINING_TIMES as f64).abs()<0.01,"time {} share {share}",target+1);
    }
    // p_sm = 0.8 of the documents below K read the first pass's soft mask.
    let below=(0..TRAINING_TIMES-1).map(|time|times[0][time]+times[1][time]).sum::<usize>() as f64;
    let kept=times[1].iter().sum::<usize>() as f64;
    assert!((kept/below-0.8).abs()<0.03,"soft-masked share {}",kept/below);
    assert!(training_draws(&packed,&[vec![101,202]],7,0.0).iter().all(|draw|!draw.soft_mask));
}

/// Reveal times are uniform on 1..=K, so a field is hidden at j with probability j/K, revealed by
/// the step with probability 1/K, and the revealed sets are nested in j (design §B3).
#[test]
fn masked_forward_process_has_the_linear_schedule_and_nested_reveals_cpu(){
    let steps=TRAINING_TIMES;let (facts,capacity)=(3,9);
    let mut hidden=vec![0usize;steps+1];let mut stepped=vec![0usize;steps+1];let mut draws=0;
    for key in 0..3000u64 {
        let time=|slot:usize,field:usize|uniform_step(5,key,slot,field,REVEAL_PURPOSE,steps);
        let documents=(1..=steps).map(|j|MaskedDocument::draw(time,facts,true,capacity,j)).collect::<Vec<_>>();
        for (index,document) in documents.iter().enumerate() {
            let j=index+1;
            hidden[j]+=document.revealed.iter().flatten().filter(|&&value|!value).count();
            stepped[j]+=document.step_fields();
            if j>1 {
                let previous=&documents[index-1];
                for slot in 0..facts {for field in 0..5 {
                    assert!(!document.revealed[slot][field]||previous.revealed[slot][field],"reveals are nested");
                    assert_eq!(previous.revealed[slot][field],document.revealed[slot][field]||document.step[slot][field]);
                }}
            }
            if let Some((upper,fields))=document.upper {
                assert!(upper>=facts&&upper<capacity&&fields.contains(&true));
                assert!(document.empty_step.is_none_or(|empty|empty>=facts&&empty<=upper));
            }
            assert!(document.rows()<=facts&&document.size()>=facts.max(1));
        }
        assert!(documents[steps-1].revealed.iter().flatten().all(|&value|!value)&&documents[steps-1].upper.is_none(),"all hidden at j = K");
        draws+=facts*5;
    }
    for j in 1..=steps {
        let (rate,step_rate)=(hidden[j] as f64/draws as f64,stepped[j] as f64/draws as f64);
        assert!((rate-j as f64/steps as f64).abs()<0.01,"P(hidden at {j}) = {rate}");
        assert!((step_rate-1.0/steps as f64).abs()<0.006,"P(revealed by step {j}) = {step_rate}");
    }
    // A partial document never reveals or holds a slot beyond its labelled facts.
    let partial=MaskedDocument::draw(|_,_|1,2,true,5,3);
    assert_eq!(partial.revealed.len(),2);
    let partial=MaskedDocument::draw(|_,_|12,2,false,5,3);
    assert!(partial.upper.is_none()&&partial.empty_step.is_none()&&partial.size()==2);
}

/// A toy count-node law with two roots, three slots and five binary positive fields (0 = EMPTY or
/// ⊥): P(X) ∝ Σ_z π_z κ_z(C) Π_{i<C} p⁺_i(x_i | z), with every slot ≥ C EMPTY.
struct ToyLaw {root:[f64;2],kappa:[[f64;4];2],leaf:Vec<[[f64;32];2]>}
impl ToyLaw {
    const SLOTS:usize=3;
    fn new(seed:u64)->Self {
        let mut state=seed;
        let mut unit=||{state=state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);0.05+((state>>11) as f64/(1u64<<53) as f64)};
        let mut normal=|values:&mut [f64]|{let sum=values.iter().sum::<f64>();for value in values.iter_mut() {*value/=sum;}};
        let mut root=[unit(),unit()];normal(&mut root);
        let mut kappa=[[0.0;4];2];for row in &mut kappa {for value in row.iter_mut() {*value=unit();}normal(row);}
        let leaf=(0..Self::SLOTS).map(|_|{let mut leaf=[[0.0;32];2];for row in &mut leaf {for value in row.iter_mut() {*value=unit();}normal(row);}leaf}).collect();
        Self{root,kappa,leaf}
    }
    /// Positive tuple index of field values in {1,2}.
    fn index(values:[usize;5])->usize {values.iter().enumerate().map(|(field,&value)|(value-1)<<field).sum()}
    fn tuple(index:usize)->[usize;5] {std::array::from_fn(|field|1+((index>>field)&1))}
    /// log Σ p⁺_i(v | z) over positive tuples agreeing with every known field.
    fn mass(&self,slot:usize,z:usize,known:&[Option<usize>;5])->f64 {
        (0..32).filter(|&index|known.iter().zip(Self::tuple(index)).all(|(known,value)|known.is_none_or(|known|known==value)))
            .map(|index|self.leaf[slot][z][index]).sum::<f64>().ln()
    }
    /// log P(slots 0..L = values, C in counts) by its definition.
    fn log_probability(&self,values:&[[usize;5]],counts:std::ops::RangeInclusive<usize>)->f64 {
        (0..2).map(|z|self.root[z]*counts.clone().map(|count|self.kappa[z][count]).sum::<f64>()
            *values.iter().enumerate().map(|(slot,&value)|self.leaf[slot][z][Self::index(value)]).product::<f64>()).sum::<f64>().ln()
    }
    /// The step's event NLL through the production event mapping (`MaskedDocument::term`,
    /// `count::step_event`) with the revealed fields of x_j as indicator evidence and the upper
    /// count limit as count evidence, exactly as the attached step and the count node supply them.
    fn step_nll(&self,gold:&[[usize;5]],masked:&MaskedDocument)->f64 {
        let value=|slot:usize,field:usize|gold.get(slot).map_or(0,|values|values[field]);
        let evidence=|slot:usize|->[Option<usize>;5] {std::array::from_fn(|field|
            masked.revealed.get(slot).is_some_and(|fields|fields[field]).then(||value(slot,field)))};
        let rows=masked.rows();
        let mut count_evidence=vec![0.0;Self::SLOTS+1];
        if let Some((upper,_))=masked.upper {for (count,value) in count_evidence.iter_mut().enumerate() {if count>upper {*value=f64::NEG_INFINITY;}}}
        let inputs=CountInputs{root:self.root.map(f64::ln).to_vec(),kappa:self.kappa.iter().map(|row|row.map(f64::ln).to_vec()).collect(),
            count_evidence,
            positive:(0..rows).map(|slot|(0..2).map(|z|{let known=evidence(slot);
                if known.iter().flatten().any(|&value|value==0) {f64::NEG_INFINITY} else {self.mass(slot,z,&known)}}).collect()).collect(),
            empty:(0..rows).map(|slot|vec![if evidence(slot).iter().flatten().all(|&value|value==0) {0.0} else {f64::NEG_INFINITY};2]).collect(),
            unmaterialised:0.0};
        inputs.validate().unwrap();
        let term=masked.term(0,0,0.0,true);
        if term.is_empty() {return 0.0;}
        let event=count::step_event(&term,&inputs,|slot|Some((0..2).map(|z|{
            let mut known=evidence(slot);
            for field in 0..5 {if masked.step[slot][field] {known[field]=Some(value(slot,field));}}
            self.mass(slot,z,&known)}).collect())).unwrap();
        -inputs.event_log_probability(&event)
    }
}

/// T1 and T3 (design §D5, Rust side): with the count node as the joint law, the step terms of
/// one reveal path sum to the document's NLL for every path (the masked bound is exact for an
/// order-consistent model, §A2): -log p(x_0) on exhaustive documents, -log p(x_0,O) with the
/// unlabelled slots hidden throughout on partial ones (§A6); the uniform-j, weight-K estimator
/// is then unbiased for it.
#[test]
fn masked_step_terms_sum_to_the_document_nll_on_a_toy_count_law_cpu(){
    let law=ToyLaw::new(41);
    let documents:[&[[usize;5]];4]=[&[],&[[1,2,1,1,2]],&[[2,2,1,2,1],[1,1,2,2,2]],&[[1,2,2,1,1],[2,1,1,2,2],[1,1,1,1,2]]];
    for steps in [4,12] {
        for (case,gold) in documents.iter().enumerate() {
            for exhaustive in [true,false] {
                let facts=gold.len();
                let expected=-law.log_probability(gold,if exhaustive {facts..=facts} else {facts..=ToyLaw::SLOTS});
                let mut samples=Vec::new();let paths=256;
                for key in 0..paths {
                    let time=|slot:usize,field:usize|uniform_step(9,key,slot,field,REVEAL_PURPOSE,steps);
                    let terms=(1..=steps).map(|j|law.step_nll(gold,&MaskedDocument::draw(time,facts,exhaustive,ToyLaw::SLOTS,j))).collect::<Vec<_>>();
                    assert!(terms.iter().all(|&term|term.is_finite()&&term>=-1e-12),"case {case}: {terms:?}");
                    let total=terms.iter().sum::<f64>();
                    assert!((total-expected).abs()<1e-9,"K={steps} case {case} exhaustive={exhaustive}: Σ_j {total} vs -log p {expected}");
                    samples.push(steps as f64*terms[uniform_step(9,key,0,0,TIME_PURPOSE,steps)-1]);
                }
                let mean=samples.iter().sum::<f64>()/paths as f64;
                let error=(samples.iter().map(|value|(value-mean).powi(2)).sum::<f64>()/(paths*(paths-1)) as f64).sqrt();
                assert!((mean-expected).abs()<=3.0*error+1e-9,"K={steps} case {case}: estimator {mean} ± {error} vs {expected}");
            }
        }
    }
}

#[test]
fn soft_masked_metrics_preserve_additive_sums_cpu(){
    let mut first=vec![0.0f32;JOINT_METRIC_WIDTH];
    let mut second=first.clone();
    first[DenoisingMetric::QueryRows as usize]=2.0;
    second[DenoisingMetric::QueryRows as usize]=1.0;
    first[field_metric_index(0,0)]=1.0;second[field_metric_index(0,0)]=0.5;
    first[field_metric_index(1,1)]=2.0;second[field_metric_index(1,1)]=2.0;
    first[field_metric_index(2,1)]=0.5;second[field_metric_index(2,1)]=1.5;
    first[DenoisingMetric::Microbatches as usize]=1.0;second[DenoisingMetric::Microbatches as usize]=1.0;
    first[DenoisingMetric::SoftMaskScaleRelation as usize]=0.25;second[DenoisingMetric::SoftMaskScaleRelation as usize]=0.25;
    // 95 relation fields at H = 0.52 and 5 at H = 3: the 95% quantile of H is in bin [0.5, 0.55).
    first[entropy_bin_metric_index(0,0.52)]=95.0;second[entropy_bin_metric_index(0,3.0)]=5.0;
    let index=time_loss_metric_index(TRAINING_TIMES,1);
    first[index]=1.0;second[index]=2.0;
    let mut sum=vec![0.0;JOINT_METRIC_WIDTH];
    accumulate_denoising_metrics(&mut sum,&first);
    accumulate_denoising_metrics(&mut sum,&second);
    let report=denoising_values_report(&sum);
    assert_eq!(report["field_revealed_fraction"][0],json!(0.5));
    assert_eq!(report["field_soft_mask_strength"][1],json!(0.5));
    assert_eq!(report["field_soft_mask_strength_by_family"]["endpoint"],json!(0.5));
    assert_eq!(report["field_soft_mask_strength_by_family"]["relation"],json!(null));
    assert_eq!(report["soft_mask_parameters"]["relation"]["scale"],json!(0.25));
    let bound=&report["soft_mask_entropy_bound"]["relation"];
    assert!((bound["lower_bound"].as_f64().unwrap()+0.55).abs()<1e-12&&(bound["centre"].as_f64().unwrap()+0.275).abs()<1e-12,"{bound}");
    assert_eq!(report["soft_mask_entropy_bound"]["endpoint"],json!(null));
    assert_eq!(report["loss_by_noise"][TRAINING_TIMES-1][1],json!(3.0));
    assert_eq!(report["loss_by_noise"].as_array().unwrap().len(),TRAINING_TIMES);
    let mut indices=BTreeSet::new();
    for target in 1..=TRAINING_TIMES{for field in 0..METRIC_TIME_LOSS_FIELDS{
        assert!(indices.insert(time_loss_metric_index(target,field)));
    }}
    for block in 0..METRIC_FIELD_BLOCKS {for field in 0..5 {assert!(indices.insert(field_metric_index(block,field)));}}
    for slot in METRIC_ENTROPY_START..METRIC_ENTROPY_START+2*ENTROPY_BINS {assert!(indices.insert(slot));}
    assert_eq!(indices.first().copied(),Some(METRIC_FIELD_START));
    assert_eq!(indices.last().copied(),Some(JOINT_METRIC_WIDTH-1));
}

fn alternative(tokens:[usize;5],bytes:[usize;4])->RawAlternative{RawAlternative{tokens,bytes}}
/// `count` labelled facts on the prefix; only their number matters to the negative inventory.
fn labelled(count:usize)->Vec<GoldTriplet>{
    vec![GoldTriplet{label:1,alternatives:vec![alternative([1,0,0,0,0],[0;4])],evidence:Vec::new()};count]
}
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
    let state=MaskedState::hidden(plan,domains,&reference,relations.dims()[0],no_relation).unwrap();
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
    let network=crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,1);
    let report=crate::eval::production_validation::extraction_validation(&model,&config,&network,&[example.clone()],
        tokenizer,&device).expect("native validation evaluates only proposed entities");
    assert_eq!(report["selection_eligible"],true);
    assert_eq!(report["selection_mode"],"proposed_entities");
    assert_eq!(report["counts"],serde_json::json!([0,0,1]));
    assert_eq!(report["modes"].as_object().unwrap().len(),1);
    assert!(report["modes"].get("provided_entities").is_none());
    let proposed=&report["modes"]["proposed_entities"];
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let mut diagnostic=crate::extract::Extractor::new(config.clone(),model.clone(),tokenizer,network.clone(),device.clone()).unwrap();
    diagnostic.record_step_readouts=true;
    let definitions=model.encode_relations(&diagnostic.tokenizer,&config.ontology.relations,&device).unwrap();
    let (measured,likelihood)=diagnostic.extract_with_gold_likelihood(&example,&definitions,None,crate::extract::ExtractionMode::ProposedEntities,None).unwrap();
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
    let slots=proposed["refinement"]["slots"].as_u64().unwrap();
    assert!((1..=256).contains(&slots),"only slots of the count state's sets are called");
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let error=crate::eval::production_validation::extraction_diagnostics(&model,&config,&network,&[example],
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
        let loss = if previous {
            let mut loss = Tensor::zeros([1], &device);
            for (document, targets) in documents.iter().zip(&gold) {
                if targets.is_empty() { continue; }
                let mut value = Tensor::zeros([1], &device);
                for (query, target) in targets.iter().enumerate() {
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
            coverage_loss(&step, &documents, &gold, 3)
        };
        outputs.push(host(loss.clone().inner()));
        let gradients = GradientsParams::from_grads(loss.backward(), &head);
        let mut collect = Collect { gradients: &gradients, values: Vec::new() };
        head.visit(&mut collect);
        adjoints.push(collect.values);
        assert_eq!(host(coverage_loss(&step, &documents, &[vec![], vec![], vec![]], 3).inner()), vec![0.0]);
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
            &context,&[vec![target]]).unwrap();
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
    let examples=[example];
    let inventory=source_auxiliary_inventory(&examples,&config,&documents,&context,&gold).unwrap();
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
        let (entity,_,_,_)=terminal_auxiliaries(&model,&context,&step,&inventory,1);
        let losses=Tensor::cat(vec![coverage_loss(&step,&documents,&gold,1),
            evidence_loss(&model,&config,&cache,&context,&step,&documents,&gold,1),entity,
            partial_negative_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&partial,None).unwrap(),
            source_false_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&truth,&partial,1,None).unwrap()],0).to_data();
        let reference=FieldReference::new(&plan,&context).unwrap();
        let clean=step.sample_clean_counted(&reference,&[vec![(0,2)]],&[vec![91]],&[0,1],5101,45).unwrap();
        let state=MaskedState::revealed(&plan,&domains,&reference,2,0,&clean,&[[true,false,true,false,true];2]).unwrap();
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
    assert_eq!(state.revealed_indices(),after_state.revealed_indices());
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
    let source=|phase:f32|Tensor::<3>::from_data(TensorData::new((0..tokens*width)
        .map(|index|(index as f32*0.17+phase).sin()).collect::<Vec<_>>(),[1,tokens,width]),device).require_grad();
    let encoded=dre_encoder::EncoderOutput{h_early:source(0.1),h_final:source(0.7),relays_final:Tensor::zeros([1,16,4,width],device)};
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let relations=model.encode_relations(&tokenizer,&config.ontology.relations,device).unwrap();
    device.seed(5017);
    let network=crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,5017);
    rollout(model,config,examples,&physical,0,5017,5017,0,layout,encoded,relations,tokens,&network,lifecycle).unwrap()
}

/// Every value the attached pass produces: loss, metrics and all parameter gradients.
fn rollout_values(model:&RelationExtractor,result:&JointObjective)->Vec<f32>{
    struct Collect<'a>{gradients:&'a GradientsParams,values:Vec<f32>}
    impl ModuleVisitor for Collect<'_>{fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){
        if let Some(gradient)=self.gradients.get::<D>(param.id){self.values.extend(host(gradient.flatten::<1>(0,D-1)));}
    }}
    let mut collect=Collect{gradients:result.gradients.as_ref().expect("attached gradients"),values:host(result.total.clone().inner())};
    collect.values.extend(host(result.denoising_metrics.clone().inner()));
    model.visit(&mut collect);
    collect.values
}

/// Design §B5 on the CPU backend: a partial document puts only its labelled slots through the
/// masked process. Over eight updates (both soft-masked and plain attached passes) the attached
/// set holds exactly the labelled slots, no completion is counted as an exhaustive count, every
/// loss, metric and gradient is finite, and a soft-masked update moves the soft-mask scalars.
#[test]
fn partial_documents_train_only_their_labelled_slots_cube_cpu(){
    partial_documents_train_only_their_labelled_slots(Device::cpu().autodiff());
}
#[cfg(feature="cuda")]
#[test]
#[ignore="CUDA form of the partial-document rollout test; requires DRE_TEST_GPU=1"]
fn partial_documents_train_only_their_labelled_slots_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    partial_documents_train_only_their_labelled_slots(dre_core::gpu_device().autodiff());
}
fn partial_documents_train_only_their_labelled_slots(device:Device){
    let (mut example,config)=rollout_fixture();
    example.record.source="redfm".into();
    // The local attention kernel of the span prior takes 64-wide heads only.
    let model=tiny_model_with_width(&config,&device,64);
    let tokens=example.tokenized.len();
    let width=model.denoiser.relation_mask.val().dims()[0];
    let (tokenizer,_)=dre_text::SentencePieceTokenizer::load(&crate::fixture_tokenizer_config()).unwrap();
    let network=crate::train::count_network::CountNetwork::initial(width,dre_relations::triplet_head::DOCUMENT_STATES,5017);
    let physical=PlannedMicrobatch{placement:vec![vec![0]],tokens,slots_per_row:2,oversized_document:false};
    let labelled=gold_identities(&example,&config).unwrap().len() as f32;
    let examples=[example];
    let strength_gradient=|result:&JointObjective|model.denoiser.soft_mask_relation.iter().chain(&model.denoiser.soft_mask_endpoint)
        .filter_map(|param|result.gradients.as_ref().and_then(|gradients|gradients.get::<1>(param.id)))
        .map(|gradient|host(gradient).into_iter().map(f32::abs).sum::<f32>()).sum::<f32>();
    let (mut soft,mut plain,mut moved)=(0,0,false);
    for update in 0..8 {
        let relations=model.encode_relations(&tokenizer,&config.ontology.relations,&device).unwrap();
        device.seed(5017);
        let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens]],tokens),&device);
        let source=|phase:f32|Tensor::<3>::from_data(TensorData::new((0..tokens*width)
            .map(|index|(index as f32*0.17+phase).sin()).collect::<Vec<_>>(),[1,tokens,width]),&device).require_grad();
        let encoded=dre_encoder::EncoderOutput{h_early:source(0.1),h_final:source(0.7),relays_final:Tensor::zeros([1,16,4,width],&device)};
        let result=rollout(&model,&config,&examples,&physical,update,5017+update as u64,5017,0,layout,encoded,relations,tokens,&network,
            GradientLifecycle::Streaming).unwrap();
        assert_eq!(result.count.completion_count,0.0,"the gold count of a partial document is unknown");
        assert!(result.count.gradient.is_empty(),"a partial document never trains the count network");
        let metrics=host(result.denoising_metrics.clone().inner());
        assert!(rollout_values(&model,&result).iter().all(|value|value.is_finite()),"update {update}");
        assert_eq!(metrics[DenoisingMetric::QueryRows as usize],labelled.max(1.0),"update {update}: exactly the labelled slots");
        assert_eq!(metrics[DenoisingMetric::UnknownSlots as usize],0.0);
        if metrics[DenoisingMetric::SoftMaskedDocuments as usize]>0.0 {
            soft+=1;moved|=strength_gradient(&result)>0.0;
        } else {plain+=1;}
    }
    assert!(soft>0&&plain>0,"the updates include soft-masked and plain attached passes ({soft}, {plain})");
    assert!(moved,"a soft-masked update gives the soft-mask scalars a gradient");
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
    let streamed_flows=streaming.circuit_flows.take().expect("attached production circuit flows");
    assert_intrinsic_flow_gradient(&streamed_flows,
        host(gradients.get::<1>(model.denoiser.joint_circuit.initial_log_weights.id).unwrap()),
        host(gradients.get::<2>(model.denoiser.joint_circuit.transition_log_weights.id).unwrap()));
    let streamed_channels=[streamed_flows.initial_positive,streamed_flows.initial_negative,
        streamed_flows.transition_positive.flatten::<1>(0,1),streamed_flows.transition_negative.flatten::<1>(0,1)].map(host);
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
    assert!(streamed_metrics.chunks_exact(JOINT_METRIC_WIDTH).all(|row|row[DenoisingMetric::KnownTargets as usize]==2.0&&row[DenoisingMetric::QueryRows as usize]==2.0&&row[DenoisingMetric::CoverageLoss as usize]>0.0&&row[DenoisingMetric::EvidenceLoss as usize]>0.0));
    for (actual,expected) in streamed_source.into_iter().zip(retained.source_adjoints.take().unwrap()){
        for (a,b) in actual.into_iter().zip(host(expected)){assert!((a-b).abs()<5e-5*(1.0+b.abs()));}
    }
    for (a,b) in streamed_relation.into_iter().zip(host(retained.relation_adjoint.take().unwrap())){
        assert!((a-b).abs()<5e-5*(1.0+b.abs()),"streamed definition VJP {a} != {b}");
    }
    let gradients=retained.gradients.take().unwrap();
    let retained_flows=retained.circuit_flows.take().expect("retained production circuit flows");
    assert_intrinsic_flow_gradient(&retained_flows,
        host(gradients.get::<1>(model.denoiser.joint_circuit.initial_log_weights.id).unwrap()),
        host(gradients.get::<2>(model.denoiser.joint_circuit.transition_log_weights.id).unwrap()));
    for (actual,expected) in streamed_channels.into_iter().zip([retained_flows.initial_positive,
        retained_flows.initial_negative,retained_flows.transition_positive.flatten::<1>(0,1),
        retained_flows.transition_negative.flatten::<1>(0,1)].map(host)) {
        for (a,b) in actual.into_iter().zip(expected) {
            assert!(a==b||(a-b).abs()<5e-5*(1.0+b.abs()),"streamed flow {a} != {b}");
        }
    }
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
    let mut events=partial_negative_events(&context,&documents,&rated,&[labelled(1)],2,1);
    // Unretained impossible coordinates must never reach an event evaluator.
    // This row is deliberately outside every source/byte address domain.
    events.owners=Tensor::cat(vec![events.owners,Tensor::<1,Int>::ones([1],&device)],0);
    events.values=Tensor::cat(vec![events.values,tuple_table(&[[usize::MAX/4,usize::MAX/4+1,0,1,1]],&device)],0);
    events.weights=Tensor::cat(vec![events.weights,Tensor::full([1],99.0,&device)],0);
    events.group_count+=1;
    let mut flows=LogCircuitFlows::zero(&step.hidden.clone().inner().device(),step.circuit.shape().2);
    let actual_loss=partial_negative_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&events,Some(&mut flows)).unwrap();
    let actual=host(actual_loss.clone())[0];
    let actual_gradient=actual_loss.backward();
    let actual_source=host(source.grad(&actual_gradient).expect("selected source gradient"));
    let actual_relation=host(head.joint_circuit.relation_projection.weight.val().grad(&actual_gradient).expect("selected relation gradient"));
    assert_intrinsic_flow_gradient(&flows,
        host(head.joint_circuit.initial_log_weights.val().grad(&actual_gradient).unwrap()),
        host(head.joint_circuit.transition_log_weights.val().grad(&actual_gradient).unwrap()));
    // Rebuild an independent attached graph for the mathematical alias-union
    // oracle; a second backward must not reuse the consumed step tape.
    let reference_source=source.clone().detach().require_grad();
    let reference_context=SourcePointerContext::new(&plan,reference_source.clone(),&[SourcePointerDocument{
        row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}],head.pointer_head.none.val()).unwrap();
    let reference_cache=head.prepare(reference_source.clone(),reference_source.clone(),&layout);
    let reference_step=hidden_step(&head,&plan,&reference_cache,&reference_context,&relation_vectors(3,4,&device),&domains,0);
    let mut reference=RawEvents::default();
    reference.push(1,&raw_alternatives(&reference_context,(b.start,b.end),(a.start,a.end),1),false);
    let scorer=test_count_scorer(&reference_step,&plan,&reference_context);
    let expected_loss=tuple_complement_nll(scorer.query(
        &Tensor::<1,Int>::from_data(TensorData::new(vec![1i32],[1]),&device),
        &Tensor::<1,Int>::from_data(TensorData::new(vec![1i32],[1]),&device),
        &tuple_table(&[[b.start,b.end,a.start,a.end,1]],&device).slice([0..1,0..4])).unwrap().nll);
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
    let matched=partial_negative_events(&context,&documents,&rated,&[labelled(2)],2,1);
    let empty_loss=partial_negative_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&matched,None).unwrap();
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
    assert!(!unmatched_empty_known(&example.record.source),"rated negative predicates do not establish exhaustive EMPTY");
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
    let negatives = partial_negative_events(&context, &documents, &truth, &[labelled(0)], 2, 1);
    assert_eq!(negatives.group_count, 2, "each unmatched owner retains only the rated false tuple");
    let domains = crate::schema_domain::relation_domains(&config, &plan, &[(0, 0, "webred")], &device).unwrap();
    let cache = head.prepare(source.clone(), source, &layout);
    let step = hidden_step(&head,&plan,&cache,&context,
        &relation_vectors(config.ontology.labels.len(),4,&device),&domains,config.no_relation_label());
    assert_eq!(host(source_false_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&truth,&negatives,1,None).unwrap()),vec![0.0],
        "explicit negative-only tuple events are not charged twice");
    let tuple_loss = partial_negative_tuple_loss(&test_count_scorer(&step,&plan,&context), &pool, &negatives,None).unwrap();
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
    let negatives = partial_negative_events(&context, &documents, &after, &[labelled(1)], 2, 1);
    assert_eq!(negatives.group_count, 1);
    let domains = crate::schema_domain::relation_domains(&config, &plan, &[(0,0,"redfm")], &device).unwrap();
    let cache = head.prepare(source.clone(), source, &layout);
    let step = hidden_step(&head,&plan,&cache,&context,
        &relation_vectors(config.ontology.labels.len(),4,&device),&domains,config.no_relation_label());
    let tuple_loss = host(partial_negative_tuple_loss(&test_count_scorer(&step,&plan,&context), &pool, &negatives,None).unwrap())[0];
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
    let inventory=source_auxiliary_inventory(&[example],&config,&documents,&context,&targets).unwrap();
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


#[test]
fn primary_assignment_refinement_improves_moves_swaps_and_rejects_nonfinite_cpu() {
    let costs = vec![vec![0.0, 0.1, 0.2], vec![0.1, 0.0, 0.2]];
    let objective = |assignment: &[usize]| match assignment {
        [0, 1] => 4.0, [1, 0] => 2.0, [1, 2] => 0.0, [2, 1] => f64::NAN, _ => 5.0,
    };
    assert_eq!(improve_assignment(&costs, vec![0, 1], objective), vec![1, 2]);
}

/// Review finding 6 fixture: "Alice founded Acme. Bob." with a fourth entity whose first mention
/// equals Bob's, and five facts given in `order` (indices into the annotation list below).
fn source_order_example(order:&[usize])->(ProductionExample,RelationExtractorConfig){
    let (mut example,config)=super::super::exp004_tests::example();
    let span=|start:usize,end:usize|crate::data::Span{start,end,text:example.record.text[start..end].to_owned(),annotation_surfaceform:None};
    let mut extra=example.record.entities[2].clone();
    extra.id=3;extra.mentions=vec![span(21,23),span(20,23)];
    example.record.entities.push(extra);
    let template=example.record.relations[0].clone();
    let pairs=[(2,0),(0,1),(3,1),(1,2),(2,1)];
    example.record.relations=order.iter().map(|&index|crate::data::Relation{subject:pairs[index].0,object:pairs[index].1,..template.clone()}).collect();
    (example,config)
}

/// The example's source context on `rows` packed copies of it, with hidden values shifted by `phase`.
fn source_order_context(example:&ProductionExample,copies:usize,phase:f32,device:&Device)->(SourcePointerContext,usize){
    let head=fixture(device,2).0;
    let tokens=example.tokenized.len();
    let offsets=example.tokenized.tokens().iter().map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![tokens;copies]],tokens*copies),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![1;copies]]).unwrap();
    let source=Tensor::<3>::from_data(TensorData::new((0..tokens*copies*4).map(|index|(index as f32*0.23+phase).sin()).collect::<Vec<_>>(),
        [1,tokens*copies,4]),device);
    let documents=(0..copies).map(|document|SourcePointerDocument{row:0,document,first_token:document*tokens,
        text:&example.record.text,token_offsets:&offsets}).collect::<Vec<_>>();
    let classes=dre_relations::source_byte_bucket(offsets.iter().map(|&(start,end)|end-start+1).max().unwrap());
    (SourcePointerContext::new_padded(&plan,source,&documents,head.pointer_head.none.val(),classes).unwrap(),tokens)
}

/// Raw (subject, object) byte spans of every alternative of each gold fact, in prefix order.
fn source_order_spans(example:&ProductionExample,config:&RelationExtractorConfig,context:&SourcePointerContext,
    document:usize,first_token:usize)->Vec<(usize,BTreeSet<[usize;4]>)>{
    let document=Document{example:0,row:0,document,first_token,queries:0..triplet_slot_count(example)};
    gold_triplets(example,config,context,&document).unwrap().into_iter().map(|target|(target.label,target.alternatives.iter().map(|alternative|
        std::array::from_fn(|field|context.raw_offset(0,dre_relations::PointerEndpoint{token:alternative.tokens[field+1],
            byte_offset:alternative.bytes[field]}).unwrap())).collect())).collect()
}

#[test]
fn gold_facts_take_the_prefix_in_source_order_cpu(){
    let device=Device::cpu();
    let (example,config)=source_order_example(&[0,1,2,3,4]);
    let label=gold_identities(&example,&config).unwrap()[0][2];
    // Subject first mention, object first mention, predicate; entity 3 ties Bob (entity 2) on its
    // first mention (20,23) and loses on its complete mention list [(20,23),(21,23)] > [(20,23)].
    let expected=[[0,1,label],[1,2,label],[2,0,label],[2,1,label],[3,1,label]];
    for order in [[0,1,2,3,4],[4,3,2,1,0],[2,4,0,3,1],[3,0,4,1,2]] {
        let (permuted,_)=source_order_example(&order);
        assert_eq!(gold_identities(&permuted,&config).unwrap(),expected,"annotation order {order:?} changed the source order");
    }
    // The order and each slot's alias event read only the source: other hidden values (weights)
    // and another packing position give the same raw facts on the same prefix slots.
    let (single,_)=source_order_context(&example,1,0.0,&device);
    let (shifted,_)=source_order_context(&example,1,1.3,&device);
    let (packed,tokens)=source_order_context(&example,2,0.0,&device);
    let reference=source_order_spans(&example,&config,&single,0,0);
    assert_eq!(source_order_spans(&example,&config,&shifted,0,0),reference);
    assert_eq!(source_order_spans(&example,&config,&packed,1,tokens),reference);
    // Every slot keeps its complete alias event: all grounded subject mentions times all grounded
    // object mentions.
    for ((_,spans),[subject,object,_]) in reference.iter().zip(expected) {
        let grounded=|entity:usize|example.record.entities[entity].mentions.iter()
            .filter(|mention|!single.span_endpoints(0,0,mention.start,mention.end).is_empty())
            .map(|mention|(mention.start,mention.end)).collect::<Vec<_>>();
        let pairs=grounded(subject).into_iter().flat_map(|s|grounded(object).into_iter().map(move|o|[s.0,s.1,o.0,o.1]))
            .collect::<BTreeSet<_>>();
        assert!(!pairs.is_empty());
        assert_eq!(spans,&pairs,"fact ({subject},{object}) lost a mention alternative");
    }
    assert!(reference[4].1.len()>=reference[3].1.len(),"entity 3's extra mention adds its own alternatives");
}


#[test]
#[ignore = "Controlled GPU smoke; requires DRE_TEST_GPU=1"]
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
    let network=crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,5183);
    let mut result = rollout(&model, &config, &examples, &physical, 0, 5183, 5183, 0,
        layout, encoded, relations, tokens, &network, GradientLifecycle::Streaming).unwrap();
    let total = host(result.total.inner())[0];
    assert!(total.is_finite(),"a sampled entropy-corrected direct term need not itself be a likelihood bound");
    let metrics = host(result.denoising_metrics.inner());
    assert_eq!(metrics.len(), JOINT_METRIC_WIDTH);
    for pass in metrics.chunks_exact(JOINT_METRIC_WIDTH) {
        assert!(pass.iter().all(|value|value.is_finite()));
        assert_eq!(pass[DenoisingMetric::TotalDraws as usize],(slots*40) as f32);
        assert!(pass[DenoisingMetric::Objective as usize].is_finite());
        assert!([0.0,1.0].contains(&pass[DenoisingMetric::SoftMaskedDocuments as usize]),"one document reads the first pass's soft mask or none");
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
    let mut extractor = crate::extract::Extractor::new(config.clone(), model.valid(), tokenizer, network.clone(), plain).unwrap();
    extractor.record_step_readouts = true;
    let entities = example.record.entities.iter().enumerate().map(|(index,entity)|crate::extract::EntityMentions {
        id:format!("e{index}"), mentions:entity.mentions.iter().map(|mention|crate::extract::SpanInput {
            start_byte:mention.start,end_byte:mention.end }).collect(),
    }).collect::<Vec<_>>();
    let extraction = extractor.extract(&example.record.id, example.record.text.as_bytes(), &entities).unwrap();
    assert!(!extraction.slot_steps.is_empty() && extraction.slot_steps.len() <= triplet_slot_count(&example));
    assert_eq!(extraction.refinement.steps.len(), dre_relations::triplet_head::TRIPLET_STEPS);
    assert_eq!(extraction.step_readouts.iter().map(|row|row.step).collect::<Vec<_>>(),
        [1, dre_relations::triplet_head::TRIPLET_STEPS]);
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
    let relation_inventory=model.prepare_relation_inventory(&tokenizer,&definitions,&device).unwrap();
    let vectors=model.encode_prepared_relations(&relation_inventory);
    assert_eq!(vectors.dims(),[4,64]);
    let values=host(vectors.clone().inner());
    for repeated in [model.encode_prepared_relations(&relation_inventory),
        model.encode_relations(&tokenizer,&definitions,&device).unwrap()] {
        for (&actual,&expected) in host(repeated.inner()).iter().zip(&values) {
            assert!((actual-expected).abs()<1e-6,"immutable metadata reuse preserves each neural pass");
        }
    }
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
        // Keep training dropout enabled, but replay identical draws for the two VJPs.
        device.seed(5399);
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
        let network=crate::train::count_network::CountNetwork::initial(crate::train::count_network::feature_width(&config),dre_relations::triplet_head::DOCUMENT_STATES,5399);
        rollout(&model,config,&examples,&physical,0,5399,5399,0,layout,encoded,relations,tokens,&network,lifecycle).unwrap()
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
        assert_eq!(metrics.len(), JOINT_METRIC_WIDTH);
        for row in metrics.chunks_exact(JOINT_METRIC_WIDTH){
            assert!(row[DenoisingMetric::Objective as usize].is_finite());
            assert!([0.0,1.0].contains(&row[DenoisingMetric::SoftMaskedDocuments as usize]));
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
    let (example,_)=rollout_fixture();let examples=[example];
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
        raw:vec![direct_raw],raw_empty:direct_empty,exhaustive:true};
    let expected=(0..2).min_by(|&a,&b|data.objective(&[a]).total_cmp(&data.objective(&[b]))).unwrap();
    let assignment=matching(&step,&documents,&gold,&examples,&inventory,&roots).unwrap();
    assert_eq!(assignment,vec![vec![expected]]);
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
    // Only the labelled count L reaches the partial negatives: slots 0..L hold the gold prefix.
    let labelled=||GoldTriplet{label:1,alternatives:Vec::new(),evidence:Vec::new()};
    let partial=partial_negative_events(&context,&documents,&truth,&[vec![labelled()]],2,1);
    assert_eq!(partial.group_count,0);
    assert_eq!(source_false_masks(&pool,&truth[0]).0.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![false,true,false,false,false,true,false,false]);
    let mut flows=LogCircuitFlows::zero(&step.hidden.clone().inner().device(),step.circuit.shape().2);
    let loss=source_false_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&truth,&partial,1,Some(&mut flows)).unwrap();
    let value=host(loss.clone().inner())[0];
    assert!(value.is_finite()&&value>0.0,"legal source-false event has nonzero complement loss: {value}");
    let valid_before=pool.valid.clone().int().sum().to_data();
    pool.append(dre_relations::gpu_sampling::GpuTupleProposals{coordinates:pool.coordinates.clone(),
        byte_offsets:pool.byte_offsets.clone(),raw_spans:pool.raw_spans.clone(),valid:pool.valid.clone(),
        rejection_reasons:Tensor::zeros(pool.valid.dims(),&device)});
    assert_eq!(pool.valid.clone().int().sum().to_data(),valid_before,"duplicate proposals never add targets");
    let repeated=host(source_false_tuple_loss(&test_count_scorer(&step,&plan,&context),&pool,&truth,&partial,1,None).unwrap())[0];
    assert_eq!(repeated,value,"duplicate proposals never change negative weighting");
    let gradients=loss.backward();
    assert_intrinsic_flow_gradient(&flows,
        host(head.joint_circuit.initial_log_weights.val().grad(&gradients).unwrap()),
        host(head.joint_circuit.transition_log_weights.val().grad(&gradients).unwrap()));
    let actual_source=host(source.grad(&gradients).expect("boundary loss source gradient"));
    let actual_relation=host(head.joint_circuit.relation_projection.weight.val().grad(&gradients).unwrap());
    assert!(actual_source.iter().any(|value|value.abs()>1e-10));
    assert!(actual_relation.iter().any(|value|value.abs()>1e-10));
    let (source,context,step)=forward();
    let mut events=RawEvents::default();
    let aliases=raw_alternatives(&context,(wrong.start,wrong.end),(b.start,b.end),1);
    for owner in 0..2{events.push(owner,&aliases,false);}
    let scorer=test_count_scorer(&step,&plan,&context);
    let expected=tuple_complement_nll(scorer.query(
        &Tensor::<1,Int>::from_data(TensorData::new(vec![0i32,1],[2]),&device),
        &Tensor::<1,Int>::ones([2],&device),
        &tuple_table(&[[wrong.start,wrong.end,b.start,b.end,1];2],&device).slice([0..2,0..4])).unwrap().nll).mean();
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
fn source_false_tuple_loss_reference(scorer:&count::TupleScorer<'_>,pool:&dre_relations::triplet_head::GpuCandidatePool,
    truth:&[SourceTruth],partial:&PartialNegativeEvents,logical_documents:usize)->Tensor<1>{
    let step=scorer.step;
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
        let losses=tuple_complement_nll(scorer.query(&owners,&relations,&rows.slice([0..n,0..4])).unwrap().nll);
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
        let labelled=||GoldTriplet{label:1,alternatives:Vec::new(),evidence:Vec::new()};
        let partial=partial_negative_events(&context,&documents,&truth,&[vec![labelled()],vec![labelled()],Vec::new()],slots,7);
        assert_eq!(partial.document_groups.len(),3);assert_eq!(partial.document_groups[0].len(),1);
        assert!(partial.document_groups[1].is_empty()&&partial.document_groups[2].is_empty());
        let scorer=test_count_scorer(&step,&plan,&context);
        let loss=if reference{source_false_tuple_loss_reference(&scorer,&pool,&truth,&partial,7)}
            else{source_false_tuple_loss(&scorer,&pool,&truth,&partial,7,None).unwrap()};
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

#[path="production_diffusion_smoke_tests.rs"]
mod native_diffusion_smoke;

fn assert_intrinsic_flow_gradient(flows:&LogCircuitFlows,initial:Vec<f32>,transition:Vec<f32>) {
    for (actual,expected) in [
        (host(flows.initial_negative.clone().exp()-flows.initial_positive.clone().exp()),initial),
        (host(flows.transition_negative.clone().exp()-flows.transition_positive.clone().exp()),transition),
    ] {
        assert_eq!(actual.len(),expected.len());
        for (a,e) in actual.into_iter().zip(expected) {
            assert!(a.is_finite()&&e.is_finite());
            assert!((a-e).abs()<8e-4*(1.0+e.abs()),"intrinsic flow derivative {a} != {e}");
        }
    }
}

#[test]
fn complement_flow_log_seed_matches_piecewise_loss_and_retains_rare_events() {
    let device=Device::ndarray();
    let values=vec![1e-5f32,0.2,std::f32::consts::LN_2,1.0,16.0f32.ln(),3.0,50.0,200.0,f32::INFINITY];
    let actual=tuple_complement_log_kappa(Tensor::from_data(TensorData::new(values.clone(),[values.len()]),&device))
        .to_data().try_to_vec::<f32>().unwrap();
    for (x,actual) in values.into_iter().zip(actual) {
        let x=x as f64;
        let expected=if x.is_infinite() {f64::NEG_INFINITY}
            else if (-x).exp()<=1.0/16.0 {
                let p=(-x).exp();-x+(1..=7).map(|k|p.powi(k)).sum::<f64>().ln_1p()
            } else {-x.exp_m1().ln()};
        assert!(actual as f64==expected||(actual as f64-expected).abs()<2e-5*(1.0+expected.abs()),
            "log kappa({x}): {actual} != {expected}");
    }
}

#[test]
fn complement_flow_seed_matches_existing_scalar_autodiff() {
    let device=Device::ndarray().autodiff();
    let values=vec![0.01f32,0.2,1.0,2.9,5.0,10.0];
    let input=Tensor::from_data(TensorData::new(values.clone(),[values.len()]),&device).require_grad();
    let expected=tuple_complement_log_kappa(input.clone().inner()).exp().neg()
        .to_data().try_to_vec::<f32>().unwrap();
    let gradients=tuple_complement_nll(input.clone()).sum().backward();
    let actual=input.grad(&gradients).unwrap().to_data().try_to_vec::<f32>().unwrap();
    for (a,e) in actual.into_iter().zip(expected) {
        assert!((a-e).abs()<2e-5*e.abs().max(1e-8),"complement seed {a} != {e}");
    }
}

#[test]
fn source_false_flow_seeds_preserve_present_group_and_logical_document_means() {
    let device=Device::ndarray();
    let counts=Tensor::from_data(TensorData::new(vec![2.0f32,1.0,0.0,3.0,0.0,0.0],[3,2]),&device);
    let present=counts.clone().greater_elem(0.0).float().sum_dim(1).clamp_min(1.0);
    let groups=Tensor::<1,Int>::from_data(TensorData::new(vec![0i32,0,1,3,3,3],[6]),&device);
    let actual=source_false_log_weights(&counts,&present,&groups,7).exp()
        .to_data().try_to_vec::<f32>().unwrap();
    for (a,e) in actual.into_iter().zip([1.0/28.0,1.0/28.0,1.0/14.0,1.0/21.0,1.0/21.0,1.0/21.0]) {
        assert!((a-e).abs()<1e-7,"source-false flow weight {a} != {e}");
    }
}

/// Sources of the two documents of the count-objective fixture: A (clean count 2, time 5) and B
/// (one gold fact, time 8), one attached time each and no branch. An exhaustive A has two gold
/// facts and its complete document is scored with log r = `LOG_R`; a partial A has one gold fact.
/// A partial document keeps its count at H and materialises exactly its labelled slots, corrupted
/// at its time from their first alternative. A's first gold slot carries two alternatives.
#[derive(Clone,Copy,Debug)]
struct CountRoles {a_exhaustive:bool,b_exhaustive:bool}
const PARTIAL_A:CountRoles=CountRoles{a_exhaustive:false,b_exhaustive:true};
const EXHAUSTIVE_A:CountRoles=CountRoles{a_exhaustive:true,b_exhaustive:false};
const LOG_R:f64=-0.3;

/// One attached pass of documents A and B (`CountRoles`) on `packed` (one row) or separate rows;
/// separate rows have different slot-set sizes, so row 1 carries padding owners. Each document
/// has a fixed masked state x_j and step R_j. Checks each document's step NLL against the same
/// event built from one-group event factors, the denoising loss value against the masked
/// objective (K/N per document, 1/N log r), the count network's gradient against the step
/// event's gradient of the exhaustive documents alone (H050), and the intrinsic flows against
/// autodiff.
fn count_objective_case(head:&TripletDenoiser,device:&Device,packed:bool,roles:CountRoles)->CountCase{
    const WIDTH:usize=4;const CAPACITY:usize=3;
    let token=|document:usize,position:usize|(0..WIDTH).map(move|k|((document*7+position*3+k) as f32*0.41).sin());
    let (layout,source,documents)=if packed {
        (DocumentLayout::packed(vec![vec![2,2]],4),
            (0..2).flat_map(|d|(0..2).flat_map(move|p|token(d,p))).collect::<Vec<_>>(),vec![(0,0,0),(0,1,2)])
    } else {
        (DocumentLayout::packed(vec![vec![2],vec![2]],2),
            (0..2).flat_map(|d|(0..2).flat_map(move|p|token(d,p))).collect::<Vec<_>>(),vec![(0,0,0),(1,0,0)])
    };
    let layout=BatchLayout::new(layout,device);
    let rows=layout.host.batch();let tokens=if packed {4} else {2};
    let source=Tensor::<3>::from_data(TensorData::new(source,[rows,tokens,WIDTH]),device);
    let texts=["ab","cd"];
    let pointer_documents=documents.iter().zip(texts).map(|(&(row,document,first_token),text)|SourcePointerDocument{
        row,document,first_token,text,token_offsets:&[(0,1),(1,2)]}).collect::<Vec<_>>();
    let source_plan=SlotPlan::queries(&layout.host,&(0..rows).map(|row|documents.iter().filter(|d|d.0==row).map(|_|1).collect()).collect::<Vec<_>>()).unwrap();
    let context=SourcePointerContext::new_padded(&source_plan,source,&pointer_documents,head.pointer_head.none.val(),4).unwrap();
    let set_source=SetSource{layout:&layout.host,source:&context,allowed:documents.iter().map(|&(row,document,_)|(row,document,vec![0,1])).collect(),
        labels:2,no_relation:0,device:device.clone()};
    let keys=[101u64,202];let exhaustive=[roles.a_exhaustive,roles.b_exhaustive];
    let (none,yes)=([false;5],true);
    let masked=[if roles.a_exhaustive {
            MaskedDocument{revealed:vec![[yes,false,yes,false,false],none],step:vec![[false,yes,false,false,false],[yes,false,false,yes,false]],
                upper:None,empty_step:Some(2)}
        } else {
            MaskedDocument{revealed:vec![[false,yes,false,false,false]],step:vec![[yes,false,false,false,yes]],upper:None,empty_step:None}
        },
        MaskedDocument{revealed:vec![none],step:vec![[false,false,yes,yes,false]],
            upper:roles.b_exhaustive.then_some((2,[yes,false,false,false,false])),empty_step:None}];
    let mut counts=(0..rows).map(|_|Vec::new()).collect::<Vec<Vec<DocumentCount>>>();
    let mut sizes=(0..rows).map(|_|Vec::new()).collect::<Vec<Vec<SetSize>>>();
    for (index,&(row,_,_)) in documents.iter().enumerate() {
        counts[row].push(DocumentCount::new(CAPACITY,vec![0.3*(index as f32+1.0);WIDTH],2,keys[index]));
        sizes[row].push(SetSize{size:masked[index].size(),rows:masked[index].rows()});
    }
    let sets=set_source.sets(sizes).unwrap();
    let relations=relation_vectors(2,WIDTH,device);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let fact=|row:usize,document:usize,subject:(usize,usize),object:(usize,usize)|{
        let s=sets.context.span_endpoints(row,document,subject.0,subject.1)[0];let o=sets.context.span_endpoints(row,document,object.0,object.1)[0];
        FieldAssignment{relation:1,endpoints:[s[0],s[1],o[0],o[1]]}
    };
    let (a,b)=(documents[0],documents[1]);
    let mut a_clean=vec![fact(a.0,a.1,(0,1),(1,2))];
    if roles.a_exhaustive {a_clean.push(fact(a.0,a.1,(1,2),(0,1)));}
    let clean=[a_clean,vec![fact(b.0,b.1,(0,1),(1,2))]];
    let empty=FieldAssignment{relation:0,endpoints:[dre_relations::PointerEndpoint{token:0,byte_offset:0};4]};
    let mut assignments=vec![None;sets.owners()];let mut reveal=vec![[false;5];sets.owners()];
    let mut events=RawEvents::default();
    for (index,&(row,document,_)) in documents.iter().enumerate() {
        for (slot,owner) in sets.document_owners(row,document).enumerate() {
            if let Some(value)=clean[index].get(slot) {
                assignments[owner]=Some(value.clone());reveal[owner]=masked[index].revealed[slot];
                let known=masked[index].step[slot];
                if known.contains(&true) {events.push_canonical(owner,RawEvents::projected_alternatives(&[raw_alternative(value)],known),known);}
            } else if let Some((_,fields))=masked[index].upper.filter(|&(upper,_)|upper==slot) {
                assignments[owner]=Some(empty.clone());reveal[owner]=fields;
            }
        }
    }
    let state=MaskedState::revealed(&sets.plan,&sets.domains,&sets.reference,2,0,&assignments,&reveal).unwrap();
    let step=head.step(&sets.plan,&sets.slots,&cache,&sets.context,&relations,&sets.domains,&state,&sets.reference,None).unwrap();
    let terms=documents.iter().zip(&masked).enumerate().map(|(index,(&(row,document,_),masked))|
        masked.term(row,document,LOG_R,exhaustive[index])).collect::<Vec<_>>();
    let network=CountNetwork::initial(WIDTH,step.prepared().root_states(),5);
    let mut update=crate::train::count_network::CountUpdate::default();
    let event_tensors=events.tensors(device);
    let objective=count::count_objective(&step,&sets,&state,&terms,&counts,&network,(&event_tensors,&events.bytes),2,true,&mut update).unwrap();
    // Reference (N = 2: share 1/N, weight K/N): the same events from one-group factor queries.
    let roots=step.prepared().root_states();let steps=TRAINING_TIMES as f64;
    let factor=|row:usize,document:usize,slot:usize,index:usize|{
        let known=masked[index].step[slot];let mut single=RawEvents::default();
        single.push_canonical(sets.owner(row,document,slot).unwrap(),RawEvents::projected_alternatives(&[raw_alternative(&clean[index][slot])],known),known);
        host_rows(host(step.count_raw_event_factors(&single.tensors(device),&single.bytes).inner()),roots).remove(0)
    };
    let (mut expected,mut denoising_loss)=(Vec::new(),0.0);let share=0.5;
    for (index,term) in terms.iter().enumerate() {
        let inputs=&objective.inputs[term.row][term.document];let count=&counts[term.row][term.document];
        assert_eq!(inputs.capacity(),CAPACITY);
        assert_eq!(inputs.materialised(),masked[index].rows(),"rows are the prefix through the last revealed gold slot");
        let event=count::step_event(term,inputs,|slot|Some(factor(term.row,term.document,slot,index))).unwrap();
        let reference=-inputs.event_log_probability(&event);
        let actual=objective.values[index].step;
        assert!((actual-reference).abs()<=1e-5*(1.0+reference.abs()),"{roles:?} document {index}: step NLL {actual} != {reference}");
        assert!(reference.is_finite()&&reference>0.0);
        let weight=steps*share;
        denoising_loss+=weight*reference+share*term.log_r;
        if term.exhaustive {
            let gradient=inputs.event_gradient(&event);
            if expected.is_empty() {expected=vec![0.0;network.parameters.len()];}
            let summary=crate::counted::count_summary(&state,&sets,term.row,term.document,count.capacity);
            let input=crate::train::count_network::CountInput{features:&count.features,tokens:count.tokens,summary};
            network.accumulate(&input,inputs.capacity(),&gradient.kappa,weight,&mut expected).unwrap();
        }
    }
    let close=|actual:f64,expected:f64,what:&str|assert!((actual-expected).abs()<=1e-5*(1.0+expected.abs()),"{roles:?}: {what} {actual} != {expected}");
    close(objective.denoising_loss,denoising_loss,"denoising loss");
    assert_eq!(update.gradient.len(),expected.len(),"count gradient exists exactly when an exhaustive document is present");
    for (actual,expected) in update.gradient.iter().zip(&expected) {
        assert!((actual-expected).abs()<=1e-9*(1.0+expected.abs()),"count gradient {actual} != exhaustive reference {expected}");
    }
    let loss=host(objective.loss.clone().inner())[0];
    let gradients=objective.loss.backward();
    // Probe the subject-start pointer query, which moves the gold endpoint events.
    let shared=host(head.pointer_head.subject_start_query.weight.val().grad(&gradients).expect("pointer query is attached"));
    assert_intrinsic_flow_gradient(objective.flows.as_ref().unwrap(),
        host(head.joint_circuit.initial_log_weights.val().grad(&gradients).unwrap()),
        host(head.joint_circuit.transition_log_weights.val().grad(&gradients).unwrap()));
    (objective.values,objective.denoising_loss,loss,update.gradient,shared)
}

type CountCase=(Vec<count::CountValues>,f64,f32,Vec<f64>,Vec<f32>);
fn assert_same_count_case(a:&CountCase,b:&CountCase,tolerance:f64,what:&str){
    let close=|x:f64,y:f64,name:&str|assert!((x-y).abs()<=tolerance*(1.0+x.abs().max(y.abs())),"{what}, {name}: {x} vs {y}");
    assert_eq!(a.0.len(),2);assert_eq!(b.0.len(),2);
    for (index,(p,s)) in a.0.iter().zip(&b.0).enumerate() {close(p.step,s.step,&format!("document {index} step NLL"));}
    close(a.1,b.1,"denoising loss");
    close(f64::from(a.2),f64::from(b.2),"attached loss value");
    assert_eq!(a.3.len(),b.3.len());
    for (p,s) in a.3.iter().zip(&b.3) {close(*p,*s,"count network gradient");}
    assert_eq!(a.4.len(),b.4.len());
    for (p,s) in a.4.iter().zip(&b.4) {close(f64::from(*p),f64::from(*s),"shared pointer-query gradient");}
}
fn count_objective_head(device:&Device)->TripletDenoiser{
    device.seed(1511);
    TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(2).with_slot_chunk(2).init(device)
}
/// Packed and separate rows give the same per-document values and gradients, with document A
/// partial and exhaustive in turn; returns the packed cases.
fn count_objective_packing(head:&TripletDenoiser,device:&Device)->Vec<CountCase>{
    [PARTIAL_A,EXHAUSTIVE_A].into_iter().map(|roles|{
        let packed=count_objective_case(head,device,true,roles);
        let separate=count_objective_case(head,device,false,roles);
        assert_same_count_case(&packed,&separate,2e-5,&format!("{roles:?}, packed vs separate rows"));
        assert!(packed.0.iter().all(|values|values.step.is_finite()&&values.step>0.0));
        let value=f64::from(packed.2);let objective=packed.1;
        assert!((value-objective).abs()<=2e-5*(1.0+objective.abs()),"attached loss value {value} is the weighted objective {objective}");
        assert!(packed.3.iter().any(|value|value.abs()>1e-9),"the count network receives the exhaustive step event's gradient");
        assert!(packed.4.iter().any(|value|value.abs()>1e-9),"shared parameters receive the surrogate gradient");
        packed
    }).collect()
}

#[test]
fn count_objective_ignores_packing_and_padded_rows_cube_cpu(){
    let device=Device::cpu().autodiff();
    count_objective_packing(&count_objective_head(&device),&device);
}

/// With only partial documents the count network gets no gradient at all, while the loss value
/// stays the weighted objective and shared parameters still receive the surrogate gradient.
#[test]
fn count_objective_partial_documents_leave_count_network_untouched_cube_cpu(){
    let device=Device::cpu().autodiff();
    let case=count_objective_case(&count_objective_head(&device),&device,true,CountRoles{a_exhaustive:false,b_exhaustive:false});
    assert!(case.3.is_empty(),"partial documents gave the count network a gradient");
    let value=f64::from(case.2);let objective=case.1;
    assert!((value-objective).abs()<=2e-5*(1.0+objective.abs()),"attached loss value {value} is the weighted objective {objective}");
    assert!(case.4.iter().any(|value|value.abs()>1e-9),"shared parameters still receive the surrogate gradient");
}

/// The shared-parameter gradient of the attached loss is the derivative of the objective's value.
fn assert_count_objective_finite_difference(roles:CountRoles){
    let device=Device::cpu().autodiff();let head=count_objective_head(&device);
    let actual=count_objective_case(&head,&device,true,roles);
    let index=(0..actual.4.len()).max_by(|&a,&b|actual.4[a].abs().total_cmp(&actual.4[b].abs())).unwrap();
    assert!(actual.4[index].abs()>1e-6,"{roles:?}: the probed shared parameter has a gradient");
    let epsilon=0.01f32;let shape=head.pointer_head.subject_start_query.weight.val().dims();
    let evaluate=|shift:f32|{
        let mut changed=head.clone();let mut values=host(head.pointer_head.subject_start_query.weight.val().inner());
        values[index]+=shift;
        changed.pointer_head.subject_start_query.weight=Param::from_tensor(Tensor::from_data(TensorData::new(values,shape),&device).require_grad());
        let case=count_objective_case(&changed,&device,true,roles);case.1
    };
    let finite=(evaluate(epsilon)-evaluate(-epsilon))/(2.0*f64::from(epsilon));
    let derivative=f64::from(actual.4[index]);
    assert!((finite-derivative).abs()<3e-3*(1.0+finite.abs()),"{roles:?}: shared count objective derivative {derivative} != finite difference {finite}");
}

/// On a partial document the denoising term is K/N times the step's event NLL of its labelled slots.
#[test]
fn count_objective_partial_observed_event_gradient_matches_finite_difference_cube_cpu(){
    assert_count_objective_finite_difference(PARTIAL_A);
}

/// An exhaustive document's step event includes its EMPTY slots (C <= the first EMPTY reveal).
#[test]
fn count_objective_exhaustive_complete_gradient_matches_finite_difference_cube_cpu(){
    assert_count_objective_finite_difference(EXHAUSTIVE_A);
}

fn count_tuple_case(head:&TripletDenoiser,device:&Device)->(f32,Vec<f32>){
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2]],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::from_data(TensorData::new(
        (0..8).map(|i|(i as f32*0.31).sin()).collect::<Vec<_>>(),[1,2,4]),device),
        &[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}],
        head.pointer_head.none.val()).unwrap();
    let domains=dre_relations::joint_circuit::RelationDomains::all(&plan,2,0,device);
    let cache=head.prepare(context.h_final.clone(),context.h_final.clone(),&layout);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let clean=vec![Some(FieldAssignment{relation:1,endpoints:[
        dre_relations::PointerEndpoint{token:0,byte_offset:0},dre_relations::PointerEndpoint{token:0,byte_offset:1},
        dre_relations::PointerEndpoint{token:1,byte_offset:0},dre_relations::PointerEndpoint{token:1,byte_offset:1}]});2];
    let state=MaskedState::revealed(&plan,&domains,&reference,2,0,&clean,&[[true,false,true,false,false];2]).unwrap();
    let step=head.step(&plan,&plan.tensors(device),&cache,&context,&relation_vectors(2,4,device),&domains,&state,&reference,None).unwrap();
    let scorer=test_count_scorer(&step,&plan,&context);
    let owners=Tensor::<1,Int>::from_data(TensorData::new(vec![0i32,1],[2]),device);
    let relations=Tensor::<1,Int>::ones([2],device);
    let spans=tuple_table(&[[0,1,1,2,1];2],device).slice([0..2,0..4]);
    let query=scorer.query(&owners,&relations,&spans).unwrap();
    let posteriors=scorer.inputs.iter().map(|row|row.iter().map(|input|
        input.posterior(&CountEvent::unconstrained(input.capacity()))).collect()).collect::<Vec<_>>();
    let view=step.count_view(&posteriors,&reference,&[0,1]).unwrap();
    let candidates=gold_candidates(&context,&Document{example:0,row:0,document:0,first_token:0,queries:0..2},
        &GoldTriplet{label:1,alternatives:raw_alternatives(&context,(0,1),(1,2),1),evidence:vec![]});
    let extraction=host(view.candidate_log_probs(&[(0,candidates[0]),(1,candidates[0])]).inner());
    for (auxiliary,extraction) in host(query.nll.clone().inner()).into_iter().zip(extraction){
        assert!((auxiliary+extraction).abs()<3e-5*(1.0+auxiliary.abs()),"auxiliary and extraction count scores differ");
    }
    let penalty=tuple_complement_log_kappa(query.nll.clone().inner());
    let flows=query.circuit_flows(&penalty).unwrap();
    let rare=query.circuit_flows(&(penalty.clone()-1000.0)).unwrap();
    for (ordinary,rare) in [
        (flows.initial_positive.clone(),rare.initial_positive),(flows.initial_negative.clone(),rare.initial_negative),
    ]{
        for (ordinary,rare) in host(ordinary).into_iter().zip(host(rare)){
            assert!(ordinary.is_finite()&&rare.is_finite(),"both intrinsic flow channels retain finite rare seeds");
            assert!((rare-ordinary+1000.0).abs()<5e-4,"rare channel lost log-space scale");
        }
    }
    let loss=tuple_complement_nll(query.nll.clone()).sum();let value=host(loss.clone().inner())[0];
    let gradients=loss.backward();
    assert_intrinsic_flow_gradient(&flows,
        host(head.joint_circuit.initial_log_weights.val().grad(&gradients).unwrap()),
        host(head.joint_circuit.transition_log_weights.val().grad(&gradients).unwrap()));
    (value,host(head.root_output.weight.val().grad(&gradients).unwrap()))
}

#[test]
fn count_tuple_auxiliary_matches_extraction_and_gradient_cube_cpu(){
    let device=Device::cpu().autodiff();let head=count_objective_head(&device);
    let (value,gradient)=count_tuple_case(&head,&device);assert!(value.is_finite()&&value>0.0);
    let index=(0..gradient.len()).max_by(|&a,&b|gradient[a].abs().total_cmp(&gradient[b].abs())).unwrap();
    let epsilon=0.01f32;let shape=head.root_output.weight.val().dims();
    let evaluate=|shift:f32|{
        let mut changed=head.clone();let mut values=host(head.root_output.weight.val().inner());values[index]+=shift;
        changed.root_output.weight=Param::from_tensor(Tensor::from_data(TensorData::new(values,shape),&device).require_grad());
        count_tuple_case(&changed,&device).0
    };
    let finite=(evaluate(epsilon)-evaluate(-epsilon))/(2.0*epsilon);
    assert!((finite-gradient[index]).abs()<2e-3*(1.0+finite.abs()),"count auxiliary derivative {} != {finite}",gradient[index]);
}

#[cfg(feature="cuda")]
#[test]
#[ignore="H049 CUDA count objective: packing invariance and parity with the cube CPU backend; requires DRE_TEST_GPU=1"]
fn count_objective_ignores_packing_and_matches_cpu_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let cpu=Device::cpu().autodiff();let head=count_objective_head(&cpu);
    let gpu=dre_core::gpu_device().autodiff();
    let expected=count_objective_packing(&head,&cpu);
    // `fork`, not `to_device`: moved parameters must be new autodiff leaves, or the CUDA graph
    // drops their adjoints after backward and every gradient lookup returns None.
    let actual=count_objective_packing(&head.clone().fork(&gpu),&gpu);
    for (actual,expected) in actual.iter().zip(&expected) {assert_same_count_case(actual,expected,1e-4,"CUDA vs cube CPU");}
}

#[cfg(feature="cuda")]
#[test]
#[ignore="H049 CUDA auxiliary score, shared gradients and count-node flows; requires DRE_TEST_GPU=1"]
fn count_tuple_auxiliary_matches_extraction_and_gradient_gpu(){
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let cpu=Device::cpu().autodiff();let head=count_objective_head(&cpu);
    let expected=count_tuple_case(&head,&cpu);
    let gpu=dre_core::gpu_device().autodiff();
    let actual=count_tuple_case(&head.fork(&gpu),&gpu);
    assert!((actual.0-expected.0).abs()<1e-4*(1.0+expected.0.abs()));
    for (actual,expected) in actual.1.into_iter().zip(expected.1){
        assert!((actual-expected).abs()<1e-4*(1.0+expected.abs()));
    }
}
