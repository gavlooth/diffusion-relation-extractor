//! Final-assignment supervision for all eight learned-policy rounds; unknown fields never become NONE labels.
use super::*;
use burn::tensor::activation::sigmoid;
use dre_relations::learned_output::{KnownBinaryTargets,binary_bce};
use dre_relations::remask::{REFINEMENT_ROUNDS,REMASK_FIELDS};
use dre_relations::training::query_chain::QueryRefinement;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Correctness {Unknown,Right,Wrong}
#[derive(Clone,Debug)]
pub(super) struct QueryGoldFields {
    flat:usize,row:usize,first_token:usize,end_token:usize,
    relations:Vec<usize>,boundaries:[Option<usize>;4],evidence:Vec<(usize,usize)>,observed:[bool;4],
}
#[derive(Clone,Debug)]
struct Prediction {relation:Option<usize>,boundaries:[Option<usize>;4],evidence:Option<(usize,usize)>}

pub(super) fn gold_fields(context:&SourcePointerContext,targets:&RelationTargets,loss_documents:&[QueryLossDocument],
    packed_indices:&[usize],documents:&[PackedDocument],examples:&[ProductionExample],observed:&[[Option<PointerEndpoint>;4]],
    slots_per_row:usize)->Vec<QueryGoldFields> {
    let mut result=Vec::new();
    let [batch,queries,_]=context.prior.dims();
    debug_assert_eq!(queries,slots_per_row);
    debug_assert_eq!(observed.len(),batch*queries);
    debug_assert_eq!(loss_documents.len(),packed_indices.len(),"every loss document needs its packed owner");
    for (loss,&packed) in loss_documents.iter().zip(packed_indices) {
        debug_assert!(packed<documents.len(),"loss document owner is outside the packed document list");
        let document=&documents[packed];
        debug_assert!(loss.row==document.row&&loss.row<batch&&loss.queries.start<=loss.queries.end
            &&loss.queries.end<=slots_per_row,"policy gold queries are outside their physical row");
        debug_assert_eq!(loss.pointer_weights.len(),loss.queries.len());
        debug_assert_eq!(loss.pointer_alternatives.len(),loss.queries.len());
        for (local,query) in loss.queries.clone().enumerate() {
            let flat=loss.row*slots_per_row+query;
            let relations=if targets.relation_weight(flat)>0.0 {targets.labels(flat).to_vec()}else{Vec::new()};
            let boundaries=std::array::from_fn(|field| {
                (loss.pointer_weights[local][field]>0.0).then(||loss.pointer_alternatives[local][field].first()
                    .and_then(|&endpoint|context.raw_offset(loss.row,endpoint))).flatten()
            });
            let evidence=if targets.evidence_weight(flat)>0.0 {targets.evidence_spans(flat).to_vec()}else{Vec::new()};
            let observed=observed[flat].map(|value|value.is_some());
            if relations.is_empty()&&evidence.is_empty()&&(0..4).all(|field|boundaries[field].is_none()||observed[field]) {continue;}
            result.push(QueryGoldFields {flat,row:loss.row,first_token:document.first_token,
                end_token:document.first_token+examples[document.example].tokenized.len(),relations,boundaries,evidence,observed});
        }
    }
    result
}
fn prediction(context:&SourcePointerContext,gold:&QueryGoldFields,values:&[i32])->Prediction {
    let index=|value:i32|usize::try_from(value).ok();
    let boundaries=std::array::from_fn(|field| {
        if gold.observed[field]||gold.boundaries[field].is_none() {return None;}
        let token=index(values[1+field*2])?;let byte_offset=index(values[2+field*2])?;
        if !(gold.first_token..gold.end_token).contains(&token) {return None;}
        context.raw_offset(gold.row,PointerEndpoint {token,byte_offset})
    });
    Prediction {relation:index(values[0]),boundaries,evidence:index(values[9]).zip(index(values[10]))}
}
fn correctness(gold:&QueryGoldFields,predicted:&Prediction)->[Correctness;REMASK_FIELDS] {
    let mut fields=[Correctness::Unknown;REMASK_FIELDS];
    if !gold.relations.is_empty() {fields[0]=if predicted.relation.is_some_and(|label|gold.relations.contains(&label)) {Correctness::Right}else{Correctness::Wrong};}
    for field in 0..4 {
        fields[1+field]=if gold.observed[field] {Correctness::Right}else {match gold.boundaries[field] {
            Some(expected) if predicted.boundaries[field]==Some(expected)=>Correctness::Right,
            Some(_)=>Correctness::Wrong,None=>Correctness::Unknown,
        }};
    }
    if !gold.evidence.is_empty() {fields[5]=if predicted.evidence.is_some_and(|span|gold.evidence.contains(&span)) {
        Correctness::Right
    }else{Correctness::Wrong};}
    fields
}
fn settled_suffix(fields:&[[Correctness;REMASK_FIELDS]])->Vec<Option<bool>> {
    let mut suffix=Correctness::Right;let mut result=vec![None;fields.len()];
    for (round,fields) in fields.iter().enumerate().rev() {
        for &field in fields {
            suffix=match (suffix,field) {(Correctness::Wrong,_)|(_,Correctness::Wrong)=>Correctness::Wrong,
                (Correctness::Unknown,_)|(_,Correctness::Unknown)=>Correctness::Unknown,_=>Correctness::Right};
        }
        result[round]=match suffix {Correctness::Right=>Some(true),Correctness::Wrong=>Some(false),Correctness::Unknown=>None};
    }
    result
}
fn field_label(status:Correctness,field:usize,observed:&[bool;4])->Option<bool> {
    if (1..=4).contains(&field)&&observed[field-1] {return None;}
    match status {Correctness::Unknown=>None,Correctness::Right=>Some(false),Correctness::Wrong=>Some(true)}
}

#[derive(Default)]
struct BinarySelection {indices:Vec<usize>,labels:Vec<f32>}
impl BinarySelection {
    fn push(&mut self,index:usize,label:bool) {self.indices.push(index);self.labels.push(f32::from(label));}
    fn counts(&self)->(usize,usize) {(self.labels.len(),self.labels.iter().filter(|&&label|label==1.0).count())}
    fn loss(self,logits:Tensor<1>)->Tensor<1> {
        if self.indices.is_empty() {return Tensor::zeros([1],&logits.device());}
        let device=logits.device();let count=self.indices.len();
        debug_assert!(self.indices.iter().all(|&index|index<logits.dims()[0]&&index<=i32::MAX as usize),
            "learned-policy loss selector is outside its flattened logits");
        let indices=Tensor::<1,Int>::from_data(TensorData::new(self.indices.into_iter().map(|index|index as i32).collect::<Vec<_>>(),[count]),&device);
        let selected=logits.select(0,indices);
        binary_bce(selected,&KnownBinaryTargets {labels:self.labels,weights:vec![1.0;count]})
    }
}

pub(super) struct RemaskObjective {
    pub remask:Tensor<1>,pub settled:Tensor<1>,pub known:[usize;2],pub positive:[usize;2],
    pub known_by_round:[[usize;REMASK_FIELDS];REFINEMENT_ROUNDS],pub positive_by_round:[[usize;REMASK_FIELDS];REFINEMENT_ROUNDS],
    pub settled_known:[usize;REFINEMENT_ROUNDS],pub settled_positive:[usize;REFINEMENT_ROUNDS],
    /// Per round: six action counts, six eligible-field counts, settled predictions, real slots.
    pub metric_counts:Tensor<2>,
}
fn metric_counts(refinement:&QueryRefinement,slot_valid:&Tensor<2>)->Tensor<2> {
    let valid=slot_valid.clone().inner();let fields=valid.clone().unsqueeze_dim::<3>(2);
    let rows=refinement.rounds.iter().map(|round| {
        let eligible=(round.observed.clone().inner().ones_like()-round.observed.clone().inner())*fields.clone();
        let actions=(round.remasked.clone().inner()*eligible.clone()).sum_dim(0).sum_dim(1).reshape([REMASK_FIELDS]);
        let denominator=eligible.sum_dim(0).sum_dim(1).reshape([REMASK_FIELDS]);
        let settled=(sigmoid(round.remask.settled_logits.clone().inner()).greater_equal_elem(0.5).float()*valid.clone()).sum();
        Tensor::cat(vec![actions,denominator,settled,valid.clone().sum()],0).unsqueeze_dim::<2>(0)
    }).collect();
    Tensor::cat(rows,0).autodiff()
}

pub(super) fn objective(refinement:&QueryRefinement,context:&SourcePointerContext,slots:&dre_relations::SlotTensors,
    gold:&[QueryGoldFields],profile_context:profile::Context)->Result<RemaskObjective,String> {
    if refinement.rounds.len()!=REFINEMENT_ROUNDS {return Err("learned remask training requires every one of the eight retained rounds".into());}
    let device=context.h_final.device();let [b,m,_]=refinement.rounds[0].argmaxes.dims();let stride=b*m;
    let metrics=metric_counts(refinement,&slots.slot_valid);
    let mut known_by_round=[[0;REMASK_FIELDS];REFINEMENT_ROUNDS];let mut positive_by_round=known_by_round;
    let mut settled_known=[0;REFINEMENT_ROUNDS];let mut settled_positive=settled_known;
    let mut remask=BinarySelection::default();let mut settled=BinarySelection::default();
    if !gold.is_empty() {
        let read_profile=profile::begin("remask_gold_argmax_readback",profile_context);
        debug_assert!(gold.iter().all(|gold|gold.flat<stride&&gold.flat<=i32::MAX as usize),
            "learned-policy owner selector is outside its physical query bank");
        let owners=Tensor::<1,Int>::from_data(TensorData::new(gold.iter().map(|gold|gold.flat as i32).collect::<Vec<_>>(),[gold.len()]),&device);
        let selected=Tensor::cat(refinement.rounds.iter().map(|round|round.argmaxes.clone().reshape([stride,11])
            .select(0,owners.clone()).unsqueeze_dim::<3>(0)).collect(),0);
        let choices=selected.into_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
        profile::finish_host(read_profile);
        let owner_count=gold.len();
        for (owner,gold) in gold.iter().enumerate() {
            let fields=(0..REFINEMENT_ROUNDS).map(|round| {
                let first=(round*owner_count+owner)*11;
                correctness(gold,&prediction(context,gold,&choices[first..first+11]))
            }).collect::<Vec<_>>();
            for (round,status) in fields.iter().enumerate() {
                for (field,&status) in status.iter().enumerate() {
                    let Some(wrong)=field_label(status,field,&gold.observed) else {continue;};
                    remask.push((round*stride+gold.flat)*REMASK_FIELDS+field,wrong);
                    known_by_round[round][field]+=1;positive_by_round[round][field]+=usize::from(wrong);
                }
            }
            for (round,value) in settled_suffix(&fields).into_iter().enumerate() {
                if let Some(value)=value {
                    settled.push(round*stride+gold.flat,value);settled_known[round]+=1;settled_positive[round]+=usize::from(value);
                }
            }
        }
    }
    let (remask_known,remask_positive)=remask.counts();let (settled_count,settled_positives)=settled.counts();
    let loss_profile=profile::begin("remask_settled_losses",profile::Context {supervised:Some(remask_known+settled_count),..profile_context});
    let remask_loss=if remask_known==0 {Tensor::zeros([1],&device)}else {
        remask.loss(Tensor::cat(refinement.rounds.iter().map(|round|round.remask.field_logits.clone().flatten::<1>(0,2)).collect(),0))
    };
    let settled_loss=if settled_count==0 {Tensor::zeros([1],&device)}else {
        settled.loss(Tensor::cat(refinement.rounds.iter().map(|round|round.remask.settled_logits.clone().flatten::<1>(0,1)).collect(),0))
    };
    profile::finish(loss_profile,|buffers| {buffers.push(remask_loss.clone());buffers.push(settled_loss.clone());});
    Ok(RemaskObjective {remask:remask_loss,settled:settled_loss,known:[remask_known,settled_count],positive:[remask_positive,settled_positives],
        known_by_round,positive_by_round,settled_known,settled_positive,metric_counts:metrics})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gold()->QueryGoldFields {
        QueryGoldFields {flat:0,row:0,first_token:0,end_token:10,relations:vec![1],boundaries:[Some(1),Some(4),Some(6),Some(8)],
            evidence:vec![(2,3),(7,8)],observed:[false;4]}
    }
    fn right()->Prediction {Prediction {relation:Some(1),boundaries:[Some(1),Some(4),Some(6),Some(8)],evidence:Some((2,3))}}

    #[test]
    fn exp004_remask_fields_use_coherent_endpoint_targets_and_complete_evidence_pairs_cpu() {
        let gold=gold();assert_eq!(correctness(&gold,&right()),[Correctness::Right;6]);
        let mut mixed=right();mixed.boundaries[1]=Some(8);mixed.evidence=Some((2,8));
        let fields=correctness(&gold,&mixed);
        assert_eq!(fields[1],Correctness::Right);assert_eq!(fields[2],Correctness::Wrong);
        assert_eq!(fields[5],Correctness::Wrong,"gold start and end from different evidence alternatives are not a correct pair");
        let mut observed=gold;observed.observed=[true;4];mixed.boundaries=[None;4];
        let fields=correctness(&observed,&mixed);
        assert!(fields[1..5].iter().all(|&field|field==Correctness::Right));
        for field in 1..5 {assert_eq!(field_label(Correctness::Wrong,field,&observed.observed),None);}
    }

    #[test]
    fn exp004_settled_targets_require_known_correct_entire_future_suffix_cpu() {
        let mut fields=vec![[Correctness::Right;6];8];fields[3][0]=Correctness::Wrong;fields[5][5]=Correctness::Unknown;
        assert_eq!(settled_suffix(&fields),vec![Some(false),Some(false),Some(false),Some(false),None,None,Some(true),Some(true)]);
        let missing_evidence=vec![[Correctness::Right,Correctness::Right,Correctness::Right,Correctness::Right,Correctness::Right,Correctness::Unknown];8];
        assert_eq!(settled_suffix(&missing_evidence),vec![None;8],"missing evidence is not a learned stop label");
    }

    #[test]
    fn exp004_exhaustive_unmatched_query_has_only_relation_label_and_never_none_mention_targets_cpu() {
        let mut gold=gold();gold.relations=vec![0];gold.boundaries=[None;4];gold.evidence.clear();
        let mut predicted=right();predicted.relation=Some(0);predicted.boundaries=[None;4];predicted.evidence=None;
        let fields=correctness(&gold,&predicted);
        assert_eq!(fields,[Correctness::Right,Correctness::Unknown,Correctness::Unknown,Correctness::Unknown,Correctness::Unknown,Correctness::Unknown]);
        assert_eq!(field_label(fields[0],0,&gold.observed),Some(false));
        for field in 1..6 {assert_eq!(field_label(fields[field],field,&gold.observed),None);}
        assert_eq!(settled_suffix(&[fields;8]),vec![None;8]);
        predicted.relation=Some(1);let wrong=correctness(&gold,&predicted);
        assert_eq!(field_label(wrong[0],0,&gold.observed),Some(true));assert_eq!(settled_suffix(&[wrong;8]),vec![Some(false);8]);
        gold.relations.clear();assert_eq!(correctness(&gold,&predicted),[Correctness::Unknown;6]);
    }

    #[test]
    fn exp004_remask_endpoint_correctness_uses_exact_utf8_coordinates_and_owning_document_cpu() {
        let device=Device::ndarray();let layout=DocumentLayout::packed(vec![vec![2,2]],4);
        let plan=SlotPlan::queries(&layout,&[vec![1,1]]).unwrap();
        let offsets=[(0,1),(1,2)];let docs=[
            SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&offsets},
            SourcePointerDocument {row:0,document:1,first_token:2,text:"ab",token_offsets:&offsets}];
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([1,4,4],&device),&docs,Tensor::zeros([4],&device),32).unwrap();
        let gold=QueryGoldFields {flat:0,row:0,first_token:0,end_token:2,relations:vec![1],boundaries:[Some(1),Some(2),Some(0),Some(1)],
            evidence:vec![(0,1)],observed:[false;4]};
        let mut choices=[1,0,1,1,1,0,0,0,1,0,1];
        assert_eq!(correctness(&gold,&prediction(&context,&gold,&choices)),[Correctness::Right;6]);
        choices[1]=1;choices[2]=0;
        assert_eq!(correctness(&gold,&prediction(&context,&gold,&choices)),[Correctness::Right;6],
            "the end of one token and the next token's start can encode the same raw byte");
        choices[1]=2;choices[2]=1;
        assert_eq!(correctness(&gold,&prediction(&context,&gold,&choices))[1],Correctness::Wrong,
            "the same raw offset in another packed document is not a correct endpoint");
    }

    #[test]
    fn exp004_eight_round_remask_and_settled_bce_train_real_policy_parameters_and_inputs_cpu() {
        let device=Device::ndarray().autodiff();device.seed(8801);
        let model=dre_relations::remask::RemaskDecider::new(4,8,&device);
        let hidden=Tensor::ones([1,1,4],&device).require_grad();let features=Tensor::full([1,1,90],0.2,&device).require_grad();
        let outputs=(0..8).map(|round|model.forward(hidden.clone(),features.clone(),round)).collect::<Vec<_>>();
        let mut field_targets=BinarySelection::default();let mut settled_targets=BinarySelection::default();
        let gold=gold();let fields=(0..8).map(|round| {
            let mut predicted=right();if round<4 {predicted.boundaries[0]=None;}correctness(&gold,&predicted)
        }).collect::<Vec<_>>();
        for (round,status) in fields.iter().enumerate() {for field in 0..6 {
            if let Some(label)=field_label(status[field],field,&gold.observed) {field_targets.push(round*6+field,label);}
        }}
        for (round,label) in settled_suffix(&fields).into_iter().enumerate() {settled_targets.push(round,label.unwrap());}
        assert_eq!(field_targets.counts(),(48,4));assert_eq!(settled_targets.counts(),(8,4));
        let field=field_targets.loss(Tensor::cat(outputs.iter().map(|output|output.field_logits.clone().flatten::<1>(0,2)).collect(),0));
        let settled=settled_targets.loss(Tensor::cat(outputs.iter().map(|output|output.settled_logits.clone().flatten::<1>(0,1)).collect(),0));
        let gradients=(field+settled).backward();
        assert!(host(model.output.weight.val().grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-9));
        assert!(host(hidden.grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-9));
        assert!(host(features.grad(&gradients).unwrap()).iter().any(|value|value.abs()>1e-9));
    }

    #[test]
    fn exp004_unknown_remask_and_settled_losses_have_no_policy_or_input_gradient_cpu() {
        let device=Device::ndarray().autodiff();let model=dre_relations::remask::RemaskDecider::new(4,8,&device);
        let hidden=Tensor::ones([1,1,4],&device).require_grad();let features=Tensor::zeros([1,1,90],&device).require_grad();
        let output=model.forward(hidden.clone(),features.clone(),0);
        let loss=BinarySelection::default().loss(output.field_logits.flatten::<1>(0,2))
            +BinarySelection::default().loss(output.settled_logits.flatten::<1>(0,1));
        assert_eq!(host(loss.clone()),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=(loss+anchor).backward();
        assert!(model.output.weight.val().grad(&gradients).is_none());assert!(hidden.grad(&gradients).is_none());assert!(features.grad(&gradients).is_none());
    }
}
