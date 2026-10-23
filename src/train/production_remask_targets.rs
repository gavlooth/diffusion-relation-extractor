//! Fixed call-one target tracking for retained answers and observed next-proposal outcomes.
use super::*;
use dre_relations::learned_output::{KnownBinaryTargets,binary_bce};
use dre_relations::training::query_chain::QueryRefinement;

pub(super) const POLICY_METRIC_COLUMNS:usize=33;
pub(super) type PolicySpans=BTreeMap<(usize,usize,usize),Vec<(usize,usize)>>;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Correctness {Unknown,Right,Wrong}
impl Correctness {
    fn label(self)->Option<bool> {match self {Self::Unknown=>None,Self::Right=>Some(true),Self::Wrong=>Some(false)}}
}
#[derive(Clone,Debug)]
pub(super) struct QueryGoldFields {
    flat:usize,row:usize,first_token:usize,end_token:usize,
    relations:Vec<usize>,spans:[Vec<(usize,usize)>;2],evidence:Vec<(usize,usize)>,observed:[bool;4],weights:[f32;4],
}
impl QueryGoldFields {
    pub(super) fn spans_only(&mut self) {
        self.relations.clear();self.evidence.clear();self.weights[0]=0.0;self.weights[3]=0.0;
    }
    pub(super) fn relations_only(&mut self) {
        self.spans=[Vec::new(),Vec::new()];self.weights[1]=0.0;self.weights[2]=0.0;
    }
}
#[derive(Clone,Debug)]
struct Prediction {relation:Option<usize>,spans:[Option<(usize,usize)>;2],evidence:Option<(usize,usize)>}

pub(super) fn gold_fields(context:&SourcePointerContext,targets:&RelationTargets,spans:&PolicySpans,
    packed_indices:&[usize],documents:&[PackedDocument],examples:&[ProductionExample],observed:&[[Option<PointerEndpoint>;4]],
    slots_per_row:usize)->Vec<QueryGoldFields> {
    let mut result=Vec::new();
    let [batch,queries,_]=context.prior.dims();
    debug_assert_eq!(queries,slots_per_row);debug_assert_eq!(observed.len(),batch*queries);
    for &packed in packed_indices {
        let document=&documents[packed];
        for query in document.queries.clone() {
            let flat=document.row*slots_per_row+query;
            let relation_weight=targets.relation_weight(flat);
            let relations=if relation_weight>0.0 {targets.labels(flat).to_vec()}else{Vec::new()};
            let spans=std::array::from_fn(|role|spans.get(&(document.row,query,role)).cloned().unwrap_or_default());
            let evidence=if targets.evidence_weight(flat)>0.0 {targets.evidence_spans(flat).to_vec()}else{Vec::new()};
            let weights=[relation_weight,if spans[0].is_empty(){0.0}else{relation_weight},
                if spans[1].is_empty(){0.0}else{relation_weight},targets.evidence_weight(flat)];
            if weights.iter().all(|&weight|weight==0.0) {continue;}
            result.push(QueryGoldFields {flat,row:document.row,first_token:document.first_token,
                end_token:document.first_token+examples[document.example].tokenized.len(),relations,spans,evidence,
                observed:observed[flat].map(|value|value.is_some()),weights});
        }
    }
    result
}
fn prediction(context:&SourcePointerContext,gold:&QueryGoldFields,values:&[i32])->Prediction {
    let index=|value:i32|usize::try_from(value).ok();
    let endpoint=|field:usize| {
        let token=index(values[1+field*2])?;let byte_offset=index(values[2+field*2])?;
        if !(gold.first_token..gold.end_token).contains(&token) {return None;}
        context.raw_offset(gold.row,PointerEndpoint {token,byte_offset})
    };
    let spans=std::array::from_fn(|role|endpoint(role*2).zip(endpoint(role*2+1)).filter(|&(start,end)|start<end));
    let evidence=index(values[9]).zip(index(values[10])).filter(|&(start,end)|
        gold.first_token<=start&&start<=end&&end<gold.end_token);
    Prediction {relation:index(values[0]),spans,evidence}
}
fn correctness(gold:&QueryGoldFields,predicted:&Prediction)->[Correctness;4] {
    let mut fields=[Correctness::Unknown;4];
    if !gold.relations.is_empty() {fields[0]=if predicted.relation.is_some_and(|label|gold.relations.contains(&label)) {Correctness::Right}else{Correctness::Wrong};}
    for role in 0..2 {
        if !gold.spans[role].is_empty() {fields[1+role]=if predicted.spans[role].is_some_and(|span|gold.spans[role].contains(&span)) {
            Correctness::Right
        }else{Correctness::Wrong};}
    }
    if !gold.evidence.is_empty() {fields[3]=if predicted.evidence.is_some_and(|span|gold.evidence.contains(&span)) {
        Correctness::Right
    }else{Correctness::Wrong};}
    fields
}
fn replacement_label(current:Correctness,retained:Correctness)->Option<bool> {
    match (current,retained) {(Correctness::Right,Correctness::Wrong)=>Some(true),
        (Correctness::Wrong,Correctness::Right)=>Some(false),_=>None}
}
fn field_role(field:usize)->usize {match field {0=>0,1|2=>1,3|4=>2,5=>3,_=>unreachable!("six action fields")}}
fn discordant(current:&[i32],retained:&[i32],role:usize)->bool {
    let range=match role {0=>0..1,1=>1..5,2=>5..9,3=>9..11,_=>unreachable!("four retained fields")};
    current[range.clone()]!=retained[range]
}

#[derive(Default)]
struct BinarySelection {indices:Vec<usize>,labels:Vec<f32>,weights:Vec<f32>}
impl BinarySelection {
    fn push(&mut self,index:usize,label:bool,weight:f32) {
        if weight==0.0 {return;}
        self.indices.push(index);self.labels.push(f32::from(label));self.weights.push(weight);
    }
    fn normalize_documents(&mut self,documents:&[(usize,usize)])->usize {
        assert_eq!(documents.len(),self.weights.len());
        let mut mass=BTreeMap::<(usize,usize),f32>::new();
        for (&document,&weight) in documents.iter().zip(&self.weights) {*mass.entry(document).or_default()+=weight;}
        for (weight,document) in self.weights.iter_mut().zip(documents) {*weight/=mass[document];}
        mass.len()
    }
    fn counts(&self)->(usize,usize) {(self.labels.len(),self.labels.iter().filter(|&&label|label==1.0).count())}
    fn loss(self,logits:Tensor<1>)->Tensor<1> {
        if self.indices.is_empty() {return Tensor::zeros([1],&logits.device());}
        let device=logits.device();let count=self.indices.len();
        debug_assert!(self.indices.iter().all(|&index|index<logits.dims()[0]&&index<=i32::MAX as usize),
            "refinement loss selector is outside its flattened logits");
        let indices=Tensor::<1,Int>::from_data(TensorData::new(self.indices.into_iter().map(|index|index as i32).collect::<Vec<_>>(),[count]),&device);
        binary_bce(logits.select(0,indices),&KnownBinaryTargets {labels:self.labels,weights:self.weights})
    }
}

pub(super) struct RefinementObjective {
    pub acceptance:Tensor<1>,pub replacement:Tensor<1>,pub keep_outcome:Tensor<1>,pub remask_outcome:Tensor<1>,
    pub known:[usize;4],pub positive:[usize;4],
    pub acceptance_known:Vec<[usize;4]>,pub acceptance_positive:Vec<[usize;4]>,
    pub replacement_known:Vec<[usize;4]>,pub replacement_positive:Vec<[usize;4]>,
    pub outcome_known:Vec<[[usize;6];2]>,pub outcome_positive:Vec<[[usize;6];2]>,
    /// policy6, taken6, flips6, eligible6, accepted4, replaced4, real slots1.
    pub metric_counts:Tensor<2>,
}
fn metric_counts(refinement:&QueryRefinement,slot_valid:&Tensor<2>)->Tensor<2> {
    let valid=slot_valid.clone().inner();let fields=valid.clone().unsqueeze_dim::<3>(2);
    let rows=refinement.rounds.iter().map(|round| {
        let eligible=if round.outcome_logits.is_some() {
            (round.observed.clone().inner().ones_like()-round.observed.clone().inner())*fields.clone()
        }else{Tensor::zeros(round.observed.dims(),&valid.device())};
        let sum=|values:Tensor<3>|values.sum_dim(0).sum_dim(1).flatten::<1>(0,2);
        Tensor::cat(vec![sum(round.policy_remasked.clone().inner()*eligible.clone()),
            sum(round.remasked.clone().inner()*eligible.clone()),sum(round.exploration_flipped.clone().inner()*eligible.clone()),
            sum(eligible),sum(round.accepted.clone().inner()*fields.clone()),sum(round.replaced.clone().inner()*fields.clone()),
            valid.clone().sum()],0).unsqueeze_dim::<2>(0)
    }).collect();
    Tensor::cat(rows,0).autodiff()
}

pub(super) fn objective(refinement:&QueryRefinement,context:&SourcePointerContext,slots:&dre_relations::SlotTensors,
    gold:&[QueryGoldFields],profile_context:profile::Context)->Result<RefinementObjective,String> {
    objective_impl(refinement,context,slots,gold,profile_context,false)
}

/// A5 gives each document equal loss mass independently of its source-query or entity-pair count.
pub(super) fn document_objective(refinement:&QueryRefinement,context:&SourcePointerContext,slots:&dre_relations::SlotTensors,
    gold:&[QueryGoldFields],profile_context:profile::Context)->Result<RefinementObjective,String> {
    objective_impl(refinement,context,slots,gold,profile_context,true)
}

fn objective_impl(refinement:&QueryRefinement,context:&SourcePointerContext,slots:&dre_relations::SlotTensors,
    gold:&[QueryGoldFields],profile_context:profile::Context,normalize_documents:bool)->Result<RefinementObjective,String> {
    let rounds=refinement.rounds.len();
    if rounds==0 {return Err("refinement training requires at least one live call".into());}
    if refinement.rounds.iter().enumerate().any(|(round,output)|output.outcome_logits.is_some()!=(round+1<rounds)) {
        return Err("outcome logits must exist only between calls in the same query layout".into());
    }
    let device=context.h_final.device();let [b,m,_]=refinement.rounds[0].argmaxes.dims();let stride=b*m;
    let metrics=metric_counts(refinement,&slots.slot_valid);
    let mut acceptance_known=vec![[0;4];rounds];let mut acceptance_positive=acceptance_known.clone();
    let mut replacement_known=vec![[0;4];rounds];let mut replacement_positive=replacement_known.clone();
    let mut outcome_known=vec![[[0;6];2];rounds-1];let mut outcome_positive=outcome_known.clone();
    let mut acceptance=BinarySelection::default();let mut replacement=BinarySelection::default();
    let mut outcomes:[BinarySelection;2]=std::array::from_fn(|_|BinarySelection::default());
    let mut selection_documents:[Vec<(usize,usize)>;4]=std::array::from_fn(|_|Vec::new());
    if !gold.is_empty() {
        let read_profile=profile::begin("refinement_target_tracking_readback",profile_context);
        debug_assert!(gold.iter().all(|gold|gold.flat<stride&&gold.flat<=i32::MAX as usize));
        let owners=Tensor::<1,Int>::from_data(TensorData::new(gold.iter().map(|gold|gold.flat as i32).collect::<Vec<_>>(),[gold.len()]),&device);
        // Integers preserve exact token/byte choices. Retained entries are the pre-acceptance snapshot.
        let rows=refinement.rounds.iter().enumerate().map(|(round,output)| {
            let (value,filled)=if round==0 {(Tensor::<3,Int>::zeros([b,m,11],&device),Tensor::<3,Int>::zeros([b,m,4],&device))}
                else {(refinement.rounds[round-1].retained.value.clone(),refinement.rounds[round-1].retained.filled.clone().int())};
            Tensor::cat(vec![output.argmaxes.clone(),value,filled,output.remasked.clone().int(),output.acceptance_eligible.clone().int()],2)
                .reshape([stride,36]).select(0,owners.clone()).unsqueeze_dim::<3>(0)
        }).collect();
        let choices=Tensor::cat(rows,0).into_data().try_to_vec_as::<i32>().map_err(|error|error.to_string())?;
        profile::finish_host(read_profile);
        let owner_count=gold.len();
        for (owner,gold) in gold.iter().enumerate() {
            let row=|round:usize| {let first=(round*owner_count+owner)*36;&choices[first..first+36]};
            let correctness_by_round= (0..rounds).map(|round|
                correctness(gold,&prediction(context,gold,&row(round)[..11]))).collect::<Vec<_>>();
            for round in 0..rounds {
                let values=row(round);let current=correctness_by_round[round];
                let retained=correctness(gold,&prediction(context,gold,&values[11..22]));
                for role in 0..4 {
                    if values[32+role]==0||gold.weights[role]==0.0 {continue;}
                    let base=(round*stride+gold.flat)*8;
                    if values[22+role]==0 {
                        if let Some(label)=current[role].label() {
                            acceptance.push(base+role,label,gold.weights[role]);
                            selection_documents[0].push((gold.row,gold.first_token));
                            acceptance_known[round][role]+=1;acceptance_positive[round][role]+=usize::from(label);
                        }
                    }else if discordant(&values[..11],&values[11..22],role) {
                        if let Some(label)=replacement_label(current[role],retained[role]) {
                            replacement.push(base+4+role,label,gold.weights[role]);
                            selection_documents[1].push((gold.row,gold.first_token));
                            replacement_known[round][role]+=1;replacement_positive[round][role]+=usize::from(label);
                        }
                    }
                }
                if round+1==rounds {continue;}
                for field in 0..6 {
                    if (1..=4).contains(&field)&&gold.observed[field-1] {continue;}
                    let role=field_role(field);
                    if gold.weights[role]==0.0 {continue;}
                    let Some(label)=correctness_by_round[round+1][role].label() else {continue;};
                    let arm=usize::from(values[26+field]!=0);
                    outcomes[arm].push((round*stride+gold.flat)*12+field*2+arm,label,gold.weights[role]);
                    selection_documents[2+arm].push((gold.row,gold.first_token));
                    outcome_known[round][arm][field]+=1;outcome_positive[round][arm][field]+=usize::from(label);
                }
            }
        }
    }
    let [keep,remask]=outcomes;
    let mut selections=[acceptance,replacement,keep,remask];
    let document_counts=if normalize_documents {
        std::array::from_fn(|index|selections[index].normalize_documents(&selection_documents[index]) as f64)
    }else{[1.0;4]};
    let counts=selections.each_ref().map(|selection|selection.counts());
    let known=counts.map(|(known,_)|known);let positive=counts.map(|(_,positive)|positive);
    let loss_profile=profile::begin("refinement_acceptance_outcome_losses",profile::Context {supervised:Some(known.iter().sum()),..profile_context});
    let acceptance_logits=(known[0]+known[1]>0).then(||Tensor::cat(refinement.rounds.iter()
        .map(|round|round.acceptance_logits.clone().flatten::<1>(0,2)).collect(),0));
    let outcome_logits=(known[2]+known[3]>0).then(||Tensor::cat(refinement.rounds.iter()
        .filter_map(|round|round.outcome_logits.as_ref().map(|logits|logits.clone().flatten::<1>(0,2))).collect(),0));
    let [acceptance,replacement,keep,remask]=selections;
    let acceptance=if known[0]==0 {Tensor::zeros([1],&device)}else{acceptance.loss(acceptance_logits.as_ref().unwrap().clone())*document_counts[0]};
    let replacement=if known[1]==0 {Tensor::zeros([1],&device)}else{replacement.loss(acceptance_logits.unwrap())*document_counts[1]};
    let keep_outcome=if known[2]==0 {Tensor::zeros([1],&device)}else{keep.loss(outcome_logits.as_ref().unwrap().clone())*document_counts[2]};
    let remask_outcome=if known[3]==0 {Tensor::zeros([1],&device)}else{remask.loss(outcome_logits.unwrap())*document_counts[3]};
    profile::finish(loss_profile,|buffers| {buffers.push(acceptance.clone());buffers.push(replacement.clone());
        buffers.push(keep_outcome.clone());buffers.push(remask_outcome.clone());});
    Ok(RefinementObjective {acceptance,replacement,keep_outcome,remask_outcome,known,positive,acceptance_known,acceptance_positive,
        replacement_known,replacement_positive,outcome_known,outcome_positive,metric_counts:metrics})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gold()->QueryGoldFields {
        QueryGoldFields {flat:0,row:0,first_token:0,end_token:10,relations:vec![1],spans:[vec![(1,4),(6,8)],vec![(2,5)]],
            evidence:vec![(2,3),(7,8)],observed:[false;4],weights:[1.0;4]}
    }
    fn right()->Prediction {Prediction {relation:Some(1),spans:[Some((1,4)),Some((2,5))],evidence:Some((2,3))}}

    #[test]
    fn exp004_policy_roles_accept_all_mentions_but_never_mixed_endpoints_cpu() {
        let gold=gold();let mut predicted=right();assert_eq!(correctness(&gold,&predicted),[Correctness::Right;4]);
        predicted.spans[0]=Some((6,8));assert_eq!(correctness(&gold,&predicted)[1],Correctness::Right);
        predicted.spans[0]=Some((1,8));predicted.evidence=Some((2,8));
        let fields=correctness(&gold,&predicted);assert_eq!(fields[1],Correctness::Wrong);assert_eq!(fields[3],Correctness::Wrong);
        assert_eq!(field_role(1),field_role(2));assert_eq!(field_role(3),field_role(4));
    }

    #[test]
    fn exp004_replacement_has_only_known_discordant_correctness_labels_cpu() {
        for current in [Correctness::Unknown,Correctness::Right,Correctness::Wrong] {
            for retained in [Correctness::Unknown,Correctness::Right,Correctness::Wrong] {
                let expected=match (current,retained) {(Correctness::Right,Correctness::Wrong)=>Some(true),
                    (Correctness::Wrong,Correctness::Right)=>Some(false),_=>None};
                assert_eq!(replacement_label(current,retained),expected);
            }
        }
    }

    #[test]
    fn exp004_known_absence_does_not_create_role_or_evidence_labels_cpu() {
        let mut gold=gold();gold.relations=vec![0];gold.spans=[Vec::new(),Vec::new()];gold.evidence.clear();
        let mut predicted=right();predicted.relation=Some(0);
        assert_eq!(correctness(&gold,&predicted),[Correctness::Right,Correctness::Unknown,Correctness::Unknown,Correctness::Unknown]);
        gold.relations.clear();assert_eq!(correctness(&gold,&predicted),[Correctness::Unknown;4]);
    }

    #[test]
    fn exp004_policy_span_alignment_uses_owning_document_and_utf8_boundaries_cpu() {
        let device=Device::ndarray();let layout=DocumentLayout::packed(vec![vec![2,2]],4);
        let plan=SlotPlan::queries(&layout,&[vec![1,1]]).unwrap();let offsets=[(0,2),(2,3)];
        let docs=[SourcePointerDocument {row:0,document:0,first_token:0,text:"éa",token_offsets:&offsets},
            SourcePointerDocument {row:0,document:1,first_token:2,text:"éa",token_offsets:&offsets}];
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([1,4,4],&device),&docs,Tensor::zeros([4],&device),32).unwrap();
        let mut gold=gold();gold.end_token=2;gold.spans=[vec![(2,3)],Vec::new()];
        let mut values=[1,0,2,1,1,0,0,0,2,0,1];
        assert_eq!(correctness(&gold,&prediction(&context,&gold,&values))[1],Correctness::Right);
        values[1]=1;values[2]=0;assert_eq!(correctness(&gold,&prediction(&context,&gold,&values))[1],Correctness::Right);
        values[1]=2;assert_eq!(correctness(&gold,&prediction(&context,&gold,&values))[1],Correctness::Wrong);
        values[1]=0;values[2]=1;assert_eq!(prediction(&context,&gold,&values).spans[0],None,"inside UTF-8 is not an endpoint");
    }

    #[test]
    fn exp004_only_taken_arm_has_outcome_gradient_and_empty_arm_is_zero_cpu() {
        let device=Device::ndarray().autodiff();let logits=Tensor::<1>::from_floats([0.4,f32::NAN],&device).require_grad();
        let mut keep=BinarySelection::default();keep.push(0,true,0.25);
        let loss=keep.loss(logits.clone());assert!(host(loss.clone())[0].is_finite());
        let gradients=loss.backward();let values=host(logits.grad(&gradients).unwrap());
        assert!(values[0]<0.0);assert_eq!(values[1],0.0,"untaken arm receives no counterfactual label");
        let unknown=BinarySelection::default().loss(logits.clone());assert_eq!(host(unknown.clone()),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=(unknown+anchor).backward();
        assert!(logits.grad(&gradients).is_none());
    }

    #[test]
    fn exp004_keep_and_remask_losses_reduce_over_their_own_weighted_known_samples_cpu() {
        let device=Device::ndarray();let logits=Tensor::<1>::from_floats([0.0,0.0,0.0],&device);
        let mut keep=BinarySelection::default();keep.push(0,true,0.25);
        let mut remask=BinarySelection::default();remask.push(1,false,1.0);remask.push(2,true,1.0);
        let value=host(keep.loss(logits.clone())+remask.loss(logits))[0];
        assert!((value-2.0*std::f32::consts::LN_2).abs()<1e-6);
    }

    #[test]
    fn exp004_outcomes_align_taken_actions_with_next_raw_call_and_ignore_unknown_padding_cpu() {
        use dre_relations::diffusion_scheduler::RefinementRound;
        use dre_relations::pointer::{PointerLogits,PointerState,PointerStepOutput};
        use dre_relations::remask::RetainedAnswer;
        let device=Device::ndarray().autodiff();let layout=DocumentLayout::packed(vec![vec![2]],2);
        let plan=SlotPlan::queries(&layout,&[vec![1]]).unwrap().with_slot_padding(2);let slots=plan.tensors(&device);
        let offsets=[(0,1),(1,2)];let docs=[SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&offsets}];
        let context=SourcePointerContext::new_padded(&plan,Tensor::zeros([1,2,4],&device),&docs,Tensor::zeros([4],&device),32).unwrap();
        let initial=PointerState::initial(&context,&[[None;4];2]).unwrap();
        let state=dre_relations::SoftState::initial(&plan,&slots,2,None,&device);
        let retained=RetainedAnswer::empty(1,2,2,&device);
        let joint=dre_relations::joint_circuit::JointCircuitConfig::new(4,2).with_states(2).init(&device);
        let tables=joint.endpoint_tables(&context);
        let mut outcome_leaves=Vec::new();
        let rounds=(0..8).map(|round| {
            let mut choices=vec![0i32;22];choices[0]=i32::from(round%2==0);
            for field in 0..4 {choices[1+field*2]=2;}
            let mut actions=vec![0.0;12];actions[0]=f32::from(round%2==1&&round<7);
            let actions=Tensor::from_data(TensorData::new(actions,[1,2,6]),&device);
            let outcome_logits=(round<7).then(|| {
                let mut values=vec![f32::NAN;24];values[round%2]=0.0;
                let logits=Tensor::from_data(TensorData::new(values,[1,2,12]),&device).require_grad();
                outcome_leaves.push(logits.clone());logits
            });
            let output=PointerStepOutput {annotations:dre_relations::state::StepOutput {
                    relation:Tensor::from_data(TensorData::new(if round%2==0 {vec![0.0,4.0,0.0,0.0]}else{vec![4.0,0.0,0.0,0.0]},[1,2,2]),&device),
                    evidence_start:Tensor::zeros([1,2,2],&device),
                    evidence_end:Tensor::zeros([1,2,2],&device)},
                    pointers:PointerLogits {token:std::array::from_fn(|_|Tensor::from_data(
                        TensorData::new(vec![-4.0,-4.0,4.0,0.0,0.0,0.0],[1,2,3]),&device)),
                        byte:std::array::from_fn(|_|Tensor::zeros([1,2,32],&device)),
                        byte_queries:std::array::from_fn(|_|Tensor::zeros([1,2,4],&device))},
                    hidden:Tensor::zeros([1,2,4],&device)};
            let supplied=dre_relations::joint_circuit::CircuitEvidence::empty(1,2,&device);
            let circuit=joint.call(output.hidden.clone(),output.annotations.relation.clone(),&output.pointers.token,&tables,&slots.slot_valid);
            let (conditional_relation,conditional_tokens)=circuit.conditional_log_marginals(&supplied,true);
            RefinementRound {output,circuit,supplied,conditional_relation,conditional_tokens,
                annotations:state.clone(),pointers:initial.clone(),active:slots.slot_valid.clone(),
                acceptance_logits:Tensor::full([1,2,8],-1.0,&device),
                acceptance_eligible:Tensor::from_data(TensorData::new(vec![1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[1,2,4]),&device),
                outcome_logits,acceptance_features:Tensor::zeros([1,2,dre_relations::remask::REMASK_FEATURES],&device),
                outcome_features:(round<7).then(||Tensor::zeros([1,2,dre_relations::remask::REMASK_FEATURES],&device)),
                policy_remasked:actions.clone(),remasked:actions,exploration_flipped:Tensor::zeros([1,2,6],&device),
                observed:Tensor::zeros([1,2,6],&device),argmaxes:Tensor::from_data(TensorData::new(choices,[1,2,11]),&device),
                retained:retained.snapshot(),accepted:Tensor::zeros([1,2,4],&device),replaced:Tensor::zeros([1,2,4],&device),
            }
        }).collect();
        let refinement=QueryRefinement {rounds,initial_pointers:initial,retained};
        let mut target=gold();target.end_token=2;target.spans=[Vec::new(),Vec::new()];target.evidence.clear();target.weights=[1.0,0.0,0.0,0.0];
        let objective=objective(&refinement,&context,&slots,&[target],profile::Context::default()).unwrap();
        assert_eq!(objective.known,[8,0,4,3]);assert_eq!(objective.positive,[4,0,0,3]);
        for round in 0..7 {
            assert_eq!(objective.outcome_known[round][round%2][0],1);
            assert_eq!(objective.outcome_known[round].iter().flatten().sum::<usize>(),1);
        }
        let gradients=(objective.keep_outcome+objective.remask_outcome).backward();
        for (round,logits) in outcome_leaves.iter().enumerate() {
            let values=host(logits.grad(&gradients).unwrap());let taken=round%2;
            assert!(if taken==0 {values[taken]>0.0}else{values[taken]<0.0},
                "call k action learns raw correctness at k+1, not its own proposal");
            for (index,value) in values.into_iter().enumerate() {if index!=taken {assert_eq!(value,0.0);}}
        }
        assert!(refinement.rounds[7].outcome_logits.is_none());
    }

    #[test]
    fn exp004_a5_policy_reduction_normalizes_known_actions_per_document_cpu() {
        let device=Device::ndarray().autodiff();let logits=Tensor::<1>::from_floats([0.0,2.0,2.0,2.0],&device).require_grad();
        let mut selection=BinarySelection::default();
        selection.push(0,true,1.0);for index in 1..4 {selection.push(index,false,1.0);}
        let documents=selection.normalize_documents(&[(0,0),(0,1),(0,1),(0,1)]);
        assert_eq!(documents,2);assert_eq!(selection.weights,vec![1.0,1.0/3.0,1.0/3.0,1.0/3.0]);
        let loss=selection.loss(logits.clone())*documents as f64;
        let expected=std::f32::consts::LN_2+(1.0f32+2.0f32.exp()).ln();
        assert!((host(loss.clone())[0]-expected).abs()<1e-6);
        let gradients=loss.backward();let gradients=host(logits.grad(&gradients).unwrap());
        assert!((gradients[1]*3.0-2.0f32.exp()/(1.0+2.0f32.exp())).abs()<1e-6);
    }
}
