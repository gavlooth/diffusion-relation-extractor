//! Learned layout and proposal actions with document-level score-function training.
use burn::nn::{Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType,activation::{log_softmax,relu}};
use crate::{SlotPlan,training::RelationTargets};

pub const SUMMARY_WIDTH:usize=12;
const ACTION_HIDDEN:usize=32;

std::thread_local! {
    // Only the explicit, fixed-weight diagnostic closure may select the historical
    // graph. Production never reads this from configuration, checkpoints or env.
    static DIAGNOSTIC_ORIGINAL:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};
    static DIAGNOSTIC_TRAJECTORY:std::cell::RefCell<Option<Vec<DiagnosticActionDecision>>>=const {std::cell::RefCell::new(None)};
}

/// Exact host decisions in execution order, used to reject unmatched diagnostic pairs.
#[doc(hidden)]
#[derive(Debug,Clone,PartialEq,serde::Serialize)]
pub struct DiagnosticActionDecision {
    pub owners:Vec<(usize,usize)>,pub queries:Vec<Option<usize>>,
    pub selected:Vec<bool>,pub forced:Vec<bool>,pub eligible:Vec<bool>,pub at_cap:bool,
}

/// Capture a fixed-weight diagnostic forward, optionally using the original
/// attached-feature/summed-loss graph. Never pass its gradients to an optimizer.
/// Both graph variants must use identical weights, data, physical plans and seeds.
/// Restores the production graph and previous trace on return or panic.
#[doc(hidden)]
pub fn diagnostic_action_graph<T>(original:bool,forward:impl FnOnce()->T)->(T,Vec<DiagnosticActionDecision>) {
    struct Restore {original:bool,trajectory:Option<Vec<DiagnosticActionDecision>>}
    impl Drop for Restore {
        fn drop(&mut self) {
            DIAGNOSTIC_ORIGINAL.set(self.original);
            DIAGNOSTIC_TRAJECTORY.with(|trace|{trace.replace(self.trajectory.take());});
        }
    }
    let _restore=Restore {original:DIAGNOSTIC_ORIGINAL.replace(original),
        trajectory:DIAGNOSTIC_TRAJECTORY.with(|trace|trace.replace(Some(Vec::new())))};
    let result=forward();
    let trajectory=DIAGNOSTIC_TRAJECTORY.with(|trace|trace.take().expect("diagnostic action trace"));
    (result,trajectory)
}

fn scorer_input<const D:usize>(value:&Tensor<D>)->Tensor<D> {
    if value.device().is_autodiff()&&!DIAGNOSTIC_ORIGINAL.get() {value.clone().inner().autodiff()}
    else {value.clone()}
}

#[derive(Module,Debug)]
pub struct RefinementActions {
    pub projection:Linear,
    pub span:Linear,
    pub relation:Linear,
    pub span_baseline:Linear,
    pub relation_baseline:Linear,
}
impl RefinementActions {
    pub fn new(hidden:usize,device:&Device)->Self {
        Self {projection:LinearConfig::new(hidden+SUMMARY_WIDTH,ACTION_HIDDEN).init(device),
            span:LinearConfig::new(ACTION_HIDDEN,2).init(device),relation:LinearConfig::new(ACTION_HIDDEN,2).init(device),
            span_baseline:LinearConfig::new(ACTION_HIDDEN,1).init(device),relation_baseline:LinearConfig::new(ACTION_HIDDEN,1).init(device)}
    }
    pub fn forward(&self,features:Tensor<2>,spans:bool)->(Tensor<2>,Tensor<1>) {
        let hidden=relu(self.projection.forward(features));
        if spans {(self.span.forward(hidden.clone()),self.span_baseline.forward(hidden).squeeze_dim(1))}
        else {(self.relation.forward(hidden.clone()),self.relation_baseline.forward(hidden).squeeze_dim(1))}
    }
}

/// One row per document in span mode, one row per query in relation mode.
#[derive(Debug,Clone)]
pub struct ActionRecord {
    pub log_probability:Tensor<1>,pub baseline:Tensor<1>,
    pub owners:Vec<(usize,usize)>,pub queries:Vec<Option<usize>>,
    pub selected:Vec<bool>,pub forced:Vec<bool>,pub eligible:Vec<bool>,
    pub executed_rows:usize,pub padded_rows:usize,
    pub costs:Vec<f32>,
    pub at_cap:bool,
}
impl ActionRecord {
    pub fn slot_view(&self,row:usize,queries:std::ops::Range<usize>)->Self {
        let indices=self.owners.iter().zip(&self.queries).enumerate().filter(|(_,((owner,_),query))|
            *owner==row&&query.is_none_or(|query|queries.contains(&query))).map(|(index,_)|index).collect::<Vec<_>>();
        let device=self.baseline.device();let count=indices.len();
        let select=Tensor::<1,Int>::from_data(TensorData::new(indices.iter().map(|&index|index as i32).collect::<Vec<_>>(),[count]),&device);
        Self {log_probability:self.log_probability.clone().select(0,select.clone()),baseline:self.baseline.clone().select(0,select),
            owners:indices.iter().map(|&index|(0,self.owners[index].1)).collect(),
            queries:indices.iter().map(|&index|self.queries[index].map(|query|query-queries.start)).collect(),
            selected:indices.iter().map(|&index|self.selected[index]).collect(),forced:indices.iter().map(|&index|self.forced[index]).collect(),
            eligible:indices.iter().map(|&index|self.eligible[index]).collect(),executed_rows:self.executed_rows,padded_rows:self.padded_rows,
            costs:indices.iter().map(|&index|self.costs[index]).collect(),at_cap:self.at_cap}
    }
}

pub fn choose(logits:Tensor<2>,uniforms:&[f32],training:bool)->(Tensor<1>,Vec<bool>) {
    let [count,width]=logits.dims();assert_eq!(width,2);assert_eq!(count,uniforms.len());
    let logp=log_softmax(logits,1);
    let actions=if training {
        let probability=logp.clone().slice([0..count,0..1]).exp().reshape([count]);
        let uniform=Tensor::<1>::from_data(TensorData::new(uniforms.to_vec(),[count]),&probability.device());
        uniform.greater_equal(probability).int()
    }else{logp.clone().argmax(1).reshape([count])};
    let selected=actions.clone().to_data().try_to_vec_as::<i32>().expect("categorical action indices").into_iter().map(|action|action==1).collect();
    (logp.gather(1,actions.unsqueeze_dim(1)).squeeze_dim(1),selected)
}

#[allow(clippy::too_many_arguments)]
pub fn decide(actions:&RefinementActions,hidden:&Tensor<3>,relation:&Tensor<3>,tokens:&[Tensor<3>;4],
    previous:&Tensor<3>,dependence:&Tensor<3>,candidates:&Tensor<3,Bool>,supported:&Tensor<3,Bool>,
    context:&crate::pointer::SourcePointerContext,action_uniforms:&Tensor<3>,round:usize,horizon:usize,spans:bool,at_cap:bool)->(Tensor<2,Bool>,ActionRecord) {
    let [b,q,h]=hidden.dims();let r=relation.dims()[2];let device=hidden.device();
    assert_eq!(action_uniforms.dims(),[b,q,2]);
    let random=action_uniforms.clone().to_data().try_to_vec_as::<f32>().expect("logical action draws");
    let mut uniforms=Vec::new();
    // Like the Fact head, actions learn from extractor readouts without training
    // the extractor. Detach before summaries as well as the raw hidden features.
    let relation=scorer_input(relation);let previous=scorer_input(previous);
    let dependence=scorer_input(dependence);let tokens=tokens.each_ref().map(scorer_input);
    let probability=relation.clone().exp();
    let entropy=-(probability.clone()*relation.clamp_min(-80.0)).sum_dim(2);
    let top=probability.clone().max_dim(2);
    let change=(probability.clone()-previous).abs().sum_dim(2);
    let finite=dependence.clone().abs().lower_elem(f32::INFINITY);
    let dep=dependence.clone().mask_fill(finite.bool_not(),0.0).mean_dim(2);
    let support=supported.clone().float();
    let coverage=candidates.clone().float().mean_dim(2);
    let none=Tensor::cat(tokens.iter().map(|token|token.clone().slice([0..b,0..q,context.none..context.none+1]).exp()).collect(),2).mean_dim(2);
    let token_entropy=Tensor::cat(tokens.iter().map(|token| {
        let p=token.clone().exp();-(p*token.clone().clamp_min(-80.0)).sum_dim(2)
    }).collect(),2).mean_dim(2);
    let scalar=|value:f32|Tensor::full([b,q,1],value,&device);
    let summaries=Tensor::cat(vec![entropy/(r.max(2) as f64).ln(),top,change,dep,support,coverage,none,
        token_entropy/((context.none+1).max(2) as f64).ln(),scalar((round+1) as f32/horizon as f32),
        scalar((horizon-round-1) as f32/horizon as f32),scalar(f32::from(spans)),scalar(1.0)],2);
    let features=Tensor::cat(vec![scorer_input(hidden).cast(DType::F32),summaries],2).reshape([b*q,h+SUMMARY_WIDTH]);
    let eligible_host=candidates.clone().int().sum_dim(2).greater_elem(0).reshape([b*q])
        .to_data().try_to_vec_as::<bool>().expect("active action queries");
    let mut owners=Vec::new();let mut queries=Vec::new();let mut eligible=Vec::new();let mut pooled=Vec::new();
    let mut action_for_query=vec![None;b*q];
    let action_features=if spans {
        let mut documents=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
        for (row,slots) in context.slot_documents.iter().enumerate() {for (query,document) in slots.iter().enumerate() {
            if let Some(document)=document {documents.entry((row,*document)).or_default().push(row*q+query);}
        }}
        for (owner,indices) in documents {
            let active=indices.iter().copied().filter(|&index|eligible_host[index]).collect::<Vec<_>>();
            let index=owners.len();for &query in &indices {action_for_query[query]=Some(index);}
            let selected=if active.is_empty(){&indices}else{&active};
            let tensor=Tensor::<1,Int>::from_data(TensorData::new(selected.iter().map(|&index|index as i32).collect::<Vec<_>>(),[selected.len()]),&device);
            pooled.push(features.clone().select(0,tensor).mean_dim(0));
            uniforms.push(random[indices[0]*2+1]);
            owners.push(owner);queries.push(None);eligible.push(!active.is_empty());
        }
        Tensor::cat(pooled,0)
    }else{
        let mut indices=Vec::with_capacity(b*q);
        for (row,slots) in context.slot_documents.iter().enumerate() {for (query,document) in slots.iter().enumerate() {
            if let Some(document)=document {
                action_for_query[row*q+query]=Some(owners.len());owners.push((row,*document));queries.push(Some(query));
                eligible.push(eligible_host[row*q+query]);indices.push((row*q+query) as i32);
                uniforms.push(random[(row*q+query)*2]);
            }
        }}
        let count=indices.len();
        features.select(0,Tensor::<1,Int>::from_data(TensorData::new(indices,[count]),&device))
    };
    let (logits,baseline)=actions.forward(action_features,spans);
    let (log_probability,selected)=choose(logits,&uniforms,device.is_autodiff());
    let forced=eligible.iter().zip(&selected).map(|(&eligible,&selected)|at_cap&&eligible&&!selected).collect::<Vec<_>>();
    DIAGNOSTIC_TRAJECTORY.with(|trace| {
        if let Some(trace)=trace.borrow_mut().as_mut() {
            trace.push(DiagnosticActionDecision {owners:owners.clone(),queries:queries.clone(),selected:selected.clone(),
                forced:forced.clone(),eligible:eligible.clone(),at_cap});
        }
    });
    let mask=action_for_query.iter().map(|index|index.is_some_and(|index|eligible[index]&&(selected[index]||at_cap))).collect::<Vec<_>>();
    let executed_rows=eligible_host.iter().filter(|&&active|active).count();
    let action_count=eligible.iter().filter(|&&active|active).count().max(1);
    // Dimension-weighted execution estimate, not measured wall time: account for
    // four source reads, query projections, relation output and this small scorer.
    // One launch counts as one extra query. Units use the production reference
    // T=512, H=512, R=942 over the declared 992-query, `horizon`-call budget.
    let query_work=4.0*context.none as f64*h as f64+8.0*(h*h) as f64
        +(h*r) as f64+((h+SUMMARY_WIDTH)*ACTION_HIDDEN) as f64;
    let reference_work=4.0*512.0*512.0+8.0*512.0*512.0+512.0*942.0+(512.0+SUMMARY_WIDTH as f64)*ACTION_HIDDEN as f64;
    let unit=((b*q+1) as f64*query_work/(action_count*992*horizon) as f64/reference_work) as f32;
    let costs=eligible.iter().map(|&active|if active {unit}else{0.0}).collect();
    (Tensor::from_data(TensorData::new(mask,[b,q]),&device),ActionRecord {log_probability,baseline,owners,queries,selected,forced,eligible,
        executed_rows,padded_rows:b*q-executed_rows,costs,at_cap})
}

/// Host return decomposition, one entry per annotation-known logical owner.
/// Cost includes every eligible executed action, including forced cap completion;
/// eligible_decision_count includes only eligible non-cap decisions used by the losses.
#[derive(Debug,Clone,PartialEq)]
pub struct ReturnComponents {
    pub owner:(usize,usize),pub quality:f64,pub cost:f64,pub penalty:f64,pub net:f64,
    pub eligible_decision_count:usize,
}

pub struct ActionLoss {
    pub policy:Tensor<1>,pub baseline:Tensor<1>,pub known_documents:usize,pub compute:f64,
    pub return_components:Vec<ReturnComponents>,
}

/// REINFORCE with a learned state baseline. The terminal return is detached and is
/// computed on the exact sampled trajectory, never a later-call counterfactual.
/// Policy scores sum over the owner's complete eligible non-cap trajectory;
/// only baseline regression averages over those decisions. Callers apply the
/// existing action-independent logical-document weight to both owner sums.
/// At the terminal cap both sampled outcomes complete, so neither trains actions.
pub fn trajectory_loss(records:&[ActionRecord],plan:&SlotPlan,targets:&RelationTargets,
    committed:&crate::commitment::CommitState,compute_weight:f64,baseline_weight:f64)->ActionLoss {
    let device=committed.values.device();
    let returns=terminal_returns(plan,targets,committed);
    loss_with_returns(records,&returns,compute_weight,baseline_weight,&device)
}

/// Approximate candidate-only weighted accuracy for synthetic query experiments.
/// Production uses a source-known candidate-quality surrogate through `loss_with_returns`.
pub fn terminal_returns(plan:&SlotPlan,targets:&RelationTargets,committed:&crate::commitment::CommitState)
    ->std::collections::BTreeMap<(usize,usize),f64> {
    let q=plan.slots_per_row();
    let values=committed.values.clone().to_data().try_to_vec_as::<i32>().expect("committed relation choices");
    let known=committed.known.clone().to_data().try_to_vec_as::<bool>().expect("committed relation mask");
    let mut quality=std::collections::BTreeMap::<(usize,usize),(f64,f64)>::new();
    for (row,slots) in plan.rows().iter().enumerate() {for (query,slot) in slots.iter().enumerate() {
        let flat=row*q+query;if targets.relation_weight(flat)<=0.0 {continue;}
        let correct=known[flat*5]&&targets.labels(flat).contains(&(values[flat*5] as usize));
        let weight=f64::from(targets.relation_weight(flat));
        let entry=quality.entry((row,slot.document)).or_default();entry.0+=f64::from(correct)*weight;entry.1+=weight;
    }}
    quality.into_iter().map(|(owner,(sum,count))|(owner,sum/count)).collect()
}

pub fn loss_with_returns(records:&[ActionRecord],returns:&std::collections::BTreeMap<(usize,usize),f64>,
    compute_weight:f64,baseline_weight:f64,device:&Device)->ActionLoss {
    let mut policy=Tensor::zeros([1],device);let mut baseline=Tensor::zeros([1],device);
    let mut compute=0.0;
    let original=DIAGNOSTIC_ORIGINAL.get();
    let eligible=|record:&ActionRecord,index:usize|record.eligible[index]
        &&!record.at_cap
        &&returns.contains_key(&record.owners[index]);
    let mut costs=std::collections::BTreeMap::<(usize,usize),f64>::new();
    let mut counts=std::collections::BTreeMap::<(usize,usize),usize>::new();
    for record in records {
        for (index,&owner) in record.owners.iter().enumerate() {
            if record.eligible[index] {
                *costs.entry(owner).or_default()+=f64::from(record.costs[index]);
                compute+=f64::from(record.costs[index]);
            }
            if eligible(record,index) {*counts.entry(owner).or_default()+=1;}
        }
    }
    let return_components=returns.iter().map(|(&owner,&quality)| {
        let cost=costs.get(&owner).copied().unwrap_or(0.0);let penalty=compute_weight*cost;
        ReturnComponents {owner,quality,cost,penalty,net:quality-penalty,
            eligible_decision_count:counts.get(&owner).copied().unwrap_or(0)}
    }).collect();
    for record in records {
        let n=record.owners.len();
        // Keep wholly unknown and forced-cap records outside the action graph:
        // zero gradients could still create AdamW decay/momentum entries.
        if !(0..n).any(|index|eligible(record,index)) {continue;}
        let mut target=Vec::with_capacity(n);let mut policy_mask=Vec::with_capacity(n);
        let mut baseline_weighting=Vec::with_capacity(n);
        for (index,owner) in record.owners.iter().enumerate() {
            let cost=costs.get(owner).copied().unwrap_or(0.0);
            target.push((returns.get(owner).copied().unwrap_or(0.0)-compute_weight*cost) as f32);
            let active=eligible(record,index);
            policy_mask.push(if active {1.0}else{0.0});
            baseline_weighting.push(if active {
                if original {1.0}else{1.0/counts[owner] as f32}
            }else{0.0});
        }
        let target=Tensor::<1>::from_data(TensorData::new(target,[n]),device);
        let policy_mask=Tensor::<1>::from_data(TensorData::new(policy_mask,[n]),device);
        let baseline_weighting=Tensor::<1>::from_data(TensorData::new(baseline_weighting,[n]),device);
        let detached=if device.is_autodiff(){record.baseline.clone().inner().autodiff()}else{record.baseline.clone()};
        // Dividing policy scores by the realized decision count biases the
        // terminal-return gradient when actions change trajectory length.
        policy=policy-(record.log_probability.clone()*(target.clone()-detached)*policy_mask).sum();
        baseline=baseline+((record.baseline.clone()-target).powf_scalar(2.0)*baseline_weighting).sum()*baseline_weight;
    }
    ActionLoss {policy,baseline,known_documents:returns.len(),compute,return_components}
}
