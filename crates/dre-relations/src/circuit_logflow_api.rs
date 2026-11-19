//! Objective-facing exact log-event flow queries.
use super::*;

fn selected_events(gold:&JointGoldEvents,factors:&Tensor<1>,informative:&[bool],device:&Device)->(JointGoldEvents,Tensor<1>) {
    assert_eq!(informative.len(),gold.groups);
    let mut mapping=vec![None;gold.groups];let mut known=Vec::new();let mut groups=0;
    for (old,&active) in informative.iter().enumerate() {if active {
        mapping[old]=Some(groups);groups+=1;known.extend_from_slice(&gold.host_known[old*5..old*5+5]);
    }}
    let mut query=Vec::new();let mut values=Vec::new();let mut group=Vec::new();let mut indices=Vec::new();
    for (row,&old) in gold.host_group.iter().enumerate() {if let Some(new)=mapping[old as usize] {
        query.push(gold.host_query[row]);values.extend_from_slice(&gold.host_values[row*5..row*5+5]);group.push(new as i64);indices.push(row as i32);
    }}
    let count=indices.len();
    (JointGoldEvents::from_host(query,values,group,known,groups,device),factors.clone().inner().select(0,int(indices,[count],device)))
}
fn checked_flows(mut flows:LogCircuitFlows,bad:Tensor<1,Bool>)->LogCircuitFlows {
    let states=flows.initial_positive.dims()[0];let bad=bad.any().reshape([1]);
    flows.initial_positive=flows.initial_positive.mask_fill(bad.clone().expand([states]),f32::NAN);
    flows.initial_negative=flows.initial_negative.mask_fill(bad.clone().expand([states]),f32::NAN);
    flows.transition_positive=flows.transition_positive.mask_fill(bad.clone().reshape([1,1]).expand([states,states]),f32::NAN);
    flows.transition_negative=flows.transition_negative.mask_fill(bad.reshape([1,1]).expand([states,states]),f32::NAN);flows
}

fn weighted_coefficients<const D:usize>(reward:Option<&Tensor<D>>,penalty:Option<&Tensor<D>>)->Tensor<D,Bool> {
    let present=|value:&Tensor<D>|value.clone().inner().not_equal_elem(f32::NEG_INFINITY);
    match (reward,penalty) {
        (Some(reward),Some(penalty))=>present(reward).bool_or(present(penalty)),
        (Some(value),None)|(None,Some(value))=>present(value),
        (None,None)=>unreachable!("absent coefficients return before constructing a trace"),
    }
}

impl PreparedSharedRoot {
    pub(crate) fn intrinsic_states(&self)->usize {self.root.shape().2}
    /// Exact document log probability and independent Eq.(9) ascent channels.
    ///
    /// `informative_groups` is compiled from canonical support identities, never
    /// rounded NLL/gradient equality. Entailed groups are removed before tracing;
    /// all slots remain in every informative document's posterior. Reward and
    /// penalty store LOG nonnegative coefficients of `+log P` and `-log P`.
    /// `None` is a host-proven identically zero coefficient; `Some(-inf)` remains
    /// valid. No clipping, coefficient readback or implicit averaging is performed.
    /// The returned probability keeps its original neural AD graph; flow tensors have no AD ancestry.
    pub fn joint_event_log_probability_and_flows(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>,
        informative_groups:&[bool],reward:Option<&Tensor<2>>,penalty:Option<&Tensor<2>>)->(Tensor<2>,LogCircuitFlows) {
        assert_eq!(informative_groups.len(),gold.groups);
        let (nll,_,roundoff)=self.joint_event_nll_with_log_factors_and_roundoff_mask(gold,log_factors);
        let log_probability=nll.neg();
        let plain=self.without_autodiff();let (batch,queries,states)=plain.root.shape();
        let shape=[batch,plain.root.documents];
        for value in [reward,penalty].into_iter().flatten() {assert_eq!(value.dims(),shape);}
        let device=plain.root.call.initial.device();let cells=batch*plain.root.documents;
        if reward.is_none()&&penalty.is_none() {return (log_probability,LogCircuitFlows::zero(&device,states));}
        let weighted=weighted_coefficients(reward,penalty);
        let bad=plain.partition.high.clone().reshape(shape).is_finite().bool_not()
            .bool_and(weighted.clone()).reshape([cells]);
        let (gold,factors)=selected_events(gold,log_factors,informative_groups,&device);
        if gold.groups==0 {return (log_probability,checked_flows(LogCircuitFlows::zero(&device,states),bad));}
        let mut active=vec![false;cells];
        for &owner in gold.host_owner.iter() {
            let owner=owner as usize;let row=owner/queries;let query=owner%queries;
            if let Some(document)=plain.root.call.query_documents[row][query] {active[row*plain.root.documents+document]=true;}
        }
        let active=boolean(active,[batch,plain.root.documents,1],&device)
            .bool_and(roundoff.inner().reshape([batch,plain.root.documents,1]).bool_not());
        let mut trace=Trace::new(&plain);let condition=trace.conditioning_message();
        let owners=Tensor::<1,Int>::arange(0..(batch*queries) as i64,&device);
        let slots=trace.initial(condition,owners);let denominator=trace.root_partition(slots);
        let events=trace.event_messages(&gold,&factors);
        let event_owners=int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device);
        let event_slots=trace.initial(events,event_owners.clone());let numerator_slots=trace.replace(slots,event_slots,event_owners);
        let numerator=trace.root_partition(numerator_slots);
        let weight=|value:&Tensor<2>|value.clone().inner().reshape([batch,plain.root.documents,1])
            .mask_fill(active.clone().bool_not(),f32::NEG_INFINITY);
        for (channel,value) in [reward,penalty].into_iter().enumerate() {if let Some(value)=value {
            let seed=weight(value);
            trace.seed(numerator,channel,seed.clone());trace.seed(denominator,1-channel,seed);
        }}
        let impossible=trace.value(numerator).high.reshape([cells]).is_finite().bool_not()
            .bool_and(active.reshape([cells])).bool_and(weighted.reshape([cells]));
        (log_probability,checked_flows(trace.finish(),bad.bool_or(impossible)))
    }
    /// Independent local union queries under the whole-document posterior.
    /// Repeated owners are legal; every other slot retains its conditioning factor.
    pub fn event_log_probability_and_flows(&self,gold:&JointGoldEvents,log_factors:&Tensor<1>,
        informative_groups:&[bool],reward:Option<&Tensor<1>>,penalty:Option<&Tensor<1>>)->(Tensor<1>,LogCircuitFlows) {
        assert_eq!(informative_groups.len(),gold.groups);
        let (nll,_,roundoff)=self.event_nll_with_log_factors_and_roundoff_mask(gold,log_factors);
        let log_probability=nll.neg();
        let plain=self.without_autodiff();let device=plain.root.call.initial.device();let states=plain.root.shape().2;
        for value in [reward,penalty].into_iter().flatten() {assert_eq!(value.dims(),[gold.groups]);}
        if gold.groups==0||reward.is_none()&&penalty.is_none() {return (log_probability,LogCircuitFlows::zero(&device,states));}
        let owners=int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device);
        let mut trace=Trace::new(&plain);let message=trace.event_messages(gold,&log_factors.clone().inner());
        let informative=boolean(informative_groups.to_vec(),[gold.groups],&device).bool_and(roundoff.inner().bool_not());
        let (numerator,denominator)=trace.independent_partitions(message,owners);
        let weighted=weighted_coefficients(reward,penalty);
        let bad=trace.value(denominator).high.reshape([gold.groups]).is_finite().bool_not().bool_and(weighted.clone())
            .bool_or(trace.value(numerator).high.reshape([gold.groups]).is_finite().bool_not().bool_and(weighted).bool_and(informative.clone()));
        let weight=|value:&Tensor<1>|value.clone().inner().mask_fill(informative.clone().bool_not(),f32::NEG_INFINITY).reshape([gold.groups,1,1]);
        for (channel,value) in [reward,penalty].into_iter().enumerate() {if let Some(value)=value {
            let seed=weight(value);
            trace.seed(numerator,channel,seed.clone());trace.seed(denominator,1-channel,seed);
        }}
        (log_probability,checked_flows(trace.finish(),bad))
    }
    pub(crate) fn tensor_event_flows(&self,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,roles:&[TensorEventRole;2],
        valid:&Tensor<1,Bool>,informative:&Tensor<1,Bool>,roundoff:&Tensor<1,Bool>,no_relation:usize,
        reward:Option<&Tensor<1>>,penalty:Option<&Tensor<1>>)->LogCircuitFlows {
        let plain=self.without_autodiff();let device=plain.root.call.initial.device();let states=plain.root.shape().2;let count=owners.dims()[0];
        for value in [reward,penalty].into_iter().flatten() {assert_eq!(value.dims(),[count]);}
        if count==0||reward.is_none()&&penalty.is_none() {return LogCircuitFlows::zero(&device,states);}
        let mut trace=Trace::new(&plain);let message=trace.tensor_message(owners,relations,roles,no_relation);
        let (numerator,denominator)=trace.independent_partitions(message,owners.clone().inner());
        let live=valid.clone().inner().bool_and(informative.clone().inner()).bool_and(roundoff.clone().inner().bool_not());
        let weighted=weighted_coefficients(reward,penalty);
        let bad=trace.value(denominator).high.reshape([count]).is_finite().bool_not().bool_and(weighted.clone()).bool_and(valid.clone().inner())
            .bool_or(trace.value(numerator).high.reshape([count]).is_finite().bool_not().bool_and(weighted).bool_and(live.clone()));
        let weight=|value:&Tensor<1>|value.clone().inner().mask_fill(live.clone().bool_not(),f32::NEG_INFINITY).reshape([count,1,1]);
        for (channel,value) in [reward,penalty].into_iter().enumerate() {if let Some(value)=value {
            let seed=weight(value);
            trace.seed(numerator,channel,seed.clone());trace.seed(denominator,1-channel,seed);
        }}
        checked_flows(trace.finish(),bad)
    }
}

/// LOG nonnegative coefficients `[owners, Z, 1]` of per-slot, per-root log masses in the H049
/// count node's objective (design §23); index 0 seeds the positive channel (terms of +log P),
/// index 1 the negative channel (terms of -log P). `positive` and `empty` are the branches
/// with evidence; `base_positive` and `base_empty` the evidence-free relation-leaf masses that
/// normalise them. `None` is an identically zero coefficient.
pub struct CountFlowSeeds {
    pub positive:[Option<Tensor<3>>;2],
    pub empty:[Option<Tensor<3>>;2],
    pub base_positive:[Option<Tensor<3>>;2],
    pub base_empty:[Option<Tensor<3>>;2],
}

impl PreparedSharedRoot {
    /// Independent Eq.(9) channels of the count node's objective: every per-slot, per-root
    /// mass node of the count inputs is seeded with its coefficient, and every event group
    /// `[groups, Z, 1]` likewise. Root and count responsibilities are host inputs folded into
    /// the coefficients; only the slot chains and their intrinsic weights are traced.
    pub fn count_flows(&self,seeds:&CountFlowSeeds,events:&[(JointGoldEvents,Tensor<1>,[Option<Tensor<3>>;2])])->LogCircuitFlows {
        let plain=self.without_autodiff();let (batch,queries,states)=plain.root.shape();let rows=batch*queries;
        let device=plain.root.call.initial.device();
        let no_relation=plain.count_no_relation();
        // Training has no supplied inventory; with one, the legal positive base mass would carry
        // transition flows that this constant node does not trace.
        assert!(plain.root.supplied.is_none(),"count flows are defined without a supplied span inventory");
        let mut trace=Trace::new(&plain);
        let owners=Tensor::<1,Int>::arange(0..rows as i64,&device);
        let (empty,positive)=trace.branch_messages().expect("the count node needs the EMPTY/positive branch split");
        let flatten=|value:LogValue<3>|value.inner().reshape([rows,1,states]);
        let base_positive=trace.constant(flatten(plain.base_relation_mass(no_relation,false)));
        let base_empty=trace.constant(flatten(plain.base_relation_mass(no_relation,true)));
        for (node,seeds) in [(positive,&seeds.positive),(empty,&seeds.empty),(base_positive,&seeds.base_positive),(base_empty,&seeds.base_empty)] {
            if seeds.iter().all(Option::is_none) {continue;}
            let mass=trace.initial(node,owners.clone());
            for (channel,seed) in seeds.iter().enumerate() {if let Some(seed)=seed {trace.seed(mass,channel,seed.clone());}}
        }
        for (gold,factors,seeds) in events {
            if gold.groups==0||seeds.iter().all(Option::is_none) {continue;}
            let message=trace.event_messages(gold,&factors.clone().inner());
            let event_owners=int(gold.host_owner.iter().map(|&owner|owner as i32).collect(),[gold.groups],&device);
            let mass=trace.initial(message,event_owners);
            for (channel,seed) in seeds.iter().enumerate() {if let Some(seed)=seed {trace.seed(mass,channel,seed.clone());}}
        }
        trace.finish()
    }
}
impl Trace<'_> {
    pub(super) fn independent_partitions(&mut self,message:Node,owners:Tensor<1,Int>)->(Node,Node) {
        let (batch,queries,_)=self.prepared.root.shape();let count=owners.dims()[0];
        let condition=self.conditioning_message();let all=Tensor::<1,Int>::arange(0..(batch*queries) as i64,&self.transition.device());
        let slots=self.initial(condition,all);let denominator=self.root_partition(slots);
        let denominator=self.reshape(denominator,[batch*self.prepared.root.documents,1,1]);
        let documents=self.prepared.root.slot_document.clone().inner().select(0,owners.clone());
        let denominator=self.select(denominator,documents);let event=self.initial(message,owners.clone());
        let cavity=self.cavity(slots,owners);let scores=self.product(event,cavity);let numerator=self.reduce(scores,1);
        (self.reshape(numerator,[count,1,1]),self.reshape(denominator,[count,1,1]))
    }
    fn tensor_message(&mut self,owners:&Tensor<1,Int>,relations:&Tensor<1,Int>,roles:&[TensorEventRole;2],no_relation:usize)->Node {
        let prepared=self.prepared;let bank=prepared.tensor_event_bank();let (_,queries,states)=prepared.root.shape();
        let count=owners.dims()[0];let owners=owners.clone().inner();let relations=relations.clone().inner();
        let groups=self.owner_groups(&owners);
        let relation=bank.leaves[0].point(owners.clone(),relations.clone().reshape([count,1]),bank.known.clone(),bank.values.clone(),0,queries);
        let aliases=roles[0].tokens.dims()[1];let pairs=aliases*aliases;let device=self.transition.device();
        let alias_width=(prepared.tensor_event_tile_rows(1)/count).max(1);let mut block=self.zero(count,1);
        for role in (0..2).rev() {
            let options=&roles[role];let tokens=options.tokens.clone().inner();
            let endpoint=|side|tokens.clone().slice([0..count,0..aliases,side..side+1]).reshape([count,aliases]);
            let start=bank.leaves[1+role*2].point(owners.clone(),endpoint(0),bank.known.clone(),bank.values.clone(),1+role*2,queries);
            let end=bank.leaves[2+role*2].point(owners.clone(),endpoint(1),bank.known.clone(),bank.values.clone(),2+role*2,queries);
            let end_live=options.supported.clone().inner().reshape([count,aliases,aliases]).int().sum_dim(1).greater_elem(0)
                .reshape([count,aliases,1]).expand([count,aliases,states]);
            let end=end.mask_fill(end_live.bool_not(),f32::NEG_INFINITY);
            if role==0 {let zero=LogValue::from_tensor(Tensor::zeros([count,1,states],&device));block=self.step(block,zero,Arc::clone(&groups));}
            let suffix=self.expand(block,[count,aliases,states]);let end=self.step(suffix,end,Arc::clone(&groups));
            let mut pieces=Vec::new();
            for first in (0..pairs).step_by(alias_width) {
                let last=(first+alias_width).min(pairs);let width=last-first;let pair=Tensor::<1,Int>::arange(first as i64..last as i64,&device);
                let starts=pair.clone()/aliases as i64;let ends=pair%aliases as i64;
                let start=start.clone().select(1,starts);let end=self.select_axis(end,1,ends);
                let option=self.add(end,start+options.log_factors.clone().inner().slice([0..count,first..last]).reshape([count,width,1]));
                pieces.push(self.reduce(option,1));
            }
            block=pieces.into_iter().reduce(|left,right|self.union(left,right)).expect("nonempty source alias domain");
        }
        let zero=LogValue::from_tensor(Tensor::zeros([count,1,states],&device));let positive=self.step(block,zero,groups);
        let is_empty=relations.equal_elem(no_relation as i64).reshape([count,1,1]).expand([count,1,states]);
        let positive=self.add(positive,relation.clone().mask_fill(is_empty.clone(),f32::NEG_INFINITY));
        let (batch,queries,_)=prepared.root.shape();let rows=batch*queries;
        let mut empty=prepared.empty.emissions.each_ref().map(|value|value.clone().reshape([rows,states]).select(0,owners.clone()).reshape([count,1,states]));
        let active=bank.known.clone().select(0,owners.clone()).slice([0..count,1..5]).int().sum_dim(1).greater_elem(0)
            .reshape([count,1,1]).expand([count,1,states]);
        empty[0]=relation.mask_fill(active.bool_or(is_empty.bool_not()),f32::NEG_INFINITY);
        let empty=self.chain(&empty,&owners);self.union(empty,positive)
    }
}
