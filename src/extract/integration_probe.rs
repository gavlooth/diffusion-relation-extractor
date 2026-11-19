//! Test-only exact event measurements on the actual final extraction circuit.
use super::*;
use dre_relations::triplet::{RawSpan,TripletCandidate,TripletValue};
use dre_relations::field_state::FieldReference;
use dre_relations::triplet_head::GpuPoolScores;
use dre_relations::joint_circuit::JointGoldEvents;
use serde::Serialize;

#[derive(Debug,Clone)]
pub(crate) struct GoldRelation {
    pub triple:[usize;3],
    pub subject_spans:Vec<[usize;2]>,
    pub object_spans:Vec<[usize;2]>,
}

#[derive(Debug,Clone,Serialize)]
pub(crate) struct AliasEvent {
    pub boundary:usize,
    pub aliases:Vec<[usize;2]>,
    /// A zero-width subject/object is a legal clean assignment, not an emitted span.
    pub canonical_logp:f32,
    pub encoding_logp:Vec<f32>,
}

#[derive(Debug,Clone,Serialize)]
pub(crate) struct FixedEvents {
    pub owner:usize,
    pub positive_relation:usize,
    pub empty_logp:f32,
    pub positive_none_logp:f32,
    pub alias:Option<AliasEvent>,
}

#[derive(Debug,Clone)]
pub(crate) struct Probe {
    pub records:Vec<(usize,TripletCandidate)>,
    /// Exact final event logP for retained records followed by unpooled gold events.
    pub logp:Vec<f32>,
    /// Pool readout of those same exact events, including EMPTY.
    pub scores:Vec<f32>,
    pub fixed_events:FixedEvents,
}

pub(super) fn measure(frame:&TripletStep,pool:&GpuCandidatePool,
    scores:&GpuPoolScores,gold:&[GoldRelation],context:&SourcePointerContext,
    reference:&FieldReference,no_relation:usize)->Result<Probe,ExtractError>{
    let retained=pool.materialize_scored(scores).map_err(ExtractError::Output)?;
    let (mut records,scores):(Vec<_>,Vec<_>)=retained.into_iter()
        .map(|(owner,candidate,score)|((owner,candidate),score)).unzip();
    let queries=frame.hidden.dims()[1];
    for owner in 0..queries {for target in gold {for subject in &target.subject_spans {for object in &target.object_spans {
        let candidate=TripletCandidate{value:TripletValue::Fact{
            subject:RawSpan{start:subject[0],end:subject[1]},relation:target.triple[2],
            object:RawSpan{start:object[0],end:object[1]}},tokens:[0;4],byte_offsets:[0;4],probability:None};
        if !records.iter().any(|(slot,value)|*slot==owner&&value.value==candidate.value){records.push((owner,candidate));}
    }}}}
    let logp=frame.candidate_log_probs(&records).into_data().try_to_vec_as::<f32>()
        .map_err(|error|ExtractError::Output(error.to_string()))?;
    let fixed_events=fixed_events(frame,context,reference,no_relation,gold[0].triple[2])?;
    Ok(Probe{records,logp,scores,fixed_events})
}

fn fixed_events(frame:&TripletStep,context:&SourcePointerContext,reference:&FieldReference,
    no_relation:usize,positive_relation:usize)->Result<FixedEvents,ExtractError>{
    let owner=0;
    let device=frame.hidden.device();
    let mut owners=vec![owner as i64;2];
    let mut values=vec![no_relation as i64,0,0,0,0,positive_relation as i64,
        context.none as i64,context.none as i64,context.none as i64,context.none as i64];
    let mut groups=vec![0i64,1];
    let mut known=vec![true,false,false,false,false,true,true,true,true,true];
    let mut bytes=vec![Vec::new(),vec![[0usize;4]]];
    let boundary=(0..reference.boundaries(owner).len())
        .filter(|&index|reference.aliases(owner,index).len()>1)
        .min_by_key(|&index|reference.aliases(owner,index).len());
    let mut encodings=0;
    if let Some(index)=boundary {
        let aliases=reference.aliases(owner,index);
        known.extend([true;5]);
        for &ss in aliases{for &se in aliases{for &os in aliases{for &oe in aliases{
            let endpoints=[ss,se,os,oe];
            let tuple=[positive_relation as i64,ss.token as i64,se.token as i64,os.token as i64,oe.token as i64];
            let offsets=endpoints.map(|endpoint|endpoint.byte_offset);
            // The union and each primitive encoding are distinct normalized circuit queries.
            for group in [2,3+encodings] {
                owners.push(owner as i64);values.extend(tuple);groups.push(group as i64);bytes.push(vec![offsets]);
            }
            known.extend([true;5]);encodings+=1;
        }}}}
    }
    let count=if boundary.is_some(){3+encodings}else{2};
    let events=JointGoldEvents::from_host(owners,values,groups,known,count,&device);
    let nll=frame.raw_event_nll(&events,&bytes).into_data().try_to_vec_as::<f32>()
        .map_err(|error|ExtractError::Output(error.to_string()))?;
    // Primitive encodings are disjoint outcomes, not separately closed canonical events.
    let encoding_nll=frame.prepared().event_nll_with_log_factors(
        &events,&frame.raw_log_factors(&events,&bytes)).into_data().try_to_vec_as::<f32>()
        .map_err(|error|ExtractError::Output(error.to_string()))?;
    let alias=boundary.map(|index|AliasEvent{
        boundary:reference.boundaries(owner)[index],
        aliases:reference.aliases(owner,index).iter().map(|endpoint|[endpoint.token,endpoint.byte_offset]).collect(),
        canonical_logp:-nll[2],encoding_logp:encoding_nll[3..].iter().map(|value|-value).collect(),
    });
    Ok(FixedEvents{owner,positive_relation,empty_logp:-nll[0],positive_none_logp:-nll[1],alias})
}
