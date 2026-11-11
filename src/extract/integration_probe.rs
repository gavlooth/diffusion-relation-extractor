//! Test-only exact event measurements on the actual final extraction circuit.
use super::*;
use dre_relations::triplet::{RawSpan,TripletCandidate,TripletValue};

#[derive(Debug,Clone)]
pub(crate) struct GoldRelation {
    pub triple:[usize;3],
    pub subject_spans:Vec<[usize;2]>,
    pub object_spans:Vec<[usize;2]>,
}

#[derive(Debug,Clone)]
pub(crate) struct Probe {
    pub records:Vec<(usize,TripletCandidate)>,
    /// Exact final event logP for retained records followed by unpooled gold events.
    pub logp:Vec<f32>,
    /// Pool readout of those same exact events, including EMPTY.
    pub scores:Vec<f32>,
}

pub(super) fn measure(frame:&TripletRound,pool:&GpuCandidatePool,
    scores:&GpuPoolScores,gold:&[GoldRelation])->Result<Probe,ExtractError>{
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
    Ok(Probe{records,logp,scores})
}
