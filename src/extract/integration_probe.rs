//! Test-only measurements on the actual terminal extraction frame.
use super::*;
use burn::module::Param;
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
    pub logp:Vec<f32>,
    pub scores:Vec<f32>,
    pub shifted_scores:Vec<f32>,
}

pub(super) fn measure(extractor:&Extractor,frame:&TripletRound,cache:&dre_relations::triplet_head::TripletSourceCache,
    context:&SourcePointerContext,pool:&dre_relations::triplet_head::GpuCandidatePool,
    scores:&dre_relations::triplet_head::GpuPoolScores,gold:&[GoldRelation])->Result<Probe,ExtractError>{
    let retained=pool.materialize_scored(scores).map_err(ExtractError::Output)?;
    let (mut records,scores):(Vec<_>,Vec<_>)=retained.into_iter()
        .map(|(owner,candidate,score)|((owner,candidate),score)).unzip();
    let retained_count=records.len();
    let queries=frame.hidden.dims()[1];
    for owner in 0..queries {for target in gold {for subject in &target.subject_spans {for object in &target.object_spans {
        let candidate=TripletCandidate{value:TripletValue::Fact{
            subject:RawSpan{start:subject[0],end:subject[1]},relation:target.triple[2],
            object:RawSpan{start:object[0],end:object[1]}},tokens:[0;4],byte_offsets:[0;4],probability:None};
        if !records.iter().any(|(slot,value)|*slot==owner&&value.value==candidate.value){records.push((owner,candidate));}
    }}}}
    let read=|tensor:Tensor<1>|tensor.into_data().try_to_vec_as::<f32>().map_err(|error|ExtractError::Output(error.to_string()));
    let head=&extractor.model.denoiser;
    let logp=read(frame.candidate_log_probs(&records))?;
    // Adding c to every logP is exactly bias += c * W_logP at its first affine use.
    // This exercises the unchanged compact scorer, including EMPTY, without altering the circuit.
    let mut shifted=head.clone();
    let weight=shifted.tuple_input.weight.val();let [inputs,width]=weight.dims();
    let bias=shifted.tuple_input.bias.as_ref().expect("tuple input bias").val();
    shifted.tuple_input.bias=Some(Param::from_tensor(bias+weight.slice([inputs-1..inputs,0..width]).reshape([width])*8.0));
    let shifted_scores=read(shifted.score_candidates(cache,context,frame,&records[..retained_count],extractor.config.no_relation_label()))?;
    Ok(Probe{records,logp,scores,shifted_scores})
}
