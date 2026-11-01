//! Detached complete-triplet centers, repeat history, source identities and matching.
use serde::{Deserialize,Serialize};

pub const CONTINUOUS_FIELDS:usize=9;
pub const PROBABILITY_ROUNDOFF_TOLERANCE:f64=1e-5;
/// Correct bounded floating-point roundoff only; larger violations are model errors.
pub fn probability_with_roundoff(value:f64)->Result<(f64,bool),String>{
    if !value.is_finite()||value < -PROBABILITY_ROUNDOFF_TOLERANCE||value > 1.0+PROBABILITY_ROUNDOFF_TOLERANCE {
        return Err(format!("event probability outside [0,1] beyond roundoff tolerance: {value}"));
    }
    let bounded=value.clamp(0.0,1.0);Ok((bounded,bounded!=value))
}
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord,Hash,Serialize,Deserialize)]
pub struct RawSpan{pub start:usize,pub end:usize}
impl RawSpan{
    pub fn new(source:&str,start:usize,end:usize)->Result<Self,String>{let span=Self{start,end};span.check(source)?;Ok(span)}
    pub fn check(self,source:&str)->Result<(),String>{if self.start>=self.end||source.get(self.start..self.end).is_none(){Err(format!("invalid nonempty UTF-8 source span [{},{})",self.start,self.end))}else{Ok(())}}
}
#[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord,Hash,Serialize,Deserialize)]
pub enum TripletValue{Empty,Fact{subject:RawSpan,relation:usize,object:RawSpan}}
#[derive(Debug,Clone,Copy,PartialEq,Serialize,Deserialize)]
pub struct TripletCandidate{
    pub value:TripletValue,pub tokens:[usize;4],pub byte_offsets:[usize;4],
    /// Exact raw circuit probability when evaluated, never a proposal score.
    /// Proposal history and training-only scorer records remain unevaluated.
    pub probability:Option<f64>,
}
/// Endpoint centers identify raw bytes, not one arbitrary tokenization of a boundary.
#[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
pub enum FieldCenter{Relation(usize),Boundary(usize)}
#[derive(Debug,Clone,PartialEq,Eq,Serialize,Deserialize)]
pub struct ContinuousSlotEvidence{
    pub centers:[Option<FieldCenter>;CONTINUOUS_FIELDS],
    pub repeats:[u32;CONTINUOUS_FIELDS],
    /// Supplied exact fields never receive additional predicted evidence.
    pub exact_known:[bool;CONTINUOUS_FIELDS],
}
impl Default for ContinuousSlotEvidence{
    fn default()->Self{Self{centers:[None;CONTINUOUS_FIELDS],repeats:[0;CONTINUOUS_FIELDS],exact_known:[false;CONTINUOUS_FIELDS]}}
}
impl ContinuousSlotEvidence{
    /// Only the latest selected own draw supplies centers. EMPTY has no endpoint centers.
    pub fn observe(&mut self,chosen:Option<&TripletCandidate>,no_relation:usize){
        let mut next=[None;CONTINUOUS_FIELDS];
        if let Some(candidate)=chosen{
            match candidate.value{
                TripletValue::Empty=>next[0]=Some(FieldCenter::Relation(no_relation)),
                TripletValue::Fact{subject,relation,object}=>{
                    next[0]=Some(FieldCenter::Relation(relation));
                    for (field,byte) in [subject.start,subject.end,object.start,object.end].into_iter().enumerate(){
                        next[field+1]=Some(FieldCenter::Boundary(byte));next[field+5]=Some(FieldCenter::Boundary(byte));
                    }
                }
            }
        }
        for (field,&center) in next.iter().enumerate(){
            self.repeats[field]=if center.is_none(){0}else if self.centers[field]==center{self.repeats[field].saturating_add(1)}else{1};
        }
        self.centers=next;
    }
}

#[derive(Debug,Clone,Default,PartialEq,Eq)]
pub struct TripletMatching{pub matches:Vec<(usize,usize)>,pub unmatched_gold:Vec<usize>,pub unmatched_slots:Vec<usize>}
pub fn match_triplet_costs(cost:&[Vec<f64>],slots:usize)->Result<TripletMatching,String>{
    if cost.iter().any(|row|row.len()!=slots){return Err("triplet cost columns must equal slot count".into());}
    let assignment=hungarian(cost)?;let mut result=TripletMatching::default();let mut used=vec![false;slots];
    for (gold,slot) in assignment.into_iter().enumerate(){if let Some(slot)=slot{used[slot]=true;result.matches.push((slot,gold));}else{result.unmatched_gold.push(gold);}}
    result.matches.sort_unstable();result.unmatched_slots=used.iter().enumerate().filter_map(|(slot,&used)|(!used).then_some(slot)).collect();Ok(result)
}
/// Existing rectangular Hungarian solver, retaining stable ascending-index tie breaks.
fn hungarian(cost:&[Vec<f64>])->Result<Vec<Option<usize>>,String>{
    let original_rows=cost.len();if original_rows==0{return Ok(Vec::new());}let original_columns=cost[0].len();
    if cost.iter().any(|row|row.len()!=original_columns||row.iter().any(|x|!x.is_finite())){return Err("matching requires a rectangular finite cost matrix".into());}
    if original_columns==0{return Ok(vec![None;original_rows]);}
    let transposed=original_rows>original_columns;let (rows,columns)=if transposed{(original_columns,original_rows)}else{(original_rows,original_columns)};
    let mut u=vec![0.0;rows+1];let mut v=vec![0.0;columns+1];let mut p=vec![0usize;columns+1];let mut way=vec![0usize;columns+1];
    let mut minimum=vec![0.0;columns+1];let mut used=vec![false;columns+1];
    for row in 1..=rows{p[0]=row;minimum.fill(f64::INFINITY);used.fill(false);let mut column=0;
        loop{used[column]=true;let current=p[column];let mut delta=f64::INFINITY;let mut next=0;
            for candidate in 1..=columns{if used[candidate]{continue;}let value=if transposed{cost[candidate-1][current-1]}else{cost[current-1][candidate-1]};
                let reduced=value-u[current]-v[candidate];if !reduced.is_finite(){return Err("matching cost range exceeds finite arithmetic".into());}
                if reduced<minimum[candidate]{minimum[candidate]=reduced;way[candidate]=column;}if minimum[candidate]<delta{delta=minimum[candidate];next=candidate;}}
            for candidate in 0..=columns{if used[candidate]{u[p[candidate]]+=delta;v[candidate]-=delta;}else{minimum[candidate]-=delta;}}
            column=next;if p[column]==0{break;}
        }
        loop{let previous=way[column];p[column]=p[previous];column=previous;if column==0{break;}}
    }
    let mut assignment=vec![None;original_rows];for column in 1..=columns{if p[column]==0{continue;}if transposed{assignment[column-1]=Some(p[column]-1);}else{assignment[p[column]-1]=Some(column-1);}}Ok(assignment)
}
/// Stateless 24-bit variates: root0, fields1..5, bytes8..11, training gold30.
pub fn indexed_uniform(seed:u64,document_key:u64,round:usize,slot:usize,sample:usize,channel:usize)->f32{
    fn mix(mut value:u64)->u64{value=(value^(value>>30)).wrapping_mul(0xbf58476d1ce4e5b9);value=(value^(value>>27)).wrapping_mul(0x94d049bb133111eb);value^(value>>31)}
    let mut key=mix(seed^0x747269706c657431);for value in [document_key,round as u64,slot as u64,sample as u64,channel as u64]{key=mix(key.wrapping_add(0x9e3779b97f4a7c15)^mix(value));}((key>>40) as u32) as f32/16_777_216.0
}
#[cfg(test)]
#[path="triplet_tests.rs"]
mod tests;
