//! Absorbing, endpoint-wise circuit commitments and detached writing metadata.
use burn::prelude::*;
use crate::joint_circuit::{CircuitEvidence, CIRCUIT_FIELDS};
use crate::learned_output::probability_entropy;

pub const ENDPOINT_STATISTICS: usize = 7;
pub const COMMIT_STATISTICS: usize = 4 * ENDPOINT_STATISTICS;

/// Supplied evidence is stored separately in PointerState. These are model choices only.
/// No probability distribution from an earlier call is retained as relation confidence.
#[derive(Debug, Clone)]
pub struct CommitState {
    pub known: Tensor<3, Bool>,
    pub values: Tensor<3, Int>,
    pub bytes: Tensor<3, Int>,
    /// One-based global writing call; zero means not committed.
    pub rounds: Tensor<3, Int>,
    /// Per endpoint: sampled-token probability, token margin/entropy/NONE, byte top/margin/entropy.
    pub statistics: Tensor<3>,
}
impl CommitState {
    pub fn empty(b: usize, q: usize, device: &Device) -> Self {
        Self {
            known: Tensor::from_data(TensorData::new(vec![false; b*q*CIRCUIT_FIELDS], [b,q,CIRCUIT_FIELDS]), device),
            values: Tensor::zeros([b,q,CIRCUIT_FIELDS], device),
            bytes: Tensor::zeros([b,q,4], device),
            rounds: Tensor::zeros([b,q,CIRCUIT_FIELDS], device),
            statistics: Tensor::zeros([b,q,COMMIT_STATISTICS], device),
        }
    }
    pub fn slot_view(&self, row: usize, queries: std::ops::Range<usize>) -> Self {
        Self {known:self.known.clone().slice([row..row+1,queries.clone()]),
            values:self.values.clone().slice([row..row+1,queries.clone()]),
            bytes:self.bytes.clone().slice([row..row+1,queries.clone()]),
            rounds:self.rounds.clone().slice([row..row+1,queries.clone()]),
            statistics:self.statistics.clone().slice([row..row+1,queries])}
    }
    pub fn cat_rows(rows: &[Self]) -> Self {
        assert!(!rows.is_empty());
        Self {known:Tensor::cat(rows.iter().map(|row|row.known.clone()).collect(),0),
            values:Tensor::cat(rows.iter().map(|row|row.values.clone()).collect(),0),
            bytes:Tensor::cat(rows.iter().map(|row|row.bytes.clone()).collect(),0),
            rounds:Tensor::cat(rows.iter().map(|row|row.rounds.clone()).collect(),0),
            statistics:Tensor::cat(rows.iter().map(|row|row.statistics.clone()).collect(),0)}
    }
    /// E_commit: supplied values take priority, and padding never becomes evidence.
    pub fn evidence(&self, supplied: &CircuitEvidence, valid: &Tensor<2>) -> CircuitEvidence {
        let known=self.known.clone().bool_or(supplied.known.clone())
            .bool_and(valid.clone().greater_elem(0.5).unsqueeze_dim(2));
        let values=self.values.clone().mask_where(supplied.known.clone(),supplied.values.clone())
            .mask_fill(known.clone().bool_not(),0);
        CircuitEvidence {values,known}
    }
    /// Writes only previously unknown fields. Every stored choice/statistic is detached.
    pub fn write(&mut self, proposed: &Tensor<3,Int>, bytes: &Tensor<3,Int>,
        statistics: &Tensor<3>, selected: &Tensor<3,Bool>, round: usize) {
        let [b,q,_]=self.values.dims();
        let write=selected.clone().bool_and(self.known.clone().bool_not());
        self.values=self.values.clone().mask_where(write.clone(),proposed.clone());
        self.rounds=self.rounds.clone().mask_fill(write.clone(),(round+1) as i64);
        let endpoints=write.clone().slice([0..b,0..q,1..5]);
        self.bytes=self.bytes.clone().mask_where(endpoints.clone(),bytes.clone());
        let mask=endpoints.unsqueeze_dim::<4>(3).expand([b,q,4,ENDPOINT_STATISTICS])
            .reshape([b,q,COMMIT_STATISTICS]);
        let detached=if statistics.device().is_autodiff(){statistics.clone().inner().autodiff()}else{statistics.clone()};
        self.statistics=self.statistics.clone().mask_where(mask,detached);
        self.known=self.known.clone().bool_or(write);
    }
    /// Supplied endpoints cannot be candidates, so their byte/statistic tensors stay unchanged.
    pub(crate) fn write_relation(&mut self,proposed:&Tensor<3,Int>,selected:&Tensor<3,Bool>,round:usize) {
        let write=selected.clone().bool_and(self.known.clone().bool_not());
        self.values=self.values.clone().mask_where(write.clone(),proposed.clone());
        self.rounds=self.rounds.clone().mask_fill(write.clone(),(round+1) as i64);
        self.known=self.known.clone().bool_or(write);
    }
}

/// A learned action is the only readiness decision. Support and remaining compute
/// are separate deterministic conditions, never substitutes for action logits.
pub fn select_commitments(actions:&Tensor<2,Bool>,candidates:&Tensor<3,Bool>,
    supported:&Tensor<3,Bool>)->Tensor<3,Bool> {
    let [b,q,f]=candidates.dims();assert_eq!(f,CIRCUIT_FIELDS);
    candidates.clone().bool_and(supported.clone().expand([b,q,f]))
        .bool_and(actions.clone().unsqueeze_dim::<3>(2).expand([b,q,f]))
}

pub(crate) fn writing_statistics(token: &Tensor<3>, byte: &Tensor<3>, chosen: &Tensor<3,Int>, none: usize) -> Tensor<3> {
    fn summary(probability: &Tensor<3>) -> Tensor<3> {
        let [b,q,width]=probability.dims();
        let (top,margin)=if width==1 {(probability.clone(),probability.clone())}else{
            let top=probability.clone().topk(2,2);let first=top.clone().slice([0..b,0..q,0..1]);
            (first.clone(),first-top.slice([0..b,0..q,1..2]))};
        let entropy=probability_entropy(probability.clone().reshape([b*q,width])).reshape([b,q,1]);
        Tensor::cat(vec![top,margin,entropy],2)
    }
    let [b,q,_]=token.dims();
    Tensor::cat(vec![token.clone().gather(2,chosen.clone()),
        summary(token).slice([0..b,0..q,1..3]),token.clone().slice([0..b,0..q,none..none+1]),
        summary(byte)],2)
}

