//! Source-only span proposals on H_final (spec §1.3, §6.2, §8.1).
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, sigmoid};
use crate::plan::{DocumentEntities, Entity, TokenSpan, float, int};

#[derive(Config, Debug)]
pub struct SpanProposerConfig {
    #[config(default = 512)]
    pub hidden: usize,
    #[config(default = 32)]
    pub max_span_tokens: usize,
    #[config(default = 0)]
    pub entity_types: usize,
    #[config(default = 0.05)]
    pub min_confidence: f32,
    /// Zero retains every proposal above threshold; nonzero explicitly limits the bank per document.
    #[config(default = 64)]
    pub max_spans: usize,
    #[config(default = 0.99)]
    pub recall_target: f32,
}
impl SpanProposerConfig {
    pub fn init(&self, device: &Device) -> SpanProposer {
        assert!(self.max_span_tokens > 0);
        assert!((0.0..=1.0).contains(&self.min_confidence));
        assert!((0.0..=1.0).contains(&self.recall_target));
        SpanProposer {
            start: LinearConfig::new(self.hidden, 1).init(device),
            end: LinearConfig::new(self.hidden, 1).init(device),
            types: (self.entity_types > 0).then(|| LinearConfig::new(self.hidden, self.entity_types).init(device)),
        }
    }
}
#[derive(Module, Debug)]
pub struct SpanProposer { pub start: Linear, pub end: Linear, pub types: Option<Linear> }
#[derive(Debug, Clone)]
pub struct SpanScores {
    pub start: Tensor<2>,
    pub end: Tensor<2>,
    pub types: Option<Tensor<3>>,
}
impl SpanProposer {
    pub fn forward(&self, h_final: Tensor<3>) -> SpanScores {
        let [b,t,_] = h_final.dims();
        SpanScores {
            start: self.start.forward(h_final.clone()).reshape([b,t]),
            end: self.end.forward(h_final.clone()).reshape([b,t]),
            types: self.types.as_ref().map(|head| head.forward(h_final)),
        }
    }
}
/// A document occupies a range of source tokens in one packed row. Offsets are document-relative raw bytes.
#[derive(Debug, Clone)]
pub struct ProposalDocument<'a> {
    pub row: usize,
    pub first_token: usize,
    pub text: &'a str,
    pub token_offsets: &'a [(usize, usize)],
}
#[derive(Debug, Clone, PartialEq)]
pub struct SpanProposal {
    pub tokens: TokenSpan,
    pub start: usize,
    pub end: usize,
    pub confidence: f32,
    pub entity_type: Option<usize>,
}
impl SpanProposal {
    pub fn entity(&self) -> Entity {
        Entity { mentions: vec![self.tokens], entity_type: self.entity_type, confidence: self.confidence }
    }
}
pub fn proposal_entities(proposals: &[SpanProposal]) -> DocumentEntities {
    DocumentEntities { entities: proposals.iter().map(SpanProposal::entity).collect() }
}
impl SpanScores {
    /// CPU selection runs once after encoding, never inside a refinement step. No relay or padding is enumerated.
    pub fn propose(&self, documents: &[ProposalDocument<'_>], config: &SpanProposerConfig) -> Vec<Vec<SpanProposal>> {
        let [b,t] = self.start.dims();
        assert_eq!(self.end.dims(), [b,t]);
        let starts = sigmoid(self.start.clone()).into_data().try_to_vec::<f32>().expect("start FP32");
        let ends = sigmoid(self.end.clone()).into_data().try_to_vec::<f32>().expect("end FP32");
        let types = self.types.as_ref().map(|x| (x.dims()[2], x.clone().into_data().try_to_vec::<f32>().expect("type FP32")));
        documents.iter().map(|doc| {
            assert!(doc.row < b && doc.first_token + doc.token_offsets.len() <= t);
            let mut proposals = Vec::new();
            for s in 0..doc.token_offsets.len() {
                for e in s..(s + config.max_span_tokens).min(doc.token_offsets.len()) {
                    let (start,end) = (doc.token_offsets[s].0, doc.token_offsets[e].1);
                    // Byte fallback pieces can share an enclosing character. Never expose a partial UTF-8 byte.
                    if start >= end || doc.text.get(start..end).is_none() { continue; }
                    if doc.token_offsets[s..=e].iter().any(|&(lo,hi)| lo < start || hi > end || lo > hi) { continue; }
                    let pos = doc.row*t + doc.first_token+s;
                    let confidence = (starts[pos] * ends[doc.row*t+doc.first_token+e]).sqrt();
                    if !confidence.is_finite() || confidence < config.min_confidence { continue; }
                    let entity_type = types.as_ref().map(|(k,values)| {
                        (0..*k).max_by(|&a,&b| values[pos*k+a].total_cmp(&values[pos*k+b])).unwrap()
                    });
                    proposals.push(SpanProposal { tokens: TokenSpan::new(s,e+1), start,end,confidence,entity_type });
                }
            }
            proposals.sort_by(|a,b| b.confidence.total_cmp(&a.confidence).then(a.start.cmp(&b.start)).then(a.end.cmp(&b.end)));
            // Different byte-fallback token endpoints may describe exactly the same raw mention.
            let mut seen = std::collections::HashSet::new();
            proposals.retain(|p| seen.insert((p.start,p.end)));
            if config.max_spans > 0 { proposals.truncate(config.max_spans); }
            proposals
        }).collect()
    }
}
/// Select the largest score threshold preserving the requested measured gold-mention recall.
/// Missing/out-of-length gold mentions count as misses, never as negatives or silently removed targets.
pub fn threshold_for_recall(proposals: &[SpanProposal], gold: &[(usize,usize)], target: f32) -> Result<f32, String> {
    assert!((0.0..=1.0).contains(&target));
    if gold.is_empty() || target == 0.0 { return Ok(1.0); }
    let mut scores: Vec<f32> = gold.iter().filter_map(|&(s,e)| proposals.iter().filter(|p| p.start==s && p.end==e).map(|p|p.confidence).max_by(f32::total_cmp)).collect();
    let required = (gold.len() as f32 * target).ceil() as usize;
    if scores.len() < required { return Err(format!("span recall target {target} unreachable: {}/{} gold mentions available",scores.len(),gold.len())); }
    scores.sort_by(|a,b| b.total_cmp(a));
    Ok(scores[required-1])
}
/// Boundary targets from gold mentions. Unknown coverage is not a negative boundary.
/// Start and end supervision remain independent; visible fields can be excluded with `mask_observed`.
#[derive(Debug, Clone)]
pub struct SpanTargets {
    pub start: Tensor<2>, pub end: Tensor<2>, pub start_weights: Tensor<2>, pub end_weights: Tensor<2>,
    pub types: Tensor<2, Int>, pub type_weights: Tensor<2>,
}
impl SpanTargets {
    /// Gold spans are row-relative. `negative_supervision` is nonzero only on exhaustively annotated tokens;
    /// gold start/end positives are always supervised independently, never turning the other boundary negative.
    pub fn new(batch: usize, tokens: usize, mentions: &[(usize,TokenSpan,Option<usize>)], negative_supervision: Vec<f32>, device: &Device) -> Self {
        assert_eq!(negative_supervision.len(),batch*tokens);
        assert!(negative_supervision.iter().all(|w|w.is_finite() && (0.0..=1.0).contains(w)));
        let mut start=vec![0.0f32;batch*tokens]; let mut end=start.clone();
        let mut types=vec![0;batch*tokens]; let mut type_weights=start.clone();
        for &(row,span,kind) in mentions {
            assert!(row<batch && !span.is_empty() && span.end<=tokens,"gold mention outside source token row");
            start[row*tokens+span.start]=1.0; end[row*tokens+span.end-1]=1.0;
            if let Some(kind)=kind { types[row*tokens+span.start]=kind as i32; type_weights[row*tokens+span.start]=1.0; }
        }
        let start_weights=start.iter().zip(&negative_supervision).map(|(&y,&w)|y.max(w)).collect();
        let end_weights=end.iter().zip(&negative_supervision).map(|(&y,&w)|y.max(w)).collect();
        Self { start:float(start,[batch,tokens],device), end:float(end,[batch,tokens],device),
            start_weights:float(start_weights,[batch,tokens],device),end_weights:float(end_weights,[batch,tokens],device),
            types:int(types,[batch,tokens],device),type_weights:float(type_weights,[batch,tokens],device) }
    }
    /// Observation masks are 1 for immutable visible fields, 0 for fields to learn.
    pub fn mask_observed(mut self, start: Tensor<2>, end: Tensor<2>) -> Self {
        let start_unobserved=start.neg().add_scalar(1.0);
        self.start_weights=self.start_weights*start_unobserved.clone();
        self.end_weights=self.end_weights*end.neg().add_scalar(1.0);
        self.type_weights=self.type_weights*start_unobserved;
        self
    }
}
/// Independent Bernoulli boundary likelihood plus optional type CE. All reductions and logits stay FP32.
pub fn span_proposal_loss(scores: &SpanScores, targets: &SpanTargets) -> Tensor<1> {
    let bce=|logits:Tensor<2>, gold:Tensor<2>, weights:Tensor<2>| {
        // softplus(x)-yx, stable for large positive and negative logits.
        let value=logits.clone().clamp_min(0.0)-logits.clone()*gold+logits.abs().neg().exp().add_scalar(1.0).log();
        (value*weights.clone()).sum()/weights.sum().clamp_min(1.0)
    };
    let mut loss=bce(scores.start.clone(),targets.start.clone(),targets.start_weights.clone())
        +bce(scores.end.clone(),targets.end.clone(),targets.end_weights.clone());
    if let Some(types)=&scores.types {
        let weights=targets.type_weights.clone();
        let selected=log_softmax(types.clone(),2).gather(2,targets.types.clone().unsqueeze_dim::<3>(2)).squeeze_dim::<2>(2);
        loss=loss-(selected*weights.clone()).sum()/weights.sum().clamp_min(1.0);
    }
    loss
}

/// Device span bank contract: byte endpoints `[B,E,2]`, per-mention confidence `[B,E]`.
/// Multiple packed documents share a row, with their own raw-byte coordinate systems recorded in `document`.
#[derive(Debug, Clone)]
pub struct SpanBank {
    pub spans: Tensor<3, Int>,
    pub confidence: Tensor<2>,
    pub document: Tensor<2, Int>,
    pub valid: Tensor<2>,
}
impl SpanBank {
    pub fn from_documents(rows: &[Vec<Vec<SpanProposal>>], device: &Device) -> Self {
        let b=rows.len();
        let e=rows.iter().map(|docs|docs.iter().map(Vec::len).sum::<usize>()).max().unwrap_or(0);
        let mut spans=vec![-1;b*e*2];let mut confidence=vec![0.0;b*e];
        let mut document=vec![-1;b*e];let mut valid=vec![0.0;b*e];
        for (row,docs) in rows.iter().enumerate() {
            let mut k=0;
            for (d,proposals) in docs.iter().enumerate() {
                for p in proposals {
                    assert!(p.start<p.end && p.end<=i32::MAX as usize,"span byte offsets exceed Int representation");
                    spans[(row*e+k)*2]=p.start as i32;spans[(row*e+k)*2+1]=p.end as i32;
                    confidence[row*e+k]=p.confidence;document[row*e+k]=d as i32;valid[row*e+k]=1.0;k+=1;
                }
            }
        }
        Self {spans:int(spans,[b,e,2],device),confidence:float(confidence,[b,e],device),
            document:int(document,[b,e],device),valid:float(valid,[b,e],device)}
    }
}
