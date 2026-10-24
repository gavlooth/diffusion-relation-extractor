//! A5's query-independent H2 mention predictor, evaluated once on the cached `H_final`.
//!
//! Public API:
//! - [`MentionHeadConfig::new`] requires the data-chosen maximum token width W. Defaults are one dedicated
//!   pre-RMSNorm [`LocalAttention`] / [`SwiGluStage`] residual block and a two-layer 1024-wide GELU/LayerNorm
//!   scorer. [`MentionHead::forward`] returns every same-document interval through W, its existence logit and
//!   conditional start/end byte log probabilities; it keeps the encoder graph attached. Scorer work is tiled.
//! - [`MentionOutput::token_priors`] reduces **all** interval logits to start/end log-mean-exp `[B,T+1]` tensors.
//!   NONE and padding are zero. [`MentionHead::prior_strengths`] returns two learned nonnegative strengths.
//! - [`MentionHead::decode`] keeps coherent UTF-8 byte alternatives, deduplicates exact raw offsets, then applies
//!   threshold and document-local `max(32, ceil(rho*T))` top-K. [`ScoredMention`] uses physical half-open token
//!   coordinates and original document-local byte offsets. Nested and overlapping spans are not suppressed.
//!   [`MentionDecodeError::Nonfinite`] distinguishes numerical failures from source/readback errors using
//!   the same readbacks; training can route it through its nonfinite-objective retry instead of aborting.
//! - [`build_mention_targets`] is host-only: every legal gold interval is positive, only `redocred` supplies
//!   negatives (four per positive, half hard / half seeded uniform; 32 for an empty complete document). Other
//!   sources are positive-only. [`mention_loss`] class-balances BCE per document and marginalizes equivalent
//!   gold byte representations. Unknown intervals are selected out before nonlinear arithmetic.
//! - [`MentionInventoryBuilder`] streams raw prepared training records without tensors; [`measure_gold_mentions`]
//!   inventories an existing [`SourcePointerContext`]. Both record tokenizer/data identities, deduplicated counts,
//!   width/density quantiles and unavailable mappings. W covers 99.9% overall and 99.5% per source/language
//!   stratum (all mentions below 1,000); rho is 1.5 times pooled p99.9 density. Non-training splits are rejected.
//!
//! Initialize new byte projections with [`MentionHead::initialize_byte_queries`] during explicit A4 import;
//! their values are the respective subject/object projection means, but parameter IDs are fresh. Keep the
//! original source caches for relation/linker computation; never run this module once per refinement round.

use std::collections::{BTreeMap, BTreeSet};

use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, log_softmax, softplus};
use dre_attention::{LocalAttention, LocalAttentionConfig};
use dre_core::{BatchLayout, DocumentLayout};
use dre_encoder::{SwiGluStage, SwiGluStageConfig};
use serde::{Deserialize, Serialize};

use crate::pointer::{PointerHead, SourcePointerContext, conditional_byte_logits_selected};
use crate::plan::{boolean, float, int};

#[derive(Config, Debug)]
pub struct MentionHeadConfig {
    /// Chosen from the training inventory, never validation/test mentions.
    pub max_width: usize,
    #[config(default = 512)]
    pub source_hidden: usize,
    #[config(default = 1024)]
    pub scorer_width: usize,
    #[config(default = 32)]
    pub width_embedding: usize,
    #[config(default = 8)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    #[config(default = 128)]
    pub radius: usize,
    #[config(default = 1024)]
    pub feedforward_hidden: usize,
    #[config(default = 4096)]
    pub span_chunk: usize,
    #[config(default = 4)]
    pub byte_alternatives: usize,
    /// Set from 1.5 times the training p99.9 unique-mention/token ratio.
    #[config(default = 1.0)]
    pub rho: f64,
    /// Uncalibrated log-score threshold, selected on validation.
    #[config(default = 0.0)]
    pub score_threshold: f64,
}

impl MentionHeadConfig {
    pub fn init(&self, device: &Device) -> MentionHead {
        assert!(self.max_width > 0 && self.span_chunk > 0 && self.byte_alternatives > 0);
        assert!(self.source_hidden > 0 && self.scorer_width > 0 && self.width_embedding > 0);
        assert_eq!(self.source_hidden, self.heads * self.head_dim);
        assert!(self.rho.is_finite() && self.rho >= 0.0 && self.score_threshold.is_finite());
        let h = self.source_hidden;
        MentionHead {
            attention_norm: RmsNormConfig::new(h).init(device),
            attention: LocalAttentionConfig::new().with_d(h).with_heads(self.heads).with_head_dim(self.head_dim)
                .with_radius(self.radius).init(device),
            feedforward_norm: RmsNormConfig::new(h).init(device),
            feedforward: SwiGluStageConfig::new().with_d_model(h).with_d_ff(self.feedforward_hidden).init(device),
            width_embedding: EmbeddingConfig::new(self.max_width, self.width_embedding).init(device),
            first: LinearConfig::new(3 * h + self.width_embedding, self.scorer_width).init(device),
            first_norm: LayerNormConfig::new(self.scorer_width).init(device),
            second: LinearConfig::new(self.scorer_width, self.scorer_width).init(device),
            second_norm: LayerNormConfig::new(self.scorer_width).init(device),
            output: LinearConfig::new(self.scorer_width, 1).init(device),
            span_to_byte: LinearConfig::new(self.scorer_width, h).init(device),
            start_byte_query: LinearConfig::new(h, h).with_bias(false).init(device),
            end_byte_query: LinearConfig::new(h, h).with_bias(false).init(device),
            start_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            end_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            max_width: self.max_width, span_chunk: self.span_chunk, byte_alternatives: self.byte_alternatives,
            rho: self.rho, score_threshold: self.score_threshold,
        }
    }
}

#[derive(Module, Debug)]
pub struct MentionHead {
    pub attention_norm: RmsNorm,
    pub attention: LocalAttention,
    pub feedforward_norm: RmsNorm,
    pub feedforward: SwiGluStage,
    pub width_embedding: Embedding,
    pub first: Linear,
    pub first_norm: LayerNorm,
    pub second: Linear,
    pub second_norm: LayerNorm,
    pub output: Linear,
    pub span_to_byte: Linear,
    pub start_byte_query: Linear,
    pub end_byte_query: Linear,
    /// Raw inverse-softplus strengths; use `prior_strengths` before applying them.
    pub start_prior_strength: Param<Tensor<1>>,
    pub end_prior_strength: Param<Tensor<1>>,
    max_width: usize,
    span_chunk: usize,
    byte_alternatives: usize,
    rho: f64,
    score_threshold: f64,
}

/// Physical half-open token coordinates; document indices restart in each packed row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MentionSpan {
    pub row: usize,
    pub document: usize,
    pub token_start: usize,
    pub token_end: usize,
}

/// Every token interval, ordered by row, document, start, then exclusive end.
pub fn enumerate_mention_spans(layout: &DocumentLayout, max_width: usize) -> Vec<MentionSpan> {
    assert!(max_width > 0);
    let mut spans = Vec::new();
    for (row, documents) in layout.documents_per_row().iter().enumerate() {
        let mut first = 0;
        for (document, &length) in documents.iter().enumerate() {
            let last = first + length;
            for token_start in first..last {
                for token_end in token_start + 1..=last.min(token_start.saturating_add(max_width)) {
                    spans.push(MentionSpan { row, document, token_start, token_end });
                }
            }
            first = last;
        }
    }
    spans
}

#[derive(Debug, Clone)]
pub struct MentionOutput {
    pub spans: Vec<MentionSpan>,
    pub logits: Tensor<1>,
    pub start_byte_log_probs: Tensor<2>,
    pub end_byte_log_probs: Tensor<2>,
}

impl MentionHead {
    /// Fresh parameters initialized from values, never tied to the relation pointer or its Adam moments.
    pub fn initialize_byte_queries(&mut self, pointer: &PointerHead) {
        let start = (pointer.subject_start_byte_query.weight.val().inner()
            + pointer.object_start_byte_query.weight.val().inner()) / 2.0;
        let end = (pointer.subject_end_byte_query.weight.val().inner()
            + pointer.object_end_byte_query.weight.val().inner()) / 2.0;
        let training = self.start_byte_query.weight.val().device().is_autodiff();
        self.start_byte_query.weight = Param::from_tensor(if training { start.autodiff() } else { start });
        self.end_byte_query.weight = Param::from_tensor(if training { end.autodiff() } else { end });
    }

    pub fn prior_strengths(&self) -> [Tensor<1>; 2] {
        [softplus(self.start_prior_strength.val(), 1.0), softplus(self.end_prior_strength.val(), 1.0)]
    }

    /// Exactly one dedicated attention/feedforward pass. Padding is selected out before RMSNorm/arithmetic.
    pub fn mention_features(&self, source: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        assert_eq!([source.dims()[0], source.dims()[1]], [layout.host.batch(), layout.host.tokens()]);
        let missing = layout.valid.clone().equal_elem(0.0);
        let source = source.mask_fill(missing.clone(), 0.0);
        let attended = self.attention.forward(self.attention_norm.forward(source.clone()), layout);
        let source = (source + attended).mask_fill(missing.clone(), 0.0);
        let update = self.feedforward.forward(self.feedforward_norm.forward(source.clone()), layout);
        (source + update).mask_fill(missing, 0.0)
    }

    pub fn forward(&self, h_final: Tensor<3>, layout: &BatchLayout, context: &SourcePointerContext) -> MentionOutput {
        assert_eq!(h_final.dims(), context.h_final.dims());
        let spans = enumerate_mention_spans(&layout.host, self.max_width);
        let device = h_final.device();
        if spans.is_empty() {
            return MentionOutput { spans, logits: Tensor::zeros([0], &device),
                start_byte_log_probs: Tensor::zeros([0, context.byte_classes], &device),
                end_byte_log_probs: Tensor::zeros([0, context.byte_classes], &device) };
        }
        let source = self.mention_features(h_final, layout);
        let [rows, tokens, hidden] = source.dims();
        let prefix = document_prefix(source.clone(), &layout.host);
        let source = source.reshape([rows * tokens, hidden]);
        let mut logits = Vec::new();
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        for tile in spans.chunks(self.span_chunk) {
            let count = tile.len();
            let features = span_features(source.clone(), prefix.clone(), tokens, tile);
            let widths = int(tile.iter().map(|span| (span.token_end - span.token_start - 1) as i32).collect(), [count, 1], &device);
            let width = self.width_embedding.forward(widths).reshape([count, self.width_embedding.weight.val().dims()[1]]);
            let features = Tensor::cat(vec![features, width], 1);
            let first = self.first_norm.forward(gelu(self.first.forward(features)));
            let scored = self.second_norm.forward(gelu(self.second.forward(first)));
            logits.push(self.output.forward(scored.clone()).reshape([count]));
            let representation = self.span_to_byte.forward(scored);
            let selected = |end: bool| int(tile.iter().map(|span| (span.row * (tokens + 1)
                + if end { span.token_end - 1 } else { span.token_start }) as i32).collect(), [count], &device);
            starts.push(log_softmax(conditional_byte_logits_selected(self.start_byte_query.forward(representation.clone()), context, selected(false)), 1));
            ends.push(log_softmax(conditional_byte_logits_selected(self.end_byte_query.forward(representation), context, selected(true)), 1));
        }
        MentionOutput { spans, logits: Tensor::cat(logits, 0), start_byte_log_probs: Tensor::cat(starts, 0),
            end_byte_log_probs: Tensor::cat(ends, 0) }
    }

    pub fn decode(&self, output: &MentionOutput, context: &SourcePointerContext, layout: &BatchLayout) -> Result<Vec<ScoredMention>, MentionDecodeError> {
        let scores = output.logits.to_data().try_to_vec_as::<f32>()
            .map_err(|error| MentionDecodeError::Readback(format!("mention logits: {error:?}")))?;
        self.decode_with_logits(output,context,layout,&scores)
    }

    /// Reuse the detached existence scores already read for training's hard-negative selection.
    pub fn decode_with_logits(&self,output:&MentionOutput,context:&SourcePointerContext,layout:&BatchLayout,scores:&[f32])
        ->Result<Vec<ScoredMention>,MentionDecodeError> {
        assert_eq!(scores.len(),output.spans.len());
        let starts = output.start_byte_log_probs.to_data().try_to_vec_as::<f32>()
            .map_err(|error| MentionDecodeError::Readback(format!("mention start bytes: {error:?}")))?;
        let ends = output.end_byte_log_probs.to_data().try_to_vec_as::<f32>()
            .map_err(|error| MentionDecodeError::Readback(format!("mention end bytes: {error:?}")))?;
        let mut candidates = Vec::new();
        for (index, &span) in output.spans.iter().enumerate() {
            let token = |position| context.token_offsets.get(span.row).and_then(|row| row.get(position)).and_then(Option::as_ref);
            let start = token(span.token_start).ok_or_else(|| MentionDecodeError::InvalidSource("mention starts outside source tokens".into()))?;
            let last = span.token_end.checked_sub(1).ok_or_else(|| MentionDecodeError::InvalidSource("empty mention token interval".into()))?;
            let end = token(last).ok_or_else(|| MentionDecodeError::InvalidSource("mention ends outside source tokens".into()))?;
            if start.document != span.document || end.document != span.document || span.token_start >= span.token_end {
                return Err(MentionDecodeError::InvalidSource("mention crosses documents or has an empty token interval".into()));
            }
            if !scores[index].is_finite()
                || start.valid_offsets.iter().any(|&offset| !starts[index * context.byte_classes + offset].is_finite())
                || end.valid_offsets.iter().any(|&offset| !ends[index * context.byte_classes + offset].is_finite()) {
                return Err(MentionDecodeError::Nonfinite);
            }
            let mut alternatives = Vec::new();
            for &start_byte in &start.valid_offsets {
                for &end_byte in &end.valid_offsets {
                    let raw_start = start.start + start_byte;
                    let raw_end = end.start + end_byte;
                    if raw_start >= raw_end { continue; }
                    let byte_score = starts[index * context.byte_classes + start_byte] + ends[index * context.byte_classes + end_byte];
                    let score = byte_score + scores[index];
                    if !score.is_finite() { return Err(MentionDecodeError::Nonfinite); }
                    alternatives.push(ScoredMention { span, raw_start, raw_end, start_byte, end_byte, score });
                }
            }
            alternatives.sort_unstable_by(compare_mentions);
            alternatives.truncate(self.byte_alternatives);
            candidates.extend(alternatives);
        }
        Ok(select_top_mentions(candidates, &layout.host, self.rho, self.score_threshold))
    }
}

/// Reset sums at every document so another packed document cannot affect even FP32 cancellation.
fn document_prefix(source: Tensor<3>, layout: &DocumentLayout) -> Tensor<2> {
    let [rows, tokens, hidden] = source.dims();
    let device = source.device();
    let mut result = Vec::with_capacity(rows);
    for (row, documents) in layout.documents_per_row().iter().enumerate() {
        let mut pieces = vec![Tensor::zeros([1, 1, hidden], &device)];
        let mut first = 0;
        for &length in documents {
            pieces.push(source.clone().slice([row..row + 1, first..first + length]).cumsum(1));
            first += length;
        }
        if first < tokens { pieces.push(Tensor::zeros([1, tokens - first, hidden], &device)); }
        result.push(Tensor::cat(pieces, 1));
    }
    Tensor::cat(result, 0).reshape([rows * (tokens + 1), hidden])
}

fn span_features(source: Tensor<2>, prefix: Tensor<2>, tokens: usize, spans: &[MentionSpan]) -> Tensor<2> {
    let count = spans.len();
    let device = source.device();
    let indices = |values: Vec<i32>| int(values, [count], &device);
    let start = indices(spans.iter().map(|span| (span.row * tokens + span.token_start) as i32).collect());
    let end = indices(spans.iter().map(|span| (span.row * tokens + span.token_end - 1) as i32).collect());
    let lower = indices(spans.iter().map(|span| (span.row * (tokens + 1) + span.token_start + 1) as i32).collect());
    let upper = indices(spans.iter().map(|span| (span.row * (tokens + 1) + (span.token_end - 1).max(span.token_start + 1)) as i32).collect());
    let widths = float(spans.iter().map(|span| (span.token_end - span.token_start).saturating_sub(2).max(1) as f32).collect(), [count, 1], &device);
    let interior = (prefix.clone().select(0, upper) - prefix.select(0, lower)) / widths;
    Tensor::cat(vec![source.clone().select(0, start), source.select(0, end), interior], 1)
}

impl MentionOutput {
    /// Stable log-mean-exp over all token intervals; no threshold or top-K enters the differentiable prior.
    pub fn token_priors(&self, layout: &BatchLayout) -> [Tensor<2>; 2] {
        let (rows, tokens) = (layout.host.batch(), layout.host.tokens());
        let device = self.logits.device();
        if self.spans.is_empty() { return std::array::from_fn(|_| Tensor::zeros([rows, tokens + 1], &device)); }
        std::array::from_fn(|end| {
            let mut groups = vec![Vec::new(); rows * (tokens + 1)];
            for (index, span) in self.spans.iter().enumerate() {
                let token = if end == 0 { span.token_start } else { span.token_end - 1 };
                groups[span.row * (tokens + 1) + token].push(index);
            }
            let width = groups.iter().map(Vec::len).max().unwrap_or(1).max(1);
            let count = groups.len();
            let mut indices = vec![0; count * width];
            let mut missing = vec![true; count * width];
            let mut absent = Vec::with_capacity(count);
            let mut normalization = Vec::with_capacity(count);
            for (group, values) in groups.iter().enumerate() {
                absent.push(values.is_empty());
                normalization.push(values.len().max(1) as f32);
                if values.is_empty() { missing[group * width] = false; }
                for (column, &index) in values.iter().enumerate() {
                    indices[group * width + column] = index as i32;
                    missing[group * width + column] = false;
                }
            }
            let absent = boolean(absent, [count, 1], &device);
            let selected = self.logits.clone().select(0, int(indices, [count * width], &device)).reshape([count, width])
                .mask_fill(absent.clone(), 0.0).mask_fill(boolean(missing, [count, width], &device), f32::NEG_INFINITY);
            let reduced = log_sum_exp(selected, 1) - float(normalization, [count, 1], &device).log();
            reduced.mask_fill(absent, 0.0).reshape([rows, tokens + 1])
        })
    }
}

fn log_sum_exp(values: Tensor<2>, dim: usize) -> Tensor<2> {
    let maximum = values.clone().max_dim(dim);
    ((values - maximum.clone()).exp().sum_dim(dim)).log() + maximum
}

/// Numerical failures are distinct so training can use its existing nonfinite-objective retry path.
/// Illegal byte classes remain masked `-inf` and are not numerical failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MentionDecodeError {
    Nonfinite,
    InvalidSource(String),
    Readback(String),
}

impl std::fmt::Display for MentionDecodeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Nonfinite => formatter.write_str("nonfinite mention head output"),
            Self::InvalidSource(message) => write!(formatter, "invalid mention source: {message}"),
            Self::Readback(message) => write!(formatter, "mention readback failed: {message}"),
        }
    }
}

impl std::error::Error for MentionDecodeError {}

#[derive(Debug, Clone, PartialEq)]
pub struct ScoredMention {
    pub span: MentionSpan,
    pub raw_start: usize,
    pub raw_end: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub score: f32,
}

fn compare_mentions(left: &ScoredMention, right: &ScoredMention) -> std::cmp::Ordering {
    right.score.partial_cmp(&left.score).expect("finite mention ranking scores")
        .then_with(|| (left.raw_start, left.raw_end, left.span, left.start_byte, left.end_byte)
        .cmp(&(right.raw_start, right.raw_end, right.span, right.start_byte, right.end_byte)))
}

/// Exact-offset deduplication chooses the highest score; ties use raw offsets and token representation.
/// Threshold precedes top-K and an empty above-threshold inventory stays empty.
pub fn select_top_mentions(mut candidates: Vec<ScoredMention>, layout: &DocumentLayout, rho: f64, threshold: f64) -> Vec<ScoredMention> {
    assert!(rho.is_finite() && rho >= 0.0 && threshold.is_finite());
    candidates.sort_unstable_by(compare_mentions);
    let mut seen = BTreeSet::new();
    let mut documents: BTreeMap<(usize, usize), Vec<ScoredMention>> = BTreeMap::new();
    for candidate in candidates {
        assert!(candidate.score.is_finite() && candidate.raw_start < candidate.raw_end);
        let span = candidate.span;
        if !seen.insert((span.row, span.document, candidate.raw_start, candidate.raw_end)) { continue; }
        documents.entry((span.row, span.document)).or_default().push(candidate);
    }
    let mut selected = Vec::new();
    for ((row, document), mut values) in documents {
        let tokens = layout.documents_per_row()[row][document];
        let k = values.len().min(32.max((rho * tokens as f64).ceil() as usize));
        values.retain(|value| value.score as f64 >= threshold);
        values.truncate(k);
        selected.extend(values);
    }
    selected
}

/// Gold offsets are original bytes and can contain aliases/duplicates; duplicates are counted once.
#[derive(Debug, Clone, Copy)]
pub struct MentionGoldDocument<'a> {
    pub row: usize,
    pub document: usize,
    pub source: &'a str,
    pub gold_spans: &'a [(usize, usize)],
    pub weight: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MentionByteTarget {
    pub interval: usize,
    pub start_byte: usize,
    pub end_byte: usize,
}

#[derive(Debug, Clone)]
pub struct MentionDocumentTargets {
    pub row: usize,
    pub document: usize,
    pub weight: f32,
    pub positive: Vec<usize>,
    pub negative: Vec<usize>,
    /// One list of equivalent legal token/byte representations per unique available gold mention.
    pub byte_mentions: Vec<Vec<MentionByteTarget>>,
}

#[derive(Debug, Clone, Default)]
pub struct MentionTargets {
    pub documents: Vec<MentionDocumentTargets>,
    pub positive_intervals: usize,
    pub negative_intervals: usize,
    pub unavailable_mentions: usize,
    pub beyond_width_mentions: usize,
}

/// Only Re-DocRED has the all-mention / absent-pair semantics in production_data/production_query.
pub fn exhaustive_mention_source(source: &str) -> bool { source == "redocred" }

/// Deterministic host target construction. `scores` is the detached interval-logit readback used for hard
/// negatives; `seed` must be recorded with the episode. Every positive participates, independently of top-K.
pub fn build_mention_targets(spans: &[MentionSpan], context: &SourcePointerContext, documents: &[MentionGoldDocument<'_>],
    scores: &[f32], seed: u64) -> MentionTargets {
    assert_eq!(spans.len(), scores.len());
    let lookup: BTreeMap<_, _> = spans.iter().copied().enumerate().map(|(index, span)| (span, index)).collect();
    let mut result = MentionTargets::default();
    let mut seen_documents = BTreeSet::new();
    for document in documents {
        assert!(seen_documents.insert((document.row, document.document)), "repeated mention target document");
        assert!(document.weight.is_finite() && document.weight >= 0.0);
        let mut target = MentionDocumentTargets { row: document.row, document: document.document, weight: document.weight,
            positive: Vec::new(), negative: Vec::new(), byte_mentions: Vec::new() };
        let gold: BTreeSet<_> = document.gold_spans.iter().copied().collect();
        for (start, end) in gold {
            let representations = context.span_endpoints(document.row, document.document, start, end);
            let mut bytes = Vec::new();
            for endpoints in &representations {
                let span = MentionSpan { row: document.row, document: document.document, token_start: endpoints[0].token,
                    token_end: endpoints[1].token + 1 };
                if let Some(&interval) = lookup.get(&span) {
                    target.positive.push(interval);
                    bytes.push(MentionByteTarget { interval, start_byte: endpoints[0].byte_offset, end_byte: endpoints[1].byte_offset });
                }
            }
            bytes.sort_unstable_by_key(|value| (value.interval, value.start_byte, value.end_byte));
            bytes.dedup();
            if bytes.is_empty() {
                result.unavailable_mentions += 1;
                result.beyond_width_mentions += usize::from(!representations.is_empty());
            } else { target.byte_mentions.push(bytes); }
        }
        target.positive.sort_unstable();
        target.positive.dedup();
        if exhaustive_mention_source(document.source) {
            let mut negatives: Vec<_> = spans.iter().enumerate().filter(|(index, span)| span.row == document.row
                && span.document == document.document && target.positive.binary_search(index).is_err()).map(|(index, _)| index).collect();
            assert!(negatives.iter().all(|&index| scores[index].is_finite()), "nonfinite complete-source interval score");
            let requested = if target.positive.is_empty() { 32 } else { target.positive.len().saturating_mul(4) };
            let count = requested.min(negatives.len());
            negatives.sort_unstable_by(|&left, &right| scores[right].partial_cmp(&scores[left]).expect("finite negative scores")
                .then_with(|| spans[left].cmp(&spans[right])));
            let hard = count / 2;
            target.negative.extend_from_slice(&negatives[..hard]);
            negatives.drain(..hard);
            let first = context.document_ranges[document.row][document.document].0;
            negatives.sort_unstable_by_key(|&index| {
                let span = spans[index];
                (sample_key(seed, span.token_start - first, span.token_end - span.token_start), span)
            });
            target.negative.extend(negatives.into_iter().take(count - hard));
            target.negative.sort_unstable();
        }
        result.positive_intervals += target.positive.len();
        result.negative_intervals += target.negative.len();
        result.documents.push(target);
    }
    result
}

fn sample_key(seed: u64, start: usize, width: usize) -> u64 {
    let mut value = seed;
    for part in [start, width] {
        value = value.wrapping_add(part as u64).wrapping_add(0x9e3779b97f4a7c15);
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^= value >> 31;
    }
    value
}

#[derive(Debug, Clone)]
pub struct MentionLoss {
    pub total: Tensor<1>,
    pub bce: Tensor<1>,
    pub byte: Tensor<1>,
    pub positive_intervals: usize,
    pub negative_intervals: usize,
    pub unavailable_mentions: usize,
}

/// Class-balanced existence BCE plus marginal byte NLL, averaged per eligible document with source weights.
/// Byte alternatives in one token interval are summed; equivalent token intervals form an equal-weight mixture.
/// Unknown rows never enter softplus, logsumexp or a product with zero, including dirty unknown logits.
pub fn mention_loss(output: &MentionOutput, targets: &MentionTargets) -> MentionLoss {
    let device = output.logits.device();
    let mut bce = Tensor::zeros([1], &device);
    let mut byte_documents=Vec::new();
    let mut normalization = 0.0f64;
    for document in &targets.documents {
        if document.weight == 0.0 || (document.positive.is_empty() && document.negative.is_empty()) { continue; }
        normalization += document.weight as f64;
        let class = |indices: &[usize], positive: bool| {
            let logits = output.logits.clone().select(0, int(indices.iter().map(|&index| index as i32).collect(), [indices.len()], &device));
            softplus(if positive { logits.neg() } else { logits }, 1.0).mean()
        };
        let existence = match (document.positive.is_empty(), document.negative.is_empty()) {
            (false, false) => (class(&document.positive, true) + class(&document.negative, false)) / 2.0,
            (false, true) => class(&document.positive, true),
            (true, false) => class(&document.negative, false),
            (true, true) => unreachable!(),
        };
        bce = bce + existence * document.weight;
        if !document.byte_mentions.is_empty() {byte_documents.push(document);}
    }
    let mut byte=mention_byte_loss(output,&byte_documents);
    if normalization > 0.0 { bce = bce / normalization; byte = byte / normalization; }
    MentionLoss { total: bce.clone() + byte.clone(), bce, byte, positive_intervals: targets.positive_intervals,
        negative_intervals: targets.negative_intervals, unavailable_mentions: targets.unavailable_mentions }
}

/// Group equal-size unions on compact row lists, so each log-sum-exp keeps the original
/// representation order and arithmetic, without one neural graph per gold mention.
fn mention_byte_loss(output:&MentionOutput,documents:&[&MentionDocumentTargets])->Tensor<1> {
    let device=output.logits.device();
    if documents.is_empty() {return Tensor::zeros([1],&device);}
    let classes=output.start_byte_log_probs.dims()[1];
    let mut groups=BTreeMap::<usize,Vec<(usize,usize,&Vec<MentionByteTarget>)>>::new();
    for (document,targets) in documents.iter().enumerate() {
        for (mention,representations) in targets.byte_mentions.iter().enumerate() {
            groups.entry(representations.len()).or_default().push((document,mention,representations));
        }
    }
    let start=output.start_byte_log_probs.clone().reshape([output.spans.len()*classes]);
    let end=output.end_byte_log_probs.clone().reshape([output.spans.len()*classes]);
    let mut losses=Vec::with_capacity(groups.len());let mut owners=Vec::new();
    for (width,mentions) in groups {
        let rows=mentions.len();
        let indices=|is_end|int(mentions.iter().flat_map(|(_,_,representations)|representations.iter().map(move |target|
            (target.interval*classes+if is_end {target.end_byte}else{target.start_byte}) as i32)).collect(),[rows*width],&device);
        let probability=start.clone().select(0,indices(false))+end.clone().select(0,indices(true));
        let normalization=float(mentions.iter().map(|(_,_,representations)|
            (representations.iter().map(|target|target.interval).collect::<BTreeSet<_>>().len() as f64).ln() as f32).collect(),[rows],&device);
        losses.push((log_sum_exp(probability.reshape([rows,width]),1).reshape([rows])-normalization).neg());
        owners.extend(mentions.iter().map(|(document,mention,_)|(*document,*mention)));
    }
    let mut indices=(0..owners.len()).collect::<Vec<_>>();
    indices.sort_by_key(|&index|owners[index]);
    let mut cursor=0;
    let ranges=(0..documents.len()).map(|document| {
        let first=cursor;while cursor<indices.len()&&owners[indices[cursor]].0==document {cursor+=1;}first..cursor
    }).collect::<Vec<_>>();
    let count=indices.len();
    let selected=Tensor::cat(losses,0).select(0,int(indices.into_iter().map(|index|index as i32).collect(),[count],&device));
    let means=crate::learned_output::DocumentReduction::new(&ranges,&device).sum(selected)
        /float(documents.iter().map(|document|document.byte_mentions.len() as f32).collect(),[documents.len()],&device);
    (means*float(documents.iter().map(|document|document.weight).collect(),[documents.len()],&device)).sum()
}

/// Already-tokenized **training** document. The context must use the exact A4 tokenizer and unchanged bytes.
#[derive(Debug, Clone, Copy)]
pub struct MentionInventoryDocument<'a> {
    pub row: usize,
    pub document: usize,
    pub source: &'a str,
    pub language: &'a str,
    pub split: &'a str,
    pub gold_spans: &'a [(usize, usize)],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MentionDistribution {
    pub documents: usize,
    pub unique_mentions: usize,
    pub unavailable_mentions: usize,
    pub width_counts: BTreeMap<usize, usize>,
    pub width_p50: Option<usize>,
    pub width_p95: Option<usize>,
    pub width_p99: Option<usize>,
    pub width_p999: Option<usize>,
    pub width_max: Option<usize>,
    pub density_p50: Option<f64>,
    pub density_p95: Option<f64>,
    pub density_p99: Option<f64>,
    pub density_p999: Option<f64>,
    pub density_max: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MentionInventoryStratum {
    pub source: String,
    pub language: String,
    pub distribution: MentionDistribution,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MentionInventory {
    pub tokenizer_identity: String,
    pub data_identity: String,
    pub pooled: MentionDistribution,
    pub strata: Vec<MentionInventoryStratum>,
    /// None means unavailable mappings make the requested coverage impossible, or there are no mentions.
    pub recommended_max_width: Option<usize>,
    pub recommended_rho: Option<f64>,
}

#[derive(Default)]
struct InventoryRows { widths: Vec<usize>, densities: Vec<f64>, unavailable: usize, unique: usize }

/// CPU inventory over prepared training records. All legal raw-offset/token representations are considered;
/// the smallest token width is counted, including repeated and zero-width tokenizer covers.
pub fn measure_gold_mentions(context: &SourcePointerContext, documents: &[MentionInventoryDocument<'_>],
    tokenizer_identity: &str, data_identity: &str) -> Result<MentionInventory, String> {
    if tokenizer_identity.is_empty() || data_identity.is_empty() { return Err("mention inventory requires tokenizer and training-data identities".into()); }
    let mut pooled = InventoryRows::default();
    let mut strata: BTreeMap<(String, String), InventoryRows> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for document in documents {
        if document.split != "train" { return Err("only training mentions may choose W and rho".into()); }
        if !seen.insert((document.row, document.document)) { return Err("repeated mention inventory document".into()); }
        let tokens = context.token_offsets.get(document.row).ok_or("inventory row outside source")?.iter()
            .filter(|token| token.as_ref().is_some_and(|token| token.document == document.document)).count();
        if tokens == 0 { return Err("inventory document has no source tokens".into()); }
        let gold: BTreeSet<_> = document.gold_spans.iter().copied().collect();
        let stratum = strata.entry((document.source.to_owned(), document.language.to_owned())).or_default();
        let density = gold.len() as f64 / tokens as f64;
        pooled.densities.push(density); stratum.densities.push(density);
        pooled.unique += gold.len(); stratum.unique += gold.len();
        for (start, end) in gold {
            match context.span_endpoints(document.row, document.document, start, end).iter()
                .map(|endpoints| endpoints[1].token + 1 - endpoints[0].token).min() {
                Some(width) => { pooled.widths.push(width); stratum.widths.push(width); }
                None => { pooled.unavailable += 1; stratum.unavailable += 1; }
            }
        }
    }
    Ok(finish_inventory(pooled, strata, tokenizer_identity, data_identity))
}

/// Streaming host-only training inventory, so the importer need not construct tensors or retain documents.
pub struct MentionInventoryBuilder {
    tokenizer_identity: String,
    data_identity: String,
    pooled: InventoryRows,
    strata: BTreeMap<(String, String), InventoryRows>,
}

impl MentionInventoryBuilder {
    pub fn new(tokenizer_identity: &str, data_identity: &str) -> Result<Self, String> {
        if tokenizer_identity.is_empty() || data_identity.is_empty() {
            return Err("mention inventory requires tokenizer and training-data identities".into());
        }
        Ok(Self { tokenizer_identity: tokenizer_identity.into(), data_identity: data_identity.into(),
            pooled: InventoryRows::default(), strata: BTreeMap::new() })
    }

    /// `token_offsets` must be the exact tokenizer's original raw-byte covers, including empty byte pieces.
    pub fn observe(&mut self, source: &str, language: &str, split: &str, text: &str,
        token_offsets: &[(usize, usize)], gold_spans: &[(usize, usize)]) -> Result<(), String> {
        if split != "train" { return Err("only training mentions may choose W and rho".into()); }
        if token_offsets.is_empty() { return Err("inventory document has no source tokens".into()); }
        if token_offsets.iter().any(|&(start, end)| start > end || text.get(start..end).is_none()) {
            return Err("inventory token covers do not slice unchanged UTF-8 bytes".into());
        }
        let gold: BTreeSet<_> = gold_spans.iter().copied().collect();
        let stratum = self.strata.entry((source.into(), language.into())).or_default();
        let density = gold.len() as f64 / token_offsets.len() as f64;
        self.pooled.densities.push(density); stratum.densities.push(density);
        self.pooled.unique += gold.len(); stratum.unique += gold.len();
        for (start, end) in gold {
            // The same inclusive cover/UTF-8 rule as SourcePointerContext::endpoints; all coherent
            // representations participate, rather than snapping to a smallest overlapping word span.
            let mut minimum = None;
            if start < end && text.get(start..end).is_some() {
                let starts: Vec<_> = token_offsets.iter().enumerate().filter_map(|(index, &(a, b))|
                    (a <= start && start <= b).then_some(index)).collect();
                let ends: Vec<_> = token_offsets.iter().enumerate().filter_map(|(index, &(a, b))|
                    (a <= end && end <= b).then_some(index)).collect();
                for first in starts {
                    for &last in &ends {
                        if first <= last { minimum = Some(minimum.map_or(last + 1 - first, |old: usize| old.min(last + 1 - first))); }
                    }
                }
            }
            match minimum {
                Some(width) => { self.pooled.widths.push(width); stratum.widths.push(width); }
                None => { self.pooled.unavailable += 1; stratum.unavailable += 1; }
            }
        }
        Ok(())
    }

    pub fn finish(self) -> MentionInventory {
        finish_inventory(self.pooled, self.strata, &self.tokenizer_identity, &self.data_identity)
    }
}

fn finish_inventory(pooled: InventoryRows, strata: BTreeMap<(String, String), InventoryRows>,
    tokenizer_identity: &str, data_identity: &str) -> MentionInventory {
    let mut recommended = coverage_width(&pooled, 0.999);
    for rows in strata.values().filter(|rows| rows.unique > 0) {
        let coverage = if rows.unique < 1000 { 1.0 } else { 0.995 };
        recommended = recommended.zip(coverage_width(rows, coverage)).map(|(left, right)| left.max(right));
    }
    let pooled = distribution(pooled);
    MentionInventory { tokenizer_identity: tokenizer_identity.into(), data_identity: data_identity.into(),
        recommended_rho: pooled.density_p999.map(|density| 1.5 * density), pooled,
        strata: strata.into_iter().map(|((source, language), rows)| MentionInventoryStratum { source, language,
            distribution: distribution(rows) }).collect(), recommended_max_width: recommended }
}

fn coverage_width(rows: &InventoryRows, coverage: f64) -> Option<usize> {
    let rank = (rows.unique as f64 * coverage).ceil() as usize;
    if rank == 0 || rank > rows.widths.len() { return None; }
    let mut widths = rows.widths.clone(); widths.sort_unstable(); Some(widths[rank - 1])
}

fn distribution(mut rows: InventoryRows) -> MentionDistribution {
    rows.widths.sort_unstable(); rows.densities.sort_unstable_by(f64::total_cmp);
    let width = |q: f64| (!rows.widths.is_empty()).then(|| rows.widths[((rows.widths.len() as f64 * q).ceil() as usize).max(1) - 1]);
    let density = |q: f64| (!rows.densities.is_empty()).then(|| rows.densities[((rows.densities.len() as f64 * q).ceil() as usize).max(1) - 1]);
    let mut width_counts = BTreeMap::new();
    for &value in &rows.widths { *width_counts.entry(value).or_insert(0) += 1; }
    MentionDistribution { documents: rows.densities.len(), unique_mentions: rows.unique, unavailable_mentions: rows.unavailable,
        width_counts, width_p50: width(0.5), width_p95: width(0.95), width_p99: width(0.99), width_p999: width(0.999), width_max: width(1.0),
        density_p50: density(0.5), density_p95: density(0.95), density_p99: density(0.99), density_p999: density(0.999), density_max: density(1.0) }
}

#[cfg(test)]
#[path = "mention_head_tests.rs"]
mod tests;

#[cfg(test)]
mod byte_union_tests {
    use super::*;
    fn host<const D:usize>(tensor:Tensor<D>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
    #[test]
    fn mention_byte_unions_preserve_document_means_unknown_rows_gradients_and_tape_cpu() {
        let device=Device::ndarray().autodiff();let classes=5;let rows=8*17;
        let documents=(0..8).map(|document|MentionDocumentTargets {
            row:document/2,document:document%2,weight:if document%2==0 {0.5}else{1.0},
            positive:(document*17..document*17+16).collect(),negative:Vec::new(),
            byte_mentions:(0..24).map(|mention|(0..1+mention%4).map(|representation|MentionByteTarget {
                interval:document*17+(mention+representation/2)%16,start_byte:representation%classes,
                end_byte:(representation+2)%classes,
            }).collect()).collect(),
        }).collect::<Vec<_>>();
        let raw=(0..rows*classes).map(|index|if index/classes%17==16 {f32::NAN}
            else {-((index*13%31) as f32+1.0)/11.0}).collect::<Vec<_>>();
        let evaluate=|batched:bool| {
            let start=Tensor::from_data(TensorData::new(raw.clone(),[rows,classes]),&device).require_grad();
            let end=Tensor::from_data(TensorData::new(raw.iter().map(|value|value*0.75).collect::<Vec<_>>(),[rows,classes]),&device).require_grad();
            let output=MentionOutput {spans:(0..rows).map(|index|MentionSpan {row:index/34,document:index/17%2,
                token_start:index%17,token_end:index%17+1}).collect(),logits:Tensor::zeros([rows],&device),
                start_byte_log_probs:start.clone(),end_byte_log_probs:end.clone()};
            let before=burn::backend::autodiff::profile::registration_counts();
            let loss=if batched {mention_byte_loss(&output,&documents.iter().collect::<Vec<_>>())}else {
                let mut byte=Tensor::zeros([1],&device);
                for document in &documents {
                    let losses=document.byte_mentions.iter().map(|representations| {
                        let count=representations.len();
                        let indices=|is_end|int(representations.iter().map(|target|(target.interval*classes
                            +if is_end {target.end_byte}else{target.start_byte}) as i32).collect(),[count],&device);
                        let probability=start.clone().reshape([rows*classes]).select(0,indices(false))
                            +end.clone().reshape([rows*classes]).select(0,indices(true));
                        let intervals=representations.iter().map(|target|target.interval).collect::<BTreeSet<_>>().len();
                        (log_sum_exp(probability.reshape([1,count]),1)-(intervals as f64).ln()).neg().reshape([1])
                    }).collect();
                    byte=byte+Tensor::cat(losses,0).mean()*document.weight;
                }
                byte
            };
            let after=burn::backend::autodiff::profile::registration_counts();
            let value=host(loss.clone())[0];let gradients=loss.backward();
            (value,host(start.grad(&gradients).unwrap()),host(end.grad(&gradients).unwrap()),(after.0-before.0,after.1-before.1))
        };
        let old=evaluate(false);let new=evaluate(true);
        // Union arithmetic is unchanged; document sums and repeated-byte adjoints may reassociate.
        assert!((new.0-old.0).abs()<=3e-5+2e-4*old.0.abs());
        for (actual,expected) in new.1.iter().zip(&old.1).chain(new.2.iter().zip(&old.2)) {
            assert!((actual-expected).abs()<=3e-5+2e-4*expected.abs());
        }
        let mut expected=0.0f64;
        let mut expected_start=vec![0.0f64;rows*classes];let mut expected_end=expected_start.clone();
        for document in &documents {
            let mut sum=0.0;
            for representations in &document.byte_mentions {
                let probability=representations.iter().map(|target| {
                    let a=f64::from(raw[target.interval*classes+target.start_byte]);
                    let b=f64::from(raw[target.interval*classes+target.end_byte]*0.75);(a+b).exp()
                }).sum::<f64>();
                let intervals=representations.iter().map(|target|target.interval).collect::<BTreeSet<_>>().len();
                sum+=-(probability/intervals as f64).ln();
                for target in representations {
                    let start=target.interval*classes+target.start_byte;let end=target.interval*classes+target.end_byte;
                    let mass=(f64::from(raw[start])+f64::from(raw[end]*0.75)).exp();
                    let gradient=-f64::from(document.weight)/document.byte_mentions.len() as f64*mass/probability;
                    expected_start[start]+=gradient;expected_end[end]+=gradient;
                }
            }
            expected+=sum/document.byte_mentions.len() as f64*f64::from(document.weight);
        }
        assert!((f64::from(new.0)-expected).abs()<=3e-5+2e-4*expected.abs());
        for (&actual,expected) in new.1.iter().zip(expected_start).chain(new.2.iter().zip(expected_end)) {
            assert!((f64::from(actual)-expected).abs()<=3e-5+2e-4*expected.abs());
        }
        for row in (16..rows).step_by(17) {
            assert_eq!(&new.1[row*classes..(row+1)*classes],&[0.0;5]);
            assert_eq!(&new.2[row*classes..(row+1)*classes],&[0.0;5]);
        }
        eprintln!("mention_byte registration_counts old={:?} new={:?}; documents=8 mentions=192",old.3,new.3);
        if old.3.0>0 {assert!(new.3.0<old.3.0);assert!(new.3.1<old.3.1);}
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn mention_byte_unions_cuda_fused_producers_and_late_readback() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();let classes=65;let rows=3*17;
        let documents=(0..3).map(|document|MentionDocumentTargets {
            row:0,document,weight:if document==1 {0.5}else{1.0},
            positive:(document*17..document*17+16).collect(),negative:Vec::new(),
            byte_mentions:(0..43).map(|mention|(0..[1,2,3,5,17][mention%5]).map(|representation|MentionByteTarget {
                interval:document*17+(mention+representation/2)%16,
                start_byte:representation%13,end_byte:(representation+2)%13,
            }).collect()).collect(),
        }).collect::<Vec<_>>();
        let raw=(0..rows*classes).map(|index|((index*13%97) as f32-48.0)/11.0).collect::<Vec<_>>();
        let outside=boolean((0..rows*classes).map(|index|index%classes>=13).collect(),[rows,classes],&device);
        let unknown=boolean((0..rows*classes).map(|index|index/classes%17==16).collect(),[rows,classes],&device);
        let evaluate=|batched:bool| {
            let leaf=float(raw.clone(),[rows,classes],&device).require_grad();
            let start=log_softmax((leaf.clone()*0.75+0.125).mask_fill(outside.clone(),f32::NEG_INFINITY),1)
                .mask_fill(unknown.clone(),f32::NAN);
            let end=log_softmax((leaf.clone()*0.5-0.25).mask_fill(outside.clone(),f32::NEG_INFINITY),1)
                .mask_fill(unknown.clone(),f32::NAN);
            let output=MentionOutput {spans:(0..rows).map(|index|MentionSpan {row:0,document:index/17,
                token_start:index%17,token_end:index%17+1}).collect(),logits:Tensor::zeros([rows],&device),
                start_byte_log_probs:start.clone(),end_byte_log_probs:end.clone()};
            let loss=if batched {mention_byte_loss(&output,&documents.iter().collect::<Vec<_>>())}else {
                let mut byte=Tensor::zeros([1],&device);
                for document in &documents {
                    let losses=document.byte_mentions.iter().map(|representations| {
                        let count=representations.len();
                        let indices=|is_end|int(representations.iter().map(|target|(target.interval*classes
                            +if is_end {target.end_byte}else{target.start_byte}) as i32).collect(),[count],&device);
                        let probability=start.clone().reshape([rows*classes]).select(0,indices(false))
                            +end.clone().reshape([rows*classes]).select(0,indices(true));
                        let intervals=representations.iter().map(|target|target.interval).collect::<BTreeSet<_>>().len();
                        (log_sum_exp(probability.reshape([1,count]),1)-(intervals as f64).ln()).neg().reshape([1])
                    }).collect();
                    byte=byte+Tensor::cat(losses,0).mean()*document.weight;
                }
                byte
            };
            // The sibling output and backward run before any host read can split a fused trace.
            let sibling=(start.clone().mask_fill(unknown.clone(),0.0).mask_fill(outside.clone(),0.0)*0.125).sum();
            let gradients=loss.clone().backward();
            (host(loss)[0],host(leaf.grad(&gradients).unwrap()),host(sibling)[0])
        };
        let old=evaluate(false);
        for _ in 0..3 {
            let new=evaluate(true);
            assert!(old.0.is_finite()&&new.0.is_finite());
            assert!((new.0-old.0).abs()<=3e-5+2e-4*old.0.abs(),"byte union losses: {} vs {}",new.0,old.0);
            assert!((new.2-old.2).abs()<=3e-5+2e-4*old.2.abs());
            for (index,(&actual,&expected)) in new.1.iter().zip(&old.1).enumerate() {
                assert!(actual.is_finite()&&expected.is_finite(),"byte union gradient {index}: {actual} vs {expected}");
                assert!((actual-expected).abs()<=3e-5+2e-4*expected.abs(),"byte union gradient {index}: {actual} vs {expected}");
                if index/classes%17==16||index%classes>=13 {assert_eq!(actual,0.0);}
            }
        }
    }
}
