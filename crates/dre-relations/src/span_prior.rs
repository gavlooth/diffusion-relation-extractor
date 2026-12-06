//! Imported all-source H2 interval features and endpoint priors, without an
//! entity admission policy. The learned fields preserve `model.mention_head.*`
//! names/shapes. No decoder, top-k, threshold, density policy or byte head lives
//! here. `max_width` bounds prior feature work only: tuple span representations
//! accept arbitrary same-document widths and clamp only the width embedding.
use burn::module::Param;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, softplus};
use dre_attention::{LocalAttention, LocalAttentionConfig};
use dre_core::{BatchLayout, DocumentLayout};
use dre_encoder::{SwiGluStage, SwiGluStageConfig};
use serde::{Deserialize, Serialize};
use crate::plan::{float, int};

/// Fixed epsilon of both imported scorer LayerNorms, shared with GPU replay.
pub(crate) const SCORER_NORM_EPSILON:f64=1e-5;

#[derive(Config, Debug)]
pub struct SpanPriorConfig {
    /// Imported training-chosen local interval width, not triplet admission.
    pub max_width: usize,
    #[config(default = 512)] pub source_hidden: usize,
    #[config(default = 1024)] pub scorer_width: usize,
    #[config(default = 32)] pub width_embedding: usize,
    #[config(default = 8)] pub heads: usize,
    #[config(default = 64)] pub head_dim: usize,
    #[config(default = 1024)] pub feedforward_hidden: usize,
    #[config(default = 4096)] pub span_chunk: usize,
}
impl SpanPriorConfig {
    pub fn init(&self, device: &Device) -> SpanPrior {
        assert!(self.max_width > 0 && self.span_chunk > 0);
        assert!(self.source_hidden > 0 && self.scorer_width > 0 && self.width_embedding > 0);
        assert_eq!(self.source_hidden, self.heads * self.head_dim);
        let h = self.source_hidden;
        SpanPrior {
            attention_norm: RmsNormConfig::new(h).init(device),
            attention: LocalAttentionConfig::new().with_d(h).with_heads(self.heads).with_head_dim(self.head_dim).init(device),
            feedforward_norm: RmsNormConfig::new(h).init(device),
            feedforward: SwiGluStageConfig::new().with_d_model(h).with_d_ff(self.feedforward_hidden).init(device),
            width_embedding: EmbeddingConfig::new(self.max_width, self.width_embedding).init(device),
            first: LinearConfig::new(3 * h + self.width_embedding, self.scorer_width).init(device),
            first_norm: LayerNormConfig::new(self.scorer_width).with_epsilon(SCORER_NORM_EPSILON).init(device),
            second: LinearConfig::new(self.scorer_width, self.scorer_width).init(device),
            second_norm: LayerNormConfig::new(self.scorer_width).with_epsilon(SCORER_NORM_EPSILON).init(device),
            output: LinearConfig::new(self.scorer_width, 1).init(device),
            // This exact imported tensor is now the H-dimensional tuple-span
            // representation, not a retained dormant byte decoder.
            span_to_byte: LinearConfig::new(self.scorer_width, h).init(device),
            start_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            end_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            object_start_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            object_end_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            max_width: self.max_width, span_chunk: self.span_chunk,
        }
    }
}
#[derive(Module, Debug)]
pub struct SpanPrior {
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
    /// Original named scalars remain actual subject parameters, preserving
    /// their imported IDs, Adam moments and local clocks.
    pub start_prior_strength: Param<Tensor<1>>,
    pub end_prior_strength: Param<Tensor<1>>,
    /// Independent object-role scalars get exact source-derived values during
    /// import, but fresh IDs and optimizer state.
    pub object_start_prior_strength: Param<Tensor<1>>,
    pub object_end_prior_strength: Param<Tensor<1>>,
    max_width: usize,
    span_chunk: usize,
}

/// Physical half-open token coordinates. Raw in-token offsets are kept by the
/// triplet and its byte head; these source features do not replace grounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpanInterval {
    pub row: usize,
    pub document: usize,
    pub token_start: usize,
    pub token_end: usize,
}
#[derive(Debug, Clone)]
pub struct SpanPriorCache {
    /// Once-transformed H2 features; original source encoder features stay intact.
    pub source: Tensor<3>,
    prefix: Tensor<2>,
    document_ranges: Vec<Vec<(usize, usize)>>,
}
impl SpanPriorCache {
    /// Rebuild only interval-prefix metadata from an ALREADY transformed H2
    /// source (including detached gradient leaves); never run H2 a second time.
    pub fn from_source(source: Tensor<3>, layout: &BatchLayout) -> Self {
        assert_eq!([source.dims()[0], source.dims()[1]], [layout.host.batch(), layout.host.tokens()]);
        let prefix = document_prefix(source.clone(), &layout.host);
        Self { source, prefix, document_ranges: document_ranges(&layout.host) }
    }
}
#[derive(Debug, Clone)]
pub struct SpanPriorOutput {
    pub spans: Vec<SpanInterval>,
    pub logits: Tensor<1>,
    pub cache: SpanPriorCache,
    pub max_width: usize,
}

// Simplification R02 (operational limit): interval features enumerate at most `max_width` tokens; this truncates the auxiliary prior's candidate intervals only, not the circuit's legal endpoint draws or tuple spans.
fn intervals(layout: &DocumentLayout, max_width: usize) -> Vec<SpanInterval> {
    let mut spans = Vec::new();
    for (row, documents) in layout.documents_per_row().iter().enumerate() {
        let mut first = 0;
        for (document, &length) in documents.iter().enumerate() {
            let last = first + length;
            for token_start in first..last {
                for token_end in token_start + 1..=last.min(token_start.saturating_add(max_width)) {
                    spans.push(SpanInterval { row, document, token_start, token_end });
                }
            }
            first = last;
        }
    }
    spans
}
fn document_ranges(layout: &DocumentLayout) -> Vec<Vec<(usize, usize)>> {
    layout.documents_per_row().iter().map(|documents| {
        let mut first = 0;
        documents.iter().map(|&length| { let start = first; first += length; (start, first) }).collect()
    }).collect()
}

impl SpanPrior {
    /// Endpoint order is SS, SE, OS, OE. Raw source priors remain start/end;
    /// weighting is independent for every endpoint in the current model.
    pub fn endpoint_prior_strengths(&self) -> [Tensor<1>; 4] {
        [
            softplus(self.start_prior_strength.val(), 1.0),
            softplus(self.end_prior_strength.val(), 1.0),
            softplus(self.object_start_prior_strength.val(), 1.0),
            softplus(self.object_end_prior_strength.val(), 1.0),
        ]
    }
    /// Exactly the imported pre-norm attention/feedforward residual calculation.
    /// Select padding out before arithmetic, including poisoned padding inputs.
    pub fn source_features(&self, source: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        assert_eq!([source.dims()[0], source.dims()[1]], [layout.host.batch(), layout.host.tokens()]);
        let missing = layout.valid.clone().equal_elem(0.0);
        let source = source.mask_fill(missing.clone(), 0.0);
        let attended = self.attention.forward(self.attention_norm.forward(source.clone()), layout);
        let source = (source + attended).mask_fill(missing.clone(), 0.0);
        let update = self.feedforward.forward(self.feedforward_norm.forward(source.clone()), layout);
        (source + update).mask_fill(missing, 0.0)
    }
    /// Compute all local interval logits and cache H2 features once. Unlike the
    /// old output, this does not compute byte distributions or decode entities.
    pub fn forward(&self, h_final: Tensor<3>, layout: &BatchLayout) -> SpanPriorOutput {
        let [rows, tokens, hidden] = h_final.dims(); let device = h_final.device();
        assert_eq!([rows, tokens], [layout.host.batch(), layout.host.tokens()]);
        let spans = intervals(&layout.host, self.max_width);
        if spans.is_empty() {
            return SpanPriorOutput { spans, logits: Tensor::zeros([0], &device), cache: SpanPriorCache {
                source: Tensor::zeros([rows, tokens, hidden], &device),
                prefix: Tensor::zeros([rows * (tokens + 1), hidden], &device), document_ranges: document_ranges(&layout.host),
            }, max_width: self.max_width };
        }
        let source = self.source_features(h_final, layout);
        let cache = SpanPriorCache::from_source(source, layout);
        let mut logits = Vec::with_capacity(spans.len().div_ceil(self.span_chunk));
        for tile in spans.chunks(self.span_chunk) {
            logits.push(self.output.forward(self.scored_features(&cache, tile)).reshape([tile.len()]));
        }
        SpanPriorOutput { spans, logits: Tensor::cat(logits, 0), cache, max_width: self.max_width }
    }
    /// Arbitrary valid tuple spans use the SAME imported source/width/scorer
    /// encoder. A span wider than training W remains legal; only its feature
    /// embedding uses the final width bucket. No admission or truncation occurs.
    pub fn span_representations(&self, cache: &SpanPriorCache, spans: &[SpanInterval]) -> Result<Tensor<2>, String> {
        let hidden = cache.source.dims()[2]; let device = cache.source.device();
        for span in spans {
            let &(first, last) = cache.document_ranges.get(span.row).and_then(|row| row.get(span.document))
                .ok_or("span representation references an absent document")?;
            if span.token_start < first || span.token_end > last || span.token_start >= span.token_end {
                return Err("tuple span crosses source/document bounds or is empty".into());
            }
        }
        if spans.is_empty() { return Ok(Tensor::zeros([0, hidden], &device)); }
        let mut output = Vec::with_capacity(spans.len().div_ceil(self.span_chunk));
        for tile in spans.chunks(self.span_chunk) { output.push(self.span_to_byte.forward(self.scored_features(cache, tile))); }
        Ok(Tensor::cat(output, 0))
    }
    fn scored_features(&self, cache: &SpanPriorCache, spans: &[SpanInterval]) -> Tensor<2> {
        let [rows, tokens, hidden] = cache.source.dims(); let count = spans.len(); let device = cache.source.device();
        let features = span_features(cache.source.clone().reshape([rows * tokens, hidden]), cache.prefix.clone(), tokens, spans);
        let widths = int(spans.iter().map(|span| ((span.token_end - span.token_start - 1).min(self.max_width - 1)) as i32).collect(), [count, 1], &device);
        let width = self.width_embedding.forward(widths).reshape([count, self.width_embedding.weight.val().dims()[1]]);
        let features = Tensor::cat(vec![features, width], 1);
        let first = self.first_norm.forward(gelu(self.first.forward(features)));
        self.second_norm.forward(gelu(self.second.forward(first)))
    }
}

/// Prefix sums restart for every packed document, preserving the original math
/// and preventing another document's large values from affecting cancellation.
fn document_prefix(source: Tensor<3>, layout: &DocumentLayout) -> Tensor<2> {
    let [rows, tokens, hidden] = source.dims(); let device = source.device();
    let mut result = Vec::with_capacity(rows);
    for (row, documents) in layout.documents_per_row().iter().enumerate() {
        let mut pieces = vec![Tensor::zeros([1, 1, hidden], &device)]; let mut first = 0;
        for &length in documents {
            pieces.push(source.clone().slice([row..row + 1, first..first + length]).cumsum(1)); first += length;
        }
        if first < tokens { pieces.push(Tensor::zeros([1, tokens - first, hidden], &device)); }
        result.push(Tensor::cat(pieces, 1));
    }
    Tensor::cat(result, 0).reshape([rows * (tokens + 1), hidden])
}
fn span_features(source: Tensor<2>, prefix: Tensor<2>, tokens: usize, spans: &[SpanInterval]) -> Tensor<2> {
    let count = spans.len(); let device = source.device();
    let indices = |values: Vec<i32>| int(values, [count], &device);
    let start = indices(spans.iter().map(|span| (span.row * tokens + span.token_start) as i32).collect());
    let end = indices(spans.iter().map(|span| (span.row * tokens + span.token_end - 1) as i32).collect());
    let lower = indices(spans.iter().map(|span| (span.row * (tokens + 1) + span.token_start + 1) as i32).collect());
    let upper = indices(spans.iter().map(|span| (span.row * (tokens + 1) + (span.token_end - 1).max(span.token_start + 1)) as i32).collect());
    let widths = float(spans.iter().map(|span| (span.token_end - span.token_start).saturating_sub(2).max(1) as f32).collect(), [count, 1], &device);
    let interior = (prefix.clone().select(0, upper) - prefix.select(0, lower)) / widths;
    Tensor::cat(vec![source.clone().select(0, start), source.select(0, end), interior], 1)
}
impl SpanPriorOutput {
    /// Banded interval scores `[B, T, max_width]` preserving exact `(start, end)` pairing
    /// (entry `[b, s, w]` is the SpanPrior logit for inclusive span `[s, s + w]`, `0.0` outside
    /// scored intervals; replaces R03 unary-only reduction).
    pub fn banded_scores(&self, layout: &BatchLayout) -> Tensor<3> {
        let (rows, tokens, width) = (layout.host.batch(), layout.host.tokens(), self.max_width);
        let device = self.logits.device();
        if self.spans.is_empty() || width == 0 {
            return Tensor::zeros([rows, tokens, width], &device);
        }
        let indices = int(self.spans.iter().map(|span| {
            ((span.row * tokens + span.token_start) * width + (span.token_end - span.token_start - 1)) as i32
        }).collect(), [self.spans.len()], &device);
        Tensor::<1>::zeros([rows * tokens * width], &device)
            .select_assign(0, indices, self.logits.clone(), burn::tensor::IndexingUpdateOp::Assign)
            .reshape([rows, tokens, width])
    }
    /// Stable endpoint log-mean-exp over every scored interval in the source band.
    /// NONE and padding remain zero, with no threshold or top-k operation.
    pub fn token_priors(&self, layout: &BatchLayout) -> [Tensor<2>; 2] {
        let (rows, tokens) = (layout.host.batch(), layout.host.tokens()); let device = self.logits.device();
        if self.spans.is_empty() { return std::array::from_fn(|_| Tensor::zeros([rows, tokens + 1], &device)); }
        let width=self.max_width.min(tokens);
        let band=self.banded_scores(layout);
        let [starts,ends]=std::array::from_fn(|end| {
            let mut lengths=vec![0;rows*tokens];
            for (row,documents) in self.cache.document_ranges.iter().enumerate() {
                for &(first,last) in documents {
                    for token in first..last {
                        let count=if end==0 {last-token}else{token-first+1};
                        lengths[row*tokens+token]=count.min(width) as i32;
                    }
                }
            }
            int(lengths,[rows,tokens,1],&device)
        });
        let index_options=(&device,starts.dtype());
        let offsets=Tensor::<1,Int>::arange(0..width as i64,index_options).reshape([1,1,width]);
        let valid_starts=offsets.clone().expand([rows,tokens,width]).lower(starts.clone().expand([rows,tokens,width]));
        // Intervals ending at a token were enumerated in ascending start order.
        let from_end=ends.clone()-1-offsets.clone();
        let valid_ends=from_end.clone().greater_equal_elem(0);
        let indices=Tensor::<1,Int>::arange(0..(rows*tokens) as i64,index_options).reshape([rows,tokens,1])*self.max_width as i64;
        let end_indices=(indices-from_end.clone().clamp_min(0)*(self.max_width-1) as i64).clamp_min(0);
        let ending=band.clone().reshape([rows*tokens*self.max_width])
            .select(0,end_indices.reshape([rows*tokens*width])).reshape([rows,tokens,width]);
        let starting=band.slice([0..rows,0..tokens,0..width]);
        let reduce=|scores:Tensor<3>,valid:Tensor<3,Bool>,counts:Tensor<3,Int>| {
            let event=scores.mask_fill(valid.bool_not(),f32::NEG_INFINITY);
            let log_mean=crate::chain_kernels::log_sum_dim(event,2)-counts.clone().clamp_min(1).float().log();
            let log_mean=log_mean.mask_fill(counts.equal_elem(0),0.0).reshape([rows,tokens]);
            Tensor::cat(vec![log_mean,Tensor::zeros([rows,1],&device)],1)
        };
        [reduce(starting,valid_starts,starts),reduce(ending,valid_ends,ends)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tiny(device: &Device) -> SpanPrior {
        SpanPriorConfig::new(2).with_source_hidden(4).with_scorer_width(8).with_width_embedding(3)
            .with_heads(1).with_head_dim(4).with_feedforward_hidden(8).with_span_chunk(3).init(device)
    }

    #[test]
    fn endpoint_strengths_start_compatible_but_have_four_independent_gradients() {
        let device = Device::ndarray().autodiff(); let head = tiny(&device);
        let strengths = head.endpoint_prior_strengths();
        for value in &strengths {
            assert!((value.clone().inner().into_scalar::<f32>() - 0.1).abs() < 1e-6);
        }
        assert_ne!(head.start_prior_strength.id, head.object_start_prior_strength.id);
        assert_ne!(head.end_prior_strength.id, head.object_end_prior_strength.id);
        let coefficients = [2.0, 3.0, 5.0, 7.0];
        let loss = strengths[0].clone() * coefficients[0] + strengths[1].clone() * coefficients[1]
            + strengths[2].clone() * coefficients[2] + strengths[3].clone() * coefficients[3];
        let gradients = loss.backward();
        let parameters = [&head.start_prior_strength, &head.end_prior_strength,
            &head.object_start_prior_strength, &head.object_end_prior_strength];
        let derivative = 1.0 - (-0.1f64).exp();
        for (parameter, coefficient) in parameters.into_iter().zip(coefficients) {
            let actual = parameter.val().grad(&gradients).expect("independent endpoint gradient").into_scalar::<f32>();
            assert!((f64::from(actual) - coefficient * derivative).abs() < 1e-6);
        }
    }
    #[test]
    fn all_interval_endpoint_priors_match_fp64_log_mean_exp_and_keep_none_padding_zero() {
        let device = Device::ndarray(); let head = tiny(&device);
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 1]], 4), &device);
        let mut output = head.forward(float((0..16).map(|value| value as f32 * 0.01).collect(), [1, 4, 4], &device), &layout);
        let scores: Vec<f32> = (0..output.spans.len()).map(|index| index as f32 - 1.5).collect();
        output.logits = float(scores.clone(), [scores.len()], &device);
        let priors = output.token_priors(&layout);
        for endpoint in 0..2 {
            let actual = priors[endpoint].to_data().try_to_vec_as::<f32>().unwrap();
            for token in 0..5 {
                let group: Vec<_> = output.spans.iter().enumerate().filter_map(|(index, span)|
                    ((if endpoint == 0 { span.token_start } else { span.token_end - 1 }) == token).then_some(f64::from(scores[index]))).collect();
                let expected = if group.is_empty() { 0.0 } else {
                    let maximum = group.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    maximum + (group.iter().map(|score| (score - maximum).exp()).sum::<f64>() / group.len() as f64).ln()
                };
                assert!((f64::from(actual[token]) - expected).abs() < 1e-6);
            }
            assert_eq!(actual[3], 0.0); assert_eq!(actual[4], 0.0);
        }
    }
    #[test]
    fn arbitrary_tuple_spans_are_not_limited_by_prior_width_and_remain_attached() {
        let device = Device::ndarray().autodiff(); let head = tiny(&device);
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[5], 5), &device);
        let source = float((0..20).map(|value| (value as f32 * 0.17).sin()).collect(), [1, 5, 4], &device).require_grad();
        let output = head.forward(source.clone(), &layout);
        assert!(output.spans.iter().all(|span| span.token_end - span.token_start <= 2));
        let representation = head.span_representations(&output.cache, &[SpanInterval { row: 0, document: 0, token_start: 0, token_end: 5 }]).unwrap();
        assert_eq!(representation.dims(), [1, 4]);
        let gradients = representation.square().sum().backward();
        let source_gradient = source.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        let projection_gradient = head.span_to_byte.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        for gradient in [source_gradient, projection_gradient] {
            assert!(gradient.iter().any(|value| value.is_finite() && value.abs() > 1e-8));
        }
        assert!(head.span_representations(&output.cache, &[SpanInterval { row: 0, document: 1, token_start: 0, token_end: 1 }]).is_err());
    }
    #[test]
    fn packed_document_bounds_and_poisoned_padding_do_not_leak_into_features() {
        let device = Device::ndarray(); let head = tiny(&device);
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 1]], 4), &device);
        let mut data = vec![0.1f32; 16]; data[12..].fill(f32::NAN);
        let output = head.forward(float(data, [1, 4, 4], &device), &layout);
        assert!(output.logits.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value| value.is_finite()));
        assert!(head.span_representations(&output.cache, &[SpanInterval { row: 0, document: 0, token_start: 1, token_end: 3 }]).is_err());
        assert!(head.span_representations(&output.cache, &[SpanInterval { row: 0, document: 1, token_start: 2, token_end: 3 }]).is_ok());
    }

    #[test]
    fn document_span_values_and_gradients_ignore_padding_and_preceding_documents_cpu() {
        let device=Device::ndarray().autodiff();device.seed(927);let head=tiny(&device);
        let mut outputs=Vec::new();let mut derivatives=Vec::new();
        for (tokens,first) in [(5,0),(256,0),(256,3)]{
            let document=usize::from(first>0);
            let lengths=if first==0{vec![5]}else{vec![first,5]};
            let layout=BatchLayout::new(DocumentLayout::packed(vec![lengths],tokens),&device);
            let mut data=vec![0.0;tokens*4];data[..first*4].fill(1000.0);
            for index in 0..20{data[first*4+index]=(index as f32*0.17).sin();}
            let source=float(data,[1,tokens,4],&device).require_grad();
            let output=head.forward(source.clone(),&layout);
            let indices=output.spans.iter().enumerate().filter_map(|(index,span)|(span.document==document).then_some(index as i32)).collect::<Vec<_>>();
            let count=indices.len();let logits=output.logits.select(0,int(indices,[count],&device));
            let span=head.span_representations(&output.cache,&[SpanInterval{row:0,document,token_start:first,token_end:first+5}]).unwrap();
            outputs.push((logits.to_data(),span.to_data()));
            let gradients=(logits.square().sum()+span.square().sum()).backward();
            let source_gradient=source.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
            assert!(source_gradient[..first*4].iter().chain(&source_gradient[(first+5)*4..]).all(|&value|value==0.0));
            derivatives.push(vec![source_gradient[first*4..(first+5)*4].to_vec(),
                head.first.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
                head.span_to_byte.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()]);
        }
        for index in 1..3{
            for (actual,expected) in [(&outputs[index].0,&outputs[0].0),(&outputs[index].1,&outputs[0].1)]{
                for (a,b) in actual.try_to_vec_as::<f32>().unwrap().iter().zip(expected.try_to_vec_as::<f32>().unwrap()){
                    assert!((a-b).abs()<3e-5*(1.0+b.abs()),"{a} != {b}");
                }
            }
            for (actual,expected) in derivatives[index].iter().zip(&derivatives[0]){
                for (a,b) in actual.iter().zip(expected){assert!((a-b).abs()<5e-5*(1.0+b.abs()),"{a} != {b}");}
            }
        }
    }
}
