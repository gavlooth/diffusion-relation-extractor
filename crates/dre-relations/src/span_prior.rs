//! Imported all-source H2 interval features and endpoint priors, without an
//! entity admission policy. The learned fields preserve `model.mention_head.*`
//! names/shapes. No decoder, top-k, threshold, density policy or byte head lives
//! here. `max_width` bounds prior feature work only: tuple span representations
//! accept arbitrary same-document widths and clamp only the width embedding.
use burn::backend::{Backend, Dispatch, DispatchKindConversion, DispatchTensor, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients,
        ops::{Backward, NodeGuard, Ops, OpsKind}}, tensor::{FloatTensor, IntTensor}};
use burn::module::{Param, ParamId};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, softplus};
use dre_attention::{LocalAttention, LocalAttentionConfig};
use dre_core::{BatchLayout, DocumentLayout, Precision, project};
use dre_encoder::{SwiGluStage, SwiGluStageConfig};
use serde::{Deserialize, Serialize};
#[cfg(test)]
use crate::plan::float;
use crate::plan::int;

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
    #[config(default = "Precision::Fp32")] pub precision: Precision,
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
            start_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            end_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            object_start_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            object_end_prior_strength: Param::from_tensor(Tensor::full([1], 0.1f64.exp_m1().ln(), device)),
            max_width: self.max_width, span_chunk: self.span_chunk, mixed: self.precision==Precision::Bf16Mixed,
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
    mixed: bool,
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
    pub fn set_precision(&mut self, precision: Precision) {
        self.mixed=precision==Precision::Bf16Mixed;
    }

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
        let indices=span_indices(&spans,tokens,&device);
        let inputs=self.scorer_inputs(&cache);
        let setup=SpanScorer{tile:self.span_chunk,mixed:self.mixed};
        let [a,b,c,d,e,f,g,h,i,j,k,l,m]=inputs.map(Tensor::into_dispatch);
        let logits=Tensor::from_dispatch(<Dispatch as SpanScoreOps>::score_spans(
            a,b,c,d,e,f,g,h,i,j,k,l,m,indices.into_dispatch(),setup));
        SpanPriorOutput { spans, logits, cache, max_width: self.max_width }
    }

    fn scorer_inputs(&self,cache:&SpanPriorCache)->[Tensor<2>;SPAN_INPUTS] {
        let [rows,tokens,hidden]=cache.source.dims();
        let bias=|layer:&Linear|layer.bias.as_ref().expect("span projection bias").val().unsqueeze_dim(0);
        let scale=|layer:&LayerNorm|layer.gamma.val().unsqueeze_dim(0);
        let shift=|layer:&LayerNorm|layer.beta.as_ref().expect("span LayerNorm bias").val().unsqueeze_dim(0);
        [cache.source.clone().reshape([rows*tokens,hidden]),cache.prefix.clone(),self.width_embedding.weight.val(),
            self.first.weight.val(),bias(&self.first),scale(&self.first_norm),shift(&self.first_norm),
            self.second.weight.val(),bias(&self.second),scale(&self.second_norm),shift(&self.second_norm),
            self.output.weight.val(),bias(&self.output)]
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
fn span_indices(spans:&[SpanInterval],tokens:usize,device:&Device)->Tensor<2,Int> {
    let columns:[fn(&SpanInterval,usize)->usize;6]=[
        |span,tokens|span.row*tokens+span.token_start,
        |span,tokens|span.row*tokens+span.token_end-1,
        |span,tokens|span.row*(tokens+1)+span.token_start+1,
        |span,tokens|span.row*(tokens+1)+(span.token_end-1).max(span.token_start+1),
        |span,_|(span.token_end-span.token_start).saturating_sub(2).max(1),
        |span,_|span.token_end-span.token_start-1,
    ];
    let values=columns.into_iter().flat_map(|column|spans.iter()
        .map(move |span|i32::try_from(column(span,tokens)).expect("span index fits i32"))).collect();
    int(values,[columns.len(),spans.len()],device)
}

const SPAN_INPUTS:usize=13;
#[derive(Debug,Clone,Copy)]
struct SpanScorer {tile:usize,mixed:bool}

fn score_span_tile(inputs:&[Tensor<2>;SPAN_INPUTS],indices:Tensor<2,Int>,mixed:bool)->Tensor<1>{
    let count=indices.dims()[1];
    let [start,end,lower,upper,widths,width_ids]=std::array::from_fn(|column|
        indices.clone().narrow(0,column,1).reshape([count]));
    let [source,prefix,embedding,w1,b1,g1,n1,w2,b2,g2,n2,w3,b3]=inputs;
    let widths=widths.float().reshape([count,1]);
    let interior = (prefix.clone().select(0, upper) - prefix.clone().select(0, lower)) / widths;
    let features=Tensor::cat(vec![source.clone().select(0,start),source.clone().select(0,end),interior,
        embedding.clone().select(0,width_ids)],1);
    let vector=|value:&Tensor<2>|value.clone().reshape([value.dims()[1]]);
    let project_tile=|value,weight:&Tensor<2>,bias:&Tensor<2>| {
        // These wrappers only lend the existing tensor handles to the shared projection.
        let linear=Linear{weight:Param::initialized(ParamId::from(0u64),weight.clone()),
            bias:Some(Param::initialized(ParamId::from(0u64),vector(bias)))};
        project(&linear,value,mixed)
    };
    let norm=|value,scale:&Tensor<2>,shift:&Tensor<2>|
        burn::tensor::module::layer_norm(gelu(value),vector(scale),Some(vector(shift)),SCORER_NORM_EPSILON);
    let first=norm(project_tile(features,w1,b1),g1,n1);
    let second=norm(project_tile(first,w2,b2),g2,n2);
    project_tile(second,w3,b3).reshape([count])
}

fn span_scores(inputs:&[Tensor<2>;SPAN_INPUTS],indices:&Tensor<2,Int>,setup:SpanScorer)->Tensor<1>{
    let count=indices.dims()[1];
    let logits=(0..count).step_by(setup.tile).map(|start| {
        let len=setup.tile.min(count-start);
        score_span_tile(inputs,indices.clone().narrow(1,start,len),setup.mixed)
    }).collect();
    Tensor::cat(logits,0)
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Autodiff)]
trait SpanScoreOps:Backend {
    #[allow(clippy::too_many_arguments)]
    fn score_spans(a:FloatTensor<Self>,b:FloatTensor<Self>,c:FloatTensor<Self>,d:FloatTensor<Self>,
        e:FloatTensor<Self>,f:FloatTensor<Self>,g:FloatTensor<Self>,h:FloatTensor<Self>,i:FloatTensor<Self>,
        j:FloatTensor<Self>,k:FloatTensor<Self>,l:FloatTensor<Self>,m:FloatTensor<Self>,
        indices:IntTensor<Self>,setup:SpanScorer)->FloatTensor<Self>;
}

macro_rules! span_score_entry {
    (|$inputs:ident,$indices:ident,$setup:ident|$body:expr)=>{
        fn score_spans(a:FloatTensor<Self>,b:FloatTensor<Self>,c:FloatTensor<Self>,d:FloatTensor<Self>,
            e:FloatTensor<Self>,f:FloatTensor<Self>,g:FloatTensor<Self>,h:FloatTensor<Self>,i:FloatTensor<Self>,
            j:FloatTensor<Self>,k:FloatTensor<Self>,l:FloatTensor<Self>,m:FloatTensor<Self>,
            $indices:IntTensor<Self>,$setup:SpanScorer)->FloatTensor<Self>{
            let $inputs=[a,b,c,d,e,f,g,h,i,j,k,l,m];
            $body
        }
    }
}

fn plain_scores<B:Backend>(inputs:[FloatTensor<B>;SPAN_INPUTS],indices:IntTensor<B>,setup:SpanScorer)
    ->FloatTensor<B> where DispatchTensor:DispatchKindConversion<B>{
    let inputs=inputs.map(Tensor::<2>::from_primitive::<B>);
    let indices=Tensor::<2,Int>::from_primitive::<B>(indices);
    span_scores(&inputs,&indices,setup).try_into_primitive::<B>().expect("plain span logits")
}

impl SpanScoreOps for burn::backend::Cube {
    span_score_entry!(|inputs,indices,setup|plain_scores::<Self>(inputs,indices,setup));
}
#[cfg(any(test,feature="cpu-oracle"))]
impl SpanScoreOps for burn::backend::NdArray {
    span_score_entry!(|inputs,indices,setup|plain_scores::<Self>(inputs,indices,setup));
}

#[derive(Debug,Clone)]
struct SpanReplay {
    inputs:[Tensor<2>;SPAN_INPUTS],
    indices:Tensor<2,Int>,
    setup:SpanScorer,
}

#[derive(Debug)]
struct SpanBackward;

impl<B:Backend> Backward<B,SPAN_INPUTS> for SpanBackward where DispatchTensor:DispatchKindConversion<B> {
    type State=SpanReplay;
    fn backward(self,ops:Ops<Self::State,SPAN_INPUTS>,grads:&mut Gradients,_checkpointer:&mut Checkpointer){
        let weights=Tensor::<1>::from_primitive::<B>(grads.consume::<B>(&ops.node));
        let SpanReplay{inputs,indices,setup}=ops.state;
        let count=indices.dims()[1];
        let indices=indices.autodiff();
        let mut sums:[Option<Tensor<2>>;SPAN_INPUTS]=Default::default();
        for start in (0..count).step_by(setup.tile) {
            let len=setup.tile.min(count-start);
            // Fresh leaves keep the tile on its own graph while the outer backward holds its graph lock.
            let leaves=std::array::from_fn(|index|inputs[index].clone().autodiff().detach()
                .set_require_grad(ops.parents[index].is_some()));
            let value=score_span_tile(&leaves,indices.clone().narrow(1,start,len),setup.mixed);
            let incoming=weights.clone().narrow(0,start,len).autodiff();
            let mut tile_grads=(value*incoming).sum().backward();
            for ((sum,leaf),parent) in sums.iter_mut().zip(leaves).zip(&ops.parents) {
                if parent.is_none() {continue;}
                let gradient=leaf.grad_remove(&mut tile_grads).expect("span tile input gradient");
                *sum=Some(match sum.take(){Some(total)=>total+gradient,None=>gradient});
            }
        }
        for (parent,sum) in ops.parents.iter().zip(sums) {
            if let (Some(parent),Some(sum))=(parent,sum) {
                grads.register::<B>(parent.id,sum.try_into_primitive::<B>().expect("plain accumulated span gradient"));
            }
        }
    }
}

fn recorded_scores<B:Backend,C:CheckpointStrategy>(inputs:[FloatTensor<Autodiff<B,C>>;SPAN_INPUTS],
    indices:IntTensor<B>,setup:SpanScorer)->FloatTensor<Autodiff<B,C>> where DispatchTensor:DispatchKindConversion<B>{
    let (values,guards):(Vec<_>,Vec<NodeGuard>)=inputs.into_iter().map(|input|input.into_parts()).unzip();
    let guards:[NodeGuard;SPAN_INPUTS]=guards.try_into().unwrap_or_else(|_|unreachable!("one node per span input"));
    let values:[FloatTensor<B>;SPAN_INPUTS]=values.try_into().unwrap_or_else(|_|unreachable!("one tensor per span input"));
    let inputs=values.map(Tensor::<2>::from_primitive::<B>);
    let indices=Tensor::<2,Int>::from_primitive::<B>(indices);
    let result=span_scores(&inputs,&indices,setup).try_into_primitive::<B>().expect("plain span logits");
    match SpanBackward.prepare::<C>(guards).compute_bound().stateful(){
        OpsKind::Tracked(prep)=>prep.finish(SpanReplay{inputs,indices,setup},result),
        OpsKind::UnTracked(prep)=>prep.finish(result),
    }
}

impl<B:Backend,C:CheckpointStrategy> SpanScoreOps for Autodiff<B,C> where DispatchTensor:DispatchKindConversion<B>{
    span_score_entry!(|inputs,indices,setup|recorded_scores::<B,C>(inputs,indices,setup));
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
    fn wave5b_span_tiles_recompute_exact_forward_and_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        device.seed(205);
        let head=tiny(&device);
        let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![3,2]],6),&device);
        let values=(0..24).map(|i|(i as f32*0.37).sin()).collect::<Vec<_>>();
        let run=|checkpointed| {
            let source=float(values.clone(),[1,6,4],&device).detach().set_require_grad(true);
            let logits=if checkpointed {head.forward(source.clone(),&layout).logits} else {
                let cache=SpanPriorCache::from_source(head.source_features(source.clone(),&layout),&layout);
                let spans=intervals(&layout.host,head.max_width);
                span_scores(&head.scorer_inputs(&cache),&span_indices(&spans,6,&device),SpanScorer{tile:3,mixed:false})
            };
            let logits_data=logits.clone().inner().into_data();
            let grads=logits.square().sum().backward();
            let read=|gradient:Tensor<2>|gradient.into_data().try_to_vec_as::<f32>().unwrap();
            let mut dx=vec![source.grad(&grads).unwrap().into_data().try_to_vec_as::<f32>().unwrap()];
            for weight in [&head.width_embedding.weight,&head.first.weight,&head.second.weight,&head.output.weight]{
                dx.push(read(weight.val().grad(&grads).unwrap()));
            }
            for bias in [head.first.bias.as_ref().unwrap(),&head.first_norm.gamma,head.first_norm.beta.as_ref().unwrap(),
                head.second.bias.as_ref().unwrap(),&head.second_norm.gamma,head.second_norm.beta.as_ref().unwrap(),head.output.bias.as_ref().unwrap()]{
                dx.push(bias.val().grad(&grads).unwrap().into_data().try_to_vec_as::<f32>().unwrap());
            }
            (logits_data,dx)
        };
        let (actual,gradients)=run(true);
        let (expected,oracle)=run(false);
        assert_eq!(actual,expected);
        for (actual,expected) in gradients.iter().flatten().zip(oracle.iter().flatten()) {
            assert!((actual-expected).abs()<4e-5*(1.0+expected.abs()),"{actual} vs {expected}");
        }
    }

    #[test]
    fn wave5b_span_mixed_projection_keeps_logits_and_gradients_finite_cpu() {
        let device=Device::cpu().autodiff();
        device.seed(507);
        let mut head=SpanPriorConfig::new(2).with_source_hidden(64).with_scorer_width(16).with_width_embedding(4)
            .with_heads(1).with_head_dim(64).with_feedforward_hidden(64).with_span_chunk(3).init(&device);
        head.set_precision(Precision::Bf16Mixed);
        let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[4],4),&device);
        let source=float((0..256).map(|i|(i as f32*0.2).cos()).collect(),[1,4,64],&device).detach().set_require_grad(true);
        let logits=head.forward(source.clone(),&layout).logits;
        assert_eq!(logits.dtype(),burn::tensor::DType::F32);
        assert!(logits.clone().inner().into_data().try_to_vec_as::<f32>().unwrap().into_iter().all(f32::is_finite));
        let grads=logits.square().sum().backward();
        assert!(source.grad(&grads).unwrap().into_data().try_to_vec_as::<f32>().unwrap().into_iter().all(f32::is_finite));
        assert!(head.first.weight.val().grad(&grads).unwrap().into_data().try_to_vec_as::<f32>().unwrap().into_iter().all(f32::is_finite));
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
    fn packed_document_bounds_and_poisoned_padding_do_not_leak_into_features() {
        let device = Device::ndarray(); let head = tiny(&device);
        let layout = BatchLayout::new(DocumentLayout::packed(vec![vec![2, 1]], 4), &device);
        let mut data = vec![0.1f32; 16]; data[12..].fill(f32::NAN);
        let output = head.forward(float(data, [1, 4, 4], &device), &layout);
        assert!(output.logits.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value| value.is_finite()));
        assert!(output.spans.iter().all(|span|span.token_end<=2||span.token_start>=2));
        assert!(output.spans.contains(&SpanInterval {row:0,document:1,token_start:2,token_end:3}));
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
            outputs.push(logits.to_data());
            let gradients=logits.square().sum().backward();
            let source_gradient=source.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
            assert!(source_gradient[..first*4].iter().chain(&source_gradient[(first+5)*4..]).all(|&value|value==0.0));
            derivatives.push(vec![source_gradient[first*4..(first+5)*4].to_vec(),
                head.first.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
                head.output.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()]);
        }
        for index in 1..3{
            for (a,b) in outputs[index].try_to_vec_as::<f32>().unwrap().iter()
                .zip(outputs[0].try_to_vec_as::<f32>().unwrap()){
                assert!((a-b).abs()<3e-5*(1.0+b.abs()),"{a} != {b}");
            }
            for (actual,expected) in derivatives[index].iter().zip(&derivatives[0]){
                for (a,b) in actual.iter().zip(expected){assert!((a-b).abs()<5e-5*(1.0+b.abs()),"{a} != {b}");}
            }
        }
    }
}
