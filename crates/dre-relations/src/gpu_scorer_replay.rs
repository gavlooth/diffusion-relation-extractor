//! Exact source/endpoint/role projections are native-autodiff caches shared by
//! the entire union. Tuple tiles replay only the remaining scalar/MLP work and
//! scatter into the SAME cached projections before their shared native backward.
use super::*;
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::{Fusion,FusionBackend},tensor::{FloatTensor,IntTensor,BoolTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::prelude::Shape;
use burn::tensor::{Slice,IndexingUpdateOp,IntDType};
#[path="gpu_endpoint_cache.rs"]
mod endpoint_cache;

/// Exact recomputation tile budget inside one union-wide autodiff primitive.
/// Source/SP2 work and its native backward are shared across every tuple tile.
pub(crate) const MAX_REPLAY_ROWS:usize=8192;
const TUPLE_W:usize=0;const TUPLE_B:usize=1;const HIDDEN_W:usize=2;const HIDDEN_B:usize=3;const SCORE_W:usize=4;const SCORE_B:usize=5;
const WEIGHTS:usize=6;
type F<B>=FloatTensor<B>;type I<B>=IntTensor<B>;type Mask<B>=BoolTensor<B>;
#[derive(Clone,Copy,Debug)]
struct Config{h:usize,wide:usize,no_relation:usize}
#[derive(Clone,Debug)]
struct Layout{shape:[[usize;2];WEIGHTS],offset:[usize;WEIGHTS+1]}
impl Layout{
    fn new(c:Config)->Self{
        let shape=[[9,c.wide],[1,c.wide],[c.wide,c.h],[1,c.h],[c.h,1],[1,1]];
        let mut offset=[0;WEIGHTS+1];for i in 0..WEIGHTS{offset[i+1]=offset[i]+shape[i][0]*shape[i][1];}
        Self{shape,offset}
    }
    fn len(&self)->usize{self.offset[WEIGHTS]}
    fn get<B:Backend>(&self,bank:&F<B>,which:usize)->F<B>{
        B::float_reshape(B::float_slice(bank.clone(),&[Slice::new(self.offset[which] as isize,Some(self.offset[which+1] as isize),1)]),Shape::new(self.shape[which]))
    }
}
fn reshape<B:Backend>(x:F<B>,shape:impl Into<Shape>)->F<B>{B::float_reshape(x,shape.into())}
fn zeros<B:Backend>(like:&F<B>,shape:impl Into<Shape>)->F<B>{B::float_zeros(shape.into(),&like.device(),like.dtype().into())}
fn slice2<B:Backend>(x:F<B>,rows:std::ops::Range<usize>,columns:std::ops::Range<usize>)->F<B>{
    B::float_slice(x,&[Slice::new(rows.start as isize,Some(rows.end as isize),1),Slice::new(columns.start as isize,Some(columns.end as isize),1)])
}
fn address<B:Backend>(x:&I<B>,field:usize)->I<B>{
    let n=x.shape()[0];B::int_reshape(B::int_slice(x.clone(),&[Slice::new(0,Some(n as isize),1),Slice::new(field as isize,Some(field as isize+1),1)]),Shape::new([n]))
}
fn gather<B:Backend>(x:&F<B>,indices:I<B>)->F<B>{B::float_select(x.clone(),0,indices)}
fn scatter<B:Backend>(target:F<B>,indices:I<B>,values:F<B>)->F<B>{B::float_select_assign(target,0,indices,values,IndexingUpdateOp::Add)}
fn mask<B:Backend>(x:F<B>,missing:Mask<B>)->F<B>{B::float_mask_fill(x,missing,0.0.into())}
fn affine<B:Backend>(x:F<B>,w:F<B>,b:F<B>)->F<B>{B::float_add(B::float_matmul(x,w),b)}
fn silu_forward<B:Backend>(x:F<B>)->F<B>{B::float_mul(x.clone(),B::sigmoid(x))}
fn silu_vjp<B:Backend>(x:F<B>,gradient:F<B>)->F<B>{
    let sigmoid=B::sigmoid(x.clone());
    B::float_add(B::float_mul(gradient.clone(),sigmoid.clone()),B::sigmoid_backward(sigmoid,B::float_mul(gradient,x)))
}
fn affine_vjp<B:Backend>(x:F<B>,w:F<B>,gradient:F<B>)->(F<B>,F<B>,F<B>){
    let dw=B::float_matmul(B::float_transpose(x),gradient.clone());let db=B::float_sum_dim(gradient.clone(),0);
    (B::float_matmul(gradient,B::float_transpose(w)),dw,db)
}
#[derive(Clone,Debug)]
struct Inputs<B:Backend>{spans:F<B>,slots:F<B>,documents:F<B>,relations:F<B>,weights:F<B>,pairs:F<B>,geometry:F<B>,logp:F<B>,
    addresses:I<B>,span_ids:I<B>,pair_ids:I<B>,valid:Mask<B>,config:Config}
#[derive(Debug)]
struct Replay<B:Backend>{tuple:F<B>,wide:F<B>,hidden:F<B>,feature:F<B>,positive_missing:Mask<B>,invalid:Mask<B>,relation:I<B>}
fn replay<B:Backend>(inputs:&Inputs<B>)->Replay<B>{
    let c=inputs.config;let n=inputs.addresses.shape()[0];let layout=Layout::new(c);let bt=inputs.valid.dtype().into();
    let invalid=B::bool_reshape(B::bool_not(inputs.valid.clone()),Shape::new([n,1]));
    let relation=B::int_mask_fill(address::<B>(&inputs.addresses,3),B::bool_not(inputs.valid.clone()),(c.no_relation as i64).into());
    let positive=B::bool_and(inputs.valid.clone(),B::int_not_equal_elem(relation.clone(),(c.no_relation as i64).into(),bt));
    let positive_missing=B::bool_reshape(B::bool_not(positive),Shape::new([n,1]));
    let weight=layout.get::<B>(&inputs.weights,TUPLE_W);
    let w=|range:std::ops::Range<usize>|slice2::<B>(weight.clone(),range,0..c.wide);
    let mut tuple=B::float_add(gather::<B>(&inputs.spans,address::<B>(&inputs.span_ids,0)),gather::<B>(&inputs.spans,address::<B>(&inputs.span_ids,1)));
    tuple=B::float_add(tuple,gather::<B>(&inputs.relations,relation.clone()));
    tuple=B::float_add(tuple,gather::<B>(&inputs.slots,address::<B>(&inputs.addresses,1)));
    tuple=B::float_add(tuple,gather::<B>(&inputs.documents,address::<B>(&inputs.addresses,2)));
    tuple=B::float_add(tuple,B::float_matmul(mask::<B>(inputs.geometry.clone(),positive_missing.clone()),w(0..8)));
    tuple=B::float_add(tuple,B::float_matmul(mask::<B>(reshape::<B>(inputs.logp.clone(),[n,1]),invalid.clone()),w(8..9)));
    tuple=B::float_add(tuple,layout.get::<B>(&inputs.weights,TUPLE_B));
    tuple=B::float_add(tuple,gather::<B>(&inputs.pairs,inputs.pair_ids.clone()));
    let tuple=mask::<B>(tuple,invalid.clone());let wide=silu_forward::<B>(tuple.clone());
    let hidden=affine::<B>(wide.clone(),layout.get::<B>(&inputs.weights,HIDDEN_W),layout.get::<B>(&inputs.weights,HIDDEN_B));
    let feature=silu_forward::<B>(hidden.clone());
    Replay{tuple,wide,hidden,feature,positive_missing,invalid,relation}
}
fn forward_tile<B:Backend>(inputs:&Inputs<B>)->F<B>{
    let n=inputs.addresses.shape()[0];let out=replay::<B>(inputs);let layout=Layout::new(inputs.config);
    let score=B::float_mask_fill(affine::<B>(out.feature,layout.get::<B>(&inputs.weights,SCORE_W),layout.get::<B>(&inputs.weights,SCORE_B)),out.invalid,f32::NEG_INFINITY.into());
    reshape::<B>(score,[n])
}
fn backward_tile<B:Backend>(inputs:Inputs<B>,gradient:F<B>,accumulated:Option<[F<B>;6]>)->[F<B>;6]{
    let [span_gradient,slot_gradient,document_gradient,relation_gradient,weight_gradient,pair_gradient]=
        accumulated.map(|values|values.map(Some)).unwrap_or_else(||std::array::from_fn(|_|None));
    let c=inputs.config;let n=inputs.addresses.shape()[0];let layout=Layout::new(c);let tape=replay::<B>(&inputs);
    let mut dw:[Option<F<B>>;WEIGHTS]=std::array::from_fn(|_|None);
    let gradient=mask::<B>(reshape::<B>(gradient,[n,1]),tape.invalid.clone());
    let (df,dsw,dsb)=affine_vjp::<B>(tape.feature,layout.get::<B>(&inputs.weights,SCORE_W),gradient);dw[SCORE_W]=Some(dsw);dw[SCORE_B]=Some(dsb);
    let dh=mask::<B>(silu_vjp::<B>(tape.hidden,df),tape.invalid.clone());
    let (dwide,dhw,dhb)=affine_vjp::<B>(tape.wide,layout.get::<B>(&inputs.weights,HIDDEN_W),dh);dw[HIDDEN_W]=Some(dhw);dw[HIDDEN_B]=Some(dhb);
    let dz=mask::<B>(silu_vjp::<B>(tape.tuple,dwide),tape.invalid);dw[TUPLE_B]=Some(B::float_sum_dim(dz.clone(),0));
    let slot=scatter::<B>(slot_gradient.unwrap_or_else(||zeros::<B>(&inputs.slots,inputs.slots.shape())),address::<B>(&inputs.addresses,1),dz.clone());
    let document=scatter::<B>(document_gradient.unwrap_or_else(||zeros::<B>(&inputs.documents,inputs.documents.shape())),address::<B>(&inputs.addresses,2),dz.clone());
    let relation=scatter::<B>(relation_gradient.unwrap_or_else(||zeros::<B>(&inputs.relations,inputs.relations.shape())),tape.relation,dz.clone());
    let pairs=scatter::<B>(pair_gradient.unwrap_or_else(||zeros::<B>(&inputs.pairs,inputs.pairs.shape())),inputs.pair_ids.clone(),mask::<B>(dz.clone(),tape.positive_missing.clone()));
    let spans=scatter::<B>(scatter::<B>(span_gradient.unwrap_or_else(||zeros::<B>(&inputs.spans,inputs.spans.shape())),
        address::<B>(&inputs.span_ids,0),mask::<B>(dz.clone(),tape.positive_missing.clone())),
        address::<B>(&inputs.span_ids,1),mask::<B>(dz.clone(),tape.positive_missing.clone()));
    let dgeometry=B::float_matmul(B::float_transpose(mask::<B>(inputs.geometry,tape.positive_missing)),dz.clone());
    let dlogp=B::float_matmul(B::float_transpose(mask::<B>(reshape::<B>(inputs.logp,[n,1]),B::bool_reshape(B::bool_not(inputs.valid),Shape::new([n,1])))),dz);
    dw[TUPLE_W]=Some(B::float_cat(vec![dgeometry,dlogp],0));
    let pieces=dw.into_iter().enumerate().map(|(i,value)|reshape::<B>(value.expect("scorer parameter gradient"),[layout.offset[i+1]-layout.offset[i]])).collect();
    let weights=B::float_cat(pieces,0);
    let weights=match weight_gradient{Some(previous)=>B::float_add(previous,weights),None=>weights};
    [spans,slot,document,relation,weights,pairs]
}

fn record_rows<B:Backend>(inputs:&Inputs<B>,range:std::ops::Range<usize>)->Inputs<B>{
    let slice=||Slice::new(range.start as isize,Some(range.end as isize),1);
    Inputs{
        spans:inputs.spans.clone(),slots:inputs.slots.clone(),documents:inputs.documents.clone(),
        relations:inputs.relations.clone(),weights:inputs.weights.clone(),pairs:inputs.pairs.clone(),
        geometry:slice2::<B>(inputs.geometry.clone(),range.clone(),0..8),
        logp:B::float_slice(inputs.logp.clone(),&[slice()]),
        addresses:B::int_slice(inputs.addresses.clone(),&[slice(),Slice::new(0,Some(8),1)]),
        span_ids:B::int_slice(inputs.span_ids.clone(),&[slice(),Slice::new(0,Some(2),1)]),
        pair_ids:B::int_slice(inputs.pair_ids.clone(),&[slice()]),
        valid:B::bool_slice(inputs.valid.clone(),&[slice()]),config:inputs.config,
    }
}
fn forward<B:Backend>(inputs:&Inputs<B>)->F<B>{
    let n=inputs.addresses.shape()[0];
    if n<=MAX_REPLAY_ROWS{return forward_tile::<B>(inputs);}
    let scores=(0..n).step_by(MAX_REPLAY_ROWS).map(|first|
        forward_tile::<B>(&record_rows::<B>(inputs,first..(first+MAX_REPLAY_ROWS).min(n)))).collect();
    B::float_cat(scores,0)
}
fn backward<B:Backend>(inputs:Inputs<B>,gradient:F<B>)->[F<B>;6]{
    let n=inputs.addresses.shape()[0];
    if n<=MAX_REPLAY_ROWS{return backward_tile::<B>(inputs,gradient,None);}
    let mut accumulated:Option<[F<B>;6]>=None;
    for first in (0..n).step_by(MAX_REPLAY_ROWS){
        let end=(first+MAX_REPLAY_ROWS).min(n);
        let rows=record_rows::<B>(&inputs,first..end);
        accumulated=Some(backward_tile::<B>(rows,B::float_slice(gradient.clone(),
            &[Slice::new(first as isize,Some(end as isize),1)]),accumulated));
    }
    accumulated.expect("nonempty scorer union")
}
#[backend_extension(Cube,Autodiff)]
trait ScorerReplayOps:Backend{
    fn scorer_replay(spans:FloatTensor<Self>,slots:FloatTensor<Self>,documents:FloatTensor<Self>,relations:FloatTensor<Self>,weights:FloatTensor<Self>,pairs:FloatTensor<Self>,
        geometry:FloatTensor<Self>,logp:FloatTensor<Self>,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize,h:usize)->FloatTensor<Self>;
}
impl ScorerReplayOps for CubeBackend{
    fn scorer_replay(spans:CubeTensor,slots:CubeTensor,documents:CubeTensor,relations:CubeTensor,weights:CubeTensor,pairs:CubeTensor,
        geometry:CubeTensor,logp:CubeTensor,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize,h:usize)->CubeTensor{
        let config=Config{h,wide:slots.shape()[1],no_relation:nr};forward::<Self>(&Inputs{spans,slots,documents,relations,weights,pairs,geometry,logp,addresses,span_ids,pair_ids,valid,config})
    }
}
impl<B:FusionBackend+ScorerReplayOps> ScorerReplayOps for Fusion<B>{
    fn scorer_replay(spans:FloatTensor<Self>,slots:FloatTensor<Self>,documents:FloatTensor<Self>,relations:FloatTensor<Self>,weights:FloatTensor<Self>,pairs:FloatTensor<Self>,
        geometry:FloatTensor<Self>,logp:FloatTensor<Self>,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize,h:usize)->FloatTensor<Self>{
        let config=Config{h,wide:slots.shape()[1],no_relation:nr};forward::<Self>(&Inputs{spans,slots,documents,relations,weights,pairs,geometry,logp,addresses,span_ids,pair_ids,valid,config})
    }
}
impl<B:Backend+ScorerReplayOps,C:CheckpointStrategy> ScorerReplayOps for Autodiff<B,C>{
    fn scorer_replay(spans:FloatTensor<Self>,slots:FloatTensor<Self>,documents:FloatTensor<Self>,relations:FloatTensor<Self>,weights:FloatTensor<Self>,pairs:FloatTensor<Self>,
        geometry:FloatTensor<Self>,logp:FloatTensor<Self>,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize,h:usize)->FloatTensor<Self>{
        #[derive(Debug)]struct ReplayBackward;
        impl<B:Backend> Backward<B,6> for ReplayBackward{
            type State=Inputs<B>;
            fn backward(self,ops:Ops<Self::State,6>,grads:&mut Gradients,_checkpointer:&mut Checkpointer){
                let values=backward::<B>(ops.state,grads.consume::<B>(&ops.node));
                for (parent,value) in ops.parents.into_iter().zip(values){if let Some(parent)=parent{grads.register::<B>(parent.id,value);}}
            }
        }
        let nodes=[spans.node(),slots.node(),documents.node(),relations.node(),weights.node(),pairs.node()];
        let config=Config{h,wide:slots.shape()[1],no_relation:nr};
        let inputs=Inputs{spans:spans.into_primitive(),slots:slots.into_primitive(),documents:documents.into_primitive(),relations:relations.into_primitive(),weights:weights.into_primitive(),pairs:pairs.into_primitive(),
            geometry:geometry.into_primitive(),logp:logp.into_primitive(),addresses,span_ids,pair_ids,valid,config};
        let score=forward::<B>(&inputs);
        match ReplayBackward.prepare::<C>(nodes).compute_bound().stateful(){OpsKind::Tracked(prep)=>prep.finish(inputs,score),OpsKind::UnTracked(prep)=>prep.finish(score)}
    }
}

/// Exact endpoint features and role-specific projections; ids restore record
/// order without downloading records. Counts include the shared zero sentinel.
#[derive(Debug)]
pub(crate) struct GpuSourceSpanCache{
    values:Tensor<2>,ids:Tensor<2,Int>,pub(crate) unique_count:usize,
    pub(crate) endpoint_count:usize,pub(crate) role_counts:[usize;2],
    features:Tensor<2>,pub(super) pairs:pair_context::PairProjection,
    #[cfg(test)]
    feature_ids:Tensor<2,Int>,
}
#[derive(Debug,Clone)]
struct SourceSpans{values:Tensor<2>,source_weight:Tensor<2>,bias:Option<Tensor<1>>,prior:Option<(crate::span_prior::SpanPrior,crate::span_prior::SpanPriorCache)>,
    prefix:SourcePrefix,tokens:usize,batch:usize}
#[derive(Debug,Clone)]
pub(crate) struct GpuScorerReplay{source:SourceSpans,slots:Tensor<2>,documents:Tensor<2>,relations:Tensor<2>,weights:Tensor<1>,pair_weight:Tensor<2>,geometry_weight:Tensor<2>,role_weights:[Tensor<2>;2],config:Config}
/// Relation features are projected from the round's attached semantic inventory;
/// the custom replay VJP returns their adjoints to the shared definition encoder.
impl GpuScorerReplay{
    pub(crate) fn new(model:&TripletDenoiser,cache:&TripletSourceCache,context:&SourcePointerContext,hidden:&Tensor<3>,relations:&Tensor<2>,no_relation:usize)->Self{
        let [batch,queries,h]=hidden.dims();let device=hidden.device();let tokens=context.none;let weight=model.tuple_input.weight.val();
        let wide=weight.dims()[1];
        let slots=hidden.clone().reshape([batch*queries,h]).matmul(weight.clone().slice([3*h..4*h,0..wide]));
        let documents=cache.document_values.clone().matmul(weight.clone().slice([4*h..5*h,0..wide]));
        let relations=relations.clone().matmul(weight.slice([h..2*h,0..wide]));
        let bias=|value:&Option<Param<Tensor<1>>>,width:usize|value.as_ref().map(|v|v.val()).unwrap_or_else(||Tensor::zeros([width],&device));
        let geometry_weight=model.span_input.weight.val().slice([3*h..3*h+8,0..h]);
        let role_weights=[model.tuple_input.weight.val().slice([0..h,0..wide]),model.tuple_input.weight.val().slice([2*h..3*h,0..wide])];
        let weights=Tensor::cat(vec![model.tuple_input.weight.val().slice([5*h..5*h+9,0..wide]).reshape([9*wide]),bias(&model.tuple_input.bias,wide),
            model.tuple_hidden.weight.val().reshape([wide*h]),bias(&model.tuple_hidden.bias,h),
            model.scoring_output.weight.val().reshape([h]),bias(&model.scoring_output.bias,1)],0);
        let source=SourceSpans{values:context.values.clone().reshape([batch*(tokens+1),h]),source_weight:model.span_input.weight.val().slice([0..3*h,0..h]),
            bias:model.span_input.bias.as_ref().map(|bias|bias.val()),prior:cache.span_prior.clone(),
            prefix:cache.source_prefix(context).clone(),tokens,batch};
        let config=Config{h,wide,no_relation};assert_eq!(weights.dims(),[Layout::new(config).len()]);
        Self{source,slots,documents,relations,weights,pair_weight:model.pair_context_input.weight.val(),geometry_weight,role_weights,config}
    }
    /// GPU-only grouping/inverse maps. Host reads are scalar unique counts
    /// needed to allocate source, endpoint, role and pair caches, never records.
    pub(crate) fn prepare_spans(&self,addresses:&Tensor<2,Int>,geometry:&Tensor<2>,valid:&Tensor<1,Bool>)->GpuSourceSpanCache{
        let [n,fields]=addresses.dims();assert_eq!(fields,8);assert_eq!(valid.dims(),[n]);assert_eq!(geometry.dims(),[n,8]);let device=addresses.device();
        let field=|column:usize|addresses.clone().slice([0..n,column..column+1]).reshape([n]).cast(IntDType::I64);
        let row=field(0);let global=self.source.batch*self.source.tokens;
        let positive=valid.clone().bool_and(field(3).not_equal_elem(self.config.no_relation as i64)).bool_and(field(3).greater_equal_elem(0));
        let key=|role:usize|{
            let start=row.clone()*self.source.tokens as i64+field(4+role*2);
            let end=row.clone()*self.source.tokens as i64+field(5+role*2);
            let valid_span=self.source.prefix.valid_spans(row.clone(),field(4+role*2),field(5+role*2));
            (start*global as i64+end+1).mask_fill(positive.clone().bool_and(valid_span).bool_not(),0)
        };
        let keys=Tensor::cat(vec![key(0),key(1),Tensor::<1,Int>::zeros([1],&device).cast(IntDType::I64)],0);let total=2*n+1;
        let (sorted,permutation)=keys.sort_with_indices(0);
        let flags=if total>1{Tensor::cat(vec![Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32),
            sorted.clone().slice([1..total]).not_equal(sorted.clone().slice([0..total-1])).int().cast(IntDType::I32)],0)}else{Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32)};
        let groups=crate::gpu_metadata::inclusive_scan(flags.clone())-1;
        let count=groups.clone().max()+1;
        let unique_count=dre_core::profile::host_readback("source_span_unique_count",||count.to_data().try_to_vec_as::<i64>())
            .expect("GPU source-span unique count")[0] as usize;
        assert!(unique_count>0&&unique_count<=total);
        let first=crate::gpu_metadata::masked_unique_scatter(groups.clone(),
            Tensor::<1,Int>::arange(0..total as i64,&device).cast(IntDType::I32),
            flags.greater_elem(0),unique_count,0);
        let unique=sorted.select(0,first);
        let inverse=crate::gpu_metadata::unique_int_scatter(permutation.cast(IntDType::I32),groups,total,0);
        let ids=Tensor::stack(vec![inverse.clone().slice([0..n]),inverse.slice([n..2*n])],1);
        let encoded=(unique.clone()-1).clamp_min(0);let start_global=encoded.clone()/global as i64;
        let end_global=encoded-start_global.clone()*global as i64;let rows=start_global.clone()/self.source.tokens as i64;
        let starts=start_global.clone()-rows.clone()*self.source.tokens as i64;let ends=end_global-rows.clone()*self.source.tokens as i64;
        let source_index=rows.clone()*(self.source.tokens+1) as i64;
        let a=self.source.values.clone().select(0,source_index.clone()+starts.clone());
        let b=self.source.values.clone().select(0,source_index+ends.clone());
        let interior=if let Some((encoder,cache))=&self.source.prior{
            encoder.scorer_representations_tensor(cache,rows.clone(),starts.clone(),ends.clone())
        }else{
            self.source.prefix.span_means(rows,starts,ends)
        };
        let mut values=Tensor::cat(vec![a,b,interior],1).matmul(self.source.source_weight.clone());
        if let Some(bias)=&self.source.bias{values=values+bias.clone().reshape([1,self.config.h]);}
        let values=values.mask_fill(unique.equal_elem(0).reshape([unique_count,1]),0.0);
        let pairs=pair_context::project_pairs(&self.source.prefix,&self.pair_weight,addresses,valid,&ids,unique_count,self.config.no_relation);
        let endpoint=endpoint_cache::project(&values,&ids,addresses,geometry,&self.geometry_weight,&self.role_weights);
        GpuSourceSpanCache{values:endpoint.values,ids:endpoint.ids,unique_count,
            endpoint_count:endpoint.features.dims()[0],role_counts:endpoint.role_counts,
            features:endpoint.features,pairs,
            #[cfg(test)]
            feature_ids:endpoint.feature_ids}
    }
    pub(crate) fn evaluate(&self,spans:&GpuSourceSpanCache,range:std::ops::Range<usize>,addresses:Tensor<2,Int>,geometry:Tensor<2>,logp:Tensor<1>,valid:Tensor<1,Bool>)->Tensor<1>{
        let [n,fields]=addresses.dims();assert_eq!(fields,8);assert!(n>0);
        assert_eq!(range.end-range.start,n);assert!(range.end<=spans.ids.dims()[0]);assert_eq!(geometry.dims(),[n,8]);assert_eq!(logp.dims(),[n]);assert_eq!(valid.dims(),[n]);
        let geometry=geometry.inner();let logp=logp.inner();
        let geometry=if spans.values.device().is_autodiff(){geometry.autodiff().set_require_grad(false)}else{geometry};
        let logp=if spans.values.device().is_autodiff(){logp.autodiff().set_require_grad(false)}else{logp};
        let missing=valid.clone().bool_not();let addresses=addresses.mask_fill(missing.clone().reshape([n,1]),0);
        let geometry=geometry.mask_fill(missing.clone().reshape([n,1]),0.0);let logp=logp.mask_fill(missing,0.0);
        let pair_ids=spans.pairs.ids.clone().slice([range.clone()]);let span_ids=spans.ids.clone().slice([range,0..2]);let c=self.config;
        let score=<burn::backend::Dispatch as ScorerReplayOps>::scorer_replay(spans.values.clone().into_dispatch(),self.slots.clone().into_dispatch(),
            self.documents.clone().into_dispatch(),self.relations.clone().into_dispatch(),self.weights.clone().into_dispatch(),spans.pairs.values.clone().into_dispatch(),geometry.into_dispatch(),logp.into_dispatch(),
            addresses.into_dispatch(),span_ids.into_dispatch(),pair_ids.into_dispatch(),valid.into_dispatch(),c.no_relation,c.h);
        Tensor::from_dispatch(score)
    }
    /// Geometry[8]+logP[1], address[8]+role ids[2]+pair id[1]; no per-record projection.
    pub(crate) fn retained_record_elements(&self,records:usize)->(usize,usize){(records*9,records*11)}
    pub(crate) fn parameter_elements(&self)->usize{self.weights.shape().num_elements()}
}

#[cfg(test)]
#[path="gpu_scorer_replay_tests.rs"]
mod tests;
