//! Canonical source spans are evaluated once for the final GPU scorer. Tuple
//! blocks retain compact metadata and replay only raw geometry/tuple work in
//! backward; all blocks scatter into the SAME native-autodiff source cache.
use super::*;
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::{Fusion,FusionBackend},tensor::{FloatTensor,IntTensor,BoolTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::prelude::Shape;
use burn::tensor::{Slice,IndexingUpdateOp,IntDType};

/// Exact recomputation tile budget inside one union-wide autodiff primitive.
/// Source/SP2 work and its native backward are shared across every tuple tile.
pub(crate) const MAX_REPLAY_ROWS:usize=8192;
const SPAN_GEO:usize=0;const TUPLE_W:usize=1;const TUPLE_B:usize=2;const HIDDEN_W:usize=3;const HIDDEN_B:usize=4;const SCORE_W:usize=5;const SCORE_B:usize=6;
const WEIGHTS:usize=7;
type F<B>=FloatTensor<B>;type I<B>=IntTensor<B>;type Mask<B>=BoolTensor<B>;
#[derive(Clone,Copy,Debug)]
struct Config{h:usize,no_relation:usize}
#[derive(Clone,Debug)]
struct Layout{shape:[[usize;2];WEIGHTS],offset:[usize;WEIGHTS+1]}
impl Layout{
    fn new(c:Config)->Self{
        let shape=[[8,c.h],[5*c.h+9,2*c.h],[1,2*c.h],[2*c.h,c.h],[1,c.h],[c.h,1],[1,1]];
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
fn col<B:Backend>(x:&F<B>,field:usize)->F<B>{slice2::<B>(x.clone(),0..x.shape()[0],field..field+1)}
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
struct RoleReplay<B:Backend>{geometry:F<B>,z:F<B>,span:F<B>}
#[derive(Debug)]
struct Replay<B:Backend>{roles:[RoleReplay<B>;2],tuple:F<B>,wide:F<B>,hidden:F<B>,feature:F<B>,positive_missing:Mask<B>,invalid:Mask<B>,relation:I<B>}
fn role_forward<B:Backend>(inputs:&Inputs<B>,layout:&Layout,role:usize,positive_missing:&Mask<B>)->RoleReplay<B>{
    let n=inputs.addresses.shape()[0];let bt=inputs.valid.dtype().into();
    let sp=col::<B>(&inputs.geometry,role*2);let ep=col::<B>(&inputs.geometry,role*2+1);
    let sb=mask::<B>(col::<B>(&inputs.geometry,4+role*2),positive_missing.clone());
    let eb=mask::<B>(col::<B>(&inputs.geometry,5+role*2),positive_missing.clone());
    let equal=reshape::<B>(B::bool_into_float(B::int_equal(address::<B>(&inputs.addresses,4+role*2),address::<B>(&inputs.addresses,5+role*2),bt),inputs.spans.dtype().into()),[n,1]);
    let one=B::float_full(Shape::new([n,1]),1.0.into(),&inputs.spans.device(),inputs.spans.dtype().into());
    let geometry=B::float_cat(vec![B::float_sub(ep.clone(),sp.clone()),sb.clone(),eb.clone(),B::float_sub(eb,sb),sp,ep,equal,one],1);
    let base=gather::<B>(&inputs.spans,address::<B>(&inputs.span_ids,role));
    let z=B::float_add(base,B::float_matmul(geometry.clone(),layout.get::<B>(&inputs.weights,SPAN_GEO)));
    let span=mask::<B>(silu_forward::<B>(z.clone()),positive_missing.clone());
    RoleReplay{geometry,z,span}
}
fn replay<B:Backend>(inputs:&Inputs<B>)->Replay<B>{
    let c=inputs.config;let n=inputs.addresses.shape()[0];let layout=Layout::new(c);let bt=inputs.valid.dtype().into();
    let invalid=B::bool_reshape(B::bool_not(inputs.valid.clone()),Shape::new([n,1]));
    let relation=B::int_mask_fill(address::<B>(&inputs.addresses,3),B::bool_not(inputs.valid.clone()),(c.no_relation as i64).into());
    let positive=B::bool_and(inputs.valid.clone(),B::int_not_equal_elem(relation.clone(),(c.no_relation as i64).into(),bt));
    let positive_missing=B::bool_reshape(B::bool_not(positive),Shape::new([n,1]));
    let roles=[role_forward::<B>(inputs,&layout,0,&positive_missing),role_forward::<B>(inputs,&layout,1,&positive_missing)];
    let weight=layout.get::<B>(&inputs.weights,TUPLE_W);
    let w=|range:std::ops::Range<usize>|slice2::<B>(weight.clone(),range,0..2*c.h);
    let mut tuple=B::float_add(B::float_matmul(roles[0].span.clone(),w(0..c.h)),B::float_matmul(roles[1].span.clone(),w(2*c.h..3*c.h)));
    tuple=B::float_add(tuple,gather::<B>(&inputs.relations,relation.clone()));
    tuple=B::float_add(tuple,gather::<B>(&inputs.slots,address::<B>(&inputs.addresses,1)));
    tuple=B::float_add(tuple,gather::<B>(&inputs.documents,address::<B>(&inputs.addresses,2)));
    tuple=B::float_add(tuple,B::float_matmul(mask::<B>(inputs.geometry.clone(),positive_missing.clone()),w(5*c.h..5*c.h+8)));
    tuple=B::float_add(tuple,B::float_matmul(mask::<B>(reshape::<B>(inputs.logp.clone(),[n,1]),invalid.clone()),w(5*c.h+8..5*c.h+9)));
    tuple=B::float_add(tuple,layout.get::<B>(&inputs.weights,TUPLE_B));
    tuple=B::float_add(tuple,gather::<B>(&inputs.pairs,inputs.pair_ids.clone()));
    let tuple=mask::<B>(tuple,invalid.clone());let wide=silu_forward::<B>(tuple.clone());
    let hidden=affine::<B>(wide.clone(),layout.get::<B>(&inputs.weights,HIDDEN_W),layout.get::<B>(&inputs.weights,HIDDEN_B));
    let feature=silu_forward::<B>(hidden.clone());
    Replay{roles,tuple,wide,hidden,feature,positive_missing,invalid,relation}
}
fn forward_tile<B:Backend>(inputs:&Inputs<B>)->F<B>{
    let n=inputs.addresses.shape()[0];let out=replay::<B>(inputs);let layout=Layout::new(inputs.config);
    let score=B::float_mask_fill(affine::<B>(out.feature,layout.get::<B>(&inputs.weights,SCORE_W),layout.get::<B>(&inputs.weights,SCORE_B)),out.invalid,f32::NEG_INFINITY.into());
    reshape::<B>(score,[n])
}
fn backward_tile<B:Backend>(inputs:Inputs<B>,gradient:F<B>)->[F<B>;6]{
    let c=inputs.config;let n=inputs.addresses.shape()[0];let layout=Layout::new(c);let tape=replay::<B>(&inputs);
    let weight=layout.get::<B>(&inputs.weights,TUPLE_W);let tw=|range:std::ops::Range<usize>|slice2::<B>(weight.clone(),range,0..2*c.h);
    let mut dw:[Option<F<B>>;WEIGHTS]=std::array::from_fn(|_|None);
    let gradient=mask::<B>(reshape::<B>(gradient,[n,1]),tape.invalid.clone());
    let (df,dsw,dsb)=affine_vjp::<B>(tape.feature,layout.get::<B>(&inputs.weights,SCORE_W),gradient);dw[SCORE_W]=Some(dsw);dw[SCORE_B]=Some(dsb);
    let dh=mask::<B>(silu_vjp::<B>(tape.hidden,df),tape.invalid.clone());
    let (dwide,dhw,dhb)=affine_vjp::<B>(tape.wide,layout.get::<B>(&inputs.weights,HIDDEN_W),dh);dw[HIDDEN_W]=Some(dhw);dw[HIDDEN_B]=Some(dhb);
    let dz=mask::<B>(silu_vjp::<B>(tape.tuple,dwide),tape.invalid);dw[TUPLE_B]=Some(B::float_sum_dim(dz.clone(),0));
    let slot=scatter::<B>(zeros::<B>(&inputs.slots,inputs.slots.shape()),address::<B>(&inputs.addresses,1),dz.clone());
    let document=scatter::<B>(zeros::<B>(&inputs.documents,inputs.documents.shape()),address::<B>(&inputs.addresses,2),dz.clone());
    let relation=scatter::<B>(zeros::<B>(&inputs.relations,inputs.relations.shape()),tape.relation,dz.clone());
    let pairs=scatter::<B>(zeros::<B>(&inputs.pairs,inputs.pairs.shape()),inputs.pair_ids.clone(),mask::<B>(dz.clone(),tape.positive_missing.clone()));
    let mut spans=zeros::<B>(&inputs.spans,inputs.spans.shape());let mut role_weights:[Option<F<B>>;2]=std::array::from_fn(|_|None);
    for (role,state) in tape.roles.into_iter().enumerate(){
        let projection=tw(role*2*c.h..role*2*c.h+c.h);
        role_weights[role]=Some(B::float_matmul(B::float_transpose(state.span),dz.clone()));
        let gradient=mask::<B>(B::float_matmul(dz.clone(),B::float_transpose(projection)),tape.positive_missing.clone());
        let gradient=silu_vjp::<B>(state.z,gradient);
        spans=scatter::<B>(spans,address::<B>(&inputs.span_ids,role),gradient.clone());
        let geometry_weight=B::float_matmul(B::float_transpose(state.geometry),gradient);
        dw[SPAN_GEO]=Some(match dw[SPAN_GEO].take(){Some(old)=>B::float_add(old,geometry_weight),None=>geometry_weight});
    }
    let blank=zeros::<B>(&inputs.weights,[c.h,2*c.h]);
    let dgeometry=B::float_matmul(B::float_transpose(mask::<B>(inputs.geometry,tape.positive_missing)),dz.clone());
    let dlogp=B::float_matmul(B::float_transpose(mask::<B>(reshape::<B>(inputs.logp,[n,1]),B::bool_reshape(B::bool_not(inputs.valid),Shape::new([n,1])))),dz);
    dw[TUPLE_W]=Some(B::float_cat(vec![role_weights[0].take().expect("subject projection"),blank.clone(),role_weights[1].take().expect("object projection"),blank.clone(),blank,dgeometry,dlogp],0));
    let pieces=dw.into_iter().enumerate().map(|(i,value)|reshape::<B>(value.expect("scorer parameter gradient"),[layout.offset[i+1]-layout.offset[i]])).collect();
    [spans,slot,document,relation,B::float_cat(pieces,0),pairs]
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
    if n<=MAX_REPLAY_ROWS{return backward_tile::<B>(inputs,gradient);}
    let mut accumulated:Option<[F<B>;6]>=None;
    for first in (0..n).step_by(MAX_REPLAY_ROWS){
        let end=(first+MAX_REPLAY_ROWS).min(n);
        let rows=record_rows::<B>(&inputs,first..end);
        let values=backward_tile::<B>(rows,B::float_slice(gradient.clone(),
            &[Slice::new(first as isize,Some(end as isize),1)]));
        accumulated=Some(match accumulated{
            None=>values,
            Some(previous)=>{
                let mut previous=previous.into_iter();let mut values=values.into_iter();
                std::array::from_fn(|_|B::float_add(previous.next().unwrap(),values.next().unwrap()))
            }
        });
    }
    accumulated.expect("nonempty scorer union")
}
#[backend_extension(Cube,Autodiff)]
trait ScorerReplayOps:Backend{
    fn scorer_replay(spans:FloatTensor<Self>,slots:FloatTensor<Self>,documents:FloatTensor<Self>,relations:FloatTensor<Self>,weights:FloatTensor<Self>,pairs:FloatTensor<Self>,
        geometry:FloatTensor<Self>,logp:FloatTensor<Self>,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize)->FloatTensor<Self>;
}
impl ScorerReplayOps for CubeBackend{
    fn scorer_replay(spans:CubeTensor,slots:CubeTensor,documents:CubeTensor,relations:CubeTensor,weights:CubeTensor,pairs:CubeTensor,
        geometry:CubeTensor,logp:CubeTensor,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize)->CubeTensor{
        let config=Config{h:spans.shape()[1],no_relation:nr};forward::<Self>(&Inputs{spans,slots,documents,relations,weights,pairs,geometry,logp,addresses,span_ids,pair_ids,valid,config})
    }
}
impl<B:FusionBackend+ScorerReplayOps> ScorerReplayOps for Fusion<B>{
    fn scorer_replay(spans:FloatTensor<Self>,slots:FloatTensor<Self>,documents:FloatTensor<Self>,relations:FloatTensor<Self>,weights:FloatTensor<Self>,pairs:FloatTensor<Self>,
        geometry:FloatTensor<Self>,logp:FloatTensor<Self>,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize)->FloatTensor<Self>{
        let config=Config{h:spans.shape()[1],no_relation:nr};forward::<Self>(&Inputs{spans,slots,documents,relations,weights,pairs,geometry,logp,addresses,span_ids,pair_ids,valid,config})
    }
}
impl<B:Backend+ScorerReplayOps,C:CheckpointStrategy> ScorerReplayOps for Autodiff<B,C>{
    fn scorer_replay(spans:FloatTensor<Self>,slots:FloatTensor<Self>,documents:FloatTensor<Self>,relations:FloatTensor<Self>,weights:FloatTensor<Self>,pairs:FloatTensor<Self>,
        geometry:FloatTensor<Self>,logp:FloatTensor<Self>,addresses:IntTensor<Self>,span_ids:IntTensor<Self>,pair_ids:IntTensor<Self>,valid:BoolTensor<Self>,nr:usize)->FloatTensor<Self>{
        #[derive(Debug)]struct ReplayBackward;
        impl<B:Backend> Backward<B,6> for ReplayBackward{
            type State=Inputs<B>;
            fn backward(self,ops:Ops<Self::State,6>,grads:&mut Gradients,_checkpointer:&mut Checkpointer){
                let values=backward::<B>(ops.state,grads.consume::<B>(&ops.node));
                for (parent,value) in ops.parents.into_iter().zip(values){if let Some(parent)=parent{grads.register::<B>(parent.id,value);}}
            }
        }
        let nodes=[spans.node(),slots.node(),documents.node(),relations.node(),weights.node(),pairs.node()];
        let config=Config{h:spans.shape()[1],no_relation:nr};
        let inputs=Inputs{spans:spans.into_primitive(),slots:slots.into_primitive(),documents:documents.into_primitive(),relations:relations.into_primitive(),weights:weights.into_primitive(),pairs:pairs.into_primitive(),
            geometry:geometry.into_primitive(),logp:logp.into_primitive(),addresses,span_ids,pair_ids,valid,config};
        let score=forward::<B>(&inputs);
        match ReplayBackward.prepare::<C>(nodes).compute_bound().stateful(){OpsKind::Tracked(prep)=>prep.finish(inputs,score),OpsKind::UnTracked(prep)=>prep.finish(score)}
    }
}

/// One native-autodiff cache for the final scorer. Entry zero is EMPTY/invalid;
/// ids restores the original record order without downloading any records.
#[derive(Debug)]
pub(crate) struct GpuSourceSpanCache{values:Tensor<2>,ids:Tensor<2,Int>,pub(crate) unique_count:usize,pub(super) pairs:pair_context::PairProjection}
#[derive(Debug,Clone)]
struct SourceSpans{values:Tensor<2>,source_weight:Tensor<2>,bias:Option<Tensor<1>>,prior:Option<(crate::span_prior::SpanPrior,crate::span_prior::SpanPriorCache)>,
    prefix:SourcePrefix,tokens:usize,batch:usize}
#[derive(Debug,Clone)]
pub(crate) struct GpuScorerReplay{source:SourceSpans,slots:Tensor<2>,documents:Tensor<2>,relations:Tensor<2>,weights:Tensor<1>,pair_weight:Tensor<2>,config:Config}
/// Relation features are projected from the round's attached semantic inventory;
/// the custom replay VJP returns their adjoints to the shared definition encoder.
impl GpuScorerReplay{
    pub(crate) fn new(model:&TripletDenoiser,cache:&TripletSourceCache,context:&SourcePointerContext,hidden:&Tensor<3>,relations:&Tensor<2>,no_relation:usize)->Self{
        let [batch,queries,h]=hidden.dims();let device=hidden.device();let tokens=context.none;let weight=model.tuple_input.weight.val();
        let slots=hidden.clone().reshape([batch*queries,h]).matmul(weight.clone().slice([3*h..4*h,0..2*h]));
        let documents=cache.document_values.clone().matmul(weight.clone().slice([4*h..5*h,0..2*h]));
        let relations=relations.clone().matmul(weight.slice([h..2*h,0..2*h]));
        let bias=|value:&Option<Param<Tensor<1>>>,width:usize|value.as_ref().map(|v|v.val()).unwrap_or_else(||Tensor::zeros([width],&device));
        let weights=Tensor::cat(vec![model.span_input.weight.val().slice([3*h..3*h+8,0..h]).reshape([8*h]),
            model.tuple_input.weight.val().reshape([(5*h+9)*2*h]),bias(&model.tuple_input.bias,2*h),
            model.tuple_hidden.weight.val().reshape([2*h*h]),bias(&model.tuple_hidden.bias,h),
            model.scoring_output.weight.val().reshape([h]),bias(&model.scoring_output.bias,1)],0);
        let source=SourceSpans{values:context.values.clone().reshape([batch*(tokens+1),h]),source_weight:model.span_input.weight.val().slice([0..3*h,0..h]),
            bias:model.span_input.bias.as_ref().map(|bias|bias.val()),prior:cache.span_prior.clone(),
            prefix:cache.source_prefix(context).clone(),tokens,batch};
        let config=Config{h,no_relation};assert_eq!(weights.dims(),[Layout::new(config).len()]);
        Self{source,slots,documents,relations,weights,pair_weight:model.pair_context_input.weight.val(),config}
    }
    /// Integer GPU sort/group/inverse-map. The ONLY host read is the one scalar
    /// unique count needed to allocate U rows, never candidate/score data.
    pub(crate) fn prepare_spans(&self,addresses:&Tensor<2,Int>,valid:&Tensor<1,Bool>)->GpuSourceSpanCache{
        let [n,fields]=addresses.dims();assert_eq!(fields,8);assert_eq!(valid.dims(),[n]);let device=addresses.device();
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
        GpuSourceSpanCache{values,ids,unique_count,pairs}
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
            addresses.into_dispatch(),span_ids.into_dispatch(),pair_ids.into_dispatch(),valid.into_dispatch(),c.no_relation);
        Tensor::from_dispatch(score)
    }
    /// Geometry[8]+logP[1], address[8]+role ids[2]+pair id[1]; no per-record projection.
    pub(crate) fn retained_record_elements(&self,records:usize)->(usize,usize){(records*9,records*11)}
    pub(crate) fn parameter_elements(&self)->usize{self.weights.shape().num_elements()}
}
#[cfg(test)]
#[path="gpu_scorer_replay_tests.rs"]
mod tests;
