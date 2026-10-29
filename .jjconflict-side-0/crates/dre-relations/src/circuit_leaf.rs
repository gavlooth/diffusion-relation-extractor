//! Stable rectangular leaf products without `[B,Q,V,K]` scores or gradients.
//! Compensated raw-score addition and separate maximum/residual statistics retain
//! small learned/neural differences before local normalization and in mixtures.
use burn::backend::{AutodiffBackend,Backend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},
        grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::custom::TensorSpec,ops::FloatTensorOps,tensor::FloatTensor,wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;
use crate::circuit_log::{LogValue,scalar::{LogPair,add_pair}};

fn forward_meta(left:&TensorSpec,_left_low:&TensorSpec,right:&TensorSpec,_potential:&TensorSpec,
    _local_maximum:&TensorSpec,_normalized:&bool)->(TensorSpec,TensorSpec,TensorSpec) {
    let shape=[left.shape[0],left.shape[1],right.shape[2]];
    let output=TensorSpec::new(Shape::new(shape),DType::F32);
    (output.clone(),output,TensorSpec::new(Shape::new([shape[0],shape[1],shape[2],2]),DType::F32))
}
fn backward_meta(left:&TensorSpec,_left_low:&TensorSpec,right:&TensorSpec,potential:&TensorSpec,_local_maximum:&TensorSpec,
    _maximum:&TensorSpec,_stats:&TensorSpec,_grad:&TensorSpec,_normalized:&bool,
    left_grad:&bool,right_grad:&bool,potential_grad:&bool)->(TensorSpec,TensorSpec,TensorSpec) {
    let empty=||TensorSpec::new(Shape::new([0]),DType::F32);
    (if *left_grad{left.clone()}else{empty()},if *right_grad{right.clone()}else{empty()},
        if *potential_grad{potential.clone()}else{empty()})
}
#[backend_extension(Cube,Autodiff,Fusion)]
pub(crate) trait CircuitLeafOps:Backend {
    #[fusion(meta=forward_meta)]
    fn circuit_leaf(left:FloatTensor<Self>,left_low:FloatTensor<Self>,right:FloatTensor<Self>,potential:FloatTensor<Self>,
        local_maximum:FloatTensor<Self>,normalized:bool)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>);
    #[fusion(meta=backward_meta)]
    fn circuit_leaf_backward(left:FloatTensor<Self>,left_low:FloatTensor<Self>,right:FloatTensor<Self>,potential:FloatTensor<Self>,
        local_maximum:FloatTensor<Self>,maximum:FloatTensor<Self>,stats:FloatTensor<Self>,grad:FloatTensor<Self>,
        normalized:bool,left_grad:bool,right_grad:bool,potential_grad:bool)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>);
}
#[cube]
fn score(left:&View<f32>,left_low:&View<f32>,right:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    b:usize,q:usize,i:usize,j:usize,#[comptime] normalized:bool)->LogPair {
    let r=if right.shape(0)==1{0usize}else{b};
    let high=left[b*left.stride(0)+q*left.stride(1)+i*left.stride(2)];
    let low=left_low[b*left_low.stride(0)+q*left_low.stride(1)+i*left_low.stride(2)];
    let w=right[r*right.stride(0)+i*right.stride(1)+j*right.stride(2)];
    if comptime!(normalized) {
        let p=potential[b*potential.stride(0)+q*potential.stride(1)+j*potential.stride(2)];
        let m=local_maximum[b*local_maximum.stride(0)+q*local_maximum.stride(1)+i*local_maximum.stride(2)];
        let combined=add_pair(LogPair{high:p,low:0.0f32},LogPair{high:w,low:0.0f32});
        add_pair(add_pair(combined,LogPair{high:-m,low:0.0f32}),LogPair{high,low})
    }else{add_pair(LogPair{high,low},LogPair{high:w,low:0.0f32})}
}
#[cube(launch)]
fn forward_kernel(left:&View<f32>,left_low:&View<f32>,right:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    output:&mut View<f32>,maximum_out:&mut View<f32>,stats:&mut View<f32>,#[comptime] normalized:bool) {
    let index=ABSOLUTE_POS as usize;
    let columns=right.shape(2);
    let queries=left.shape(1);
    if index>=left.shape(0)*queries*columns{terminate!();}
    let j=index%columns;
    let q=(index/columns)%queries;
    let b=index/(columns*queries);
    let mut high=f32::cast_from(f32::NEG_INFINITY);
    let mut low=0.0f32;
    for i in 0..left.shape(2) {
        let value=score(left,left_low,right,potential,local_maximum,b,q,i,j,normalized);
        if value.high.is_nan()||value.low.is_nan()||value.high>high||(value.high==high&&value.low>low) {
            high=value.high;low=value.low;
            if value.low.is_nan(){high=value.low;}
        }
    }
    let mut result=f32::cast_from(f32::NEG_INFINITY);
    let mut inverse=0.0f32;
    if high!=f32::NEG_INFINITY {
        let mut total=0.0f32;
        for i in 0..left.shape(2) {
            let value=score(left,left_low,right,potential,local_maximum,b,q,i,j,normalized);
            total+=((value.high-high)+(value.low-low)).exp();
        }
        let value=add_pair(LogPair{high,low},LogPair{high:total.ln(),low:0.0f32});
        result=value.high+value.low;
        inverse=1.0f32/total;
    }
    let destination=b*output.stride(0)+q*output.stride(1)+j*output.stride(2);
    let stat_index=b*stats.stride(0)+q*stats.stride(1)+j*stats.stride(2);
    let inverse_index=stat_index+stats.stride(3);
    output[destination]=result;
    maximum_out[destination]=high;
    stats[stat_index]=low;
    stats[inverse_index]=inverse;
}
#[cube]
fn adjoint(left:&View<f32>,left_low:&View<f32>,right:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    maximum:&View<f32>,stats:&View<f32>,grad:&View<f32>,
    b:usize,q:usize,i:usize,j:usize,#[comptime] normalized:bool)->f32 {
    let high=maximum[b*maximum.stride(0)+q*maximum.stride(1)+j*maximum.stride(2)];
    let mut result=0.0f32;
    if high!=f32::NEG_INFINITY {
        let index=b*stats.stride(0)+q*stats.stride(1)+j*stats.stride(2);
        let low=stats[index];
        let inverse=stats[index+stats.stride(3)];
        let upstream=grad[b*grad.stride(0)+q*grad.stride(1)+j*grad.stride(2)];
        let value=score(left,left_low,right,potential,local_maximum,b,q,i,j,normalized);
        result=((value.high-high)+(value.low-low)).exp()*inverse*upstream;
    }
    result
}
#[cube(launch)]
fn left_backward_kernel(left:&View<f32>,left_low:&View<f32>,right:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    maximum:&View<f32>,stats:&View<f32>,grad:&View<f32>,output:&mut View<f32>,#[comptime] normalized:bool) {
    let index=ABSOLUTE_POS as usize;
    let inner=left.shape(2);
    let queries=left.shape(1);
    if index>=left.shape(0)*queries*inner{terminate!();}
    let i=index%inner;
    let q=(index/inner)%queries;
    let b=index/(inner*queries);
    let mut total=0.0f32;
    for j in 0..right.shape(2){total+=adjoint(left,left_low,right,potential,local_maximum,maximum,stats,grad,b,q,i,j,normalized);}
    let destination=b*output.stride(0)+q*output.stride(1)+i*output.stride(2);
    output[destination]=total;
}
#[cube(launch)]
fn right_backward_kernel(left:&View<f32>,left_low:&View<f32>,right:&View<f32>,potential:&View<f32>,local_maximum:&View<f32>,
    maximum:&View<f32>,stats:&View<f32>,grad:&View<f32>,output:&mut View<f32>,#[comptime] normalized:bool) {
    let index=ABSOLUTE_POS as usize;
    let inner=right.shape(1);
    let columns=right.shape(2);
    if index>=right.shape(0)*inner*columns{terminate!();}
    let j=index%columns;
    let i=(index/columns)%inner;
    let r=index/(columns*inner);
    let mut total=0.0f32;
    let batches=if right.shape(0)==1{left.shape(0)}else{1usize};
    for row in 0..batches {
        let b=if right.shape(0)==1{row}else{r};
        for q in 0..left.shape(1){total+=adjoint(left,left_low,right,potential,local_maximum,maximum,stats,grad,b,q,i,j,normalized);}
    }
    let destination=r*output.stride(0)+i*output.stride(1)+j*output.stride(2);
    output[destination]=total;
}
#[cube(launch)]
fn potential_backward_kernel(maximum:&View<f32>,grad:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;
    let columns=output.shape(2);
    let queries=output.shape(1);
    if index>=output.shape(0)*queries*columns{terminate!();}
    let j=index%columns;
    let q=(index/columns)%queries;
    let b=index/(columns*queries);
    let m=maximum[b*maximum.stride(0)+q*maximum.stride(1)+j*maximum.stride(2)];
    let mut result=0.0f32;
    if m!=f32::NEG_INFINITY {
        result=if m.is_nan()||m==f32::INFINITY{m-m}
            else{grad[b*grad.stride(0)+q*grad.stride(1)+j*grad.stride(2)]};
    }
    let destination=b*output.stride(0)+q*output.stride(1)+j*output.stride(2);
    output[destination]=result;
}

fn dispatch(client: &Client, elements: usize) -> CubeCount {
    let groups = elements.div_ceil(128);
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize);
    let y = groups.div_ceil(x);
    assert!(y <= max_y as usize, "circuit leaf dispatch exceeds device workgroup limits");
    CubeCount::Static(x as u32, y as u32, 1)
}

impl CircuitLeafOps for CubeBackend {
    fn circuit_leaf(left:CubeTensor,left_low:CubeTensor,right:CubeTensor,potential:CubeTensor,local_maximum:CubeTensor,
        normalized:bool)->(CubeTensor,CubeTensor,CubeTensor) {
        let shape=Shape::new([left.shape()[0],left.shape()[1],right.shape()[2]]);
        let output=Self::float_empty(shape.clone(),&left.device,DType::F32.into());
        let maximum=Self::float_empty(shape.clone(),&left.device,DType::F32.into());
        let stats=Self::float_empty(Shape::new([shape[0],shape[1],shape[2],2]),&left.device,DType::F32.into());
        let elements=shape.num_elements();
        if elements>0 {
            let client=left.client.clone();
            forward_kernel::launch(&client,dispatch(&client,elements),CubeDim::new_1d(128),
                left.into_tensor_arg(),left_low.into_tensor_arg(),right.into_tensor_arg(),potential.into_tensor_arg(),local_maximum.into_tensor_arg(),
                output.clone().into_tensor_arg(),maximum.clone().into_tensor_arg(),stats.clone().into_tensor_arg(),normalized);
        }
        (output,maximum,stats)
    }
    fn circuit_leaf_backward(left:CubeTensor,left_low:CubeTensor,right:CubeTensor,potential:CubeTensor,local_maximum:CubeTensor,
        maximum:CubeTensor,stats:CubeTensor,grad:CubeTensor,normalized:bool,left_grad:bool,right_grad:bool,potential_grad:bool)
        ->(CubeTensor,CubeTensor,CubeTensor) {
        let dl=Self::float_empty(if left_grad{left.shape()}else{Shape::new([0])},&left.device,DType::F32.into());
        let dr=Self::float_empty(if right_grad{right.shape()}else{Shape::new([0])},&left.device,DType::F32.into());
        let dp=Self::float_empty(if potential_grad{potential.shape()}else{Shape::new([0])},&left.device,DType::F32.into());
        let client=left.client.clone();
        if left_grad&&left.shape().num_elements()>0 {
            left_backward_kernel::launch(&client,dispatch(&client,left.shape().num_elements()),CubeDim::new_1d(128),
                left.clone().into_tensor_arg(),left_low.clone().into_tensor_arg(),right.clone().into_tensor_arg(),potential.clone().into_tensor_arg(),
                local_maximum.clone().into_tensor_arg(),maximum.clone().into_tensor_arg(),stats.clone().into_tensor_arg(),
                grad.clone().into_tensor_arg(),dl.clone().into_tensor_arg(),normalized);
        }
        if right_grad&&right.shape().num_elements()>0 {
            right_backward_kernel::launch(&client,dispatch(&client,right.shape().num_elements()),CubeDim::new_1d(128),
                left.into_tensor_arg(),left_low.into_tensor_arg(),right.into_tensor_arg(),potential.clone().into_tensor_arg(),
                local_maximum.into_tensor_arg(),maximum.clone().into_tensor_arg(),stats.into_tensor_arg(),
                grad.clone().into_tensor_arg(),dr.clone().into_tensor_arg(),normalized);
        }
        if potential_grad&&potential.shape().num_elements()>0 {
            potential_backward_kernel::launch(&client,dispatch(&client,potential.shape().num_elements()),CubeDim::new_1d(128),
                maximum.into_tensor_arg(),grad.into_tensor_arg(),dp.clone().into_tensor_arg());
        }
        (dl,dr,dp)
    }
}
#[derive(Clone,Debug)]
struct BackwardState<B:Backend> {
    left:B::FloatTensorPrimitive,left_low:B::FloatTensorPrimitive,right:B::FloatTensorPrimitive,potential:B::FloatTensorPrimitive,
    local_maximum:B::FloatTensorPrimitive,maximum:B::FloatTensorPrimitive,stats:B::FloatTensorPrimitive,normalized:bool,
}
impl<B:Backend+CircuitLeafOps,C:CheckpointStrategy> CircuitLeafOps for Autodiff<B,C> {
    fn circuit_leaf(left:FloatTensor<Self>,left_low:FloatTensor<Self>,right:FloatTensor<Self>,potential:FloatTensor<Self>,
        local_maximum:FloatTensor<Self>,normalized:bool)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        #[derive(Debug)]struct LeafBackward;
        impl<B:Backend+CircuitLeafOps> Backward<B,4> for LeafBackward {
            type State=BackwardState<B>;
            fn backward(self,ops:Ops<Self::State,4>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let [nl,nll,nr,np]=ops.parents;
                let grad=grads.consume::<B>(&ops.node);
                let BackwardState{left,left_low,right,potential,local_maximum,maximum,stats,normalized}=ops.state;
                let (dl,dr,dp)=B::circuit_leaf_backward(left,left_low,right,potential,local_maximum,maximum,stats,
                    grad,normalized,nl.is_some()||nll.is_some(),nr.is_some(),np.is_some());
                for node in [nl,nll].into_iter().flatten(){grads.register::<B>(node.id,dl.clone());}
                if let Some(node)=nr{grads.register::<B>(node.id,dr);}
                if let Some(node)=np{grads.register::<B>(node.id,dp);}
            }
        }
        let nodes=[left.node(),left_low.node(),right.node(),potential.node()];
        let (left,left_low,right,potential,local_maximum)=
            (left.into_primitive(),left_low.into_primitive(),right.into_primitive(),potential.into_primitive(),Self::inner(local_maximum));
        let (output,maximum,stats)=B::circuit_leaf(left.clone(),left_low.clone(),right.clone(),potential.clone(),local_maximum.clone(),normalized);
        let output=match LeafBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish(BackwardState{left,left_low,right,potential,local_maximum,
                maximum:maximum.clone(),stats:stats.clone(),normalized},output),
            OpsKind::UnTracked(prep)=>prep.finish(output),
        };
        (output,Self::from_inner(maximum),Self::from_inner(stats))
    }
    fn circuit_leaf_backward(left:FloatTensor<Self>,left_low:FloatTensor<Self>,right:FloatTensor<Self>,potential:FloatTensor<Self>,
        local_maximum:FloatTensor<Self>,maximum:FloatTensor<Self>,stats:FloatTensor<Self>,grad:FloatTensor<Self>,
        normalized:bool,left_grad:bool,right_grad:bool,potential_grad:bool)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        let (dl,dr,dp)=B::circuit_leaf_backward(Self::inner(left),Self::inner(left_low),Self::inner(right),Self::inner(potential),
            Self::inner(local_maximum),Self::inner(maximum),Self::inner(stats),Self::inner(grad),normalized,left_grad,right_grad,potential_grad);
        (Self::from_inner(dl),Self::from_inner(dr),Self::from_inner(dp))
    }
}

fn product(left:LogValue<3>,right:Tensor<3>,potential:Tensor<3>,local_maximum:Tensor<3>,
    normalized:bool)->(Tensor<3>,Tensor<3>,Tensor<4>) {
    let [batch,queries,inner]=left.dims();
    let [rows,right_inner,columns]=right.dims();
    assert_eq!(inner,right_inner);assert!(rows==1||rows==batch);assert!(inner>0&&columns>0);
    for value in [&left.high,&left.low,&right]{assert_eq!(value.dtype(),DType::F32);}
    if normalized {assert_eq!(potential.dims(),[batch,queries,columns]);assert_eq!(local_maximum.dims(),left.dims());}
    if batch*queries==0 {
        let empty=Tensor::zeros([batch,queries,columns],&left.device());
        return(empty.clone(),empty,Tensor::zeros([batch,queries,columns,2],&left.device()));
    }
    #[cfg(any(test,feature="cpu-oracle"))]
    if left.high.clone().inner().device()==burn::tensor::Device::ndarray() {
        let autodiff=left.device().is_autodiff();
        let mut outputs=Vec::with_capacity(columns);let mut maxima=Vec::with_capacity(columns);
        let mut low=Vec::with_capacity(columns);let mut inverse=Vec::with_capacity(columns);
        for j in 0..columns {
            let column=right.clone().slice([0..rows,0..inner,j..j+1]).swap_dims(1,2);
            let scores=if normalized {
                (LogValue::from_tensor(potential.clone().slice([0..batch,0..queries,j..j+1]))+column-local_maximum.clone())+left.clone()
            }else{left.clone()+column};
            let high=scores.high.clone().inner().max_dim(2);
            let selected=scores.high.clone().inner().equal(high.clone().expand(scores.dims()));
            let residual=scores.low.clone().inner().mask_fill(selected.bool_not(),f32::NEG_INFINITY).max_dim(2);
            let absent=high.clone().equal_elem(f32::NEG_INFINITY);
            let safe_high=high.clone().mask_fill(absent.clone(),0.0);
            let safe_low=residual.clone().mask_fill(absent.clone(),0.0);
            // Match the custom kernel: these coordinates/inverse statistics
            // never carry an adjoint. Only the score/total path is attached.
            let safe_high=if autodiff{safe_high.autodiff()}else{safe_high};
            let safe_low=if autodiff{safe_low.autodiff()}else{safe_low};
            let total=((scores.high-safe_high.clone())+(scores.low-safe_low.clone())).exp().sum_dim(2).mask_fill(absent.clone(),1.0);
            outputs.push((LogValue::new(safe_high,safe_low)+total.clone().log()).value().mask_fill(absent.clone(),f32::NEG_INFINITY));
            maxima.push(high);low.push(residual.mask_fill(absent.clone(),0.0));inverse.push(total.inner().recip().mask_fill(absent,0.0));
        }
        let stats=Tensor::cat(vec![Tensor::cat(low,2).unsqueeze_dim::<4>(3),Tensor::cat(inverse,2).unsqueeze_dim::<4>(3)],3);
        let maximum=Tensor::cat(maxima,2);
        let (maximum,stats)=if autodiff{(maximum.autodiff(),stats.autodiff())}else{(maximum,stats)};
        return(Tensor::cat(outputs,2),maximum,stats);
    }
    let (output,maximum,stats)=<burn::backend::Dispatch as CircuitLeafOps>::circuit_leaf(
        left.high.into_dispatch(),left.low.into_dispatch(),right.into_dispatch(),potential.into_dispatch(),local_maximum.into_dispatch(),normalized);
    (Tensor::from_dispatch(output),Tensor::from_dispatch(maximum),Tensor::from_dispatch(stats))
}

/// Split local normalizer. The small residual carries the full denominator
/// adjoint; the large coordinate is detached and never prematurely subtracted.
pub(crate) fn local_normalizer(potential:Tensor<3>,table:Tensor<3>)->(Tensor<3>,Tensor<3>,Tensor<3>) {
    let autodiff=potential.device().is_autodiff();
    let restore=|value:Tensor<3>|if autodiff{value.autodiff()}else{value};
    let unused=potential.clone().detach();
    let (total,maximum,stats)=product(LogValue::from_tensor(potential),table,unused.clone(),unused,false);
    let [batch,queries,states,_]=stats.dims();
    // Values returned as forward statistics have no adjoint. Their slices,
    // masks and log belong on the inner backend, not on an unreachable tape.
    let low=stats.clone().inner().slice([0..batch,0..queries,0..states,0..1]).reshape([batch,queries,states]);
    let inverse=stats.inner().slice([0..batch,0..queries,0..states,1..2]).reshape([batch,queries,states]);
    let maximum=maximum.inner();
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let safe_total=total.mask_fill(absent.clone(),0.0);
    let residual=(safe_total.clone()-safe_total.detach())+restore(low)-restore(inverse.mask_fill(absent.clone(),1.0).log());
    let mass=Tensor::zeros(residual.dims(),&maximum.device()).mask_fill(absent.clone(),f32::NEG_INFINITY);
    (restore(maximum.mask_fill(absent,0.0)),residual,restore(mass))
}
pub(crate) fn normalized_mixture(left:LogValue<3>,table:Tensor<3>,potential:Tensor<3>,local_maximum:Tensor<3>)->Tensor<3> {
    product(left,table.swap_dims(1,2),potential,local_maximum.detach(),true).0
}
