//! Selected byte log probabilities with grouped exact normalization adjoints.
//! One row names one (field,owner,token) distribution; CSR points avoid a
//! point-by-byte gradient bank and repeated log-softmax graph construction.
use burn::backend::{AutodiffBackend,Backend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::custom::TensorSpec,ops::{FloatTensorOps,IntTensorOps},tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor,Int};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;
fn forward_meta(logits:&TensorSpec,_weights:&TensorSpec,_outside:&TensorSpec,_offsets:&TensorSpec,bytes:&TensorSpec)->(TensorSpec,TensorSpec) {
    (TensorSpec::new(bytes.shape.clone(),DType::F32),TensorSpec::new(Shape::new([logits.shape[0],4]),DType::F32))
}
fn backward_meta(logits:&TensorSpec,_weights:&TensorSpec,_outside:&TensorSpec,_offsets:&TensorSpec,_bytes:&TensorSpec,_stats:&TensorSpec,_gradient:&TensorSpec)->TensorSpec {logits.clone()}
#[backend_extension(Cube,Autodiff,Fusion)]
trait BytePointOps:Backend {
    #[fusion(meta=forward_meta)]
    fn byte_points(logits:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,offsets:IntTensor<Self>,bytes:IntTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>);
    #[fusion(meta=backward_meta)]
    fn byte_points_backward(logits:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,offsets:IntTensor<Self>,bytes:IntTensor<Self>,stats:FloatTensor<Self>,gradient:FloatTensor<Self>)->FloatTensor<Self>;
}
#[cube(launch,address_type="dynamic")]
fn forward_kernel(logits:&View<f32>,weights:&View<f32>,outside:&View<f32>,offsets:&View<i32>,bytes:&View<i32>,output:&mut View<f32>,stats:&mut View<f32>) {
    let row=ABSOLUTE_POS as usize;if row>=logits.shape(0){terminate!();}
    let classes=logits.shape(1);let mut maximum=f32::cast_from(f32::NEG_INFINITY);
    for byte in 0..classes {
        if outside[row*outside.stride(0)+byte*outside.stride(1)]==0.0 {
            let value=logits[row*logits.stride(0)+byte*logits.stride(1)];
            maximum=f32::max(maximum,value);if value.is_nan(){maximum=value;}
        }
    }
    let mut total=0.0f32;
    for byte in 0..classes {
        if outside[row*outside.stride(0)+byte*outside.stride(1)]==0.0 {
            total+=(logits[row*logits.stride(0)+byte*logits.stride(1)]-maximum).exp();
        }
    }
    let log_total=total.ln();let mut weighted_max=f32::cast_from(f32::NEG_INFINITY);
    for byte in 0..classes {
        if outside[row*outside.stride(0)+byte*outside.stride(1)]==0.0 {
            let value=(logits[row*logits.stride(0)+byte*logits.stride(1)]-maximum)-log_total
                +weights[row*weights.stride(0)+byte*weights.stride(1)];
            weighted_max=f32::max(weighted_max,value);if value.is_nan(){weighted_max=value;}
        }
    }
    let mut weighted_sum=0.0f32;
    for byte in 0..classes {
        if outside[row*outside.stride(0)+byte*outside.stride(1)]==0.0 {
            let value=(logits[row*logits.stride(0)+byte*logits.stride(1)]-maximum)-log_total
                +weights[row*weights.stride(0)+byte*weights.stride(1)];
            weighted_sum+=(value-weighted_max).exp();
        }
    }
    let weighted_log_sum=weighted_sum.ln();let at=row*stats.stride(0);let stride=stats.stride(1);
    stats[at]=maximum;stats[at+stride]=log_total;
    stats[at+2*stride]=weighted_max;stats[at+3*stride]=weighted_log_sum;
    let first=usize::cast_from(offsets[row*offsets.stride(0)]);let last=usize::cast_from(offsets[(row+1)*offsets.stride(0)]);
    for point in first..last {
        let choice=bytes[point*bytes.stride(0)];let mut value=f32::cast_from(f32::NEG_INFINITY);
        if choice>=0&&choice<i32::cast_from(classes) {
            let byte=usize::cast_from(choice);
            if outside[row*outside.stride(0)+byte*outside.stride(1)]==0.0 {
                value=(((logits[row*logits.stride(0)+byte*logits.stride(1)]-maximum)-log_total
                    +weights[row*weights.stride(0)+byte*weights.stride(1)])-weighted_max)-weighted_log_sum;
            }
        }
        let destination=point*output.stride(0);output[destination]=value;
    }
}
#[cube(launch,address_type="dynamic")]
fn backward_kernel(logits:&View<f32>,weights:&View<f32>,outside:&View<f32>,offsets:&View<i32>,bytes:&View<i32>,stats:&View<f32>,gradient:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;let classes=logits.shape(1);if index>=logits.shape(0)*classes{terminate!();}
    let row=index/classes;let byte=index%classes;let mut value=0.0f32;
    if outside[row*outside.stride(0)+byte*outside.stride(1)]==0.0 {
        let at=row*stats.stride(0);let maximum=stats[at];let base=stats[at+stats.stride(1)];
        let weighted_max=stats[at+2*stats.stride(1)];let weighted_sum=stats[at+3*stats.stride(1)];
        let probability=((((logits[row*logits.stride(0)+byte*logits.stride(1)]-maximum)-base
            +weights[row*weights.stride(0)+byte*weights.stride(1)])-weighted_max)-weighted_sum).exp();
        let first=usize::cast_from(offsets[row*offsets.stride(0)]);let last=usize::cast_from(offsets[(row+1)*offsets.stride(0)]);
        for point in first..last {
            let choice=bytes[point*bytes.stride(0)];
            if choice>=0&&choice<i32::cast_from(classes) {
                let selected=usize::cast_from(choice);
                if outside[row*outside.stride(0)+selected*outside.stride(1)]==0.0 {
                    let indicator=if selected==byte{1.0f32}else{0.0f32};
                    value+=gradient[point*gradient.stride(0)]*(indicator-probability);
                }
            }
        }
    }
    let destination=row*output.stride(0)+byte*output.stride(1);output[destination]=value;
}
fn dispatch(client:&Client,n:usize)->CubeCount {
    let blocks=n.div_ceil(128);let (mx,my,_)=client.properties().hardware.max_cube_count;
    let x=blocks.min(mx.min(u16::MAX as u32) as usize).max(1);let y=blocks.div_ceil(x).max(1);
    assert!(y<=my as usize,"byte point dispatch exceeds device limits");CubeCount::Static(x as u32,y as u32,1)
}
impl BytePointOps for CubeBackend {
    fn byte_points(logits:CubeTensor,weights:CubeTensor,outside:CubeTensor,offsets:CubeTensor,bytes:CubeTensor)->(CubeTensor,CubeTensor) {
        let client=logits.client.clone();let n=logits.shape()[0];
        let result=Self::float_empty(bytes.shape(),&logits.device,DType::F32.into());
        let stats=Self::float_empty(Shape::new([n,4]),&logits.device,DType::F32.into());
        if n>0 {forward_kernel::launch(&client,dispatch(&client,n),CubeDim::new_1d(128),
            circuit_address_type([&logits,&weights,&outside,&offsets,&bytes,&result,&stats]),
            logits.into_tensor_arg(),weights.into_tensor_arg(),outside.into_tensor_arg(),offsets.into_tensor_arg(),bytes.into_tensor_arg(),
            result.clone().into_tensor_arg(),stats.clone().into_tensor_arg());}
        (result,stats)
    }
    fn byte_points_backward(logits:CubeTensor,weights:CubeTensor,outside:CubeTensor,offsets:CubeTensor,bytes:CubeTensor,stats:CubeTensor,gradient:CubeTensor)->CubeTensor {
        let client=logits.client.clone();let result=Self::float_empty(logits.shape(),&logits.device,DType::F32.into());
        if logits.shape().num_elements()>0 {backward_kernel::launch(&client,dispatch(&client,logits.shape().num_elements()),CubeDim::new_1d(128),
            circuit_address_type([&logits,&weights,&outside,&offsets,&bytes,&stats,&gradient,&result]),
            logits.into_tensor_arg(),weights.into_tensor_arg(),outside.into_tensor_arg(),offsets.into_tensor_arg(),bytes.into_tensor_arg(),
            stats.into_tensor_arg(),gradient.into_tensor_arg(),result.clone().into_tensor_arg());}result
    }
}
impl<B:Backend+BytePointOps,C:CheckpointStrategy> BytePointOps for Autodiff<B,C> {
    fn byte_points(logits:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,offsets:IntTensor<Self>,bytes:IntTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>) {
        #[derive(Debug)]struct PointsBackward;
        impl<B:Backend+BytePointOps> Backward<B,2> for PointsBackward {
            type State=(B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::IntTensorPrimitive,B::IntTensorPrimitive,B::FloatTensorPrimitive);
            fn backward(self,ops:Ops<Self::State,2>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let gradient=grads.consume::<B>(&ops.node);let (logits,weights,outside,offsets,bytes,stats)=ops.state;
                let value=B::byte_points_backward(logits,weights,outside,offsets,bytes,stats,gradient);
                for parent in ops.parents.into_iter().flatten(){grads.register::<B>(parent.id,value.clone());}
            }
        }
        let nodes=[logits.node(),weights.node()];let logits=logits.into_primitive();let weights=weights.into_primitive();let outside=outside.into_primitive();
        let (result,stats)=B::byte_points(logits.clone(),weights.clone(),outside.clone(),offsets.clone(),bytes.clone());
        let result=match PointsBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((logits,weights,outside,offsets,bytes,stats.clone()),result),
            OpsKind::UnTracked(prep)=>prep.finish(result),
        };(result,Self::from_inner(stats))
    }
    fn byte_points_backward(logits:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,offsets:IntTensor<Self>,bytes:IntTensor<Self>,stats:FloatTensor<Self>,gradient:FloatTensor<Self>)->FloatTensor<Self> {
        Self::from_inner(B::byte_points_backward(Self::inner(logits),Self::inner(weights),Self::inner(outside),offsets,bytes,Self::inner(stats),Self::inner(gradient)))
    }
}
/// CSR offsets partition the requested byte points by distribution row.
pub(crate) fn log_probs(logits:Tensor<2>,weights:Tensor<2>,outside:Tensor<2>,offsets:Tensor<1,Int>,bytes:Tensor<1,Int>)->Tensor<1> {
    assert_eq!(logits.dims(),weights.dims());assert_eq!(logits.dims(),outside.dims());assert_eq!(offsets.dims(),[logits.dims()[0]+1]);
    let (result,_)=<burn::backend::Dispatch as BytePointOps>::byte_points(logits.into_dispatch(),weights.into_dispatch(),outside.into_dispatch(),
        offsets.cast(IntDType::I32).into_dispatch(),bytes.cast(IntDType::I32).into_dispatch());
    Tensor::from_dispatch(result)
}

fn aliases_meta(_boundaries:&TensorSpec,aliases:&TensorSpec,_ranges:&TensorSpec,_owners:&TensorSpec,raw:&TensorSpec)->TensorSpec {
    TensorSpec::new(Shape::new([raw.shape[0],raw.shape[1],aliases.shape[1],2]),DType::I32)
}
#[backend_extension(Cube,Fusion)]
trait BoundaryAliasOps:Backend {
    #[fusion(meta=aliases_meta)]
    fn boundary_aliases(boundaries:IntTensor<Self>,aliases:IntTensor<Self>,ranges:IntTensor<Self>,owners:IntTensor<Self>,raw:IntTensor<Self>)->IntTensor<Self>;
}
#[cube(launch,address_type="dynamic")]
fn aliases_kernel(boundaries:&View<i64>,aliases:&View<i32>,ranges:&View<i32>,owners:&View<i32>,raw:&View<i64>,output:&mut View<i32>) {
    let index=ABSOLUTE_POS as usize;let fields=raw.shape(1);
    if index>=raw.shape(0)*fields{terminate!();}
    let event=index/fields;let field=index%fields;let owner=usize::cast_from(owners[event*owners.stride(0)]);
    let mut lower=usize::cast_from(ranges[owner*ranges.stride(0)]);
    let limit=usize::cast_from(ranges[owner*ranges.stride(0)+ranges.stride(1)]);let mut upper=limit;
    let requested=raw[event*raw.stride(0)+field*raw.stride(1)];
    while lower<upper {
        let middle=lower+(upper-lower)/2;
        if boundaries[middle*boundaries.stride(0)]<requested {lower=middle+1;}else{upper=middle;}
    }
    let mut supported=false;
    if lower<limit {supported=boundaries[lower*boundaries.stride(0)]==requested;}
    for alias in 0..aliases.shape(1) {
        for side in 0..2 {
            let mut value=i32::cast_from(-1i32);
            if supported {value=aliases[lower*aliases.stride(0)+alias*aliases.stride(1)+side*aliases.stride(2)];}
            let destination=event*output.stride(0)+field*output.stride(1)+alias*output.stride(2)+side*output.stride(3);
            output[destination]=value;
        }
    }
}
impl BoundaryAliasOps for CubeBackend {
    fn boundary_aliases(boundaries:CubeTensor,aliases:CubeTensor,ranges:CubeTensor,owners:CubeTensor,raw:CubeTensor)->CubeTensor {
        let client=raw.client.clone();let shape=Shape::new([raw.shape()[0],raw.shape()[1],aliases.shape()[1],2]);
        let output=Self::int_empty(shape,&raw.device,DType::I32.into());let count=raw.shape().num_elements();
        if count>0 {aliases_kernel::launch(&client,dispatch(&client,count),CubeDim::new_1d(128),
            circuit_address_type([&boundaries,&aliases,&ranges,&owners,&raw,&output]),
            boundaries.into_tensor_arg(),aliases.into_tensor_arg(),ranges.into_tensor_arg(),owners.into_tensor_arg(),raw.into_tensor_arg(),
            output.clone().into_tensor_arg());}output
    }
}
/// Exact source aliases for all four raw boundaries, including wide offsets.
pub(crate) fn aliases(boundaries:Tensor<1,Int>,table:Tensor<3,Int>,ranges:Tensor<2,Int>,owners:Tensor<1,Int>,raw:Tensor<2,Int>)->Tensor<4,Int> {
    assert_eq!(raw.dims(),[owners.dims()[0],4]);assert_eq!(raw.dtype(),DType::I64);assert_eq!(boundaries.dtype(),DType::I64);
    Tensor::from_dispatch(<burn::backend::Dispatch as BoundaryAliasOps>::boundary_aliases(
        boundaries.inner().into_dispatch(),table.inner().cast(IntDType::I32).into_dispatch(),
        ranges.inner().cast(IntDType::I32).into_dispatch(),owners.inner().cast(IntDType::I32).into_dispatch(),raw.inner().into_dispatch()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    #[test]
    #[ignore="CUDA mathematical oracle; requires DRE_TEST_GPU=1"]
    fn byte_point_signed_grouped_value_and_vjp_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();
        let logits_host=[0.2f32,-0.7,1.1,9.0, -2.0,0.4,0.0,1.7, 0.0,0.0,0.0,0.0];
        let weights_host=[9.0f32,-3.0,0.7,-1.0, -3.0,9.0,-0.2,0.3, 0.0,0.0,0.0,0.0];
        let outside_host=[0.0f32,0.0,0.0,1.0, 0.0,0.0,1.0,0.0, 1.0,1.0,1.0,1.0];
        let make=|values:&[f32]|Tensor::<2>::from_data(TensorData::new(values.to_vec(),[3,4]),&device);
        let logits=make(&logits_host).require_grad();let weights=make(&weights_host).require_grad();
        let offsets=crate::plan::int(vec![0,2,4,4],[4],&device);
        let choices=[0usize,2,1,3];let cotangent=[0.7f32,-0.4,1.3,-0.2];
        let result=log_probs(logits.clone(),weights.clone(),make(&outside_host),offsets,
            crate::plan::int(choices.iter().map(|&v|v as i32).collect(),[4],&device));
        let actual=result.to_data().try_to_vec_as::<f32>().unwrap();
        let mut expected_gradient=vec![0.0f64;12];
        for row in 0..2 {
            let z=(0..4).filter(|&byte|outside_host[row*4+byte]==0.0)
                .map(|byte|((logits_host[row*4+byte]+weights_host[row*4+byte]) as f64).exp()).sum::<f64>();
            for point in row*2..row*2+2 {
                let expected=(logits_host[row*4+choices[point]]+weights_host[row*4+choices[point]]) as f64-z.ln();
                assert!((actual[point] as f64-expected).abs()<3e-5);
                for byte in 0..4 {if outside_host[row*4+byte]==0.0 {
                    let p=((logits_host[row*4+byte]+weights_host[row*4+byte]) as f64).exp()/z;
                    expected_gradient[row*4+byte]+=cotangent[point] as f64*((if byte==choices[point]{1.0}else{0.0})-p);
                }}
            }
        }
        let gradient=(result*crate::plan::float(cotangent.to_vec(),[4],&device)).sum().backward();
        for input in [&logits,&weights] {
            let actual=input.grad(&gradient).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
            for (&a,&e) in actual.iter().zip(&expected_gradient){assert!((a as f64-e).abs()<3e-5,"{a} != {e}");}
        }
        let empty=log_probs(Tensor::zeros([0,4],&device),Tensor::zeros([0,4],&device),Tensor::zeros([0,4],&device),
            crate::plan::int(vec![0],[1],&device),crate::plan::int(vec![],[0],&device));
        assert_eq!(empty.dims(),[0]);
    }

    #[test]
    #[ignore="CUDA exact wide-address oracle; requires DRE_TEST_GPU=1"]
    fn boundary_aliases_wide_offsets_and_empty_ranges_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));let device=dre_core::gpu_device();
        let wide=i32::MAX as i64+17;
        let boundaries=Tensor::<1,Int>::from_data(TensorData::new(vec![0i64,1,wide,wide+2],[4]),(&device,DType::I64));
        let table=crate::plan::int(vec![0,0,-1,-1, 0,1,1,0, 3,0,-1,-1, 3,2,-1,-1],[4,2,2],&device);
        let ranges=crate::plan::int(vec![0,2,2,4,4,4],[3,2],&device);
        let owners=crate::plan::int(vec![1,0,2],[3],&device);
        let raw=Tensor::<2,Int>::from_data(TensorData::new(vec![wide,wide+1,wide+2,0, 0,1,2,-1, 0,1,wide,wide+2],[3,4]),(&device,DType::I64));
        let actual=aliases(boundaries,table,ranges,owners,raw).to_data().try_to_vec_as::<i32>().unwrap();
        assert_eq!(actual,vec![
            3,0,-1,-1, -1,-1,-1,-1, 3,2,-1,-1, -1,-1,-1,-1,
            0,0,-1,-1, 0,1,1,0, -1,-1,-1,-1, -1,-1,-1,-1,
            -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1]);
    }
}
