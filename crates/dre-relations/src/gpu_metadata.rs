//! GPU unique-destination packing for metadata and differentiable values.
//!
//! Native rank-one select-assign serializes all updates in one worker. These
//! callers already prove unique live destinations, so masked direct writes need
//! neither that serial traversal nor an invalid-row sink or reduction atomics.
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::custom::TensorSpec,ops::{IntTensorOps,FloatTensorOps},tensor::{IntTensor,FloatTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Bool,Int,Shape,Tensor};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;

fn scatter_meta(_indices:&TensorSpec,_values:&TensorSpec,_live:&TensorSpec,length:&usize,_fill:&i32,_masked:&bool)->TensorSpec {
    TensorSpec::new(Shape::new([*length]),DType::I32)
}
#[backend_extension(Cube,Fusion)]
pub(crate) trait MetadataScatterOps:Backend {
    #[fusion(meta = scatter_meta)]
    fn metadata_scatter(indices:IntTensor<Self>,values:IntTensor<Self>,live:IntTensor<Self>,length:usize,fill:i32,masked:bool)->IntTensor<Self>;
}

#[cube(launch,address_type = "dynamic")]
fn scatter_kernel(indices:&View<i32>,values:&View<i32>,live:&View<i32>,output:&mut View<i32>,#[comptime] masked:bool) {
    let row=ABSOLUTE_POS as usize;
    if row>=indices.shape(0) {terminate!();}
    // Do not read an invalid destination or value, much less write a zero to a
    // shared sink. Only caller-proven unique live destinations reach this store.
    if comptime!(masked) {if live[row*live.stride(0)]==0i32 {terminate!();}}
    let destination=usize::cast_from(indices[row*indices.stride(0)]);
    let target=destination*output.stride(0);
    output[target]=values[row*values.stride(0)];
}
impl MetadataScatterOps for CubeBackend {
    fn metadata_scatter(indices:CubeTensor,values:CubeTensor,live:CubeTensor,length:usize,fill:i32,masked:bool)->CubeTensor {
        let elements=indices.shape()[0];
        let output=if !masked&&elements==length {
            // Unique in-range destinations form a permutation in this case;
            // every output is written, so initialization would be dead work.
            Self::int_empty(Shape::new([length]),&indices.device,IntDType::I32)
        }else{Self::int_full(Shape::new([length]),fill.into(),&indices.device,IntDType::I32)};
        if elements>0&&length>0 {
            let client=indices.client.clone();
            let groups=elements.div_ceil(128);
            let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);
            let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"metadata scatter exceeds device workgroup limits");
            scatter_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(128),
                circuit_address_type([&indices,&values,&live,&output]),indices.into_tensor_arg(),values.into_tensor_arg(),
                live.into_tensor_arg(),output.clone().into_tensor_arg(),masked);
        }
        output
    }
}

/// Write each live I32 metadata row to its unique destination. The caller must
/// guarantee live destination bounds/uniqueness and I32-representable values.
/// Invalid rows may contain arbitrary addresses and values: neither is read.
/// Unwritten output positions contain `fill`; no device data is downloaded.
pub(crate) fn masked_unique_scatter(indices:Tensor<1,Int>,values:Tensor<1,Int>,live:Tensor<1,Bool>,length:usize,fill:i32)->Tensor<1,Int> {
    let n=indices.dims()[0];assert_eq!(values.dims(),[n]);assert_eq!(live.dims(),[n]);
    assert!(n<=i32::MAX as usize&&length<=i32::MAX as usize,"metadata scatter fits i32");
    let result=<burn::backend::Dispatch as MetadataScatterOps>::metadata_scatter(
        indices.inner().cast(IntDType::I32).into_dispatch(),values.inner().cast(IntDType::I32).into_dispatch(),
        live.inner().int().cast(IntDType::I32).into_dispatch(),length,fill,true);
    Tensor::from_dispatch(result)
}

/// Unmasked unique metadata writes, sharing the same kernel without constructing
/// an all-true mask. Full permutations also avoid an unused output fill.
pub(crate) fn unique_int_scatter(indices:Tensor<1,Int>,values:Tensor<1,Int>,length:usize,fill:i32)->Tensor<1,Int> {
    let n=indices.dims()[0];assert_eq!(values.dims(),[n]);
    assert!(n<=i32::MAX as usize&&length<=i32::MAX as usize,"metadata scatter fits i32");
    let device=indices.device();
    let result=<burn::backend::Dispatch as MetadataScatterOps>::metadata_scatter(
        indices.inner().cast(IntDType::I32).into_dispatch(),values.inner().cast(IntDType::I32).into_dispatch(),
        Tensor::<1,Int>::zeros([0],&device).inner().cast(IntDType::I32).into_dispatch(),length,fill,false);
    Tensor::from_dispatch(result)
}

fn float_scatter_meta(_values:&TensorSpec,_indices:&TensorSpec,length:&usize,_fill:&f32)->TensorSpec{
    TensorSpec::new(Shape::new([*length]),DType::F32)
}
#[backend_extension(Cube,Autodiff,Fusion)]
pub(crate) trait UniqueFloatScatterOps:Backend {
    #[fusion(meta = float_scatter_meta)]
    fn unique_float_scatter(values:FloatTensor<Self>,indices:IntTensor<Self>,length:usize,fill:f32)->FloatTensor<Self>;
}

#[cube(launch,address_type = "dynamic")]
fn float_scatter_kernel(values:&View<f32>,indices:&View<i32>,output:&mut View<f32>){
    let row=ABSOLUTE_POS as usize;
    if row>=indices.shape(0){terminate!();}
    let destination=usize::cast_from(indices[row*indices.stride(0)]);
    let target=destination*output.stride(0);
    output[target]=values[row*values.stride(0)];
}
impl UniqueFloatScatterOps for CubeBackend {
    fn unique_float_scatter(values:CubeTensor,indices:CubeTensor,length:usize,fill:f32)->CubeTensor{
        let elements=indices.shape()[0];
        let output=if elements==length{
            Self::float_empty(Shape::new([length]),&values.device,values.dtype.into())
        }else{Self::float_full(Shape::new([length]),fill.into(),&values.device,values.dtype.into())};
        if elements>0&&length>0{
            let client=values.client.clone();let groups=elements.div_ceil(128);
            let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"unique float scatter exceeds device workgroup limits");
            float_scatter_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(128),
                circuit_address_type([&values,&indices,&output]),values.into_tensor_arg(),indices.into_tensor_arg(),
                output.clone().into_tensor_arg());
        }
        output
    }
}
impl<B:Backend+UniqueFloatScatterOps,C:CheckpointStrategy> UniqueFloatScatterOps for Autodiff<B,C>{
    fn unique_float_scatter(values:FloatTensor<Self>,indices:IntTensor<Self>,length:usize,fill:f32)->FloatTensor<Self>{
        #[derive(Debug)]struct UniqueScatterBackward;
        impl<B:Backend> Backward<B,1> for UniqueScatterBackward{
            type State=IntTensor<B>;
            fn backward(self,ops:Ops<Self::State,1>,grads:&mut Gradients,_checkpointer:&mut Checkpointer){
                let gradient=grads.consume::<B>(&ops.node);
                let [parent]=ops.parents;
                if let Some(parent)=parent{
                    // The destination map is injective. Each input's adjoint
                    // is one output gather, not a generic select-backward sort.
                    grads.register::<B>(parent.id,B::float_select(gradient,0,ops.state));
                }
            }
        }
        let parent=values.node();
        let result=B::unique_float_scatter(values.into_primitive(),indices.clone(),length,fill);
        match UniqueScatterBackward.prepare::<C>([parent]).compute_bound().stateful(){
            OpsKind::Tracked(prep)=>prep.finish(indices,result),
            OpsKind::UnTracked(prep)=>prep.finish(result),
        }
    }
}

/// FP32 writes to caller-proven unique in-range destinations. Unwritten values
/// equal the constant `fill` (including -inf); only `values` is differentiable.
pub(crate) fn unique_scatter(values:Tensor<1>,indices:Tensor<1,Int>,length:usize,fill:f32)->Tensor<1>{
    let n=values.dims()[0];assert_eq!(indices.dims(),[n]);assert_eq!(values.dtype(),DType::F32);
    assert!(n<=i32::MAX as usize&&length<=i32::MAX as usize,"unique float scatter fits i32");
    let result=<burn::backend::Dispatch as UniqueFloatScatterOps>::unique_float_scatter(values.into_dispatch(),
        indices.inner().cast(IntDType::I32).into_dispatch(),length,fill);
    Tensor::from_dispatch(result)
}
