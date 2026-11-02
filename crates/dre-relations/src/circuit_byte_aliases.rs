//! Integer GPU lookup for exact raw boundaries and unique conditioning CSR.
use burn::backend::{Backend,TensorMetadata,backend_extension,
    fusion::custom::TensorSpec,ops::IntTensorOps,tensor::IntTensor,wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor,Int};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;
fn dispatch(client:&Client,n:usize)->CubeCount {
    let blocks=n.div_ceil(128);let (mx,my,_)=client.properties().hardware.max_cube_count;
    let x=blocks.min(mx.min(u16::MAX as u32) as usize).max(1);let y=blocks.div_ceil(x).max(1);
    assert!(y<=my as usize,"byte point dispatch exceeds device limits");CubeCount::Static(x as u32,y as u32,1)
}
fn aliases_meta(_boundaries:&TensorSpec,aliases:&TensorSpec,_ranges:&TensorSpec,_owners:&TensorSpec,raw:&TensorSpec)->TensorSpec {
    TensorSpec::new(Shape::new([raw.shape[0],raw.shape[1],aliases.shape[1],2]),DType::I32)
}
fn offsets_meta(_keys:&TensorSpec,groups:&usize,_scale:&usize)->TensorSpec {
    TensorSpec::new(Shape::new([groups+1]),DType::I32)
}
#[backend_extension(Cube,Fusion)]
trait BoundaryAliasOps:Backend {
    #[fusion(meta=aliases_meta)]
    fn boundary_aliases(boundaries:IntTensor<Self>,aliases:IntTensor<Self>,ranges:IntTensor<Self>,owners:IntTensor<Self>,raw:IntTensor<Self>)->IntTensor<Self>;
    #[fusion(meta=offsets_meta)]
    fn condition_offsets(keys:IntTensor<Self>,groups:usize,scale:usize)->IntTensor<Self>;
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
#[cube(launch,address_type="dynamic")]
fn offsets_kernel(keys:&View<i64>,output:&mut View<i32>,#[comptime] scale:usize) {
    let group=ABSOLUTE_POS as usize;if group>=output.shape(0){terminate!();}
    let threshold=i64::cast_from(group)*i64::cast_from(scale);
    let mut first=usize::cast_from(0u32);let mut last=keys.shape(0);
    while first<last {
        let middle=first+(last-first)/2;
        if keys[middle*keys.stride(0)]<threshold {first=middle+1;}else{last=middle;}
    }
    let destination=group*output.stride(0);output[destination]=i32::cast_from(first);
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
    fn condition_offsets(keys:CubeTensor,groups:usize,scale:usize)->CubeTensor {
        let client=keys.client.clone();
        let output=Self::int_empty(Shape::new([groups+1]),&keys.device,DType::I32.into());
        offsets_kernel::launch(&client,dispatch(&client,groups+1),CubeDim::new_1d(128),
            circuit_address_type([&keys,&output]),keys.into_tensor_arg(),output.clone().into_tensor_arg(),scale);
        output
    }
}
/// Exact source aliases for all four raw boundaries, including wide offsets.
pub(crate) fn aliases(boundaries:Tensor<1,Int>,table:Tensor<3,Int>,ranges:Tensor<2,Int>,owners:Tensor<1,Int>,raw:Tensor<2,Int>)->Tensor<4,Int> {
    assert_eq!(raw.dims(),[owners.dims()[0],4]);assert_eq!(raw.dtype(),DType::I64);assert_eq!(boundaries.dtype(),DType::I64);
    Tensor::from_dispatch(<burn::backend::Dispatch as BoundaryAliasOps>::boundary_aliases(
        boundaries.inner().into_dispatch(),table.inner().cast(IntDType::I32).into_dispatch(),
        ranges.inner().cast(IntDType::I32).into_dispatch(),owners.inner().cast(IntDType::I32).into_dispatch(),raw.inner().into_dispatch()))
}

pub(crate) fn group_offsets(keys:Tensor<1,Int>,groups:usize,scale:usize)->Tensor<1,Int> {
    assert_eq!(keys.dtype(),DType::I64);
    Tensor::from_dispatch(<burn::backend::Dispatch as BoundaryAliasOps>::condition_offsets(keys.inner().into_dispatch(),groups,scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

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
