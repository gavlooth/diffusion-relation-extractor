//! GPU-exact endpoint identities and native-autodiff role projections.
//! A key is (canonical source id, bits(start-position), bits(end-position),
//! bits(start-byte), bits(end-byte)). Source identity already fixes token equality
//! and packed-document ownership; the other four geometry columns are derived
//! deterministically from these fields. No float-to-integer numeric conversion,
//! probabilistic hash, raw alias collapse, or host candidate transfer is used.
use super::*;
use burn::backend::{fusion::custom::TensorSpec,ops::IntTensorOps};
use burn::cubecl::prelude::*;
use burn::prelude::{Int,Shape,Tensor};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;

fn bits_meta(input:&TensorSpec)->TensorSpec{TensorSpec::new(input.shape.clone(),DType::I32)}
#[backend_extension(Cube,Fusion)]
trait EndpointBitsOps:Backend{
    #[fusion(meta=bits_meta)]
    fn endpoint_bits(input:FloatTensor<Self>)->IntTensor<Self>;
}
#[cube(launch,address_type="dynamic")]
fn bits_kernel(input:&View<f32>,output:&mut View<i32>){
    let index=ABSOLUTE_POS as usize;
    if index>=output.shape(0)*output.shape(1){terminate!();}
    let row=index/output.shape(1);let column=index%output.shape(1);
    output[index]=i32::reinterpret(input[row*input.stride(0)+column*input.stride(1)]);
}
impl EndpointBitsOps for CubeBackend{
    fn endpoint_bits(input:CubeTensor)->CubeTensor{
        assert_eq!(input.dtype,DType::F32,"endpoint identity preserves FP32 geometry bits");
        let output=Self::int_empty(input.shape(),&input.device,IntDType::I32);
        let n=input.shape().num_elements();
        if n>0{
            let client=input.client.clone();let groups=n.div_ceil(128);
            let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"endpoint bits exceed device workgroup limits");
            bits_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(128),
                crate::circuit_log_fused::circuit_address_type([&input,&output]),input.into_tensor_arg(),output.clone().into_tensor_arg());
        }
        output
    }
}
fn bits(input:Tensor<2>)->Tensor<2,Int>{
    Tensor::from_dispatch(<burn::backend::Dispatch as EndpointBitsOps>::endpoint_bits(input.inner().into_dispatch()))
}
fn flags(sorted:Tensor<1,Int>)->Tensor<1,Int>{
    let n=sorted.dims()[0];let device=sorted.device();
    if n==1{return Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32);}
    Tensor::cat(vec![Tensor::<1,Int>::ones([1],&device).cast(IntDType::I32),
        sorted.clone().slice([1..n]).not_equal(sorted.slice([0..n-1])).int().cast(IntDType::I32)],0)
}
struct Group{representatives:Tensor<1,Int>,inverse:Tensor<1,Int>,count:usize}
fn group(keys:Tensor<1,Int>,label:&'static str)->Group{
    let total=keys.dims()[0];let device=keys.device();let (sorted,permutation)=keys.sort_with_indices(0);
    let first=flags(sorted);let groups=crate::gpu_metadata::inclusive_scan(first.clone())-1;
    let count=dre_core::profile::host_readback(label,||(groups.clone().max()+1).to_data().try_to_vec_as::<i64>())
        .expect("GPU endpoint unique count")[0] as usize;
    let starts=crate::gpu_metadata::masked_unique_scatter(groups.clone(),Tensor::<1,Int>::arange(0..total as i64,&device).cast(IntDType::I32),first.greater_elem(0),count,0);
    let representatives=permutation.clone().select(0,starts);
    let inverse=crate::gpu_metadata::unique_int_scatter(permutation.cast(IntDType::I32),groups,total,0);
    Group{representatives,inverse,count}
}
pub(super) struct Projection{
    pub(super) values:Tensor<2>,pub(super) ids:Tensor<2,Int>,
    pub(super) features:Tensor<2>,pub(super) role_counts:[usize;2],
    #[cfg(test)]
    pub(super) feature_ids:Tensor<2,Int>,
}
pub(super) fn project(source:&Tensor<2>,source_ids:&Tensor<2,Int>,addresses:&Tensor<2,Int>,geometry:&Tensor<2>,geometry_weight:&Tensor<2>,role_weights:&[Tensor<2>;2])->Projection{
    let n=addresses.dims()[0];let total=2*n+1;let device=source.device();let h=source.dims()[1];
    assert!(total<=i32::MAX as usize,"endpoint metadata fits i32");
    // Metadata is detached even when callers supplied attached geometry.
    let geometry=geometry.clone().detach();
    let ids=Tensor::cat(vec![source_ids.clone().slice([0..n,0..1]).reshape([n]),source_ids.clone().slice([0..n,1..2]).reshape([n]),
        Tensor::<1,Int>::zeros([1],&device).cast(IntDType::I32)],0);
    let missing=ids.clone().equal_elem(0).reshape([total,1]);
    let primitive=|role:usize|Tensor::cat(vec![geometry.clone().slice([0..n,2*role..2*role+2]),geometry.clone().slice([0..n,4+2*role..6+2*role])],1);
    let primitive=Tensor::cat(vec![primitive(0),primitive(1),Tensor::zeros([1,4],&device)],0).mask_fill(missing.clone(),0.0);
    let raw_bits=bits(primitive.clone());
    let mut rank=ids.clone().cast(IntDType::I64);
    // Rank coordinates before prefix combination, just as the raw tuple union
    // does: mixed-radix products are bounded by total^2, not raw float bits.
    for field in 0..4{
        let column=raw_bits.clone().slice([0..total,field..field+1]).reshape([total]);
        let (sorted,permutation)=column.sort_with_indices(0);
        let field_rank=crate::gpu_metadata::inclusive_scan(flags(sorted))-1;
        let field_rank=crate::gpu_metadata::unique_int_scatter(permutation.cast(IntDType::I32),field_rank,total,0);
        let (sorted,permutation)=(rank*(total+1) as i64+field_rank.cast(IntDType::I64)).sort_with_indices(0);
        let next=crate::gpu_metadata::inclusive_scan(flags(sorted))-1;
        rank=crate::gpu_metadata::unique_int_scatter(permutation.cast(IntDType::I32),next,total,0).cast(IntDType::I64);
    }
    let grouped=group(rank,"endpoint_feature_unique_count");let u=grouped.count;
    let selected=primitive.select(0,grouped.representatives.clone());
    let field=|i|selected.clone().slice([0..u,i..i+1]);
    let sp=field(0);let ep=field(1);let sb=field(2);let eb=field(3);
    let equal=|role:usize|addresses.clone().slice([0..n,4+2*role..5+2*role]).equal(addresses.clone().slice([0..n,5+2*role..6+2*role])).float();
    let equal=Tensor::cat(vec![equal(0),equal(1),Tensor::zeros([1,1],&device)],0).select(0,grouped.representatives.clone());
    let selected_ids=ids.select(0,grouped.representatives);
    let missing=selected_ids.clone().equal_elem(0).reshape([u,1]);
    let endpoint_geometry=Tensor::cat(vec![ep.clone()-sp.clone(),sb.clone(),eb.clone(),eb-sb,sp,ep,equal,Tensor::ones([u,1],&device)],1).mask_fill(missing.clone(),0.0);
    let features=burn::tensor::activation::silu(source.clone().select(0,selected_ids)+endpoint_geometry.matmul(geometry_weight.clone())).mask_fill(missing,0.0);
    assert_eq!(features.dims(),[u,h]);
    let feature_ids:Tensor<2,Int>=Tensor::stack(vec![grouped.inverse.clone().slice([0..n]),grouped.inverse.slice([n..2*n])],1);
    let mut values=Vec::with_capacity(2);let mut role_ids=Vec::with_capacity(2);let mut role_counts=[0;2];let mut offset=0;
    for role in 0..2{
        let ids=feature_ids.clone().slice([0..n,role..role+1]).reshape([n]);
        let keys=Tensor::cat(vec![ids,Tensor::<1,Int>::zeros([1],&device).cast(IntDType::I32)],0);
        let grouped=group(keys.clone(),if role==0{"subject_endpoint_unique_count"}else{"object_endpoint_unique_count"});
        let selected=keys.select(0,grouped.representatives);let count=grouped.count;
        let projected=features.clone().select(0,selected.clone()).matmul(role_weights[role].clone())
            .mask_fill(selected.equal_elem(0).reshape([count,1]),0.0);
        values.push(projected);role_ids.push(grouped.inverse.slice([0..n])+offset as i64);role_counts[role]=count;offset+=count;
    }
    Projection{values:Tensor::cat(values,0),ids:Tensor::stack(role_ids,1),features,role_counts,
        #[cfg(test)]
        feature_ids}
}
