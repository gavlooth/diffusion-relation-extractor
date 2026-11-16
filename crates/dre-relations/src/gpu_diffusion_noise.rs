//! Counter-indexed Gaussian draws. Only stream identities are uploaded; GPU draws
//! and centered-subspace reductions never download annotation state.
//! Two 32-bit counter hashes provide open 23-bit midpoint uniforms in
//! [2^-24, 1-2^-24]; v2 uses a stable near-one logarithm and signed-angle
//! Box–Muller, sharing the ordered f32 expression with the CPU oracle.
use burn::backend::{Backend, TensorMetadata, backend_extension,
    fusion::custom::TensorSpec, ops::FloatTensorOps, tensor::{FloatTensor, IntTensor},
    wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Bool, Int, Shape, Tensor};
use burn::tensor::{DType, IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log_fused::circuit_address_type;

fn normal_meta(template: &TensorSpec, _streams: &TensorSpec, _legal: &TensorSpec) -> (TensorSpec,TensorSpec) {
    (TensorSpec::new(template.shape.clone(),DType::F32),
        TensorSpec::new(Shape::new([template.shape[0],1]),DType::F32))
}
#[backend_extension(Cube, Fusion)]
trait IndexedNormalOps: Backend {
    #[fusion(meta=normal_meta)]
    fn indexed_normal(template: FloatTensor<Self>, streams: IntTensor<Self>, legal: FloatTensor<Self>) -> (FloatTensor<Self>,FloatTensor<Self>);
}
#[cube]
fn mix_word(value: u32) -> u32 {
    let mut x=value;
    x=(x^(x>>16u32))*0x7feb352du32;
    x=(x^(x>>15u32))*0x846ca68bu32;
    x^(x>>16u32)
}
// Native log's absolute error near one can exceed |ln(u)|. For u >= 1/2,
// z is in [-1/3, 0): the positive eight-term atanh polynomial preserves
// the negative sign and has relative truncation error <= (1/3)^16/(17*(1-1/9)).
#[cube]
fn stable_log_uniform(u:f32)->f32 {
    if u>=0.5f32 {
        let z=(u-1.0f32)/(u+1.0f32);
        let square=z*z;
        let polynomial=1.0f32/15.0f32;
        let polynomial=1.0f32/13.0f32+square*polynomial;
        let polynomial=1.0f32/11.0f32+square*polynomial;
        let polynomial=1.0f32/9.0f32+square*polynomial;
        let polynomial=1.0f32/7.0f32+square*polynomial;
        let polynomial=1.0f32/5.0f32+square*polynomial;
        let polynomial=1.0f32/3.0f32+square*polynomial;
        let polynomial=1.0f32+square*polynomial;
        2.0f32*z*polynomial
    } else {
        u.ln()
    }
}
#[cube]
fn signed_angle(v:f32)->f32 {
    // The midpoint subtraction is exact; both rounded extreme products remain
    // strictly inside [-pi, pi], where Vulkan specifies native cosine accuracy.
    6.283185307179586f32*(v-0.5f32)
}
#[cube]
fn normal_from_uniforms(u:f32,v:f32)->f32 {
    let logarithm=stable_log_uniform(u);
    let radius=(-2.0f32*logarithm).sqrt();
    let angle=signed_angle(v);
    // cos(2*pi*v) = -cos(2*pi*(v-1/2)) in real arithmetic.
    -radius*angle.cos()
}
#[cube(launch,address_type="dynamic")]
fn normal_kernel(streams: &View<i32>, legal: &View<f32>, output: &mut View<f32>) {
    let index=ABSOLUTE_POS as usize; let width=output.shape(1);
    if index>=output.shape(0)*width { terminate!(); }
    let row=index/width; let coordinate=index%width;
    let output_index=row*output.stride(0)+coordinate*output.stride(1);
    let base=row*streams.stride(0);
    if streams[base+2*streams.stride(1)]==0 || legal[row*legal.stride(0)+coordinate*legal.stride(1)]==0.0 {
        output[output_index]=0.0;
        terminate!();
    }
    let first=u32::cast_from(streams[base]);
    let second=u32::cast_from(streams[base+streams.stride(1)]);
    let counter=u32::cast_from(coordinate);
    let word1=mix_word(first^mix_word(counter*2u32));
    let word2=mix_word(second^mix_word(counter*2u32+1u32));
    let u=open_uniform(word1);
    let v=open_uniform(word2);
    output[output_index]=normal_from_uniforms(u,v);
}
// Ascending legal-coordinate addition is independent of padded axis length and
// physical packing; a generic padded reduction can change its rounding tree.
#[cube(launch,address_type="dynamic")]
fn mean_kernel(values:&View<f32>,legal:&View<f32>,output:&mut View<f32>) {
    let row=ABSOLUTE_POS as usize;
    if row>=values.shape(0) { terminate!(); }
    let mut sum=0.0f32;let mut count=0.0f32;
    for coordinate in 0..values.shape(1) {
        if legal[row*legal.stride(0)+coordinate*legal.stride(1)]!=0.0 {
            sum+=values[row*values.stride(0)+coordinate*values.stride(1)];count+=1.0;
        }
    }
    let output_index=row*output.stride(0);
    output[output_index]=if count>0.0f32 {sum/count}else{0.0f32};
}
impl IndexedNormalOps for CubeBackend {
    fn indexed_normal(template: CubeTensor, streams: CubeTensor, legal: CubeTensor) -> (CubeTensor,CubeTensor) {
        let output=Self::float_empty(template.shape().clone(),&template.device,DType::F32.into());
        let mean=Self::float_empty(Shape::new([template.shape()[0],1]),&template.device,DType::F32.into());
        let count=output.shape().num_elements();
        if count>0 {
            let client=template.client.clone();
            normal_kernel::launch(&client,dispatch(&client,count),CubeDim::new_1d(256),
                circuit_address_type([&streams,&legal,&output]),streams.into_tensor_arg(),legal.clone().into_tensor_arg(),output.clone().into_tensor_arg());
            mean_kernel::launch(&client,dispatch(&client,template.shape()[0]),CubeDim::new_1d(256),
                circuit_address_type([&output,&legal,&mean]),output.clone().into_tensor_arg(),legal.into_tensor_arg(),mean.clone().into_tensor_arg());
        }
        (output,mean)
    }
}
fn dispatch(client:&Client,count:usize)->CubeCount {
    let groups=count.div_ceil(256);let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
    let x=groups.min(max_x.min(u16::MAX as u32) as usize).max(1);let y=groups.div_ceil(x).max(1);
    assert!(y<=max_y as usize,"indexed Gaussian dispatch exceeds device limits");
    CubeCount::Static(x as u32,y as u32,1)
}
fn mix64(mut x: u64) -> u64 {
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x^(x>>31)
}
/// Identity has no physical owner, packing width, thread, or padding coordinate.
pub(crate) fn stream(seed:u64, occurrence:u64, logical_slot:usize, field:usize,
    source:usize, destination:usize, purpose:usize) -> [u32;2] {
    let mut key=mix64(seed^0x79be7e49b6a6ca33);
    for value in [occurrence,logical_slot as u64,field as u64,source as u64,destination as u64,purpose as u64] {
        key=mix64(key^mix64(value.wrapping_add(0x9e3779b97f4a7c15)));
    }
    [key as u32,(key>>32) as u32]
}
fn scalar_mix(mut x:u32)->u32 {
    x=(x^(x>>16)).wrapping_mul(0x7feb352d);x=(x^(x>>15)).wrapping_mul(0x846ca68b);x^(x>>16)
}
#[cube]
fn open_uniform(word:u32)->f32 {
    // Exact power-of-two multiplication preserves the open midpoint even on
    // devices where division is only guaranteed within 2.5 ULP.
    ((word>>9u32) as f32+0.5f32)*1.1920928955078125e-7f32
}
/// CPU oracle with the device's finite uniforms and ordered f32 operations.
pub fn normal_oracle(stream:[u32;2], coordinate:usize)->f32 {
    let counter=coordinate as u32;
    let first=scalar_mix(stream[0]^scalar_mix(counter.wrapping_mul(2)));
    let second=scalar_mix(stream[1]^scalar_mix(counter.wrapping_mul(2).wrapping_add(1)));
    let u=open_uniform(first);let v=open_uniform(second);
    normal_from_uniforms(u,v)
}
pub(crate) fn normal(template:Tensor<2>, streams:&[[u32;2]], enabled:&[bool],legal:Tensor<2,Bool>)->Tensor<2> {
    let template=template.inner();let legal=legal.float().inner();let shape=template.dims();let rows=shape[0];
    assert_eq!(rows,streams.len());assert_eq!(rows,enabled.len());
    let device=template.device();
    if !enabled.iter().any(|&enabled|enabled) { return Tensor::zeros(shape,&device); }
    #[cfg(any(test,feature="cpu-oracle"))]
    if device==burn::tensor::Device::ndarray() {
        let width=shape[1];
        let mask=legal.to_data().try_to_vec_as::<f32>().expect("CPU legal support metadata");
        let mut values=vec![0.0f32;rows*width];
        for row in 0..rows {
            if !enabled[row] { continue; }
            let mut sum=0.0f32;let mut count=0usize;
            for coordinate in 0..width { let index=row*width+coordinate;if mask[index]!=0.0 {
                values[index]=normal_oracle(streams[row],coordinate);sum+=values[index];count+=1;
            }}
            let mean=sum/count as f32;
            for coordinate in 0..width { let index=row*width+coordinate;if mask[index]!=0.0 { values[index]-=mean; } }
        }
        return crate::plan::float(values,shape,&device);
    }
    let keys=Tensor::<2,Int>::from_data(burn::tensor::TensorData::new(
        streams.iter().zip(enabled).flat_map(|(key,&enabled)|[key[0] as i32,key[1] as i32,i32::from(enabled)]).collect::<Vec<_>>(),
        [rows,3]),&device).cast(IntDType::I32);
    let (values,mean)=<burn::backend::Dispatch as IndexedNormalOps>::indexed_normal(template.into_dispatch(),keys.into_dispatch(),legal.clone().into_dispatch());
    (Tensor::<2>::from_dispatch(values)-Tensor::<2>::from_dispatch(mean)).mask_fill(legal.equal_elem(0.0),0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn midpoint_uniforms_are_open_without_clamping() {
        assert_eq!(open_uniform(0),2.0f32.powi(-24));
        assert_eq!(open_uniform(u32::MAX),1.0f32-2.0f32.powi(-24));
        assert_eq!(open_uniform(511),open_uniform(0));
        assert_ne!(open_uniform(512),open_uniform(0));
        let epsilon=2.0f64.powi(-24);
        let log_budget=128.0*epsilon/(1.0-128.0*epsilon);
        for u in [open_uniform(0),open_uniform(512),open_uniform(0x7fff_ffff),
            0.5f32,open_uniform(0x8000_0000),open_uniform(u32::MAX-512),open_uniform(u32::MAX)] {
            let logarithm=stable_log_uniform(u);
            let exact=f64::from(u).ln();
            assert!(logarithm.is_finite() && logarithm<0.0);
            assert!((f64::from(logarithm)-exact).abs()<=log_budget*exact.abs());
            assert!((-2.0f32*logarithm).sqrt().is_finite());
            for v in [open_uniform(0),open_uniform(0x7fff_ffff),
                open_uniform(0x8000_0000),open_uniform(u32::MAX)] {
                let angle=signed_angle(v);
                assert!(f64::from(angle).abs()<std::f64::consts::PI);
                assert!(normal_from_uniforms(u,v).is_finite());
            }
        }
        let tail_bound=(1.0f64/3.0).powi(16)/(17.0*(1.0-1.0/9.0));
        assert!(tail_bound<1.6e-9);
    }
    #[test] fn indexed_normals_are_finite_and_identity_separated() {
        let a=stream(7,11,3,2,12,4,9);let b=stream(7,11,3,2,12,4,10);
        let values=(0..20000).map(|i|normal_oracle(a,i) as f64).collect::<Vec<_>>();
        let mean=values.iter().sum::<f64>()/values.len() as f64;
        let variance=values.iter().map(|x|(x-mean).powi(2)).sum::<f64>()/values.len() as f64;
        assert!(values.iter().all(|x|x.is_finite()));assert!(mean.abs()<0.04);assert!((variance-1.0).abs()<0.06);
        assert_ne!(normal_oracle(a,0).to_bits(),normal_oracle(b,0).to_bits());
    }
    #[test]
    fn centered_noise_has_projector_covariance() {
        let n=4;let samples=12000;let mut mean=[0.0f64;4];let mut second=[[0.0f64;4];4];
        for sample in 0..samples {
            let key=stream(7,sample as u64,0,1,12,5,3);
            let mut values=std::array::from_fn::<_,4,_>(|coordinate|normal_oracle(key,coordinate) as f64);
            let center=values.iter().sum::<f64>()/n as f64;
            for value in &mut values {*value-=center;}
            for i in 0..n {mean[i]+=values[i]/samples as f64;for j in 0..n {second[i][j]+=values[i]*values[j]/samples as f64;}}
        }
        for i in 0..n {assert!(mean[i].abs()<0.035);for j in 0..n {
            let expected=if i==j {0.75}else{-0.25};
            assert!((second[i][j]-mean[i]*mean[j]-expected).abs()<0.045);
        }}
    }
    fn padding_case(device:&burn::prelude::Device) {
        let keys=[stream(11,17,0,2,12,5,3),stream(11,19,1,3,12,5,3)];
        let legal=crate::plan::boolean(vec![true;8],[2,4],device);
        let values=normal(Tensor::zeros([2,4],device),&keys,&[true,false],legal).to_data().try_to_vec_as::<f32>().unwrap();
        let padded=crate::plan::boolean((0..20).map(|i|i%10<4).collect(),[2,10],device);
        let other=normal(Tensor::zeros([2,10],device),&keys,&[true,false],padded).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(&values[..4],&other[..4]);assert_eq!(&values[4..],&[0.0;4]);assert_eq!(&other[4..],&[0.0;16]);
        let mean=(0..4).map(|coordinate|normal_oracle(keys[0],coordinate)).sum::<f32>()/4.0;
        for coordinate in 0..4 {
            let expected=normal_oracle(keys[0],coordinate)-mean;
            assert!((values[coordinate]-expected).abs()<2e-6*(1.0+expected.abs()));
        }
    }
    #[test] fn centered_device_rng_ignores_padding_and_disabled_rows() {padding_case(&burn::prelude::Device::cpu());}
    #[test]
    #[ignore="GPU backend; requires DRE_TEST_GPU=1"]
    fn centered_gpu_rng_matches_finite_cpu_oracle() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));padding_case(&dre_core::gpu_device());
    }
}
