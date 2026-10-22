//! Head split/merge and the exact masked cross-attention used by the sparse global-attention layers
//! ([`crate::sparse_global_attention`], spec §4.1):
//!
//! ```text
//! read = softmax(Q Kᵀ / √head_dim + mask) V,     q: [B, H, C, Dh],   k, v: [B, H, T, Dh]
//! ```
//!
//! over **all** positions of the row; positions of other documents packed into the same row and padding
//! positions are masked to `-inf` before the softmax. Query length is the slot chunk size `C`.

use burn::prelude::*;
use burn::tensor::activation::softmax;
use burn::tensor::DType;

/// Projection-like matrix products keep the annotation simplex and downstream reductions in FP32.
pub(crate) fn mixed_matmul<const D: usize>(lhs: Tensor<D>, rhs: Tensor<D>, mixed: bool) -> Tensor<D> {
    if mixed {
        lhs.cast(DType::BF16).matmul(rhs.cast(DType::BF16)).cast(DType::F32)
    } else {
        lhs.matmul(rhs)
    }
}

/// `[B, T, heads·head_dim] -> [B, heads, T, head_dim]`.
pub fn split_heads(x: Tensor<3>, heads: usize) -> Tensor<4> {
    let [b, t, width] = x.dims();
    x.reshape([b, t, heads, width / heads]).swap_dims(1, 2)
}

/// `[B, heads, T, head_dim] -> [B, T, heads·head_dim]`.
pub fn merge_heads(x: Tensor<4>) -> Tensor<3> {
    let [b, heads, t, head_dim] = x.dims();
    x.swap_dims(1, 2).reshape([b, t, heads * head_dim])
}

/// Exact masked attention of `q: [B, H, C, Dh]` over `k, v: [B, H, T, Dh]`; `outside: [B, C, T]` is `true`
/// for keys a query must not see. Every query row must keep at least one key.
pub fn exact_read(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<4> {
    read_weights(q, k, outside).matmul(v.cast(DType::F32))
}

fn materialized_read_mask(outside:Tensor<3,Bool>,shape:[usize;4])->Tensor<4,Bool> {
    debug_assert_eq!(outside.dims(),[shape[0],shape[2],shape[3]]);
    // Keep the same full mask for forward and backward, without zero-stride head broadcasts.
    // Flattening repeated query/key blocks forces physical storage; restoring shape is a view.
    outside.unsqueeze_dim::<4>(1).expand(shape)
        .reshape([shape.iter().product::<usize>()]).reshape(shape)
}

/// Exact FP32 attention weights, `[B, H, C, T]` (masked keys get exactly 0). The slot-chunk axis is not a
/// second token axis; scores are materialized per chunk as counted by spec §6.6.
pub fn read_weights(q: Tensor<4>, k: Tensor<4>, outside: Tensor<3, Bool>) -> Tensor<4> {
    let [b, heads, c, head_dim] = q.dims();
    let t = k.dims()[2];
    let scores = q.cast(DType::F32).matmul(k.cast(DType::F32).swap_dims(2, 3)).mul_scalar(1.0 / (head_dim as f64).sqrt());
    let mask = materialized_read_mask(outside,[b,heads,c,t]);
    softmax(scores.mask_fill(mask, f32::NEG_INFINITY), 3)
}

#[cfg(test)]
mod mask_tests {
    use super::*;
    const B:usize=2;
    const H:usize=8;
    const C:usize=3;
    const T:usize=5;
    const D:usize=64;
    fn outside_values()->Vec<bool> {
        let ranges=[[(0,2),(2,5),(2,5)],[(0,3),(0,3),(3,5)]];
        let mut values=Vec::with_capacity(B*C*T);
        for row in ranges {for (first,end) in row {for token in 0..T {
            values.push(token<first||token>=end);
        }}}
        values
    }
    fn dense_mask_values()->Vec<bool> {
        let outside=outside_values();
        let mut values=Vec::with_capacity(B*H*C*T);
        for row in 0..B {for _head in 0..H {for query in 0..C {for token in 0..T {
            values.push(outside[(row*C+query)*T+token]);
        }}}}
        values
    }
    fn mask(device:&Device)->Tensor<3,Bool> {
        Tensor::from_data(TensorData::new(outside_values(),[B,C,T]),device)
    }
    fn input_values(field:usize)->Vec<f32> {
        let positions=if field==0 {C}else{T};
        (0..B*positions*H*D).map(|index|((index*11+field*37+3) as f32*0.0031).sin()/5.0).collect()
    }
    fn host<const R:usize>(tensor:&Tensor<R>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
    fn close(actual:&[f32],expected:&[f32],name:&str) {
        assert_eq!(actual.len(),expected.len());
        for (index,(&actual,&expected)) in actual.iter().zip(expected).enumerate() {
            assert!(actual.is_finite()&&expected.is_finite());
            assert!((actual-expected).abs()<2e-5+5e-4*expected.abs(),"{name}[{index}] {actual} != {expected}");
        }
    }
    fn snapshot(device:&Device,reference:bool)->(Vec<f32>,[Vec<f32>;3]) {
        // Match production's projected [B,C/T,H,D] buffers followed by transposed head views.
        let inputs:[Tensor<4>;3]=std::array::from_fn(|field| {
            let positions=if field==0 {C}else{T};
            Tensor::from_data(TensorData::new(input_values(field),[B,positions,H,D]),device).require_grad()
        });
        let view=|field:usize|inputs[field].clone().swap_dims(1,2);
        let output=if reference {
            let dense=Tensor::<4,Bool>::from_data(TensorData::new(dense_mask_values(),[B,H,C,T]),device);
            softmax((view(0).matmul(view(1).swap_dims(2,3))/(D as f64).sqrt())
                .mask_fill(dense,f32::NEG_INFINITY),3).matmul(view(2))
        }else{exact_read(view(0),view(1),view(2),mask(device))};
        let values=host(&output);
        assert!(values.iter().all(|value|value.is_finite()));
        let weights=Tensor::from_data(TensorData::new((0..B*H*C*D)
            .map(|index|((index%17) as f32-5.0)/7.0).collect::<Vec<_>>(),[B,H,C,D]),device);
        let gradients=(output*weights).sum().backward();
        let gradients=std::array::from_fn(|field| {
            let values=host(&inputs[field].grad(&gradients).unwrap());
            assert!(values.iter().all(|value|value.is_finite()));
            assert!(values.iter().any(|value|value.abs()>1e-8));
            values
        });
        (values,gradients)
    }
    fn independent_f64_values()->Vec<f32> {
        let query=input_values(0);let key=input_values(1);let value=input_values(2);let outside=outside_values();
        let mut output=vec![0.0f32;B*H*C*D];
        for row in 0..B {for head in 0..H {for slot in 0..C {
            let mut scores=[f64::NEG_INFINITY;T];
            for token in 0..T {
                if outside[(row*C+slot)*T+token] {continue;}
                scores[token]=(0..D).map(|column| {
                    f64::from(query[((row*C+slot)*H+head)*D+column])
                        *f64::from(key[((row*T+token)*H+head)*D+column])
                }).sum::<f64>()/(D as f64).sqrt();
            }
            let maximum=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
            let mass=scores.map(|score|(score-maximum).exp());
            let total=mass.iter().sum::<f64>();
            for column in 0..D {
                output[((row*H+head)*C+slot)*D+column]=(0..T).map(|token|
                    mass[token]/total*f64::from(value[((row*T+token)*H+head)*D+column])).sum::<f64>() as f32;
            }
        }}}
        output
    }
    fn compare_reads(device:&Device) {
        let actual=snapshot(device,false);let expected=snapshot(device,true);
        close(&actual.0,&expected.0,"dense-mask tensor oracle");
        close(&actual.0,&independent_f64_values(),"independent f64 read");
        for field in 0..3 {close(&actual.1[field],&expected.1[field],"query/key/value gradient");}
    }
    #[test]
    fn exp004_s1_s2_eight_head_masks_are_dense_and_read_gradients_match_oracle_cpu() {
        let device=Device::ndarray();
        let outside=materialized_read_mask(mask(&device),[B,H,C,T]);
        assert_eq!(outside.to_data().try_to_vec_as::<bool>().unwrap(),dense_mask_values());
        let primitive=outside.try_into_primitive::<burn::backend::NdArray>().expect("NdArray bool primitive");
        let burn::backend::ndarray::NdArrayTensor::Bool(storage)=primitive else {panic!("expected bool storage");};
        assert_eq!(storage.view().strides(),&[(H*C*T) as isize,(C*T) as isize,T as isize,1]);
        compare_reads(&device.autodiff());
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_cuda_s1_s2_dense_masks_preserve_full_read_values_and_gradients() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        use burn::backend::{fusion::Fusion,wgpu::CubeBackend};
        let device=dre_core::gpu_device().autodiff();
        let outside=materialized_read_mask(mask(&device),[B,H,C,T]);
        let fused=outside.clone().inner().try_into_primitive::<Fusion<CubeBackend>>().expect("fused Cube bool mask");
        let physical=fused.client.clone().resolve_tensor_bool::<CubeBackend>(fused);
        assert_eq!(physical.meta.strides().to_vec(),vec![H*C*T,C*T,T,1]);
        assert!(physical.is_contiguous());
        assert!(physical.handle.size() as usize>=B*H*C*T*physical.dtype.size());
        assert_eq!(outside.to_data().try_to_vec_as::<bool>().unwrap(),dense_mask_values());
        compare_reads(&device);
    }
}
