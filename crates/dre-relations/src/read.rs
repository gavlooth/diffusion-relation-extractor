//! Head split/merge and the exact masked cross-attention used by the sparse global-attention layers
//! ([`crate::sparse_global_attention`], spec §4.1):
//!
//! ```text
//! read = softmax(Q Kᵀ / √head_dim + mask) V,     q: [B, H, C, Dh],   k, v: [B, H, T, Dh]
//! ```
//!
//! over **all** positions of the row; positions of other documents packed into the same row and padding
//! positions are masked to `-inf` before the softmax. Query length is the slot chunk size `C`.
//!
//! The vendored autodiff softmax shares its output probabilities with the value
//! product and reconstructs its Jacobian-vector product during backward. It does
//! not retain an additional graph of shifted scores, exponentials and row sums.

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
            super::normalization_tests::reference((view(0).matmul(view(1).swap_dims(2,3))/(D as f64).sqrt())
                .mask_fill(dense,f32::NEG_INFINITY),3,false).matmul(view(2))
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

#[cfg(test)]
mod normalization_tests {
    use super::*;
    use burn::tensor::activation::log_softmax;

    // The pre-compact ActivationOps implementation, kept as an independent
    // arithmetic graph for forward/backward comparisons.
    pub(super) fn reference<const R:usize>(input:Tensor<R>,dim:usize,logarithmic:bool)->Tensor<R> {
        let maximum=input.clone().inner().max_dim(dim);
        let shifted=input-maximum;
        if logarithmic {
            let total=shifted.clone().exp().sum_dim(dim).log();
            shifted-total
        }else{
            let exponential=shifted.exp();
            let total=exponential.clone().sum_dim(dim);
            exponential/total
        }
    }

    fn host<const R:usize>(tensor:&Tensor<R>)->Vec<f32> {
        tensor.to_data().try_to_vec_as::<f32>().unwrap()
    }

    fn compare(device:&Device) {
        for logarithmic in [false,true] {for dim in 0..3 {for zero_mass in [false,true] {for scale in [0.17,23.0] {
            let inputs:[Tensor<3>;2]=std::array::from_fn(|_|Tensor::from_data(TensorData::new(
                (0..24).map(|index|if index%7==0 {f32::NEG_INFINITY}else{
                    ((index*13%17) as f32-8.0)*scale
                }).collect::<Vec<_>>(),[2,3,4]),device).require_grad());
            let outputs:[Tensor<3>;2]=std::array::from_fn(|index| {
                // Exercise a noncontiguous input and each normalization axis.
                let input=inputs[index].clone().swap_dims(0,2);
                let input=if zero_mass {
                    let mut shape=input.dims();shape[dim]=1;
                    let mut absent=vec![false;shape.iter().product()];
                    absent[0]=true;
                    let absent=Tensor::<3,Bool>::from_data(TensorData::new(absent,shape),device).expand(input.dims());
                    input.mask_fill(absent,f32::NEG_INFINITY)
                }else{input};
                let absent=input.clone().max_dim(dim).equal_elem(f32::NEG_INFINITY).expand(input.dims());
                let input=input.mask_fill(absent.clone(),0.0);
                let output=if index==0 {
                    if logarithmic {log_softmax(input,dim)}else{softmax(input,dim)}
                }else{reference(input,dim,logarithmic)};
                output.mask_fill(absent,if logarithmic {f32::NEG_INFINITY}else{0.0})
            });
            let actual=host(&outputs[0]);let expected=host(&outputs[1]);
            for (&actual,&expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.to_bits(),expected.to_bits(),"normalization values changed");
            }
            let gradients:Vec<_>=outputs.into_iter().map(|output| {
                let shape=output.dims();
                let weights=Tensor::from_data(TensorData::new((0..24)
                    .map(|index|((index*11%19) as f32-9.0)/7.0).collect::<Vec<_>>(),shape),device);
                let absent=output.clone().is_finite().bool_not();
                (output.mask_fill(absent,0.0)*weights).sum().backward()
            }).collect();
            let actual=host(&inputs[0].grad(&gradients[0]).unwrap());
            let expected=host(&inputs[1].grad(&gradients[1]).unwrap());
            for (&actual,&expected) in actual.iter().zip(&expected) {
                assert!(actual.is_finite()&&expected.is_finite());
                assert!((actual-expected).abs()<3e-6+3e-5*expected.abs(),
                    "logarithmic={logarithmic}, dim={dim}, zero_mass={zero_mass}: {actual} != {expected}");
            }
        }}}}
    }

    #[test]
    fn a5_compact_normalizations_match_old_values_masks_zero_mass_and_gradients_cpu() {
        compare(&Device::ndarray().autodiff());
        compare(&Device::ndarray().autodiff().gradient_checkpointing());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn a5_compact_normalizations_match_old_values_masks_zero_mass_and_gradients_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        compare(&dre_core::gpu_device().autodiff());
    }

    fn observe(tensor:&Tensor<4>)->burn::backend::ndarray::NdArrayTensor {
        tensor.clone().inner().try_into_primitive::<burn::backend::NdArray>().expect("NdArray fixture")
    }

    fn retained_bytes(logarithmic:bool,old:bool)->usize {
        const SHAPE:[usize;4]=[1,8,4,512];
        let device=Device::ndarray().autodiff();
        let input=Tensor::<4>::from_data(TensorData::new((0..SHAPE.iter().product::<usize>())
            .map(|index|((index*7%41) as f32-20.0)/9.0).collect::<Vec<_>>(),SHAPE),&device).require_grad();
        let mut observers=Vec::new();
        let output=if old {
            let shifted=input.clone()-input.inner().max_dim(3);
            observers.push(observe(&shifted));
            let exponential=shifted.clone().exp();
            observers.push(observe(&exponential));
            let total=exponential.clone().sum_dim(3);
            observers.push(observe(&total));
            if logarithmic {shifted-total.log()}else{exponential/total}
        }else if logarithmic {log_softmax(input,3)}else{softmax(input,3)};
        observers.push(observe(&output));
        // A downstream consumer retains the normalization output in both cases,
        // just as attention and circuit products do. Observers hold only raw
        // storage, not graph nodes; a second owner therefore belongs to the tape.
        let loss=output.square().sum();
        let mut addresses=std::collections::BTreeSet::new();
        let bytes=observers.iter().map(|tensor| {
            let burn::backend::ndarray::NdArrayTensor::F32(storage)=tensor else{panic!("FP32 fixture");};
            let view=storage.view();
            if !storage.is_unique()&&addresses.insert(view.as_ptr() as usize) {view.len()*4}else{0}
        }).sum();
        let _=loss.backward();
        bytes
    }

    #[test]
    fn a5_compact_normalizations_retain_only_output_storage_cpu() {
        let elements=8*4*512;let rows=8*4;let slots=4;
        for logarithmic in [false,true] {
            let old=retained_bytes(logarithmic,true);
            let compact=retained_bytes(logarithmic,false);
            let old_matrices=if logarithmic {2}else{3};
            assert_eq!(old,4*(old_matrices*elements+rows));
            assert_eq!(compact,4*elements);
            eprintln!("normalization_saved_bytes logarithmic={logarithmic} old_per_slot={} compact_per_slot={} saved_per_slot={}",
                old/slots,compact/slots,(old-compact)/slots);
        }
    }
}
