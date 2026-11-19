use burn::backend::{fusion::Fusion, wgpu::CubeBackend};
use burn::prelude::*;
use dre_core::{DocumentLayout, gpu_device};

use super::entity_graph_attention;
use crate::field_state::FieldReference;
use crate::plan::{SlotPlan, SlotTensors};
use crate::pointer::{SourcePointerContext, SourcePointerDocument};

const HEADS: usize = 8;
const WIDTH: usize = 64;
// Unit roundoff, not epsilon. Including binary64 roundoff also covers the
// reference's arithmetic in the absolute-condition bounds below.
const U: f64 = (f32::EPSILON as f64 + f64::EPSILON) / 2.0;

fn gamma(operations: usize) -> f64 {
    let nu = operations as f64 * U;
    assert!(nu < 1.0);
    nu / (1.0 - nu)
}

fn index(slot: usize, head: usize, channel: usize) -> usize {
    (slot * HEADS + head) * WIDTH + channel
}

fn plan() -> SlotPlan {
    SlotPlan::queries(
        &DocumentLayout::packed(vec![vec![2, 3], vec![1]], 5),
        &[vec![3, 2], vec![1]],
    ).unwrap().with_slot_padding(7)
        .permute_slots(&[vec![3, 0, 4, 2, 1], vec![0]]).unwrap()
}

fn production_slots(plan: &SlotPlan, materialised: Option<&[bool]>, device: &Device) -> SlotTensors {
    let mut texts = Vec::new();
    let mut offsets = Vec::new();
    let mut locations = Vec::new();
    for row in 0..plan.batch() {
        for document in 0..plan.documents_in_row(row) {
            let (first, last) = plan.document_range(row, document);
            let tokens = last + 1 - first;
            texts.push("a".repeat(tokens));
            offsets.push((0..tokens).map(|i| (i, i + 1)).collect::<Vec<_>>());
            locations.push((row, document, first));
        }
    }
    let documents = locations.iter().enumerate().map(|(i, &(row, document, first_token))| {
        SourcePointerDocument { row, document, first_token, text: &texts[i], token_offsets: &offsets[i] }
    }).collect::<Vec<_>>();
    let context = SourcePointerContext::new(
        plan, Tensor::zeros([plan.batch(), plan.tokens(), 1], device),
        &documents, Tensor::zeros([1], device),
    ).unwrap();
    let reference = FieldReference::new(plan, &context).unwrap();
    let reference = match materialised { Some(flags) => reference.with_materialised(flags.to_vec()).unwrap(), None => reference };
    reference.slots(&plan.tensors(device))
}

// Independent dense support: do not read the production CSR or repeat its range
// construction. Interleaved real slots share their document; padding is private.
// With H049 phase-2 flags a real query reads the materialised slots of its document
// and itself: materialised slots never read unmaterialised ones (an asymmetric graph).
fn dense_support(plan: &SlotPlan, materialised: Option<&[bool]>) -> Vec<bool> {
    let queries = plan.slots_per_row();
    let slots = plan.batch() * queries;
    (0..slots).flat_map(|query| (0..slots).map(move |key| {
        if query / queries != key / queries { return false; }
        match (plan.slot(query / queries, query % queries), plan.slot(key / queries, key % queries)) {
            (Some(a), Some(b)) => a.document == b.document && (query == key || materialised.is_none_or(|flags| flags[key])),
            (None, None) => query == key,
            _ => false,
        }
    })).collect()
}

struct Reference {
    output: Vec<f64>,
    output_error: Vec<f64>,
    gradient: [Vec<f64>; 3],
    gradient_error: [Vec<f64>; 3],
}

// This is dense binary64 softmax and its analytic VJP, not exact_read, a tensor
// autodiff graph, the CPU backend, or the production online-softmax algorithm.
fn dense_reference(inputs: &[Vec<f32>; 3], upstream: &[f32], support: &[bool], equal_logits: bool) -> Reference {
    let [query, key, value] = inputs;
    let slots = query.len() / (HEADS * WIDTH);
    let elements = query.len();
    let scale = 1.0 / (WIDTH as f64).sqrt();
    let mut result = Reference {
        output: vec![0.0; elements], output_error: vec![0.0; elements],
        gradient: std::array::from_fn(|_| vec![0.0; elements]),
        gradient_error: std::array::from_fn(|_| vec![0.0; elements]),
    };
    let mut gradient_condition: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; elements]);
    let degrees = support.chunks(slots).map(|row| row.iter().filter(|&&yes| yes).count()).collect::<Vec<_>>();
    for i in 0..slots {
        let degree = degrees[i];
        assert!(degree > 0);
        for head in 0..HEADS {
            let mut scores = vec![f64::NEG_INFINITY; slots];
            let mut score_error = 0.0_f64;
            for j in 0..slots {
                if !support[i * slots + j] { continue; }
                let mut absolute_dot = 0.0;
                let mut dot = 0.0;
                for channel in 0..WIDTH {
                    let product = f64::from(query[index(i, head, channel)]) * f64::from(key[index(j, head, channel)]);
                    dot += product;
                    absolute_dot += product.abs();
                }
                scores[j] = dot * scale;
                score_error = score_error.max(gamma(2 * WIDTH) * absolute_dot * scale);
            }
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let minimum = scores.iter().copied().filter(|x| x.is_finite()).fold(f64::INFINITY, f64::min);
            if equal_logits {
                // Q=K=2^12: every product, partial sum (at most 64 terms),
                // and scale=2^-3 is exact in either reduction order. The score
                // is 2^27, whose FP32 ulp=16 would absorb log(degree) in an LSE.
                assert_eq!(maximum, 2.0_f64.powi(27));
                assert_eq!(minimum, maximum);
                score_error = 0.0;
            }
            let mass = scores.iter().map(|&score| (score - maximum).exp()).collect::<Vec<_>>();
            let total = mass.iter().sum::<f64>();
            let probability = mass.iter().map(|weight| weight / total).collect::<Vec<_>>();

            // Derive an absolute envelope from gamma_n=nu/(1-nu) and each
            // component's sum of absolute contributions (so cancellation does
            // not make a relative tolerance meaningless). 2*WIDTH operations
            // bound any serial/cooperative dot order. WIDTH=64 gives exact 1/8.
            // Each online weight traverses at most degree exp/rescale steps;
            // total uses <=2*degree arithmetic steps, numerator <=3*degree.
            let spread = maximum - minimum + 2.0 * score_error;
            let subtraction_error = gamma(1) * spread;
            assert!((-spread - subtraction_error).exp() > f64::from(f32::MIN_POSITIVE));
            // CUDA expf is <=2 ulp; even fast __expf is bounded by
            // 2+floor(abs(1.173*x)) ulp. One ulp/value <=2u for normal values.
            // CUDA's <=2-ulp fast division is covered by gamma(4).
            // https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#mathematical-functions-appendix
            let exp_error = 2.0 * U * (2.0 + (1.173 * (spread + subtraction_error)).floor());
            let weight_error = (2.0 * score_error + degree as f64 * subtraction_error).exp()
                * (1.0 + exp_error).powi(degree as i32) - 1.0;
            let total_error = (1.0 + weight_error) * (1.0 + gamma(2 * degree)) - 1.0;
            assert!(total_error < 1.0);
            let numerator_error = (1.0 + weight_error) * (1.0 + gamma(3 * degree)) - 1.0;
            let output_relative = (1.0 + numerator_error) * (1.0 + gamma(4)) / (1.0 - total_error) - 1.0;
            // Backward reconstructs each probability with one exp and division,
            // using the saved maximum and total, rather than the online numerator.
            let probability_relative = (2.0 * score_error + subtraction_error).exp()
                * (1.0 + exp_error) * (1.0 + gamma(4)) / (1.0 - total_error) - 1.0;
            for channel in 0..WIDTH {
                let at = index(i, head, channel);
                let mut condition = 0.0;
                for j in 0..slots {
                    let contribution = probability[j] * f64::from(value[index(j, head, channel)]);
                    result.output[at] += contribution;
                    condition += contribution.abs();
                }
                result.output_error[at] = output_relative * condition;
            }
            let mut delta = 0.0;
            let mut delta_condition = 0.0;
            let mut propagated_output = 0.0;
            for channel in 0..WIDTH {
                let at = index(i, head, channel);
                let g = f64::from(upstream[at]);
                delta += g * result.output[at];
                delta_condition += (g * result.output[at]).abs();
                propagated_output += g.abs() * result.output_error[at];
            }
            let delta_error = propagated_output + gamma(2 * WIDTH) * (delta_condition + propagated_output);
            for j in 0..slots {
                if !support[i * slots + j] { continue; }
                let p = probability[j];
                let mut gv = 0.0;
                let mut gv_condition = 0.0;
                for channel in 0..WIDTH {
                    let product = f64::from(upstream[index(i, head, channel)]) * f64::from(value[index(j, head, channel)]);
                    gv += product;
                    gv_condition += product.abs();
                }
                let gv_error = gamma(2 * WIDTH) * gv_condition;
                let difference = gv - delta;
                let difference_error = gv_error + delta_error
                    + gamma(1) * (gv.abs() + gv_error + delta.abs() + delta_error);
                let ds = p * difference * scale;
                let ds_error = p * scale * (probability_relative * difference.abs()
                    + (1.0 + probability_relative) * difference_error
                    + gamma(2) * (1.0 + probability_relative) * (difference.abs() + difference_error));
                for channel in 0..WIDTH {
                    let qi = index(i, head, channel);
                    let kj = index(j, head, channel);
                    let q = f64::from(query[qi]);
                    let k = f64::from(key[kj]);
                    let g = f64::from(upstream[qi]);
                    result.gradient[0][qi] += ds * k;
                    result.gradient[1][kj] += ds * q;
                    result.gradient[2][kj] += p * g;
                    // Propagate probability/delta error before the final
                    // multiply/add reduction over outgoing or incoming edges.
                    result.gradient_error[0][qi] += ds_error * k.abs();
                    result.gradient_error[1][kj] += ds_error * q.abs();
                    result.gradient_error[2][kj] += p * probability_relative * g.abs();
                    gradient_condition[0][qi] += (ds.abs() + ds_error) * k.abs();
                    gradient_condition[1][kj] += (ds.abs() + ds_error) * q.abs();
                    gradient_condition[2][kj] += p * (1.0 + probability_relative) * g.abs();
                }
            }
        }
    }
    for slot in 0..slots {
        for head in 0..HEADS {
            for channel in 0..WIDTH {
                let at = index(slot, head, channel);
                for field in 0..3 {
                    result.gradient_error[field][at] += gamma(2 * degrees[slot]) * gradient_condition[field][at];
                }
            }
        }
    }
    result
}

fn compare(actual: &[f32], expected: &[f64], errors: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.len(), errors.len());
    for (i, ((&a, &e), &bound)) in actual.iter().zip(expected).zip(errors).enumerate() {
        assert!(a.is_finite() && e.is_finite() && bound.is_finite());
        assert!((f64::from(a) - e).abs() <= bound,
            "{label}[{i}]: {a} != {e}; absolute floating-point/conditioning bound {bound}");
    }
}

fn storage_index(slot: usize, head: usize, channel: usize, strided: bool) -> usize {
    if strided { (slot * WIDTH + channel) * (HEADS + 2) + head + 1 }
    else { index(slot, head, channel) }
}

fn operand(values: &[f32], strided: bool, device: &Device) -> (Tensor<3>, Tensor<3>) {
    let slots = values.len() / (HEADS * WIDTH);
    let shape = if strided { [slots, WIDTH, HEADS + 2] } else { [slots, HEADS, WIDTH] };
    let mut storage = vec![17.0; shape.iter().product()];
    for slot in 0..slots { for head in 0..HEADS { for channel in 0..WIDTH {
        storage[storage_index(slot, head, channel, strided)] = values[index(slot, head, channel)];
    }}}
    let leaf = Tensor::from_data(TensorData::new(storage, shape), device).require_grad();
    let view = if strided {
        leaf.clone().slice([0..slots, 0..WIDTH, 1..HEADS + 1]).swap_dims(1, 2)
    } else { leaf.clone() };
    // Establish that these are actual strided custom-kernel inputs, not a
    // contiguous materialization silently substituted by the fusion backend.
    let fused = view.clone().inner().try_into_primitive::<Fusion<CubeBackend>>().expect("CUDA fused tensor");
    let physical = fused.client.clone().resolve_tensor_float::<CubeBackend>(fused);
    let strides = if strided { vec![WIDTH * HEADS, 1, HEADS] } else { vec![HEADS * WIDTH, WIDTH, 1] };
    assert_eq!(physical.meta.strides().to_vec(), strides);
    (leaf, view)
}

#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn graph_csr_values_and_all_qkv_adjoints_match_dense_f64_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let base = gpu_device();
    assert_eq!(base, Device::cuda(0));
    let device = base.autodiff();
    let plan = plan();
    // Alternate physical slots carry a state, so every multi-slot document has both kinds.
    let flags = (0..plan.batch() * plan.slots_per_row()).map(|slot| slot % 2 == 0).collect::<Vec<_>>();
    let elements = plan.batch() * plan.slots_per_row() * HEADS * WIDTH;
    let upstream = (0..elements).map(|i| ((i * 7 + 3) % 23) as f32 / 16.0 - 11.0 / 16.0).collect::<Vec<_>>();
    // Complete-document graph, then the asymmetric H049 phase-2 graph.
    for (materialised, equal_logits) in [None, Some(flags.as_slice())].into_iter().flat_map(|flags| [(flags, false), (flags, true)]) {
        let slots = production_slots(&plan, materialised, &device);
        let support = dense_support(&plan, materialised);
        let inputs: [Vec<f32>; 3] = std::array::from_fn(|field| (0..elements).map(|i| {
            if equal_logits && field < 2 { 4096.0 }
            else { (((i * 13 + field * 37 + 5) as f64 * 0.017).sin() * 0.75) as f32 }
        }).collect());
        let reference = dense_reference(&inputs, &upstream, &support, equal_logits);
        // Ensure the ordinary fixture has resolvable signals in all three VJPs;
        // zero/near-zero gradients cannot make this oracle vacuous.
        if !equal_logits {
            for field in 0..3 {
                assert!(reference.gradient[field].iter().zip(&reference.gradient_error[field])
                    .any(|(g, error)| g.abs() > 2.0 * error));
            }
        }
        for strided in [false, true] {
            let operands: [(Tensor<3>, Tensor<3>); 3] = std::array::from_fn(|field| operand(&inputs[field], strided, &device));
            let output = entity_graph_attention(operands[0].1.clone(), operands[1].1.clone(), operands[2].1.clone(), &slots);
            let label = format!("materialised={}, equal_logits={equal_logits}, strided={strided}", materialised.is_some());
            compare(&output.to_data().try_to_vec_as::<f32>().unwrap(), &reference.output, &reference.output_error, &format!("output {label}"));
            let weights = Tensor::from_data(TensorData::new(upstream.clone(), output.dims()), &device);
            let grads = (output * weights).sum().backward();
            for field in 0..3 {
                let actual = operands[field].0.grad(&grads).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
                let mut expected = vec![0.0; actual.len()];
                let mut errors = vec![0.0; actual.len()];
                for slot in 0..plan.batch() * plan.slots_per_row() { for head in 0..HEADS { for channel in 0..WIDTH {
                    let logical = index(slot, head, channel);
                    let storage = storage_index(slot, head, channel, strided);
                    expected[storage] = reference.gradient[field][logical];
                    errors[storage] = reference.gradient_error[field][logical];
                }}}
                // Includes every Q/K/V element, real singleton/padding rows and
                // both unused guard heads of the transposed/sliced leaf storage.
                compare(&actual, &expected, &errors, &format!("QKV[{field}] adjoint {label}"));
            }
        }
    }
    device.sync().unwrap();
}
