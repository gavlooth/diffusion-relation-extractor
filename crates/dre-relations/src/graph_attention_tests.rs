use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::DocumentLayout;
#[cfg(feature = "cuda")]
use dre_core::gpu_device;
use rand::{SeedableRng, Rng, rngs::StdRng};
use crate::{Candidates, DocumentEntities, Entity, SlotPlan, TokenSpan};
use crate::graph_attention::entity_graph_attention;

fn close(name: &str, actual: &[f32], reference: &[f64]) {
    assert_eq!(actual.len(), reference.len(), "{name} length");
    let rms = (reference.iter().map(|x| x * x).sum::<f64>() / reference.len() as f64).sqrt();
    let mut max = 0.0_f64;
    for (index, (&actual, &expected)) in actual.iter().zip(reference).enumerate() {
        max = max.max((actual as f64 - expected).abs());
        assert!((actual as f64 - expected).abs() <= 1e-5 * rms.max(1e-3) + 1e-4 * expected.abs(),
            "{name} index{index}: {actual} != {expected}");
    }
    println!("{name}: max_abs={max:.3e}");
}

// FP32 channel reductions are reassociated across lanes. All value/gradient comparisons use
// atol = 1e-5 * max(RMS(reference), 1e-3), rtol = 1e-4, including comparisons to the CPU oracle.
struct Snapshot {
    output: Vec<f32>,
    gradients: [Vec<f32>; 3],
}

fn packed_plan() -> SlotPlan {
    let entities = |n| DocumentEntities {
        entities: (0..n).map(|i| Entity::provided(vec![TokenSpan::new(i, i + 1)])).collect(),
    };
    // The last physical row has no candidate pairs; all its slots are self-only padding.
    let documents = vec![vec![entities(3), entities(3)], vec![entities(2)], vec![entities(1)]];
    let layout = DocumentLayout::packed(vec![vec![3, 3], vec![2], vec![1]], 6);
    SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).unwrap()
}

fn varied_degree_plan() -> SlotPlan {
    let entities = |n| DocumentEntities {
        entities: (0..n).map(|i| Entity::provided(vec![TokenSpan::new(i, i + 1)])).collect(),
    };
    let layout = DocumentLayout::packed(vec![vec![8, 4], vec![2]], 12);
    let documents = vec![vec![entities(8), entities(4)], vec![entities(2)]];
    let pairs = vec![
        vec![vec![(0, 1), (0, 2), (0, 3), (3, 4), (5, 6), (6, 7)], vec![(0, 1), (2, 3)]],
        vec![vec![]],
    ];
    // 22 slots leave a partial final four-warp block at odd head counts.
    SlotPlan::new(&layout, &documents, &Candidates::Supplied(pairs)).unwrap().with_slot_padding(11)
}

fn high_degree_plan() -> SlotPlan {
    let entities = |n| DocumentEntities {
        entities: (0..n).map(|i| Entity::provided(vec![TokenSpan::new(i, i + 1)])).collect(),
    };
    let layout = DocumentLayout::packed(vec![vec![18]], 18);
    let documents = vec![vec![entities(18)]];
    SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).unwrap().with_slot_padding(307)
}

fn inputs(shape: [usize; 3]) -> [Vec<f32>; 4] {
    let mut rng = StdRng::seed_from_u64(301);
    std::array::from_fn(|_| (0..shape.iter().product::<usize>())
        .map(|_| rng.random_range(-1.0_f32..1.0)).collect())
}

fn snapshot(device: &Device, plan: &SlotPlan, shape: [usize; 3], values: &[Vec<f32>; 4]) -> Snapshot {
    let slots = plan.tensors(device);
    let tensors: [Tensor<3>; 3] = std::array::from_fn(|field| {
        let tensor = Tensor::<3>::from_data(TensorData::new(values[field].clone(), shape), device).require_grad();
        assert_eq!(tensor.to_data().try_to_vec_as::<f32>().unwrap(), values[field], "input upload round trip");
        tensor
    });
    let output = entity_graph_attention(tensors[0].clone(), tensors[1].clone(), tensors[2].clone(), &slots);
    let output_values = output.to_data().try_to_vec_as::<f32>().unwrap();
    let upstream = Tensor::<3>::from_data(TensorData::new(values[3].clone(), shape), device);
    let gradients = (output * upstream).sum().backward();
    Snapshot {
        output: output_values,
        gradients: std::array::from_fn(|field| tensors[field].grad(&gradients).unwrap()
            .to_data().try_to_vec_as::<f32>().unwrap()),
    }
}

fn oracle(plan: &SlotPlan, [n, heads, width]: [usize; 3], values: &[Vec<f32>; 4]) -> [Vec<f64>; 4] {
    let [q, k, v, g] = values;
    let len = n * heads * width;
    let mut output = vec![0.0_f64; len];
    let mut dq = vec![0.0_f64; len];
    let mut dk = vec![0.0_f64; len];
    let mut dv = vec![0.0_f64; len];
    let scale = 1.0 / (width as f64).sqrt();
    for i in 0..n {
        for h in 0..heads {
            let base = (i * heads + h) * width;
            let neighbors = plan.neighbors(i);
            let scores: Vec<_> = neighbors.iter().map(|&j| {
                let other = (j * heads + h) * width;
                (0..width).map(|d| q[base + d] as f64 * k[other + d] as f64).sum::<f64>() * scale
            }).collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exp: Vec<_> = scores.iter().map(|score| (score - max).exp()).collect();
            let sum: f64 = exp.iter().sum();
            let p: Vec<_> = exp.iter().map(|x| x / sum).collect();
            for (&j, &p) in neighbors.iter().zip(&p) {
                let other = (j * heads + h) * width;
                for d in 0..width { output[base + d] += p * v[other + d] as f64; }
            }
            let correction: f64 = (0..width).map(|d| g[base + d] as f64 * output[base + d]).sum();
            for (&j, &p) in neighbors.iter().zip(&p) {
                let other = (j * heads + h) * width;
                let gv: f64 = (0..width).map(|d| g[base + d] as f64 * v[other + d] as f64).sum();
                let ds = p * (gv - correction) * scale;
                for d in 0..width {
                    dq[base + d] += ds * k[other + d] as f64;
                    dk[other + d] += ds * q[base + d] as f64;
                    dv[other + d] += p * g[base + d] as f64;
                }
            }
        }
    }
    [output, dq, dk, dv]
}

fn compare_snapshot(actual: &Snapshot, reference: &[Vec<f64>; 4]) {
    // Reuse the original gate's RMS-scaled comparison without a device-specific tolerance.
    close("graph forward", &actual.output, &reference[0]);
    for (field, name) in ["graph dQ", "graph dK", "graph dV"].iter().enumerate() {
        close(name, &actual.gradients[field], &reference[field + 1]);
    }
}

fn promoted(snapshot: &Snapshot) -> [Vec<f64>; 4] {
    std::array::from_fn(|field| {
        let values = if field == 0 { &snapshot.output } else { &snapshot.gradients[field - 1] };
        values.iter().copied().map(f64::from).collect()
    })
}

fn check_membership(plan: &SlotPlan, device: &Device) {
    let slots = plan.tensors(device);
    let n = plan.batch() * plan.slots_per_row();
    let offsets = slots.graph_offsets.to_data().try_to_vec_as::<i64>().unwrap();
    let edges = slots.graph_edges.to_data().try_to_vec_as::<i64>().unwrap();
    for i in 0..n {
        let row: Vec<_> = edges[offsets[i] as usize..offsets[i + 1] as usize]
            .iter().map(|&x| x as usize).collect();
        assert_eq!(row, plan.neighbors(i), "CSR must retain every neighbor without padding");
        assert!(row.contains(&i));
        for &j in &row {
            assert_eq!(j / plan.slots_per_row(), i / plan.slots_per_row(), "physical-row isolation");
            assert!(plan.neighbors(j).contains(&i), "entity graph must be symmetric");
        }
    }
}

fn compare_plan(plan: &SlotPlan, dimensions: &[(usize, usize)], device: Option<&Device>) {
    check_membership(plan, &Device::ndarray());
    if let Some(device) = device { check_membership(plan, device); }
    for &(heads, width) in dimensions {
        let shape = [plan.batch() * plan.slots_per_row(), heads, width];
        let values = inputs(shape);
        let reference = oracle(plan, shape, &values);
        let cpu = snapshot(&Device::ndarray().autodiff(), plan, shape, &values);
        compare_snapshot(&cpu, &reference);
        if let Some(device) = device {
            let actual = snapshot(device, plan, shape, &values);
            compare_snapshot(&actual, &reference);
            compare_snapshot(&actual, &promoted(&cpu));
            let repeat = snapshot(device, plan, shape, &values);
            let same_bits = |left: &[f32], right: &[f32]| {
                assert_eq!(left.len(), right.len());
                assert!(left.iter().zip(right).all(|(left, right)| left.to_bits() == right.to_bits()),
                    "graph value/gradient replay must be bitwise deterministic");
            };
            same_bits(&actual.output, &repeat.output);
            for field in 0..3 { same_bits(&actual.gradients[field], &repeat.gradients[field]); }
        }
    }
}

fn compare_widths_and_degrees(device: Option<&Device>) {
    compare_plan(&packed_plan(), &[(1, 1), (3, 7), (2, 31), (5, 32), (3, 33), (8, 64), (2, 65), (1, 96), (3, 128)], device);
    let varied = varied_degree_plan();
    let degrees: std::collections::BTreeSet<_> = (0..varied.batch() * varied.slots_per_row())
        .map(|slot| varied.neighbors(slot).len()).collect();
    assert!(degrees.len() >= 3 && degrees.contains(&1), "fixture must include self-only and uneven degrees");
    compare_plan(&varied, &[(1, 7), (3, 33), (2, 64)], device);
    let high = high_degree_plan();
    assert!(high.max_degree() > 32, "fixture must traverse more neighbors than warp lanes");
    compare_plan(&high, &[(1, 7), (3, 64), (2, 65)], device);
}

fn isolation(device: &Device) {
    let plan = varied_degree_plan();
    let shape = [plan.batch() * plan.slots_per_row(), 3, 33];
    let values = inputs(shape);
    let baseline = snapshot(device, &plan, shape, &values);
    // Only slots 0..4 form the first connected component. Change another component in the
    // same document, another packed document, the empty physical row and all padding.
    let mut changed = values.clone();
    let component_len = 4 * shape[1] * shape[2];
    for (field, values) in changed.iter_mut().enumerate() {
        for value in &mut values[component_len..] { *value = *value * 2.0 + field as f32 + 3.0; }
    }
    let perturbed = snapshot(device, &plan, shape, &changed);
    assert_eq!(&baseline.output[..component_len], &perturbed.output[..component_len], "graph output isolation");
    for field in 0..3 {
        assert_eq!(&baseline.gradients[field][..component_len], &perturbed.gradients[field][..component_len],
            "graph gradient isolation for field {field}");
    }
}

#[test]
fn graph_csr_oracle_values_and_gradients_cpu() {
    compare_widths_and_degrees(None);
    isolation(&Device::ndarray().autodiff());
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn graph_csr_forward_backward_f64() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    compare_plan(&packed_plan(), &[(3, 7), (2, 64)], Some(&gpu_device().autodiff()));
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn graph_csr_warp_values_gradients_and_replay_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    compare_widths_and_degrees(Some(&gpu_device().autodiff()));
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn graph_csr_warp_document_padding_and_empty_row_isolation_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    isolation(&gpu_device().autodiff());
}

/// Materialize `[width, heads, slots + 1]` then transpose/slice it: every logical axis is strided.
fn strided_tensor(values: &[f32], [slots, heads, width]: [usize; 3], device: &Device) -> Tensor<3> {
    let mut storage = vec![0.0; width * heads * (slots + 1)];
    for slot in 0..slots { for head in 0..heads { for channel in 0..width {
        storage[(channel * heads + head) * (slots + 1) + slot] =
            values[(slot * heads + head) * width + channel];
    }}}
    Tensor::<3>::from_data(TensorData::new(storage, [width, heads, slots + 1]), device)
        .swap_dims(0, 2).slice([0..slots])
}

fn large_equal_scores(device: &Device, direct_backward: bool) {
    let layout = DocumentLayout::one_document_per_row(&[2], 2);
    let documents = vec![vec![DocumentEntities { entities: (0..2)
        .map(|i| Entity::provided(vec![TokenSpan::new(i, i + 1)])).collect() }]];
    let plan = SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).unwrap();
    assert_eq!(plan.neighbors(0), &[0, 1]);
    assert_eq!(plan.neighbors(1), &[0, 1]);
    let shape = [2, 3, 64];
    for sign in [-1.0_f32, 1.0] {
        let mut values: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; 2 * 3 * 64]);
        for slot in 0..2 { for head in 0..3 {
            let base = (slot * 3 + head) * 64;
            // Both scores are exactly sign * 1e8, but a different key channel and V make
            // dQ/dK nonzero. FP32 LSE storage used to turn each probability 1/2 into 1.
            values[0][base] = sign * 800_000_000.0;
            values[1][base] = 1.0;
            values[1][base + 1] = if slot == 0 { -1.0 } else { 1.0 };
            values[2][base + 2] = if slot == 0 { -1.0 } else { 1.0 };
            if slot == 0 { values[3][base + 2] = (head + 1) as f32 * 0.5; }
        }}
        let reference = oracle(&plan, shape, &values);
        for field in 1..4 {
            assert!(reference[field].iter().any(|&value| value != 0.0), "nontrivial Q/K/V adjoint");
        }
        let slots = plan.tensors(device);
        let inputs: [Tensor<3>; 3] = std::array::from_fn(|field| {
            let tensor = strided_tensor(&values[field], shape, device).require_grad();
            assert_eq!(tensor.to_data().try_to_vec_as::<f32>().unwrap(), values[field]);
            tensor
        });
        let output = entity_graph_attention(inputs[0].clone(), inputs[1].clone(), inputs[2].clone(), &slots);
        let output_values = output.to_data().try_to_vec_as::<f32>().unwrap();
        let upstream = strided_tensor(&values[3], shape, device);
        let gradients = (output * upstream).sum().backward();
        let actual = Snapshot { output: output_values, gradients: std::array::from_fn(|field|
            inputs[field].grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()) };
        assert!(actual.output.iter().chain(actual.gradients.iter().flatten()).all(|value| value.is_finite()));
        compare_snapshot(&actual, &reference);

        if direct_backward {
            // Exercise backward's own upstream/output/statistics strides, rather than relying
            // on the layout chosen by autodiff's multiplication-gradient implementation.
            use crate::graph_attention::EntityGraphOps;
            let raw: [Tensor<3>; 3] = std::array::from_fn(|field| strided_tensor(&values[field], shape, device));
            let (output, normalization) = <burn::backend::Dispatch as EntityGraphOps>::entity_graph_forward(
                raw[0].clone().into_dispatch(), raw[1].clone().into_dispatch(), raw[2].clone().into_dispatch(),
                slots.graph_offsets.clone().into_dispatch(), slots.graph_edges.clone().into_dispatch());
            let output = Tensor::<3>::from_dispatch(output);
            let normalization = Tensor::<3>::from_dispatch(normalization);
            assert_eq!(normalization.dims(), [2, 3, 2], "separate row maximum and shifted total");
            let statistics = normalization.to_data().try_to_vec_as::<f32>().unwrap();
            for row in statistics.chunks_exact(2) {
                assert_eq!(row, &[sign * 100_000_000.0, 2.0]);
            }
            let output = strided_tensor(&output.to_data().try_to_vec_as::<f32>().unwrap(), shape, device);
            let normalization = strided_tensor(&statistics, [2, 3, 2], device);
            let (dq, dk, dv) = <burn::backend::Dispatch as EntityGraphOps>::entity_graph_backward(
                raw[0].clone().into_dispatch(), raw[1].clone().into_dispatch(), raw[2].clone().into_dispatch(),
                slots.graph_offsets.clone().into_dispatch(), slots.graph_edges.clone().into_dispatch(),
                output.into_dispatch(), normalization.into_dispatch(), strided_tensor(&values[3], shape, device).into_dispatch());
            for (field, gradient) in [dq, dk, dv].into_iter().enumerate() {
                close("strided graph VJP", &Tensor::<3>::from_dispatch(gradient).to_data()
                    .try_to_vec_as::<f32>().unwrap(), &reference[field + 1]);
            }
        }
    }
}

#[test]
fn graph_csr_equal_large_finite_scores_strided_values_and_gradients_cpu() {
    large_equal_scores(&Device::ndarray().autodiff(), false);
}

#[test]
#[ignore = "GPU opt-in; requires DRE_TEST_GPU=1"]
fn graph_csr_equal_large_finite_scores_strided_values_and_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    large_equal_scores(&dre_core::gpu_device().autodiff(), true);
}

fn unknown_query_isolation(device: &Device) {
    let layout = DocumentLayout::packed(vec![vec![3, 2], vec![2], vec![]], 6);
    let plan = SlotPlan::queries(&layout, &[vec![2, 1], vec![2], vec![]]).unwrap().with_slot_padding(4);
    check_membership(&plan, device);
    for slot in 0..plan.batch() * plan.slots_per_row() {
        assert_eq!(plan.neighbors(slot), &[slot], "unknown identities cannot create shared-entity edges");
    }
    let shape = [plan.batch() * plan.slots_per_row(), 2, 7];
    let values = inputs(shape);
    let baseline = snapshot(device, &plan, shape, &values);
    let mut changed = values.clone();
    for (field, values) in changed.iter_mut().enumerate() {
        for value in &mut values[14..] { *value += (field + 1) as f32; }
    }
    let perturbed = snapshot(device, &plan, shape, &changed);
    assert_eq!(&baseline.output[..14], &values[2][..14], "self-only read returns its own V");
    assert_eq!(&baseline.output[..14], &perturbed.output[..14], "other proposals cannot impersonate a known entity");
    for field in 0..3 {
        assert_eq!(&baseline.gradients[field][..14], &perturbed.gradients[field][..14]);
    }
    assert!(baseline.gradients[..2].iter().flatten().all(|&value| value == 0.0),
        "a one-key softmax has zero Q/K adjoints");
}

#[test]
fn graph_unknown_query_self_neighborhood_values_and_gradients_cpu() {
    unknown_query_isolation(&Device::ndarray().autodiff());
}

#[test]
#[ignore = "GPU opt-in; requires DRE_TEST_GPU=1"]
fn graph_unknown_query_self_neighborhood_values_and_gradients_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    unknown_query_isolation(&dre_core::gpu_device().autodiff());
}
