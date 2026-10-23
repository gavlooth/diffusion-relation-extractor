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
