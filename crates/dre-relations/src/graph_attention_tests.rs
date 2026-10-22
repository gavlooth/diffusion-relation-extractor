use burn::prelude::*;
use burn::tensor::TensorData;
use dre_core::{DocumentLayout, gpu_device};
use rand::{SeedableRng, Rng, rngs::StdRng};
use crate::{Candidates, DocumentEntities, Entity, SlotPlan, TokenSpan};
use crate::graph_attention::entity_graph_attention;

fn close(name: &str, actual: Tensor<3>, reference: &[f64]) {
    let actual = actual.to_data().try_to_vec_as::<f32>().unwrap();
    let rms = (reference.iter().map(|x| x * x).sum::<f64>() / reference.len() as f64).sqrt();
    let mut max = 0.0_f64;
    for (index, (&actual, &expected)) in actual.iter().zip(reference).enumerate() {
        max = max.max((actual as f64 - expected).abs());
        assert!((actual as f64 - expected).abs() <= 1e-5 * rms.max(1e-3) + 1e-4 * expected.abs(),
            "{name} index{index}: {actual} != {expected}");
    }
    println!("{name}: max_abs={max:.3e}");
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn graph_csr_forward_backward_f64() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device().autodiff();
    let entities = |n| DocumentEntities { entities: (0..n).map(|i| Entity::provided(vec![TokenSpan::new(i, i + 1)])).collect() };
    let documents = vec![vec![entities(3), entities(3)], vec![entities(2)]];
    let layout = DocumentLayout::packed(vec![vec![3, 3], vec![2]], 6);
    let plan = SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).unwrap();
    let slots = plan.tensors(&device);
    let n = plan.batch() * plan.slots_per_row();
    let offsets = slots.graph_offsets.to_data().try_to_vec_as::<i64>().unwrap();
    let edges = slots.graph_edges.to_data().try_to_vec_as::<i64>().unwrap();
    for i in 0..n {
        let row: Vec<_> = edges[offsets[i] as usize..offsets[i + 1] as usize].iter().map(|&x| x as usize).collect();
        assert_eq!(row, plan.neighbors(i), "CSR must retain every neighbor without padding");
        assert!(row.contains(&i));
        for &j in &row { assert!(plan.neighbors(j).contains(&i), "entity graph must be symmetric"); }
    }
    let mut rng = StdRng::seed_from_u64(301);
    for (heads, width) in [(3, 7), (2, 64)] {
        let shape = [n, heads, width];
        let len = n * heads * width;
        let mut draw = || (0..len).map(|_| rng.random_range(-1.0_f32..1.0)).collect::<Vec<_>>();
        let (q, k, v, g) = (draw(), draw(), draw(), draw());
        let mut output = vec![0.0_f64; len];
        let mut dq = vec![0.0_f64; len];
        let mut dk = vec![0.0_f64; len];
        let mut dv = vec![0.0_f64; len];
        let scale = 1.0 / (width as f64).sqrt();
        for i in 0..n {
            for h in 0..heads {
                let base = (i * heads + h) * width;
                let neighbors = &edges[offsets[i] as usize..offsets[i + 1] as usize];
                let scores: Vec<_> = neighbors.iter().map(|&j| {
                    let other = (j as usize * heads + h) * width;
                    (0..width).map(|d| q[base + d] as f64 * k[other + d] as f64).sum::<f64>() * scale
                }).collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exp: Vec<_> = scores.iter().map(|score| (score - max).exp()).collect();
                let sum: f64 = exp.iter().sum();
                let p: Vec<_> = exp.iter().map(|x| x / sum).collect();
                for (&j, &p) in neighbors.iter().zip(&p) {
                    let other = (j as usize * heads + h) * width;
                    for d in 0..width { output[base + d] += p * v[other + d] as f64; }
                }
                let correction: f64 = (0..width).map(|d| g[base + d] as f64 * output[base + d]).sum();
                for (&j, &p) in neighbors.iter().zip(&p) {
                    let other = (j as usize * heads + h) * width;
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
        let tensor = |values: Vec<f32>| {
            let tensor = Tensor::<3>::from_data(TensorData::new(values.clone(), shape), &device).require_grad();
            assert_eq!(tensor.to_data().try_to_vec_as::<f32>().unwrap(), values, "input upload round trip");
            tensor
        };
        let (q, k, v) = (tensor(q), tensor(k), tensor(v));
        let actual = entity_graph_attention(q.clone(), k.clone(), v.clone(), &slots);
        close("graph forward", actual.clone(), &output);
        let g = Tensor::<3>::from_data(TensorData::new(g, shape), &device);
        let grads = (actual * g).sum().backward();
        close("graph dQ", q.grad(&grads).unwrap(), &dq);
        close("graph dK", k.grad(&grads).unwrap(), &dk);
        close("graph dV", v.grad(&grads).unwrap(), &dv);
    }
}
