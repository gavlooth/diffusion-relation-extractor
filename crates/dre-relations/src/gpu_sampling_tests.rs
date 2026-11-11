#![cfg(feature = "cuda")]
use super::*;
use crate::plan::{boolean, float, SlotPlan};
use crate::pointer::SourcePointerDocument;
use burn::tensor::Device;
use dre_core::DocumentLayout;

fn context(device: &Device) -> SourcePointerContext {
    let plan = SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2], 2), &[vec![1]]).unwrap();
    SourcePointerContext::new(&plan, Tensor::zeros([1, 2, 2], device),
        &[SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "éx", token_offsets: &[(0, 2), (2, 3)] }],
        Tensor::zeros([2], device)).unwrap()
}

fn exact_byte_weights(classes: usize) -> Vec<f32> {
    let mut weights = vec![f32::NEG_INFINITY; 4 * classes];
    for (field, byte) in [0, 2, 0, 2].into_iter().enumerate() {
        weights[field * classes + byte] = 0.0;
    }
    weights
}

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.inner().to_data().try_to_vec_as::<f32>().unwrap()
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_byte_sampling_zero_support_tokens_stay_invalid() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device();
    let context = context(&device);
    let classes = context.byte_classes;
    let source = GpuSamplingSource::new(&context, None).unwrap();
    let queries = std::array::from_fn(|_| Tensor::zeros([1, 1, 2], &device));
    let projection = GpuByteProjection::new(&queries, &context);
    let draws = CircuitSamples {
        values: int(vec![1, 0, 0, 0, 0, 1, 1, 1, 1, 1], [1, 1, 2, 5], &device),
        valid: boolean(vec![true; 2], [1, 1, 2], &device),
        supplied_span_indices: None,
    };
    // Byte two is legal on é but outside the one-byte token x. The same
    // supplied byte constraint must not create support on that second token.
    let weights = float(exact_byte_weights(classes), [1, 4, classes], &device);
    for uniform in [0.0, 0.5, 0.999] {
        let uniforms = Tensor::full([1, 1, 2, 4], uniform, &device);
        let proposed = source.sample(&draws, &projection, &context, &uniforms, Some(&weights));
        assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true, false]);
        assert_eq!(proposed.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,1]);
        assert_eq!(proposed.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap(), vec![0, 2, 0, 2, 0, -1, 0, -1]);
        assert_eq!(&proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap()[..4], &[0, 2, 0, 2]);
    }
    let weights = Tensor::full([1, 4, classes], f32::NEG_INFINITY, &device);
    let impossible = source.sample(&draws, &projection, &context, &Tensor::zeros([1, 1, 2, 4], &device), Some(&weights));
    assert_eq!(impossible.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![false; 2]);
    assert_eq!(impossible.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap(), vec![-1; 8],
        "all-zero legal byte weights must not draw a fallback byte");
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_byte_sampling_zero_support_normalization_preserves_nan() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device();
    // Exercise the normalization called by sample, before integer choices
    // necessarily represent both malformed and impossible rows as invalid.
    let logits = float(vec![
        f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY,
        f32::NAN, f32::NEG_INFINITY, f32::NEG_INFINITY,
        0.0, f32::NEG_INFINITY, 3.0f32.ln(),
        f32::INFINITY, f32::NEG_INFINITY, 0.0,
    ], [4, 3], &device);
    let logs = values(byte_log_probs(logits));
    assert!(logs[..3].iter().all(|&value| value == f32::NEG_INFINITY));
    assert!(logs[3..6].iter().all(|value| value.is_nan()), "NaN is malformed, not zero support");
    assert!((logs[6].exp() - 0.25).abs() < 1e-6);
    assert_eq!(logs[7], f32::NEG_INFINITY);
    assert!((logs[8].exp() - 0.75).abs() < 1e-6);
    assert!(logs[9..12].iter().any(|value| value.is_nan()), "positive infinity must not become zero support");
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_byte_sampling_supplied_bytes_keep_legal_gradients() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device().autodiff();
    let context = context(&device);
    let classes = context.byte_classes;
    let width = context.none + 1;
    let source = GpuSamplingSource::new(&context, None).unwrap();
    let query = Tensor::zeros([4, 1, classes], &device).require_grad();
    let source_logits = Tensor::zeros([1, width, classes], &device).require_grad();
    let projection = GpuByteProjection { query: query.clone(), source: source_logits.clone() };
    let draws = CircuitSamples {
        values: int(vec![1, 0, 0, 0, 0], [1, 1, 1, 5], &device),
        valid: boolean(vec![true], [1, 1, 1], &device),
        supplied_span_indices: None,
    };
    let uniforms = Tensor::zeros([1, 1, 1, 4], &device);
    let hard = float(exact_byte_weights(classes), [1, 4, classes], &device);
    let exact = source.sample(&draws, &projection, &context, &uniforms, Some(&hard));
    assert_eq!(exact.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true]);
    assert_eq!(exact.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap(), vec![0, 2, 0, 2]);

    // Keep the exact end bytes, but let each start distribute mass over both
    // legal UTF-8 boundaries. Sampling is detached; its selected legal points
    // must still have a finite, nonzero likelihood gradient in the shared path.
    let mut soft = exact_byte_weights(classes);
    soft[2] = 0.0;
    soft[2 * classes + 2] = 0.0;
    let weights = float(soft, [1, 4, classes], &device).require_grad();
    let proposed = source.sample(&draws, &projection, &context, &uniforms, Some(&weights));
    assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true]);
    assert_eq!(proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap(), vec![0, 2, 0, 2]);
    let logs = projection.point_log_probs(&context, int(vec![0; 4], [4], &device),
        int(vec![0, 1, 2, 3], [4], &device),
        proposed.coordinates.slice([0..1, 0..1, 1..5]).reshape([4]),
        proposed.byte_offsets.reshape([4]), boolean(vec![true; 4], [4], &device), Some(&weights));
    let expected = [-2.0f32.ln(), 0.0, -2.0f32.ln(), 0.0];
    for (actual, expected) in values(logs.clone()).into_iter().zip(expected) {
        assert!(actual.is_finite() && (actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
    let gradients = logs.sum().neg().backward();
    for gradient in [query.grad(&gradients).expect("query gradient"),
        source_logits.grad(&gradients).expect("source gradient"), weights.grad(&gradients).expect("byte evidence gradient")] {
        let gradient = values(gradient);
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert!(gradient.iter().any(|value| value.abs() > 0.1), "legal alternatives must receive a likelihood gradient");
        assert!(gradient.chunks_exact(classes).all(|row| row[1] == 0.0), "UTF-8 continuation byte has no gradient");
    }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_supplied_span_sampling_rejects_impossible_draws_without_repair() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device();
    let context = context(&device);
    // Rank zero ends inside a UTF-8 character. A malformed supplied draw is
    // rejected rather than changed to the legal rank-one interval.
    let inventory = vec![vec![vec![[0, 0, 0, 1], [0, 0, 0, 2]]]];
    let source = GpuSamplingSource::new(&context, Some(&inventory)).unwrap();
    let projection = GpuByteProjection::new(&std::array::from_fn(|_| Tensor::zeros([1, 1, 2], &device)), &context);
    let draws = CircuitSamples {
        values: int(vec![1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0], [1, 1, 3, 5], &device),
        valid: boolean(vec![true; 3], [1, 1, 3], &device),
        supplied_span_indices: Some(int(vec![0, 0, 1, 1, 2, 2], [1, 1, 3, 2], &device)),
    };
    let proposed = source.sample(&draws, &projection, &context,
        &Tensor::full([1, 1, 3, 4], f32::NAN, &device), None);
    assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![false, true, false]);
    assert_eq!(proposed.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap(),vec![1,0,3]);
    assert_eq!(&proposed.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap()[4..8], &[0, 2, 0, 2]);
    assert_eq!(&proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap()[4..8], &[0, 2, 0, 2]);
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_modal_endpoints_validate_source_and_supplied_membership_without_repair() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = dre_core::gpu_device();
    let plan = SlotPlan::queries(&DocumentLayout::packed(vec![vec![2, 1]], 3), &[vec![1, 1]]).unwrap();
    let context = SourcePointerContext::new(&plan, Tensor::zeros([1, 3, 2], &device),
        &[SourcePointerDocument { row: 0, document: 0, first_token: 0, text: "éx", token_offsets: &[(0, 2), (2, 3)] },
          SourcePointerDocument { row: 0, document: 1, first_token: 2, text: "z", token_offsets: &[(0, 1)] }],
        Tensor::zeros([2], &device)).unwrap();
    let coordinates = int(vec![
        1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,2,2,2,2, 1,3,3,3,3, 1,0,0,0,0,
        1,2,2,2,2, 1,2,2,2,2, 1,2,2,2,2, 1,2,2,2,2, 1,0,0,0,0, 1,99,99,99,99,
    ], [2, 6, 5], &device);
    let bytes = int(vec![
        0,2,0,2, 0,1,0,2, 2,0,0,2, 0,1,0,1, 0,0,0,0, 0,2,0,2,
        0,1,0,1, 0,2,0,1, -1,1,0,1, 0,0,0,1, 0,2,0,2, 0,1,0,1,
    ], [2, 6, 4], &device);
    let valid = boolean(vec![true,true,true,true,true,false, true,true,true,true,true,true], [2, 6], &device);
    let source = GpuSamplingSource::new(&context, None).unwrap();
    let modal = source.from_endpoints(coordinates.clone(), bytes.clone(), valid, &context);
    assert_eq!(modal.valid.to_data().try_to_vec_as::<bool>().unwrap(),
        vec![true,false,false,false,false,false, true,false,false,false,false,false]);
    assert_eq!(modal.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap(),
        vec![0,1,2,2,1,4, 0,1,1,2,2,1]);
    assert_eq!(modal.coordinates.to_data(), coordinates.to_data(), "validation must not repair token choices");
    assert_eq!(modal.byte_offsets.to_data(), bytes.to_data(), "validation must not repair byte choices");
    let raw = modal.raw_spans.to_data().try_to_vec_as::<i64>().unwrap();
    assert_eq!(&raw[..4], &[0,2,0,2]);
    assert_eq!(&raw[24..28], &[0,1,0,1]);

    let inventory = vec![vec![vec![[0,0,0,2]], vec![[2,2,0,1]]]];
    let supplied = GpuSamplingSource::new(&context, Some(&inventory)).unwrap();
    // Every endpoint is legal, but the longer doc-zero span was not supplied.
    let coordinates = int(vec![1,0,0,0,0, 1,0,1,0,0, 1,2,2,2,2, 1,2,2,2,2], [2,2,5], &device);
    let bytes = int(vec![0,2,0,2, 0,1,0,2, 0,1,0,1, 0,1,0,1], [2,2,4], &device);
    let valid = boolean(vec![true; 4], [2,2], &device);
    let unconstrained = source.from_endpoints(coordinates.clone(), bytes.clone(), valid.clone(), &context);
    assert_eq!(unconstrained.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true; 4]);
    let modal = supplied.from_endpoints(coordinates, bytes, valid, &context);
    assert_eq!(modal.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true,false,true,true]);
    assert_eq!(modal.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,3,0,0]);
    let empty = supplied.from_endpoints(Tensor::zeros([2,0,5], &device), Tensor::zeros([2,0,4], &device),
        boolean(Vec::new(), [2,0], &device), &context);
    assert_eq!(empty.raw_spans.dims(), [2,0,4]);
    assert_eq!(empty.raw_spans.dtype(), DType::I64);
    assert_eq!(empty.valid.dims(), [2,0]);
}
