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

fn exact_byte_weights(support:usize)->Vec<f32> {
    let mut weights=vec![f32::NEG_INFINITY;4*support];
    for (field,boundary) in [0,1,0,1].into_iter().enumerate() {
        weights[field*support+boundary]=0.0;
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
    // The canonical start boundary is absent from token x. The same raw
    // boundary factor must never create support on an unrelated token.
    let weights=source.canonical_byte_evidence(float(exact_byte_weights(source.canonical_width),
        [1,4,source.canonical_width],&device));
    for uniform in [0.0, 0.5, 0.999] {
        let uniforms = Tensor::full([1, 1, 2, 4], uniform, &device);
        let proposed = source.sample(&draws, &projection, &context, &uniforms, Some(&weights));
        assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true, false]);
        assert_eq!(proposed.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,1]);
        assert_eq!(proposed.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap(),vec![0,2,0,2,-1,0,-1,0]);
        assert_eq!(&proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap()[..4], &[0, 2, 0, 2]);
    }
    let weights=source.canonical_byte_evidence(Tensor::full([1,4,source.canonical_width],f32::NEG_INFINITY,&device));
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
    let hard=source.canonical_byte_evidence(float(exact_byte_weights(source.canonical_width),
        [1,4,source.canonical_width],&device));
    let exact = source.sample(&draws, &projection, &context, &uniforms, Some(&hard));
    assert_eq!(exact.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true]);
    assert_eq!(exact.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap(), vec![0, 2, 0, 2]);

    // Keep the exact end bytes, but let each start distribute mass over both
    // legal UTF-8 boundaries. Sampling is detached; its selected legal points
    // must still have a finite, nonzero likelihood gradient in the shared path.
    let support=source.canonical_width;
    let mut soft=exact_byte_weights(support);
    soft[1]=0.0;
    soft[2*support+1]=0.0;
    let weights=float(soft,[1,4,support],&device).require_grad();
    let evidence=source.canonical_byte_evidence(weights.clone());
    let proposed=source.sample(&draws,&projection,&context,&uniforms,Some(&evidence));
    assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(), vec![true]);
    assert_eq!(proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap(), vec![0, 2, 0, 2]);
    let logs = projection.point_log_probs(&context, int(vec![0; 4], [4], &device),
        int(vec![0, 1, 2, 3], [4], &device),
        proposed.coordinates.slice([0..1, 0..1, 1..5]).reshape([4]),
        proposed.byte_offsets.reshape([4]),boolean(vec![true;4],[4],&device),Some(&evidence));
    let expected = [-2.0f32.ln(), 0.0, -2.0f32.ln(), 0.0];
    for (actual, expected) in values(logs.clone()).into_iter().zip(expected) {
        assert!(actual.is_finite() && (actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
    let gradients = logs.sum().neg().backward();
    for (index,gradient) in [query.grad(&gradients).expect("query gradient"),
        source_logits.grad(&gradients).expect("source gradient"),weights.grad(&gradients).expect("canonical evidence gradient")].into_iter().enumerate() {
        let gradient=values(gradient);
        assert!(gradient.iter().all(|value|value.is_finite()));
        assert!(gradient.iter().any(|value|value.abs()>0.1),"legal alternatives must receive a likelihood gradient");
        if index<2 {assert!(gradient.chunks_exact(classes).all(|row|row[1]==0.0),"UTF-8 continuation byte has no gradient");}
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

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_overlapping_cover_proposals_match_full_canonical_alias_union() {
    use crate::joint_circuit::{CircuitEvidence,JointCircuitConfig,JointGoldEvents,RelationDomains};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![1]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
        &[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]}],
        Tensor::zeros([2],&device)).unwrap();
    let source=GpuSamplingSource::new(&context,None).unwrap();
    let aliases=context.span_endpoints(0,0,0,2);
    assert_eq!(aliases.len(),4,"both legal start encodings pair with both end encodings");
    let scored:Vec<[i32;5]>=(0i32..16).map(|i|[1,(i>>3)&1,(i>>2)&1,(i>>1)&1,i&1]).collect();
    let mut coordinates=Vec::new();
    for ss in 0..2 {for se in 0..2 {for os in 0..2 {for oe in 0..2 {
        coordinates.extend([1,ss,se,os,oe]);
    }}}}
    let proposed=source.from_endpoints(int(coordinates.clone(),[1,16,5],&device),
        int((0..16).flat_map(|_|[0,2,0,2]).collect(),[1,16,4],&device),
        boolean(vec![true;16],[1,16],&device),&context);
    let valid=proposed.valid.to_data().try_to_vec_as::<bool>().unwrap();
    let reasons=proposed.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap();
    let accepted:Vec<[i32;5]>=coordinates.chunks_exact(5).zip(&valid).filter_map(|(address,&valid)|
        valid.then(||address.try_into().unwrap())).collect();
    assert_eq!(accepted,scored,"accepted addresses must be exactly the scored disjoint token events");
    for ((address,&valid),reason) in coordinates.chunks_exact(5).zip(&valid).zip(reasons) {
        assert!(valid,"legal increasing raw span must retain alias {address:?}");
        assert_eq!(reason,0);
    }
    assert_eq!(proposed.coordinates.to_data().try_to_vec_as::<i32>().unwrap(),coordinates,"no alias repair");
    assert!(proposed.raw_spans.to_data().try_to_vec_as::<i64>().unwrap().chunks_exact(4).all(|raw|raw==[0,2,0,2]));

    // Exact supplied inventory membership also accepts a legal reversed-token alias.
    let inventory=vec![vec![vec![[1,0,0,2]]]];
    let supplied=GpuSamplingSource::new(&context,Some(&inventory)).unwrap();
    let reversed=supplied.from_endpoints(int(vec![1,1,0,1,0],[1,1,5],&device),
        int(vec![0,2,0,2],[1,1,4],&device),boolean(vec![true],[1,1],&device),&context);
    assert_eq!(reversed.valid.to_data().try_to_vec_as::<bool>().unwrap(),vec![true]);
    assert_eq!(reversed.rejection_reasons.to_data().try_to_vec_as::<i32>().unwrap(),vec![0]);

    // Independent exact-event oracle: explicitly sum all sixteen complete token
    // events, with ordinary two-softmax byte factors, then compare attached VJPs.
    let model=JointCircuitConfig::new(2).with_states(2).init(&device);
    let evidence=CircuitEvidence::empty(1,1,&device);
    let gold=JointGoldEvents::from_host(vec![0;16],scored.iter().flatten().map(|&token|i64::from(token)).collect(),
        vec![0;16],vec![true;5],1,&device);
    let mut results=Vec::new();
    for oracle in [false,true] {
        let query=float((0..12).map(|i|(i%5) as f32*0.13-0.2).collect(),[4,1,3],&device).require_grad();
        let byte_source=float((0..9).map(|i|(i%7) as f32*0.17-0.3).collect(),[1,3,3],&device).require_grad();
        let weights=float((0..4*source.canonical_width).map(|i|(i%7) as f32*0.11-0.4).collect(),
            [1,4,source.canonical_width],&device).require_grad();
        let canonical=source.canonical_byte_evidence(weights.clone());
        let token_logits:[Tensor<3>;4]=std::array::from_fn(|field|
            float(vec![0.1*field as f32,-0.3,0.2],[1,1,3],&device).require_grad());
        let call=model.call(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2],&device),
            &token_logits,&model.endpoint_tables(&context),
            &Tensor::from_data(TensorData::new(vec![1.0f32,0.0,0.0,1.0],[2,2]),&device),
            &RelationDomains::all_source(&context,2,0),&Tensor::ones([1,1],&device),&evidence);
        let root=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2,2],&device));
        let prepared=root.prepared(&evidence);
        let loss=if oracle {
            let mut factors=Vec::new();
            for address in &scored {
                let mut factor=Tensor::zeros([1],&device);
                for field in 0..4 {
                    let token=address[field+1] as usize;let byte=if field%2==0 {0}else{2};
                    let logits=query.clone().slice([field..field+1,0..1,0..3]).reshape([3])
                        +byte_source.clone().slice([0..1,token..token+1,0..3]).reshape([3]);
                    let base=log_softmax(logits,0);
                    let weighted=base+weights.clone().slice([0..1,field..field+1,0..3]).reshape([3]);
                    factor=factor+log_softmax(weighted,0).slice([byte..byte+1]);
                }
                factors.push(factor);
            }
            prepared.event_nll_with_log_factors(&gold,&Tensor::cat(factors,0)).sum()
        }else{
            let projection=GpuByteProjection{query:query.clone(),source:byte_source.clone()};
            let raw=Tensor::<2,Int>::from_data(TensorData::new(vec![0i64,2,0,2],[1,4]),(&device,DType::I64));
            source.raw_event_log_probs(&prepared,&int(vec![0],[1],&device),&int(vec![1],[1],&device),
                &raw,&boolean(vec![true],[1],&device),&projection,&context,Some(&canonical),0).neg().sum()
        };
        let value=values(loss.clone());
        let gradients=loss.backward();
        let mut derivatives=vec![values(query.grad(&gradients).expect("query gradient")),
            values(byte_source.grad(&gradients).expect("source gradient")),
            values(weights.grad(&gradients).expect("byte evidence gradient"))];
        derivatives.extend(token_logits.iter().map(|logits|values(logits.grad(&gradients).expect("token gradient"))));
        results.push((value,derivatives));
    }
    for (actual,expected) in std::iter::once((&results[0].0,&results[1].0))
        .chain(results[0].1.iter().zip(&results[1].1)) {
        assert_eq!(actual.len(),expected.len());
        for (&actual,&expected) in actual.iter().zip(expected) {
            assert!(actual.is_finite()&&expected.is_finite());
            assert!((actual-expected).abs()<3e-4*(1.0+expected.abs()),"{actual} != {expected}");
        }
    }
    assert!(results[0].1.iter().all(|gradient|gradient.iter().any(|value|value.abs()>1e-5)),
        "the value/gradient oracle must exercise every attached input");
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_supplied_overlapping_alias_inventory_keeps_exact_canonical_law() {
    use crate::joint_circuit::{CircuitEvidence,JointCircuitConfig,JointGoldEvents,RelationDomains,SuppliedSpans};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[2],2),&[vec![1]]).unwrap();
    let context=SourcePointerContext::new(&plan,Tensor::zeros([1,2,2],&device),
        &[SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2),(0,2)]}],
        Tensor::zeros([2],&device)).unwrap();
    let all_aliases=vec![[0,0,0,2],[0,1,0,2],[1,0,0,2],[1,1,0,2]];
    let coordinates:Vec<i64>=(0i64..16).flat_map(|i|[1,(i>>3)&1,(i>>2)&1,(i>>1)&1,i&1]).collect();
    let gold=JointGoldEvents::from_host(vec![0;16],coordinates,vec![0;16],vec![true;5],1,&device);
    let empty=JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
    let projection=GpuByteProjection::new(&std::array::from_fn(|_|Tensor::zeros([1,1,2],&device)),&context);
    let evidence=CircuitEvidence::empty(1,1,&device);
    let model=JointCircuitConfig::new(2).with_states(2).init(&device);
    let call=model.call(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2],&device),
        &std::array::from_fn(|_|Tensor::zeros([1,1,3],&device)),&model.endpoint_tables(&context),
        &Tensor::from_data(TensorData::new(vec![1.0f32,0.0,0.0,1.0],[2,2]),&device),
        &RelationDomains::all_source(&context,2,0),&Tensor::ones([1,1],&device),&evidence);
    let root=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2,2],&device));
    for aliases in [all_aliases,vec![[1,0,0,2]]] {
        let inventory=vec![vec![aliases]];
        let supplied=root.with_supplied_spans(Some(SuppliedSpans{spans:inventory.clone(),no_relation:0,
            role_log_factors:std::array::from_fn(|_|Tensor::full([1,1,inventory[0][0].len()],(1.0f64/9.0).ln(),&device))}));
        let prepared=supplied.prepared(&evidence);
        let source=GpuSamplingSource::new(&context,Some(&inventory)).unwrap();
        let raw=Tensor::<2,Int>::from_data(TensorData::new(vec![0i64,2,0,2],[1,4]),(&device,DType::I64));
        let actual=values(source.raw_event_log_probs(&prepared,&int(vec![0],[1],&device),&int(vec![1],[1],&device),
            &raw,&boolean(vec![true],[1],&device),&projection,&context,None,0))[0];
        let expected=values(prepared.event_nll(&gold).neg())[0];
        let p_empty=values(prepared.event_nll(&empty).neg().exp())[0];
        assert!((actual-expected).abs()<2e-5,"all supplied canonical aliases: {actual} != {expected}");
        assert!((actual.exp()+p_empty-1.0).abs()<2e-5,"canonical positive event plus EMPTY exhausts the supplied law");
    }
}

#[test]
#[ignore = "CUDA regression; requires DRE_TEST_GPU=1"]
fn gpu_nonoverlapping_proposal_support_scores_and_empty_odds_stay_unchanged() {
    use crate::joint_circuit::{CircuitEvidence,JointCircuitConfig,JointGoldEvents,RelationDomains};
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device();
    for (text,covers) in [
        ("ab",vec![(0,1),(1,2)]),
        ("ab",vec![(0,1),(1,1),(1,2)]),
        ("a b",vec![(0,1),(2,3)]),
    ] {
        assert!(covers.windows(2).all(|pair|pair[0].0<=pair[1].0&&pair[0].1<=pair[1].1&&pair[0].1<=pair[1].0),
            "address-support equality requires monotone AND non-overlapping covers");
        let tokens=covers.len();
        let plan=SlotPlan::queries(&DocumentLayout::one_document_per_row(&[tokens],tokens),&[vec![1]]).unwrap();
        let context=SourcePointerContext::new(&plan,Tensor::zeros([1,tokens,2],&device),
            &[SourcePointerDocument{row:0,document:0,first_token:0,text,token_offsets:&covers}],
            Tensor::zeros([2],&device)).unwrap();
        let source=GpuSamplingSource::new(&context,None).unwrap();
        let endpoints:Vec<_>=covers.iter().enumerate().flat_map(|(token,&(start,end))|
            (0..=end-start).map(move |byte|(token,byte,start+byte))).collect();
        // Test-only reconstruction of the pre-repair predicate: legal real
        // endpoints, increasing raw bytes, and intersection with source cover.
        let old_role=|a:(usize,usize,usize),b:(usize,usize,usize)|
            a.2<b.2&&covers.iter().any(|&(start,end)|start<b.2&&a.2<end);
        let mut coordinates=Vec::new();let mut bytes=Vec::new();let mut old_valid=Vec::new();
        let mut raw_events=std::collections::BTreeSet::new();
        for &ss in &endpoints {for &se in &endpoints {for &os in &endpoints {for &oe in &endpoints {
            coordinates.extend([1,ss.0 as i32,se.0 as i32,os.0 as i32,oe.0 as i32]);
            bytes.extend([ss.1 as i32,se.1 as i32,os.1 as i32,oe.1 as i32]);
            let valid=old_role(ss,se)&&old_role(os,oe);old_valid.push(valid);
            if valid {raw_events.insert([ss.2 as i64,se.2 as i64,os.2 as i64,oe.2 as i64]);}
        }}}}
        assert!(old_valid.iter().any(|&valid|valid));
        let count=old_valid.len();
        let model=JointCircuitConfig::new(2).with_states(2).init(&device);
        let evidence=CircuitEvidence::empty(1,1,&device);
        let call=model.call(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2],&device),
            &std::array::from_fn(|_|Tensor::zeros([1,1,tokens+1],&device)),&model.endpoint_tables(&context),
            &Tensor::from_data(TensorData::new(vec![1.0f32,0.0,0.0,1.0],[2,2]),&device),
            &RelationDomains::all_source(&context,2,0),&Tensor::ones([1,1],&device),&evidence);
        let root=call.with_document_root(Tensor::zeros([1,1,2],&device),Tensor::zeros([1,1,2,2],&device));
        let prepared=root.prepared(&evidence);
        let projection=GpuByteProjection::new(&std::array::from_fn(|_|Tensor::zeros([1,1,2],&device)),&context);
        let records=raw_events.len()+1;
        let raw=Tensor::<2,Int>::from_data(TensorData::new(
            raw_events.iter().flatten().copied().chain([0i64;4]).collect(),[records,4]),(&device,DType::I64));
        let relations=int((0..records).map(|index|if index+1==records {0}else{1}).collect(),[records],&device);
        let score=||source.raw_event_log_probs(&prepared,&int(vec![0;records],[records],&device),&relations,
            &raw,&boolean(vec![true;records],[records],&device),&projection,&context,None,0);
        let before=values(score());
        let proposed=source.from_endpoints(int(coordinates.clone(),[1,count,5],&device),
            int(bytes.clone(),[1,count,4],&device),boolean(vec![true;count],[1,count],&device),&context);
        assert_eq!(proposed.valid.to_data().try_to_vec_as::<bool>().unwrap(),old_valid,
            "the complete accepted address set must not change for non-overlapping covers: {covers:?}");
        assert_eq!(proposed.coordinates.to_data().try_to_vec_as::<i32>().unwrap(),coordinates);
        assert_eq!(proposed.byte_offsets.to_data().try_to_vec_as::<i32>().unwrap(),bytes);
        let after=values(score());
        assert_eq!(before,after,"validation cannot change any circuit raw-event score");
        let empty=JointGoldEvents::from_host(vec![0],vec![0;5],vec![0],vec![true,false,false,false,false],1,&device);
        let empty_logp=values(prepared.event_nll(&empty).neg())[0];
        assert!((before[records-1]-empty_logp).abs()<2e-5);
        for (&before,&after) in before[..records-1].iter().zip(&after[..records-1]) {
            assert!(before.is_finite()&&after.is_finite()&&empty_logp.is_finite());
            assert_eq!(before-empty_logp,after-empty_logp,"EMPTY log odds must stay unchanged");
        }
    }
}
