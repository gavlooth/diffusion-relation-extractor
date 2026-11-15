use super::*;
use burn::prelude::Device;
use burn::tensor::TensorData;

fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor.to_data().try_to_vec_as::<f32>().unwrap().into_iter().map(f64::from).collect()
}

fn close(actual: f64, expected: f64) {
    assert!(actual.is_finite() && (actual - expected).abs() < 2e-5 * (1.0 + expected.abs()),
        "{actual} != {expected}");
}

fn evidence_case(query_values: [f32; 2], source_values: [f32; 2], device: &Device) {
    let query = Tensor::from_data(TensorData::new(query_values.repeat(4), [4, 1, 2]), device).require_grad();
    let source = Tensor::from_data(TensorData::new([source_values,[23.0,-41.0]].concat(), [1, 2, 2]), device).require_grad();
    let weights = Tensor::from_data(TensorData::new(vec![1.0f32, -1.0,0.3].repeat(4), [4, 1, 3]), device).require_grad();
    let upstream = [0.25f32, -0.5, 1.5, 2.0];
    let aliases=Tensor::<3,Int>::from_data(TensorData::new(vec![40i64,41,-1,-1],[1,2,2]),device);
    let ranges=Tensor::<2,Int>::from_data(TensorData::new(vec![40i64,42],[1,2]),device);
    let result = integrate(query.clone(), source.clone(), weights.clone(),aliases,ranges, Tensor::zeros([1, 2, 2], device),
        Tensor::zeros([1, 2], device));
    // Independent f64 enumeration of the actual representable base scores.
    let a = std::array::from_fn::<_, 2, _>(|i| f64::from(query_values[i] + source_values[i]));
    let maximum = a[0].max(a[1]);
    let base: [f64; 2] = a.map(|v| (v - maximum).exp());
    let weighted = [base[0] * 1.0f64.exp(), base[1] * (-1.0f64).exp()];
    let z = base.iter().sum::<f64>();
    let zw = weighted.iter().sum::<f64>();
    let expected = zw.ln() - z.ln();
    for row in values(result.clone()).chunks_exact(2) {close(row[0],expected);close(row[1],0.3);}
    if query_values == [1.0e8; 2] { close(expected, 1.0f64.cosh().ln()); }
    let gradient_values=upstream.into_iter().flat_map(|g|[g,0.0]).collect::<Vec<_>>();
    let gradients = (result * Tensor::from_data(TensorData::new(gradient_values, [4, 1, 2]), device)).sum().backward();
    let q = values(query.grad(&gradients).unwrap());
    let s = values(source.grad(&gradients).unwrap());
    let w = values(weights.grad(&gradients).unwrap());
    for byte in 0..2 {
        let p = base[byte] / z;
        let r = weighted[byte] / zw;
        for field in 0..4 {
            close(q[field * 2 + byte], f64::from(upstream[field]) * (r - p));
            close(w[field * 3 + byte], f64::from(upstream[field]) * r);
        }
        close(s[byte], upstream.into_iter().map(f64::from).sum::<f64>() * (r - p));
    }
    for field in 0..4 {assert_eq!(w[field*3+2],0.0);}
    assert_eq!(&s[2..],&[0.0,0.0]);
}

fn hard_exclusion_case(device:&Device) {
    let query = Tensor::zeros([4, 1, 2], device).require_grad();
    let source = Tensor::zeros([1, 2, 2], device).require_grad();
    let weights = Tensor::from_data(TensorData::new(
        vec![0.0f32,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,
            0.0,f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0], [4, 1, 3]), device).require_grad();
    let aliases=Tensor::<3,Int>::from_data(TensorData::new(vec![40i64,41,-1,-1],[1,2,2]),device);
    let ranges=Tensor::<2,Int>::from_data(TensorData::new(vec![40i64,42],[1,2]),device);
    let result = integrate(query.clone(), source, weights.clone(),aliases,ranges,Tensor::zeros([1, 2, 2], device),
        Tensor::zeros([1, 2], device));
    let host = values(result.clone());
    close(host[0], -2.0f64.ln());close(host[4], -2.0f64.ln());
    assert_eq!(host[2], f64::NEG_INFINITY);assert_eq!(host[6], f64::NEG_INFINITY);
    let gradients=result.clone().mask_fill(result.equal_elem(f32::NEG_INFINITY),0.0).sum().backward();
    let q = values(query.grad(&gradients).unwrap());
    let w = values(weights.grad(&gradients).unwrap());
    for row in [1, 3] { for byte in 0..2 {
        assert_eq!(q[row * 2 + byte], 0.0);assert_eq!(w[row * 3 + byte], 0.0);
    }}
    for row in 0..4 {assert_eq!(w[row*3+2],1.0);}
}

fn canonical_alias_case(device:&Device) {
    let (fields,owners,batches,tokens,classes,canonical)=(4,4,2,4,3,6);
    let qv:Vec<f32>=(0..fields*owners*classes).map(|i|(i as f32%7.0-3.0)*0.2).collect();
    let sv:Vec<f32>=(0..batches*tokens*classes).map(|i|(i as f32%11.0-5.0)*0.15).collect();
    let wv:Vec<f32>=(0..fields*owners*canonical).map(|i|(i as f32%13.0-6.0)*0.3).collect();
    // Pair-distinct weights at the same byte, and one canonical boundary at
    // three source addresses. Batch one has singleton positive NONE support.
    let aliases=vec![40i64,41,-1,41,42,41,42,-1,43,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1];
    let ranges=vec![40i64,44,40,44,100,100,100,100];
    let outside:Vec<f32>=aliases.iter().map(|&a|if a<0 {1.0}else{0.0}).collect();
    let missing:Vec<f32>=(0..owners*tokens).map(|i|if i/tokens>=2&&i%tokens<tokens-1 {1.0}else{0.0}).collect();
    let upstream:Vec<f32>=(0..fields*owners*tokens).map(|i|(i as f32%9.0-4.0)*0.25).collect();
    let query=Tensor::from_data(TensorData::new(qv.clone(),[fields,owners,classes]),device).require_grad();
    let source=Tensor::from_data(TensorData::new(sv.clone(),[batches,tokens,classes]),device).require_grad();
    let weights=Tensor::from_data(TensorData::new(wv.clone(),[fields,owners,canonical]),device).require_grad();
    let result=integrate(query.clone(),source.clone(),weights.clone(),
        Tensor::from_data(TensorData::new(aliases.clone(),[batches,tokens,classes]),device),
        Tensor::from_data(TensorData::new(ranges.clone(),[owners,2]),device),
        Tensor::from_data(TensorData::new(outside.clone(),[batches,tokens,classes]),device),
        Tensor::from_data(TensorData::new(missing.clone(),[owners,tokens]),device));
    let actual=values(result.clone());
    let mut dq=vec![0.0;qv.len()];let mut ds=vec![0.0;sv.len()];let mut dw=vec![0.0;wv.len()];
    for field in 0..fields {for owner in 0..owners {for token in 0..tokens {
        let at=(field*owners+owner)*tokens+token;let wb=(field*owners+owner)*canonical;
        let g=f64::from(upstream[at]);let first=ranges[owner*2];let count=(ranges[owner*2+1]-first) as usize;
        if missing[owner*tokens+token]!=0.0 {assert_eq!(actual[at],0.0);continue;}
        if token==tokens-1 {close(actual[at],f64::from(wv[wb+count]));dw[wb+count]+=g;continue;}
        let qb=(field*owners+owner)*classes;let sb=((owner/2)*tokens+token)*classes;
        let legal:Vec<usize>=(0..classes).filter(|&byte|outside[sb+byte]==0.0).collect();
        let scores:Vec<f64>=legal.iter().map(|&byte|f64::from(qv[qb+byte]+sv[sb+byte])).collect();
        let max=scores.iter().copied().fold(f64::NEG_INFINITY,f64::max);
        let base:Vec<f64>=scores.iter().map(|&x|(x-max).exp()).collect();
        let weighted:Vec<f64>=base.iter().zip(&legal).map(|(&p,&byte)|p*f64::from(wv[wb+(aliases[sb+byte]-first) as usize]).exp()).collect();
        let z=base.iter().sum::<f64>();let zw=weighted.iter().sum::<f64>();
        close(actual[at],zw.ln()-z.ln());
        for ((&byte,&p),&r) in legal.iter().zip(&base).zip(&weighted) {
            dq[qb+byte]+=g*(r/zw-p/z);ds[sb+byte]+=g*(r/zw-p/z);
            dw[wb+(aliases[sb+byte]-first) as usize]+=g*r/zw;
        }
    }}}
    let gradients=(result*Tensor::from_data(TensorData::new(upstream,[fields,owners,tokens]),device)).sum().backward();
    for (actual,expected) in [(values(query.grad(&gradients).unwrap()),dq),
        (values(source.grad(&gradients).unwrap()),ds),(values(weights.grad(&gradients).unwrap()),dw)] {
        for (a,e) in actual.into_iter().zip(expected) {close(a,e);}
    }
}

fn admission(device:&Device) {
    evidence_case([1.0e8;2],[0.0;2],device);
    evidence_case([0.2,-0.7],[0.3,0.4],device);
    hard_exclusion_case(device);
    canonical_alias_case(device);
}

#[test]
fn canonical_byte_evidence_normalization_and_vjp_cube_cpu() {
    admission(&Device::cpu().autodiff());
}

#[test]
#[ignore = "CUDA backend; requires DRE_TEST_GPU=1"]
fn byte_evidence_common_offset_and_vjp_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    admission(&dre_core::gpu_device().autodiff());
}
