use super::*;
use dre_core::DocumentLayout;

#[test]
fn lngram_config_address_space_is_checked_before_allocation() {
    let native = LngramConfig::new();
    assert_eq!(native.table_rows(2), 16_384);
    assert_eq!(native.table_rows(3), 262_144);
    let binary = LngramConfig::new().with_routes(1).with_bits_per_route(1);
    assert_eq!(binary.table_rows(30), 1usize << 30);
    assert!(std::panic::catch_unwind(|| binary.table_rows(31)).is_err());
    assert!(std::panic::catch_unwind(|| native.table_rows(16)).is_err());
    assert!(std::panic::catch_unwind(|| native.table_rows(usize::MAX)).is_err());
    assert!(std::panic::catch_unwind(|| native.table_rows(0)).is_err());
    assert!(std::panic::catch_unwind(|| LngramConfig::new().with_routes(usize::MAX).table_rows(1)).is_err());
    assert!(std::panic::catch_unwind(|| LngramConfig::new().with_routes(0).table_rows(1)).is_err());
    assert!(std::panic::catch_unwind(|| LngramConfig::new().with_bits_per_route(usize::MAX).alphabet()).is_err());
}

// This oracle is scalar arithmetic over small explicit CUDA operands, not a CPU
// model backend. The probability VJP is independently checked by differences.
fn reference(symbols: &[i32], p: &[f64], table: &[f32], starts: &[i32], ends: &[i32], order: usize, expectation: bool) -> Vec<f64> {
    let (batch,time,routes,width,dim)=(3,8,2,2,3);
    let alphabet=1usize<<width; let rows=alphabet.pow(order as u32);
    let mut output=vec![0.0;batch*time*routes*dim];
    for b in 0..batch { for t in 0..time { for r in 0..routes {
        if t as i32-starts[b*time+t] < order as i32-1 || t as i32>ends[b*time+t] { continue; }
        let address: usize=(0..order).map(|slot|symbols[((b*time+t+1-order+slot)*routes)+r] as usize*alphabet.pow(slot as u32)).sum();
        for c in 0..dim {
            let row=|address: usize| table[(r*rows+address)*dim+c] as f64;
            let mut total=0.0;
            for slot in 0..order {
                let source=t+1-order+slot; let symbol=symbols[(b*time+source)*routes+r] as usize;
                let prob=|bit: usize| p[((b*time+source)*routes+r)*width+bit];
                let stride=alphabet.pow(slot as u32);
                if expectation {
                    total+=(0..alphabet).map(|code| {
                        let probability: f64=(0..width).map(|bit|if (code>>bit)&1==1 {prob(bit)}else{1.0-prob(bit)}).product();
                        probability*row(address-symbol*stride+code*stride)
                    }).sum::<f64>();
                } else {
                    total+=(0..width).map(|bit| {
                        let forced_one=address-symbol*stride+(symbol | (1<<bit))*stride;
                        let forced_zero=address-symbol*stride+(symbol & !(1<<bit))*stride;
                        prob(bit)*(row(forced_one)-row(forced_zero))
                    }).sum::<f64>();
                }
            }
            output[((b*time+t)*routes+r)*dim+c]=total;
        }
    }}}
    output
}
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn lngram_batched_addresses_counterfactual_values_and_adjoints_cuda() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
    let device=dre_core::gpu_device().autodiff();
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![1,2,4],vec![5],vec![]],8),&device);
    let (starts,ends)=layout.host.limits_host();
    let symbols: Vec<i32>=(0..3*8*2).map(|i|((i*7+3)%4) as i32).collect();
    let symbols_tensor=Tensor::<3,Int>::from_data(TensorData::new(symbols.clone(),[3,8,2]),&device);
    let orders=[3,1,2,9];
    let local=routing::addresses(&symbols_tensor,&orders,4,&layout);
    let actual=local.to_data().try_to_vec_as::<i32>().unwrap();
    for (index,&order) in orders.iter().enumerate() { for b in 0..3 { for t in 0usize..8 { for r in 0..2 {
        let expected: i32=(0..order).filter_map(|slot|t.checked_sub(order-1-slot).map(|source|symbols[(b*8+source)*2+r]*(4i32.pow(slot as u32)))).sum();
        assert_eq!(actual[((index*3+b)*8+t)*2+r],expected);
    }}}}
    // Exact reuse across cloned layouts and autodiff conversions, with no tape
    // retained: a second builder must never execute.
    let key=dre_core::LayoutTableKey::LngramOrders(orders.to_vec());
    let cached=layout.tables(key.clone(),|_,_|panic!("duplicate routing metadata upload"));
    let read_only=layout.without_autodiff();
    let cached_again=read_only.tables(key,|_,_|panic!("autodiff view rebuilt metadata"));
    assert!(std::sync::Arc::ptr_eq(&cached,&cached_again));
    assert!(cached.indices.iter().all(|v|!v.device().is_autodiff()));
    let probabilities: Vec<f64>=(0..3*8*2*2).map(|i|(0.2+0.6*((i*13%31) as f64/31.0)) as f32 as f64).collect();
    let upstream: Vec<f32>=(0..3*8*2*3).map(|i|((i*11+7) as f32*0.09).cos()).collect();
    for expectation in [false,true] { for (index,&order) in orders[..3].iter().enumerate() {
        let rows=2*4usize.pow(order as u32);
        let table: Vec<f32>=(0..rows*3).map(|i|((i*17+1) as f32*0.07).sin()).collect();
        let table_tensor=Tensor::from_data(TensorData::new(table.clone(),[rows,3]),&device).require_grad();
        let p=Tensor::from_data(TensorData::new(probabilities.iter().map(|&v|v as f32).collect::<Vec<_>>(),[3,8,2,2]),&device).require_grad();
        let address=local.clone().slice_dim(0,index..index+1).reshape([3,8,2]);
        let output=routing::surrogate(table_tensor.clone().set_require_grad(false),address,&symbols_tensor,&p,&layout,order,expectation);
        let expected=reference(&symbols,&probabilities,&table,&starts,&ends,order,expectation);
        let values=output.to_data().try_to_vec_as::<f32>().unwrap();
        for (a,e) in values.iter().zip(&expected) { assert!((*a as f64-e).abs()<3e-5,"value {a} != {e}"); }
        let grads=(output*Tensor::from_data(TensorData::new(upstream.clone(),[3,8,2,3]),&device)).sum().backward();
        assert!(table_tensor.grad(&grads).is_none(),"private counterfactual tables must not receive adjoints");
        let actual=p.grad(&grads).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        let objective=|p: &[f64]| reference(&symbols,p,&table,&starts,&ends,order,expectation).iter().zip(&upstream).map(|(a,&g)|a*g as f64).sum::<f64>();
        for i in 0..probabilities.len() {
            let mut plus=probabilities.clone(); let mut minus=probabilities.clone();
            plus[i]+=1e-4; minus[i]-=1e-4;
            let expected=(objective(&plus)-objective(&minus))/2e-4;
            assert!((actual[i] as f64-expected).abs()<4e-5+2e-5*expected.abs(),"dp[{i}] {} != {expected}",actual[i]);
        }
    }}
    device.sync().unwrap();
}
