use super::*;
use burn::prelude::{Device,TensorData};
use crate::chain_kernels::safe_log;

fn host<const D:usize>(x:Tensor<D>)->Vec<f64>{x.inner().into_data().convert::<f32>().try_into_vec::<f32>().unwrap().into_iter().map(f64::from).collect()}
fn tensor(data:Vec<f32>,shape:[usize;3],device:&Device)->Tensor<3>{Tensor::from_data(TensorData::new(data,shape),device)}
fn close(actual:&[f64],expected:&[f64],tolerance:f64){
    for (i,(&actual,&expected)) in actual.iter().zip(expected).enumerate(){
        assert!(if expected==f64::NEG_INFINITY{actual==expected}else{actual.is_finite()&&(actual-expected).abs()<=tolerance*expected.abs().max(1.0)},"entry {i}: {actual} vs {expected}");
    }
    assert_eq!(actual.len(),expected.len());
}
fn fixture(device:&Device,far:bool)->(Tensor<3>,Tensor<3>,Tensor<3>){
    let a=tensor(if far{vec![0.0,-95.0,0.0,-200.0,0.0,-2.0]}else{vec![0.0,-473.6,-200.0,0.0,0.0,-2.0]},[1,3,2],device).expand([2,3,2]);
    // A broadcast document axis and a transposed, non-contiguous table view.
    let b=tensor(if far{vec![-95.0,0.0,-200.0,0.0,0.0,0.0]}else{vec![0.0,-35.0,-20.0,-10.0,-35.0,0.0]},[1,3,2],device)
        .swap_dims(1,2).expand([2,2,3]);
    let d=tensor((0..18).map(|i|(i as f32-8.0)/9.0).collect(),[2,3,3],device);
    (a,b,d)
}
fn oracle(a:&Tensor<3>,b:&Tensor<3>,d:&Tensor<3>)->(Vec<f64>,Vec<f64>,Vec<f64>){
    let ([docs,rows,values],[tables,_,columns])=(a.dims(),b.dims());let (a,b,d)=(host(a.clone()),host(b.clone()),host(d.clone()));
    let mut total=vec![0.0;docs*rows*columns];let mut da=vec![0.0;a.len()];let mut db=vec![0.0;b.len()];
    for doc in 0..docs{for q in 0..rows{for z in 0..columns{
        let table_doc=if tables==1 {0} else {doc};
        let term=|v|a[(doc*rows+q)*values+v]+b[(table_doc*values+v)*columns+z];
        let top=(0..values).map(term).fold(f64::NEG_INFINITY,f64::max);
        let n=if top==f64::NEG_INFINITY{top}else{top+(0..values).map(|v|(term(v)-top).exp()).sum::<f64>().ln()};
        let index=(doc*rows+q)*columns+z;total[index]=n;
        if n.is_finite(){for v in 0..values{
            let share=d[index]*(term(v)-n).exp();da[(doc*rows+q)*values+v]+=share;db[(table_doc*values+v)*columns+z]+=share;
        }}
    }}}
    (total,da,db)
}
fn counted(a:Tensor<3>,b:Tensor<3>)->(Vec<f64>,Vec<f64>){
    let [docs,rows,_]=a.dims();let columns=b.dims()[2];
    let output=Tensor::<3>::from_dispatch(<burn::backend::Dispatch as LogProductOps>::log_product(a.into_dispatch(),b.into_dispatch(),true));
    (host(output.clone().slice([0..docs,0..rows,0..columns])),host(output.slice([0..docs,0..rows,columns..2*columns])))
}
fn cases(device:&Device){
    for far in [false,true]{
        let (a,b,d)=fixture(device,far);let (expected,da,db)=oracle(&a,&b,&d);
        let shifted=Shifted::new(&a,&b);let mass=host(shifted.mass.clone());
        let (actual,flags)=counted(a.clone(),b.clone());
        let expected_flags=mass.iter().map(|&p|f64::from(u8::from(p<=f64::from(threshold(2))))).collect::<Vec<_>>();
        assert_eq!(flags,expected_flags,"only outputs failing the range criterion are repaired");
        assert_eq!(flags.iter().sum::<f64>(),if far{8.0}else{0.0});
        close(&actual,&expected,1e-5);
        let (actual_da,actual_db)=log_product_derivative(a.clone(),b.clone(),d.clone());
        let (actual_da,actual_db)=(host(actual_da),host(actual_db));
        close(&actual_da,&da,2e-4);close(&actual_db,&db,2e-4);
        if !far{
            // Today's finite, correct path: same GEMM, shifts and derivative expression.
            let ordinary=safe_log(shifted.mass.clone())+shifted.left+shifted.right;
            close(&actual,&host(ordinary),1e-5);
            let empty=shifted.mass.clone().lower_equal_elem(0.0);
            let ratio=(d/shifted.mass.clamp_min(f32::MIN_POSITIVE)).mask_fill(empty,0.0);
            let old_da=shifted.a.clone()*ratio.clone().matmul(shifted.b.clone().swap_dims(1,2));
            let old_db=shifted.b*shifted.a.swap_dims(1,2).matmul(ratio);
            close(&actual_da,&host(old_da),1e-5);
            close(&actual_db,&host(old_db),1e-5);
        }
        // Direct autodiff of the primitive, not only the circuit's manual adjoints.
        let (a,b,d)=fixture(&device.clone().autodiff(),far);let (a,b)=(a.require_grad(),b.require_grad());
        let grads=(log_product(a.clone(),b.clone())*d).sum().backward();
        close(&host(a.grad(&grads).unwrap()),&da,2e-4);close(&host(b.grad(&grads).unwrap()),&db,2e-4);
    }
    // The conservative detector also repairs representable products. Preserve
    // today's finite, correct result and adjoints on both sides of its threshold.
    for depth in [60.0f32,75.0] {
        let a=tensor(vec![0.0,-depth],[1,1,2],device);let b=tensor(vec![-depth,0.0],[1,2,1],device);
        let d=tensor(vec![1.0],[1,1,1],device);let shifted=Shifted::new(&a,&b);
        let ordinary=host(safe_log(shifted.mass.clone())+shifted.left+shifted.right);
        let (total,flags)=counted(a.clone(),b.clone());assert_eq!(flags,vec![if depth==60.0{0.0}else{1.0}]);
        close(&[total[0]+f64::from(depth)],&[ordinary[0]+f64::from(depth)],1e-5);
        let ratio=d.clone()/shifted.mass;
        let old_da=shifted.a.clone()*ratio.clone().matmul(shifted.b.clone().swap_dims(1,2));
        let old_db=shifted.b*shifted.a.swap_dims(1,2).matmul(ratio);
        let (da,db)=log_product_derivative(a,b,d);
        close(&host(da),&host(old_da),1e-5);close(&host(db),&host(old_db),1e-5);
    }
    let a=tensor(vec![f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,-200.0],[1,2,2],device);
    let b=tensor(vec![f32::NEG_INFINITY,0.0,f32::NEG_INFINITY,0.0],[1,2,2],device);
    let d=tensor(vec![1.0;4],[1,2,2],device);let (expected,da,db)=oracle(&a,&b,&d);
    let (total,flags)=counted(a.clone(),b.clone());
    assert_eq!(flags,vec![1.0,1.0,1.0,0.0]);close(&total,&expected,1e-5);
    let (actual_da,actual_db)=log_product_derivative(a,b,d);close(&host(actual_da),&da,2e-4);close(&host(actual_db),&db,2e-4);
    // The dominant term can lose one factor while a smaller term has two normal
    // factors (and can survive as a subnormal product on a backend retaining them).
    let a=tensor(vec![0.0,-95.0,-47.0],[1,1,3],device);
    let b=tensor(vec![-200.0,0.0,-49.0],[1,3,1],device);
    let d=tensor(vec![-0.7],[1,1,1],device);let (expected,da,db)=oracle(&a,&b,&d);
    let (total,flags)=counted(a.clone(),b.clone());assert_eq!(flags,vec![1.0]);close(&total,&expected,1e-5);
    let (actual_da,actual_db)=log_product_derivative(a,b,d);
    close(&host(actual_da),&da,2e-4);close(&host(actual_db),&db,2e-4);
    // Many sub-ulp contributions must not disappear in the streaming reduction.
    // After two leading units, 1024 terms of EPSILON/2 change a leaf by about 3e-5.
    let values=1026;
    let mut potentials=vec![-95.0+(f32::EPSILON/2.0).ln();values];potentials[0]=0.0;potentials[1]=-95.0;
    let mut table=vec![0.0;values];table[0]=-95.0;
    let a=tensor(potentials,[1,1,values],device);let b=tensor(table,[1,values,1],device);
    let d=tensor(vec![1.0],[1,1,1],device);let (expected,da,db)=oracle(&a,&b,&d);
    let (total,flags)=counted(a.clone(),b.clone());assert_eq!(flags,vec![1.0]);
    close(&[total[0]+95.0],&[expected[0]+95.0],1e-5);
    let (actual_da,actual_db)=log_product_derivative(a,b,d);
    close(&host(actual_da),&da,1e-5);close(&host(actual_db),&db,1e-5);
    // The same collective-rounding rule applies to both adjoint reductions.
    let half_ulp=f32::EPSILON/2.0;
    let correction=|a:Tensor<3>,b:Tensor<3>,left|{
        let (rows,columns)=(a.dims()[1],b.dims()[2]);
        let mut d=vec![half_ulp;rows*columns];d[0]=0.0;
        let mass=tensor(vec![0.0;rows*columns],[1,rows,columns],device);
        let total=tensor(vec![0.0;rows*columns],[1,rows,columns],device);
        let d=tensor(d,[1,rows,columns],device);
        // The shifted path's share is 1 (factor 1 times its GEMM 1); every other share is off that path.
        let (factor,gemm)=(tensor(vec![1.0],[1,1,1],device),tensor(vec![1.0],[1,1,1],device));
        let minimum=tensor(vec![0.0],[1,1,1],device);
        host(Tensor::<3>::from_dispatch(<burn::backend::Dispatch as RepairOps>::correction(a.into_dispatch(),b.into_dispatch(),
            mass.into_dispatch(),total.into_dispatch(),d.into_dispatch(),factor.into_dispatch(),gemm.into_dispatch(),minimum.into_dispatch(),left)))[0]
    };
    let expected=1.0+1024.0*f64::from(half_ulp);
    let left=correction(tensor(vec![0.0],[1,1,1],device),tensor(vec![0.0;1025],[1,1,1025],device),true);
    let right=correction(tensor(vec![0.0;1025],[1,1025,1],device),tensor(vec![0.0],[1,1,1],device),false);
    close(&[left,right],&[expected,expected],1e-5);
    // Equality belongs to the repair path. Exercise the predicate independently of exp's rounding.
    let a=tensor(vec![0.0;2],[1,1,2],device);let b=tensor(vec![0.0;6],[1,2,3],device);
    let t=threshold(2);let mass=tensor(vec![t/2.0,t,t*2.0],[1,1,3],device);
    let (left,right)=(a.clone().max_dim(2),b.clone().max_dim(1));
    let result=Tensor::<3>::from_dispatch(<burn::backend::Dispatch as RepairOps>::repair(a.into_dispatch(),b.into_dispatch(),mass.into_dispatch(),left.into_dispatch(),right.into_dispatch(),true,false));
    close(&host(result),&[2.0f64.ln(),2.0f64.ln(),(2.0*f64::from(t)).ln(),1.0,1.0,0.0],1e-5);
    let a=tensor(vec![f32::NAN,0.0],[1,1,2],device);let b=tensor(vec![0.0;2],[1,2,1],device);
    assert!(host(log_product(a,b))[0].is_nan(),"NaN is not replaced by an empty or ordinary law");
}
#[test]
#[allow(deprecated)]
fn range_repair_values_adjoints_and_counts_cpu(){cases(&Device::ndarray());cases(&Device::cpu());}
#[test]
fn range_repair_values_adjoints_and_counts_gpu(){cases(&dre_core::gpu_device());}

fn strided_document_tables(device: &Device) {
    let a = tensor(vec![
        0.0, -160.0, -125.0, -190.0, -140.0,
        -140.0, 0.0, -155.0, -170.0, -130.0,
        -135.0, -120.0, 0.0, -165.0, -145.0,
        -195.0, -140.0, -175.0, 0.0, -133.0,
    ], [2, 2, 5], device);
    let entry = |doc, value, column| {
        if value == column { doc as f32 * -4.0 }
        else { -100.0 - (doc * 8 + value * 4 + column) as f32 }
    };
    let dense = (0..3).flat_map(|doc| (0..7).flat_map(move |value|
        (0..5).map(move |column| entry(doc, value, column)))).collect();
    let transposed = (1..3).flat_map(|doc| (1..4).flat_map(move |column|
        (1..6).map(move |value| entry(doc, value, column)))).collect();
    let tables = [tensor(dense, [3, 7, 5], device).slice([1..3, 1..6, 1..4]),
        tensor(transposed, [2, 3, 5], device).swap_dims(1, 2)];
    let d = tensor(vec![0.4, -0.5, 0.75, -0.25, 0.8, 0.3, -0.6, 0.9, 0.1, 0.0, -1.0, 0.7],
        [2, 2, 3], device);
    let (expected, da, db) = oracle(&a, &tables[0], &d);
    for b in tables {
        let (value, repairs) = counted(a.clone(), b.clone());
        assert_eq!(repairs, vec![0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]);
        close(&value, &expected, 1e-5);
        let total = log_product(a.clone(), b.clone());
        let (left, right) = log_product_derivative_with_total(a.clone(), b, d.clone(), total);
        close(&host(left), &da, 2e-4);
        close(&host(right), &db, 2e-4);
    }
}

#[test]
fn range_repair_strided_document_tables_cpu() {
    strided_document_tables(&Device::ndarray());
    strided_document_tables(&Device::cpu());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA; requires DRE_TEST_GPU=1"]
fn range_repair_strided_document_tables_gpu() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    strided_document_tables(&dre_core::gpu_device());
}

#[test]
fn shared_table_and_saved_totals_keep_rare_and_padded_rows_cpu() {
    let device=Device::ndarray();
    let a=tensor(vec![0.0,-200.0,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,-2.0,0.0,0.0],[2,2,2],&device);
    let b=tensor(vec![-200.0,0.0,0.0,-5.0],[1,2,2],&device);
    let repeated=b.clone().expand([2,2,2]);
    let total=log_product(a.clone(),b.clone());
    let expected=log_product(a.clone(),repeated.clone());
    assert_eq!(host(total.clone()),host(expected.clone()));
    let log_d=tensor(vec![0.0,0.0,f32::NEG_INFINITY,f32::NEG_INFINITY,0.0,0.0,0.0,0.0],[2,2,2],&device);
    let masses=log_product_masses_with_total(a.clone(),b,log_d.clone(),total);
    assert_eq!(host(masses),host(log_product_masses(a.clone(),repeated.clone(),log_d.clone())));
    let (a1,b1)=log_product_derivative_with_total(a.clone(),repeated.clone(),log_d.clone().exp(),expected);
    let (a2,b2)=log_product_derivative(a,repeated,log_d.exp());
    close(&host(a1),&host(a2),1e-5);
    close(&host(b1),&host(b2),1e-5);
}

#[test]
fn wave4a_broadcast_adjoint_repair_preserves_all_document_gradients_cpu() {
    for device in [Device::ndarray(), Device::cpu()] {
        let empty=f32::NEG_INFINITY;
        let a=tensor(vec![
            0.0,-120.0,-135.0, -100.0,0.0,-143.0, empty,empty,empty, 0.0,1.0,-1.0,
            0.0,-190.0,-180.0, -120.0,0.0,-123.0, 0.0,-2.0,-3.0, -200.0,0.0,-116.0,
            0.0,-170.0,-144.0, -140.0,0.0,-120.0, -10.0,-3.0,0.0, 0.0,-150.0,-125.0,
        ],[3,4,3],&device);
        let b=tensor(vec![-150.0,0.0,-200.0,0.0,-160.0,-200.0],[1,2,3],&device).swap_dims(1,2);
        let d=tensor((0..24).map(|i|(i as f32-9.0)/13.0).collect(),[3,4,2],&device);
        let (expected,da,db)=oracle(&a,&b,&d);
        let total=log_product(a.clone(),b.clone());
        close(&host(total.clone()),&expected,1e-5);
        let (actual_a,actual_b)=log_product_derivative(a.clone(),b.clone(),d.clone());
        assert_eq!(actual_b.dims(),[1,3,2]);
        close(&host(actual_a),&da,2e-4);
        close(&host(actual_b),&db,2e-4);
        let (actual_a,actual_b)=log_product_derivative_with_total(a.clone(),b.clone(),d.clone(),total);
        close(&host(actual_a),&da,2e-4);
        close(&host(actual_b),&db,2e-4);

        let device=device.autodiff();
        let attached=|t: Tensor<3>| {
            let shape=t.dims();
            tensor(host(t).into_iter().map(|value|value as f32).collect(),shape,&device)
        };
        let (a,b,d)=(attached(a).require_grad(),attached(b).require_grad(),attached(d));
        let grads=(finite_shift(log_product(a.clone(),b.clone()))*d).sum().backward();
        assert_eq!(b.grad(&grads).unwrap().dims(),[1,3,2]);
        close(&host(a.grad(&grads).unwrap()),&da,2e-4);
        close(&host(b.grad(&grads).unwrap()),&db,2e-4);
    }
}

#[test]
fn wave4a_saved_total_adjoints_keep_precision_and_finite_shares_cpu() {
    for device in [Device::ndarray(), Device::cpu()] {
        // The large shared offset rounds ln(sum(exp(...))) out of the stored f32 totals.
        let a=tensor(vec![1.0e8,1.0e8,-1.0e8,-1.0e8],[1,2,2],&device);
        let b=tensor(vec![-0.5,-1.0,-2.0,0.3],[1,2,2],&device);
        let d=tensor(vec![0.4,-0.6,0.9,1.1],[1,2,2],&device);
        let (_,da,db)=oracle(&a,&b,&d);
        let total=log_product(a.clone(),b.clone());
        assert_eq!(host(total.clone()),vec![1.0e8,1.0e8,-1.0e8,-1.0e8]);
        let (saved_a,saved_b)=log_product_derivative_with_total(a.clone(),b.clone(),d.clone(),total);
        let (fresh_a,fresh_b)=log_product_derivative(a,b,d);
        close(&host(saved_a.clone()),&da,2e-5);
        close(&host(saved_b.clone()),&db,2e-5);
        close(&host(saved_a),&host(fresh_a),2e-5);
        close(&host(saved_b),&host(fresh_b),2e-5);

        // d divided by the shifted mass overflows while both exact shares are finite.
        let a=tensor(vec![0.0,-60.0],[1,1,2],&device);
        let b=tensor(vec![-60.0,0.0],[1,2,1],&device);
        let d=tensor(vec![1.0e32],[1,1,1],&device);
        let (_,da,db)=oracle(&a,&b,&d);
        let total=log_product(a.clone(),b.clone());
        let (actual_a,actual_b)=log_product_derivative_with_total(a,b,d,total);
        close(&host(actual_a),&da,2e-5);
        close(&host(actual_b),&db,2e-5);
    }
}
