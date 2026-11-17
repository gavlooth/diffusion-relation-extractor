//! CSR alias-union contraction with one GPU submission and an exact grouped VJP.
//! Empty groups have zero mass; maxima are coordinates, never learned values.
use burn::backend::{AutodiffBackend, Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape, Tensor, Int};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log::{LogValue, scalar::{LogPair, add_pair}};
use crate::circuit_log_fused::circuit_address_type;

fn forward_meta(high:&TensorSpec,_low:&TensorSpec,_indices:&TensorSpec,offsets:&TensorSpec,_groups:&TensorSpec,width:&usize)
    ->(TensorSpec,TensorSpec) {
    let g=if *width==0 {offsets.shape[0]-1}else{high.shape[0]/ *width};let k=high.shape[1];
    (TensorSpec::new(Shape::new([g,k,2]),DType::F32),TensorSpec::new(Shape::new([g,k,3]),DType::F32))
}
fn backward_meta(high:&TensorSpec,_low:&TensorSpec,_groups:&TensorSpec,_stats:&TensorSpec,_gradient:&TensorSpec,_width:&usize)->TensorSpec {high.clone()}
#[backend_extension(Cube,Autodiff,Fusion)]
trait EventReduceOps:Backend {
    #[fusion(meta=forward_meta)]
    fn event_reduce(high:FloatTensor<Self>,low:FloatTensor<Self>,indices:IntTensor<Self>,offsets:IntTensor<Self>,groups:IntTensor<Self>,width:usize)
        ->(FloatTensor<Self>,FloatTensor<Self>);
    #[fusion(meta=backward_meta)]
    fn event_reduce_backward(high:FloatTensor<Self>,low:FloatTensor<Self>,groups:IntTensor<Self>,stats:FloatTensor<Self>,gradient:FloatTensor<Self>,width:usize)->FloatTensor<Self>;
}
#[cube(launch,address_type="dynamic")]
fn forward_kernel(high:&View<f32>,low:&View<f32>,indices:&View<i32>,offsets:&View<i32>,output:&mut View<f32>,stats:&mut View<f32>,width_arg:InputScalar,#[comptime] indexed:bool) {
    let width=usize::cast_from(width_arg.get::<u64>());
    let index=ABSOLUTE_POS as usize;let states=high.shape(1);let groups=output.shape(0);
    if index>=groups*states{terminate!();}
    let state=index%states;let group=index/states;
    let first=if comptime!(indexed){usize::cast_from(offsets[group*offsets.stride(0)])}else{group*width};
    let last=if comptime!(indexed){usize::cast_from(offsets[(group+1)*offsets.stride(0)])}else{first+width};
    let mut maximum=f32::cast_from(f32::NEG_INFINITY);let mut residual=0.0f32;
    for item in first..last {
        let row=if comptime!(indexed){usize::cast_from(indices[item*indices.stride(0)])}else{item};
        let h=high[row*high.stride(0)+state*high.stride(1)];
        let l=low[row*low.stride(0)+state*low.stride(1)];
        if h.is_nan()||l.is_nan()||h>maximum||(h==maximum&&l>residual) {
            maximum=h;residual=l;if l.is_nan(){maximum=l;}
        }
    }
    let mut sum=0.0f32;let mut inverse=0.0f32;
    let mut result_high=f32::cast_from(f32::NEG_INFINITY);let mut result_low=0.0f32;
    if maximum!=f32::NEG_INFINITY {
        for item in first..last {
            let row=if comptime!(indexed){usize::cast_from(indices[item*indices.stride(0)])}else{item};
            sum+=((high[row*high.stride(0)+state*high.stride(1)]-maximum)
                +(low[row*low.stride(0)+state*low.stride(1)]-residual)).exp();
        }
        inverse=1.0f32/sum;
        let result=add_pair(LogPair{high:maximum,low:residual},LogPair{high:sum.ln(),low:0.0f32});
        result_high=result.high;result_low=result.low;
    }
    let out=group*output.stride(0)+state*output.stride(1);let out_low=out+output.stride(2);
    output[out]=result_high;output[out_low]=result_low;
    let at=group*stats.stride(0)+state*stats.stride(1);let stride=stats.stride(2);
    stats[at]=maximum;stats[at+stride]=residual;stats[at+2*stride]=inverse;
}
#[cube(launch,address_type="dynamic")]
fn backward_kernel(high:&View<f32>,low:&View<f32>,groups:&View<i32>,stats:&View<f32>,gradient:&View<f32>,output:&mut View<f32>,width_arg:InputScalar,#[comptime] indexed:bool) {
    let width=usize::cast_from(width_arg.get::<u64>());
    let index=ABSOLUTE_POS as usize;let states=high.shape(1);
    if index>=high.shape(0)*states{terminate!();}
    let row=index/states;let state=index%states;
    let group=if comptime!(indexed){usize::cast_from(groups[row*groups.stride(0)])}else{row/width};
    let at=group*stats.stride(0)+state*stats.stride(1);let maximum=stats[at];let mut value=0.0f32;
    if maximum!=f32::NEG_INFINITY {
        let residual=stats[at+stats.stride(2)];let inverse=stats[at+2*stats.stride(2)];
        let upstream=gradient[group*gradient.stride(0)+state*gradient.stride(1)+gradient.stride(2)];
        value=((high[row*high.stride(0)+state*high.stride(1)]-maximum)
            +(low[row*low.stride(0)+state*low.stride(1)]-residual)).exp()*inverse*upstream;
    }
    let destination=row*output.stride(0)+state*output.stride(1);output[destination]=value;
}
fn dispatch(client:&Client,elements:usize)->CubeCount {
    let blocks=elements.div_ceil(128);let (mx,my,_)=client.properties().hardware.max_cube_count;
    let x=blocks.min(mx.min(u16::MAX as u32) as usize).max(1);let y=blocks.div_ceil(x).max(1);
    assert!(y<=my as usize,"event reduction dispatch exceeds device limits");CubeCount::Static(x as u32,y as u32,1)
}
impl EventReduceOps for CubeBackend {
    fn event_reduce(high:CubeTensor,low:CubeTensor,indices:CubeTensor,offsets:CubeTensor,_groups:CubeTensor,width:usize)->(CubeTensor,CubeTensor) {
        let g=if width==0 {offsets.shape()[0]-1}else{high.shape()[0]/width};let k=high.shape()[1];let client=high.client.clone();
        let result=Self::float_empty(Shape::new([g,k,2]),&high.device,DType::F32.into());
        let stats=Self::float_empty(Shape::new([g,k,3]),&high.device,DType::F32.into());
        if g*k>0 {
            forward_kernel::launch(&client,dispatch(&client,g*k),CubeDim::new_1d(128),
                circuit_address_type([&high,&low,&indices,&offsets,&result,&stats]),
                high.into_tensor_arg(),low.into_tensor_arg(),indices.into_tensor_arg(),offsets.into_tensor_arg(),
                result.clone().into_tensor_arg(),stats.clone().into_tensor_arg(),InputScalar::new(width as u64,cubecl::ir::UIntKind::U64),width==0);
        }
        (result,stats)
    }
    fn event_reduce_backward(high:CubeTensor,low:CubeTensor,groups:CubeTensor,stats:CubeTensor,gradient:CubeTensor,width:usize)->CubeTensor {
        let client=high.client.clone();let result=Self::float_empty(high.shape(),&high.device,DType::F32.into());
        if high.shape().num_elements()>0 {
            backward_kernel::launch(&client,dispatch(&client,high.shape().num_elements()),CubeDim::new_1d(128),
                circuit_address_type([&high,&low,&groups,&stats,&gradient,&result]),high.into_tensor_arg(),low.into_tensor_arg(),
                groups.into_tensor_arg(),stats.into_tensor_arg(),gradient.into_tensor_arg(),result.clone().into_tensor_arg(),
                InputScalar::new(width as u64,cubecl::ir::UIntKind::U64),width==0);
        }
        result
    }
}
impl<B:Backend+EventReduceOps,C:CheckpointStrategy> EventReduceOps for Autodiff<B,C> {
    fn event_reduce(high:FloatTensor<Self>,low:FloatTensor<Self>,indices:IntTensor<Self>,offsets:IntTensor<Self>,groups:IntTensor<Self>,width:usize)
        ->(FloatTensor<Self>,FloatTensor<Self>) {
        #[derive(Debug)]struct ReduceBackward;
        impl<B:Backend+EventReduceOps> Backward<B,2> for ReduceBackward {
            type State=(B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::IntTensorPrimitive,B::FloatTensorPrimitive,usize);
            fn backward(self,ops:Ops<Self::State,2>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let gradient=grads.consume::<B>(&ops.node);let (high,low,groups,stats,width)=ops.state;
                let value=B::event_reduce_backward(high,low,groups,stats,gradient,width);
                for parent in ops.parents.into_iter().flatten(){grads.register::<B>(parent.id,value.clone());}
            }
        }
        let nodes=[high.node(),low.node()];let high=high.into_primitive();let low=low.into_primitive();
        let (result,stats)=B::event_reduce(high.clone(),low.clone(),indices,offsets,groups.clone(),width);
        let result=match ReduceBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((high,low,groups,stats.clone(),width),result),
            OpsKind::UnTracked(prep)=>prep.finish(result),
        };(result,Self::from_inner(stats))
    }
    fn event_reduce_backward(high:FloatTensor<Self>,low:FloatTensor<Self>,groups:IntTensor<Self>,stats:FloatTensor<Self>,gradient:FloatTensor<Self>,width:usize)->FloatTensor<Self> {
        Self::from_inner(B::event_reduce_backward(Self::inner(high),Self::inner(low),groups,Self::inner(stats),Self::inner(gradient),width))
    }
}

/// Indices are a permutation of score rows, grouped by CSR offsets; each row
/// occurs exactly once, including rows in mathematically impossible groups.
pub(crate) fn reduce(scores:LogValue<2>,indices:Tensor<1,Int>,offsets:Tensor<1,Int>,groups:Tensor<1,Int>)->LogValue<2> {
    assert_eq!(scores.dims()[0],indices.dims()[0]);assert_eq!(indices.dims(),groups.dims());
    let (result,_)=<burn::backend::Dispatch as EventReduceOps>::event_reduce(scores.high.into_dispatch(),scores.low.into_dispatch(),
        indices.cast(IntDType::I32).into_dispatch(),offsets.cast(IntDType::I32).into_dispatch(),groups.cast(IntDType::I32).into_dispatch(),0);
    let result=Tensor::<3>::from_dispatch(result);let [groups,states,_]=result.dims();
    LogValue::new(result.clone().slice([0..groups,0..states,0..1]).reshape([groups,states]),
        result.slice([0..groups,0..states,1..2]).reshape([groups,states]))
}

/// The same grouped operation for contiguous alias, state or root axes.
pub(crate) fn axis(value:LogValue<3>,dim:usize)->LogValue<3> {
    assert!(dim==1||dim==2);let [rows,choices,states]=value.dims();let device=value.device();
    let (groups,width,columns)=if dim==1 {(rows,choices,states)}else{(rows*choices,states,1)};
    if width==0{return LogValue::from_tensor(Tensor::full(if dim==1 {[rows,1,states]}else{[rows,choices,1]},f32::NEG_INFINITY,&device));}
    let total=groups.checked_mul(width).expect("event axis indexing fits usize");
    let empty=Tensor::<1,Int>::zeros([0],&device).cast(IntDType::I32);
    let value=value.reshape([total,columns]);
    let (result,_)=<burn::backend::Dispatch as EventReduceOps>::event_reduce(value.high.into_dispatch(),value.low.into_dispatch(),
        empty.clone().into_dispatch(),empty.clone().into_dispatch(),empty.into_dispatch(),width);
    let result=Tensor::<3>::from_dispatch(result);
    let reduced=LogValue::new(result.clone().slice([0..groups,0..columns,0..1]).reshape([groups,columns]),
        result.slice([0..groups,0..columns,1..2]).reshape([groups,columns]));
    reduced.reshape(if dim==1 {[rows,1,states]}else{[rows,choices,1]})
}

pub(crate) fn host_layout(groups:&[i32],count:usize,device:&burn::prelude::Device)->(Tensor<1,Int>,Tensor<1,Int>) {
    assert!(groups.len()<=i32::MAX as usize,"event alias row count fits i32");
    let mut indices=(0..groups.len()).collect::<Vec<_>>();indices.sort_by_key(|&index|groups[index]);
    let mut offsets=vec![0i32;count+1];
    for &group in groups {assert!(group>=0&&(group as usize)<count);offsets[group as usize+1]+=1;}
    for group in 0..count {offsets[group+1]+=offsets[group];}
    (crate::plan::int(indices.into_iter().map(|index|i32::try_from(index).expect("event row fits i32")).collect(),[groups.len()],device),
        crate::plan::int(offsets,[count+1],device))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    #[test]
    #[ignore="CUDA mathematical oracle; requires DRE_TEST_GPU=1"]
    fn event_reduce_alias_empty_k64_value_and_vjp_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();let states=64;let rows=5;let count=4;
        let groups=vec![2,0,2,0,3];
        let high_host=(0..rows*states).map(|i|if i/states==4{f32::NEG_INFINITY}else{1.0e8f32}).collect::<Vec<_>>();
        let low_host=(0..rows*states).map(|i|(i%11) as f32/13.0).collect::<Vec<_>>();
        let make=|v:Vec<f32>|Tensor::<2>::from_data(TensorData::new(v,[rows,states]),&device);
        let high=make(high_host.clone()).require_grad();let low=make(low_host.clone()).require_grad();
        let (indices,offsets)=host_layout(&groups,count,&device);
        let output=reduce(LogValue::new(high.clone(),low.clone()),indices,offsets,crate::plan::int(groups.clone(),[rows],&device));
        let actual_high=output.high.to_data().try_to_vec_as::<f32>().unwrap();
        let actual_low=output.low.to_data().try_to_vec_as::<f32>().unwrap();
        let mut expected_gradient=vec![0.0f64;rows*states];
        for group in 0..count {for state in 0..states {
            let members=(0..rows).filter(|&row|groups[row] as usize==group&&high_host[row*states+state].is_finite()).collect::<Vec<_>>();
            if members.is_empty(){assert_eq!(actual_high[group*states+state],f32::NEG_INFINITY);continue;}
            let z=members.iter().map(|&row|(low_host[row*states+state] as f64).exp()).sum::<f64>();
            let expected=1.0e8+z.ln();
            assert!(((actual_high[group*states+state] as f64+actual_low[group*states+state] as f64)-expected).abs()<2e-5);
            for row in members {expected_gradient[row*states+state]=(low_host[row*states+state] as f64).exp()/z;}
        }}
        let absent=output.high.clone().equal_elem(f32::NEG_INFINITY);
        let gradient=output.value().mask_fill(absent,0.0).sum().backward();
        for input in [&high,&low] {
            let actual=input.grad(&gradient).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
            for (&a,&e) in actual.iter().zip(&expected_gradient){assert!((a as f64-e).abs()<2e-5,"{a} != {e}");}
        }
        let (indices,offsets)=host_layout(&[],0,&device);
        assert_eq!(reduce(LogValue::from_tensor(Tensor::zeros([0,states],&device)),indices,offsets,
            crate::plan::int(vec![],[0],&device)).dims(),[0,states]);
    }
    #[test]
    #[ignore="Captured-scale CUDA memory diagnostic; requires DRE_TEST_GPU=1"]
    fn event_reduce_captured_scale_strided_tiles_untracked_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();
        // These are observed ordinary-event cardinalities, not a reconstruction
        // of the absent failing-document shape or the originating CUDA writer.
        for (count,rows,tiles) in [(19_885usize,65_530usize,32usize),(3_419,18_524,10)] {
            let states=64usize;
            let groups=(0..rows).map(|row|(row%count) as i32).collect::<Vec<_>>();
            let mut expected=vec![0.0f64;count*states];
            let mut pieces=Vec::new();
            for first in (0..rows).step_by(2048) {
                let last=(first+2048).min(rows);
                let mut values=Vec::with_capacity((last-first)*states*2);
                for row in first..last {for state in 0..states {
                    let group=groups[row] as usize;
                    let high=if group%101==0 {f32::NEG_INFINITY}else{-((row%17+state%5) as f32)*0.25};
                    let low=(row%3) as f32*0.0625;
                    values.extend([high,low]);
                    expected[group*states+state]+=((high+0.125) as f64+(low+0.125) as f64).exp();
                }}
                // A real device producer followed by component-strided views,
                // matching the score/cat/reduce shape pattern rather than a
                // contiguous substitute for the interleaved high/low storage.
                let packed=Tensor::<3>::from_data(TensorData::new(values,[last-first,states,2]),&device)+0.125;
                pieces.push(LogValue::new(
                    packed.clone().slice([0..last-first,0..states,0..1]).reshape([last-first,states]),
                    packed.slice([0..last-first,0..states,1..2]).reshape([last-first,states])));
            }
            assert_eq!(pieces.len(),tiles);
            let scores=LogValue::cat(pieces,0);
            let (indices,offsets)=host_layout(&groups,count,&device);
            let output=reduce(scores,indices,offsets,crate::plan::int(groups,[rows],&device));
            // The plain forward intentionally discards its unused stats output.
            // An independent allocation/read asks the runtime to respect all
            // outstanding producers before any storage can be reused.
            let scratch=Tensor::<3>::from_data(
                TensorData::new(vec![0.375f32;count*states*3],[count,states,3]),&device);
            let scratch_values=scratch.to_data().try_to_vec_as::<f32>().unwrap();
            assert!(scratch_values.iter().all(|value|*value==0.375));
            let high=output.high.to_data().try_to_vec_as::<f32>().unwrap();
            let low=output.low.to_data().try_to_vec_as::<f32>().unwrap();
            for index in 0..expected.len() {
                if expected[index]==0.0 {
                    assert_eq!(high[index],f32::NEG_INFINITY);
                    assert_eq!(low[index],0.0);
                } else {
                    let actual=high[index] as f64+low[index] as f64;
                    let reference=expected[index].ln();
                    assert!((actual-reference).abs()<2e-5,
                        "group/state {index}: {actual} != {reference}");
                }
            }
            println!("CAPTURED_SCALE_MEMORY_DIAGNOSTIC groups={count} alternatives={rows} states={states} tiles={tiles}; synthetic legal layouts, not an exact crash replay");
        }
    }
}
