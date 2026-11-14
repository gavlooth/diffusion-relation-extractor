//! Differentiable soft byte-evidence integration without a Q*T*C tensor.
//! Forward retains a base maximum and two centered log normalizers per token.
//! Backward recomputes individual byte probabilities and reduces each input
//! element deterministically, avoiding atomics and conditional-table storage.
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::custom::TensorSpec,ops::FloatTensorOps,tensor::FloatTensor,wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor};
use burn::tensor::DType;
use cubecl::frontend::Tensor as View;

fn evidence_meta(query:&TensorSpec,source:&TensorSpec,_weights:&TensorSpec,_outside:&TensorSpec,_missing:&TensorSpec)
    ->(TensorSpec,TensorSpec,TensorSpec) {
    let shape=Shape::new([query.shape[0],query.shape[1],source.shape[1]]);
    let result=TensorSpec::new(shape,DType::F32);
    let base=TensorSpec::new(Shape::new([query.shape[0],query.shape[1],source.shape[1],2]),DType::F32);
    (result.clone(),base,result)
}
fn gradient_meta(query:&TensorSpec,source:&TensorSpec,weights:&TensorSpec,_outside:&TensorSpec,_missing:&TensorSpec,
    _base:&TensorSpec,_weighted:&TensorSpec,_gradient:&TensorSpec)->(TensorSpec,TensorSpec,TensorSpec) {
    (query.clone(),source.clone(),weights.clone())
}
#[backend_extension(Cube,Autodiff,Fusion)]
trait ByteEvidenceOps:Backend {
    #[fusion(meta=evidence_meta)]
    fn byte_evidence(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>)
        ->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>);
    #[fusion(meta=gradient_meta)]
    fn byte_evidence_gradient(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>,
        base:FloatTensor<Self>,weighted:FloatTensor<Self>,gradient:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>);
}

#[cube(launch,address_type="dynamic")]
fn evidence_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,outside:&View<f32>,missing:&View<f32>,
    result:&mut View<f32>,base:&mut View<f32>,weighted:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;
    let tokens=source.shape(1);let owners=query.shape(1);let classes=query.shape(2);
    if index>=query.shape(0)*owners*tokens{terminate!();}
    let token=index%tokens;let owner=(index/tokens)%owners;let field=index/(tokens*owners);
    let batch=owner/(owners/source.shape(0));
    let qb=field*query.stride(0)+owner*query.stride(1);
    let sb=batch*source.stride(0)+token*source.stride(1);
    let wb=field*weights.stride(0)+owner*weights.stride(1);
    let ob=batch*outside.stride(0)+token*outside.stride(1);
    let mb=owner*missing.stride(0)+token*missing.stride(1);
    let mut z=0.0f32;let mut zw=0.0f32;let mut maximum=f32::cast_from(f32::NEG_INFINITY);let mut weighted_max=maximum;
    if missing[mb]==0.0 {
        let mut base_nan=false;let mut weighted_nan=false;
        for byte in 0..classes {
            if outside[ob+byte*outside.stride(2)]==0.0 {
                let score=query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)];
                maximum=f32::max(maximum,score);
                if score.is_nan(){base_nan=true;}
            }
        }
        if base_nan{maximum=f32::cast_from(f32::NAN);}
        // Evidence is small relative to a possible common base offset. Remove
        // that offset before adding evidence, and never restore it in zw-z.
        for byte in 0..classes {
            if outside[ob+byte*outside.stride(2)]==0.0 {
                let score=(query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)])-maximum;
                let score_weighted=score+weights[wb+byte*weights.stride(2)];
                weighted_max=f32::max(weighted_max,score_weighted);
                if score_weighted.is_nan(){weighted_nan=true;}
            }
        }
        if weighted_nan{weighted_max=f32::cast_from(f32::NAN);}
        for byte in 0..classes {
            if outside[ob+byte*outside.stride(2)]==0.0 {
                let score=(query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)])-maximum;
                z+=score.exp();
                if weighted_max!=f32::cast_from(f32::NEG_INFINITY) {
                    zw+=(score+weights[wb+byte*weights.stride(2)]-weighted_max).exp();
                }
            }
        }
        z=z.ln();
        // Hard supplied bytes can have no support at this token. Keep exact zero mass.
        zw=if weighted_max!=f32::cast_from(f32::NEG_INFINITY){weighted_max+zw.ln()}else{f32::cast_from(f32::NEG_INFINITY)};
    }
    // Cube allocations may pad inner rows. Logical dispatch indices are not
    // storage addresses, even for newly allocated output tensors.
    let base_index=field*base.stride(0)+owner*base.stride(1)+token*base.stride(2);
    let weighted_index=field*weighted.stride(0)+owner*weighted.stride(1)+token*weighted.stride(2);
    let result_index=field*result.stride(0)+owner*result.stride(1)+token*result.stride(2);
    let base_component_stride=base.stride(3);
    base[base_index]=maximum;base[base_index+base_component_stride]=z;
    weighted[weighted_index]=zw;result[result_index]=zw-z;
}

#[cube(launch,address_type="dynamic")]
fn evidence_query_gradient_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,outside:&View<f32>,missing:&View<f32>,
    base:&View<f32>,weighted:&View<f32>,gradient:&View<f32>,output:&mut View<f32>,#[comptime] weights_only:bool) {
    let index=ABSOLUTE_POS as usize;if index>=query.shape(0)*query.shape(1)*query.shape(2){terminate!();}
    let owners=query.shape(1);let classes=query.shape(2);let tokens=source.shape(1);
    let queries=owners/source.shape(0);let byte=index%classes;let mut value=0.0f32;
    let owner=(index/classes)%owners;let field=index/(classes*owners);let batch=owner/queries;
    for token in 0..tokens {
        if missing[owner*missing.stride(0)+token*missing.stride(1)]==0.0
            &&outside[batch*outside.stride(0)+token*outside.stride(1)+byte*outside.stride(2)]==0.0 {
            let row=field*base.stride(0)+owner*base.stride(1)+token*base.stride(2);
            let weighted_index=field*weighted.stride(0)+owner*weighted.stride(1)+token*weighted.stride(2);
            let g=gradient[field*gradient.stride(0)+owner*gradient.stride(1)+token*gradient.stride(2)];
            let score=(query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)]
                +source[batch*source.stride(0)+token*source.stride(1)+byte*source.stride(2)])-base[row];
            let weight=weights[field*weights.stride(0)+owner*weights.stride(1)+byte*weights.stride(2)];
            if weighted[weighted_index]!=f32::cast_from(f32::NEG_INFINITY) {
                let probability=(score+weight-weighted[weighted_index]).exp();
                if comptime!(weights_only){value+=g*probability;}else{value+=g*(probability-(score-base[row+base.stride(3)]).exp());}
            }
        }
    }
    let output_index=field*output.stride(0)+owner*output.stride(1)+byte*output.stride(2);
    output[output_index]=value;
}

#[cube(launch,address_type="dynamic")]
fn evidence_source_gradient_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,outside:&View<f32>,missing:&View<f32>,
    base:&View<f32>,weighted:&View<f32>,gradient:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;
    let classes=source.shape(2);let tokens=source.shape(1);let batches=source.shape(0);
    if index>=batches*tokens*classes{terminate!();}
    let byte=index%classes;let token=(index/classes)%tokens;let batch=index/(classes*tokens);
    let owners=query.shape(1);let fields=query.shape(0);let queries=owners/batches;let mut value=0.0f32;
    if outside[batch*outside.stride(0)+token*outside.stride(1)+byte*outside.stride(2)]==0.0 {
        // Reduce one flattened (field,local-owner) axis. Source and query
        // gradients have different index spaces and separate dispatches.
        for group in 0..fields*queries {
            let field=group/queries;let owner=batch*queries+group%queries;
            if missing[owner*missing.stride(0)+token*missing.stride(1)]==0.0 {
                let base_index=field*base.stride(0)+owner*base.stride(1)+token*base.stride(2);
                let weighted_index=field*weighted.stride(0)+owner*weighted.stride(1)+token*weighted.stride(2);
                let g=gradient[field*gradient.stride(0)+owner*gradient.stride(1)+token*gradient.stride(2)];
                let score=(query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)]
                    +source[batch*source.stride(0)+token*source.stride(1)+byte*source.stride(2)])-base[base_index];
                let weight=weights[field*weights.stride(0)+owner*weights.stride(1)+byte*weights.stride(2)];
                if weighted[weighted_index]!=f32::cast_from(f32::NEG_INFINITY) {
                    value+=g*((score+weight-weighted[weighted_index]).exp()-(score-base[base_index+base.stride(3)]).exp());
                }
            }
        }
    }
    let output_index=batch*output.stride(0)+token*output.stride(1)+byte*output.stride(2);
    output[output_index]=value;
}

fn dispatch(client:&Client,elements:usize)->CubeCount {
    let groups=elements.div_ceil(256);let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
    let x=groups.min(max_x.min(u16::MAX as u32) as usize).max(1);let y=groups.div_ceil(x).max(1);
    assert!(y<=max_y as usize,"byte evidence dispatch exceeds device limits");CubeCount::Static(x as u32,y as u32,1)
}
impl ByteEvidenceOps for CubeBackend {
    fn byte_evidence(query:CubeTensor,source:CubeTensor,weights:CubeTensor,outside:CubeTensor,missing:CubeTensor)->(CubeTensor,CubeTensor,CubeTensor) {
        let shape=Shape::new([query.shape()[0],query.shape()[1],source.shape()[1]]);
        let result=Self::float_empty(shape.clone(),&query.device,DType::F32.into());
        let base=Self::float_empty(Shape::new([query.shape()[0],query.shape()[1],source.shape()[1],2]),&query.device,DType::F32.into());
        let weighted=Self::float_empty(shape,&query.device,DType::F32.into());let client=query.client.clone();
        let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&outside,&missing,&result,&base,&weighted]);
        evidence_kernel::launch(&client,dispatch(&client,result.shape().num_elements()),CubeDim::new_1d(256),address,
            query.into_tensor_arg(),source.into_tensor_arg(),weights.into_tensor_arg(),outside.into_tensor_arg(),missing.into_tensor_arg(),
            result.clone().into_tensor_arg(),base.clone().into_tensor_arg(),weighted.clone().into_tensor_arg());
        (result,base,weighted)
    }
    fn byte_evidence_gradient(query:CubeTensor,source:CubeTensor,weights:CubeTensor,outside:CubeTensor,missing:CubeTensor,
        base:CubeTensor,weighted:CubeTensor,gradient:CubeTensor)->(CubeTensor,CubeTensor,CubeTensor) {
        let client=query.client.clone();
        let q=Self::float_empty(query.shape().clone(),&query.device,DType::F32.into());
        let s=Self::float_empty(source.shape().clone(),&query.device,DType::F32.into());
        let w=Self::float_empty(weights.shape().clone(),&query.device,DType::F32.into());
        for (weights_only,output) in [(false,&q),(true,&w)] {
            let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&outside,&missing,&base,&weighted,&gradient,output]);
            evidence_query_gradient_kernel::launch(&client,dispatch(&client,output.shape().num_elements()),CubeDim::new_1d(256),address,
                query.clone().into_tensor_arg(),source.clone().into_tensor_arg(),weights.clone().into_tensor_arg(),outside.clone().into_tensor_arg(),missing.clone().into_tensor_arg(),
                base.clone().into_tensor_arg(),weighted.clone().into_tensor_arg(),gradient.clone().into_tensor_arg(),output.clone().into_tensor_arg(),weights_only);
        }
        let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&outside,&missing,&base,&weighted,&gradient,&s]);
        evidence_source_gradient_kernel::launch(&client,dispatch(&client,s.shape().num_elements()),CubeDim::new_1d(256),address,
            query.into_tensor_arg(),source.into_tensor_arg(),weights.into_tensor_arg(),outside.into_tensor_arg(),missing.into_tensor_arg(),
            base.into_tensor_arg(),weighted.into_tensor_arg(),gradient.into_tensor_arg(),s.clone().into_tensor_arg());
        (q,s,w)
    }
}
impl<B:Backend+ByteEvidenceOps,C:CheckpointStrategy> ByteEvidenceOps for Autodiff<B,C> {
    fn byte_evidence(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>)
        ->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        #[derive(Debug)]struct EvidenceBackward;
        impl<B:Backend+ByteEvidenceOps> Backward<B,3> for EvidenceBackward {
            type State=(B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive);
            fn backward(self,ops:Ops<Self::State,3>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let gradient=grads.consume::<B>(&ops.node);let (query,source,weights,outside,missing,base,weighted)=ops.state;
                let (q,s,w)=B::byte_evidence_gradient(query,source,weights,outside,missing,base,weighted,gradient);
                for (node,value) in ops.parents.into_iter().zip([q,s,w]) {if let Some(node)=node {grads.register::<B>(node.id,value);}}
            }
        }
        let nodes=[query.node(),source.node(),weights.node()];
        let query=query.into_primitive();let source=source.into_primitive();let weights=weights.into_primitive();
        let outside=outside.into_primitive();let missing=missing.into_primitive();
        let (result,base,weighted)=B::byte_evidence(query.clone(),source.clone(),weights.clone(),outside.clone(),missing.clone());
        let result=match EvidenceBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((query,source,weights,outside,missing,base.clone(),weighted.clone()),result),
            OpsKind::UnTracked(prep)=>prep.finish(result),
        };
        (result,Self::from_inner(base),Self::from_inner(weighted))
    }
    fn byte_evidence_gradient(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>,
        base:FloatTensor<Self>,weighted:FloatTensor<Self>,gradient:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        let (q,s,w)=B::byte_evidence_gradient(Self::inner(query),Self::inner(source),Self::inner(weights),Self::inner(outside),Self::inner(missing),
            Self::inner(base),Self::inner(weighted),Self::inner(gradient));(Self::from_inner(q),Self::from_inner(s),Self::from_inner(w))
    }
}

/// q/weights `[4,owners,C]`, source/outside `[B,T,C]`, missing `[owners,T]`.
pub(super) fn integrate(query:Tensor<3>,source:Tensor<3>,weights:Tensor<3>,outside:Tensor<3>,missing:Tensor<2>)->Tensor<3> {
    let (result,_,_)=<burn::backend::Dispatch as ByteEvidenceOps>::byte_evidence(query.into_dispatch(),source.into_dispatch(),weights.into_dispatch(),outside.into_dispatch(),missing.into_dispatch());
    Tensor::from_dispatch(result)
}

#[cfg(test)]
#[path = "gpu_byte_evidence_tests.rs"]
mod tests;
