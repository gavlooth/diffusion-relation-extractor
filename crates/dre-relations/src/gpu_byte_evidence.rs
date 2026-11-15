//! Canonical raw-boundary evidence, integrated against normalized base bytes.
//! Source aliases are shared across owners; backward sorts only this source-sized
//! integer map and reduces every alias into its canonical weight without atomics
//! or an owner-by-token-by-byte table. NONE is one byte-independent outcome.
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},grads::Gradients,ops::{Backward,Ops,OpsKind}},
    fusion::custom::TensorSpec,ops::FloatTensorOps,tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor,Int};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;

fn evidence_meta(query:&TensorSpec,source:&TensorSpec,_weights:&TensorSpec,_aliases:&TensorSpec,_ranges:&TensorSpec,
    _order:&TensorSpec,_outside:&TensorSpec,_missing:&TensorSpec)
    ->(TensorSpec,TensorSpec,TensorSpec) {
    let shape=Shape::new([query.shape[0],query.shape[1],source.shape[1]]);
    let result=TensorSpec::new(shape,DType::F32);
    let base=TensorSpec::new(Shape::new([query.shape[0],query.shape[1],source.shape[1],2]),DType::F32);
    (result.clone(),base,result)
}
fn gradient_meta(query:&TensorSpec,source:&TensorSpec,weights:&TensorSpec,_aliases:&TensorSpec,_ranges:&TensorSpec,
    order:&TensorSpec,_outside:&TensorSpec,_missing:&TensorSpec,
    _base:&TensorSpec,_weighted:&TensorSpec,_gradient:&TensorSpec)->(TensorSpec,TensorSpec,TensorSpec) {
    (query.clone(),source.clone(),if order.shape[0]>0 {weights.clone()}else{TensorSpec::new(Shape::new([0]),DType::F32)})
}
#[backend_extension(Cube,Autodiff,Fusion)]
trait ByteEvidenceOps:Backend {
    #[fusion(meta=evidence_meta)]
    fn byte_evidence(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,order:IntTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>)
        ->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>);
    #[fusion(meta=gradient_meta)]
    fn byte_evidence_gradient(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,order:IntTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>,
        base:FloatTensor<Self>,weighted:FloatTensor<Self>,gradient:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>);
}

/// A global canonical id is not a byte class. Subtract only after checking the
/// owner's half-open boundary range; positive NONE follows its last boundary.
#[cube]
pub(crate) fn canonical_index(aliases:&View<i64>,ranges:&View<i64>,batch:usize,owner:usize,token:usize,byte:usize)->i64 {
    let first=ranges[owner*ranges.stride(0)];
    let end=ranges[owner*ranges.stride(0)+ranges.stride(1)];
    let mut local=i64::cast_from(-1i64);
    if token+1usize==aliases.shape(1) {
        local=end-first;
    } else {
        let global=aliases[batch*aliases.stride(0)+token*aliases.stride(1)+byte*aliases.stride(2)];
        if global>=first&&global<end {local=global-first;}
    }
    local
}

#[cube]
pub(crate) fn canonical_weight(weights:&View<f32>,aliases:&View<i64>,ranges:&View<i64>,
    field:usize,batch:usize,owner:usize,token:usize,byte:usize)->f32 {
    let local=canonical_index(aliases,ranges,batch,owner,token,byte);
    let mut value=f32::cast_from(f32::NEG_INFINITY);
    if local>=0i64&&local<i64::cast_from(weights.shape(2)) {
        value=weights[field*weights.stride(0)+owner*weights.stride(1)+usize::cast_from(local)*weights.stride(2)];
    }
    value
}

#[cube]
pub(crate) fn source_alias(aliases:&View<i64>,ordinal:usize)->i64 {
    let byte=ordinal%aliases.shape(2);
    let token=(ordinal/aliases.shape(2))%aliases.shape(1);
    let batch=ordinal/(aliases.shape(1)*aliases.shape(2));
    aliases[batch*aliases.stride(0)+token*aliases.stride(1)+byte*aliases.stride(2)]
}

#[cube]
pub(crate) fn alias_lower_bound(aliases:&View<i64>,order:&View<i64>,global:i64)->usize {
    let mut low=0usize;let mut high=order.shape(0);
    while low<high {
        let mid=low+(high-low)/2usize;
        let ordinal=usize::cast_from(order[mid*order.stride(0)]);
        if source_alias(aliases,ordinal)<global {low=mid+1usize;}else{high=mid;}
    }
    low
}

/// Reverse lookup costs source-sized integer storage, never BQ*T*C storage.
/// Sorting is needed only when canonical evidence has an attached parent.
pub(crate) fn source_alias_order(aliases:Tensor<3,Int>,tracked:bool)->Tensor<1,Int> {
    let device=aliases.device();
    if !tracked {return Tensor::<1,Int>::zeros([0],&device).cast(IntDType::I64);}
    let n=aliases.dims().into_iter().product::<usize>();
    aliases.reshape([n]).sort_with_indices(0).1.cast(IntDType::I64)
}

#[cube(launch,address_type="dynamic")]
fn evidence_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,aliases:&View<i64>,ranges:&View<i64>,
    outside:&View<f32>,missing:&View<f32>,result:&mut View<f32>,base:&mut View<f32>,weighted:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;
    let tokens=source.shape(1);let owners=query.shape(1);let classes=query.shape(2);
    if index>=query.shape(0)*owners*tokens{terminate!();}
    let token=index%tokens;let owner=(index/tokens)%owners;let field=index/(tokens*owners);
    let batch=owner/(owners/source.shape(0));
    let qb=field*query.stride(0)+owner*query.stride(1);
    let sb=batch*source.stride(0)+token*source.stride(1);
    let ob=batch*outside.stride(0)+token*outside.stride(1);
    let mb=owner*missing.stride(0)+token*missing.stride(1);
    let mut z=0.0f32;let mut zw=0.0f32;let mut maximum=f32::cast_from(f32::NEG_INFINITY);let mut weighted_max=maximum;
    if missing[mb]==0.0 && token+1usize==tokens {
        maximum=0.0;
        zw=canonical_weight(weights,aliases,ranges,field,batch,owner,token,0usize);
    } else if missing[mb]==0.0 {
        let mut base_nan=false;let mut weighted_nan=false;
        for byte in 0..classes {
            if outside[ob+byte*outside.stride(2)]==0.0&&canonical_index(aliases,ranges,batch,owner,token,byte)>=0i64 {
                let score=query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)];
                maximum=f32::max(maximum,score);
                if score.is_nan(){base_nan=true;}
            }
        }
        if base_nan{maximum=f32::cast_from(f32::NAN);}
        // Evidence is small relative to a possible common base offset. Remove
        // that offset before adding evidence, and never restore it in zw-z.
        if maximum!=f32::cast_from(f32::NEG_INFINITY) {
        for byte in 0..classes {
            if outside[ob+byte*outside.stride(2)]==0.0&&canonical_index(aliases,ranges,batch,owner,token,byte)>=0i64 {
                let score=(query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)])-maximum;
                let score_weighted=score+canonical_weight(weights,aliases,ranges,field,batch,owner,token,byte);
                weighted_max=f32::max(weighted_max,score_weighted);
                if score_weighted.is_nan(){weighted_nan=true;}
            }
        }
        if weighted_nan{weighted_max=f32::cast_from(f32::NAN);}
        for byte in 0..classes {
            if outside[ob+byte*outside.stride(2)]==0.0&&canonical_index(aliases,ranges,batch,owner,token,byte)>=0i64 {
                let score=(query[qb+byte*query.stride(2)]+source[sb+byte*source.stride(2)])-maximum;
                z+=score.exp();
                if weighted_max!=f32::cast_from(f32::NEG_INFINITY) {
                    zw+=(score+canonical_weight(weights,aliases,ranges,field,batch,owner,token,byte)-weighted_max).exp();
                }
            }
        }
        z=z.ln();
        }
        // Hard supplied boundaries can have no support at this token.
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
fn evidence_query_gradient_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,aliases:&View<i64>,ranges:&View<i64>,
    outside:&View<f32>,missing:&View<f32>,base:&View<f32>,weighted:&View<f32>,gradient:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;if index>=query.shape(0)*query.shape(1)*query.shape(2){terminate!();}
    let owners=query.shape(1);let classes=query.shape(2);let tokens=source.shape(1);
    let queries=owners/source.shape(0);let byte=index%classes;let mut value=0.0f32;
    let owner=(index/classes)%owners;let field=index/(classes*owners);let batch=owner/queries;
    for token in 0..tokens-1usize {
        if missing[owner*missing.stride(0)+token*missing.stride(1)]==0.0
            &&outside[batch*outside.stride(0)+token*outside.stride(1)+byte*outside.stride(2)]==0.0
            &&canonical_index(aliases,ranges,batch,owner,token,byte)>=0i64 {
            let row=field*base.stride(0)+owner*base.stride(1)+token*base.stride(2);
            let weighted_index=field*weighted.stride(0)+owner*weighted.stride(1)+token*weighted.stride(2);
            let g=gradient[field*gradient.stride(0)+owner*gradient.stride(1)+token*gradient.stride(2)];
            let score=(query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)]
                +source[batch*source.stride(0)+token*source.stride(1)+byte*source.stride(2)])-base[row];
            let weight=canonical_weight(weights,aliases,ranges,field,batch,owner,token,byte);
            if weighted[weighted_index]!=f32::cast_from(f32::NEG_INFINITY) {
                let probability=(score+weight-weighted[weighted_index]).exp();
                value+=g*(probability-(score-base[row+base.stride(3)]).exp());
            }
        }
    }
    let output_index=field*output.stride(0)+owner*output.stride(1)+byte*output.stride(2);
    output[output_index]=value;
}

#[cube(launch,address_type="dynamic")]
fn evidence_source_gradient_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,aliases:&View<i64>,ranges:&View<i64>,
    outside:&View<f32>,missing:&View<f32>,base:&View<f32>,weighted:&View<f32>,gradient:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;
    let classes=source.shape(2);let tokens=source.shape(1);let batches=source.shape(0);
    if index>=batches*tokens*classes{terminate!();}
    let byte=index%classes;let token=(index/classes)%tokens;let batch=index/(classes*tokens);
    let owners=query.shape(1);let fields=query.shape(0);let queries=owners/batches;let mut value=0.0f32;
    if token+1usize<tokens&&outside[batch*outside.stride(0)+token*outside.stride(1)+byte*outside.stride(2)]==0.0 {
        // Reduce one flattened (field,local-owner) axis. Source and query
        // gradients have different index spaces and separate dispatches.
        for group in 0..fields*queries {
            let field=group/queries;let owner=batch*queries+group%queries;
            if missing[owner*missing.stride(0)+token*missing.stride(1)]==0.0
                &&canonical_index(aliases,ranges,batch,owner,token,byte)>=0i64 {
                let base_index=field*base.stride(0)+owner*base.stride(1)+token*base.stride(2);
                let weighted_index=field*weighted.stride(0)+owner*weighted.stride(1)+token*weighted.stride(2);
                let g=gradient[field*gradient.stride(0)+owner*gradient.stride(1)+token*gradient.stride(2)];
                let score=(query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)]
                    +source[batch*source.stride(0)+token*source.stride(1)+byte*source.stride(2)])-base[base_index];
                let weight=canonical_weight(weights,aliases,ranges,field,batch,owner,token,byte);
                if weighted[weighted_index]!=f32::cast_from(f32::NEG_INFINITY) {
                    value+=g*((score+weight-weighted[weighted_index]).exp()-(score-base[base_index+base.stride(3)]).exp());
                }
            }
        }
    }
    let output_index=batch*output.stride(0)+token*output.stride(1)+byte*output.stride(2);
    output[output_index]=value;
}

#[cube(launch,address_type="dynamic")]
fn evidence_weight_gradient_kernel(query:&View<f32>,source:&View<f32>,weights:&View<f32>,aliases:&View<i64>,ranges:&View<i64>,
    order:&View<i64>,outside:&View<f32>,missing:&View<f32>,base:&View<f32>,weighted:&View<f32>,gradient:&View<f32>,output:&mut View<f32>) {
    let index=ABSOLUTE_POS as usize;
    let values=weights.shape(2);let owners=weights.shape(1);let tokens=source.shape(1);let classes=source.shape(2);
    if index>=weights.shape(0)*owners*values {terminate!();}
    let local=index%values;let owner=(index/values)%owners;let field=index/(values*owners);
    let batch=owner/(owners/source.shape(0));
    let first=ranges[owner*ranges.stride(0)];let end=ranges[owner*ranges.stride(0)+ranges.stride(1)];
    let mut value=0.0f32;
    if i64::cast_from(local)==end-first {
        let token=tokens-1usize;
        if missing[owner*missing.stride(0)+token*missing.stride(1)]==0.0
            &&weights[field*weights.stride(0)+owner*weights.stride(1)+local*weights.stride(2)]!=f32::cast_from(f32::NEG_INFINITY) {
            value=gradient[field*gradient.stride(0)+owner*gradient.stride(1)+token*gradient.stride(2)];
        }
    } else if i64::cast_from(local)<end-first {
        let global=first+i64::cast_from(local);
        let mut entry=alias_lower_bound(aliases,order,global);
        while entry<order.shape(0) {
            let ordinal=usize::cast_from(order[entry*order.stride(0)]);
            if source_alias(aliases,ordinal)!=global {break;}
            let byte=ordinal%classes;let token=(ordinal/classes)%tokens;let source_batch=ordinal/(classes*tokens);
            if source_batch==batch&&token+1usize<tokens
                &&missing[owner*missing.stride(0)+token*missing.stride(1)]==0.0
                &&outside[batch*outside.stride(0)+token*outside.stride(1)+byte*outside.stride(2)]==0.0 {
                let normalizer=weighted[field*weighted.stride(0)+owner*weighted.stride(1)+token*weighted.stride(2)];
                if normalizer!=f32::cast_from(f32::NEG_INFINITY) {
                    let score=(query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)]
                        +source[batch*source.stride(0)+token*source.stride(1)+byte*source.stride(2)])
                        -base[field*base.stride(0)+owner*base.stride(1)+token*base.stride(2)];
                    let weight=weights[field*weights.stride(0)+owner*weights.stride(1)+local*weights.stride(2)];
                    value+=gradient[field*gradient.stride(0)+owner*gradient.stride(1)+token*gradient.stride(2)]*(score+weight-normalizer).exp();
                }
            }
            entry+=1usize;
        }
    }
    let at=field*output.stride(0)+owner*output.stride(1)+local*output.stride(2);
    output[at]=value;
}

fn dispatch(client:&Client,elements:usize)->CubeCount {
    let groups=elements.div_ceil(256);let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
    let x=groups.min(max_x.min(u16::MAX as u32) as usize).max(1);let y=groups.div_ceil(x).max(1);
    assert!(y<=max_y as usize,"byte evidence dispatch exceeds device limits");CubeCount::Static(x as u32,y as u32,1)
}
impl ByteEvidenceOps for CubeBackend {
    fn byte_evidence(query:CubeTensor,source:CubeTensor,weights:CubeTensor,aliases:CubeTensor,ranges:CubeTensor,_order:CubeTensor,
        outside:CubeTensor,missing:CubeTensor)->(CubeTensor,CubeTensor,CubeTensor) {
        let shape=Shape::new([query.shape()[0],query.shape()[1],source.shape()[1]]);
        let result=Self::float_empty(shape.clone(),&query.device,DType::F32.into());
        let base=Self::float_empty(Shape::new([query.shape()[0],query.shape()[1],source.shape()[1],2]),&query.device,DType::F32.into());
        let weighted=Self::float_empty(shape,&query.device,DType::F32.into());let client=query.client.clone();
        let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&aliases,&ranges,&outside,&missing,&result,&base,&weighted]);
        evidence_kernel::launch(&client,dispatch(&client,result.shape().num_elements()),CubeDim::new_1d(256),address,
            query.into_tensor_arg(),source.into_tensor_arg(),weights.into_tensor_arg(),aliases.into_tensor_arg(),ranges.into_tensor_arg(),outside.into_tensor_arg(),missing.into_tensor_arg(),
            result.clone().into_tensor_arg(),base.clone().into_tensor_arg(),weighted.clone().into_tensor_arg());
        (result,base,weighted)
    }
    fn byte_evidence_gradient(query:CubeTensor,source:CubeTensor,weights:CubeTensor,aliases:CubeTensor,ranges:CubeTensor,order:CubeTensor,outside:CubeTensor,missing:CubeTensor,
        base:CubeTensor,weighted:CubeTensor,gradient:CubeTensor)->(CubeTensor,CubeTensor,CubeTensor) {
        let client=query.client.clone();
        let q=Self::float_empty(query.shape().clone(),&query.device,DType::F32.into());
        let s=Self::float_empty(source.shape().clone(),&query.device,DType::F32.into());
        let w=Self::float_empty(if order.shape()[0]>0 {weights.shape()}else{Shape::new([0])},&query.device,DType::F32.into());
        let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&aliases,&ranges,&outside,&missing,&base,&weighted,&gradient,&q]);
        evidence_query_gradient_kernel::launch(&client,dispatch(&client,q.shape().num_elements()),CubeDim::new_1d(256),address,
            query.clone().into_tensor_arg(),source.clone().into_tensor_arg(),weights.clone().into_tensor_arg(),aliases.clone().into_tensor_arg(),ranges.clone().into_tensor_arg(),
            outside.clone().into_tensor_arg(),missing.clone().into_tensor_arg(),base.clone().into_tensor_arg(),weighted.clone().into_tensor_arg(),gradient.clone().into_tensor_arg(),q.clone().into_tensor_arg());
        if order.shape()[0]>0 {
            let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&aliases,&ranges,&order,&outside,&missing,&base,&weighted,&gradient,&w]);
            evidence_weight_gradient_kernel::launch(&client,dispatch(&client,w.shape().num_elements()),CubeDim::new_1d(256),address,
                query.clone().into_tensor_arg(),source.clone().into_tensor_arg(),weights.clone().into_tensor_arg(),aliases.clone().into_tensor_arg(),ranges.clone().into_tensor_arg(),order.into_tensor_arg(),
                outside.clone().into_tensor_arg(),missing.clone().into_tensor_arg(),base.clone().into_tensor_arg(),weighted.clone().into_tensor_arg(),gradient.clone().into_tensor_arg(),w.clone().into_tensor_arg());
        }
        let address=crate::circuit_log_fused::circuit_address_type([&query,&source,&weights,&aliases,&ranges,&outside,&missing,&base,&weighted,&gradient,&s]);
        evidence_source_gradient_kernel::launch(&client,dispatch(&client,s.shape().num_elements()),CubeDim::new_1d(256),address,
            query.into_tensor_arg(),source.into_tensor_arg(),weights.into_tensor_arg(),aliases.into_tensor_arg(),ranges.into_tensor_arg(),outside.into_tensor_arg(),missing.into_tensor_arg(),
            base.into_tensor_arg(),weighted.into_tensor_arg(),gradient.into_tensor_arg(),s.clone().into_tensor_arg());
        (q,s,w)
    }
}
impl<B:Backend+ByteEvidenceOps,C:CheckpointStrategy> ByteEvidenceOps for Autodiff<B,C> {
    fn byte_evidence(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,order:IntTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>)
        ->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        #[derive(Debug)]struct EvidenceBackward;
        impl<B:Backend+ByteEvidenceOps> Backward<B,3> for EvidenceBackward {
            type State=(B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive,
                B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::FloatTensorPrimitive,B::IntTensorPrimitive,B::IntTensorPrimitive,B::IntTensorPrimitive);
            fn backward(self,ops:Ops<Self::State,3>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let gradient=grads.consume::<B>(&ops.node);let (query,source,weights,outside,missing,base,weighted,aliases,ranges,order)=ops.state;
                let (q,s,w)=B::byte_evidence_gradient(query,source,weights,aliases,ranges,order,outside,missing,base,weighted,gradient);
                for (node,value) in ops.parents.into_iter().zip([q,s,w]) {if let Some(node)=node {grads.register::<B>(node.id,value);}}
            }
        }
        let nodes=[query.node(),source.node(),weights.node()];
        let query=query.into_primitive();let source=source.into_primitive();let weights=weights.into_primitive();
        let outside=outside.into_primitive();let missing=missing.into_primitive();
        let (result,base,weighted)=B::byte_evidence(query.clone(),source.clone(),weights.clone(),aliases.clone(),ranges.clone(),order.clone(),outside.clone(),missing.clone());
        let result=match EvidenceBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((query,source,weights,outside,missing,base.clone(),weighted.clone(),aliases,ranges,order),result),
            OpsKind::UnTracked(prep)=>prep.finish(result),
        };
        (result,Self::from_inner(base),Self::from_inner(weighted))
    }
    fn byte_evidence_gradient(query:FloatTensor<Self>,source:FloatTensor<Self>,weights:FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,order:IntTensor<Self>,outside:FloatTensor<Self>,missing:FloatTensor<Self>,
        base:FloatTensor<Self>,weighted:FloatTensor<Self>,gradient:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>,FloatTensor<Self>) {
        let (q,s,w)=B::byte_evidence_gradient(Self::inner(query),Self::inner(source),Self::inner(weights),aliases,ranges,order,Self::inner(outside),Self::inner(missing),
            Self::inner(base),Self::inner(weighted),Self::inner(gradient));(Self::from_inner(q),Self::from_inner(s),Self::from_inner(w))
    }
}

/// Query `[4,BQ,C]`, weights `[4,BQ,Nmax]`, aliases/source `[B,T,C]`,
/// owner ranges `[BQ,2]`, missing `[BQ,T]`. Inactive reference is already removed.
pub(super) fn integrate(query:Tensor<3>,source:Tensor<3>,weights:Tensor<3>,source_aliases:Tensor<3,Int>,
    owner_ranges:Tensor<2,Int>,outside:Tensor<3>,missing:Tensor<2>)->Tensor<3> {
    let [fields,owners,classes]=query.dims();let [batch,tokens,source_classes]=source.dims();
    assert!(batch>0&&owners>0&&owners%batch==0&&tokens>0&&classes>0);
    assert_eq!(classes,source_classes);assert_eq!(weights.dims()[..2],[fields,owners]);
    assert_eq!(source_aliases.dims(),source.dims());assert_eq!(owner_ranges.dims(),[owners,2]);
    assert_eq!(outside.dims(),source.dims());assert_eq!(missing.dims(),[owners,tokens]);
    let aliases=source_aliases.inner().cast(IntDType::I64);
    let order=source_alias_order(aliases.clone(),weights.is_tracked());
    let (result,_,_)=<burn::backend::Dispatch as ByteEvidenceOps>::byte_evidence(query.into_dispatch(),source.into_dispatch(),weights.into_dispatch(),
        aliases.into_dispatch(),owner_ranges.inner().cast(IntDType::I64).into_dispatch(),order.into_dispatch(),outside.inner().into_dispatch(),missing.inner().into_dispatch());
    Tensor::from_dispatch(result)
}

#[cfg(test)]
#[path = "gpu_byte_evidence_tests.rs"]
mod tests;
