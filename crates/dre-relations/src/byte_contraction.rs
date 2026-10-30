//! Detached FP32 contraction of conditional byte probabilities with positive token mass.
//! A plane handles one (field,slot,token-part), with byte channels distributed
//! across lanes. Both log-softmax operations remain explicit; no BQTC table or
//! host-selected tile graph is constructed. Sampling and event scoring do not use this op.
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::strategy::CheckpointStrategy},cubecl::dtype_to_storage_type,
    fusion::custom::TensorSpec,ops::FloatTensorOps,tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor};
use burn::tensor::{DType,Int as IntKind};
use cubecl::{features::Plane as PlaneFeature,frontend::{Array,Tensor as View}};

// Execution partition only; all source tokens, including NONE, are contracted.
const TOKENS_PER_PART:usize=64;
fn output_meta(query:&TensorSpec,source:&TensorSpec,_token_mass:&TensorSpec,_penalty:&TensorSpec,
    _outside:&TensorSpec,_centers:&TensorSpec,_starts:&TensorSpec,_bounds:&TensorSpec)->TensorSpec{
    TensorSpec::new(Shape::new([query.shape[0],query.shape[1],source.shape[1].div_ceil(TOKENS_PER_PART),query.shape[2]]),DType::F32)
}
#[backend_extension(Cube,Autodiff,Fusion)]
trait ByteContractionOps:Backend{
    #[fusion(meta=output_meta)]
    fn byte_contract(query:FloatTensor<Self>,source:FloatTensor<Self>,token_mass:FloatTensor<Self>,penalty:FloatTensor<Self>,
        outside:FloatTensor<Self>,centers:IntTensor<Self>,starts:IntTensor<Self>,bounds:IntTensor<Self>)->FloatTensor<Self>;
}

#[cube(launch)]
fn contract_kernel<I:Int>(query:&View<f32>,source:&View<f32>,token_mass:&View<f32>,penalty:&View<f32>,outside:&View<f32>,
    centers:&View<I>,starts:&View<I>,bounds:&View<I>,output:&mut View<f32>,
    #[comptime] classes:usize,#[comptime] lane_width:usize,#[comptime] part_tokens:usize,#[define(I)] _types:ElemType){
    let row=CUBE_POS as usize*CUBE_DIM_Y as usize+UNIT_POS_Y as usize;
    let lane=UNIT_POS_X as usize;
    let owners=query.shape(1);let parts=output.shape(2);
    if row>=query.shape(0)*owners*parts{terminate!();}
    let part=row%parts;let owner=(row/parts)%owners;let field=row/(parts*owners);
    let batch=owner/(owners/source.shape(0));
    let first=i64::cast_from(bounds[owner*bounds.stride(0)]);
    let last=i64::cast_from(bounds[owner*bounds.stride(0)+bounds.stride(1)]);
    let center=i64::cast_from(centers[field*centers.stride(0)+owner*centers.stride(1)]);
    let channels=comptime!((classes+lane_width-1)/lane_width);
    let mut query_values=Array::<f32>::new(channels);
    let mut scores=Array::<f32>::new(channels);
    let mut totals=Array::<f32>::new(channels);
    #[unroll]
    for channel in 0..channels{
        let byte=lane+channel*lane_width;query_values[channel]=0.0;totals[channel]=0.0;
        if byte<classes{query_values[channel]=query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)];}
    }
    if first>=0&&last>=first{
        let length=(last-first) as usize+2usize;
        let limit=(part+1usize)*part_tokens;let end=if limit<length{limit}else{length};
        let mut position=part*part_tokens;
        while position<end{
            let token=if position+1usize==length{source.shape(1)-1usize}else{first as usize+position};
            let sb=batch*source.stride(0)+token*source.stride(1);
            let ob=batch*outside.stride(0)+token*outside.stride(1);
            let raw_start=i64::cast_from(starts[batch*starts.stride(0)+token*starts.stride(1)]);
            let factor=penalty[field*penalty.stride(0)+owner*penalty.stride(1)+token*penalty.stride(2)];
            let mut maximum=f32::cast_from(f32::NEG_INFINITY);
            #[unroll]
            for channel in 0..channels{
                let byte=lane+channel*lane_width;let mut score=f32::cast_from(f32::NEG_INFINITY);
                if byte<classes{
                    if outside[ob+byte*outside.stride(2)]==0.0{score=query_values[channel]+source[sb+byte*source.stride(2)];}
                }
                scores[channel]=score;maximum=f32::max(maximum,score);
            }
            if comptime!(lane_width>1){maximum=plane_max(maximum);}
            let mut total=0.0f32;
            #[unroll]
            for channel in 0..channels{total+=(scores[channel]-maximum).exp();}
            if comptime!(lane_width>1){total=plane_sum(total);}
            let normalizer=total.ln();
            let mut second_maximum=f32::cast_from(f32::NEG_INFINITY);
            #[unroll]
            for channel in 0..channels{
                let byte=lane+channel*lane_width;
                let weight=if center>=0&&raw_start>=0&&raw_start+byte as i64==center{0.0f32}else{-factor};
                scores[channel]=(scores[channel]-maximum)-normalizer+weight;
                second_maximum=f32::max(second_maximum,scores[channel]);
            }
            if comptime!(lane_width>1){second_maximum=plane_max(second_maximum);}
            let mut second_total=0.0f32;
            #[unroll]
            for channel in 0..channels{second_total+=(scores[channel]-second_maximum).exp();}
            if comptime!(lane_width>1){second_total=plane_sum(second_total);}
            let second_normalizer=second_total.ln();
            let mass=token_mass[field*token_mass.stride(0)+owner*token_mass.stride(1)+token*token_mass.stride(2)];
            #[unroll]
            for channel in 0..channels{totals[channel]+=((scores[channel]-second_maximum)-second_normalizer).exp()*mass;}
            position+=1usize;
        }
    }
    #[unroll]
    for channel in 0..channels{
        let byte=lane+channel*lane_width;
        if byte<classes{
            let output_index=field*output.stride(0)+owner*output.stride(1)+part*output.stride(2)+byte*output.stride(3);
            output[output_index]=totals[channel];
        }
    }
}

impl ByteContractionOps for CubeBackend{
    fn byte_contract(query:CubeTensor,source:CubeTensor,token_mass:CubeTensor,penalty:CubeTensor,outside:CubeTensor,
        centers:CubeTensor,starts:CubeTensor,bounds:CubeTensor)->CubeTensor{
        let [fields,owners,classes]=query.shape().dims::<3>();
        let parts=source.shape()[1].div_ceil(TOKENS_PER_PART);
        let output=Self::float_empty(Shape::new([fields,owners,parts,classes]),&query.device,DType::F32.into());
        if fields*owners>0{
            let client=query.client.clone();let properties=client.properties();
            let lane_width=if properties.features.plane.contains(PlaneFeature::Ops)&&properties.hardware.plane_size_max>1
                &&properties.hardware.plane_size_min==properties.hardware.plane_size_max{
                properties.hardware.plane_size_max as usize
            }else{1};
            let cube_dim=if lane_width>1{CubeDim::new_2d(lane_width as u32,4)}else{CubeDim::new_2d(1,32)};
            let groups=(fields*owners*parts).div_ceil(cube_dim.y as usize);
            let (max_x,max_y,_)=properties.hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"byte contraction dispatch exceeds device workgroup limits");
            let types=dtype_to_storage_type(centers.dtype);
            contract_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),cube_dim,
                query.into_tensor_arg(),source.into_tensor_arg(),token_mass.into_tensor_arg(),penalty.into_tensor_arg(),outside.into_tensor_arg(),
                centers.into_tensor_arg(),starts.into_tensor_arg(),bounds.into_tensor_arg(),output.clone().into_tensor_arg(),classes,lane_width,TOKENS_PER_PART,types);
        }
        output
    }
}
impl<B:Backend+ByteContractionOps,C:CheckpointStrategy> ByteContractionOps for Autodiff<B,C>{
    fn byte_contract(query:FloatTensor<Self>,source:FloatTensor<Self>,token_mass:FloatTensor<Self>,penalty:FloatTensor<Self>,outside:FloatTensor<Self>,
        centers:IntTensor<Self>,starts:IntTensor<Self>,bounds:IntTensor<Self>)->FloatTensor<Self>{
        // This is detached decision feedback, never an event-likelihood path.
        Self::from_inner(B::byte_contract(Self::inner(query),Self::inner(source),Self::inner(token_mass),Self::inner(penalty),Self::inner(outside),centers,starts,bounds))
    }
}

/// Inputs use field-major ordering. The result retains token partitions so the
/// final FP32 sum can parallelize across the source as well as slots/bytes.
/// Token mass is exponentiated once before this op, not redundantly per byte lane.
pub(crate) fn contract(query:Tensor<3>,source:Tensor<3>,token_mass:Tensor<3>,penalty:Tensor<3>,outside:Tensor<3>,
    centers:Tensor<2,IntKind>,starts:Tensor<2,IntKind>,bounds:Tensor<2,IntKind>)->Tensor<4>{
    let [fields,owners,classes]=query.dims();let [batch,tokens,source_classes]=source.dims();
    assert!(!query.device().is_autodiff(),"byte marginal feedback must be detached");
    assert!(classes>0&&batch>0&&tokens>0);assert_eq!(source_classes,classes);assert_eq!(owners%batch,0);
    assert_eq!(token_mass.dims(),[fields,owners,tokens]);assert_eq!(penalty.dims(),token_mass.dims());assert_eq!(outside.dims(),source.dims());
    assert_eq!(centers.dims(),[fields,owners]);assert_eq!(starts.dims(),[batch,tokens]);assert_eq!(bounds.dims(),[owners,2]);
    assert_eq!(centers.dtype(),starts.dtype());assert_eq!(centers.dtype(),bounds.dtype());
    for tensor in [&query,&source,&token_mass,&penalty,&outside]{assert_eq!(tensor.dtype(),DType::F32);}
    #[cfg(any(test,feature="cpu-oracle"))]
    if query.device()==burn::tensor::Device::ndarray(){
        let get=|value:Tensor<3>|dre_core::profile::host_readback("cpu_byte_contraction_input",||value.to_data().try_to_vec_as::<f32>().unwrap());
        let query=get(query);let source=get(source);let token_mass=get(token_mass);let penalty=get(penalty);let outside=get(outside);
        let centers=dre_core::profile::host_readback("cpu_byte_contraction_centers",||centers.to_data().try_to_vec_as::<i64>().unwrap());
        let starts=dre_core::profile::host_readback("cpu_byte_contraction_starts",||starts.to_data().try_to_vec_as::<i64>().unwrap());
        let bounds=dre_core::profile::host_readback("cpu_byte_contraction_bounds",||bounds.to_data().try_to_vec_as::<i64>().unwrap());
        let output=scalar_contract(&query,&source,&token_mass,&penalty,&outside,&centers,&starts,&bounds,fields,owners,batch,tokens,classes);
        return Tensor::from_data(burn::tensor::TensorData::new(output,[fields,owners,tokens.div_ceil(TOKENS_PER_PART),classes]),&burn::tensor::Device::ndarray());
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as ByteContractionOps>::byte_contract(query.into_dispatch(),source.into_dispatch(),token_mass.into_dispatch(),
        penalty.into_dispatch(),outside.into_dispatch(),centers.into_dispatch(),starts.into_dispatch(),bounds.into_dispatch()))
}

#[cfg(any(test,feature="cpu-oracle"))]
fn scalar_contract(query:&[f32],source:&[f32],token_mass:&[f32],penalty:&[f32],outside:&[f32],centers:&[i64],starts:&[i64],bounds:&[i64],
    fields:usize,owners:usize,batch:usize,tokens:usize,classes:usize)->Vec<f32>{
    let parts=tokens.div_ceil(TOKENS_PER_PART);let mut output=vec![0.0;fields*owners*parts*classes];let queries=owners/batch;
    let mut scores=vec![0.0f32;classes];
    for field in 0..fields{for owner in 0..owners{
        let (first,last)=(bounds[owner*2],bounds[owner*2+1]);if first<0||last<first{continue;}
        let row=owner/queries;let length=(last-first) as usize+2;let center=centers[field*owners+owner];
        for position in 0..length{
            let token=if position+1==length{tokens-1}else{first as usize+position};let source_row=row*tokens+token;
            let mut maximum=f32::NEG_INFINITY;
            for byte in 0..classes{
                scores[byte]=if outside[source_row*classes+byte]==0.0{query[(field*owners+owner)*classes+byte]+source[source_row*classes+byte]}else{f32::NEG_INFINITY};
                maximum=maximum.max(scores[byte]);
            }
            let total=scores.iter().map(|&value|(value-maximum).exp()).sum::<f32>().ln();
            let factor=penalty[(field*owners+owner)*tokens+token];
            for (byte,value) in scores.iter_mut().enumerate(){
                let weight=if center>=0&&starts[source_row]>=0&&starts[source_row]+byte as i64==center{0.0}else{-factor};
                *value=(*value-maximum)-total+weight;
            }
            let maximum=scores.iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let total=scores.iter().map(|&value|(value-maximum).exp()).sum::<f32>().ln();
            let mass=token_mass[(field*owners+owner)*tokens+token];let part=position/TOKENS_PER_PART;
            for byte in 0..classes{output[((field*owners+owner)*parts+part)*classes+byte]+=((scores[byte]-maximum)-total).exp()*mass;}
        }
    }}
    output
}
