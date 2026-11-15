//! Detached FP32 contraction of conditional byte probabilities with positive token mass.
//! A plane handles one (field,slot,token-part), with byte channels distributed
//! across lanes. Both log-softmax operations remain explicit; no BQTC table or
//! host-selected tile graph is constructed. The separate selected-byte scan below
//! leaves sampling logits/normalization untouched and compacts only their draws.
//! Canonical pair factors share raw-boundary values across all source aliases;
//! positive NONE contracts entirely into byte zero, independently of logits.
use burn::backend::{Backend,AutodiffBackend,TensorMetadata,backend_extension,
    autodiff::{Autodiff,checkpoint::strategy::CheckpointStrategy},cubecl::dtype_to_storage_type,
    fusion::custom::TensorSpec,ops::{FloatTensorOps,IntTensorOps},tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Shape,Tensor};
use burn::tensor::{DType,Int as IntKind,IntDType};
use cubecl::{features::Plane as PlaneFeature,frontend::{Array,Tensor as View}};
use crate::triplet_head::gpu_byte_evidence::{canonical_index,canonical_weight};

// Execution partition only; all source tokens, including NONE, are contracted.
const TOKENS_PER_PART:usize=64;

fn output_meta(query:&TensorSpec,source:&TensorSpec,_token_mass:&TensorSpec,_weights:&TensorSpec,
    _aliases:&TensorSpec,_ranges:&TensorSpec,_outside:&TensorSpec,_bounds:&TensorSpec)->TensorSpec{
    TensorSpec::new(Shape::new([query.shape[0],query.shape[1],source.shape[1].div_ceil(TOKENS_PER_PART),query.shape[2]]),DType::F32)
}
#[backend_extension(Cube,Autodiff,Fusion)]
trait ByteContractionOps:Backend{
    #[fusion(meta=output_meta)]
    fn byte_contract(query:FloatTensor<Self>,source:FloatTensor<Self>,token_mass:FloatTensor<Self>,weights:FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,outside:FloatTensor<Self>,bounds:IntTensor<Self>)->FloatTensor<Self>;
}

#[cube(launch,address_type="dynamic")]
fn contract_kernel<I:Int>(query:&View<f32>,source:&View<f32>,token_mass:&View<f32>,weights:&View<f32>,
    aliases:&View<i64>,ranges:&View<i64>,outside:&View<f32>,bounds:&View<I>,output:&mut View<f32>,
    #[comptime] classes:usize,#[comptime] lane_width:usize,#[comptime] part_tokens:usize,#[define(I)] _types:ElemType){
    let row=CUBE_POS as usize*CUBE_DIM_Y as usize+UNIT_POS_Y as usize;
    let lane=UNIT_POS_X as usize;
    let owners=query.shape(1);let parts=output.shape(2);
    if row>=query.shape(0)*owners*parts{terminate!();}
    let part=row%parts;let owner=(row/parts)%owners;let field=row/(parts*owners);
    let batch=owner/(owners/source.shape(0));
    let first=i64::cast_from(bounds[owner*bounds.stride(0)]);
    let last=i64::cast_from(bounds[owner*bounds.stride(0)+bounds.stride(1)]);
    let channels=comptime!((classes+lane_width-1)/lane_width);
    let mut query_values=Array::<f32>::new(channels);
    let mut scores=Array::<f32>::new(channels);
    let mut totals=Array::<f32>::new(channels);
    #[unroll]
    for channel in 0..channels{
        let byte=lane+channel*lane_width;query_values[channel]=0.0;totals[channel]=0.0;
        if byte<classes{query_values[channel]=query[field*query.stride(0)+owner*query.stride(1)+byte*query.stride(2)];}
    }
    if first>=0&&last+1i64>=first {
        let length=(last+1i64-first) as usize+1usize;
        let limit=(part+1usize)*part_tokens;let end=if limit<length{limit}else{length};
        let mut position=part*part_tokens;
        while position<end{
            let token=if position+1usize==length{source.shape(1)-1usize}else{first as usize+position};
            let sb=batch*source.stride(0)+token*source.stride(1);
            let ob=batch*outside.stride(0)+token*outside.stride(1);
            let mass=token_mass[field*token_mass.stride(0)+owner*token_mass.stride(1)+token*token_mass.stride(2)];
            // A zero-mass token contributes nothing, even if its weighted byte support is empty.
            if mass!=0.0f32&&token+1usize==source.shape(1) {
                if lane==0usize {totals[0]+=mass;}
            } else if mass!=0.0f32 {
            let mut maximum=f32::cast_from(f32::NEG_INFINITY);
            #[unroll]
            for channel in 0..channels{
                let byte=lane+channel*lane_width;let mut score=f32::cast_from(f32::NEG_INFINITY);
                if byte<classes{
                    if outside[ob+byte*outside.stride(2)]==0.0&&canonical_index(aliases,ranges,batch,owner,token,byte)>=0i64 {
                        score=query_values[channel]+source[sb+byte*source.stride(2)];
                    }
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
                let weight=if byte<classes {canonical_weight(weights,aliases,ranges,field,batch,owner,token,byte)}else{0.0f32};
                scores[channel]=(scores[channel]-maximum)-normalizer+weight;
                second_maximum=f32::max(second_maximum,scores[channel]);
            }
            if comptime!(lane_width>1){second_maximum=plane_max(second_maximum);}
            let mut second_total=0.0f32;
            if second_maximum!=f32::cast_from(f32::NEG_INFINITY) {
                #[unroll]
                for channel in 0..channels{second_total+=(scores[channel]-second_maximum).exp();}
                if comptime!(lane_width>1){second_total=plane_sum(second_total);}
                let second_normalizer=second_total.ln();
                #[unroll]
                for channel in 0..channels{totals[channel]+=((scores[channel]-second_maximum)-second_normalizer).exp()*mass;}
            }
            }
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
    fn byte_contract(query:CubeTensor,source:CubeTensor,token_mass:CubeTensor,weights:CubeTensor,aliases:CubeTensor,ranges:CubeTensor,outside:CubeTensor,
        bounds:CubeTensor)->CubeTensor{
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
            let types=dtype_to_storage_type(bounds.dtype);
            let address_type=crate::circuit_log_fused::circuit_address_type(
                [&query,&source,&token_mass,&weights,&aliases,&ranges,&outside,&bounds,&output]);
            contract_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),cube_dim,address_type,
                query.into_tensor_arg(),source.into_tensor_arg(),token_mass.into_tensor_arg(),weights.into_tensor_arg(),aliases.into_tensor_arg(),ranges.into_tensor_arg(),outside.into_tensor_arg(),
                bounds.into_tensor_arg(),output.clone().into_tensor_arg(),classes,lane_width,TOKENS_PER_PART,types);
        }
        output
    }
}
impl<B:Backend+ByteContractionOps,C:CheckpointStrategy> ByteContractionOps for Autodiff<B,C>{
    fn byte_contract(query:FloatTensor<Self>,source:FloatTensor<Self>,token_mass:FloatTensor<Self>,weights:FloatTensor<Self>,
        aliases:IntTensor<Self>,ranges:IntTensor<Self>,outside:FloatTensor<Self>,
        bounds:IntTensor<Self>)->FloatTensor<Self>{
        // This is detached decision feedback, never an event-likelihood path.
        Self::from_inner(B::byte_contract(Self::inner(query),Self::inner(source),Self::inner(token_mass),Self::inner(weights),aliases,ranges,Self::inner(outside),bounds))
    }
}

/// Inputs use field-major ordering. The result retains token partitions so the
/// final FP32 sum can parallelize across the source as well as slots/bytes.
/// Token mass is exponentiated once before this op, not redundantly per byte lane.
pub(crate) fn contract(query:Tensor<3>,source:Tensor<3>,token_mass:Tensor<3>,weights:Tensor<3>,source_aliases:Tensor<3,IntKind>,owner_ranges:Tensor<2,IntKind>,outside:Tensor<3>,
    bounds:Tensor<2,IntKind>)->Tensor<4>{
    let [fields,owners,classes]=query.dims();let [batch,tokens,source_classes]=source.dims();
    assert!(!query.device().is_autodiff(),"byte marginal feedback must be detached");
    assert!(classes>0&&batch>0&&tokens>0);assert_eq!(source_classes,classes);assert_eq!(owners%batch,0);
    assert_eq!(token_mass.dims(),[fields,owners,tokens]);assert_eq!(weights.dims()[..2],[fields,owners]);assert_eq!(outside.dims(),source.dims());
    assert_eq!(source_aliases.dims(),source.dims());assert_eq!(owner_ranges.dims(),[owners,2]);
    assert_eq!(bounds.dims(),[owners,2]);assert_eq!(bounds.dtype(),DType::I64);
    for tensor in [&query,&source,&token_mass,&weights,&outside]{assert_eq!(tensor.dtype(),DType::F32);}
    Tensor::from_dispatch(<burn::backend::Dispatch as ByteContractionOps>::byte_contract(query.into_dispatch(),source.into_dispatch(),token_mass.into_dispatch(),
        weights.into_dispatch(),source_aliases.cast(IntDType::I64).into_dispatch(),owner_ranges.cast(IntDType::I64).into_dispatch(),outside.into_dispatch(),bounds.into_dispatch()))
}


fn choice_meta(_probability:&TensorSpec,uniform:&TensorSpec,_rows:&TensorSpec)->TensorSpec{
    TensorSpec::new(uniform.shape.clone(),DType::I32)
}
#[backend_extension(Cube,Fusion)]
trait ByteChoiceOps:Backend{
    #[fusion(meta=choice_meta)]
    fn byte_choices(probability:FloatTensor<Self>,uniform:FloatTensor<Self>,rows:IntTensor<Self>)->IntTensor<Self>;
}

#[cube(launch,address_type="dynamic")]
fn choice_kernel<I:Int>(probability:&View<f32>,uniform:&View<f32>,rows:&View<I>,output:&mut View<i32>,
    #[define(I)] _types:ElemType){
    let draw=ABSOLUTE_POS as usize;
    if draw>=uniform.shape(0){terminate!();}
    let row=usize::cast_from(rows[draw*rows.stride(0)]);
    let u=f64::cast_from(uniform[draw*uniform.stride(0)]);
    let mut total=0.0f64;
    let mut selected=0i32;
    let mut supported=false;
    // Match the host sampler, not the circuit's FP32 categorical scan. Skip
    // nonpositive/NaN mass, add positive FP32 values in ascending FP64 order,
    // and retain the last positive coordinate if roundoff leaves no crossing.
    for byte in 0..probability.shape(1){
        let p=f64::cast_from(probability[row*probability.stride(0)+byte*probability.stride(1)]);
        if p>0.0f64{
            selected=i32::cast_from(byte);
            supported=true;
            total+=p;
            if u<total{break;}
        }
    }
    if !supported { selected=0i32-1i32; }
    let at=draw*output.stride(0);
    output[at]=selected;
}
impl ByteChoiceOps for CubeBackend{
    fn byte_choices(probability:CubeTensor,uniform:CubeTensor,rows:CubeTensor)->CubeTensor{
        let draws=uniform.shape()[0];
        let output=Self::int_empty(Shape::new([draws]),&probability.device,DType::I32.into());
        if draws>0{
            let client=probability.client.clone();let groups=draws.div_ceil(128);
            let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"byte choice dispatch exceeds device workgroup limits");
            let types=dtype_to_storage_type(rows.dtype);
            let address_type=crate::circuit_log_fused::circuit_address_type([&probability,&uniform,&rows,&output]);
            choice_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(128),address_type,
                probability.into_tensor_arg(),uniform.into_tensor_arg(),rows.into_tensor_arg(),output.clone().into_tensor_arg(),types);
        }
        output
    }
}

/// One exact host-compatible byte draw per indexed row. All probability
/// arithmetic remains in the caller; only compact choices need leave the device.
/// A negative choice denotes the same zero-legal-mass error as the host loop.
pub(crate) fn selected_byte_choices(probability:Tensor<2>,uniform:Tensor<1>,rows:Tensor<1,IntKind>)->Tensor<1,IntKind>{
    assert!(!probability.device().is_autodiff(),"byte draws must be detached");
    assert!(!uniform.device().is_autodiff(),"byte uniforms must be detached");
    assert_eq!(probability.dtype(),DType::F32);assert_eq!(uniform.dtype(),DType::F32);
    assert!(probability.dims()[1]>0&&probability.dims()[1]<=i32::MAX as usize);
    assert_eq!(uniform.dims(),rows.dims());
    #[cfg(any(test,feature="cpu-oracle"))]
    if probability.device()==burn::tensor::Device::ndarray(){
        let classes=probability.dims()[1];
        let probability=dre_core::profile::host_readback("cpu_byte_choice_probability",||probability.to_data().try_to_vec::<f32>().unwrap());
        let uniform=dre_core::profile::host_readback("cpu_byte_choice_uniform",||uniform.to_data().try_to_vec::<f32>().unwrap());
        let rows=dre_core::profile::host_readback("cpu_byte_choice_rows",||rows.to_data().try_to_vec_as::<i32>().unwrap());
        let choices:Vec<i32>=rows.into_iter().zip(uniform).map(|(row,u)|{
            let mut total=0.0f64;let mut selected=-1;
            for (byte,&p) in probability[row as usize*classes..(row as usize+1)*classes].iter().enumerate(){
                if p>0.0{selected=byte as i32;total+=p as f64;if (u as f64)<total{break;}}
            }
            selected
        }).collect();
        let draws=choices.len();
        return Tensor::from_data(burn::tensor::TensorData::new(choices,[draws]),
            (&burn::tensor::Device::ndarray(),DType::I32));
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as ByteChoiceOps>::byte_choices(
        probability.into_dispatch(),uniform.into_dispatch(),rows.into_dispatch()))
}

#[cfg(test)]
pub(crate) mod tests{
    fn reference_choice(probability:&[f32],uniform:f32)->i32{
        let mut total=0.0f64;let mut last=-1;
        for (byte,&p) in probability.iter().enumerate(){
            if p>0.0{
                last=byte as i32;total+=p as f64;
                if (uniform as f64)<total{return last;}
            }
        }
        last
    }

    fn byte_choice_admission_body(device:&burn::tensor::Device){
        use burn::backend::fusion::{Fusion,custom::OperationIr,inspect::FusionInspector};
        use burn::tensor::{StreamId,TensorData};
        let inspector=FusionInspector::install(StreamId::current());
        for classes in [32,33,64]{
            let mut probabilities=vec![0.0f32;7*classes];
            probabilities[classes]=0.5;
            probabilities[classes+1]=2.0f32.powi(-26);
            probabilities[classes+2]=0.5;
            probabilities[2*classes]=0.25;probabilities[2*classes+2]=0.75;
            probabilities[3*classes]=0.1;probabilities[3*classes+1]=0.2;
            probabilities[4*classes]=f32::NAN;probabilities[4*classes+1]=-1.0;
            probabilities[5*classes-1]=0.25;
            probabilities[5*classes]=f32::from_bits(1);probabilities[6*classes-1]=0.5;
            probabilities[6*classes]=0.5;probabilities[6*classes+classes/2]=0.5;
            let mut rows=Vec::new();let mut uniforms=Vec::new();
            for row in (0..7).rev(){
                for uniform in [-0.1f32,0.0,0.25,f32::from_bits(0.5f32.to_bits()-1),0.5,
                    f32::from_bits(0.5f32.to_bits()+1),0.75,f32::from_bits(1.0f32.to_bits()-1),
                    1.0,f32::NAN,f32::INFINITY]{
                    rows.push(row as i32);uniforms.push(uniform);
                }
            }
            let expected:Vec<_>=rows.iter().zip(&uniforms)
                .map(|(&row,&u)|reference_choice(&probabilities[row as usize*classes..(row as usize+1)*classes],u)).collect();
            // The mass after 0.5 is invisible to FP32 accumulation: using the
            // circuit sampler here would choose byte 2 instead of byte 1.
            assert_eq!(reference_choice(&probabilities[classes..2*classes],0.5),1);
            for strided in [false,true]{
                let probability=if strided{
                    let transposed:Vec<_>=(0..classes).flat_map(|byte|(0..7).map({
                        let probabilities=&probabilities;move |row|probabilities[row*classes+byte]
                    })).collect();
                    Tensor::from_data(TensorData::new(transposed,[classes,7]),device).transpose()
                }else{Tensor::from_data(TensorData::new(probabilities.clone(),[7,classes]),device)};
                assert!(probability.clone().try_into_primitive::<Fusion<CubeBackend>>().is_ok());
                let draws=uniforms.len();
                let uniforms=Tensor::from_data(TensorData::new(uniforms.clone(),[draws]),device);
                let rows=Tensor::from_data(TensorData::new(rows.clone(),[draws]),(device,if strided{DType::I64}else{DType::I32}));
                let actual=selected_byte_choices(probability,uniforms,rows);
                assert!(!actual.device().is_autodiff());
                assert_eq!(actual.dtype(),DType::I32);
                assert_eq!(actual.to_data().try_to_vec::<i32>().unwrap(),expected,"classes={classes}, strided={strided}");
                device.sync().unwrap();
                let executed=inspector.drain().into_iter().flat_map(|report|report.blocks)
                    .flat_map(|block|block.operations)
                    .any(|operation|matches!(operation,OperationIr::Custom(op) if op.id=="byte_choices"));
                assert!(executed,"byte choices must execute production Fusion custom IR");
            }
        }
    }

    #[test]
    fn byte_choices_fp64_boundaries_and_strides_cuda_admission_body_cpu(){
        byte_choice_admission_body(&burn::tensor::Device::cpu());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="CUDA GPU window required; DRE_TEST_GPU=1"]
    fn byte_choices_fp64_boundaries_and_strides_gpu(){
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        byte_choice_admission_body(&dre_core::gpu_device());
    }

    #[test]
    #[should_panic(expected="byte draws must be detached")]
    fn byte_choices_reject_attached_probabilities_cpu(){
        let device=burn::tensor::Device::ndarray().autodiff();
        selected_byte_choices(Tensor::ones([1,32],&device),Tensor::zeros([1],&device),
            Tensor::from_data(burn::tensor::TensorData::new(vec![0i32],[1]),&device));
    }

    use super::*;

    #[test]
    fn byte_address_width_separates_raw_values_from_offsets_and_large_strides_cpu(){
        use cubecl::ir::AddressType;
        use crate::circuit_log_fused::metadata_address_type;
        // B16/Q512/T768/C32: element offsets remain below 2^31. The failed
        // 2147483665 value was a raw source coordinate, not any of these offsets.
        let (fields,owners,tokens,classes)=(4usize,16*512,769usize,32usize);
        let packed=fields*owners*tokens;
        let partial=fields*owners*tokens.div_ceil(TOKENS_PER_PART)*classes;
        assert_eq!(packed,25_198_592);assert_eq!(partial,13_631_488);
        assert_eq!(metadata_address_type(&[fields,owners,tokens],&[owners*tokens,tokens,1],AddressType::U32),AddressType::U32);
        assert_eq!(metadata_address_type(&[fields,owners,13,classes],&[owners*13*classes,13*classes,classes,1],AddressType::U32),AddressType::U32);
        assert_eq!(metadata_address_type(&[(1usize<<31)+17],&[1],AddressType::U32),AddressType::U32);
        // Even a unit axis on a tiny allocation can carry wide metadata.
        assert_eq!(metadata_address_type(&[1,2,4],&[(1usize<<32)+17,4,1],AddressType::U32),AddressType::U64);
    }

    fn wide_meta(source:&TensorSpec)->TensorSpec{source.clone()}
    #[backend_extension(Cube,Autodiff,Fusion)]
    trait WideByteViewOps:Backend{
        #[fusion(meta=wide_meta)]
        fn wide_byte_view(source:FloatTensor<Self>)->FloatTensor<Self>;
    }
    impl WideByteViewOps for CubeBackend{
        fn wide_byte_view(mut source:CubeTensor)->CubeTensor{
            assert_eq!(source.shape()[0],1,"the large-stride fixture never accesses that unit axis");
            source.meta.strides_mut()[0]=(1usize<<32)+17;
            assert_eq!(crate::circuit_log_fused::circuit_address_type([&source]),cubecl::ir::AddressType::U64);
            source
        }
    }
    impl<B:Backend+WideByteViewOps,C:CheckpointStrategy> WideByteViewOps for Autodiff<B,C>{
        fn wide_byte_view(source:FloatTensor<Self>)->FloatTensor<Self>{
            Self::from_inner(B::wide_byte_view(Self::inner(source)))
        }
    }
    /// Called by the identical Cube CPU and opt-in CUDA admission bodies. This
    /// exercises actual U64 metadata on eight floats, not a multi-gigabyte allocation.
    pub(crate) fn large_stride_case(device:&burn::tensor::Device){
        use burn::tensor::TensorData;
        let source=Tensor::<3>::from_data(TensorData::new(vec![0.1f32,0.3,-0.2,0.0,0.0,0.0,0.0,0.0],[1,2,4]),device);
        let wide=Tensor::from_dispatch(<burn::backend::Dispatch as WideByteViewOps>::wide_byte_view(source.clone().into_dispatch()));
        let run=|source:Tensor<3>|{
            let query=Tensor::from_data(TensorData::new(vec![0.2f32,-0.3,0.7,0.0],[1,1,4]),device);
            let mass=Tensor::from_data(TensorData::new(vec![0.25f32,0.5],[1,1,2]),device);
            let weights=Tensor::from_data(TensorData::new(vec![-9.0f32,0.0,-9.0,-9.0],[1,1,4]),device);
            let outside=Tensor::from_data(TensorData::new(vec![0.0f32,0.0,0.0,1.0,0.0,1.0,1.0,1.0],[1,2,4]),device);
            let integer=|values:Vec<i64>,shape:[usize;2]|Tensor::<2,IntKind>::from_data(TensorData::new(values,shape),(device,DType::I64));
            let aliases=Tensor::<3,IntKind>::from_data(TensorData::new(vec![40i64,41,42,-1,-1,-1,-1,-1],[1,2,4]),device);
            contract(query,source,mass,weights,aliases,integer(vec![40,43],[1,2]),outside,integer(vec![0,0],[1,2]))
                .to_data().try_to_vec_as::<f32>().unwrap()
        };
        let expected=run(source);let actual=run(wide);
        assert_eq!(actual.len(),expected.len());
        for (actual,expected) in actual.into_iter().zip(expected){
            assert!((actual-expected).abs()<=5e-6*(1.0+expected.abs()),"wide-stride byte contraction {actual} != {expected}");
        }
    }

    fn canonical_contraction_case(device:&burn::tensor::Device) {
        use burn::tensor::TensorData;
        let (fields,owners,tokens,classes,canonical)=(4usize,2usize,4usize,3usize,6usize);
        let qv:Vec<f32>=(0..fields*owners*classes).map(|i|(i as f32%7.0-3.0)*0.2).collect();
        let sv:Vec<f32>=(0..tokens*classes).map(|i|(i as f32%5.0-2.0)*0.3).collect();
        let wv:Vec<f32>=(0..fields*owners*canonical).map(|i|if i%canonical==3 {f32::NEG_INFINITY}else{(i as f32%11.0-5.0)*0.25}).collect();
        let av=vec![40i64,41,-1,41,42,41,42,-1,43,-1,-1,-1];
        let ov:Vec<f32>=av.iter().map(|&a|if a<0 {1.0}else{0.0}).collect();
        let mass=vec![0.1f32,0.2,0.3,0.4].repeat(fields*owners);
        let output=contract(
            Tensor::from_data(TensorData::new(qv.clone(),[fields,owners,classes]),device),
            Tensor::from_data(TensorData::new(sv.clone(),[1,tokens,classes]),device),
            Tensor::from_data(TensorData::new(mass.clone(),[fields,owners,tokens]),device),
            Tensor::from_data(TensorData::new(wv.clone(),[fields,owners,canonical]),device),
            Tensor::from_data(TensorData::new(av.clone(),[1,tokens,classes]),device),
            Tensor::from_data(TensorData::new(vec![40i64,44,40,44],[owners,2]),device),
            Tensor::from_data(TensorData::new(ov.clone(),[1,tokens,classes]),device),
            Tensor::from_data(TensorData::new(vec![0i64,2,0,2],[owners,2]),(device,DType::I64)))
            .sum_dim(2).reshape([fields,owners,classes]).to_data().try_to_vec_as::<f32>().unwrap();
        for field in 0..fields {for owner in 0..owners {
            let qb=(field*owners+owner)*classes;let wb=(field*owners+owner)*canonical;
            let mut expected=[0.4f64,0.0,0.0];
            for token in 0..tokens-1 {
                let mut weighted=[0.0f64;3];
                for byte in 0..classes {
                    if ov[token*classes+byte]==0.0 {
                        let local=(av[token*classes+byte]-40) as usize;
                        weighted[byte]=(f64::from(qv[qb+byte]+sv[token*classes+byte])+f64::from(wv[wb+local])).exp();
                    }
                }
                let total=weighted.iter().sum::<f64>();
                for byte in 0..classes {expected[byte]+=f64::from(mass[(field*owners+owner)*tokens+token])*weighted[byte]/total;}
            }
            for byte in 0..classes {
                assert!((f64::from(output[qb+byte])-expected[byte]).abs()<3e-5,"canonical contraction field={field} owner={owner} byte={byte}");
            }
            assert!((output[qb..qb+classes].iter().sum::<f32>()-1.0).abs()<3e-5);
        }}
        // An empty raw range still has one positive NONE outcome. Its byte is
        // deterministic even when every nominal byte mask excludes it.
        let singleton=contract(Tensor::full([4,1,3],7.0,device),Tensor::full([1,1,3],-9.0,device),
            Tensor::full([4,1,1],0.75,device),Tensor::full([4,1,2],13.0,device),
            Tensor::full([1,1,3],-1,device),Tensor::from_data(TensorData::new(vec![10i64,10],[1,2]),device),
            Tensor::ones([1,1,3],device),Tensor::from_data(TensorData::new(vec![0i64,-1],[1,2]),(device,DType::I64)))
            .to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(singleton,vec![0.75,0.0,0.0].repeat(4));
    }

    #[test]
    fn canonical_byte_contraction_normalization_cube_cpu() {
        canonical_contraction_case(&burn::tensor::Device::cpu());
    }

    #[test]
    #[ignore="CUDA backend; requires DRE_TEST_GPU=1"]
    fn canonical_byte_contraction_normalization_gpu() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        canonical_contraction_case(&dre_core::gpu_device());
    }
}
