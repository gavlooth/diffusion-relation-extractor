//! Unary Unicode normalization and exact, collision-free GPU pair features.
//! String interning preserves equality (never hashes as identity); scalar trigram
//! sets use distinct integer IDs and sorted CSR rows. No pair strings cross CPU.
use std::collections::HashMap;
use burn::backend::{Backend,TensorMetadata,backend_extension,fusion::custom::TensorSpec,
    ops::FloatTensorOps,tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Device,Int,Shape,Tensor,TensorData};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use super::{LinkMention,MentionText,LINK_HOST_FEATURES};
use crate::circuit_log_fused::circuit_address_type;

const WIDTH:usize=9;
#[derive(Debug,Clone)]
pub(super) struct PreparedText {metadata:Tensor<2,Int>,grams:Tensor<1,Int>}
impl PreparedText {
    pub(super) fn new<'a>(mentions:impl ExactSizeIterator<Item=&'a LinkMention>,device:&Device)->Self {
        fn intern(ids:&mut HashMap<String,i32>,text:&str)->i32 {
            if let Some(&id)=ids.get(text){return id;}
            let id=i32::try_from(ids.len()).expect("lexical IDs fit i32");
            ids.insert(text.to_owned(),id);id
        }
        let mut strings=HashMap::new();let mut gram_ids=HashMap::new();
        let count=mentions.len();let mut metadata=Vec::with_capacity(count*WIDTH);let mut grams=Vec::new();
        for mention in mentions {
            let text=MentionText::new(&mention.text);
            let exact=intern(&mut strings,&mention.text);let folded=intern(&mut strings,&text.folded);
            let short=text.short_form.as_deref().map_or(-1,|s|intern(&mut strings,s));
            let (all,capitalized)=text.initials.as_ref().map_or((-2,-2),|(all,capitalized)|
                (intern(&mut strings,all),if capitalized.chars().count()>=2{intern(&mut strings,capitalized)}else{-2}));
            let first=grams.len();
            for gram in text.grams {
                let next=i32::try_from(gram_ids.len()).expect("trigram IDs fit i32");
                grams.push(*gram_ids.entry(gram).or_insert(next));
            }
            grams[first..].sort_unstable();
            let index=|value|i32::try_from(value).expect("lexical metadata fits i32");
            metadata.extend([exact,folded,short,all,capitalized,index(mention.token_start),index(mention.token_end),index(first),index(grams.len())]);
        }
        let length=grams.len();
        Self {metadata:Tensor::from_data(TensorData::new(metadata,[count,WIDTH]),device),
            grams:Tensor::from_data(TensorData::new(grams,[length]),device)}
    }
    pub(super) fn features(&self,left:Tensor<1,Int>,right:Tensor<1,Int>)->Tensor<2> {
        let n=left.dims()[0];assert_eq!(right.dims(),[n]);
        let int=|tensor:Tensor<1,Int>|tensor.inner().cast(IntDType::I32).into_dispatch();
        Tensor::from_dispatch(<burn::backend::Dispatch as LinkTextOps>::link_text(
            self.metadata.clone().inner().cast(IntDType::I32).into_dispatch(),
            int(self.grams.clone()),int(left),int(right)))
    }
}
fn feature_meta(_metadata:&TensorSpec,_grams:&TensorSpec,left:&TensorSpec,_right:&TensorSpec)->TensorSpec {
    TensorSpec::new(Shape::new([left.shape[0],LINK_HOST_FEATURES]),DType::F32)
}
#[backend_extension(Cube,NdArray: cfg(any(test,feature="cpu-oracle")),Fusion)]
trait LinkTextOps:Backend {
    #[fusion(meta=feature_meta)]
    fn link_text(metadata:IntTensor<Self>,grams:IntTensor<Self>,left:IntTensor<Self>,right:IntTensor<Self>)->FloatTensor<Self>;
}
#[cube(launch,address_type="dynamic")]
fn lexical_kernel(metadata:&View<i32>,grams:&View<i32>,left:&View<i32>,right:&View<i32>,output:&mut View<f32>) {
    let pair=ABSOLUTE_POS as usize;if pair>=left.shape(0){terminate!();}
    let a=usize::cast_from(left[pair*left.stride(0)]);let b=usize::cast_from(right[pair*right.stride(0)]);
    let ma=a*metadata.stride(0);let mb=b*metadata.stride(0);let s=metadata.stride(1);
    let exact=metadata[ma]==metadata[mb];let folded=metadata[ma+s]==metadata[mb+s];
    let short_a=metadata[ma+2*s];let short_b=metadata[mb+2*s];
    let acronym=short_a==metadata[mb+3*s]||short_a==metadata[mb+4*s]
        ||short_b==metadata[ma+3*s]||short_b==metadata[ma+4*s];
    let first_a=usize::cast_from(metadata[ma+7*s]);let end_a=usize::cast_from(metadata[ma+8*s]);
    let first_b=usize::cast_from(metadata[mb+7*s]);let end_b=usize::cast_from(metadata[mb+8*s]);
    let mut i=first_a;let mut j=first_b;let mut shared=0usize;
    while i<end_a&&j<end_b {
        let ga=grams[i*grams.stride(0)];let gb=grams[j*grams.stride(0)];
        if ga<gb{i+=1;}else if ga>gb{j+=1;}else{shared+=1;i+=1;j+=1;}
    }
    let total=end_a-first_a+end_b-first_b;
    let mut jaccard=0.0f32;
    if total==0{jaccard=f32::cast_from(folded);}else{jaccard=f32::cast_from(shared)/f32::cast_from(total-shared);}
    let mut start=metadata[ma+5*s];if metadata[mb+5*s]>start{start=metadata[mb+5*s];}
    let mut end=metadata[ma+6*s];if metadata[mb+6*s]<end{end=metadata[mb+6*s];}
    let mut gap=0usize;if start>end{gap=usize::cast_from(start-end);}let mut bucket=gap;
    if gap>4 {
        let mut bits=0usize;let mut remaining=gap;
        while remaining>0{bits+=1;remaining/=2;}
        bucket=bits+2;if bucket>13{bucket=13;}
    }
    let base=pair*output.stride(0);let os=output.stride(1);
    output[base]=f32::cast_from(exact);output[base+os]=f32::cast_from(folded);
    output[base+2*os]=jaccard;output[base+3*os]=f32::cast_from(acronym);
    for k in 0..14usize{output[base+(4+k)*os]=f32::cast_from(k==bucket);}
}
impl LinkTextOps for CubeBackend {
    fn link_text(metadata:CubeTensor,grams:CubeTensor,left:CubeTensor,right:CubeTensor)->CubeTensor {
        let n=left.shape()[0];let output=Self::float_empty(Shape::new([n,LINK_HOST_FEATURES]),&metadata.device,burn::tensor::FloatDType::F32);
        if n>0 {
            let client=metadata.client.clone();let groups=n.div_ceil(128);
            let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"lexical features exceed device workgroup limits");
            lexical_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(128),
                circuit_address_type([&metadata,&grams,&left,&right,&output]),metadata.into_tensor_arg(),grams.into_tensor_arg(),
                left.into_tensor_arg(),right.into_tensor_arg(),output.clone().into_tensor_arg());
        }
        output
    }
}

// The existing NdArray test/inspection backend remains a scalar math oracle;
// production CUDA/Vulkan dispatch always uses the kernel above.
#[cfg(any(test,feature="cpu-oracle"))]
impl LinkTextOps for burn::backend::NdArray {
    fn link_text(metadata:IntTensor<Self>,grams:IntTensor<Self>,left:IntTensor<Self>,right:IntTensor<Self>)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let NdArrayTensor::I32(metadata)=metadata else{panic!("I32 lexical metadata");};
        let NdArrayTensor::I32(grams)=grams else{panic!("I32 lexical grams");};
        let NdArrayTensor::I32(left)=left else{panic!("I32 lexical left");};
        let NdArrayTensor::I32(right)=right else{panic!("I32 lexical right");};
        let metadata=metadata.view();let grams=grams.view();let left=left.view();let right=right.view();
        let n=left.len();let mut output=vec![0.0;n*LINK_HOST_FEATURES];
        for pair in 0..n {
            let a=left[[pair]] as usize;let b=right[[pair]] as usize;let value=|row,col|metadata[[row,col]];
            let features=&mut output[pair*LINK_HOST_FEATURES..(pair+1)*LINK_HOST_FEATURES];
            features[0]=f32::from(u8::from(value(a,0)==value(b,0)));
            features[1]=f32::from(u8::from(value(a,1)==value(b,1)));
            let (mut i,end_a,mut j,end_b)=(value(a,7) as usize,value(a,8) as usize,value(b,7) as usize,value(b,8) as usize);
            let total=end_a-i+end_b-j;let mut shared=0;
            while i<end_a&&j<end_b{match grams[[i]].cmp(&grams[[j]]){std::cmp::Ordering::Less=>i+=1,std::cmp::Ordering::Greater=>j+=1,
                std::cmp::Ordering::Equal=>{shared+=1;i+=1;j+=1;}}}
            features[2]=if total==0{features[1]}else{shared as f32/(total-shared) as f32};
            features[3]=f32::from(u8::from(value(a,2)==value(b,3)||value(a,2)==value(b,4)||value(b,2)==value(a,3)||value(b,2)==value(a,4)));
            let gap=value(a,5).max(value(b,5)).saturating_sub(value(a,6).min(value(b,6))).max(0) as usize;
            features[4+crate::plan::distance_bucket(gap)]=1.0;
        }
        Self::float_from_data(TensorData::new(output,[n,LINK_HOST_FEATURES]),&burn::backend::ndarray::NdArrayDevice::Cpu)
    }
}

#[cfg(any(test,feature="cpu-oracle"))]
pub(super) fn oracle(a:&LinkMention,b:&LinkMention)->[f32;LINK_HOST_FEATURES] {
    super::pair_host_features(a,b,&MentionText::new(&a.text),&MentionText::new(&b.text))
}
