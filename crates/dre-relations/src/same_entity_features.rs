//! Unary Unicode normalization and exact, collision-free GPU pair features.
//! String interning keeps exact equality. Sorted CSR rows store distinct IDs for the
//! trigram, word, and character sets. The device reads unary metadata for each pair.
use std::collections::HashMap;
use burn::backend::{Backend,TensorMetadata,backend_extension,fusion::custom::TensorSpec,
    ops::FloatTensorOps,tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::prelude::{Device,Int,Shape,Tensor,TensorData};
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use super::{LinkMention,MentionText,LINK_HOST_FEATURES,TOKEN_OVERLAP,BYTE_OVERLAP,SAME_TOKEN,
    COMPACT_MATCH,WORD_OVERLAP,CHARACTER_OVERLAP};
use crate::cube_address::circuit_address_type;
use crate::plan::DISTANCE_BUCKETS;

const WIDTH:usize=14;
const TOKEN_FIRST:usize=5;
const TOKEN_END:usize=6;
const BYTE_FIRST:usize=7;
const BYTE_END:usize=8;
const COMPACT:usize=9;
const GRAMS:usize=10;
const WORDS:usize=11;
const CHARACTERS:usize=12;
const SET_END:usize=13;

#[derive(Debug,Clone)]
pub(super) struct PreparedText {metadata:Tensor<2,Int>,items:Tensor<1,Int>}
impl PreparedText {
    pub(super) fn new<'a>(mentions:impl ExactSizeIterator<Item=&'a LinkMention>,device:&Device)->Self {
        fn intern(ids:&mut HashMap<String,i32>,text:&str)->i32 {
            if let Some(&id)=ids.get(text){return id;}
            let id=i32::try_from(ids.len()).expect("lexical IDs fit i32");
            ids.insert(text.to_owned(),id);id
        }
        fn append<T:Eq+std::hash::Hash>(ids:&mut HashMap<T,i32>,items:&mut Vec<i32>,values:Vec<T>){
            let first=items.len();
            for value in values {
                let next=i32::try_from(ids.len()).expect("lexical set IDs fit i32");
                items.push(*ids.entry(value).or_insert(next));
            }
            items[first..].sort_unstable();
        }
        let mut strings=HashMap::new();let mut gram_ids=HashMap::new();
        let count=mentions.len();let mut metadata=Vec::with_capacity(count*WIDTH);let mut items=Vec::new();
        for mention in mentions {
            let text=MentionText::new(&mention.text);
            let exact=intern(&mut strings,&mention.text);let folded=intern(&mut strings,&text.folded);
            let short=text.short_form.as_deref().map_or(-1,|s|intern(&mut strings,s));
            let (all,capitalized)=text.initials.as_ref().map_or((-2,-2),|(all,capitalized)|
                (intern(&mut strings,all),if capitalized.chars().count()>=2{intern(&mut strings,capitalized)}else{-2}));
            let compact=if text.compact.is_empty(){-1}else{intern(&mut strings,&text.compact)};
            let first_gram=items.len();
            append(&mut gram_ids,&mut items,text.grams);
            let first_word=items.len();
            append(&mut strings,&mut items,text.words);
            let first_character=items.len();
            items.extend(text.characters.into_iter().map(|character|character as i32));
            let index=|value|i32::try_from(value).expect("lexical metadata fits i32");
            metadata.extend([exact,folded,short,all,capitalized,index(mention.token_start),index(mention.token_end),
                index(mention.byte_start),index(mention.byte_end),compact,index(first_gram),index(first_word),
                index(first_character),index(items.len())]);
        }
        let length=items.len();
        Self {metadata:Tensor::from_data(TensorData::new(metadata,[count,WIDTH]),device),
            items:Tensor::from_data(TensorData::new(items,[length]),device)}
    }
    pub(super) fn features(&self,left:Tensor<1,Int>,right:Tensor<1,Int>)->Tensor<2> {
        let n=left.dims()[0];assert_eq!(right.dims(),[n]);
        let int=|tensor:Tensor<1,Int>|tensor.inner().cast(IntDType::I32).into_dispatch();
        Tensor::from_dispatch(<burn::backend::Dispatch as LinkTextOps>::link_text(
            self.metadata.clone().inner().cast(IntDType::I32).into_dispatch(),
            int(self.items.clone()),int(left),int(right)))
    }
}
fn feature_meta(_metadata:&TensorSpec,_items:&TensorSpec,left:&TensorSpec,_right:&TensorSpec)->TensorSpec {
    TensorSpec::new(Shape::new([left.shape[0],LINK_HOST_FEATURES]),DType::F32)
}
#[backend_extension(Cube,NdArray: cfg(any(test,feature="cpu-oracle")),Fusion)]
trait LinkTextOps:Backend {
    #[fusion(meta=feature_meta)]
    fn link_text(metadata:IntTensor<Self>,items:IntTensor<Self>,left:IntTensor<Self>,right:IntTensor<Self>)->FloatTensor<Self>;
}

#[cube]
fn set_jaccard(items:&View<i32>,first_a:usize,end_a:usize,first_b:usize,end_b:usize,empty:f32)->f32{
    let mut i=first_a;let mut j=first_b;let mut shared=0usize;
    while i<end_a&&j<end_b {
        let a=items[i*items.stride(0)];let b=items[j*items.stride(0)];
        if a<b{i+=1;}else if a>b{j+=1;}else{shared+=1;i+=1;j+=1;}
    }
    let total=end_a-first_a+end_b-first_b;
    if total==0{empty}else{f32::cast_from(shared)/f32::cast_from(total-shared)}
}

#[cube]
fn interval_iou(a_start:i32,a_end:i32,b_start:i32,b_end:i32)->f32{
    let start=if a_start>b_start{a_start}else{b_start};
    let end=if a_end<b_end{a_end}else{b_end};
    if start>=end {0.0f32}else{
        let first=if a_start<b_start{a_start}else{b_start};
        let last=if a_end>b_end{a_end}else{b_end};
        f32::cast_from(end-start)/f32::cast_from(last-first)
    }
}

#[cube(launch,address_type="dynamic")]
fn lexical_kernel(metadata:&View<i32>,items:&View<i32>,left:&View<i32>,right:&View<i32>,output:&mut View<f32>) {
    let pair=ABSOLUTE_POS as usize;if pair>=left.shape(0){terminate!();}
    let a=usize::cast_from(left[pair*left.stride(0)]);let b=usize::cast_from(right[pair*right.stride(0)]);
    let ma=a*metadata.stride(0);let mb=b*metadata.stride(0);let s=metadata.stride(1);
    let exact=metadata[ma]==metadata[mb];let folded=metadata[ma+s]==metadata[mb+s];
    let short_a=metadata[ma+2*s];let short_b=metadata[mb+2*s];
    let acronym=short_a==metadata[mb+3*s]||short_a==metadata[mb+4*s]
        ||short_b==metadata[ma+3*s]||short_b==metadata[ma+4*s];
    let ta=metadata[ma+TOKEN_FIRST*s];let tb=metadata[mb+TOKEN_FIRST*s];
    let ea=metadata[ma+TOKEN_END*s];let eb=metadata[mb+TOKEN_END*s];
    let start=if ta>tb{ta}else{tb};let end=if ea<eb{ea}else{eb};
    let mut gap=0usize;if start>end{gap=usize::cast_from(start-end);}let mut bucket=gap;
    if gap>4 {
        let mut bits=0usize;let mut remaining=gap;
        while remaining>0{bits+=1;remaining/=2;}
        bucket=bits+2;if bucket>=DISTANCE_BUCKETS{bucket=DISTANCE_BUCKETS-1;}
    }
    let ga=usize::cast_from(metadata[ma+GRAMS*s]);let gb=usize::cast_from(metadata[mb+GRAMS*s]);
    let wa=usize::cast_from(metadata[ma+WORDS*s]);let wb=usize::cast_from(metadata[mb+WORDS*s]);
    let ca=usize::cast_from(metadata[ma+CHARACTERS*s]);let cb=usize::cast_from(metadata[mb+CHARACTERS*s]);
    let enda=usize::cast_from(metadata[ma+SET_END*s]);let endb=usize::cast_from(metadata[mb+SET_END*s]);
    let compact_a=metadata[ma+COMPACT*s];let compact_b=metadata[mb+COMPACT*s];
    let base=pair*output.stride(0);let os=output.stride(1);
    output[base]=f32::cast_from(exact);output[base+os]=f32::cast_from(folded);
    output[base+2*os]=set_jaccard(items,ga,wa,gb,wb,f32::cast_from(folded));
    output[base+3*os]=f32::cast_from(acronym);
    for k in 0..DISTANCE_BUCKETS{output[base+(4+k)*os]=f32::cast_from(k==bucket);}
    output[base+TOKEN_OVERLAP*os]=interval_iou(ta,ea,tb,eb);
    output[base+BYTE_OVERLAP*os]=interval_iou(metadata[ma+BYTE_FIRST*s],metadata[ma+BYTE_END*s],
        metadata[mb+BYTE_FIRST*s],metadata[mb+BYTE_END*s]);
    output[base+SAME_TOKEN*os]=f32::cast_from(ta==tb&&ea==eb&&ea-ta==1);
    output[base+COMPACT_MATCH*os]=f32::cast_from(compact_a>=0&&compact_a==compact_b);
    output[base+WORD_OVERLAP*os]=set_jaccard(items,wa,ca,wb,cb,0.0f32);
    output[base+CHARACTER_OVERLAP*os]=set_jaccard(items,ca,enda,cb,endb,0.0f32);
}
impl LinkTextOps for CubeBackend {
    fn link_text(metadata:CubeTensor,items:CubeTensor,left:CubeTensor,right:CubeTensor)->CubeTensor {
        let n=left.shape()[0];let output=Self::float_empty(Shape::new([n,LINK_HOST_FEATURES]),&metadata.device,burn::tensor::FloatDType::F32);
        if n>0 {
            let client=metadata.client.clone();let groups=n.div_ceil(128);
            let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
            let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
            assert!(y<=max_y as usize,"lexical features exceed device workgroup limits");
            lexical_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),CubeDim::new_1d(128),
                circuit_address_type([&metadata,&items,&left,&right,&output]),metadata.into_tensor_arg(),items.into_tensor_arg(),
                left.into_tensor_arg(),right.into_tensor_arg(),output.clone().into_tensor_arg());
        }
        output
    }
}

// The existing NdArray test/inspection backend remains a scalar math oracle;
// production CUDA/Vulkan dispatch always uses the kernel above.
#[cfg(any(test,feature="cpu-oracle"))]
impl LinkTextOps for burn::backend::NdArray {
    fn link_text(metadata:IntTensor<Self>,items:IntTensor<Self>,left:IntTensor<Self>,right:IntTensor<Self>)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let NdArrayTensor::I32(metadata)=metadata else{panic!("I32 lexical metadata");};
        let NdArrayTensor::I32(items)=items else{panic!("I32 lexical metadata sets");};
        let NdArrayTensor::I32(left)=left else{panic!("I32 lexical left");};
        let NdArrayTensor::I32(right)=right else{panic!("I32 lexical right");};
        let metadata=metadata.view();let items=items.view();let left=left.view();let right=right.view();
        let n=left.len();let mut output=vec![0.0;n*LINK_HOST_FEATURES];
        for pair in 0..n {
            let a=left[[pair]] as usize;let b=right[[pair]] as usize;let value=|row,col|metadata[[row,col]];
            let features=&mut output[pair*LINK_HOST_FEATURES..(pair+1)*LINK_HOST_FEATURES];
            let flag=|yes|f32::from(u8::from(yes));
            let jaccard=|first,end,empty| {
                let (mut i,end_a,mut j,end_b)=(value(a,first) as usize,value(a,end) as usize,
                    value(b,first) as usize,value(b,end) as usize);
                let total=end_a-i+end_b-j;let mut shared=0;
                while i<end_a&&j<end_b {
                    match items[[i]].cmp(&items[[j]]) {
                        std::cmp::Ordering::Less=>i+=1,
                        std::cmp::Ordering::Greater=>j+=1,
                        std::cmp::Ordering::Equal=>{shared+=1;i+=1;j+=1;}
                    }
                }
                if total==0{empty}else{shared as f32/(total-shared) as f32}
            };
            let span=|row,first,end|(value(row,first) as usize,value(row,end) as usize);
            let ta=span(a,TOKEN_FIRST,TOKEN_END);let tb=span(b,TOKEN_FIRST,TOKEN_END);
            let ba=span(a,BYTE_FIRST,BYTE_END);let bb=span(b,BYTE_FIRST,BYTE_END);
            features[0]=flag(value(a,0)==value(b,0));
            features[1]=flag(value(a,1)==value(b,1));
            features[2]=jaccard(GRAMS,WORDS,features[1]);
            features[3]=flag(value(a,2)==value(b,3)||value(a,2)==value(b,4)||value(b,2)==value(a,3)||value(b,2)==value(a,4));
            let gap=ta.0.max(tb.0).saturating_sub(ta.1.min(tb.1));
            features[4+crate::plan::distance_bucket(gap)]=1.0;
            features[TOKEN_OVERLAP]=super::interval_iou(ta,tb);
            features[BYTE_OVERLAP]=super::interval_iou(ba,bb);
            features[SAME_TOKEN]=flag(ta==tb&&ta.1-ta.0==1);
            features[COMPACT_MATCH]=flag(value(a,COMPACT)>=0&&value(a,COMPACT)==value(b,COMPACT));
            features[WORD_OVERLAP]=jaccard(WORDS,CHARACTERS,0.0);
            features[CHARACTER_OVERLAP]=jaccard(CHARACTERS,SET_END,0.0);
        }
        Self::float_from_data(TensorData::new(output,[n,LINK_HOST_FEATURES]),&burn::backend::ndarray::NdArrayDevice::Cpu)
    }
}

#[cfg(any(test,feature="cpu-oracle"))]
pub(super) fn oracle(a:&LinkMention,b:&LinkMention)->[f32;LINK_HOST_FEATURES] {
    super::pair_host_features(a,b,&MentionText::new(&a.text),&MentionText::new(&b.text))
}
