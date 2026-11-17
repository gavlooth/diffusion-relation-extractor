//! Nonnegative intrinsic-PC statistics, kept in logarithms through reduction.
//!
//! These are independent channels of the canonical probability graph, not the
//! positive and negative parts of a signed gradient. `-inf` is an exact zero.
use burn::prelude::{Device,Int,Shape,Tensor};
use crate::circuit_log::LogValue;

#[derive(Debug,Clone)]
pub struct LogCircuitFlows {
    pub initial_positive:Tensor<1>,
    pub initial_negative:Tensor<1>,
    pub transition_positive:Tensor<2>,
    pub transition_negative:Tensor<2>,
}
impl LogCircuitFlows {
    pub fn zero(device:&Device,states:usize)->Self {
        Self {initial_positive:Tensor::full([states],f32::NEG_INFINITY,device),
            initial_negative:Tensor::full([states],f32::NEG_INFINITY,device),
            transition_positive:Tensor::full([states,states],f32::NEG_INFINITY,device),
            transition_negative:Tensor::full([states,states],f32::NEG_INFINITY,device)}
    }
    pub fn add(self,other:Self)->Self {
        Self {initial_positive:logadd(self.initial_positive,other.initial_positive),
            initial_negative:logadd(self.initial_negative,other.initial_negative),
            transition_positive:logadd(self.transition_positive,other.transition_positive),
            transition_negative:logadd(self.transition_negative,other.transition_negative)}
    }
    pub fn scaled(self,coefficient:f64)->Self {
        assert!(coefficient.is_finite()&&coefficient>=0.0,"flow coefficient is finite and nonnegative");
        if coefficient==0.0 {return Self::zero(&self.initial_positive.device(),self.initial_positive.dims()[0]);}
        let scale=coefficient.ln();
        Self {initial_positive:self.initial_positive+scale,initial_negative:self.initial_negative+scale,
            transition_positive:self.transition_positive+scale,transition_negative:self.transition_negative+scale}
    }
    /// Negating a likelihood reward exchanges channels, without cancellation.
    pub fn reversed(self)->Self {
        Self {initial_positive:self.initial_negative,initial_negative:self.initial_positive,
            transition_positive:self.transition_negative,transition_negative:self.transition_positive}
    }
}
pub(crate) fn logadd<const D:usize>(a:Tensor<D>,b:Tensor<D>)->Tensor<D> {
    let maximum=a.clone().max_pair(b.clone());
    let absent=maximum.clone().equal_elem(f32::NEG_INFINITY);
    let maximum=maximum.mask_fill(absent.clone(),0.0);
    (((a-maximum.clone()).exp()+(b-maximum.clone()).exp()).log()+maximum).mask_fill(absent,f32::NEG_INFINITY)
}
pub(crate) fn logsum<const D:usize>(value:Tensor<D>,axis:usize)->Tensor<D> {
    LogValue::from_tensor(value).logsumexp(axis).value()
}

use burn::backend::{Backend,backend_extension,TensorMetadata,ops::{FloatTensorOps,IntTensorOps},
    tensor::{FloatTensor,IntTensor},fusion::custom::TensorSpec,wgpu::{CubeBackend,CubeTensor}};
use burn::cubecl::prelude::*;
use burn::tensor::{DType,IntDType};
use cubecl::frontend::Tensor as View;
use crate::circuit_log::scalar::{LogPair,add_pair};
use crate::circuit_log_fused::circuit_address_type;

fn scatter_meta(values:&TensorSpec,_group:&TensorSpec,count:&usize)->TensorSpec {
    TensorSpec::new(Shape::new([*count,values.shape[1]]),DType::F32)
}
fn groups_meta(owner:&TensorSpec,count:&usize)->(TensorSpec,TensorSpec) {
    (TensorSpec::new(Shape::new([*count]),DType::I32),
        TensorSpec::new(owner.shape.clone(),DType::I32))
}
fn reverse_meta(message:&TensorSpec,_emission:&TensorSpec,_owner:&TensorSpec,_heads:&TensorSpec,_next:&TensorSpec,
    transition:&TensorSpec,_transition_low:&TensorSpec,_normalizer:&TensorSpec,_normalizer_low:&TensorSpec,
    _output:&TensorSpec,_adjoint:&TensorSpec)->(TensorSpec,TensorSpec) {
    (TensorSpec::new(Shape::new([message.shape[0],message.shape[1],message.shape[2]]),DType::F32),transition.clone())
}
fn cavity_meta(values:&TensorSpec,_owners:&TensorSpec,_groups:&TensorSpec,slots:&TensorSpec,_documents:&usize)->TensorSpec {
    TensorSpec::new(Shape::new([slots.shape[0],values.shape[1]]),DType::F32)
}
#[backend_extension(Cube,Fusion)]
trait LogFlowOps:Backend {
    #[fusion(meta=groups_meta)]
    fn logflow_groups(owner:IntTensor<Self>,count:usize)->(IntTensor<Self>,IntTensor<Self>);
    #[fusion(meta=scatter_meta)]
    fn logflow_scatter(values:FloatTensor<Self>,group:IntTensor<Self>,count:usize)->FloatTensor<Self>;
    #[fusion(meta=reverse_meta)]
    fn logflow_reverse(message:FloatTensor<Self>,emission:FloatTensor<Self>,owner:IntTensor<Self>,heads:IntTensor<Self>,next:IntTensor<Self>,
        transition:FloatTensor<Self>,transition_low:FloatTensor<Self>,normalizer:FloatTensor<Self>,normalizer_low:FloatTensor<Self>,
        output:FloatTensor<Self>,adjoint:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>);
    #[fusion(meta=cavity_meta)]
    fn logflow_cavity(values:FloatTensor<Self>,owners:IntTensor<Self>,groups:IntTensor<Self>,slots:IntTensor<Self>,documents:usize)->FloatTensor<Self>;
}
#[cube]
fn log_add_scalar(a:f32,b:f32)->f32 {
    let mut result=a;
    if a==f32::NEG_INFINITY {result=b;}
    else if b!=f32::NEG_INFINITY {
        let maximum=f32::max(a,b);
        result=maximum+f32::ln(f32::exp(a-maximum)+f32::exp(b-maximum));
    }
    result
}
#[cube(launch,address_type="dynamic")]
fn group_kernel(groups:&View<i32>,heads:&mut View<i32>,next:&mut View<i32>) {
    let group=ABSOLUTE_POS as usize;
    if group<heads.shape(0) {
        let head_at=group*heads.stride(0);let next_stride=next.stride(0);
        let mut previous=i32::cast_from(-1i32);heads[head_at]=-1;
        for row in 0..groups.shape(0) {
            if groups[row*groups.stride(0)]==i32::cast_from(group) {
                if previous<0 {heads[head_at]=i32::cast_from(row);}else{next[usize::cast_from(previous)*next_stride]=i32::cast_from(row);}
                next[row*next_stride]=-1;previous=i32::cast_from(row);
            }
        }
    }
}
#[cube(launch,address_type="dynamic")]
fn scatter_kernel(values:&View<f32>,heads:&View<i32>,next:&View<i32>,out:&mut View<f32>) {
    let linear=ABSOLUTE_POS as usize;
    if linear<out.shape(0)*out.shape(1) {
        let width=out.shape(1);let group=linear/width;let column=linear%width;
        let mut row=heads[group*heads.stride(0)];let mut total=f32::cast_from(f32::NEG_INFINITY);
        while row>=0 {let r=usize::cast_from(row);total=log_add_scalar(total,values[r*values.stride(0)+column*values.stride(1)]);row=next[r*next.stride(0)];}
        let at=group*out.stride(0)+column*out.stride(1);out[at]=total;
    }
}
#[cube]
fn read_pair(value:&View<f32>,row:usize,choice:usize,state:usize)->LogPair {
    let at=row*value.stride(0)+choice*value.stride(1)+state*value.stride(2);
    LogPair {high:value[at],low:value[at+value.stride(3)]}
}
#[cube(launch,address_type="dynamic")]
fn cavity_kernel(values:&View<f32>,owners:&View<i32>,heads:&View<i32>,next:&View<i32>,slots:&View<i32>,out:&mut View<f32>) {
    let linear=ABSOLUTE_POS as usize;
    if linear<out.shape(0)*out.shape(1) {
        let width=out.shape(1);let slot=linear/width;let column=linear%width;
        let document=usize::cast_from(slots[slot*slots.stride(0)]);
        let mut row=heads[document*heads.stride(0)];let mut total=f32::cast_from(f32::NEG_INFINITY);
        while row>=0 {
            let r=usize::cast_from(row);
            if owners[r*owners.stride(0)]!=i32::cast_from(slot) {
                total=log_add_scalar(total,values[r*values.stride(0)+column*values.stride(1)]);
            }
            row=next[r*next.stride(0)];
        }
        let at=slot*out.stride(0)+column*out.stride(1);out[at]=total;
    }
}
#[cube]
fn expected(message:&View<f32>,emission:&View<f32>,transition:&View<f32>,transition_low:&View<f32>,
    normalizer:&View<f32>,normalizer_low:&View<f32>,output:&View<f32>,adjoint:&View<f32>,
    row:usize,choice:usize,owner:usize,source:usize,target:usize)->f32 {
    let out=read_pair(output,row,choice,source);
    let mut result=f32::cast_from(f32::NEG_INFINITY);
    let adj=adjoint[row*adjoint.stride(0)+choice*adjoint.stride(1)+source*adjoint.stride(2)];
    if out.high!=f32::NEG_INFINITY&&adj!=f32::NEG_INFINITY {
        let at=owner*transition.stride(0)+source*transition.stride(1)+target*transition.stride(2);
        let lo=owner*transition_low.stride(0)+source*transition_low.stride(1)+target*transition_low.stride(2);
        let norm=owner*normalizer.stride(0)+source*normalizer.stride(1);
        let norm_lo=owner*normalizer_low.stride(0)+source*normalizer_low.stride(1);
        let pair=add_pair(read_pair(message,row,choice,target),read_pair(emission,row,choice,target));
        let pair=add_pair(pair,LogPair {high:transition[at],low:transition_low[lo]});
        let pair=add_pair(pair,LogPair {high:-normalizer[norm],low:-normalizer_low[norm_lo]});
        let pair=add_pair(pair,LogPair {high:-out.high,low:-out.low});
        result=pair.high+pair.low+adj;
    }
    result
}
#[cube(launch,address_type="dynamic")]
fn input_kernel(message:&View<f32>,emission:&View<f32>,owners:&View<i32>,transition:&View<f32>,transition_low:&View<f32>,
    normalizer:&View<f32>,normalizer_low:&View<f32>,output:&View<f32>,adjoint:&View<f32>,input:&mut View<f32>) {
    let linear=ABSOLUTE_POS as usize;
    if linear<input.shape(0)*input.shape(1)*input.shape(2) {
        let states=input.shape(2);let choices=input.shape(1);let target=linear%states;
        let choice=(linear/states)%choices;let row=linear/(states*choices);
        let owner=usize::cast_from(owners[row*owners.stride(0)]);let mut total=f32::cast_from(f32::NEG_INFINITY);
        for source in 0..states {total=log_add_scalar(total,expected(message,emission,transition,transition_low,normalizer,normalizer_low,output,adjoint,row,choice,owner,source,target));}
        let at=row*input.stride(0)+choice*input.stride(1)+target*input.stride(2);input[at]=total;
    }
}
#[cube(launch,address_type="dynamic")]
fn edge_kernel(message:&View<f32>,emission:&View<f32>,heads:&View<i32>,next:&View<i32>,transition:&View<f32>,transition_low:&View<f32>,
    normalizer:&View<f32>,normalizer_low:&View<f32>,output:&View<f32>,adjoint:&View<f32>,counts:&mut View<f32>) {
    let linear=ABSOLUTE_POS as usize;
    if linear<counts.shape(0)*counts.shape(1)*counts.shape(2) {
        let states=counts.shape(2);let target=linear%states;let source=(linear/states)%states;let owner=linear/(states*states);
        let mut total=f32::cast_from(f32::NEG_INFINITY);let mut row=heads[owner*heads.stride(0)];
        while row>=0 {
            let r=usize::cast_from(row);
            for choice in 0..message.shape(1) {total=log_add_scalar(total,expected(message,emission,transition,transition_low,normalizer,normalizer_low,output,adjoint,r,choice,owner,source,target));}
            row=next[r*next.stride(0)];
        }
        // CUDA may pitch short rows (including K2). A logical flat index is
        // not a physical destination address.
        let at=owner*counts.stride(0)+source*counts.stride(1)+target*counts.stride(2);counts[at]=total;
    }
}
fn dispatch(client:&Client,elements:usize)->CubeCount {
    let groups=elements.div_ceil(128);let (max_x,max_y,_)=client.properties().hardware.max_cube_count;
    let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
    assert!(y<=max_y as usize,"logflow dispatch exceeds device workgroup limits");CubeCount::Static(x as u32,y as u32,1)
}
fn grouped(groups:CubeTensor,count:usize)->(CubeTensor,CubeTensor) {
    let heads=CubeBackend::int_empty(Shape::new([count]),&groups.device,DType::I32.into());
    let next=CubeBackend::int_empty(Shape::new([groups.shape()[0]]),&groups.device,DType::I32.into());
    if count>0 {
        let client=groups.client.clone();
        group_kernel::launch(&client,dispatch(&client,count),CubeDim::new_1d(128),circuit_address_type([&groups,&heads,&next]),
            groups.into_tensor_arg(),heads.clone().into_tensor_arg(),next.clone().into_tensor_arg());
    }
    (heads,next)
}
impl LogFlowOps for CubeBackend {
    fn logflow_groups(owner:CubeTensor,count:usize)->(CubeTensor,CubeTensor) {grouped(owner,count)}
    fn logflow_scatter(values:CubeTensor,group:CubeTensor,count:usize)->CubeTensor {
        let output=Self::float_empty(Shape::new([count,values.shape()[1]]),&values.device,DType::F32.into());
        let (heads,next)=grouped(group,count);let elements=output.shape().num_elements();
        if elements>0 {let client=values.client.clone();scatter_kernel::launch(&client,dispatch(&client,elements),CubeDim::new_1d(128),
            circuit_address_type([&values,&heads,&next,&output]),values.into_tensor_arg(),heads.into_tensor_arg(),next.into_tensor_arg(),output.clone().into_tensor_arg());}
        output
    }
    fn logflow_cavity(values:CubeTensor,owners:CubeTensor,groups:CubeTensor,slots:CubeTensor,documents:usize)->CubeTensor {
        let output=Self::float_empty(Shape::new([slots.shape()[0],values.shape()[1]]),&values.device,DType::F32.into());
        let (heads,next)=grouped(groups,documents);let elements=output.shape().num_elements();
        if elements>0 {let client=values.client.clone();cavity_kernel::launch(&client,dispatch(&client,elements),CubeDim::new_1d(128),
            circuit_address_type([&values,&owners,&heads,&next,&slots,&output]),values.into_tensor_arg(),owners.into_tensor_arg(),heads.into_tensor_arg(),
            next.into_tensor_arg(),slots.into_tensor_arg(),output.clone().into_tensor_arg());}
        output
    }
    fn logflow_reverse(message:CubeTensor,emission:CubeTensor,owner:CubeTensor,heads:CubeTensor,next:CubeTensor,
        transition:CubeTensor,transition_low:CubeTensor,normalizer:CubeTensor,normalizer_low:CubeTensor,
        output:CubeTensor,adjoint:CubeTensor)->(CubeTensor,CubeTensor) {
        let shape=message.shape();let input=Self::float_empty(Shape::new([shape[0],shape[1],shape[2]]),&message.device,DType::F32.into());
        let counts=Self::float_empty(transition.shape(),&message.device,DType::F32.into());let client=message.client.clone();
        let elements=input.shape().num_elements();
        if elements>0 {input_kernel::launch(&client,dispatch(&client,elements),CubeDim::new_1d(128),
            circuit_address_type([&message,&emission,&owner,&transition,&transition_low,&normalizer,&normalizer_low,&output,&adjoint,&input]),
            message.clone().into_tensor_arg(),emission.clone().into_tensor_arg(),owner.clone().into_tensor_arg(),transition.clone().into_tensor_arg(),transition_low.clone().into_tensor_arg(),
            normalizer.clone().into_tensor_arg(),normalizer_low.clone().into_tensor_arg(),output.clone().into_tensor_arg(),adjoint.clone().into_tensor_arg(),input.clone().into_tensor_arg());}
        let elements=counts.shape().num_elements();
        if elements>0 {edge_kernel::launch(&client,dispatch(&client,elements),CubeDim::new_1d(128),
            circuit_address_type([&message,&emission,&heads,&next,&transition,&transition_low,&normalizer,&normalizer_low,&output,&adjoint,&counts]),
            message.into_tensor_arg(),emission.into_tensor_arg(),heads.into_tensor_arg(),next.into_tensor_arg(),transition.into_tensor_arg(),transition_low.into_tensor_arg(),
            normalizer.into_tensor_arg(),normalizer_low.into_tensor_arg(),output.into_tensor_arg(),adjoint.into_tensor_arg(),counts.clone().into_tensor_arg());}
        (input,counts)
    }
}

/// Stable metadata for one explicitly shared owner map. The caller shares this
/// value across its chain edges/channels, never by comparing tensor contents.
#[derive(Debug,Clone)]
pub(crate) struct LogFlowGroups {
    owner:Tensor<1,Int>,
    count:usize,
    gpu:Option<(Tensor<1,Int>,Tensor<1,Int>)>,
}
impl LogFlowGroups {
    pub(crate) fn new(owner:Tensor<1,Int>,count:usize)->Self {
        assert!(count<=i32::MAX as usize&&owner.dims()[0]<=i32::MAX as usize,"logflow owner indices fit i32");
        let owner=owner.inner().cast(IntDType::I32);
        // The NdArray reference uses tensor reductions, not linked GPU lists.
        #[cfg(any(test,feature="cpu-oracle"))]
        if owner.device()==Device::ndarray() {return Self {owner,count,gpu:None};}
        let (heads,next)=<burn::backend::Dispatch as LogFlowOps>::logflow_groups(owner.clone().into_dispatch(),count);
        Self {owner,count,gpu:Some((Tensor::from_dispatch(heads),Tensor::from_dispatch(next)))}
    }
    pub(crate) fn owners(&self)->Tensor<1,Int> {self.owner.clone()}
}
pub(crate) fn scatter(values:Tensor<2>,groups:Tensor<1,Int>,count:usize)->Tensor<2> {
    #[cfg(any(test,feature="cpu-oracle"))]
    if values.device()==Device::ndarray() {
        let width=values.dims()[1];let rows=values.dims()[0];let device=values.device();
        if rows==0 {return Tensor::full([count,width],f32::NEG_INFINITY,&device);}
        return Tensor::cat((0..count).map(|group| {
            let mask=groups.clone().not_equal_elem(group as i64).reshape([rows,1]).expand([rows,width]);
            logsum(values.clone().mask_fill(mask,f32::NEG_INFINITY),0)
        }).collect(),0);
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as LogFlowOps>::logflow_scatter(values.into_dispatch(),groups.cast(IntDType::I32).into_dispatch(),count))
}
pub(crate) fn reverse(message:LogValue<3>,emission:LogValue<3>,groups:&LogFlowGroups,transition:LogValue<3>,normalizer:LogValue<3>,
    output:LogValue<3>,adjoint:Tensor<3>)->(Tensor<3>,Tensor<3>) {
    assert_eq!(groups.count,transition.dims()[0],"logflow group bank shape");
    assert_eq!(groups.owner.dims()[0],message.dims()[0],"logflow group row shape");
    let owner=groups.owners();
    #[cfg(any(test,feature="cpu-oracle"))]
    if message.device()==Device::ndarray() {
        let [rows,choices,states]=message.dims();let owners=transition.dims()[0];
        let expand=|x:LogValue<3>,axis:usize|LogValue::new(x.high.unsqueeze_dim::<4>(axis),x.low.unsqueeze_dim::<4>(axis));
        let input=expand(message+emission,2);
        let transition=expand(transition.select(0,owner.clone()),1);
        let normalizer=expand(normalizer.select(0,owner.clone()),1);
        let absent=output.high.clone().equal_elem(f32::NEG_INFINITY);
        let scores=(input+transition-normalizer-expand(output.mask_fill(absent.clone(),0.0),3)).value()
            +adjoint.unsqueeze_dim::<4>(3);
        let scores=scores.mask_fill(absent.unsqueeze_dim::<4>(3).expand([rows,choices,states,states]),f32::NEG_INFINITY);
        let input=logsum(scores.clone(),2).reshape([rows,choices,states]);
        let edges=logsum(scores,1).reshape([rows,states*states]);
        return (input,scatter(edges,owner,owners).reshape([owners,states,states]));
    }
    let (heads,next)=groups.gpu.as_ref().expect("GPU logflow groups are prepared with the owner map");
    let (input,edges)=<burn::backend::Dispatch as LogFlowOps>::logflow_reverse(message.packed().into_dispatch(),emission.packed().into_dispatch(),
        owner.into_dispatch(),heads.clone().into_dispatch(),next.clone().into_dispatch(),
        transition.high.into_dispatch(),transition.low.into_dispatch(),normalizer.high.into_dispatch(),normalizer.low.into_dispatch(),output.packed().into_dispatch(),adjoint.into_dispatch());
    (Tensor::from_dispatch(input),Tensor::from_dispatch(edges))
}

/// Pull back document cavities without subtracting nearly equal log counts.
pub(crate) fn cavity_reverse(values:Tensor<2>,owners:Tensor<1,Int>,slots:Tensor<1,Int>,documents:usize)->Tensor<2> {
    let groups=slots.clone().select(0,owners.clone());
    #[cfg(any(test,feature="cpu-oracle"))]
    if values.device()==Device::ndarray() {
        let [rows,width]=values.dims();let count=slots.dims()[0];
        return Tensor::cat((0..count).map(|slot| {
            let document=slots.clone().slice([slot..slot+1]).expand([rows]);
            let inactive=groups.clone().not_equal(document).bool_or(owners.clone().equal_elem(slot as i64));
            logsum(values.clone().mask_fill(inactive.reshape([rows,1]).expand([rows,width]),f32::NEG_INFINITY),0)
        }).collect(),0);
    }
    Tensor::from_dispatch(<burn::backend::Dispatch as LogFlowOps>::logflow_cavity(values.into_dispatch(),owners.cast(IntDType::I32).into_dispatch(),
        groups.cast(IntDType::I32).into_dispatch(),slots.cast(IntDType::I32).into_dispatch(),documents))
}

#[cfg(all(test,feature="cuda"))]
mod group_tests {
    use super::*;
    use burn::tensor::{Slice,TensorData};

    #[test]
    #[ignore="CUDA stable owner metadata; requires DRE_TEST_GPU=1"]
    fn logflow_shared_owner_groups_keep_stable_strided_lists_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device();
        let owner=Tensor::<1,Int>::from_data(
            TensorData::new(vec![2i32,-9,0,-9,2,-9,3,-9,0,-9],[10]),&device)
            .slice([Slice::new(0,Some(10),2)]);
        let groups=LogFlowGroups::new(owner,4);
        let (heads,next)=groups.gpu.as_ref().unwrap();
        assert_eq!(heads.to_data().try_to_vec_as::<i32>().unwrap(),vec![1,-1,0,3]);
        assert_eq!(next.to_data().try_to_vec_as::<i32>().unwrap(),vec![2,4,-1,-1,-1]);
        let message=LogValue::from_tensor(Tensor::zeros([5,1,2],&device));
        let transition=LogValue::from_tensor(Tensor::zeros([4,2,2],&device));
        let normalizer=LogValue::from_tensor(Tensor::full([4,2,1],2.0f32.ln(),&device));
        // The same prepared links remain immutable across four edges and two
        // channels. Empty owner 1 must retain exact zero mass throughout.
        for _edge in 0..4 {for _channel in 0..2 {
            let (input,counts)=reverse(message.clone(),message.clone(),&groups,transition.clone(),
                normalizer.clone(),message.clone(),Tensor::zeros([5,1,2],&device));
            assert!(input.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|x|x.abs()<1e-6));
            let actual=counts.to_data().try_to_vec_as::<f32>().unwrap();
            for (owner,&rows) in [2usize,0,2,1].iter().enumerate() {for value in &actual[owner*4..owner*4+4] {
                if rows==0 {assert_eq!(*value,f32::NEG_INFINITY);}
                else {assert!((*value-(rows as f32/2.0).ln()).abs()<1e-6);}
            }}
        }}
        assert_eq!(heads.to_data().try_to_vec_as::<i32>().unwrap(),vec![1,-1,0,3]);
        assert_eq!(next.to_data().try_to_vec_as::<i32>().unwrap(),vec![2,4,-1,-1,-1]);
    }
}
