//! Shared fixed-width learned output layers, exact known-label losses and link components.
use burn::nn::{Dropout,DropoutConfig,LayerNorm,LayerNormConfig,Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType,activation::{gelu,sigmoid,softplus}};
use std::sync::LazyLock;

pub const LEARNED_OUTPUT_WIDTH:usize=512;
/// Execution tiling is over one global row list, independent of document boundaries.
pub const LEARNED_OUTPUT_CHUNK:usize=4096;

#[derive(Module,Debug)]
pub struct LearnedOutputMlp {
    pub first:Linear,
    pub first_norm:LayerNorm,
    pub first_dropout:Dropout,
    pub second:Linear,
    pub second_norm:LayerNorm,
    pub second_dropout:Dropout,
}
impl LearnedOutputMlp {
    pub fn new(input_features:usize,device:&Device)->Self {
        assert!(input_features>0);
        Self {first:LinearConfig::new(input_features,LEARNED_OUTPUT_WIDTH).init(device),
            first_norm:LayerNormConfig::new(LEARNED_OUTPUT_WIDTH).init(device),first_dropout:DropoutConfig::new(0.1).init(),
            second:LinearConfig::new(LEARNED_OUTPUT_WIDTH,LEARNED_OUTPUT_WIDTH).init(device),
            second_norm:LayerNormConfig::new(LEARNED_OUTPUT_WIDTH).init(device),second_dropout:DropoutConfig::new(0.1).init()}
    }
    pub fn forward(&self,input:Tensor<2>)->Tensor<2> {
        self.forward_from_first_linear(self.first.forward(input))
    }
    /// Continue from the complete first-layer preactivation, including its bias.
    pub(crate) fn forward_from_first_linear(&self,first:Tensor<2>)->Tensor<2> {
        let hidden=self.first_dropout.forward(self.first_norm.forward(gelu(first)));
        self.second_dropout.forward(self.second_norm.forward(gelu(self.second.forward(hidden))))
    }
}

pub fn output_row_bucket(rows:usize)->usize {
    assert!(rows<=LEARNED_OUTPUT_CHUNK);
    rows.max(1).next_power_of_two()
}
/// Keep the MLP and its projection on execution row buckets, then remove padding before any loss.
pub fn output_row_logits(mlp:&LearnedOutputMlp,output:&Linear,input:Tensor<2>)->Tensor<2> {
    let [rows,width]=input.dims();let device=input.device();let columns=output.weight.val().dims()[1];
    if rows==0 {return Tensor::zeros([0,columns],&device);}
    let score=|tile:Tensor<2>| {
        let count=tile.dims()[0];let bucket=output_row_bucket(count);
        debug_assert!(count>0&&count<=bucket&&bucket<=LEARNED_OUTPUT_CHUNK,"output tile rows outside execution bucket");
        debug_assert_eq!(tile.dims()[1],width,"output tile feature width");
        let tile=if count==bucket {tile}else{Tensor::cat(vec![tile,Tensor::zeros([bucket-count,width],&device)],0)};
        let logits=output.forward(mlp.forward(tile));
        debug_assert_eq!(logits.dims(),[bucket,columns],"output tile projection shape");
        if count==bucket {logits}else{logits.slice([0..count])}
    };
    if rows<=LEARNED_OUTPUT_CHUNK {return score(input);}
    let mut outputs=Vec::with_capacity(rows.div_ceil(LEARNED_OUTPUT_CHUNK));
    for first in (0..rows).step_by(LEARNED_OUTPUT_CHUNK) {
        let end=(first+LEARNED_OUTPUT_CHUNK).min(rows);
        debug_assert!(first<end&&end<=rows&&end-first<=LEARNED_OUTPUT_CHUNK,"output tail slice outside source rows");
        outputs.push(score(input.clone().slice([first..end])));
    }
    Tensor::cat(outputs,0)
}

pub fn binary_output_logits(mlp:&LearnedOutputMlp,output:&Linear,input:Tensor<2>)->Tensor<1> {
    assert_eq!(output.weight.val().dims()[1],1);
    let rows=input.dims()[0];output_row_logits(mlp,output,input).reshape([rows])
}

/// The feature tensor is identical under exchanging the two rows of every pair.
pub fn symmetric_features(left:Tensor<2>,right:Tensor<2>)->Tensor<2> {
    assert_eq!(left.dims(),right.dims());
    Tensor::cat(vec![left.clone()+right.clone(),(left.clone()-right.clone()).abs(),left*right],1)
}

/// Weights are zero for unknown rows; their label values are never read by a nonlinear loss.
#[derive(Debug,Clone,Default)]
pub struct KnownBinaryTargets {pub labels:Vec<f32>,pub weights:Vec<f32>}
impl KnownBinaryTargets {
    pub fn prepare(&self,device:&Device)->PreparedBinaryTargets {
        assert_eq!(self.labels.len(),self.weights.len());
        debug_assert!(self.labels.len()<=i32::MAX as usize,"binary target row count exceeds index representation");
        let mut rows=Vec::new();let mut labels=Vec::new();let mut weights=Vec::new();
        for (row,(&label,&weight)) in self.labels.iter().zip(&self.weights).enumerate() {
            assert!(weight.is_finite()&&weight>=0.0,"binary target weight must be finite and nonnegative");
            if weight==0.0 {continue;}
            assert!(label==0.0||label==1.0,"known binary target must be zero or one");
            rows.push(row as i32);labels.push(label);weights.push(weight);
        }
        let count=rows.len();let original_rows=self.labels.len();
        debug_assert!(rows.iter().all(|&row|row>=0&&(row as usize)<original_rows),"binary target selector outside original rows");
        let indices=if count==original_rows {None}else{Some(crate::plan::int(rows,[count],device))};
        PreparedBinaryTargets {indices,count,original_rows,
            labels:Tensor::from_data(TensorData::new(labels,[count]),device),
            weights:Tensor::from_data(TensorData::new(weights,[count]),device)}
    }
}

pub struct PreparedBinaryTargets {
    pub indices:Option<Tensor<1,Int>>,
    pub count:usize,
    pub original_rows:usize,
    labels:Tensor<1>,weights:Tensor<1>,
}
#[derive(Debug,Clone)]
pub struct BinaryLoss {pub bce:Tensor<1>,pub soft_f1:Tensor<1>,pub total:Tensor<1>}
impl PreparedBinaryTargets {
    pub fn select_rows(&self,input:Tensor<2>)->Tensor<2> {
        assert_eq!(input.dims()[0],self.original_rows);
        match &self.indices {Some(indices)=>input.select(0,indices.clone()),None=>input}
    }
    pub fn select_logits(&self,input:Tensor<1>)->Tensor<1> {
        assert_eq!(input.dims()[0],self.original_rows);
        match &self.indices {Some(indices)=>input.select(0,indices.clone()),None=>input}
    }
    pub fn bce(&self,known_logits:Tensor<1>)->Tensor<1> {
        assert_eq!(known_logits.dims(),[self.count]);
        if self.count==0 {return zero_loss(known_logits);}
        let logits=known_logits.cast(DType::F32);
        ((softplus(logits.clone(),1.0)-logits*self.labels.clone())*self.weights.clone()).sum()
            /self.weights.clone().sum().clamp_min(f32::MIN_POSITIVE)
    }
    pub fn bce_soft_f1(&self,known_logits:Tensor<1>)->BinaryLoss {
        assert_eq!(known_logits.dims(),[self.count]);
        if self.count==0 {let zero=zero_loss(known_logits);return BinaryLoss {bce:zero.clone(),soft_f1:zero.clone(),total:zero};}
        let bce=self.bce(known_logits.clone());let probability=sigmoid(known_logits.cast(DType::F32));
        let true_positive=(probability.clone()*self.labels.clone()*self.weights.clone()).sum();
        let predicted=(probability*self.weights.clone()).sum();let gold=(self.labels.clone()*self.weights.clone()).sum();
        let soft_f1=(true_positive*2.0+1e-7)/(predicted+gold+1e-7);
        let soft_f1=soft_f1.neg()+1.0;
        BinaryLoss {total:bce.clone()+soft_f1.clone(),bce,soft_f1}
    }
}

/// A true constant zero keeps an unsupervised head out of optimizer momentum and weight-decay updates.
pub fn zero_loss(input:Tensor<1>)->Tensor<1> {
    Tensor::zeros([1],&input.device())
}
pub fn binary_bce(logits:Tensor<1>,targets:&KnownBinaryTargets)->Tensor<1> {
    let prepared=targets.prepare(&logits.device());
    if prepared.count==0 {zero_loss(logits)}else{prepared.bce(prepared.select_logits(logits))}
}
pub fn binary_bce_soft_f1(logits:Tensor<1>,targets:&KnownBinaryTargets)->BinaryLoss {
    let prepared=targets.prepare(&logits.device());
    if prepared.count==0 {let zero=zero_loss(logits);BinaryLoss {bce:zero.clone(),soft_f1:zero.clone(),total:zero}}
    else {prepared.bce_soft_f1(prepared.select_logits(logits))}
}

/// Stable document sums. Contiguous segments and grouped original terms keep the same
/// order within each document; CPU uses the original ndarray reduction in that order.
/// The backward gathers one document adjoint per original term instead of scatter graphs.
#[derive(Debug,Clone)]
pub struct DocumentReduction {
    offsets:Tensor<1,Int>,owners:Tensor<1,Int>,indices:Option<Tensor<1,Int>>,pub rows:usize,terms:usize,
}
impl DocumentReduction {
    pub fn new(ranges:&[std::ops::Range<usize>],device:&Device)->Self {
        assert!(ranges.len()<=i32::MAX as usize);
        let mut offsets=Vec::with_capacity(ranges.len()+1);
        let mut owners=Vec::with_capacity(ranges.last().map_or(0,|range|range.end));
        offsets.push(0i32);
        for (row,range) in ranges.iter().enumerate() {
            assert_eq!(range.start,owners.len(),"document ranges must partition the term axis");
            assert!(range.end>=range.start&&range.end<=i32::MAX as usize);
            owners.resize(range.end,row as i32);offsets.push(range.end as i32);
        }
        let rows=ranges.len();let terms=owners.len();
        Self {offsets:crate::plan::int(offsets,[rows+1],device),
            owners:crate::plan::int(owners,[terms],device),indices:None,rows,terms}
    }
    /// Sort document identities while retaining original term order within each document.
    /// Each input position is emitted exactly once; owners address the original term axis.
    pub fn grouped(owners:&[(usize,usize)],device:&Device)->(Vec<(usize,usize)>,Self) {
        let mut grouped=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
        for (term,&owner) in owners.iter().enumerate() {grouped.entry(owner).or_default().push(term);}
        let (documents,groups):(Vec<_>,Vec<_>)=grouped.into_iter().unzip();
        (documents,Self::from_groups(&groups,device))
    }
    fn from_groups(groups:&[Vec<usize>],device:&Device)->Self {
        let rows=groups.len();let terms=groups.iter().map(Vec::len).sum::<usize>();
        assert!(rows<=i32::MAX as usize&&terms<=i32::MAX as usize);
        let mut offsets=Vec::with_capacity(rows+1);let mut indices=Vec::with_capacity(terms);
        let mut owners=vec![-1;terms];offsets.push(0);
        for (row,group) in groups.iter().enumerate() {
            for &term in group {
                assert!(term<terms,"grouped document indices must address the original term axis");
                assert_eq!(owners[term],-1,"grouped document indices must be a permutation");
                owners[term]=row as i32;indices.push(term as i32);
            }
            offsets.push(indices.len() as i32);
        }
        // There are `terms` distinct, in-range indices, so every original term has one owner.
        Self {offsets:crate::plan::int(offsets,[rows+1],device),owners:crate::plan::int(owners,[terms],device),
            indices:Some(crate::plan::int(indices,[terms],device)),rows,terms}
    }
    pub fn sum(&self,terms:Tensor<1>)->Tensor<1> {
        assert_eq!(terms.dims(),[self.terms]);assert_eq!(terms.dtype(),DType::F32);
        if self.terms==0 {return Tensor::zeros([self.rows],&terms.device());}
        Tensor::from_dispatch(match &self.indices {
            Some(indices)=><burn::backend::Dispatch as document_ops::DocumentOps>::document_sum_indexed(
                terms.into_dispatch(),self.offsets.clone().into_dispatch(),indices.clone().into_dispatch(),self.owners.clone().into_dispatch()),
            None=><burn::backend::Dispatch as document_ops::DocumentOps>::document_sum(
                terms.into_dispatch(),self.offsets.clone().into_dispatch(),self.owners.clone().into_dispatch()),
        })
    }
}

mod document_ops {
    use burn::backend::{Backend,TensorMetadata,backend_extension,
        autodiff::{Autodiff,checkpoint::{base::Checkpointer,strategy::CheckpointStrategy},
            grads::Gradients,ops::{Backward,Ops,OpsKind}},
        cubecl::dtype_to_storage_type,fusion::custom::TensorSpec,ops::FloatTensorOps,
        tensor::{FloatTensor,IntTensor},wgpu::{CubeBackend,CubeTensor}};
    use burn::cubecl::prelude::*;
    use burn::prelude::Shape;
    use cubecl::frontend::Tensor as View;
    use cubecl::features::Plane as PlaneFeature;
    fn sum_meta(_terms:&TensorSpec,offsets:&TensorSpec,_owners:&TensorSpec)->TensorSpec {
        TensorSpec::new(Shape::new([offsets.shape[0]-1]),burn::tensor::DType::F32)
    }
    fn indexed_meta(_terms:&TensorSpec,offsets:&TensorSpec,_indices:&TensorSpec,_owners:&TensorSpec)->TensorSpec {
        TensorSpec::new(Shape::new([offsets.shape[0]-1]),burn::tensor::DType::F32)
    }
    #[backend_extension(Cube,NdArray: cfg(any(test,feature="cpu-oracle")),Autodiff,Fusion)]
    pub(super) trait DocumentOps:Backend {
        #[fusion(meta = sum_meta)]
        fn document_sum(terms:FloatTensor<Self>,offsets:IntTensor<Self>,owners:IntTensor<Self>)->FloatTensor<Self>;
        #[fusion(meta = indexed_meta)]
        fn document_sum_indexed(terms:FloatTensor<Self>,offsets:IntTensor<Self>,indices:IntTensor<Self>,
            owners:IntTensor<Self>)->FloatTensor<Self>;
    }
    #[cube(launch)]
    fn sum_kernel<I:Int>(terms:&View<f32>,offsets:&View<I>,output:&mut View<f32>,
        #[comptime] lane_width:usize,#[define(I)] _types:ElemType) {
        let row=CUBE_POS as usize*CUBE_DIM_Y as usize+UNIT_POS_Y as usize;
        let lane=UNIT_POS_X as usize;
        if row>=output.shape(0) {terminate!();}
        let mut term=u32::cast_from(offsets[row*offsets.stride(0)]) as usize+lane;
        let end=u32::cast_from(offsets[(row+1)*offsets.stride(0)]) as usize;
        let mut total=0.0f32;
        while term<end {total+=terms[term*terms.stride(0)];term+=lane_width;}
        if comptime!(lane_width>1) {total=plane_sum(total);}
        if lane==0 {let destination=row*output.stride(0);output[destination]=total;}
    }
    #[cube(launch)]
    fn sum_indexed_kernel<I:Int>(terms:&View<f32>,offsets:&View<I>,indices:&View<I>,output:&mut View<f32>,
        #[comptime] lane_width:usize,#[define(I)] _types:ElemType) {
        let row=CUBE_POS as usize*CUBE_DIM_Y as usize+UNIT_POS_Y as usize;
        let lane=UNIT_POS_X as usize;
        if row>=output.shape(0) {terminate!();}
        let mut position=u32::cast_from(offsets[row*offsets.stride(0)]) as usize+lane;
        let end=u32::cast_from(offsets[(row+1)*offsets.stride(0)]) as usize;
        let mut total=0.0f32;
        while position<end {
            let term=u32::cast_from(indices[position*indices.stride(0)]) as usize;
            total+=terms[term*terms.stride(0)];position+=lane_width;
        }
        if comptime!(lane_width>1) {total=plane_sum(total);}
        if lane==0 {let destination=row*output.stride(0);output[destination]=total;}
    }
    impl DocumentOps for CubeBackend {
        fn document_sum(terms:CubeTensor,offsets:CubeTensor,_owners:CubeTensor)->CubeTensor {
            let rows=offsets.shape().dims::<1>()[0]-1;
            let output=Self::float_empty(Shape::new([rows]),&terms.device,burn::tensor::DType::F32.into());
            if rows>0 {
                let client=terms.client.clone();let types=dtype_to_storage_type(offsets.dtype);
                let properties=client.properties();let hardware=&properties.hardware;
                // Match graph attention's fixed-plane requirement; variable-size subgroups use serial rows.
                let (lane_width,cube_dim)=if properties.features.plane.contains(PlaneFeature::Ops)
                    &&hardware.plane_size_min==hardware.plane_size_max&&hardware.plane_size_max>1 {
                    (hardware.plane_size_max as usize,CubeDim::new_2d(hardware.plane_size_max,4))
                }else {(1,CubeDim::new_2d(1,32))};
                let groups=rows.div_ceil(cube_dim.y as usize);
                let (max_x,max_y,_)=hardware.max_cube_count;
                let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
                assert!(y<=max_y as usize,"document reduction exceeds device workgroup limits");
                sum_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),cube_dim,
                    terms.into_tensor_arg(),offsets.into_tensor_arg(),output.clone().into_tensor_arg(),lane_width,types);
            }
            output
        }
        fn document_sum_indexed(terms:CubeTensor,offsets:CubeTensor,indices:CubeTensor,_owners:CubeTensor)->CubeTensor {
            let rows=offsets.shape().dims::<1>()[0]-1;
            let output=Self::float_empty(Shape::new([rows]),&terms.device,burn::tensor::DType::F32.into());
            if rows>0 {
                let client=terms.client.clone();let types=dtype_to_storage_type(offsets.dtype);
                let properties=client.properties();let hardware=&properties.hardware;
                let (lane_width,cube_dim)=if properties.features.plane.contains(PlaneFeature::Ops)
                    &&hardware.plane_size_min==hardware.plane_size_max&&hardware.plane_size_max>1 {
                    (hardware.plane_size_max as usize,CubeDim::new_2d(hardware.plane_size_max,4))
                }else {(1,CubeDim::new_2d(1,32))};
                let groups=rows.div_ceil(cube_dim.y as usize);
                let (max_x,max_y,_)=hardware.max_cube_count;
                let x=groups.min(max_x.min(u16::MAX as u32) as usize);let y=groups.div_ceil(x);
                assert!(y<=max_y as usize,"document reduction exceeds device workgroup limits");
                sum_indexed_kernel::launch(&client,CubeCount::Static(x as u32,y as u32,1),cube_dim,
                    terms.into_tensor_arg(),offsets.into_tensor_arg(),indices.into_tensor_arg(),
                    output.clone().into_tensor_arg(),lane_width,types);
            }
            output
        }
    }
    #[cfg(any(test,feature="cpu-oracle"))]
    impl DocumentOps for burn::backend::NdArray {
        fn document_sum(terms:FloatTensor<Self>,offsets:IntTensor<Self>,_owners:IntTensor<Self>)->FloatTensor<Self> {
            // Use ndarray's original sum on each original slice: CPU values remain bitwise identical.
            let offsets=match offsets {
                burn::backend::ndarray::NdArrayTensor::I32(storage)=>storage.view().iter().copied().collect::<Vec<_>>(),
                burn::backend::ndarray::NdArrayTensor::I64(storage)=>storage.view().iter().map(|&value|value as i32).collect(),
                _=>panic!("CPU document offsets must be signed integer indices"),
            };
            let device=terms.device();
            Self::float_cat(offsets.windows(2).map(|ends|if ends[0]==ends[1] {
                Self::float_zeros(Shape::new([1]),&device,burn::tensor::DType::F32.into())
            }else {
                Self::float_sum(Self::float_slice(terms.clone(),&[burn::tensor::Slice::from(ends[0] as usize..ends[1] as usize)]))
            }).collect(),0)
        }
        fn document_sum_indexed(terms:FloatTensor<Self>,offsets:IntTensor<Self>,indices:IntTensor<Self>,
            owners:IntTensor<Self>)->FloatTensor<Self> {
            Self::document_sum(Self::float_select(terms,0,indices),offsets,owners)
        }
    }
    impl<B:Backend+DocumentOps,C:CheckpointStrategy> DocumentOps for Autodiff<B,C> {
        fn document_sum(terms:FloatTensor<Self>,offsets:IntTensor<Self>,owners:IntTensor<Self>)->FloatTensor<Self> {
            #[derive(Debug)] struct DocumentBackward;
            impl<B:Backend> Backward<B,1> for DocumentBackward {
                type State=B::IntTensorPrimitive;
                fn backward(self,ops:Ops<Self::State,1>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                    let grad=grads.consume::<B>(&ops.node);
                    if let Some(parent)=ops.parents[0].as_ref() {grads.register::<B>(parent.id,B::float_select(grad,0,ops.state));}
                }
            }
            let node=terms.node();let output=B::document_sum(terms.into_primitive(),offsets,owners.clone());
            match DocumentBackward.prepare::<C>([node]).compute_bound().stateful() {
                OpsKind::Tracked(prep)=>prep.finish(owners,output),OpsKind::UnTracked(prep)=>prep.finish(output),
            }
        }
        fn document_sum_indexed(terms:FloatTensor<Self>,offsets:IntTensor<Self>,indices:IntTensor<Self>,
            owners:IntTensor<Self>)->FloatTensor<Self> {
            #[derive(Debug)] struct IndexedDocumentBackward;
            impl<B:Backend> Backward<B,1> for IndexedDocumentBackward {
                type State=B::IntTensorPrimitive;
                fn backward(self,ops:Ops<Self::State,1>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                    let grad=grads.consume::<B>(&ops.node);
                    if let Some(parent)=ops.parents[0].as_ref() {
                        let gathered=B::float_select(grad,0,ops.state);
                        // The removed permutation backward added each adjoint to initialized +0.
                        grads.register::<B>(parent.id,B::float_add_scalar(gathered,0f32.into()));
                    }
                }
            }
            let node=terms.node();let output=B::document_sum_indexed(terms.into_primitive(),offsets,indices,owners.clone());
            match IndexedDocumentBackward.prepare::<C>([node]).compute_bound().stateful() {
                OpsKind::Tracked(prep)=>prep.finish(owners,output),OpsKind::UnTracked(prep)=>prep.finish(output),
            }
        }
    }
}

/// All logits are already compact known rows. Segment denominators and soft-F1 are
/// independent per document; unknown labels never enter nonlinear arithmetic.
pub fn document_binary_loss(logits:Tensor<1>,labels:Tensor<1>,weights:Tensor<1>,
    reduction:&DocumentReduction,with_soft_f1:bool)->BinaryLoss {
    assert_eq!(logits.dims(),labels.dims());assert_eq!(logits.dims(),weights.dims());
    let logits=logits.cast(DType::F32);
    let mass=reduction.sum(weights.clone()).clamp_min(f32::MIN_POSITIVE);
    let bce=reduction.sum((softplus(logits.clone(),1.0)-logits.clone()*labels.clone())*weights.clone())/mass;
    if !with_soft_f1 {
        return BinaryLoss {total:bce.clone(),soft_f1:Tensor::zeros([reduction.rows],&logits.device()),bce};
    }
    let probability=sigmoid(logits);
    let true_positive=reduction.sum(probability.clone()*labels.clone()*weights.clone());
    let predicted=reduction.sum(probability*weights.clone());let gold=reduction.sum(labels*weights);
    let soft_f1=((true_positive*2.0+1e-7)/(predicted+gold+1e-7)).neg()+1.0;
    BinaryLoss {total:bce.clone()+soft_f1.clone(),bce,soft_f1}
}

/// Exact entropy on nonnegative mass: zero terms and their adjoints are zero, without clipping positive mass.
/// `DRE_DIAG_ENTROPY_INPUTS=1` enables host diagnostics; the setting is read on the first call only.
#[track_caller]
pub fn probability_entropy(probability:Tensor<2>)->Tensor<1> {
    let [rows,_]=probability.dims();
    static DIAG_ENTROPY_INPUTS:LazyLock<bool>=LazyLock::new(||std::env::var("DRE_DIAG_ENTROPY_INPUTS").as_deref()==Ok("1"));
    if *DIAG_ENTROPY_INPUTS {
        let values=probability.to_data().try_to_vec_as::<f32>().expect("entropy diagnostic FP32 mass");
        let threshold=1.0/f32::MAX;
        let mut zero=0usize;let mut tiny=0usize;let mut negative=0usize;let mut nan=0usize;let mut infinite=0usize;
        let mut first_tiny=None;let mut minimum_positive=f32::INFINITY;let mut maximum=f32::NEG_INFINITY;
        for (index,&value) in values.iter().enumerate() {
            if value.is_nan() {nan+=1;continue;}
            if value.is_infinite() {infinite+=1;continue;}
            maximum=maximum.max(value);
            if value==0.0 {zero+=1;}else if value<0.0 {negative+=1;}else {
                minimum_positive=minimum_positive.min(value);
                if value<threshold {tiny+=1;first_tiny.get_or_insert(index);}
            }
        }
        eprintln!("entropy_inputs caller={} shape={:?} zero={} reciprocal_overflow_mass={} first_tiny={:?} min_positive={} max={} negative={} nan={} infinite={}",
            std::panic::Location::caller(),probability.dims(),zero,tiny,first_tiny,minimum_positive,maximum,negative,nan,infinite);
    }
    let zero=probability.clone().equal_elem(0.0);
    // Select before log as well as after the product; masking log(0) afterwards leaves unsafe adjoints.
    // Only exact zero is replaced, so NaN and invalid negative inputs still propagate as errors.
    let logarithm=probability.clone().mask_fill(zero.clone(),1.0).log();
    (probability*logarithm).mask_fill(zero,0.0).sum_dim(1).reshape([rows]).neg()
}

/// Component IDs are the smallest original node index, independent of edge order or orientation.
pub fn connected_components(nodes:usize,edges:impl IntoIterator<Item=(usize,usize)>)->Vec<usize> {
    fn root(parent:&mut[usize],mut node:usize)->usize {
        while parent[node]!=node {parent[node]=parent[parent[node]];node=parent[node];}node
    }
    let mut parent=(0..nodes).collect::<Vec<_>>();let mut size=vec![1usize;nodes];
    for (left,right) in edges {
        assert!(left<nodes&&right<nodes,"link endpoint outside nodes");
        let mut a=root(&mut parent,left);let mut b=root(&mut parent,right);if a==b {continue;}
        if size[a]<size[b] {std::mem::swap(&mut a,&mut b);}
        parent[b]=a;size[a]+=size[b];
    }
    let mut minimum=vec![usize::MAX;nodes];
    for node in 0..nodes {let group=root(&mut parent,node);minimum[group]=minimum[group].min(node);}
    (0..nodes).map(|node|minimum[root(&mut parent,node)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn host(tensor:&Tensor<1>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
    #[test]
    fn document_binary_values_gradients_and_tape_match_independent_document_reference_cpu() {
        let device=Device::ndarray().autodiff();
        let lengths=[3usize,17,5,29,11,7,23,13];
        let mut cursor=0;let ranges=lengths.map(|length| {let first=cursor;cursor+=length;first..cursor});
        let raw=(0..cursor).map(|i|((i*17%73) as f32-36.0)/19.0).collect::<Vec<_>>();
        let labels=(0..cursor).map(|i|f32::from(i%3==0)).collect::<Vec<_>>();
        let weights=(0..cursor).map(|i|if i%5==0 {0.5}else{1.0}).collect::<Vec<_>>();
        let evaluate=|batched:bool| {
            let input=Tensor::from_data(TensorData::new(raw.clone(),[cursor]),&device).require_grad();
            let before=burn::backend::autodiff::profile::registration_counts();
            let loss=if batched {
                document_binary_loss(input.clone(),Tensor::from_data(TensorData::new(labels.clone(),[cursor]),&device),
                    Tensor::from_data(TensorData::new(weights.clone(),[cursor]),&device),&DocumentReduction::new(&ranges,&device),true)
            }else {
                let losses=ranges.iter().map(|range|binary_bce_soft_f1(input.clone().slice([range.clone()]),&KnownBinaryTargets {
                    labels:labels[range.clone()].to_vec(),weights:weights[range.clone()].to_vec()})).collect::<Vec<_>>();
                BinaryLoss {bce:Tensor::cat(losses.iter().map(|loss|loss.bce.clone()).collect(),0),
                    soft_f1:Tensor::cat(losses.iter().map(|loss|loss.soft_f1.clone()).collect(),0),
                    total:Tensor::cat(losses.into_iter().map(|loss|loss.total).collect(),0)}
            };
            let after=burn::backend::autodiff::profile::registration_counts();
            let bce=host(&loss.bce);let soft=host(&loss.soft_f1);
            let gradient=host(&input.grad(&loss.total.sum().backward()).unwrap());
            (bce,soft,gradient,(after.0-before.0,after.1-before.1))
        };
        let old=evaluate(false);let new=evaluate(true);
        let bits=|values:&Vec<f32>|values.iter().map(|value|value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&new.0),bits(&old.0),"each CPU BCE retains its original reduction order");
        assert_eq!(bits(&new.1),bits(&old.1),"each CPU soft-F1 retains its original reduction order");
        assert_eq!(bits(&new.2),bits(&old.2),"elementwise CPU adjoints retain their original arithmetic");
        for (document,range) in ranges.iter().enumerate() {
            let probability=range.clone().map(|i|1.0/(1.0+(-f64::from(raw[i])).exp())).collect::<Vec<_>>();
            let mass=range.clone().map(|i|f64::from(weights[i])).sum::<f64>();
            let numerator=2.0*range.clone().zip(&probability).map(|(i,p)|p*f64::from(labels[i]*weights[i])).sum::<f64>()+1e-7;
            let denominator=range.clone().zip(&probability).map(|(i,p)|f64::from(weights[i])*(p+f64::from(labels[i]))).sum::<f64>()+1e-7;
            let expected_bce=range.clone().map(|i|f64::from(weights[i])*((1.0+f64::from(raw[i]).exp()).ln()-f64::from(raw[i]*labels[i]))).sum::<f64>()/mass;
            assert!((f64::from(new.0[document])-expected_bce).abs()<1e-6);
            assert!((f64::from(new.1[document])-(1.0-numerator/denominator)).abs()<1e-6);
            for (i,p) in range.clone().zip(probability) {
                let expected=f64::from(weights[i])*((p-f64::from(labels[i]))/mass
                    +(numerator-2.0*f64::from(labels[i])*denominator)/denominator.powi(2)*p*(1.0-p));
                assert!((f64::from(new.2[i])-expected).abs()<1e-6);
                assert!((new.2[i]-old.2[i]).abs()<1e-6);
            }
        }
        eprintln!("document_binary registration_counts old={:?} new={:?}; documents={} rows={cursor}",old.3,new.3,lengths.len());
        if old.3.0>0 {assert!(new.3.0<old.3.0);assert!(new.3.1<old.3.1);}
    }

    #[test]
    fn document_reduction_preserves_empty_rows_values_and_gradients_cpu() {
        let device=Device::ndarray().autodiff();let ranges=[0..3,3..3,3..8,8..8,8..9];
        let raw=[16_777_216.0f32,1.0,-16_777_216.0,0.5,-0.25,1.5,-2.0,4.0,-0.0];
        let input=Tensor::from_data(TensorData::new(raw.to_vec(),[raw.len()]),&device).require_grad();
        let actual=DocumentReduction::new(&ranges,&device).sum(input.clone());
        let expected=Tensor::cat(ranges.iter().map(|range|if range.is_empty() {Tensor::zeros([1],&device)}
            else {input.clone().slice([range.clone()]).sum()}).collect(),0);
        assert_eq!(host(&actual).iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
            host(&expected).iter().map(|value|value.to_bits()).collect::<Vec<_>>());
        let upstream=Tensor::from_data([0.25f32,-2.0,1.5,3.0,-0.5],&device);
        let actual=host(&input.grad(&(actual*upstream).sum().backward()).unwrap());
        assert_eq!(actual,vec![0.25,0.25,0.25,1.5,1.5,1.5,1.5,1.5,-0.5]);
        let empty=Tensor::<1>::zeros([0],&device).require_grad();
        let loss=DocumentReduction::new(&[0..0,0..0],&device).sum(empty.clone()).sum();
        let anchor=Tensor::<1>::ones([1],&device).require_grad();
        assert!(empty.grad(&(loss+anchor).backward()).is_none());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn document_reduction_cuda_matches_f64_sums_and_exact_adjoints() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();
        let lengths=[3usize,0,2049,2047,31,8193,0,1];
        let mut cursor=0;let ranges=lengths.map(|length| {let first=cursor;cursor+=length;first..cursor});
        let raw=(0..cursor).map(|i|((i*17%101) as f32-50.0)/64.0).collect::<Vec<_>>();
        let terms=Tensor::from_data(TensorData::new(raw.clone(),[cursor]),&device).require_grad();
        let sums=DocumentReduction::new(&ranges,&device).sum(terms.clone());
        for (&actual,range) in host(&sums).iter().zip(&ranges) {
            let expected=raw[range.clone()].iter().map(|&value|f64::from(value)).sum::<f64>();
            assert!((f64::from(actual)-expected).abs()<=1e-5+1e-4*expected.abs());
        }
        let weights=Tensor::from_data(TensorData::new((1..=lengths.len()).map(|i|i as f32).collect::<Vec<_>>(),[lengths.len()]),&device);
        let gradients=host(&terms.grad(&(sums*weights).sum().backward()).unwrap());
        for (document,range) in ranges.iter().enumerate() {assert!(gradients[range.clone()].iter().all(|&value|value==(document+1) as f32));}
    }


    fn indexed_reduction_case(device:&Device) {
        let groups=vec![vec![1,5,7],vec![],vec![0,3,8],vec![],vec![2,4,6],vec![9]];
        let raw=[16_777_216.0f32,1.0,-16_777_216.0,0.5,-0.25,1.5,-2.0,4.0,-0.0,-0.0];
        let indices=groups.iter().flatten().map(|&index|index as i32).collect::<Vec<_>>();
        let mut cursor=0;let ranges=groups.iter().map(|group| {
            let first=cursor;cursor+=group.len();first..cursor
        }).collect::<Vec<_>>();
        let evaluate=|indexed:bool| {
            let input=Tensor::from_data(TensorData::new(raw.to_vec(),[raw.len()]),device).require_grad();
            let sums=if indexed {DocumentReduction::from_groups(&groups,device).sum(input.clone())}
                else {DocumentReduction::new(&ranges,device).sum(input.clone().select(0,
                    crate::plan::int(indices.clone(),[indices.len()],device)))};
            let values=host(&sums);
            let upstream=Tensor::from_data([0.25f32,-2.0,-0.0,3.0,1.5,-0.0],device);
            let gradients=host(&input.grad(&(sums*upstream).sum().backward()).unwrap());
            (values,gradients)
        };
        let old=evaluate(false);let new=evaluate(true);
        for (name,(new,old)) in ["values","gradients"].into_iter().zip([(&new.0,&old.0),(&new.1,&old.1)]) {
            assert_eq!(new.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
                old.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),"{name}");
        }
        for index in [0,3,8,9] {assert_eq!(new.1[index].to_bits(),0.0f32.to_bits(),"removed scatter's +0 initialization");}
        let empty=Tensor::<1>::zeros([0],device).require_grad();
        let reduction=DocumentReduction::from_groups(&[vec![],vec![]],device);
        let loss=reduction.sum(empty.clone()).sum();
        assert_eq!(host(&loss),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],device).require_grad();
        assert!(empty.grad(&(loss+anchor).backward()).is_none());
        let (documents,reduction)=DocumentReduction::grouped(&[(1,3),(0,2),(1,3),(0,1),(0,2)],device);
        assert_eq!(documents,vec![(0,1),(0,2),(1,3)]);
        assert_eq!(host(&reduction.sum(Tensor::from_data([1.0f32,2.0,4.0,8.0,16.0],device))),vec![8.0,18.0,5.0]);
        let (documents,reduction)=DocumentReduction::grouped(&[],device);
        assert!(documents.is_empty());assert_eq!(reduction.sum(Tensor::zeros([0],device)).dims(),[0]);
    }

    #[test]
    fn document_indexed_reduction_preserves_permutations_empty_groups_and_signed_zero_cpu() {
        indexed_reduction_case(&Device::ndarray().autodiff());
    }

    #[test]
    #[should_panic(expected="grouped document indices must be a permutation")]
    fn document_indexed_reduction_rejects_duplicate_positions_cpu() {
        DocumentReduction::from_groups(&[vec![0],vec![0]],&Device::ndarray());
    }

    #[test]
    #[should_panic(expected="grouped document indices must address the original term axis")]
    fn document_indexed_reduction_rejects_missing_positions_cpu() {
        DocumentReduction::from_groups(&[vec![0],vec![2]],&Device::ndarray());
    }

    fn grouped_reduction_history_case(device:&Device) {
        use burn::tensor::activation::log_softmax;
        let owner_rows=|count:usize,round:usize|(0..count).map(|term|((term+round)%2,(term*3+round)%5)).collect::<Vec<_>>();
        let prepare=|owners:&[(usize,usize)]| {
            let mut groups=std::collections::BTreeMap::<(usize,usize),Vec<usize>>::new();
            for (index,&owner) in owners.iter().enumerate() {groups.entry(owner).or_default().push(index);}
            let (documents,groups):(Vec<_>,Vec<_>)=groups.into_iter().unzip();
            let indices=groups.iter().flatten().map(|&index|index as i32).collect::<Vec<_>>();
            let mut cursor=0;let ranges=groups.iter().map(|group| {
                let first=cursor;cursor+=group.len();first..cursor
            }).collect::<Vec<_>>();
            (documents,crate::plan::int(indices,[owners.len()],device),DocumentReduction::new(&ranges,device))
        };
        let evaluate=|indexed:bool| {
            let parameter=Tensor::<1>::from_data([0.875f32],device).require_grad();
            let mut losses=Vec::new();let mut diagnostics=Vec::new();let mut input_gradients=Vec::new();
            let mut accumulated:Option<Tensor<1>>=None;
            // Separate microbatch backwards retain gradient buffers, not completed forward graphs.
            for (micro,base) in [33usize,65,129,17,7].into_iter().enumerate() {
                let mut inputs=Vec::new();let mut round_documents=Vec::new();let mut round_losses=Vec::new();
                let mut detached=Vec::new();
                for round in 0..10 {
                    let rows=base+round*3;let owners=owner_rows(rows,round);
                    let raw=(0..rows*65).map(|index|((index*13+micro*17+round*7)%101) as f32/31.0-1.5).collect::<Vec<_>>();
                    let input=Tensor::from_data(TensorData::new(raw,[rows,65]),device).require_grad();
                    let scores=input.clone()*parameter.clone().reshape([1,1]);
                    let labels=Tensor::<2>::from_data(TensorData::new((0..rows*65).map(|index|
                        if index%65==0||(index/65%2==0&&index%65==2) {1.0}else{0.0}).collect::<Vec<_>>(),[rows,65]),device);
                    let logs=log_softmax(scores,1).mask_fill(labels.equal_elem(0.0),f32::NEG_INFINITY);
                    let maximum=logs.clone().max_dim(1);
                    let ce=((logs-maximum.clone()).exp().sum_dim(1).log()+maximum).reshape([rows]).neg();
                    let (documents,means)=if indexed {
                        let (documents,reduction)=DocumentReduction::grouped(&owners,device);
                        let counts=reduction.sum(Tensor::ones([rows],device));
                        let numerator=reduction.sum(ce);
                        (documents,numerator/counts)
                    }else {
                        let (documents,indices,reduction)=prepare(&owners);
                        let counts=reduction.sum(Tensor::ones([rows],device).select(0,indices.clone()));
                        let numerator=reduction.sum(ce.select(0,indices));
                        (documents,numerator/counts)
                    };
                    detached.push(means.clone().inner().autodiff());round_documents.extend(documents);
                    round_losses.push(means);inputs.push(input);
                }
                let values=Tensor::cat(round_losses,0);
                let total=if indexed {
                    let (_,reduction)=DocumentReduction::grouped(&round_documents,device);
                    let counts=reduction.sum(Tensor::ones([round_documents.len()],device));
                    let numerator=reduction.sum(values);
                    (numerator/counts).sum()
                }else {
                    let (_,indices,reduction)=prepare(&round_documents);
                    let counts=reduction.sum(Tensor::ones([round_documents.len()],device).select(0,indices.clone()));
                    let numerator=reduction.sum(values.select(0,indices));
                    (numerator/counts).sum()
                };
                // No row, CE, sibling-count or sibling-numerator readback precedes this scalar.
                losses.extend(host(&total));
                let gradients=total.backward();
                for input in inputs {input_gradients.push(input.grad(&gradients).unwrap().reshape([input.dims().iter().product::<usize>()]));}
                let gradient=parameter.grad(&gradients).unwrap();
                accumulated=Some(match accumulated {Some(previous)=>previous+gradient,None=>gradient});
                diagnostics.extend(host(&Tensor::cat(detached,0).sum()));
            }
            (losses,host(&accumulated.unwrap()),input_gradients.iter().flat_map(host).collect::<Vec<_>>(),diagnostics)
        };
        let old=evaluate(false);let new=evaluate(true);
        for (name,(actual,reference)) in ["loss","accumulated gradient","input gradients","detached diagnostics"].into_iter()
            .zip([(&new.0,&old.0),(&new.1,&old.1),(&new.2,&old.2),(&new.3,&old.3)]) {
            assert_eq!(actual.len(),reference.len(),"{name} shape");
            let rms=(reference.iter().map(|&value|f64::from(value).powi(2)).sum::<f64>()/reference.len() as f64).sqrt();
            let mut maximum=0.0f64;
            for (index,(&actual,&reference)) in actual.iter().zip(reference).enumerate() {
                assert!(actual.is_finite()&&reference.is_finite(),"{name}[{index}] must be finite");
                let error=(f64::from(actual)-f64::from(reference)).abs();maximum=maximum.max(error);
                assert!(error<=1e-5*rms+1e-4*f64::from(reference).abs(),"{name}[{index}]: {actual} != {reference}");
            }
            eprintln!("indexed document history {name}: max_abs={maximum:.6e}");
        }
    }

    #[test]
    fn document_grouped_reduction_preserves_lazy_siblings_and_microbatch_history_cpu() {
        grouped_reduction_history_case(&Device::ndarray().autodiff());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn document_indexed_reduction_cuda_permutations_empty_groups_and_lazy_history() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();
        indexed_reduction_case(&device);
        grouped_reduction_history_case(&device);
    }
    fn entropy_zero_and_subnormal_gradients(device:&Device) {
        let raw=[0.0f32,1.0,0.0, 0.0,0.0,0.0, 0.25,0.75,0.0, 1e-20,0.0,0.0, 1e-40,0.0,0.0];
        let probability=Tensor::<2>::from_data(TensorData::new(raw.to_vec(),[5,3]),device).require_grad();
        let stored=probability.to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(stored.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
            raw.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),"stored entropy masses must preserve positive subnormals");
        let entropy=probability_entropy(probability.clone());
        let actual=host(&entropy);
        assert_eq!(&actual[..2],&[0.0,0.0]);
        for row in 0..5 {
            let expected=raw[row*3..(row+1)*3].iter().map(|&p|
                if p==0.0 {0.0}else{-f64::from(p)*f64::from(p).ln()}).sum::<f64>();
            assert!(actual[row].is_finite());
            assert!((f64::from(actual[row])-expected).abs()<=1e-6*expected.abs()+f64::from(f32::MIN_POSITIVE));
        }
        let gradients=probability.grad(&entropy.sum().backward()).expect("entropy input gradient")
            .to_data().try_to_vec_as::<f32>().unwrap();
        for (&actual,&p) in gradients.iter().zip(&raw) {
            let expected=if p==0.0 {0.0}else{-(f64::from(p).ln()+1.0)};
            assert!(actual.is_finite(),"nonfinite entropy adjoint for {p}");
            if p==0.0 {assert_eq!(actual,0.0);}
            assert!((f64::from(actual)-expected).abs()<=1e-6*(1.0+expected.abs()));
        }
    }
    fn log_subnormal_quotient_adjoints(device:&Device) {
        let values=[1e-40f32,1e-40,1e-20,1.0];
        let input=Tensor::<1>::from_data(TensorData::new(values.to_vec(),[4]),device).require_grad();
        let upstream=Tensor::<1>::from_data(TensorData::new(vec![values[0],0.0,2.0*values[2],-3.0],[4]),device);
        assert_eq!(host(&input).iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
            values.iter().map(|value|value.to_bits()).collect::<Vec<_>>(),"stored logarithm inputs must preserve positive subnormals");
        assert_eq!(host(&upstream)[0].to_bits(),values[0].to_bits(),"stored tiny upstream");
        let output=input.clone().log()*upstream;
        assert!(host(&output).iter().all(|value|value.is_finite()));
        let gradients=host(&input.grad(&output.sum().backward()).expect("log input gradient"));
        for (&actual,expected) in gradients.iter().zip([1.0,0.0,2.0,-3.0]) {
            assert!(actual.is_finite(),"finite log quotient became {actual}");
            assert!((actual-expected).abs()<1e-6,"{actual} != {expected}");
        }
    }
    #[test]
    fn exp004_probability_entropy_exact_zero_onehot_and_allzero_have_finite_gradients_cpu() {
        entropy_zero_and_subnormal_gradients(&Device::ndarray().autodiff());
    }
    #[test]
    fn exp004_log_subnormal_inputs_use_finite_quotient_adjoints_cpu() {
        log_subnormal_quotient_adjoints(&Device::ndarray().autodiff());
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_cuda_probability_entropy_subnormal_inputs_have_finite_exact_gradients() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        entropy_zero_and_subnormal_gradients(&dre_core::gpu_device().autodiff());
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_cuda_log_subnormal_inputs_use_finite_quotient_adjoints() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        log_subnormal_quotient_adjoints(&dre_core::gpu_device().autodiff());
    }
    #[test]
    fn exp004_probability_entropy_preserves_invalid_mass_errors_cpu() {
        let device=Device::ndarray();
        let input=Tensor::<2>::from_data(TensorData::new(vec![f32::NAN,0.0,0.0, -0.5,0.0,0.5],[2,3]),&device);
        assert!(host(&probability_entropy(input)).iter().all(|value|value.is_nan()),
            "entropy must not hide NaN or negative probability inputs");
    }
    #[test]
    fn exp004_binary_unknown_rows_have_finite_zero_loss_and_gradients() {
        let device=Device::ndarray().autodiff();
        let logits=Tensor::<1>::from_data(TensorData::new(vec![0.7f32,f32::NAN,-0.2,f32::INFINITY],[4]),&device).require_grad();
        let targets=KnownBinaryTargets {labels:vec![1.0,f32::NAN,0.0,f32::NAN],weights:vec![1.0,0.0,1.0,0.0]};
        let loss=binary_bce_soft_f1(logits.clone(),&targets);assert!(host(&loss.total)[0].is_finite());
        let gradients=host(&logits.grad(&loss.total.backward()).unwrap());
        assert_eq!(gradients[1],0.0);assert_eq!(gradients[3],0.0);assert!(gradients[0]<0.0&&gradients[2]>0.0);
        let unknown=Tensor::<1>::from_data(TensorData::new(vec![f32::NAN,f32::NEG_INFINITY],[2]),&device).require_grad();
        let loss=binary_bce(unknown.clone(),&KnownBinaryTargets {labels:vec![f32::NAN;2],weights:vec![0.0;2]});
        assert_eq!(host(&loss),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();
        let gradients=(loss+anchor.sum()).backward();assert!(unknown.grad(&gradients).is_none());
    }
    #[test]
    fn exp004_binary_soft_f1_has_finite_nonzero_gradients() {
        let device=Device::ndarray().autodiff();
        let logits=Tensor::<1>::from_data(TensorData::new(vec![-0.8f32,0.6,-0.3],[3]),&device).require_grad();
        let loss=binary_bce_soft_f1(logits.clone(),&KnownBinaryTargets {labels:vec![1.0,0.0,1.0],weights:vec![1.0,0.5,1.0]});
        let raw=[-0.8f32,0.6,-0.3];let labels=[1.0f64,0.0,1.0];let weights=[1.0f64,0.5,1.0];
        let probability=raw.map(|value|1.0/(1.0+(-f64::from(value)).exp()));
        let numerator=2.0*(0..3).map(|i|probability[i]*labels[i]*weights[i]).sum::<f64>()+1e-7;
        let denominator=(0..3).map(|i|weights[i]*(probability[i]+labels[i])).sum::<f64>()+1e-7;
        let expected_bce=(0..3).map(|i|weights[i]*((1.0+f64::from(raw[i]).exp()).ln()-labels[i]*f64::from(raw[i]))).sum::<f64>()/2.5;
        assert!((f64::from(host(&loss.bce)[0])-expected_bce).abs()<1e-6);
        assert!((f64::from(host(&loss.soft_f1)[0])-(1.0-numerator/denominator)).abs()<1e-6);
        let gradient=host(&logits.grad(&loss.soft_f1.backward()).unwrap());
        assert!(gradient.iter().all(|value|value.is_finite()));assert!(gradient[0]<0.0&&gradient[1]>0.0&&gradient[2]<0.0);
        for i in 0..3 {
            let expected=weights[i]*(numerator-2.0*labels[i]*denominator)/denominator.powi(2)*probability[i]*(1.0-probability[i]);
            assert!((f64::from(gradient[i])-expected).abs()<1e-6);
        }
    }
    #[test]
    fn exp004_link_components_are_transitive_and_order_independent() {
        assert_eq!(connected_components(5,[(2,1),(3,2)]),vec![0,1,1,1,4]);
        assert_eq!(connected_components(5,[(2,3),(1,2),(3,1)]),vec![0,1,1,1,4]);
    }
    #[test]
    fn exp004_binary_execution_padding_preserves_values_and_input_parameter_gradients() {
        let device=Device::ndarray().autodiff();let mut mlp=LearnedOutputMlp::new(4,&device);
        // Disable stochastic masks only in this exact execution-padding reference.
        mlp.first_dropout.prob=0.0;mlp.second_dropout.prob=0.0;
        for columns in [1,7] {
            let output=LinearConfig::new(LEARNED_OUTPUT_WIDTH,columns).init(&device);
            let evaluate=|padded:bool| {
                let input=Tensor::<2>::from_data(TensorData::new((0..12).map(|index|(index as f32-4.0)/13.0).collect::<Vec<_>>(),[3,4]),&device).require_grad();
                let logits=if padded {
                    if columns==1 {binary_output_logits(&mlp,&output,input.clone())}
                    else {output_row_logits(&mlp,&output,input.clone()).reshape([3*columns])}
                }else{output.forward(mlp.forward(input.clone())).reshape([3*columns])};
                let values=host(&logits);let weight=Tensor::<1>::from_data(TensorData::new(
                    (0..3*columns).map(|index|[0.2f32,-0.3,0.7][index%3]).collect::<Vec<_>>(),[3*columns]),&device);
                let gradients=(logits*weight).sum().backward();
                let data=|tensor:Tensor<2>|tensor.to_data().try_to_vec_as::<f32>().unwrap();
                (values,vec![data(input.grad(&gradients).unwrap()),data(mlp.first.weight.val().grad(&gradients).unwrap()),data(output.weight.val().grad(&gradients).unwrap())])
            };
            let actual=evaluate(true);let expected=evaluate(false);
            for (&actual,&expected) in actual.0.iter().zip(&expected.0) {assert!((actual-expected).abs()<1e-5);}
            for (actual,expected) in actual.1.iter().zip(&expected.1) {for (&actual,&expected) in actual.iter().zip(expected) {
                assert!(actual.is_finite()&&expected.is_finite()&&(actual-expected).abs()<2e-5+2e-4*expected.abs());
            }}
        }
        assert_eq!([0,1,3,4096].map(output_row_bucket),[1,1,4,4096]);
    }
    #[test]
    fn exp004_binary_bce_extreme_known_logits_and_zero_match_f64_values_and_gradients() {
        let device=Device::ndarray().autodiff();let raw=[-1000.0f32,-1000.0,0.0,0.0,1000.0,1000.0];
        let labels=[0.0f32,1.0,0.0,1.0,0.0,1.0];
        let logits=Tensor::<1>::from_data(TensorData::new(raw.to_vec(),[6]),&device).require_grad();
        let loss=binary_bce(logits.clone(),&KnownBinaryTargets {labels:labels.to_vec(),weights:vec![1.0;6]});
        let expected=(0..6).map(|i|{let value=f64::from(raw[i]);value.max(0.0)-value*f64::from(labels[i])+(-value.abs()).exp().ln_1p()}).sum::<f64>()/6.0;
        assert!(host(&loss)[0].is_finite());assert!((f64::from(host(&loss)[0])-expected).abs()<3e-5);
        let gradient=host(&logits.grad(&loss.backward()).unwrap());
        for i in 0..6 {
            let value=f64::from(raw[i]);
            let probability=if value>=0.0 {1.0/(1.0+(-value).exp())}else{value.exp()/(1.0+value.exp())};
            let expected=(probability-f64::from(labels[i]))/6.0;
            assert!(gradient[i].is_finite()&&(f64::from(gradient[i])-expected).abs()<1e-6,"BCE gradient {} != {expected}",gradient[i]);
        }
    }
    // Investigation oracle: exercise the real Cube kernels without intermediate readbacks.
    fn localize_document_tail_stride_dtype_history_case(device:&Device,large_grid:bool) {
        let mut row_counts=vec![1usize,2,3,5,7,9,33,65];
        if large_grid {row_counts.push(262_145);} // Cross the launcher's 65,535-block x cap.
        for rows in row_counts {
            let mut cursor=0;
            let ranges=(0..rows).map(|row| {
                let length=if rows>65 {usize::from(row%13!=0)}
                    else {[0usize,1,31,32,33,63,65,129,4097][row%9]};
                let first=cursor;cursor+=length;first..cursor
            }).collect::<Vec<_>>();
            if cursor==0 {continue;}
            let raw=(0..cursor).map(|index|((index*7%37) as f32-18.0)/64.0).collect::<Vec<_>>();
            let groups=ranges.iter().map(|range|range.clone().map(|index|cursor-1-index).collect::<Vec<_>>()).collect::<Vec<_>>();
            let upstream=(0..rows).map(|row|(row%7+1) as f32/8.0).collect::<Vec<_>>();
            let mut expected_gradient=vec![0.0f32;cursor];
            for (row,range) in ranges.iter().enumerate() {
                for index in range.clone() {expected_gradient[index]+=upstream[row];}
                for &index in &groups[row] {expected_gradient[index]+=2.0*upstream[row];}
            }
            for dtype in [DType::I32,DType::I64] {
                let mut direct=DocumentReduction::new(&ranges,device);
                let mut indexed=DocumentReduction::from_groups(&groups,device);
                for reduction in [&mut direct,&mut indexed] {
                    reduction.offsets=reduction.offsets.clone().cast(dtype);
                    reduction.owners=reduction.owners.clone().cast(dtype);
                    reduction.indices=reduction.indices.take().map(|indices|indices.cast(dtype));
                }
                for repeat in 0..3 {
                    // A non-contiguous one-dimensional view, with dirty unused interleaved lanes.
                    let storage=Tensor::<2>::from_data(TensorData::new(raw.iter()
                        .flat_map(|&value|[value,f32::NAN]).collect::<Vec<_>>(),[cursor,2]),device).require_grad();
                    let terms=storage.clone().slice([0..cursor,0..1]).reshape([cursor]);
                    let sums=direct.sum(terms.clone());
                    let other=indexed.sum(terms*2.0+1.0);
                    let counts=indexed.sum(Tensor::ones([cursor],device));
                    let weight=Tensor::from_data(TensorData::new(upstream.clone(),[rows]),device);
                    // Keep both siblings live through a backward and allocator churn. No host read
                    // may accidentally repair a lazy producer or saved-owner lifetime beforehand.
                    let loss=(sums.clone()*weight.clone()+other.clone()*weight).sum();
                    let gradients=loss.backward();
                    let churn=Tensor::<1>::full([cursor+rows],-23.0,device).sum();
                    let actual=host(&sums);let actual_other=host(&other);let actual_counts=host(&counts);
                    let gradient=storage.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
                    for (row,range) in ranges.iter().enumerate() {
                        let expected=raw[range.clone()].iter().map(|&value|f64::from(value)).sum::<f64>();
                        let expected_other=groups[row].iter().map(|&index|f64::from(raw[index])*2.0+1.0).sum::<f64>();
                        assert_eq!(f64::from(actual[row]),expected,"direct rows={rows} row={row} {dtype:?} repeat={repeat}");
                        assert_eq!(f64::from(actual_other[row]),expected_other,"indexed rows={rows} row={row} {dtype:?} repeat={repeat}");
                        assert_eq!(actual_counts[row],groups[row].len() as f32,"empty/tail output row");
                    }
                    for index in 0..cursor {
                        assert_eq!(gradient[2*index],expected_gradient[index],"saved-owner adjoint {index}");
                        assert_eq!(gradient[2*index+1],0.0,"unused interleaved input adjoint {index}");
                    }
                    assert!(host(&churn)[0].is_finite());
                }
            }
        }
    }

    fn localize_document_binary_lazy_case(device:&Device) {
        for documents in [1usize,3,5,17] {
            let mut cursor=0;
            let ranges=(0..documents).map(|row| {
                let first=cursor;cursor+=[1usize,31,33,65,257][row%5];first..cursor
            }).collect::<Vec<_>>();
            let raw=(0..cursor).map(|index|((index*17%73) as f32-36.0)/19.0).collect::<Vec<_>>();
            let labels=(0..cursor).map(|index|f32::from(index%3==0)).collect::<Vec<_>>();
            let evaluate=|batched:bool| {
                let input=Tensor::from_data(TensorData::new(raw.clone(),[cursor]),device).require_grad();
                let parameter=Tensor::from_data([0.875f32],device).require_grad();
                let reduction=DocumentReduction::new(&ranges,device);
                let mut total=Tensor::zeros([1],device);let mut diagnostics=Vec::new();
                for round in 0..7 {
                    let logits=input.clone()*parameter.clone()+(round as f64)*0.03125;
                    let losses=if batched {
                        document_binary_loss(logits,Tensor::from_data(TensorData::new(labels.clone(),[cursor]),device),
                            Tensor::ones([cursor],device),&reduction,true).total
                    }else {
                        Tensor::cat(ranges.iter().map(|range|binary_bce_soft_f1(logits.clone().slice([range.clone()]),
                            &KnownBinaryTargets {labels:labels[range.clone()].to_vec(),weights:vec![1.0;range.len()]}).total).collect(),0)
                    };
                    diagnostics.push(losses.clone().inner().autodiff());
                    total=total+losses.sum()/7.0;
                }
                let gradients=total.clone().backward();
                [host(&total),host(&input.grad(&gradients).unwrap()),
                    host(&parameter.grad(&gradients).unwrap()),host(&Tensor::cat(diagnostics,0))]
            };
            let new=evaluate(true);let old=evaluate(false);
            for (field,(new,old)) in new.iter().zip(&old).enumerate() {
                let rms=(old.iter().map(|&value|f64::from(value).powi(2)).sum::<f64>()/old.len() as f64).sqrt();
                for (index,(&new,&old)) in new.iter().zip(old).enumerate() {
                    assert!(new.is_finite()&&old.is_finite(),"binary documents={documents} field={field} index={index}");
                    assert!((f64::from(new)-f64::from(old)).abs()<=1e-5*rms+1e-4*f64::from(old).abs(),
                        "binary documents={documents} field={field} index={index}: {new} != {old}");
                }
            }
        }
    }

    #[test]
    fn localize_document_tail_stride_dtype_history_cpu() {
        localize_document_tail_stride_dtype_history_case(&Device::ndarray().autodiff(),false);
        localize_document_binary_lazy_case(&Device::ndarray().autodiff());
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn localize_document_tail_stride_dtype_history_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        localize_document_tail_stride_dtype_history_case(&dre_core::gpu_device().autodiff(),true);
        localize_document_binary_lazy_case(&dre_core::gpu_device().autodiff());
    }
}
