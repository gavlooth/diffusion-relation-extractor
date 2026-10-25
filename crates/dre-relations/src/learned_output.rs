//! Shared fixed-width learned output layers, exact known-label losses and link components.
use burn::nn::{Dropout,DropoutConfig,LayerNorm,LayerNormConfig,Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType,IndexingUpdateOp,activation::{gelu,sigmoid,softplus}};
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

/// Original execution-tile dropout draws, retained in real-row order for a later batched forward.
/// Padding is discarded only after drawing; combining rounds never changes device RNG consumption.
#[derive(Debug,Clone,Default)]
pub struct LearnedOutputDropout {first:Option<Tensor<2>>,second:Option<Tensor<2>>}
impl LearnedOutputDropout {
    pub fn cat(draws:Vec<Self>)->Self {
        let join=|values:Vec<Option<Tensor<2>>>| {
            if values.iter().all(Option::is_none) {return None;}
            assert!(values.iter().all(Option::is_some),"one dropout policy per batched head");
            Some(Tensor::cat(values.into_iter().map(Option::unwrap).collect(),0))
        };
        Self {first:join(draws.iter().map(|draw|draw.first.clone()).collect()),
            second:join(draws.into_iter().map(|draw|draw.second).collect())}
    }
    pub(crate) fn slice(&self,first:usize,end:usize)->Self {
        let slice=|value:&Option<Tensor<2>>|value.as_ref().map(|value|value.clone().slice([first..end]));
        Self {first:slice(&self.first),second:slice(&self.second)}
    }
    pub(crate) fn padded(&self,rows:usize,execution:usize)->Self {
        let pad=|value:&Option<Tensor<2>>|value.as_ref().map(|value| {
            assert_eq!(value.dims(),[rows,LEARNED_OUTPUT_WIDTH]);
            if rows==execution {value.clone()}else {
                Tensor::cat(vec![value.clone(),Tensor::zeros([execution-rows,LEARNED_OUTPUT_WIDTH],&value.device())],0)
            }
        });
        Self {first:pad(&self.first),second:pad(&self.second)}
    }
}
impl LearnedOutputMlp {
    /// Materialize lazy parameters and draw in precisely the ordinary MLP's forward order.
    pub(crate) fn draw_dropout(&self,rows:usize,device:&Device)->LearnedOutputDropout {
        let draw=|layer:&Dropout| {
            if !layer.training.is_enabled()||!device.is_autodiff()||layer.prob==0.0 {return None;}
            Some(Tensor::<2>::random([rows,LEARNED_OUTPUT_WIDTH],burn::tensor::Distribution::Bernoulli(1.0-layer.prob),
                (device,self.first.weight.val().dtype())))
        };
        let _=self.first.weight.val();let _=self.first.bias.as_ref().map(|bias|bias.val());
        let _=self.first_norm.gamma.val();let _=self.first_norm.beta.as_ref().map(|beta|beta.val());
        let first=draw(&self.first_dropout);
        let _=self.second.weight.val();let _=self.second.bias.as_ref().map(|bias|bias.val());
        let _=self.second_norm.gamma.val();let _=self.second_norm.beta.as_ref().map(|beta|beta.val());
        LearnedOutputDropout {first,second:draw(&self.second_dropout)}
    }
    pub(crate) fn forward_from_first_linear_with_dropout(&self,first:Tensor<2>,draw:&LearnedOutputDropout)->Tensor<2> {
        let apply=|input:Tensor<2>,mask:&Option<Tensor<2>>,layer:&Dropout|match mask {
            Some(mask)=>(input*mask.clone())*(1.0/(1.0-layer.prob)),None=>input,
        };
        let hidden=apply(self.first_norm.forward(gelu(first)),&draw.first,&self.first_dropout);
        apply(self.second_norm.forward(gelu(self.second.forward(hidden))),&draw.second,&self.second_dropout)
    }
}

/// Capture the exact former row-bucket draws before executing another head or refinement round.
pub fn output_row_dropout(mlp:&LearnedOutputMlp,output:&Linear,rows:usize,device:&Device)->LearnedOutputDropout {
    // The ordinary scorer reads the output width before entering its first MLP tile.
    if rows>0 {let _=output.weight.val();}
    let mut draws=Vec::with_capacity(rows.div_ceil(LEARNED_OUTPUT_CHUNK));
    for first in (0..rows).step_by(LEARNED_OUTPUT_CHUNK) {
        let real=(rows-first).min(LEARNED_OUTPUT_CHUNK);
        draws.push(mlp.draw_dropout(output_row_bucket(real),device).slice(0,real));
        let _=output.weight.val();let _=output.bias.as_ref().map(|bias|bias.val());
    }
    LearnedOutputDropout::cat(draws)
}

pub fn output_row_bucket(rows:usize)->usize {
    assert!(rows<=LEARNED_OUTPUT_CHUNK);
    rows.max(1).next_power_of_two()
}
/// Keep the MLP and its projection on execution row buckets, then remove padding before any loss.
pub fn output_row_logits(mlp:&LearnedOutputMlp,output:&Linear,input:Tensor<2>)->Tensor<2> {
    output_row_logits_impl(mlp,output,input,None)
}
pub fn output_row_logits_with_dropout(mlp:&LearnedOutputMlp,output:&Linear,input:Tensor<2>,draw:&LearnedOutputDropout)->Tensor<2> {
    output_row_logits_impl(mlp,output,input,Some(draw))
}
fn output_row_logits_impl(mlp:&LearnedOutputMlp,output:&Linear,input:Tensor<2>,draw:Option<&LearnedOutputDropout>)->Tensor<2> {
    let [rows,width]=input.dims();let device=input.device();let columns=output.weight.val().dims()[1];
    if rows==0 {return Tensor::zeros([0,columns],&device);}
    let score=|tile:Tensor<2>,first:usize| {
        let count=tile.dims()[0];let bucket=output_row_bucket(count);
        debug_assert!(count>0&&count<=bucket&&bucket<=LEARNED_OUTPUT_CHUNK,"output tile rows outside execution bucket");
        debug_assert_eq!(tile.dims()[1],width,"output tile feature width");
        let tile=if count==bucket {tile}else{Tensor::cat(vec![tile,Tensor::zeros([bucket-count,width],&device)],0)};
        let hidden=match draw {
            Some(draw)=>mlp.forward_from_first_linear_with_dropout(mlp.first.forward(tile),&draw.slice(first,first+count).padded(count,bucket)),
            None=>mlp.forward(tile),
        };
        let logits=output.forward(hidden);
        debug_assert_eq!(logits.dims(),[bucket,columns],"output tile projection shape");
        if count==bucket {logits}else{logits.slice([0..count])}
    };
    if rows<=LEARNED_OUTPUT_CHUNK {return score(input,0);}
    let mut outputs=Vec::with_capacity(rows.div_ceil(LEARNED_OUTPUT_CHUNK));
    for first in (0..rows).step_by(LEARNED_OUTPUT_CHUNK) {
        let end=(first+LEARNED_OUTPUT_CHUNK).min(rows);
        debug_assert!(first<end&&end<=rows&&end-first<=LEARNED_OUTPUT_CHUNK,"output tail slice outside source rows");
        outputs.push(score(input.clone().slice([first..end]),first));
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

/// Compact live document/round segments. Empty rounds contribute neither a denominator nor a graph.
/// Row losses are already weighted; each document first averages its live rounds, then documents sum.
pub struct DocumentRoundReduction {
    groups:Tensor<1,Int>,row_scale:Tensor<1>,round_scale:Tensor<1>,count:usize,
}
impl DocumentRoundReduction {
    /// Owners are `(round, row, document)` in the known-row order used by the forward.
    pub fn new(owners:&[(usize,usize,usize)],weights:&[f32],device:&Device)->Self {
        use std::collections::BTreeMap;
        assert_eq!(owners.len(),weights.len());
        let mut mass=BTreeMap::<(usize,usize,usize),f32>::new();
        for (&owner,&weight) in owners.iter().zip(weights) {
            assert!(weight.is_finite()&&weight>0.0,"grouped losses accept only known positive-weight rows");
            *mass.entry(owner).or_default()+=weight;
        }
        let mut live=BTreeMap::<(usize,usize),usize>::new();
        for &(_,row,document) in mass.keys() {*live.entry((row,document)).or_default()+=1;}
        let ids=mass.keys().copied().enumerate().map(|(id,owner)|(owner,id)).collect::<BTreeMap<_,_>>();
        let groups=owners.iter().map(|owner|ids[owner] as i32).collect::<Vec<_>>();
        let row_scale=owners.iter().map(|owner|1.0/mass[owner]/live[&(owner.1,owner.2)] as f32).collect::<Vec<_>>();
        let round_scale=mass.keys().map(|&(_,row,document)|1.0/live[&(row,document)] as f32).collect::<Vec<_>>();
        Self {groups:crate::plan::int(groups,[owners.len()],device),
            row_scale:crate::plan::float(row_scale,[owners.len()],device),
            round_scale:crate::plan::float(round_scale,[mass.len()],device),count:mass.len()}
    }
    pub fn mean_sum(&self,weighted_rows:Tensor<1>)->Tensor<1> {
        assert_eq!(weighted_rows.dims(),self.row_scale.dims());
        if self.count==0 {return zero_loss(weighted_rows);}
        (weighted_rows*self.row_scale.clone()).sum()
    }
    fn sum_groups(&self,values:Tensor<1>)->Tensor<1> {
        Tensor::zeros([self.count],&values.device()).select_assign(0,self.groups.clone(),values,IndexingUpdateOp::Add)
    }
}
impl PreparedBinaryTargets {
    pub fn document_round_bce(&self,known_logits:Tensor<1>,reduction:&DocumentRoundReduction)->Tensor<1> {
        assert_eq!(known_logits.dims(),[self.count]);
        if self.count==0 {return zero_loss(known_logits);}
        let logits=known_logits.cast(DType::F32);
        reduction.mean_sum((softplus(logits.clone(),1.0)-logits*self.labels.clone())*self.weights.clone())
    }
    pub fn document_round_bce_soft_f1(&self,known_logits:Tensor<1>,reduction:&DocumentRoundReduction)->BinaryLoss {
        assert_eq!(known_logits.dims(),[self.count]);
        if self.count==0 {let zero=zero_loss(known_logits);return BinaryLoss {bce:zero.clone(),soft_f1:zero.clone(),total:zero};}
        let bce=self.document_round_bce(known_logits.clone(),reduction);
        let probability=sigmoid(known_logits.cast(DType::F32));
        let true_positive=reduction.sum_groups(probability.clone()*self.labels.clone()*self.weights.clone());
        let predicted=reduction.sum_groups(probability*self.weights.clone());
        let gold=reduction.sum_groups(self.labels.clone()*self.weights.clone());
        let soft_f1=((true_positive*2.0+1e-7)/(predicted+gold+1e-7)).neg()+1.0;
        let soft_f1=(soft_f1*reduction.round_scale.clone()).sum();
        BinaryLoss {total:bce.clone()+soft_f1.clone(),bce,soft_f1}
    }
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
    fn grouped_binary_f64_reference(device:&Device) {
        use std::collections::BTreeMap;
        // Unequal packed documents, a missing middle round, an unknown-only document and empty rows.
        let owners=[(0,0,0),(0,0,1),(0,0,1),(0,2,0),(1,0,0),(1,0,0),(2,0,1),(2,0,1),(2,0,1),(2,3,0)];
        let raw=[-1000.0f32,0.0,4.0,f32::NAN,-2.0,1.0,-4.0,2.0,1000.0,f32::NAN];
        let labels=[1.0f32,0.0,1.0,f32::NAN,0.0,1.0,1.0,0.0,0.0,f32::NAN];
        let weights=[0.5f32,1.0,0.25,0.0,2.0,1.0,0.5,1.0,0.25,0.0];
        let targets=KnownBinaryTargets {labels:labels.to_vec(),weights:weights.to_vec()}.prepare(device);
        let known=weights.iter().enumerate().filter_map(|(row,&weight)|(weight>0.0).then_some(row)).collect::<Vec<_>>();
        let reduction=DocumentRoundReduction::new(&known.iter().map(|&row|owners[row]).collect::<Vec<_>>(),
            &known.iter().map(|&row|weights[row]).collect::<Vec<_>>(),device);
        let leaf=Tensor::<1>::from_data(TensorData::new(raw.to_vec(),[raw.len()]),device).require_grad();
        let loss=targets.document_round_bce_soft_f1(targets.select_logits(leaf.clone()),&reduction);
        let mut groups=BTreeMap::<(usize,usize,usize),[f64;5]>::new();
        for &row in &known {
            let x=f64::from(raw[row]);let y=f64::from(labels[row]);let w=f64::from(weights[row]);
            let p=if x>=0.0 {1.0/(1.0+(-x).exp())}else{x.exp()/(1.0+x.exp())};
            let group=groups.entry(owners[row]).or_default();
            group[0]+=(x.max(0.0)-x*y+(-x.abs()).exp().ln_1p())*w;
            group[1]+=w;group[2]+=p*y*w;group[3]+=p*w;group[4]+=y*w;
        }
        let mut live=BTreeMap::<(usize,usize),usize>::new();
        for &(_,row,document) in groups.keys() {*live.entry((row,document)).or_default()+=1;}
        let mut expected_bce=0.0;let mut expected_soft=0.0;let mut expected_gradient=vec![0.0;raw.len()];
        for (&(_,row,document),&[bce,mass,tp,predicted,gold]) in &groups {
            let rounds=live[&(row,document)] as f64;
            expected_bce+=bce/mass/rounds;expected_soft+=(1.0-(2.0*tp+1e-7)/(predicted+gold+1e-7))/rounds;
        }
        for &row in &known {
            let [_,mass,tp,predicted,gold]=groups[&owners[row]];let x=f64::from(raw[row]);let y=f64::from(labels[row]);
            let w=f64::from(weights[row]);let rounds=live[&(owners[row].1,owners[row].2)] as f64;
            let p=if x>=0.0 {1.0/(1.0+(-x).exp())}else{x.exp()/(1.0+x.exp())};
            let denominator=predicted+gold+1e-7;
            expected_gradient[row]=(w*(p-y)/mass
                +w*((2.0*tp+1e-7)-2.0*y*denominator)/denominator.powi(2)*p*(1.0-p))/rounds;
        }
        // No host synchronization until after backward, including CUDA fusion execution.
        let gradients=loss.total.clone().backward();
        for (actual,expected) in [(host(&loss.bce)[0],expected_bce),(host(&loss.soft_f1)[0],expected_soft),
            (host(&loss.total)[0],expected_bce+expected_soft)] {
            assert!(actual.is_finite()&&(f64::from(actual)-expected).abs()<=3e-5+2e-6*expected.abs(),"{actual} != {expected}");
        }
        let actual=host(&leaf.grad(&gradients).unwrap());
        for (row,(&actual,&expected)) in actual.iter().zip(&expected_gradient).enumerate() {
            assert!(actual.is_finite()&&(f64::from(actual)-expected).abs()<3e-6,"grouped row {row}: {actual} != {expected}");
            if weights[row]==0.0 {assert_eq!(actual,0.0);}
        }
        let empty_targets=KnownBinaryTargets::default().prepare(device);
        let empty=Tensor::<1>::zeros([0],device).require_grad();
        let reduction=DocumentRoundReduction::new(&[],&[],device);
        let zero=empty_targets.document_round_bce_soft_f1(empty.clone(),&reduction);
        assert_eq!(host(&zero.total),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],device).require_grad();let gradients=(zero.total+anchor).backward();
        assert!(empty.grad(&gradients).is_none(),"empty heads must remain outside optimizer gradients");
    }
    #[test]
    fn a5_grouped_binary_unequal_documents_missing_rounds_unknown_and_empty_f64_cpu() {
        grouped_binary_f64_reference(&Device::ndarray().autodiff());
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn a5_grouped_binary_unequal_documents_missing_rounds_unknown_and_empty_f64_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        grouped_binary_f64_reference(&dre_core::gpu_device().autodiff());
    }

    #[test]
    fn a5_posthoc_dropout_preserves_interleaved_round_masks_rng_outputs_and_gradients_cpu() {
        // Global ndarray RNG must be isolated from every other test, including parameter initialization.
        const CHILD:&str="DRE_HEAD_DROPOUT_TEST";
        let name=concat!(module_path!(),"::a5_posthoc_dropout_preserves_interleaved_round_masks_rng_outputs_and_gradients_cpu")
            .strip_prefix(concat!(env!("CARGO_CRATE_NAME"),"::")).unwrap();
        if std::env::var(CHILD).as_deref()!=Ok(name) {
            let status=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact",name,"--nocapture","--test-threads=1"]).env(CHILD,name).status().unwrap();
            assert!(status.success());return;
        }
        use burn::module::{ModuleVisitor,Param};
        struct Collect<'a> {gradients:&'a burn::tensor::Gradients,values:Vec<Option<Vec<f32>>>}
        impl ModuleVisitor for Collect<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                self.values.push(param.val().grad(self.gradients).map(|value|value.to_data().try_to_vec_as::<f32>().unwrap()));
            }
        }
        let device=Device::ndarray().autodiff();
        for probability in [0.0,0.1] {
            let evaluate=|batched:bool| {
                device.seed(510729);
                let mut first=LearnedOutputMlp::new(4,&device);let first_output=LinearConfig::new(512,1).init(&device);
                let mut second=LearnedOutputMlp::new(4,&device);let second_output=LinearConfig::new(512,1).init(&device);
                first.first_dropout.prob=probability;first.second_dropout.prob=probability;
                second.first_dropout.prob=probability;second.second_dropout.prob=probability;
                let mut inputs=[Vec::new(),Vec::new()];let mut draws=[Vec::new(),Vec::new()];let mut outputs=[Vec::new(),Vec::new()];
                for (round,counts) in [[3,1],[0,3],[129,5],[1,0]].into_iter().enumerate() {
                    for (head,rows) in counts.into_iter().enumerate() {
                        if rows==0 {continue;}
                        let input=Tensor::<2>::from_data(TensorData::new((0..rows*4).map(|index|
                            ((index*7+round*3+head)%31) as f32/23.0-0.5).collect::<Vec<_>>(),[rows,4]),&device).require_grad();
                        let (mlp,output)=if head==0 {(&first,&first_output)}else{(&second,&second_output)};
                        if batched {draws[head].push(output_row_dropout(mlp,output,rows,&device));}
                        else {outputs[head].push(binary_output_logits(mlp,output,input.clone()));}
                        inputs[head].push(input);
                    }
                }
                if batched {
                    for head in 0..2 {
                        let (mlp,output)=if head==0 {(&first,&first_output)}else{(&second,&second_output)};
                        let input=Tensor::cat(inputs[head].clone(),0);let rows=input.dims()[0];
                        outputs[head].push(output_row_logits_with_dropout(mlp,output,input,
                            &LearnedOutputDropout::cat(std::mem::take(&mut draws[head]))).reshape([rows]));
                    }
                }
                let outputs=outputs.map(|values|Tensor::cat(values,0));
                let next=host(&Tensor::<1>::random([19],burn::tensor::Distribution::Uniform(0.0,1.0),&device));
                let values=outputs.clone().map(|value|host(&value));
                let gradients=(outputs[0].clone().square().mean()+outputs[1].clone().square().mean()).backward();
                let mut collected=Collect {gradients:&gradients,values:Vec::new()};
                first.visit(&mut collected);first_output.visit(&mut collected);second.visit(&mut collected);second_output.visit(&mut collected);
                let input_gradients=inputs.into_iter().flatten().map(|input|Some(input.grad(&gradients).unwrap()
                    .to_data().try_to_vec_as::<f32>().unwrap())).collect::<Vec<_>>();
                (values,next,collected.values,input_gradients)
            };
            let expected=evaluate(false);let actual=evaluate(true);
            assert_eq!(actual.1,expected.1,"original padded draw consumption must survive round batching");
            for (actual,expected) in actual.0.iter().zip(&expected.0) {for (&actual,&expected) in actual.iter().zip(expected) {
                assert!(actual.is_finite()&&(actual-expected).abs()<=3e-5+3e-4*expected.abs(),"{actual} != {expected}");
            }}
            for (actual,expected) in actual.2.iter().chain(&actual.3).zip(expected.2.iter().chain(&expected.3)) {
                assert_eq!(actual.is_some(),expected.is_some());
                if let (Some(actual),Some(expected))=(actual,expected) {for (&actual,&expected) in actual.iter().zip(expected) {
                    assert!(actual.is_finite()&&(actual-expected).abs()<=5e-5+8e-4*expected.abs(),"{actual} != {expected}");
                }}
            }
        }
    }
}
