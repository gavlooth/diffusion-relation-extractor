//! Shared fixed-width learned output layers, exact known-label losses and link components.
use burn::nn::{Dropout,DropoutConfig,LayerNorm,LayerNormConfig,Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType,activation::{gelu,softplus}};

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
    mixed:bool,
}
impl LearnedOutputMlp {
    pub fn new(input_features:usize,device:&Device)->Self {
        assert!(input_features>0);
        Self {first:LinearConfig::new(input_features,LEARNED_OUTPUT_WIDTH).init(device),
            first_norm:LayerNormConfig::new(LEARNED_OUTPUT_WIDTH).init(device),first_dropout:DropoutConfig::new(0.1).init(),
            second:LinearConfig::new(LEARNED_OUTPUT_WIDTH,LEARNED_OUTPUT_WIDTH).init(device),
            second_norm:LayerNormConfig::new(LEARNED_OUTPUT_WIDTH).init(device),second_dropout:DropoutConfig::new(0.1).init(),mixed:false}
    }
    pub(crate) fn set_precision(&mut self,precision:dre_core::Precision) {
        self.mixed=precision==dre_core::Precision::Bf16Mixed;
    }
    pub fn forward(&self,input:Tensor<2>)->Tensor<2> {
        self.forward_from_first_linear(dre_core::project(&self.first,input,self.mixed))
    }
    /// Continue from the complete first-layer preactivation, including its bias.
    pub(crate) fn forward_from_first_linear(&self,first:Tensor<2>)->Tensor<2> {
        let hidden=self.first_dropout.forward(self.first_norm.forward(gelu(first)));
        self.second_dropout.forward(self.second_norm.forward(gelu(dre_core::project(&self.second,hidden,self.mixed))))
    }
}

pub fn output_row_bucket(rows:usize)->usize {
    rows.min(LEARNED_OUTPUT_CHUNK)
}
/// Score the actual rows of each tile.
pub fn output_row_logits(mlp:&LearnedOutputMlp,output:&Linear,input:Tensor<2>)->Tensor<2> {
    let rows=input.dims()[0];let device=input.device();let columns=output.weight.val().dims()[1];
    if rows==0 {return Tensor::zeros([0,columns],&device);}
    let score=|tile|dre_core::project(output,mlp.forward(tile),mlp.mixed);
    let chunk=output_row_bucket(rows);
    if rows==chunk {return score(input);}
    let mut outputs=Vec::with_capacity(rows.div_ceil(chunk));
    for first in (0..rows).step_by(chunk) {
        let end=(first+chunk).min(rows);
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
}

/// A true constant zero keeps an unsupervised head out of optimizer momentum and weight-decay updates.
pub fn zero_loss(input:Tensor<1>)->Tensor<1> {
    Tensor::zeros([1],&input.device())
}
pub fn binary_bce(logits:Tensor<1>,targets:&KnownBinaryTargets)->Tensor<1> {
    let prepared=targets.prepare(&logits.device());
    if prepared.count==0 {zero_loss(logits)}else{prepared.bce(prepared.select_logits(logits))}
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
    fn exp004_log_subnormal_inputs_use_finite_quotient_adjoints_cpu() {
        log_subnormal_quotient_adjoints(&Device::ndarray().autodiff());
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_cuda_log_subnormal_inputs_use_finite_quotient_adjoints() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        log_subnormal_quotient_adjoints(&dre_core::gpu_device().autodiff());
    }
    #[test]
    fn exp004_binary_unknown_rows_have_finite_zero_loss_and_gradients() {
        let device=Device::ndarray().autodiff();
        let logits=Tensor::<1>::from_data(TensorData::new(vec![0.7f32,f32::NAN,-0.2,f32::INFINITY],[4]),&device).require_grad();
        let targets=KnownBinaryTargets {labels:vec![1.0,f32::NAN,0.0,f32::NAN],weights:vec![1.0,0.0,1.0,0.0]};
        let loss=binary_bce(logits.clone(),&targets);assert!(host(&loss)[0].is_finite());
        let gradients=host(&logits.grad(&loss.backward()).unwrap());
        assert_eq!(gradients[1],0.0);assert_eq!(gradients[3],0.0);assert!(gradients[0]<0.0&&gradients[2]>0.0);
        let unknown=Tensor::<1>::from_data(TensorData::new(vec![f32::NAN,f32::NEG_INFINITY],[2]),&device).require_grad();
        let loss=binary_bce(unknown.clone(),&KnownBinaryTargets {labels:vec![f32::NAN;2],weights:vec![0.0;2]});
        assert_eq!(host(&loss),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();
        let gradients=(loss+anchor.sum()).backward();assert!(unknown.grad(&gradients).is_none());
    }
    #[test]
    fn exp004_link_components_are_transitive_and_order_independent() {
        assert_eq!(connected_components(5,[(2,1),(3,2)]),vec![0,1,1,1,4]);
        assert_eq!(connected_components(5,[(2,3),(1,2),(3,1)]),vec![0,1,1,1,4]);
    }
    #[test]
    fn wave5b_learned_output_keeps_three_rows_and_mixed_gradients_cpu() {
        let device=Device::cpu().autodiff();
        let mut mlp=LearnedOutputMlp {
            first:LinearConfig::new(4,4).init(&device),first_norm:LayerNormConfig::new(4).init(&device),
            first_dropout:DropoutConfig::new(0.0).init(),second:LinearConfig::new(4,4).init(&device),
            second_norm:LayerNormConfig::new(4).init(&device),second_dropout:DropoutConfig::new(0.0).init(),
            mixed:false,
        };
        mlp.set_precision(dre_core::Precision::Bf16Mixed);
        for columns in [1,7] {
            let output=LinearConfig::new(4,columns).init(&device);
            let evaluate=|tiled:bool| {
                let input=Tensor::<2>::from_data(TensorData::new((0..12).map(|index|(index as f32-4.0)/13.0).collect::<Vec<_>>(),[3,4]),&device)
                    .detach().set_require_grad(true);
                let logits=if tiled {
                    if columns==1 {binary_output_logits(&mlp,&output,input.clone())}
                    else {output_row_logits(&mlp,&output,input.clone()).reshape([3*columns])}
                }else{dre_core::project(&output,mlp.forward(input.clone()),true).reshape([3*columns])};
                assert_eq!(logits.dtype(),DType::F32);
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
        assert_eq!([0,1,3,4096,4097].map(output_row_bucket),[0,1,3,4096,4096]);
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
}
