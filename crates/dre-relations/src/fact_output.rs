//! Learned fact decisions from detached terminal model probabilities and real energy/geometry signals.
use burn::nn::{Linear,LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType,activation::sigmoid};
use crate::learned_output::{BinaryLoss,KnownBinaryTargets,LearnedOutputDropout,LearnedOutputMlp,LEARNED_OUTPUT_WIDTH,binary_output_logits,output_row_logits_with_dropout};

pub const FACT_ENTROPY_FEATURES:usize=11;
pub const FACT_ENERGY_TERMS:usize=5;
pub const FACT_GEOMETRY_FEATURES:usize=3;
pub const FACT_SCALAR_FEATURES:usize=27;
/// v6 prefix: hidden, relation posterior, selected spans, NONE, bytes, entropies,
/// local energies, energy terms, geometry. Never reorder this checkpoint prefix.
pub fn fact_output_v6_feature_width(hidden:usize,relations:usize)->usize {hidden+2*relations+FACT_SCALAR_FEATURES}
/// Append native-label onehot [R], then its selected posterior [1], to the v6 prefix.
pub fn fact_output_feature_width(hidden:usize,relations:usize)->usize {fact_output_v6_feature_width(hidden,relations)+relations+1}
/// Expand the input axis (Burn weight axis 0), for either weights or optimizer moments.
/// Existing entries are unchanged; every added entry is exactly zero.
pub fn expand_fact_output_v6_input(value:Tensor<2>,hidden:usize,relations:usize)->Tensor<2> {
    let [inputs,outputs]=value.dims();assert_eq!(inputs,fact_output_v6_feature_width(hidden,relations));
    let zeros=Tensor::zeros([relations+1,outputs],(&value.device(),value.dtype()));
    Tensor::cat(vec![value,zeros],0)
}

/// Rows belong to one flattened physical mode. Distribution features use probabilities, not duplicate logits.
#[derive(Debug,Clone)]
pub struct FactOutputFeatures {
    pub query_hidden:Tensor<2>,
    pub relation_probabilities:Tensor<2>,
    /// Probability of the selected 65-way option for subject and object, including a selected NONE.
    pub span_probabilities:Tensor<2>,
    /// Probability of option 64 for subject and object, independently of which option was selected.
    pub none_probabilities:Tensor<2>,
    pub byte_probabilities:Tensor<2>,
    /// Relation, subject/object option, four token and four local-byte posterior entropies, in that order.
    pub entropies:Tensor<2>,
    /// Actual native-label local energy values, with the same sign used by energy ranking.
    pub local_energy:Tensor<2>,
    /// Actual incident pair term, followed by weighted type, antisymmetry, exclusion and cardinality terms.
    pub energy_terms:Tensor<2>,
    /// ln(1+subject byte width), ln(1+object byte width), and signed ln(1+absolute byte gap).
    pub geometry:Tensor<2>,
    /// Onehot identity of the actual selected native relation, not the posterior argmax.
    pub selected_relation:Tensor<2>,
    /// Current posterior of that exact selected relation, not the maximum posterior.
    pub selected_relation_probability:Tensor<2>,
}
impl FactOutputFeatures {
    pub fn rows(&self)->usize {self.query_hidden.dims()[0]}
    pub fn select(&self,indices:Tensor<1,Int>)->Self {
        let rows=self.rows();
        let pick=|tensor:&Tensor<2>| {
            debug_assert_eq!(tensor.dims()[0],rows,"fact selector target feature rows");
            tensor.clone().select(0,indices.clone())
        };
        Self {query_hidden:pick(&self.query_hidden),relation_probabilities:pick(&self.relation_probabilities),
            span_probabilities:pick(&self.span_probabilities),none_probabilities:pick(&self.none_probabilities),
            byte_probabilities:pick(&self.byte_probabilities),entropies:pick(&self.entropies),local_energy:pick(&self.local_energy),
            energy_terms:pick(&self.energy_terms),geometry:pick(&self.geometry),
            selected_relation:pick(&self.selected_relation),selected_relation_probability:pick(&self.selected_relation_probability)}
    }
    fn detached_tensor(&self,hidden:usize,relations:usize)->Tensor<2> {
        let rows=self.rows();
        let fields=[(&self.query_hidden,hidden),(&self.relation_probabilities,relations),(&self.span_probabilities,2),
            (&self.none_probabilities,2),(&self.byte_probabilities,4),(&self.entropies,FACT_ENTROPY_FEATURES),
            (&self.local_energy,relations),(&self.energy_terms,FACT_ENERGY_TERMS),(&self.geometry,FACT_GEOMETRY_FEATURES),
            (&self.selected_relation,relations),(&self.selected_relation_probability,1)];
        for (tensor,width) in fields {assert_eq!(tensor.dims(),[rows,width],"fact feature shape");}
        let input=Tensor::cat(fields.into_iter().map(|(tensor,_)|tensor.clone().cast(DType::F32)).collect(),1);
        let autodiff=input.device().is_autodiff();let input=input.inner();
        if autodiff {input.autodiff()}else{input}
    }
}

#[derive(Config,Debug)]
pub struct FactOutputDeciderConfig {pub hidden:usize,pub relations:usize}
impl FactOutputDeciderConfig {pub fn init(&self,device:&Device)->FactOutputDecider {FactOutputDecider::new(self.hidden,self.relations,device)}}

#[derive(Module,Debug)]
pub struct FactOutputDecider {pub mlp:LearnedOutputMlp,pub output:Linear,hidden:usize,relations:usize}
impl FactOutputDecider {
    pub fn new(hidden:usize,relations:usize,device:&Device)->Self {
        assert!(hidden>0&&relations>1);
        let mut mlp=LearnedOutputMlp::new(fact_output_v6_feature_width(hidden,relations),device);
        mlp.first.weight=mlp.first.weight.map(|value|{
            let trainable=value.is_require_grad();
            expand_fact_output_v6_input(value,hidden,relations).detach().set_require_grad(trainable)
        });
        Self {mlp,output:LinearConfig::new(LEARNED_OUTPUT_WIDTH,1).init(device),hidden,relations}
    }
    pub fn forward(&self,features:&FactOutputFeatures)->Tensor<1> {
        let rows=features.rows();let device=features.query_hidden.device();
        if rows==0 {return Tensor::zeros([0],&device);}
        binary_output_logits(&self.mlp,&self.output,self.prepare_features(features))
    }
    /// Pack and detach known rows immediately, so retaining rounds does not retain feature graphs.
    pub fn prepare_features(&self,features:&FactOutputFeatures)->Tensor<2> {
        features.detached_tensor(self.hidden,self.relations)
    }
    /// Batch post-rollout known rows without retaining gradients through any Fact input.
    /// Draws were captured in their original per-round execution buckets, before the duplicate head.
    pub fn forward_rounds(&self,rounds:Vec<Tensor<2>>,draw:&LearnedOutputDropout)->Tensor<1> {
        assert!(!rounds.is_empty());
        let width=fact_output_feature_width(self.hidden,self.relations);
        for round in &rounds {assert_eq!(round.dims()[1],width);}
        let rows=rounds.iter().map(|round|round.dims()[0]).sum::<usize>();
        let input=Tensor::cat(rounds,0);
        let input=if input.device().is_autodiff() {input.inner().autodiff()}else{input};
        output_row_logits_with_dropout(&self.mlp,&self.output,input,draw).reshape([rows])
    }
    pub fn probabilities(&self,features:&FactOutputFeatures)->Tensor<1> {sigmoid(self.forward(features))}
    /// Unknown rows are removed before any feature concatenation or neural forward.
    pub fn loss(&self,features:&FactOutputFeatures,targets:&KnownBinaryTargets)->BinaryLoss {
        let prepared=targets.prepare(&features.query_hidden.device());assert_eq!(prepared.original_rows,features.rows());
        if prepared.count==0 {
            let zero=Tensor::zeros([1],&features.query_hidden.device());
            return BinaryLoss {bce:zero.clone(),soft_f1:zero.clone(),total:zero};
        }
        let selected=match &prepared.indices {Some(indices)=>features.select(indices.clone()),None=>features.clone()};
        prepared.bce_soft_f1(self.forward(&selected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn host(tensor:&Tensor<1>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
    #[test]
    fn fact_selected_label_learns_with_identical_posteriors_and_v6_zero_expansion_is_exact() {
        use burn::module::Param;
        let device=Device::ndarray().autodiff();device.seed(1922);
        let mut model=FactOutputDecider::new(4,3,&device);
        model.mlp.first_dropout.prob=0.0;model.mlp.second_dropout.prob=0.0;
        let prefix=fact_output_v6_feature_width(4,3);let width=fact_output_feature_width(4,3);
        let mut features=provided_edge_features(2,&device);
        features.relation_probabilities=Tensor::from_data([[0.0f32,0.5,0.5];2],&device).require_grad();
        features.selected_relation=Tensor::from_data([[0.0f32,1.0,0.0],[0.0,0.0,1.0]],&device).require_grad();
        features.selected_relation_probability=Tensor::full([2,1],0.5,&device).require_grad();
        let weight=model.mlp.first.weight.val();
        assert!(weight.clone().slice([prefix..width]).to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
        let mut legacy=model.mlp.clone();
        legacy.first.weight=Param::from_tensor(weight.clone().slice([0..prefix]).inner().autodiff());
        let packed=model.prepare_features(&features);
        let baseline=binary_output_logits(&legacy,&model.output,packed.slice([0..2,0..prefix]));
        let initial=model.forward(&features);
        assert_eq!(host(&initial),host(&baseline),"zero expansion must preserve the full v6 forward exactly");
        assert_eq!(host(&initial)[0],host(&initial)[1],"all legacy fields and both selected posteriors are identical");
        let loss=model.loss(&features,&KnownBinaryTargets{labels:vec![1.0,0.0],weights:vec![1.0;2]});
        let gradients=loss.total.backward();let gradient=weight.grad(&gradients).unwrap();
        let values=gradient.clone().to_data().try_to_vec_as::<f32>().unwrap();
        for selected in [1,2] {
            assert!(values[(prefix+selected)*LEARNED_OUTPUT_WIDTH..(prefix+selected+1)*LEARNED_OUTPUT_WIDTH]
                .iter().any(|value|value.abs()>1e-8),"new identity columns must train from zero");
        }
        assert!(features.selected_relation.grad(&gradients).is_none());
        assert!(features.selected_relation_probability.grad(&gradients).is_none());
        model.mlp.first.weight=Param::from_tensor((weight-gradient*0.1).inner().autodiff());
        let trained=host(&model.forward(&features));
        assert!(trained[0]>trained[1],"a real loss update must distinguish only the selected native label");
        let moment=Tensor::from_data(TensorData::new((0..prefix*2).map(|index|index as f32/17.0).collect::<Vec<_>>(),[prefix,2]),&device);
        let expanded=expand_fact_output_v6_input(moment.clone(),4,3).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(&expanded[..prefix*2],moment.to_data().try_to_vec_as::<f32>().unwrap());
        assert_eq!(&expanded[prefix*2..],&[0.0;8],"Adam moment tails must start at zero too");
    }

    fn features(device:&Device)->FactOutputFeatures {
        let tensor=|width:usize|Tensor::<2>::from_data(TensorData::new((0..2*width).map(|index|
            if index<width {0.2f32+index as f32/100.0}else{f32::NAN}).collect::<Vec<_>>(),[2,width]),device).require_grad();
        FactOutputFeatures {query_hidden:tensor(4),relation_probabilities:tensor(3),span_probabilities:tensor(2),none_probabilities:tensor(2),
            byte_probabilities:tensor(4),entropies:tensor(11),local_energy:tensor(3),energy_terms:tensor(5),geometry:tensor(3),
            selected_relation:tensor(3),selected_relation_probability:tensor(1)}
    }

    fn provided_edge_features(rows:usize,device:&Device)->FactOutputFeatures {
        let zeros=|width|Tensor::<2>::zeros([rows,width],device).require_grad();
        FactOutputFeatures {
            query_hidden:zeros(4),
            relation_probabilities:Tensor::from_data(TensorData::new(vec![0.0f32,1.0,0.0].repeat(rows),[rows,3]),device).require_grad(),
            span_probabilities:Tensor::ones([rows,2],device).require_grad(),none_probabilities:zeros(2),
            byte_probabilities:Tensor::ones([rows,4],device).require_grad(),entropies:zeros(FACT_ENTROPY_FEATURES),
            local_energy:zeros(3),energy_terms:zeros(FACT_ENERGY_TERMS),
            geometry:Tensor::from_data(TensorData::new(vec![(2.0f32).ln(),(2.0f32).ln(),0.0].repeat(rows),[rows,3]),device).require_grad(),
            selected_relation:Tensor::from_data(TensorData::new(vec![0.0f32,1.0,0.0].repeat(rows),[rows,3]),device).require_grad(),
            selected_relation_probability:Tensor::ones([rows,1],device).require_grad(),
        }
    }

    fn finite_actual_head_gradients(model:&FactOutputDecider,features:&FactOutputFeatures,label:f32,expected_probability:Option<f32>)->[bool;5] {
        let logits=model.forward(features);assert_eq!(logits.dims(),[features.rows()]);
        assert!(host(&logits).iter().all(|value|value.is_finite()),"provided edge logits must be finite");
        let probability=host(&sigmoid(logits.clone()));
        assert!(probability.iter().all(|value|value.is_finite()&&(0.0..=1.0).contains(value)));
        if let Some(expected)=expected_probability {assert!(probability.iter().all(|&value|value==expected),"edge case must reach its exact probability mass");}
        let loss=crate::learned_output::binary_bce_soft_f1(logits,&KnownBinaryTargets {
            labels:vec![label;features.rows()],weights:vec![1.0;features.rows()]});
        for value in [&loss.bce,&loss.soft_f1,&loss.total] {assert!(host(value).iter().all(|value|value.is_finite()));}
        let gradients=loss.total.backward();
        macro_rules! finite {
            ($name:literal,$tensor:expr)=>{{
                let tensor=$tensor;
                let values=tensor.grad(&gradients).expect(concat!("missing actual head gradient: ",$name))
                    .to_data().try_to_vec_as::<f32>().unwrap();
                assert!(values.iter().all(|value|value.is_finite()),concat!("nonfinite actual head gradient: ",$name));
                values.iter().any(|&value|value!=0.0)
            }};
        }
        let first=finite!("first weight",model.mlp.first.weight.val());
        let first_bias=finite!("first bias",model.mlp.first.bias.as_ref().unwrap().val());
        finite!("first norm gamma",model.mlp.first_norm.gamma.val());
        finite!("first norm beta",model.mlp.first_norm.beta.as_ref().unwrap().val());
        let second=finite!("second weight",model.mlp.second.weight.val());
        finite!("second bias",model.mlp.second.bias.as_ref().unwrap().val());
        finite!("second norm gamma",model.mlp.second_norm.gamma.val());
        finite!("second norm beta",model.mlp.second_norm.beta.as_ref().unwrap().val());
        let output=finite!("output weight",model.output.weight.val());
        let output_bias=finite!("output bias",model.output.bias.as_ref().unwrap().val());
        for input in [&features.query_hidden,&features.relation_probabilities,&features.span_probabilities,
            &features.none_probabilities,&features.byte_probabilities,&features.entropies,&features.local_energy,
            &features.energy_terms,&features.geometry,&features.selected_relation,&features.selected_relation_probability] {
            assert!(input.grad(&gradients).is_none(),"edge-case feature inputs remain detached");
        }
        [first,second,output,first_bias,output_bias]
    }
    #[test]
    fn exp004_fact_loss_selects_unknown_before_mlp_and_detaches_all_inputs() {
        let device=Device::ndarray().autodiff();let model=FactOutputDecider::new(4,3,&device);let features=features(&device);
        let loss=model.loss(&features,&KnownBinaryTargets {labels:vec![1.0,f32::NAN],weights:vec![1.0,0.0]});
        assert!(host(&loss.total)[0].is_finite());let gradients=loss.total.backward();
        for input in [&features.query_hidden,&features.relation_probabilities,&features.local_energy,&features.geometry,
            &features.selected_relation,&features.selected_relation_probability] {
            assert!(input.grad(&gradients).is_none(),"fact inputs must be detached");
        }
        assert!(model.output.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap().iter().any(|value|value.abs()>1e-8));
    }
    #[test]
    fn exp004_fact_all_unknown_skips_nonfinite_neural_inputs() {
        let device=Device::ndarray().autodiff();let model=FactOutputDecider::new(4,3,&device);let features=features(&device);
        let loss=model.loss(&features,&KnownBinaryTargets {labels:vec![f32::NAN;2],weights:vec![0.0;2]});
        assert_eq!(host(&loss.total),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();
        let gradients=(loss.total+anchor.sum()).backward();assert!(features.query_hidden.grad(&gradients).is_none());
        assert!(model.output.weight.val().grad(&gradients).is_none());
    }

    #[test]
    fn exp004_fact_provided_onehot_and_zero_features_have_finite_actual_head_gradients() {
        let device=Device::ndarray().autodiff();device.seed(1919);
        let model=FactOutputDecider::new(4,3,&device);
        // Three real rows exercise the fourth zero execution row without assigning it a loss target.
        let features=provided_edge_features(3,&device);
        let flags=finite_actual_head_gradients(&model,&features,1.0,None);
        assert!(flags[0]&&flags[1]&&flags[2],"all learned projection weights must receive actual nonzero gradients");
        assert_eq!(model.mlp.first_dropout.prob,0.1);assert_eq!(model.mlp.second_dropout.prob,0.1);
    }

    #[test]
    fn exp004_fact_zero_layer_interiors_have_finite_actual_parameter_gradients() {
        let device=Device::ndarray().autodiff();device.seed(1920);
        let mut model=FactOutputDecider::new(4,3,&device);
        // This parameter point places both GELU/LayerNorm interiors at zero without changing their operations.
        model.mlp.first.weight=burn::module::Param::from_tensor(
            Tensor::zeros(model.mlp.first.weight.val().dims(),&device).require_grad());
        model.mlp.first.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([LEARNED_OUTPUT_WIDTH],&device).require_grad()));
        model.mlp.second.bias=Some(burn::module::Param::from_tensor(Tensor::zeros([LEARNED_OUTPUT_WIDTH],&device).require_grad()));
        let flags=finite_actual_head_gradients(&model,&provided_edge_features(3,&device),1.0,None);
        assert!(flags[0]&&flags[3]&&flags[4],"zero-interior case must backpropagate through the actual hidden layers");
    }

    #[test]
    fn exp004_fact_zero_prediction_and_zero_positive_mass_have_finite_actual_head_gradients() {
        let device=Device::ndarray().autodiff();
        for (case,(bias,label,probability)) in [(-1000.0f32,1.0,0.0),(1000.0,0.0,1.0),(-1000.0,0.0,0.0)].into_iter().enumerate() {
            device.seed(1921+case as u64);
            let mut model=FactOutputDecider::new(4,3,&device);
            model.output.bias=Some(burn::module::Param::from_tensor(
                Tensor::full([1],bias,&device).require_grad()));
            let flags=finite_actual_head_gradients(&model,&provided_edge_features(3,&device),label,Some(probability));
            if probability==label {assert!(flags.iter().all(|&value|!value),"correct saturated negatives have zero finite gradients");}
            else {assert!(flags[0]&&flags[1]&&flags[2]&&flags[4],"known errors must still train actual hidden/output weights");}
        }
    }

    #[test]
    fn exp004_fact_empty_rows_have_empty_outputs_and_no_parameter_gradients() {
        let device=Device::ndarray().autodiff();let model=FactOutputDecider::new(4,3,&device);
        let features=provided_edge_features(0,&device);
        assert!(host(&model.forward(&features)).is_empty());assert!(host(&model.probabilities(&features)).is_empty());
        let loss=model.loss(&features,&KnownBinaryTargets::default());
        assert_eq!(host(&loss.bce),vec![0.0]);assert_eq!(host(&loss.soft_f1),vec![0.0]);assert_eq!(host(&loss.total),vec![0.0]);
        let anchor=Tensor::<1>::ones([1],&device).require_grad();let gradients=(loss.total+anchor.sum()).backward();
        macro_rules! absent {($tensor:expr)=>{assert!($tensor.grad(&gradients).is_none());};}
        absent!(model.mlp.first.weight.val());absent!(model.mlp.first.bias.as_ref().unwrap().val());
        absent!(model.mlp.first_norm.gamma.val());absent!(model.mlp.first_norm.beta.as_ref().unwrap().val());
        absent!(model.mlp.second.weight.val());absent!(model.mlp.second.bias.as_ref().unwrap().val());
        absent!(model.mlp.second_norm.gamma.val());absent!(model.mlp.second_norm.beta.as_ref().unwrap().val());
        absent!(model.output.weight.val());absent!(model.output.bias.as_ref().unwrap().val());
        assert!(features.query_hidden.grad(&gradients).is_none());
    }
    #[test]
    fn a5_fact_posthoc_packed_rows_exclude_unknown_features_and_detach_all_inputs_cpu() {
        use crate::learned_output::{DocumentRoundReduction,LearnedOutputDropout,output_row_dropout};
        let device=Device::ndarray().autodiff();let model=FactOutputDecider::new(4,3,&device);
        let features=features(&device);
        let targets=KnownBinaryTargets {labels:vec![1.0,f32::NAN],weights:vec![1.0,0.0]}.prepare(&device);
        let known=features.select(targets.indices.unwrap());
        let mut rounds=Vec::new();let mut draws=Vec::new();
        for _ in 0..7 {
            rounds.push(model.prepare_features(&known));
            draws.push(output_row_dropout(&model.mlp,&model.output,1,&device));
        }
        let logits=model.forward_rounds(rounds,&LearnedOutputDropout::cat(draws));
        assert_eq!(logits.dims(),[7]);assert!(host(&logits).iter().all(|value|value.is_finite()));
        let targets=KnownBinaryTargets {labels:vec![1.0;7],weights:vec![1.0;7]}.prepare(&device);
        let owners=(0..7).map(|round|(round,0,0)).collect::<Vec<_>>();
        let reduction=DocumentRoundReduction::new(&owners,&[1.0;7],&device);
        let loss=targets.document_round_bce_soft_f1(logits,&reduction);
        assert!(host(&loss.total).iter().all(|value|value.is_finite()));
        let gradients=loss.total.backward();
        assert!(model.mlp.first.weight.val().grad(&gradients).is_some());
        assert!(model.output.weight.val().grad(&gradients).is_some());
        for input in [&features.query_hidden,&features.relation_probabilities,&features.span_probabilities,&features.none_probabilities,
            &features.byte_probabilities,&features.entropies,&features.local_energy,&features.energy_terms,&features.geometry,
            &features.selected_relation,&features.selected_relation_probability] {
            assert!(input.grad(&gradients).is_none(),"all packed Fact fields remain detached, including unknown NaN rows");
        }
    }
}
