use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::RelationExtractor;

pub fn set_output_biases(model: &mut RelationExtractor, relation_bias: &[f32], device: &Device) {
    model.denoiser.relation_head.weight = Param::from_tensor(Tensor::zeros(
        model.denoiser.relation_head.weight.val().dims(), device));
    model.denoiser.relation_head.bias = Some(Param::from_tensor(Tensor::from_data(
        TensorData::new(relation_bias.to_vec(), [relation_bias.len()]), device)));
    model.fact_output_decider.output.weight = Param::from_tensor(Tensor::zeros(
        model.fact_output_decider.output.weight.val().dims(), device));
    model.fact_output_decider.output.bias = Some(Param::from_tensor(Tensor::from_floats([8.0], device)));
    model.duplicate_fact_detector.output.weight = Param::from_tensor(Tensor::zeros(
        model.duplicate_fact_detector.output.weight.val().dims(), device));
    model.duplicate_fact_detector.output.bias = Some(Param::from_tensor(Tensor::from_floats([-8.0], device)));
}
