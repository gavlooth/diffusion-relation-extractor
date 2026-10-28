use burn::module::Param;
use burn::prelude::*;
use diffusion_relation_extractor::RelationExtractor;

/// Control native emission through real heads while leaving source/evidence computation intact.
/// Equal relation rows across circuit states remove learned endpoint/relation coupling only
/// in this fixture; supplied relation logits still traverse the actual native circuit.
pub fn set_output_biases(model: &mut RelationExtractor, relation_bias: &[f32], device: &Device) {
    model.denoiser.relation_head.weight = Param::from_tensor(Tensor::zeros(
        model.denoiser.relation_head.weight.val().dims(), device));
    model.denoiser.relation_head.bias = Some(Param::from_tensor(Tensor::from_data(
        TensorData::new(relation_bias.to_vec(), [relation_bias.len()]), device)));
    let shape = model.denoiser.joint_circuit.relation_table.val().dims();
    assert_eq!(shape[0],relation_bias.len());
    model.denoiser.joint_circuit.relation_table = model.denoiser.joint_circuit.relation_table.clone()
        .map(|_|Tensor::zeros(shape,device));
    model.fact_output_decider.output.weight = Param::from_tensor(Tensor::zeros(
        model.fact_output_decider.output.weight.val().dims(), device));
    model.fact_output_decider.output.bias = Some(Param::from_tensor(Tensor::from_floats([8.0], device)));
    model.duplicate_fact_detector.output.weight = Param::from_tensor(Tensor::zeros(
        model.duplicate_fact_detector.output.weight.val().dims(), device));
    model.duplicate_fact_detector.output.bias = Some(Param::from_tensor(Tensor::from_floats([-8.0], device)));
    // Native output admission, not the retired duplicate scalar alone, selects groups.
    // Give distinct grounded assertions separate groups so positive CLI fixtures cover
    // every provided entity role instead of depending on random admission initialization.
    let shape = model.output_selection.admission.weight.val().dims();
    model.output_selection.admission.weight = model.output_selection.admission.weight.clone()
        .map(|_|Tensor::zeros(shape,device));
    model.output_selection.admission.bias = Some(Param::from_tensor(Tensor::from_floats(
        [0.0,0.0,0.0,-8.0,8.0],device)));
}
