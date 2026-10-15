//! Jointly learned six-field remasking and slot settlement for the eight-round EXP-004 chain.
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{DType, activation::{sigmoid, softmax}};
use crate::learned_output::{KnownBinaryTargets, LearnedOutputMlp, LEARNED_OUTPUT_WIDTH,
    binary_bce, output_row_logits, probability_entropy};
use crate::pointer::{PointerState, PointerStepOutput};

pub const REMASK_FIELDS: usize = 6;
pub const REFINEMENT_ROUNDS: usize = 8;
pub const REMASK_FACTORS: usize = 11;
pub const REMASK_FEATURES: usize = 90;
const SUMMARY_WIDTH: usize = 6;
const FACTOR_FIELDS:[usize;REMASK_FACTORS]=[0,1,1,2,2,3,3,4,4,5,5];

/// Field order is relation, subject start/end, object start/end, evidence.
/// Relation has one factor; boundaries have token/byte factors; evidence has start/end factors.
#[derive(Debug, Clone)]
pub struct RemaskFrame {
    pub factors: [Tensor<3>; REMASK_FACTORS],
    choices: Tensor<3, Int>,
    none: [Option<usize>; REMASK_FACTORS],
}
impl RemaskFrame {
    /// Raw current head probabilities, with supplied boundary values fixed exactly.
    /// No second neural byte prediction or terminal output head is evaluated here.
    pub fn from_output(output: &PointerStepOutput, observed: &PointerState,
        no_relation: usize, none_token: usize, valid: &Tensor<2>) -> Self {
        let [b, m, byte_classes] = output.pointers.byte[0].dims();
        let device = output.hidden.device();
        assert_eq!(valid.dims(), [b, m]);
        let invalid = valid.clone().lower_elem(0.5).unsqueeze_dim(2);
        let normalize = |logits: &Tensor<3>| softmax(
            logits.clone().cast(DType::F32).mask_fill(invalid.clone(), 0.0), 2)
            .mask_fill(invalid.clone(), 0.0);
        let bytes = Tensor::<1, Int>::arange(0..byte_classes as i64, &device)
            .reshape([1, 1, byte_classes]).expand([b, m, byte_classes]);
        let token: [Tensor<3>; 4] = std::array::from_fn(|field| {
            let fixed = observed.observed.clone().slice([0..b, 0..m, field..field + 1]).greater_elem(0.5);
            normalize(&output.pointers.token[field].clone().mask_fill(fixed.clone(),0.0))
                .mask_where(fixed.expand(observed.token[field].dims()), observed.token[field].clone()).mask_fill(invalid.clone(), 0.0)
        });
        let byte: [Tensor<3>; 4] = std::array::from_fn(|field| {
            let fixed = observed.observed.clone().slice([0..b, 0..m, field..field + 1]).greater_elem(0.5);
            let offsets = observed.observed_offsets.clone().slice([0..b, 0..m, field..field + 1])
                .expand([b, m, byte_classes]);
            let one_hot = bytes.clone().equal(offsets).float();
            normalize(&output.pointers.byte[field].clone().mask_fill(fixed.clone(),0.0))
                .mask_where(fixed.expand([b, m, byte_classes]), one_hot).mask_fill(invalid.clone(), 0.0)
        });
        // Cache the actual raw-head choices once. In particular, byte heads use raw token-logit argmax;
        // taking argmax after rounded softmax probabilities could break that tie correspondence.
        let choice = |logits: &Tensor<3>| logits.clone().cast(DType::F32).mask_fill(invalid.clone(), 0.0).argmax(2);
        let token_choices: [Tensor<3, Int>; 4] = std::array::from_fn(|field| {
            let fixed = observed.observed.clone().slice([0..b, 0..m, field..field + 1]).greater_elem(0.5);
            choice(&output.pointers.token[field].clone().mask_fill(fixed.clone(),0.0))
                .mask_where(fixed, observed.token[field].clone().argmax(2))
        });
        let byte_choices: [Tensor<3, Int>; 4] = std::array::from_fn(|field| {
            let fixed = observed.observed.clone().slice([0..b, 0..m, field..field + 1]).greater_elem(0.5);
            choice(&output.pointers.byte[field].clone().mask_fill(fixed.clone(),0.0)).mask_where(fixed,
                observed.observed_offsets.clone().slice([0..b, 0..m, field..field + 1]))
        });
        let choices = Tensor::cat(vec![choice(&output.annotations.relation),
            token_choices[0].clone(), byte_choices[0].clone(), token_choices[1].clone(), byte_choices[1].clone(),
            token_choices[2].clone(), byte_choices[2].clone(), token_choices[3].clone(), byte_choices[3].clone(),
            choice(&output.annotations.evidence_start), choice(&output.annotations.evidence_end)], 2)
            .mask_fill(invalid.clone(), 0);
        Self {
            factors: [normalize(&output.annotations.relation),
                token[0].clone(), byte[0].clone(), token[1].clone(), byte[1].clone(),
                token[2].clone(), byte[2].clone(), token[3].clone(), byte[3].clone(),
                normalize(&output.annotations.evidence_start), normalize(&output.annotations.evidence_end)],
            choices,
            none: [Some(no_relation), Some(none_token), None, Some(none_token), None,
                Some(none_token), None, Some(none_token), None, None, None],
        }
    }

    /// One integer transfer can retain every round's exact categorical choices.
    /// Order: R, SS-token/byte, SE-token/byte, OS-token/byte, OE-token/byte, E-start/end.
    pub fn argmaxes(&self) -> Tensor<3, Int> {
        self.choices.clone()
    }

    pub fn select(&self, indices: &Tensor<1, Int>) -> Self {
        let [b, m, width] = self.choices.dims();
        debug_assert_eq!(width,REMASK_FACTORS);
        debug_assert!(indices.dims()[0]<=b*m);
        debug_assert!(self.factors.iter().all(|factor|factor.dims()[..2]==[b,m]));
        let choices = self.choices.clone().reshape([b * m, width]).select(0, indices.clone()).unsqueeze_dim(0);
        Self {factors: self.factors.each_ref().map(|factor| {
            let [b, m, width] = factor.dims();
            factor.clone().reshape([b * m, width]).select(0, indices.clone()).unsqueeze_dim(0)
        }), choices, none: self.none}
    }

    /// Update only active posterior-history rows; stopped rows are not normalized or summarized again.
    pub fn scatter(&self, previous: Option<&Self>, indices: &Tensor<1, Int>, b: usize, m: usize) -> Self {
        let count = indices.dims()[0];
        debug_assert!(count<=b*m);
        debug_assert_eq!(self.choices.dims(),[1,count,REMASK_FACTORS]);
        debug_assert!(self.factors.iter().all(|factor|factor.dims()[..2]==[1,count]));
        if let Some(previous)=previous {
            debug_assert_eq!(previous.choices.dims(),[b,m,REMASK_FACTORS]);
            debug_assert!(previous.factors.iter().zip(&self.factors).all(|(old,new)|old.dims()==[b,m,new.dims()[2]]));
        }
        let old_choices = previous.map(|previous| previous.choices.clone())
            .unwrap_or_else(|| Tensor::<3, Int>::zeros([b, m, REMASK_FACTORS], &self.choices.device()));
        let choices = old_choices.reshape([b * m, REMASK_FACTORS]).select_assign(0, indices.clone(),
            self.choices.clone().reshape([count, REMASK_FACTORS]), burn::tensor::IndexingUpdateOp::Assign)
            .reshape([b, m, REMASK_FACTORS]);
        Self {factors: std::array::from_fn(|field| {
            let width = self.factors[field].dims()[2];
            let old = previous.map(|previous| previous.factors[field].clone())
                .unwrap_or_else(|| Tensor::zeros([b, m, width], &self.factors[field].device()));
            old.reshape([b * m, width]).select_assign(0, indices.clone(),
                self.factors[field].clone().reshape([count, width]), burn::tensor::IndexingUpdateOp::Assign)
                .reshape([b, m, width])
        }), choices, none: self.none}
    }

    pub fn detached(&self) -> Self {
        Self {factors: self.factors.each_ref().map(|factor| factor.clone().inner().autodiff()),
            choices: self.choices.clone(), none: self.none}
    }

    /// Six ordered fields × two factors × six statistics (72), twelve fact summaries,
    /// and six observed-field flags. Relation's absent second factor is exactly zero.
    pub fn features(&self, previous: Option<&Self>, observed: &Tensor<3>) -> Tensor<3> {
        let [b, m, _] = self.factors[0].dims();
        assert_eq!(observed.dims(), [b, m, REMASK_FIELDS]);
        let device = observed.device();
        let changed = previous.map(|previous| self.choices.clone().equal(previous.choices.clone()).bool_not().float())
            .unwrap_or_else(|| Tensor::zeros([b, m, REMASK_FACTORS], &device));
        let supplied=Tensor::<1>::from_floats([1.0,1.0,0.0,0.0,0.0,0.0],&device)
            .reshape([1,1,SUMMARY_WIDTH]).expand([b,m,SUMMARY_WIDTH]);
        let summaries: Vec<_> = self.factors.iter().enumerate().map(|(factor, probability)| {
            let summary=factor_summary(probability, previous.map(|frame| &frame.factors[factor]), self.none[factor],
                changed.clone().slice([0..b, 0..m, factor..factor + 1]));
            let field=FACTOR_FIELDS[factor];
            let fixed=observed.clone().slice([0..b,0..m,field..field+1]).greater_elem(0.5);
            summary.mask_where(fixed.expand([b,m,SUMMARY_WIDTH]),supplied.clone())
        }).collect();
        let mut ordered = Vec::with_capacity(REMASK_FIELDS * 2);
        ordered.push(summaries[0].clone());
        ordered.push(Tensor::zeros([b, m, SUMMARY_WIDTH], &device));
        ordered.extend(summaries[1..].iter().cloned());
        let ordered = Tensor::cat(ordered, 2);
        let all: Tensor<4> = Tensor::cat(summaries.clone(), 2).reshape([b, m, REMASK_FACTORS, SUMMARY_WIDTH]);
        let mean = all.clone().mean_dim(2).reshape([b, m, SUMMARY_WIDTH]);
        let minimum = all.clone().min_dim(2).reshape([b, m, SUMMARY_WIDTH]);
        let maximum = all.max_dim(2).reshape([b, m, SUMMARY_WIDTH]);
        let column = |values: &Tensor<3>, index: usize| values.clone().slice([0..b, 0..m, index..index + 1]);
        let product = summaries.iter().fold(Tensor::ones([b, m, 1], &device),
            |product, values| product * column(values, 0));
        let fact = Tensor::cat(vec![product, column(&minimum, 0), column(&minimum, 1),
            column(&mean, 2), column(&maximum, 2), column(&maximum, 3),
            column(&mean, 3).mul_scalar(REMASK_FACTORS as f64), column(&mean, 4), column(&maximum, 4),
            column(&mean, 5), column(&maximum, 5), observed.clone().mean_dim(2)], 2);
        Tensor::cat(vec![ordered, fact, observed.clone()], 2)
    }
}

fn factor_summary(probability: &Tensor<3>, previous: Option<&Tensor<3>>, none: Option<usize>, changed: Tensor<3>) -> Tensor<3> {
    let [b, m, width] = probability.dims();
    let device = probability.device();
    let (top, margin) = if width == 1 {
        (probability.clone(), probability.clone())
    } else {
        let top = probability.clone().topk(2, 2);
        let first = top.clone().slice([0..b, 0..m, 0..1]);
        (first.clone(), first - top.slice([0..b, 0..m, 1..2]))
    };
    let entropy = probability_entropy(probability.clone().reshape([b * m, width])).reshape([b, m, 1]);
    let none = none.map(|index| {
        assert!(index < width);
        probability.clone().slice([0..b, 0..m, index..index + 1])
    }).unwrap_or_else(|| Tensor::zeros([b, m, 1], &device));
    let distance = match previous {
        Some(previous) => {
            assert_eq!(probability.dims(), previous.dims());
            (probability.clone() - previous.clone()).abs().sum_dim(2)
        }
        None => Tensor::zeros([b, m, 1], &device),
    };
    Tensor::cat(vec![top, margin, entropy, none, distance, changed], 2)
}

/// Only the four supplied boundary fields can be observed in the current production contract.
pub fn observed_fields(pointers: &PointerState) -> Tensor<3> {
    let [b, m, _] = pointers.observed.dims();
    let zero = Tensor::zeros([b, m, 1], &pointers.observed.device());
    Tensor::cat(vec![zero.clone(), pointers.observed.clone(), zero], 2)
}

#[derive(Debug, Clone)]
pub struct RemaskOutput {
    pub field_logits: Tensor<3>,
    pub settled_logits: Tensor<2>,
}
#[derive(Debug, Clone)]
pub struct RemaskDecisions {
    /// Effective decisions after masking supplied fields and inactive/padded slots.
    pub remasked: Tensor<3>,
    pub settled: Tensor<2>,
}
impl RemaskOutput {
    pub fn decisions(&self, observed: &Tensor<3>, active: &Tensor<2>) -> RemaskDecisions {
        let [b, m, fields] = self.field_logits.dims();
        assert_eq!(fields, REMASK_FIELDS);
        assert_eq!(observed.dims(), [b, m, fields]);
        assert_eq!(active.dims(), [b, m]);
        let active = active.clone().greater_elem(0.5);
        let remasked = self.field_logits.clone().greater_equal_elem(0.0)
            .bool_and(observed.clone().lower_elem(0.5))
            .bool_and(active.clone().unsqueeze_dim::<3>(2).expand([b, m, fields])).float();
        let settled = self.settled_logits.clone().greater_equal_elem(0.0).bool_and(active).float();
        RemaskDecisions {remasked, settled}
    }
    pub fn probabilities(&self) -> (Tensor<3>, Tensor<2>) {
        (sigmoid(self.field_logits.clone()), sigmoid(self.settled_logits.clone()))
    }
    pub fn slot_view(&self, row: usize, slots: std::ops::Range<usize>) -> Self {
        let [batch,queries,_]=self.field_logits.dims();
        debug_assert!(row<batch&&slots.start<=slots.end&&slots.end<=queries);
        Self {field_logits: self.field_logits.clone().slice([row..row + 1, slots.clone()]),
            settled_logits: self.settled_logits.clone().slice([row..row + 1, slots])}
    }
}

#[derive(Debug, Clone)]
pub struct RemaskEvaluation {
    pub frame: RemaskFrame,
    pub features: Tensor<3>,
    pub observed: Tensor<3>,
    pub remask: RemaskOutput,
    pub decisions: RemaskDecisions,
}

#[derive(Module, Debug)]
pub struct RemaskDecider {
    pub mlp: LearnedOutputMlp,
    pub output: Linear,
    pub round_embedding: Embedding,
    hidden: usize,
}
impl RemaskDecider {
    pub fn new(hidden: usize, rounds: usize, device: &Device) -> Self {
        assert!(hidden > 0);
        assert_eq!(rounds, REFINEMENT_ROUNDS, "EXP-004 uses exactly eight rounds");
        Self {mlp: LearnedOutputMlp::new(hidden + REMASK_FEATURES + LEARNED_OUTPUT_WIDTH, device),
            output: LinearConfig::new(LEARNED_OUTPUT_WIDTH, REMASK_FIELDS + 1).init(device),
            round_embedding: EmbeddingConfig::new(rounds, LEARNED_OUTPUT_WIDTH).init(device), hidden}
    }
    pub fn forward(&self, hidden: Tensor<3>, features: Tensor<3>, round: usize) -> RemaskOutput {
        assert!(round < REFINEMENT_ROUNDS);
        let [b, m, h] = hidden.dims();
        assert_eq!(h, self.hidden);
        assert_eq!(features.dims(), [b, m, REMASK_FEATURES]);
        debug_assert!(round<self.round_embedding.weight.dims()[0]&&round<=i32::MAX as usize);
        let rounds = Tensor::<2, Int>::full([b, m], round as i32, &hidden.device());
        let embedded = self.round_embedding.forward(rounds);
        let width = h + REMASK_FEATURES + LEARNED_OUTPUT_WIDTH;
        let input = Tensor::cat(vec![hidden.cast(DType::F32), features.cast(DType::F32), embedded], 2)
            .reshape([b * m, width]);
        let logits = output_row_logits(&self.mlp, &self.output, input).reshape([b, m, REMASK_FIELDS + 1]);
        RemaskOutput {field_logits: logits.clone().slice([0..b, 0..m, 0..REMASK_FIELDS]),
            settled_logits: logits.slice([0..b, 0..m, REMASK_FIELDS..REMASK_FIELDS + 1]).reshape([b, m])}
    }
    /// Shared dense-oracle/training/inference evaluation; padding is removed before normalization/MLP.
    pub fn evaluate_round(&self, output: &PointerStepOutput, pointers: &PointerState,
        previous: Option<&RemaskFrame>, no_relation: usize, none_token: usize,
        active: &Tensor<2>, round: usize) -> RemaskEvaluation {
        let invalid = active.clone().lower_elem(0.5).unsqueeze_dim(2);
        let observed = observed_fields(pointers).mask_fill(invalid.clone(), 0.0);
        let frame = RemaskFrame::from_output(output, pointers, no_relation, none_token, active);
        let features = frame.features(previous, &observed);
        let hidden = output.hidden.clone().mask_fill(invalid, 0.0);
        let remask = self.forward(hidden, features.clone(), round);
        let decisions = remask.decisions(&observed, active);
        RemaskEvaluation {frame, features, observed, remask, decisions}
    }
    /// Flat slot-major seven-way targets; unknown entries are selected out before nonlinear loss.
    /// Root training owns separate field/settled and document-level reduction.
    pub fn loss(&self, output: &RemaskOutput, targets: &KnownBinaryTargets) -> Tensor<1> {
        let [b, m, _] = output.field_logits.dims();
        let logits = Tensor::cat(vec![output.field_logits.clone(), output.settled_logits.clone().unsqueeze_dim(2)], 2)
            .reshape([b * m * (REMASK_FIELDS + 1)]);
        binary_bce(logits, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn host<const D: usize>(tensor: &Tensor<D>) -> Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}

    #[test]
    fn exp004_remask_factor_summaries_match_f64_and_observed_layout_cpu() {
        let device = Device::ndarray();
        let probability = Tensor::from_data(TensorData::new(vec![0.7f32, 0.3], [1, 1, 2]), &device);
        let previous = Tensor::from_data(TensorData::new(vec![0.6f32, 0.4], [1, 1, 2]), &device);
        let frame = RemaskFrame {factors: std::array::from_fn(|_| probability.clone()),
            choices: Tensor::<3, Int>::zeros([1, 1, REMASK_FACTORS], &device), none: [Some(1); REMASK_FACTORS]};
        let old = RemaskFrame {factors: std::array::from_fn(|_| previous.clone()),
            choices: frame.choices.clone(), none: frame.none};
        let observed = Tensor::zeros([1, 1, REMASK_FIELDS], &device);
        let features = host(&frame.features(Some(&old), &observed));
        let expected = [0.7, 0.4, -0.7f64 * 0.7f64.ln() - 0.3f64 * 0.3f64.ln(), 0.3, 0.2, 0.0];
        for (actual, expected) in features[..6].iter().zip(expected) {assert!((f64::from(*actual) - expected).abs() < 1e-6);}
        assert_eq!(&features[6..12], &[0.0; 6]);
        assert!((f64::from(features[72]) - 0.7f64.powi(11)).abs() < 1e-6);
        assert_eq!(&features[84..], &[0.0; REMASK_FIELDS]);
        assert_eq!(frame.argmaxes().to_data().try_to_vec_as::<i32>().unwrap(), vec![0; REMASK_FACTORS]);
    }

    #[test]
    fn exp004_remask_onehot_zero_singleclass_and_change_features_have_finite_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        for width in [1,2,4] {
            // Ordinary one-hot, padded zero, tied uniform and supplied one-hot/NONE rows.
            let mut current=vec![0.0f32;4*width];
            current[0]=1.0;
            current[2*width..3*width].fill(1.0/width as f32);
            current[4*width-1]=1.0;
            let mut prior=current.clone();
            prior[2*width..3*width].fill(0.0);prior[2*width]=1.0;
            prior[3*width..4*width].fill(0.0);prior[3*width]=1.0;
            let probability=Tensor::from_data(TensorData::new(current.clone(),[1,4,width]),&device).require_grad();
            let previous=Tensor::from_data(TensorData::new(prior.clone(),[1,4,width]),&device).require_grad();
            let none=[Some(width-1),Some(width-1),None,Some(width-1),None,
                Some(width-1),None,Some(width-1),None,None,None];
            let choices=|tensor:&Tensor<3>|tensor.clone().argmax(2).expand([1,4,REMASK_FACTORS]);
            let frame=RemaskFrame {factors:std::array::from_fn(|_|probability.clone()),
                choices:choices(&probability),none};
            let old=RemaskFrame {factors:std::array::from_fn(|_|previous.clone()),
                choices:choices(&previous),none};
            let observed_values=vec![
                0.0f32,0.0,0.0,0.0,0.0,0.0,
                0.0,0.0,0.0,0.0,0.0,0.0,
                0.0,1.0,1.0,1.0,1.0,0.0,
                0.0,1.0,1.0,1.0,1.0,0.0,
            ];
            let observed=Tensor::from_data(TensorData::new(observed_values.clone(),[1,4,REMASK_FIELDS]),&device);
            let features=frame.features(Some(&old),&observed);
            let actual=host(&features);
            assert!(actual.iter().all(|value|value.is_finite()),"width={width}");
            // Independent f64 reference includes all twelve aggregates, not just individual factors.
            for row in 0..4 {
                let p=&current[row*width..(row+1)*width];
                let previous=&prior[row*width..(row+1)*width];
                let mut sorted=p.iter().map(|&value|f64::from(value)).collect::<Vec<_>>();
                sorted.sort_by(|a,b|b.total_cmp(a));
                let top=sorted[0];let margin=if width==1 {top}else{top-sorted[1]};
                let entropy=p.iter().map(|&value| {
                    let value=f64::from(value);if value>0.0 {-value*value.ln()}else{0.0}
                }).sum::<f64>();
                let distance=p.iter().zip(previous).map(|(&a,&b)|(f64::from(a)-f64::from(b)).abs()).sum::<f64>();
                let changed=if row==3&&width>1 {1.0}else{0.0};
                let flags=&observed_values[row*REMASK_FIELDS..(row+1)*REMASK_FIELDS];
                let mut summaries=none.map(|none|[top,margin,entropy,none.map_or(0.0,|index|f64::from(p[index])),distance,changed]);
                for (factor,summary) in summaries.iter_mut().enumerate() {
                    let field=match factor {0=>0,1|2=>1,3|4=>2,5|6=>3,7|8=>4,_=>5};
                    if flags[field]>0.5 {*summary=[1.0,1.0,0.0,0.0,0.0,0.0];}
                }
                let mut expected=Vec::with_capacity(REMASK_FEATURES);
                expected.extend(summaries[0]);expected.extend([0.0;SUMMARY_WIDTH]);
                for summary in &summaries[1..] {expected.extend(*summary);}
                let mean=|column:usize|summaries.iter().map(|summary|summary[column]).sum::<f64>()/REMASK_FACTORS as f64;
                let maximum=|column:usize|summaries.iter().map(|summary|summary[column]).fold(f64::NEG_INFINITY,f64::max);
                let minimum=|column:usize|summaries.iter().map(|summary|summary[column]).fold(f64::INFINITY,f64::min);
                let product=summaries.iter().map(|summary|summary[0]).product::<f64>();
                let observed_fraction=flags.iter().map(|&value|f64::from(value)).sum::<f64>()/REMASK_FIELDS as f64;
                expected.extend([product,minimum(0),minimum(1),mean(2),maximum(2),
                    maximum(3),mean(3)*REMASK_FACTORS as f64,mean(4),maximum(4),mean(5),maximum(5),observed_fraction]);
                expected.extend(flags.iter().map(|&value|f64::from(value)));
                assert_eq!(expected.len(),REMASK_FEATURES);
                for (index,(&actual,expected)) in actual[row*REMASK_FEATURES..(row+1)*REMASK_FEATURES].iter().zip(expected).enumerate() {
                    assert!((f64::from(actual)-expected).abs()<2e-6,
                        "width={width} row={row} feature={index}: {actual} != {expected}");
                }
            }
            let weights=Tensor::from_data(TensorData::new((0..4*REMASK_FEATURES)
                .map(|index|1.0+(index%7) as f32/7.0).collect::<Vec<_>>(),[1,4,REMASK_FEATURES]),&device);
            let gradients=(features*weights).sum().backward();
            for (name,tensor) in [("current",&probability),("previous",&previous)] {
                let gradient=host(&tensor.grad(&gradients).expect("posterior feature gradient"));
                assert!(gradient.iter().all(|value|value.is_finite()),"{name}, width={width}");
            }
            let initial=host(&frame.features(None,&observed));
            assert!(initial.iter().all(|value|value.is_finite()));
            for row in 0..4 {for factor in 0..REMASK_FIELDS*2 {
                let first=row*REMASK_FEATURES+factor*SUMMARY_WIDTH;
                assert_eq!(&initial[first+4..first+6],&[0.0,0.0],"no history has no probability/argmax change");
            }}
        }
    }

    fn masked_softmax_subnormal_controller_gradients(device:&Device) {
        use crate::{pointer::PointerLogits,state::StepOutput};
        // A confident real query, supplied endpoints on another query, and one physical pad.
        // The 90-logit gap keeps a positive FP32 subnormal rather than an exact zero.
        let logits=|width:usize,fixed_pointer:bool| {
            let values=(0..3*width).map(|index|match index/width {
                0=>match index%width {0=>0.0,1=>-90.0,_=>f32::NEG_INFINITY},
                1 if !fixed_pointer=>-((index%width) as f32),
                _=>f32::NAN,
            }).collect::<Vec<_>>();
            Tensor::<3>::from_data(TensorData::new(values,[1,3,width]),device).require_grad()
        };
        let relation=logits(5,false);
        let token=logits(7,true);
        let byte=logits(32,true);
        let output=PointerStepOutput {
            annotations:StepOutput {relation:relation.clone(),evidence_start:logits(6,false),evidence_end:logits(6,false)},
            pointers:PointerLogits {token:std::array::from_fn(|_|token.clone()),byte:std::array::from_fn(|_|byte.clone()),
                byte_queries:std::array::from_fn(|_|Tensor::zeros([1,3,2],device))},
            hidden:Tensor::from_data(TensorData::new(vec![0.2f32,-0.1,0.3,0.4,f32::NAN,f32::NAN],[1,3,2]),device),
        };
        let observed=Tensor::from_data(TensorData::new(vec![0.0f32;4].into_iter()
            .chain([1.0;4]).chain([0.0;4]).collect::<Vec<_>>(),[1,3,4]),device);
        let mut supplied=vec![0.0f32;3*7];supplied[0]=1.0;supplied[7+2]=1.0;supplied[14+6]=1.0;
        let pointers=PointerState {token:std::array::from_fn(|_|Tensor::from_data(TensorData::new(supplied.clone(),[1,3,7]),device)),
            visibility:observed.clone(),observed,observed_offsets:Tensor::<3,Int>::zeros([1,3,4],device)};
        let active=Tensor::from_data(TensorData::new(vec![1.0f32,1.0,0.0],[1,3]),device);
        let mut head=RemaskDecider::new(2,REFINEMENT_ROUNDS,device);
        head.mlp.first_dropout.prob=0.0;head.mlp.second_dropout.prob=0.0;
        let evaluated=head.evaluate_round(&output,&pointers,None,0,6,&active,0);
        for factor in [0,1,2,9,10] {
            let probability=host(&evaluated.frame.factors[factor]);
            let tiny=probability[1];
            assert!(tiny>0.0&&tiny<1.0/f32::MAX,"fixture must produce positive reciprocal-overflow mass: {tiny}");
        }
        assert!(host(&evaluated.features).iter().all(|value|value.is_finite()));
        let mut labels=Vec::new();let mut weights=Vec::new();
        for row in 0..3 {for field in 0..REMASK_FIELDS+1 {
            labels.push(f32::from((row+field)%2==0));
            weights.push(f32::from(row<2&&(row==0||field==0||field>=5)));
        }}
        let loss=head.loss(&evaluated.remask,&KnownBinaryTargets {labels,weights});
        assert!(host(&loss).iter().all(|value|value.is_finite()));
        let gradients=loss.backward();
        for (name,input) in [("relation",&relation),("token",&token),("byte",&byte)] {
            let values=host(&input.grad(&gradients).expect("raw head gradient"));
            assert!(values.iter().all(|value|value.is_finite()),"{name} gradient contains an invalid value");
            let width=input.dims()[2];
            assert!(values[2*width..].iter().all(|&value|value==0.0),"{name} padding gradient");
            if name!="relation" {
                assert!(values[width..2*width].iter().all(|&value|value==0.0),"{name} supplied-field gradient");
            }
        }
        let output_gradient=host(&head.output.weight.val().grad(&gradients).expect("controller output gradient"));
        assert!(output_gradient.iter().all(|value|value.is_finite()));
        assert!(output_gradient.iter().any(|&value|value!=0.0));
    }

    #[test]
    fn exp004_remask_masked_softmax_subnormals_keep_controller_gradients_finite_cpu() {
        masked_softmax_subnormal_controller_gradients(&Device::ndarray().autodiff());
    }
    #[cfg(feature="cuda")]
    #[test]
    fn exp004_cuda_remask_masked_softmax_subnormals_keep_controller_gradients_finite() {
        masked_softmax_subnormal_controller_gradients(&dre_core::gpu_device().autodiff());
    }

    #[test]
    fn exp004_remask_round_embedding_changes_output_and_receives_gradients_cpu() {
        let device = Device::ndarray().autodiff();
        let mut head = RemaskDecider::new(2, REFINEMENT_ROUNDS, &device);
        head.mlp.first_dropout = burn::nn::DropoutConfig::new(0.0).init();
        head.mlp.second_dropout = burn::nn::DropoutConfig::new(0.0).init();
        let hidden = Tensor::zeros([1, 1, 2], &device);
        let features = Tensor::zeros([1, 1, REMASK_FEATURES], &device);
        let first = head.forward(hidden.clone(), features.clone(), 0);
        let second = head.forward(hidden, features, 1);
        assert!(host(&first.field_logits).iter().zip(host(&second.field_logits)).any(|(a, b)| (a - b).abs() > 1e-6));
        let loss = head.loss(&first, &KnownBinaryTargets {labels: vec![1.0; 7], weights: vec![1.0; 7]});
        let gradients = loss.backward();
        let output = host(&head.output.weight.val().grad(&gradients).unwrap());
        let round = host(&head.round_embedding.weight.val().grad(&gradients).unwrap());
        assert!(output.iter().all(|value| value.is_finite()) && output.iter().any(|value| value.abs() > 0.0));
        assert!(round.iter().all(|value| value.is_finite()) && round.iter().any(|value| value.abs() > 0.0));
    }

    #[test]
    fn exp004_remask_unknown_loss_has_no_head_gradients_cpu() {
        let device = Device::ndarray().autodiff();
        let head = RemaskDecider::new(2, REFINEMENT_ROUNDS, &device);
        let output = head.forward(Tensor::zeros([1, 1, 2], &device), Tensor::zeros([1, 1, REMASK_FEATURES], &device), 0);
        let loss = head.loss(&output, &KnownBinaryTargets {labels: vec![f32::NAN; 7], weights: vec![0.0; 7]});
        assert_eq!(host(&loss), vec![0.0]);
        let anchor = Tensor::<1>::ones([1], &device).require_grad();
        let gradients = (loss + anchor.sum()).backward();
        assert!(head.output.weight.val().grad(&gradients).is_none());
        assert!(head.round_embedding.weight.val().grad(&gradients).is_none());
    }

    #[test]
    fn exp004_remask_padded_nan_and_masked_evidence_do_not_poison_known_gradients_cpu() {
        use crate::pointer::PointerLogits;
        use crate::state::StepOutput;
        let device = Device::ndarray().autodiff();
        let head = RemaskDecider::new(2, REFINEMENT_ROUNDS, &device);
        let logits = || Tensor::from_data(TensorData::new(vec![0.2f32, -0.2, f32::NEG_INFINITY, f32::NEG_INFINITY], [1, 2, 2]), &device).require_grad();
        let source = Tensor::from_data(TensorData::new(vec![0.3f32, -0.4, 0.1, 0.2], [1, 2, 2]), &device).require_grad();
        let padding = Tensor::<3, Bool>::from_data(TensorData::new(vec![false, true], [1, 2, 1]), &device);
        let hidden = source.clone().mask_fill(padding, f32::NAN);
        let output = PointerStepOutput {annotations: StepOutput {relation: logits(), evidence_start: logits(), evidence_end: logits()},
            pointers: PointerLogits {token: std::array::from_fn(|_| logits()), byte: std::array::from_fn(|_| logits()),
                byte_queries: std::array::from_fn(|_| Tensor::zeros([1, 2, 2], &device))}, hidden};
        let pointers = PointerState {token: std::array::from_fn(|_| Tensor::full([1, 2, 2], 0.5, &device)),
            visibility: Tensor::zeros([1, 2, 4], &device), observed: Tensor::zeros([1, 2, 4], &device),
            observed_offsets: Tensor::<3, Int>::zeros([1, 2, 4], &device)};
        let valid = Tensor::from_data(TensorData::new(vec![1.0f32, 0.0], [1, 2]), &device);
        let evaluation = head.evaluate_round(&output, &pointers, None, 0, 1, &valid, 0);
        assert!(host(&evaluation.features).iter().all(|value| value.is_finite()));
        assert_eq!(&host(&evaluation.features)[REMASK_FEATURES..], &[0.0; REMASK_FEATURES]);
        let targets = KnownBinaryTargets {labels: vec![1.0; 14], weights: [vec![1.0; 7], vec![0.0; 7]].concat()};
        let loss = head.loss(&evaluation.remask, &targets);
        assert!(host(&loss)[0].is_finite());
        let gradients = loss.backward();
        let weight_gradient = host(&head.output.weight.val().grad(&gradients).unwrap());
        assert!(weight_gradient.iter().all(|value| value.is_finite()));
        let source_gradient = host(&source.grad(&gradients).unwrap());
        assert!(source_gradient.iter().all(|value| value.is_finite()));
        assert!(source_gradient[..2].iter().any(|value| value.abs() > 0.0));
        assert_eq!(&source_gradient[2..], &[0.0, 0.0]);
        let evidence_gradient = host(&output.annotations.evidence_start.grad(&gradients).unwrap());
        assert!(evidence_gradient.iter().all(|value| value.is_finite()));
        assert_eq!(&evidence_gradient[2..], &[0.0, 0.0]);
    }

    #[test]
    fn exp004_remask_observed_nan_predictions_and_padded_flags_have_finite_actual_gradients_cpu() {
        use crate::pointer::PointerLogits;
        use crate::state::StepOutput;
        let device=Device::ndarray().autodiff();
        let head=RemaskDecider::new(2,REFINEMENT_ROUNDS,&device);
        let logits=||Tensor::<3>::from_data(TensorData::new(
            vec![0.2f32,-0.2,f32::NEG_INFINITY,f32::NEG_INFINITY],[1,2,2]),&device).require_grad();
        let dirty=||Tensor::<3>::full([1,2,2],f32::NAN,&device).require_grad();
        let hidden=Tensor::<3>::from_data(TensorData::new(vec![0.3f32,-0.4,f32::NAN,f32::NAN],[1,2,2]),&device).require_grad();
        let output=PointerStepOutput {annotations:StepOutput {relation:logits(),evidence_start:logits(),evidence_end:logits()},
            pointers:PointerLogits {token:std::array::from_fn(|_|dirty()),byte:std::array::from_fn(|_|dirty()),
                byte_queries:std::array::from_fn(|_|Tensor::zeros([1,2,2],&device))},hidden:hidden.clone()};
        let pointers=PointerState {
            token:std::array::from_fn(|_|Tensor::from_data(TensorData::new(vec![1.0f32,0.0,f32::NAN,f32::NAN],[1,2,2]),&device)),
            visibility:Tensor::ones([1,2,4],&device),
            observed:Tensor::from_data(TensorData::new(vec![1.0f32,1.0,1.0,1.0,f32::NAN,f32::NAN,f32::NAN,f32::NAN],[1,2,4]),&device),
            observed_offsets:Tensor::<3,Int>::zeros([1,2,4],&device),
        };
        let active=Tensor::from_data(TensorData::new(vec![1.0f32,0.0],[1,2]),&device);
        let evaluated=head.evaluate_round(&output,&pointers,None,0,1,&active,0);
        assert!(host(&evaluated.features).iter().all(|value|value.is_finite()));
        for factor in &evaluated.frame.factors {assert!(host(factor).iter().all(|value|value.is_finite()));}
        assert_eq!(&host(&evaluated.features)[REMASK_FEATURES..],&[0.0;REMASK_FEATURES]);
        let direct=evaluated.remask.decisions(&observed_fields(&pointers),&active);
        assert_eq!(&host(&direct.remasked)[REMASK_FIELDS..],&[0.0;REMASK_FIELDS]);
        let loss=head.loss(&evaluated.remask,&KnownBinaryTargets {labels:vec![1.0;14],
            weights:vec![1.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]});
        assert!(host(&loss)[0].is_finite());
        let gradients=loss.backward();
        for tensor in output.pointers.token.iter().chain(output.pointers.byte.iter()) {
            assert!(host(&tensor.grad(&gradients).unwrap()).iter().all(|&value|value==0.0),
                "supplied predictions are excluded before normalization, not multiplied by zero afterwards");
        }
        for tensor in [&output.annotations.relation,&output.annotations.evidence_start,&output.annotations.evidence_end,&hidden] {
            let values=host(&tensor.grad(&gradients).unwrap());
            assert!(values.iter().all(|value|value.is_finite()));
            assert!(values[2..].iter().all(|&value|value==0.0));
        }
        for tensor in [head.mlp.first.weight.val(),head.mlp.second.weight.val(),head.output.weight.val()] {
            assert!(host(&tensor.grad(&gradients).unwrap()).iter().all(|value|value.is_finite()));
        }
    }

    fn provided_factor_constants_and_gradients(device:&Device) {
        use burn::module::{Module,ModuleVisitor,Param};
        const WIDTHS:[usize;REMASK_FACTORS]=[942,49,3,49,3,49,3,49,3,48,48];
        const HIDDEN:usize=512;
        let current:[Tensor<3>;REMASK_FACTORS]=std::array::from_fn(|factor| {
            let width=WIDTHS[factor];let mut values=vec![0.0f32;2*width];
            if factor>=9 {values[0]=0.25;values[1]=0.75;}else{values[0]=1.0;}
            Tensor::from_data(TensorData::new(values,[1,2,width]),device).require_grad()
        });
        let previous:[Tensor<3>;REMASK_FACTORS]=std::array::from_fn(|factor| {
            let width=WIDTHS[factor];let mut values=vec![0.0f32;2*width];
            if factor>=9 {values[0]=0.5;values[1]=0.5;}else{values[1]=1.0;}
            Tensor::from_data(TensorData::new(values,[1,2,width]),device).require_grad()
        });
        let choices=|factors:&[Tensor<3>;REMASK_FACTORS]|Tensor::cat(
            factors.iter().map(|factor|factor.clone().argmax(2)).collect(),2);
        let none=[Some(0),Some(48),None,Some(48),None,Some(48),None,Some(48),None,None,None];
        let frame=RemaskFrame {factors:current.clone(),choices:choices(&current),none};
        let old=RemaskFrame {factors:previous.clone(),choices:choices(&previous),none};
        let observed=Tensor::from_data(TensorData::new(
            vec![0.0f32,1.0,1.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0],[1,2,REMASK_FIELDS]),device);
        let features=frame.features(Some(&old),&observed);
        let values=host(&features);
        assert!(values.iter().all(|value|value.is_finite()));
        for factor in 1..=8 {
            let first=(factor+1)*SUMMARY_WIDTH;
            assert_eq!(&values[first..first+SUMMARY_WIDTH],&[1.0,1.0,0.0,0.0,0.0,0.0],
                "supplied token/byte summaries must be exact constants before aggregates");
        }
        assert_eq!(&values[REMASK_FEATURES..],&[0.0;REMASK_FEATURES]);
        let entropy=-0.25f64*0.25f64.ln()-0.75f64*0.75f64.ln();
        let expected=[0.75f64.powi(2),0.75,0.5,2.0*entropy/11.0,entropy,1.0,1.0,3.0/11.0,2.0,3.0/11.0,1.0,4.0/6.0];
        for (&actual,expected) in values[72..84].iter().zip(expected) {
            assert!((f64::from(actual)-expected).abs()<2e-6,"aggregate {actual} != {expected}");
        }
        let hidden=Tensor::from_data(TensorData::new((0..2*HIDDEN).map(|index| {
            if index<HIDDEN {(index as f32*0.17).sin()/5.0}else{0.0}
        }).collect::<Vec<_>>(),[1,2,HIDDEN]),device).require_grad();
        let head=RemaskDecider::new(HIDDEN,REFINEMENT_ROUNDS,device);
        let output=head.forward(hidden.clone(),features,0);
        assert!(host(&output.field_logits).iter().chain(host(&output.settled_logits).iter()).all(|value|value.is_finite()));
        let loss=head.loss(&output,&KnownBinaryTargets {labels:vec![1.0;14],
            weights:vec![1.0,0.0,0.0,0.0,0.0,1.0,1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]});
        assert!(host(&loss)[0].is_finite());
        let gradients=loss.backward();
        for (factor,(current,previous)) in current.iter().zip(&previous).enumerate() {
            for tensor in [current,previous] {
                let values=host(&tensor.grad(&gradients).unwrap());
                assert!(values.iter().all(|value|value.is_finite()),"factor {factor} gradient");
                assert!(values[WIDTHS[factor]..].iter().all(|&value|value==0.0),"padded factor gradient");
                if (1..=8).contains(&factor) {
                    assert!(values.iter().all(|&value|value==0.0),"supplied factor {factor} cannot use computed summaries");
                }
            }
        }
        let hidden_gradient=host(&hidden.grad(&gradients).unwrap());
        assert!(hidden_gradient.iter().all(|value|value.is_finite()));
        assert!(hidden_gradient[..HIDDEN].iter().any(|value|value.abs()>1e-8));
        assert!(hidden_gradient[HIDDEN..].iter().all(|&value|value==0.0));
        struct Finite<'a> {gradients:&'a burn::tensor::Gradients,nonzero:usize}
        impl ModuleVisitor for Finite<'_> {
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
                if let Some(gradient)=param.val().grad(self.gradients) {
                    let values=host(&gradient);assert!(values.iter().all(|value|value.is_finite()));
                    if values.iter().any(|value|value.abs()>1e-8) {self.nonzero+=1;}
                }
            }
        }
        let mut visitor=Finite {gradients:&gradients,nonzero:0};head.visit(&mut visitor);
        assert!(visitor.nonzero>0,"actual controller parameters must receive gradients");
    }

    #[test]
    fn exp004_remask_provided_factor_constants_and_gradients_cpu() {
        provided_factor_constants_and_gradients(&Device::ndarray().autodiff());
    }

    #[cfg(feature="cuda")]
    #[test]
    fn exp004_cuda_remask_provided_onehot_features_and_controller_gradients_are_finite() {
        provided_factor_constants_and_gradients(&dre_core::gpu_device().autodiff());
    }
}
