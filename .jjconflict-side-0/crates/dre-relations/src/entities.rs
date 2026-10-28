//! Mention pooling, entity pooling and directed pair features (spec §1.3, §5).
//!
//! ```text
//! ẽ_{i,m} = W_e [h_start ; h_end ; AttnPool(H_span)]          per mention, H = H_final
//! e_i     = MentionPool_m ẽ_{i,m}  (+ type embedding when the type is known)
//! p_ij    = W_p [e_i ; e_j ; e_i ⊙ e_j ; φ(i,j)]
//! φ(i,j)  = [E_dist(bucket) + E_dir(direction) ; c_i ; c_j]
//! ```
//!
//! `AttnPool` is a softmax over the span's tokens of a learned score `w_a·h_t`; `MentionPool` is a softmax over the
//! entity's mentions of a learned score `w_m·ẽ_m`. Distance and direction come from the closest mention pair of the
//! two entities; `c_i, c_j` are the entity confidences (1 for provided entities). Because the slot is ordered,
//! `[e_i ; e_j]` already changes under a swap; the direction feature keeps the textual order as well.

use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::softmax;
use dre_core::{Precision, project};

use crate::plan::{DISTANCE_BUCKETS, MENTION_POOL_ROWS, SlotTensors};

#[derive(Config, Debug)]
pub struct PairEncoderConfig {
    /// Width of `H_final`, of entity vectors and of pair features.
    #[config(default = 512)]
    pub hidden: usize,
    /// Width of the learned distance/direction part of `φ`.
    #[config(default = 64)]
    pub distance_features: usize,
    /// Number of known entity types; 0 disables type embeddings.
    #[config(default = 0)]
    pub entity_types: usize,
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
}

impl PairEncoderConfig {
    pub fn init(&self, device: &Device) -> PairEncoder {
        let h = self.hidden;
        PairEncoder {
            span_score: LinearConfig::new(h, 1).init(device),
            mention_projection: LinearConfig::new(3 * h, h).init(device),
            mention_score: LinearConfig::new(h, 1).init(device),
            type_embedding: (self.entity_types > 0).then(|| EmbeddingConfig::new(self.entity_types, h).init(device)),
            distance_embedding: EmbeddingConfig::new(DISTANCE_BUCKETS, self.distance_features).init(device),
            direction_embedding: EmbeddingConfig::new(2, self.distance_features).init(device),
            pair_projection: LinearConfig::new(3 * h + self.distance_features + 2, h).init(device),
            hidden: h,
            entity_types: self.entity_types,
            mixed: self.precision == Precision::Bf16Mixed,
        }
    }
}

#[derive(Module, Debug)]
pub struct PairEncoder {
    /// `w_a`: token score inside a mention span.
    pub span_score: Linear,
    /// `W_e`: `[3h, h]`.
    pub mention_projection: Linear,
    /// `w_m`: mention score inside an entity.
    pub mention_score: Linear,
    pub type_embedding: Option<Embedding>,
    pub distance_embedding: Embedding,
    pub direction_embedding: Embedding,
    /// `W_p`: `[3h + d_φ + 2, h]`.
    pub pair_projection: Linear,
    hidden: usize,
    entity_types: usize,
    mixed: bool,
}

/// Entity vectors and the pair features of every slot.
#[derive(Debug, Clone)]
pub struct PairFeatures {
    /// `e_i`, `[N_e, h]` in the plan's flat entity order.
    pub entities: Tensor<2>,
    /// `p_ij`, `[B, M, h]`; zero at padded slots.
    pub pairs: Tensor<3>,
}

impl PairFeatures {
    pub fn without_autodiff(&self) -> Self {
        Self { entities: self.entities.clone().inner(), pairs: self.pairs.clone().inner() }
    }
}

impl PairEncoder {
    /// `ẽ_{i,m}` for every mention, `[N_m, h]`. `h_final: [B, T, h]`.
    pub fn mentions(&self, h_final: Tensor<3>, slots: &SlotTensors) -> Tensor<2> {
        let [b, t, h] = h_final.dims();
        debug_assert_eq!([b,t],[slots.batch,slots.tokens],"mention source must retain the plan's physical axes");
        assert_eq!(h, self.hidden, "H_final width");
        let [mention_count, span] = slots.mention_token_missing.dims();
        if mention_count==0 {return Tensor::zeros([0,h],&h_final.device());}
        let h_final=match &slots.mention_source_missing {
            Some(missing)=>h_final.mask_fill(missing.clone().expand([b,t,h]),0.0),
            None=>h_final,
        };
        // Score each source token once, even when many mention spans overlap it.
        let source_scores=project(&self.span_score,h_final.clone(),self.mixed).reshape([b*t]);
        let flat = h_final.reshape([b * t, h]);
        let mut pooled=Vec::with_capacity(mention_count.div_ceil(MENTION_POOL_ROWS));
        for begin in (0..mention_count).step_by(MENTION_POOL_ROWS) {
            let end=(begin+MENTION_POOL_ROWS).min(mention_count);
            let rows=end-begin;
            // Host-padded whole tiles: no device-side mask or index concatenation.
            let indices=slots.mention_tile_tokens.clone().slice([begin*span..(begin+MENTION_POOL_ROWS)*span]);
            let missing=slots.mention_tile_missing.clone().slice([begin..begin+MENTION_POOL_ROWS,0..span]);
            let tokens=flat.clone().select(0,indices.clone()).reshape([MENTION_POOL_ROWS,span,h])
                .mask_fill(missing.clone().unsqueeze_dim::<3>(2).expand([MENTION_POOL_ROWS,span,h]),0.0);
            let scores=source_scores.clone().select(0,indices).reshape([MENTION_POOL_ROWS,span])
                .mask_fill(missing,f32::NEG_INFINITY);
            let weights=softmax(scores,1).unsqueeze_dim::<3>(2);
            pooled.push((tokens*weights).sum_dim(1).reshape([MENTION_POOL_ROWS,h]).slice([0..rows,0..h]));
        }
        let pooled=Tensor::cat(pooled,0);

        let endpoints = flat.select(0, slots.mention_boundaries.clone().reshape([mention_count * 2]))
            .reshape([mention_count, 2 * h]);
        project(&self.mention_projection, Tensor::cat(vec![endpoints, pooled], 1), self.mixed)
    }

    /// `e_i` for every entity, `[N_e, h]`, from mention vectors `[N_m, h]`.
    pub fn pool_mentions(&self, mentions: Tensor<2>, slots: &SlotTensors) -> Tensor<2> {
        let [entity_count, per_entity] = slots.entity_mention_missing.dims();
        let h = self.hidden;
        debug_assert_eq!(mentions.dims()[1],h,"mention feature width");
        debug_assert!(mentions.dims()[0]>=slots.mention_token_missing.dims()[0],"mention bank is shorter than its planned indices");
        if entity_count==0 {return Tensor::zeros([0,h],&mentions.device());}
        let gathered = mentions.select(0, slots.entity_mentions.clone()).reshape([entity_count, per_entity, h])
            .mask_fill(slots.entity_mention_missing.clone().unsqueeze_dim::<3>(2).expand([entity_count,per_entity,h]),0.0);
        let scores = project(&self.mention_score, gathered.clone(), self.mixed)
            .reshape([entity_count, per_entity])
            .mask_fill(slots.entity_mention_missing.clone(), f32::NEG_INFINITY);
        let weights = softmax(scores, 1).unsqueeze_dim::<3>(2);
        let entities = (gathered * weights).sum_dim(1).reshape([entity_count, h]);
        if let Some(kind) = slots.largest_entity_type {
            assert!(
                kind < self.entity_types,
                "entity type {kind} given but the pair encoder has {} types",
                self.entity_types
            );
        }
        match &self.type_embedding {
            Some(types) => {
                let typed = types.weight.val().select(0, slots.entity_type.clone());
                entities + typed.mask_fill(slots.entity_type_known.clone().equal_elem(0.0).expand([entity_count,h]),0.0)
            }
            None => entities,
        }
    }

    /// `p_ij` for every slot, `[B, M, h]`, from entity vectors `[N_e, h]`.
    pub fn pairs(&self, entities: Tensor<2>, slots: &SlotTensors) -> Tensor<3> {
        let (b, m, h) = (slots.batch, slots.slots_per_row, self.hidden);
        debug_assert_eq!(entities.dims()[1],h,"entity feature width");
        debug_assert!(entities.dims()[0]>=slots.entity_type.dims()[0],"entity bank is shorter than its planned indices");
        if m==0||entities.dims()[0]==0 {return Tensor::zeros([b,m,h],&entities.device());}
        let invalid=slots.slot_valid.clone().lower_elem(0.5).reshape([b*m,1]);
        let (subject, object) = slots.gather_pair_entities(entities);
        let distance = (self.distance_embedding.weight.val().select(0, slots.distance_bucket.clone())
            + self.direction_embedding.weight.val().select(0, slots.direction.clone()))
            .mask_fill(invalid.clone().expand([b*m,self.distance_embedding.weight.val().dims()[1]]),0.0);
        let product = subject.clone() * object.clone();
        let confidence=slots.confidence.clone().mask_fill(invalid.clone().expand([b*m,2]),0.0);
        let input = Tensor::cat(vec![subject, object, product, distance, confidence], 1);
        project(&self.pair_projection, input, self.mixed).reshape([b,m,h])
            .mask_fill(invalid.reshape([b,m,1]).expand([b,m,h]),0.0)
    }

    /// Entity vectors and pair features from `H_final: [B, T, h]`.
    pub fn forward(&self, h_final: Tensor<3>, slots: &SlotTensors) -> PairFeatures {
        let mentions = self.mentions(h_final, slots);
        let entities = self.pool_mentions(mentions, slots);
        let pairs = self.pairs(entities.clone(), slots);
        PairFeatures { entities, pairs }
    }
}

#[cfg(test)]
mod exp004_tests {
    use super::*;
    use crate::plan::{Candidates,DocumentEntities,Entity,SlotPlan,TokenSpan};
    use dre_core::DocumentLayout;

    fn host<const D:usize>(value:&Tensor<D>)->Vec<f32> {
        value.to_data().try_to_vec_as::<f32>().unwrap()
    }
    fn close(left:&[f32],right:&[f32]) {
        assert_eq!(left.len(),right.len());
        for (&a,&b) in left.iter().zip(right) {
            assert!(a.is_finite()&&b.is_finite());
            assert!((a-b).abs()<1e-5+1e-4*b.abs(),"{a} != {b}");
        }
    }
    fn mention_tile_reference(device:&Device) {
        let document=|tokens:usize,count:usize| {
            let mentions=(0..count).map(|index| {
                if index==0 {return TokenSpan::new(0,tokens);}
                let start=index%(tokens/2+1);
                TokenSpan::new(start,(start+1+index%tokens).min(tokens))
            }).collect();
            DocumentEntities{entities:vec![Entity::provided(mentions)]}
        };
        let layout=DocumentLayout::packed(vec![vec![67,5],vec![37],vec![]],96);
        let documents=vec![vec![document(67,65),document(5,7)],vec![document(37,59)],vec![]];
        let plan=SlotPlan::new(&layout,&documents,&Candidates::AllOrderedPairs).unwrap();
        let slots=plan.tensors(device);
        let encoder=PairEncoderConfig::new().with_hidden(8).with_distance_features(3).init(device);
        let data:Vec<_>=(0..3*96*8).map(|index|((index%101) as f32-47.0)/73.0).collect();
        let source=Tensor::<3>::from_data(TensorData::new(data.clone(),[3,96,8]),device).require_grad();
        let reference_source=Tensor::<3>::from_data(TensorData::new(data,[3,96,8]),device).require_grad();
        let actual=encoder.mentions(source.clone(),&slots);
        let [mentions,span]=slots.mention_token_missing.dims();
        assert_eq!(mentions,131,"three tiles, ending with three real rows");
        // Independent untiled expression: score the repeated gathered source values.
        let flat=reference_source.clone().reshape([3*96,8]);
        let tokens=flat.clone().select(0,slots.mention_tokens.clone()).reshape([mentions,span,8]);
        let scores=project(&encoder.span_score,tokens.clone(),false).reshape([mentions,span])
            .mask_fill(slots.mention_token_missing.clone(),f32::NEG_INFINITY);
        let pooled=(tokens*softmax(scores,1).unsqueeze_dim::<3>(2)).sum_dim(1).reshape([mentions,8]);
        let endpoints=flat.select(0,slots.mention_boundaries.clone().reshape([mentions*2])).reshape([mentions,16]);
        let reference=project(&encoder.mention_projection,Tensor::cat(vec![endpoints,pooled],1),false);
        close(&host(&actual),&host(&reference));
        let upstream=Tensor::<2>::from_data(TensorData::new(
            (0..mentions*8).map(|index|((index%31) as f32-14.25)/37.0).collect::<Vec<_>>(),[mentions,8]),device);
        let actual_gradients=(actual*upstream.clone()).sum().backward();
        let reference_gradients=(reference*upstream).sum().backward();
        let actual_source=host(&source.grad(&actual_gradients).unwrap());
        close(&actual_source,&host(&reference_source.grad(&reference_gradients).unwrap()));
        for (row,real_tokens) in [(0,72),(1,37),(2,0)] {
            assert!(actual_source[(row*96+real_tokens)*8..(row+1)*96*8].iter().all(|&value|value==0.0),
                "packed source padding and empty physical rows receive no mention gradient");
        }
        close(&host(&encoder.span_score.weight.val().grad(&actual_gradients).unwrap()),
            &host(&encoder.span_score.weight.val().grad(&reference_gradients).unwrap()));
        close(&host(&encoder.span_score.bias.as_ref().unwrap().val().grad(&actual_gradients).unwrap()),
            &host(&encoder.span_score.bias.as_ref().unwrap().val().grad(&reference_gradients).unwrap()));
        close(&host(&encoder.mention_projection.weight.val().grad(&actual_gradients).unwrap()),
            &host(&encoder.mention_projection.weight.val().grad(&reference_gradients).unwrap()));
        close(&host(&encoder.mention_projection.bias.as_ref().unwrap().val().grad(&actual_gradients).unwrap()),
            &host(&encoder.mention_projection.bias.as_ref().unwrap().val().grad(&reference_gradients).unwrap()));
    }

    /// Production failure shape (A3 step 5826): two single-token mentions, so span 1 and one partial
    /// tile with 62 dummy rows, at production width 512. On CUDA, the device-side mask concatenation this
    /// replaced gave non-finite pooled rows for some buffer placements, so every placement shift must
    /// match the untiled expression.
    fn single_token_partial_tile_case(device: &Device) {
        // Live odd-sized byte buffers shift where the small U8 mask and index buffers are allocated.
        let mut shifts = Vec::new();
        for shift in 0..12 {
            shifts.push(crate::plan::boolean(vec![true; 2 * shift + 1], [2 * shift + 1], device));
            single_token_partial_tile_attempt(device, shift);
        }
        drop(shifts);
    }

    fn single_token_partial_tile_attempt(device: &Device, shift: usize) {
        let layout = DocumentLayout::packed(vec![vec![120]], 512);
        let documents = vec![vec![DocumentEntities { entities: vec![
            Entity::provided(vec![TokenSpan::new(87, 88)]), Entity::provided(vec![TokenSpan::new(89, 90)])] }]];
        let plan = SlotPlan::new(&layout, &documents, &Candidates::AllOrderedPairs).unwrap();
        let slots = plan.tensors(device);
        assert_eq!(slots.mention_token_missing.dims(), [2, 1]);
        let encoder = PairEncoderConfig::new().init(device);
        let data: Vec<_> = (0..512 * 512).map(|index| ((index % 211) as f32 - 105.0) / 97.0).collect();
        let source = Tensor::<3>::from_data(TensorData::new(data, [1, 512, 512]), device);
        let flat = source.clone().mask_fill(slots.mention_source_missing.clone().unwrap().expand([1, 512, 512]), 0.0).reshape([512, 512]);
        let tokens = flat.clone().select(0, slots.mention_tokens.clone()).reshape([2, 1, 512]);
        let scores = project(&encoder.span_score, tokens.clone(), false).reshape([2, 1]);
        let pooled = (tokens * softmax(scores, 1).unsqueeze_dim::<3>(2)).sum_dim(1).reshape([2, 512]);
        let endpoints = flat.select(0, slots.mention_boundaries.clone().reshape([4])).reshape([2, 1024]);
        let reference = host(&project(&encoder.mention_projection, Tensor::cat(vec![endpoints, pooled], 1), false));
        for attempt in 0..3 {
            let actual = host(&encoder.mentions(source.clone(), &slots));
            assert!(actual.iter().all(|value| value.is_finite()), "shift {shift}, attempt {attempt}: tiled mention rows are non-finite");
            close(&actual, &reference);
        }
    }

    #[test]
    fn exp004_single_token_partial_mention_tile_matches_untiled_cpu() {
        single_token_partial_tile_case(&Device::ndarray());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_single_token_partial_mention_tile_matches_untiled_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"), "explicit Spark CUDA execution requires DRE_TEST_GPU=1");
        single_token_partial_tile_case(&dre_core::gpu_device());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_single_token_partial_mention_tile_matches_untiled_autodiff_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"), "explicit Spark CUDA execution requires DRE_TEST_GPU=1");
        single_token_partial_tile_case(&dre_core::gpu_device().autodiff());
    }

    #[test]
    fn exp004_mention_pool_tiles_match_dense_values_and_gradients_cpu() {
        mention_tile_reference(&Device::ndarray().autodiff());
    }

    #[test]
    fn exp004_mention_pool_empty_rows_do_not_project_source_cpu() {
        let device=Device::ndarray().autodiff();
        let layout=DocumentLayout::packed(vec![vec![3],vec![]],8);
        let plan=SlotPlan::new(&layout,&[vec![DocumentEntities{entities:Vec::new()}],vec![]],&Candidates::AllOrderedPairs).unwrap();
        let encoder=PairEncoderConfig::new().with_hidden(4).init(&device);
        let source=Tensor::<3>::ones([2,8,4],&device).require_grad();
        let output=encoder.mentions(source,&plan.tensors(&device));
        assert_eq!(output.dims(),[0,4]);
        assert!(!output.is_require_grad(),"no mention means no source projection graph");
    }

    #[test]
    fn exp004_pair_encoder_dirty_source_padding_preserves_outputs_and_actual_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        let layout=DocumentLayout::packed(vec![vec![4],vec![]],8);
        let documents=vec![vec![DocumentEntities {entities:vec![
            Entity::provided(vec![TokenSpan::new(1,3)]),
            Entity::provided(vec![TokenSpan::new(3,4)]),
        ]}],vec![]];
        let plan=SlotPlan::new(&layout,&documents,&Candidates::AllOrderedPairs).unwrap().with_slot_padding(4);
        let slots=plan.tensors(&device);
        let encoder=PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device);
        let clean=(0..64).map(|index|if (4..16).contains(&index) {(index as f32-7.0)/13.0}else{0.0}).collect::<Vec<_>>();
        let dirty=clean.iter().enumerate().map(|(index,&value)|if (4..16).contains(&index) {value}else{f32::NAN}).collect::<Vec<_>>();
        let clean=Tensor::<3>::from_data(TensorData::new(clean,[2,8,4]),&device).require_grad();
        let dirty=Tensor::<3>::from_data(TensorData::new(dirty,[2,8,4]),&device).require_grad();
        let expected=encoder.forward(clean.clone(),&slots);
        let actual=encoder.forward(dirty.clone(),&slots);
        close(&host(&actual.entities),&host(&expected.entities));
        close(&host(&actual.pairs),&host(&expected.pairs));
        let values=host(&actual.pairs);
        assert!(values[8..].iter().all(|&value|value==0.0));
        let expected_gradients=(expected.entities.square().sum()+expected.pairs.square().sum()).backward();
        let actual_gradients=(actual.entities.square().sum()+actual.pairs.square().sum()).backward();
        let source_gradient=host(&dirty.grad(&actual_gradients).unwrap());
        close(&source_gradient,&host(&clean.grad(&expected_gradients).unwrap()));
        assert!(source_gradient.iter().enumerate().all(|(index,&value)|(4..16).contains(&index)||value==0.0));
        for layer in [&encoder.span_score,&encoder.mention_projection,&encoder.mention_score,&encoder.pair_projection] {
            close(&host(&layer.weight.val().grad(&actual_gradients).unwrap()),
                &host(&layer.weight.val().grad(&expected_gradients).unwrap()));
            close(&host(&layer.bias.as_ref().unwrap().val().grad(&actual_gradients).unwrap()),
                &host(&layer.bias.as_ref().unwrap().val().grad(&expected_gradients).unwrap()));
        }
        for embedding in [&encoder.distance_embedding,&encoder.direction_embedding] {
            close(&host(&embedding.weight.val().grad(&actual_gradients).unwrap()),
                &host(&embedding.weight.val().grad(&expected_gradients).unwrap()));
        }
    }

    #[test]
    fn exp004_entity_pool_missing_mentions_and_unknown_types_select_nonfinite_values_before_scoring_cpu() {
        use burn::module::Param;
        let device=Device::ndarray().autodiff();
        let layout=DocumentLayout::packed(vec![vec![4]],8);
        let documents=vec![vec![DocumentEntities {entities:vec![
            Entity::provided(vec![TokenSpan::new(0,1),TokenSpan::new(1,2)]),
            Entity {mentions:vec![TokenSpan::new(2,3)],entity_type:Some(1),confidence:1.0},
        ]}]];
        let plan=SlotPlan::new(&layout,&documents,&Candidates::AllOrderedPairs).unwrap();
        let mut slots=plan.tensors(&device);
        slots.entity_mentions=slots.entity_mentions.clone().mask_fill(slots.entity_mention_missing.clone().reshape([4]),3);
        let clean_encoder=PairEncoderConfig::new().with_hidden(4).with_entity_types(2).init(&device);
        let mut dirty_encoder=clean_encoder.clone();
        let clean_types=clean_encoder.type_embedding.as_ref().unwrap().weight.val();
        let unknown=Tensor::<1,Int>::arange(0..2,&device).reshape([2,1]).equal_elem(0).expand([2,4]);
        dirty_encoder.type_embedding.as_mut().unwrap().weight=Param::from_tensor(
            clean_types.mask_fill(unknown,f32::NAN).inner().autodiff());
        let values=(0..16).map(|index|if index<12 {(index as f32-5.0)/11.0}else{0.0}).collect::<Vec<_>>();
        let dirty_values=values.iter().enumerate().map(|(index,&value)|if index<12 {value}else{f32::INFINITY}).collect::<Vec<_>>();
        let clean=Tensor::<2>::from_data(TensorData::new(values,[4,4]),&device).require_grad();
        let dirty=Tensor::<2>::from_data(TensorData::new(dirty_values,[4,4]),&device).require_grad();
        let expected=clean_encoder.pool_mentions(clean.clone(),&slots);
        let actual=dirty_encoder.pool_mentions(dirty.clone(),&slots);
        close(&host(&actual),&host(&expected));
        let expected_gradients=expected.square().sum().backward();
        let actual_gradients=actual.square().sum().backward();
        let gradient=host(&dirty.grad(&actual_gradients).unwrap());
        close(&gradient,&host(&clean.grad(&expected_gradients).unwrap()));
        assert!(gradient[12..].iter().all(|&value|value==0.0));
        close(&host(&dirty_encoder.mention_score.weight.val().grad(&actual_gradients).unwrap()),
            &host(&clean_encoder.mention_score.weight.val().grad(&expected_gradients).unwrap()));
        close(&host(&dirty_encoder.mention_score.bias.as_ref().unwrap().val().grad(&actual_gradients).unwrap()),
            &host(&clean_encoder.mention_score.bias.as_ref().unwrap().val().grad(&expected_gradients).unwrap()));
        let type_gradient=host(&dirty_encoder.type_embedding.as_ref().unwrap().weight.val().grad(&actual_gradients).unwrap());
        close(&type_gradient,&host(&clean_encoder.type_embedding.as_ref().unwrap().weight.val().grad(&expected_gradients).unwrap()));
        assert!(type_gradient[..4].iter().all(|&value|value==0.0));
    }

    #[test]
    fn exp004_pair_padding_selects_nonfinite_endpoints_geometry_and_confidence_before_projection_cpu() {
        use burn::module::Param;
        let device=Device::ndarray().autodiff();
        let layout=DocumentLayout::packed(vec![vec![8]],8);
        let entities=(0..3).map(|index|Entity::provided(vec![TokenSpan::new(index*3,index*3+1)])).collect();
        let documents=vec![vec![DocumentEntities {entities}]];
        let candidates=Candidates::Supplied(vec![vec![vec![(1,2)]]]);
        let plan=SlotPlan::new(&layout,&documents,&candidates).unwrap().with_slot_padding(4);
        let clean_slots=plan.tensors(&device);
        let mut dirty_slots=plan.tensors(&device);
        dirty_slots.confidence=dirty_slots.confidence.clone()
            .mask_fill(dirty_slots.slot_valid.clone().reshape([4,1]).equal_elem(0.0).expand([4,2]),f32::NAN);
        let clean_encoder=PairEncoderConfig::new().with_hidden(4).with_distance_features(2).init(&device);
        let mut dirty_encoder=clean_encoder.clone();
        assert_ne!(clean_slots.distance_bucket.clone().slice([0..1]).to_data().try_to_vec_as::<i64>().unwrap()[0],0);
        let zero_bucket=Tensor::<1,Int>::arange(0..DISTANCE_BUCKETS as i64,&device)
            .equal_elem(0).reshape([DISTANCE_BUCKETS,1]).expand([DISTANCE_BUCKETS,2]);
        dirty_encoder.distance_embedding.weight=Param::from_tensor(
            clean_encoder.distance_embedding.weight.val().mask_fill(zero_bucket,f32::NEG_INFINITY).inner().autodiff());
        let values=(0..12).map(|index|if index<4 {0.0}else{(index as f32-6.0)/9.0}).collect::<Vec<_>>();
        let dirty_values=values.iter().enumerate().map(|(index,&value)|if index<4 {f32::NAN}else{value}).collect::<Vec<_>>();
        let clean=Tensor::<2>::from_data(TensorData::new(values,[3,4]),&device).require_grad();
        let dirty=Tensor::<2>::from_data(TensorData::new(dirty_values,[3,4]),&device).require_grad();
        let expected=clean_encoder.pairs(clean.clone(),&clean_slots);
        let actual=dirty_encoder.pairs(dirty.clone(),&dirty_slots);
        close(&host(&actual),&host(&expected));
        assert!(host(&actual)[4..].iter().all(|&value|value==0.0));
        let expected_gradients=expected.square().sum().backward();
        let actual_gradients=actual.square().sum().backward();
        let gradient=host(&dirty.grad(&actual_gradients).unwrap());
        close(&gradient,&host(&clean.grad(&expected_gradients).unwrap()));
        assert!(gradient[..4].iter().all(|&value|value==0.0));
        close(&host(&dirty_encoder.pair_projection.weight.val().grad(&actual_gradients).unwrap()),
            &host(&clean_encoder.pair_projection.weight.val().grad(&expected_gradients).unwrap()));
        close(&host(&dirty_encoder.pair_projection.bias.as_ref().unwrap().val().grad(&actual_gradients).unwrap()),
            &host(&clean_encoder.pair_projection.bias.as_ref().unwrap().val().grad(&expected_gradients).unwrap()));
        for (actual,expected) in [(&dirty_encoder.distance_embedding,&clean_encoder.distance_embedding),
            (&dirty_encoder.direction_embedding,&clean_encoder.direction_embedding)] {
            close(&host(&actual.weight.val().grad(&actual_gradients).unwrap()),
                &host(&expected.weight.val().grad(&expected_gradients).unwrap()));
        }
    }

    #[test]
    fn exp004_pair_encoder_empty_entities_and_padded_slots_have_zero_outputs_without_projection_cpu() {
        let device=Device::ndarray().autodiff();
        let layout=DocumentLayout::packed(vec![vec![3],vec![]],8);
        let plan=SlotPlan::new(&layout,&[vec![DocumentEntities::default()],vec![]],&Candidates::AllOrderedPairs)
            .unwrap().with_slot_padding(4);
        let slots=plan.tensors(&device);
        let encoder=PairEncoderConfig::new().with_hidden(4).init(&device);
        let source=Tensor::<3>::full([2,8,4],f32::NAN,&device).require_grad();
        let output=encoder.forward(source,&slots);
        assert_eq!(output.entities.dims(),[0,4]);
        assert_eq!(output.pairs.dims(),[2,4,4]);
        assert!(host(&output.pairs).iter().all(|&value|value==0.0));
        assert!(!output.entities.is_require_grad());
        assert!(!output.pairs.is_require_grad());
        let (subject,object)=slots.gather_pair_entities(output.entities);
        for endpoint in [subject,object] {
            assert_eq!(endpoint.dims(),[8,4]);
            assert!(host(&endpoint).iter().all(|&value|value==0.0));
            assert!(!endpoint.is_require_grad());
        }
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_mention_pool_tiles_match_dense_values_and_gradients_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        mention_tile_reference(&dre_core::gpu_device().autodiff());
    }
}
