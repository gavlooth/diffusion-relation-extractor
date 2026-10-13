use burn::prelude::*;
use dre_core::BatchLayout;

/// Streaming Burn tensor-op oracle used for comparison with the CubeCL implementation.
pub(crate) fn oracle_windowed_attention(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, layout: &BatchLayout, radius: usize) -> Tensor<4> {
    let [batch, heads, tokens, width] = q.dims();
    let mut document_ids = vec![vec![None; tokens]; batch];
    for (b, docs) in layout.host.documents_per_row().iter().enumerate() {
        let mut start = 0;
        for (id, &length) in docs.iter().enumerate() {
            for position in start..start + length { document_ids[b][position] = Some(id); }
            start += length;
        }
    }
    let device = q.device();
    let mut maximum = Tensor::full([batch, heads, tokens, 1], -1.0e30f32, &device);
    let mut normalizer = Tensor::zeros([batch, heads, tokens, 1], &device);
    let mut accumulator = Tensor::zeros([batch, heads, tokens, width], &device);
    for offset in -(radius as isize)..=radius as isize {
        let query_start = if offset < 0 { (-offset) as usize } else { 0 };
        let query_end = if offset > 0 { tokens.saturating_sub(offset as usize) } else { tokens };
        if query_start >= query_end { continue; }
        let key_start = (query_start as isize + offset) as usize;
        let key_end = key_start + query_end - query_start;
        let q_piece = q.clone().slice([0..batch, 0..heads, query_start..query_end, 0..width]);
        let k_piece = k.clone().slice([0..batch, 0..heads, key_start..key_end, 0..width]);
        let v_piece = v.clone().slice([0..batch, 0..heads, key_start..key_end, 0..width]);
        let mut valid = Vec::with_capacity(batch * (query_end - query_start));
        for b in 0..batch {
            for query in query_start..query_end {
                let key = (query as isize + offset) as usize;
                let same_document = document_ids[b][query].is_some() && document_ids[b][query] == document_ids[b][key];
                let padded_self = document_ids[b][query].is_none() && query == key;
                valid.push(same_document || padded_self);
            }
        }
        let valid = Tensor::<3, Bool>::from_data(TensorData::new(valid, [batch, query_end - query_start, 1]), &device)
            .reshape([batch, 1, query_end - query_start, 1])
            .expand([batch, heads, query_end - query_start, 1]);
        let score = ((q_piece * k_piece).sum_dim(3) * (1.0f32 / (width as f32).sqrt())).mask_fill(!valid, -1.0e30f32);
        let old_max = maximum.clone().slice([0..batch, 0..heads, query_start..query_end, 0..1]);
        let new_max = old_max.clone().max_pair(score.clone());
        let alpha = (old_max - new_max.clone()).exp();
        let probability = (score - new_max.clone()).exp();
        let old_sum = normalizer.clone().slice([0..batch, 0..heads, query_start..query_end, 0..1]);
        let new_sum = alpha.clone() * old_sum + probability.clone();
        let old_acc = accumulator.clone().slice([0..batch, 0..heads, query_start..query_end, 0..width]);
        let new_acc = old_acc * alpha.expand([batch, heads, query_end - query_start, width])
            + v_piece * probability.expand([batch, heads, query_end - query_start, width]);
        maximum = maximum.slice_assign([0..batch, 0..heads, query_start..query_end, 0..1], new_max);
        normalizer = normalizer.slice_assign([0..batch, 0..heads, query_start..query_end, 0..1], new_sum);
        accumulator = accumulator.slice_assign([0..batch, 0..heads, query_start..query_end, 0..width], new_acc);
    }
    accumulator / normalizer.expand([batch, heads, tokens, width])
}
