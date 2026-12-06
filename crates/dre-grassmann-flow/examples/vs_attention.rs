//! Head-to-head benchmark: Multi-Subspace Grassmann Flow (`GrassmannFlow`) vs.
//! Standard Nonlinear Multi-Head Self-Attention (`StandardMHA`).
//!
//! Runs four synthetic/micro-LM tasks (parameter-matched 2-layer causal models) plus a scaling
//! latency and memory benchmark across L = 256..4096:
//!   1. Multi-Query Associative Recall (MQAR) across chunk boundaries
//!   2. Multi-Entity State Tracking & Overwrite
//!   3. Long-Range Delayed Copy
//!   4. Compositional Topic-Conditioned Micro-LM (held-out perplexity)
//!   5. Forward + backward scaling latency & sequence-mixing activation memory (L = 256..4096)

use std::time::Instant;

use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use burn::tensor::activation::{log_softmax, silu, softmax};
use burn::tensor::TensorData;
use dre_grassmann_flow::{GrassmannFlow, GrassmannFlowConfig, GrassmannInvariants};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// ---------------------------------------------------------------------------
// Standard Nonlinear Multi-Head Causal Self-Attention (matched baseline)
// ---------------------------------------------------------------------------

#[derive(Module, Debug)]
struct StandardMha {
    norm: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    heads: usize,
    head_dim: usize,
}

impl StandardMha {
    fn new(hidden: usize, heads: usize, device: &Device) -> Self {
        assert_eq!(hidden % heads, 0);
        Self {
            norm: RmsNormConfig::new(hidden).init(device),
            q_proj: LinearConfig::new(hidden, hidden).init(device),
            k_proj: LinearConfig::new(hidden, hidden).init(device),
            v_proj: LinearConfig::new(hidden, hidden).init(device),
            o_proj: LinearConfig::new(hidden, hidden).init(device),
            heads,
            head_dim: hidden / heads,
        }
    }

    fn forward_causal(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, l, d] = x.dims();
        let device = x.device();
        let normed = self.norm.forward(x.clone());
        let split = |t: Tensor<3>| {
            t.reshape([b, l, self.heads, self.head_dim])
                .swap_dims(1, 2) // [B, H, L, Dh]
        };
        let q = split(self.q_proj.forward(normed.clone()));
        let k = split(self.k_proj.forward(normed.clone()));
        let v = split(self.v_proj.forward(normed));
        let scale = (self.head_dim as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)) / scale; // [B, H, L, L]
        let causal_mask = Tensor::<2>::ones([l, l], &device)
            .triu(1)
            .bool()
            .reshape([1, 1, l, l])
            .expand([b, self.heads, l, l]);
        let weights = softmax(scores.mask_fill(causal_mask, -1e9_f32), 3);
        let ctx = weights
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        x + self.o_proj.forward(ctx)
    }
}

#[derive(Module, Debug)]
struct Ffn {
    norm: RmsNorm,
    up: Linear,
    down: Linear,
}

impl Ffn {
    fn new(hidden: usize, ffn_dim: usize, device: &Device) -> Self {
        Self {
            norm: RmsNormConfig::new(hidden).init(device),
            up: LinearConfig::new(hidden, ffn_dim).init(device),
            down: LinearConfig::new(ffn_dim, hidden).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let h = silu(self.up.forward(self.norm.forward(x.clone())));
        x + self.down.forward(h)
    }
}

#[derive(Module, Debug)]
struct AttentionLm {
    tok_emb: Embedding,
    pos_emb: Embedding,
    mha1: StandardMha,
    ffn1: Ffn,
    mha2: StandardMha,
    ffn2: Ffn,
    norm: RmsNorm,
    lm_head: Linear,
}

impl AttentionLm {
    fn new(vocab: usize, max_len: usize, hidden: usize, heads: usize, ffn_dim: usize, device: &Device) -> Self {
        Self {
            tok_emb: EmbeddingConfig::new(vocab, hidden).init(device),
            pos_emb: EmbeddingConfig::new(max_len, hidden).init(device),
            mha1: StandardMha::new(hidden, heads, device),
            ffn1: Ffn::new(hidden, ffn_dim, device),
            mha2: StandardMha::new(hidden, heads, device),
            ffn2: Ffn::new(hidden, ffn_dim, device),
            norm: RmsNormConfig::new(hidden).init(device),
            lm_head: LinearConfig::new(hidden, vocab).init(device),
        }
    }

    fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [b, l] = tokens.dims();
        let device = tokens.device();
        let pos = Tensor::<1, Int>::arange(0..l as i64, &device)
            .reshape([1, l])
            .expand([b, l]);
        let mut h = self.tok_emb.forward(tokens) + self.pos_emb.forward(pos);
        h = self.ffn1.forward(self.mha1.forward_causal(h));
        h = self.ffn2.forward(self.mha2.forward_causal(h));
        self.lm_head.forward(self.norm.forward(h))
    }
}

#[derive(Module, Debug)]
struct GrassmannLm {
    tok_emb: Embedding,
    pos_emb: Embedding,
    gf1: GrassmannFlow,
    ffn1: Ffn,
    gf2: GrassmannFlow,
    ffn2: Ffn,
    norm: RmsNorm,
    lm_head: Linear,
}

impl GrassmannLm {
    fn new(
        vocab: usize,
        max_len: usize,
        hidden: usize,
        heads: usize,
        subspaces: usize,
        rank: usize,
        chunk_size: usize,
        ffn_dim: usize,
        device: &Device,
    ) -> Self {
        let gf_cfg = GrassmannFlowConfig::new()
            .with_hidden(hidden)
            .with_heads(heads)
            .with_subspaces(subspaces)
            .with_rank(rank)
            .with_chunk_size(chunk_size)
            .with_causal(true);
        Self {
            tok_emb: EmbeddingConfig::new(vocab, hidden).init(device),
            pos_emb: EmbeddingConfig::new(max_len, hidden).init(device),
            gf1: gf_cfg.init(device),
            ffn1: Ffn::new(hidden, ffn_dim, device),
            gf2: gf_cfg.init(device),
            ffn2: Ffn::new(hidden, ffn_dim, device),
            norm: RmsNormConfig::new(hidden).init(device),
            lm_head: LinearConfig::new(hidden, vocab).init(device),
        }
    }

    fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [b, l] = tokens.dims();
        let device = tokens.device();
        let pos = Tensor::<1, Int>::arange(0..l as i64, &device)
            .reshape([1, l])
            .expand([b, l]);
        let mut h = self.tok_emb.forward(tokens) + self.pos_emb.forward(pos);
        h = self.ffn1.forward(self.gf1.forward_causal(h));
        h = self.ffn2.forward(self.gf2.forward_causal(h));
        self.lm_head.forward(self.norm.forward(h))
    }

    fn invariants(&self, tokens: Tensor<2, Int>) -> (GrassmannInvariants, GrassmannInvariants) {
        let [b, l] = tokens.dims();
        let device = tokens.device();
        let pos = Tensor::<1, Int>::arange(0..l as i64, &device)
            .reshape([1, l])
            .expand([b, l]);
        let h0 = self.tok_emb.forward(tokens) + self.pos_emb.forward(pos);
        let (h1, inv1) = self.gf1.forward_causal_with_invariants(h0);
        let h1 = self.ffn1.forward(h1);
        let (_h2, inv2) = self.gf2.forward_causal_with_invariants(h1);
        (inv1, inv2)
    }
}

// ---------------------------------------------------------------------------
// Masked cross-entropy loss & accuracy
// ---------------------------------------------------------------------------

fn masked_ce_and_acc(
    logits: Tensor<3>,
    targets: &[i64],
    mask: &[f32],
    device: &Device,
) -> (Tensor<1>, f32) {
    let [b, l, v] = logits.dims();
    let n = b * l;
    let flat_logits = logits.reshape([n, v]);
    let log_probs = log_softmax(flat_logits.clone(), 1);
    let idx = Tensor::<2, Int>::from_data(TensorData::new(targets.to_vec(), [n, 1]), device);
    let nll = log_probs.gather(1, idx).reshape([n]).neg();
    let m = Tensor::<1>::from_data(TensorData::new(mask.to_vec(), [n]), device);
    let denom = mask.iter().sum::<f32>().max(1.0);
    let loss = (nll * m).sum() / denom;

    // Accuracy on masked positions.
    let preds = flat_logits
        .detach()
        .argmax(1)
        .reshape([n])
        .into_data()
        .try_to_vec_as::<i64>()
        .unwrap();
    let mut correct = 0usize;
    let mut total = 0usize;
    for i in 0..n {
        if mask[i] > 0.5 {
            total += 1;
            if preds[i] == targets[i] {
                correct += 1;
            }
        }
    }
    let acc = if total > 0 { correct as f32 / total as f32 } else { 0.0 };
    (loss, acc)
}

// ---------------------------------------------------------------------------
// Synthetic + Micro-LM Task Generators (Vocab = 64)
// ---------------------------------------------------------------------------

struct Batch {
    inputs: Vec<i64>,
    targets: Vec<i64>,
    mask: Vec<f32>,
    b: usize,
    l: usize,
}

/// Task 1: Multi-Query Associative Recall (L = 64, chunk_size = 16).
/// Positions 0..16: 8 (key, val) pairs. Positions 16..48: distractors (32 tokens = 2 full chunks).
/// Positions 48..64: 8 (query_key, target_val) pairs -> must cross 2-3 chunk boundaries!
fn gen_mqar(rng: &mut StdRng, b: usize) -> Batch {
    let l = 64;
    let mut inputs = Vec::with_capacity(b * l);
    let mut targets = Vec::with_capacity(b * l);
    let mut mask = Vec::with_capacity(b * l);
    for _ in 0..b {
        let mut keys: Vec<i64> = (0..24).collect();
        for i in 0..8 {
            let j = rng.random_range(i..24);
            keys.swap(i, j);
        }
        let chosen_keys = &keys[0..8];
        let vals: Vec<i64> = (0..8).map(|_| rng.random_range(24..48)).collect();
        let mut seq = vec![0i64; l + 1];
        for i in 0..8 {
            seq[2 * i] = chosen_keys[i];
            seq[2 * i + 1] = vals[i];
        }
        for pos in 16..48 {
            seq[pos] = rng.random_range(48..64);
        }
        // Shuffle query order.
        let mut order: Vec<usize> = (0..8).collect();
        for i in 0..8 {
            let j = rng.random_range(i..8);
            order.swap(i, j);
        }
        for (qi, &idx) in order.iter().enumerate() {
            let pos = 48 + 2 * qi;
            seq[pos] = chosen_keys[idx];
            seq[pos + 1] = vals[idx];
        }
        seq[l] = 48;
        for t in 0..l {
            inputs.push(seq[t]);
            targets.push(seq[t + 1]);
            // Predict value immediately after each query key at positions 48, 50, ..., 62.
            let is_query = t >= 48 && t % 2 == 0;
            mask.push(if is_query { 1.0 } else { 0.0 });
        }
    }
    Batch { inputs, targets, mask, b, l }
}

/// Task 2: Multi-Entity State Tracking & Overwrite (L = 64, chunk_size = 16).
/// 6 entities initialized in chunk 0 (pos 0..12), distractors, then 4 entities overwritten in
/// chunk 1-2 (pos 20..28 & 36..44), then all 6 entities queried in chunk 3 (pos 52..64).
fn gen_entity_tracking(rng: &mut StdRng, b: usize) -> Batch {
    let l = 64;
    let mut inputs = Vec::with_capacity(b * l);
    let mut targets = Vec::with_capacity(b * l);
    let mut mask = Vec::with_capacity(b * l);
    for _ in 0..b {
        let mut state = [0i64; 6];
        let mut seq = vec![0i64; l + 1];
        for pos in 0..l + 1 {
            seq[pos] = rng.random_range(40..64); // distractor tokens
        }
        // Initial assignments (entities 0..6, values 10..34).
        for e in 0..6 {
            let v = rng.random_range(10..34);
            state[e] = v;
            seq[2 * e] = e as i64;
            seq[2 * e + 1] = v;
        }
        // Overwrites across chunks 1 and 2.
        for &(slot_pos, e_idx) in &[(20usize, 0usize), (24, 2), (36, 4), (40, 1)] {
            let e = (e_idx + rng.random_range(0..6)) % 6;
            let mut v = rng.random_range(10..34);
            if v == state[e] {
                v = 10 + ((v - 10 + 1) % 24);
            }
            state[e] = v;
            seq[slot_pos] = e as i64;
            seq[slot_pos + 1] = v;
        }
        // Query all 6 entities in random order at positions 52..64.
        let mut order: Vec<usize> = (0..6).collect();
        for i in 0..6 {
            let j = rng.random_range(i..6);
            order.swap(i, j);
        }
        for (qi, &e) in order.iter().enumerate() {
            let pos = 52 + 2 * qi;
            seq[pos] = e as i64;
            seq[pos + 1] = state[e];
        }
        for t in 0..l {
            inputs.push(seq[t]);
            targets.push(seq[t + 1]);
            let is_query = t >= 52 && t % 2 == 0;
            mask.push(if is_query { 1.0 } else { 0.0 });
        }
    }
    Batch { inputs, targets, mask, b, l }
}

/// Task 3: Long-Range Delayed Copy (L = 64, chunk_size = 16).
/// Positions 0..6: 6 random payload tokens in [0..32]. Positions 6..56: distractors in [33..63].
/// Position 56: CUE token (32). Positions 57..63: must reproduce the 6 payload tokens!
fn gen_delayed_copy(rng: &mut StdRng, b: usize) -> Batch {
    let l = 64;
    let cue = 32i64;
    let mut inputs = Vec::with_capacity(b * l);
    let mut targets = Vec::with_capacity(b * l);
    let mut mask = Vec::with_capacity(b * l);
    for _ in 0..b {
        let mut seq = vec![0i64; l + 1];
        let payload: Vec<i64> = (0..6).map(|_| rng.random_range(0..32)).collect();
        for i in 0..6 {
            seq[i] = payload[i];
        }
        for pos in 6..56 {
            seq[pos] = rng.random_range(33..64);
        }
        seq[56] = cue;
        for i in 0..6 {
            seq[57 + i] = payload[i];
        }
        seq[63] = 33;
        seq[64] = 33;
        for t in 0..l {
            inputs.push(seq[t]);
            targets.push(seq[t + 1]);
            mask.push(if (56..62).contains(&t) { 1.0 } else { 0.0 });
        }
    }
    Batch { inputs, targets, mask, b, l }
}

/// Task 4: Compositional Topic-Conditioned Micro-LM (L = 64, V = 64).
/// Token 0 sets one of 8 topics `T in 0..8`. Tokens 1..64 follow a structured grammar:
/// - Even positions draw a grammatical role `r in 8..16` depending on previous role.
/// - Odd positions emit a topic-specific word `16 + ((topic * 5 + role_idx * 3 + noise) % 48)`
///   with 85% deterministic topic+role rule and 15% random word.
/// Requires BOTH local syntax and remembering the topic from position 0 across 64 tokens!
fn gen_micro_lm(rng: &mut StdRng, b: usize) -> Batch {
    let l = 64;
    let mut inputs = Vec::with_capacity(b * l);
    let mut targets = Vec::with_capacity(b * l);
    let mut mask = Vec::with_capacity(b * l);
    for _ in 0..b {
        let mut seq = vec![0i64; l + 1];
        let topic = rng.random_range(0..8i64);
        seq[0] = topic;
        let mut role = rng.random_range(0..8i64);
        for t in 1..=l {
            if t % 2 == 1 {
                // Grammatical role transition (Markov chain).
                if rng.random::<f32>() < 0.85 {
                    role = (role + 1 + (topic % 3)) % 8;
                } else {
                    role = rng.random_range(0..8);
                }
                seq[t] = 8 + role;
            } else {
                // Content word determined by (topic, current role).
                let word = if rng.random::<f32>() < 0.85 {
                    16 + ((topic * 6 + role * 5) % 48)
                } else {
                    rng.random_range(16..64)
                };
                seq[t] = word;
            }
        }
        for t in 0..l {
            inputs.push(seq[t]);
            targets.push(seq[t + 1]);
            mask.push(1.0);
        }
    }
    Batch { inputs, targets, mask, b, l }
}

fn run_task<F>(
    name: &str,
    make_batch: F,
    steps: usize,
    batch_size: usize,
    device: &Device,
) where
    F: Fn(&mut StdRng, usize) -> Batch,
{
    let vocab = 64;
    let max_len = 64;
    let hidden = 128;
    let heads = 4;
    let subspaces = 4;
    let rank = 8; // 4 * 8 = 32 = hidden / heads
    let chunk_size = 16;
    // Give StandardMHA slightly larger FFN so both models have nearly identical parameter counts!
    let gf_ffn = 256;
    let mha_ffn = 448;

    let mut mha = AttentionLm::new(vocab, max_len, hidden, heads, mha_ffn, device);
    let mut gf = GrassmannLm::new(vocab, max_len, hidden, heads, subspaces, rank, chunk_size, gf_ffn, device);

    if name.starts_with("1.") {
        println!(
            "Model parameter counts (2-layer, D={hidden}, H={heads}): StandardMHA = {}, GrassmannFlow = {}\n",
            mha.num_params(),
            gf.num_params()
        );
    }

    let mut opt_mha = AdamWConfig::new().with_weight_decay(0.01).init();
    let mut opt_gf = AdamWConfig::new().with_weight_decay(0.01).init();
    let lr = 3e-3_f64;

    let mut rng = StdRng::seed_from_u64(42);
    let t0 = Instant::now();
    for _step in 0..steps {
        let batch = make_batch(&mut rng, batch_size);
        let tok = Tensor::<2, Int>::from_data(TensorData::new(batch.inputs, [batch.b, batch.l]), device);

        let (loss_m, _) = masked_ce_and_acc(mha.forward(tok.clone()), &batch.targets, &batch.mask, device);
        let grads_m = GradientsParams::from_grads(loss_m.backward(), &mha);
        mha = opt_mha.step(lr, mha, grads_m);

        let (loss_g, _) = masked_ce_and_acc(gf.forward(tok), &batch.targets, &batch.mask, device);
        let grads_g = GradientsParams::from_grads(loss_g.backward(), &gf);
        gf = opt_gf.step(lr, gf, grads_g);
    }
    let train_secs = t0.elapsed().as_secs_f32();

    // Held-out evaluation (fresh seed).
    let mut eval_rng = StdRng::seed_from_u64(9999);
    let eval_batch = make_batch(&mut eval_rng, 64);
    let tok = Tensor::<2, Int>::from_data(TensorData::new(eval_batch.inputs, [eval_batch.b, eval_batch.l]), device);
    let (m_loss_t, m_acc) = masked_ce_and_acc(mha.forward(tok.clone()), &eval_batch.targets, &eval_batch.mask, device);
    let (g_loss_t, g_acc) = masked_ce_and_acc(gf.forward(tok.clone()), &eval_batch.targets, &eval_batch.mask, device);
    let (inv1, inv2) = gf.invariants(tok);
    let m_loss = m_loss_t.into_scalar::<f32>();
    let g_loss = g_loss_t.into_scalar::<f32>();
    let m_ppl = m_loss.exp();
    let g_ppl = g_loss.exp();

    println!(
        "{name:<38} | MHA acc={:5.1}% loss={:.3} (ppl={:5.2}) | GF acc={:5.1}% loss={:.3} (ppl={:5.2}) | ortho={:.1e} chord={:.3} cos2={:.3} | ({:.1}s)",
        m_acc * 100.0,
        m_loss,
        m_ppl,
        g_acc * 100.0,
        g_loss,
        g_ppl,
        inv1.max_orthonormality_error.max(inv2.max_orthonormality_error),
        0.5 * (inv1.mean_chordal_overlap + inv2.mean_chordal_overlap),
        0.5 * (inv1.mean_principal_cos2 + inv2.mean_principal_cos2),
        train_secs
    );
}

fn run_scaling_benchmark(device: &Device) {
    println!("\n=== Task 5: Forward + Backward Scaling Speed & Sequence-Mixing Memory (B=1, D=256, H=4) ===");
    println!(
        "{:<8} | {:>12} | {:>12} | {:>9} | {:>14} | {:>14}",
        "Seq L", "MHA (ms)", "GF (ms)", "Speedup", "MHA attn MB", "GF state MB"
    );
    println!("{}", "-".repeat(82));
    let hidden = 256;
    let heads = 4;
    let mha = StandardMha::new(hidden, heads, device);
    let gf = GrassmannFlowConfig::new()
        .with_hidden(hidden)
        .with_heads(heads)
        .with_subspaces(8)
        .with_rank(8)
        .with_chunk_size(64)
        .with_causal(true)
        .init(device);

    for &seq_len in &[256usize, 512, 1024, 2048, 4096] {
        let x = Tensor::<3>::random([1, seq_len, hidden], burn::tensor::Distribution::Normal(0.0, 1.0), device);

        // Warmup once for small L.
        let t_m = Instant::now();
        let y_m = mha.forward_causal(x.clone());
        let _gm = y_m.powf_scalar(2.0).mean().backward();
        let ms_mha = t_m.elapsed().as_secs_f64() * 1000.0;

        let t_g = Instant::now();
        let y_g = gf.forward_causal(x);
        let _gg = y_g.powf_scalar(2.0).mean().backward();
        let ms_gf = t_g.elapsed().as_secs_f64() * 1000.0;

        // Analytical sequence-mixing tensor memory (FP32):
        // MHA stores scores + softmax weights: 2 * H * L * L * 4 bytes.
        // GF stores intra-chunk chordal tiles + chunk U/V states:
        //   (2 * H * L * C + (L/C) * 2 * H * M * r * k) * 4 bytes.
        let mha_mb = (2.0 * (heads as f64) * (seq_len as f64) * (seq_len as f64) * 4.0) / (1024.0 * 1024.0);
        let c = 64.0;
        let gf_bytes = (2.0 * (heads as f64) * (seq_len as f64) * c
            + ((seq_len as f64) / c) * 2.0 * (heads as f64) * 64.0 * 64.0)
            * 4.0;
        let gf_mb = gf_bytes / (1024.0 * 1024.0);

        println!(
            "{:<8} | {:>10.1} ms | {:>10.1} ms | {:>8.2}x | {:>11.2} MB | {:>11.2} MB",
            seq_len,
            ms_mha,
            ms_gf,
            ms_mha / ms_gf.max(1e-6),
            mha_mb,
            gf_mb
        );
    }
}

fn main() {
    let use_gpu = std::env::args().any(|a| a == "--gpu");
    let device = if use_gpu {
        println!("Device: Vulkan GPU (autodiff)");
        dre_core::gpu_device().autodiff()
    } else {
        println!("Device: CPU NdArray (autodiff)");
        Device::ndarray().autodiff()
    };

    run_task("1. MQAR (cross-chunk recall)", gen_mqar, 180, 16, &device);
    run_task("2. Entity State Tracking & Overwrite", gen_entity_tracking, 180, 16, &device);
    run_task("3. Long-Range Delayed Copy", gen_delayed_copy, 180, 16, &device);
    run_task("4. Topic-Conditioned Micro-LM", gen_micro_lm, 180, 16, &device);
    run_scaling_benchmark(&device);
}
