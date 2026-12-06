//! Multi-Subspace Grassmann Flow (`GrassmannFlow`).
//!
//! Completes the geometric program of Zhang (*Attention Is Not What You Need*, arXiv:2512.19428v1)
//! without collapsing back into an `O(L^2)` token-softmax lift or a single rank-2 Euclidean average:
//!
//! 1. **Exact orthogonal partition of `R^r` into `M` `k`-subspaces on `Gr(k, r)`** (`M * k == r`),
//!    parameterized via a skew-symmetric Lie-algebra generator `A = S - S^T` and exact Cayley map
//!    `Q = (I - A)(I + A^T A)^{-1}(I - A) in SO(r)` (strictly orthonormal to FP32 precision, no SVD/QR).
//! 2. **Intrinsic principal-angle routing** over the `M` subspaces (`cos^2 theta_{t,m} = ||U^{(m)T} k_t||^2`),
//!    strictly invariant to basis rotations `U^{(m)} -> U^{(m)} R` (`R in O(k)`), with `O(L)` complexity.
//! 3. **Exact Lie-group Plucker flow on `Gr(k, r)`**: each subspace updates along its horizontal
//!    tangent `Delta = (1/Z) sum pi_{t,m} (k_t - U c) c^T` (exact Plucker bivector generator
//!    `Delta U^T - U Delta^T in so(r)`) via closed-form Woodbury-Cayley retraction with 3-step
//!    Newton-Schulz on `I_k + (1/4) eta^2 Delta^T Delta`, preserving `U^T U = I_k` to `< 1e-6`.
//! 4. **Orthogonalized Grassmann Delta Rule** for paired value frames `V^{(m)} in R^{r x k}`,
//!    solving the tiny `k x k` Gram ridge system `(K_m + lambda I_k)^{-1}` so up to `k` orthogonal
//!    keys per subspace bind cleanly without `1/C` dilution and cleanly overwrite updated entity states.
//! 5. **Local `Gr(2, r)` Plucker binding + intra-chunk `Gr(1, r)` chordal kernel (`cos^4 theta`)**
//!    for exact short-range binding (`< chunk_size`) with zero `exp` softmax and `O(L * C)` cost.
//!
//! Exposes both `forward_causal` (chunked `O(L)` sequence flow for autoregressive / associative-recall
//! tasks and `diffusion-llm`) and `forward_bidirectional` (2-step geodesic set flow for masked
//! diffusion slots in `TripletDenoiser`).

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu, softmax, softplus};
use dre_core::{Precision, project};

const EPS: f32 = 1e-6;
// H155: lower the numerical ridge floor for the normalized bidirectional Gram solve.
const BIDIRECTIONAL_RIDGE_FLOOR: f32 = 1e-4;

fn bidirectional_ridge(raw: Tensor<2>) -> Tensor<2> {
    softplus(raw, 1.0) + BIDIRECTIONAL_RIDGE_FLOOR
}

/// Measured geometric invariants of a Grassmann flow pass (Zhang §6.4).
#[derive(Debug, Clone, Copy, Default)]
pub struct GrassmannInvariants {
    /// Maximum Frobenius deviation `||U^T U - I_k||_F` across heads and subspaces.
    pub max_orthonormality_error: f32,
    /// Mean off-diagonal normalized chordal overlap `||U^{(a)T} U^{(b)}||_F / sqrt(k)` in `[0, 1]`.
    pub mean_chordal_overlap: f32,
    /// Mean winning principal-angle squared cosine `cos^2 theta` in `[0, 1]`.
    pub mean_principal_cos2: f32,
}

#[derive(Config, Debug)]
pub struct GrassmannFlowConfig {
    /// Model width `D`.
    #[config(default = 512)]
    pub hidden: usize,
    /// Number of independent Grassmann heads `H`. `hidden` must be divisible by `heads`.
    #[config(default = 4)]
    pub heads: usize,
    /// Number of competing `k`-subspaces `M` per head. `head_dim = hidden / heads` must equal `subspaces * rank`.
    #[config(default = 16)]
    pub subspaces: usize,
    /// Dimension `k` of each subspace on `Gr(k, r)`.
    #[config(default = 8)]
    pub rank: usize,
    /// Chunk length `C` for causal chunked subspace transport.
    #[config(default = 32)]
    pub chunk_size: usize,
    /// When `true`, initializes the residual output projection to zero so a newly added layer
    /// starts as an exact identity (ideal for measuring single-layer contribution in a trained model).
    #[config(default = false)]
    pub zero_init_output: bool,
    /// Arithmetic precision for dense projections (manifold math always stays FP32).
    #[config(default = "Precision::Fp32")]
    pub precision: Precision,
    /// Include causal-only local Plucker / decay / chordal parameters (524,868 params at width 512).
    /// Bidirectional `GrassmannFlow` leaves this `false` so zero dead parameters are allocated (H147).
    #[config(default = false)]
    pub causal: bool,
}

impl GrassmannFlowConfig {
    pub fn init(&self, device: &Device) -> GrassmannFlow {
        assert!(self.hidden > 0 && self.heads > 0, "hidden and heads must be positive");
        assert_eq!(self.hidden % self.heads, 0, "hidden must be divisible by heads");
        let head_dim = self.hidden / self.heads;
        assert_eq!(
            self.subspaces * self.rank,
            head_dim,
            "subspaces ({}) * rank ({}) must equal head_dim ({})",
            self.subspaces,
            self.rank,
            head_dim
        );
        assert_eq!(head_dim % 2, 0, "head_dim must be even for local Plucker coordinate pairs");
        assert!(self.chunk_size > 0, "chunk_size must be positive");

        let output = if self.zero_init_output {
            LinearConfig::new(3 * self.hidden, self.hidden)
                .with_initializer(Initializer::Zeros)
                .init(device)
        } else {
            LinearConfig::new(3 * self.hidden, self.hidden).init(device)
        };

        let causal = self.causal.then(|| CausalPluckerParams {
            // Local Plucker 2-plane projection ([dot, wedge, prev_shift]: 2D -> D).
            local_plucker_proj: LinearConfig::new(2 * self.hidden, self.hidden)
                .with_initializer(Initializer::Normal { mean: 0.0, std: 0.02 })
                .init(device),
            // Learned retention decay gamma_m = sigmoid(raw) in (0, 1) for value subspace V^{(m)}.
            value_decay: Initializer::Constant { value: 3.0 }
                .init([self.heads, self.subspaces], device),
            // Per-head mixing gate between cross-chunk Grassmann flow and intra-chunk Gr(1, r) chordal kernel.
            local_chordal_gate: Initializer::Constant { value: 0.0 }
                .init([self.heads], device),
        });

        GrassmannFlow {
            norm: RmsNormConfig::new(self.hidden).init(device),
            query_proj: LinearConfig::new(self.hidden, self.hidden).init(device),
            key_proj: LinearConfig::new(self.hidden, self.hidden).init(device),
            value_proj: LinearConfig::new(self.hidden, self.hidden).init(device),
            // Data-dependent manifold flow velocity alpha_t = sigmoid(W_alpha x_t) in (0, 1)^H
            // so irrelevant/distractor tokens let the Grassmann subspaces coast without overwriting bindings.
            write_gate: LinearConfig::new(self.hidden, self.heads)
                .with_initializer(Initializer::Zeros)
                .init(device),
            // Learned skew-symmetric generator S_0 in R^{H x r x r}; Cayley(S_0 - S_0^T) gives
            // an exact SO(r) frame partitioned into M mutually orthogonal k-subspaces.
            init_skew: Initializer::Normal { mean: 0.0, std: 0.05 }
                .init([self.heads, head_dim, head_dim], device),
            // Per-head, per-subspace sharpness temperature for principal-angle competition.
            // Initialized at ~4.0 so initial routing over M subspaces has clear discrimination.
            subspace_temp: Initializer::Constant { value: 4.0 }
                .init([self.heads, self.subspaces], device),
            // Per-head, per-subspace bias.
            subspace_bias: Initializer::Zeros.init([self.heads, self.subspaces], device),
            // Learned geodesic step size eta_m = sigmoid(raw) in (0, 1) for Cayley Plucker retraction.
            retract_step: Initializer::Constant { value: -0.5 }
                .init([self.heads, self.subspaces], device),
            // Learned part of lambda_m for the k x k Gram solve. Each flow adds its ridge floor.
            delta_ridge: Initializer::Constant { value: -2.0 }
                .init([self.heads, self.subspaces], device),
            causal,
            // Output readout combining [z_parallel, z_orthogonal, y_subspace] (3D -> D).
            output,
            heads: self.heads,
            head_dim,
            subspaces: self.subspaces,
            rank: self.rank,
            chunk_size: self.chunk_size,
            mixed: self.precision == Precision::Bf16Mixed,
        }
    }
}

/// Causal-only parameters omitted from bidirectional `GrassmannFlow` (H147).
#[derive(Module, Debug)]
pub struct CausalPluckerParams {
    pub local_plucker_proj: Linear,
    pub value_decay: Param<Tensor<2>>,
    pub local_chordal_gate: Param<Tensor<1>>,
}

#[derive(Module, Debug)]
pub struct GrassmannFlow {
    pub norm: RmsNorm,
    pub query_proj: Linear,
    pub key_proj: Linear,
    pub value_proj: Linear,
    pub write_gate: Linear,
    pub init_skew: Param<Tensor<3>>,
    pub subspace_temp: Param<Tensor<2>>,
    pub subspace_bias: Param<Tensor<2>>,
    pub retract_step: Param<Tensor<2>>,
    pub delta_ridge: Param<Tensor<2>>,
    pub causal: Option<CausalPluckerParams>,
    pub output: Linear,
    heads: usize,
    head_dim: usize,
    subspaces: usize,
    rank: usize,
    chunk_size: usize,
    mixed: bool,
}

/// Exact inverse of `I_n + E` where `E` is symmetric PSD with spectral norm `<= 0.25`,
/// via 3 Newton-Schulz iterations (`error <= (1/16)^8 = 2.3e-10`, exact in FP32).
fn invert_identity_plus_small_spd<const D: usize>(e: Tensor<D>, eye: Tensor<D>) -> Tensor<D> {
    let m = eye.clone() + e.clone();
    let two_eye = eye * 2.0;
    let mut x = two_eye.clone() - m.clone(); // X_0 = I - E
    for _ in 0..3 {
        let mx = m.clone().matmul(x.clone());
        x = x.matmul(two_eye.clone() - mx);
    }
    x
}

/// Exact batched inverse of SPD matrix `A: [N, M, k, k]` (`A = L L^T`) via vectorized
/// column-by-column Cholesky factorization + row-by-row lower-triangular forward substitution
/// (`A^{-1} = L^{-T} L^{-1}`, H147). Autodiff-safe on NdArray and CUDA, exact to FP32 machine
/// precision even at high condition numbers (`kappa = 1e4`).
fn invert_spd_batched(a: Tensor<4>, eye: Tensor<4>) -> Tensor<4> {
    let [n, m, k, _] = a.dims();
    let device = a.device();
    // 1. Vectorized Cholesky A = L L^T (k steps).
    let mut rem = a;
    let mut cols: Vec<Tensor<4>> = Vec::with_capacity(k);
    for j in 0..k {
        let rem_k = k - j;
        let l_jj = rem.clone().slice([0..n, 0..m, 0..1, 0..1]).clamp_min(1e-12).sqrt();
        let col = if j + 1 < k {
            let sub = rem.clone().slice([0..n, 0..m, 1..rem_k, 0..1]) / l_jj.clone();
            let trail = rem.slice([0..n, 0..m, 1..rem_k, 1..rem_k])
                - sub.clone().matmul(sub.clone().swap_dims(2, 3));
            rem = trail;
            if j == 0 {
                Tensor::cat(vec![l_jj, sub], 2)
            } else {
                Tensor::cat(vec![Tensor::zeros([n, m, j, 1], &device), l_jj, sub], 2)
            }
        } else if j == 0 {
            l_jj
        } else {
            Tensor::cat(vec![Tensor::zeros([n, m, j, 1], &device), l_jj], 2)
        };
        cols.push(col);
    }
    let l = Tensor::cat(cols, 3); // [N, M, k, k]

    // 2. Forward substitution L X = I_k row-by-row (k steps) -> X = L^{-1}.
    let mut x = eye.clone().slice([0..n, 0..m, 0..1, 0..k]) / l.clone().slice([0..n, 0..m, 0..1, 0..1]);
    for i in 1..k {
        let l_prev = l.clone().slice([0..n, 0..m, i..i + 1, 0..i]);
        let l_ii = l.clone().slice([0..n, 0..m, i..i + 1, i..i + 1]);
        let e_i = eye.clone().slice([0..n, 0..m, i..i + 1, 0..k]);
        let x_i = (e_i - l_prev.matmul(x.clone())) / l_ii;
        x = Tensor::cat(vec![x, x_i], 2);
    }
    x.clone().swap_dims(2, 3).matmul(x)
}

/// Exact closed-form Woodbury-Cayley retraction on `Gr(k, r)`.
///
/// Given orthonormal frames `u: [N, M, r, k]` (`U^T U = I_k`), horizontal tangents
/// `delta: [N, M, r, k]` (`U^T Delta = 0`), and step sizes `eta: [N, M, 1, 1]` in `(0, 1)`,
/// applies the exact `SO(r)` Lie-group rotation generated by the Plucker bivector
/// `A = Delta_eff U^T - U Delta_eff^T`:
/// ```text
/// U_new = U (2 (I_k + 1/4 eta^2 G)^{-1} - I_k) + eta Delta_eff (I_k + 1/4 eta^2 G)^{-1}
/// ```
/// where `Delta_eff = Delta / sqrt(||Delta||_F^2 + 1)` and `G = Delta_eff^T Delta_eff`.
pub fn cayley_retract(u: Tensor<4>, delta: Tensor<4>, eta: Tensor<4>) -> Tensor<4> {
    let [n, m, _r, k] = u.dims();
    let device = u.device();
    // Enforce exact horizontality U^T Delta = 0 (eliminates FP32 drift across chunks).
    let ut_delta = u.clone().swap_dims(2, 3).matmul(delta.clone()); // [N, M, k, k]
    let delta_h = delta - u.clone().matmul(ut_delta);
    // Geodesic trust-region scaling so ||Delta_eff||_F < 1 and 1/4 eta^2 ||G||_2 <= 0.25.
    let frob_sq = delta_h.clone().powf_scalar(2.0).sum_dim(3).sum_dim(2); // [N, M, 1, 1]
    let delta_eff = delta_h / (frob_sq + 1.0).sqrt();

    let gram = delta_eff.clone().swap_dims(2, 3).matmul(delta_eff.clone()); // [N, M, k, k]
    let e = gram * (eta.clone().powf_scalar(2.0) * 0.25);
    let eye = Tensor::<2>::eye(k, &device)
        .reshape([1, 1, k, k])
        .expand([n, m, k, k]);
    let m_inv = invert_identity_plus_small_spd(e, eye.clone());
    let u_coeff = m_inv.clone() * 2.0 - eye;
    u.matmul(u_coeff) + (delta_eff.matmul(m_inv) * eta)
}

/// Computes exact geometric invariants on `u: [N, M, r, k]` and winning `cos2: Tensor<3>` (`[N, L, 1]`).
fn compute_invariants(u: &Tensor<4>, mean_cos2: f32) -> GrassmannInvariants {
    let [n, m, _r, k] = u.dims();
    let device = u.device();
    let ut_u = u.clone().swap_dims(2, 3).matmul(u.clone()); // [N, M, k, k]
    let eye = Tensor::<2>::eye(k, &device)
        .reshape([1, 1, k, k])
        .expand([n, m, k, k]);
    let ortho_err = (ut_u - eye)
        .powf_scalar(2.0)
        .sum_dim(3)
        .sum_dim(2)
        .sqrt()
        .max()
        .into_scalar::<f32>();

    let mean_chordal_overlap = if m > 1 {
        // Compute all pairwise cross-subspace overlaps U^{(a)T} U^{(b)} via [N, M*k, r] @ [N, r, M*k].
        let flat = u.clone().swap_dims(1, 2).reshape([n, _r, m * k]); // [N, r, M*k]
        let gram_all = flat.clone().swap_dims(1, 2).matmul(flat); // [N, M*k, M*k]
        let gram_blocks = gram_all
            .reshape([n, m, k, m, k])
            .swap_dims(2, 3); // [N, M, M, k, k]
        let block_frob = (gram_blocks.powf_scalar(2.0).sum_dim(4).sum_dim(3) + 1e-12)
            .sqrt()
            .squeeze_dims::<3>(&[3, 4])
            / (k as f32).sqrt(); // [N, M, M]
        let diag_mask = Tensor::<2>::eye(m, &device)
            .reshape([1, m, m])
            .expand([n, m, m]);
        let off_diag = block_frob * (diag_mask.neg() + 1.0);
        let denom = (n * m * (m - 1)) as f32;
        off_diag.sum().into_scalar::<f32>() / denom
    } else {
        0.0
    };

    GrassmannInvariants {
        max_orthonormality_error: ortho_err,
        mean_chordal_overlap,
        mean_principal_cos2: mean_cos2,
    }
}

impl GrassmannFlow {
    /// Builds the initial mutually orthogonal frames `U_0: [H, M, r, k]` from `init_skew`.
    pub fn initial_frames(&self) -> Tensor<4> {
        let device = self.init_skew.device();
        let s = self.init_skew.val(); // [H, r, r]
        let skew = s.clone() - s.swap_dims(1, 2); // exact skew-symmetric
        let frob_sq = skew.clone().powf_scalar(2.0).sum_dim(2).sum_dim(1); // [H, 1, 1]
        // Scale so ||A||_F <= 0.5 => ||A^T A||_2 <= 0.25 => 3-step Newton-Schulz is exact.
        let a = skew * 0.5 / (frob_sq + 1.0).sqrt();
        let ata = a.clone().swap_dims(1, 2).matmul(a.clone()); // [H, r, r]
        let eye = Tensor::<2>::eye(self.head_dim, &device)
            .reshape([1, self.head_dim, self.head_dim])
            .expand([self.heads, self.head_dim, self.head_dim]);
        let inv = invert_identity_plus_small_spd(ata, eye.clone());
        let i_minus_a = eye - a;
        // Q = (I - A) (I + A^T A)^{-1} (I - A) in SO(r), exact Q^T Q = I_r.
        let q = i_minus_a.clone().matmul(inv).matmul(i_minus_a); // [H, r, r]
        // Partition r columns into M mutually orthogonal k-subspaces: [H, r, M, k] -> [H, M, r, k].
        q.reshape([self.heads, self.head_dim, self.subspaces, self.rank])
            .swap_dims(1, 2)
    }

    /// Local causal `Gr(2, r)` Plucker geometric binding between `(x_{t-1}, x_t)` on learned
    /// coordinate pairs `(a_i, b_i)` and `(c_i, d_i)`: emits `(dot, signed_area)` per pair.
    fn local_plucker_bind_causal(&self, z: Tensor<3>) -> Tensor<3> {
        let [b, l, d] = z.dims();
        if l <= 1 {
            return z;
        }
        let device = z.device();
        let zero = Tensor::<3>::zeros([b, 1, d], &device);
        let prev = Tensor::cat(vec![zero, z.clone().slice([0..b, 0..(l - 1), 0..d])], 1);
        let half = d / 2;
        let a = z.clone().slice([0..b, 0..l, 0..half]);
        let b_coord = z.clone().slice([0..b, 0..l, half..d]);
        let c = prev.clone().slice([0..b, 0..l, 0..half]);
        let d_coord = prev.clone().slice([0..b, 0..l, half..d]);
        let dot = a.clone() * c.clone() + b_coord.clone() * d_coord.clone();
        let wedge = a * d_coord - b_coord * c;
        let geom = Tensor::cat(vec![dot, wedge, prev], 2);
        let causal = self.causal.as_ref().expect("forward_causal requires GrassmannFlowConfig::with_causal(true)");
        z + project(&causal.local_plucker_proj, geom, self.mixed)
    }

    /// Causal chunked Multi-Subspace Grassmann Flow (`O(L)` time & memory, zero host syncs).
    pub fn forward_causal(&self, x: Tensor<3>) -> Tensor<3> {
        self.forward_causal_inner(x, false).0
    }

    /// Causal chunked Multi-Subspace Grassmann Flow returning measured geometric invariants.
    pub fn forward_causal_with_invariants(&self, x: Tensor<3>) -> (Tensor<3>, GrassmannInvariants) {
        let (out, inv) = self.forward_causal_inner(x, true);
        (out, inv.expect("invariants requested"))
    }

    fn forward_causal_inner(&self, x: Tensor<3>, record_invariants: bool) -> (Tensor<3>, Option<GrassmannInvariants>) {
        let [b, l, d] = x.dims();
        let device = x.device();
        let h = self.heads;
        let r = self.head_dim;
        let m = self.subspaces;
        let k = self.rank;
        let n = b * h;

        let normed = self.norm.forward(x.clone());
        // Separate read (q) and write (k) maps into the same Grassmann ambient space R^r,
        // with local causal Gr(2, r) Plucker binding on the write key so adjacent (key, val)
        // pairs bind into a single 2-plane before entering the evolving k-subspaces.
        let q_raw = project(&self.query_proj, normed.clone(), self.mixed);
        let k_raw = self.local_plucker_bind_causal(project(&self.key_proj, normed.clone(), self.mixed));
        let v_raw = project(&self.value_proj, normed.clone(), self.mixed);
        let alpha_all = sigmoid(project(&self.write_gate, normed, self.mixed))
            .swap_dims(1, 2)
            .reshape([n, l, 1]); // [B*H, L, 1]

        // Reshape to [B*H, L, r] and unit-normalize queries & keys onto Gr(1, r).
        let q_all = q_raw
            .reshape([b, l, h, r])
            .swap_dims(1, 2)
            .reshape([n, l, r]);
        let q_hat = q_all.clone() / (q_all.powf_scalar(2.0).sum_dim(2) + EPS).sqrt();
        let k_all = k_raw
            .reshape([b, l, h, r])
            .swap_dims(1, 2)
            .reshape([n, l, r]);
        let k_hat = k_all.clone() / (k_all.powf_scalar(2.0).sum_dim(2) + EPS).sqrt();
        let v_all = v_raw
            .reshape([b, l, h, r])
            .swap_dims(1, 2)
            .reshape([n, l, r]);

        // Initial mutually orthogonal subspaces U_0: [B*H, M, r, k], value frames V_0 = 0.
        let u0 = self
            .initial_frames()
            .reshape([1, h, m, r, k])
            .expand([b, h, m, r, k])
            .reshape([n, m, r, k]);
        let mut u = u0;
        let mut v_state = Tensor::<4>::zeros([n, m, r, k], &device);

        // Broadcast learned per-(head, subspace) scalars to [B*H, ...].
        let temp = softplus(self.subspace_temp.val(), 1.0)
            .reshape([1, h, 1, m])
            .expand([b, h, 1, m])
            .reshape([n, 1, m]);
        let bias = self
            .subspace_bias
            .val()
            .reshape([1, h, 1, m])
            .expand([b, h, 1, m])
            .reshape([n, 1, m]);
        let eta = sigmoid(self.retract_step.val())
            .reshape([1, h, m, 1, 1])
            .expand([b, h, m, 1, 1])
            .reshape([n, m, 1, 1]);
        let causal = self.causal.as_ref().expect("forward_causal requires GrassmannFlowConfig::with_causal(true)");
        let gamma = sigmoid(causal.value_decay.val())
            .reshape([1, h, m, 1, 1])
            .expand([b, h, m, 1, 1])
            .reshape([n, m, 1, 1]);
        let ridge = (softplus(self.delta_ridge.val(), 1.0) + 0.1)
            .reshape([1, h, m, 1, 1])
            .expand([b, h, m, 1, 1])
            .reshape([n, m, 1, 1]);
        let local_gate = sigmoid(causal.local_chordal_gate.val())
            .reshape([1, h, 1, 1])
            .expand([b, h, 1, 1])
            .reshape([n, 1, 1]);

        let eye_k = Tensor::<2>::eye(k, &device)
            .reshape([1, 1, k, k])
            .expand([n, m, k, k]);

        let mut par_chunks = Vec::new();
        let mut orth_chunks = Vec::new();
        let mut val_chunks = Vec::new();
        let mut cos2_chunks = Vec::new();

        let mut start = 0;
        while start < l {
            let end = (start + self.chunk_size).min(l);
            let c_len = end - start;
            let q_c = q_hat.clone().slice([0..n, start..end, 0..r]); // [N, C, r]
            let k_c = k_hat.clone().slice([0..n, start..end, 0..r]); // [N, C, r]
            let v_c = v_all.clone().slice([0..n, start..end, 0..r]); // [N, C, r]
            let alpha_c = alpha_all.clone().slice([0..n, start..end, 0..1]); // [N, C, 1]

            // --- 1. Read from strictly causal prefix subspaces (U_b, V_b) using query q_c ---
            // Project q_c onto all M subspaces in one GEMM: [N, C, r] @ [N, r, M*k] -> [N, C, M, k]
            let u_flat = u.clone().swap_dims(1, 2).reshape([n, r, m * k]);
            let q_coords = q_c.clone().matmul(u_flat.clone()).reshape([n, c_len, m, k]);
            // Intrinsic principal-angle squared cosine: ||U^{(m)T} q_t||^2 in [0, 1].
            let q_cos2 = q_coords.clone().powf_scalar(2.0).sum_dim(3).squeeze_dim::<3>(3); // [N, C, M]
            let pi_q = softmax(q_cos2.clone() * temp.clone() + bias.clone(), 2); // [N, C, M]

            if record_invariants {
                cos2_chunks.push((pi_q.clone() * q_cos2).sum_dim(2)); // [N, C, 1]
            }

            // Weighted coordinates per subspace: pi_{t,m} * c_{t,m} -> [N, C, M*k]
            let w_coords = (q_coords * pi_q.unsqueeze_dim::<4>(3)).reshape([n, c_len, m * k]);
            // z_parallel = sum_m pi_{t,m} U^{(m)} c_{t,m} = w_coords @ U_flat^T
            let u_flat_t = u_flat.clone().swap_dims(1, 2); // [N, M*k, r]
            let z_par = w_coords.clone().matmul(u_flat_t); // [N, C, r]
            let z_orth = q_c.clone() - z_par.clone(); // [N, C, r]

            // Bound value readout from prefix subspaces: y_prefix = sum_m pi_{t,m} V^{(m)} c_{t,m}
            let v_flat_t = v_state
                .clone()
                .swap_dims(1, 2)
                .reshape([n, r, m * k])
                .swap_dims(1, 2); // [N, M*k, r]
            let y_prefix = w_coords.matmul(v_flat_t); // [N, C, r]

            // --- 2. Intra-chunk Gr(1, r) chordal kernel (strictly causal s < t, zero softmax/exp) ---
            // Intrinsic Gr(1, r) similarity: cos^4 theta(q_t, k_s) * alpha_s, with null partner +1.
            let y_local = if c_len > 1 {
                let dots = q_c.matmul(k_c.clone().swap_dims(1, 2)); // [N, C, C]
                let chordal = dots.powf_scalar(2.0).powf_scalar(2.0); // cos^4 theta
                // Gate source positions by their write velocity alpha_s.
                let alpha_src = alpha_c.clone().swap_dims(1, 2); // [N, 1, C]
                let tril = Tensor::<2>::ones([c_len, c_len], &device)
                    .tril(-1)
                    .reshape([1, c_len, c_len])
                    .expand([n, c_len, c_len]);
                let masked = chordal * tril * alpha_src;
                let denom = masked.clone().sum_dim(2) + 1.0; // null partner = 1.0
                (masked / denom).matmul(v_c.clone())
            } else {
                Tensor::<3>::zeros([n, c_len, r], &device)
            };

            let y_total = y_prefix + y_local * local_gate.clone();

            par_chunks.push(z_par);
            orth_chunks.push(z_orth);
            val_chunks.push(y_total);

            // --- 3. Update (U_b, V_b) -> (U_{b+1}, V_{b+1}) using write keys k_c gated by alpha_c ---
            if end < l {
                let k_coords = k_c.clone().matmul(u_flat).reshape([n, c_len, m, k]);
                let k_cos2 = k_coords.clone().powf_scalar(2.0).sum_dim(3).squeeze_dim::<3>(3);
                let pi_k = softmax(k_cos2 * temp.clone() + bias.clone(), 2) * alpha_c; // gated by write velocity!

                let c_m = k_coords.swap_dims(1, 2); // [N, M, C, k]
                let pi_m = pi_k.swap_dims(1, 2).unsqueeze_dim::<4>(3); // [N, M, C, 1]
                let z_m = pi_m.clone().sum_dim(2) + 1.0; // damped by +1 so distractor chunks produce near-zero tangent
                // Orthogonal innovation e_{t,m} = k_t - U^{(m)} c_{t,m}
                let k_exp = k_c
                    .clone()
                    .unsqueeze_dim::<4>(1)
                    .expand([n, m, c_len, r]);
                let proj_m = c_m.clone().matmul(u.clone().swap_dims(2, 3)); // [N, M, C, r]
                let e_m = k_exp - proj_m; // [N, M, C, r]
                let weighted_e_t = (e_m * pi_m.clone()).swap_dims(2, 3); // [N, M, r, C]
                let delta_u = weighted_e_t.matmul(c_m) / z_m; // [N, M, r, k]
                // Exact Cayley Plucker retraction on Gr(k, r).
                u = cayley_retract(u, delta_u, eta.clone());

                // Orthogonalized Grassmann Delta Rule for V^{(m)} on the updated frame U_{b+1}.
                // Chunk-adaptive retention: when total chunk write weight is near zero, preserve V^{(m)} intact!
                let u_new_flat = u.clone().swap_dims(1, 2).reshape([n, r, m * k]);
                let c_new = k_c
                    .matmul(u_new_flat)
                    .reshape([n, c_len, m, k])
                    .swap_dims(1, 2); // [N, M, C, k]
                let write_mass = pi_m.clone().sum_dim(2); // [N, M, 1, 1]
                let eff_gamma = gamma.clone() + (gamma.clone().neg() + 1.0) / (write_mass + 1.0);
                let v_decayed = v_state * eff_gamma; // [N, M, r, k]
                let v_pred = c_new.clone().matmul(v_decayed.clone().swap_dims(2, 3));
                let v_exp = v_c.unsqueeze_dim::<4>(1).expand([n, m, c_len, r]);
                let err = (v_exp - v_pred) * pi_m.clone(); // [N, M, C, r]
                let rhs = err.swap_dims(2, 3).matmul(c_new.clone()); // [N, M, r, k]
                let wc_t = (c_new.clone() * pi_m).swap_dims(2, 3); // [N, M, k, C]
                let gram_k = wc_t.matmul(c_new) + eye_k.clone() * ridge.clone();
                let gram_inv = invert_spd_batched(gram_k, eye_k.clone());
                v_state = v_decayed + rhs.matmul(gram_inv);
            }

            start = end;
        }

        let z_par_all = Tensor::cat(par_chunks, 1)
            .reshape([b, h, l, r])
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        let z_orth_all = Tensor::cat(orth_chunks, 1)
            .reshape([b, h, l, r])
            .swap_dims(1, 2)
            .reshape([b, l, d]);
        let y_all = Tensor::cat(val_chunks, 1)
            .reshape([b, h, l, r])
            .swap_dims(1, 2)
            .reshape([b, l, d]);

        let feats = Tensor::cat(vec![z_par_all, z_orth_all, y_all], 2); // [B, L, 3D]
        let out = x + project(&self.output, silu(feats), self.mixed);
        let invariants = if record_invariants {
            let mean_cos2 = if cos2_chunks.is_empty() {
                0.0
            } else {
                Tensor::cat(cos2_chunks, 1).mean().into_scalar::<f32>()
            };
            Some(compute_invariants(&u, mean_cos2))
        } else {
            None
        };
        (out, invariants)
    }

    /// Bidirectional 2-step geodesic Grassmann flow for masked diffusion sets (zero host syncs).
    pub fn forward_bidirectional(&self, x: Tensor<3>, valid_mask: Option<Tensor<2, Bool>>) -> Tensor<3> {
        self.forward_bidirectional_inner(x, valid_mask, false).0
    }

    /// Bidirectional 2-step geodesic Grassmann flow returning measured geometric invariants.
    pub fn forward_bidirectional_with_invariants(
        &self,
        x: Tensor<3>,
        valid_mask: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, GrassmannInvariants) {
        let (out, inv) = self.forward_bidirectional_inner(x, valid_mask, true);
        (out, inv.expect("invariants requested"))
    }

    fn forward_bidirectional_inner(
        &self,
        x: Tensor<3>,
        valid_mask: Option<Tensor<2, Bool>>,
        record_invariants: bool,
    ) -> (Tensor<3>, Option<GrassmannInvariants>) {
        let [b, l, d] = x.dims();
        let device = x.device();
        let h = self.heads;
        let r = self.head_dim;
        let m = self.subspaces;
        let k = self.rank;
        let n = b * h;

        if l == 0 {
            return (x, record_invariants.then(GrassmannInvariants::default));
        }

        // Mask padding inputs to zero before any arithmetic so even NaN padding never propagates.
        let (x_clean, mask_f) = match &valid_mask {
            Some(mask) => {
                let inv = mask.clone().bool_not().unsqueeze_dim::<3>(2).expand([b, l, d]);
                let x_zeroed = x.clone().mask_fill(inv, 0.0);
                let mf = mask
                    .clone()
                    .float()
                    .reshape([b, 1, l, 1])
                    .expand([b, h, l, 1])
                    .reshape([n, l, 1]);
                (x_zeroed, mf)
            }
            None => (x.clone(), Tensor::<3>::ones([n, l, 1], &device)),
        };

        let normed = self.norm.forward(x_clean);
        let q_raw = project(&self.query_proj, normed.clone(), self.mixed);
        let k_raw = project(&self.key_proj, normed.clone(), self.mixed);
        let v_raw = project(&self.value_proj, normed.clone(), self.mixed);
        let alpha_all = sigmoid(project(&self.write_gate, normed, self.mixed))
            .swap_dims(1, 2)
            .reshape([n, l, 1])
            * mask_f.clone();

        let q_all = q_raw
            .reshape([b, l, h, r])
            .swap_dims(1, 2)
            .reshape([n, l, r])
            * mask_f.clone();
        let q_hat = (q_all.clone() / (q_all.powf_scalar(2.0).sum_dim(2) + EPS).sqrt()) * mask_f.clone();
        let k_all = k_raw
            .reshape([b, l, h, r])
            .swap_dims(1, 2)
            .reshape([n, l, r])
            * mask_f.clone();
        let k_hat = (k_all.clone() / (k_all.powf_scalar(2.0).sum_dim(2) + EPS).sqrt()) * mask_f.clone();
        let v_all = v_raw
            .reshape([b, l, h, r])
            .swap_dims(1, 2)
            .reshape([n, l, r])
            * mask_f.clone();

        let u0 = self
            .initial_frames()
            .reshape([1, h, m, r, k])
            .expand([b, h, m, r, k])
            .reshape([n, m, r, k]);

        let m_scale = m as f32;
        let temp = (softplus(self.subspace_temp.val(), 1.0) * m_scale)
            .reshape([1, h, 1, m])
            .expand([b, h, 1, m])
            .reshape([n, 1, m]);
        let bias = self
            .subspace_bias
            .val()
            .reshape([1, h, 1, m])
            .expand([b, h, 1, m])
            .reshape([n, 1, m]);
        let eta = sigmoid(self.retract_step.val())
            .reshape([1, h, m, 1, 1])
            .expand([b, h, m, 1, 1])
            .reshape([n, m, 1, 1]);
        let ridge = bidirectional_ridge(self.delta_ridge.val())
            .reshape([1, h, m, 1, 1])
            .expand([b, h, m, 1, 1])
            .reshape([n, m, 1, 1]);

        let eye_k = Tensor::<2>::eye(k, &device)
            .reshape([1, 1, k, k])
            .expand([n, m, k, k]);

        // --- Geodesic Flow Step 1: route active slots (via k_hat * alpha) to U_0 and retract U_0 -> U_1 ---
        let u0_flat = u0.clone().swap_dims(1, 2).reshape([n, r, m * k]);
        let coords0 = k_hat.clone().matmul(u0_flat).reshape([n, l, m, k]);
        let cos2_0 = coords0.clone().powf_scalar(2.0).sum_dim(3).squeeze_dim::<3>(3);
        let pi0 = softmax(cos2_0 * temp.clone() + bias.clone(), 2) * alpha_all.clone();

        let z_m0 = pi0.clone().sum_dim(1).swap_dims(1, 2).unsqueeze_dim::<4>(3) + 1.0; // [N, M, 1, 1]
        // Factored contraction avoids [N, M, L, r]; cayley_retract projects horizontally (U_0^T Delta = 0).
        let weighted_c0 = (coords0 * pi0.unsqueeze_dim::<4>(3)).reshape([n, l, m * k]);
        let delta_u = k_hat.clone().swap_dims(1, 2).matmul(weighted_c0).reshape([n, r, m, k]).swap_dims(1, 2) / z_m0;
        let u1 = cayley_retract(u0, delta_u, eta);

        // --- Geodesic Flow Step 2: fit V_1 via z_m1-normalized exact Cholesky solve, then LOO readout ---
        let u1_flat = u1.clone().swap_dims(1, 2).reshape([n, r, m * k]);
        let k_coords1 = k_hat.matmul(u1_flat.clone()).reshape([n, l, m, k]);
        let k_cos2_1 = k_coords1.clone().powf_scalar(2.0).sum_dim(3).squeeze_dim::<3>(3);
        let pi_k1 = softmax(k_cos2_1 * temp.clone() + bias.clone(), 2) * alpha_all;

        let z_m1 = pi_k1.clone().sum_dim(1).swap_dims(1, 2).unsqueeze_dim::<4>(3) + 1e-4; // [N, M, 1, 1]
        let c_m1 = k_coords1.clone().swap_dims(1, 2); // [N, M, L, k]
        let pi_m1 = pi_k1.clone().swap_dims(1, 2).unsqueeze_dim::<4>(3); // [N, M, L, 1]
        let weighted_c1 = (k_coords1.clone() * pi_k1.unsqueeze_dim::<4>(3)).reshape([n, l, m * k]);
        let rhs = v_all.clone().swap_dims(1, 2).matmul(weighted_c1).reshape([n, r, m, k]).swap_dims(1, 2) / z_m1.clone(); // [N, M, r, k]
        let gram_k = (c_m1.clone() * pi_m1.clone()).swap_dims(2, 3).matmul(c_m1.clone()) / z_m1.clone() + eye_k.clone() * ridge;
        let gram_inv = invert_spd_batched(gram_k, eye_k); // [N, M, k, k]
        let v1 = rhs.matmul(gram_inv.clone()); // [N, M, r, k]

        // Per-slot readouts via q_hat: agreement z_parallel, orthogonal novelty z_orth,
        // and exact Sherman-Morrison Leave-One-Out bound value y_sub (H147, zero 4D tensors).
        let q_coords1 = q_hat.clone().matmul(u1_flat.clone()).reshape([n, l, m, k]);
        let q_cos2_1 = q_coords1.clone().powf_scalar(2.0).sum_dim(3).squeeze_dim::<3>(3);
        let pi_q1 = softmax(q_cos2_1.clone() * temp + bias, 2) * mask_f.clone();
        let cos2_for_inv = record_invariants.then(|| (pi_q1.clone() * q_cos2_1).sum());

        let pi_q4 = pi_q1.unsqueeze_dim::<4>(3); // [N, L, M, 1]
        let w_coords = (q_coords1.clone() * pi_q4.clone()).reshape([n, l, m * k]);
        let z_par = w_coords.matmul(u1_flat.swap_dims(1, 2)); // [N, L, r]
        let z_orth = (q_hat - z_par.clone()) * mask_f.clone(); // [N, L, r]

        // Exact Sherman-Morrison LOO with frozen z_m1:
        // y_sub_loo(t) = sum_m pi_{q,t,m} [ V_m (p_{t,m} + alpha_{t,m} c_{t,m}) - alpha_{t,m} v_t ]
        let w_m = pi_m1 / z_m1; // [N, M, L, 1]
        let u_m = c_m1.clone().matmul(gram_inv); // [N, M, L, k]
        let cu = (c_m1 * u_m.clone()).sum_dim(3); // [N, M, L, 1]
        let d_m = ((w_m.clone() * cu).neg() + 1.0).clamp_min(1e-5); // [N, M, L, 1]
        let q_m1 = q_coords1.clone().swap_dims(1, 2); // [N, M, L, k]
        let up = (u_m * q_m1).sum_dim(3); // [N, M, L, 1]
        let alpha_m = ((w_m * up) / d_m).swap_dims(1, 2); // [N, L, M, 1]
        let loo_coords = ((q_coords1 + k_coords1 * alpha_m.clone()) * pi_q4.clone()).reshape([n, l, m * k]);
        let self_coeff = (pi_q4 * alpha_m).sum_dim(2).squeeze_dim::<3>(2); // [N, L, 1]
        let v1_flat_t = v1.swap_dims(1, 2).reshape([n, r, m * k]).swap_dims(1, 2);
        let y_sub = (loo_coords.matmul(v1_flat_t) - v_all * self_coeff) * mask_f.clone(); // [N, L, r]

        let z_par_out = z_par.reshape([b, h, l, r]).swap_dims(1, 2).reshape([b, l, d]);
        let z_orth_out = z_orth.reshape([b, h, l, r]).swap_dims(1, 2).reshape([b, l, d]);
        let y_sub_out = y_sub.reshape([b, h, l, r]).swap_dims(1, 2).reshape([b, l, d]);

        let feats = Tensor::cat(vec![z_par_out, z_orth_out, y_sub_out], 2);
        let delta_out = project(&self.output, silu(feats), self.mixed);
        let delta_masked = match valid_mask {
            Some(mask) => delta_out.mask_fill(mask.bool_not().unsqueeze_dim::<3>(2).expand([b, l, d]), 0.0),
            None => delta_out,
        };
        let invariants = if let Some(cos2_sum) = cos2_for_inv {
            let valid_total = mask_f.sum().into_scalar::<f32>().max(1.0);
            let mean_cos2 = cos2_sum.into_scalar::<f32>() / valid_total;
            Some(compute_invariants(&u1, mean_cos2))
        } else {
            None
        };
        (x + delta_masked, invariants)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_autodiff() -> Device {
        Device::ndarray().autodiff()
    }

    #[test]
    fn initial_frames_and_cayley_retraction_are_strictly_orthonormal() {
        let device = Device::ndarray();
        let layer = GrassmannFlowConfig::new()
            .with_hidden(64)
            .with_heads(2)
            .with_subspaces(4)
            .with_rank(8)
            .init(&device);
        let u0 = layer.initial_frames(); // [2, 4, 32, 8]
        let inv0 = compute_invariants(&u0, 0.0);
        assert!(
            inv0.max_orthonormality_error < 1e-5,
            "initial frames must be strictly orthonormal, got {}",
            inv0.max_orthonormality_error
        );
        assert!(
            inv0.mean_chordal_overlap < 1e-5,
            "initial orthogonal partition must have zero chordal overlap, got {}",
            inv0.mean_chordal_overlap
        );

        // Apply a large arbitrary tangent update and check exact manifold preservation.
        let delta = Tensor::<4>::random([2, 4, 32, 8], burn::tensor::Distribution::Normal(0.0, 3.0), &device);
        let eta = Tensor::<4>::full([2, 4, 1, 1], 0.95, &device);
        let u1 = cayley_retract(u0, delta, eta);
        let inv1 = compute_invariants(&u1, 0.0);
        assert!(
            inv1.max_orthonormality_error < 1e-5,
            "Cayley retraction must preserve U^T U = I_k, got {}",
            inv1.max_orthonormality_error
        );
    }

    #[test]
    fn principal_angle_routing_is_basis_invariant() {
        let device = Device::ndarray();
        let layer = GrassmannFlowConfig::new()
            .with_hidden(64)
            .with_heads(2)
            .with_subspaces(4)
            .with_rank(8)
            .init(&device);
        let u0 = layer.initial_frames(); // [2, 4, 32, 8]
        // Construct an arbitrary orthogonal basis change R in SO(8) per (head, subspace).
        let s = Tensor::<4>::random([2, 4, 8, 8], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let skew = s.clone() - s.swap_dims(2, 3);
        let a = skew.clone() * 0.5 / (skew.powf_scalar(2.0).sum_dim(3).sum_dim(2) + 1.0).sqrt();
        let eye = Tensor::<2>::eye(8, &device).reshape([1, 1, 8, 8]).expand([2, 4, 8, 8]);
        let inv = invert_identity_plus_small_spd(a.clone().swap_dims(2, 3).matmul(a.clone()), eye.clone());
        let i_minus_a = eye - a;
        let rot = i_minus_a.clone().matmul(inv).matmul(i_minus_a); // [2, 4, 8, 8] in SO(8)
        let u_rot = u0.clone().matmul(rot);

        let k_raw = Tensor::<3>::random([2, 5, 32], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let k_hat = k_raw.clone() / (k_raw.powf_scalar(2.0).sum_dim(2) + EPS).sqrt();

        let cos2 = |u: Tensor<4>| {
            let flat = u.swap_dims(1, 2).reshape([2, 32, 32]);
            k_hat.clone().matmul(flat).reshape([2, 5, 4, 8]).powf_scalar(2.0).sum_dim(3)
        };
        let diff = (cos2(u0) - cos2(u_rot)).abs().max().into_scalar::<f32>();
        assert!(diff < 1e-5, "principal-angle cos^2 must be invariant to basis rotation U -> U R, got {diff}");
    }

    #[test]
    fn forward_causal_is_strictly_causal_and_differentiable() {
        let device = cpu_autodiff();
        let layer = GrassmannFlowConfig::new()
            .with_hidden(64)
            .with_heads(2)
            .with_subspaces(4)
            .with_rank(8)
            .with_chunk_size(8)
            .with_causal(true)
            .init(&device);
        let x1 = Tensor::<3>::random([2, 20, 64], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        // Perturb only tokens at positions >= 11 (crossing a chunk boundary at 8 and 16).
        let perturb = Tensor::cat(
            vec![
                Tensor::<3>::zeros([2, 11, 64], &device),
                Tensor::<3>::full([2, 9, 64], 5.0, &device),
            ],
            1,
        );
        let x2 = x1.clone() + perturb;

        let (y1, inv1) = layer.forward_causal_with_invariants(x1.clone());
        let y2 = layer.forward_causal(x2);
        assert!(inv1.max_orthonormality_error < 1e-5);

        let prefix_diff = (y1.clone().slice([0..2, 0..11, 0..64]) - y2.slice([0..2, 0..11, 0..64]))
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(
            prefix_diff < 1e-5,
            "future tokens leaked into causal prefix: max diff = {prefix_diff}"
        );

        // Verify backward produces finite gradients on the skew generator and output projection.
        let grads = y1.powf_scalar(2.0).mean().backward();
        let skew_grad = layer.init_skew.grad(&grads).expect("init_skew gradient");
        let grad_norm = skew_grad.powf_scalar(2.0).sum().sqrt().into_scalar::<f32>();
        assert!(grad_norm.is_finite() && grad_norm > 0.0, "expected finite nonzero init_skew grad, got {grad_norm}");
    }

    #[test]
    fn forward_bidirectional_isolates_padding_and_zero_init_is_exact_identity() {
        let device = cpu_autodiff();
        let layer = GrassmannFlowConfig::new()
            .with_hidden(64)
            .with_heads(2)
            .with_subspaces(4)
            .with_rank(8)
            .with_zero_init_output(true)
            .init(&device);
        let x = Tensor::<3>::random([2, 6, 64], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let mask = Tensor::<2, Bool>::from_bool(
            burn::tensor::TensorData::new(
                vec![
                    true, true, true, true, false, false,
                    true, true, true, false, false, false,
                ],
                [2, 6],
            ),
            &device,
        );
        let (y_zero, inv) = layer.forward_bidirectional_with_invariants(x.clone(), Some(mask.clone()));
        assert!(inv.max_orthonormality_error < 1e-5);
        let identity_err = (y_zero - x.clone()).abs().max().into_scalar::<f32>();
        assert!(identity_err < 1e-6, "zero_init_output must be exact identity, got {identity_err}");

        // Non-zero output projection: verify padding with extreme values cannot leak into valid slots.
        let active = GrassmannFlowConfig::new()
            .with_hidden(64)
            .with_heads(2)
            .with_subspaces(4)
            .with_rank(8)
            .init(&device);
        let x_bad_pad = Tensor::cat(
            vec![
                x.clone().slice([0..2, 0..3, 0..64]),
                Tensor::<3>::full([2, 3, 64], 1e4, &device),
            ],
            1,
        );
        let mask3 = Tensor::<2, Bool>::from_bool(
            burn::tensor::TensorData::new(
                vec![
                    true, true, true, false, false, false,
                    true, true, true, false, false, false,
                ],
                [2, 6],
            ),
            &device,
        );
        let y_a = active.forward_bidirectional(x, Some(mask3.clone()));
        let y_b = active.forward_bidirectional(x_bad_pad, Some(mask3));
        let leak = (y_a.clone().slice([0..2, 0..3, 0..64]) - y_b.slice([0..2, 0..3, 0..64]))
            .abs()
            .max()
            .into_scalar::<f32>();
        assert!(leak < 1e-5, "padded slots leaked into valid slots: {leak}");

        // Verify bidirectional backward produces finite nonzero gradients.
        let grads = y_a.powf_scalar(2.0).mean().backward();
        let skew_grad = active.init_skew.grad(&grads).expect("bidir init_skew gradient");
        let grad_norm = skew_grad.powf_scalar(2.0).sum().sqrt().into_scalar::<f32>();
        assert!(grad_norm.is_finite() && grad_norm > 0.0, "expected finite nonzero bidir grad, got {grad_norm}");
    }

    #[test]
    fn h147_cholesky_inverse_exact_at_high_condition_number_and_differentiable() {
        let device = cpu_autodiff();
        let eye = Tensor::<2>::eye(8, &device).reshape([1, 1, 8, 8]).expand([2, 3, 8, 8]);
        // 1. Realistic correlated unit-key Gram regime (||c|| <= 1, ridge = 0.1): FP32 Cholesky hits < 1e-5 residual.
        let r_raw = Tensor::<4>::random([2, 3, 8, 2], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let r_norm = r_raw.clone() / (r_raw.powf_scalar(2.0).sum_dim(2) + 1e-6).sqrt();
        let a_norm = (r_norm.clone().matmul(r_norm.swap_dims(2, 3)) + eye.clone() * 0.1).detach().require_grad();
        let inv_norm = invert_spd_batched(a_norm.clone(), eye.clone());
        let resid_norm = (a_norm.clone().matmul(inv_norm.clone()) - eye.clone())
            .powf_scalar(2.0).sum_dim(3).sum_dim(2).sqrt().max().into_scalar::<f32>();
        assert!(resid_norm < 1e-5, "Cholesky inverse residual too high on correlated Gram: {resid_norm}");

        // 2. Extreme ill-conditioned stress (kappa ~ 3e4): stays at IEEE-754 FP32 limit (kappa * eps ~ 5e-3).
        let r = Tensor::<4>::random([2, 3, 8, 2], burn::tensor::Distribution::Normal(0.0, 10.0), &device);
        let a = (r.clone().matmul(r.swap_dims(2, 3)) + eye.clone() * 0.05).detach().require_grad();
        let a_inv = invert_spd_batched(a.clone(), eye.clone());
        let resid = (a.clone().matmul(a_inv.clone()) - eye)
            .powf_scalar(2.0).sum_dim(3).sum_dim(2).sqrt().max().into_scalar::<f32>();
        assert!(resid < 1e-2, "Cholesky inverse exceeded FP32 kappa*eps bound at kappa~3e4: {resid}");

        let grads = inv_norm.powf_scalar(2.0).sum().backward();
        let grad = a_norm.grad(&grads).expect("gradient wrt A");
        let gnorm = grad.powf_scalar(2.0).sum().sqrt().into_scalar::<f32>();
        assert!(gnorm.is_finite() && gnorm > 0.0, "expected finite nonzero Cholesky gradient, got {gnorm}");
    }

    #[test]
    fn h155_bidirectional_ridge_cholesky_matches_rank_one_oracle_cpu() {
        let device = cpu_autodiff();
        let check = |name: &str, direction: &[f32], scales: &[f32], weights: &[f32]| {
            let (slots, rank) = (scales.len(), direction.len());
            let raw = Tensor::<2>::full([1, 1], -16.0, &device).require_grad();
            let ridge = bidirectional_ridge(raw.clone());
            let lambda = f64::from(ridge.clone().into_scalar::<f32>());
            assert!((1e-4..1.01e-4).contains(&lambda), "{name}: expected the lower ridge floor, got {lambda}");

            let keys = scales.iter().flat_map(|&scale| direction.iter().map(move |&entry| scale * entry))
                .collect::<Vec<_>>();
            let keys = Tensor::<1>::from_floats(keys.as_slice(), &device).reshape([1, 1, slots, rank]);
            let weights_tensor = Tensor::<1>::from_floats(weights, &device).reshape([1, 1, slots, 1]);
            let mass = weights_tensor.clone().sum_dim(2) + 1e-4;
            let eye = Tensor::<2>::eye(rank, &device).reshape([1, 1, rank, rank]);
            let gram = (keys.clone() * weights_tensor).swap_dims(2, 3).matmul(keys) / mass
                + eye.clone() * ridge.reshape([1, 1, 1, 1]);
            let inverse = invert_spd_batched(gram.clone(), eye.clone());

            // The projected covariance has one nonzero eigenvalue at most. Invert it in f64
            // using its eigenvalue along the key direction and lambda on the orthogonal space.
            let mass64 = weights.iter().map(|&weight| f64::from(weight)).sum::<f64>() + 1e-4;
            let coefficient = scales.iter().zip(weights).map(|(&scale, &weight)| {
                f64::from(weight) * f64::from(scale).powi(2)
            }).sum::<f64>() / mass64;
            let trace = coefficient * direction.iter().map(|&entry| f64::from(entry).powi(2)).sum::<f64>();
            let condition = if rank == 1 { 1.0 } else { 1.0 + trace / lambda };
            // Account for rank-wise dot products and the scalar factorization/solve rounding.
            let tolerance = (rank as f64 + 3.0) * f64::from(f32::EPSILON) * condition;
            let correction = coefficient / (lambda * (lambda + trace));
            let entries = inverse.clone().inner().to_data().try_to_vec_as::<f32>().unwrap();
            let mut squared_error = 0.0;
            let mut squared_reference = 0.0;
            for (row, &left) in direction.iter().enumerate() {
                for (column, &right) in direction.iter().enumerate() {
                    let diagonal = if row == column { lambda.recip() } else { 0.0 };
                    let expected = diagonal - correction * f64::from(left) * f64::from(right);
                    let actual = f64::from(entries[row * rank + column]);
                    assert!(actual.is_finite(), "{name}: nonfinite inverse entry ({row}, {column})");
                    squared_error += (actual - expected).powi(2);
                    squared_reference += expected.powi(2);
                }
            }
            let relative_error = (squared_error / squared_reference).sqrt();
            let residual = (gram.matmul(inverse.clone()) - eye.clone()).abs().max().into_scalar::<f32>();
            assert!(relative_error <= tolerance, "{name}: relative f64 oracle error {relative_error}, tolerance {tolerance}");
            assert!(f64::from(residual) <= tolerance, "{name}: inverse residual {residual}, tolerance {tolerance}");

            let gradients = (inverse * eye).sum().backward();
            let ridge_gradient = raw.grad(&gradients).expect("ridge gradient").into_scalar::<f32>();
            assert!(ridge_gradient.is_finite() && ridge_gradient < 0.0, "{name}: ridge gradient {ridge_gradient}");
        };

        let direction = [0.5, -0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0];
        check("rank one", &[1.0], &[0.25, -0.5, 1.0], &[0.125, 0.25, 0.5]);
        check("identical keys", &direction, &[1.0; 3], &[0.125, 0.25, 0.5]);
        check("single slot", &direction, &[1.0], &[0.75]);
        check("masked slots", &direction, &[1.0, 10_000.0, -0.25], &[0.5, 0.0, 0.25]);
        check("all slots masked", &direction, &[10_000.0, -10_000.0], &[0.0; 2]);
    }

    #[test]
    fn h147_sherman_morrison_loo_matches_direct_deletion_and_zeroes_single_slot_echo() {
        let device = Device::ndarray();
        let (n, m, l, k, r) = (2usize, 3usize, 5usize, 4usize, 6usize);
        let c_m = Tensor::<4>::random([n, m, l, k], burn::tensor::Distribution::Normal(0.0, 0.5), &device);
        let q_m = Tensor::<4>::random([n, m, l, k], burn::tensor::Distribution::Normal(0.0, 0.5), &device);
        let pi_m = sigmoid(Tensor::<4>::random([n, m, l, 1], burn::tensor::Distribution::Normal(0.0, 1.0), &device));
        let pi_q = softmax(Tensor::<3>::random([n, l, m], burn::tensor::Distribution::Normal(0.0, 1.0), &device), 2);
        let v_all = Tensor::<3>::random([n, l, r], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let ridge = Tensor::<4>::full([n, m, 1, 1], 0.25, &device);
        let eye_k = Tensor::<2>::eye(k, &device).reshape([1, 1, k, k]).expand([n, m, k, k]);
        let z_m = pi_m.clone().sum_dim(2) + 1e-4; // [N, M, 1, 1]

        // Vectorized Sherman-Morrison LOO.
        let k_coords = c_m.clone().swap_dims(1, 2); // [N, L, M, k]
        let q_coords = q_m.clone().swap_dims(1, 2); // [N, L, M, k]
        let pi_k = pi_m.clone().swap_dims(1, 2); // [N, L, M, 1]
        let wc = (k_coords.clone() * pi_k).reshape([n, l, m * k]);
        let rhs = v_all.clone().swap_dims(1, 2).matmul(wc).reshape([n, r, m, k]).swap_dims(1, 2) / z_m.clone();
        let gram = (c_m.clone() * pi_m.clone()).swap_dims(2, 3).matmul(c_m.clone()) / z_m.clone() + eye_k.clone() * ridge.clone();
        let gram_inv = invert_spd_batched(gram, eye_k.clone());
        let v1 = rhs.matmul(gram_inv.clone());
        let w_m = pi_m.clone() / z_m.clone();
        let u_m = c_m.clone().matmul(gram_inv);
        let cu = (c_m.clone() * u_m.clone()).sum_dim(3);
        let d_m = ((w_m.clone() * cu).neg() + 1.0).clamp_min(1e-5);
        let up = (u_m * q_m.clone()).sum_dim(3);
        let alpha_m = ((w_m * up) / d_m).swap_dims(1, 2);
        let pi_q4 = pi_q.unsqueeze_dim::<4>(3);
        let loo_coords = ((q_coords.clone() + k_coords * alpha_m.clone()) * pi_q4.clone()).reshape([n, l, m * k]);
        let self_coeff = (pi_q4.clone() * alpha_m).sum_dim(2).squeeze_dim::<3>(2);
        let v1_flat_t = v1.swap_dims(1, 2).reshape([n, r, m * k]).swap_dims(1, 2);
        let y_loo = loo_coords.matmul(v1_flat_t) - v_all.clone() * self_coeff;

        // Direct deletion reference for each slot t with shared z_m, q_m held fixed.
        let mut max_err = 0.0f32;
        for t in 0..l {
            let mut keep_data = vec![1.0f32; l];
            keep_data[t] = 0.0;
            let keep = Tensor::<1>::from_floats(keep_data.as_slice(), &device).reshape([1, 1, l, 1]);
            let pi_minus = pi_m.clone() * keep;
            let pi_minus_l = pi_minus.clone().swap_dims(1, 2);
            let wc_minus = (c_m.clone().swap_dims(1, 2) * pi_minus_l).reshape([n, l, m * k]);
            let rhs_minus = v_all.clone().swap_dims(1, 2).matmul(wc_minus).reshape([n, r, m, k]).swap_dims(1, 2) / z_m.clone();
            let gram_minus = (c_m.clone() * pi_minus).swap_dims(2, 3).matmul(c_m.clone()) / z_m.clone() + eye_k.clone() * ridge.clone();
            let v_minus = rhs_minus.matmul(invert_spd_batched(gram_minus, eye_k.clone()));
            let q_t = (q_coords.clone().slice([0..n, t..t + 1, 0..m, 0..k]) * pi_q4.clone().slice([0..n, t..t + 1, 0..m, 0..1])).reshape([n, 1, m * k]);
            let v_minus_t = v_minus.swap_dims(1, 2).reshape([n, r, m * k]).swap_dims(1, 2);
            let expected_t = q_t.matmul(v_minus_t);
            let actual_t = y_loo.clone().slice([0..n, t..t + 1, 0..r]);
            let err = (actual_t - expected_t).abs().max().into_scalar::<f32>();
            max_err = max_err.max(err);
        }
        assert!(max_err < 1e-5, "Sherman-Morrison LOO diverged from direct deletion: {max_err}");

        // Single-slot (L=1) exact zero self-echo check.
        let c1 = c_m.slice([0..1, 0..m, 0..1, 0..k]);
        let pi1 = Tensor::<4>::ones([1, m, 1, 1], &device);
        let z1 = pi1.clone().sum_dim(2) + 1e-4;
        let v1_in = v_all.slice([0..1, 0..1, 0..r]);
        let eye1 = Tensor::<2>::eye(k, &device).reshape([1, 1, k, k]).expand([1, m, k, k]);
        let ridge1 = Tensor::<4>::full([1, m, 1, 1], 0.25, &device);
        let rhs1 = v1_in.clone().swap_dims(1, 2).matmul(c1.clone().swap_dims(1, 2).reshape([1, 1, m * k])).reshape([1, r, m, k]).swap_dims(1, 2) / z1.clone();
        let g1 = (c1.clone() * pi1.clone()).swap_dims(2, 3).matmul(c1.clone()) / z1.clone() + eye1.clone() * ridge1;
        let g1_inv = invert_spd_batched(g1, eye1);
        let vm1 = rhs1.matmul(g1_inv.clone());
        let w1 = pi1 / z1;
        let u1 = c1.clone().matmul(g1_inv);
        let cu1 = (c1.clone() * u1.clone()).sum_dim(3);
        let d1 = ((w1.clone() * cu1).neg() + 1.0).clamp_min(1e-5);
        let up1 = (u1 * c1.clone()).sum_dim(3);
        let a1 = ((w1 * up1) / d1).swap_dims(1, 2);
        let pi_q1 = Tensor::<4>::full([1, 1, m, 1], 1.0 / m as f32, &device);
        let lc1 = ((c1.clone().swap_dims(1, 2) + c1.swap_dims(1, 2) * a1.clone()) * pi_q1.clone()).reshape([1, 1, m * k]);
        let sc1 = (pi_q1 * a1).sum_dim(2).squeeze_dim::<3>(2);
        let y1 = lc1.matmul(vm1.swap_dims(1, 2).reshape([1, r, m * k]).swap_dims(1, 2)) - v1_in * sc1;
        let self_echo = y1.abs().max().into_scalar::<f32>();
        assert!(self_echo < 1e-5, "single-slot LOO must have zero self-echo, got {self_echo}");
    }

    #[test]
    fn h147_bidirectional_omits_dead_causal_parameters() {
        let device = Device::ndarray();
        let bidir = GrassmannFlowConfig::new().init(&device);
        let causal = GrassmannFlowConfig::new().with_causal(true).init(&device);
        assert!(bidir.causal.is_none());
        assert!(causal.causal.is_some());
        assert_eq!(causal.num_params() - bidir.num_params(), 524_868);
    }
}
