//! Latent n-gram lookup memory (Lngram, single table), spec §3.3.
//!
//! Hidden states are discretized into `routes` symbols of `bits_per_route` bits each. For every n-gram order the
//! ordered run of adjacent route symbols addresses one exact row of that order's table. The rows are read out
//! through shared key/value projections with context-aware sigmoid gates, then optionally smoothed using adjacent
//! tokens in the same document. The bidirectional encoder reads each gram at its central token or central pair.
//!
//! Equations, the counterfactual surrogate gradient of the discretizer and every adaptation of the paper are
//! documented in `docs/references/lngram.md`.

mod routing;
#[cfg(test)]
mod routing_tests;

use burn::module::{Initializer, Param};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, RmsNorm, RmsNormConfig};
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, silu};
use dre_core::BatchLayout;

/// How the discretizer receives gradients through the hard addressing path (paper §2.5, App. A).
/// Simplification E20 (paper-backed training approximation): the default one-bit rule substitutes a
/// counterfactual surrogate for the hard lookup's unavailable ordinary derivative; it is not the derivative
/// of the discrete address. Forward addressing and table lookup remain exact. LocalExpectation is another
/// paper-backed surrogate, not a straight-through exact gradient.
#[derive(Config, Debug, Copy, PartialEq, Eq)]
pub enum SurrogateGradient {
    /// One-bit counterfactual (App. A.3, `Approximate_gradient_backpropagation.py`):
    /// `∂L/∂z_j = λ τ p_j (1 − p_j) ⟨g, E_j⁽¹⁾ − E_j⁽⁰⁾⟩`, the two rows reached by forcing bit `j` to 1 or 0.
    OneBit,
    /// Local expectation over all `K` symbols of one n-gram slot (App. A.2, `Single_table_Lngram.py`):
    /// `∂L/∂z_j = λ τ Σ_c P(c|z) (β_j(c) − p_j) ⟨g, E_c⟩`.
    LocalExpectation,
}

/// Configuration of one Lngram module. Defaults are the spec §3.3 / §13 values.
#[derive(Config, Debug)]
pub struct LngramConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    /// Width of the input and output features.
    #[config(default = 640)]
    pub d_model: usize,
    // Simplification E12 (spec design): defaults are independent configuration dimensions:
    // routes=64, bits_per_route=4, memory_dim=8 and orders=[2,3]; none of the first three constrains orders.
    /// Number of discrete routes `R`.
    #[config(default = 64)]
    pub routes: usize,
    /// Bits per route `m`; each route symbol takes `K = 2^m` values.
    #[config(default = 4)]
    pub bits_per_route: usize,
    /// Width `d_m` of one table row.
    #[config(default = 8)]
    pub memory_dim: usize,
    /// N-gram orders, one table each.
    #[config(default = "vec![2, 3]")]
    pub orders: Vec<usize>,
    /// Depthwise 3-tap bidirectional smoothing of the readout (`Y = V + SiLU(conv(RMSNorm(V)))`).
    #[config(default = true)]
    pub smoothing: bool,
    /// Distance between smoothing taps. The encoder default uses the immediately adjacent tokens.
    #[config(default = "None")]
    pub smoothing_dilation: Option<usize>,
    /// Discretizer gradient rule.
    #[config(default = "SurrogateGradient::OneBit")]
    pub surrogate: SurrogateGradient,
    /// Temperature `τ` of the bit probabilities `p = σ(τ z)`.
    #[config(default = 1.0)]
    pub surrogate_temperature: f64,
    /// Global scale `λ` of the surrogate gradient.
    #[config(default = 1.0)]
    pub surrogate_scale: f64,
    /// Standard deviation of the discretizer and key/value projection weights (biases start at zero).
    #[config(default = 0.02)]
    pub init_std: f64,
    /// Initialization of the n-gram tables (the official implementation starts from zeros).
    #[config(default = "Initializer::Zeros")]
    pub table_initializer: Initializer,
    /// Epsilon of every RMSNorm in the module.
    #[config(default = 8e-7)]
    pub norm_epsilon: f64,
}

impl LngramConfig {
    /// Symbols per route, `K = 2^bits_per_route`.
    pub fn alphabet(&self) -> usize {
        assert!((1..=16).contains(&self.bits_per_route), "bits_per_route must be in 1..=16");
        1 << self.bits_per_route
    }

    /// Rows of the table for `order`: `R · K^order`, within the routing kernel's i32 address space.
    pub fn table_rows(&self, order: usize) -> usize {
        assert!(self.routes > 0, "Lngram needs at least one route");
        assert!(order > 0, "n-gram orders start at 1");
        let exponent = u32::try_from(order).expect("n-gram order exceeds u32");
        self.alphabet().checked_pow(exponent)
            .and_then(|rows| self.routes.checked_mul(rows))
            .filter(|&rows| rows <= i32::MAX as usize)
            .expect("Lngram table exceeds i32 address space")
    }

    pub fn init(&self, device: &Device) -> Lngram {
        assert!(!self.orders.is_empty(), "Lngram needs at least one n-gram order");
        let mut sorted = self.orders.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert!(sorted.len() == self.orders.len(), "n-gram orders must be distinct: {:?}", self.orders);
        assert!(sorted[0] >= 1, "n-gram orders start at 1: {:?}", self.orders);
        // Validate the exact exponential support before allocation or narrowing to kernel indices.
        for &order in &self.orders {
            self.table_rows(order);
        }
        let weights = Initializer::Normal { mean: 0.0, std: self.init_std };
        let norm = || RmsNormConfig::new(self.d_model).with_epsilon(self.norm_epsilon).init(device);
        let projection = || {
            let mut linear = LinearConfig::new(self.routes * self.memory_dim, self.d_model)
                .with_initializer(weights.clone())
                .init(device);
            linear.bias = Some(Initializer::Zeros.init([self.d_model], device));
            linear
        };
        let smoothing = self.smoothing.then(|| Smoothing {
            norm: norm(),
            weight: Initializer::Zeros.init([3, self.d_model], device),
            dilation: self.smoothing_dilation.unwrap_or(1),
        });
        Lngram {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            discretizer_norm: norm(),
            discretizer: LinearConfig::new(self.d_model, self.routes * self.bits_per_route)
                .with_bias(false)
                .with_initializer(weights.clone())
                .init(device),
            tables: self
                .orders
                .iter()
                .map(|&order| {
                    EmbeddingConfig::new(self.table_rows(order), self.memory_dim)
                        .with_initializer(self.table_initializer.clone())
                        .init(device)
                })
                .collect(),
            key: projection(),
            value: projection(),
            query_norm: norm(),
            key_norm: norm(),
            smoothing,
            orders: self.orders.clone(),
            routes: self.routes,
            bits_per_route: self.bits_per_route,
            memory_dim: self.memory_dim,
            surrogate: self.surrogate,
            surrogate_temperature: self.surrogate_temperature,
            surrogate_scale: self.surrogate_scale,
        }
    }
}

/// One Lngram module: discretizer, one exact table per order, context-aware readout, optional smoothing.
#[derive(Module, Debug)]
pub struct Lngram {
    mixed: bool,
    /// RMSNorm in front of the discretizer (paper: `U = RMSNorm(H)`).
    pub discretizer_norm: RmsNorm,
    /// `W_q: [d_model, routes · bits_per_route]`, no bias.
    pub discretizer: Linear,
    /// One table per order, `[routes · K^n, memory_dim]`, with the first symbol at radix power zero.
    pub tables: Vec<Embedding>,
    /// `W_K, b_K: routes · memory_dim → d_model`, shared across orders.
    pub key: Linear,
    /// `W_V, b_V: routes · memory_dim → d_model`, shared across orders.
    pub value: Linear,
    /// RMSNorm of the gate query (the module input).
    pub query_norm: RmsNorm,
    /// RMSNorm of the per-order keys.
    pub key_norm: RmsNorm,
    pub smoothing: Option<Smoothing>,
    pub orders: Vec<usize>,
    pub routes: usize,
    pub bits_per_route: usize,
    pub memory_dim: usize,
    #[module(skip)]
    pub surrogate: SurrogateGradient,
    pub surrogate_temperature: f64,
    pub surrogate_scale: f64,
}

/// Depthwise 3-tap convolution over `RMSNorm(V)` with taps at `t − dilation`, `t`, `t + dilation`; taps outside
/// the position's document read zero.
#[derive(Module, Debug)]
pub struct Smoothing {
    pub norm: RmsNorm,
    /// `[3, d_model]`: rows are the taps at `t − dilation`, `t`, `t + dilation`. Starts at zero.
    pub weight: Param<Tensor<2>>,
    pub dilation: usize,
}

/// Discrete route codes of a batch, as produced by the forward pass.
#[derive(Debug, Clone)]
pub struct RouteCodes {
    /// Route symbols `a_{t,r} ∈ [0, K)`, `[B, T, R]`.
    pub symbols: Tensor<3, Int>,
    /// Exact table rows at each gram's left center, in [`Lngram::orders`] order, shaped `[B,T,R]`.
    /// Missing windows and padding use `-1`. An even-order gram also serves the next token as its right center.
    pub addresses: Vec<Tensor<3, Int>>,
}

impl Lngram {
    /// Symbols per route, `K`.
    pub fn alphabet(&self) -> usize {
        1 << self.bits_per_route
    }

    /// `[B, T, d] -> [B, T, d]`. Lookups never cross document limits, padding never reaches valid positions and
    /// padded outputs are exactly zero.
    pub fn forward(&self, u: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens, d_model] = u.dims();
        let padding=layout.invalid.clone().expand([batch,tokens,d_model]);
        let u=u.mask_fill(padding.clone(),0.0);
        let logits = self.discretizer_logits(u.clone());
        let bits = self.bits(logits.clone());
        let symbols = self.symbols(bits, layout);
        // Bit probabilities only exist to carry the surrogate gradient; inference skips them.
        let probabilities = logits.is_tracked().then(|| {
            sigmoid(logits.reshape([batch, tokens, self.routes, self.bits_per_route]).mul_scalar(self.surrogate_temperature))
        });
        let addresses = routing::addresses(&symbols, &self.orders, self.alphabet(), layout);

        let mut memories = Vec::with_capacity(self.orders.len());
        for (index, (table, &order)) in self.tables.iter().zip(&self.orders).enumerate() {
            let rows = self.alphabet().pow(order as u32);
            let local = addresses.clone().slice_dim(0, index..index + 1).reshape([batch, tokens, self.routes]);
            let table = table.weight.val();
            let memory = lookup(table.clone(), local.clone(), rows, order, layout);
            let memory = match &probabilities {
                Some(probabilities) => {
                    // Disabling retention also detaches this private copy. Plain detach preserves a
                    // parameter leaf's gradient and would compute unused counterfactual table adjoints.
                    routing::memory_with_surrogate(
                        memory,
                        table.set_require_grad(false),
                        local,
                        &symbols,
                        probabilities,
                        layout,
                        order,
                        self.surrogate == SurrogateGradient::LocalExpectation,
                        self.surrogate_scale,
                    )
                }
                None => memory,
            };
            memories.push(memory);
        }
        let memory: Tensor<4> = Tensor::stack::<5>(memories, 2).reshape([
            batch,
            tokens,
            self.orders.len(),
            self.routes * self.memory_dim,
        ]);

        let readout = self.read_memory(u, memory, layout);
        let output = match &self.smoothing {
            Some(smoothing) => readout.clone() + smoothing.forward(readout, layout),
            None => readout,
        };
        output.mask_fill(padding,0.0)
    }

    fn read_memory(&self, input: Tensor<3>, memory: Tensor<4>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens, width] = input.dims();
        let key = self.key_norm.forward(dre_core::project(&self.key, memory.clone(), self.mixed));
        let value = dre_core::project(&self.value, memory, self.mixed);
        let query = self.query_norm.forward(input);
        let right_query = self.orders.iter().any(|order| order % 2 == 0)
            .then(|| shift_earlier_float(query.clone(), 1));
        let trailing = layout.doc_end.clone() - layout.doc_start.clone() - layout.position_ids.clone();
        let scale = (width as f64).sqrt();
        self.orders.iter().enumerate()
            .map(|(index, &order)| {
                let (left, right) = window_reach(order);
                let fits_left = window_fits(layout, &trailing, left, right);
                let missing = fits_left.clone().unsqueeze_dim::<3>(2).bool_not();
                let range = index..index + 1;
                let key = key.clone().slice_dim(2, range.clone()).reshape([batch, tokens, width]);
                let value = value.clone().slice_dim(2, range).reshape([batch, tokens, width]);
                let read = |query: Tensor<3>| {
                    let gate = sigmoid((query * key.clone()).sum_dim(2).div_scalar(scale));
                    (gate * value.clone()).mask_fill(missing.clone(), 0.0)
                };
                let at_left = read(query.clone());
                if let Some(right_query) = right_query.as_ref().filter(|_| order % 2 == 0) {
                    // Both centers read the same ordered gram. Move the query to the gram before
                    // gating, then return that value to the right center. Each table row is projected once.
                    let at_right = shift_later_float(read(right_query.clone()), 1);
                    let fits_right = window_fits(layout, &trailing, left + 1, right - 1);
                    let has_two = fits_left.bool_and(fits_right).float().unsqueeze_dim::<3>(2);
                    (at_left + at_right) / (has_two + 1.0)
                } else {
                    at_left
                }
            })
            .reduce(|sum, order| sum + order)
            .expect("Lngram has at least one order")
    }

    /// Discretizer logits `z = RMSNorm(u) W_q`, `[B, T, routes · bits_per_route]`; bit `j` of route `r` is
    /// channel `r · bits_per_route + j`.
    pub fn discretizer_logits(&self, u: Tensor<3>) -> Tensor<3> {
        dre_core::project(&self.discretizer, self.discretizer_norm.forward(u), self.mixed)
    }

    /// Route symbols and per-order table rows of a batch (no gradient).
    pub fn route_codes(&self, u: Tensor<3>, layout: &BatchLayout) -> RouteCodes {
        let [batch, tokens, d_model] = u.dims();
        let u=u.mask_fill(layout.invalid.clone().expand([batch,tokens,d_model]),0.0);
        let device = u.device();
        let symbols = self.symbols(self.bits(self.discretizer_logits(u.detach())), layout);
        let local = routing::addresses(&symbols, &self.orders, self.alphabet(), layout);
        let addresses = self
            .orders
            .iter()
            .enumerate()
            .map(|(index, &order)| {
                let rows = self.alphabet().pow(order as u32) as i64;
                let route_offsets = Tensor::<1, Int>::arange(0..self.routes as i64, &device)
                    .mul_scalar(rows).cast(burn::tensor::DType::I32)
                    .reshape([1, 1, self.routes]);
                let global = local.clone().slice_dim(0, index..index + 1).reshape([batch, tokens, self.routes]) + route_offsets;
                let missing = full_ngram(layout, order)
                    .bool_not()
                    .unsqueeze_dim::<3>(2)
                    .expand([batch, tokens, self.routes]);
                global.mask_fill(missing, -1)
            })
            .collect();
        RouteCodes { symbols, addresses }
    }

    /// Hard bits `b = 1[z > 0]`, `[B, T, R, m]`.
    fn bits(&self, logits: Tensor<3>) -> Tensor<4, Int> {
        let [batch, tokens, _] = logits.dims();
        logits.greater_elem(0.0).int().reshape([batch, tokens, self.routes, self.bits_per_route])
    }

    /// `a_{t,r} = Σ_j 2^j b_{t,r,j}`, `[B, T, R]`.
    fn symbols(&self, bits: Tensor<4, Int>, layout: &BatchLayout) -> Tensor<3, Int> {
        let [batch, tokens, routes, width] = bits.dims();
        let tables = layout.tables(dre_core::LayoutTableKey::LngramBits(width), |_, device| {
            let weights = (0..width).map(|bit| 1i32 << bit).collect::<Vec<_>>();
            let weights = Tensor::from_data(TensorData::new(weights, [width]), (device, burn::tensor::DType::I32));
            dre_core::LayoutTables { indices: vec![weights], constants: vec![] }
        });
        let weights = tables.indices[0].clone();
        let weights = if bits.device().is_autodiff() { weights.autodiff() } else { weights };
        (bits.cast(burn::tensor::DType::I32) * weights.reshape([1, 1, 1, width])).sum_dim(3).reshape([batch, tokens, routes]).cast(burn::tensor::DType::I32)
    }

}

impl Smoothing {
    /// `SiLU(conv(RMSNorm(V)))`, `[B, T, d]`.
    pub fn forward(&self, readout: Tensor<3>, layout: &BatchLayout) -> Tensor<3> {
        let [batch, tokens, d_model] = readout.dims();
        let device = readout.device();
        let padding=layout.invalid.clone().expand([batch,tokens,d_model]);
        let normed = self.norm.forward(readout.mask_fill(padding.clone(),0.0));
        let weight = self.weight.val();
        let tap = |row: usize| weight.clone().slice_dim(0, row..row + 1).reshape([1, 1, d_model]);
        let positions = positions(batch, tokens, &device);
        let outside_document = |offset: i64| {
            let source = positions.clone().add_scalar(offset);
            source
                .clone()
                .greater_equal(layout.doc_start.clone())
                .bool_and(source.lower_equal(layout.doc_end.clone()))
                .bool_not()
                .unsqueeze_dim::<3>(2).expand([batch,tokens,d_model])
        };
        let dilation = self.dilation;
        let before = shift_later_float(normed.clone(), dilation).mask_fill(outside_document(-(dilation as i64)),0.0) * tap(0);
        let after = shift_earlier_float(normed.clone(), dilation).mask_fill(outside_document(dilation as i64),0.0) * tap(2);
        silu(before + normed * tap(1) + after).mask_fill(padding,0.0)
    }
}

fn window_reach(order: usize) -> (usize, usize) {
    assert!(order > 0, "n-gram orders start at 1");
    let left = (order - 1) / 2;
    (left, order - 1 - left)
}

fn window_fits(layout: &BatchLayout, trailing: &Tensor<2, Int>, left: usize, right: usize) -> Tensor<2, Bool> {
    layout.position_ids.clone().greater_equal_elem(left as i64)
        .bool_and(trailing.clone().greater_equal_elem(right as i64))
}

/// Positions at the left center of a complete document-local n-gram, shaped [B,T].
pub fn full_ngram(layout: &BatchLayout, order: usize) -> Tensor<2, Bool> {
    let (left, right) = window_reach(order);
    let trailing = layout.doc_end.clone() - layout.doc_start.clone() - layout.position_ids.clone();
    window_fits(layout, &trailing, left, right)
}

/// Position index of every token, `[B, T]`.
fn positions(batch: usize, tokens: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<1, Int>::arange(0..tokens as i64, device)
        .reshape([1, tokens])
        .expand([batch, tokens])
}

/// Rows `table[r · rows + local[p, r]]` for local addresses `[P, R]` into a `[R · rows, d_m]` table, `[P, R, d_m]`.
/// Gathering per route (axis 1 of `[R, rows, d_m]`) keeps the backward scatter parallel over routes and row width.
fn lookup(table: Tensor<2>, local: Tensor<3, Int>, rows: usize, order: usize, layout: &BatchLayout) -> Tensor<4> {
    let [batch, tokens, routes] = local.dims();
    let memory_dim = table.dims()[1];
    let entries = layout.tables(dre_core::LayoutTableKey::LngramPositions(order), |host, device| {
        let (left, right) = window_reach(order);
        let mut positions = Vec::new();
        for (row, docs) in host.documents_per_row().iter().enumerate() {
            let mut first = row * tokens;
            for &length in docs {
                positions.extend((left..length.saturating_sub(right)).map(|offset| (first + offset) as i32));
                first += length;
            }
        }
        let count = positions.len();
        let indices = if count == 0 { vec![] } else {
            vec![Tensor::from_data(TensorData::new(positions, [count]), (device, burn::tensor::DType::I32))]
        };
        dre_core::LayoutTables { indices, constants: vec![] }
    });
    let device = table.device();
    let Some(positions) = entries.indices.first().cloned() else {
        // Keep the table's zero adjoint even if this batch has no complete gram.
        let zero = table.slice([0..1, 0..1])
            .mask_fill(Tensor::<2, Bool>::full([1, 1], true, &device), 0.0);
        return zero.reshape([1, 1, 1, 1]).expand([batch, tokens, routes, memory_dim]);
    };
    let count = positions.dims()[0];
    let positions = if device.is_autodiff() { positions.autodiff() } else { positions };
    let shape = [batch * tokens, routes, memory_dim];
    let local = local.reshape([batch * tokens, routes]);
    let complete = count == batch * tokens;
    let local = if complete { local } else { local.select(0, positions.clone()) };
    let index = local.swap_dims(0, 1).unsqueeze_dim::<3>(2).expand([routes, count, memory_dim]);
    let selected = table.reshape([routes, rows, memory_dim]).gather(1, index).swap_dims(0, 1);
    let memory = if complete { selected } else {
        Tensor::zeros(shape, &device).select_assign(0, positions, selected, burn::tensor::IndexingUpdateOp::Assign)
    };
    memory.reshape([batch, tokens, routes, memory_dim])
}

/// `y[t] = x[t − steps]` along axis 1, zero for `t < steps`.
fn shift_later_float<const D: usize>(x: Tensor<D>, steps: usize) -> Tensor<D> {
    let mut dims = x.dims();
    let tokens = dims[1];
    if steps == 0 {
        return x;
    }
    dims[1] = steps.min(tokens);
    let zeros = Tensor::<D>::zeros(dims, &x.device());
    if steps >= tokens {
        return zeros;
    }
    Tensor::cat(vec![zeros, x.slice_dim(1, 0..tokens - steps)], 1)
}

/// `y[t] = x[t + steps]` along axis 1, zero for `t + steps ≥ T`.
fn shift_earlier_float<const D: usize>(x: Tensor<D>, steps: usize) -> Tensor<D> {
    let mut dims = x.dims();
    let tokens = dims[1];
    if steps == 0 {
        return x;
    }
    dims[1] = steps.min(tokens);
    let zeros = Tensor::<D>::zeros(dims, &x.device());
    if steps >= tokens {
        return zeros;
    }
    Tensor::cat(vec![x.slice_dim(1, steps..tokens), zeros], 1)
}

#[cfg(test)]
#[test]
fn missing_ngram_orders_cannot_read_projection_biases_cpu() {
    let device = Device::ndarray().autodiff();
    let mut module = LngramConfig::new()
        .with_d_model(1)
        .with_routes(1)
        .with_bits_per_route(1)
        .with_memory_dim(1)
        .with_smoothing(false)
        .init(&device);
    module.key.bias = Some(Param::from_tensor(Tensor::from_data([1.0f32], &device)));
    module.value.bias = Some(Param::from_tensor(Tensor::from_data([2.0f32], &device)));
    let layout = BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![3, 2]], 6), &device);
    let readout = module.read_memory(
        Tensor::zeros([1, 6, 1], &device),
        Tensor::zeros([1, 6, 2, 1], &device),
        &layout,
    );
    // With zero query, each legal order contributes sigmoid(0) * 2.
    let values = readout.to_data().try_to_vec_as::<f32>().unwrap();
    assert_eq!(values, [1.0, 2.0, 1.0, 1.0, 1.0, 0.0]);
    let gradients = readout.sum().backward();
    let gradient = module
        .value
        .bias
        .as_ref()
        .unwrap()
        .grad(&gradients)
        .unwrap()
        .into_scalar::<f32>();
    assert_eq!(gradient, 3.0);
}

#[cfg(test)]
#[test]
fn wave4c_packed_lookup_skips_prefix_and_padding_cpu() {
    let device = Device::ndarray().autodiff();
    let layout = BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![2, 2]], 5), &device);
    let table = Tensor::<2>::from_data([[0.0f32], [1.0], [3.0], [7.0]], &device).require_grad();
    // Row 99 is outside the table. Every occurrence is an incomplete gram.
    let local = Tensor::<3, Int>::from_data([[[2], [99], [2], [99], [99]]], &device);
    let memory = lookup(table.clone(), local.clone(), 4, 2, &layout);
    assert_eq!(memory.to_data().try_to_vec_as::<f32>().unwrap(), [3., 0., 3., 0., 0.]);
    let gradients = memory.sum().backward();
    assert_eq!(table.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(), [0., 0., 2., 0.]);
    let empty = lookup(table.clone(), local, 4, 3, &layout);
    assert_eq!(empty.to_data().try_to_vec_as::<f32>().unwrap(), [0.; 5]);
    let gradients = empty.sum().backward();
    assert_eq!(table.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(), [0.; 4]);
}

#[cfg(test)]
#[test]
fn wave4c_route_and_counterfactual_gradients_cube_cpu() {
    let cpu = cubecl::Device::cpu().expect("enable burn/cpu to run the routing kernel parity test");
    let device = Device::new(cpu).autodiff();
    let layout = BatchLayout::new(dre_core::DocumentLayout::packed(vec![vec![1]], 1), &device);
    let symbols = Tensor::<3, Int>::from_data([[[3]]], &device);
    let local = routing::addresses(&symbols, &[1], 4, &layout).reshape([1, 1, 1]);
    assert_eq!(local.clone().into_scalar::<i32>(), 3);
    let table = Tensor::<2>::from_data([[0.0f32], [2.0], [3.0], [7.0]], &device);
    for (expectation, expected) in [(false, [8.0, 10.0]), (true, [6.0, 7.0])] {
        let p = Tensor::<4>::from_data([[[[0.25f32, 0.5]]]], &device).require_grad();
        let memory = lookup(table.clone(), local.clone(), 4, 1, &layout).require_grad();
        let output = routing::memory_with_surrogate(
            memory.clone(), table.clone(), local.clone(), &symbols, &p, &layout, 1, expectation, 1.0,
        );
        assert_eq!(output.clone().into_scalar::<f32>(), 7.0);
        let gradients = output.mul_scalar(2.0).sum().backward();
        assert_eq!(p.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(), expected);
        assert_eq!(memory.grad(&gradients).unwrap().into_scalar::<f32>(), 2.0);
    }
}
