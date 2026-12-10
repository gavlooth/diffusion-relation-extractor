//! Local source attention with document-local global relay positions.

use burn::nn::{Initializer, Linear, LinearConfig, RotaryEncoding, RotaryEncodingConfig};
use burn::prelude::*;
#[cfg(test)]
use burn::tensor::{module::attention, ops::AttentionModuleOptions};
use dre_core::BatchLayout;

#[derive(Config, Debug)]
pub struct LocalGlobalRelayAttentionConfig {
    #[config(default = "dre_core::Precision::Fp32")]
    pub precision: dre_core::Precision,
    #[config(default = 10)]
    pub heads: usize,
    #[config(default = 64)]
    pub head_dim: usize,
    #[config(default = 640)]
    pub d: usize,
}

impl LocalGlobalRelayAttentionConfig {
    pub fn init(&self, device: &Device) -> LocalGlobalRelayAttention {
        self.init_relay(Some(LinearConfig::new(self.d, self.d)), device)
    }

    /// Terminal hybrid stage: retain relay K/V for source queries, without unused relay Q/O parameters.
    pub fn init_source_only(&self, device: &Device) -> LocalGlobalRelayAttention {
        self.init_relay(None, device)
    }

    /// Seed the last A5 broadcast with a small nonzero write.
    pub fn init_last_update(&self, device: &Device) -> LocalGlobalRelayAttention {
        let output = LinearConfig::new(self.d, self.d)
            .with_initializer(Initializer::Normal { mean: 0.0, std: 1e-3 });
        let mut layer = self.init_relay(Some(output), device);
        if let Some(bias) = layer.relay_output.as_mut().and_then(|output| output.bias.as_mut()) {
            *bias = bias.clone().map(|value| value.zeros_like()).set_require_grad(true);
        }
        layer
    }

    fn init_relay(&self, output: Option<LinearConfig>, device: &Device) -> LocalGlobalRelayAttention {
        assert_eq!(self.d, self.heads * self.head_dim);
        LocalGlobalRelayAttention {
            mixed: self.precision == dre_core::Precision::Bf16Mixed,
            source_query: LinearConfig::new(self.d, self.d).init(device),
            source_key: LinearConfig::new(self.d, self.d).init(device),
            source_value: LinearConfig::new(self.d, self.d).init(device),
            source_output: LinearConfig::new(self.d, self.d).init(device),
            relay_query: output.is_some().then(|| LinearConfig::new(self.d, self.d).init(device)),
            relay_key: LinearConfig::new(self.d, self.d).init(device),
            relay_value: LinearConfig::new(self.d, self.d).init(device),
            relay_output: output.map(|config| config.init(device)),
            rotary: RotaryEncodingConfig::new(crate::layer::ROTARY_MAX_TOKENS, self.head_dim).init(device),
            heads: self.heads,
            head_dim: self.head_dim,
            d: self.d,
        }
    }
}

/// Hybrid local/global attention. Source outputs use the CubeCL online-softmax window kernel; its score storage
/// is linear in source length. Relay queries use one document-batched read over source rows and their own relays.
#[derive(Module, Debug)]
pub struct LocalGlobalRelayAttention {
    mixed: bool,
    source_query: Linear,
    source_key: Linear,
    source_value: Linear,
    source_output: Linear,
    relay_query: Option<Linear>,
    relay_key: Linear,
    relay_value: Linear,
    relay_output: Option<Linear>,
    rotary: RotaryEncoding,
    heads: usize,
    head_dim: usize,
    d: usize,
}

impl LocalGlobalRelayAttention {
    pub fn updates_relays(&self) -> bool {
        self.relay_query.is_some()
    }

    /// Architecture cutover for a cloned terminal stage; no relay-update parameters remain.
    pub fn into_source_only(mut self) -> Self {
        self.relay_query = None;
        self.relay_output = None;
        self
    }

    /// Exchange information through single-stream relay positions.
    pub fn forward(&self, source: Tensor<3>, relays: Tensor<3>, layout: &BatchLayout) -> (Tensor<3>, Option<Tensor<3>>) {
        self.forward_with_relay_write(source, relays, layout, |update| (update.clone(), update))
    }

    /// The caller writes the relay branch to its streams and returns their fresh
    /// readout for source attention, together with the outgoing relay state.
    pub fn forward_with_relay_write<R>(&self, source: Tensor<3>, relays: Tensor<3>, layout: &BatchLayout,
        write: impl FnOnce(Tensor<3>) -> (Tensor<3>, R)) -> (Tensor<3>, Option<R>) {
        let [batch, tokens, width] = source.dims();
        let [documents, relay_count, relay_width] = relays.dims();
        assert_eq!([batch, tokens, width], [layout.host.batch(), layout.host.tokens(), self.d]);
        assert_eq!(relay_width, self.d);
        assert_eq!(relay_count, 16);
        assert_eq!(documents, layout.host.document_capacity());
        assert_eq!(self.heads * self.head_dim, self.d);

        let source_invalid=layout.invalid.clone();
        let relay_invalid=layout.document_valid.clone().lower_elem(0.5);
        let source=source.mask_fill(source_invalid.clone(),0.0);
        let relays=relays.mask_fill(relay_invalid.clone(),0.0);
        let shape = [batch, tokens, self.heads, self.head_dim];
        let source_q = dre_core::project(&self.source_query, source.clone(), self.mixed).reshape(shape).swap_dims(1, 2);
        let source_k = dre_core::project(&self.source_key, source.clone(), self.mixed).reshape(shape).swap_dims(1, 2);
        let source_v = dre_core::project(&self.source_value, source, self.mixed)
            .mask_fill(source_invalid.clone(),0.0).reshape(shape).swap_dims(1, 2);
        let relay_shape = [documents, relay_count, self.heads, self.head_dim];
        // Only source-to-source scores use relative token positions. Relay scores use the raw projections.
        let (window_q,window_k) = crate::layer::rotate_document_sources(
            &self.rotary,source_q.clone(),source_k.clone(),layout,
        );
        let relay_keys_values = |work: Tensor<3>| {
            let heads = |projection: &Linear, input: Tensor<3>| {
                dre_core::project(projection, input, self.mixed)
                    .mask_fill(relay_invalid.clone(), 0.0).reshape(relay_shape).swap_dims(1, 2)
            };
            (heads(&self.relay_key, work.clone()), heads(&self.relay_value, work))
        };
        let (relay_k, relay_v) = relay_keys_values(relays.clone());
        // E22: mixed source queries use BF16 QKV storage and outputs, with FP32 dot products,
        // softmax, saved normalization and backward reductions.
        let dtype = if self.mixed { burn::tensor::DType::BF16 } else { burn::tensor::DType::F32 };
        let (relay_k, relay_v, relay_output) = match (&self.relay_query, &self.relay_output) {
            (Some(query), Some(output)) => {
                let relay_q = dre_core::project(query, relays, self.mixed)
                    .mask_fill(relay_invalid.clone(), 0.0).reshape(relay_shape).swap_dims(1, 2);
                let relay_outputs = relay_read(
                    relay_q.cast(dtype),
                    source_k.cast(dtype),
                    source_v.clone().cast(dtype),
                    relay_k.cast(dtype),
                    relay_v.cast(dtype),
                    layout,
                );
                let relay_merged = relay_outputs.swap_dims(1, 2).reshape([documents, relay_count, self.d])
                    .mask_fill(relay_invalid.clone(), 0.0);
                let update = dre_core::project(output, relay_merged, self.mixed).mask_fill(relay_invalid.clone(), 0.0);
                let (fresh, state) = write(update);
                let (keys, values) = relay_keys_values(fresh);
                (keys, values, Some(state))
            }
            (None, None) => (relay_k, relay_v, None),
            _ => unreachable!("relay query and output are initialized together"),
        };
        let source_outputs = source_windowed_attention(
            window_q.cast(dtype),window_k.cast(dtype),source_v.cast(dtype),
            source_q.cast(dtype),relay_k.cast(dtype),relay_v.cast(dtype),layout,
        );
        let source_merged = source_outputs.cast(burn::tensor::DType::F32).swap_dims(1, 2)
            .reshape([batch, tokens, self.d]).mask_fill(source_invalid.clone(),0.0);
        let source_output = dre_core::project(&self.source_output, source_merged, self.mixed)
            .mask_fill(source_invalid,0.0);
        (source_output, relay_output)
    }

}

/// Simplification E16 (design choice): each source query sees its ±24 same-document source window plus only
/// its own 16 relay keys in one softmax; this sparse support replaces full source-to-source all-pairs attention.
fn source_windowed_attention(q:Tensor<4>,k:Tensor<4>,v:Tensor<4>,cross_q:Tensor<4>,relay_k:Tensor<4>,relay_v:Tensor<4>,layout:&BatchLayout)->Tensor<4> {
    #[cfg(any(test, feature = "cpu-oracle"))]
    if q.clone().inner().device()==Device::ndarray() {
        return crate::oracle::burn_source_oracle(q,k,v,cross_q,relay_k,relay_v,layout);
    }
    crate::relay_attention_kernel::run_relay_windowed_attention(q,k,v,cross_q,relay_k,relay_v,layout).0
}

/// Burn 0.22's generic flash-attention mask reader requires physical dense mask storage.
#[cfg(test)]
pub(crate) fn materialized_attention_mask(mask:Tensor<4,Bool>,shape:[usize;4])->Tensor<4,Bool> {
    // Flattening repeated key vectors cannot preserve the broadcast's zero strides. Cube's
    // reshape therefore copies every logical mask element once; restoring the shape is a view.
    // An already dense mask needs only view changes. Singleton repeat is not a physical copy.
    mask.expand(shape).reshape([shape.iter().product::<usize>()]).reshape(shape)
}

#[cfg(test)]
fn relay_outside_mask(layout:&BatchLayout,heads:usize,relays:usize,device:&Device)->Tensor<4,Bool> {
    let documents=layout.host.document_capacity();
    let keys=layout.host.tokens()+relays;
    let relay_outside=Tensor::<3,Bool>::full([documents,1,relays],false,device);
    let shape=[documents,heads,relays,keys];
    let outside=Tensor::cat(vec![layout.document_outside.clone(),relay_outside],2)
        .reshape([documents,1,1,keys]);
    materialized_attention_mask(outside,shape)
}

/// E16: each relay query reads its complete packed source interval and its own 16 relays.
/// Mixed reads store the projected inputs in BF16 and keep the result and softmax in FP32.
fn relay_read(
    query: Tensor<4>,
    source_k: Tensor<4>,
    source_v: Tensor<4>,
    relay_k: Tensor<4>,
    relay_v: Tensor<4>,
    layout: &BatchLayout,
) -> Tensor<4> {
    #[cfg(any(test, feature = "cpu-oracle"))]
    if query.clone().inner().device() == Device::ndarray() {
        return relay_read_ndarray(query, source_k, source_v, relay_k, relay_v, layout);
    }
    crate::relay_attention_kernel::run_relay_read(query, source_k, source_v, relay_k, relay_v, layout)
}

#[cfg(any(test, feature = "cpu-oracle"))]
fn relay_read_ndarray(
    query: Tensor<4>,
    source_k: Tensor<4>,
    source_v: Tensor<4>,
    relay_k: Tensor<4>,
    relay_v: Tensor<4>,
    layout: &BatchLayout,
) -> Tensor<4> {
    use burn::tensor::{DType, activation::softmax};

    let [documents, heads, relays, width] = query.dims();
    let device = query.device();
    let query = query.cast(DType::F32);
    if documents == 0 {
        return query;
    }
    let real = layout.host.document_count();
    if real == 0 {
        // Keep zero adjoints for every input of an entirely padded batch.
        let zero = |value: Tensor<4>| {
            let mask = Tensor::<4, Bool>::full(value.dims(), true, &device);
            value.cast(DType::F32).mask_fill(mask, 0.0)
        };
        let mut output = zero(query);
        for value in [source_k, source_v, relay_k, relay_v] {
            output = output + zero(value).sum().reshape([1, 1, 1, 1]);
        }
        return output;
    }

    let [source_k, source_v, relay_k, relay_v] =
        [source_k, source_v, relay_k, relay_v].map(|value| value.cast(DType::F32));
    let mut reads = Vec::with_capacity(real + 1);
    for (row, lengths) in layout.host.documents_per_row().iter().enumerate() {
        let mut start = 0;
        for &length in lengths {
            let document = reads.len();
            let stop = start + length;
            let source = [row..row + 1, 0..heads, start..stop];
            let keys = Tensor::cat(
                vec![source_k.clone().slice(source.clone()), relay_k.clone().slice_dim(0, document..document + 1)],
                2,
            );
            let values = Tensor::cat(
                vec![source_v.clone().slice(source), relay_v.clone().slice_dim(0, document..document + 1)],
                2,
            );
            let scores = query.clone().slice_dim(0, document..document + 1)
                .matmul(keys.swap_dims(2, 3)).div_scalar((width as f64).sqrt());
            reads.push(softmax(scores, 3).matmul(values));
            start = stop;
        }
    }
    if real < documents {
        reads.push(Tensor::zeros([documents - real, heads, relays, width], &device));
    }
    Tensor::cat(reads, 0)
}

#[cfg(test)]
#[path="relay_batch_tests.rs"]
mod batch_tests;

#[cfg(test)]
mod range_attention_tests {
    use super::*;
    use burn::tensor::DType;
    use dre_core::DocumentLayout;

    const HEADS: usize = 2;
    const WIDTH: usize = 64;
    const RELAYS: usize = 16;

    fn at(row: usize, head: usize, token: usize, length: usize) -> usize {
        ((row * HEADS + head) * length + token) * WIDTH
    }

    fn dot(a: &[f64], first: usize, b: &[f64], second: usize) -> f64 {
        (0..WIDTH).map(|dim| a[first + dim] * b[second + dim]).sum()
    }

    fn host(tensor: &Tensor<4>) -> Vec<f64> {
        tensor.to_data().iter::<f32>().map(f64::from).collect()
    }

    fn live(layout: &DocumentLayout, relay: bool, row: usize, token: usize) -> bool {
        if relay { row < layout.document_count() }
        else { token < layout.documents_per_row()[row].iter().sum::<usize>() }
    }

    fn check_padding(values: &[f64], layout: &DocumentLayout, relay: bool, length: usize) {
        for (index, &value) in values.iter().enumerate() {
            let row = index / (HEADS * length * WIDTH);
            let token = index / WIDTH % length;
            if !live(layout, relay, row, token) { assert_eq!(value, 0.0); }
        }
    }

    fn oracle(
        layout: &DocumentLayout, values: &[Vec<f64>; 6], upstream: &[f64], read: bool,
    ) -> (Vec<f64>, [Vec<f64>; 6]) {
        let tokens = layout.tokens();
        let mut output = vec![0.0; upstream.len()];
        let mut gradients = std::array::from_fn(|field| vec![0.0; values[field].len()]);
        let mut document = 0;
        for (row, lengths) in layout.documents_per_row().iter().enumerate() {
            let mut first = 0;
            for &length in lengths {
                let stop = first + length;
                let queries = if read { 0..RELAYS } else { first..stop };
                for head in 0..HEADS {
                    for query in queries.clone() {
                        let out = if read { at(document, head, query, RELAYS) } else { at(row, head, query, tokens) };
                        let span = if read {
                            first..stop
                        } else {
                            use crate::LOCAL_ATTENTION_RADIUS as RADIUS;
                            first.max(query.saturating_sub(RADIUS))..stop.min(query + RADIUS + 1)
                        };
                        let keys = span.map(|key| (0, 1, 2, at(row, head, key, tokens)))
                            .chain((0..RELAYS).map(|key| {
                                (if read { 0 } else { 3 }, 4, 5, at(document, head, key, RELAYS))
                            })).collect::<Vec<_>>();
                        let scores = keys.iter().map(|&(q, k, _, base)| dot(&values[q], out, &values[k], base) / 8.0)
                            .collect::<Vec<_>>();
                        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights = scores.iter().map(|score| (score - maximum).exp()).collect::<Vec<_>>();
                        let normalizer: f64 = weights.iter().sum();
                        for (&(_, _, v, base), weight) in keys.iter().zip(&weights) {
                            for dim in 0..WIDTH {
                                output[out + dim] += weight / normalizer * values[v][base + dim];
                            }
                        }
                        let correction = dot(upstream, out, &output, out);
                        for (&(q, k, v, base), weight) in keys.iter().zip(weights) {
                            let p = weight / normalizer;
                            let ds = p * (dot(upstream, out, &values[v], base) - correction) / 8.0;
                            for dim in 0..WIDTH {
                                gradients[q][out + dim] += ds * values[k][base + dim];
                                gradients[k][base + dim] += ds * values[q][out + dim];
                                gradients[v][base + dim] += p * upstream[out + dim];
                            }
                        }
                    }
                }
                first = stop;
                document += 1;
            }
        }
        (output, gradients)
    }

    fn compare(actual: &[f64], expected: &[f64], bf16: bool, label: &str) {
        assert_eq!(actual.len(), expected.len());
        let (absolute, relative) = if bf16 { (5e-5, 6e-3) } else { (2e-6, 5e-5) };
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!((actual - expected).abs() <= absolute + relative * expected.abs(),
                "{label}[{index}] {actual} vs {expected}");
        }
    }

    fn packed_layout() -> DocumentLayout {
        DocumentLayout::packed(vec![vec![1, 37, 29], vec![5, 1], vec![]], 69).with_document_padding(7)
    }

    fn check(device: Device, layout: DocumentLayout, read: bool, dtype: DType) {
        let inputs: [Tensor<4>; 6] = std::array::from_fn(|field| {
            let is_relay = field >= 4 || (read && field == 0);
            let (rows, length) = if is_relay { (layout.document_capacity(), RELAYS) }
                else { (layout.batch(), layout.tokens()) };
            let data = (0..rows * length * HEADS * WIDTH).map(|index| {
                let token = index / (HEADS * WIDTH) % length;
                let row = index / (length * HEADS * WIDTH);
                if live(&layout, is_relay, row, token) { ((index * 13 + field * 31 + 7) as f32 * 0.019).sin() * 0.4 }
                else { f32::NAN }
            }).collect::<Vec<_>>();
            Tensor::<4>::from_data(TensorData::new(data, [rows, length, HEADS, WIDTH]), &device)
                .swap_dims(1, 2).cast(dtype).require_grad()
        });
        let query = |index: usize| inputs[index].clone();
        let batch_layout = BatchLayout::new(layout.clone(), &device);
        let output = if read {
            relay_read(query(0), query(1), query(2), query(4), query(5), &batch_layout)
        } else {
            source_windowed_attention(query(0), query(1), query(2), query(3), query(4), query(5), &batch_layout)
        };
        assert_eq!(output.dtype(), DType::F32);
        let shape = output.dims();
        let upstream = (0..shape.iter().product::<usize>()).map(|index| {
            (((index * 7) % 31) as f32 - 15.0) / 31.0
        }).collect::<Vec<_>>();
        let expected = oracle(&layout, &inputs.each_ref().map(host), &upstream.iter().copied().map(f64::from)
            .collect::<Vec<_>>(), read);
        let result = host(&output);
        compare(&result, &expected.0, false, "output");
        check_padding(&result, &layout, read, shape[2]);
        let grads = (output * Tensor::from_data(TensorData::new(upstream, shape), &device)).sum().backward();
        for (field, input) in inputs.iter().enumerate() {
            if read && field == 3 { continue; }
            let actual = host(&input.grad(&grads).expect("attention input gradient"));
            compare(&actual, &expected.1[field], dtype == DType::BF16, &format!("gradient {field}"));
            check_padding(&actual, &layout, field >= 4 || (read && field == 0), input.dims()[2]);
        }
    }

    #[cfg(feature = "cpu-kernel")]
    #[test]
    fn wave5c_tiled_relay_read_matches_ndarray_cpu() {
        let docs = DocumentLayout::packed(vec![vec![3, 19], vec![1], vec![]], 24).with_document_padding(4);
        let sample = |device: Device| {
            let device = device.autodiff();
            let layout = BatchLayout::new(docs.clone(), &device);
            let inputs: [Tensor<4>; 5] = std::array::from_fn(|field| {
                let relay = field == 0 || field >= 3;
                let (rows, length) = if relay { (docs.document_capacity(), RELAYS) }
                    else { (docs.batch(), docs.tokens()) };
                let storage = (0..rows * length * HEADS * WIDTH).map(|i| {
                    let token = i / (HEADS * WIDTH) % length;
                    let row = i / (length * HEADS * WIDTH);
                    if live(&docs, relay, row, token) { ((i * 13 + field * 7) as f32 * 0.09).sin() * 0.5 }
                    else { f32::NAN }
                }).collect::<Vec<_>>();
                Tensor::<4>::from_data(TensorData::new(storage, [rows, length, HEADS, WIDTH]), &device)
                    .swap_dims(1, 2).require_grad()
            });
            let [q, k, v, rk, rv] = inputs.clone();
            let output = relay_read(q, k, v, rk, rv, &layout);
            let shape = output.dims();
            let upstream = Tensor::<4>::from_data(TensorData::new(
                (0..shape.iter().product::<usize>()).map(|i| (((i * 17) % 31) as f32 - 15.0) / 17.0)
                    .collect::<Vec<_>>(), shape,
            ), &device);
            let mut observed = vec![host(&output)];
            let grads = (output * upstream).sum().backward();
            observed.extend(inputs.iter().map(|input| host(&input.grad(&grads).expect("relay input gradient"))));
            observed
        };
        let expected = sample(Device::ndarray());
        let actual = sample(Device::cpu());
        for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            compare(actual, expected, false, &format!("relay read {i}"));
        }
    }

    #[test]
    fn range_indexed_relay_read_ndarray_matches_f64() {
        let device = Device::ndarray().autodiff();
        check(device.clone(), packed_layout(), true, DType::F32);
        check(device, DocumentLayout::packed(vec![vec![]], 3).with_document_padding(2), true, DType::F32);
    }

    #[cfg(feature = "cpu-kernel")]
    #[test]
    fn range_indexed_relay_read_cube_cpu_matches_f64() {
        for dtype in [DType::F32, DType::BF16] {
            check(Device::cpu().autodiff(), packed_layout(), true, dtype);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA requires DRE_TEST_GPU=1 and an exclusive GPU window"]
    fn range_indexed_relay_read_cuda_matches_f64() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
        let device = dre_core::gpu_device().autodiff();
        for dtype in [DType::F32, DType::BF16] {
            check(device.clone(), packed_layout(), true, dtype);
        }
    }

    #[cfg(feature = "cpu-kernel")]
    #[test]
    fn tiled_relay_window_and_query_gradients_cube_cpu_match_f64() {
        check(Device::cpu().autodiff(), packed_layout(), false, DType::F32);
    }
}

#[cfg(test)]
mod padding_tests {
    use super::*;
    use burn::module::{Module,ModuleVisitor,Param};
    use dre_core::DocumentLayout;
    fn host<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {tensor.to_data().try_to_vec_as::<f32>().unwrap()}
    struct Gradients<'a> {grads:&'a burn::tensor::Gradients,values:Vec<Option<Vec<f32>>>}
    impl ModuleVisitor for Gradients<'_> {
        fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>) {
            self.values.push(param.val().grad(self.grads).map(|value|host(&value)));
        }
    }
    fn close(actual:&[f32],expected:&[f32]) {
        assert_eq!(actual.len(),expected.len());
        for (&a,&b) in actual.iter().zip(expected) {
            assert!(a.is_finite()&&b.is_finite()&&(a-b).abs()<2e-5+1e-4*b.abs(),"{a} != {b}");
        }
    }
    #[test]
    fn relay_attention_nan_source_and_document_padding_outputs_and_gradients_cpu() {
        let device=Device::ndarray().autodiff();
        let model=LocalGlobalRelayAttentionConfig::new().with_d(4).with_heads(1).with_head_dim(4).init(&device);
        let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,1],vec![]],4).with_document_padding(4),&device);
        let run=|dirty:bool| {
            let source=Tensor::<3>::from_data(TensorData::new((0..32).map(|index| {
                if index>=12 {if dirty {f32::NAN}else{0.0}}else{(index as f32*0.13).sin()}
            }).collect::<Vec<_>>(),[2,4,4]),&device).require_grad();
            let relays=Tensor::<3>::from_data(TensorData::new((0..4*16*4).map(|index| {
                if index>=2*16*4 {if dirty {f32::NAN}else{0.0}}else{(index as f32*0.07).cos()}
            }).collect::<Vec<_>>(),[4,16,4]),&device).require_grad();
            let (source_output,relay_output)=model.forward(source.clone(),relays.clone(),&layout);
            let relay_output=relay_output.expect("nonterminal relay update");
            let source_values=host(&source_output);let relay_values=host(&relay_output);
            assert!(source_values.iter().chain(&relay_values).all(|value|value.is_finite()));
            assert!(source_values[12..].iter().all(|&value|value==0.0));
            assert!(relay_values[2*16*4..].iter().all(|&value|value==0.0));
            let grads=(source_output.square().sum()+relay_output.square().sum()).backward();
            let source_gradient=host(&source.grad(&grads).unwrap());let relay_gradient=host(&relays.grad(&grads).unwrap());
            assert!(source_gradient[..12].iter().any(|value|value.abs()>1e-8));
            assert!(relay_gradient[..2*16*4].iter().any(|value|value.abs()>1e-8));
            assert!(source_gradient[12..].iter().all(|&value|value==0.0));
            assert!(relay_gradient[2*16*4..].iter().all(|&value|value==0.0));
            let mut visitor=Gradients {grads:&grads,values:Vec::new()};model.visit(&mut visitor);
            (source_values,relay_values,source_gradient,relay_gradient,visitor.values)
        };
        let clean=run(false);let dirty=run(true);
        close(&dirty.0,&clean.0);close(&dirty.1,&clean.1);close(&dirty.2,&clean.2);close(&dirty.3,&clean.3);
        assert_eq!(dirty.4.len(),clean.4.len());
        for (dirty,clean) in dirty.4.iter().zip(&clean.4) {match (dirty,clean) {
            (Some(dirty),Some(clean))=>close(dirty,clean),(None,None)=>{},_=>panic!("parameter gradient presence changed"),
        }}
    }
}
