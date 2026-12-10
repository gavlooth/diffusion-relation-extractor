//! `module_shapes` (PLAN §7): under a non-default configuration every parameter of the encoder has the shape its
//! formula gives, and no other parameter exists. `d = 512` for the whole encoder because KronLSTM + HOLA
//! uses the native widths and local attention needs 64-wide heads; components accepting other widths are also
//! checked at `d = 24`. `V = 4099` is a size no other axis has, so the test also checks that only the token
//! table has a vocabulary-sized axis.

use std::collections::BTreeMap;

use burn::module::Module;
use burn::prelude::Device;
use dre_attention::LocalAttentionConfig;
use dre_core::gpu_device;
use dre_kron_hola::BidirKronHolaConfig;
use dre_lngram::LngramConfig;
use dre_ohc::{OhcReadoutConfig, OhcStageConfig, STREAMS, StreamInitConfig};
use dre_wavelet::WaveletDynConfig;

use super::{Rng, host, layout, random_ids};
use crate::{
    Backbone15Config, BlockOperatorConfig, EncoderConfig, FactorizedEmbeddingConfig, OperatorKind, SwiGluStageConfig, module_count, parameter_shapes,
};

#[derive(Default)]
struct Expected(BTreeMap<String, Vec<usize>>);

impl Expected {
    fn add(&mut self, path: impl Into<String>, shape: &[usize]) {
        let path = path.into();
        assert!(self.0.insert(path.clone(), shape.to_vec()).is_none(), "expected path {path} listed twice");
    }

    fn linear(&mut self, prefix: &str, input: usize, output: usize, bias: bool) {
        self.add(format!("{prefix}.weight"), &[input, output]);
        if bias {
            self.add(format!("{prefix}.bias"), &[output]);
        }
    }

    fn rms_norm(&mut self, prefix: &str, width: usize) {
        self.add(format!("{prefix}.gamma"), &[width]);
    }

    fn embedding(&mut self, prefix: &str, config: &FactorizedEmbeddingConfig) {
        self.add(format!("{prefix}.table.weight"), &[config.vocab_size, config.embedding_dim]);
        self.linear(&format!("{prefix}.projection"), config.embedding_dim, config.d_model, false);
    }

    fn stream_init(&mut self, prefix: &str, d: usize) {
        self.add(format!("{prefix}.scales"), &[STREAMS, d]);
        self.add(format!("{prefix}.offsets"), &[STREAMS, d]);
    }

    fn ohc_stage(&mut self, prefix: &str, d: usize) {
        self.linear(&format!("{prefix}.gate_projection"), STREAMS * d, 2 * STREAMS + 8, false);
        self.add(format!("{prefix}.read_bias"), &[STREAMS]);
        self.add(format!("{prefix}.write_bias"), &[STREAMS]);
        self.add(format!("{prefix}.mix_bias"), &[8]);
        self.add(format!("{prefix}.read_scale"), &[1]);
        self.add(format!("{prefix}.write_gate_scale"), &[1]);
        self.add(format!("{prefix}.write_scale"), &[1]);
        self.rms_norm(&format!("{prefix}.stream_norm"), d);
    }

    fn readout(&mut self, prefix: &str, d: usize) {
        self.linear(&format!("{prefix}.gate_projection"), STREAMS * d, STREAMS, false);
        self.add(format!("{prefix}.gate_bias"), &[STREAMS]);
        self.add(format!("{prefix}.gate_scale"), &[1]);
        self.rms_norm(&format!("{prefix}.norm"), d);
    }

    fn relay_attention(&mut self, prefix: &str, d: usize, source_only: bool) {
        for projection in ["source_query", "source_key", "source_value", "source_output", "relay_query", "relay_key", "relay_value", "relay_output"] {
            if source_only && matches!(projection, "relay_query" | "relay_output") { continue; }
            self.linear(&format!("{prefix}.{projection}"), d, d, true);
        }
    }
    fn local_attention(&mut self, prefix: &str, config: &LocalAttentionConfig) {
        let d = config.heads * config.head_dim;
        for projection in ["query", "key", "value", "output"] {
            self.linear(&format!("{prefix}.{projection}"), d, d, true);
        }
    }

    fn wavelet(&mut self, prefix: &str, config: &WaveletDynConfig) {
        let d = config.d_model;
        self.linear(&format!("{prefix}.input"), d, d, false);
        self.linear(&format!("{prefix}.gate"), d, (config.levels + 1) * config.groups, true);
        self.linear(&format!("{prefix}.value"), d, d, false);
        self.linear(&format!("{prefix}.output"), d, d, false);
    }

    fn lngram(&mut self, prefix: &str, config: &LngramConfig) {
        let d = config.d_model;
        let memory = config.routes * config.memory_dim;
        self.rms_norm(&format!("{prefix}.discretizer_norm"), d);
        self.linear(&format!("{prefix}.discretizer"), d, config.routes * config.bits_per_route, false);
        for (index, &order) in config.orders.iter().enumerate() {
            let rows = config.routes * (1usize << config.bits_per_route).pow(order as u32);
            self.add(format!("{prefix}.tables.{index}.weight"), &[rows, config.memory_dim]);
        }
        self.linear(&format!("{prefix}.key"), memory, d, true);
        self.linear(&format!("{prefix}.value"), memory, d, true);
        self.rms_norm(&format!("{prefix}.query_norm"), d);
        self.rms_norm(&format!("{prefix}.key_norm"), d);
        if config.smoothing {
            self.rms_norm(&format!("{prefix}.smoothing.norm"), d);
            self.add(format!("{prefix}.smoothing.weight"), &[3, d]);
        }
    }

    fn kron_hola(&mut self, prefix: &str, config: &BidirKronHolaConfig) {
        let d = config.d_model;
        let keys = config.heads * config.key_dim;
        let values = config.heads * config.value_dim;
        for direction in ["forward", "reverse"] {
            let p = format!("{prefix}.{direction}");
            self.linear(&format!("{p}.q"), d, keys, false);
            self.linear(&format!("{p}.k"), d, keys, false);
            self.linear(&format!("{p}.v"), d, values, false);
            self.linear(&format!("{p}.decay"), d, keys, false);
            self.linear(&format!("{p}.erase"), d, config.heads, true);
            self.linear(&format!("{p}.write"), d, config.heads, true);
            self.linear(&format!("{p}.output_gate"), d, values, true);
            self.add(format!("{p}.q_conv"), &[config.conv_width, keys]);
            self.add(format!("{p}.k_conv"), &[config.conv_width, keys]);
            self.add(format!("{p}.v_conv"), &[config.conv_width, values]);
            self.add(format!("{p}.decay_scale"), &[config.heads]);
            self.add(format!("{p}.decay_bias"), &[keys]);
            self.rms_norm(&format!("{p}.norm"), config.value_dim);
            self.rms_norm(&format!("{p}.cache.q_norm"), config.key_dim);
            self.rms_norm(&format!("{p}.cache.k_norm"), config.key_dim);
            self.add(format!("{p}.cache.gate"), &[config.heads]);
            self.add(format!("{p}.cache.sink"), &[config.heads]);
        }
        self.linear(&format!("{prefix}.output"), 2 * values, d, false);
    }

    fn swiglu(&mut self, prefix: &str, config: &SwiGluStageConfig) {
        self.linear(&format!("{prefix}.gate_value.linear_inner"), config.d_model, config.d_ff, false);
        self.linear(&format!("{prefix}.gate_value.linear_outer"), config.d_model, config.d_ff, false);
        self.linear(&format!("{prefix}.output"), config.d_ff, config.d_model, false);
    }

    fn backbone(&mut self, prefix: &str, config: &Backbone15Config) {
        let terminal_hybrid = config.schedule.iter().rposition(|kind| *kind == OperatorKind::LocalGlobalRelaySparse);
        let a4 = config.schedule.len() == crate::STAGE_COUNT;
        for (index, block) in config.operator_configs().unwrap().iter().enumerate() {
            let block_path = format!("{prefix}.stages.{index}");
            self.ohc_stage(&format!("{block_path}.ohc"), config.d_model);
            if block.kind() == OperatorKind::LocalGlobalRelaySparse {
                self.ohc_stage(&format!("{block_path}.relay_ohc"), config.d_model);
            }
            let operator = format!("{block_path}.operator");
            match block {
                BlockOperatorConfig::LocalAttention(config) => self.local_attention(&format!("{operator}.LocalAttention"), config),
                BlockOperatorConfig::LocalGlobalRelaySparse(config) => self.relay_attention(&format!("{operator}.LocalGlobalRelaySparse"), config.d, a4 && Some(index) == terminal_hybrid),
                BlockOperatorConfig::Wavelet(config) => self.wavelet(&format!("{operator}.Wavelet"), config),
                BlockOperatorConfig::Lngram(config) => self.lngram(&format!("{operator}.Lngram"), config),
                BlockOperatorConfig::KronHolaBidir(config) => self.kron_hola(&format!("{operator}.KronHolaBidir"), config),
                BlockOperatorConfig::SwiGlu(config) => self.swiglu(&format!("{operator}.SwiGlu"), config),
            }
        }
        self.add(format!("{prefix}.relay_init.relay_vectors"), &[16, config.d_model]);
        self.add(format!("{prefix}.relay_init.scales"), &[STREAMS, config.d_model]);
        self.add(format!("{prefix}.relay_init.offsets"), &[STREAMS, config.d_model]);
        self.readout(&format!("{prefix}.early_readout"), config.d_model);
        self.readout(&format!("{prefix}.final_readout"), config.d_model);
    }

    /// Compares with the parameters of `module`, path by path.
    fn check<M: Module>(&self, name: &str, module: &M) {
        let mut actual = BTreeMap::new();
        for parameter in parameter_shapes(module) {
            assert!(
                actual.insert(parameter.path.clone(), parameter.shape).is_none(),
                "{name}: parameter path {} occurs twice",
                parameter.path
            );
        }
        let missing: Vec<&String> = self.0.keys().filter(|path| !actual.contains_key(*path)).collect();
        let unexpected: Vec<&String> = actual.keys().filter(|path| !self.0.contains_key(*path)).collect();
        assert!(missing.is_empty() && unexpected.is_empty(), "{name}: missing {missing:?}, unexpected {unexpected:?}");
        for (path, shape) in &self.0 {
            assert_eq!(&actual[path], shape, "{name}: shape of {path}");
        }
        let total: usize = self.0.values().map(|shape| shape.iter().product::<usize>()).sum();
        assert_eq!(module.num_params(), total, "{name}: parameter count");
        println!("{name}: {} parameters in {} tensors match their formulas", total, self.0.len());
    }
}

fn non_default_config() -> EncoderConfig {
    EncoderConfig::new()
        .with_max_tokens(100)
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(4099).with_embedding_dim(40))
        .with_backbone(
            Backbone15Config::new()
                .with_wavelet(WaveletDynConfig::new().with_levels(3).with_groups(4))
                .with_lngram(LngramConfig::new().with_routes(8).with_bits_per_route(3).with_memory_dim(5))
                .with_kron_hola(BidirKronHolaConfig::new().with_conv_width(3))
                .with_swiglu(SwiGluStageConfig::new().with_d_ff(96)),
        )
}

#[test]
fn a5_growth_mixed_operator_shapes_match_every_parameter() {
    let device = Device::ndarray();
    let config = EncoderConfig::new()
        .with_embedding(FactorizedEmbeddingConfig::new().with_vocab_size(7))
        .grow_a4().unwrap();
    let encoder = config.init(&device).unwrap();
    let mut expected = Expected::default();
    expected.embedding("embedding", &config.embedding);
    expected.stream_init("stream_init", config.backbone.d_model);
    expected.backbone("backbone", &config.backbone);
    expected.check("A5 encoder", &encoder);
    for (module, count) in [("LocalAttention", 1), ("LocalGlobalRelayAttention", 4), ("Lngram", 3), ("BidirKronHola", 5), ("SwiGluStage", 4), ("OhcStage", 24)] {
        assert_eq!(module_count(&encoder, module), count, "{module} inventory");
    }
    let counts = encoder.parameter_counts();
    assert_eq!(counts.total(), encoder.num_params());
}

#[test]
#[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
fn module_shapes_full_encoder_non_default_config() {
    assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(), Ok("1"));
    let device = gpu_device();
    let config = non_default_config();
    let encoder = config.init(&device).expect("valid configuration");
    let mut expected = Expected::default();
    expected.embedding("embedding", &config.embedding);
    expected.stream_init("stream_init", config.backbone.d_model);
    expected.backbone("backbone", &config.backbone);
    expected.check("encoder", &encoder);

    let counts = encoder.parameter_counts();
    assert_eq!(counts.total(), encoder.num_params());
    assert_eq!(counts.token_table, 4099 * 40);
    assert_eq!(counts.operator_total(OperatorKind::SwiGlu), 3 * 3 * config.backbone.d_model * 96);
    print!("{counts}");

    // Only the token table has a vocabulary-sized axis (no output head over the vocabulary, spec §15.2).
    for parameter in parameter_shapes(&encoder) {
        if parameter.path != "embedding.table.weight" {
            assert!(!parameter.shape.contains(&4099), "{} has a vocabulary-sized axis", parameter.path);
        }
    }

    let mut rng = Rng(21);
    let tokens = 37;
    let layout = layout(vec![vec![20, 17], vec![30]], tokens, &device);
    let output = encoder.forward(&random_ids(&mut rng, 2, tokens, 4099, &device), &layout);
    assert_eq!(output.h_early.dims(), [2, tokens, config.backbone.d_model]);
    assert_eq!(output.h_final.dims(), [2, tokens, config.backbone.d_model]);
    assert!(host(output.h_final).iter().all(|v| v.is_finite()));
}

#[test]
fn module_shapes_components_at_width_24() {
    let device = Device::ndarray();
    let d = 24;

    let embedding = FactorizedEmbeddingConfig::new().with_vocab_size(4099).with_embedding_dim(40).with_d_model(d);
    let mut expected = Expected::default();
    expected.embedding("", &embedding);
    strip(expected).check("embedding", &embedding.init(&device));

    let mut expected = Expected::default();
    expected.stream_init("", d);
    strip(expected).check("stream init", &StreamInitConfig::new().with_d_model(d).init(&device));

    let mut expected = Expected::default();
    expected.ohc_stage("", d);
    strip(expected).check("oHC stage", &OhcStageConfig::new().with_d_model(d).init(&device));

    let mut expected = Expected::default();
    expected.readout("", d);
    strip(expected).check("oHC readout", &OhcReadoutConfig::new().with_d_model(d).init(&device));

    let wavelet = WaveletDynConfig::new().with_d_model(d).with_levels(3).with_groups(4);
    let mut expected = Expected::default();
    expected.wavelet("", &wavelet);
    strip(expected).check("wavelet", &wavelet.init(&device));

    let lngram = LngramConfig::new().with_d_model(d).with_routes(8).with_bits_per_route(3).with_memory_dim(5);
    let mut expected = Expected::default();
    expected.lngram("", &lngram);
    strip(expected).check("lngram", &lngram.init(&device));

    let swiglu = SwiGluStageConfig::new().with_d_model(d).with_d_ff(56);
    let mut expected = Expected::default();
    expected.swiglu("", &swiglu);
    strip(expected).check("swiglu", &swiglu.init(&device));
}

/// Drops the leading `.` left by an empty prefix.
fn strip(expected: Expected) -> Expected {
    Expected(expected.0.into_iter().map(|(path, shape)| (path.trim_start_matches('.').to_string(), shape)).collect())
}
