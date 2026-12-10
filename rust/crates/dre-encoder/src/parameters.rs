//! Parameter listing and per-component counts of the encoder (replaces the spec §12.1 planning envelope).

use std::collections::BTreeSet;
use std::fmt;

use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::*;

use crate::encoder::Encoder;
use crate::schedule::OperatorKind;

/// One float parameter: its module path (field names and `Vec` indices joined by `.`) and its shape.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ParameterShape {
    pub path: String,
    pub shape: Vec<usize>,
}

impl ParameterShape {
    pub fn count(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Default)]
struct ShapeCollector {
    path: Vec<String>,
    shapes: Vec<ParameterShape>,
}

impl ModuleVisitor for ShapeCollector {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.shapes.push(ParameterShape { path: self.path.join("."), shape: param.lazy_shape().to_vec() });
    }
}

/// Every float parameter of `module`, in visiting order.
pub fn parameter_shapes<M: Module>(module: &M) -> Vec<ParameterShape> {
    let mut collector = ShapeCollector::default();
    module.visit(&mut collector);
    collector.shapes
}

struct InstanceCounter {
    container: String,
    path: Vec<String>,
    instances: BTreeSet<String>,
}

impl ModuleVisitor for InstanceCounter {
    fn enter_module(&mut self, name: &str, container_type: &str) {
        // Fields of a derived struct are entered with the struct's own type as the container, so the path
        // before the field identifies one instance of that struct.
        if container_type == self.container {
            self.instances.insert(self.path.join("."));
        }
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }
}

/// Number of instances of the derived module struct named `type_name` (e.g. `"Lngram"`, `"SwiGlu"`) inside
/// `module`. Counts structs with at least one submodule or parameter field.
pub fn module_count<M: Module>(module: &M, type_name: &str) -> usize {
    let mut counter =
        InstanceCounter { container: format!("Struct:{type_name}"), path: Vec::new(), instances: BTreeSet::new() };
    module.visit(&mut counter);
    counter.instances.len()
}

/// Parameters of one backbone stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageParameterCount {
    /// 1-based stage number.
    pub stage: usize,
    pub kind: OperatorKind,
    /// oHC read/write wrapper of the stage.
    pub ohc: usize,
    pub operator: usize,
}

/// Parameter counts of every encoder component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterCounts {
    /// `E: [V, d_emb]`.
    pub token_table: usize,
    /// `P: [d_emb, d]`.
    pub token_projection: usize,
    /// Four-stream scales and offsets.
    pub stream_init: usize,
    /// Learned relay slots and four-stream initialization.
    pub relay_init: usize,
    pub stages: Vec<StageParameterCount>,
    pub early_readout: usize,
    pub final_readout: usize,
}

impl ParameterCounts {
    pub fn of(encoder: &Encoder) -> Self {
        let backbone = &encoder.backbone;
        Self {
            token_table: encoder.embedding.table.num_params(),
            token_projection: encoder.embedding.projection.num_params(),
            stream_init: encoder.stream_init.num_params(),
            relay_init: backbone.relay_init.num_params(),
            stages: backbone
                .stages
                .iter()
                .enumerate()
                .map(|(index, block)| StageParameterCount {
                    stage: index + 1,
                    kind: block.operator.kind(),
                    ohc: block.ohc.num_params() + block.relay_ohc.num_params(),
                    operator: block.operator.num_params(),
                })
                .collect(),
            early_readout: backbone.early_readout.num_params(),
            final_readout: backbone.final_readout.num_params(),
        }
    }

    /// Sum over every operator of `kind`.
    pub fn operator_total(&self, kind: OperatorKind) -> usize {
        self.stages.iter().filter(|stage| stage.kind == kind).map(|stage| stage.operator).sum()
    }

    /// Sum over source/relay initialization, all block wrappers and both readouts.
    pub fn ohc_total(&self) -> usize {
        self.stream_init + self.relay_init + self.stages.iter().map(|stage| stage.ohc).sum::<usize>() + self.early_readout + self.final_readout
    }

    pub fn total(&self) -> usize {
        self.token_table
            + self.token_projection
            + OperatorKind::ALL.iter().map(|&kind| self.operator_total(kind)).sum::<usize>()
            + self.ohc_total()
    }
}

impl fmt::Display for ParameterCounts {
    /// One line per component, then per stage, then the total.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let line = |f: &mut fmt::Formatter<'_>, name: &str, count: usize| writeln!(f, "{name:<32} {count:>12}");
        line(f, "token table", self.token_table)?;
        line(f, "token projection", self.token_projection)?;
        for kind in OperatorKind::ALL {
            line(f, &format!("{} operators ({})", kind.name(), kind.letter()), self.operator_total(kind))?;
        }
        line(f, &format!("oHC (init, {} blocks, readouts)", self.stages.len()), self.ohc_total())?;
        line(f, "  source stream init", self.stream_init)?;
        line(f, "  relay stream init", self.relay_init)?;
        for stage in &self.stages {
            line(f, &format!("  stage {:>2} {} oHC", stage.stage, stage.kind.letter()), stage.ohc)?;
        }
        line(f, "  early readout", self.early_readout)?;
        line(f, "  final readout", self.final_readout)?;
        for stage in &self.stages {
            line(f, &format!("stage {:>2} {} operator", stage.stage, stage.kind.letter()), stage.operator)?;
        }
        line(f, "total", self.total())
    }
}

impl Encoder {
    /// Per-component parameter counts.
    pub fn parameter_counts(&self) -> ParameterCounts {
        ParameterCounts::of(self)
    }
}
