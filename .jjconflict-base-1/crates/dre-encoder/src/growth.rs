//! Explicit source-function-preserving A4-to-A5 growth; terminal relay outputs are not task invariants.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::*;

use crate::backbone::{BackboneStage, BlockOperatorConfig};
use crate::schedule::{A4_TO_A5_BLOCKS, A5_BLOCK_COUNT, a5_schedule, spec_schedule};
use crate::{Encoder, EncoderConfig, EncoderConfigError, OperatorKind};

/// An imported parameter retains its identity and optimizer entry under this path change.
#[derive(Debug, Clone)]
pub struct ParameterRemap {
    pub old_path: String,
    pub new_path: String,
    pub id: ParamId,
}

/// A new parameter has no imported optimizer entry; its Adam moments/counter start at zero.
#[derive(Debug, Clone)]
pub struct NewEncoderParameter {
    pub path: String,
    pub id: ParamId,
    /// Original encoder path when initialized from copied A4 operator values.
    pub copied_from: Option<String>,
}

/// Complete encoder parameter inventory for the explicit importer.
#[derive(Debug, Clone)]
pub struct EncoderGrowth {
    pub retained: Vec<ParameterRemap>,
    pub initialized: Vec<NewEncoderParameter>,
}

#[derive(Default)]
struct IdCollector {
    path: Vec<String>,
    parameters: Vec<(String, ParamId)>,
}

impl ModuleVisitor for IdCollector {
    fn enter_module(&mut self, name: &str, _: &str) { self.path.push(name.to_owned()); }
    fn exit_module(&mut self, _: &str, _: &str) { self.path.pop(); }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.parameters.push((self.path.join("."), param.id));
    }
}

/// A detached leaf with a fresh ParamId cannot share gradient/Adam history with its donor.
struct FreshParameters;
impl ModuleMapper for FreshParameters {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        Param::from_tensor(param.val().detach())
    }
}

/// Maps an encoder-relative A4 parameter name to its A5 name. Non-block paths are unchanged.
pub fn a4_to_a5_parameter_path(path: &str) -> Option<String> {
    let Some(rest) = path.strip_prefix("backbone.stages.") else { return Some(path.to_owned()); };
    let (index, suffix) = rest.split_once('.')?;
    let destination = A4_TO_A5_BLOCKS.get(index.parse::<usize>().ok()?)?;
    Some(format!("backbone.stages.{destination}.{suffix}"))
}

impl Encoder {
    /// Grows a strictly loaded A4 module without changing any original tensor or parameter ID.
    ///
    /// Call `source.grow_a4()` to obtain the destination config. The returned inventory uses
    /// encoder-relative paths (the importer adds its `encoder.` prefix). Retained IDs keep their
    /// Adam entries, while every `initialized` ID starts without state. `into_record()` on the
    /// result gives a corresponding grown record; no native record is implicitly migrated.
    pub fn grow_a4(
        mut self,
        source: &EncoderConfig,
        device: &Device,
    ) -> Result<(Self, EncoderGrowth), EncoderConfigError> {
        let destination = source.grow_a4()?;
        if self.backbone.schedule() != spec_schedule() || self.max_tokens != source.max_tokens {
            return Err(EncoderConfigError::GrowthSource);
        }
        if self.embedding.table.weight.dims() != [source.embedding.vocab_size, source.embedding.embedding_dim]
            || self.embedding.projection.weight.dims() != [source.embedding.embedding_dim, 512] {
            return Err(EncoderConfigError::GrowthParameter { path: "embedding".into() });
        }
        let original_configs = source.backbone.operator_configs()?;
        for (index, (block, config)) in self.backbone.stages.iter().zip(&original_configs).enumerate() {
            if let (crate::StageOperator::SwiGlu(module), BlockOperatorConfig::SwiGlu(config)) = (&block.operator, config) {
                if module.output.weight.dims() != [config.d_ff, 512]
                    || module.gate_value.linear_inner.weight.dims() != [512, config.d_ff]
                    || module.gate_value.linear_outer.weight.dims() != [512, config.d_ff] {
                    return Err(EncoderConfigError::GrowthParameter { path: format!("backbone.stages.{index}.operator") });
                }
            }
        }
        let mut ids = IdCollector::default();
        self.visit(&mut ids);
        let retained: Vec<ParameterRemap> = ids.parameters.into_iter().map(|(old_path, id)| ParameterRemap {
            new_path: a4_to_a5_parameter_path(&old_path).expect("A4 module block index"), old_path, id,
        }).collect();
        // A4's last hybrid had no task-used relay update. It becomes an intermediate A5
        // hybrid, so initialize only its newly required Q/O from the earlier full hybrid.
        let (earlier, former_terminal) = self.backbone.stages.split_at_mut(10);
        if let (crate::StageOperator::LocalGlobalRelaySparse(terminal),
            crate::StageOperator::LocalGlobalRelaySparse(donor)) =
            (&mut former_terminal[0].operator, &earlier[5].operator) {
            terminal.copy_relay_update_from(donor);
        }
        let configs = destination.backbone.operator_configs()?;
        // Move original blocks and build the five additions; only former-terminal Q/O were added above.
        let mut additions = std::collections::BTreeMap::new();
        let mut initialized = Vec::new();
        let relay_update_path = |path: &str| path.starts_with("operator.LocalGlobalRelaySparse.relay_query.")
            || path.starts_with("operator.LocalGlobalRelaySparse.relay_output.");
        let mut new_terminal_parameters = IdCollector::default();
        self.backbone.stages[10].visit(&mut new_terminal_parameters);
        for (path, id) in new_terminal_parameters.parameters {
            if relay_update_path(&path) {
                initialized.push(NewEncoderParameter {
                    path: format!("backbone.stages.{}.{path}", A4_TO_A5_BLOCKS[10]),
                    id, copied_from: Some(format!("backbone.stages.5.{path}")),
                });
            }
        }
        for (index, kind) in a5_schedule().into_iter().enumerate() {
            if A4_TO_A5_BLOCKS.contains(&index) { continue; }
            let donor = A4_TO_A5_BLOCKS.iter().enumerate()
                .filter(|(old, _)| kind != OperatorKind::SwiGlu && original_configs[*old].kind() == kind)
                .min_by_key(|(_, position)| position.abs_diff(index))
                .map(|(old, _)| old);
            let operator = if let Some(old) = donor {
                let operator = self.backbone.stages[old].operator.clone();
                let operator = if index == 18 {
                    match operator {
                        crate::StageOperator::LocalGlobalRelaySparse(relay) =>
                            crate::StageOperator::LocalGlobalRelaySparse(relay.into_source_only()),
                        other => other,
                    }
                } else { operator };
                operator.map(&mut FreshParameters)
            } else {
                // The final 2048-wide SwiGLU has no compatible A4 donor.
                configs[index].init(source.precision, A5_BLOCK_COUNT, device)
            };
            let block = BackboneStage {
                ohc: source.backbone.ohc.clone().with_precision(dre_core::Precision::Fp32)
                    .init(device).identity_init(),
                operator,
            };
            let mut ids = IdCollector::default();
            block.visit(&mut ids);
            for (path, id) in ids.parameters {
                let copied_from = if path.starts_with("operator.") {
                    donor.map(|old| format!("backbone.stages.{}.{path}",
                        if old == 10 && relay_update_path(&path) { 5 } else { old }))
                } else { None };
                initialized.push(NewEncoderParameter {
                    path: format!("backbone.stages.{index}.{path}"), id, copied_from,
                });
            }
            additions.insert(index, block);
        }
        let mut original = std::mem::take(&mut self.backbone.stages).into_iter();
        self.backbone.stages = (0..A5_BLOCK_COUNT).map(|index| {
            additions.remove(&index).unwrap_or_else(|| original.next().expect("A4 block remap"))
        }).collect();
        debug_assert!(original.next().is_none());
        Ok((self, EncoderGrowth { retained, initialized }))
    }
}
