use crate::optim::{
    CubeOptimization,
    reduce::{ReduceFuser, ReduceFuserInfo, ReduceSettings},
    reduce_broadcasted::{
        ReduceBlockOptimInfo, ReduceBroadcastedOptimization, ReduceBroadcastedOptimizationInfo,
        fuser::{
            block::{ReduceBlockFuser, ReduceBlockFusionAnalysis, ReduceBroadcastedStatus},
            full::ReduceBroadcastedFullFuser,
            full_analyzer::FullFuserAnalyzer,
        },
    },
};
use burn_fusion::{FuserProperties, FuserStatus, OperationFuser};
use burn_ir::OperationIr;
use std::sync::Arc;

/// Fuses element wise operations around a reduce operation.
pub struct ReduceBroadcastedFuser {
    blocks: Vec<ReduceBlockFuser>,
    fuser_default: ReduceFuser,
    num_ops: usize,
    state: ReduceBroadcastedStatus,
    max_bindings: u32,
}

impl Clone for ReduceBroadcastedFuser {
    fn clone(&self) -> Self {
        Self {
            blocks: self.blocks.clone(),
            fuser_default: self.fuser_default.clone(),
            num_ops: self.num_ops,
            state: self.state.clone(),
            max_bindings: self.max_bindings,
        }
    }
}

impl ReduceBroadcastedFuser {
    pub fn new(device: cubecl::Device) -> Self {
        let fuser = ReduceFuser::new(device, ReduceSettings::Always);
        let max_bindings = fuser.fuser.max_bindings;
        let block = ReduceBlockFuser::new(fuser.clone());

        Self {
            blocks: vec![block],
            fuser_default: fuser,
            num_ops: 0,
            state: ReduceBroadcastedStatus::Starting,
            max_bindings,
        }
    }

    /// Checks whether the full fuser and all fallback blocks together account for every
    /// operation that has been registered across all blocks.
    ///
    /// This is a dry-run consistency check: it simulates finishing all blocks without
    /// mutating any state, then verifies two invariants:
    ///
    /// 1. **Full fuser coverage** — the number of operations absorbed by the
    ///    [`ReduceBroadcastedFullFuser`] matches the total operation count.
    /// 2. **Fallback coverage** — the sum of operations across all fallback
    ///    [`ReduceBlockOptimInfo`] entries also matches the total operation count.
    ///
    /// If either invariant fails, the fuser's state should be marked as
    /// [`ReduceBroadcastedStatus::Abort`] because the optimization would produce
    /// incorrect results.
    fn is_consistent(&self) -> bool {
        let analyzer = FullFuserAnalyzer::new(&self.blocks);
        let mut full = ReduceBroadcastedFullFuser::new(self.max_bindings, analyzer);
        let mut num_ops = 0;
        let fallbacks = self
            .blocks
            .clone()
            .iter_mut()
            .map(|block| block.finish(&mut num_ops, &mut full))
            .collect::<Vec<_>>();

        let mut num_ops_fallback = 0;

        for f in fallbacks.iter() {
            num_ops_fallback += match f {
                ReduceBlockOptimInfo::Reduce(info) => info.len,
                ReduceBlockOptimInfo::Elemwise(info) => info.num_ops_fused(),
            };
        }

        let full_fuser_covers_all = full.num_ops_fused() == num_ops;
        let fallbacks_cover_all = num_ops_fallback == num_ops;

        full_fuser_covers_all && fallbacks_cover_all
    }

    /// Fuses without checking consistency and the current state.
    fn fuse_no_check(&mut self, operation: &OperationIr) {
        let block = self.blocks.last_mut().unwrap();
        let analyze = block.analyze(operation, &self.state, &self.fuser_default);

        let info = match analyze {
            ReduceBlockFusionAnalysis::Accept => {
                block.fuse(operation);
                self.num_ops += 1;
                block.fuser.reduce_info()
            }
            ReduceBlockFusionAnalysis::Refuse => {
                self.state = ReduceBroadcastedStatus::Closed;
                return;
            }
            ReduceBlockFusionAnalysis::NewBlockRequired => {
                let info = block.fuser.reduce_info();
                let mut block = ReduceBlockFuser::new(self.fuser_default.clone());
                block.fuse(operation);
                self.num_ops += 1;
                self.blocks.push(block);
                info
            }
        };

        match info {
            ReduceFuserInfo::FusedReduce {
                shape_input_id,
                axis,
            } => {
                // Only support last axis for now.
                if axis != shape_input_id.len() - 1 {
                    self.state = ReduceBroadcastedStatus::Abort;
                } else {
                    self.state = ReduceBroadcastedStatus::Init {
                        shape_id: shape_input_id,
                        axis,
                    };
                }
            }
            ReduceFuserInfo::FusedElemwise { .. } => {}
        }
    }
}

impl OperationFuser<CubeOptimization> for ReduceBroadcastedFuser {
    fn fuse(&mut self, operation: &OperationIr) {
        if matches!(
            &self.state,
            ReduceBroadcastedStatus::Closed | ReduceBroadcastedStatus::Abort
        ) {
            return;
        }

        // Simulate the operation once, then retain that candidate if its coverage checks succeed.
        let mut next = self.clone();
        next.fuse_no_check(operation);

        // We can only check for consistency if the optimization is ready.
        if next.properties().ready && !next.is_consistent() {
            // Fusions that lead to inconsistent trace are closed.
            self.state = ReduceBroadcastedStatus::Closed;
        } else {
            // The candidate already includes this operation; do not analyze and fuse it a second time.
            *self = next;
        }
    }

    fn finish(&mut self) -> CubeOptimization {
        let analyzer = FullFuserAnalyzer::new(&self.blocks);
        let mut full = ReduceBroadcastedFullFuser::new(self.max_bindings, analyzer);
        let mut num_ops = 0;
        let fallbacks = self
            .blocks
            .iter_mut()
            .map(|block| block.finish(&mut num_ops, &mut full))
            .collect::<Vec<_>>();

        let broadcasted = Arc::new(full.finish());
        let info = Arc::new(ReduceBroadcastedOptimizationInfo {
            fallbacks,
            broadcasted,
        });
        CubeOptimization::new(ReduceBroadcastedOptimization { info, num_ops })
    }

    fn reset(&mut self) {
        let block = ReduceBlockFuser::new(self.fuser_default.clone());
        self.blocks = vec![block];
        self.num_ops = 0;
        self.state = ReduceBroadcastedStatus::Starting;
    }

    fn status(&self) -> FuserStatus {
        match self.state {
            ReduceBroadcastedStatus::Closed | ReduceBroadcastedStatus::Abort => {
                return FuserStatus::Closed;
            }
            _ => {}
        };

        let fuser = self.blocks.last().unwrap();
        fuser.fuser.status()
    }

    fn properties(&self) -> FuserProperties {
        let ready = match self.state {
            ReduceBroadcastedStatus::Starting | ReduceBroadcastedStatus::Abort => false,
            ReduceBroadcastedStatus::Closed if self.blocks.len() == 1 => {
                !self.blocks[0].is_elemwise()
            }
            _ => true,
        };
        let mut props = FuserProperties { score: 0, ready };
        for block in self.blocks.iter() {
            let p = block.properties();
            props.score += p.score;
            props.ready = p.ready && props.ready;
        }
        props
    }

    fn len(&self) -> usize {
        self.num_ops
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<CubeOptimization>> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use burn_ir::{
        BaseOperationIr, BinaryOpIr, CreationOpIr, ReduceDimOpIr, TensorId, TensorIr, TensorStatus,
    };
    use burn_std::{DType, Shape};

    use super::*;

    #[test]
    fn reduce_broadcast_workflow_1() {
        let device: cubecl::Device = Default::default();
        let mut fuser = ReduceBroadcastedFuser::new(device);
        let (tensor1_out, tensor1) = tensor(0, &[1, 2], TensorStatus::ReadWrite);
        let (tensor2_out, tensor2) = tensor(1, &[1, 0], TensorStatus::ReadWrite);

        fuser.fuse(&OperationIr::BaseFloat(BaseOperationIr::Ones(
            CreationOpIr { out: tensor1_out },
        )));
        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: tensor1,
                out: tensor2_out,
                axis: 1,
                accumulator_len: 1,
            }),
        ));

        let status = fuser.status();
        assert_eq!(2, fuser.len());
        assert_eq!(status, FuserStatus::Open);
        assert!(fuser.properties().ready,);

        // An existing tensor
        let (_tensor3_out, tensor3) = tensor(2, &[1, 0], TensorStatus::ReadWrite);
        // A new tensor
        let (tensor4_out, tensor4) = tensor(3, &[1, 0], TensorStatus::ReadWrite);
        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: tensor2,
                rhs: tensor3,
                out: tensor4_out,
            }),
        ));

        let status = fuser.status();
        assert_eq!(3, fuser.len());
        assert_eq!(status, FuserStatus::Open);
        assert!(fuser.properties().ready,);

        // An existing tensor
        let (_tensor5_out, tensor5) = tensor(4, &[1, 2], TensorStatus::ReadWrite);
        // A new tensor
        let (tensor6_out, tensor6) = tensor(5, &[1, 2], TensorStatus::ReadWrite);
        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: tensor4,
                rhs: tensor5,
                out: tensor6_out,
            }),
        ));

        let status = fuser.status();
        assert_eq!(4, fuser.len());
        assert_eq!(status, FuserStatus::Open);
        assert!(fuser.properties().ready,);

        let (tensor7_out, _tensor7) = tensor(6, &[1, 0], TensorStatus::ReadWrite);
        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: tensor6,
                out: tensor7_out,
                axis: 1,
                accumulator_len: 1,
            }),
        ));
        assert_eq!(5, fuser.len());
        assert_eq!(status, FuserStatus::Open);
        assert!(fuser.properties().ready,);

        let _optimization = fuser.finish();
    }

    #[test]
    fn reduce_broadcast_workflow_2() {
        let device: cubecl::Device = Default::default();
        let mut fuser = ReduceBroadcastedFuser::new(device);
        let (tensor1_out, tensor1) = tensor(0, &[1, 2], TensorStatus::ReadWrite);
        // An existing tensor
        let (_tensor2_out, mut tensor2) = tensor(2, &[1, 2], TensorStatus::ReadOnly);
        let (tensor3_out, tensor3) = tensor(3, &[1, 2], TensorStatus::ReadWrite);

        // First reduce output
        let (tensor4_out, tensor4) = tensor(1, &[1, 0], TensorStatus::ReadWrite);

        fuser.fuse(&OperationIr::BaseFloat(BaseOperationIr::Ones(
            CreationOpIr { out: tensor1_out },
        )));

        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: tensor1,
                rhs: tensor2.clone(),
                out: tensor3_out,
            }),
        ));

        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: tensor3,
                out: tensor4_out,
                axis: 1,
                accumulator_len: 1,
            }),
        ));

        let status = fuser.status();
        assert_eq!(3, fuser.len());
        assert_eq!(status, FuserStatus::Open);
        assert!(fuser.properties().ready,);

        // A new tensor
        let (tensor5_out, _tensor5) = tensor(5, &[1, 2], TensorStatus::ReadWrite);
        // Last time we use tensor2.
        tensor2.status = TensorStatus::ReadWrite;
        fuser.fuse(&OperationIr::NumericFloat(
            DType::F32,
            burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: tensor4,
                rhs: tensor2,
                out: tensor5_out,
            }),
        ));

        let status = fuser.status();
        assert_eq!(4, fuser.len());
        assert_eq!(status, FuserStatus::Open);
        assert!(fuser.properties().ready,);

        let _optimization = fuser.finish();
    }

    /// Uses the actual Cube device/client like the existing workflow tests; run on the GPU test host.
    #[test]
    fn reduce_broadcast_candidate_commit_matches_replay_gpu() {
        let initial = ReduceBroadcastedFuser::new(cubecl::Device::cuda(0).expect("candidate reuse regression requires CUDA device 0"));
        let mut candidate = initial.clone();
        let mut replay = initial;
        let (a_out, a) = tensor(0, &[1, 2], TensorStatus::ReadWrite);
        let (sum_out, sum) = tensor(1, &[1, 0], TensorStatus::ReadWrite);
        let (_, existing_sum) = tensor(2, &[1, 0], TensorStatus::ReadWrite);
        let (added_out, added) = tensor(3, &[1, 0], TensorStatus::ReadWrite);
        let (_, existing_full) = tensor(4, &[1, 2], TensorStatus::ReadWrite);
        let (broadcast_out, broadcast) = tensor(5, &[1, 2], TensorStatus::ReadWrite);
        let (last_out, last) = tensor(6, &[1, 0], TensorStatus::ReadWrite);
        let operations = [
            OperationIr::BaseFloat(BaseOperationIr::Ones(CreationOpIr {out: a_out})),
            OperationIr::NumericFloat(DType::F32, burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: a, out: sum_out, axis: 1, accumulator_len: 1,
            })),
            OperationIr::NumericFloat(DType::F32, burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: sum, rhs: existing_sum, out: added_out,
            })),
            OperationIr::NumericFloat(DType::F32, burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: added, rhs: existing_full, out: broadcast_out,
            })),
            OperationIr::NumericFloat(DType::F32, burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: broadcast, out: last_out, axis: 1, accumulator_len: 1,
            })),
            OperationIr::Custom(burn_ir::CustomOpIr::new("unsupported_by_reduce_broadcast", &[last], &[])),
        ];
        for operation in &operations {
            candidate.fuse(operation);
            fuse_with_prior_replay(&mut replay, operation);
            assert_eq!(candidate.status(), replay.status());
            assert_eq!(candidate.len(), replay.len());
            assert_eq!(format!("{:?}", candidate.state), format!("{:?}", replay.state));
            let actual = candidate.properties();
            let expected = replay.properties();
            assert_eq!((actual.ready, actual.score), (expected.ready, expected.score));
            assert_eq!(candidate.blocks.len(), replay.blocks.len());
            for (actual, expected) in candidate.blocks.iter().zip(&replay.blocks) {
                assert_eq!(actual.ops, expected.ops);
            }
            if actual.ready {
                let actual = candidate.clone().finish();
                let expected = replay.clone().finish();
                assert_eq!(actual.num_ops_fused(), expected.num_ops_fused());
                assert_eq!(actual.name(), expected.name());
                assert_eq!(canonical_state(actual.to_state().decode()), canonical_state(expected.to_state().decode()));
            }
        }
        assert_eq!(candidate.status(), FuserStatus::Closed);
        let length = candidate.len();
        candidate.fuse(&operations[0]);
        assert_eq!(candidate.len(), length, "a closed candidate must not absorb another operation");
    }

    fn fuse_with_prior_replay(fuser: &mut ReduceBroadcastedFuser, operation: &OperationIr) {
        if matches!(&fuser.state, ReduceBroadcastedStatus::Closed | ReduceBroadcastedStatus::Abort) { return; }
        let mut next = fuser.clone();
        next.fuse_no_check(operation);
        if next.properties().ready && !next.is_consistent() {
            fuser.state = ReduceBroadcastedStatus::Closed;
        } else {
            fuser.fuse_no_check(operation);
        }
    }

    /// Map entry order is not trace semantics; retain every sequence's operation/resource order.
    fn canonical_state(value: ciborium::value::Value) -> ciborium::value::Value {
        use ciborium::value::Value;
        match value {
            Value::Map(entries) => {
                let mut entries: Vec<_> = entries.into_iter().map(|(key, value)| {
                    let key = canonical_state(key);
                    let value = canonical_state(value);
                    let mut bytes = Vec::new();
                    ciborium::into_writer(&key, &mut bytes).unwrap();
                    (bytes, (key, value))
                }).collect();
                entries.sort_by(|left, right| left.0.cmp(&right.0));
                Value::Map(entries.into_iter().map(|(_, entry)| entry).collect())
            }
            Value::Array(values) => Value::Array(values.into_iter().map(canonical_state).collect()),
            Value::Tag(tag, value) => Value::Tag(tag, Box::new(canonical_state(*value))),
            value => value,
        }
    }

    fn tensor(id: u64, shape: &[usize], status: TensorStatus) -> (TensorIr, TensorIr) {
        let tensor = TensorIr {
            id: TensorId::new(id),
            shape: Shape::from(shape),
            status: TensorStatus::NotInit,
            dtype: DType::F32,
        };
        let mut tensor_init = tensor.clone();
        tensor_init.status = status;

        (tensor, tensor_init)
    }
}
