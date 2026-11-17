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
            ReduceBlockFusionAnalysis::Accept(fuser) => {
                block.fuser = fuser;
                block.record_accepted(operation);
                self.num_ops += 1;
                block.fuser.reduce_info()
            }
            ReduceBlockFusionAnalysis::Refuse => {
                self.state = ReduceBroadcastedStatus::Closed;
                return;
            }
            ReduceBlockFusionAnalysis::NewBlockRequired(fuser) => {
                let info = block.fuser.reduce_info();
                let mut block = ReduceBlockFuser::new(fuser);
                block.record_accepted(operation);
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

    use crate::optim::reduce_broadcasted::fuser::block::ReduceBlockKind;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum BlockTrialDecision {
        Accept,
        Refuse,
        NewBlockRequired,
    }

    /// These are IR/plan equivalence tests, not kernel timing or CPU-emulated fuser tests.
    fn block_trial_cuda_fuser() -> ReduceBroadcastedFuser {
        let device = cubecl::Device::cuda(0)
            .expect("block trial regression requires the linked CUDA runtime and CUDA device 0");
        ReduceBroadcastedFuser::new(device)
    }

    #[test]
    fn reduce_broadcast_block_trial_decisions_match_replay_cuda() {
        use BlockTrialDecision::{Accept, NewBlockRequired, Refuse};
        let mut fuser = block_trial_cuda_fuser();
        let operations = integer_block_trial_operations();
        let empty = &fuser.blocks[0];
        assert_block_trial(empty, &operations[0], &fuser.state, &fuser.fuser_default, Accept);
        // A first reduction cannot fuse without a read trace. Its failed trial must not close
        // the live block or change the default fuser.
        assert_block_trial(empty, &operations[1], &fuser.state, &fuser.fuser_default, Refuse);
        assert_block_trial(empty, &operations[5], &fuser.state, &fuser.fuser_default, Refuse);

        fuser.fuse(&operations[0]);
        fuser.fuse(&operations[1]);
        let block = &fuser.blocks[0];
        assert_block_trial(block, &operations[2], &fuser.state, &fuser.fuser_default, Accept);
        // Current-block acceptance precedes the status checks for a possible new block.
        assert_block_trial(
            block, &operations[2], &ReduceBroadcastedStatus::Closed, &fuser.fuser_default, Accept,
        );
        assert_block_trial(
            block, &operations[3], &fuser.state, &fuser.fuser_default, NewBlockRequired,
        );
        assert_block_trial(block, &operations[5], &fuser.state, &fuser.fuser_default, Refuse);
        for state in [
            ReduceBroadcastedStatus::Starting,
            ReduceBroadcastedStatus::Closed,
            ReduceBroadcastedStatus::Abort,
            ReduceBroadcastedStatus::Init { shape_id: Shape::from([3, 4]), axis: 1 },
        ] {
            assert_block_trial(block, &operations[3], &state, &fuser.fuser_default, Refuse);
        }
        // An elementwise new block checks the input shape, not the reduction axis.
        assert_block_trial(
            block,
            &operations[3],
            &ReduceBroadcastedStatus::Init { shape_id: Shape::from([1, 2]), axis: 0 },
            &fuser.fuser_default,
            NewBlockRequired,
        );

        // Exercise the reduction-shaped new-block decision with a real seeded read fuser.
        let mut default_read = fuser.fuser_default.clone();
        default_read.fuse(&operations[0]);
        assert_block_trial(block, &operations[1], &fuser.state, &default_read, NewBlockRequired);
        for state in [
            ReduceBroadcastedStatus::Starting,
            ReduceBroadcastedStatus::Init { shape_id: Shape::from([1, 2]), axis: 0 },
            ReduceBroadcastedStatus::Init { shape_id: Shape::from([3, 4]), axis: 1 },
        ] {
            assert_block_trial(block, &operations[1], &state, &default_read, Refuse);
        }
    }

    #[test]
    fn reduce_broadcast_block_trial_commit_matches_replay_integer_ir_cuda() {
        use BlockTrialDecision::{Accept, NewBlockRequired, Refuse};
        let mut candidate = block_trial_cuda_fuser();
        let mut replay = candidate.clone();
        let operations = integer_block_trial_operations();
        let decisions = [Accept, Accept, Accept, NewBlockRequired, Accept, Refuse];
        let block_lengths = [vec![1], vec![2], vec![3], vec![3, 1], vec![3, 2], vec![3, 2]];
        for (index, operation) in operations.iter().enumerate() {
            assert_block_trial(
                candidate.blocks.last().unwrap(),
                operation,
                &candidate.state,
                &candidate.fuser_default,
                decisions[index],
            );
            candidate.fuse(operation);
            fuse_with_block_replay(&mut replay, operation);
            assert_broadcast_fusers_equal(&candidate, &replay);
            assert_eq!(candidate.len(), (index + 1).min(5));
            assert_eq!(candidate.properties().ready, index > 0);
            assert_eq!(
                candidate.blocks.iter().map(|block| block.ops.len()).collect::<Vec<_>>(),
                block_lengths[index],
            );
        }
        assert_eq!(candidate.status(), FuserStatus::Closed);
        let before = candidate.clone();
        candidate.fuse(&operations[0]);
        fuse_with_block_replay(&mut replay, &operations[0]);
        assert_broadcast_fusers_equal(&candidate, &before);
        assert_broadcast_fusers_equal(&candidate, &replay);
    }

    #[test]
    fn reduce_broadcast_block_trial_consistency_failure_preserves_plan_cuda() {
        use BlockTrialDecision::{Accept, NewBlockRequired};
        let operations = integer_block_trial_operations();
        let mut initial = block_trial_cuda_fuser();
        for operation in &operations[..3] {
            initial.fuse(operation);
        }
        // Use exactly the existing chosen plan's binding budget. Both proposed operations add
        // a distinct external input, so their block trials fit but their full traces do not.
        let analyzer = FullFuserAnalyzer::new(&initial.blocks);
        let mut full = ReduceBroadcastedFullFuser::new(initial.max_bindings, analyzer);
        for block in &initial.blocks {
            full.register(block);
        }
        initial.max_bindings = full.fuser.fuser.fuser.estimate_bindings();
        assert!(initial.properties().ready);
        assert!(initial.is_consistent());
        let (_, input) = integer_tensor(3, &[1, 0], TensorStatus::ReadWrite);
        let (_, rhs) = integer_tensor(7, &[1, 0], TensorStatus::ReadWrite);
        let (out, _) = integer_tensor(8, &[1, 0], TensorStatus::ReadWrite);
        let same_block = OperationIr::NumericInt(
            DType::I32,
            burn_ir::NumericOperationIr::Add(BinaryOpIr { lhs: input, rhs, out }),
        );
        for (operation, decision) in [(same_block, Accept), (operations[3].clone(), NewBlockRequired)] {
            let mut candidate = initial.clone();
            let mut replay = initial.clone();
            assert_block_trial(
                candidate.blocks.last().unwrap(),
                &operation,
                &candidate.state,
                &candidate.fuser_default,
                decision,
            );
            let mut failed = candidate.clone();
            failed.fuse_no_check(&operation);
            assert_eq!(failed.len(), initial.len() + 1);
            assert!(failed.properties().ready);
            assert!(!failed.is_consistent(), "the accepted trial must fail full coverage");

            candidate.fuse(&operation);
            fuse_with_block_replay(&mut replay, &operation);
            assert_broadcast_fusers_equal(&candidate, &replay);
            let mut unchanged_plan = initial.clone();
            unchanged_plan.state = ReduceBroadcastedStatus::Closed;
            assert_broadcast_fusers_equal(&candidate, &unchanged_plan);
            candidate.fuse(&operations[0]);
            assert_broadcast_fusers_equal(&candidate, &unchanged_plan);
        }
    }

    #[test]
    fn reduce_broadcast_block_trial_abort_and_closed_are_unchanged_cuda() {
        let initial = block_trial_cuda_fuser();
        let operations = integer_block_trial_operations();
        let mut candidate = initial.clone();
        let mut replay = initial.clone();
        candidate.fuse(&operations[1]);
        fuse_with_block_replay(&mut replay, &operations[1]);
        assert_broadcast_fusers_equal(&candidate, &replay);
        let mut closed = initial.clone();
        closed.state = ReduceBroadcastedStatus::Closed;
        assert_broadcast_fusers_equal(&candidate, &closed);
        candidate.fuse(&operations[0]);
        assert_broadcast_fusers_equal(&candidate, &closed);

        let mut candidate = initial.clone();
        let mut replay = initial;
        let (_, input) = integer_tensor(0, &[1, 2], TensorStatus::ReadWrite);
        let (out, _) = integer_tensor(9, &[0, 2], TensorStatus::ReadWrite);
        let non_last_reduce = OperationIr::NumericInt(
            DType::I32,
            burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input, out, axis: 0, accumulator_len: 1,
            }),
        );
        for operation in [&operations[0], &non_last_reduce] {
            candidate.fuse(operation);
            fuse_with_block_replay(&mut replay, operation);
            assert_broadcast_fusers_equal(&candidate, &replay);
        }
        assert!(matches!(candidate.state, ReduceBroadcastedStatus::Abort));
        assert_eq!(candidate.len(), 2);
        assert!(!candidate.properties().ready);
        let aborted = candidate.clone();
        candidate.fuse(&operations[2]);
        fuse_with_block_replay(&mut replay, &operations[2]);
        assert_broadcast_fusers_equal(&candidate, &aborted);
        assert_broadcast_fusers_equal(&candidate, &replay);
    }

    fn integer_block_trial_operations() -> [OperationIr; 6] {
        let (a_out, a) = integer_tensor(0, &[1, 2], TensorStatus::ReadWrite);
        let (sum_out, sum) = integer_tensor(1, &[1, 0], TensorStatus::ReadWrite);
        let (_, existing_sum) = integer_tensor(2, &[1, 0], TensorStatus::ReadWrite);
        let (added_out, added) = integer_tensor(3, &[1, 0], TensorStatus::ReadWrite);
        let (_, existing_full) = integer_tensor(4, &[1, 2], TensorStatus::ReadWrite);
        let (broadcast_out, broadcast) = integer_tensor(5, &[1, 2], TensorStatus::ReadWrite);
        let (last_out, last) = integer_tensor(6, &[1, 0], TensorStatus::ReadWrite);
        [
            OperationIr::BaseInt(BaseOperationIr::Ones(CreationOpIr { out: a_out })),
            OperationIr::NumericInt(DType::I32, burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: a, out: sum_out, axis: 1, accumulator_len: 1,
            })),
            OperationIr::NumericInt(DType::I32, burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: sum, rhs: existing_sum, out: added_out,
            })),
            OperationIr::NumericInt(DType::I32, burn_ir::NumericOperationIr::Add(BinaryOpIr {
                lhs: added, rhs: existing_full, out: broadcast_out,
            })),
            OperationIr::NumericInt(DType::I32, burn_ir::NumericOperationIr::SumDim(ReduceDimOpIr {
                input: broadcast, out: last_out, axis: 1, accumulator_len: 1,
            })),
            OperationIr::Custom(burn_ir::CustomOpIr::new(
                "unsupported_by_reduce_broadcast_block_trial", &[last], &[],
            )),
        ]
    }

    fn integer_tensor(id: u64, shape: &[usize], status: TensorStatus) -> (TensorIr, TensorIr) {
        let (mut out, mut input) = tensor(id, shape, status);
        out.dtype = DType::I32;
        input.dtype = DType::I32;
        (out, input)
    }

    fn assert_block_trial(
        block: &ReduceBlockFuser,
        operation: &OperationIr,
        state: &ReduceBroadcastedStatus,
        default: &ReduceFuser,
        expected: BlockTrialDecision,
    ) {
        let before = block.clone();
        let default_before = default.clone();
        assert_eq!(analyze_with_block_replay(block, operation, state, default), expected);
        let analysis = block.analyze(operation, state, default);
        let (decision, trial) = match analysis {
            ReduceBlockFusionAnalysis::Accept(trial) => (BlockTrialDecision::Accept, Some(trial)),
            ReduceBlockFusionAnalysis::Refuse => (BlockTrialDecision::Refuse, None),
            ReduceBlockFusionAnalysis::NewBlockRequired(trial) => {
                (BlockTrialDecision::NewBlockRequired, Some(trial))
            }
        };
        assert_eq!(decision, expected);
        assert_blocks_equal(block, &before);
        assert_reduce_fusers_equal(default, &default_before);
        if let Some(trial) = trial {
            let mut replay = match decision {
                BlockTrialDecision::Accept => block.fuser.clone(),
                BlockTrialDecision::NewBlockRequired => default.clone(),
                BlockTrialDecision::Refuse => unreachable!(),
            };
            replay.fuse(operation);
            assert_reduce_fusers_equal(&trial, &replay);
        }
    }

    fn assert_broadcast_fusers_equal(actual: &ReduceBroadcastedFuser, expected: &ReduceBroadcastedFuser) {
        assert_eq!(actual.status(), expected.status());
        assert_eq!(actual.num_ops, expected.num_ops);
        assert_eq!(actual.max_bindings, expected.max_bindings);
        assert_eq!(format!("{:?}", actual.state), format!("{:?}", expected.state));
        let actual_properties = actual.properties();
        let expected_properties = expected.properties();
        assert_eq!(
            (actual_properties.ready, actual_properties.score),
            (expected_properties.ready, expected_properties.score),
        );
        assert_reduce_fusers_equal(&actual.fuser_default, &expected.fuser_default);
        assert_eq!(actual.blocks.len(), expected.blocks.len());
        for (actual, expected) in actual.blocks.iter().zip(&expected.blocks) {
            assert_blocks_equal(actual, expected);
        }
        if actual_properties.ready {
            let actual = actual.clone().finish();
            let expected = expected.clone().finish();
            assert_eq!(actual.name(), expected.name());
            assert_eq!(actual.num_ops_fused(), expected.num_ops_fused());
            // Compare the entire chosen plan: full and fallback operation IR, reduction layout,
            // bindings, resource metadata and operation ordering. Only map entry order is ignored.
            assert_eq!(
                canonical_state(actual.to_state().decode()),
                canonical_state(expected.to_state().decode()),
            );
        }
    }

    fn assert_blocks_equal(actual: &ReduceBlockFuser, expected: &ReduceBlockFuser) {
        assert_eq!(actual.ops, expected.ops);
        match (&actual.kind, &expected.kind) {
            (ReduceBlockKind::Elemwise, ReduceBlockKind::Elemwise) => {}
            (
                ReduceBlockKind::Reduce { ops_index: actual_index, reduce: actual_reduce },
                ReduceBlockKind::Reduce { ops_index: expected_index, reduce: expected_reduce },
            ) => {
                assert_eq!(actual_index, expected_index);
                assert_eq!(serialized_ir(actual_reduce), serialized_ir(expected_reduce));
            }
            _ => panic!("block kind changed"),
        }
        let actual_properties = actual.properties();
        let expected_properties = expected.properties();
        assert_eq!(
            (actual_properties.ready, actual_properties.score),
            (expected_properties.ready, expected_properties.score),
        );
        assert_reduce_fusers_equal(&actual.fuser, &expected.fuser);
    }

    fn assert_reduce_fusers_equal(actual: &ReduceFuser, expected: &ReduceFuser) {
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.status(), expected.status());
        assert_eq!(actual.device, expected.device);
        assert_eq!(actual.fuser.current_output_shape, expected.fuser.current_output_shape);
        assert_eq!(actual.fuser.num_views, expected.fuser.num_views);
        assert_eq!(actual.fuser.max_bindings, expected.fuser.max_bindings);
        assert_eq!(
            actual.fuser.fuser.fuser.estimate_bindings(),
            expected.fuser.fuser.fuser.estimate_bindings(),
        );
        assert_eq!(serialized_ir(&actual.reduce), serialized_ir(&expected.reduce));
        let actual_properties = actual.properties();
        let expected_properties = expected.properties();
        assert_eq!(
            (actual_properties.ready, actual_properties.score),
            (expected_properties.ready, expected_properties.score),
        );
        assert_eq!(
            serialized_ir(&actual.fuser.clone().finish()),
            serialized_ir(&expected.fuser.clone().finish()),
        );
        assert_eq!(actual.fuser_read_fallback.status(), expected.fuser_read_fallback.status());
        assert_eq!(actual.fuser_read_fallback.len(), expected.fuser_read_fallback.len());
        assert_eq!(
            serialized_ir(&actual.fuser_read_fallback.clone().finish()),
            serialized_ir(&expected.fuser_read_fallback.clone().finish()),
        );
        if actual.reduce.is_some() {
            // The typed reduction state includes both fallback traces, including the private
            // write fallback, plus its input/output/accumulator layout and operation counts.
            assert_eq!(
                canonical_state(actual.clone().finish().to_state().decode()),
                canonical_state(expected.clone().finish().to_state().decode()),
            );
        }
    }

    fn serialized_ir(value: &impl serde::Serialize) -> ciborium::value::Value {
        let mut bytes = Vec::new();
        ciborium::into_writer(value, &mut bytes).unwrap();
        canonical_state(ciborium::from_reader(bytes.as_slice()).unwrap())
    }

    /// The prior analyze/discard/replay algorithm is retained only as a test oracle.
    fn analyze_with_block_replay(
        block: &ReduceBlockFuser,
        operation: &OperationIr,
        state: &ReduceBroadcastedStatus,
        default: &ReduceFuser,
    ) -> BlockTrialDecision {
        let mut trial = block.fuser.clone();
        let before = trial.len();
        trial.fuse(operation);
        if trial.len() > before {
            return BlockTrialDecision::Accept;
        }
        if block.fuser.reduce.is_none() {
            return BlockTrialDecision::Refuse;
        }
        if block.fuser.fuser.num_views > 0
            && block.fuser.fuser.fuser.fuser.num_multi_block_local_inputs() > 0
        {
            return BlockTrialDecision::Refuse;
        }
        let mut trial = default.clone();
        let before = trial.len();
        trial.fuse(operation);
        if trial.len() > before {
            return match (trial.reduce_info(), state) {
                (
                    ReduceFuserInfo::FusedReduce { shape_input_id, axis },
                    ReduceBroadcastedStatus::Init { shape_id, axis: axis_init },
                ) if shape_id == &shape_input_id && axis_init == &axis => {
                    BlockTrialDecision::NewBlockRequired
                }
                (
                    ReduceFuserInfo::FusedElemwise { shape_id },
                    ReduceBroadcastedStatus::Init { shape_id: shape_init, .. },
                ) if &shape_id == shape_init => BlockTrialDecision::NewBlockRequired,
                _ => BlockTrialDecision::Refuse,
            };
        }
        BlockTrialDecision::Refuse
    }

    fn fuse_with_block_replay(fuser: &mut ReduceBroadcastedFuser, operation: &OperationIr) {
        if matches!(fuser.state, ReduceBroadcastedStatus::Closed | ReduceBroadcastedStatus::Abort) {
            return;
        }
        let mut next = fuser.clone();
        fuse_no_check_with_block_replay(&mut next, operation);
        if next.properties().ready && !next.is_consistent() {
            fuser.state = ReduceBroadcastedStatus::Closed;
        } else {
            *fuser = next;
        }
    }

    fn fuse_no_check_with_block_replay(fuser: &mut ReduceBroadcastedFuser, operation: &OperationIr) {
        let block = fuser.blocks.last_mut().unwrap();
        let info = match analyze_with_block_replay(block, operation, &fuser.state, &fuser.fuser_default) {
            BlockTrialDecision::Accept => {
                replay_block_fuse(block, operation);
                fuser.num_ops += 1;
                block.fuser.reduce_info()
            }
            BlockTrialDecision::Refuse => {
                fuser.state = ReduceBroadcastedStatus::Closed;
                return;
            }
            BlockTrialDecision::NewBlockRequired => {
                let info = block.fuser.reduce_info();
                let mut block = ReduceBlockFuser::new(fuser.fuser_default.clone());
                replay_block_fuse(&mut block, operation);
                fuser.num_ops += 1;
                fuser.blocks.push(block);
                info
            }
        };
        if let ReduceFuserInfo::FusedReduce { shape_input_id, axis } = info {
            fuser.state = if axis != shape_input_id.len() - 1 {
                ReduceBroadcastedStatus::Abort
            } else {
                ReduceBroadcastedStatus::Init { shape_id: shape_input_id, axis }
            };
        }
    }

    fn replay_block_fuse(block: &mut ReduceBlockFuser, operation: &OperationIr) {
        block.fuser.fuse(operation);
        block.ops.push(operation.clone());
        if let (Some(reduce), ReduceBlockKind::Elemwise) = (&block.fuser.reduce, &block.kind) {
            block.kind = ReduceBlockKind::Reduce {
                ops_index: block.ops.len() - 1,
                reduce: Box::new(reduce.clone()),
            };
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
