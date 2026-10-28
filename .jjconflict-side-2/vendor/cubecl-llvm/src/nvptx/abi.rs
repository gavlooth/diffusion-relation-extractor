//! PTX kernel arguments.

use crate::{
    nvptx::builtins::NvptxSpecialRegisters,
    prelude::*,
    shared::{
        builtins::InsertGpuBuiltinsPass,
        metadata::{CtxGridConstants, rebuild_func_type},
    },
};
use cubecl_opt::passes::alloc_shared_memory::AllocateSharedMemoryBlockPass;

const GLOBAL_ADDRESS_SPACE: u32 = 1;

/// CUDA 12.1+ kernel parameter space on Volta and newer devices.
pub const MAX_KERNEL_PARAMETER_BYTES: usize = 0x7ffc;

/// Whether the by-value metadata ABI fits the kernel's parameter space.
///
/// NVPTX lowers each distinct buffer binding to an eight-byte pointer. The
/// optional dynamic-metadata pointer precedes the static metadata, whose ABI
/// alignment is also eight bytes. `static_metadata_bytes` is the already-padded
/// info prefix, not the shape/stride tail stored in device memory. The host
/// launch path uses this same decision before choosing its argument layout.
pub fn grid_constants_fit(
    buffer_count: usize,
    static_metadata_bytes: usize,
    has_dynamic_metadata: bool,
) -> bool {
    buffer_count
        .saturating_add(usize::from(has_dynamic_metadata))
        .saturating_mul(size_of::<u64>())
        .saturating_add(static_metadata_bytes)
        <= MAX_KERNEL_PARAMETER_BYTES
}

#[derive(Debug, Default)]
pub struct PtxKernelParams;

impl EntryArgLayout for PtxKernelParams {
    fn present_args(
        &self,
        ctx: &mut Context,
        func: FuncOp,
        buffers: &[(usize, usize, Value)],
        shared: SharedDeclarations,
    ) {
        debug_assert!(
            shared.is_empty(),
            "shared memory should have been lowered to the shared block by \
             AllocateSharedMemoryBlockPass"
        );

        // Kernel arguments must follow buffer binding order.
        debug_assert!(
            buffers
                .iter()
                .enumerate()
                .all(|(n, (_, buffer_pos, _))| n == *buffer_pos),
            "buffer arguments are not in binding order: {:?}",
            buffers.iter().map(|(i, p, _)| (*i, *p)).collect::<Vec<_>>()
        );

        let global_ptr = LlvmPointerType::get(ctx, GLOBAL_ADDRESS_SPACE).into();
        let entry = func.get_entry_block(ctx);
        for (arg_idx, _, _) in buffers {
            let arg = entry.deref(ctx).get_argument(*arg_idx);
            arg.set_type(ctx, global_ptr);
        }
        // By-value metadata stays in the generic address space.
        let last = entry.deref(ctx).get_num_arguments() - 1;
        if !ctx.grid_constants() {
            let info_arg = entry.deref(ctx).get_argument(last);
            info_arg.set_type(ctx, global_ptr);
        } else if last > buffers.len() {
            let dyn_meta_arg = entry.deref(ctx).get_argument(last - 1);
            dyn_meta_arg.set_type(ctx, global_ptr);
        }

        rebuild_func_type(ctx, func);
    }
}

pub struct NvptxLowering {
    /// Device warp width.
    pub plane_dim: u32,
}

impl TargetLowering for NvptxLowering {
    fn prologue(&self, passes: &mut OpPass<FuncOp, Passes>) {
        passes.add_pass(AllocateSharedMemoryBlockPass);
    }

    fn epilogue(&self, passes: &mut OpPass<FuncOp, Passes>) {
        passes.add_pass(InsertGpuBuiltinsPass::new(
            Box::new(NvptxSpecialRegisters),
            self.plane_dim,
        ));
    }

    fn arg_layout(&self) -> Box<dyn EntryArgLayout> {
        Box::new(PtxKernelParams)
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_KERNEL_PARAMETER_BYTES, grid_constants_fit};

    #[test]
    fn grid_constant_parameter_space_below_at_and_above_limit() {
        let pointer_bytes = 2 * size_of::<u64>();
        let exact_metadata = MAX_KERNEL_PARAMETER_BYTES - pointer_bytes;
        assert!(grid_constants_fit(1, exact_metadata - 1, true));
        assert!(grid_constants_fit(1, exact_metadata, true));
        assert!(!grid_constants_fit(1, exact_metadata + 1, true));
        assert!(grid_constants_fit(1, exact_metadata + 1, false));
        assert!(!grid_constants_fit(usize::MAX, 8, true));
    }

    #[test]
    fn captured_large_elemwise_metadata_requires_device_buffer() {
        // 1,685 distinct buffers, one dynamic-metadata pointer, and the exact
        // padded static prefix from elemwise_fuse_74b0ba41: 0xb858 bytes.
        assert_eq!((1685 + 1) * 8 + 33704, 0xb858);
        assert!(!grid_constants_fit(1685, 33704, true));
        assert!((1685 + 1) * 8 <= MAX_KERNEL_PARAMETER_BYTES);
    }
}
