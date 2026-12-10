//! Address width of custom CubeCL kernels.
//!
//! Like Burn's internal address_type! selector, keep addresses unsigned and derive
//! their width from the complete backing buffers. Logical products and strides also
//! matter for broadcast views and metadata, even when storage is small. In
//! particular, an I32 choice/value dtype says nothing about addresses.
use burn::backend::wgpu::CubeTensor;
use burn::cubecl::prelude::*;

pub(crate) fn metadata_address_type(shape: &[usize], strides: &[usize], required: AddressType) -> AddressType {
    let mut address_type = required;
    let mut elements = Some(1usize);
    for &extent in shape {
        address_type = address_type.max(AddressType::from_len(extent));
        elements = elements.and_then(|count| count.checked_mul(extent));
    }
    // Width selection must never wrap its host-side product back into U32.
    address_type = address_type.max(elements.map(AddressType::from_len).unwrap_or(AddressType::U64));
    for &stride in strides { address_type = address_type.max(AddressType::from_len(stride)); }
    address_type
}

pub(crate) fn circuit_address_type<const N: usize>(tensors: [&CubeTensor; N]) -> AddressType {
    let mut address_type = AddressType::U32;
    for tensor in tensors {
        address_type = address_type.max(metadata_address_type(tensor.meta.shape(),
            tensor.meta.strides(), tensor.required_address_type()));
    }
    address_type
}

#[cfg(all(test, target_pointer_width = "64"))]
mod address_tests {
    use super::*;

    #[test]
    fn circuit_address_width_preserves_large_strides_without_tensor_allocation_cpu() {
        // Only host metadata is constructed: the logical tensor has two
        // elements, but its second element is beyond signed-I32 coordinates.
        for stride in [(1usize << 31) + 17, (1usize << 32) + 17] {
            let shape = [2usize, 1, 1];
            let strides = [stride, 1, 1];
            let last = shape.iter().zip(strides).map(|(&size, step)| (size - 1) * step).sum::<usize>();
            assert_eq!(last, stride);
            let required = AddressType::from_len(last + 1);
            let actual = metadata_address_type(&shape, &strides, required);
            assert_eq!(actual, if stride > u32::MAX as usize { AddressType::U64 } else { AddressType::U32 });
            assert_eq!(last as u64, stride as u64);
        }
        // A broadcast can have a large logical product with tiny storage; its
        // dispatch/bounds arithmetic must still not wrap at 2^32.
        assert_eq!(metadata_address_type(&[65536, 65536], &[0, 0], AddressType::U32), AddressType::U64);
        // Even a size-one dimension's metadata must retain its entire stride.
        assert_eq!(metadata_address_type(&[1], &[(1usize << 32) + 17], AddressType::U32), AddressType::U64);
        // Zero storage does not excuse truncating a different raw dimension;
        // nor may an overflowing host product silently select U32.
        assert_eq!(metadata_address_type(&[0, 1usize << 32], &[0, 0], AddressType::U32), AddressType::U64);
        assert_eq!(metadata_address_type(&[usize::MAX, 2], &[0, 0], AddressType::U32), AddressType::U64);
    }
}
