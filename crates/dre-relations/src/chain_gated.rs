//! Keep the range-safe grouped matrix product, then apply gates and reduce its
//! partials without making a second full group-by-state tensor.
use burn::backend::{
    Backend, TensorMetadata, backend_extension,
    fusion::custom::TensorSpec,
    ops::FloatTensorOps,
    tensor::FloatTensor,
    wgpu::{CubeBackend, CubeTensor},
};
use burn::cubecl::frontend::Tensor as View;
use burn::cubecl::prelude::*;
use burn::prelude::{Shape, Tensor};
use burn::tensor::DType;

use crate::chain_log_product::LogProductRight;
use crate::cube_address::circuit_address_type;

/// Elements of the [G, rows, S] partial product one call may form (256 MiB in FP32).
pub(crate) const GATED_ELEMENTS: usize = 1 << 26;

#[derive(Debug, Clone)]
pub(crate) struct GroupedTransition {
    forward: LogProductRight,
    transpose: LogProductRight,
    groups: usize,
    width: usize,
}

impl GroupedTransition {
    pub fn new(log_weights: Tensor<2>, groups: usize) -> Self {
        let states = log_weights.dims()[0];
        let width = states / groups;
        let forward = LogProductRight::new(log_weights.clone().reshape([groups, width, states]));
        let transpose =
            LogProductRight::new(log_weights.swap_dims(0, 1).reshape([groups, width, states]));
        Self {
            forward,
            transpose,
            groups,
            width,
        }
    }

    fn partials(&self, message: Tensor<2>, transposed: bool) -> Tensor<3> {
        let [rows, _] = message.dims();
        let grouped = message
            .reshape([rows, self.groups, self.width])
            .swap_dims(0, 1);
        let operand = if transposed {
            &self.transpose
        } else {
            &self.forward
        };
        operand.product(grouped)
    }

    pub fn product(&self, message: Tensor<2>, gates: Tensor<3>, transposed: bool) -> Tensor<2> {
        let [rows, states] = message.dims();
        if rows == 0 {
            return message;
        }
        let per = (GATED_ELEMENTS / (self.groups * states).max(1)).max(1);
        let one = |message, gates: Tensor<3>| {
            let partials = self.partials(message, transposed);
            Tensor::from_dispatch(<burn::backend::Dispatch as GatedSweepOps>::gated_message(
                partials.into_dispatch(),
                gates.into_dispatch(),
                transposed,
            ))
        };
        if rows <= per {
            return one(message, gates);
        }
        Tensor::cat(
            message
                .split(per, 0)
                .into_iter()
                .zip(gates.split(per, 0))
                .map(|(message, gates)| one(message, gates))
                .collect(),
            0,
        )
    }

    /// The transposed message and direct posterior gate masses, in source-by-destination order.
    pub fn transposed_with_gate_masses(
        &self,
        message: Tensor<2>,
        gates: Tensor<3>,
        source: Tensor<2>,
    ) -> (Tensor<2>, Tensor<3>) {
        let [rows, states] = message.dims();
        if rows == 0 {
            return (message, gates);
        }
        let per = (GATED_ELEMENTS / (self.groups * states).max(1)).max(1);
        let one = |message, gates: Tensor<3>, source: Tensor<2>| {
            let partials = self.partials(message, true);
            let (moved, masses) = <burn::backend::Dispatch as GatedSweepOps>::gated_adjoint(
                partials.into_dispatch(),
                gates.into_dispatch(),
                source.into_dispatch(),
            );
            (Tensor::from_dispatch(moved), Tensor::from_dispatch(masses))
        };
        if rows <= per {
            return one(message, gates, source);
        }
        let (messages, masses): (Vec<_>, Vec<_>) = message
            .split(per, 0)
            .into_iter()
            .zip(gates.split(per, 0))
            .zip(source.split(per, 0))
            .map(|((message, gates), source)| one(message, gates, source))
            .unzip();
        (Tensor::cat(messages, 0), Tensor::cat(masses, 0))
    }
}

/// log n per row and source state, from the original gates and W's row-by-group masses.
pub(crate) fn normalisers(gates: Tensor<3>, row_groups: Tensor<3>) -> Tensor<2> {
    Tensor::from_dispatch(
        <burn::backend::Dispatch as GatedSweepOps>::gate_normalisers(
            gates.into_dispatch(),
            row_groups.into_dispatch(),
        ),
    )
}

/// Subtract the block prior contribution from the direct posterior gate masses.
pub(crate) fn gate_derivative(
    gates: Tensor<3>,
    row_groups: Tensor<3>,
    normaliser: Tensor<2>,
    source: Tensor<2>,
    moved: Tensor<2>,
    direct: Tensor<3>,
) -> Tensor<3> {
    Tensor::from_dispatch(<burn::backend::Dispatch as GatedSweepOps>::gate_derivative(
        gates.into_dispatch(),
        row_groups.into_dispatch(),
        normaliser.into_dispatch(),
        source.into_dispatch(),
        moved.into_dispatch(),
        direct.into_dispatch(),
    ))
}

fn message_meta(partials: &TensorSpec, _gates: &TensorSpec, _transposed: &bool) -> TensorSpec {
    TensorSpec::new(
        Shape::new([partials.shape[1], partials.shape[2]]),
        partials.dtype,
    )
}
fn adjoint_meta(
    partials: &TensorSpec,
    gates: &TensorSpec,
    _source: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    (message_meta(partials, gates, &true), gates.clone())
}
fn normaliser_meta(gates: &TensorSpec, row_groups: &TensorSpec) -> TensorSpec {
    TensorSpec::new(
        Shape::new([gates.shape[0], row_groups.shape[1]]),
        gates.dtype,
    )
}
fn derivative_meta(
    _gates: &TensorSpec,
    _row_groups: &TensorSpec,
    _normaliser: &TensorSpec,
    _source: &TensorSpec,
    _moved: &TensorSpec,
    direct: &TensorSpec,
) -> TensorSpec {
    direct.clone()
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Fusion)]
trait GatedSweepOps: Backend {
    #[fusion(meta = message_meta)]
    fn gated_message(
        partials: FloatTensor<Self>,
        gates: FloatTensor<Self>,
        transposed: bool,
    ) -> FloatTensor<Self>;
    #[fusion(meta = adjoint_meta)]
    fn gated_adjoint(
        partials: FloatTensor<Self>,
        gates: FloatTensor<Self>,
        source: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = normaliser_meta)]
    fn gate_normalisers(
        gates: FloatTensor<Self>,
        row_groups: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(meta = derivative_meta)]
    fn gate_derivative(
        gates: FloatTensor<Self>,
        row_groups: FloatTensor<Self>,
        normaliser: FloatTensor<Self>,
        source: FloatTensor<Self>,
        moved: FloatTensor<Self>,
        direct: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

#[cube]
fn index2(tensor: &View<f32>, row: usize, column: usize) -> usize {
    row * tensor.stride(0) + column * tensor.stride(1)
}

#[cube]
fn index3(tensor: &View<f32>, a: usize, b: usize, c: usize) -> usize {
    index2(tensor, a, b) + c * tensor.stride(2)
}

#[cube]
fn contribution(
    partials: &View<f32>,
    gates: &View<f32>,
    row: usize,
    state: usize,
    input: usize,
    output: usize,
    #[comptime] transposed: bool,
) -> f32 {
    let gate = if comptime!(transposed) {
        gates[index3(gates, row, output, input)]
    } else {
        gates[index3(gates, row, input, output)]
    };
    partials[index3(partials, input, row, state)] + gate
}

#[cube(launch, address_type = "dynamic")]
fn reduce_gated_kernel(
    partials: &View<f32>,
    gates: &View<f32>,
    moved: &mut View<f32>,
    source: ComptimeOption<&View<f32>>,
    direct: ComptimeOption<&mut View<f32>>,
    #[comptime] transposed: bool,
    #[comptime] record: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let (groups, rows, states) = (partials.shape(0), partials.shape(1), partials.shape(2));
    let width = states / groups;
    let messages = rows * states;
    let mut entries = 0usize;
    if comptime!(record) {
        entries = rows * groups * groups;
    }
    if idx >= messages + entries {
        terminate!();
    }
    if idx < messages {
        let row = idx / states;
        let state = idx % states;
        let group = state / width;
        let missing = f32::cast_from(f32::NEG_INFINITY);
        let mut top = missing;
        for input in 0..groups {
            top = f32::max(
                top,
                contribution(partials, gates, row, state, input, group, transposed),
            );
        }
        let mut value = top;
        if top != missing {
            let mut sum = 0.0f32;
            for input in 0..groups {
                sum += (contribution(partials, gates, row, state, input, group, transposed) - top)
                    .exp();
            }
            value = sum.ln() + top;
        }
        let dst_moved = row * moved.stride(0) + state * moved.stride(1);
        moved[dst_moved] = value;
    } else {
        // Source groups vary fastest in the launch so lanes read neighboring states in a partial.
        #[comptime]
        if let ComptimeOption::Some(source) = source {
            #[comptime]
            if let ComptimeOption::Some(direct) = direct {
                let edge = idx - messages;
                let row = edge / (groups * groups);
                let from = edge % groups;
                let to = edge / groups % groups;
                let mut sum = 0.0f32;
                for offset in 0..width {
                    let state = from * width + offset;
                    let by_group = contribution(partials, gates, row, state, to, from, true);
                    sum += (by_group + source[index2(source, row, state)]).exp();
                }
                let dst_direct = row * direct.stride(0) + from * direct.stride(1) + to * direct.stride(2);
                direct[dst_direct] = sum;
            }
        }
    }
}

#[cube(launch, address_type = "dynamic")]
fn gate_normaliser_kernel(gates: &View<f32>, row_groups: &View<f32>, output: &mut View<f32>) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, states, groups) = (output.shape(0), output.shape(1), gates.shape(1));
    if idx >= rows * states {
        terminate!();
    }
    let row = idx / states;
    let state = idx % states;
    let group = state / (states / groups);
    let missing = f32::cast_from(f32::NEG_INFINITY);
    let mut top = missing;
    for to in 0..groups {
        let term =
            gates[index3(gates, row, group, to)] + row_groups[index3(row_groups, 0usize, state, to)];
        top = f32::max(top, term);
    }
    let mut value = top;
    if top != missing {
        let mut sum = 0.0f32;
        for to in 0..groups {
            let term =
                gates[index3(gates, row, group, to)] + row_groups[index3(row_groups, 0usize, state, to)];
            sum += (term - top).exp();
        }
        value = sum.ln() + top;
    }
    let dst_out = row * output.stride(0) + state * output.stride(1);
    output[dst_out] = value;
}

#[cube(launch, address_type = "dynamic")]
fn gate_derivative_kernel(
    gates: &View<f32>,
    row_groups: &View<f32>,
    normaliser: &View<f32>,
    source: &View<f32>,
    moved: &View<f32>,
    direct: &View<f32>,
    output: &mut View<f32>,
) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, groups, states) = (output.shape(0), output.shape(1), source.shape(1));
    if idx >= rows * groups * groups {
        terminate!();
    }
    let row = idx / (groups * groups);
    let from = idx / groups % groups;
    let to = idx % groups;
    let width = states / groups;
    let gate = gates[index3(gates, row, from, to)];
    let mut indirect = 0.0f32;
    for offset in 0..width {
        let state = from * width + offset;
        let n = normaliser[index2(normaliser, row, state)];
        if n != f32::cast_from(f32::NEG_INFINITY) {
            let prior = (gate + row_groups[index3(row_groups, 0usize, state, to)]) - n;
            let mass = source[index2(source, row, state)] + moved[index2(moved, row, state)];
            indirect += (mass + prior).exp();
        }
    }
    let dst_out = row * output.stride(0) + from * output.stride(1) + to * output.stride(2);
    output[dst_out] = direct[index3(direct, row, from, to)] - indirect;
}

fn grid(tensor: &CubeTensor, count: usize) -> CubeCount {
    let groups = count.div_ceil(256);
    let (max_x, max_y, _) = tensor.client.properties().hardware.max_cube_count;
    let y = groups.div_ceil(max_x as usize);
    let x = groups.div_ceil(y);
    assert!(y <= max_y as usize);
    CubeCount::Static(x as u32, y as u32, 1)
}

fn reduce_cube(
    partials: CubeTensor,
    gates: CubeTensor,
    transposed: bool,
    source: Option<CubeTensor>,
) -> (CubeTensor, Option<CubeTensor>) {
    let [_, rows, states] = partials.shape().dims();
    let moved = CubeBackend::float_empty(
        Shape::new([rows, states]),
        &partials.device,
        DType::F32.into(),
    );
    let direct = source
        .as_ref()
        .map(|_| CubeBackend::float_empty(gates.shape(), &gates.device, DType::F32.into()));
    let mut address = circuit_address_type([&partials, &gates, &moved]);
    if let Some((source, direct)) = source.as_ref().zip(direct.as_ref()) {
        address = address.max(circuit_address_type([source, direct]));
    }
    let count = moved.shape().num_elements()
        + direct
            .as_ref()
            .map_or(0, |value| value.shape().num_elements());
    let address = address.max(AddressType::from_len(count));
    if count > 0 {
        reduce_gated_kernel::launch(
            &partials.client,
            grid(&partials, count),
            CubeDim::new_1d(256),
            address,
            partials.clone().into_tensor_arg(),
            gates.into_tensor_arg(),
            moved.clone().into_tensor_arg(),
            source
                .as_ref()
                .map(|value| value.clone().into_tensor_arg())
                .into(),
            direct
                .as_ref()
                .map(|value| value.clone().into_tensor_arg())
                .into(),
            transposed,
            source.is_some(),
        );
    }
    (moved, direct)
}

impl GatedSweepOps for CubeBackend {
    fn gated_message(partials: CubeTensor, gates: CubeTensor, transposed: bool) -> CubeTensor {
        reduce_cube(partials, gates, transposed, None).0
    }

    fn gated_adjoint(
        partials: CubeTensor,
        gates: CubeTensor,
        source: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let (moved, direct) = reduce_cube(partials, gates, true, Some(source));
        (
            moved,
            direct.expect("recorded gated transfer emits its direct gate masses"),
        )
    }

    fn gate_normalisers(gates: CubeTensor, row_groups: CubeTensor) -> CubeTensor {
        let rows = gates.shape()[0];
        let states = row_groups.shape()[1];
        let output =
            Self::float_empty(Shape::new([rows, states]), &gates.device, DType::F32.into());
        if rows * states > 0 {
            gate_normaliser_kernel::launch(
                &gates.client,
                grid(&gates, rows * states),
                CubeDim::new_1d(256),
                circuit_address_type([&gates, &row_groups, &output]),
                gates.clone().into_tensor_arg(),
                row_groups.into_tensor_arg(),
                output.clone().into_tensor_arg(),
            );
        }
        output
    }

    fn gate_derivative(
        gates: CubeTensor,
        row_groups: CubeTensor,
        normaliser: CubeTensor,
        source: CubeTensor,
        moved: CubeTensor,
        direct: CubeTensor,
    ) -> CubeTensor {
        let output = Self::float_empty(direct.shape(), &direct.device, DType::F32.into());
        let count = output.shape().num_elements();
        if count > 0 {
            gate_derivative_kernel::launch(
                &gates.client,
                grid(&gates, count),
                CubeDim::new_1d(256),
                circuit_address_type([
                    &gates,
                    &row_groups,
                    &normaliser,
                    &source,
                    &moved,
                    &direct,
                    &output,
                ]),
                gates.clone().into_tensor_arg(),
                row_groups.into_tensor_arg(),
                normaliser.into_tensor_arg(),
                source.into_tensor_arg(),
                moved.into_tensor_arg(),
                direct.into_tensor_arg(),
                output.clone().into_tensor_arg(),
            );
        }
        output
    }
}

#[cfg(any(test, feature = "cpu-oracle"))]
mod ndarray_impl {
    use super::*;
    use crate::chain_kernels::{finite_shift, log_sum_dim};
    use burn::backend::{NdArray, ndarray::NdArrayTensor};

    fn primitive<const D: usize>(value: Tensor<D>) -> NdArrayTensor {
        value
            .try_into_primitive::<NdArray>()
            .expect("plain NdArray gated sweep")
    }

    fn contributions(partials: NdArrayTensor, gates: NdArrayTensor, transposed: bool) -> Tensor<4> {
        let partials = Tensor::<3>::from_primitive::<NdArray>(partials);
        let gates = Tensor::<3>::from_primitive::<NdArray>(gates);
        let [groups, rows, states] = partials.dims();
        let width = states / groups;
        let gates = if transposed {
            gates.swap_dims(1, 2)
        } else {
            gates
        };
        partials.reshape([groups, rows, groups, width])
            + gates.swap_dims(0, 1).reshape([groups, rows, groups, 1])
    }

    fn gate_row_masses(gates: Tensor<3>, row_groups: Tensor<3>) -> Tensor<3> {
        let [rows, groups, _] = gates.dims();
        let states = row_groups.dims()[1];
        gates
            .unsqueeze_dim::<4>(2)
            .expand([rows, groups, states / groups, groups])
            .reshape([rows, states, groups])
            + row_groups
    }

    impl GatedSweepOps for NdArray {
        fn gated_message(
            partials: NdArrayTensor,
            gates: NdArrayTensor,
            transposed: bool,
        ) -> NdArrayTensor {
            let by_group = contributions(partials, gates, transposed);
            let [groups, rows, _, width] = by_group.dims();
            primitive(log_sum_dim(by_group, 0).reshape([rows, groups * width]))
        }

        fn gated_adjoint(
            partials: NdArrayTensor,
            gates: NdArrayTensor,
            source: NdArrayTensor,
        ) -> (NdArrayTensor, NdArrayTensor) {
            let by_group = contributions(partials, gates, true);
            let [groups, rows, _, width] = by_group.dims();
            let source =
                Tensor::<2>::from_primitive::<NdArray>(source).reshape([1, rows, groups, width]);
            let direct = (by_group.clone() + source)
                .exp()
                .sum_dim(3)
                .reshape([groups, rows, groups])
                .permute([1, 2, 0]);
            (
                primitive(log_sum_dim(by_group, 0).reshape([rows, groups * width])),
                primitive(direct),
            )
        }

        fn gate_normalisers(gates: NdArrayTensor, row_groups: NdArrayTensor) -> NdArrayTensor {
            let gates = Tensor::<3>::from_primitive::<NdArray>(gates);
            let row_groups = Tensor::<3>::from_primitive::<NdArray>(row_groups);
            let [rows, groups, _] = gates.dims();
            let states = row_groups.dims()[1];
            let per = (GATED_ELEMENTS / (groups * states).max(1)).max(1);
            let one = |gates: Tensor<3>| {
                let count = gates.dims()[0];
                log_sum_dim(gate_row_masses(gates, row_groups.clone()), 2).reshape([count, states])
            };
            if rows <= per {
                return primitive(one(gates));
            }
            primitive(Tensor::cat(
                gates.split(per, 0).into_iter().map(one).collect(),
                0,
            ))
        }

        fn gate_derivative(
            gates: NdArrayTensor,
            row_groups: NdArrayTensor,
            normaliser: NdArrayTensor,
            source: NdArrayTensor,
            moved: NdArrayTensor,
            direct: NdArrayTensor,
        ) -> NdArrayTensor {
            let direct = Tensor::<3>::from_primitive::<NdArray>(direct);
            let [rows, groups, _] = direct.dims();
            let normaliser = Tensor::<2>::from_primitive::<NdArray>(normaliser);
            let [_, states] = normaliser.dims();
            let n = normaliser.reshape([rows, states, 1]);
            let gates = Tensor::<3>::from_primitive::<NdArray>(gates);
            let row_groups = Tensor::<3>::from_primitive::<NdArray>(row_groups);
            let prior = (gate_row_masses(gates, row_groups) - finite_shift(n.clone())).mask_fill(
                n.equal_elem(f32::NEG_INFINITY)
                    .expand([rows, states, groups]),
                f32::NEG_INFINITY,
            );
            let source = Tensor::<2>::from_primitive::<NdArray>(source);
            let moved = Tensor::<2>::from_primitive::<NdArray>(moved);
            let indirect = ((source + moved).reshape([rows, states, 1]) + prior)
                .exp()
                .reshape([rows, groups, states / groups, groups])
                .sum_dim(2)
                .reshape([rows, groups, groups]);
            primitive(direct - indirect)
        }
    }
}
