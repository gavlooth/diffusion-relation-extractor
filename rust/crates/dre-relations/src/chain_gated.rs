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
use cubecl::features::Plane as PlaneFeature;

use crate::chain_log_product::{LogProductParts,LogProductRight,repair_entry,threshold};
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

    fn parts(&self, message: Tensor<2>, transposed: bool) -> LogProductParts {
        let [rows, _] = message.dims();
        let grouped = message
            .reshape([rows, self.groups, self.width])
            .swap_dims(0, 1);
        let operand = if transposed {
            &self.transpose
        } else {
            &self.forward
        };
        operand.prepare(grouped)
    }

    pub fn product(&self, message: Tensor<2>, gates: Tensor<3>, transposed: bool) -> Tensor<2> {
        let [rows, states] = message.dims();
        if rows == 0 {
            return message;
        }
        let per = (GATED_ELEMENTS / (self.groups * states).max(1)).max(1);
        let one = |message, gates: Tensor<3>| {
            let LogProductParts {a,b,mass,left,right}=self.parts(message,transposed);
            Tensor::from_dispatch(<burn::backend::Dispatch as GatedSweepOps>::gated_message(
                a.into_dispatch(),b.into_dispatch(),mass.into_dispatch(),left.into_dispatch(),right.into_dispatch(),
                gates.into_dispatch(),transposed,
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

    /// The transposed message and gate adjoint in source-by-destination order.
    pub fn transposed_with_gate_gradient(
        &self,
        message: Tensor<2>,
        shifted: Tensor<3>,
        source: Tensor<2>,
        gates: Tensor<3>,
        row_groups: Tensor<3>,
        normaliser: Tensor<2>,
    ) -> (Tensor<2>, Tensor<3>) {
        let [rows, states] = message.dims();
        if rows == 0 {
            return (message, gates);
        }
        let per = (GATED_ELEMENTS / (self.groups * states).max(1)).max(1);
        let one = |message, shifted: Tensor<3>, source: Tensor<2>, gates: Tensor<3>, normaliser: Tensor<2>| {
            // Both the backward message and the gate gradient read the same
            // group partials. Recover them once for the two consumers.
            let partials = self.parts(message,true).recover();
            let (moved, gradient) = <burn::backend::Dispatch as GatedSweepOps>::gated_adjoint(
                partials.into_dispatch(), shifted.into_dispatch(), source.into_dispatch(),
                gates.into_dispatch(), row_groups.clone().into_dispatch(), normaliser.into_dispatch(),
            );
            (Tensor::from_dispatch(moved), Tensor::from_dispatch(gradient))
        };
        if rows <= per {
            return one(message, shifted, source, gates, normaliser);
        }
        let (messages, gradients): (Vec<_>, Vec<_>) = message.split(per, 0).into_iter()
            .zip(shifted.split(per, 0)).zip(source.split(per, 0))
            .zip(gates.split(per, 0)).zip(normaliser.split(per, 0))
            .map(|((((message, shifted), source), gates), normaliser)| one(message, shifted, source, gates, normaliser))
            .unzip();
        (Tensor::cat(messages, 0), Tensor::cat(gradients, 0))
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

fn message_shape(partials: &TensorSpec) -> TensorSpec {
    TensorSpec::new(
        Shape::new([partials.shape[1], partials.shape[2]]),
        partials.dtype,
    )
}

fn message_meta(_a:&TensorSpec,_b:&TensorSpec,mass:&TensorSpec,_left:&TensorSpec,_right:&TensorSpec,
    _gates:&TensorSpec,_transposed:&bool)->TensorSpec {
    message_shape(mass)
}
fn adjoint_meta(
    partials: &TensorSpec,
    _shifted: &TensorSpec,
    _source: &TensorSpec,
    gates: &TensorSpec,
    _row_groups: &TensorSpec,
    _normaliser: &TensorSpec,
) -> (TensorSpec, TensorSpec) {
    (message_shape(partials), gates.clone())
}
fn normaliser_meta(gates: &TensorSpec, row_groups: &TensorSpec) -> TensorSpec {
    TensorSpec::new(Shape::new([gates.shape[0], row_groups.shape[2]]), gates.dtype)
}

#[backend_extension(Cube, NdArray: cfg(any(test, feature = "cpu-oracle")), Fusion)]
trait GatedSweepOps: Backend {
    #[fusion(meta = message_meta)]
    fn gated_message(a:FloatTensor<Self>,b:FloatTensor<Self>,mass:FloatTensor<Self>,left:FloatTensor<Self>,right:FloatTensor<Self>,
        gates:FloatTensor<Self>,transposed:bool)
        -> FloatTensor<Self>;
    #[fusion(meta = adjoint_meta)]
    fn gated_adjoint(
        partials: FloatTensor<Self>, shifted: FloatTensor<Self>, source: FloatTensor<Self>,
        gates: FloatTensor<Self>, row_groups: FloatTensor<Self>, normaliser: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta = normaliser_meta)]
    fn gate_normalisers(gates: FloatTensor<Self>, row_groups: FloatTensor<Self>) -> FloatTensor<Self>;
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
fn gate_value(gates:&View<f32>,row:usize,input:usize,output:usize,#[comptime] transposed:bool)->f32 {
    if comptime!(transposed) {gates[index3(gates,row,output,input)]}
    else {gates[index3(gates,row,input,output)]}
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
    partials[index3(partials, input, row, state)] + gate_value(gates,row,input,output,transposed)
}

/// Add one log term to a running maximum and shifted sum. Empty terms never
/// subtract their own −∞ maximum. NaNs propagate through the sum.
#[cube]
fn add_log_term(top: f32, sum: f32, term: f32) -> (f32, f32) {
    if term == f32::cast_from(f32::NEG_INFINITY) {
        (top, sum)
    } else if term > top {
        (term, sum * (top - term).exp() + 1.0f32)
    } else {
        (top, sum + (term - top).exp())
    }
}

#[cube(launch, address_type = "dynamic")]
fn reduce_gated_kernel(
    partials: &View<f32>, gates: &View<f32>, moved: &mut View<f32>,
    #[comptime] transposed: bool,
) {
    let idx = ABSOLUTE_POS as usize;
    let (groups, rows, states) = (partials.shape(0), partials.shape(1), partials.shape(2));
    if idx >= rows * states { terminate!(); }
    let row = idx / states;
    let state = idx % states;
    let group = state / (states / groups);
    let mut top = f32::cast_from(f32::NEG_INFINITY);
    let mut sum = 0.0f32;
    for input in 0..groups {
        let term = contribution(partials, gates, row, state, input, group, transposed);
        let (next_top, next_sum) = add_log_term(top, sum, term);
        top = next_top;
        sum = next_sum;
    }
    let dst = row * moved.stride(0) + state * moved.stride(1);
    moved[dst] = sum.ln() + top;
}

/// A pure message has only one consumer. Recover each group term inside its
/// reduction so the [G,rows,S] repaired tensor never goes to global memory.
#[cube(launch,address_type="dynamic")]
fn repair_reduce_gated_kernel(a:&View<f32>,b:&View<f32>,mass:&View<f32>,left:&View<f32>,right:&View<f32>,
    gates:&View<f32>,moved:&mut View<f32>,limit:f32,#[comptime] transposed:bool) {
    let idx=ABSOLUTE_POS as usize;
    let (groups,rows,states)=(mass.shape(0),mass.shape(1),mass.shape(2));
    if idx>=rows*states {terminate!();}
    let row=idx/states;
    let state=idx%states;
    let group=state/(states/groups);
    let mut top=f32::cast_from(f32::NEG_INFINITY);
    let mut sum=0.0f32;
    for input in 0usize..groups {
        let (part,_repaired)=repair_entry(a,b,mass,left,right,input,row,state,limit,0.0f32,false);
        let term=part+gate_value(gates,row,input,group,transposed);
        let (next_top,next_sum)=add_log_term(top,sum,term);
        top=next_top;
        sum=next_sum;
    }
    let dst=row*moved.stride(0)+state*moved.stride(1);
    moved[dst]=sum.ln()+top;
}

/// Each lane reads its source state at stride one. Role banks are interleaved
/// along the gate rows, with a single W bank broadcast to every row when tied.
#[cube(launch, address_type = "dynamic")]
fn gate_normaliser_kernel(gates: &View<f32>, row_groups: &View<f32>, output: &mut View<f32>) {
    let idx = ABSOLUTE_POS as usize;
    let (rows, states, groups) = (output.shape(0), output.shape(1), gates.shape(1));
    if idx >= rows * states { terminate!(); }
    let row = idx / states;
    let state = idx % states;
    let group = state / (states / groups);
    let bank = row % row_groups.shape(0);
    let mut top = f32::cast_from(f32::NEG_INFINITY);
    let mut sum = 0.0f32;
    for to in 0..groups {
        let term = gates[index3(gates, row, group, to)] + row_groups[index3(row_groups, bank, to, state)];
        let (next_top, next_sum) = add_log_term(top, sum, term);
        top = next_top;
        sum = next_sum;
    }
    let dst = row * output.stride(0) + state * output.stride(1);
    output[dst] = sum.ln() + top;
}

/// One hardware plane per (row, source group), with a lane for each source
/// offset. Direct and normalizer terms meet here, without a direct tensor.
#[cube(launch, address_type = "dynamic")]
fn gate_derivative_kernel(
    partials: &View<f32>, shifted: &View<f32>, source: &View<f32>, gates: &View<f32>,
    row_groups: &View<f32>, normaliser: &View<f32>, moved: &View<f32>,
    output: &mut View<f32>, #[comptime] lane_width: usize,
) {
    let owner = CUBE_POS as usize * CUBE_DIM_Y as usize + UNIT_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let (rows, groups, states) = (output.shape(0), output.shape(1), source.shape(1));
    if owner >= rows * groups { terminate!(); }
    let row = owner / groups;
    let from = owner % groups;
    let width = states / groups;
    for to in 0..groups {
        let gate = gates[index3(gates,row,from,to)];
        let shifted_gate = shifted[index3(shifted,row,from,to)];
        let mut direct = 0.0f32;
        let mut indirect = 0.0f32;
        let mut offset = lane;
        while offset < width {
            let state = from * width + offset;
            let source_mass = source[index2(source,row,state)];
            let by_group = partials[index3(partials,to,row,state)] + shifted_gate;
            direct += (by_group + source_mass).exp();
            let n = normaliser[index2(normaliser,row,state)];
            if n != f32::cast_from(f32::NEG_INFINITY) {
                let prior = (gate + row_groups[index3(row_groups,0usize,to,state)]) - n;
                indirect += (source_mass + moved[index2(moved,row,state)] + prior).exp();
            }
            offset += lane_width;
        }
        if comptime!(lane_width > 1) {
            direct = plane_sum(direct);
            indirect = plane_sum(indirect);
        }
        if lane == 0usize {
            let dst = row * output.stride(0) + from * output.stride(1) + to * output.stride(2);
            output[dst] = direct - indirect;
        }
    }
}

fn grid(tensor: &CubeTensor, count: usize, rows_per_cube: u32) -> CubeCount {
    let groups = count.div_ceil(rows_per_cube as usize);
    let (max_x, max_y, _) = tensor.client.properties().hardware.max_cube_count;
    let y = groups.div_ceil(max_x as usize);
    let x = groups.div_ceil(y);
    assert!(y <= max_y as usize);
    CubeCount::Static(x as u32, y as u32, 1)
}

fn reduce_cube(partials: &CubeTensor, gates: CubeTensor, transposed: bool) -> CubeTensor {
    let [_, rows, states] = partials.shape().dims();
    let moved = CubeBackend::float_empty(Shape::new([rows, states]), &partials.device, DType::F32.into());
    let count = rows * states;
    if count > 0 {
        reduce_gated_kernel::launch(
            &partials.client, grid(partials,count,256), CubeDim::new_1d(256),
            circuit_address_type([partials,&gates,&moved]).max(AddressType::from_len(count)),
            partials.clone().into_tensor_arg(), gates.into_tensor_arg(), moved.clone().into_tensor_arg(), transposed,
        );
    }
    moved
}

impl GatedSweepOps for CubeBackend {
    fn gated_message(a:CubeTensor,b:CubeTensor,mass:CubeTensor,left:CubeTensor,right:CubeTensor,
        gates:CubeTensor,transposed:bool)->CubeTensor {
        let [_,rows,states]=mass.shape().dims();
        let moved=Self::float_empty(Shape::new([rows,states]),&a.device,DType::F32.into());
        let count=rows*states;
        if count>0 {
            let limit=threshold(a.shape()[2]);
            repair_reduce_gated_kernel::launch(&a.client,grid(&a,count,256),CubeDim::new_1d(256),
                circuit_address_type([&a,&b,&mass,&left,&right,&gates,&moved]).max(AddressType::from_len(count)),
                a.clone().into_tensor_arg(),b.into_tensor_arg(),mass.into_tensor_arg(),left.into_tensor_arg(),right.into_tensor_arg(),
                gates.into_tensor_arg(),moved.clone().into_tensor_arg(),limit,transposed);
        }
        moved
    }

    fn gated_adjoint(
        partials: CubeTensor, shifted: CubeTensor, source: CubeTensor, gates: CubeTensor,
        row_groups: CubeTensor, normaliser: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let moved = reduce_cube(&partials, shifted.clone(), true);
        let gradient = Self::float_empty(gates.shape(), &gates.device, DType::F32.into());
        let [rows, groups, _] = gates.shape().dims();
        if rows * groups > 0 {
            let properties = partials.client.properties();
            let minimum = properties.hardware.plane_size_min;
            let maximum = properties.hardware.plane_size_max;
            let (lanes, dims) = if properties.features.plane.contains(PlaneFeature::Ops) && minimum == maximum && maximum > 1 {
                (maximum as usize, CubeDim::new_2d(maximum,4))
            } else {
                (1, CubeDim::new_2d(1,32))
            };
            gate_derivative_kernel::launch(
                &partials.client, grid(&partials, rows * groups, dims.y), dims,
                circuit_address_type([&partials,&shifted,&source,&gates,&row_groups,&normaliser,&moved,&gradient]),
                partials.clone().into_tensor_arg(), shifted.into_tensor_arg(), source.into_tensor_arg(),
                gates.into_tensor_arg(), row_groups.into_tensor_arg(), normaliser.into_tensor_arg(),
                moved.clone().into_tensor_arg(), gradient.clone().into_tensor_arg(), lanes,
            );
        }
        (moved,gradient)
    }

    fn gate_normalisers(gates: CubeTensor, row_groups: CubeTensor) -> CubeTensor {
        let rows = gates.shape()[0];
        let states = row_groups.shape()[2];
        let output = Self::float_empty(Shape::new([rows, states]), &gates.device, DType::F32.into());
        if rows * states > 0 {
            gate_normaliser_kernel::launch(
                &gates.client, grid(&gates, rows * states,256), CubeDim::new_1d(256),
                circuit_address_type([&gates, &row_groups, &output]),
                gates.clone().into_tensor_arg(), row_groups.into_tensor_arg(), output.clone().into_tensor_arg(),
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
        let [banks, _, states] = row_groups.dims();
        let row_groups = if banks == 1 { row_groups } else {
            let at = crate::plan::int((0..rows).map(|row| (row % banks) as i32).collect(), [rows], &gates.device());
            row_groups.select(0, at)
        };
        gates.unsqueeze_dim::<4>(2).expand([rows, groups, states / groups, groups])
            .reshape([rows, states, groups]) + row_groups.swap_dims(1,2)
    }

    impl GatedSweepOps for NdArray {
        fn gated_message(a:NdArrayTensor,b:NdArrayTensor,mass:NdArrayTensor,left:NdArrayTensor,right:NdArrayTensor,
            gates:NdArrayTensor,transposed:bool)->NdArrayTensor {
            let [a,b,mass,left,right]=[a,b,mass,left,right].map(Tensor::<3>::from_primitive::<NdArray>);
            let partials=primitive(LogProductParts{a,b,mass,left,right}.recover());
            let by_group = contributions(partials, gates, transposed);
            let [groups, rows, _, width] = by_group.dims();
            primitive(log_sum_dim(by_group, 0).reshape([rows, groups * width]))
        }

        fn gated_adjoint(
            partials: NdArrayTensor, shifted: NdArrayTensor, source: NdArrayTensor, gates: NdArrayTensor,
            row_groups: NdArrayTensor, normaliser: NdArrayTensor,
        ) -> (NdArrayTensor, NdArrayTensor) {
            let by_group = contributions(partials, shifted, true);
            let [groups, rows, _, width] = by_group.dims();
            let states = groups * width;
            let source = Tensor::<2>::from_primitive::<NdArray>(source);
            let direct = (by_group.clone() + source.clone().reshape([1,rows,groups,width])).exp()
                .sum_dim(3).reshape([groups,rows,groups]).permute([1,2,0]);
            let moved = log_sum_dim(by_group,0).reshape([rows,states]);
            let n = Tensor::<2>::from_primitive::<NdArray>(normaliser).reshape([rows,states,1]);
            let gates = Tensor::<3>::from_primitive::<NdArray>(gates);
            let row_groups = Tensor::<3>::from_primitive::<NdArray>(row_groups);
            let prior = (gate_row_masses(gates,row_groups) - finite_shift(n.clone())).mask_fill(
                n.equal_elem(f32::NEG_INFINITY).expand([rows,states,groups]),f32::NEG_INFINITY);
            let indirect = ((source + moved.clone()).reshape([rows,states,1]) + prior).exp()
                .reshape([rows,groups,width,groups]).sum_dim(2).reshape([rows,groups,groups]);
            (primitive(moved),primitive(direct - indirect))
        }

        fn gate_normalisers(gates: NdArrayTensor, row_groups: NdArrayTensor) -> NdArrayTensor {
            let gates = Tensor::<3>::from_primitive::<NdArray>(gates);
            let row_groups = Tensor::<3>::from_primitive::<NdArray>(row_groups);
            let [rows, groups, _] = gates.dims();
            let [banks, _, states] = row_groups.dims();
            let allowance = (GATED_ELEMENTS / (groups * states).max(1)).max(1);
            // Chunks start at the same role bank as the first gate row.
            let per = (allowance / banks).max(1) * banks;
            let one = |gates: Tensor<3>| {
                let count = gates.dims()[0];
                log_sum_dim(gate_row_masses(gates, row_groups.clone()), 2).reshape([count, states])
            };
            if rows <= per {
                return primitive(one(gates));
            }
            primitive(Tensor::cat(gates.split(per,0).into_iter().map(one).collect(),0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Device;
    use crate::plan::float;

    fn host<const D: usize>(value: Tensor<D>) -> Vec<f32> { value.into_data().to_vec::<f32>().unwrap() }

    fn close(actual: f32, expected: f64) {
        if expected.is_infinite() {
            assert_eq!(f64::from(actual), expected);
        } else {
            assert!((f64::from(actual) - expected).abs() <= 2e-6 * (1.0 + expected.abs()), "{actual} versus {expected}");
        }
    }

    #[test]
    fn wave5a_fused_gate_repair_keeps_off_peak_message_cpu() {
        for device in [Device::ndarray(),Device::cpu()] {
            let absent=f32::NEG_INFINITY;
            let weights=float(vec![
                0.0,absent,-310.0,absent,
                0.0,absent,0.0,absent,
                absent,absent,absent,absent,
                absent,absent,absent,absent,
            ],[4,4],&device);
            let transfer=GroupedTransition::new(weights,2);
            let source=float(vec![0.0,absent,absent,absent],[1,4],&device);
            let gates=Tensor::zeros([1,2,2],&device);
            assert_eq!(host(transfer.product(source,gates,false)),[0.0,absent,-310.0,absent]);
        }
    }

    fn check(device: &Device) {
        const S: usize = 6;
        const G: usize = 2;
        const R: usize = 4;
        let w = (0..S*S).map(|i| -0.5 - ((i * 13 + 19) % 17) as f32 * 0.1).collect::<Vec<_>>();
        let e = (0..R*G*G).map(|i| if i/G/G == 3 { f32::NEG_INFINITY } else { -((i*7%11) as f32)*0.25 }).collect::<Vec<_>>();
        let initial = (0..R*S).map(|i| -1.0 - ((i*11%13) as f32)*0.15).collect::<Vec<_>>();
        let suffix = (0..R*S).map(|i| -1.0 - ((i*3%19) as f32)*0.1).collect::<Vec<_>>();
        let rows = |offset: f32| (0..G).flat_map(|to| (0..S).map({let w=&w; move |from|
            (0..S).filter(|&z| z/(S/G)==to).map(|z| f64::from(w[from*S+z] + offset).exp()).sum::<f64>().ln() as f32
        })).collect::<Vec<_>>();
        let row_groups = float(rows(0.0), [1,G,S], device);
        let gates = float(e.clone(), [R,G,G], device);
        let n = normalisers(gates.clone(), row_groups.clone());
        let right = |row: usize, from: usize, to: usize| f64::from(w[from*S+to])
            + f64::from(e[(row*G + from/(S/G))*G + to/(S/G)]);
        let normaliser = |row: usize, from: usize| (0..S).map(|to| right(row,from,to).exp()).sum::<f64>().ln();
        let doubled = float(rows(0.0).into_iter().chain(rows(-0.75)).collect(), [2,G,S], device);
        let typed = host(normalisers(gates.clone(), doubled));
        let base = host(n.clone());
        for row in 0..R { for from in 0..S {
            close(base[row*S+from], normaliser(row,from));
            close(typed[row*S+from], normaliser(row,from) - (row%2) as f64 * 0.75);
        }}
        let source = float(initial.clone(), [R,S], device);
        let message = float(suffix.clone(), [R,S], device);
        let grouped = GroupedTransition::new(float(w.clone(),[S,S],device),G);
        let forward = host(grouped.product(source.clone(),gates.clone(),false));
        let (moved, gradient) = grouped.transposed_with_gate_gradient(message,gates.clone(),source,gates,row_groups,n);
        let moved = host(moved);
        let gradient = host(gradient);
        let beta = |row: usize, from: usize| (0..S).map(|to|
            (right(row,from,to) + f64::from(suffix[row*S+to])).exp()).sum::<f64>().ln();
        for row in 0..R {
            for state in 0..S {
                close(moved[row*S+state],beta(row,state));
                close(forward[row*S+state],(0..S).map(|from|
                    (right(row,from,state) + f64::from(initial[row*S+from])).exp()).sum::<f64>().ln());
            }
            for from in 0..G { for to in 0..G {
                let expected = (0..S).filter(|&x| x/(S/G)==from).map(|x| {
                    let nx = normaliser(row,x);
                    let source = f64::from(initial[row*S+x]);
                    let direct = (0..S).filter(|&y| y/(S/G)==to).map(|y|
                        (source + right(row,x,y) + f64::from(suffix[row*S+y])).exp()).sum::<f64>();
                    let prior = if nx.is_finite() { (0..S).filter(|&y| y/(S/G)==to).map(|y|
                        (source + beta(row,x) + right(row,x,y) - nx).exp()).sum::<f64>() } else { 0.0 };
                    direct - prior
                }).sum::<f64>();
                close(gradient[(row*G+from)*G+to],expected);
            }}
        }
    }

    #[allow(deprecated)]
    #[test]
    fn wave4a_coalesced_gate_messages_and_gradients_match_dense_f64_cpu() {
        check(&Device::cpu());
        check(&Device::ndarray());
    }
}
