//! Batched exact addresses and counterfactual probability adjoints.
//! All table operands of the surrogate are private graph-free views. Only the
//! probability operand participates in its VJP; the hard lookup owns table VJPs.
//! The forward returns the lookup storage. The backward supplies separate
//! adjoints to the hard lookup and the bit probabilities.
use burn::backend::{Backend, AutodiffBackend, Dispatch, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients, ops::{Backward, Ops, OpsKind}},
    fusion::custom::TensorSpec, ops::{FloatTensorOps, IntTensorOps},
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Tensor, Int as TensorInt};
use burn::tensor::{DType, Shape, TensorData};
use dre_core::{BatchLayout, LayoutTableKey, LayoutTables};

pub(super) fn addresses(symbols: &Tensor<3, TensorInt>, orders: &[usize], alphabet: usize, layout: &BatchLayout) -> Tensor<4, TensorInt> {
    let tables = layout.tables(LayoutTableKey::LngramOrders(orders.to_vec()), |_, device| LayoutTables {
        indices: vec![Tensor::from_data(TensorData::new(orders.iter().map(|&n| n as i32).collect::<Vec<_>>(), [orders.len()]), (device, DType::I32))], constants: vec![],
    });
    // Addressing is discrete and has no graph, including when called in training.
    let output = Tensor::from_dispatch(Dispatch::ngram_addresses(symbols.clone().inner().cast(DType::I32).into_dispatch(),
        tables.indices[0].clone().into_dispatch(), alphabet));
    if symbols.device().is_autodiff() { output.autodiff() } else { output }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn memory_with_surrogate(
    memory: Tensor<4>,
    table: Tensor<2>,
    local: Tensor<3, TensorInt>,
    symbols: &Tensor<3, TensorInt>,
    probabilities: &Tensor<4>,
    layout: &BatchLayout,
    order: usize,
    expectation: bool,
    scale: f64,
) -> Tensor<4> {
    assert_eq!(probabilities.dtype(), DType::F32);
    let limits = layout.tables(LayoutTableKey::LngramBounds, |host, device| {
        let (start, end) = host.limits_host();
        let count = host.batch() * host.tokens();
        LayoutTables { indices: vec![
            Tensor::from_data(TensorData::new(start, [count]), (device, DType::I32)),
            Tensor::from_data(TensorData::new(end, [count]), (device, DType::I32)),
        ], constants: vec![] }
    });
    let index = |i: usize| {
        let value = limits.indices[i].clone().reshape([layout.host.batch(), layout.host.tokens()]);
        if probabilities.device().is_autodiff() { value.autodiff() } else { value }
    };
    Tensor::from_dispatch(Dispatch::ngram_memory_with_surrogate(
        memory.into_dispatch(),
        probabilities.clone().into_dispatch(),
        table.into_dispatch(),
        symbols.clone().cast(DType::I32).into_dispatch(),
        local.cast(DType::I32).into_dispatch(),
        index(0).into_dispatch(),
        index(1).into_dispatch(),
        order,
        expectation,
        scale,
    ))
}
fn address_meta(symbols: &TensorSpec, orders: &TensorSpec, _alphabet: &usize) -> TensorSpec {
    TensorSpec::new(Shape::new([orders.shape[0], symbols.shape[0], symbols.shape[1], symbols.shape[2]]), DType::I32)
}
#[allow(clippy::too_many_arguments)]
fn surrogate_meta(
    memory: &TensorSpec,
    _p: &TensorSpec,
    _table: &TensorSpec,
    _symbols: &TensorSpec,
    _local: &TensorSpec,
    _start: &TensorSpec,
    _end: &TensorSpec,
    _order: &usize,
    _expectation: &bool,
    _scale: &f64,
) -> TensorSpec {
    memory.clone()
}
fn vjp_meta(_g: &TensorSpec, p: &TensorSpec, _table: &TensorSpec, _symbols: &TensorSpec, _local: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec, _order: &usize, _expectation: &bool) -> TensorSpec { p.clone() }
#[backend_extension(Cube, Autodiff, Fusion)]
trait RoutingOps: Backend {
    #[fusion(meta = address_meta)]
    fn ngram_addresses(symbols: IntTensor<Self>, orders: IntTensor<Self>, alphabet: usize) -> IntTensor<Self>;
    #[fusion(meta = surrogate_meta)]
    #[allow(clippy::too_many_arguments)]
    fn ngram_memory_with_surrogate(
        memory: FloatTensor<Self>,
        p: FloatTensor<Self>,
        table: FloatTensor<Self>,
        symbols: IntTensor<Self>,
        local: IntTensor<Self>,
        start: IntTensor<Self>,
        end: IntTensor<Self>,
        order: usize,
        expectation: bool,
        scale: f64,
    ) -> FloatTensor<Self>;
    #[fusion(meta = vjp_meta)]
    fn ngram_surrogate_vjp(g: FloatTensor<Self>, p: FloatTensor<Self>, table: FloatTensor<Self>, symbols: IntTensor<Self>, local: IntTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, order: usize, expectation: bool) -> FloatTensor<Self>;
}
#[cube]
fn ix3(x: &View<i32>, b: usize, t: usize, r: usize) -> usize { b*x.stride(0)+t*x.stride(1)+r*x.stride(2) }
#[cube]
fn ix4(x: &View<f32>, b: usize, t: usize, r: usize, c: usize) -> usize { b*x.stride(0)+t*x.stride(1)+r*x.stride(2)+c*x.stride(3) }
#[cube]
fn power(base: usize, exponent: usize) -> usize {
    let mut value = 1usize; let mut i = 0usize;
    while i < exponent { value *= base; i += 1; } value
}
#[cube(launch)]
fn address_kernel(symbols: &View<i32>, orders: &View<i32>, out: &mut View<i32>, alphabet: usize) {
    let index = ABSOLUTE_POS as usize;
    let routes = symbols.shape(2); let time = symbols.shape(1); let batch = symbols.shape(0);
    if index >= orders.shape(0)*batch*time*routes { terminate!(); }
    let r = index%routes; let t = index/routes%time; let b = index/(routes*time)%batch;
    let n = index/(routes*time*batch); let order = orders[n*orders.stride(0)] as usize;
    let left = (order - 1usize) / 2usize;
    let mut slot = 0usize; let mut stride = 1i32; let mut address = 0i32;
    while slot < order {
        if t + slot >= left {
            let source = t + slot - left;
            if source < time { address += symbols[ix3(symbols, b, source, r)] * stride; }
        }
        if slot+1usize < order { stride *= alphabet as i32; }
        slot += 1;
    }
    let destination = n*out.stride(0)+b*out.stride(1)+t*out.stride(2)+r*out.stride(3);
    out[destination] = address;
}
// Gather the adjoint by original probability owner. This avoids atomics and
// sums every lag/order contribution exactly, including repeated source routes.
#[cube(launch)]
fn vjp_kernel(
    g: &View<f32>, p: &View<f32>, table: &View<f32>, symbols: &View<i32>, local: &View<i32>,
    start: &View<i32>, end: &View<i32>, out: &mut View<f32>,
    order: usize, #[comptime] width: usize, #[comptime] expectation: bool,
) {
    let owner = ABSOLUTE_POS as usize;
    let time = p.shape(1);
    let routes = p.shape(2);
    if owner >= p.shape(0) * time * routes { terminate!(); }
    let r = owner % routes;
    let source = owner / routes % time;
    let b = owner / (routes * time);
    let alphabet = 1usize << width;
    let rows = power(alphabet, order);
    let symbol = symbols[ix3(symbols, b, source, r)] as usize;
    let mut total = Array::<f32>::new(width);
    let mut probabilities = Array::<f32>::new(width);
    for bit in 0usize..width {
        total[bit] = 0.0f32;
        if comptime!(expectation) { probabilities[bit] = p[ix4(p, b, source, r, bit)]; }
    }
    let left = (order - 1usize) / 2usize;
    let right = order - 1usize - left;
    let mut stride = 1usize;
    for slot in 0usize..order {
        if source + left < slot { break; }
        let t = source + left - slot;
        if t < time {
            let first = start[b * start.stride(0) + t * start.stride(1)];
            let last = end[b * end.stride(0) + t * end.stride(1)];
            if t as i32 - first >= left as i32 && last - t as i32 >= right as i32 {
                let address = local[ix3(local, b, t, r)] as usize;
                let table_row = r * rows + address;
                for c in 0usize..table.shape(1) {
                    let upstream = g[ix4(g, b, t, r, c)];
                    let component = c * table.stride(1);
                    if comptime!(expectation) {
                        for code in 0usize..alphabet {
                            let candidate = table_row - symbol * stride + code * stride;
                            let value = table[candidate * table.stride(0) + component];
                            let mut prefix = Array::<f32>::new(width);
                            let mut product = 1.0f32;
                            for bit in 0usize..width {
                                prefix[bit] = product;
                                let on = ((code >> bit) & 1usize) != 0usize;
                                product *= if on { probabilities[bit] } else { 1.0f32 - probabilities[bit] };
                            }
                            let mut suffix = 1.0f32;
                            for reverse in 0usize..width {
                                let bit = width - 1usize - reverse;
                                let on = ((code >> bit) & 1usize) != 0usize;
                                let signed = if on { suffix } else { -suffix };
                                total[bit] += upstream * (prefix[bit] * signed * value);
                                suffix *= if on { probabilities[bit] } else { 1.0f32 - probabilities[bit] };
                            }
                        }
                    } else {
                        let current = table[table_row * table.stride(0) + component];
                        for bit in 0usize..width {
                            let step = (1usize << bit) * stride;
                            let on = ((symbol >> bit) & 1usize) != 0usize;
                            let flipped = if on { table_row - step } else { table_row + step };
                            let alternative = table[flipped * table.stride(0) + component];
                            let derivative = if on { current - alternative } else { alternative - current };
                            total[bit] += upstream * derivative;
                        }
                    }
                }
            }
        }
        stride *= alphabet;
    }
    for bit in 0usize..width {
        let dst = b * out.stride(0) + source * out.stride(1) + r * out.stride(2) + bit * out.stride(3);
        out[dst] = total[bit];
    }
}
fn launch_grid(groups: usize, max_x: u32, max_y: u32) -> (u32, u32) {
    // Use the fewest rows and shrink their width to minimize idle groups.
    let y = groups.div_ceil(max_x as usize);
    assert!(y > 0 && y <= max_y as usize);
    (groups.div_ceil(y) as u32, y as u32)
}

#[cfg(test)]
#[test]
fn lngram_launch_grid_uses_device_width_and_limits_tail_cpu() {
    assert_eq!(launch_grid(65_536, i32::MAX as u32, 65_535), (65_536, 1));
    assert_eq!(launch_grid(65_536, 65_535, 65_535), (32_768, 2));
    assert_eq!(launch_grid(65_537, 65_535, 65_535), (32_769, 2));
}

fn cubes(client: &Client, count: usize) -> CubeCount {
    let (max_x, max_y, _) = client.properties().hardware.max_cube_count;
    let (x, y) = launch_grid(count.div_ceil(256), max_x, max_y);
    assert!(
        count <= u32::MAX as usize && u64::from(x) * u64::from(y) <= u64::from(u32::MAX) / 256 + 1,
        "Lngram grid exceeds 32-bit addressing"
    );
    CubeCount::Static(x, y, 1)
}
impl RoutingOps for CubeBackend {
    fn ngram_addresses(symbols: CubeTensor, orders: CubeTensor, alphabet: usize) -> CubeTensor {
        let s = symbols.shape(); let out = Self::int_empty(Shape::new([orders.shape()[0],s[0],s[1],s[2]]), &symbols.device, DType::I32.into());
        if out.shape().num_elements()>0 {
            let client=symbols.client.clone();
            address_kernel::launch(&client,cubes(&client,out.shape().num_elements()),CubeDim::new_1d(256),symbols.into_tensor_arg(),orders.into_tensor_arg(),out.clone().into_tensor_arg(),alphabet);
        } out
    }
    fn ngram_memory_with_surrogate(
        memory: CubeTensor,
        _p: CubeTensor,
        _table: CubeTensor,
        _symbols: CubeTensor,
        _local: CubeTensor,
        _start: CubeTensor,
        _end: CubeTensor,
        _order: usize,
        _expectation: bool,
        _scale: f64,
    ) -> CubeTensor {
        memory
    }
    fn ngram_surrogate_vjp(g: CubeTensor, p: CubeTensor, table: CubeTensor, symbols: CubeTensor, local: CubeTensor, start: CubeTensor, end: CubeTensor, order: usize, expectation: bool) -> CubeTensor {
        let out=Self::float_empty(p.shape(),&p.device,DType::F32.into());
        if out.shape().num_elements()>0 {
            let client=p.client.clone();
            let width = p.shape()[3];
            vjp_kernel::launch(&client,cubes(&client,out.shape().num_elements() / width),CubeDim::new_1d(256),g.into_tensor_arg(),p.into_tensor_arg(),table.into_tensor_arg(),symbols.into_tensor_arg(),local.into_tensor_arg(),start.into_tensor_arg(),end.into_tensor_arg(),out.clone().into_tensor_arg(),order,width,expectation);
        } out
    }
}
impl<B: Backend+RoutingOps,C: CheckpointStrategy> RoutingOps for Autodiff<B,C> {
    fn ngram_addresses(symbols: IntTensor<Self>, orders: IntTensor<Self>, alphabet: usize) -> IntTensor<Self> { B::ngram_addresses(symbols,orders,alphabet) }
    fn ngram_memory_with_surrogate(
        memory: FloatTensor<Self>,
        p: FloatTensor<Self>,
        table: FloatTensor<Self>,
        symbols: IntTensor<Self>,
        local: IntTensor<Self>,
        start: IntTensor<Self>,
        end: IntTensor<Self>,
        order: usize,
        expectation: bool,
        scale: f64,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct SurrogateBackward;

        impl<B: Backend + RoutingOps> Backward<B, 2> for SurrogateBackward {
            type State = (
                FloatTensor<B>,
                FloatTensor<B>,
                IntTensor<B>,
                IntTensor<B>,
                IntTensor<B>,
                IntTensor<B>,
                usize,
                bool,
                f64,
            );

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let gradient = grads.consume::<B>(&ops.node);
                if let Some(parent) = &ops.parents[0] {
                    grads.register::<B>(parent.id, gradient.clone());
                }
                if let Some(parent) = &ops.parents[1] {
                    let (p, table, symbols, local, start, end, order, expectation, scale) = ops.state;
                    let gradient = B::float_mul_scalar(gradient, scale.into());
                    let counterfactual = B::ngram_surrogate_vjp(
                        gradient, p, table, symbols, local, start, end, order, expectation,
                    );
                    grads.register::<B>(parent.id, counterfactual);
                }
            }
        }

        let nodes = [memory.node(), p.node()];
        let (memory, p, table) = (memory.into_primitive(), p.into_primitive(), table.into_primitive());
        let output = B::ngram_memory_with_surrogate(
            memory,
            p.clone(),
            table.clone(),
            symbols.clone(),
            local.clone(),
            start.clone(),
            end.clone(),
            order,
            expectation,
            scale,
        );
        match SurrogateBackward.prepare::<C>(nodes).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish(
                (p, table, symbols, local, start, end, order, expectation, scale),
                output,
            ),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
    fn ngram_surrogate_vjp(g: FloatTensor<Self>, p: FloatTensor<Self>, table: FloatTensor<Self>, symbols: IntTensor<Self>, local: IntTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, order: usize, expectation: bool) -> FloatTensor<Self> {
        Self::from_inner(B::ngram_surrogate_vjp(g.into_primitive(),p.into_primitive(),table.into_primitive(),symbols,local,start,end,order,expectation))
    }
}
