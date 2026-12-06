//! Batched exact addresses and counterfactual probability adjoints.
//! All table operands of the surrogate are private graph-free views. Only the
//! probability operand participates in its VJP; the hard lookup owns table VJPs.
//! The surrogate contributes a broadcast zero to the lookup. The lookup
//! gradient and the counterfactual probability gradient are computed separately.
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
    let bounds = layout.tables(LayoutTableKey::LngramBounds, |host, device| {
        let (start, end) = host.limits_host();
        let count = host.batch() * host.tokens();
        LayoutTables { indices: vec![
            Tensor::from_data(TensorData::new(start, [count]), (device, DType::I32)),
            Tensor::from_data(TensorData::new(end, [count]), (device, DType::I32)),
        ], constants: vec![] }
    });
    let index = |i: usize| {
        let value = bounds.indices[i].clone().reshape([layout.host.batch(), layout.host.tokens()]);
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
    let mut slot = 0usize; let mut stride = 1i32; let mut address = 0i32;
    while slot < order {
        let lag = order-1usize-slot;
        if t >= lag { address += symbols[ix3(symbols,b,t-lag,r)]*stride; }
        if slot+1usize < order { stride *= alphabet as i32; }
        slot += 1;
    }
    let destination = n*out.stride(0)+b*out.stride(1)+t*out.stride(2)+r*out.stride(3);
    out[destination] = address;
}
// Gather the adjoint by original probability owner. This avoids atomics and
// sums every lag/order contribution exactly, including repeated source routes.
#[cube(launch)]
fn vjp_kernel(g: &View<f32>, p: &View<f32>, table: &View<f32>, symbols: &View<i32>, local: &View<i32>, start: &View<i32>, end: &View<i32>, out: &mut View<f32>, order: usize, #[comptime] expectation: bool) {
    let index = ABSOLUTE_POS as usize; let time = p.shape(1); let routes = p.shape(2); let width = p.shape(3); let dim = table.shape(1);
    if index >= p.shape(0)*time*routes*width { terminate!(); }
    let bit = index%width; let r = index/width%routes; let source = index/(width*routes)%time; let b = index/(width*routes*time);
    let alphabet = 1usize<<width; let rows = power(alphabet,order); let symbol = symbols[ix3(symbols,b,source,r)] as usize;
    let mut total = 0.0f32; let mut slot = 0usize;
    while slot < order {
        let t = source+order-1usize-slot;
        if t < time {
            let first = start[b*start.stride(0)+t*start.stride(1)]; let last = end[b*end.stride(0)+t*end.stride(1)];
            if t as i32-first >= order as i32-1i32 && t as i32 <= last {
                let stride = power(alphabet,slot); let address = local[ix3(local,b,t,r)] as usize; let mut c = 0usize;
                while c < dim {
                    let mut derivative = 0.0f32;
                    if comptime!(expectation) {
                        let mut code = 0usize;
                        while code < alphabet {
                            let mut probability = (2i32*((code>>bit)&1usize) as i32-1i32) as f32; let mut j = 0usize;
                            while j < width {
                                if j != bit {
                                    let prob = p[ix4(p,b,source,r,j)]; let beta = ((code>>j)&1usize) as f32;
                                    probability *= (1.0f32-prob)+beta*(2.0f32*prob-1.0f32);
                                }
                                j += 1;
                            }
                            let candidate = address-symbol*stride+code*stride;
                            derivative += probability*table[(r*rows+candidate)*table.stride(0)+c*table.stride(1)]; code += 1;
                        }
                    } else {
                        let sign = 2i32*((symbol>>bit)&1usize) as i32-1i32;
                        let flipped = (address as i32-sign*((1usize<<bit)*stride) as i32) as usize;
                        derivative = (table[(r*rows+address)*table.stride(0)+c*table.stride(1)]-table[(r*rows+flipped)*table.stride(0)+c*table.stride(1)])*sign as f32;
                    }
                    total += g[ix4(g,b,t,r,c)]*derivative; c += 1;
                }
            }
        }
        slot += 1;
    }
    let destination = b*out.stride(0)+source*out.stride(1)+r*out.stride(2)+bit*out.stride(3);
    out[destination] = total;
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
        scale: f64,
    ) -> CubeTensor {
        // Keep the original addition of 0 * scale, including its signed-zero behavior.
        let zero = Self::float_zeros(Shape::new([1, 1, 1, 1]), &memory.device, DType::F32.into());
        Self::float_add(memory, Self::float_mul_scalar(zero, scale.into()))
    }
    fn ngram_surrogate_vjp(g: CubeTensor, p: CubeTensor, table: CubeTensor, symbols: CubeTensor, local: CubeTensor, start: CubeTensor, end: CubeTensor, order: usize, expectation: bool) -> CubeTensor {
        let out=Self::float_empty(p.shape(),&p.device,DType::F32.into());
        if out.shape().num_elements()>0 {
            let client=p.client.clone();
            vjp_kernel::launch(&client,cubes(&client,out.shape().num_elements()),CubeDim::new_1d(256),g.into_tensor_arg(),p.into_tensor_arg(),table.into_tensor_arg(),symbols.into_tensor_arg(),local.into_tensor_arg(),start.into_tensor_arg(),end.into_tensor_arg(),out.clone().into_tensor_arg(),order,expectation);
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
