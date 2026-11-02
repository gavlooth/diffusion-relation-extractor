//! Batched exact addresses and counterfactual probability adjoints.
//! All table operands of the surrogate are private graph-free views. Only the
//! probability operand participates in its VJP; the hard lookup owns table VJPs.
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

pub(super) fn surrogate(table: Tensor<2>, local: Tensor<3, TensorInt>, symbols: &Tensor<3, TensorInt>, probabilities: &Tensor<4>, layout: &BatchLayout, order: usize, expectation: bool) -> Tensor<4> {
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
    Tensor::from_dispatch(Dispatch::ngram_surrogate(probabilities.clone().into_dispatch(), table.into_dispatch(),
        symbols.clone().cast(DType::I32).into_dispatch(), local.cast(DType::I32).into_dispatch(),
        index(0).into_dispatch(), index(1).into_dispatch(), order, expectation))
}
fn address_meta(symbols: &TensorSpec, orders: &TensorSpec, _alphabet: &usize) -> TensorSpec {
    TensorSpec::new(Shape::new([orders.shape[0], symbols.shape[0], symbols.shape[1], symbols.shape[2]]), DType::I32)
}
fn surrogate_meta(p: &TensorSpec, table: &TensorSpec, _symbols: &TensorSpec, _local: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec, _order: &usize, _expectation: &bool) -> TensorSpec {
    TensorSpec::new(Shape::new([p.shape[0], p.shape[1], p.shape[2], table.shape[1]]), DType::F32)
}
fn vjp_meta(_g: &TensorSpec, p: &TensorSpec, _table: &TensorSpec, _symbols: &TensorSpec, _local: &TensorSpec, _start: &TensorSpec, _end: &TensorSpec, _order: &usize, _expectation: &bool) -> TensorSpec { p.clone() }
#[backend_extension(Cube, Autodiff, Fusion)]
trait RoutingOps: Backend {
    #[fusion(meta = address_meta)]
    fn ngram_addresses(symbols: IntTensor<Self>, orders: IntTensor<Self>, alphabet: usize) -> IntTensor<Self>;
    #[fusion(meta = surrogate_meta)]
    fn ngram_surrogate(p: FloatTensor<Self>, table: FloatTensor<Self>, symbols: IntTensor<Self>, local: IntTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, order: usize, expectation: bool) -> FloatTensor<Self>;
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
// One output lane owns a complete counterfactual sum; no expanded [slot,bit,row]
// bank or table gradient bank is materialized.
#[cube(launch)]
fn surrogate_kernel(p: &View<f32>, table: &View<f32>, symbols: &View<i32>, local: &View<i32>, start: &View<i32>, end: &View<i32>, out: &mut View<f32>, order: usize, #[comptime] expectation: bool) {
    let index = ABSOLUTE_POS as usize; let time = p.shape(1); let routes = p.shape(2); let width = p.shape(3); let dim = table.shape(1);
    if index >= p.shape(0)*time*routes*dim { terminate!(); }
    let c = index%dim; let r = index/dim%routes; let t = index/(dim*routes)%time; let b = index/(dim*routes*time);
    let first = start[b*start.stride(0)+t*start.stride(1)]; let last = end[b*end.stride(0)+t*end.stride(1)];
    let mut total = 0.0f32;
    if t as i32-first >= order as i32-1i32 && t as i32 <= last {
        let alphabet = 1usize << width; let rows = power(alphabet,order); let address = local[ix3(local,b,t,r)] as usize;
        let current = table[(r*rows+address)*table.stride(0)+c*table.stride(1)];
        let mut slot = 0usize;
        while slot < order {
            let source = t-(order-1usize-slot); let stride = power(alphabet,slot);
            let symbol = symbols[ix3(symbols,b,source,r)] as usize;
            let mut term = 0.0f32;
            if comptime!(expectation) {
                let mut code = 0usize;
                while code < alphabet {
                    let mut probability = 1.0f32; let mut bit = 0usize;
                    while bit < width {
                        let prob = p[ix4(p,b,source,r,bit)]; let beta = ((code>>bit)&1usize) as f32;
                        probability *= (1.0f32-prob)+beta*(2.0f32*prob-1.0f32); bit += 1;
                    }
                    let candidate = address-symbol*stride+code*stride;
                    term += probability*table[(r*rows+candidate)*table.stride(0)+c*table.stride(1)]; code += 1;
                }
            } else {
                let mut bit = 0usize;
                while bit < width {
                    let sign = 2i32*((symbol>>bit)&1usize) as i32-1i32;
                    let flipped = (address as i32-sign*((1usize<<bit)*stride) as i32) as usize;
                    let difference = (current-table[(r*rows+flipped)*table.stride(0)+c*table.stride(1)])*sign as f32;
                    term += p[ix4(p,b,source,r,bit)]*difference; bit += 1;
                }
            }
            total += term; slot += 1;
        }
    }
    let destination = b*out.stride(0)+t*out.stride(1)+r*out.stride(2)+c*out.stride(3);
    out[destination] = total;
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
fn cubes(client: &Client, count: usize) -> CubeCount {
    let groups = count.div_ceil(256); let (max_x,max_y,_) = client.properties().hardware.max_cube_count;
    let x = groups.min(max_x.min(u16::MAX as u32) as usize); let y = groups.div_ceil(x);
    assert!(y <= max_y as usize); CubeCount::Static(x as u32,y as u32,1)
}
impl RoutingOps for CubeBackend {
    fn ngram_addresses(symbols: CubeTensor, orders: CubeTensor, alphabet: usize) -> CubeTensor {
        let s = symbols.shape(); let out = Self::int_empty(Shape::new([orders.shape()[0],s[0],s[1],s[2]]), &symbols.device, DType::I32.into());
        if out.shape().num_elements()>0 {
            let client=symbols.client.clone();
            address_kernel::launch(&client,cubes(&client,out.shape().num_elements()),CubeDim::new_1d(256),symbols.into_tensor_arg(),orders.into_tensor_arg(),out.clone().into_tensor_arg(),alphabet);
        } out
    }
    fn ngram_surrogate(p: CubeTensor, table: CubeTensor, symbols: CubeTensor, local: CubeTensor, start: CubeTensor, end: CubeTensor, order: usize, expectation: bool) -> CubeTensor {
        let s=p.shape(); let out=Self::float_empty(Shape::new([s[0],s[1],s[2],table.shape()[1]]),&p.device,DType::F32.into());
        if out.shape().num_elements()>0 {
            let client=p.client.clone();
            surrogate_kernel::launch(&client,cubes(&client,out.shape().num_elements()),CubeDim::new_1d(256),p.into_tensor_arg(),table.into_tensor_arg(),symbols.into_tensor_arg(),local.into_tensor_arg(),start.into_tensor_arg(),end.into_tensor_arg(),out.clone().into_tensor_arg(),order,expectation);
        } out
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
    fn ngram_surrogate(p: FloatTensor<Self>, table: FloatTensor<Self>, symbols: IntTensor<Self>, local: IntTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, order: usize, expectation: bool) -> FloatTensor<Self> {
        #[derive(Debug)] struct SurrogateBackward;
        impl<B: Backend+RoutingOps> Backward<B,1> for SurrogateBackward {
            type State=(FloatTensor<B>,FloatTensor<B>,IntTensor<B>,IntTensor<B>,IntTensor<B>,IntTensor<B>,usize,bool);
            fn backward(self,ops: Ops<Self::State,1>,grads: &mut Gradients,_checkpointer: &mut Checkpointer) {
                let g=grads.consume::<B>(&ops.node);
                if let Some(parent)=&ops.parents[0] {
                    let (p,table,symbols,local,start,end,order,expectation)=ops.state;
                    grads.register::<B>(parent.id,B::ngram_surrogate_vjp(g,p,table,symbols,local,start,end,order,expectation));
                }
            }
        }
        let node=p.node(); let p=p.into_primitive(); let table=table.into_primitive();
        let output=B::ngram_surrogate(p.clone(),table.clone(),symbols.clone(),local.clone(),start.clone(),end.clone(),order,expectation);
        match SurrogateBackward.prepare::<C>([node]).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((p,table,symbols,local,start,end,order,expectation),output),
            OpsKind::UnTracked(prep)=>prep.finish(output),
        }
    }
    fn ngram_surrogate_vjp(g: FloatTensor<Self>, p: FloatTensor<Self>, table: FloatTensor<Self>, symbols: IntTensor<Self>, local: IntTensor<Self>, start: IntTensor<Self>, end: IntTensor<Self>, order: usize, expectation: bool) -> FloatTensor<Self> {
        Self::from_inner(B::ngram_surrogate_vjp(g.into_primitive(),p.into_primitive(),table.into_primitive(),symbols,local,start,end,order,expectation))
    }
}
