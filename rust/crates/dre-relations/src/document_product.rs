//! Document-local products with unchanged global query/source axes.
//! Immutable maps pack length buckets on GPU; native GEMM keeps the backend's
//! FP32/BF16 accumulation policy. Each step packs its source once, and the
//! source adjoint sums into the original layout. NONE is shared per source row.
//! Device allocations may pad row pitches. Every pack/scatter addresses logical
//! elements through allocation strides rather than assuming a flat row layout.
use std::{collections::BTreeMap, sync::Arc};
use burn::backend::{Backend, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients, ops::{Backward, Ops, OpsKind}},
    cubecl::dtype_to_storage_type, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::{FloatTensor, IntTensor}, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Device, Shape, Tensor, Int as IntKind};
use burn::tensor::{DType, Slice, TensorData};

const SCORE: usize = 0;
const EXPECT: usize = 1;
const SOURCE_ADJOINT: usize = 2;
#[derive(Debug, Clone)]
struct Bucket { groups: usize, queries: usize, tokens: usize, q_offset: usize, t_offset: usize, row_offset: usize }
#[derive(Debug, Clone)]
struct ProductSpec { none: usize, buckets: Vec<Bucket> }
#[derive(Debug)]
pub(crate) struct DocumentProducts {
    spec: Arc<ProductSpec>, queries: Tensor<1, IntKind>, tokens: Tensor<1, IntKind>, rows: Tensor<1, IntKind>,
    source_rows:Tensor<1,IntKind>,
}

/// Per-step compact source shared by every score and expectation using this layout.
pub(crate) struct PreparedDocumentSource<'a> {
    layout:&'a DocumentProducts,
    original:Tensor<3>,
    packed:Tensor<2>,
}
impl PreparedDocumentSource<'_> {
    pub fn scores(&self,query:Tensor<3>)->Tensor<3> {self.layout.product(query,self,SCORE)}
    pub fn expected(&self,weights:Tensor<3>)->Tensor<3> {self.layout.product(weights,self,EXPECT)}
    pub fn without_autodiff(&self)->PreparedDocumentSource<'_> {
        PreparedDocumentSource {layout:self.layout,original:self.original.clone().inner(),packed:self.packed.clone().inner()}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave4b_document_products_group_slots_by_query_capacity_cpu() {
        let device=Device::cpu();
        let full=Arc::new(vec![Some(0);33]);
        let sparse=Arc::new(std::iter::once(Some(0)).chain(std::iter::repeat_n(None,32)).collect());
        let ranges=Arc::new(vec![(0,3)]);
        let products=DocumentProducts::new(&[full,sparse],&[ranges.clone(),ranges],4,&device);
        let capacities=products.spec.buckets.iter().map(|bucket|
            (bucket.groups,bucket.queries,bucket.tokens)).collect::<Vec<_>>();
        assert_eq!(capacities,[(1,16,16),(1,32,16),(1,64,16)]);
    }

    #[test]
    fn wave5b_document_buckets_preserve_packed_products_and_none_gradients_cpu() {
        let device = Device::cpu().autodiff();
        let products = DocumentProducts::new(
            &[Arc::new(vec![Some(1), Some(0), Some(1)])],
            &[Arc::new(vec![(0, 1), (2, 3)])],
            4, &device.clone().without_autodiff(),
        );
        let outside = crate::plan::boolean(
            vec![true, true, false, false, false, false, false, true, true, false, true, true, false, false, false],
            [1, 3, 5], &device,
        );
        let tensor = |shape: [usize; 3], shift: usize| {
            let size = shape.iter().product::<usize>();
            Tensor::<3>::from_data(TensorData::new(
                (0..size).map(|i| ((i + shift) % 9) as f32 / 8.0).collect::<Vec<_>>(), shape,
            ), &device).require_grad()
        };
        let read = |t: &Tensor<3>| t.to_data().try_to_vec_as::<f32>().unwrap();
        let run = |packed: bool| {
            let features = tensor([1, 3, 4], 0);
            let source = tensor([1, 5, 4], 3);
            let weights = tensor([1, 3, 5], 5);
            let (scores, expected) = if packed {
                let prepared = products.prepare(source.clone());
                (prepared.scores(features.clone()), prepared.expected(weights.clone()))
            } else {
                (features.clone().matmul(source.clone().swap_dims(1, 2)).mask_fill(outside.clone(), 0.0),
                    weights.clone().mask_fill(outside.clone(), 0.0).matmul(source.clone()))
            };
            let values = [read(&scores), read(&expected)];
            let gradients = (scores.square().sum() + expected.square().sum()).backward();
            let adjoints = [features, weights, source].map(|input| read(&input.grad(&gradients).unwrap()));
            (values, adjoints)
        };
        let (actual, actual_grads) = run(true);
        let (expected, expected_grads) = run(false);
        for (a, e) in actual.into_iter().chain(actual_grads).zip(expected.into_iter().chain(expected_grads)) {
            for (a, e) in a.into_iter().zip(e) {
                assert!(a.is_finite() && (a-e).abs() < 1e-6, "{a} != {e}");
            }
        }
    }
}

impl DocumentProducts {
    pub(crate) fn new(documents: &[Arc<Vec<Option<usize>>>], ranges: &[Arc<Vec<(usize, usize)>>], none: usize, device: &Device) -> Self {
        let queries = documents.first().map_or(0, |row| row.len());
        // Per-bucket groups are host layout metadata, not neural computations.
        let mut groups: BTreeMap<(usize,usize), Vec<(usize, Vec<i32>, Vec<i32>)>> = BTreeMap::new();
        let maximum = (none + 1).max(1).div_ceil(16) * 16;
        for (row, docs) in documents.iter().enumerate() {
            assert_eq!(docs.len(), queries);
            let mut by_document = vec![Vec::new(); ranges[row].len() + 1];
            for (query, &document) in docs.iter().enumerate() {
                let group = document.unwrap_or(ranges[row].len());
                by_document[group].push(i32::try_from(row * queries + query).expect("query index fits i32"));
            }
            for (document, ids) in by_document.into_iter().enumerate() {
                if ids.is_empty() { continue; }
                let mut positions = if document < ranges[row].len() {
                    let (first, last) = ranges[row][document];
                    (first..=last).map(|t| i32::try_from(t).expect("source index fits i32")).collect::<Vec<_>>()
                } else { vec![] };
                positions.push(i32::try_from(none).expect("NONE fits i32"));
                let capacity = positions.len().max(16).next_power_of_two().min(maximum);
                let query_capacity = ids.len().max(16).next_power_of_two();
                groups.entry((capacity,query_capacity)).or_default().push((row, ids, positions));
            }
        }
        let mut q_map = Vec::new(); let mut t_map = Vec::new(); let mut row_map = Vec::new(); let mut buckets = Vec::new();
        let mut source_rows=Vec::new();
        for ((tokens,q_count), groups) in groups {
            let bucket = Bucket { groups: groups.len(), queries: q_count, tokens, q_offset: q_map.len(), t_offset: t_map.len(), row_offset: row_map.len() };
            for (row, q, t) in groups {
                row_map.push(i32::try_from(row).expect("source row fits i32"));
                q_map.extend(q.iter().copied()); q_map.resize(q_map.len() + q_count - q.len(), -1);
                t_map.extend(t.iter().copied()); t_map.resize(t_map.len() + tokens - t.len(), -1);
                source_rows.extend(std::iter::repeat_n(i32::try_from(row).expect("source row fits i32"),tokens));
            }
            buckets.push(bucket);
        }
        let upload = |data: Vec<i32>| { let n = data.len(); Tensor::from_data(TensorData::new(data, [n]), (device, DType::I32)) };
        Self {spec:Arc::new(ProductSpec {none,buckets}),queries:upload(q_map),tokens:upload(t_map),rows:upload(row_map),
            source_rows:upload(source_rows)}
    }

    pub(crate) fn prepare(&self,source:Tensor<3>)->PreparedDocumentSource<'_> {
        let [rows,positions,hidden]=source.dims();
        let size=self.source_rows.dims()[0];
        // The operation registers the source gradient against the original layout.
        // This shared pack is only used for arithmetic inside the operation.
        let packed=if size==0 || positions==0 {
            Tensor::zeros([size,hidden],(&source.device().inner(),source.dtype()))
        } else {
            let outside=self.tokens.clone().lower_elem(0).bool_or(self.tokens.clone().greater_equal_elem(positions as i32));
            let indices=(self.source_rows.clone()*positions as i32+self.tokens.clone()).mask_fill(outside.clone(),0);
            source.clone().inner().reshape([rows*positions,hidden]).select(0,indices)
                .mask_fill(outside.reshape([size,1]).expand([size,hidden]),0.0)
        };
        PreparedDocumentSource {layout:self,original:source,packed}
    }

    fn product(&self,a:Tensor<3>,source:&PreparedDocumentSource<'_>,kind:usize)->Tensor<3> {
        assert_eq!(a.dtype(),source.original.dtype());
        assert!(matches!(a.dtype(), DType::F32 | DType::BF16));
        let ad = a.device().is_autodiff();
        let index = |value: &Tensor<1, IntKind>| if ad { value.clone().autodiff() } else { value.clone() };
        let packed=if ad {source.packed.clone().autodiff()}else{source.packed.clone()};
        Tensor::from_dispatch(<burn::backend::Dispatch as DocumentProductOps>::document_product(
            a.into_dispatch(),source.original.clone().into_dispatch(),packed.into_dispatch(),index(&self.queries).into_dispatch(),
            index(&self.tokens).into_dispatch(),index(&self.rows).into_dispatch(),self.spec.clone(),kind))
    }

    #[cfg(test)]
    pub(crate) fn scores(&self, query: Tensor<3>, source: Tensor<3>) -> Tensor<3> {self.prepare(source).scores(query)}
    #[cfg(test)]
    pub(crate) fn expected(&self, weights: Tensor<3>, source: Tensor<3>) -> Tensor<3> {self.prepare(source).expected(weights)}
}
fn product_meta(a: &TensorSpec, b: &TensorSpec, _packed_source:&TensorSpec, _queries: &TensorSpec, _tokens: &TensorSpec, _rows: &TensorSpec, _spec: &Arc<ProductSpec>, kind: &usize) -> TensorSpec {
    let shape = match *kind {
        SCORE => [a.shape[0], a.shape[1], b.shape[1]],
        EXPECT => [a.shape[0], a.shape[1], b.shape[2]],
        SOURCE_ADJOINT => [a.shape[0], b.shape[2], a.shape[2]],
        _ => unreachable!(),
    };
    TensorSpec::new(Shape::new(shape), a.dtype)
}
#[backend_extension(Cube, Autodiff, Fusion)]
trait DocumentProductOps: Backend {
    #[fusion(meta = product_meta)]
    fn document_product(a: FloatTensor<Self>, b: FloatTensor<Self>, packed_source:FloatTensor<Self>, queries: IntTensor<Self>, tokens: IntTensor<Self>, rows: IntTensor<Self>, spec: Arc<ProductSpec>, kind: usize) -> FloatTensor<Self>;
}
#[cube(launch, address_type = "dynamic")]
fn pack_features<F: Float>(input: &View<F>, queries: &View<i32>, output: &mut View<F>, offset: usize, #[define(F)] _dtype: ElemType) {
    let i = ABSOLUTE_POS as usize;
    if i >= output.shape(0) * output.shape(1) * output.shape(2) { terminate!(); }
    let width = output.shape(2); let flat = queries[offset + i / width];
    let mut value = F::cast_from(0.0f32);
    if flat >= 0 {
        let row = flat as usize / input.shape(1); let q = flat as usize % input.shape(1);
        value = input[row * input.stride(0) + q * input.stride(1) + (i % width) * input.stride(2)];
    }
    let group = i / (output.shape(1) * width);
    let query = (i / width) % output.shape(1);
    let destination = group * output.stride(0) + query * output.stride(1) + (i % width) * output.stride(2);
    output[destination] = value;
}
#[cube(launch, address_type = "dynamic")]
fn pack_weights<F: Float>(input: &View<F>, queries: &View<i32>, tokens: &View<i32>, output: &mut View<F>, q_offset: usize, t_offset: usize, #[define(F)] _dtype: ElemType) {
    let i = ABSOLUTE_POS as usize;
    if i >= output.shape(0) * output.shape(1) * output.shape(2) { terminate!(); }
    let t_count = output.shape(2); let q_count = output.shape(1);
    let group = i / (q_count * t_count); let q = (i / t_count) % q_count; let t = i % t_count;
    let flat = queries[q_offset + group * q_count + q]; let token = tokens[t_offset + group * t_count + t];
    let mut value = F::cast_from(0.0f32);
    if flat >= 0 && token >= 0 && (token as usize) < input.shape(2) {
        let row = flat as usize / input.shape(1); let query = flat as usize % input.shape(1);
        value = input[row * input.stride(0) + query * input.stride(1) + token as usize * input.stride(2)];
    }
    let destination = group * output.stride(0) + q * output.stride(1) + t * output.stride(2);
    output[destination] = value;
}
#[cube(launch, address_type = "dynamic")]
fn scatter_product<F: Float>(packed: &View<F>, queries: &View<i32>, tokens: &View<i32>, rows: &View<i32>, output: &mut View<F>, q_offset: usize, t_offset: usize, row_offset: usize, none: usize, #[comptime] kind: usize, #[define(F)] _dtype: ElemType) {
    let i = ABSOLUTE_POS as usize;
    if i >= packed.shape(0) * packed.shape(1) * packed.shape(2) { terminate!(); }
    let last = packed.shape(2); let middle = packed.shape(1);
    let group = i / (middle * last); let j = (i / last) % middle; let c = i % last;
    let source = group * packed.stride(0) + j * packed.stride(1) + c * packed.stride(2);
    let value = packed[source];
    if comptime!(kind == SCORE) {
        let flat = queries[q_offset + group * middle + j]; let token = tokens[t_offset + group * last + c];
        if flat >= 0 && token >= 0 && (token as usize) < output.shape(2) {
            let row = flat as usize / output.shape(1); let q = flat as usize % output.shape(1);
            let destination = row * output.stride(0) + q * output.stride(1) + token as usize * output.stride(2);
            output[destination] = value;
        }
    } else if comptime!(kind == EXPECT) {
        let flat = queries[q_offset + group * middle + j];
        if flat >= 0 {
            let row = flat as usize / output.shape(1); let q = flat as usize % output.shape(1);
            let destination = row * output.stride(0) + q * output.stride(1) + c * output.stride(2);
            output[destination] = value;
        }
    } else {
        let token = tokens[t_offset + group * middle + j];
        // NONE is shared across document groups and reduced once over the full
        // row below, avoiding extra BF16 rounding of document-local partials.
        if token >= 0 && (token as usize) < output.shape(1) && token as usize != none {
            let row = rows[row_offset + group] as usize;
            let destination = row * output.stride(0) + token as usize * output.stride(1) + c * output.stride(2);
            output[destination] = value;
        }
    }
}
#[cube(launch, address_type = "dynamic")]
fn scatter_none<F: Float>(packed: &View<F>, output: &mut View<F>, none: usize, #[define(F)] _dtype: ElemType) {
    let i = ABSOLUTE_POS as usize;
    if i >= packed.shape(0) * packed.shape(1) * packed.shape(2) { terminate!(); }
    let row = i / packed.shape(2); let c = i % packed.shape(2);
    let destination = row * output.stride(0) + none * output.stride(1) + c * output.stride(2);
    output[destination] = packed[row * packed.stride(0) + c * packed.stride(2)];
}
fn empty(like: &CubeTensor, shape: impl Into<Shape>) -> CubeTensor { CubeBackend::float_empty(shape.into(), &like.device, like.dtype.into()) }
fn grid(like: &CubeTensor, count: usize) -> CubeCount {
    let (max_x, max_y, _) = like.client.properties().hardware.max_cube_count;
    let blocks = count.div_ceil(256); let x = blocks.min(max_x.min(u16::MAX as u32) as usize);
    let y = blocks.div_ceil(x); assert!(y <= max_y as usize);
    CubeCount::Static(x as u32, y as u32, 1)
}
fn features(input: CubeTensor, queries: CubeTensor, bucket: &Bucket) -> CubeTensor {
    let output = empty(&input, [bucket.groups, bucket.queries, input.shape()[2]]);
    let client = input.client.clone(); let dtype = dtype_to_storage_type(input.dtype);
    let address = crate::cube_address::circuit_address_type([&input, &queries, &output]);
    pack_features::launch(&client, grid(&input, output.shape().num_elements()), CubeDim::new_1d(256), address,
        input.into_tensor_arg(), queries.into_tensor_arg(), output.clone().into_tensor_arg(), bucket.q_offset, dtype);
    output
}
fn weights(input: CubeTensor, queries: CubeTensor, tokens: CubeTensor, bucket: &Bucket) -> CubeTensor {
    let output = empty(&input, [bucket.groups, bucket.queries, bucket.tokens]);
    let client = input.client.clone(); let dtype = dtype_to_storage_type(input.dtype);
    let address = crate::cube_address::circuit_address_type([&input, &queries, &tokens, &output]);
    pack_weights::launch(&client, grid(&input, output.shape().num_elements()), CubeDim::new_1d(256), address,
        input.into_tensor_arg(), queries.into_tensor_arg(), tokens.into_tensor_arg(), output.clone().into_tensor_arg(), bucket.q_offset, bucket.t_offset, dtype);
    output
}
impl DocumentProductOps for CubeBackend {
    fn document_product(a: CubeTensor, b: CubeTensor, packed_source:CubeTensor, queries: CubeTensor, tokens: CubeTensor, rows: CubeTensor, spec: Arc<ProductSpec>, kind: usize) -> CubeTensor {
        let x = a.shape(); let y = b.shape();
        let shape = match kind { SCORE => [x[0], x[1], y[1]], EXPECT => [x[0], x[1], y[2]], SOURCE_ADJOINT => [x[0], y[2], x[2]], _ => unreachable!() };
        let output = Self::float_zeros(Shape::new(shape), &a.device, a.dtype.into());
        if output.shape().num_elements() == 0 { return output; }
        for bucket in &spec.buckets {
            let source=|| {
                let first=bucket.t_offset as isize;
                let end=first+(bucket.groups*bucket.tokens) as isize;
                let hidden=packed_source.shape()[1];
                let slice=Self::float_slice(packed_source.clone(),&[Slice::new(first,Some(end),1),Slice::new(0,None,1)]);
                Self::float_reshape(slice,Shape::new([bucket.groups,bucket.tokens,hidden]))
            };
            let packed = match kind {
                SCORE => Self::float_matmul(features(a.clone(), queries.clone(), bucket), Self::float_swap_dims(source(), 1, 2)),
                EXPECT => Self::float_matmul(weights(a.clone(), queries.clone(), tokens.clone(), bucket), source()),
                SOURCE_ADJOINT => Self::float_matmul(Self::float_swap_dims(weights(b.clone(), queries.clone(), tokens.clone(), bucket), 1, 2), features(a.clone(), queries.clone(), bucket)),
                _ => unreachable!(),
            };
            let client = a.client.clone(); let dtype = dtype_to_storage_type(a.dtype);
            let address = crate::cube_address::circuit_address_type([&packed, &queries, &tokens, &rows, &output]);
            scatter_product::launch(&client, grid(&a, packed.shape().num_elements()), CubeDim::new_1d(256), address,
                packed.into_tensor_arg(), queries.clone().into_tensor_arg(), tokens.clone().into_tensor_arg(), rows.clone().into_tensor_arg(), output.clone().into_tensor_arg(),
                bucket.q_offset, bucket.t_offset, bucket.row_offset, spec.none, kind, dtype);
        }
        if kind == SOURCE_ADJOINT && y[2] > spec.none && x[1] > 0 {
            let only_none = Self::float_slice(b, &[Slice::new(0, None, 1), Slice::new(0, None, 1), Slice::new(spec.none as isize, Some((spec.none + 1) as isize), 1)]);
            let gradient = Self::float_matmul(Self::float_swap_dims(only_none, 1, 2), a.clone());
            let client = a.client.clone(); let dtype = dtype_to_storage_type(a.dtype);
            let address = crate::cube_address::circuit_address_type([&gradient, &output]);
            scatter_none::launch(&client, grid(&a, gradient.shape().num_elements()), CubeDim::new_1d(256), address, gradient.into_tensor_arg(), output.clone().into_tensor_arg(), spec.none, dtype);
        }
        output
    }
}
impl<B: Backend + DocumentProductOps, C: CheckpointStrategy> DocumentProductOps for Autodiff<B, C> {
    fn document_product(a: FloatTensor<Self>, b: FloatTensor<Self>, packed_source:FloatTensor<Self>, queries: IntTensor<Self>, tokens: IntTensor<Self>, rows: IntTensor<Self>, spec: Arc<ProductSpec>, kind: usize) -> FloatTensor<Self> {
        #[derive(Debug)] struct ProductBackward;
        impl<B: Backend + DocumentProductOps> Backward<B, 2> for ProductBackward {
            type State = (FloatTensor<B>, FloatTensor<B>, FloatTensor<B>, IntTensor<B>, IntTensor<B>, IntTensor<B>, Arc<ProductSpec>, usize);
            fn backward(self, ops: Ops<Self::State, 2>, grads: &mut Gradients, _checkpointer: &mut Checkpointer) {
                let gradient = grads.consume::<B>(&ops.node);
                let (a,b,packed_source,queries,tokens,rows,spec,kind)=ops.state;
                if let Some(parent) = &ops.parents[0] {
                    let (left, right, mode) = match kind {
                        SCORE => (gradient.clone(), b.clone(), EXPECT),
                        EXPECT => (gradient.clone(), b.clone(), SCORE),
                        _ => unreachable!(),
                    };
                    grads.register::<B>(parent.id, B::document_product(left,right,packed_source.clone(),queries.clone(), tokens.clone(), rows.clone(), spec.clone(), mode));
                }
                if let Some(parent) = &ops.parents[1] {
                    let (left, right, mode) = match kind {
                        SCORE => (a, gradient, SOURCE_ADJOINT),
                        EXPECT => (gradient, a, SOURCE_ADJOINT),
                        _ => unreachable!(),
                    };
                    grads.register::<B>(parent.id, B::document_product(left,right,packed_source,queries, tokens, rows, spec, mode));
                }
            }
        }
        let parents = [a.node(), b.node()]; let a = a.into_primitive(); let b = b.into_primitive();
        let packed_source=packed_source.into_primitive();
        let output = B::document_product(a.clone(),b.clone(),packed_source.clone(),queries.clone(),tokens.clone(),rows.clone(),spec.clone(),kind);
        match ProductBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep) => prep.finish((a,b,packed_source,queries,tokens,rows,spec,kind),output),
            OpsKind::UnTracked(prep) => prep.finish(output),
        }
    }
}
