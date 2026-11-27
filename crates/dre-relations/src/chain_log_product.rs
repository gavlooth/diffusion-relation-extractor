//! Range-safe log matrix products without a host read or a larger GEMM.
//!
//! Write A=exp(a-left), B=exp(b-right), so both factors lie in [0,1]. A term
//! lost when either factor or their product flushes is smaller than the least
//! normal f32, u. With V values, the missing shifted mass is at most V*u.
//! Thus a computed mass P > V*u/f32::EPSILON has relative range loss below
//! machine epsilon. Ordinary rounding of exp/GEMM is unchanged. Otherwise a
//! device kernel evaluates that output's joint log-sum-exp, not a mass floor.
//! No epsilon is added to a mass or normaliser. Empty support remains -infinity.
//!
//! The same split applies to both adjoints. Safe outputs use the two ordinary
//! GEMMs; unsafe outputs contribute d*exp(a+b-N) directly. Row/column minima
//! let the correction kernels skip their inner loops on the ordinary path.
use burn::backend::{AutodiffBackend, Backend, DispatchKindConversion, DispatchTensor, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients,
        ops::{Backward, Ops, OpsKind}}, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Shape, Tensor};
use crate::chain_kernels::{finite_shift, safe_log};

fn threshold(values: usize) -> f32 { values as f32 * (f32::MIN_POSITIVE / f32::EPSILON) }

#[backend_extension(Cube, NdArray: cfg(any(test, feature="cpu-oracle")), Autodiff)]
trait LogProductOps: Backend {
    fn log_product(a: FloatTensor<Self>, b: FloatTensor<Self>, counted: bool) -> FloatTensor<Self>;
    fn log_product_adjoints(a: FloatTensor<Self>, b: FloatTensor<Self>, d: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
}
fn repair_meta(_a: &TensorSpec, b: &TensorSpec, _mass: &TensorSpec, ordinary: &TensorSpec, _left: &TensorSpec, _right: &TensorSpec, counted: &bool) -> TensorSpec {
    TensorSpec::new(Shape::new([ordinary.shape[0], ordinary.shape[1], b.shape[2] * if *counted {2} else {1}]), ordinary.dtype)
}
fn correction_meta(_a: &TensorSpec, _b: &TensorSpec, _mass: &TensorSpec, _total: &TensorSpec,
    _d: &TensorSpec, seed: &TensorSpec, _minimum: &TensorSpec, _left: &bool) -> TensorSpec { seed.clone() }
#[backend_extension(Cube, NdArray: cfg(any(test, feature="cpu-oracle")), Fusion)]
trait RepairOps: Backend {
    #[fusion(meta=repair_meta)]
    fn repair(a: FloatTensor<Self>, b: FloatTensor<Self>, mass: FloatTensor<Self>, ordinary: FloatTensor<Self>,
        left: FloatTensor<Self>, right: FloatTensor<Self>, counted: bool) -> FloatTensor<Self>;
    #[fusion(meta=correction_meta)]
    fn correction(a: FloatTensor<Self>, b: FloatTensor<Self>, mass: FloatTensor<Self>, total: FloatTensor<Self>,
        d: FloatTensor<Self>, seed: FloatTensor<Self>, minimum: FloatTensor<Self>, left: bool) -> FloatTensor<Self>;
}

struct Shifted { a: Tensor<3>, b: Tensor<3>, mass: Tensor<3>, left: Tensor<3>, right: Tensor<3> }
impl Shifted {
    fn new(a: &Tensor<3>, b: &Tensor<3>) -> Self {
        let ([documents, rows, values], columns)=(a.dims(), b.dims()[2]);
        if [documents, rows, values, columns].contains(&0) {
            let device=a.device();
            return Self { a:Tensor::zeros(a.dims(), &device), b:Tensor::zeros(b.dims(), &device),
                mass:Tensor::zeros([documents, rows, columns], &device),
                left:Tensor::full([documents, rows, 1], f32::NEG_INFINITY, &device), right:Tensor::full([documents, 1, columns], f32::NEG_INFINITY, &device) };
        }
        let left=a.clone().max_dim(2);
        let right=b.clone().max_dim(1);
        let (a,b)=((a.clone()-finite_shift(left.clone())).exp(),(b.clone()-finite_shift(right.clone())).exp());
        let mass=a.clone().matmul(b.clone());
        Self {a,b,mass,left,right}
    }
    fn total(&self, a: Tensor<3>, b: Tensor<3>, counted: bool) -> Tensor<3> {
        let ordinary=safe_log(self.mass.clone())+self.left.clone()+self.right.clone();
        Tensor::from_dispatch(<burn::backend::Dispatch as RepairOps>::repair(
            a.into_dispatch(), b.into_dispatch(), self.mass.clone().into_dispatch(), ordinary.into_dispatch(),
            self.left.clone().into_dispatch(), self.right.clone().into_dispatch(), counted))
    }
}
fn primitive<B: Backend, const D: usize>(tensor: Tensor<D>) -> FloatTensor<B> where DispatchTensor: DispatchKindConversion<B> {
    tensor.try_into_primitive::<B>().expect("the log product's plain-device backend")
}
fn evaluate<B: Backend>(a: FloatTensor<B>, b: FloatTensor<B>, counted: bool) -> FloatTensor<B>
    where DispatchTensor: DispatchKindConversion<B> {
    let (a,b)=(Tensor::<3>::from_primitive::<B>(a),Tensor::<3>::from_primitive::<B>(b));
    primitive::<B,3>(Shifted::new(&a,&b).total(a,b,counted))
}
fn adjoints<B: Backend>(a: FloatTensor<B>, b: FloatTensor<B>, d: FloatTensor<B>) -> (FloatTensor<B>,FloatTensor<B>)
    where DispatchTensor: DispatchKindConversion<B> {
    let (a,b,d)=(Tensor::<3>::from_primitive::<B>(a),Tensor::<3>::from_primitive::<B>(b),Tensor::<3>::from_primitive::<B>(d));
    if a.dims().contains(&0)||b.dims().contains(&0) {
        let device=a.device();
        return (primitive::<B,3>(Tensor::zeros(a.dims(),&device)),primitive::<B,3>(Tensor::zeros(b.dims(),&device)));
    }
    let shifted=Shifted::new(&a,&b);
    let unsafe_output=shifted.mass.clone().lower_equal_elem(threshold(a.dims()[2]));
    // These entries are excluded, not clamped: their exact shares are added below.
    let ratio=(d.clone()/shifted.mass.clone().mask_fill(unsafe_output.clone(),1.0)).mask_fill(unsafe_output,0.0);
    let left=shifted.a.clone()*ratio.clone().matmul(shifted.b.clone().swap_dims(1,2));
    let right=shifted.b.clone()*shifted.a.clone().swap_dims(1,2).matmul(ratio);
    let total=shifted.total(a.clone(),b.clone(),false);
    let correction=|seed:Tensor<3>,axis,left|Tensor::<3>::from_dispatch(<burn::backend::Dispatch as RepairOps>::correction(
        a.clone().into_dispatch(),b.clone().into_dispatch(),shifted.mass.clone().into_dispatch(),total.clone().into_dispatch(),
        d.clone().into_dispatch(),seed.into_dispatch(),shifted.mass.clone().min_dim(axis).into_dispatch(),left));
    (primitive::<B,3>(correction(left,2,true)),primitive::<B,3>(correction(right,1,false)))
}
macro_rules! product_backend {
    ($backend:ty) => {
        impl LogProductOps for $backend {
            fn log_product(a:FloatTensor<Self>,b:FloatTensor<Self>,counted:bool)->FloatTensor<Self>{evaluate::<Self>(a,b,counted)}
            fn log_product_adjoints(a:FloatTensor<Self>,b:FloatTensor<Self>,d:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>){adjoints::<Self>(a,b,d)}
        }
    }
}
product_backend!(burn::backend::Cube);
#[cfg(any(test,feature="cpu-oracle"))]
product_backend!(burn::backend::NdArray);

impl<B:Backend+LogProductOps,C:CheckpointStrategy> LogProductOps for Autodiff<B,C> {
    fn log_product(a:FloatTensor<Self>,b:FloatTensor<Self>,counted:bool)->FloatTensor<Self> {
        assert!(!counted,"repair counts are a plain-device test diagnostic");
        #[derive(Debug)] struct ProductBackward;
        impl<B:Backend+LogProductOps> Backward<B,2> for ProductBackward {
            type State=(FloatTensor<B>,FloatTensor<B>);
            fn backward(self,ops:Ops<Self::State,2>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let d=grads.consume::<B>(&ops.node);
                let (a,b)=ops.state;
                let (da,db)=B::log_product_adjoints(a,b,d);
                if let Some(parent)=&ops.parents[0]{grads.register::<B>(parent.id,da);}
                if let Some(parent)=&ops.parents[1]{grads.register::<B>(parent.id,db);}
            }
        }
        let parents=[a.node(),b.node()];
        let (a,b)=(a.into_primitive(),b.into_primitive());
        let output=B::log_product(a.clone(),b.clone(),false);
        match ProductBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((a,b),output),
            OpsKind::UnTracked(prep)=>prep.finish(output),
        }
    }
    fn log_product_adjoints(a:FloatTensor<Self>,b:FloatTensor<Self>,d:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>) {
        let (a,b)=B::log_product_adjoints(Self::inner(a),Self::inner(b),Self::inner(d));
        (Self::from_inner(a),Self::from_inner(b))
    }
}

#[cube(launch,address_type="dynamic")]
fn repair_kernel(a:&View<f32>,b:&View<f32>,mass:&View<f32>,ordinary:&View<f32>,left:&View<f32>,right:&View<f32>,
    output:&mut View<f32>,limit:f32,#[comptime] counted:bool) {
    let index=ABSOLUTE_POS as usize;
    let rows=a.shape(1);let columns=b.shape(2);
    if index>=a.shape(0)*rows*columns{terminate!();}
    let z=index%columns;let q=(index/columns)%rows;let doc=index/(rows*columns);
    let at=doc*mass.stride(0)+q*mass.stride(1)+z*mass.stride(2);
    let destination=doc*output.stride(0)+q*output.stride(1)+z*output.stride(2);
    let unsafe_output=mass[at]<=limit;
    let mut value=ordinary[doc*ordinary.stride(0)+q*ordinary.stride(1)+z*ordinary.stride(2)];
    if unsafe_output {
        // The shifts already identify empty support: do not scan V for each state.
        value=f32::cast_from(f32::NEG_INFINITY);
        if left[doc*left.stride(0)+q*left.stride(1)]!=f32::cast_from(f32::NEG_INFINITY)
            &&right[doc*right.stride(0)+z*right.stride(2)]!=f32::cast_from(f32::NEG_INFINITY) {
            let ab=doc*a.stride(0)+q*a.stride(1);let bb=doc*b.stride(0)+z*b.stride(2);
            let mut top=f32::cast_from(f32::NEG_INFINITY);
            for v in 0..a.shape(2) {
                let term=a[ab+v*a.stride(2)]+b[bb+v*b.stride(1)];
                if term>top||term!=term{top=term;}
            }
            value=top;
            if top>f32::cast_from(f32::NEG_INFINITY)&&top<f32::cast_from(f32::INFINITY) {
                // A long tail can matter collectively while each term is below one ulp
                // of the leading mass. Keep its rounding residual in the rare reduction.
                let mut sum=0.0f32;let mut rounding=0.0f32;
                for v in 0..a.shape(2) {
                    let term=(a[ab+v*a.stride(2)]+b[bb+v*b.stride(1)]-top).exp();
                    let corrected=term-rounding;
                    let next=sum+corrected;
                    rounding=(next-sum)-corrected;
                    sum=next;
                }
                value=top+sum.ln();
            }
        }
    }
    output[destination]=value;
    if comptime!(counted){
        let counted_destination=destination+columns*output.stride(2);
        output[counted_destination]=f32::cast_from(unsafe_output);
    }
}
#[cube(launch,address_type="dynamic")]
fn correction_kernel(a:&View<f32>,b:&View<f32>,mass:&View<f32>,total:&View<f32>,d:&View<f32>,seed:&View<f32>,
    minimum:&View<f32>,output:&mut View<f32>,limit:f32,#[comptime] left:bool) {
    let index=ABSOLUTE_POS as usize;
    if index>=seed.shape(0)*seed.shape(1)*seed.shape(2){terminate!();}
    let last=index%seed.shape(2);let middle=(index/seed.shape(2))%seed.shape(1);let doc=index/(seed.shape(1)*seed.shape(2));
    let destination=doc*output.stride(0)+middle*output.stride(1)+last*output.stride(2);
    let mut value=seed[doc*seed.stride(0)+middle*seed.stride(1)+last*seed.stride(2)];
    let mut min_at=doc*minimum.stride(0);
    if comptime!(left){min_at+=middle*minimum.stride(1);}else{min_at+=last*minimum.stride(2);}
    if minimum[min_at]<=limit {
        // The seed may dominate many individually sub-ulp shares; retain their residual too.
        let mut rounding=0.0f32;
        let mut v=middle;let mut extent=a.shape(1);
        if comptime!(left){v=last;extent=b.shape(2);}
        for other in 0..extent {
            let mut q=other;let mut z=last;
            if comptime!(left){q=middle;z=other;}
            let at=doc*mass.stride(0)+q*mass.stride(1)+z*mass.stride(2);
            let n=total[doc*total.stride(0)+q*total.stride(1)+z*total.stride(2)];
            if mass[at]<=limit&&n>f32::cast_from(f32::NEG_INFINITY) {
                let term=a[doc*a.stride(0)+q*a.stride(1)+v*a.stride(2)]+b[doc*b.stride(0)+v*b.stride(1)+z*b.stride(2)];
                let share=d[doc*d.stride(0)+q*d.stride(1)+z*d.stride(2)]*(term-n).exp();
                let corrected=share-rounding;
                let next=value+corrected;
                rounding=(next-value)-corrected;
                value=next;
            }
        }
    }
    output[destination]=value;
}
fn grid(like:&CubeTensor,count:usize)->CubeCount {
    let (max_x,max_y,_)=like.client.properties().hardware.max_cube_count;
    let blocks=count.div_ceil(256);let x=blocks.min(max_x.min(u16::MAX as u32) as usize);
    let y=blocks.div_ceil(x);assert!(y<=max_y as usize);
    CubeCount::Static(x as u32,y as u32,1)
}
impl RepairOps for CubeBackend {
    fn repair(a:CubeTensor,b:CubeTensor,mass:CubeTensor,ordinary:CubeTensor,left:CubeTensor,right:CubeTensor,counted:bool)->CubeTensor {
        let shape=mass.shape();let count=shape.num_elements();
        let reuse=!counted&&ordinary.can_mut()&&ordinary.is_nonoverlapping();
        let output=if reuse{ordinary.clone()}else{
            Self::float_empty(Shape::new([shape[0],shape[1],shape[2]*if counted{2}else{1}]),&a.device,a.dtype.into())
        };
        if count>0 {
            let address=crate::cube_address::circuit_address_type([&a,&b,&mass,&ordinary,&left,&right,&output]);
            // Declare input/output sharing to CubeCL, rather than binding the buffer twice.
            // https://docs.rs/cubecl-core/0.11.1/cubecl_core/frontend/enum.TensorArg.html#method.into_alias
            let output_arg=output.clone().into_tensor_arg();
            let output_arg=if reuse{output_arg.into_alias(3)}else{output_arg};
            repair_kernel::launch(&a.client,grid(&a,count),CubeDim::new_1d(256),address,
                a.clone().into_tensor_arg(),b.into_tensor_arg(),mass.into_tensor_arg(),ordinary.into_tensor_arg(),
                left.into_tensor_arg(),right.into_tensor_arg(),output_arg,threshold(a.shape()[2]),counted);
        }
        output
    }
    fn correction(a:CubeTensor,b:CubeTensor,mass:CubeTensor,total:CubeTensor,d:CubeTensor,seed:CubeTensor,minimum:CubeTensor,left:bool)->CubeTensor {
        let reuse=seed.can_mut()&&seed.is_nonoverlapping();
        let output=if reuse{seed.clone()}else{Self::float_empty(seed.shape(),&a.device,a.dtype.into())};
        let count=seed.shape().num_elements();
        if count>0 {
            let address=crate::cube_address::circuit_address_type([&a,&b,&mass,&total,&d,&seed,&minimum,&output]);
            let output_arg=output.clone().into_tensor_arg();
            let output_arg=if reuse{output_arg.into_alias(5)}else{output_arg};
            correction_kernel::launch(&a.client,grid(&a,count),CubeDim::new_1d(256),address,
                a.clone().into_tensor_arg(),b.into_tensor_arg(),mass.into_tensor_arg(),total.into_tensor_arg(),d.into_tensor_arg(),
                seed.into_tensor_arg(),minimum.into_tensor_arg(),output_arg,threshold(a.shape()[2]),left);
        }
        output
    }
}

#[cfg(any(test,feature="cpu-oracle"))]
impl RepairOps for burn::backend::NdArray {
    fn repair(a:FloatTensor<Self>,b:FloatTensor<Self>,mass:FloatTensor<Self>,ordinary:FloatTensor<Self>,left:FloatTensor<Self>,right:FloatTensor<Self>,counted:bool)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let (NdArrayTensor::F32(a),NdArrayTensor::F32(b),NdArrayTensor::F32(mass),NdArrayTensor::F32(ordinary),NdArrayTensor::F32(left),NdArrayTensor::F32(right))=(&a,&b,&mass,&ordinary,&left,&right) else{panic!("FP32 log products");};
        let (a,b,mass,ordinary,left,right)=(a.view(),b.view(),mass.view(),ordinary.view(),left.view(),right.view());
        let (docs,rows,values,columns)=(a.shape()[0],a.shape()[1],a.shape()[2],b.shape()[2]);
        let width=columns*if counted{2}else{1};let mut output=vec![0.0f32;docs*rows*width];
        for doc in 0..docs {for q in 0..rows {for z in 0..columns {
            let unsafe_output=mass[[doc,q,z]]<=threshold(values);
            let mut value=ordinary[[doc,q,z]];
            if unsafe_output {
                value=f32::NEG_INFINITY;
                if left[[doc,q,0]]!=f32::NEG_INFINITY&&right[[doc,0,z]]!=f32::NEG_INFINITY {
                    // Independent f64 scalar oracle for the device's streaming reduction.
                    let term=|v|f64::from(a[[doc,q,v]])+f64::from(b[[doc,v,z]]);
                    let top=(0..values).map(term).fold(f64::NEG_INFINITY,|top,x|if top.is_nan(){top}else if x.is_nan(){x}else{top.max(x)});
                    value=if top.is_finite(){(top+(0..values).map(|v|(term(v)-top).exp()).sum::<f64>().ln()) as f32}else{top as f32};
                }
            }
            output[(doc*rows+q)*width+z]=value;
            if counted{output[(doc*rows+q)*width+columns+z]=f32::from(u8::from(unsafe_output));}
        }}}
        Self::float_from_data(burn::tensor::TensorData::new(output,[docs,rows,width]),&burn::backend::ndarray::NdArrayDevice::Cpu)
    }
    fn correction(a:FloatTensor<Self>,b:FloatTensor<Self>,mass:FloatTensor<Self>,total:FloatTensor<Self>,d:FloatTensor<Self>,seed:FloatTensor<Self>,minimum:FloatTensor<Self>,left:bool)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let (NdArrayTensor::F32(a),NdArrayTensor::F32(b),NdArrayTensor::F32(mass),NdArrayTensor::F32(total),NdArrayTensor::F32(d),NdArrayTensor::F32(seed),NdArrayTensor::F32(minimum))=(&a,&b,&mass,&total,&d,&seed,&minimum) else{panic!("FP32 log product adjoints");};
        let (a,b,mass,total,d,seed,minimum)=(a.view(),b.view(),mass.view(),total.view(),d.view(),seed.view(),minimum.view());
        let shape=seed.shape().to_vec();let mut output=Vec::with_capacity(seed.len());let values=a.shape()[2];
        for doc in 0..shape[0] {for middle in 0..shape[1] {for last in 0..shape[2] {
            let mut value=f64::from(seed[[doc,middle,last]]);
            let min=if left{minimum[[doc,middle,0]]}else{minimum[[doc,0,last]]};
            if min<=threshold(values) {
                let (v,extent)=if left{(last,b.shape()[2])}else{(middle,a.shape()[1])};
                for other in 0..extent {
                    let (q,z)=if left{(middle,other)}else{(other,last)};let n=total[[doc,q,z]];
                    if mass[[doc,q,z]]<=threshold(values)&&n>f32::NEG_INFINITY {
                        value+=f64::from(d[[doc,q,z]])*(f64::from(a[[doc,q,v]])+f64::from(b[[doc,v,z]])-f64::from(n)).exp();
                    }
                }
            }
            output.push(value as f32);
        }}}
        Self::float_from_data(burn::tensor::TensorData::new(output,shape),&burn::backend::ndarray::NdArrayDevice::Cpu)
    }
}

pub(crate) fn log_product(a:Tensor<3>,b:Tensor<3>)->Tensor<3> {
    assert_eq!(a.dtype(),burn::tensor::DType::F32,"log products require FP32");
    assert_eq!(b.dtype(),burn::tensor::DType::F32,"log products require FP32");
    Tensor::from_dispatch(<burn::backend::Dispatch as LogProductOps>::log_product(a.into_dispatch(),b.into_dispatch(),false))
}
pub(crate) fn log_product_derivative(a:Tensor<3>,b:Tensor<3>,d:Tensor<3>)->(Tensor<3>,Tensor<3>) {
    assert_eq!(a.dtype(),burn::tensor::DType::F32,"log products require FP32");
    assert_eq!(b.dtype(),burn::tensor::DType::F32,"log products require FP32");
    let (a,b)=<burn::backend::Dispatch as LogProductOps>::log_product_adjoints(a.into_dispatch(),b.into_dispatch(),d.into_dispatch());
    (Tensor::from_dispatch(a),Tensor::from_dispatch(b))
}
#[cfg(test)]
#[path="chain_log_product_tests.rs"]
mod tests;
