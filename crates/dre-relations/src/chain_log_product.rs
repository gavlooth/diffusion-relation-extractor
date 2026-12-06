//! Range-safe log matrix products without a host read or a larger GEMM.
//!
//! Write A=exp(a-left), B=exp(b-right), so both factors lie in [0,1]. A term
//! lost when either factor or their product flushes is smaller than the least
//! normal f32, u. With V values, the missing shifted mass is at most V*u.
//! Thus a computed mass P > V*u/f32::EPSILON has relative range loss below
//! machine epsilon, and its value is ln P + left + right as before. Ordinary
//! rounding of exp/GEMM is unchanged. Otherwise the same device kernel
//! evaluates that output's joint log-sum-exp, not a mass floor. No epsilon is
//! added to a mass or normaliser. Empty support remains -infinity.
//!
//! The same split applies to both adjoints. Safe outputs use the two ordinary
//! GEMMs; unsafe outputs contribute d*exp(a+b-N) directly, in the kernel that
//! forms each side's product. Row/column minima let that kernel skip its inner
//! loop on the ordinary path.
use burn::backend::{AutodiffBackend, Backend, DispatchKindConversion, DispatchTensor, TensorMetadata, backend_extension,
    autodiff::{Autodiff, checkpoint::{base::Checkpointer, strategy::CheckpointStrategy}, grads::Gradients,
        ops::{Backward, Ops, OpsKind}}, fusion::custom::TensorSpec, ops::FloatTensorOps,
    tensor::FloatTensor, wgpu::{CubeBackend, CubeTensor}};
use burn::cubecl::prelude::*;
use burn::cubecl::frontend::Tensor as View;
use burn::prelude::{Shape, Tensor};
use crate::chain_kernels::finite_shift;

pub(crate) fn threshold(values: usize) -> f32 { values as f32 * (f32::MIN_POSITIVE / f32::EPSILON) }

#[backend_extension(Cube, NdArray: cfg(any(test, feature="cpu-oracle")), Autodiff)]
trait LogProductOps: Backend {
    fn log_product(a: FloatTensor<Self>, b: FloatTensor<Self>, counted: bool) -> FloatTensor<Self>;
    fn log_product_adjoints(a: FloatTensor<Self>, b: FloatTensor<Self>, d: FloatTensor<Self>) -> (FloatTensor<Self>, FloatTensor<Self>);
    fn log_product_adjoints_with_total(a: FloatTensor<Self>, b: FloatTensor<Self>, d: FloatTensor<Self>, total: FloatTensor<Self>)
        -> (FloatTensor<Self>, FloatTensor<Self>);
}
fn repair_meta(_a: &TensorSpec, b: &TensorSpec, mass: &TensorSpec, _left: &TensorSpec, _right: &TensorSpec, counted: &bool) -> TensorSpec {
    TensorSpec::new(Shape::new([mass.shape[0], mass.shape[1], b.shape[2] * if *counted {2} else {1}]), mass.dtype)
}
fn correction_meta(_a: &TensorSpec, _b: &TensorSpec, _mass: &TensorSpec, _total: &TensorSpec, _d: &TensorSpec,
    factor: &TensorSpec, _gemm: &TensorSpec, _minimum: &TensorSpec, _left: &bool) -> TensorSpec { factor.clone() }
// `repair`: the log product `[D,Q,S]` from the shifted `mass` `[D,Q,S]` and its shifts `left` `[D,Q,1]`, `right`
// `[D,1,S]`; with `counted` `[D,Q,2S]`, the second half flagging the outputs taken off the shifted path (tests).
// `correction`: one side's adjoint, `factor · gemm` plus the exact shares of the outputs taken off the shifted
// path; `left` is ∂/∂a `[D,Q,V]` with `minimum` the mass's row minima `[D,Q,1]`, otherwise ∂/∂b `[D,V,S]` with
// its column minima `[D,1,S]`.
#[backend_extension(Cube, NdArray: cfg(any(test, feature="cpu-oracle")), Fusion)]
trait RepairOps: Backend {
    #[fusion(meta=repair_meta)]
    fn repair(a: FloatTensor<Self>, b: FloatTensor<Self>, mass: FloatTensor<Self>, left: FloatTensor<Self>, right: FloatTensor<Self>,
        counted: bool) -> FloatTensor<Self>;
    #[fusion(meta=correction_meta)]
    fn correction(a: FloatTensor<Self>, b: FloatTensor<Self>, mass: FloatTensor<Self>, total: FloatTensor<Self>, d: FloatTensor<Self>,
        factor: FloatTensor<Self>, gemm: FloatTensor<Self>, minimum: FloatTensor<Self>, left: bool) -> FloatTensor<Self>;
}

/// A fixed right operand shared by plain-device products throughout a chain sweep.
#[derive(Debug, Clone)]
pub(crate) struct LogProductRight { log:Tensor<3>, shifted:Tensor<3>, top:Tensor<3> }
impl LogProductRight {
    pub fn new(log:Tensor<3>)->Self {
        let top=log.clone().max_dim(1);
        let shifted=(log.clone()-finite_shift(top.clone())).exp();
        Self {log,shifted,top}
    }

    pub fn product(&self, left:Tensor<3>)->Tensor<3> {
        let top=left.clone().max_dim(2);
        let mass=(left.clone()-finite_shift(top.clone())).exp().matmul(self.shifted.clone());
        repair_product(left,self.log.clone(),mass,top,self.top.clone(),false)
    }
}

fn repair_product(a:Tensor<3>,b:Tensor<3>,mass:Tensor<3>,left:Tensor<3>,right:Tensor<3>,counted:bool)->Tensor<3> {
    Tensor::from_dispatch(<burn::backend::Dispatch as RepairOps>::repair(
        a.into_dispatch(),b.into_dispatch(),mass.into_dispatch(),left.into_dispatch(),right.into_dispatch(),counted))
}

/// The shifted factors A `[D,Q,V]`, B `[D,V,S]`, their product and the row and column maxima (−∞ on empty support).
struct Shifted { a: Tensor<3>, b: Tensor<3>, mass: Tensor<3>, left: Tensor<3>, right: Tensor<3> }
impl Shifted {
    fn new(a: &Tensor<3>, b: &Tensor<3>) -> Self {
        let ([documents, rows, values], columns)=(a.dims(), b.dims()[2]);
        if [documents, rows, values, columns].contains(&0) {
            let device=a.device();
            return Self { a:Tensor::zeros(a.dims(), &device), b:Tensor::zeros(b.dims(), &device),
                mass:Tensor::zeros([documents, rows, columns], &device),
                left:Tensor::full([documents, rows, 1], f32::NEG_INFINITY, &device),
                right:Tensor::full([b.dims()[0], 1, columns], f32::NEG_INFINITY, &device) };
        }
        let left=a.clone().max_dim(2);
        let right=b.clone().max_dim(1);
        let (a,b)=((a.clone()-finite_shift(left.clone())).exp(),(b.clone()-finite_shift(right.clone())).exp());
        let mass=a.clone().matmul(b.clone());
        Self {a,b,mass,left,right}
    }
    fn total(&self, a: Tensor<3>, b: Tensor<3>, counted: bool) -> Tensor<3> {
        repair_product(a,b,self.mass.clone(),self.left.clone(),self.right.clone(),counted)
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
fn adjoints<B: Backend>(a: FloatTensor<B>, b: FloatTensor<B>, d: FloatTensor<B>, known_total: Option<FloatTensor<B>>)
    -> (FloatTensor<B>,FloatTensor<B>)
    where DispatchTensor: DispatchKindConversion<B> {
    let (a,b,d)=(Tensor::<3>::from_primitive::<B>(a),Tensor::<3>::from_primitive::<B>(b),Tensor::<3>::from_primitive::<B>(d));
    if a.dims().contains(&0)||b.dims().contains(&0) {
        let device=a.device();
        return (primitive::<B,3>(Tensor::zeros(a.dims(),&device)),primitive::<B,3>(Tensor::zeros(b.dims(),&device)));
    }
    let shifted=Shifted::new(&a,&b);
    let unsafe_output=shifted.mass.clone().lower_equal_elem(threshold(a.dims()[2]));
    // These entries are excluded, not clamped: `correction` adds their exact shares.
    let ratio=(d.clone()/shifted.mass.clone().mask_fill(unsafe_output.clone(),1.0)).mask_fill(unsafe_output,0.0);
    let total=known_total.map(Tensor::<3>::from_primitive::<B>).unwrap_or_else(||shifted.total(a.clone(),b.clone(),false));
    // A shifted zero can still have finite log mass after repair. Only skip
    // outputs with no support or no incoming adjoint in the correction scan.
    let inactive = total.clone().equal_elem(f32::NEG_INFINITY).bool_or(d.clone().equal_elem(0.0));
    let active_mass = shifted.mass.clone().mask_fill(inactive, f32::INFINITY);
    let side=|factor:Tensor<3>,gemm:Tensor<3>,axis,left|Tensor::<3>::from_dispatch(<burn::backend::Dispatch as RepairOps>::correction(
        a.clone().into_dispatch(),b.clone().into_dispatch(),shifted.mass.clone().into_dispatch(),total.clone().into_dispatch(),
        d.clone().into_dispatch(),factor.into_dispatch(),gemm.into_dispatch(),active_mass.clone().min_dim(axis).into_dispatch(),left));
    let left=side(shifted.a.clone(),ratio.clone().matmul(shifted.b.clone().swap_dims(1,2)),2,true);
    let right=side(shifted.b.clone(),shifted.a.clone().swap_dims(1,2).matmul(ratio),1,false);
    (primitive::<B,3>(left),primitive::<B,3>(right))
}
macro_rules! product_backend {
    ($backend:ty) => {
        impl LogProductOps for $backend {
            fn log_product(a:FloatTensor<Self>,b:FloatTensor<Self>,counted:bool)->FloatTensor<Self>{evaluate::<Self>(a,b,counted)}
            fn log_product_adjoints(a:FloatTensor<Self>,b:FloatTensor<Self>,d:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>){adjoints::<Self>(a,b,d,None)}
            fn log_product_adjoints_with_total(a:FloatTensor<Self>,b:FloatTensor<Self>,d:FloatTensor<Self>,total:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>){adjoints::<Self>(a,b,d,Some(total))}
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
            type State=(FloatTensor<B>,FloatTensor<B>,FloatTensor<B>);
            fn backward(self,ops:Ops<Self::State,2>,grads:&mut Gradients,_checkpointer:&mut Checkpointer) {
                let d=grads.consume::<B>(&ops.node);
                let (a,b,output)=ops.state;
                let (da,db)=B::log_product_adjoints_with_total(a,b,d,output);
                if let Some(parent)=&ops.parents[0]{grads.register::<B>(parent.id,da);}
                if let Some(parent)=&ops.parents[1]{grads.register::<B>(parent.id,db);}
            }
        }
        let parents=[a.node(),b.node()];
        let (a,b)=(a.into_primitive(),b.into_primitive());
        let output=B::log_product(a.clone(),b.clone(),false);
        match ProductBackward.prepare::<C>(parents).compute_bound().stateful() {
            OpsKind::Tracked(prep)=>prep.finish((a,b,output.clone()),output),
            OpsKind::UnTracked(prep)=>prep.finish(output),
        }
    }
    fn log_product_adjoints(a:FloatTensor<Self>,b:FloatTensor<Self>,d:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>) {
        let (a,b)=B::log_product_adjoints(Self::inner(a),Self::inner(b),Self::inner(d));
        (Self::from_inner(a),Self::from_inner(b))
    }
    fn log_product_adjoints_with_total(a:FloatTensor<Self>,b:FloatTensor<Self>,d:FloatTensor<Self>,total:FloatTensor<Self>)->(FloatTensor<Self>,FloatTensor<Self>) {
        let (a,b)=B::log_product_adjoints_with_total(Self::inner(a),Self::inner(b),Self::inner(d),Self::inner(total));
        (Self::from_inner(a),Self::from_inner(b))
    }
}

#[cube(launch,address_type="dynamic")]
fn repair_kernel(a:&View<f32>,b:&View<f32>,mass:&View<f32>,left:&View<f32>,right:&View<f32>,
    output:&mut View<f32>,limit:f32,#[comptime] counted:bool) {
    let index=ABSOLUTE_POS as usize;
    let rows=a.shape(1);let columns=b.shape(2);
    if index>=a.shape(0)*rows*columns{terminate!();}
    let z=index%columns;let q=(index/columns)%rows;let doc=index/(rows*columns);
    let shifted=mass[doc*mass.stride(0)+q*mass.stride(1)+z*mass.stride(2)];
    let row=left[doc*left.stride(0)+q*left.stride(1)];
    let table_doc=if b.shape(0)==1usize {0usize} else {doc};
    let column=right[table_doc*right.stride(0)+z*right.stride(2)];
    let destination=doc*output.stride(0)+q*output.stride(1)+z*output.stride(2);
    let unsafe_output=shifted<=limit;
    // The shifts already identify empty support: do not scan V for each state.
    let mut value=f32::cast_from(f32::NEG_INFINITY);
    if unsafe_output {
        if row!=f32::cast_from(f32::NEG_INFINITY)&&column!=f32::cast_from(f32::NEG_INFINITY) {
            let ab=doc*a.stride(0)+q*a.stride(1);let bb=table_doc*b.stride(0)+z*b.stride(2);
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
    } else {
        // The shifted product, as it was before the repair existed.
        value=shifted.ln()+row+column;
    }
    output[destination]=value;
    if comptime!(counted){
        let counted_destination=destination+columns*output.stride(2);
        output[counted_destination]=f32::cast_from(unsafe_output);
    }
}
#[cube(launch,address_type="dynamic")]
fn correction_kernel(a:&View<f32>,b:&View<f32>,mass:&View<f32>,total:&View<f32>,d:&View<f32>,factor:&View<f32>,gemm:&View<f32>,
    minimum:&View<f32>,output:&mut View<f32>,limit:f32,#[comptime] left:bool) {
    let index=ABSOLUTE_POS as usize;
    if index>=factor.shape(0)*factor.shape(1)*factor.shape(2){terminate!();}
    let last=index%factor.shape(2);let middle=(index/factor.shape(2))%factor.shape(1);let doc=index/(factor.shape(1)*factor.shape(2));
    let destination=doc*output.stride(0)+middle*output.stride(1)+last*output.stride(2);
    // The shifted product's share, as it was before the repair existed.
    let mut value=factor[doc*factor.stride(0)+middle*factor.stride(1)+last*factor.stride(2)]
        *gemm[doc*gemm.stride(0)+middle*gemm.stride(1)+last*gemm.stride(2)];
    let mut min_at=doc*minimum.stride(0);
    if comptime!(left){min_at+=middle*minimum.stride(1);}else{min_at+=last*minimum.stride(2);}
    if minimum[min_at]<=limit {
        // Hoist the loop-invariant operand (`a[doc,q,v]` for `left`, `b[doc,v,z]` otherwise):
        // when it is -∞ every share in the loop is 0, so masked tokens/relations skip the scan.
        let mut fixed=b[doc*b.stride(0)+middle*b.stride(1)+last*b.stride(2)];
        if comptime!(left){fixed=a[doc*a.stride(0)+middle*a.stride(1)+last*a.stride(2)];}
        if fixed>f32::cast_from(f32::NEG_INFINITY) {
            // That share may dominate many individually sub-ulp ones; retain their residual too.
            let mut rounding=0.0f32;
            let mut v=middle;let mut extent=a.shape(1);
            if comptime!(left){v=last;extent=b.shape(2);}
            for other in 0..extent {
                let mut q=other;let mut z=last;
                if comptime!(left){q=middle;z=other;}
                let at=doc*mass.stride(0)+q*mass.stride(1)+z*mass.stride(2);
                let n=total[doc*total.stride(0)+q*total.stride(1)+z*total.stride(2)];
                if mass[at]<=limit&&n>f32::cast_from(f32::NEG_INFINITY) {
                    let weight=d[doc*d.stride(0)+q*d.stride(1)+z*d.stride(2)];
                    if weight!=0.0f32 {
                        let mut term=fixed+a[doc*a.stride(0)+q*a.stride(1)+v*a.stride(2)];
                        if comptime!(left){term=fixed+b[doc*b.stride(0)+v*b.stride(1)+z*b.stride(2)];}
                        let share=weight*(term-n).exp();
                        let corrected=share-rounding;
                        let next=value+corrected;
                        rounding=(next-value)-corrected;
                        value=next;
                    }
                }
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
    fn repair(a:CubeTensor,b:CubeTensor,mass:CubeTensor,left:CubeTensor,right:CubeTensor,counted:bool)->CubeTensor {
        let shape=mass.shape();let count=shape.num_elements();
        let output=Self::float_empty(Shape::new([shape[0],shape[1],shape[2]*if counted{2}else{1}]),&a.device,a.dtype.into());
        if count>0 {
            let address=crate::cube_address::circuit_address_type([&a,&b,&mass,&left,&right,&output]);
            repair_kernel::launch(&a.client,grid(&a,count),CubeDim::new_1d(256),address,
                a.clone().into_tensor_arg(),b.into_tensor_arg(),mass.into_tensor_arg(),left.into_tensor_arg(),right.into_tensor_arg(),
                output.clone().into_tensor_arg(),threshold(a.shape()[2]),counted);
        }
        output
    }
    fn correction(a:CubeTensor,b:CubeTensor,mass:CubeTensor,total:CubeTensor,d:CubeTensor,factor:CubeTensor,gemm:CubeTensor,
        minimum:CubeTensor,left:bool)->CubeTensor {
        let output=Self::float_empty(factor.shape(),&a.device,a.dtype.into());
        let count=factor.shape().num_elements();
        if count>0 {
            let address=crate::cube_address::circuit_address_type([&a,&b,&mass,&total,&d,&factor,&gemm,&minimum,&output]);
            correction_kernel::launch(&a.client,grid(&a,count),CubeDim::new_1d(256),address,
                a.clone().into_tensor_arg(),b.into_tensor_arg(),mass.into_tensor_arg(),total.into_tensor_arg(),d.into_tensor_arg(),
                factor.into_tensor_arg(),gemm.into_tensor_arg(),minimum.into_tensor_arg(),output.clone().into_tensor_arg(),
                threshold(a.shape()[2]),left);
        }
        output
    }
}

#[cfg(any(test,feature="cpu-oracle"))]
impl RepairOps for burn::backend::NdArray {
    fn repair(a:FloatTensor<Self>,b:FloatTensor<Self>,mass:FloatTensor<Self>,left:FloatTensor<Self>,right:FloatTensor<Self>,counted:bool)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let (NdArrayTensor::F32(a),NdArrayTensor::F32(b),NdArrayTensor::F32(mass),NdArrayTensor::F32(left),NdArrayTensor::F32(right))=(&a,&b,&mass,&left,&right) else{panic!("FP32 log products");};
        let (a,b,mass,left,right)=(a.view(),b.view(),mass.view(),left.view(),right.view());
        let (docs,rows,values,columns)=(a.shape()[0],a.shape()[1],a.shape()[2],b.shape()[2]);
        let width=columns*if counted{2}else{1};let mut output=vec![0.0f32;docs*rows*width];
        for doc in 0..docs {for q in 0..rows {for z in 0..columns {
            let table_doc=if b.shape()[0]==1 {0}else{doc};
            let (shifted,row,column)=(mass[[doc,q,z]],left[[doc,q,0]],right[[table_doc,0,z]]);
            let unsafe_output=shifted<=threshold(values);
            let value=if !unsafe_output {shifted.ln()+row+column}
                else if row==f32::NEG_INFINITY||column==f32::NEG_INFINITY {f32::NEG_INFINITY}
                else {
                    // Independent f64 scalar oracle for the device's streaming reduction.
                    let term=|v|f64::from(a[[doc,q,v]])+f64::from(b[[table_doc,v,z]]);
                    let top=(0..values).map(term).fold(f64::NEG_INFINITY,|top,x|if top.is_nan(){top}else if x.is_nan(){x}else{top.max(x)});
                    if top.is_finite(){(top+(0..values).map(|v|(term(v)-top).exp()).sum::<f64>().ln()) as f32}else{top as f32}
                };
            output[(doc*rows+q)*width+z]=value;
            if counted{output[(doc*rows+q)*width+columns+z]=f32::from(u8::from(unsafe_output));}
        }}}
        Self::float_from_data(burn::tensor::TensorData::new(output,[docs,rows,width]),&burn::backend::ndarray::NdArrayDevice::Cpu)
    }
    fn correction(a:FloatTensor<Self>,b:FloatTensor<Self>,mass:FloatTensor<Self>,total:FloatTensor<Self>,d:FloatTensor<Self>,factor:FloatTensor<Self>,
        gemm:FloatTensor<Self>,minimum:FloatTensor<Self>,left:bool)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let (NdArrayTensor::F32(a),NdArrayTensor::F32(b),NdArrayTensor::F32(mass),NdArrayTensor::F32(total),NdArrayTensor::F32(d),NdArrayTensor::F32(factor),NdArrayTensor::F32(gemm),NdArrayTensor::F32(minimum))=(&a,&b,&mass,&total,&d,&factor,&gemm,&minimum) else{panic!("FP32 log product adjoints");};
        let (a,b,mass,total,d,factor,gemm,minimum)=(a.view(),b.view(),mass.view(),total.view(),d.view(),factor.view(),gemm.view(),minimum.view());
        let shape=factor.shape().to_vec();let mut output=Vec::with_capacity(factor.len());let values=a.shape()[2];
        for doc in 0..shape[0] {for middle in 0..shape[1] {for last in 0..shape[2] {
            let mut value=f64::from(factor[[doc,middle,last]]*gemm[[doc,middle,last]]);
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

/// log Σ_v exp(a[d,q,v] + b[d,v,z]) `[D,Q,S]` for a `[D,Q,V]` and b `[D,V,S]`, over f32's whole range.
pub(crate) fn log_product(a:Tensor<3>,b:Tensor<3>)->Tensor<3> {
    assert_eq!(a.dtype(),burn::tensor::DType::F32,"log products require FP32");
    assert_eq!(b.dtype(),burn::tensor::DType::F32,"log products require FP32");
    Tensor::from_dispatch(<burn::backend::Dispatch as LogProductOps>::log_product(a.into_dispatch(),b.into_dispatch(),false))
}
/// ∂/∂a `[D,Q,V]` and ∂/∂b `[D,V,S]` of Σ_{q,z} d[q,z] · log_product(a, b)[q,z]: each value's share
/// e^{a + b − log_product} of state z, weighted by d and summed.
pub(crate) fn log_product_derivative(a:Tensor<3>,b:Tensor<3>,d:Tensor<3>)->(Tensor<3>,Tensor<3>) {
    assert_eq!(a.dtype(),burn::tensor::DType::F32,"log products require FP32");
    assert_eq!(b.dtype(),burn::tensor::DType::F32,"log products require FP32");
    let (a,b)=<burn::backend::Dispatch as LogProductOps>::log_product_adjoints(a.into_dispatch(),b.into_dispatch(),d.into_dispatch());
    (Tensor::from_dispatch(a),Tensor::from_dispatch(b))
}
/// Adjoints of an already evaluated log product. Use the same event and table
/// that supplied `total` so small shifted masses use their saved log total.
pub(crate) fn log_product_derivative_with_total(a:Tensor<3>,b:Tensor<3>,d:Tensor<3>,total:Tensor<3>)->(Tensor<3>,Tensor<3>) {
    assert_eq!(a.dtype(),burn::tensor::DType::F32,"log products require FP32");
    assert_eq!(b.dtype(),burn::tensor::DType::F32,"log products require FP32");
    let (a,b)=<burn::backend::Dispatch as LogProductOps>::log_product_adjoints_with_total(
        a.into_dispatch(),b.into_dispatch(),d.into_dispatch(),total.into_dispatch());
    (Tensor::from_dispatch(a),Tensor::from_dispatch(b))
}
/// The log of `log_product_derivative`'s ∂/∂a for log weights: log Σ_z e^{log_d[d,q,z]} e^{a[d,q,v] +
/// b[d,v,z] − log_product(a,b)[d,q,z]} `[D,Q,V]`. Each value's share is summed over z in log space, so
/// a value keeps its log mass however far below f32's range it lies; −∞ only where it has none.
pub(crate) fn log_product_masses(a:Tensor<3>,b:Tensor<3>,log_d:Tensor<3>)->Tensor<3> {
    let total=log_product(a.clone(),b.clone());
    log_product_masses_with_total(a,b,log_d,total)
}

/// Log value masses with the saved total of this exact event and table.
pub(crate) fn log_product_masses_with_total(a:Tensor<3>,b:Tensor<3>,log_d:Tensor<3>,total:Tensor<3>)->Tensor<3> {
    // A state without support carries no mass: its weight stays −∞, never −∞ − (−∞).
    let weight=(log_d-finite_shift(total.clone())).mask_fill(total.equal_elem(f32::NEG_INFINITY),f32::NEG_INFINITY);
    a+log_product(weight,b.swap_dims(1,2))
}
#[cfg(test)]
#[path="chain_log_product_tests.rs"]
mod tests;
