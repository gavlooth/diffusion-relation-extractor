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
//! GEMMs; unsafe outputs contribute d*exp(a+b-N) directly. Row and column
//! minima skip the direct sum when all active shares use the GEMMs.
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
fn repair_meta(_a: &TensorSpec, b: &TensorSpec, mass: &TensorSpec, _left: &TensorSpec, _right: &TensorSpec,
    counted: &bool, _saved: &bool) -> TensorSpec {
    TensorSpec::new(Shape::new([mass.shape[0], mass.shape[1], b.shape[2] * if *counted {2} else {1}]), mass.dtype)
}
fn correction_meta(_a: &TensorSpec, _b: &TensorSpec, _mass: &TensorSpec, _total: &TensorSpec, _d: &TensorSpec,
    factor: &TensorSpec, _gemm: &TensorSpec, _minimum: &TensorSpec, _left: &bool) -> TensorSpec { factor.clone() }
// `repair`: the log product `[D,Q,S]` from the shifted `mass` `[D,Q,S]` and its shifts `left` `[D,Q,1]`, `right`
// `[D,1,S]`; with `counted` `[D,Q,2S]`, the second half flags repaired outputs (tests). With
// `saved`, the input is a saved log total and the output is its log mass after shifting.
// `correction`: one side's adjoint, `factor · gemm` plus the exact shares removed
// from the shifted path. `mass` is zero for a share to repair and infinity otherwise.
// Its row minima `[D,Q,1]` serve ∂/∂a, and its column minima `[D,1,S]` serve ∂/∂b.
#[backend_extension(Cube, NdArray: cfg(any(test, feature="cpu-oracle")), Fusion)]
trait RepairOps: Backend {
    #[fusion(meta=repair_meta)]
    fn repair(a: FloatTensor<Self>, b: FloatTensor<Self>, mass: FloatTensor<Self>, left: FloatTensor<Self>, right: FloatTensor<Self>,
        counted: bool, saved: bool) -> FloatTensor<Self>;
    #[fusion(meta=correction_meta)]
    fn correction(a: FloatTensor<Self>, b: FloatTensor<Self>, mass: FloatTensor<Self>, total: FloatTensor<Self>, d: FloatTensor<Self>,
        factor: FloatTensor<Self>, gemm: FloatTensor<Self>, minimum: FloatTensor<Self>, left: bool) -> FloatTensor<Self>;
}

/// A fixed right operand shared by plain-device products throughout a chain sweep.
#[derive(Debug, Clone)]
pub(crate) struct LogProductRight { log:Tensor<3>, shifted:Tensor<3>, top:Tensor<3> }

pub(crate) struct LogProductParts {
    pub a: Tensor<3>,
    pub b: Tensor<3>,
    pub mass: Tensor<3>,
    pub left: Tensor<3>,
    pub right: Tensor<3>,
}

impl LogProductParts {
    pub(crate) fn recover(self) -> Tensor<3> {
        repair_product(self.a,self.b,self.mass,self.left,self.right,false,false)
    }
}

impl LogProductRight {
    pub fn new(log:Tensor<3>)->Self {
        let top=log.clone().max_dim(1);
        let shifted=(log.clone()-finite_shift(top.clone())).exp();
        Self {log,shifted,top}
    }

    pub(crate) fn prepare(&self, a:Tensor<3>)->LogProductParts {
        let left=a.clone().max_dim(2);
        let mass=(a.clone()-finite_shift(left.clone())).exp().matmul(self.shifted.clone());
        LogProductParts{a,b:self.log.clone(),mass,left,right:self.top.clone()}
    }
}

fn repair_product(a:Tensor<3>,b:Tensor<3>,mass:Tensor<3>,left:Tensor<3>,right:Tensor<3>,counted:bool,saved:bool)->Tensor<3> {
    Tensor::from_dispatch(<burn::backend::Dispatch as RepairOps>::repair(
        a.into_dispatch(),b.into_dispatch(),mass.into_dispatch(),left.into_dispatch(),right.into_dispatch(),counted,saved))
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
        repair_product(a,b,self.mass.clone(),self.left.clone(),self.right.clone(),counted,false)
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
    let ([documents, rows, values], [tables, _, states])=(a.dims(),b.dims());
    debug_assert!(tables==1 || tables==documents);
    let limit=threshold(values);
    let (a_factor, b_factor, ratio, unsafe_output, total)=match known_total {
        Some(total)=>{
            let total=Tensor::<3>::from_primitive::<B>(total);
            let (left,right)=(a.clone().max_dim(2),b.clone().max_dim(1));
            let a_factor=(a.clone()-finite_shift(left.clone())).exp();
            let b_factor=(b.clone()-finite_shift(right.clone())).exp();
            let scaled=repair_product(a.clone(),b.clone(),total.clone(),left,right,false,true);
            let unsafe_output=scaled.clone().lower_equal_elem(limit.ln()+inverse_accuracy());
            let ratio=d.clone()*scaled.mask_fill(unsafe_output.clone(),0.0).neg().exp();
            (a_factor,b_factor,ratio,unsafe_output,total)
        }
        None=>{
            let shifted=Shifted::new(&a,&b);
            let unsafe_output=shifted.mass.clone().lower_equal_elem(limit);
            let total=shifted.total(a.clone(),b.clone(),false);
            let ratio=d.clone()/shifted.mass.mask_fill(unsafe_output.clone(),1.0);
            (shifted.a,shifted.b,ratio,unsafe_output,total)
        }
    };
    // Keep an oversized intermediate out of both GEMMs even if its final share
    // is finite. Each dot product adds at most this many terms with factors ≤ 1.
    let right_terms=if tables==1 {documents*rows} else {rows};
    let max_ratio=f32::MAX / states.max(right_terms) as f32;
    let unsafe_output=unsafe_output.bool_or(ratio.clone().abs().greater_elem(max_ratio));
    let inactive=total.clone().equal_elem(f32::NEG_INFINITY).bool_or(d.clone().equal_elem(0.0));
    let repair=unsafe_output.clone().bool_and(inactive.clone().bool_not());
    let ratio=ratio.mask_fill(unsafe_output.bool_or(inactive),0.0);
    let active_mass=Tensor::<3>::full(total.dims(),f32::INFINITY,&a.device()).mask_fill(repair,0.0);
    let side=|factor:Tensor<3>,gemm:Tensor<3>,axis,left|Tensor::<3>::from_dispatch(<burn::backend::Dispatch as RepairOps>::correction(
        a.clone().into_dispatch(),b.clone().into_dispatch(),active_mass.clone().into_dispatch(),total.clone().into_dispatch(),
        d.clone().into_dispatch(),factor.into_dispatch(),gemm.into_dispatch(),active_mass.clone().min_dim(axis).into_dispatch(),left));
    let left_gemm=ratio.clone().matmul(b_factor.clone().swap_dims(1,2));
    let right_gemm=if tables==1 && documents>1 {
        // A shared table contracts all document rows into one gradient.
        a_factor.clone().reshape([1,documents*rows,values]).swap_dims(1,2)
            .matmul(ratio.reshape([1,documents*rows,states]))
    } else { a_factor.clone().swap_dims(1,2).matmul(ratio) };
    let left=side(a_factor,left_gemm,2,true);
    let right=side(b_factor,right_gemm,1,false);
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

#[cube]
pub(crate) fn repair_entry(a:&View<f32>,b:&View<f32>,mass:&View<f32>,left:&View<f32>,right:&View<f32>,
    doc:usize,q:usize,z:usize,limit:f32,inverse_accuracy:f32,#[comptime] saved:bool)->(f32,bool) {
    let shifted=mass[doc*mass.stride(0)+q*mass.stride(1)+z*mass.stride(2)];
    let row=left[doc*left.stride(0)+q*left.stride(1)];
    let table_doc=if b.shape(0)==1usize {0usize} else {doc};
    let column=right[table_doc*right.stride(0)+z*right.stride(2)];
    let supported=row!=f32::cast_from(f32::NEG_INFINITY)&&column!=f32::cast_from(f32::NEG_INFINITY);
    let mut unsafe_output=shifted<=limit;
    let mut value=f32::cast_from(f32::NEG_INFINITY);
    if comptime!(saved) {
        // Reverse the order of the forward additions before recovering the inverse mass.
        unsafe_output=false;
        if supported&&shifted!=f32::cast_from(f32::NEG_INFINITY) {
            value=(shifted-column)-row;
            // A large common offset can round away most of the shifted log mass.
            let uncertainty=(shifted.abs()+row.abs()+column.abs())*f32::cast_from(f32::EPSILON);
            unsafe_output=uncertainty>inverse_accuracy;
        }
    } else if !unsafe_output {
        value=shifted.ln()+row+column;
    }
    // The shifts already identify empty support. Large-offset inversion and ordinary
    // forward range repair use the same log reduction, in their respective coordinates.
    if unsafe_output&&supported {
        let ab=doc*a.stride(0)+q*a.stride(1);let bb=table_doc*b.stride(0)+z*b.stride(2);
        let mut top=f32::cast_from(f32::NEG_INFINITY);
        for v in 0usize..a.shape(2) {
            let av=a[ab+v*a.stride(2)];let bv=b[bb+v*b.stride(1)];
            let term=if comptime!(saved) {(av-row)+(bv-column)} else {av+bv};
            if term>top||term!=term{top=term;}
        }
        value=top;
        if top>f32::cast_from(f32::NEG_INFINITY)&&top<f32::cast_from(f32::INFINITY) {
            // Keep the rounding residual when collectively significant terms are below one ulp.
            let mut sum=0.0f32;let mut rounding=0.0f32;
            for v in 0usize..a.shape(2) {
                let av=a[ab+v*a.stride(2)];let bv=b[bb+v*b.stride(1)];
                let term=if comptime!(saved) {(av-row)+(bv-column)} else {av+bv};
                let corrected=(term-top).exp()-rounding;
                let next=sum+corrected;
                rounding=(next-sum)-corrected;
                sum=next;
            }
            value=top+sum.ln();
        }
    }
    (value,unsafe_output)
}

#[cube(launch,address_type="dynamic")]
fn repair_kernel(a:&View<f32>,b:&View<f32>,mass:&View<f32>,left:&View<f32>,right:&View<f32>,
    output:&mut View<f32>,limit:f32,inverse_accuracy:f32,#[comptime] counted:bool,#[comptime] saved:bool) {
    let index=ABSOLUTE_POS as usize;
    let rows=a.shape(1);let columns=b.shape(2);
    if index>=a.shape(0)*rows*columns{terminate!();}
    let z=index%columns;let q=(index/columns)%rows;let doc=index/(rows*columns);
    let (value,unsafe_output)=repair_entry(a,b,mass,left,right,doc,q,z,limit,inverse_accuracy,saved);
    let destination=doc*output.stride(0)+q*output.stride(1)+z*output.stride(2);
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
    let shared=b.shape(0)==1usize;
    let table_doc=if shared {0usize} else {doc};
    // A shared right entry receives one contribution from every document.
    let mut keep_document=true;
    if comptime!(!left) {keep_document=!shared;}
    let first=if keep_document {doc} else {0usize};
    let end=if keep_document {doc+1usize} else {a.shape(0)};
    let mut rounding=0.0f32;
    for owner in first..end {
        let min_offset=if comptime!(left) {middle*minimum.stride(1)} else {last*minimum.stride(2)};
        let min_at=owner*minimum.stride(0)+min_offset;
        if minimum[min_at]<=limit {
            let fixed=if comptime!(left) {a[doc*a.stride(0)+middle*a.stride(1)+last*a.stride(2)]}
                else {b[table_doc*b.stride(0)+middle*b.stride(1)+last*b.stride(2)]};
            if fixed>f32::cast_from(f32::NEG_INFINITY) {
                let v=if comptime!(left) {last} else {middle};
                let extent=if comptime!(left) {b.shape(1)} else {a.shape(1)};
                for other in 0usize..extent {
                    let q=if comptime!(left) {middle} else {other};
                    let z=if comptime!(left) {other} else {last};
                    let at=owner*mass.stride(0)+q*mass.stride(1)+z*mass.stride(2);
                    if mass[at]<=limit {
                        let n=total[owner*total.stride(0)+q*total.stride(1)+z*total.stride(2)];
                        let weight=d[owner*d.stride(0)+q*d.stride(1)+z*d.stride(2)];
                        if n>f32::cast_from(f32::NEG_INFINITY)&&weight!=0.0f32 {
                            let term=if comptime!(left) {fixed+b[table_doc*b.stride(0)+z*b.stride(1)+v*b.stride(2)]}
                                else {fixed+a[owner*a.stride(0)+q*a.stride(1)+v*a.stride(2)]};
                            let log_share=term-n;
                            // A share is at most one even when the rounded total is a little low.
                            let share=weight*(if log_share>0.0f32 {0.0f32} else {log_share}).exp();
                            let corrected=share-rounding;
                            let next=value+corrected;
                            rounding=(next-value)-corrected;
                            value=next;
                        }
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
// The inversion combines two rounded additions and two subtractions. Use half
// the square root of unit-scale FP32 precision as its worst tolerated log error.
fn inverse_accuracy()->f32 { f32::EPSILON.sqrt()/2.0 }

impl RepairOps for CubeBackend {
    fn repair(a:CubeTensor,b:CubeTensor,mass:CubeTensor,left:CubeTensor,right:CubeTensor,counted:bool,saved:bool)->CubeTensor {
        let shape=mass.shape();let count=shape.num_elements();
        let output=Self::float_empty(Shape::new([shape[0],shape[1],shape[2]*if counted{2}else{1}]),&a.device,a.dtype.into());
        if count>0 {
            let address=crate::cube_address::circuit_address_type([&a,&b,&mass,&left,&right,&output]);
            repair_kernel::launch(&a.client,grid(&a,count),CubeDim::new_1d(256),address,
                a.clone().into_tensor_arg(),b.into_tensor_arg(),mass.into_tensor_arg(),left.into_tensor_arg(),right.into_tensor_arg(),
                output.clone().into_tensor_arg(),threshold(a.shape()[2]),inverse_accuracy(),counted,saved);
        }
        output
    }
    fn correction(a:CubeTensor,b:CubeTensor,mass:CubeTensor,total:CubeTensor,d:CubeTensor,factor:CubeTensor,gemm:CubeTensor,
        minimum:CubeTensor,left:bool)->CubeTensor {
        let output=Self::float_empty(factor.shape(),&a.device,a.dtype.into());
        let count=factor.shape().num_elements();
        if count>0 {
            // Adjacent left-adjoint threads vary in v. Store the repair's B
            // slice with v contiguous, as for the right adjoint's state axis.
            let b=if left {
                let shape=b.shape();
                let swapped=Self::float_swap_dims(b,1,2);
                let flat=Self::float_reshape(swapped,Shape::new([shape.num_elements()]));
                Self::float_reshape(flat,Shape::new([shape[0],shape[2],shape[1]]))
            } else {b};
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
    fn repair(a:FloatTensor<Self>,b:FloatTensor<Self>,mass:FloatTensor<Self>,left:FloatTensor<Self>,right:FloatTensor<Self>,counted:bool,saved:bool)->FloatTensor<Self> {
        use burn::backend::ndarray::NdArrayTensor;
        let (NdArrayTensor::F32(a),NdArrayTensor::F32(b),NdArrayTensor::F32(mass),NdArrayTensor::F32(left),NdArrayTensor::F32(right))=(&a,&b,&mass,&left,&right) else{panic!("FP32 log products");};
        let (a,b,mass,left,right)=(a.view(),b.view(),mass.view(),left.view(),right.view());
        let (docs,rows,values,columns)=(a.shape()[0],a.shape()[1],a.shape()[2],b.shape()[2]);
        let width=columns*if counted{2}else{1};let mut output=vec![0.0f32;docs*rows*width];
        for doc in 0..docs {for q in 0..rows {for z in 0..columns {
            let table_doc=if b.shape()[0]==1 {0}else{doc};
            let (shifted,row,column)=(mass[[doc,q,z]],left[[doc,q,0]],right[[table_doc,0,z]]);
            let supported=row!=f32::NEG_INFINITY&&column!=f32::NEG_INFINITY;
            let unsafe_output=if saved {
                supported&&shifted!=f32::NEG_INFINITY
                    && (shifted.abs()+row.abs()+column.abs())*f32::EPSILON>inverse_accuracy()
            } else {shifted<=threshold(values)};
            let value=if !unsafe_output {
                if saved && !supported {f32::NEG_INFINITY}
                else if saved {(shifted-column)-row}
                else {shifted.ln()+row+column}
            } else if !supported {f32::NEG_INFINITY}
                else {
                    // Independent f64 scalar oracle for the device's streaming reduction.
                    let term=|v|{
                        let (av,bv)=(f64::from(a[[doc,q,v]]),f64::from(b[[table_doc,v,z]]));
                        if saved {(av-f64::from(row))+(bv-f64::from(column))} else {av+bv}
                    };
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
        let shape=factor.shape().to_vec();let mut output=Vec::with_capacity(factor.len());let limit=threshold(a.shape()[2]);
        for doc in 0..shape[0] {for middle in 0..shape[1] {for last in 0..shape[2] {
            let mut value=f64::from(factor[[doc,middle,last]]*gemm[[doc,middle,last]]);
            let shared=b.shape()[0]==1;
            let table_doc=if shared {0} else {doc};
            let fixed=if left {a[[doc,middle,last]]} else {b[[table_doc,middle,last]]};
            let owners=if !left&&shared {0..a.shape()[0]} else {doc..doc+1};
            if fixed>f32::NEG_INFINITY {for owner in owners {
                let min=if left{minimum[[owner,middle,0]]}else{minimum[[owner,0,last]]};
                if min>limit {continue;}
                let (v,extent)=if left{(last,b.shape()[2])}else{(middle,a.shape()[1])};
                for other in 0..extent {
                    let (q,z)=if left{(middle,other)}else{(other,last)};let n=total[[owner,q,z]];
                    let weight=d[[owner,q,z]];
                    if mass[[owner,q,z]]<=limit&&n>f32::NEG_INFINITY&&weight!=0.0 {
                        let log_share=f64::from(a[[owner,q,v]])+f64::from(b[[table_doc,v,z]])-f64::from(n);
                        let log_share=if log_share>0.0 {0.0} else {log_share};
                        value+=f64::from(weight)*log_share.exp();
                    }
                }
            }}
            output.push(value as f32);
        }}}
        Self::float_from_data(burn::tensor::TensorData::new(output,shape),&burn::backend::ndarray::NdArrayDevice::Cpu)
    }
}

/// log Σ_v exp(a[d,q,v] + b[d,v,z]) `[D,Q,S]` for a `[D,Q,V]` and b `[D,V,S]` or `[1,V,S]`, over f32's whole range.
pub(crate) fn log_product(a:Tensor<3>,b:Tensor<3>)->Tensor<3> {
    assert_eq!(a.dtype(),burn::tensor::DType::F32,"log products require FP32");
    assert_eq!(b.dtype(),burn::tensor::DType::F32,"log products require FP32");
    Tensor::from_dispatch(<burn::backend::Dispatch as LogProductOps>::log_product(a.into_dispatch(),b.into_dispatch(),false))
}
/// ∂/∂a `[D,Q,V]` and ∂/∂b in the table's shape. Each value receives its share
/// e^{a + b − log_product} of state z, weighted by d and summed. A shared table sums all documents.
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
