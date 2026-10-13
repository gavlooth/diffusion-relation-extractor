# Burn 0.22 CubeCL extension pattern

The M0 spike in `crates/dre-attention/src/spike.rs` is the concrete implementation: two float inputs and one integer scale, tuple output, CubeCL launch, Fusion registration, and handwritten Autodiff. Each tuple output has its own backward node; both outputs therefore contribute gradients to the float inputs.

The extension and Fusion metadata callback use this form:

```rust
fn spike_meta(a: &TensorSpec, _b: &TensorSpec, rows: &TensorSpec)
    -> (TensorSpec, TensorSpec)
{
    (a.clone(), TensorSpec::new(rows.shape.clone(), a.dtype))
}

#[backend_extension(Cube, Autodiff, Fusion)]
pub trait SpikeOps: Backend {
    #[fusion(meta = spike_meta)]
    fn spike(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
        scale: IntTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
```

The `CubeBackend` implementation allocates results with `FloatTensorOps`, converts each `CubeTensor` using `into_tensor_arg()`, then calls the generated CubeCL launch. For this CubeCL release, kernel tensor parameters are `cubecl::frontend::Tensor<T>` (not Burn's dimension-parameterized `burn::Tensor<D>`), and one-dimensional dispatch uses `CubeCount::new_1d(...)`.

The Autodiff implementation captures two float parent nodes and saves the input primitives plus integer scale. It defines a separate `Backward<B, 2>` for each tuple member, each consuming its own output gradient. For `out[r,c] = a[r,c] + b[r,c] * scale[r]`, the main-output derivatives are `dA=dOut`, `dB=dOut*scale[:,None]`; the row-sum derivatives broadcast `dSum[:,None]` before applying the same formulas. Integer inputs have no gradient parent.

The public tensor wrapper converts at the dispatch boundary:

```rust
let (out, sums) = <Dispatch as SpikeOps>::spike(
    a.into_dispatch(), b.into_dispatch(), scale.into_dispatch(),
);
(burn::Tensor::from_dispatch(out), burn::Tensor::from_dispatch(sums))
```

Ordinary tensor operations may appear before and after this wrapper call; Fusion represents the custom operation as an extension node between them. The `custom_op_spike` test exercises the tuple outputs and both backward paths on the Vulkan device.
