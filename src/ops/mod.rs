//! Shared MLX op helpers used across the forward pass.
//!
//! Convention: **activations flow in f32**; weights are stored f16. `linear` casts the
//! activation to f16 for the matmul (MLX accumulates in f32) and returns f32. Everything
//! else (norms, softmax, the delta-net recurrence) runs in f32 for correctness.
//!
//! Mirrors the ggml ops in llama.cpp's `qwen35.cpp` / `delta-net-base.cpp`.

use mlx_rs::{Array, Dtype, StreamOrDevice, ops};

pub mod attention;
pub mod delta;
pub mod rope;

/// Force an array into a contiguous row-major layout.
///
/// Needed before `as_slice` on transposed / strided views (mlx-rs's `as_slice`
/// returns the raw buffer, ignoring strides). mlx-rs doesn't expose `contiguous`,
/// so we call the MLX C API directly via mlx-sys.
pub fn contiguous(a: &Array) -> Array {
    unsafe {
        let mut ptr = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_contiguous(
            &mut ptr as *mut _,
            a.as_ptr(),
            false,
            StreamOrDevice::default().as_ref().as_ptr(),
        );
        if status == 0 {
            Array::from_ptr(ptr)
        } else {
            mlx_sys::mlx_array_free(ptr);
            panic!("mlx_contiguous failed");
        }
    }
}

/// Cast to f32 (no-op if already f32).
pub fn f32(x: &Array) -> Array {
    if x.dtype() == Dtype::Float32 {
        x.clone()
    } else {
        x.as_type::<f32>().unwrap()
    }
}

/// Linear projection `y = x @ W^T` (no bias), returning f32.
///
/// Weights are stored in ggml ne=[in, out] order → MLX shape [out, in] (row-major).
/// We transpose to [in, out] and matmul in the weight's dtype (f16), then upcast to f32.
pub fn linear(x: &Array, w: &Array) -> Array {
    let wt = w.transpose_axes(&[1, 0]).unwrap(); // [out, in] -> [in, out]
    let xc = x.as_type::<half::f16>().unwrap();
    let y = xc.matmul(&wt).unwrap();
    f32(&y)
}

/// RMSNorm over the last axis: `x / sqrt(mean(x^2) + eps) * weight`. Runs in f32.
pub fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Array {
    let x = f32(x);
    let sq = x.square().unwrap();
    let mean = ops::mean_axis(&sq, -1, Some(true)).unwrap(); // [..., 1]
    let denom = ops::add(&mean, &Array::from_f32(eps))
        .unwrap()
        .sqrt()
        .unwrap();
    let normed = ops::divide(&x, &denom).unwrap();
    ops::multiply(&normed, &f32(weight)).unwrap()
}

/// L2-normalize along the last axis: `x / sqrt(sum(x^2) + eps)`. Matches `ggml_l2_norm`.
pub fn l2_norm(x: &Array, eps: f32) -> Array {
    let x = f32(x);
    let sq = x.square().unwrap();
    let sum = ops::sum_axis(&sq, -1, Some(true)).unwrap();
    let denom = ops::add(&sum, &Array::from_f32(eps))
        .unwrap()
        .sqrt()
        .unwrap();
    ops::divide(&x, &denom).unwrap()
}

/// SiLU activation (f32).
pub fn silu(x: &Array) -> Array {
    let x = f32(x);
    let s = mlx_rs::nn::sigmoid(&x).unwrap();
    ops::multiply(&x, &s).unwrap()
}

/// Sigmoid (f32).
pub fn sigmoid(x: &Array) -> Array {
    mlx_rs::nn::sigmoid(&f32(x)).unwrap()
}

/// Softplus (f32): log(1 + exp(x)).
pub fn softplus(x: &Array) -> Array {
    mlx_rs::nn::softplus(&f32(x)).unwrap()
}

/// SwiGLU FFN: `down(silu(gate(h)) * up(h))`.
pub fn swiglu_ffn(
    h: &Array,
    gate_w: &crate::model::Weight,
    up_w: &crate::model::Weight,
    down_w: &crate::model::Weight,
) -> Array {
    let gate = gate_w.matmul(h);
    let up = up_w.matmul(h);
    let act = ops::multiply(&silu(&gate), &up).unwrap();
    down_w.matmul(&act)
}
