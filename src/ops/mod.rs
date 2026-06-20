//! Shared MLX op helpers used across the forward pass.
//!
//! These wrap mlx-rs calls into the exact semantics the qwen35 architecture needs,
//! mirroring the ggml ops in llama.cpp's `qwen35.cpp` / `delta-net-base.cpp`.

use half::f16;
use mlx_rs::{ops, Array, StreamOrDevice};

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

/// Linear projection `y = x @ W^T` (no bias).
///
/// Weights are stored in ggml ne=[in, out] order, which becomes MLX shape [out, in]
/// (row-major). We transpose to [in, out] for the matmul. MLX handles the strided
/// (transposed) weight natively — no copy.
pub fn linear(x: &Array, w: &Array) -> Array {
    let wt = w.transpose_axes(&[1, 0]).unwrap(); // [out, in] -> [in, out]
    x.matmul(&wt).unwrap()
}

/// RMSNorm: `x / sqrt(mean(x^2) + eps) * weight`.
///
/// `x` shape [..., d], `weight` shape [d]. Reduces over the last axis with keep_dims so the
/// denominator broadcasts as [..., 1], and weight [d] broadcasts against [..., d] (numpy rules).
pub fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Array {
    let sq = x.square().unwrap();
    let mean = ops::mean_axis(&sq, -1, Some(true)).unwrap(); // [..., 1]
    let eps_arr = Array::from_f32(eps);
    let denom = ops::add(&mean, &eps_arr).unwrap().sqrt().unwrap();
    let normed = ops::divide(x, &denom).unwrap();
    ops::multiply(&normed, weight).unwrap()
}

/// L2-normalize along the last axis: `x / sqrt(sum(x^2) + eps)`.
pub fn l2_norm(x: &Array, eps: f32) -> Array {
    let sq = x.square().unwrap();
    let sum = ops::sum_axis(&sq, -1, Some(true)).unwrap(); // [..., 1]
    let eps_arr = Array::from_f32(eps);
    let denom = ops::add(&sum, &eps_arr).unwrap().sqrt().unwrap();
    ops::divide(x, &denom).unwrap()
}

/// Gated norm: `rmsnorm(x, weight) * silu(gate)`.
pub fn gated_norm(x: &Array, weight: &Array, gate: &Array, eps: f32) -> Array {
    let normed = rms_norm(x, weight, eps);
    let g = mlx_rs::nn::silu(gate).unwrap();
    ops::multiply(&normed, &g).unwrap()
}

/// SiLU activation.
pub fn silu(x: &Array) -> Array {
    mlx_rs::nn::silu(x).unwrap()
}

/// Sigmoid.
pub fn sigmoid(x: &Array) -> Array {
    mlx_rs::nn::sigmoid(x).unwrap()
}

/// Softplus.
pub fn softplus(x: &Array) -> Array {
    mlx_rs::nn::softplus(x).unwrap()
}

/// Convert an f32 slice to an f16 MLX array with the given shape.
pub fn f32_to_f16_array(data: &[f32], shape: &[i32]) -> Array {
    let v: Vec<f16> = data.iter().map(|x| f16::from_f32(*x)).collect();
    Array::from_slice(&v, shape)
}
