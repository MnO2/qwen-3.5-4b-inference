//! Stateful causal short-conv + autoregressive Gated-DeltaNet recurrence.
//!
//! Ported 1:1 from llama.cpp `delta-net-base.cpp::build_delta_net_autoregressive` and the
//! `ggml_ssm_conv` short-conv. We run the recurrence **token-by-token** for both prefill and
//! decode (correctness-first; the chunked parallel form is a Phase-3 optimization).
//!
//! State carried across tokens (per recurrent layer, per session):
//!   - `conv_state`: [d_conv-1=3, conv_channels=8192]
//!   - `ssm_state` : [num_v_heads=32, d_state=128 (Dk), head_v_dim=128 (Dv)]

use mlx_rs::{Array, ops};

use crate::model::HyperParams;

/// Process `qkv_mixed` [T, conv_channels] through conv + delta-net, updating the carried states
/// in place. Returns the core delta output [T, num_v_heads, head_v_dim] (pre gated-norm).
///
/// - `g`, `beta`: [T, num_v_heads]  (gate = softplus(alpha+dt)*ssm_a ; beta = sigmoid(...))
/// - `conv_kernel`: [conv_channels, d_conv]  (MLX-reversed ggml ne=[d_conv, conv_channels])
#[allow(clippy::too_many_arguments)]
pub fn recurrent_core(
    qkv_mixed: &Array, // [T, 8192]
    g: &Array,         // [T, 32]
    beta: &Array,      // [T, 32]
    conv_kernel: &Array,
    conv_state: &mut Array, // [3, 8192]
    ssm_state: &mut Array,  // [32, 128, 128]
    hp: &HyperParams,
) -> Array {
    use mlx_rs::ops::indexing::*;

    let t = qkv_mixed.shape()[0];
    let key_dim = hp.key_dim() as i32; // 2048
    let value_dim = hp.value_dim() as i32; // 4096
    let dk = hp.d_state as i32; // 128
    let n_k = hp.num_k_heads() as i32; // 16
    let n_v = hp.num_v_heads() as i32; // 32
    let dv = hp.head_v_dim() as i32; // 128
    let inv_sqrt_dk = 1.0f32 / (hp.d_state as f32).sqrt();

    let g_exp_all = g.exp().unwrap(); // [T, 32]

    let mut outs: Vec<Array> = Vec::with_capacity(t as usize);
    for ti in 0..t {
        // ---- causal short-conv (depthwise, kernel 4) ----
        let x_t = qkv_mixed.index((ti..ti + 1, ..)); // [1, 8192]
        let window = ops::concatenate_axis(&[conv_state.clone(), x_t], 0).unwrap(); // [4, 8192]
        // out[c] = sum_k window[k,c] * kernel[c,k]
        let wt = window.transpose_axes(&[1, 0]).unwrap(); // [8192, 4]
        let conv_out =
            ops::sum_axis(&ops::multiply(&wt, conv_kernel).unwrap(), 1, Some(false)).unwrap(); // [8192]
        let conv_silu = super::silu(&conv_out); // [8192]
        // update conv_state := last (d_conv-1) rows of window
        *conv_state = window.index((1.., ..));

        // split into q,k,v and reshape to heads
        let q_c = conv_silu.index(0..key_dim).reshape(&[n_k, dk]).unwrap(); // [16,128]
        let k_c = conv_silu
            .index(key_dim..key_dim * 2)
            .reshape(&[n_k, dk])
            .unwrap();
        let v_c = conv_silu
            .index(key_dim * 2..key_dim * 2 + value_dim)
            .reshape(&[n_v, dv])
            .unwrap(); // [32,128]
        // L2-normalize q,k over head_dim
        let q_n = super::l2_norm(&q_c, hp.rms_eps);
        let k_n = super::l2_norm(&k_c, hp.rms_eps);
        // repeat 16 -> 32 by tiling (v-head h uses k-head h%16)
        let q_h = ops::concatenate_axis(&[q_n.clone(), q_n], 0).unwrap(); // [32,128]
        let k_h = ops::concatenate_axis(&[k_n.clone(), k_n], 0).unwrap();

        // ---- autoregressive gated delta rule (all heads vectorized) ----
        let q_s = ops::multiply(&q_h, &Array::from_f32(inv_sqrt_dk)).unwrap(); // [32,128]
        let g_t = g_exp_all
            .index((ti..ti + 1, ..))
            .reshape(&[n_v, 1, 1])
            .unwrap(); // [32,1,1]
        let beta_t = beta.index((ti..ti + 1, ..)).reshape(&[n_v, 1]).unwrap(); // [32,1]

        // S = S * exp(g)
        *ssm_state = ops::multiply(&*ssm_state, &g_t).unwrap(); // [32,128,128]
        // kv_mem = sum_i S[h,i,j]*k[h,i]  -> [32,128(Dv)]
        let k_exp = k_h.expand_dims(2).unwrap(); // [32,128,1]
        let kv_mem =
            ops::sum_axis(&ops::multiply(&*ssm_state, &k_exp).unwrap(), 1, Some(false)).unwrap(); // [32,128]
        // delta = (v - kv_mem) * beta
        let delta = ops::multiply(&ops::subtract(&v_c, &kv_mem).unwrap(), &beta_t).unwrap(); // [32,128]
        // S += k ⊗ delta  (k[h,i]*delta[h,j])
        let outer = ops::multiply(&k_exp, &delta.expand_dims(1).unwrap()).unwrap(); // [32,128,128]
        *ssm_state = ops::add(&*ssm_state, &outer).unwrap();
        // o = sum_i S[h,i,j]*q[h,i] -> [32,128]
        let q_exp = q_s.expand_dims(2).unwrap(); // [32,128,1]
        let o =
            ops::sum_axis(&ops::multiply(&*ssm_state, &q_exp).unwrap(), 1, Some(false)).unwrap(); // [32,128]

        // keep the lazy graph bounded: evaluate carried state + output each step
        ssm_state.eval().unwrap();
        conv_state.eval().unwrap();
        outs.push(o);
    }

    let stacked = ops::stack_axis(&outs, 0).unwrap(); // [T, 32, 128]
    stacked.eval().unwrap();
    stacked
}
