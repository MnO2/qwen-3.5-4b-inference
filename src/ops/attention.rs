//! GQA causal self-attention for the qwen35 full-attention layers (f32, correctness-first).
//!
//! 16 query heads, 4 KV heads (group size 4), head_dim 256, scale 1/sqrt(256). KV heads are
//! repeat-interleaved 4→16 so query head `h` attends to KV head `h/4`. Matches `build_attn` +
//! the per-head output gate in `qwen35.cpp::build_layer_attn` (the sigmoid gate is applied by
//! the caller, after this returns).

use mlx_rs::{ops, Array};

/// Scaled-dot-product attention with an explicit causal mask.
///
/// - `q`: [T, n_head, head_dim]
/// - `k`, `v`: [Tkv, n_head_kv, head_dim]  (full cache, oldest-first)
/// - `q_positions`: absolute position of each of the T query rows
///
/// Key j is visible to query i iff `j <= q_positions[i]`. Returns [T, n_head, head_dim] (f32).
pub fn gqa_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    q_positions: &[usize],
) -> Array {
    let n_head = q.shape()[1];
    let head_dim = q.shape()[2];
    let t = q.shape()[0];
    let tkv = k.shape()[0];
    let n_head_kv = k.shape()[1];
    let group = n_head / n_head_kv;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    // [n_head, T, D] and [n_head_kv, Tkv, D]
    let qh = q.transpose_axes(&[1, 0, 2]).unwrap();
    let kc = k.transpose_axes(&[1, 0, 2]).unwrap();
    let vc = v.transpose_axes(&[1, 0, 2]).unwrap();

    // repeat-interleave KV heads 4 -> 16: [n_head_kv,1,Tkv,D] -> [n_head_kv,group,Tkv,D] -> [n_head,Tkv,D]
    let expand = |a: &Array| -> Array {
        let e = a.expand_dims(1).unwrap(); // [n_head_kv, 1, Tkv, D]
        let b = ops::broadcast_to(&e, &[n_head_kv, group, tkv, head_dim]).unwrap();
        b.reshape(&[n_head, tkv, head_dim]).unwrap()
    };
    let kr = expand(&kc); // [n_head, Tkv, D]
    let vr = expand(&vc);

    // scores = scale * Q @ K^T -> [n_head, T, Tkv]
    let krt = kr.transpose_axes(&[0, 2, 1]).unwrap(); // [n_head, D, Tkv]
    let mut scores = qh.matmul(&krt).unwrap();
    scores = ops::multiply(&scores, &Array::from_f32(scale)).unwrap();

    // additive causal mask [T, Tkv]
    let (tu, tkvu) = (t as usize, tkv as usize);
    let mut mask = vec![0f32; tu * tkvu];
    for i in 0..tu {
        let qpos = q_positions[i];
        for j in 0..tkvu {
            if j > qpos {
                mask[i * tkvu + j] = f32::NEG_INFINITY;
            }
        }
    }
    let mask = Array::from_slice(&mask, &[1, t, tkv]);
    scores = ops::add(&scores, &mask).unwrap();

    let probs = ops::softmax_axis(&scores, -1, None).unwrap();
    let out = probs.matmul(&vr).unwrap(); // [n_head, T, D]
    out.transpose_axes(&[1, 0, 2]).unwrap() // [T, n_head, D]
}
