//! MRoPE for the qwen35 full-attention layers.
//!
//! For **text-only** inference, MRoPE (`ggml_rope_multi`, sections=[11,11,10,0]) degenerates to
//! standard **NeoX RoPE** over the first `n_rot=64` dims: all three MRoPE position components
//! equal the sequence position, so the per-pair angle is `pos * base^(-2i/n_rot)` regardless of
//! which section a pair falls in. NeoX pairs dims `(i, i + n_rot/2)`; dims `[n_rot, head_dim)`
//! pass through unchanged.

use mlx_rs::{ops, Array};

use super::f32 as to_f32;

/// Precomputed cos/sin tables for a set of positions. Shape [T, n_rot/2] each.
pub struct RopeTable {
    cos: Array, // [T, 1, n_rot/2]
    sin: Array, // [T, 1, n_rot/2]
    n_rot: i32,
}

impl RopeTable {
    /// Build cos/sin for the given absolute positions. `n_rot` = number of rotated dims (64).
    pub fn new(positions: &[usize], n_rot: usize, freq_base: f32) -> Self {
        let half = n_rot / 2; // 32 pairs
        let t = positions.len();
        let mut cos = vec![0f32; t * half];
        let mut sin = vec![0f32; t * half];
        for (ti, &p) in positions.iter().enumerate() {
            for i in 0..half {
                // theta_i = pos * base^(-2i/n_rot)
                let freq = (freq_base as f64).powf(-2.0 * i as f64 / n_rot as f64);
                let ang = p as f64 * freq;
                cos[ti * half + i] = ang.cos() as f32;
                sin[ti * half + i] = ang.sin() as f32;
            }
        }
        let cos = Array::from_slice(&cos, &[t as i32, 1, half as i32]);
        let sin = Array::from_slice(&sin, &[t as i32, 1, half as i32]);
        RopeTable {
            cos,
            sin,
            n_rot: n_rot as i32,
        }
    }

    /// Apply NeoX RoPE to `x` of shape [T, n_head, head_dim]. Returns f32.
    pub fn apply(&self, x: &Array) -> Array {
        use mlx_rs::ops::indexing::*;
        let x = to_f32(x);
        let half = self.n_rot / 2;
        let head_dim = x.shape()[2];

        // rotated part [.., :n_rot] split into a=[..:half], b=[..half:n_rot]
        let a = x.index((.., .., 0..half));
        let b = x.index((.., .., half..self.n_rot));
        let cos = &self.cos;
        let sin = &self.sin;
        let rot_first = ops::subtract(
            &ops::multiply(&a, cos).unwrap(),
            &ops::multiply(&b, sin).unwrap(),
        )
        .unwrap();
        let rot_second = ops::add(
            &ops::multiply(&a, sin).unwrap(),
            &ops::multiply(&b, cos).unwrap(),
        )
        .unwrap();
        let rotated = ops::concatenate_axis(&[rot_first, rot_second], -1).unwrap();
        if self.n_rot >= head_dim {
            rotated
        } else {
            let pass = x.index((.., .., self.n_rot..head_dim));
            ops::concatenate_axis(&[rotated, pass], -1).unwrap()
        }
    }
}
