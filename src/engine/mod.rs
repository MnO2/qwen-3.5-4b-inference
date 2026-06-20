//! Inference engine: per-session recurrent/KV state + unified prefill/decode forward + greedy.
//!
//! One `forward(session, token_ids)` call processes a block of tokens (T>1 = prefill, T=1 =
//! decode), advancing all carried state, and returns the logits for the **last** token. The
//! recurrent (delta-net) layers run token-by-token internally; the full-attention layers use a
//! per-layer growing KV cache.

use mlx_rs::{ops, Array};

pub mod sampler;

use crate::model::{HyperParams, Layer, ModelWeights};
use crate::ops as myops;
use crate::ops::attention::gqa_attention;
use crate::ops::delta::recurrent_core;
use crate::ops::rope::RopeTable;

/// Per-session mutable state (one conversation / one generation stream).
pub struct Session {
    /// Per recurrent layer: conv short-conv buffer [3, 8192]. `None` for full-attn layers.
    conv_states: Vec<Option<Array>>,
    /// Per recurrent layer: delta-rule matrix state [32, 128, 128]. `None` for full-attn layers.
    ssm_states: Vec<Option<Array>>,
    /// Per full-attn layer: (K, V) cache, each [Tkv, n_head_kv, head_dim]. `None` for recurrent.
    kv: Vec<Option<(Array, Array)>>,
    /// Number of tokens already consumed (absolute position of the next token).
    pub pos: usize,
}

impl Session {
    pub fn new(hp: &HyperParams) -> Self {
        let n = hp.n_layer;
        let mut conv_states = Vec::with_capacity(n);
        let mut ssm_states = Vec::with_capacity(n);
        let mut kv = Vec::with_capacity(n);
        let conv_channels = (hp.key_dim() * 2 + hp.value_dim()) as i32; // 8192
        for il in 0..n {
            if hp.is_recurrent(il) {
                let cs = Array::zeros::<f32>(&[(hp.d_conv - 1) as i32, conv_channels]).unwrap();
                let ss = Array::zeros::<f32>(&[
                    hp.num_v_heads() as i32,
                    hp.d_state as i32,
                    hp.head_v_dim() as i32,
                ])
                .unwrap();
                conv_states.push(Some(cs));
                ssm_states.push(Some(ss));
                kv.push(None);
            } else {
                conv_states.push(None);
                ssm_states.push(None);
                kv.push(None);
            }
        }
        Session {
            conv_states,
            ssm_states,
            kv,
            pos: 0,
        }
    }
}

pub struct Engine {
    pub model: ModelWeights,
}

impl Engine {
    pub fn new(model: ModelWeights) -> Self {
        Engine { model }
    }

    pub fn hparams(&self) -> &HyperParams {
        &self.model.hparams
    }

    /// Run a block of tokens through the model, advancing `session` state.
    /// Returns the logits [vocab] (f32) for the **last** token in the block.
    pub fn forward(&self, session: &mut Session, token_ids: &[u32]) -> Array {
        let hp = &self.model.hparams;
        let t = token_ids.len();
        let positions: Vec<usize> = (session.pos..session.pos + t).collect();

        // embed -> f32 [T, n_embd]
        let mut x = myops::f32(&self.model.embed(token_ids));

        for (il, layer) in self.model.layers.iter().enumerate() {
            let h = myops::rms_norm(&x, attn_norm_of(layer), hp.rms_eps);
            let attn_out = match layer {
                Layer::Recurrent(r) => self.recurrent_layer(session, il, &h, r, hp),
                Layer::FullAttn(f) => self.full_attn_layer(session, il, &h, f, &positions, hp),
            };
            x = ops::add(&x, &attn_out).unwrap();

            let hn = myops::rms_norm(&x, post_attn_norm_of(layer), hp.rms_eps);
            let (g, u, d) = ffn_of(layer);
            let ff = myops::swiglu_ffn(&hn, g, u, d);
            x = ops::add(&x, &ff).unwrap();
            x.eval().unwrap(); // bound the lazy graph per layer
        }

        session.pos += t;

        // last token hidden -> output_norm -> tied lm_head
        use mlx_rs::ops::indexing::*;
        let last = x.index(((t as i32 - 1)..(t as i32), ..)); // [1, n_embd]
        let normed = myops::rms_norm(&last, &self.model.output_norm, hp.rms_eps);
        let logits = myops::linear(&normed, &self.model.token_embd); // [1, vocab]
        logits.eval().unwrap();
        logits
    }

    /// Stream a generation: prefill `prompt_ids`, then sample up to `max_new` tokens, invoking
    /// `on_token(id)` for each (return `false` to stop early). Stops on any id in `stop_ids` or
    /// when `max_new` is reached. Returns the number of tokens emitted. The stop token is **not**
    /// passed to the callback. `rng` carries the sampling RNG state across tokens.
    pub fn generate(
        &self,
        session: &mut Session,
        prompt_ids: &[u32],
        params: &sampler::SamplingParams,
        max_new: usize,
        stop_ids: &[u32],
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        let mut rng = sampler::Rng::new(params.seed);
        let mut logits = self.forward(session, prompt_ids);
        let mut n = 0;
        for _ in 0..max_new {
            let next = sampler::sample(&logits, params, &mut rng);
            if stop_ids.contains(&next) {
                break;
            }
            n += 1;
            if !on_token(next) {
                break;
            }
            logits = self.forward(session, &[next]);
        }
        n
    }

    fn recurrent_layer(
        &self,
        session: &mut Session,
        il: usize,
        h: &Array,
        r: &crate::model::RecurrentLayer,
        hp: &HyperParams,
    ) -> Array {
        let t = h.shape()[0];
        let qkv = myops::linear(h, &r.wqkv); // [T, 8192]
        let z = myops::linear(h, &r.wqkv_gate); // [T, 4096]
        let beta = myops::sigmoid(&myops::linear(h, &r.ssm_beta)); // [T, 32]
        let alpha = myops::linear(h, &r.ssm_alpha); // [T, 32]
        let alpha_biased = ops::add(&alpha, &myops::f32(&r.ssm_dt_bias)).unwrap();
        let gate = ops::multiply(&myops::softplus(&alpha_biased), &myops::f32(&r.ssm_a)).unwrap();

        let conv_state = session.conv_states[il].as_mut().unwrap();
        let mut cs = conv_state.clone();
        let ssm_state = session.ssm_states[il].as_mut().unwrap();
        let mut ss = ssm_state.clone();
        let core = recurrent_core(&qkv, &gate, &beta, &r.ssm_conv1d, &mut cs, &mut ss, hp);
        session.conv_states[il] = Some(cs);
        session.ssm_states[il] = Some(ss);

        // gated norm with z, then output projection
        let n_v = hp.num_v_heads() as i32;
        let dv = hp.head_v_dim() as i32;
        let z3 = z.reshape(&[t, n_v, dv]).unwrap();
        let normed = myops::rms_norm(&core, &r.ssm_norm, hp.rms_eps);
        let gated = ops::multiply(&normed, &myops::silu(&z3)).unwrap();
        let flat = gated.reshape(&[t, n_v * dv]).unwrap(); // [T, 4096]
        myops::linear(&flat, &r.ssm_out) // [T, 2560]
    }

    fn full_attn_layer(
        &self,
        session: &mut Session,
        il: usize,
        h: &Array,
        f: &crate::model::FullAttnLayer,
        positions: &[usize],
        hp: &HyperParams,
    ) -> Array {
        use mlx_rs::ops::indexing::*;
        let t = h.shape()[0];
        let n_head = hp.n_head as i32;
        let n_head_kv = hp.n_head_kv as i32;
        let hd = hp.head_dim as i32;

        let qg = myops::linear(h, &f.wq); // [T, 8192]
        let qg3 = qg.reshape(&[t, n_head, hd * 2]).unwrap(); // [T,16,512]
        let q = qg3.index((.., .., 0..hd)); // [T,16,256]
        let gate = qg3.index((.., .., hd..hd * 2)); // [T,16,256]
        let q = myops::rms_norm(&q, &f.attn_q_norm, hp.rms_eps);

        let k = myops::linear(h, &f.wk).reshape(&[t, n_head_kv, hd]).unwrap();
        let k = myops::rms_norm(&k, &f.attn_k_norm, hp.rms_eps);
        let v = myops::linear(h, &f.wv).reshape(&[t, n_head_kv, hd]).unwrap();

        let rope = RopeTable::new(positions, hp.n_rot, hp.rope_freq_base);
        let q = rope.apply(&q);
        let k = rope.apply(&k);

        // append to KV cache
        let (kc, vc) = match session.kv[il].take() {
            Some((pk, pv)) => (
                ops::concatenate_axis(&[pk, k], 0).unwrap(),
                ops::concatenate_axis(&[pv, v], 0).unwrap(),
            ),
            None => (k, v),
        };
        let attn = gqa_attention(&q, &kc, &vc, positions); // [T,16,256]
        session.kv[il] = Some((kc, vc));

        let gate_sig = myops::sigmoid(&gate);
        let attn = ops::multiply(&attn, &gate_sig).unwrap();
        let attn_flat = attn.reshape(&[t, n_head * hd]).unwrap(); // [T, 4096]
        myops::linear(&attn_flat, &f.attn_output) // [T, 2560]
    }
}

/// Greedy argmax over a [1, vocab] (or [vocab]) logits array.
pub fn greedy(logits: &Array) -> u32 {
    let idx = ops::indexing::argmax_axis(logits, -1, Some(false)).unwrap();
    let idx = idx.as_type::<i32>().unwrap();
    idx.eval().unwrap();
    let v: &[i32] = idx.as_slice();
    v[0] as u32
}

// ---- small accessors over the Layer enum ----

fn attn_norm_of(layer: &Layer) -> &Array {
    match layer {
        Layer::Recurrent(r) => &r.attn_norm,
        Layer::FullAttn(f) => &f.attn_norm,
    }
}

fn post_attn_norm_of(layer: &Layer) -> &Array {
    match layer {
        Layer::Recurrent(r) => &r.post_attn_norm,
        Layer::FullAttn(f) => &f.post_attn_norm,
    }
}

fn ffn_of(layer: &Layer) -> (&Array, &Array, &Array) {
    match layer {
        Layer::Recurrent(r) => (&r.ffn_gate, &r.ffn_up, &r.ffn_down),
        Layer::FullAttn(f) => (&f.ffn_gate, &f.ffn_up, &f.ffn_down),
    }
}
