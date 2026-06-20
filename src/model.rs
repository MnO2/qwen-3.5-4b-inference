//! Model definition: hyperparameters, per-layer typed weights, and GGUF → MLX array loading.
//!
//! Architecture: `qwen35` — a hybrid Gated-DeltaNet (linear attention) + full GQA attention
//! + SwiGLU MLP stack. 24 recurrent (delta-net) layers + 8 full-attention layers (every 4th:
//! layers 3,7,11,15,19,23,27,31). See PLAN.md §3 for the full dataflow.

use half::f16;
use mlx_rs::Array;

use crate::gguf::quants::{GgmlType, dequantize_row};
use crate::gguf::reader::{GgufFile, TensorInfo};

// ---------------------------------------------------------------------------
// Weight: a matmul weight, either dense f16 or MLX group-quantized (Phase 3).
// ---------------------------------------------------------------------------

/// MLX group-quant config. `bits=0` keeps weights as dense f16 (the Phase-1/2 path).
/// Overridable via `QWEN_QUANT_BITS` (0 | 4 | 8) and `QWEN_QUANT_GROUP`.
pub fn quant_config() -> (i32, i32) {
    let bits = std::env::var("QWEN_QUANT_BITS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let group = std::env::var("QWEN_QUANT_GROUP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    (bits, group)
}

/// A linear-projection weight stored as ggml ne=[in, out] → MLX [out, in].
pub enum Weight {
    /// Dense f16 [out, in].
    F16(Array),
    /// MLX group-quantized (packed weights + per-group scales/biases).
    Quant {
        wq: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
}

impl Weight {
    /// Quantize a dense f16 [out, in] weight (or keep f16 if `bits == 0`). Evaluates eagerly so
    /// the f16 source is released (keeps peak load memory bounded).
    pub fn load(w_f16: Array, bits: i32, group_size: i32) -> Self {
        if bits == 0 {
            Weight::F16(w_f16)
        } else {
            let (wq, scales, biases) =
                mlx_rs::ops::quantize(&w_f16, group_size, bits).expect("quantize");
            wq.eval().unwrap();
            scales.eval().unwrap();
            biases.eval().unwrap();
            Weight::Quant {
                wq,
                scales,
                biases,
                group_size,
                bits,
            }
        }
    }

    /// Linear projection `y = x @ W^T`, f32 in/out (matmul in f16/quantized, accumulated higher).
    pub fn matmul(&self, x: &Array) -> Array {
        let xc = x.as_type::<f16>().unwrap();
        let y = match self {
            Weight::F16(w) => {
                let wt = w.transpose_axes(&[1, 0]).unwrap();
                xc.matmul(&wt).unwrap()
            }
            Weight::Quant {
                wq,
                scales,
                biases,
                group_size,
                bits,
            } => mlx_rs::ops::quantized_matmul(&xc, wq, scales, biases, true, *group_size, *bits)
                .unwrap(),
        };
        y.as_type::<f32>().unwrap()
    }

    /// Gather rows by index → f16 [n, in] (embedding lookup; dequantizes only the gathered rows).
    pub fn gather_rows(&self, ids: &Array) -> Array {
        match self {
            Weight::F16(w) => w.take_axis(ids, 0).unwrap(),
            Weight::Quant {
                wq,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let wqg = wq.take_axis(ids, 0).unwrap();
                let sg = scales.take_axis(ids, 0).unwrap();
                let bg = biases.take_axis(ids, 0).unwrap();
                mlx_rs::ops::dequantize(&wqg, &sg, &bg, *group_size, *bits).unwrap()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hyperparameters (read from GGUF metadata, verified against the real file)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct HyperParams {
    pub n_layer: usize,
    pub n_embd: usize,       // 2560
    pub n_ff: usize,         // 9216
    pub n_head: usize,       // 16 (Q heads, full-attn)
    pub n_head_kv: usize,    // 4  (KV heads, GQA)
    pub head_dim: usize,     // 256
    pub n_rot: usize,        // 64 (MRoPE rotated dims)
    pub rope_freq_base: f32, // 1e7
    pub rms_eps: f32,        // 1e-6
    pub vocab: usize,        // 248320
    pub eos_token_id: u32,   // 248046
    // DeltaNet / "ssm" params
    pub d_conv: usize,             // 4
    pub d_state: usize,            // 128 (head_k_dim = head_v_dim)
    pub n_group: usize,            // 16 (num_k_heads)
    pub dt_rank: usize,            // 32 (num_v_heads)
    pub d_inner: usize,            // 4096 (value_dim = 128*32)
    pub full_attn_interval: usize, // 4
}

impl HyperParams {
    /// `(il+1) % 4 != 0` → recurrent; else full attention.
    pub fn is_recurrent(&self, il: usize) -> bool {
        !(il + 1).is_multiple_of(self.full_attn_interval)
    }
    pub fn num_v_heads(&self) -> usize {
        self.dt_rank
    }
    pub fn num_k_heads(&self) -> usize {
        self.n_group
    }
    pub fn head_v_dim(&self) -> usize {
        self.d_inner / self.dt_rank
    }
    /// key_dim = d_state * n_group = 128*16 = 2048
    pub fn key_dim(&self) -> usize {
        self.d_state * self.n_group
    }
    /// value_dim = d_state * dt_rank = 128*32 = 4096
    pub fn value_dim(&self) -> usize {
        self.d_inner
    }
}

// ---------------------------------------------------------------------------
// Per-layer weights
// ---------------------------------------------------------------------------

/// Weights for a recurrent (Gated DeltaNet) layer.
pub struct RecurrentLayer {
    pub attn_norm: Array,      // [2560] f32
    pub wqkv: Weight,          // [8192, 2560] (out=8192, in=2560)
    pub wqkv_gate: Weight,     // [4096, 2560] (z gate)
    pub ssm_beta: Weight,      // [32, 2560]
    pub ssm_alpha: Weight,     // [32, 2560]
    pub ssm_a: Array,          // [32] (decay, A_NOSCAN)
    pub ssm_dt_bias: Array,    // [32]
    pub ssm_conv1d: Array,     // [8192, 4] (channels, d_conv) — transposed from ggml [4, 8192]
    pub ssm_norm: Array,       // [128]
    pub ssm_out: Weight,       // [2560, 4096] (out=2560, in=4096)
    pub post_attn_norm: Array, // [2560]
    pub ffn_gate: Weight,      // [9216, 2560]
    pub ffn_up: Weight,        // [9216, 2560]
    pub ffn_down: Weight,      // [2560, 9216]
}

/// Weights for a full-attention (GQA + MRoPE) layer.
pub struct FullAttnLayer {
    pub attn_norm: Array,      // [2560]
    pub wq: Weight,            // [8192, 2560] (out=8192=16*256*2, in=2560)
    pub wk: Weight,            // [1024, 2560] (out=4*256, in=2560)
    pub wv: Weight,            // [1024, 2560]
    pub attn_q_norm: Array,    // [256]
    pub attn_k_norm: Array,    // [256]
    pub attn_output: Weight,   // [2560, 4096] (out=2560, in=4096=16*256)
    pub post_attn_norm: Array, // [2560]
    pub ffn_gate: Weight,      // [9216, 2560]
    pub ffn_up: Weight,        // [9216, 2560]
    pub ffn_down: Weight,      // [2560, 9216]
}

pub enum Layer {
    Recurrent(RecurrentLayer),
    FullAttn(FullAttnLayer),
}

pub struct ModelWeights {
    pub hparams: HyperParams,
    pub token_embd: Weight, // [248320, 2560] (vocab, n_embd) — embedding lookup + tied lm_head
    pub output_norm: Array, // [2560]
    pub layers: Vec<Layer>,
}

// ---------------------------------------------------------------------------
// Loading: GGUF tensor → dequant → f16 MLX array
// ---------------------------------------------------------------------------

/// Convert ggml ne[] (ne[0] innermost) to MLX row-major shape (last dim innermost).
fn ne_to_mlx_shape(ne: &[u64]) -> Vec<i32> {
    ne.iter().rev().map(|d| *d as i32).collect()
}

/// Dequantize a GGUF tensor to an f16 MLX array with the correct shape.
fn load_tensor(g: &GgufFile, info: &TensorInfo) -> Array {
    let bytes = g.tensor_bytes(info);
    let n = info.n_elements();
    let mut f32_buf = vec![0f32; n];
    dequantize_row(info.ggml_type, bytes, n, &mut f32_buf);
    let shape = ne_to_mlx_shape(&info.ne);
    let v: Vec<f16> = f32_buf.iter().map(|x| f16::from_f32(*x)).collect();
    Array::from_slice(&v, &shape)
}

/// Load a 1-D F32 tensor directly (no dequant needed) — common for norms/biases.
fn load_tensor_f32(g: &GgufFile, info: &TensorInfo) -> Array {
    debug_assert_eq!(info.ggml_type, GgmlType::F32);
    let bytes = g.tensor_bytes(info);
    let n = info.n_elements();
    let mut f32_buf = vec![0f32; n];
    dequantize_row(GgmlType::F32, bytes, n, &mut f32_buf);
    let shape = ne_to_mlx_shape(&info.ne);
    Array::from_slice(&f32_buf, &shape)
}

fn get<'a>(g: &'a GgufFile, name: &str) -> &'a TensorInfo {
    g.tensors
        .get(name)
        .unwrap_or_else(|| panic!("missing tensor: {name}"))
}

fn meta_u32(g: &GgufFile, key: &str) -> u32 {
    g.meta
        .get(key)
        .and_then(|v| v.as_u32())
        .unwrap_or_else(|| panic!("missing meta: {key}"))
}

fn meta_f32(g: &GgufFile, key: &str) -> f32 {
    g.meta
        .get(key)
        .and_then(|v| v.as_f32())
        .unwrap_or_else(|| panic!("missing meta: {key}"))
}

impl HyperParams {
    pub fn from_gguf(g: &GgufFile) -> Self {
        let p = |k: &str| meta_u32(g, &format!("qwen35.{k}")) as usize;
        Self {
            n_layer: p("block_count"),
            n_embd: p("embedding_length"),
            n_ff: p("feed_forward_length"),
            n_head: p("attention.head_count"),
            n_head_kv: p("attention.head_count_kv"),
            head_dim: p("attention.key_length"),
            n_rot: p("rope.dimension_count"),
            rope_freq_base: meta_f32(g, "qwen35.rope.freq_base"),
            rms_eps: 1e-6,
            vocab: 0, // set from token_embd ne[1] in ModelWeights::load
            eos_token_id: 248046,
            d_conv: p("ssm.conv_kernel"),
            d_state: p("ssm.state_size"),
            n_group: p("ssm.group_count"),
            dt_rank: p("ssm.time_step_rank"),
            d_inner: p("ssm.inner_size"),
            full_attn_interval: p("full_attention_interval"),
        }
    }
}

impl ModelWeights {
    /// Load the full model from a GGUF file: dequant all tensors → f16 MLX arrays.
    pub fn load(g: &GgufFile) -> Self {
        let mut hp = HyperParams::from_gguf(g);
        // vocab size from token_embd ne[1]
        if let Some(emb) = g.tensors.get("token_embd.weight") {
            hp.vocab = emb.ne[1] as usize;
        }
        // eos from metadata if present
        if let Some(v) = g
            .meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
        {
            hp.eos_token_id = v;
        }

        let (bits, group) = quant_config();
        eprintln!(
            "weights: {}",
            if bits == 0 {
                "f16 dense".to_string()
            } else {
                format!("MLX {bits}-bit group-quant (group {group})")
            }
        );
        // Load a matmul weight: dequant → f16 → (optionally) MLX group-quantize.
        let mw = |info: &TensorInfo| Weight::load(load_tensor(g, info), bits, group);

        let token_embd = mw(get(g, "token_embd.weight")); // [vocab, n_embd]
        let output_norm = load_tensor_f32(g, get(g, "output_norm.weight"));

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let pfx = format!("blk.{il}.");
            if hp.is_recurrent(il) {
                layers.push(Layer::Recurrent(RecurrentLayer {
                    attn_norm: load_tensor_f32(g, get(g, &format!("{pfx}attn_norm.weight"))),
                    wqkv: mw(get(g, &format!("{pfx}attn_qkv.weight"))),
                    wqkv_gate: mw(get(g, &format!("{pfx}attn_gate.weight"))),
                    ssm_beta: mw(get(g, &format!("{pfx}ssm_beta.weight"))),
                    ssm_alpha: mw(get(g, &format!("{pfx}ssm_alpha.weight"))),
                    ssm_a: load_tensor_f32(g, get(g, &format!("{pfx}ssm_a"))),
                    ssm_dt_bias: load_tensor_f32(g, get(g, &format!("{pfx}ssm_dt.bias"))),
                    // ggml ne=[d_conv=4, channels=8192] → MLX-reversed [8192, 4] = [channel, k].
                    // The per-token depthwise conv step indexes it directly as [channel, k].
                    ssm_conv1d: load_tensor_f32(g, get(g, &format!("{pfx}ssm_conv1d.weight"))),
                    ssm_norm: load_tensor_f32(g, get(g, &format!("{pfx}ssm_norm.weight"))),
                    ssm_out: mw(get(g, &format!("{pfx}ssm_out.weight"))),
                    post_attn_norm: load_tensor_f32(
                        g,
                        get(g, &format!("{pfx}post_attention_norm.weight")),
                    ),
                    ffn_gate: mw(get(g, &format!("{pfx}ffn_gate.weight"))),
                    ffn_up: mw(get(g, &format!("{pfx}ffn_up.weight"))),
                    ffn_down: mw(get(g, &format!("{pfx}ffn_down.weight"))),
                }));
            } else {
                layers.push(Layer::FullAttn(FullAttnLayer {
                    attn_norm: load_tensor_f32(g, get(g, &format!("{pfx}attn_norm.weight"))),
                    wq: mw(get(g, &format!("{pfx}attn_q.weight"))),
                    wk: mw(get(g, &format!("{pfx}attn_k.weight"))),
                    wv: mw(get(g, &format!("{pfx}attn_v.weight"))),
                    attn_q_norm: load_tensor_f32(g, get(g, &format!("{pfx}attn_q_norm.weight"))),
                    attn_k_norm: load_tensor_f32(g, get(g, &format!("{pfx}attn_k_norm.weight"))),
                    attn_output: mw(get(g, &format!("{pfx}attn_output.weight"))),
                    post_attn_norm: load_tensor_f32(
                        g,
                        get(g, &format!("{pfx}post_attention_norm.weight")),
                    ),
                    ffn_gate: mw(get(g, &format!("{pfx}ffn_gate.weight"))),
                    ffn_up: mw(get(g, &format!("{pfx}ffn_up.weight"))),
                    ffn_down: mw(get(g, &format!("{pfx}ffn_down.weight"))),
                }));
            }
        }

        ModelWeights {
            hparams: hp,
            token_embd,
            output_norm,
            layers,
        }
    }

    /// Embedding lookup: token_ids → [n_tokens, n_embd] (f16). Gathers (and dequantizes only the
    /// gathered) rows of token_embd.
    pub fn embed(&self, token_ids: &[u32]) -> Array {
        let ids: Vec<i32> = token_ids.iter().map(|t| *t as i32).collect();
        let ids_arr = Array::from_slice(&ids, &[ids.len() as i32]);
        self.token_embd.gather_rows(&ids_arr)
    }

    /// Tied LM head: logits = h @ token_embd^T → [n_tokens, vocab] (f32).
    pub fn lm_head(&self, h: &Array) -> Array {
        self.token_embd.matmul(h)
    }
}
