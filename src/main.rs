//! Phase 1: model load smoke test — load GGUF → f16 MLX arrays, verify shapes, embed + rmsnorm.

mod gguf;
mod model;
mod ops;

use gguf::reader::GgufFile;
use model::ModelWeights;

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "bin/Qwen3.5-4B-IQ4_NL.gguf".to_string());
    println!("Loading {path} ...");
    let g = GgufFile::open(&path).expect("open gguf");
    let hp = model::HyperParams::from_gguf(&g);
    println!(
        "hparams: n_layer={} n_embd={} n_ff={} n_head={} n_head_kv={} head_dim={} n_rot={} vocab={}",
        hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot, hp.vocab
    );
    println!(
        "  ssm: d_conv={} d_state={} n_group={} dt_rank={} d_inner={} full_attn_interval={}",
        hp.d_conv, hp.d_state, hp.n_group, hp.dt_rank, hp.d_inner, hp.full_attn_interval
    );
    for il in 0..hp.n_layer {
        let kind = if hp.is_recurrent(il) { "recr" } else { "full" };
        print!("{kind} ");
        if (il + 1) % 8 == 0 {
            println!("(layers {}..{})", il - 7, il);
        }
    }
    println!();

    let m = ModelWeights::load(&g);
    println!("=== loaded {} layers ===", m.layers.len());

    // Verify token_embd shape
    m.token_embd.eval().unwrap();
    println!("token_embd shape: {:?}", m.token_embd.shape());

    // Verify a recurrent layer (blk.0) and a full-attn layer (blk.3)
    for (il, layer) in m.layers.iter().enumerate() {
        if il != 0 && il != 3 {
            continue;
        }
        match layer {
            model::Layer::Recurrent(r) => {
                println!("blk.{il} recurrent:");
                r.attn_norm.eval().unwrap();
                println!("  attn_norm: {:?}", r.attn_norm.shape());
                r.wqkv.eval().unwrap();
                println!("  wqkv: {:?}", r.wqkv.shape());
                r.ssm_conv1d.eval().unwrap();
                println!("  ssm_conv1d: {:?}", r.ssm_conv1d.shape());
                r.ssm_a.eval().unwrap();
                let a: &[f32] = r.ssm_a.as_slice();
                println!("  ssm_a[0:4]: {:?}", &a[..4]);
            }
            model::Layer::FullAttn(f) => {
                println!("blk.{il} full-attn:");
                f.wq.eval().unwrap();
                println!("  wq: {:?}", f.wq.shape());
                f.wv.eval().unwrap();
                println!("  wv: {:?}", f.wv.shape());
                f.attn_q_norm.eval().unwrap();
                println!("  attn_q_norm: {:?}", f.attn_q_norm.shape());
            }
        }
    }

    // Test embedding lookup: "The capital of France is" → token ids from golden
    let ids = [464, 3238, 1446, 313, 374]; // placeholder — will verify with tokenizer later
    let emb = m.embed(&ids);
    emb.eval().unwrap();
    println!("embed shape: {:?} (expect [5, 2560])", emb.shape());

    // Test RMSNorm on the embedding
    let normed = ops::rms_norm(&emb, &m.output_norm, hp.rms_eps);
    normed.eval().unwrap();
    println!("rms_norm shape: {:?} dtype={:?}", normed.shape(), normed.dtype());
    let n_f32 = normed.as_type::<f32>().unwrap();
    n_f32.eval().unwrap();
    let n: &[f32] = n_f32.as_slice();
    println!("rms_norm[0:4]: {:?}", &n[..4]);

    // Test linear: embed @ wqkv^T for blk.0
    if let model::Layer::Recurrent(r) = &m.layers[0] {
        let qkv = ops::linear(&emb, &r.wqkv);
        qkv.eval().unwrap();
        println!("linear(embed, wqkv) shape: {:?} dtype={:?} (expect [5, 8192])", qkv.shape(), qkv.dtype());
        let q_f32 = qkv.as_type::<f32>().unwrap();
        q_f32.eval().unwrap();
        let q: &[f32] = q_f32.as_slice();
        println!("  qkv[0:4]: {:?}", &q[..4]);
    }

    println!("=== model load OK ===");
}
