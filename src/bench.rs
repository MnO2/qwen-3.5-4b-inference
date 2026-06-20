//! Single-stream latency/throughput benchmark.
//!
//! Reports the standard serving metrics for one request:
//!   - TTFT  (time to first token)     = prefill + first sample
//!   - TPOT  (time per output token)   = mean decode-step latency
//!   - ITL   (inter-token latency)     = p50/p90/max of decode-step latency
//!   - E2EL  (end-to-end latency)
//!   - prefill throughput (prompt tok/s) and decode throughput (gen tok/s)

use std::time::Instant;

use crate::engine::sampler::SamplingParams;
use crate::engine::{Engine, Session};
use crate::tokenizer::Tokenizer;

fn percentile(sorted_ms: &[f64], q: f64) -> f64 {
    if sorted_ms.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_ms.len() as f64 - 1.0) * q).round() as usize;
    sorted_ms[idx]
}

/// Benchmark generating `n_predict` tokens from `prompt` (greedy, for stable timing).
pub fn run(engine: &Engine, tok: &Tokenizer, prompt: &str, n_predict: usize) {
    let params = SamplingParams::greedy();
    let prompt_ids = tok.encode(prompt);
    let prompt_n = prompt_ids.len();
    let eos = engine.hparams().eos_token_id;

    eprintln!("bench: prompt_tokens={prompt_n}, n_predict={n_predict}\n  prompt: {prompt:?}");

    // Warm up MLX Metal kernels (first call compiles them) so timings are steady-state.
    {
        let mut warm = Session::new(engine.hparams());
        let l = engine.forward(&mut warm, &prompt_ids);
        let _ =
            crate::engine::sampler::sample(&l, &params, &mut crate::engine::sampler::Rng::new(0));
        let _ = engine.forward(&mut warm, &[prompt_ids[0]]);
    }

    let mut session = Session::new(engine.hparams());
    let mut rng = crate::engine::sampler::Rng::new(0);

    // ---- prefill ----
    let t_start = Instant::now();
    let mut logits = engine.forward(&mut session, &prompt_ids);
    let prefill_s = t_start.elapsed().as_secs_f64();

    // first token (part of TTFT)
    let mut next = crate::engine::sampler::sample(&logits, &params, &mut rng);
    let ttft_s = t_start.elapsed().as_secs_f64();

    // ---- decode ----
    let mut itl_ms: Vec<f64> = Vec::with_capacity(n_predict);
    let mut generated = 1usize;
    for _ in 1..n_predict {
        if next == eos {
            break;
        }
        let s = Instant::now();
        logits = engine.forward(&mut session, &[next]);
        next = crate::engine::sampler::sample(&logits, &params, &mut rng);
        itl_ms.push(s.elapsed().as_secs_f64() * 1000.0);
        generated += 1;
    }
    let e2el_s = t_start.elapsed().as_secs_f64();

    let mut sorted = itl_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_itl = if itl_ms.is_empty() {
        0.0
    } else {
        itl_ms.iter().sum::<f64>() / itl_ms.len() as f64
    };

    println!("\n=== bench results ===");
    println!("prompt tokens         : {prompt_n}");
    println!("generated tokens      : {generated}");
    println!("prefill latency       : {:.1} ms", prefill_s * 1000.0);
    println!(
        "prefill throughput    : {:.1} tok/s",
        prompt_n as f64 / prefill_s
    );
    println!("TTFT                  : {:.1} ms", ttft_s * 1000.0);
    println!("TPOT (mean decode)    : {mean_itl:.1} ms/tok");
    println!(
        "ITL p50 / p90 / max   : {:.1} / {:.1} / {:.1} ms",
        percentile(&sorted, 0.50),
        percentile(&sorted, 0.90),
        sorted.last().copied().unwrap_or(0.0)
    );
    println!(
        "decode throughput     : {:.1} tok/s",
        if mean_itl > 0.0 {
            1000.0 / mean_itl
        } else {
            0.0
        }
    );
    println!("E2EL                  : {:.1} ms", e2el_s * 1000.0);
    println!(
        "overall throughput    : {:.1} tok/s",
        generated as f64 / e2el_s
    );
}
