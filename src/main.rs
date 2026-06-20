//! qwen35 — Rust + MLX inference engine for Qwen3.5-4B (GGUF, IQ4_NL) on Apple Silicon.
//!
//! Subcommands:
//!   (default) `validate` — greedy-generate the golden raw prompts and diff token streams.
//!   `chat`               — interactive REPL.

mod bench;
mod chatml;
mod engine;
mod gguf;
mod model;
mod ops;
mod server;
mod tokenizer;

use engine::sampler::SamplingParams;
use engine::{Engine, Session};
use gguf::reader::GgufFile;
use model::ModelWeights;
use tokenizer::Tokenizer;

const DEFAULT_MODEL: &str = "bin/Qwen3.5-4B-IQ4_NL.gguf";
const DEFAULT_ADDR: &str = "127.0.0.1:8000";
const DEFAULT_MAX_CTX: usize = 8192;

fn main() {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "validate".to_string());
    let model_path = args.next().unwrap_or_else(|| DEFAULT_MODEL.to_string());

    match cmd.as_str() {
        "validate" => cmd_validate(&model_path),
        "chat" => cmd_chat(&model_path),
        "serve" => {
            let addr = args.next().unwrap_or_else(|| DEFAULT_ADDR.to_string());
            cmd_serve(&model_path, &addr);
        }
        "bench" => {
            let n: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(64);
            cmd_bench(&model_path, n);
        }
        other => {
            eprintln!(
                "unknown subcommand: {other}\nusage: qwen35 [validate|chat|serve|bench] [model.gguf] [addr|n]"
            );
            std::process::exit(2);
        }
    }
}

/// Load the model + tokenizer and build an engine. Exits with a friendly message on failure.
fn load(model_path: &str) -> (Engine, Tokenizer) {
    if !std::path::Path::new(model_path).exists() {
        eprintln!("error: model file not found: {model_path}");
        eprintln!("hint: place the GGUF at {DEFAULT_MODEL} or pass its path as the second arg.");
        std::process::exit(1);
    }
    eprintln!("Loading {model_path} ...");
    let g = match GgufFile::open(model_path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: failed to open GGUF {model_path}: {e}");
            std::process::exit(1);
        }
    };
    let tok = Tokenizer::from_gguf(&g);
    let model = ModelWeights::load(&g);
    eprintln!(
        "Loaded: {} layers, vocab {}, eos {}",
        model.layers.len(),
        model.hparams.vocab,
        model.hparams.eos_token_id
    );
    (Engine::new(model), tok)
}

/// Greedy-generate `n` tokens from a raw (untemplated) prompt. Returns the generated token ids.
fn generate_greedy(engine: &Engine, tok: &Tokenizer, prompt: &str, n: usize) -> Vec<u32> {
    let mut session = Session::new(engine.hparams());
    let prompt_ids = tok.encode(prompt);
    let eos = engine.hparams().eos_token_id;
    let mut out = Vec::with_capacity(n);
    engine.generate(
        &mut session,
        &prompt_ids,
        &SamplingParams::greedy(),
        n,
        &[eos],
        &mut |tok| {
            out.push(tok);
            true
        },
    );
    out
}

fn cmd_validate(model_path: &str) {
    let (engine, tok) = load(model_path);

    // (prompt, n_predict, expected generated token ids) — from tests/golden/raw_*.json
    let cases: &[(&str, usize, &[u32])] = &[
        (
            "The capital of France is",
            12,
            &[11751, 13, 198, 32, 13, 2912, 198, 33, 13, 3439, 198, 15666],
        ),
        (
            "1, 2, 3, 4, 5, 6,",
            12,
            &[220, 22, 11, 220, 23, 11, 220, 24, 11, 220, 16, 15],
        ),
        (
            "The meaning of life is",
            16,
            &[
                264, 3296, 421, 682, 978, 4439, 539, 1599, 1208, 6600, 3712, 13, 4188, 4267, 421,
                279,
            ],
        ),
        (
            "Once upon a time",
            16,
            &[
                11, 303, 264, 22960, 4128, 314, 4947, 11, 1017, 11815, 264, 1809, 314, 2545, 1324,
                4627,
            ],
        ),
        (
            "Translate to French: 'hello' -> ",
            12,
            &[
                109266, 271, 248068, 198, 90700, 8340, 25, 271, 16, 13, 220, 2972,
            ],
        ),
    ];

    let mut all_ok = true;
    for (prompt, n, expected) in cases {
        eprintln!("\n=== prompt: {prompt:?} ===");
        let got = generate_greedy(&engine, &tok, prompt, *n);
        let ok = got == expected.to_vec();
        all_ok &= ok;
        eprintln!("  expected: {expected:?}");
        eprintln!("  got:      {got:?}");
        eprintln!("  text:     {:?}", tok.decode(&got));
        eprintln!("  {}", if ok { "MATCH ✅" } else { "MISMATCH ❌" });
    }
    eprintln!(
        "\n=== golden validation: {} ===",
        if all_ok { "PASS ✅" } else { "FAIL ❌" }
    );
    if !all_ok {
        std::process::exit(1);
    }
}

fn cmd_chat(model_path: &str) {
    let (engine, tok) = load(model_path);
    chatml::repl(&engine, &tok);
}

fn cmd_serve(model_path: &str, addr: &str) {
    let (engine, tok) = load(model_path);
    server::serve(engine, std::sync::Arc::new(tok), addr, DEFAULT_MAX_CTX);
}

fn cmd_bench(model_path: &str, n_predict: usize) {
    let (engine, tok) = load(model_path);
    bench::run(
        &engine,
        &tok,
        "Write a short story about a robot learning to paint.",
        n_predict,
    );
}
