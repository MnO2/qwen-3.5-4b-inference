# Contributing

This is a focused, single-model engine. Changes should keep it small, readable, and **correct
against the golden vectors**.

## Setup

- Apple Silicon Mac with **full Xcode** (MLX compiles Metal kernels via `xcrun metal`).
- Rust ≥ 1.83.
- Put the model at `bin/Qwen3.5-4B-IQ4_NL.gguf` (gitignored).

## Before you push

```bash
cargo fmt --all
cargo build --release
cargo test --release            # unit tests; model-dependent ones skip if the GGUF is absent
cargo run --release -- validate # MUST stay PASS — greedy = llama.cpp golden
```

The **golden-vector check is the contract**. Any change to the forward pass, dequant, tokenizer,
or weight handling must keep `validate` at `PASS` (at the default 8-bit and at `QWEN_QUANT_BITS=0`).
If you intentionally change numerics (e.g. a new quant mode), document the golden impact and keep a
bit-exact mode available.

## Style

- Match the surrounding code: f32 activations, f16/quantized weights, ggml-faithful index math
  (don't "simplify" the k-quant block layouts).
- Port architecture changes from the llama.cpp reference (`qwen35.cpp`, `delta-net-base.cpp`) and
  cite the source in a comment.
- Keep ops small and composable in `src/ops/`; keep the text tier (tokenizer/chatml/server) free of
  logits.

## Scope

In scope: correctness, performance (Metal kernels, lower-bit weights, chunked prefill), the OpenAI
server, benchmarking. Out of scope: other models, tool-calling, vision, CUDA/ROCm, training.
