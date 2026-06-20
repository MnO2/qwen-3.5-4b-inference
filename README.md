# qwen35 — a Rust + MLX inference engine for Qwen3.5-4B on Apple Silicon

A small, from-scratch inference engine that runs **one** model —
`Qwen3.5-4B-IQ4_NL.gguf` — on a Mac, using Apple's [MLX](https://github.com/ml-explore/mlx)
(via [`mlx-rs`](https://crates.io/crates/mlx-rs)) as the compute backend. One in-process binary
with `chat`, `serve`, and `bench` subcommands.

It reads the GGUF directly (weights **and** tokenizer), reproduces the ggml dequant byte-for-byte,
and reimplements the full forward pass in Rust + MLX. Greedy decoding is **bit-exact against
llama.cpp** on a fixed set of golden prompts.

## The interesting part: this is not a vanilla transformer

Qwen3.5-4B (arch `qwen35`, the Qwen3-Next family) is a **hybrid** stack of 32 layers:

- **24 recurrent layers** — **Gated DeltaNet** (linear attention). Each carries a recurrent
  `[128×128]` matrix state per head, updated by the delta rule, with a causal short-conv
  (`conv1d`, kernel 4) in front. No KV cache.
- **8 full-attention layers** (every 4th: 3, 7, 11, 15, 19, 23, 27, 31) — standard GQA with
  Q/K RMSNorm, **MRoPE**, and a per-head sigmoid output gate.

Both kinds feed a SwiGLU MLP. The recurrent math is ported 1:1 from llama.cpp's
`src/models/qwen35.cpp` + `delta-net-base.cpp`. See [the architecture section](#architecture).

## Status

Phases 1–4 complete and validated:

| Phase | What | Gate |
|---|---|---|
| 1 | Full forward pass (DeltaNet + GQA + MRoPE + SwiGLU), GGUF load, tokenizer, `chat` | greedy = llama.cpp golden ✅ |
| 2 | Sampling (temp/top-k/top-p/min-p), OpenAI-compatible `serve`, `bench` | curl streaming + sane bench ✅ |
| 3 | MLX group-quantized weights | +33% decode, no golden regression ✅ |
| 4 | Docs, CI, hardening | — |

## Requirements

- **Apple Silicon** Mac (MLX is Metal-only).
- **Full Xcode** (not just Command Line Tools) — MLX compiles its Metal kernels via `xcrun metal`.
- Rust ≥ 1.83.
- The model file at `bin/Qwen3.5-4B-IQ4_NL.gguf` (gitignored; ~2.5 GB).

## Build

```bash
cargo build --release
```

The first inference compiles MLX's Metal kernels (~1 s, cached on disk afterward).

## Usage

```bash
# Validate: greedy-generate the golden prompts and diff token streams against llama.cpp
cargo run --release -- validate

# Interactive chat REPL (/think on|off, /reset, /exit)
cargo run --release -- chat

# OpenAI-compatible server
cargo run --release -- serve bin/Qwen3.5-4B-IQ4_NL.gguf 127.0.0.1:8000

# Single-stream latency/throughput benchmark (generate N tokens)
cargo run --release -- bench bin/Qwen3.5-4B-IQ4_NL.gguf 96
```

### Server

OpenAI-compatible endpoints: `POST /v1/chat/completions` (streaming SSE + non-streaming),
`GET /v1/models`, `GET /healthz`.

```bash
# non-streaming
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen35",
  "messages": [{"role": "user", "content": "What is the capital of France? One word."}],
  "temperature": 0, "max_tokens": 16, "enable_thinking": false
}'

# streaming
curl -sN localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about Metal GPUs."}],
  "stream": true
}'
```

Per-request: `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `max_tokens`, `enable_thinking`
(Qwen thinking toggle, default on). Prompt longer than `max_ctx` (8192) → HTTP 400.

## Quantization

Matmul weights are stored as MLX group-quant. Controlled by env vars:

| `QWEN_QUANT_BITS` | decode | golden vs llama.cpp |
|---|---|---|
| `0` | f16 (dense) — baseline | bit-exact (PASS) |
| `8` (default) | **+33%** | bit-exact (PASS) |
| `4` | +86% | diverges (greedy argmax shifts) |

`QWEN_QUANT_GROUP` (default 64) sets the group size. 8-bit is the default because it is bit-exact
against the f16 golden while cutting weight bandwidth; 4-bit is faster but no longer matches
llama.cpp's greedy stream token-for-token.

## Performance

Warm, single-stream, 8-bit default (Apple Silicon; numbers vary by machine):

| metric | value |
|---|---|
| prefill | ~68 tok/s |
| decode | ~22 tok/s |
| TTFT | ~160 ms |

Decode is memory-bandwidth-bound (decode tok/s scales cleanly with weight bit-width), so the next
wins are lower-bit weights and a custom Metal GEMV — not graph fusion.

## Architecture

```
token → embed → 32 × [ attn_norm → (DeltaNet | GQA) → +residual
                       → post_attn_norm → SwiGLU FFN → +residual ] → output_norm → lm_head (tied)
```

**Full-attention layer** (8×): joint Q+gate projection → per-head Q/K RMSNorm → MRoPE (NeoX,
`n_rot=64`, sections `[11,11,10,0]`, base 1e7) → GQA SDPA (16 q-heads / 4 kv-heads, scale
1/√256) → per-head `sigmoid(gate)` → output projection.

**Recurrent layer** (24×): QKV projection → causal short-conv (kernel 4, depthwise) + SiLU →
L2-normed Q/K (16 heads, repeat→32) → **Gated DeltaNet** recurrence (per head, matrix state
`S[128×128]`: `S *= exp(g); kv = Sᵀk; δ = (v−kv)·β; S += k⊗δ; out = Sᵀq`) → gated RMSNorm with the
`z` gate → output projection.

The DeltaNet recurrence runs **token-by-token** for both prefill and decode — the mathematically
exact autoregressive form. (The chunked parallel-prefill form is a possible future optimization.)

## Validation

`tests/golden/raw_*.json` hold greedy (temp=0) token streams captured from `llama-server` on the
same GGUF. `cargo run --release -- validate` regenerates them and asserts exact token equality —
the correctness oracle for the whole hybrid forward pass.

```bash
cargo test --release        # unit tests (dequant block layouts, GGUF parse, byte-BPE tables)
cargo run --release -- validate
```

## Project layout

```
src/
├─ main.rs                 # validate | chat | serve | bench
├─ gguf/{reader,quants}.rs # GGUF v3 parser + ggml dequant (F32/Q8_0/Q6_K/Q5_K/IQ4_NL)
├─ model.rs                # hyperparams, typed layer weights, Weight (f16 | MLX quant), load
├─ ops/{rope,attention,delta}.rs  # MRoPE, GQA SDPA, conv1d + DeltaNet recurrence
├─ engine/{mod,sampler}.rs # Session state, prefill/decode, sampling
├─ chatml.rs               # ChatML render + REPL
├─ server.rs               # axum OpenAI server (dedicated inference worker thread)
└─ bench.rs                # TTFT/TPOT/ITL/E2EL + throughput
```

## Acknowledgements

Inspired by **ds4** (Mac-native, GGUF-on-Metal) and **FlashQwen** (clean text/engine split).
Reference math from [llama.cpp](https://github.com/ggml-org/llama.cpp)
(`qwen35.cpp`, `delta-net-base.cpp`). Not affiliated with Alibaba/Qwen or Apple.
