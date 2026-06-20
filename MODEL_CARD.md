# Model card — Qwen3.5-4B (IQ4_NL GGUF) as run by `qwen35`

This card describes how the **`qwen35` engine** runs the model, not the model's training. For the
upstream model, see Alibaba's Qwen3.5 release.

## Model

- **Architecture:** `qwen35` (Qwen3-Next family) — hybrid Gated-DeltaNet (linear attention) +
  GQA full-attention + SwiGLU. 32 trunk layers (24 recurrent, 8 full-attention).
- **File:** `Qwen3.5-4B-IQ4_NL.gguf` (~2.5 GB). Tied LM head (no separate `output.weight`).
- **Hyperparameters:** hidden 2560, FFN 9216, 16 Q-heads / 4 KV-heads, head_dim 256, MRoPE
  `n_rot=64` sections `[11,11,10,0]` base 1e7, RMS eps 1e-6, vocab 248320, EOS 248046.
- **DeltaNet:** d_conv 4, d_state 128, k-heads 16, v-heads 32, value_dim 4096.

## How this engine runs it

- **Weights:** GGUF k-quants (F32/Q8_0/Q6_K/Q5_K/IQ4_NL) are dequantized byte-exactly to f16 at
  load, then (by default) re-quantized to **MLX 8-bit group-quant** (group 64) for the matmuls.
  Activations flow in f32. `QWEN_QUANT_BITS=0` keeps dense f16; `=4` is faster but lossier.
- **Tokenizer:** GPT-2 byte-level BPE read directly from the GGUF (`tokenizer.ggml.*`,
  `pre=qwen35`), with special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`…).
- **Chat:** hand-written ChatML (text-only) with a thinking-mode toggle (default on). The Jinja2
  tool-call / vision template is **out of scope**.
- **Decoding:** greedy or temperature / top-k / top-p / min-p with a seeded RNG.

## Validation

Greedy (temp=0) decoding is **bit-exact** against `llama-server` on this GGUF for the prompts in
`tests/golden/` at the default 8-bit and at f16. 4-bit weights diverge (greedy argmax shifts).

## Scope & limitations

- **Apple Silicon only** (MLX/Metal). Single model, single stream, text-only.
- No tool-calling, no vision, no batching/continuous batching, no MTP/NextN draft head.
- Context capped at 8192 by default (`max_ctx`); over-long prompts are rejected (HTTP 400).
- Re-quantizing the already-IQ4_NL weights adds a small, bounded precision loss; 8-bit is chosen
  because it does not change the greedy token stream vs the f16 reference.

## Intended use

Local, personal inference and experimentation on a Mac. Outputs inherit the base model's biases
and limitations and may be inaccurate; do not use for high-stakes decisions without review.
