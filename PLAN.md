# Plan: `qwen35` — a Rust + MLX inference engine for Qwen3.5-4B (GGUF, IQ4_NL) on Apple Silicon

> Status: **DRAFT for review.** No code written yet. This document is the deliverable for the
> "generate a plan first" step. Read it, push back on anything, then I start at Phase 0.

---

## 0. TL;DR

Build a small, from-scratch inference engine in **Rust** that runs exactly one model —
`bin/Qwen3.5-4B-IQ4_NL.gguf` — on Mac, using **Apple's MLX** (via the `mlx-rs` crate) as the
compute backend. One in-process binary with `chat` / `serve` / `bench` subcommands, taking the
clean separation-of-concerns from **FlashQwen** and the Mac-native, GGUF-on-Metal ethos from
**ds4**.

### The one thing that changes everything

**Qwen3.5-4B is NOT a vanilla transformer.** Inspecting the GGUF metadata and tensor list, and
confirming against llama.cpp's `src/models/qwen35.cpp`, the architecture is `qwen35` — a
**hybrid Gated-DeltaNet (linear attention) + full GQA attention + SwiGLU MLP** stack
(the Qwen3-Next family). Of the 32 layers:

- **24 "recurrent" layers** are **Gated DeltaNet** linear-attention blocks. They carry a
  recurrent state (a `[128×128]` matrix per head) updated by the **delta rule**, plus a causal
  short-conv (`conv1d`, kernel 4) in front. No KV cache.
- **8 "full attention" layers** (every 4th: layers 3, 7, 11, 15, 19, 23, 27, 31) are standard
  GQA with Q/K RMSNorm, **MRoPE**, and a per-head sigmoid gate on the attention output.

So this is closer to "Qwen3-Next / Jamba-style hybrid" than to the dense Qwen3 that FlashQwen
targets. The recurrent layers are the interesting part: they need a **stateful, per-step
recurrence** for decode and a **chunked parallel form** (WY representation + triangular solve)
for efficient prefill.

This is more ambitious than a plain transformer but it is well-defined: llama.cpp's
`qwen35.cpp` + `delta.cpp` are a complete, readable reference for the math, and every primitive
the architecture needs exists in `mlx-rs` (verified — see §5).

---

## 1. What I borrow from each reference

### From `ds4/` (C, Mac-native, GGUF)

- **GGUF is the weight format.** ds4's `ds4.c` parses the GGUF header/metadata and mmaps tensors;
  `gguf-tools/quants.c` has the exact block layouts for the k-quants. We reproduce the GGUF
  parser and the dequant routines in Rust, byte-for-byte against ggml.
- **Mac-first.** ds4 ships custom Metal kernels (`metal/*.metal`) for IQ4_NL-style dequant +
  matmul. We do **not** write Metal by hand in v1 (MLX gives us optimized Apple-Silicon kernels
  for free); we keep ds4's "4-bit weights stay small on the GPU" idea as a Phase-3 optimization.
- **Single-model focus, narrow & vertical.** ds4 is one model, one path. Same here.
- **Test vectors.** ds4 keeps `tests/test-vectors/` golden outputs to catch regressions. We do
  the same (see §7, Phase 0) — essential for a hybrid model that is easy to get subtly wrong.

### From `FlashQwen/` (Go + C++/CUDA, Qwen3)

- **Clean two-tier split**: a *text tier* (tokenizer, ChatML, stop tokens, HTTP/CLI) and an
  *engine tier* (weights, prefill, decode, sampler) that speaks only token ids. We adopt this,
  but **collapse it into one in-process Rust binary** — no gRPC, no subprocess, because MLX is a
  library (unlike FlashQwen's separate CUDA engine process).
- **Command surface**: `chat` (interactive REPL, `/reset` `/think on|off` `/exit`), `serve`
  (OpenAI-compatible `/v1/chat/completions` streaming + non-streaming, `/v1/models`, `/healthz`),
  `bench` (TTFT/TPOT/ITL/E2EL + throughput/goodput).
- **Hand-written ChatML renderer** instead of a Jinja2 engine (FlashQwen does this in Go). The
  GGUF's `tokenizer.chat_template` is a huge Jinja2 blob with vision + tools; for text-only
  inference we render `<|im_start|>…<|im_end|>` by hand and support the thinking-mode toggle.
- **Engine = pure executor (token ids in, token ids out)**; sampling lives in the engine; the
  text tier never touches logits.

### What we deliberately do NOT carry over

- ds4's distributed inference, KV store, agent mode, server, ROCm/CUDA backends, MoE — out of
  scope (Qwen3.5-4B is dense, single-device, personal-Mac).
- FlashQwen's CUDA-graph decode capture, PagedAttention, continuous batching — Phase 3+ at the
  earliest; v1 is single-stream, which is what "run one model on my Mac" means.

---

## 2. Design decisions (and why)

| Decision | Choice | Rationale |
|---|---|---|
| Compute backend | **MLX (`mlx-rs` 0.25)** | "Mac with MLX" was the ask. MLX gives optimized Apple-Silicon matmul/conv/attention, unified memory, lazy graphs, and `compile` — without us hand-writing Metal. Verified every op the arch needs exists (§5). |
| Weight storage on GPU (v1) | **Dequant to `float16` MLX arrays at load** | IQ4_NL/Q5_K/Q6_K are non-linear ggml formats MLX can't consume directly. Dequantizing once at load is lossless and simple. ~8 GB for a 4B model — fits any ≥16 GB Mac. |
| Weight storage on GPU (v3) | **Keep 4-bit on GPU** via `mlx-rs::nn::quantized` (re-quantize to MLX group-quant at load) **or** a custom Metal IQ4_NL kernel (ds4-style) | Decode is memory-bound; 4-bit reads are ~3× faster than f16. Re-quant to MLX's format is the low-effort path; a custom kernel is the high-effort path. Punted to Phase 3. |
| Process model | **Single in-process Rust binary** | MLX is a library; no need for FlashQwen's gRPC+subprocess bridge. Simpler, lower latency, one artifact. |
| Tokenizer | **GPT-2 BPE read directly from the GGUF** (`tokens` + `merges` + `token_type`, `pre=qwen35`) | The GGUF is our only source of truth; we shouldn't need a separate `tokenizer.json`. Implement byte-level BPE in Rust. |
| Chat template | **Hand-written ChatML (text-only, thinking toggle)** | Full Jinja2 (vision/tools) is out of scope for text inference. Mirrors FlashQwen. |
| Prefill for recurrent layers | **Chunked DeltaNet (chunk=64, WY + triangular solve)** | Matches llama.cpp; parallel & fast. `mlx-rs::linalg::solve_triangular` is the exact `ggml_solve_tri` equivalent (verified). Decode uses the autoregressive delta rule (1 token). |
| Validation | **Golden vectors from llama.cpp** | Bit-exact-ish comparison of token streams / hidden states for fixed prompts + seeds. Non-negotiable for a hybrid model. |
| Scope | **One model, one file, text-only, single stream** | Matches the request and keeps the codebase small (the FlashQwen ethos). |

---

## 3. The model, precisely (from the GGUF + `qwen35.cpp`)

### 3.1 Hyperparameters (read from GGUF metadata, verified)

```
arch                       = qwen35   (Qwen3_5ForCausalLM)
n_layer                    = 32
n_embd  (hidden)           = 2560
n_ff    (FFN intermediate) = 9216     (SwiGLU, parallel gate/up)
n_head  (Q heads)          = 16
n_head_kv (KV heads, GQA)  = 4
head_dim                   = 256      (key_length = value_length = 256)
rope.dimension_count       = 64       (MRoPE: only 64 of 256 dims rotated)
rope.dimension_sections    = [11, 11, 10, 0]   → 3 freq groups of 22/22/20 dims + 0
rope.freq_base             = 10,000,000
rms_eps                    = 1e-6
vocab                      = 248,320
eos_token_id               = 248,046  (also a stop token)
pad_token_id               = 248,055
// DeltaNet / "SSM" params (tensor names reuse the ssm_ prefix but it's delta-net, not Mamba):
ssm.conv_kernel  (d_conv)  = 4
ssm.state_size   (d_state) = 128      (= head_k_dim = head_v_dim)
ssm.group_count  (n_group) = 16       (num_k_heads)
ssm.time_step_rank(dt_rank)= 32       (num_v_heads)
ssm.inner_size   (d_inner) = 4096     (= value_dim = head_v_dim * num_v_heads = 128*32)
full_attention_interval    = 4
// NextN/MTP: absent in this 4B (no n_layer_nextn) → 32 trunk layers only.
// output (lm_head) is tied to token_embd (no separate output.weight tensor).
```

### 3.2 Layer pattern

`is_recurrent(i) = (i+1) % 4 != 0` → **24 recurrent** (DeltaNet) layers
{i: 0,1,2,4,5,6,8,9,10,…} and **8 full-attention** layers {3,7,11,15,19,23,27,31}.
Confirmed: the tensor dump shows exactly 24 blocks with `ssm_*` tensors and 8 blocks with
`attn_q/k/v/output/q_norm/k_norm` tensors.

### 3.3 Tensors & quant types actually present

| Tensor(s) | dtype | count | notes |
|---|---|---|---|
| `token_embd.weight` (tied lm_head) | Q6_K | 1 | [2560, 248320] |
| `output_norm.weight`, all `attn_norm`, `post_attention_norm`, `attn_q_norm`, `attn_k_norm`, `ssm_norm`, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d.weight` | F32 | 177 | norms + small recurrent params |
| `ssm_alpha.weight`, `ssm_beta.weight` | Q8_0 | 48 | [2560, 32] each, per recurrent layer |
| `attn_v.weight`, `ssm_out.weight` | Q5_K | 32 | value/recurrent-output projections |
| `attn_qkv`, `attn_gate`, `attn_q`, `attn_k`, `attn_output`, `ffn_gate/up/down` | **IQ4_NL** | 168 | the big matmuls |

→ The GGUF loader must dequant **F32, Q8_0, Q6_K, Q5_K, IQ4_NL** (and F16/Q4_0/etc. defensively).
IQ4_NL = block of 32, 18 bytes: `f16 scale d` + 32×4-bit indices into a fixed `kvalues_iq4nl[16]`
(f16) non-linear LUT. Block layouts taken verbatim from ggml `quants.c` (ds4 has a copy at
`gguf-tools/quants.c`).

### 3.4 Full-attention layer dataflow (8 layers)

```
x                                                         # [n_tokens, 2560]
h = rmsnorm(x, attn_norm)
QG = attn_q(h)            # [n_tokens, 8192] = 16 heads × 256 × 2  (Q and gate interleaved per head)
Q  = QG[..., 0::2*head_dim]  (view, stride 2*256)            # [256, 16, n_tokens]
g  = QG[..., 1::2*head_dim]  (view)                          # [256, 16, n_tokens]  (the gate)
Q  = rmsnorm(Q, attn_q_norm)                                 # per-head RMSNorm over head_dim
K  = attn_k(h) → [256, 4, n_tokens];  K = rmsnorm(K, attn_k_norm)
V  = attn_v(h) → [256, 4, n_tokens]
Q,K = MRoPE(Q, K, positions, sections=[11,11,10,0], base=1e7)  # NeoX-style, 64 rotated dims
a  = SDPA(Q,K,V) * (1/sqrt(256))   # causal; GQA: K,V broadcast 4→16 heads
a  = a * sigmoid(g)                                          # per-head output gate
a  = reshape [n_tokens, 4096]  → attn_output(a) → [n_tokens, 2560]
x  = x + a
x  = x + FFN(rmsnorm(x, post_attention_norm))               # SwiGLU: down(silu(gate(h))*up(h))
```

KV cache: standard, per full-attn layer, shape `[max_ctx, n_head_kv=4, head_dim=256]` × (K,V),
f16. Only 8 layers need it.

### 3.5 Recurrent (DeltaNet) layer dataflow (24 layers)

Two persistent states per layer per sequence:

- `conv_state`: `[d_conv-1=3, conv_channels=8192]`  (the short-conv buffer)
- `ssm_state`:  `[head_v_dim=128, head_v_dim=128, num_v_heads=32]`  (the delta-rule matrix state)

```
x                                                            # [n_tokens, 2560]
h = rmsnorm(x, attn_norm)
qkv = attn_qkv(h)    # [n_tokens, 8192] = Q[2048] | K[2048] | V[4096]
                    #   key_dim   = d_state*n_group      = 128*16 = 2048  (Q,K, num_k_heads=16)
                    #   value_dim = d_state*dt_rank      = 128*32 = 4096  (V, num_v_heads=32)
z   = attn_gate(h)   # [n_tokens, 4096]  (the "z" gate for the gated norm)
beta = sigmoid(ssm_beta(h))            # [n_tokens, 32]   (input gate, per v_head)
alpha = softplus(ssm_alpha(h) + ssm_dt.bias) * ssm_a   # [n_tokens, 32]
                    # ssm_a is the (negative) decay per head, used directly (A_NOSCAN)
                    # gate = alpha_softplus * ssm_a   →  negative decay log-factor per v_head
# ---- causal short-conv (stateful) ----
conv_in = concat(conv_state[3,8192], qkv, dim=time)        # [3+n_tokens, 8192]
conv_out = silu(causal_conv1d(conv_in, ssm_conv1d[4,8192])) # [n_tokens, 8192]
conv_state ← last 3 rows of conv_in                         # update state
Qc,Kc,Vc = split(conv_out, [2048,2048,4096])                # reshape to heads:
  Qc,Kc: [128, 16, n_tokens];  Vc: [128, 32, n_tokens]
  Qc,Kc L2-normalized (eps=rms_eps); repeat 16→32 heads to match V
# ---- Gated DeltaNet core ----
if n_tokens == 1:        # DECODE (autoregressive delta rule, per v_head h, matrix S[128,128]):
  S = S * exp(gate)                       # decay
  kv_mem = Sᵀ @ k                          # [128,1]
  v_diff = v - kv_mem
  S = S + v_diffᵀ @ (k * beta)            # delta-rule outer-product update
  out = Sᵀ @ q                            # [128,1]
else:                    # PREFILL (chunked, chunk=64, WY repr + triangular solve)
  # gate cumsum → decay masks; build attn = solve_tri(I+L, ...) ; k_cumdecay; etc.
  # exactly mirrors llama.cpp delta.cpp build_delta_net_unified_chunking (GDA mode).
out = reshape [n_tokens, 4096]
ssm_state ← S                             # update state
# ---- gated norm + output proj ----
out = rmsnorm(out, ssm_norm) * silu(z)    # ssm_norm is [128] (per head_v_dim), broadcast
x  = x + ssm_out(out)                     # ssm_out [4096,2560] → [n_tokens,2560]
x  = x + FFN(rmsnorm(x, post_attention_norm))
```

> The exact chunked math (decay mask via `exp(gcs_j - gcs_i)`, the `(I+L)X=I` triangular solve,
> `k_cumdecay`, `v_new = v - k_cumdecay@S`, `out = q@g.exp()@S + attn@v_new`, and the per-chunk
> state update `S = S*exp(g_last) + key_gdiffᵀ @ v_new`) is reproduced 1:1 from
> `llama.cpp/src/models/delta.cpp::build_delta_net_unified_chunking` (GDA branch — this model is
> GDA: gate shape `[H_v, n_tokens]`, not KDA). Decode mirrors `..._autoregressive`.

### 3.6 LM head

`logits = rmsnorm(x_final, output_norm) @ token_embd.weightᵀ` (tied). Sampler on `logits`.

---

## 4. Tokenizer & ChatML (text tier)

- **BPE**: GPT-2 byte-level BPE, vocab/merges/token-types read from `tokenizer.ggml.*`.
  `pre = qwen35` tweaks the pre-tokenization regex — match llama.cpp's `tokenizer.rs` /
  `ggml` BPE pre-tokenizer for Qwen. Special tokens: `<|im_start|>`, `<|im_end|>`,
  `<|endoftext|>`, `<think>`/`</think>`, eos 248046, pad 248055.
- **ChatML (hand-written, text-only)**:

  ```
  <|im_start|>system\n{system}<|im_end|>\n
  <|im_start|>user\n{user}<|im_end|>\n
  <|im_start|>assistant\n[<think>\n{reasoning}\n</think>\n\n]{content}<|im_end|>\n
  ```

  `/think on|off` toggles whether the assistant turn opens with `<think>\n` (thinking) or
  `<think>\n\n</think>\n\n` (non-thinking), matching the template's `enable_thinking` branch.
  Stop on `<|im_end|>` / eos. Stream-decode with the UTF-8 boundary handling FlashQwen uses
  (hold back partial runes).
- **Out of scope**: the Jinja2 tool-call format (`<function=…>…</function>`) and any vision
  tokens (`<|vision_start|>`, `<|image_pad|>`). Text-only.

---

## 5. MLX op availability (verified against `mlx-rs` 0.25 source)

Every primitive the architecture needs is present in `mlx-rs`:

| Need | mlx-rs | Status |
|---|---|---|
| matmul, add, mul, sub, reshape, slice/view, transpose, concat, pad | `Array` + `ops::*` | ✅ |
| RMSNorm | `nn::normalization` | ✅ |
| SiLU, sigmoid, exp, softplus, scale, l2_norm | `ops::*` / `nn::activation` | ✅ |
| causal conv1d (kernel 4) | `ops::conv1d` (stride/pad/dil/groups) — left-pad by 3 | ✅ |
| cumsum (gate cumsum in chunked delta-net) | `ops::cumulative` (`cumsum`/`cumprod`) | ✅ |
| **triangular solve** (chunked delta-net `(I+L)X=I`) | **`linalg::solve_triangular`** (upper flag) — exact `ggml_solve_tri` equiv | ✅ |
| general solve / lu / tri_inv (fallbacks) | `linalg::solve`, `lu`, `tri_inv` | ✅ |
| RoPE base | `nn::positional_encoding` (we add MRoPE sections wrapper) | ✅ (custom MRoPE) |
| quantized matmul (Phase 3) | `nn::quantized` | ✅ |
| graph compile (Phase 3 decode) | `transforms::compile` | ✅ |

Build: `mlx-rs` default features (`metal` + `accelerate`); it bundles `mlx-c` via `mlx-sys`, so
no separate MLX install needed. Requires Apple Silicon (we're on Mac). MSRV 1.83; local rustc is
1.94.

---

## 6. Project layout (proposed)

One Cargo workspace, one binary, mirroring FlashQwen's module split but in Rust + in-process:

```
qwen-3.5-4b-inference/
├─ bin/Qwen3.5-4B-IQ4_NL.gguf          # (gitignored — already here)
├─ Cargo.toml                          # workspace + crate
├─ README.md  /  MODEL_CARD.md
├─ PLAN.md                             # this file
├─ tests/
│  ├─ golden/                          # llama.cpp reference outputs (prompts + token streams)
│  └─ ...                              # unit + integration tests
└─ src/
   ├─ main.rs                          # clap: chat | serve | bench ; --model path ; --max-ctx ; --addr
   ├─ gguf/
   │  ├─ mod.rs                        # header + metadata KV parser, mmap
   │  ├─ quants.rs                     # dequant F32/F16/Q8_0/Q6_K/Q5_K/IQ4_NL → f16 (ggml-exact)
   │  └─ tensors.rs                    # tensor-info table, offset/dtype/dims
   ├─ model.rs                         # HyperParams, LayerWeights (typed per kind), load→mlx Arrays
   ├─ ops/
   │  ├─ mod.rs
   │  ├─ rope.rs                       # MRoPE with sections [11,11,10,0], NeoX rotate-half
   │  ├─ norm.rs                       # RMSNorm, L2Norm, gated-norm (norm*silu(z))
   │  ├─ conv.rs                       # stateful causal conv1d (decode + prefill)
   │  └─ delta_net.rs                  # autoregressive decode + chunked prefill (GDA)
   ├─ engine/
   │  ├─ mod.rs                        # Engine: holds weights + per-session State
   │  ├─ state.rs                      # Session: conv_state + ssm_state (recurrent) + KV (full-attn)
   │  ├─ forward.rs                    # prefill(T tokens) + decode(1 token) → logits
   │  └─ sampler.rs                    # greedy / temperature / top-p / min-p ; argmax on GPU
   ├─ tokenizer.rs                     # GPT-2 BPE from GGUF; encode/decode; special tokens
   ├─ chatml.rs                        # render messages → prompt; stream-decode ids → text
   ├─ server.rs                        # axum: /v1/chat/completions (SSE stream + non-stream), /v1/models, /healthz
   └─ bench.rs                         # TTFT/TPOT/ITL/E2EL + req/tok throughput (+ optional goodput SLOs)
```

Deps (preliminary): `mlx-rs`, `clap`, `axum` + `tokio` (server/SSE), `rustyline` (REPL),
`half` (f16), `bytemuck`, `memmap2`, `regex` (BPE pre-tokenize), `serde`/`serde_json`,
`thiserror`, `tracing`. No ML framework besides MLX; no HF tokenizers crate (we read GGUF).

---

## 7. Phased roadmap (each phase ends in a working, validated binary)

### Phase 0 — Recon & lock the contract (no model code yet)

1. Build a throwaway `mlx-rs` smoke test (matmul + `solve_triangular` + `conv1d` + `cumsum`) to
   confirm the toolchain links on this Mac.
2. Generate **golden vectors**: run llama.cpp (or `llama-server`) on `bin/Qwen3.5-4B-IQ4_NL.gguf`
   for a small fixed prompt set (greedy, temp=0) and capture the token-id stream + a few hidden
   states; store under `tests/golden/`. (If llama.cpp isn't handy, capture at least exact token
   streams for 3–5 prompts another way.) This is the correctness oracle for every later phase.
3. Lock the exact dequant block layouts (F32/Q8_0/Q6_K/Q5_K/IQ4_NL) from ggml `quants.c` and
   write them as Rust constants/structs + a unit test that round-trips a known block.
4. Finalize MRoPE semantics (`ggml_rope_multi` with sections; confirm `n_rot=64`, NeoX) and the
   conv1d kernel orientation (`ggml_ssm_conv` reversal convention).
5. Confirm the Qwen BPE pre-tokenization regex (`pre=qwen35`).

**Gate**: golden vectors captured; dequant unit tests pass; mlx-rs links.

### Phase 1 — Core correctness (f16 weights, greedy, CLI chat)

- `gguf/`: parse header + metadata, mmap, dequant all 5 formats → f16 MLX arrays.
- `model.rs`: typed `LayerWeights` (FullAttn vs DeltaNet), load.
- `ops/`: MRoPE, RMSNorm, L2Norm, gated-norm, stateful conv1d, **DeltaNet decode (autoregressive)**
  and **DeltaNet prefill (chunked, via `solve_triangular`)**, full-attn GQA (prefill batched
  causal + decode), SwiGLU FFN.
- `engine/`: `Session` state (conv/ssm per recurrent layer, KV per full-attn layer); `prefill` +
  `decode` → logits; greedy sampler.
- `tokenizer.rs` + `chatml.rs`: BPE + ChatML render + stream decode.
- `main.rs`: `chat` subcommand (rustyline REPL, `/reset`, `/exit`).

**Gate**: `chat` produces coherent text **and** the greedy token stream matches the golden
vectors for the test prompts (tolerance for last-mile fp differences; aim for exact token
equality on short prompts). This is the make-or-break validation.

### Phase 2 — Serve + sampling

- `sampler.rs`: temperature, top-p, min-p (Qwen default min_p=0.05), seeded RNG; argmax-on-GPU
  for greedy batches.
- `server.rs`: OpenAI-compatible `/v1/chat/completions` (streaming SSE + non-streaming),
  `/v1/models`, `/healthz`; per-request sampling params; prompt-too-long → 400; context-full
  handling.
- Context management: session reset, max-ctx clamping, state eviction policy for the recurrent
  layers (recompute conv/ssm state from scratch on reset).
- `bench.rs`: synthetic OpenAI load → TTFT/TPOT/ITL/E2EL + request/token throughput (+ optional
  goodput SLOs), mirroring FlashQwen's bench.

**Gate**: server passes a curl-based streaming test; bench reports sane numbers; sampling
matches llama.cpp for a few temp/top-p seeds.

### Phase 3 — Performance

- **4-bit weights on GPU** (decode is memory-bound): re-quantize the IQ4_NL/Q5_K/Q6_K/Q8_0
  matmuls to MLX group-quant at load and use `mlx-rs::nn::quantized` matmul — *or* write a
  custom Metal IQ4_NL dequant+GEMV kernel (ds4-style) for max throughput. Pick based on a
  benchmark.
- `transforms::compile` the fixed-shape decode graph for low per-step overhead.
- KV cache for full-attn layers: keep simple (v1) → optionally paged (v2) if we add batching.
- Measure tok/s decode and prefill t/s; document on a couple of Mac classes (M-series).

**Gate**: decode tok/s improves measurably vs Phase 2 f16 baseline; no golden-vector regression.

### Phase 4 — Polish

- README (usage, build, benchmarks, architecture explainer with the DeltaNet diagrams),
  MODEL_CARD, CONTRIBUTING.
- CI on a Mac runner: build + unit tests + golden-vector check.
- Hardening: error taxonomy, graceful OOM, cancel/abort frees states.

---

## 8. Risks & open questions (to resolve in Phase 0)

1. **DeltaNet chunked prefill in MLX** — `solve_triangular` exists (verified), but the chunked
   kernel also needs `tri`/`diag`/causal-mask construction and careful permute/reshape choreography.
   *Mitigation*: port `delta.cpp` line-by-line; if `solve_triangular` batch semantics are awkward,
   fall back to `linalg::solve` (general, correct, slightly slower). Golden vectors catch errors.
2. **MRoPE correctness** — sections `[11,11,10,0]`, `n_rot=64`, NeoX. Must match `ggml_rope_multi`
   exactly or full-attn layers go wrong. *Mitigation*: unit test RoPE against ggml outputs.
3. **GGUF dequant exactness** — 5 formats, IQ4_NL's non-linear LUT and Q5_K/Q6_K super-blocks
   are fiddly. *Mitigation*: byte-exact unit tests vs ggml for each format before integration.
4. **Qwen BPE pre-tokenization** (`pre=qwen35`) — wrong regex → tokenization drift. *Mitigation*:
   round-trip + exact-match encode tests against llama.cpp for sample strings.
5. **Stateful correctness across prefill→decode** — the chunked prefill must leave `conv_state`
   and `ssm_state` in *exactly* the form an equivalent autoregressive run would. *Mitigation*:
   golden vectors + a property test (prefill N tokens then decode 1 == decode N+1 tokens from
   scratch, within tolerance).
6. **mlx-rs maturity** — "active development"; possible rough edges on optional-arg macros /
   batched `solve_triangular`. *Mitigation*: drop to `mlx-sys` (raw C API) for any one op if
   needed; the C API is stable.
7. **Memory** — f16 weights ~8 GB + states/KV. Fine on ≥16 GB Macs; we'll log resident size and
   cap `max-ctx` for smaller machines. Phase 3 4-bit cuts weights to ~2.4 GB.

Decisions (locked by review):

- **llama.cpp availability**: ✅ installed — Homebrew build `9730` (`llama-cli` / `llama-server` /
  `llama-bench` in `/opt/homebrew/bin`). Golden vectors will be captured directly from it in
  Phase 0.
- **Server scope**: CLI `chat` is the **Phase-1** deliverable; the OpenAI server is **Phase 2**.
- **Thinking mode**: defaults **on** for `chat` (assistant turn opens with `<|im_start|>assistant\n`);
  `/think off` disables it.
- **Project home**: Rust crate lives **inside** `qwen-3.5-4b-inference/` (alongside the gitignored
  `bin/`).

---

## 9. What "done" looks like

A single `qwen35` binary:

```bash
cargo run --release -- chat    --model bin/Qwen3.5-4B-IQ4_NL.gguf   # interactive, /think /reset
cargo run --release -- serve   --model bin/Qwen3.5-4B-IQ4_NL.gguf --addr 127.0.0.1:8000
cargo run --release -- bench   --model bin/Qwen3.5-4B-IQ4_NL.gguf
```

that runs Qwen3.5-4B on this Mac via MLX, produces text matching llama.cpp on the golden prompts,
serves an OpenAI-compatible API, and benchmarks honestly — in a codebase small enough to read
end-to-end, inspired by ds4's Mac-native focus and FlashQwen's clean design.
