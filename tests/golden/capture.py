#!/usr/bin/env python3
"""Capture golden vectors from a running llama-server for qwen35 validation.

Usage: python3 capture.py <base_url> <out_dir>
Polls /health, then runs a fixed prompt set at temperature=0 (greedy) and saves
each result (prompt, generated text, token ids, settings) as JSON in <out_dir>.
"""
import json
import sys
import time
import urllib.request
import urllib.error

BASE = sys.argv[1].rstrip("/")
OUT  = sys.argv[2]

def post(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())

def tokenize(text):
    """Return token ids for `text` via the server's /tokenize endpoint."""
    return post("/tokenize", {"content": text}).get("tokens", [])

def gen_ids_via_diff(prompt, generated):
    """Recover generated token ids by tokenizing prompt and prompt+generated.

    BPE is left-to-right, so tokenize(prompt+generated) == prompt_ids + gen_ids
    (no cross-boundary merges because the prompt is already a tokenized prefix).
    Falls back to tokenize(generated) if the prefix assumption breaks.
    """
    full = tokenize(prompt + generated)
    head = tokenize(prompt)
    if full[: len(head)] == head and len(full) > len(head):
        return full[len(head):]
    return tokenize(generated)

# wait for ready
for _ in range(90):
    try:
        h = get("/health")
        if h.get("status") == "ok":
            break
    except Exception:
        pass
    time.sleep(1)
else:
    sys.exit("server not ready")

# Raw LM golden vectors (greedy). logprobs=1 to get token ids.
RAW_PROMPTS = [
    ("raw_capital",     "The capital of France is",         12),
    ("raw_meaning",     "The meaning of life is",           16),
    ("raw_once",        "Once upon a time",                 16),
    ("raw_counting",    "1, 2, 3, 4, 5, 6,",                12),
    ("raw_translate",   "Translate to French: 'hello' -> ", 12),
]

for name, prompt, n in RAW_PROMPTS:
    body = {
        "prompt": prompt,
        "temperature": 0.0,
        "n_predict": n,
        "stream": False,
        "logprobs": 1,           # ask for token ids
        "seed": 0,
    }
    d = post("/completion", body)
    text = d.get("content") or ""
    # This server build returns no logprobs/token ids on /completion, so recover
    # them exactly via /tokenize of prompt vs prompt+generated.
    token_ids = gen_ids_via_diff(prompt, text)
    out = {
        "name": name,
        "kind": "raw_lm",
        "prompt": prompt,
        "prompt_tokens": d.get("tokens_evaluated"),
        "n_predict": n,
        "generated_text": text,
        "generated_token_ids": token_ids,
        "settings": {
            "temperature": body["temperature"],
            "seed": body["seed"],
            "top_p": d.get("generation_settings", {}).get("top_p"),
            "min_p": d.get("generation_settings", {}).get("min_p"),
        },
        "timings": d.get("timings"),
    }
    p = f"{OUT}/{name}.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{name}] prompt_tokens={out['prompt_tokens']} gen_ids={token_ids} text={out['generated_text']!r}")

# One chat golden vector: thinking ON, enough tokens to produce content.
chat = {
    "model": "qwen35",
    "messages": [{"role": "user", "content": "What is 2+2? Answer in one word."}],
    "temperature": 0.0,
    "max_tokens": 256,
    "stream": False,
    "seed": 0,
}
d = post("/v1/chat/completions", chat)
c = d["choices"][0]
out = {
    "name": "chat_math_think_on",
    "kind": "chat",
    "messages": chat["messages"],
    "reasoning_content": c["message"].get("reasoning_content"),
    "content": c["message"].get("content"),
    "finish_reason": c.get("finish_reason"),
    "usage": d.get("usage"),
    "settings": {"temperature": 0.0, "seed": 0, "max_tokens": 256},
}
with open(f"{OUT}/chat_math_think_on.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"[chat_math_think_on] finish={out['finish_reason']} content={out['content']!r} reasoning_len={len(out['reasoning_content'] or '')}")

print("DONE")
