//! OpenAI-compatible HTTP server: `/v1/chat/completions` (SSE streaming + non-streaming),
//! `/v1/models`, `/healthz`.
//!
//! MLX `Array` is `Send` but not `Sync`, and inference is single-stream, so the engine lives on
//! a **dedicated worker thread**. axum handlers (tokio) render+tokenize the prompt, hand a `Job`
//! to the worker over a channel, and stream decoded text back over a per-request channel. This is
//! the FlashQwen engine/text-tier split, collapsed in-process.

use std::convert::Infallible;
use std::sync::mpsc::{Receiver as StdReceiver, Sender as StdSender};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::chatml::{self, Message};
use crate::engine::sampler::SamplingParams;
use crate::engine::{Engine, Session};
use crate::tokenizer::Tokenizer;

const DEFAULT_MAX_TOKENS: usize = 1024;

/// A unit of streamed output from the worker.
enum StreamItem {
    Delta(String),
    Done(&'static str), // finish_reason: "stop" | "length"
}

/// A generation request handed to the worker thread.
struct Job {
    prompt_ids: Vec<u32>,
    params: SamplingParams,
    max_new: usize,
    stop_ids: Vec<u32>,
    tx: UnboundedSender<StreamItem>,
}

#[derive(Clone)]
struct AppState {
    jobs: Arc<Mutex<StdSender<Job>>>,
    tok: Arc<Tokenizer>,
    max_ctx: usize,
}

/// Worker thread: owns the Engine, processes jobs one at a time, streams decoded text deltas.
fn worker_loop(engine: Engine, tok: Arc<Tokenizer>, jobs: StdReceiver<Job>) {
    while let Ok(job) = jobs.recv() {
        let mut session = Session::new(engine.hparams());
        let mut generated: Vec<u32> = Vec::new();
        let mut printed = 0usize;
        let tx = job.tx.clone();
        let n = engine.generate(
            &mut session,
            &job.prompt_ids,
            &job.params,
            job.max_new,
            &job.stop_ids,
            &mut |t| {
                generated.push(t);
                let text = tok.decode(&generated);
                if text.len() > printed && text.is_char_boundary(printed) {
                    let delta = text[printed..].to_string();
                    printed = text.len();
                    // send returns Err if the client disconnected → stop generating
                    return tx.send(StreamItem::Delta(delta)).is_ok();
                }
                true
            },
        );
        let finish = if n >= job.max_new { "length" } else { "stop" };
        let _ = job.tx.send(StreamItem::Done(finish));
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// Build an OpenAI `chat.completion.chunk` JSON line.
fn chunk_json(
    id: &str,
    model: &str,
    role: Option<&str>,
    content: Option<&str>,
    finish: Option<&str>,
) -> String {
    let mut delta = serde_json::Map::new();
    if let Some(r) = role {
        delta.insert("role".into(), json!(r));
    }
    if let Some(c) = content {
        delta.insert("content".into(), json!(c));
    }
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": now_secs(),
        "model": model,
        "choices": [{ "index": 0, "delta": Value::Object(delta), "finish_reason": finish }],
    })
    .to_string()
}

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct ChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMsg>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    max_tokens: Option<usize>,
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    /// Qwen thinking toggle (defaults on).
    enable_thinking: Option<bool>,
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "ok"}))
}

async fn models() -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{"id": "qwen35", "object": "model", "created": now_secs(), "owned_by": "local"}],
    }))
}

async fn chat_completions(State(st): State<AppState>, Json(req): Json<ChatReq>) -> Response {
    let model = req.model.clone().unwrap_or_else(|| "qwen35".to_string());
    let thinking = req.enable_thinking.unwrap_or(true);

    let messages: Vec<Message> = req
        .messages
        .iter()
        .map(|m| Message {
            role: m.role.clone(),
            content: m.content.clone(),
        })
        .collect();
    let prompt = chatml::render(&messages, thinking);
    let prompt_ids = st.tok.encode(&prompt);

    if prompt_ids.len() >= st.max_ctx {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {
                "message": format!("prompt too long: {} tokens >= max_ctx {}", prompt_ids.len(), st.max_ctx),
                "type": "invalid_request_error",
            }})),
        )
            .into_response();
    }

    // sampling params (per-request overrides on top of Qwen defaults)
    let mut params = SamplingParams::default();
    if let Some(v) = req.temperature {
        params.temperature = v;
    }
    if let Some(v) = req.top_p {
        params.top_p = v;
    }
    if let Some(v) = req.top_k {
        params.top_k = v;
    }
    if let Some(v) = req.min_p {
        params.min_p = v;
    }
    if let Some(v) = req.seed {
        params.seed = v;
    }

    let budget = st.max_ctx - prompt_ids.len();
    let max_new = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).min(budget);

    let eos = st.tok.eos_token_id;
    let mut stop_ids = vec![eos];
    if let Some(im_end) = st.tok.special_tokens.get("<|im_end|>").copied() {
        stop_ids.push(im_end);
    }

    let (tx, rx) = unbounded_channel::<StreamItem>();
    let job = Job {
        prompt_ids: prompt_ids.clone(),
        params,
        max_new,
        stop_ids,
        tx,
    };
    if st.jobs.lock().unwrap().send(job).is_err() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": {"message": "inference worker unavailable"}})),
        )
            .into_response();
    }

    let id = format!("chatcmpl-{}", now_secs());
    let prompt_n = prompt_ids.len();

    if req.stream {
        stream_response(rx, id, model)
    } else {
        aggregate_response(rx, id, model, prompt_n).await
    }
}

/// SSE streaming response: role chunk, then content deltas, then a finish chunk + `[DONE]`.
fn stream_response(
    rx: tokio::sync::mpsc::UnboundedReceiver<StreamItem>,
    id: String,
    model: String,
) -> Response {
    let (id1, m1) = (id.clone(), model.clone());
    let first = Event::default().data(chunk_json(&id1, &m1, Some("assistant"), None, None));

    let (id2, m2) = (id.clone(), model.clone());
    let body = UnboundedReceiverStream::new(rx).map(move |item| {
        let data = match item {
            StreamItem::Delta(s) => chunk_json(&id2, &m2, None, Some(&s), None),
            StreamItem::Done(fr) => chunk_json(&id2, &m2, None, None, Some(fr)),
        };
        Ok::<Event, Infallible>(Event::default().data(data))
    });

    let done = Event::default().data("[DONE]");
    let stream = tokio_stream::once(Ok::<Event, Infallible>(first))
        .chain(body)
        .chain(tokio_stream::once(Ok::<Event, Infallible>(done)));

    Sse::new(stream).into_response()
}

/// Non-streaming response: drain the worker channel, return one `chat.completion` JSON.
async fn aggregate_response(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<StreamItem>,
    id: String,
    model: String,
    prompt_n: usize,
) -> Response {
    let mut content = String::new();
    let mut finish = "stop";
    let mut completion_n = 0usize;
    while let Some(item) = rx.recv().await {
        match item {
            StreamItem::Delta(s) => {
                content.push_str(&s);
                completion_n += 1;
            }
            StreamItem::Done(fr) => {
                finish = fr;
                break;
            }
        }
    }
    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": now_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish,
        }],
        "usage": {
            "prompt_tokens": prompt_n,
            "completion_tokens": completion_n,
            "total_tokens": prompt_n + completion_n,
        },
    }))
    .into_response()
}

/// Start the worker thread + axum server. Blocks until shutdown.
pub fn serve(engine: Engine, tok: Arc<Tokenizer>, addr: &str, max_ctx: usize) {
    let (job_tx, job_rx) = std::sync::mpsc::channel::<Job>();
    let worker_tok = tok.clone();
    std::thread::Builder::new()
        .name("qwen35-engine".into())
        .spawn(move || worker_loop(engine, worker_tok, job_rx))
        .expect("spawn worker");

    let state = AppState {
        jobs: Arc::new(Mutex::new(job_tx)),
        tok,
        max_ctx,
    };

    let app = Router::new()
        .route("/healthz", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
        eprintln!("qwen35 serving on http://{addr}  (max_ctx={max_ctx})");
        axum::serve(listener, app).await.expect("serve");
    });
}
