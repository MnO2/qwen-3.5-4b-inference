//! Hand-written ChatML rendering + interactive REPL (text-only, thinking toggle).
//!
//! Template (thinking on = assistant turn opens with `<|im_start|>assistant\n` and the model
//! emits its own `<think>…</think>`):
//!   <|im_start|>system\n{system}<|im_end|>\n
//!   <|im_start|>user\n{user}<|im_end|>\n
//!   <|im_start|>assistant\n

use std::io::{self, Write};

use crate::engine::sampler::SamplingParams;
use crate::engine::{Engine, Session};
use crate::tokenizer::Tokenizer;

const MAX_NEW_TOKENS: usize = 2048;

pub struct Message {
    pub role: String,
    pub content: String,
}

/// Render a conversation into a ChatML prompt string, opening the assistant turn.
pub fn render(messages: &[Message], thinking: bool) -> String {
    let mut s = String::new();
    for m in messages {
        s.push_str("<|im_start|>");
        s.push_str(&m.role);
        s.push('\n');
        s.push_str(&m.content);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    if !thinking {
        // non-thinking branch: pre-fill an empty think block
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

/// Sample an assistant turn, stopping at `<|im_end|>` or eos. Streams to stdout, returns the text.
fn generate_turn(
    engine: &Engine,
    tok: &Tokenizer,
    prompt: &str,
    params: &SamplingParams,
) -> String {
    let mut session = Session::new(engine.hparams());
    let ids = tok.encode(prompt);
    let eos = engine.hparams().eos_token_id;
    let mut stop_ids = vec![eos];
    if let Some(im_end) = tok.special_tokens.get("<|im_end|>").copied() {
        stop_ids.push(im_end);
    }

    let mut generated: Vec<u32> = Vec::new();
    let mut printed_len = 0usize;
    engine.generate(
        &mut session,
        &ids,
        params,
        MAX_NEW_TOKENS,
        &stop_ids,
        &mut |next| {
            generated.push(next);
            // incremental decode: print only the newly-decodable suffix
            let text = tok.decode(&generated);
            if text.len() > printed_len && text.is_char_boundary(printed_len) {
                print!("{}", &text[printed_len..]);
                io::stdout().flush().ok();
                printed_len = text.len();
            }
            true
        },
    );
    println!();
    tok.decode(&generated)
}

/// Interactive chat REPL. Commands: `/reset`, `/think on|off`, `/exit`.
pub fn repl(engine: &Engine, tok: &Tokenizer) {
    let mut messages: Vec<Message> = Vec::new();
    let mut thinking = true;
    let mut params = SamplingParams::default();
    let mut turn: u64 = 0;
    println!(
        "qwen35 chat — /think on|off, /reset, /exit. Thinking is {}.",
        if thinking { "on" } else { "off" }
    );

    let stdin = io::stdin();
    loop {
        print!("\n> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break; // EOF
        }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        match line.as_str() {
            "/exit" | "/quit" => break,
            "/reset" => {
                messages.clear();
                println!("(conversation reset)");
                continue;
            }
            "/think on" => {
                thinking = true;
                println!("(thinking on)");
                continue;
            }
            "/think off" => {
                thinking = false;
                println!("(thinking off)");
                continue;
            }
            "" => continue,
            _ => {}
        }
        messages.push(Message {
            role: "user".to_string(),
            content: line,
        });
        let prompt = render(&messages, thinking);
        params.seed = turn;
        turn += 1;
        let reply = generate_turn(engine, tok, &prompt, &params);
        messages.push(Message {
            role: "assistant".to_string(),
            content: reply,
        });
    }
}
