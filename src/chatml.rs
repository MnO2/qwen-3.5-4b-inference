//! Hand-written ChatML rendering + interactive REPL (text-only, thinking toggle).
//!
//! Template (thinking on = assistant turn opens with `<|im_start|>assistant\n` and the model
//! emits its own `<think>…</think>`):
//!   <|im_start|>system\n{system}<|im_end|>\n
//!   <|im_start|>user\n{user}<|im_end|>\n
//!   <|im_start|>assistant\n

use std::io::{self, Write};

use crate::engine::{greedy, Engine, Session};
use crate::tokenizer::Tokenizer;

const MAX_NEW_TOKENS: usize = 2048;

struct Message {
    role: String,
    content: String,
}

/// Render a conversation into a ChatML prompt string, opening the assistant turn.
fn render(messages: &[Message], thinking: bool) -> String {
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

/// Greedy-generate an assistant turn, stopping at `<|im_end|>` or eos. Returns decoded text.
fn generate_turn(engine: &Engine, tok: &Tokenizer, prompt: &str) -> String {
    let mut session = Session::new(engine.hparams());
    let ids = tok.encode(prompt);
    let eos = engine.hparams().eos_token_id;
    let im_end = tok.special_tokens.get("<|im_end|>").copied();

    let mut logits = engine.forward(&mut session, &ids);
    let mut generated: Vec<u32> = Vec::new();
    let mut printed_len = 0usize;
    for _ in 0..MAX_NEW_TOKENS {
        let next = greedy(&logits);
        if next == eos || Some(next) == im_end {
            break;
        }
        generated.push(next);
        // incremental decode: print only the newly-decodable suffix
        let text = tok.decode(&generated);
        if text.len() > printed_len && text.is_char_boundary(printed_len) {
            print!("{}", &text[printed_len..]);
            io::stdout().flush().ok();
            printed_len = text.len();
        }
        logits = engine.forward(&mut session, &[next]);
    }
    println!();
    tok.decode(&generated)
}

/// Interactive chat REPL. Commands: `/reset`, `/think on|off`, `/exit`.
pub fn repl(engine: &Engine, tok: &Tokenizer) {
    let mut messages: Vec<Message> = Vec::new();
    let mut thinking = true;
    println!("qwen35 chat — /think on|off, /reset, /exit. Thinking is {}.", if thinking { "on" } else { "off" });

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
        let reply = generate_turn(engine, tok, &prompt);
        messages.push(Message {
            role: "assistant".to_string(),
            content: reply,
        });
    }
}
