//! GPT-2 byte-level BPE tokenizer, read directly from the GGUF.
//!
//! `tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "qwen35"`.
//! Pre-tokenization regex (QWEN35, from llama.cpp `llama-vocab.cpp`):
//!   `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`
//!   `|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
//!   `|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! Special tokens (<|im_start|>, <|im_end|>, Ⴖ, Ⴝ, etc.) are split out before BPE.

use std::collections::HashMap;

use fancy_regex::Regex;

use crate::gguf::reader::GgufFile;

/// Token type constants (ggml tokenizer.ggml.token_type).
pub const TT_NORMAL: u32 = 1;
pub const TT_CONTROL: u32 = 2;
pub const TT_USER_DEFINED: u32 = 3;
pub const TT_UNUSED: u32 = 4;
pub const TT_BYTE: u32 = 5;

pub struct Tokenizer {
    /// token string → id
    pub vocab: HashMap<String, u32>,
    /// id → token string (for decode)
    pub id_to_token: Vec<String>,
    /// merge pair (a, b) → rank (lower = higher priority)
    pub merge_ranks: HashMap<(String, String), u32>,
    /// GPT-2 byte → unicode char
    byte_encoder: Vec<char>,
    /// unicode char → byte (for decode)
    byte_decoder: HashMap<char, u8>,
    /// special tokens (control + user-defined), string → id
    pub special_tokens: HashMap<String, u32>,
    /// QWEN35 pre-tokenization regex
    pretok_re: Regex,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Self {
        let tokens = g
            .meta
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .expect("tokenizer.ggml.tokens");
        let token_types = g
            .meta
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_array())
            .expect("tokenizer.ggml.token_type");
        let merges = g
            .meta
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_array())
            .expect("tokenizer.ggml.merges");

        let n = tokens.len();
        let mut vocab = HashMap::with_capacity(n);
        let mut id_to_token = Vec::with_capacity(n);
        let mut special_tokens = HashMap::new();
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as u32;
            vocab.insert(tok.clone(), id);
            id_to_token.push(tok.clone());
            let tt = token_types.get(i).copied().unwrap_or(0) as u32;
            if tt == TT_CONTROL || tt == TT_USER_DEFINED || tt == TT_UNUSED {
                special_tokens.insert(tok.clone(), id);
            }
        }

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            // merge format: "a b" (space-separated pair)
            if let Some(idx) = m.find(' ') {
                let a = &m[..idx];
                let b = &m[idx + 1..];
                merge_ranks.insert((a.to_string(), b.to_string()), rank as u32);
            }
        }

        let (byte_encoder, byte_decoder) = build_byte_tables();

        let pretok_re = Regex::new(
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
        .expect("regex");

        let bos_token_id = g
            .meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        let eos_token_id = g
            .meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(248046);

        Tokenizer {
            vocab,
            id_to_token,
            merge_ranks,
            byte_encoder,
            byte_decoder,
            special_tokens,
            pretok_re,
            bos_token_id,
            eos_token_id,
        }
    }

    /// Encode text → token ids. Splits on special tokens first, then BPEs each segment.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // 1. split on special tokens (longest match)
        let segments = self.split_specials(text);
        let mut out = Vec::new();
        for seg in segments {
            if let Some(&id) = self.special_tokens.get(&seg) {
                out.push(id);
            } else {
                self.encode_bpe(&seg, &mut out);
            }
        }
        out
    }

    /// Split text into segments, extracting special tokens verbatim.
    fn split_specials(&self, text: &str) -> Vec<String> {
        if self.special_tokens.is_empty() {
            return vec![text.to_string()];
        }
        // Sort special tokens by length desc so longer ones match first.
        let mut specs: Vec<&String> = self.special_tokens.keys().collect();
        specs.sort_by(|a, b| b.len().cmp(&a.len()));
        let mut result = vec![text.to_string()];
        for sp in &specs {
            let mut new_result = Vec::new();
            for seg in &result {
                if self.special_tokens.contains_key(seg) {
                    new_result.push(seg.clone());
                    continue;
                }
                let mut start = 0;
                while let Some(pos) = seg[start..].find(sp.as_str()) {
                    let abs = start + pos;
                    if abs > start {
                        new_result.push(seg[start..abs].to_string());
                    }
                    new_result.push(sp.to_string());
                    start = abs + sp.len();
                }
                if start < seg.len() {
                    new_result.push(seg[start..].to_string());
                }
            }
            result = new_result;
        }
        result
    }

    /// BPE-encode a non-special text segment.
    fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        // pre-tokenize
        let mut last_end = 0;
        for mat in self.pretok_re.find_iter(text) {
            let m = mat.expect("regex match");
            // gap (shouldn't happen with this regex but be safe)
            if m.start() > last_end {
                // encode the gap as raw bytes
                self.encode_chunk(&text[last_end..m.start()], out);
            }
            self.encode_chunk(m.as_str(), out);
            last_end = m.end();
        }
        if last_end < text.len() {
            self.encode_chunk(&text[last_end..], out);
        }
    }

    /// Byte-encode a pre-token chunk and apply BPE merges.
    fn encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if chunk.is_empty() {
            return;
        }
        // byte-encode: each UTF-8 byte → unicode char via byte_encoder
        let chars: String = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize])
            .collect();
        // BPE
        let tokens = self.bpe(&chars);
        for tok in tokens {
            if let Some(&id) = self.vocab.get(&tok) {
                out.push(id);
            } else {
                // Unknown — emit as raw bytes (each char → its byte token if in vocab)
                for ch in tok.chars() {
                    let s = ch.to_string();
                    if let Some(&id) = self.vocab.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Core BPE: repeatedly merge the lowest-rank pair until stable.
    fn bpe(&self, chars: &str) -> Vec<String> {
        let mut word: Vec<String> = chars.chars().map(|c| c.to_string()).collect();
        if word.len() < 2 {
            return word;
        }
        loop {
            // find the pair with the lowest rank
            let mut min_rank: Option<u32> = None;
            let mut min_idx: Option<usize> = None;
            for i in 0..word.len() - 1 {
                if let Some(&rank) = self
                    .merge_ranks
                    .get(&(word[i].clone(), word[i + 1].clone()))
                    && (min_rank.is_none() || rank < min_rank.unwrap())
                {
                    min_rank = Some(rank);
                    min_idx = Some(i);
                }
            }
            let i = match min_idx {
                Some(i) => i,
                None => break, // no more merges
            };
            // merge pair at i, i+1
            let merged = format!("{}{}", word[i], word[i + 1]);
            word.splice(i..i + 2, std::iter::once(merged));
        }
        word
    }

    /// Decode token ids → text.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let tok = &self.id_to_token[id as usize];
            if self.special_tokens.contains_key(tok) {
                // special tokens: append as UTF-8 directly
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            // reverse byte-encoding: each char → byte
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes.push(b);
                } else {
                    // char not in byte decoder — append as UTF-8
                    bytes.extend_from_slice(ch.to_string().as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// GPT-2 `bytes_to_unicode`: maps each byte 0-255 to a printable unicode char.
fn build_byte_tables() -> (Vec<char>, HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    // printable ASCII + Latin-1 ranges that are already valid chars
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut encoder = vec!['\0'; 256];
    let mut decoder = HashMap::new();
    let mut n = 0u32;
    for b in 0u32..256 {
        let ch = if bs.contains(&(b as u8)) {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
        encoder[b as usize] = ch;
        decoder.insert(ch, b as u8);
    }
    (encoder, decoder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tables_roundtrip() {
        let (enc, dec) = build_byte_tables();
        for b in 0u8..=255 {
            let ch = enc[b as usize];
            assert_eq!(dec[&ch], b, "byte {b} roundtrip");
        }
    }
}
