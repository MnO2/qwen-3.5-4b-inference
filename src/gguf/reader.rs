//! GGUF v3 parser — header, metadata KV, tensor info table, + mmap of tensor data.
//!
//! Format reference: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
//! Mirrors the parse path in llama.cpp `llama_model_loader`. We mmap the whole file
//! (tensors are read on demand) and expose typed accessors for the metadata we need
//! for the qwen35 architecture.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use super::quants::GgmlType;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

// ---- metadata value types (ggml.h GGUF_META_VALUE_TYPE) ----
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
    Unknown = 0xFFFF_FFFF,
}

impl From<u32> for GgufValueType {
    fn from(v: u32) -> Self {
        match v {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => Self::Unknown,
        }
    }
}

/// One metadata value (scalars, strings, or arrays of scalars/strings).
#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            MetaValue::U32(v) => Some(*v),
            MetaValue::I32(v) => Some(*v as u32),
            MetaValue::U16(v) => Some(*v as u32),
            MetaValue::I16(v) => Some(*v as u32),
            MetaValue::U8(v) => Some(*v as u32),
            MetaValue::I8(v) => Some(*v as u32),
            MetaValue::U64(v) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetaValue::F32(v) => Some(*v),
            MetaValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(v) => Some(*v),
            _ => None,
        }
    }
    /// If this is an array of scalars, return them as i32 (for rope.dimension_sections etc.).
    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        match self {
            MetaValue::Array(a) => a
                .iter()
                .map(|v| match v {
                    MetaValue::I32(x) => Some(*x),
                    MetaValue::U32(x) => Some(*x as i32),
                    MetaValue::I16(x) => Some(*x as i32),
                    MetaValue::U16(x) => Some(*x as i32),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            _ => None,
        }
    }
    /// Array of strings (for tokens).
    pub fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            MetaValue::Array(a) => a
                .iter()
                .map(|v| match v {
                    MetaValue::String(s) => Some(s.clone()),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>(),
            _ => None,
        }
    }
    /// Array of i32 (for token_type).
    pub fn as_i32_array_raw(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Tensor info (name, shape, dtype, byte offset into the mmap'd tensor-data region).
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml ne[] order: ne[0] is the innermost (fastest-varying) dimension.
    /// For a 2-D weight [out, in], ne = [in, out].
    pub ne: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Raw u32 ggml_type value as stored in the GGUF (kept for debugging / forward-compat).
    pub raw_type: u32,
    /// Byte offset from the start of the tensor-data region (after alignment padding).
    pub data_offset: u64,
}

impl TensorInfo {
    /// Number of elements (product of ne).
    pub fn n_elements(&self) -> usize {
        self.ne.iter().product::<u64>() as usize
    }
    /// Logical row count = ne[1] for 2-D, 1 for 1-D. (Rows are the outer dim.)
    pub fn n_rows(&self) -> usize {
        if self.ne.len() >= 2 {
            self.ne[1] as usize
        } else {
            1
        }
    }
    /// Elements per row = ne[0].
    pub fn n_cols(&self) -> usize {
        self.ne[0] as usize
    }
    /// Total bytes of this tensor's payload.
    pub fn byte_size(&self) -> usize {
        let bs = self.ggml_type.block_size() as u64;
        let bb = self.ggml_type.block_bytes() as u64;
        if bs == 0 {
            return 0;
        }
        (self.n_elements() as u64 / bs * bb) as usize
    }
}

pub struct GgufFile {
    pub version: u32,
    pub meta: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, TensorInfo>,
    /// Byte offset in the file where the aligned tensor-data region begins.
    pub data_start: u64,
    /// The mmap of the whole file. Tensor bytes are slices into this.
    pub mmap: Arc<Mmap>,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let file = File::open(path.as_ref())?;
        // SAFETY: read-only mmap; file won't be mutated while mapped.
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let mut r = Reader::new(&mmap[..]);
        let magic = r.read_u32()?;
        if magic != GGUF_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("not a GGUF file: magic=0x{magic:08X}"),
            ));
        }
        let version = r.read_u32()?;
        if version != 3 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported GGUF version {version} (need 3)"),
            ));
        }
        let tensor_count = r.read_u64()? as usize;
        let kv_count = r.read_u64()? as usize;
        let mut meta = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.read_string()?;
            let vtype = GgufValueType::from(r.read_u32()?);
            let val = r.read_value(vtype)?;
            meta.insert(key, val);
        }
        // tensor info table (tensor_count was read before the KV loop, per GGUF spec
        // header order: magic, version, n_tensors, n_kv, [kv...], [tensor_info...]).
        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.read_string()?;
            let n_dims = r.read_u32()? as usize;
            let mut ne = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                ne.push(r.read_u64()?);
            }
            let raw_type = r.read_u32()?;
            let ggml_type = GgmlType::from(raw_type);
            let data_offset = r.read_u64()?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    ne,
                    ggml_type,
                    raw_type,
                    data_offset,
                },
            );
        }
        // align tensor data to general.alignment (default 32)
        let align = meta
            .get("general.alignment")
            .and_then(|v| v.as_u32())
            .unwrap_or(32) as u64;
        let data_start = align_up(r.pos() as u64, align);
        Ok(GgufFile {
            version,
            meta,
            tensors,
            data_start,
            mmap,
        })
    }

    /// Raw bytes for a tensor (slice into the mmap).
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = (self.data_start + info.data_offset) as usize;
        let end = start + info.byte_size();
        &self.mmap[start..end]
    }
}

fn align_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

// ---- low-level reader over the mmap ----
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn read_u8(&mut self) -> std::io::Result<u8> {
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn read_bool(&mut self) -> std::io::Result<bool> {
        Ok(self.read_u8()? != 0)
    }
    fn read_u16(&mut self) -> std::io::Result<u16> {
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }
    fn read_i16(&mut self) -> std::io::Result<i16> {
        Ok(self.read_u16()? as i16)
    }
    fn read_u32(&mut self) -> std::io::Result<u32> {
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn read_i32(&mut self) -> std::io::Result<i32> {
        Ok(self.read_u32()? as i32)
    }
    fn read_u64(&mut self) -> std::io::Result<u64> {
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn read_i64(&mut self) -> std::io::Result<i64> {
        Ok(self.read_u64()? as i64)
    }
    fn read_f32(&mut self) -> std::io::Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }
    fn read_f64(&mut self) -> std::io::Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }
    fn read_string(&mut self) -> std::io::Result<String> {
        let len = self.read_u64()? as usize;
        let s = std::str::from_utf8(&self.buf[self.pos..self.pos + len])
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?
            .to_string();
        self.pos += len;
        Ok(s)
    }
    fn read_value(&mut self, t: GgufValueType) -> std::io::Result<MetaValue> {
        Ok(match t {
            GgufValueType::U8 => MetaValue::U8(self.read_u8()?),
            GgufValueType::I8 => MetaValue::I8(self.read_u8()? as i8),
            GgufValueType::U16 => MetaValue::U16(self.read_u16()?),
            GgufValueType::I16 => MetaValue::I16(self.read_i16()?),
            GgufValueType::U32 => MetaValue::U32(self.read_u32()?),
            GgufValueType::I32 => MetaValue::I32(self.read_i32()?),
            GgufValueType::U64 => MetaValue::U64(self.read_u64()?),
            GgufValueType::I64 => MetaValue::I64(self.read_i64()?),
            GgufValueType::F32 => MetaValue::F32(self.read_f32()?),
            GgufValueType::F64 => MetaValue::F64(self.read_f64()?),
            GgufValueType::Bool => MetaValue::Bool(self.read_bool()?),
            GgufValueType::String => MetaValue::String(self.read_string()?),
            GgufValueType::Array => {
                let elem_type = GgufValueType::from(self.read_u32()?);
                let n = self.read_u64()? as usize;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(self.read_value(elem_type)?);
                }
                MetaValue::Array(out)
            }
            GgufValueType::Unknown => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unknown GGUF value type",
                ));
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn model_path() -> PathBuf {
        PathBuf::from("bin/Qwen3.5-4B-IQ4_NL.gguf")
    }

    #[test]
    fn parse_header_and_arch() {
        let p = model_path();
        if !p.exists() {
            eprintln!("skipping: model file not present");
            return;
        }
        let g = GgufFile::open(&p).expect("open gguf");
        assert_eq!(g.version, 3);
        let arch = g.meta.get("general.architecture").and_then(|v| v.as_str());
        assert_eq!(arch, Some("qwen35"), "architecture should be qwen35");
        // tensor count sanity
        assert!(
            g.tensors.len() >= 400,
            "expected ~426 tensors, got {}",
            g.tensors.len()
        );
        // token_embd.weight must be Q6_K (tied lm_head; 6.5625 bpw)
        let emb = g
            .tensors
            .get("token_embd.weight")
            .expect("token_embd.weight");
        assert_eq!(emb.ggml_type, GgmlType::Q6K);
        assert_eq!(emb.raw_type, 14);
        // [n_embd=2560, vocab=248320] in ne order [2560, 248320]
        assert_eq!(emb.ne.len(), 2);
        assert_eq!(emb.ne[0], 2560);
        assert_eq!(emb.ne[1], 248320);
    }

    #[test]
    fn parse_qwen35_hparams() {
        let p = model_path();
        if !p.exists() {
            eprintln!("skipping: model file not present");
            return;
        }
        let g = GgufFile::open(&p).expect("open gguf");
        let m = &g.meta;
        assert_eq!(
            m.get("qwen35.block_count").and_then(|v| v.as_u32()),
            Some(32)
        );
        assert_eq!(
            m.get("qwen35.embedding_length").and_then(|v| v.as_u32()),
            Some(2560)
        );
        assert_eq!(
            m.get("qwen35.feed_forward_length").and_then(|v| v.as_u32()),
            Some(9216)
        );
        assert_eq!(
            m.get("qwen35.attention.head_count")
                .and_then(|v| v.as_u32()),
            Some(16)
        );
        assert_eq!(
            m.get("qwen35.attention.head_count_kv")
                .and_then(|v| v.as_u32()),
            Some(4)
        );
        assert_eq!(
            m.get("qwen35.attention.key_length")
                .and_then(|v| v.as_u32()),
            Some(256)
        );
        assert_eq!(
            m.get("qwen35.rope.dimension_count")
                .and_then(|v| v.as_u32()),
            Some(64)
        );
        assert_eq!(
            m.get("qwen35.rope.freq_base").and_then(|v| v.as_f32()),
            Some(10_000_000.0)
        );
        assert_eq!(
            m.get("qwen35.full_attention_interval")
                .and_then(|v| v.as_u32()),
            Some(4)
        );
        let sections = m
            .get("qwen35.rope.dimension_sections")
            .and_then(|v| v.as_i32_array())
            .expect("rope.dimension_sections");
        assert_eq!(sections, vec![11, 11, 10, 0]);
        // ssm params
        assert_eq!(
            m.get("qwen35.ssm.conv_kernel").and_then(|v| v.as_u32()),
            Some(4)
        );
        assert_eq!(
            m.get("qwen35.ssm.state_size").and_then(|v| v.as_u32()),
            Some(128)
        );
        assert_eq!(
            m.get("qwen35.ssm.group_count").and_then(|v| v.as_u32()),
            Some(16)
        );
        assert_eq!(
            m.get("qwen35.ssm.time_step_rank").and_then(|v| v.as_u32()),
            Some(32)
        );
        assert_eq!(
            m.get("qwen35.ssm.inner_size").and_then(|v| v.as_u32()),
            Some(4096)
        );
    }

    #[test]
    fn dequant_real_output_norm_is_f32_near_one() {
        // output_norm.weight is F32, [2560]. RMSNorm weights are typically ~1.0.
        // This validates: header parse → tensor-info lookup → mmap slice → F32 dequant.
        let p = model_path();
        if !p.exists() {
            eprintln!("skipping: model file not present");
            return;
        }
        let g = GgufFile::open(&p).expect("open gguf");
        let info = g
            .tensors
            .get("output_norm.weight")
            .expect("output_norm.weight");
        assert_eq!(info.ggml_type, GgmlType::F32);
        assert_eq!(info.n_elements(), 2560);
        let bytes = g.tensor_bytes(info);
        let mut out = vec![0f32; 2560];
        super::super::quants::dequantize_row(GgmlType::F32, bytes, 2560, &mut out);
        let mean = out.iter().sum::<f32>() / out.len() as f32;
        let max = out.iter().cloned().fold(0f32, f32::max);
        let min = out.iter().cloned().fold(f32::INFINITY, f32::min);
        eprintln!("output_norm: mean={mean:.4} min={min:.4} max={max:.4}");
        // RMSNorm weights are positive and O(1); loose bounds just to prove we read real data.
        assert!(min > 0.0, "output_norm weights should be positive");
        assert!(
            mean > 0.1 && mean < 10.0,
            "output_norm mean out of plausible range: {mean}"
        );
    }

    /// Dequantize the first row of a real quantized tensor and return (mean, min, max, std, has_nan).
    fn first_row_stats(g: &GgufFile, name: &str) -> (f32, f32, f32, f32, bool) {
        let info = g.tensors.get(name).unwrap_or_else(|| panic!("{name}"));
        let n_cols = info.n_cols();
        let bs = info.ggml_type.block_size();
        let bb = info.ggml_type.block_bytes();
        let row_bytes = n_cols / bs * bb;
        let bytes = &g.tensor_bytes(info)[..row_bytes];
        let mut out = vec![0f32; n_cols];
        super::super::quants::dequantize_row(info.ggml_type, bytes, n_cols, &mut out);
        let mean = out.iter().sum::<f32>() / out.len() as f32;
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut m2 = 0.0f32;
        let mut has_nan = false;
        for &v in &out {
            if v.is_nan() || v.is_infinite() {
                has_nan = true;
                continue;
            }
            min = min.min(v);
            max = max.max(v);
            let d = v - mean;
            m2 += d * d;
        }
        let std = (m2 / out.len() as f32).sqrt();
        (mean, min, max, std, has_nan)
    }

    #[test]
    fn dequant_real_iq4nl_q5k_q6k_sane() {
        // Decisive check: dequantize the first row of one real tensor of each
        // block-quantized format and verify the values are finite and in a plausible
        // range. Wrong index math in Q5_K/Q6_K/IQ4_NL produces huge garbage or NaN.
        let p = model_path();
        if !p.exists() {
            eprintln!("skipping: model file not present");
            return;
        }
        let g = GgufFile::open(&p).expect("open gguf");
        // IQ4_NL: blk.0.attn_qkv.weight, ne=[2560, 8192]
        assert_eq!(
            g.tensors["blk.0.attn_qkv.weight"].ggml_type,
            GgmlType::Iq4Nl
        );
        let (mean, min, max, std, nan) = first_row_stats(&g, "blk.0.attn_qkv.weight");
        eprintln!(
            "IQ4_NL attn_qkv: mean={mean:.4} min={min:.4} max={max:.4} std={std:.4} nan={nan}"
        );
        assert!(!nan, "IQ4_NL dequant produced NaN/Inf");
        assert!(
            max < 5.0 && min > -5.0,
            "IQ4_NL values out of range: [{min}, {max}]"
        );
        assert!(std > 1e-3, "IQ4_NL std suspiciously low: {std}");
        // Q5_K: blk.25.ssm_out.weight, ne=[4096, 2560]
        assert_eq!(g.tensors["blk.25.ssm_out.weight"].ggml_type, GgmlType::Q5K);
        let (mean, min, max, std, nan) = first_row_stats(&g, "blk.25.ssm_out.weight");
        eprintln!(
            "Q5_K ssm_out:    mean={mean:.4} min={min:.4} max={max:.4} std={std:.4} nan={nan}"
        );
        assert!(!nan, "Q5_K dequant produced NaN/Inf");
        assert!(
            max < 5.0 && min > -5.0,
            "Q5_K values out of range: [{min}, {max}]"
        );
        assert!(std > 1e-3, "Q5_K std suspiciously low: {std}");
        // Q6_K: token_embd.weight, ne=[2560, 248320]
        assert_eq!(g.tensors["token_embd.weight"].ggml_type, GgmlType::Q6K);
        let (mean, min, max, std, nan) = first_row_stats(&g, "token_embd.weight");
        eprintln!(
            "Q6_K token_embd: mean={mean:.4} min={min:.4} max={max:.4} std={std:.4} nan={nan}"
        );
        assert!(!nan, "Q6_K dequant produced NaN/Inf");
        assert!(
            max < 5.0 && min > -5.0,
            "Q6_K values out of range: [{min}, {max}]"
        );
        assert!(std > 1e-3, "Q6_K std suspiciously low: {std}");
    }
}

#[cfg(test)]
mod probe {
    use super::*;
    use std::collections::BTreeMap;
    #[test]
    fn print_raw_tensor_types() {
        let p = std::path::PathBuf::from("bin/Qwen3.5-4B-IQ4_NL.gguf");
        if !p.exists() {
            return;
        }
        let g = GgufFile::open(&p).unwrap();
        // distinct raw type values -> (count, sample name)
        let mut by_type: BTreeMap<u32, (usize, String)> = Default::default();
        for (name, info) in &g.tensors {
            let e = by_type.entry(info.raw_type).or_insert((0, name.clone()));
            e.0 += 1;
        }
        eprintln!("=== raw ggml_type distribution ===");
        for (raw, (c, sample)) in &by_type {
            let tname = match GgmlType::from(*raw) {
                GgmlType::F32 => "F32",
                GgmlType::F16 => "F16",
                GgmlType::Q8_0 => "Q8_0",
                GgmlType::Q5K => "Q5_K",
                GgmlType::Q6K => "Q6_K",
                GgmlType::Iq4Nl => "IQ4_NL",
                GgmlType::Iq4Xs => "IQ4_XS",
                GgmlType::Q4K => "Q4_K",
                GgmlType::Unknown => "UNKNOWN",
                _ => "other",
            };
            eprintln!("  raw={raw:3} -> {tname:8} count={c:3}  sample={sample}");
        }
    }
}
