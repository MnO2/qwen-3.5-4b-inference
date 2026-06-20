//! GGUF quantization dequantization — byte-exact vs ggml `ggml-quants.c`.
//!
//! Five formats are present in `Qwen3.5-4B-IQ4_NL.gguf`:
//!   F32, Q8_0, Q6_K, Q5_K, IQ4_NL
//! (plus F16 defensively). Each `dequantize_row_*` here mirrors the corresponding
//! `dequantize_row_*` in llama.cpp `ggml/src/ggml-quants.c` and the block structs in
//! `ggml/src/ggml-common.h`. Block layouts are taken verbatim; do not "simplify" the
//! index math — Q5_K/Q6_K element ordering is non-obvious by design.
//!
//! Output is `f32` (MLX will upcast/cast as needed; dequant in f32 then store as f16
//! keeps rounding identical to ggml's reference path).

use half::f16;

pub const QK4_NL: usize = 32;
pub const QK8_0: usize = 32;
pub const QK_K: usize = 256;
/// Size of the packed scale/min block used by Q4_K/Q5_K/Q6_K.
/// `K_SCALE_SIZE = QK_K/64 * 2 == 8` ... but Q5_K uses a 12-byte scales field; the
/// `get_scale_min_k4` unpacker below handles the canonical 8-byte q4 layout.
pub const K_SCALE_SIZE: usize = QK_K / 64 * 2; // 8

/// IQ4_NL non-linear 4-bit lookup table (int8 values, as in ggml `kvalues_iq4nl`).
pub const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// ---- Block structs (match ggml-common.h layout + static_assert sizes) ----

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub struct BlockQ8_0 {
    pub d: f16,       // 2 bytes
    pub qs: [i8; 32], // 32 bytes  → 34 total
}

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub struct BlockIq4Nl {
    pub d: f16,       // 2 bytes
    pub qs: [u8; 16], // 16 bytes  → 18 total
}

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub struct BlockQ5K {
    pub d: f16,           // 2
    pub dmin: f16,        // 2
    pub scales: [u8; 12], // K_SCALE_SIZE is 8 in ggml, but block_q5_K uses 12 bytes here
    pub qh: [u8; 32],     // QK_K/8
    pub qs: [u8; 128],    // QK_K/2
}

#[repr(C, packed)]
#[derive(Copy, Clone)]
pub struct BlockQ6K {
    pub ql: [u8; 128],    // QK_K/2
    pub qh: [u8; 64],     // QK_K/4
    pub scales: [i8; 16], // QK_K/16
    pub d: f16,           // 2  → 210 total
}

/// Decode a GGUF `ggml_type` enum value to our dequant dispatcher.
/// Values per `ggml.h`:
///   F32=0, F16=1, Q8_0=8, Q5_K=14, Q6_K=15, IQ4_NL=27
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq4Nl = 20,
    Iq4Xs = 23,
    Unknown = 0xFFFF_FFFF,
}

impl From<u32> for GgmlType {
    fn from(v: u32) -> Self {
        match v {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            15 => GgmlType::Q8K,
            20 => GgmlType::Iq4Nl,
            23 => GgmlType::Iq4Xs,
            _ => GgmlType::Unknown,
        }
    }
}

impl GgmlType {
    /// Bytes per block for this type (matches ggml `type_traits_cpu().blck_size` in bytes).
    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q8_0 => 34,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::Iq4Nl => 18,
            // Not dequantized in this engine, but listed for completeness:
            GgmlType::Q8_1 => 40,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q4K => 144,
            GgmlType::Iq4Xs => 136,
            GgmlType::Q2K => 84,
            GgmlType::Q3K => 110,
            GgmlType::Q8K => 292,
            GgmlType::Unknown => 0,
        }
    }
    /// Elements per block.
    pub fn block_size(self) -> usize {
        match self {
            // Unstructured types: 1 element per "block".
            GgmlType::F32 | GgmlType::F16 => 1,
            // Block-quantized types.
            GgmlType::Q8_0 | GgmlType::Iq4Nl => 32,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 => 32,
            GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q4K | GgmlType::Q2K | GgmlType::Q3K => 256,
            GgmlType::Iq4Xs => 256,
            GgmlType::Q8_1 => 32,
            GgmlType::Q8K => 256,
            GgmlType::Unknown => 0,
        }
    }
}

/// Dequantize one row of `n` elements (n must be a multiple of block_size) of `ty`
/// from raw `bytes` into `out` (length n). Byte-exact vs ggml reference.
pub fn dequantize_row(ty: GgmlType, bytes: &[u8], n: usize, out: &mut [f32]) {
    assert_eq!(out.len(), n);
    match ty {
        GgmlType::F32 => {
            assert!(n * 4 <= bytes.len());
            for i in 0..n {
                out[i] = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            assert!(n * 2 <= bytes.len());
            for i in 0..n {
                let raw = u16::from_le_bytes(bytes[i * 2..i * 2 + 2].try_into().unwrap());
                out[i] = f16::from_bits(raw).to_f32();
            }
        }
        GgmlType::Q8_0 => dequantize_row_q8_0(bytes, n, out),
        GgmlType::Q5K => dequantize_row_q5_k(bytes, n, out),
        GgmlType::Q6K => dequantize_row_q6_k(bytes, n, out),
        GgmlType::Iq4Nl => dequantize_row_iq4_nl(bytes, n, out),
        GgmlType::Unknown => panic!("dequantize_row: unknown ggml type"),
        // Types not present in Qwen3.5-4B-IQ4_NL.gguf; fail loudly if encountered.
        other => unimplemented!(
            "dequantize_row: ggml type {:?} not supported by this engine",
            other
        ),
    }
}

// ===================== Q8_0 =====================
pub fn dequantize_row_q8_0(bytes: &[u8], n: usize, out: &mut [f32]) {
    assert!(n.is_multiple_of(QK8_0));
    let nb = n / QK8_0;
    let blocks: &[BlockQ8_0] = bytemuck_cast(bytes, nb);
    for i in 0..nb {
        let d = blocks[i].d.to_f32();
        for j in 0..QK8_0 {
            out[i * QK8_0 + j] = d * blocks[i].qs[j] as f32;
        }
    }
}

// ===================== IQ4_NL =====================
pub fn dequantize_row_iq4_nl(bytes: &[u8], n: usize, out: &mut [f32]) {
    assert!(n.is_multiple_of(QK4_NL));
    let nb = n / QK4_NL;
    let blocks: &[BlockIq4Nl] = bytemuck_cast(bytes, nb);
    for i in 0..nb {
        let d = blocks[i].d.to_f32();
        let qs = blocks[i].qs;
        // ggml: for j in 0..QK4_NL/2: y[j]=d*lut[qs[j]&0xf]; y[j+16]=d*lut[qs[j]>>4]
        for j in 0..(QK4_NL / 2) {
            out[i * QK4_NL + j] = d * KVALUES_IQ4_NL[(qs[j] & 0x0f) as usize] as f32;
            out[i * QK4_NL + j + QK4_NL / 2] = d * KVALUES_IQ4_NL[(qs[j] >> 4) as usize] as f32;
        }
    }
}

// ===================== Q6_K =====================
pub fn dequantize_row_q6_k(bytes: &[u8], n: usize, out: &mut [f32]) {
    assert!(n.is_multiple_of(QK_K));
    let nb = n / QK_K;
    let blocks: &[BlockQ6K] = bytemuck_cast(bytes, nb);
    for i in 0..nb {
        let d = blocks[i].d.to_f32();
        let ql = &blocks[i].ql;
        let qh = &blocks[i].qh;
        let sc = &blocks[i].scales;
        let mut y = i * QK_K;
        let mut qlp = 0usize; // ql pointer (+=64)
        let mut qhp = 0usize; // qh pointer (+=32)
        let mut scp = 0usize; // sc pointer (+=8)
        for _n in (0..QK_K).step_by(128) {
            for l in 0..32usize {
                let is = l / 16;
                let q1 = (((ql[qlp + l] & 0x0f) | ((qh[qhp + l] & 3) << 4)) as i8) - 32;
                let q2 = (((ql[qlp + l + 32] & 0x0f) | (((qh[qhp + l] >> 2) & 3) << 4)) as i8) - 32;
                let q3 = (((ql[qlp + l] >> 4) | (((qh[qhp + l] >> 4) & 3) << 4)) as i8) - 32;
                let q4 = (((ql[qlp + l + 32] >> 4) | (((qh[qhp + l] >> 6) & 3) << 4)) as i8) - 32;
                out[y + l] = d * sc[scp + is] as f32 * q1 as f32;
                out[y + l + 32] = d * sc[scp + is + 2] as f32 * q2 as f32;
                out[y + l + 64] = d * sc[scp + is + 4] as f32 * q3 as f32;
                out[y + l + 96] = d * sc[scp + is + 6] as f32 * q4 as f32;
            }
            y += 128;
            qlp += 64;
            qhp += 32;
            scp += 8;
        }
    }
}

// ===================== Q5_K =====================
/// Unpack the j-th (scale, min) pair from a Q5_K scales block.
/// Mirrors ggml `get_scale_min_k4`.
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

pub fn dequantize_row_q5_k(bytes: &[u8], n: usize, out: &mut [f32]) {
    assert!(n.is_multiple_of(QK_K));
    let nb = n / QK_K;
    let blocks: &[BlockQ5K] = bytemuck_cast(bytes, nb);
    for i in 0..nb {
        let ql = &blocks[i].qs;
        let qh = &blocks[i].qh;
        let scales = &blocks[i].scales;
        let d = blocks[i].d.to_f32();
        let min = blocks[i].dmin.to_f32();

        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        let mut qlp = 0usize; // ql += 32 per 64-element chunk
        let mut y = i * QK_K;
        // qh has 32 bytes per QK_K block and is reused across all 4 chunks (j=0,64,128,192);
        // the high bit for each element is selected by u1/u2, which shift by 2 each chunk
        // (1,2 -> 4,8 -> 16,32 -> 64,128) — covering all 8 bits of each qh byte.
        for _j in (0..QK_K).step_by(64) {
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;
            for l in 0..32usize {
                out[y + l] = d1
                    * ((ql[qlp + l] & 0x0f) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 })
                    - m1;
            }
            y += 32;
            for l in 0..32usize {
                out[y + l] = d2
                    * ((ql[qlp + l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 })
                    - m2;
            }
            y += 32;
            qlp += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// ---- helpers ----
fn bytemuck_cast<T: Copy>(bytes: &[u8], count: usize) -> &[T] {
    let want = count * std::mem::size_of::<T>();
    assert!(
        bytes.len() >= want,
        "bytemuck_cast: have {} bytes, need {} ({} blocks of {})",
        bytes.len(),
        want,
        count,
        std::mem::size_of::<T>()
    );
    // SAFETY: block structs are #[repr(C, packed)] with no padding; bytes come from mmap.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, count) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4 * a.abs().max(1.0)
    }

    #[test]
    fn block_sizes_match_ggml() {
        assert_eq!(std::mem::size_of::<BlockQ8_0>(), 34);
        assert_eq!(std::mem::size_of::<BlockIq4Nl>(), 18);
        assert_eq!(std::mem::size_of::<BlockQ5K>(), 176);
        assert_eq!(std::mem::size_of::<BlockQ6K>(), 210);
    }

    #[test]
    fn ggml_type_from_u32() {
        assert_eq!(GgmlType::from(0u32), GgmlType::F32);
        assert_eq!(GgmlType::from(20u32), GgmlType::Iq4Nl);
        assert_eq!(GgmlType::from(13u32), GgmlType::Q5K);
        assert_eq!(GgmlType::from(14u32), GgmlType::Q6K);
        assert_eq!(GgmlType::from(8u32), GgmlType::Q8_0);
    }

    #[test]
    fn f32_row_roundtrip() {
        let vals = [1.5f32, -2.25, 0.0, 7.0, 1e-6, -1e6, 42.0, 0.125];
        let mut bytes = Vec::new();
        for v in &vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = [0f32; 8];
        dequantize_row(GgmlType::F32, &bytes, 8, &mut out);
        assert!(vals.iter().zip(out.iter()).all(|(a, b)| approx_eq(*a, *b)));
    }

    #[test]
    fn q8_0_one_block() {
        // d = 0.5, qs = [1,2,3,...,32] → out = 0.5*qs
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 1..=32i8 {
            bytes.push(i as u8);
        }
        let mut out = [0f32; 32];
        dequantize_row_q8_0(&bytes, 32, &mut out);
        for i in 0..32 {
            assert!(
                approx_eq(out[i], 0.5 * (i as f32 + 1.0)),
                "q8_0[{}]={}",
                i,
                out[i]
            );
        }
    }

    #[test]
    fn iq4_nl_one_block_constant() {
        // Set all 4-bit nibbles to index 8 (value +1), d=2.0 → every out element = 2.0
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16::from_f32(2.0).to_le_bytes());
        for _ in 0..16 {
            bytes.push(0x88); // low=8, high=8
        }
        let mut out = [0f32; 32];
        dequantize_row_iq4_nl(&bytes, 32, &mut out);
        for i in 0..32 {
            assert!(approx_eq(out[i], 2.0), "iq4nl[{}]={}", i, out[i]);
        }
    }

    #[test]
    fn iq4_nl_lut_indices() {
        // low nibble = 0 (value -127), high nibble = 15 (value 113), d=1.0
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        for _ in 0..16 {
            bytes.push(0xF0); // low=0, high=15
        }
        let mut out = [0f32; 32];
        dequantize_row_iq4_nl(&bytes, 32, &mut out);
        for j in 0..16 {
            assert!(approx_eq(out[j], -127.0), "iq4nl low[{}]={}", j, out[j]);
            assert!(
                approx_eq(out[j + 16], 113.0),
                "iq4nl high[{}]={}",
                j,
                out[j + 16]
            );
        }
    }

    #[test]
    fn q6_k_known_small_block() {
        // Craft one Q6_K block (256 elements) with a hand-checkable pattern:
        //   d = 1.0, all scales = 1, all ql/qh zero → every element = 1*1*(-32) = -32
        let mut bytes = Vec::with_capacity(210);
        // ql[128] = 0
        bytes.extend(std::iter::repeat(0u8).take(128));
        // qh[64] = 0
        bytes.extend(std::iter::repeat(0u8).take(64));
        // scales[16] = 1 (stored as i8; 1 is the same bits in u8)
        bytes.extend(std::iter::repeat(1u8).take(16));
        // d = 1.0
        bytes.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
        assert_eq!(bytes.len(), 210);
        let mut out = [0f32; 256];
        dequantize_row_q6_k(&bytes, 256, &mut out);
        // With ql=qh=0: q1=q2=q3=q4 = (0|0)-32 = -32; out = d*sc*q = 1*1*-32 = -32
        for i in 0..256 {
            assert!(approx_eq(out[i], -32.0), "q6k[{}]={}", i, out[i]);
        }
    }

    #[test]
    fn q5_k_known_small_block() {
        // One Q5_K block (256 elements): d=1, dmin=0, scales all zero → d1=d2=0, m1=m2=0
        // → every element = 0*... - 0 = 0.
        let mut bytes = Vec::with_capacity(176);
        bytes.extend_from_slice(&f16::from_f32(1.0).to_le_bytes()); // d
        bytes.extend_from_slice(&f16::from_f32(0.0).to_le_bytes()); // dmin
        bytes.extend(std::iter::repeat(0u8).take(12)); // scales
        bytes.extend(std::iter::repeat(0u8).take(32)); // qh
        bytes.extend(std::iter::repeat(0u8).take(128)); // qs
        assert_eq!(bytes.len(), 176);
        let mut out = [0f32; 256];
        dequantize_row_q5_k(&bytes, 256, &mut out);
        for i in 0..256 {
            assert!(approx_eq(out[i], 0.0), "q5k[{}]={}", i, out[i]);
        }
    }
}
