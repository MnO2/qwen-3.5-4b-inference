//! Sampling: temperature, top-k, top-p (nucleus), min-p, with a deterministic seeded RNG.
//!
//! Filter order mirrors llama.cpp's default chain `top_k → top_p → min_p → temperature → dist`:
//! the truncations use the *un-tempered* softmax, temperature then scales the survivors' logits,
//! and the final softmax over survivors is sampled. `temperature <= 0` is greedy (argmax).

use mlx_rs::Array;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize, // 0 = disabled
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    /// Qwen3 thinking-mode recommended defaults.
    fn default() -> Self {
        SamplingParams {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            seed: 0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
        }
    }
}

/// SplitMix64 — small, fast, deterministic PRNG (no external crate).
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform float in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        // 24 random bits → [0,1)
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}

/// Sample a token id from logits [1, vocab] (or [vocab]).
pub fn sample(logits: &Array, p: &SamplingParams, rng: &mut Rng) -> u32 {
    // Greedy fast path.
    if p.temperature <= 0.0 {
        return super::greedy(logits);
    }

    let v: &[f32] = logits.as_slice();
    // candidate (index, logit)
    let mut cand: Vec<(u32, f32)> = v.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();

    // ---- top_k: keep the k highest logits ----
    if p.top_k > 0 && p.top_k < cand.len() {
        cand.select_nth_unstable_by(p.top_k - 1, |a, b| b.1.total_cmp(&a.1));
        cand.truncate(p.top_k);
    }

    // sort descending by logit (needed for top_p cumulative)
    cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    // ---- softmax (un-tempered) over candidates for top_p / min_p ----
    let probs = softmax(&cand);

    // ---- top_p (nucleus): keep the smallest prefix with cumulative prob >= top_p ----
    let mut keep = cand.len();
    if p.top_p < 1.0 {
        let mut cum = 0.0f32;
        for (i, &pr) in probs.iter().enumerate() {
            cum += pr;
            if cum >= p.top_p {
                keep = i + 1;
                break;
            }
        }
        keep = keep.max(1);
    }

    // ---- min_p: keep tokens with prob >= min_p * max_prob ----
    if p.min_p > 0.0 {
        let thresh = p.min_p * probs[0]; // probs[0] is the max (sorted desc)
        let mut mk = 0;
        for &pr in probs.iter().take(keep) {
            if pr >= thresh {
                mk += 1;
            } else {
                break;
            }
        }
        keep = mk.max(1);
    }
    cand.truncate(keep);

    // ---- temperature on survivors, final softmax, sample ----
    let max_logit = cand[0].1;
    let mut exps: Vec<f32> = cand
        .iter()
        .map(|&(_, l)| ((l - max_logit) / p.temperature).exp())
        .collect();
    let sum: f32 = exps.iter().sum();
    for e in &mut exps {
        *e /= sum;
    }

    let r = rng.next_f32();
    let mut cum = 0.0f32;
    for (i, &pr) in exps.iter().enumerate() {
        cum += pr;
        if r < cum {
            return cand[i].0;
        }
    }
    cand[cand.len() - 1].0
}

/// Numerically-stable softmax over candidate logits (assumes sorted desc, so cand[0] is max).
fn softmax(cand: &[(u32, f32)]) -> Vec<f32> {
    let max = cand[0].1;
    let mut exps: Vec<f32> = cand.iter().map(|&(_, l)| (l - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..1000 {
            let x = a.next_f32();
            assert_eq!(x, b.next_f32(), "same seed must reproduce");
            assert!((0.0..1.0).contains(&x), "next_f32 out of [0,1): {x}");
        }
        // different seeds diverge
        assert_ne!(Rng::new(1).next_f32(), Rng::new(2).next_f32());
    }

    #[test]
    fn softmax_sums_to_one() {
        let cand = vec![(0u32, 3.0f32), (1, 1.0), (2, 0.0), (3, -2.0)];
        let p = softmax(&cand);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "softmax sum = {sum}");
        assert!(p[0] > p[1] && p[1] > p[2] && p[2] > p[3], "monotonic");
    }
}
