//! ojas's one SplitMix64 (Steele, Lea and Flood, 2014): one seed produces one
//! stream across `ojas-core`, `ojas-kernels`, `ojas-cluster`, `ojas-model`,
//! `ojas-autograd`, `ojas-data`, `ojas-infer`, and `ojas-train`.

/// Weyl sequence increment for SplitMix64 (2^64 / phi, odd).
pub(crate) const WEYL_INCREMENT: u64 = 0x9e37_79b9_7f4a_7c15;
/// First Stafford variant-13 avalanche multiplier.
pub(crate) const STAFFORD_MIX_1: u64 = 0xbf58_476d_1ce4_e5b9;
/// Second Stafford variant-13 avalanche multiplier.
const STAFFORD_MIX_2: u64 = 0x94d0_49bb_1331_11eb;

/// Pure Stafford variant-13 finalizer (Steele, Lea, Flood 2014).
#[inline]
pub(crate) const fn stafford_mix13(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(STAFFORD_MIX_1);
    z = (z ^ (z >> 27)).wrapping_mul(STAFFORD_MIX_2);
    z ^ (z >> 31)
}

/// SplitMix64 with the state as an explicit counter. Two values built with
/// the same seed produce the same stream; there is no global seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Seed a new `SplitMix64` stream.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The counter. The whole stream from here is a function of it.
    #[inline]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Replace the counter. The next [`Self::next_u64`] continues from `state`.
    #[inline]
    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    /// Stateless single-word `SplitMix64` avalanche mixer matching Metal `splitmix64_mix`.
    #[inline]
    pub const fn mix(z: u64) -> u64 {
        stafford_mix13(z.wrapping_add(WEYL_INCREMENT))
    }

    /// Advance state and return the next 64-bit word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(WEYL_INCREMENT);
        stafford_mix13(self.state)
    }

    /// Unbiased uniform integer in `0..bound` via Lemire's 128-bit rejection method
    /// (returns `0` when `bound <= 1`).
    #[inline]
    pub fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            let prod = u128::from(r) * u128::from(bound);
            if (prod as u64) >= threshold {
                return (prod >> 64) as u64;
            }
        }
    }

    /// Uniform in `[0, 1)` from the top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[-1, 1)` from the top 24 bits, which are exact in f32, so
    /// `2 * m - 1` rounds nowhere.
    #[inline]
    pub fn next_signed_f32(&mut self) -> f32 {
        let mantissa = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        2.0 * mantissa - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference vectors ojas-data's `CounterRng` and ojas-infer's
    /// sampler pinned before they shared this generator.
    #[test]
    fn reference_vectors_for_zero_and_u64_max() {
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(r.next_u64(), 0x06C4_5D18_8009_454F);

        let mut top = SplitMix64::new(u64::MAX);
        assert_eq!(top.next_u64(), 0xE4D9_7177_1B65_2C20);
        assert_eq!(top.state(), 0x9E37_79B9_7F4A_7C14);
    }

    #[test]
    fn set_state_replays_and_copy_clones_stream() {
        let mut a = SplitMix64::new(42);
        let saved = a.state();
        let copy = a;
        let n = a.next_u64();
        a.set_state(saved);
        assert_eq!(a.next_u64(), n);

        let mut b = copy;
        assert_eq!(b.next_u64(), n);
    }

    #[test]
    fn mix_matches_single_step_next_u64() {
        for seed in [0, 1, 42, u64::MAX - 1, u64::MAX, 0x1234_5678_9ABC_DEF0] {
            let mut rng = SplitMix64::new(seed);
            assert_eq!(SplitMix64::mix(seed), rng.next_u64());
        }
    }

    #[test]
    fn next_bounded_u64_edge_cases_and_range() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_bounded_u64(0), 0);
        assert_eq!(rng.next_bounded_u64(1), 0);
        // bound <= 1 returns 0 without advancing state.
        assert_eq!(rng.state(), 0);

        for bound in [2u64, 3, 7, 16, 100, 1_000_003] {
            let mut r = SplitMix64::new(bound);
            for _ in 0..1_000 {
                let v = r.next_bounded_u64(bound);
                assert!(v < bound, "v={v} not < bound={bound}");
            }
        }
    }

    #[test]
    fn next_f64_and_next_signed_f32_reference_and_bounds() {
        let u = SplitMix64::new(0).next_f64();
        assert_eq!(
            u,
            (0xE220_A839_7B1D_CDAFu64 >> 11) as f64 / (1u64 << 53) as f64
        );
        let mut f = SplitMix64::new(0);
        for _ in 0..10_000 {
            let x = f.next_f64();
            assert!((0.0..1.0).contains(&x), "{x}");
        }

        // Reference bits from ojas-autograd's tiny `unit` and ojas-kernels.
        assert_eq!(SplitMix64::new(0).next_signed_f32().to_bits(), 0x3f44_4150);
        let mut s = SplitMix64::new(0);
        for _ in 0..10_000 {
            let x = s.next_signed_f32();
            assert!((-1.0..1.0).contains(&x), "{x}");
        }
    }
}
