//! Canonical SplitMix64 (Steele, Lea and Flood, 2014) for ojas.
//!
//! This zero-dependency leaf crate owns ojas's single SplitMix64 generator,
//! its Weyl increment and Stafford variant-13 avalanche constants, and the
//! pure finalizer helpers used for counter-based streams, so one seed
//! produces one stream everywhere.

#![forbid(unsafe_code)]

/// Weyl sequence increment for SplitMix64 (`2^64 / phi`, rounded to odd).
pub const WEYL_INCREMENT: u64 = 0x9e37_79b9_7f4a_7c15;

/// First Stafford variant-13 avalanche multiplier.
pub const STAFFORD_MIX_1: u64 = 0xbf58_476d_1ce4_e5b9;

/// Second Stafford variant-13 avalanche multiplier.
pub const STAFFORD_MIX_2: u64 = 0x94d0_49bb_1331_11eb;

/// Pure Stafford variant-13 64-bit avalanche finalizer (without the Weyl step).
#[inline]
pub const fn finalize(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(STAFFORD_MIX_1);
    z = (z ^ (z >> 27)).wrapping_mul(STAFFORD_MIX_2);
    z ^ (z >> 31)
}

/// Derive a base state from an explicit `(seed, stream)` pair.
#[inline]
pub const fn mix_seed_stream(seed: u64, stream: u64) -> u64 {
    let s0 = finalize(seed.wrapping_add(WEYL_INCREMENT));
    let s1 = finalize(stream.wrapping_add(STAFFORD_MIX_1));
    s0 ^ s1.rotate_left(31)
}

/// Counter-based SplitMix64 output at element `counter` for a `base` key.
#[inline]
pub const fn splitmix64_counter(base: u64, counter: u64) -> u64 {
    let state = base.wrapping_add(counter.wrapping_add(1).wrapping_mul(WEYL_INCREMENT));
    finalize(state)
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

    /// Stateless single-word `SplitMix64` step (Weyl increment + Stafford variant-13 avalanche).
    #[inline]
    pub const fn mix(z: u64) -> u64 {
        finalize(z.wrapping_add(WEYL_INCREMENT))
    }

    /// Advance state and return the next 64-bit word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(WEYL_INCREMENT);
        finalize(self.state)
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

    #[test]
    fn reference_vectors_and_wraparound() {
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(r.next_u64(), 0x06C4_5D18_8009_454F);

        let mut top = SplitMix64::new(u64::MAX);
        assert_eq!(top.next_u64(), 0xE4D9_7177_1B65_2C20);
        assert_eq!(top.state(), 0x9E37_79B9_7F4A_7C14);
    }

    #[test]
    fn set_state_replays_stream() {
        let mut a = SplitMix64::new(42);
        let saved = a.state();
        let n = a.next_u64();
        a.set_state(saved);
        assert_eq!(a.next_u64(), n);
    }

    #[test]
    fn mix_matches_single_step_for_all_edge_seeds() {
        for seed in [0u64, 1, 42, 0x1234_5678_9abc_def0, u64::MAX - 1, u64::MAX] {
            let mut rng = SplitMix64::new(seed);
            assert_eq!(SplitMix64::mix(seed), rng.next_u64());
        }
    }

    #[test]
    fn next_bounded_u64_handles_edge_bounds_and_matches_lemire() {
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_bounded_u64(0), 0);
        assert_eq!(r.state(), 0, "bound 0 must not advance state");
        assert_eq!(r.next_bounded_u64(1), 0);
        assert_eq!(r.state(), 0, "bound 1 must not advance state");

        for bound in [2u64, 3, 7, 16, 100, 1023, u64::MAX] {
            let mut rng = SplitMix64::new(0xb0b0_cafe);
            let mut oracle = SplitMix64::new(0xb0b0_cafe);
            let threshold = bound.wrapping_neg() % bound;
            for _ in 0..64 {
                let got = rng.next_bounded_u64(bound);
                assert!(got < bound);
                let expected = loop {
                    let w = oracle.next_u64();
                    let prod = u128::from(w) * u128::from(bound);
                    if (prod as u64) >= threshold {
                        break (prod >> 64) as u64;
                    }
                };
                assert_eq!(got, expected);
            }
            assert_eq!(rng, oracle);
        }
    }

    #[test]
    fn next_f64_and_next_signed_f32_use_top_bits() {
        let u = SplitMix64::new(0).next_f64();
        assert_eq!(
            u,
            (0xE220_A839_7B1D_CDAFu64 >> 11) as f64 / (1u64 << 53) as f64
        );
        assert!((0.0..1.0).contains(&u));

        assert_eq!(SplitMix64::new(0).next_signed_f32().to_bits(), 0x3f44_4150);

        let mut s = SplitMix64::new(0);
        for _ in 0..10_000 {
            let f = s.next_f64();
            assert!((0.0..1.0).contains(&f), "{f}");
            let x = s.next_signed_f32();
            assert!((-1.0..1.0).contains(&x), "{x}");
        }
    }

    #[test]
    fn counter_and_seed_stream_helpers_match_sequential_stream() {
        for base in [0u64, 42, u64::MAX] {
            let mut rng = SplitMix64::new(base);
            for counter in 0..16u64 {
                assert_eq!(splitmix64_counter(base, counter), rng.next_u64());
            }
        }

        // Verify mix_seed_stream against direct formula for edge seeds.
        for (seed, stream) in [
            (0u64, 0u64),
            (0, u64::MAX),
            (u64::MAX, 0),
            (u64::MAX, u64::MAX),
            (42, 7),
        ] {
            let s0 = finalize(seed.wrapping_add(WEYL_INCREMENT));
            let s1 = finalize(stream.wrapping_add(STAFFORD_MIX_1));
            assert_eq!(mix_seed_stream(seed, stream), s0 ^ s1.rotate_left(31));
        }
    }
}
