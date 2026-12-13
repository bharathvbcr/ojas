//! Re-export of ojas's canonical [`SplitMix64`] (`ojas_rng`).

pub use ojas_rng::SplitMix64;

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference vectors ojas-data's `CounterRng` and ojas-infer's
    /// sampler pinned before they shared this generator.
    #[test]
    fn the_stream_is_the_reference_splitmix64() {
        let mut r = SplitMix64::new(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(r.next_u64(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(r.next_u64(), 0x06C4_5D18_8009_454F);
        let mut top = SplitMix64::new(u64::MAX);
        assert_eq!(top.next_u64(), 0xE4D9_7177_1B65_2C20);
        assert_eq!(top.state(), 0x9E37_79B9_7F4A_7C14);
    }

    #[test]
    fn set_state_replays_and_the_derived_draws_use_the_top_bits() {
        let mut a = SplitMix64::new(42);
        let saved = a.state();
        let n = a.next_u64();
        a.set_state(saved);
        assert_eq!(a.next_u64(), n);

        let u = SplitMix64::new(0).next_f64();
        assert_eq!(
            u,
            (0xE220_A839_7B1D_CDAFu64 >> 11) as f64 / (1u64 << 53) as f64
        );
        // Bits from the copies this replaced (ojas-autograd's tiny `unit`,
        // and one outside this repository).
        assert_eq!(SplitMix64::new(0).next_signed_f32().to_bits(), 0x3f44_4150);
        let mut s = SplitMix64::new(0);
        for _ in 0..10_000 {
            let x = s.next_signed_f32();
            assert!((-1.0..1.0).contains(&x), "{x}");
        }
    }
}
