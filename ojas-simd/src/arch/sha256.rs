//! Hardware-accelerated SHA-256 multi-block compression (FIPS 180-4).
//!
//! Backends:
//! - x86_64 SHA-NI (`sha`, `sse4.1`, `ssse3`)
//! - x86_64 AVX2 (`avx2`: 2-block parallel message schedule + unrolled rounds)
//! - aarch64 SHA2 (`sha2`: ARMv8 Crypto extensions)
//! - Portable safe Rust fallback

use crate::{Sha256Backend, SimdError};

pub(crate) const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub(crate) fn sha_ni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn arm_sha2_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// One unrolled SHA-256 round updating `(d, h)` with pre-added `wk = W[t] + K[t]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn round(a: u32, b: u32, c: u32, d: &mut u32, e: u32, f: u32, g: u32, h: &mut u32, wk: u32) {
    let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
    let ch = (e & f) ^ (!e & g);
    let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(wk);
    let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
    let maj = (a & b) ^ (a & c) ^ (b & c);
    let t2 = s0.wrapping_add(maj);
    *d = d.wrapping_add(t1);
    *h = t1.wrapping_add(t2);
}

#[inline(always)]
fn compress_wk(state: &mut [u32; 8], wk: &[u32; 64]) {
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    let mut i = 0;
    while i < 64 {
        round(a, b, c, &mut d, e, f, g, &mut h, wk[i]);
        round(h, a, b, &mut c, d, e, f, &mut g, wk[i + 1]);
        round(g, h, a, &mut b, c, d, e, &mut f, wk[i + 2]);
        round(f, g, h, &mut a, b, c, d, &mut e, wk[i + 3]);
        round(e, f, g, &mut h, a, b, c, &mut d, wk[i + 4]);
        round(d, e, f, &mut g, h, a, b, &mut c, wk[i + 5]);
        round(c, d, e, &mut f, g, h, a, &mut b, wk[i + 6]);
        round(b, c, d, &mut e, f, g, h, &mut a, wk[i + 7]);
        i += 8;
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub(crate) fn compress_portable(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        let mut wk = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
            wk[i] = w[i].wrapping_add(K[i]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
            wk[i] = w[i].wrapping_add(K[i]);
        }
        compress_wk(state, &wk);
    }
}

// --------------------------------------------------------- x86_64 SHA-NI ----

#[cfg(target_arch = "x86_64")]
mod x86_sha_ni {
    use super::K;
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_loadu_si128, _mm_set_epi32, _mm_set_epi8,
        _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32, _mm_shuffle_epi32,
        _mm_shuffle_epi8, _mm_storeu_si128, _mm_unpackhi_epi64, _mm_unpacklo_epi64,
    };

    /// # Safety
    ///
    /// Caller must ensure `sha`, `sse4.1`, and `ssse3` CPU features are present.
    #[target_feature(enable = "sha,sse4.1,ssse3")]
    pub(super) unsafe fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        if blocks.is_empty() {
            return;
        }
        // Byte-swap each 32-bit word from big-endian to little-endian.
        let shuf_mask = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);

        // Load state [A, B, C, D] and [E, F, G, H] and pack into SHA-NI layout:
        // state0 = [A, B, E, F] (from high to low: A in lane 3, B in lane 2, E in lane 1, F in lane 0)
        // state1 = [C, D, G, H] (from high to low: C in lane 3, D in lane 2, G in lane 1, H in lane 0)
        // SAFETY: `state` is `[u32; 8]`, valid for two 16-byte unaligned loads.
        let (tmp0, tmp1) = unsafe {
            let s0 = _mm_loadu_si128(state.as_ptr().cast::<__m128i>());
            let s1 = _mm_loadu_si128(state.as_ptr().add(4).cast::<__m128i>());
            (s0, s1)
        };
        // tmp0 = [D, C, B, A] (lane 3..0), tmp1 = [H, G, F, E] (lane 3..0)
        let tmp0 = _mm_shuffle_epi32::<0x1B>(tmp0); // [A, B, C, D]
        let tmp1 = _mm_shuffle_epi32::<0x1B>(tmp1); // [E, F, G, H]
        let mut state0 = _mm_unpackhi_epi64(tmp1, tmp0); // [A, B, E, F]
        let mut state1 = _mm_unpacklo_epi64(tmp1, tmp0); // [C, D, G, H]

        for block in blocks {
            let abef_save = state0;
            let cdgh_save = state1;

            // SAFETY: `block` is `[u8; 64]`, valid for four 16-byte unaligned loads.
            let (mut msg0, mut msg1, mut msg2, mut msg3) = unsafe {
                let ptr = block.as_ptr();
                (
                    _mm_shuffle_epi8(_mm_loadu_si128(ptr.cast::<__m128i>()), shuf_mask),
                    _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16).cast::<__m128i>()), shuf_mask),
                    _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32).cast::<__m128i>()), shuf_mask),
                    _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48).cast::<__m128i>()), shuf_mask),
                )
            };

            macro_rules! k_vec {
                ($idx:expr) => {
                    _mm_set_epi32(
                        K[$idx + 3] as i32,
                        K[$idx + 2] as i32,
                        K[$idx + 1] as i32,
                        K[$idx] as i32,
                    )
                };
            }

            macro_rules! rounds4 {
                ($msg:expr, $k_idx:expr) => {
                    let msg = _mm_add_epi32($msg, k_vec!($k_idx));
                    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
                    let msg = _mm_shuffle_epi32::<0x0E>(msg);
                    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
                };
            }

            macro_rules! schedule {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {
                    $m0 = _mm_sha256msg1_epu32($m0, $m1);
                    let tmp = _mm_alignr_epi8::<4>($m3, $m2);
                    $m0 = _mm_add_epi32($m0, tmp);
                    $m0 = _mm_sha256msg2_epu32($m0, $m3);
                };
            }

            // Rounds 0..16
            rounds4!(msg0, 0);
            rounds4!(msg1, 4);
            rounds4!(msg2, 8);
            rounds4!(msg3, 12);

            // Rounds 16..32
            schedule!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 16);
            schedule!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 20);
            schedule!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 24);
            schedule!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 28);

            // Rounds 32..48
            schedule!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 32);
            schedule!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 36);
            schedule!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 40);
            schedule!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 44);

            // Rounds 48..64
            schedule!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 48);
            schedule!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 52);
            schedule!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 56);
            schedule!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 60);

            state0 = _mm_add_epi32(state0, abef_save);
            state1 = _mm_add_epi32(state1, cdgh_save);
        }

        // Unpack [A, B, E, F] and [C, D, G, H] back to [D, C, B, A] and [H, G, F, E].
        let t0 = _mm_unpackhi_epi64(state1, state0); // [A, B, C, D]
        let t1 = _mm_unpacklo_epi64(state1, state0); // [E, F, G, H]
        let abcd = _mm_shuffle_epi32::<0x1B>(t0); // [D, C, B, A]
        let efgh = _mm_shuffle_epi32::<0x1B>(t1); // [H, G, F, E]
                                                  // SAFETY: `state` is `[u32; 8]`, valid for two 16-byte unaligned stores.
        unsafe {
            _mm_storeu_si128(state.as_mut_ptr().cast::<__m128i>(), abcd);
            _mm_storeu_si128(state.as_mut_ptr().add(4).cast::<__m128i>(), efgh);
        }
    }
}

// ----------------------------------------------------------- x86_64 AVX2 ----

#[cfg(target_arch = "x86_64")]
mod x86_avx2 {
    use super::{compress_portable, compress_wk, K};
    use core::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_alignr_epi8, _mm256_broadcastsi128_si256,
        _mm256_extracti128_si256, _mm256_set_epi8, _mm256_set_m128i, _mm256_shuffle_epi32,
        _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srli_epi32, _mm256_srli_si256,
        _mm256_xor_si256, _mm_loadu_si128, _mm_storeu_si128,
    };

    /// Computes 4 new SHA-256 message schedule words in each 128-bit lane
    /// (2 blocks in parallel) from the 4 preceding 4-word vectors `w0..w3`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn schedule_step_2x(w0: __m256i, w1: __m256i, w2: __m256i, w3: __m256i) -> __m256i {
        // w_{i-15} = alignr(w1, w0, 4) -> [w[1], w[2], w[3], w[4]] per lane
        let s0_in = _mm256_alignr_epi8::<4>(w1, w0);
        // sigma0(x) = ror(x, 7) ^ ror(x, 18) ^ (x >> 3)
        let s0 = _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_srli_epi32::<7>(s0_in),
                _mm256_slli_epi32::<25>(s0_in),
            ),
            _mm256_xor_si256(
                _mm256_xor_si256(
                    _mm256_srli_epi32::<18>(s0_in),
                    _mm256_slli_epi32::<14>(s0_in),
                ),
                _mm256_srli_epi32::<3>(s0_in),
            ),
        );
        // w_{i-7} = alignr(w3, w2, 4) -> [w[9], w[10], w[11], w[12]] per lane
        let w_m7 = _mm256_alignr_epi8::<4>(w3, w2);
        // base = w_{i-16} + sigma0(w_{i-15}) + w_{i-7}
        let base = _mm256_add_epi32(_mm256_add_epi32(w0, s0), w_m7);

        // First half: w[16], w[17] depend on w[14], w[15] (high 2 u32s of w3).
        // Shift w3 right by 8 bytes so [w[14], w[15], 0, 0] sit in lanes 0, 1.
        let s1_lo_in = _mm256_srli_si256::<8>(w3);
        let s1_lo = _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_srli_epi32::<17>(s1_lo_in),
                _mm256_slli_epi32::<15>(s1_lo_in),
            ),
            _mm256_xor_si256(
                _mm256_xor_si256(
                    _mm256_srli_epi32::<19>(s1_lo_in),
                    _mm256_slli_epi32::<13>(s1_lo_in),
                ),
                _mm256_srli_epi32::<10>(s1_lo_in),
            ),
        );
        // Lanes 0, 1 now hold the final [w[16], w[17]]; lanes 2, 3 still hold base[2..4].
        let partial = _mm256_add_epi32(base, s1_lo);

        // Second half: w[18], w[19] depend on w[16], w[17] (lanes 0, 1 of `partial`).
        // Move lanes 0, 1 into lanes 2, 3 and zero lanes 0, 1:
        // shuffle [p0, p1, p0, p1] -> mask 0x44, then shift left by 8 bytes -> [0, 0, p0, p1].
        let s1_hi_in = _mm256_shuffle_epi32::<0x44>(partial);
        // Zero low 64 bits of each 128-bit lane by shifting left 8 bytes (`_mm256_slli_si256`).
        let s1_hi_in = core::arch::x86_64::_mm256_slli_si256::<8>(s1_hi_in);
        let s1_hi = _mm256_xor_si256(
            _mm256_xor_si256(
                _mm256_srli_epi32::<17>(s1_hi_in),
                _mm256_slli_epi32::<15>(s1_hi_in),
            ),
            _mm256_xor_si256(
                _mm256_xor_si256(
                    _mm256_srli_epi32::<19>(s1_hi_in),
                    _mm256_slli_epi32::<13>(s1_hi_in),
                ),
                _mm256_srli_epi32::<10>(s1_hi_in),
            ),
        );
        _mm256_add_epi32(partial, s1_hi)
    }

    /// # Safety
    ///
    /// Caller must ensure `avx2` CPU feature is present.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        let shuf = _mm256_set_epi8(
            12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11, 4,
            5, 6, 7, 0, 1, 2, 3,
        );

        let (pairs, rem) = blocks.as_chunks::<2>();
        let mut wk0 = [0u32; 64];
        let mut wk1 = [0u32; 64];

        for pair in pairs {
            let b0 = pair[0].as_ptr();
            let b1 = pair[1].as_ptr();

            // Load 4x16 bytes from each block into low/high 128-bit lanes and byte-swap.
            // SAFETY: `pair[0]` and `pair[1]` are `[u8; 64]`, valid for four 16-byte loads each.
            let mut w0 = unsafe {
                _mm256_shuffle_epi8(
                    _mm256_set_m128i(
                        _mm_loadu_si128(b1.cast::<__m128i>()),
                        _mm_loadu_si128(b0.cast::<__m128i>()),
                    ),
                    shuf,
                )
            };
            let mut w1 = unsafe {
                _mm256_shuffle_epi8(
                    _mm256_set_m128i(
                        _mm_loadu_si128(b1.add(16).cast::<__m128i>()),
                        _mm_loadu_si128(b0.add(16).cast::<__m128i>()),
                    ),
                    shuf,
                )
            };
            let mut w2 = unsafe {
                _mm256_shuffle_epi8(
                    _mm256_set_m128i(
                        _mm_loadu_si128(b1.add(32).cast::<__m128i>()),
                        _mm_loadu_si128(b0.add(32).cast::<__m128i>()),
                    ),
                    shuf,
                )
            };
            let mut w3 = unsafe {
                _mm256_shuffle_epi8(
                    _mm256_set_m128i(
                        _mm_loadu_si128(b1.add(48).cast::<__m128i>()),
                        _mm_loadu_si128(b0.add(48).cast::<__m128i>()),
                    ),
                    shuf,
                )
            };

            macro_rules! store_wk4 {
                ($v:expr, $idx:expr) => {
                    // SAFETY: `K` has 64 elements and `$idx + 4 <= 64`; `wk0`/`wk1` have 64 elements.
                    unsafe {
                        let kv = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            K.as_ptr().add($idx).cast::<__m128i>(),
                        ));
                        let sum = _mm256_add_epi32($v, kv);
                        _mm_storeu_si128(
                            wk0.as_mut_ptr().add($idx).cast::<__m128i>(),
                            _mm256_extracti128_si256::<0>(sum),
                        );
                        _mm_storeu_si128(
                            wk1.as_mut_ptr().add($idx).cast::<__m128i>(),
                            _mm256_extracti128_si256::<1>(sum),
                        );
                    }
                };
            }

            store_wk4!(w0, 0);
            store_wk4!(w1, 4);
            store_wk4!(w2, 8);
            store_wk4!(w3, 12);

            let mut idx = 16usize;
            while idx < 64 {
                // SAFETY: `avx2` is enabled on this function.
                w0 = unsafe { schedule_step_2x(w0, w1, w2, w3) };
                store_wk4!(w0, idx);
                // SAFETY: `avx2` is enabled on this function.
                w1 = unsafe { schedule_step_2x(w1, w2, w3, w0) };
                store_wk4!(w1, idx + 4);
                // SAFETY: `avx2` is enabled on this function.
                w2 = unsafe { schedule_step_2x(w2, w3, w0, w1) };
                store_wk4!(w2, idx + 8);
                // SAFETY: `avx2` is enabled on this function.
                w3 = unsafe { schedule_step_2x(w3, w0, w1, w2) };
                store_wk4!(w3, idx + 12);
                idx += 16;
            }

            compress_wk(state, &wk0);
            compress_wk(state, &wk1);
        }

        if !rem.is_empty() {
            compress_portable(state, rem);
        }
    }
}

// --------------------------------------------------------- aarch64 SHA2 ----

#[cfg(target_arch = "aarch64")]
mod aarch64_sha2 {
    use super::K;
    use core::arch::aarch64::{
        uint32x4_t, vaddq_u32, vextq_u32, vld1q_u32, vld1q_u8, vreinterpretq_u32_u8, vrev32q_u8,
        vsha256h2q_u32, vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };

    /// # Safety
    ///
    /// Caller must ensure the `sha2` CPU feature is present.
    #[target_feature(enable = "sha2")]
    pub(super) unsafe fn compress_blocks(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        if blocks.is_empty() {
            return;
        }
        // SAFETY: `state` is `[u32; 8]`, valid for two 4-u32 loads.
        let (mut abcd, mut efgh) =
            unsafe { (vld1q_u32(state.as_ptr()), vld1q_u32(state.as_ptr().add(4))) };

        for block in blocks {
            let abcd_save = abcd;
            let efgh_save = efgh;

            // SAFETY: `block` is `[u8; 64]`, valid for four 16-byte loads.
            let (mut s0, mut s1, mut s2, mut s3) = unsafe {
                let ptr = block.as_ptr();
                (
                    vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr))),
                    vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(16)))),
                    vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(32)))),
                    vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(ptr.add(48)))),
                )
            };

            macro_rules! k_vec {
                ($idx:expr) => {
                    // SAFETY: `K` has 64 elements and `$idx + 4 <= 64`.
                    unsafe { vld1q_u32(K.as_ptr().add($idx)) }
                };
            }

            macro_rules! rounds4 {
                ($msg:expr, $k_idx:expr) => {
                    let t: uint32x4_t = vaddq_u32($msg, k_vec!($k_idx));
                    let tmp = abcd;
                    abcd = vsha256hq_u32(abcd, efgh, t);
                    efgh = vsha256h2q_u32(efgh, tmp, t);
                };
            }

            macro_rules! schedule {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {
                    $m0 = vsha256su0q_u32($m0, $m1);
                    $m0 = vsha256su1q_u32($m0, $m2, $m3);
                };
            }

            // Rounds 0..16
            rounds4!(s0, 0);
            rounds4!(s1, 4);
            rounds4!(s2, 8);
            rounds4!(s3, 12);

            // Rounds 16..32
            schedule!(s0, s1, s2, s3);
            rounds4!(s0, 16);
            schedule!(s1, s2, s3, s0);
            rounds4!(s1, 20);
            schedule!(s2, s3, s0, s1);
            rounds4!(s2, 24);
            schedule!(s3, s0, s1, s2);
            rounds4!(s3, 28);

            // Rounds 32..48
            schedule!(s0, s1, s2, s3);
            rounds4!(s0, 32);
            schedule!(s1, s2, s3, s0);
            rounds4!(s1, 36);
            schedule!(s2, s3, s0, s1);
            rounds4!(s2, 40);
            schedule!(s3, s0, s1, s2);
            rounds4!(s3, 44);

            // Rounds 48..64
            schedule!(s0, s1, s2, s3);
            rounds4!(s0, 48);
            schedule!(s1, s2, s3, s0);
            rounds4!(s1, 52);
            schedule!(s2, s3, s0, s1);
            rounds4!(s2, 56);
            schedule!(s3, s0, s1, s2);
            rounds4!(s3, 60);

            let _ = vextq_u32;

            abcd = vaddq_u32(abcd, abcd_save);
            efgh = vaddq_u32(efgh, efgh_save);
        }

        // SAFETY: `state` is `[u32; 8]`, valid for two 4-u32 stores.
        unsafe {
            vst1q_u32(state.as_mut_ptr(), abcd);
            vst1q_u32(state.as_mut_ptr().add(4), efgh);
        }
    }
}

pub(crate) fn run_sha_ni(state: &mut [u32; 8], blocks: &[[u8; 64]]) -> Result<(), SimdError> {
    #[cfg(target_arch = "x86_64")]
    {
        if sha_ni_available() {
            // SAFETY: `sha_ni_available()` verified `sha`, `sse4.1`, and `ssse3`.
            unsafe { x86_sha_ni::compress_blocks(state, blocks) };
            return Ok(());
        }
    }
    let _ = (state, blocks);
    Err(SimdError::Sha256BackendUnavailable {
        backend: Sha256Backend::ShaNi,
    })
}

pub(crate) fn run_avx2(state: &mut [u32; 8], blocks: &[[u8; 64]]) -> Result<(), SimdError> {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            // SAFETY: `avx2_available()` verified `avx2`.
            unsafe { x86_avx2::compress_blocks(state, blocks) };
            return Ok(());
        }
    }
    let _ = (state, blocks);
    Err(SimdError::Sha256BackendUnavailable {
        backend: Sha256Backend::Avx2,
    })
}

pub(crate) fn run_arm_sha2(state: &mut [u32; 8], blocks: &[[u8; 64]]) -> Result<(), SimdError> {
    #[cfg(target_arch = "aarch64")]
    {
        if arm_sha2_available() {
            // SAFETY: `arm_sha2_available()` verified `sha2`.
            unsafe { aarch64_sha2::compress_blocks(state, blocks) };
            return Ok(());
        }
    }
    let _ = (state, blocks);
    Err(SimdError::Sha256BackendUnavailable {
        backend: Sha256Backend::ArmSha2,
    })
}
