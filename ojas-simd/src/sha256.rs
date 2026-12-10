//! Hardware-accelerated SHA-256 block compression (FIPS 180-4).
//!
//! Dispatches at runtime to:
//! - x86-64 SHA-NI (`sha` + `sse4.1` + `ssse3`) when supported by the CPU;
//! - aarch64 ARMv8 Crypto SHA-256 (`sha2`) when supported by the CPU;
//! - an unrolled portable scalar fallback otherwise.
//!
//! All three paths produce identical state transitions for every input block.

use crate::arch;

/// FIPS 180-4 SHA-256 round constants.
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

/// Returns the name of the SHA-256 compression backend selected on this CPU
/// (`"x86_64-sha-ni"`, `"aarch64-sha2"`, or `"portable"`).
pub fn sha256_backend() -> &'static str {
    arch::sha256_backend_name()
}

/// Compresses one or more 64-byte SHA-256 message blocks into `state`.
///
/// Selects the fastest available hardware path once per call and processes
/// every block in `blocks` in order.
pub fn sha256_compress(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    if blocks.is_empty() {
        return;
    }
    if arch::sha256_compress_hw(state, blocks) {
        return;
    }
    sha256_compress_portable(state, blocks);
}

/// Unrolled portable SHA-256 block compression (rolling 16-word message
/// schedule + 8-round unrolled compression loop).
pub(crate) fn sha256_compress_portable(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let w15 = w[i - 15];
            let w2 = w[i - 2];
            let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
            let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

        macro_rules! round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $idx:expr) => {{
                let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = ($e & $f) ^ (!$e & $g);
                let t1 = $h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[$idx])
                    .wrapping_add(w[$idx]);
                let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
                let t2 = s0.wrapping_add(maj);
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(t2);
            }};
        }

        let mut i = 0;
        while i < 64 {
            round!(a, b, c, d, e, f, g, h, i);
            round!(h, a, b, c, d, e, f, g, i + 1);
            round!(g, h, a, b, c, d, e, f, i + 2);
            round!(f, g, h, a, b, c, d, e, i + 3);
            round!(e, f, g, h, a, b, c, d, i + 4);
            round!(d, e, f, g, h, a, b, c, i + 5);
            round!(c, d, e, f, g, h, a, b, i + 6);
            round!(b, c, d, e, f, g, h, a, i + 7);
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
}

#[cfg(test)]
mod tests {
    use super::*;

    const INITIAL: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    fn digest_with(f: fn(&mut [u32; 8], &[[u8; 64]]), data: &[u8]) -> [u8; 32] {
        let mut state = INITIAL;
        let mut buf = Vec::with_capacity(data.len() + 72);
        buf.extend_from_slice(data);
        buf.push(0x80);
        while buf.len() % 64 != 56 {
            buf.push(0);
        }
        buf.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
        let (blocks, rest) = buf.as_chunks::<64>();
        assert!(rest.is_empty());
        f(&mut state, blocks);
        let mut out = [0u8; 32];
        for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
            *chunk = word.to_be_bytes();
        }
        out
    }

    fn hex(bytes: &[u8]) -> String {
        const D: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            s.push(D[(b >> 4) as usize] as char);
            s.push(D[(b & 0xf) as usize] as char);
        }
        s
    }

    #[test]
    fn sha256_compress_matches_fips_vectors() {
        assert_eq!(
            hex(&digest_with(sha256_compress, b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&digest_with(sha256_compress, b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&digest_with(
                sha256_compress,
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&digest_with(sha256_compress, &million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn sha256_compress_matches_portable_across_multi_block_inputs() {
        for blocks in [0usize, 1, 2, 3, 7, 16, 129] {
            let mut data = vec![[0u8; 64]; blocks];
            for (b_idx, block) in data.iter_mut().enumerate() {
                for (i, byte) in block.iter_mut().enumerate() {
                    *byte = ((b_idx * 131 + i * 17 + 5) & 0xff) as u8;
                }
            }
            let mut a = INITIAL;
            let mut b = INITIAL;
            sha256_compress(&mut a, &data);
            sha256_compress_portable(&mut b, &data);
            assert_eq!(a, b, "mismatch at {blocks} blocks");
        }
    }
}
