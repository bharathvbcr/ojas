//! NIST FIPS 180-4 SHA-256 test vectors and cross-backend bit-identity tests.

use ojas_simd::{sha256_backend_name, sha256_compress_blocks_with, Sha256Backend, SimdError};

const INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

fn hash_with(backend: Sha256Backend, data: &[u8]) -> [u8; 32] {
    let mut state = INITIAL;
    let (blocks, rest) = data.as_chunks::<64>();
    if !blocks.is_empty() {
        sha256_compress_blocks_with(backend, &mut state, blocks).unwrap();
    }
    // Pad tail per FIPS 180-4.
    let mut tail = [[0u8; 64]; 2];
    let mut nblocks = 1usize;
    tail[0][..rest.len()].copy_from_slice(rest);
    tail[0][rest.len()] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rest.len() >= 56 {
        nblocks = 2;
        tail[1][56..64].copy_from_slice(&bit_len.to_be_bytes());
    } else {
        tail[0][56..64].copy_from_slice(&bit_len.to_be_bytes());
    }
    sha256_compress_blocks_with(backend, &mut state, &tail[..nblocks]).unwrap();
    let mut out = [0u8; 32];
    for (chunk, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *chunk = word.to_be_bytes();
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[(b >> 4) as usize] as char);
        s.push(DIGITS[(b & 0xf) as usize] as char);
    }
    s
}

#[test]
fn fips_180_4_vectors_across_all_available_backends() {
    let vectors: &[(&[u8], &str)] = &[
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
    ];

    for backend in Sha256Backend::ALL {
        if !backend.is_available() {
            let mut st = INITIAL;
            let err = sha256_compress_blocks_with(backend, &mut st, &[]).unwrap_err();
            assert_eq!(err, SimdError::Sha256BackendUnavailable { backend });
            continue;
        }
        for &(msg, expected) in vectors {
            assert_eq!(
                hex(&hash_with(backend, msg)),
                expected,
                "backend {} failed on len {}",
                backend.name(),
                msg.len()
            );
        }
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&hash_with(backend, &million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
            "backend {} failed on 1M 'a'",
            backend.name()
        );
    }
}

#[test]
fn multi_block_matches_portable_for_every_block_count() {
    let mut blocks = Vec::new();
    for b in 0..19u8 {
        let mut blk = [0u8; 64];
        for (i, byte) in blk.iter_mut().enumerate() {
            *byte = b.wrapping_mul(37).wrapping_add((i as u8).wrapping_mul(13));
        }
        blocks.push(blk);
    }
    for count in 0..=blocks.len() {
        let mut portable = INITIAL;
        sha256_compress_blocks_with(Sha256Backend::Portable, &mut portable, &blocks[..count])
            .unwrap();
        let mut detected = INITIAL;
        sha256_compress_blocks_with(Sha256Backend::detect(), &mut detected, &blocks[..count])
            .unwrap();
        assert_eq!(detected, portable, "detected mismatch at {count} blocks");

        for backend in Sha256Backend::ALL {
            if backend.is_available() {
                let mut got = INITIAL;
                sha256_compress_blocks_with(backend, &mut got, &blocks[..count]).unwrap();
                assert_eq!(
                    got,
                    portable,
                    "backend {} mismatch at {count} blocks",
                    backend.name()
                );
            }
        }
    }
}

#[test]
fn detected_backend_is_available_and_named() {
    let b = Sha256Backend::detect();
    assert!(b.is_available());
    assert_eq!(sha256_backend_name(), b.name());
}
