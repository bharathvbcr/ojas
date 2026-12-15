use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use ojas_core::Budget;
use ojas_data::{
    DataCursor, MultiShardPacker, PackedPrefetchSampler, PackedSamplerConfig, PackedSamplerState,
    TokenBin, PACKED_STATE_VERSION,
};
use ojas_io::sha256::sha256_hex;

fn sha256_file_hex(path: &std::path::Path) -> String {
    sha256_hex(&fs::read(path).unwrap())
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ojas-data-packed-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_u16_bin(path: &std::path::Path, ids: &[u16]) {
    let mut bytes = Vec::with_capacity(ids.len() * 2);
    for &id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn write_u32_bin(path: &std::path::Path, ids: &[u32]) {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

fn write_fineweb_bin(path: &std::path::Path, ids: &[u16]) {
    let mut bytes = Vec::with_capacity(1024 + ids.len() * 2);
    let mut header = [0i32; 256];
    header[0] = 20240520;
    header[1] = 1;
    header[2] = ids.len() as i32;
    for h in header {
        bytes.extend_from_slice(&h.to_le_bytes());
    }
    for &id in ids {
        bytes.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn validate_and_sha256_matches_sha256_file_and_checks_vocab() {
    let dir = temp_dir("sha256");

    let p_u16 = dir.join("u16.bin");
    let ids16: Vec<u16> = (0..10_000).map(|i| (i % 500) as u16).collect();
    write_u16_bin(&p_u16, &ids16);
    let bin16 = TokenBin::open_headerless_u16(&p_u16).unwrap();
    let expected16 = sha256_file_hex(&p_u16);
    assert_eq!(bin16.validate_and_sha256(500).unwrap(), expected16);
    assert!(bin16.validate_and_sha256(499).is_err());

    let p_u32 = dir.join("u32.bin");
    let ids32: Vec<u32> = (0..5_000).map(|i| (i * 7) % 1024).collect();
    write_u32_bin(&p_u32, &ids32);
    let bin32 = TokenBin::open_headerless_u32(&p_u32).unwrap();
    let expected32 = sha256_file_hex(&p_u32);
    assert_eq!(bin32.validate_and_sha256(1024).unwrap(), expected32);
    assert!(bin32.validate_and_sha256(1000).is_err());

    let p_fw = dir.join("fw.bin");
    let ids_fw: Vec<u16> = (0..2_048).map(|i| (i % 256) as u16).collect();
    write_fineweb_bin(&p_fw, &ids_fw);
    let bin_fw = TokenBin::open_fineweb(&p_fw).unwrap();
    let expected_fw = sha256_file_hex(&p_fw);
    assert_eq!(bin_fw.validate_and_sha256(256).unwrap(), expected_fw);
    assert!(bin_fw.validate_and_sha256(255).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multi_shard_packer_and_prefetch_sampler_match_and_split_on_eos() {
    let dir = temp_dir("pack");
    let p0 = dir.join("s0.bin");
    let p1 = dir.join("s1.bin");
    let eos: u32 = 99;
    // Shards have EOS markers inside windows so packing exercises segment splitting.
    let s0: Vec<u32> = (0..120)
        .map(|i| {
            if i % 11 == 5 {
                eos
            } else {
                (i % 50) as u32 + 1
            }
        })
        .collect();
    let s1: Vec<u32> = (0..120)
        .map(|i| {
            if i % 13 == 6 {
                eos
            } else {
                (i % 50) as u32 + 2
            }
        })
        .collect();
    write_u32_bin(&p0, &s0);
    write_u32_bin(&p1, &s1);

    let cfg = PackedSamplerConfig {
        seed: 42,
        seq_len: 16,
        pack_tokens: 40,
        eos_token: Some(eos),
        prefetch_depth: 3,
    };
    let budget = Budget::new(1024 * 1024);

    let shards = vec![
        Arc::new(TokenBin::open_headerless_u32(&p0).unwrap()),
        Arc::new(TokenBin::open_headerless_u32(&p1).unwrap()),
    ];
    let mut sync_packer =
        MultiShardPacker::new(shards.clone(), cfg.clone(), budget.clone()).unwrap();
    let expected_state = sync_packer.state();

    let mut async_sampler = PackedPrefetchSampler::spawn(
        shards.clone(),
        cfg.clone(),
        DataCursor::default(),
        Some(&expected_state),
        budget.clone(),
    )
    .unwrap();

    let mut sync_batches = Vec::new();
    let mut async_batches = Vec::new();
    for _ in 0..8 {
        let sb = sync_packer.next_packed().unwrap();
        let ab = async_sampler.next_batch().unwrap();
        assert_eq!(sb.tokens, ab.tokens);
        assert_eq!(sb.targets, ab.targets);
        assert_eq!(sb.cu_seqlens, ab.cu_seqlens);
        assert_eq!(sb.cursor, ab.cursor);
        assert_eq!(sb.tokens.len(), sb.targets.len());
        assert!(sb.tokens.len() <= cfg.pack_tokens);
        assert_eq!(*sb.cu_seqlens.first().unwrap(), 0);
        assert_eq!(*sb.cu_seqlens.last().unwrap() as usize, sb.tokens.len());
        assert!(
            sb.num_segments() >= 2,
            "expected multiple packed segments, got cu_seqlens={:?}",
            sb.cu_seqlens
        );
        sync_batches.push(sb);
        async_batches.push(ab);
    }

    // Resume from batch 3's cursor and confirm exact determinism for batches 4..8.
    let resume_cursor = sync_batches[3].cursor;
    let mut resumed = PackedPrefetchSampler::spawn(
        shards,
        cfg,
        resume_cursor,
        Some(&expected_state),
        budget.clone(),
    )
    .unwrap();
    for expected in &sync_batches[4..] {
        let got = resumed.next_batch().unwrap();
        assert_eq!(got.tokens, expected.tokens);
        assert_eq!(got.targets, expected.targets);
        assert_eq!(got.cu_seqlens, expected.cu_seqlens);
        assert_eq!(got.cursor, expected.cursor);
    }

    // Drop samplers and batches, then verify Budget live bytes return to 0.
    drop(resumed);
    drop(async_sampler);
    drop(sync_packer);
    drop(sync_batches);
    drop(async_batches);
    assert_eq!(budget.live_bytes().unwrap(), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn budget_bounds_packed_batches_and_prefetch_queue() {
    let dir = temp_dir("budget");
    let p0 = dir.join("s0.bin");
    let ids: Vec<u32> = (0..200).collect();
    write_u32_bin(&p0, &ids);

    let cfg = PackedSamplerConfig {
        seed: 7,
        seq_len: 16,
        pack_tokens: 32,
        eos_token: None,
        prefetch_depth: 2,
    };

    // Tiny budget that cannot fit even a single packed batch.
    let tiny_budget = Budget::new(64);
    let shards = vec![Arc::new(TokenBin::open_headerless_u32(&p0).unwrap())];
    let mut packer =
        MultiShardPacker::new(shards.clone(), cfg.clone(), tiny_budget.clone()).unwrap();
    assert!(packer.next_packed().is_err());
    assert_eq!(tiny_budget.live_bytes().unwrap(), 0);

    // Budget that holds batches cleanly and releases on drop.
    let ok_budget = Budget::new(4096);
    let mut packer = MultiShardPacker::new(shards, cfg, ok_budget.clone()).unwrap();
    let batch = packer.next_packed().unwrap();
    assert!(ok_budget.live_bytes().unwrap() >= batch.reserved_bytes());
    drop(batch);
    assert_eq!(ok_budget.live_bytes().unwrap(), 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn packed_sampler_state_round_trip_and_refuses_incompatible_configs() {
    let dir = temp_dir("state");
    let p0 = dir.join("s0.bin");
    let ids: Vec<u32> = (0..128).collect();
    write_u32_bin(&p0, &ids);

    let cfg = PackedSamplerConfig {
        seed: 99,
        seq_len: 16,
        pack_tokens: 32,
        eos_token: Some(0),
        prefetch_depth: 2,
    };
    let budget = Budget::new(1024 * 1024);
    let shards = vec![Arc::new(TokenBin::open_headerless_u32(&p0).unwrap())];
    let packer = MultiShardPacker::new(shards, cfg.clone(), budget).unwrap();

    let state = packer.state();
    let encoded = state.encode();
    let decoded = PackedSamplerState::decode(&encoded).unwrap();
    assert_eq!(decoded, state);
    assert!(decoded
        .verify_compatible(&cfg, 1, packer.total_windows())
        .is_ok());

    // Wrong version
    let mut bad_ver = encoded;
    bad_ver[0..4].copy_from_slice(&(PACKED_STATE_VERSION + 1).to_le_bytes());
    assert!(PackedSamplerState::decode(&bad_ver).is_err());

    // Wrong generator
    let mut bad_gen = encoded;
    bad_gen[4..8].copy_from_slice(&999u32.to_le_bytes());
    assert!(PackedSamplerState::decode(&bad_gen).is_err());

    // Wrong seed
    let mut wrong_seed = cfg.clone();
    wrong_seed.seed += 1;
    assert!(decoded
        .verify_compatible(&wrong_seed, 1, packer.total_windows())
        .is_err());

    // Wrong pack_tokens
    let mut wrong_pack = cfg.clone();
    wrong_pack.pack_tokens += 16;
    assert!(decoded
        .verify_compatible(&wrong_pack, 1, packer.total_windows())
        .is_err());

    // Wrong seq_len
    let mut wrong_seq = cfg.clone();
    wrong_seq.seq_len += 8;
    assert!(decoded
        .verify_compatible(&wrong_seq, 1, packer.total_windows())
        .is_err());

    // Wrong shard count
    assert!(decoded
        .verify_compatible(&cfg, 2, packer.total_windows())
        .is_err());

    // Wrong total_windows
    assert!(decoded
        .verify_compatible(&cfg, 1, packer.total_windows() + 1)
        .is_err());

    let _ = fs::remove_dir_all(&dir);
}
