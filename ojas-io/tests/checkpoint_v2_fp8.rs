use ojas_core::{
    f32_to_fp8_e4m3, f32_to_fp8_e5m2, fp8_e4m3_to_f32, fp8_e5m2_to_f32, CheckpointV1, DType,
    DataCursor, NamedBlob, OptimizerCheckpoint, CHECKPOINT_VERSION, CHECKPOINT_VERSION_V2,
    CHECKPOINT_VERSION_V3,
};
use ojas_io::{decode_checkpoint, encode_checkpoint, read_checkpoint, write_checkpoint};

fn sample_ckpt(weights: Vec<NamedBlob>) -> CheckpointV1 {
    CheckpointV1 {
        config: b"{\"model\":\"test\"}".to_vec(),
        tokenizer_hash: [0x11; 32],
        git_sha: [0x22; 20],
        weights,
        optimizer: OptimizerCheckpoint::default(),
        step: 42,
        rng_state: vec![1, 2, 3, 4],
        data_cursor: DataCursor {
            shard: 3,
            token_index: 1024,
        },
        shard_digest: None,
    }
}

#[test]
fn checkpoint_v1_stays_v1_and_loads_unchanged() {
    let ckpt = sample_ckpt(vec![NamedBlob {
        name: "w.f32".to_string(),
        dtype: DType::F32,
        shape: vec![2],
        byte_offset: 0,
        bytes: [1.5f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat(),
    }]);
    let encoded = encode_checkpoint(&ckpt).unwrap();
    let version = u32::from_le_bytes(encoded[8..12].try_into().unwrap());
    assert_eq!(version, CHECKPOINT_VERSION);
    let decoded = decode_checkpoint(&encoded).unwrap();
    assert_eq!(decoded, ckpt);
}

#[test]
fn checkpoint_v2_fp8_e4m3_and_e5m2_round_trip() {
    let e4m3_vals: Vec<u8> = [0.0f32, 1.0, -2.5, 448.0]
        .into_iter()
        .map(f32_to_fp8_e4m3)
        .collect();
    let e5m2_vals: Vec<u8> = [0.0f32, 0.5, -16.0, 57344.0]
        .into_iter()
        .map(f32_to_fp8_e5m2)
        .collect();
    let ckpt = sample_ckpt(vec![
        NamedBlob {
            name: "w.e4m3".to_string(),
            dtype: DType::Fp8E4M3,
            shape: vec![2, 2],
            byte_offset: 0,
            bytes: e4m3_vals.clone(),
        },
        NamedBlob {
            name: "w.e5m2".to_string(),
            dtype: DType::Fp8E5M2,
            shape: vec![4],
            byte_offset: 0,
            bytes: e5m2_vals.clone(),
        },
    ]);
    let encoded = encode_checkpoint(&ckpt).unwrap();
    let version = u32::from_le_bytes(encoded[8..12].try_into().unwrap());
    assert_eq!(version, CHECKPOINT_VERSION_V2);

    let decoded = decode_checkpoint(&encoded).unwrap();
    assert_eq!(decoded, ckpt);
    assert_eq!(
        decoded.weights[0]
            .bytes
            .iter()
            .map(|&b| fp8_e4m3_to_f32(b))
            .collect::<Vec<_>>(),
        vec![0.0, 1.0, -2.5, 448.0]
    );
    assert_eq!(
        decoded.weights[1]
            .bytes
            .iter()
            .map(|&b| fp8_e5m2_to_f32(b))
            .collect::<Vec<_>>(),
        vec![0.0, 0.5, -16.0, 57344.0]
    );

    // File round-trip
    let tmp = std::env::temp_dir().join("ojas_test_ckpt_v2_fp8.bin");
    write_checkpoint(&tmp, &ckpt).unwrap();
    let from_disk = read_checkpoint(&tmp).unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(from_disk, ckpt);
}

#[test]
fn v1_checkpoint_refuses_fp8_tag_bytes() {
    let ckpt = sample_ckpt(vec![NamedBlob {
        name: "w.e4m3".to_string(),
        dtype: DType::Fp8E4M3,
        shape: vec![1],
        byte_offset: 0,
        bytes: vec![0x38],
    }]);
    let mut encoded = encode_checkpoint(&ckpt).unwrap();
    // Downgrade header version to 1 while keeping tag 4 (Fp8E4M3): must fail!
    encoded[8..12].copy_from_slice(&CHECKPOINT_VERSION.to_le_bytes());
    assert!(decode_checkpoint(&encoded).is_err());
}

#[test]
fn v2_header_over_v1_only_blobs_is_refused() {
    let ckpt = sample_ckpt(vec![NamedBlob {
        name: "w.f32".to_string(),
        dtype: DType::F32,
        shape: vec![1],
        byte_offset: 0,
        bytes: 1.5f32.to_le_bytes().to_vec(),
    }]);
    let mut encoded = encode_checkpoint(&ckpt).unwrap();
    // Upgrade the header to 2 with no FP8 blob: the writer would never emit
    // these bytes, so reading them must not succeed and re-encode as v1.
    encoded[8..12].copy_from_slice(&CHECKPOINT_VERSION_V2.to_le_bytes());
    assert!(decode_checkpoint(&encoded).is_err());
}

#[test]
fn checkpoint_v3_shard_digest_round_trips_with_f32_and_fp8() {
    let digest = "a".repeat(64);
    let mut ckpt = sample_ckpt(vec![
        NamedBlob {
            name: "w.f32".to_string(),
            dtype: DType::F32,
            shape: vec![1],
            byte_offset: 0,
            bytes: 1.5f32.to_le_bytes().to_vec(),
        },
        NamedBlob {
            name: "w.e4m3".to_string(),
            dtype: DType::Fp8E4M3,
            shape: vec![1],
            byte_offset: 0,
            bytes: vec![f32_to_fp8_e4m3(1.0)],
        },
    ]);
    ckpt.shard_digest = Some(digest.clone());
    let encoded = encode_checkpoint(&ckpt).unwrap();
    let version = u32::from_le_bytes(encoded[8..12].try_into().unwrap());
    assert_eq!(version, CHECKPOINT_VERSION_V3);
    let decoded = decode_checkpoint(&encoded).unwrap();
    assert_eq!(decoded, ckpt);
    assert_eq!(decoded.shard_digest.as_deref(), Some(digest.as_str()));
}

#[test]
fn checkpoint_v3_refuses_empty_shard_digest() {
    let mut ckpt = sample_ckpt(Vec::new());
    ckpt.shard_digest = Some(String::new());
    let err = encode_checkpoint(&ckpt).unwrap_err();
    assert!(err.detail().contains("shard_digest"), "{err}");
}
