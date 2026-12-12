//! `load_hf_pinned`: the opt-in pin of a frozen base by file name and sha256,
//! on the tiny fixture (`tests/fixtures/qwen35_tiny`, see `qwen35_common`).
//!
//! A refusal must come before any tensor exists: every refusal here also
//! asserts the budget never held a byte (`live` and `peak` both 0).

mod qwen35_common;

use std::path::{Path, PathBuf};

use ojas_core::{Budget, DType, Tensor};
use ojas_io::sha256::file_sha256_hex;
use ojas_io::SafeTensors;
use ojas_model::qwen35::adapters::{AdapterError, BaseIdentity, QuantStorage, QuantizerRecord};
use ojas_model::qwen35::{load_hf, load_hf_pinned, Qwen35Params};
use qwen35_common::*;

const MODEL_FILE: &str = "model.safetensors";

fn model_path() -> PathBuf {
    dir().join(MODEL_FILE)
}

fn identity(file_name: &str, sha256: String) -> BaseIdentity {
    BaseIdentity {
        file_name: file_name.to_string(),
        sha256,
        shards: Vec::new(),
        quantizer: None,
    }
}

fn right() -> BaseIdentity {
    identity(MODEL_FILE, file_sha256_hex(&model_path()).unwrap())
}

fn pinned(
    path: &Path,
    expected: &BaseIdentity,
    budget: &Budget,
) -> Result<Qwen35Params<Tensor>, AdapterError> {
    load_hf_pinned(
        &spec(),
        path,
        expected,
        PREFIX,
        DType::F32,
        DType::F32,
        budget,
    )
}

fn nothing_was_charged(budget: &Budget) {
    assert_eq!(budget.live_bytes().unwrap(), 0, "live bytes after refusal");
    assert_eq!(budget.peak_bytes(), 0, "peak bytes after refusal");
}

fn bits(p: &Qwen35Params<Tensor>) -> Vec<Vec<u32>> {
    p.values()
        .into_iter()
        .map(|t| {
            t.to_f32_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ojas-pinned-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_matching_pin_loads_the_same_bits_as_the_unpinned_load() {
    let b = budget();
    let got = pinned(&model_path(), &right(), &b).unwrap();
    let st = SafeTensors::open(&model_path()).unwrap();
    let want = load_hf(&spec(), &st, PREFIX, DType::F32, DType::F32, &budget()).unwrap();
    assert_eq!(bits(&got), bits(&want));
    assert!(b.live_bytes().unwrap() > 0);
}

#[test]
fn a_wrong_sha256_is_refused_with_nothing_charged() {
    let mut expected = right();
    let flipped = if expected.sha256.starts_with('0') {
        '1'
    } else {
        '0'
    };
    expected.sha256.replace_range(0..1, &flipped.to_string());
    let b = budget();
    let err = pinned(&model_path(), &expected, &b)
        .map(|_| ())
        .unwrap_err();
    match err {
        AdapterError::BaseMismatch {
            expected: want,
            found,
        } => {
            assert_eq!(want, expected.sha256);
            assert_eq!(found, right().sha256);
        }
        other => panic!("{other:?}"),
    }
    nothing_was_charged(&b);
}

#[test]
fn a_wrong_file_name_is_refused_with_nothing_charged() {
    let expected = identity("other.safetensors", right().sha256);
    let b = budget();
    let err = pinned(&model_path(), &expected, &b)
        .map(|_| ())
        .unwrap_err();
    match err {
        AdapterError::BaseFileMismatch { expected, found } => {
            assert_eq!(expected, "other.safetensors");
            assert_eq!(found, MODEL_FILE);
        }
        other => panic!("{other:?}"),
    }
    nothing_was_charged(&b);
}

#[test]
fn a_malformed_pin_is_refused_before_the_file_is_read() {
    let b = budget();
    let upper = identity(MODEL_FILE, right().sha256.to_uppercase());
    assert!(matches!(
        pinned(&model_path(), &upper, &b).map(|_| ()),
        Err(AdapterError::InvalidField { .. })
    ));
    let short = identity(MODEL_FILE, "abc".to_string());
    assert!(matches!(
        pinned(&model_path(), &short, &b).map(|_| ()),
        Err(AdapterError::InvalidField { .. })
    ));
    let mut empty_quant = right();
    empty_quant.quantizer = Some(QuantizerRecord {
        format: String::new(),
        group_size: "64".to_string(),
        mlx_version: "0.31.2".to_string(),
        storage: QuantStorage::FakeQuantBf16,
        bits: None,
    });
    assert!(matches!(
        pinned(&model_path(), &empty_quant, &b).map(|_| ()),
        Err(AdapterError::InvalidField { .. })
    ));
    nothing_was_charged(&b);
}

#[test]
fn a_quantizer_record_rides_along_as_given() {
    let mut expected = right();
    expected.quantizer = Some(QuantizerRecord {
        format: "mlx-affine".to_string(),
        group_size: "64".to_string(),
        mlx_version: "0.31.2".to_string(),
        storage: QuantStorage::FakeQuantBf16,
        bits: None,
    });
    assert!(pinned(&model_path(), &expected, &budget()).is_ok());
}

#[test]
fn a_missing_file_is_unreadable_with_nothing_charged() {
    let scratch = Scratch::new("missing");
    let path = scratch.0.join(MODEL_FILE);
    let b = budget();
    let err = pinned(&path, &right(), &b).map(|_| ()).unwrap_err();
    assert!(matches!(err, AdapterError::Unreadable { .. }), "{err:?}");
    nothing_was_charged(&b);
}

#[test]
fn a_shard_name_is_refused_and_one_of_one_is_not() {
    let scratch = Scratch::new("shards");
    let sha = right().sha256;
    let b = budget();
    for shard in [
        "model-00001-of-00004.safetensors",
        "model.safetensors.index.json",
    ] {
        let path = scratch.0.join(shard);
        std::fs::copy(model_path(), &path).unwrap();
        let err = pinned(&path, &identity(shard, sha.clone()), &b)
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(err, AdapterError::ShardedBase { .. }), "{err:?}");
        nothing_was_charged(&b);
    }
    let one = "model-00001-of-00001.safetensors";
    let path = scratch.0.join(one);
    std::fs::copy(model_path(), &path).unwrap();
    assert!(pinned(&path, &identity(one, sha), &budget()).is_ok());
}

#[cfg(unix)]
#[test]
fn a_snapshot_link_is_judged_by_its_own_name_and_its_targets_bytes() {
    let scratch = Scratch::new("link");
    let blob = scratch.0.join("blob-928acbf1");
    std::fs::copy(model_path(), &blob).unwrap();
    let link = scratch.0.join(MODEL_FILE);
    std::os::unix::fs::symlink(&blob, &link).unwrap();
    assert!(pinned(&link, &right(), &budget()).is_ok());

    let b = budget();
    let err = pinned(&blob, &right(), &b).map(|_| ()).unwrap_err();
    assert!(
        matches!(err, AdapterError::BaseFileMismatch { .. }),
        "{err:?}"
    );
    nothing_was_charged(&b);
}

#[cfg(unix)]
#[test]
fn a_fifo_and_a_directory_are_unreadable_not_a_hang_and_charge_nothing() {
    let scratch = Scratch::new("fifo");
    let fifo = scratch.0.join(MODEL_FILE);
    let made = std::process::Command::new("mkfifo").arg(&fifo).status();
    let b = budget();
    if made.is_ok_and(|s| s.success()) {
        let (tx, rx) = std::sync::mpsc::channel();
        let (p, e) = (fifo.clone(), right());
        let worker = std::thread::spawn(move || {
            let b = budget();
            let res = pinned(&p, &e, &b).map(|_| ());
            tx.send((res, b.live_bytes().unwrap(), b.peak_bytes()))
                .unwrap();
        });
        let got = rx.recv_timeout(std::time::Duration::from_secs(5));
        if got.is_err() {
            let _ = std::fs::OpenOptions::new().write(true).open(&fifo);
        }
        worker.join().unwrap();
        let (res, live, peak) = got.expect("pinned load of a FIFO blocked");
        assert!(
            matches!(res, Err(AdapterError::Unreadable { .. })),
            "{res:?}"
        );
        assert_eq!((live, peak), (0, 0));
    }
    let dir = scratch.0.join("d").join(MODEL_FILE);
    std::fs::create_dir_all(&dir).unwrap();
    let err = pinned(&dir, &right(), &b).map(|_| ()).unwrap_err();
    assert!(matches!(err, AdapterError::Unreadable { .. }), "{err:?}");
    nothing_was_charged(&b);
}

#[test]
fn unpinned_load_hf_is_unchanged() {
    let st = SafeTensors::open(&model_path()).unwrap();
    let b = budget();
    let a = load_hf(&spec(), &st, PREFIX, DType::F32, DType::F32, &b).unwrap();
    let again = load_hf(&spec(), &st, PREFIX, DType::F32, DType::F32, &budget()).unwrap();
    assert_eq!(bits(&a), bits(&again));
    assert!(b.live_bytes().unwrap() > 0);
}

/// Split the tiny fixture's `model.safetensors` into a 2-shard HuggingFace
/// checkpoint (`model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`,
/// and `model.safetensors.index.json`) inside `dir`.
fn write_sharded_fixture(dir: &Path) -> PathBuf {
    use ojas_io::{write_safetensors, JsonObj, JsonValue, TensorOut, INDEX_FILE_NAME};

    let st = SafeTensors::open(&model_path()).unwrap();
    let mut names: Vec<String> = st.names().map(str::to_string).collect();
    names.sort();
    let mid = names.len() / 2;
    let shard_names = [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ];
    let mut weight_map = JsonObj::new();
    for (shard_idx, slice) in [&names[..mid], &names[mid..]].iter().enumerate() {
        let mut raw_bufs: Vec<(String, ojas_io::StDtype, Vec<u64>, Vec<u8>)> =
            Vec::with_capacity(slice.len());
        for name in *slice {
            let info = st.info(name).unwrap();
            let bytes = st.read_bytes(name).unwrap();
            raw_bufs.push((name.clone(), info.dtype, info.shape.clone(), bytes));
            weight_map.push(name, shard_names[shard_idx]);
        }
        let outs: Vec<TensorOut<'_>> = raw_bufs
            .iter()
            .map(|(name, dtype, shape, data)| TensorOut {
                name,
                dtype: *dtype,
                shape,
                data,
            })
            .collect();
        write_safetensors(&dir.join(shard_names[shard_idx]), &outs, &[]).unwrap();
    }
    let mut root = JsonObj::new();
    root.push("metadata", JsonObj::new());
    root.push("weight_map", weight_map);
    let index_path = dir.join(INDEX_FILE_NAME);
    std::fs::write(&index_path, JsonValue::from(root).render()).unwrap();
    index_path
}

#[test]
fn sharded_checkpoint_view_loads_places_pins_and_merges_bf16() {
    use ojas_cpu::CpuBackend;
    use ojas_io::CheckpointView;
    use ojas_model::lora::LoraConfig;
    use ojas_model::qwen35::{lora_targets, place_hf, place_hf_pinned, Qwen35Lora, LORA_KINDS};
    use std::sync::Arc;

    let scratch = Scratch::new("sharded-ok");
    let index_path = write_sharded_fixture(&scratch.0);

    let single = SafeTensors::open(&model_path()).unwrap();
    let view = CheckpointView::open(&index_path).unwrap();

    // Unpinned load_hf over CheckpointView matches single-file SafeTensors bit-for-bit.
    let want = load_hf(&spec(), &single, PREFIX, DType::F32, DType::F32, &budget()).unwrap();
    let got = load_hf(&spec(), &view, PREFIX, DType::F32, DType::F32, &budget()).unwrap();
    assert_eq!(bits(&got), bits(&want));

    // Pinned load_hf_pinned and place_hf_pinned over sharded BaseIdentity::from_path.
    let pin = BaseIdentity::from_path(&index_path, None).unwrap();
    assert_eq!(pin.shards.len(), 2);
    let got_pinned = load_hf_pinned(
        &spec(),
        &index_path,
        &pin,
        PREFIX,
        DType::F32,
        DType::F32,
        &budget(),
    )
    .unwrap();
    assert_eq!(bits(&got_pinned), bits(&want));

    let cpu = CpuBackend::new(budget());
    let single_arc = Arc::new(SafeTensors::open(&model_path()).unwrap());
    let placed_single =
        place_hf(&cpu, &spec(), &single_arc, PREFIX, DType::F32, DType::F32).unwrap();
    let placed_sharded = place_hf_pinned(
        &cpu,
        &spec(),
        &index_path,
        &pin,
        PREFIX,
        DType::F32,
        DType::F32,
    )
    .unwrap();
    assert_eq!(bits(&placed_sharded), bits(&placed_single));

    // lora_targets and Qwen35Lora::merge_bf16 over CheckpointView match single-file.
    let targets_single = lora_targets(&spec(), &single, PREFIX, &LORA_KINDS).unwrap();
    let targets_sharded = lora_targets(&spec(), &view, PREFIX, &LORA_KINDS).unwrap();
    assert_eq!(targets_single, targets_sharded);

    let lora_cfg = LoraConfig::new(4, 8.0, 0.0).unwrap();
    let adapters = Qwen35Lora::init(&spec(), &targets_sharded, &lora_cfg, 7, &budget()).unwrap();
    let mut merged_single: Vec<(String, Vec<u16>)> = Vec::new();
    adapters
        .merge_bf16(
            &spec(),
            &targets_single,
            &lora_cfg,
            &single,
            &cpu,
            &mut |name, t| {
                merged_single.push((name.to_string(), t.bf16_slice()?.to_vec()));
                Ok(())
            },
        )
        .unwrap();
    let mut merged_sharded: Vec<(String, Vec<u16>)> = Vec::new();
    adapters
        .merge_bf16(
            &spec(),
            &targets_sharded,
            &lora_cfg,
            &view,
            &cpu,
            &mut |name, t| {
                merged_sharded.push((name.to_string(), t.bf16_slice()?.to_vec()));
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(merged_sharded, merged_single);
}

#[test]
fn sharded_pin_refuses_tampered_shard_or_index_with_nothing_charged() {
    let scratch = Scratch::new("sharded-tamper");
    let index_path = write_sharded_fixture(&scratch.0);
    let pin = BaseIdentity::from_path(&index_path, None).unwrap();

    // Missing shard from expected pin is refused before any tensor allocation.
    let mut fewer = pin.clone();
    fewer.shards.pop();
    let b = budget();
    let err = pinned(&index_path, &fewer, &b).map(|_| ()).unwrap_err();
    assert!(
        matches!(err, AdapterError::BaseFileMismatch { .. }),
        "{err:?}"
    );
    nothing_was_charged(&b);

    // Tampered shard bytes are refused before any tensor allocation.
    let shard2_path = scratch.0.join("model-00002-of-00002.safetensors");
    let orig_shard2 = std::fs::read(&shard2_path).unwrap();
    let mut tampered = orig_shard2.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0xff;
    std::fs::write(&shard2_path, &tampered).unwrap();
    let b = budget();
    let err = pinned(&index_path, &pin, &b).map(|_| ()).unwrap_err();
    assert!(matches!(err, AdapterError::BaseMismatch { .. }), "{err:?}");
    nothing_was_charged(&b);
    std::fs::write(&shard2_path, &orig_shard2).unwrap();

    // Tampered index bytes are refused before any tensor allocation.
    let mut idx_bytes = std::fs::read(&index_path).unwrap();
    idx_bytes.push(b'\n');
    std::fs::write(&index_path, &idx_bytes).unwrap();
    let b = budget();
    let err = pinned(&index_path, &pin, &b).map(|_| ()).unwrap_err();
    assert!(matches!(err, AdapterError::BaseMismatch { .. }), "{err:?}");
    nothing_was_charged(&b);
}

/// The single-file readers (`verify_base_file`, and the hashed and resident loads over it) refuse
/// a sharded identity before any byte is read, rather than hashing the file they are given as if
/// it were the identity's index.
#[test]
fn a_single_file_read_of_a_sharded_identity_is_refused() {
    use ojas_model::qwen35::adapters::{verify_base_file, ShardDigest};
    let mut id = identity(
        "model.safetensors.index.json",
        file_sha256_hex(&model_path()).unwrap(),
    );
    id.shards = vec![ShardDigest {
        file_name: "model-00001-of-00001.safetensors".to_string(),
        sha256: "0".repeat(64),
    }];
    let err = verify_base_file(&model_path(), &id).unwrap_err();
    assert!(matches!(err, AdapterError::ShardedBase { .. }), "{err:?}");
}
