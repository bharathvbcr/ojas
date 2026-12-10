//! `place_hf`: the Qwen3.5 base decoded straight onto a backend with
//! `ojas_core::upload_from`, with no host tower
//! (the lend-host design plan (kept outside this repository), Phase 4).
//!
//! - Every tensor is `load_hf`'s bit for bit, in every storage pairing, on the
//!   CPU and, on a Mac with a GPU, on Metal.
//! - On the CPU the source writes each host tensor itself: the budget's peak
//!   is the tower, charged once.
//! - On Metal every tensor takes the `sourced` route, exactly the tower's
//!   bytes, and none is copied from a host tensor.

mod qwen35_common;

use std::sync::Arc;

use ojas_core::{Budget, DType, HostSlice, Tensor};
use ojas_cpu::CpuBackend;
use ojas_model::qwen35::{load_hf, place_hf, Qwen35Params};
use qwen35_common::lora::base_file;
use qwen35_common::*;

/// `(linears, table)` storage pairings `load_hf` accepts.
const STORAGES: [(DType, DType); 3] = [
    (DType::F32, DType::F32),
    (DType::Bf16, DType::Bf16),
    (DType::F32, DType::Bf16),
];

/// A host tensor's dtype, shape and raw bits.
fn bits(t: &Tensor) -> (DType, Vec<usize>, Vec<u32>) {
    let bits = match t.host_slice().unwrap() {
        HostSlice::F32(v) => v.iter().map(|x| x.to_bits()).collect(),
        HostSlice::U32(v) => v.to_vec(),
        HostSlice::Bf16(v) | HostSlice::F16(v) => v.iter().map(|&h| u32::from(h)).collect(),
    };
    (t.dtype(), t.shape().to_vec(), bits)
}

fn reference(linears: DType, table: DType) -> (Qwen35Params<Tensor>, u64) {
    let budget = Budget::new(1 << 30);
    let host = load_hf(&spec(), &base_file(), PREFIX, linears, table, &budget).unwrap();
    let bytes = budget.live_bytes().unwrap();
    (host, bytes)
}

fn assert_same(
    what: &str,
    got: &Qwen35Params<Tensor>,
    want: &Qwen35Params<Tensor>,
    host: impl Fn(&Tensor) -> Tensor,
) {
    let (got, want) = (got.values(), want.values());
    assert_eq!(got.len(), want.len(), "{what}: tensor count");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(bits(&host(g)), bits(w), "{what}: tensor {i}");
    }
}

#[test]
fn on_the_cpu_each_tensor_is_load_hfs_bit_for_bit_written_in_place() {
    for (linears, table) in STORAGES {
        let what = format!("linears {linears:?}, table {table:?}");
        let (want, tower) = reference(linears, table);
        let budget = Budget::new(1 << 30);
        let cpu = CpuBackend::new(budget.clone());
        let got = place_hf(
            &cpu,
            &spec(),
            &Arc::new(base_file()),
            PREFIX,
            linears,
            table,
        )
        .unwrap();
        assert_same(&what, &got, &want, |t| t.clone());
        assert_eq!(budget.live_bytes().unwrap(), tower, "{what}");
        assert_eq!(
            budget.peak_bytes(),
            tower,
            "{what}: each tensor charged once, nothing staged beside it"
        );
    }
}

/// The peak check above holds on the staging route too (the CPU's `upload` of a host tensor is
/// the tensor itself), so this pins the route `place_hf` takes on the CPU: the source writes the
/// new tensor's own storage.
#[test]
fn the_cpu_takes_the_direct_route() {
    struct Ones;
    impl ojas_core::HostSource for Ones {
        fn write(
            &mut self,
            sink: &mut ojas_core::HostSink<'_>,
        ) -> Result<(), ojas_core::OjasError> {
            match sink {
                ojas_core::HostSink::F32(s) => s.extend(std::iter::repeat_n(1.0f32, 4)),
                ojas_core::HostSink::Bf16(s) | ojas_core::HostSink::F16(s) => {
                    s.extend(std::iter::repeat_n(0x3f80u16, 4))
                }
            }
            Ok(())
        }
    }
    let cpu = CpuBackend::new(Budget::new(1 << 20));
    for dtype in [DType::F32, DType::Bf16] {
        let (_, route) = ojas_core::upload_from(&cpu, &[4], dtype, Ones).unwrap();
        assert_eq!(route, ojas_core::SourceRoute::Direct, "{dtype:?}");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn on_metal_each_tensor_is_sourced_into_its_buffer_bit_for_bit() {
    use ojas_core::BackendCore;
    let Some(m) = ojas_test_support::skip::open_or_skip(
        ojas_test_support::skip::Gpu::Metal,
        "Metal device",
        ojas_metal::MetalBackend::new(Budget::new(4 << 30)),
    ) else {
        return;
    };
    for (linears, table) in STORAGES {
        let what = format!("linears {linears:?}, table {table:?}");
        let (want, tower) = reference(linears, table);
        let before = m.upload_counts();
        let got = place_hf(&m, &spec(), &Arc::new(base_file()), PREFIX, linears, table).unwrap();
        let since = m.upload_counts().since(&before);
        let n = want.values().len() as u64;
        assert_eq!(since.sourced, (n, tower), "{what}: every tensor sourced");
        assert_eq!(
            since.copied(),
            (0, 0),
            "{what}: nothing copied from a host tensor"
        );
        assert!(
            got.values().iter().all(|t| t.device().is_some()),
            "{what}: every tensor is on the device"
        );
        assert_same(&what, &got, &want, |t| m.download(t).unwrap());
    }
}

#[test]
fn place_hf_pinned_mmap_and_file_modes_are_bit_identical() {
    use ojas_model::qwen35::adapters::BaseIdentity;
    use ojas_model::qwen35::{place_hf_pinned, place_hf_pinned_with_mode, BaseReadMode};

    let path = dir().join("model.safetensors");
    let sha = ojas_io::sha256::file_sha256_hex(&path).unwrap();
    let id = BaseIdentity {
        file_name: "model.safetensors".to_string(),
        sha256: sha,
        quantizer: None,
    };

    for (linears, table) in STORAGES {
        let what = format!("pinned linears {linears:?}, table {table:?}");
        let (want, tower) = reference(linears, table);

        let budget_mmap = Budget::new(1 << 30);
        let cpu_mmap = CpuBackend::new(budget_mmap.clone());
        let got_mmap =
            place_hf_pinned(&cpu_mmap, &spec(), &path, &id, PREFIX, linears, table).unwrap();
        assert_same(&format!("{what} (mmap)"), &got_mmap, &want, |t| t.clone());
        assert_eq!(budget_mmap.peak_bytes(), tower, "{what} (mmap peak)");

        let budget_file = Budget::new(1 << 30);
        let cpu_file = CpuBackend::new(budget_file.clone());
        let got_file = place_hf_pinned_with_mode(
            &cpu_file,
            &spec(),
            &path,
            &id,
            PREFIX,
            linears,
            table,
            BaseReadMode::File,
        )
        .unwrap();
        assert_same(&format!("{what} (file)"), &got_file, &want, |t| t.clone());
        assert_eq!(budget_file.peak_bytes(), tower, "{what} (file peak)");
    }
}

#[cfg(unix)]
#[test]
fn place_hf_pinned_mmap_refuses_non_mappable_file_without_fallback() {
    use ojas_model::qwen35::adapters::{AdapterError, BaseIdentity};
    use ojas_model::qwen35::{place_hf_pinned_with_mode, BaseReadMode};

    // `/dev/null` is a character device (non-regular, non-mappable).
    let dev_null = std::path::Path::new("/dev/null");
    let id = BaseIdentity {
        file_name: "null".to_string(),
        sha256: ojas_io::sha256::sha256_hex(b""),
        quantizer: None,
    };
    let cpu = CpuBackend::new(Budget::new(1 << 20));
    let err = place_hf_pinned_with_mode(
        &cpu,
        &spec(),
        dev_null,
        &id,
        PREFIX,
        DType::F32,
        DType::F32,
        BaseReadMode::Mmap,
    )
    .unwrap_err();
    assert!(matches!(err, AdapterError::Unreadable { .. }), "{err:?}");
}
