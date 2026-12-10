//! Single-pass fused SHA-256 verification and streaming tensor upload
//! (`place_hf_pinned_streaming` and `place_hf_pinned_streaming_with_stats`).
//!
//! Verifies:
//! 1. Single-pass sequential I/O counters (`bytes_read == file_len`, multi-MiB chunks).
//! 2. Bit-for-bit weight parity with `place_hf_pinned` across dense tensors,
//!    `in_proj_qkv` row splits, `conv1d` channel splits, and interleaved
//!    `q_proj` query/gate splits, in both F32 and Bf16 storage, even when
//!    tensors are stored in non-canonical file order alongside unused vision
//!    and MTP tensors.
//! 3. Single-byte flip at the very end of the file (including inside a trailing
//!    unused tensor) returns `AdapterError::BaseMismatch` and restores live
//!    `Budget` usage to its exact pre-call value.
//! 4. A chunk-flushing backend (`fill_f32_chunked` / `fill_half_chunked`, as
//!    `CudaBackend::upload_from` uses) keeps peak `Budget` at the resident
//!    tower size with zero full-tensor host staging.

mod qwen35_common;

use std::path::PathBuf;

use ojas_core::{
    fill_f32_chunked, fill_half_chunked, forward_backend_methods, BackendCore, BackendFloat,
    BackendInt, BackendModule, Budget, ChunkFlusher, DType, HostSource, Numerics, OjasError,
    SourceRoute, Sourced, Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_io::sha256::file_sha256_hex;
use ojas_io::{encode_safetensors, SafeTensors, StDtype, TensorOut};
use ojas_model::qwen35::adapters::{AdapterError, BaseIdentity};
use ojas_model::qwen35::{
    place_hf_pinned, place_hf_pinned_streaming, place_hf_pinned_streaming_with_stats, Qwen35Params,
};
use qwen35_common::*;

const MODEL_FILE: &str = "model.safetensors";

fn model_path() -> PathBuf {
    dir().join(MODEL_FILE)
}

fn identity(file_name: &str, sha256: String) -> BaseIdentity {
    BaseIdentity {
        file_name: file_name.to_string(),
        sha256,
        quantizer: None,
    }
}

fn tensor_bits(p: &Qwen35Params<Tensor>) -> Vec<(DType, Vec<usize>, Vec<u32>)> {
    p.values()
        .into_iter()
        .map(|t| {
            let bits = match t.dtype() {
                DType::F32 => t
                    .to_f32_vec()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect(),
                DType::Bf16 => t
                    .bf16_slice()
                    .unwrap()
                    .iter()
                    .map(|&b| u32::from(b))
                    .collect(),
                other => panic!("unexpected dtype {other:?}"),
            };
            (t.dtype(), t.shape().to_vec(), bits)
        })
        .collect()
}

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let p =
            std::env::temp_dir().join(format!("ojas-stream-pinned-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Simulates a discrete-memory backend (`CudaBackend`) that implements
/// `upload_from` via a bounded double-buffered chunk flusher and charges ONLY
/// the device tensor bytes to `Budget` (zero full-tensor host staging).
struct ChunkedDirectBackend {
    inner: CpuBackend,
    slot_elems: usize,
}

macro_rules! all_but_upload_from {
    (upload_from, { $($item:tt)* }) => {};
    ($name:ident, { $($item:tt)* }) => { $($item)* };
}

struct VecDoubleFlusher<T> {
    slots: [Vec<T>; 2],
    active: usize,
    dst: Vec<T>,
}

impl<T: Copy + Default> VecDoubleFlusher<T> {
    fn new(slot_elems: usize, cap: usize) -> Self {
        Self {
            slots: [
                vec![T::default(); slot_elems],
                vec![T::default(); slot_elems],
            ],
            active: 0,
            dst: Vec::with_capacity(cap),
        }
    }
}

impl<T: Copy> ChunkFlusher<T> for VecDoubleFlusher<T> {
    fn buf_mut(&mut self) -> &mut [T] {
        &mut self.slots[self.active]
    }

    fn flush(&mut self, len: usize) -> Result<(), OjasError> {
        self.dst.extend_from_slice(&self.slots[self.active][..len]);
        self.active ^= 1;
        Ok(())
    }
}

impl BackendCore for ChunkedDirectBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_upload_from, core }
    );

    fn upload_from(
        &self,
        shape: &[usize],
        dtype: DType,
        mut source: Box<dyn HostSource>,
    ) -> Result<Sourced, OjasError> {
        let n = ojas_core::source_dims(shape, dtype)?;
        let tensor = match dtype {
            DType::F32 => {
                let mut flusher = VecDoubleFlusher::<f32>::new(self.slot_elems, n);
                fill_f32_chunked(&mut *source, n, &mut flusher)?;
                Tensor::from_f32(&flusher.dst, shape, self.budget())?
            }
            DType::Bf16 => {
                let mut flusher = VecDoubleFlusher::<u16>::new(self.slot_elems, n);
                fill_half_chunked(&mut *source, dtype, n, &mut flusher)?;
                Tensor::from_bf16_bits(&flusher.dst, shape, self.budget())?
            }
            other => {
                return Err(OjasError::Dtype {
                    op: "upload_from",
                    expected: DType::Bf16,
                    got: other,
                })
            }
        };
        Ok(Sourced {
            tensor,
            route: SourceRoute::Direct,
        })
    }
}

impl BackendFloat for ChunkedDirectBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_upload_from, float }
    );
}

impl BackendInt for ChunkedDirectBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_upload_from, int }
    );
}

impl BackendModule for ChunkedDirectBackend {
    ojas_core::with_backend_methods!(
        forward_backend_methods,
        { self, self.inner, none, all_but_upload_from, module }
    );
}

#[test]
fn streaming_matches_two_pass_bit_for_bit_across_dtypes_and_chunk_sizes() {
    let path = model_path();
    let file_len = std::fs::metadata(&path).unwrap().len();
    let expected = identity(MODEL_FILE, file_sha256_hex(&path).unwrap());

    for (linears, table) in [
        (DType::F32, DType::F32),
        (DType::Bf16, DType::Bf16),
        (DType::Bf16, DType::F32),
    ] {
        let ref_backend = CpuBackend::new(budget()).with_numerics(Numerics::Exact);
        let want = place_hf_pinned(
            &ref_backend,
            &spec(),
            &path,
            &expected,
            PREFIX,
            linears,
            table,
        )
        .unwrap();

        // Test both default 8 MiB chunk size and tiny unaligned chunk size (137 bytes)
        // to stress mid-element chunk boundary splits across dense, in_proj_qkv, and q_proj.
        for chunk_bytes in [8 << 20, 137] {
            let b = budget();
            let backend = CpuBackend::new(b.clone()).with_numerics(Numerics::Exact);
            let (got, digest) = place_hf_pinned_streaming_with_stats(
                &backend,
                &spec(),
                &path,
                &expected,
                PREFIX,
                linears,
                table,
                chunk_bytes,
            )
            .unwrap();
            assert_eq!(digest.sha256_hex, expected.sha256);
            assert_eq!(digest.bytes_hashed, file_len);
            assert_eq!(
                digest.stats.bytes_read, file_len,
                "must read the file exactly once"
            );
            assert_eq!(
                tensor_bits(&got),
                tensor_bits(&want),
                "bit mismatch for ({linears:?}, {table:?}) chunk {chunk_bytes}"
            );
        }
    }
}

#[test]
fn streaming_skips_unused_vision_and_mtp_tensors_in_scrambled_order_while_hashing_every_byte() {
    // Re-encode the tiny fixture with:
    // - a leading unused vision tensor,
    // - text-tower tensors in reversed order,
    // - a middle unused vision tensor,
    // - a trailing unused MTP tensor.
    let st = SafeTensors::open(&model_path()).unwrap();
    let mut names: Vec<String> = st.names().map(str::to_string).collect();
    names.reverse();
    let raw_tensors: Vec<(String, StDtype, Vec<u64>, Vec<u8>)> = names
        .iter()
        .map(|n| {
            let (info, bytes) = st.read_raw(n).unwrap();
            (n.clone(), info.dtype, info.shape, bytes)
        })
        .collect();

    let vis_lead = vec![0xA5u8; 4096];
    let vis_mid = vec![0x5Au8; 8192];
    let mtp_tail = vec![0x3Cu8; 6144];
    let mid = raw_tensors.len() / 2;

    let mut outs: Vec<TensorOut<'_>> = Vec::new();
    outs.push(TensorOut {
        name: "model.visual.patch_embed.weight",
        dtype: StDtype::U8,
        shape: &[4096],
        data: &vis_lead,
    });
    for (name, dtype, shape, bytes) in &raw_tensors[..mid] {
        outs.push(TensorOut {
            name,
            dtype: *dtype,
            shape,
            data: bytes,
        });
    }
    outs.push(TensorOut {
        name: "model.visual.merger.weight",
        dtype: StDtype::U8,
        shape: &[8192],
        data: &vis_mid,
    });
    for (name, dtype, shape, bytes) in &raw_tensors[mid..] {
        outs.push(TensorOut {
            name,
            dtype: *dtype,
            shape,
            data: bytes,
        });
    }
    outs.push(TensorOut {
        name: "mtp.layers.0.norm.weight",
        dtype: StDtype::U8,
        shape: &[6144],
        data: &mtp_tail,
    });

    let encoded = encode_safetensors(&outs, &[]).unwrap();
    let scratch = ScratchDir::new("scrambled-unused");
    let file_path = scratch.0.join(MODEL_FILE);
    std::fs::write(&file_path, &encoded).unwrap();
    let real_sha = file_sha256_hex(&file_path).unwrap();
    let expected = identity(MODEL_FILE, real_sha.clone());

    let ref_backend = CpuBackend::new(budget()).with_numerics(Numerics::Exact);
    let want = place_hf_pinned(
        &ref_backend,
        &spec(),
        &file_path,
        &expected,
        PREFIX,
        DType::F32,
        DType::F32,
    )
    .unwrap();

    // 1. Valid pin succeeds, matches bit-for-bit, reads file exactly once.
    let stream_budget = budget();
    let stream_backend = CpuBackend::new(stream_budget.clone()).with_numerics(Numerics::Exact);
    let (got, digest) = place_hf_pinned_streaming_with_stats(
        &stream_backend,
        &spec(),
        &file_path,
        &expected,
        PREFIX,
        DType::F32,
        DType::F32,
        4096,
    )
    .unwrap();
    assert_eq!(digest.bytes_hashed, encoded.len() as u64);
    assert_eq!(digest.stats.bytes_read, encoded.len() as u64);
    assert_eq!(tensor_bits(&got), tensor_bits(&want));

    // 2. Flip a SINGLE byte at the very end of the file (inside the trailing unused MTP tensor).
    //    Loader must return BaseMismatch and restore live Budget usage to its exact pre-call value.
    let mut tampered = encoded.clone();
    *tampered.last_mut().unwrap() ^= 0x01;
    let bad_path = scratch.0.join("tampered").join(MODEL_FILE);
    std::fs::create_dir_all(bad_path.parent().unwrap()).unwrap();
    std::fs::write(&bad_path, &tampered).unwrap();

    let rollback_budget = budget();
    let pre_live = rollback_budget.live_bytes().unwrap();
    // Hold a small pre-existing tensor so we verify restoration to exact non-zero pre-call live bytes.
    let _existing = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], &rollback_budget).unwrap();
    let pre_call_live = rollback_budget.live_bytes().unwrap();
    assert_eq!(pre_call_live, pre_live + 16);

    let rollback_backend = CpuBackend::new(rollback_budget.clone()).with_numerics(Numerics::Exact);
    let err = place_hf_pinned_streaming(
        &rollback_backend,
        &spec(),
        &bad_path,
        &expected,
        PREFIX,
        DType::F32,
        DType::F32,
    )
    .map(|_| ())
    .unwrap_err();
    match err {
        AdapterError::BaseMismatch {
            expected: want_hex,
            found,
        } => {
            assert_eq!(want_hex, real_sha);
            assert_eq!(found, file_sha256_hex(&bad_path).unwrap());
        }
        other => panic!("expected BaseMismatch, got {other:?}"),
    }
    assert_eq!(
        rollback_budget.live_bytes().unwrap(),
        pre_call_live,
        "live budget must return to exact pre-call value after BaseMismatch"
    );
}

#[test]
fn chunked_direct_backend_peak_budget_equals_resident_tower_without_host_staging() {
    let path = model_path();
    let expected = identity(MODEL_FILE, file_sha256_hex(&path).unwrap());

    let b = Budget::new(256 << 20);
    let backend = ChunkedDirectBackend {
        inner: CpuBackend::new(b.clone()).with_numerics(Numerics::Exact),
        slot_elems: 256,
    };

    let got = place_hf_pinned_streaming(
        &backend,
        &spec(),
        &path,
        &expected,
        PREFIX,
        DType::F32,
        DType::F32,
    )
    .unwrap();
    let resident = b.live_bytes().unwrap();
    let peak = b.peak_bytes();
    assert_eq!(
        peak, resident,
        "chunk-flushing direct upload should not stage full tensors on Budget (peak={peak}, resident={resident})"
    );

    // Compare bit-for-bit with reference two-pass load.
    let ref_backend = CpuBackend::new(budget()).with_numerics(Numerics::Exact);
    let want = place_hf_pinned(
        &ref_backend,
        &spec(),
        &path,
        &expected,
        PREFIX,
        DType::F32,
        DType::F32,
    )
    .unwrap();
    assert_eq!(tensor_bits(&got), tensor_bits(&want));
}
