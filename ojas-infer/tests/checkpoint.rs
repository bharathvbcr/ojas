//! Checkpoint loading for `CpuGpt::from_checkpoint` and
//! `DeviceDecoder::from_checkpoint` across F32, BF16, and F16 nanolab GPT
//! safetensors files without `ojas.spec` metadata, plus budget refusal.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ojas_core::{Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_infer::{argmax_token, CpuGpt, DeviceDecoder, GptConfig, KvCache, SplitMix64};
use ojas_io::{
    bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, write_safetensors, StDtype, TensorOut,
};
use ojas_model::{param_table, Init, ModelParams};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("ojas-infer-ckpt-{}-{tag}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_spec() -> GptConfig {
    GptConfig {
        vocab: 64,
        n_embd: 32,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        head_dim: 8,
        hidden: 48,
        max_seq: 32,
        rope_base: 10000.0,
        rms_eps: 1e-6,
        tie_embeddings: true,
        window: None,
    }
}

fn write_gpt_checkpoint(
    path: &std::path::Path,
    spec: &GptConfig,
    dtype: StDtype,
    seed: u64,
    budget: &Budget,
) -> ModelParams<Tensor> {
    let mut r = SplitMix64::new(seed);
    let table = param_table(spec).unwrap();
    let mut raw: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(table.len());
    let mut widened_tensors: Vec<Tensor> = Vec::with_capacity(table.len());
    for info in &table {
        let n = info.numel();
        let vals: Vec<f32> = match (info.init, info.shape.as_slice()) {
            (Init::Ones, _) => (0..n).map(|_| (0.75 + 0.5 * r.next_f64()) as f32).collect(),
            (_, &[_, fan_in]) => {
                let a = (3.0 / fan_in as f64).sqrt();
                (0..n)
                    .map(|_| ((r.next_f64() * 2.0 - 1.0) * a) as f32)
                    .collect()
            }
            _ => (0..n).map(|_| (r.next_f64() - 0.5) as f32).collect(),
        };
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        let mut widened = Vec::with_capacity(vals.len());
        for &v in &vals {
            match dtype {
                StDtype::F32 => {
                    bytes.extend_from_slice(&v.to_le_bytes());
                    widened.push(v);
                }
                StDtype::BF16 => {
                    let u = f32_to_bf16(v);
                    bytes.extend_from_slice(&u.to_le_bytes());
                    widened.push(bf16_to_f32(u));
                }
                StDtype::F16 => {
                    let u = f32_to_f16(v);
                    bytes.extend_from_slice(&u.to_le_bytes());
                    widened.push(f16_to_f32(u));
                }
                _ => unreachable!(),
            }
        }
        let shape = info.shape.iter().map(|&d| d as u64).collect();
        raw.push((info.name.clone(), shape, bytes));
        widened_tensors.push(Tensor::from_f32(&widened, &info.shape, budget).unwrap());
    }
    let outs: Vec<TensorOut<'_>> = raw
        .iter()
        .map(|(name, shape, data)| TensorOut {
            name,
            dtype,
            shape,
            data,
        })
        .collect();
    // Intentionally omit `ojas.spec` metadata to exercise caller-supplied spec loading.
    write_safetensors(path, &outs, &[]).unwrap();
    ModelParams::from_flat(spec, widened_tensors).unwrap()
}

#[test]
fn cpu_gpt_and_device_decoder_load_f32_bf16_f16_checkpoints_and_match_in_memory() {
    let dir = TmpDir::new("dtypes");
    let spec = test_spec();
    let prompt = [3u32, 17, 5, 42, 11];

    for (idx, dtype) in [StDtype::F32, StDtype::BF16, StDtype::F16]
        .into_iter()
        .enumerate()
    {
        let path = dir.0.join(format!("model-{idx}.safetensors"));
        let ref_budget = Budget::new(1 << 26);
        let expected_params =
            write_gpt_checkpoint(&path, &spec, dtype, 100 + idx as u64, &ref_budget);

        // Reference CpuGpt from in-memory widened params.
        let ref_gpt = CpuGpt::new(&spec, &expected_params)
            .unwrap()
            .with_numerics(Numerics::Exact);
        let mut ref_cache = KvCache::for_model(&ref_gpt, spec.max_seq, &ref_budget).unwrap();
        let mut ref_logits = Vec::new();
        for &tok in &prompt {
            ref_logits = ref_gpt.forward_token(tok, &mut ref_cache).unwrap();
        }
        let ref_next = argmax_token(&ref_logits).unwrap();

        // CpuGpt::from_checkpoint matches bit-for-bit.
        let cpu_budget = Budget::new(1 << 26);
        let loaded_gpt = CpuGpt::from_checkpoint(&path, &spec, &cpu_budget)
            .unwrap()
            .with_numerics(Numerics::Exact);
        let mut loaded_cache = KvCache::for_model(&loaded_gpt, spec.max_seq, &cpu_budget).unwrap();
        let mut loaded_logits = Vec::new();
        for &tok in &prompt {
            loaded_logits = loaded_gpt.forward_token(tok, &mut loaded_cache).unwrap();
        }
        assert_eq!(
            loaded_logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            ref_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "CpuGpt::from_checkpoint mismatch for {dtype:?}"
        );
        assert_eq!(argmax_token(&loaded_logits).unwrap(), ref_next);

        // DeviceDecoder::from_checkpoint (on CpuBackend Exact) matches bit-for-bit.
        let dev_backend = CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact);
        let mut decoder =
            DeviceDecoder::from_checkpoint(dev_backend, &path, &spec, spec.max_seq).unwrap();
        let dev_logits = decoder.forward(&prompt).unwrap();
        assert_eq!(
            dev_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "DeviceDecoder::from_checkpoint mismatch for {dtype:?}"
        );
        assert_eq!(argmax_token(&dev_logits).unwrap(), ref_next);
    }
}

#[test]
fn from_checkpoint_enforces_budget_before_allocating() {
    let dir = TmpDir::new("budget");
    let spec = test_spec();
    let path = dir.0.join("model.safetensors");
    let ref_budget = Budget::new(1 << 26);
    let _ = write_gpt_checkpoint(&path, &spec, StDtype::BF16, 7, &ref_budget);

    let tiny = Budget::new(64);
    let err = CpuGpt::from_checkpoint(&path, &spec, &tiny).err().unwrap();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }), "{err:?}");
    assert_eq!(tiny.peak_bytes(), 0);

    let tiny_dev = Budget::new(64);
    let dev_backend = CpuBackend::new(tiny_dev.clone());
    let err = DeviceDecoder::from_checkpoint(dev_backend, &path, &spec, spec.max_seq)
        .err()
        .unwrap();
    assert!(matches!(err, OjasError::CapacityExceeded { .. }), "{err:?}");
    assert_eq!(tiny_dev.peak_bytes(), 0);
}
