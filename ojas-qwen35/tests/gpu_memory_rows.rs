//! Peak device bytes of one Qwen3.5 training step on Metal, one arm per
//! process, for `bench/results/`. `#[ignore]` and named `gpu_*`: run it alone,
//! under the machine's heavy-job lock, one process per arm so each peak is
//! that arm's alone (the device figures are process-wide).
//!
//! ```text
//! QWEN35_MEM_ARM=tape-bf16 QWEN35_MEM_TOKENS=2048 \
//! cargo test -p ojas-qwen35 --release --test gpu_memory_rows \
//!     -- --ignored --test-threads=1 --nocapture gpu_memory_row
//! ```
//!
//! Arms (`QWEN35_MEM_ARM`):
//! - `tape-f32` / `tape-bf16`: ojas's Tape on `MetalBackend`, linear weights
//!   loaded `F32` or `Bf16` (`load_hf`) and the tied table `F32`, every layer
//!   a checkpointed segment, one forward and backward. `tape-bf16-table`:
//!   `tape-bf16` with the tied table `Bf16` too, read in place by the gather
//!   and the fused head. Every parameter takes a gradient (no leaf is
//!   frozen): this is a full-gradient step, not the LoRA step, so its peak
//!   over-counts a LoRA step's by the weight gradients.
//!
//! - `tape-lora`: the LoRA step of the fine-tune track, composed from the
//!   merged primitives: the base bound frozen (`bind_frozen`, bf16 linears
//!   and a bf16 table), rank 16 / alpha 16 adapters (f32, `A` random and `B`
//!   zero) on the ten `LoraKind` linears of every layer, `forward_loss_lora`
//!   (the fused tied head over every position), `backward`, and one
//!   `ojas_core::BackendOptim::adamw_step` per adapter tensor with both moments resident.
//!   `QWEN35_MEM_CKPT` is `on` (every layer a checkpointed segment, the
//!   default) or `off`. One warmup step, then three timed steps: the row
//!   carries the first step's wall, every step's wall, tokens/s as the mean
//!   of the three, and the device peak since the weights were resident. The
//!   device is opened under a 28 GiB budget, below memguard's 32 GiB, so a
//!   misfit is a typed refusal row. Host `phys_footprint` is recorded beside
//!   the device figures. `gpu_lora_step_trains_only_the_adapters` is the
//!   tiny-fixture check that this step moves the adapters and nothing else.
//!
//! - `tape-lora-checked`: `tape-lora` with the base declared frozen to the
//!   device once at load (`MetalBackend::freeze_checked`), so no matmul,
//!   gather or fused head rescans a weight; the row adds `freeze_ms`, the one
//!   scan's cost. `tape-lora-fulldw`: `tape-lora` with every base linear
//!   weight a trainable leaf (the table and norms stay frozen), the step the
//!   frozen-weight dW skip replaces. `QWEN35_MEM_PHASES=on` makes any
//!   `tape-lora*` arm wait for its forward before the backward starts and
//!   adds `min_forward_ms` and `min_backward_ms`, so the dW skip's share of
//!   the backward is measured; without it the step is the plain one. Each
//!   arm is a process: interleave the arms across processes and take the
//!   minimum `min_step_ms` per arm (ft-2bbced18's A/B).
//!
//! - `tape-lora-q8` and `tape-lora-fq8` (card ft-5f743c19, qv2 W3; rows are **bench** rows
//!   under Lappi's D3 gate: synthetic tokens, random-`A` zero-`B` adapters, no checkpoint, no
//!   ledger row, no family id): `tape-lora` over a base whose ten adapted linears (13 fields
//!   x 24 layers, 192 parts at 2B) are quantised **in this process** from the bf16 snapshot
//!   (`quantize_affine`, MLX-exact q8 group 64, one weight at a time). `tape-lora-q8` keeps them
//!   packed on the device (`FrozenWeight::Quant`, `bind_frozen_base`, every linear dequantises
//!   to a transient per use); `tape-lora-fq8` is the like-for-like dense arm, each weight
//!   `dequantize_affine_bf16` of the same quantisation held dense in bf16, so the two arms'
//!   losses are bit-equal (`first_step_loss_bits`) when the packed path ran. Both rows add
//!   `base_form`, `packed_parts`, `packed_bytes`, `largest_dequantised_bytes` and
//!   `expected_dequants_per_step`; `QWEN35_MEM_DEQUANT_LOOP=on` on `tape-lora-q8` adds the
//!   share rule's secondary measure, the `expected_dequants_per_step` dequantisations run back to
//!   back with one sync (`dequant_loop_ms` per repetition, `dequant_loop_min_ms`). Every
//!   `tape-lora*` row also carries, for the warmup and each timed step, the device `WaitCounts`
//!   delta (`waits_*`, with `fault_ring_*` alone: the settles the dequantisation fault-word ring
//!   forced, W2 ruling F2) and the dispatch delta (`dispatches_*`).
//!
//! - `tape-provider`: the fine-tune loop's step through `TapeStepProvider`
//!   (`ojas-model/src/qwen35/step_provider.rs`) on `MetalBackend` under the same
//!   28 GiB budget: the base loaded pinned to its sha256 (bf16 linears and
//!   table), rank 16 / alpha 16 adapters on the ten `LoraKind` linears,
//!   `DeviceHooks { freeze: freeze_checked, rebind: with_budget }`, a passing
//!   `preflight`, then one warmup step and three timed steps of
//!   `accumulate` (one sequence at the widest bucket, every position a scored
//!   row at scale 1/rows, so the loss is the mean cross-entropy) plus
//!   `adamw_step`. `QWEN35_MEM_CKPT` is `on` (default) or `off`; run each in
//!   its own process, since the device peaks are process-wide. The row has
//!   `tape-lora`'s step fields (`first_step_ms`, `first_step_peak_bytes`,
//!   `step1_ms`..`step3_ms`, `mean_step_ms`, `min_step_ms`, `tokens_per_s` as
//!   the mean of the three after the warmup, `step_peak_bytes` the exact
//!   device peak since the pre-flight, `end_allocated_bytes`, the host
//!   `phys_footprint` figures) and adds `open_ms` (pinned load, freeze and
//!   upload) and the pre-flight's `preflight_ms` and `preflight_peak_bytes`. The
//!   pre-flight's calibration is nominal (resident bytes plus 1 GiB per half
//!   width), so its gate is the real dry run under the 28 GiB cap, not the
//!   estimate (`preflight_estimate_nominal_bytes`). Each step's two phases
//!   are synced before their clocks stop. The host-device crossings of the
//!   open and of the warmup step are `open_*` and `first_step_*`:
//!   `upload_copied_bytes` (uploads copied into device buffers),
//!   `upload_adopted_bytes` (taken over without a copy), `upload_sourced_bytes`
//!   (written once by a source into the new buffer, `ojas_core::upload_from`:
//!   the base at open), `id_snapshot_bytes`
//!   (host copies of `U32` upload values), `readbacks` and `readback_bytes`
//!   (`Budget::device_readbacks`). Each timed step also records its kernel
//!   dispatch count (`dispatches_step1`..`dispatches_step3`,
//!   `MetalBackend::dispatches`).
//!
//! - `tape-provider-clip`: `tape-provider`'s open, pre-flight and warmup, then
//!   10 rounds of one step at `grad_scale` 0.5 and one at 1, alternating which
//!   goes first (task ft-a306b417). `adamw_step` runs a separate `scale_grad`
//!   pass over every adapter gradient when `grad_scale` is not 1, so the AdamW
//!   walls of the two arms differ by that pass. The row carries every step's
//!   accumulate and AdamW walls and loss per arm, and `trainable_values`, the
//!   adapter gradient count the pass reads and writes.
//!
//! Every position is scored (the causal loss as letter rows), micro-batch 1.
//! The snapshot is `QWEN35_MEM_SNAPSHOT`, or the one snapshot of
//! `Qwen/Qwen3.5-2B-Base` in the Hugging Face cache. The row is one line
//! starting `ROW ` (JSON). A refusal at any phase is a row too, naming the
//! phase and the error, and the test then fails.

#![cfg(target_os = "macos")]

mod common;

use std::time::Instant;

use ojas_core::{
    dequantize_affine_bf16, quantize_affine, AdamWConfig, AffineSpec, OjasError, PlacedAffine,
};
use ojas_model::lora::{Entropy, LoraConfig, LoraSite};
use ojas_model::qwen35::{
    bind_frozen, bind_frozen_base, forward_loss_lora_base, lora_targets, FrozenWeight, LoraForward,
    MixerLora, MixerParams, Qwen35Lora, Qwen35Params, Qwen35Spec, LORA_KINDS,
};

use ojas_autograd::{Grad, Tape, Var};
use ojas_core::{BackendCore, BackendModule, BackendOptim, Budget, DType, Tensor};
use ojas_io::sha256::open_sha256_hex;
use ojas_io::SafeTensors;
use ojas_metal::{MetalBackend, UploadCounts, WaitCounts};
use ojas_model::preflight::{Calibration, Point};
use ojas_model::qwen35::adapters::BaseIdentity;
use ojas_model::qwen35::{
    bind, forward_loss, load_hf, DeviceHooks, LoraInit, OpenConfig, Qwen35Tables, TapeStepProvider,
};
use ojas_model::{ActivationCheckpoint, DEFAULT_CE_CHUNK};
use ojas_qwen35::Snapshot;
use ojas_train::lappi::step as lstep;
use ojas_train::lappi::step::StepProvider as _;

use common::{footprint_or_refuse, refused, single_weights_file, snapshot_dir, Row};

const GIB: u64 = 1 << 30;

/// `n` deterministic ids below `min(150000, vocab)` (ordinary text tokens),
/// skipping the vision special tokens the config declares. The real 0.8B and
/// 2B vocabularies exceed 150000, so their ids are the same as before the
/// bound; the tiny fixture's 8320-token vocabulary needs it.
fn ids(n: usize, vocab: u32, reserved: &[u32]) -> Vec<u32> {
    let bound = u64::from(vocab.min(150_000));
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let id = (s % bound) as u32;
        if !reserved.contains(&id) {
            out.push(id);
        }
    }
    out
}

#[test]
#[ignore = "peak-memory row, one arm per process (QWEN35_MEM_ARM); opens a Metal runtime, run alone under the heavy-job lock"]
fn gpu_memory_row() {
    let arm = std::env::var("QWEN35_MEM_ARM").expect("QWEN35_MEM_ARM");
    let tokens: usize = std::env::var("QWEN35_MEM_TOKENS")
        .expect("QWEN35_MEM_TOKENS")
        .parse()
        .expect("QWEN35_MEM_TOKENS");
    let dir = snapshot_dir("QWEN35_MEM_SNAPSHOT");
    let snap = Snapshot::from_dir(&dir).unwrap();
    let cfg = snap.config.clone();
    let reserved: Vec<u32> = cfg.reserved_token_ids.iter().map(|(_, id)| *id).collect();
    let ids = ids(tokens, cfg.vocab, &reserved);
    let mut row = Row::new();
    row.text("arm", &arm);
    row.text("snapshot", &dir.display().to_string());
    row.num("tokens", tokens as u64);
    let started = Instant::now();
    let mut row = match arm.as_str() {
        "tape-f32" => tape(&snap, &ids, DType::F32, DType::F32, row),
        "tape-bf16" => tape(&snap, &ids, DType::Bf16, DType::F32, row),
        "tape-bf16-table" => tape(&snap, &ids, DType::Bf16, DType::Bf16, row),
        "tape-lora" => tape_lora(&snap, &ids, row, StepVariant::default()),
        "tape-lora-checked" => tape_lora(
            &snap,
            &ids,
            row,
            StepVariant {
                freeze_checked: true,
                ..StepVariant::default()
            },
        ),
        "tape-lora-q8" => tape_lora(
            &snap,
            &ids,
            row,
            StepVariant {
                form: BaseForm::Q8Resident,
                freeze_checked: true,
                ..StepVariant::default()
            },
        ),
        "tape-lora-fq8" => tape_lora(
            &snap,
            &ids,
            row,
            StepVariant {
                form: BaseForm::Q8Dense,
                freeze_checked: true,
                ..StepVariant::default()
            },
        ),
        "tape-lora-fulldw" => tape_lora(
            &snap,
            &ids,
            row,
            StepVariant {
                full_dw: true,
                ..StepVariant::default()
            },
        ),
        "tape-provider" => tape_provider(&snap, &ids, row, false),
        "tape-provider-clip" => tape_provider(&snap, &ids, row, true),
        other => panic!("unknown QWEN35_MEM_ARM {other}"),
    };
    row.num("wall_ms", started.elapsed().as_millis() as u64);
    row.text("status", "ok");
    row.print();
}

fn tape(snap: &Snapshot, ids: &[u32], linears: DType, table: DType, mut r: Row) -> Row {
    let cfg = snap.config.clone();
    let spec = cfg.tape_spec();
    let n = ids.len() - 1;
    let m = match MetalBackend::new(Budget::new(56 * GIB)) {
        Ok(m) => m,
        Err(e) => refused(r, "MetalBackend::new", e),
    };
    let host_budget = Budget::new(24 * GIB);
    let device = {
        let file = SafeTensors::open(&single_weights_file(&snap.weights_path)).unwrap();
        let host = match load_hf(
            &spec,
            &file,
            &cfg.tower_prefix,
            linears,
            table,
            &host_budget,
        ) {
            Ok(h) => h,
            Err(e) => refused(r, "load_hf", e),
        };
        let bytes = |want: DType| -> u64 {
            host.values()
                .iter()
                .filter(|t| t.dtype() == want)
                .map(|t| (t.num_elements().unwrap() * want.size()) as u64)
                .sum()
        };
        r.num("bf16_param_bytes", bytes(DType::Bf16));
        r.num("f32_param_bytes", bytes(DType::F32));
        r.num(
            "tied_embed_f32_bytes",
            (host.embed.num_elements().unwrap() * 4) as u64,
        );
        r.num(
            "tied_embed_bytes",
            (host.embed.num_elements().unwrap() * host.embed.dtype().size()) as u64,
        );
        match host.try_map(&mut |t| m.upload(t)) {
            Ok(d) => d,
            Err(e) => refused(r, "upload", e),
        }
    };
    if let Err(e) = m.sync() {
        refused(r, "sync weights", e);
    }
    let resident = m.memory_and_reset_peak().unwrap();
    r.num("resident_bytes", resident.allocated);
    r.num("budget_resident_bytes", m.budget().live_bytes().unwrap());
    let tables = Qwen35Tables::new(&spec, n, &host_budget)
        .unwrap()
        .upload(&m)
        .unwrap();
    let ids_t = Tensor::from_u32(&ids[..n], &[1, n], &host_budget).unwrap();
    let targets = Tensor::from_u32(&ids[1..], &[1, n], &host_budget).unwrap();
    let mut tape = Tape::new(m.clone());
    let vars = bind(&mut tape, &device).unwrap();
    drop(device);
    let loss = match forward_loss(
        &mut tape,
        &spec,
        &vars,
        &ids_t,
        &targets,
        &tables,
        None,
        DEFAULT_CE_CHUNK,
        ActivationCheckpoint::Blocks,
    ) {
        Ok(l) => l,
        Err(e) => refused(r, "forward", e),
    };
    if let Err(e) = m.sync() {
        refused(r, "sync forward", e);
    }
    let after_forward = m.memory().unwrap();
    if let Err(e) = tape.backward(loss) {
        refused(r, "backward", e);
    }
    if let Err(e) = m.sync() {
        refused(r, "sync backward", e);
    }
    let end = m.memory().unwrap();
    let got = tape
        .value(loss)
        .unwrap()
        .to_host(&host_budget)
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    r.num("after_forward_bytes", after_forward.allocated);
    r.num("step_peak_bytes", end.peak_allocated);
    r.num("working_set_bytes", resident.recommended_working_set);
    r.text("loss", &format!("{got:.6}"));
    drop(tape);
    r
}

const LORA_RANK: usize = 16;
const LORA_ALPHA: f32 = 16.0;
/// The adapters' seed and the learning rate of the measured steps. The rate
/// does not change the step's cost; it is the pre-registered order of
/// magnitude.
const LORA_SEED: u64 = 0x10_4a;
const LORA_LR: f64 = 1e-4;
/// Steps after the warmup step that the tokens/s mean covers.
const TIMED_STEPS: usize = 3;
/// Below memguard's 32 GiB `phys_footprint` kill, so a misfit is a typed
/// refusal, not a SIGTERM.
const LORA_DEVICE_BUDGET: u64 = 28 * GIB;

/// Where a LoRA step stopped and why: a typed refusal row, not a panic with
/// no row.
#[derive(Debug)]
struct StepFault {
    phase: &'static str,
    error: String,
}

fn at(phase: &'static str) -> impl FnOnce(OjasError) -> StepFault {
    move |e| StepFault {
        phase,
        error: format!("{e:?}"),
    }
}

/// Dropout is 0, so the stream is never read; the type satisfies
/// `LoraForward::new`.
struct NoDropout;

impl Entropy for NoDropout {
    fn next_u64(&mut self) -> u64 {
        0
    }
}

/// Every adapter tensor in the order of `Qwen35Lora::sites`: `A`, then each
/// `B` part, per site.
fn adapter_tensors(lora: &mut Qwen35Lora<LoraSite<Tensor>>) -> Vec<&mut Tensor> {
    let mut out = Vec::new();
    for l in &mut lora.layers {
        let mixer: Vec<&mut Option<LoraSite<Tensor>>> = match &mut l.mixer {
            MixerLora::GatedDeltaNet { qkv, z, out } => vec![qkv, z, out],
            MixerLora::Attention { q, k, v, o } => vec![q, k, v, o],
        };
        for site in mixer
            .into_iter()
            .chain([&mut l.gate, &mut l.up, &mut l.down])
            .flatten()
        {
            out.push(&mut site.a);
            out.extend(site.b.iter_mut());
        }
    }
    out
}

/// How a LoRA arm holds the ten adapted linears of its base.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BaseForm {
    /// The snapshot's bf16 weights, as loaded.
    #[default]
    Bf16,
    /// Quantised q8 in this process and kept packed on the device (`tape-lora-q8`).
    Q8Resident,
    /// The dequantisation of that same quantisation, held dense in bf16 (`tape-lora-fq8`).
    Q8Dense,
}

impl BaseForm {
    fn name(self) -> &'static str {
        match self {
            BaseForm::Bf16 => "bf16",
            BaseForm::Q8Resident => "q8-resident",
            BaseForm::Q8Dense => "q8-dense",
        }
    }
}

/// The base a LoRA trainer binds: dense as loaded, or in the base-generic form (some weights
/// possibly packed).
enum Base {
    Dense(Qwen35Params<Tensor>),
    Packed(Qwen35Params<Tensor, FrozenWeight<Tensor>>),
}

impl Base {
    /// Every dense tensor of the base (the packed weights are not tensors a freeze scans).
    fn dense_tensors(&self) -> Vec<&Tensor> {
        match self {
            Base::Dense(b) => b.values(),
            Base::Packed(b) => {
                let mut out = Vec::new();
                let _ = b.try_map_base(
                    &mut |t| {
                        out.push(t);
                        Ok::<_, ()>(())
                    },
                    &mut |q| Ok(q.clone()),
                );
                out
            }
        }
    }

    /// The packed weights, in the tower's order.
    fn packed(&self) -> Vec<PlacedAffine> {
        let mut out = Vec::new();
        if let Base::Packed(b) = self {
            let _ = b.try_map_base(&mut |_| Ok::<_, ()>(()), &mut |q| {
                out.push(q.clone());
                Ok(q.clone())
            });
        }
        out
    }
}

/// The device's `WaitCounts` growth between two readings, one `name=count` per category, and the
/// settles the dequantisation fault-word ring forced on their own.
fn wait_delta(before: WaitCounts, after: WaitCounts) -> (String, u64) {
    let d = |a: u64, b: u64| b.saturating_sub(a);
    let fields = [
        ("upload", d(before.upload, after.upload)),
        ("read", d(before.read, after.read)),
        ("sync", d(before.sync, after.sync)),
        ("clip_norm", d(before.clip_norm, after.clip_norm)),
        ("mem_cap", d(before.mem_cap, after.mem_cap)),
        ("working_set", d(before.working_set, after.working_set)),
        ("slab_full", d(before.slab_full, after.slab_full)),
        ("fault_ring", d(before.fault_ring, after.fault_ring)),
        ("recycle", d(before.recycle, after.recycle)),
        ("freed", d(before.freed, after.freed)),
    ];
    let text = fields
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(" ");
    (text, d(before.fault_ring, after.fault_ring))
}

/// A reading of what has crossed between host and device on `m`: its accepted uploads and the
/// readbacks charged to its budget tree.
type CrossingMark = (UploadCounts, (u64, u64), (u64, u64));

fn crossing_mark(m: &MetalBackend) -> CrossingMark {
    let budget = m.budget();
    (
        m.upload_counts(),
        budget.device_readbacks(),
        budget.host_lends(),
    )
}

/// The bytes that crossed on `m` since `mark`, under `keys` in this order: uploads copied into
/// device buffers from host tensors, uploads adopted without a copy, uploads written once by a
/// source straight into their buffers (`ojas_core::upload_from`: no host tensor and no copy),
/// host snapshots of `U32` upload values, readback calls, readback bytes, then windows and bytes
/// lent to the host in place (`ojas_core::lend`): a read that copies nothing is still counted,
/// under the lend keys.
fn crossings(r: &mut Row, keys: [&'static str; 8], m: &MetalBackend, mark: CrossingMark) {
    let (up0, rb0, lend0) = mark;
    let up = m.upload_counts().since(&up0);
    let rb = m.budget().device_readbacks();
    let lent = m.budget().host_lends();
    r.num(keys[0], up.copied().1);
    r.num(keys[1], up.adopted.1);
    r.num(keys[2], up.sourced.1);
    r.num(keys[3], up.id_snapshots.1);
    r.num(keys[4], rb.0.saturating_sub(rb0.0));
    r.num(keys[5], rb.1.saturating_sub(rb0.1));
    r.num(keys[6], lent.0.saturating_sub(lend0.0));
    r.num(keys[7], lent.1.saturating_sub(lend0.1));
}

/// What a measured LoRA step does differently from the plain `tape-lora`
/// arm, one knob per A/B of ft-2bbced18.
#[derive(Clone, Copy, Debug, Default)]
struct StepVariant {
    /// How the base is held: dense bf16 as loaded (every older arm), or quantised in this
    /// process from the same bf16 weights, packed and resident or dequantised once to dense bf16.
    form: BaseForm,
    /// The base is declared frozen to the device once, at load
    /// (`MetalBackend::freeze_checked`), so no matmul rescans a weight.
    freeze_checked: bool,
    /// Every base linear weight takes a gradient (a trainable leaf) while the
    /// table and the norms stay frozen: the step the frozen-weight dW skip
    /// replaces, so the backward's time and peak with and without that skip
    /// are measured, not assumed.
    full_dw: bool,
}

/// `bind_frozen`, except that each layer's linear weights are trainable
/// leaves (`StepVariant::full_dw`).
fn bind_linear_dw(
    tape: &mut Tape<MetalBackend>,
    base: &Qwen35Params<Tensor>,
) -> Result<Qwen35Params<Var>, OjasError> {
    let mut bound = bind_frozen(tape, base)?;
    for (layer, src) in bound.layers.iter_mut().zip(&base.layers) {
        let mut leaf = |t: &Tensor| tape.leaf(t.clone());
        layer.gate = leaf(&src.gate)?;
        layer.up = leaf(&src.up)?;
        layer.down = leaf(&src.down)?;
        match (&mut layer.mixer, &src.mixer) {
            (MixerParams::GatedDeltaNet(b), MixerParams::GatedDeltaNet(s)) => {
                b.wq = leaf(&s.wq)?;
                b.wk = leaf(&s.wk)?;
                b.wv = leaf(&s.wv)?;
                b.wz = leaf(&s.wz)?;
                b.wa = leaf(&s.wa)?;
                b.wb = leaf(&s.wb)?;
                b.out = leaf(&s.out)?;
            }
            (MixerParams::Attention(b), MixerParams::Attention(s)) => {
                b.wq = leaf(&s.wq)?;
                b.wgate = leaf(&s.wgate)?;
                b.wk = leaf(&s.wk)?;
                b.wv = leaf(&s.wv)?;
                b.wo = leaf(&s.wo)?;
            }
            _ => {
                return Err(OjasError::Shape {
                    op: "bind_linear_dw",
                    detail: "a bound layer and its source have different mixers".to_string(),
                })
            }
        }
    }
    Ok(bound)
}

/// The linear weights [`bind_linear_dw`] makes trainable: three MLP matrices
/// per layer, and the mixer's seven (gated delta net) or five (attention).
fn linear_leaf_count(base: &Qwen35Params<Tensor>) -> usize {
    base.layers
        .iter()
        .map(|l| {
            3 + match l.mixer {
                MixerParams::GatedDeltaNet(_) => 7,
                MixerParams::Attention(_) => 5,
            }
        })
        .sum()
}

/// One LoRA training step over a frozen, device-resident base: the loop the
/// fine-tune run composes from the merged primitives.
struct LoraTrainer {
    backend: MetalBackend,
    spec: Qwen35Spec,
    base: Base,
    tables: Qwen35Tables,
    adapters: Qwen35Lora<LoraSite<Tensor>>,
    moments: Vec<(Tensor, Tensor)>,
    config: LoraConfig,
    adamw: AdamWConfig,
    checkpoint: ActivationCheckpoint,
    steps: u64,
    variant: StepVariant,
    /// Wait for the forward before the backward starts, so `forward_ms` and
    /// `backward_ms` are the phases' own walls.
    phases: bool,
    /// Wall of the last step's forward (the bind through the loss) and of
    /// its backward (through the sync that finishes it), in milliseconds.
    /// Without `phases` the forward's device work is still running when the
    /// backward starts, and the two do not add up to a phase each.
    forward_ms: f64,
    backward_ms: f64,
}

impl LoraTrainer {
    /// `base` and `adapters` resident on `backend`; every adapter tensor
    /// gets zeroed first and second moments.
    #[allow(clippy::too_many_arguments)]
    fn new(
        backend: MetalBackend,
        spec: Qwen35Spec,
        base: Base,
        tables: Qwen35Tables,
        mut adapters: Qwen35Lora<LoraSite<Tensor>>,
        config: LoraConfig,
        checkpoint: ActivationCheckpoint,
        host_budget: &Budget,
    ) -> Result<Self, StepFault> {
        let zeros = |t: &Tensor| -> Result<Tensor, StepFault> {
            let n = t.num_elements().map_err(at("moments"))?;
            let host =
                Tensor::from_f32(&vec![0.0; n], t.shape(), host_budget).map_err(at("moments"))?;
            backend.upload(&host).map_err(at("moments"))
        };
        let moments = adapter_tensors(&mut adapters)
            .into_iter()
            .map(|t| Ok((zeros(t)?, zeros(t)?)))
            .collect::<Result<Vec<_>, StepFault>>()?;
        Ok(Self {
            backend,
            spec,
            base,
            tables,
            adapters,
            moments,
            config,
            adamw: AdamWConfig {
                lr: LORA_LR,
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
                grad_scale: 1.0,
            },
            checkpoint,
            steps: 0,
            variant: StepVariant::default(),
            phases: false,
            forward_ms: 0.0,
            backward_ms: 0.0,
        })
    }

    /// Forward, backward and one AdamW update of every adapter tensor on
    /// `ids` against `targets`; the loss of the step, read after the update
    /// has finished on the device. A frozen base parameter that holds a
    /// gradient is a fault, not a slow step.
    fn step(
        &mut self,
        ids: &Tensor,
        targets: &Tensor,
        host_budget: &Budget,
    ) -> Result<f32, StepFault> {
        let grads: Vec<Tensor>;
        let loss;
        {
            let forward_start = Instant::now();
            let mut tape = Tape::new(self.backend.clone());
            let bound_base = match &self.base {
                Base::Packed(base) => bind_frozen_base(&mut tape, base),
                Base::Dense(base) if self.variant.full_dw => {
                    bind_linear_dw(&mut tape, base).map(|p| p.frozen_view())
                }
                Base::Dense(base) => bind_frozen(&mut tape, base).map(|p| p.frozen_view()),
            };
            let params = bound_base.map_err(at("bind"))?;
            // The dense parameters of the bound base: a packed weight is not a leaf.
            let mut vars: Vec<Var> = Vec::new();
            params
                .try_map_base(
                    &mut |v| {
                        vars.push(*v);
                        Ok::<_, ()>(())
                    },
                    &mut |q| Ok(q.clone()),
                )
                .map_err(|()| StepFault {
                    phase: "bind",
                    error: "listing the bound parameters failed".to_string(),
                })?;
            let bound = self
                .adapters
                .try_map(&mut |site| site.try_map(&mut |t| tape.leaf(t.clone())))
                .map_err(at("bind adapters"))?;
            let [b, t] = [ids.shape()[0], ids.shape()[1]];
            let fwd = LoraForward::new(
                &mut tape,
                bound,
                &self.config,
                b,
                t,
                &mut NoDropout,
                host_budget,
            )
            .map_err(at("lora forward"))?;
            let l = forward_loss_lora_base(
                &mut tape,
                &self.spec,
                &params,
                Some(&fwd),
                ids,
                targets,
                &self.tables,
                None,
                DEFAULT_CE_CHUNK,
                self.checkpoint,
            )
            .map_err(at("forward"))?;
            // The phase split waits for the forward to finish, which a plain
            // step does not; only a row that asks for it pays that.
            if self.phases {
                self.backend.sync().map_err(at("sync forward"))?;
            }
            let backward_start = Instant::now();
            self.forward_ms = ms(backward_start - forward_start);
            tape.backward(l).map_err(at("backward"))?;
            self.backend.sync().map_err(at("sync backward"))?;
            self.backward_ms = ms(backward_start.elapsed());
            // With the dW skip a base parameter holding a gradient is a
            // fault; the full-dW variant gives the linears one on purpose.
            let held_by = vars
                .iter()
                .map(|v| tape.grad(*v).map(|g| matches!(g, Grad::Present(_))))
                .collect::<Result<Vec<bool>, _>>()
                .map_err(at("base gradient"))?;
            if let Some(i) = held_by
                .iter()
                .position(|held| *held)
                .filter(|_| !self.variant.full_dw)
            {
                return Err(StepFault {
                    phase: "frozen gradient",
                    error: format!("base parameter {i} holds a gradient"),
                });
            }
            // The full-dW arm is only a measurement of the dW it names if
            // every linear leaf really got one (and nothing else did): a
            // silent fall back to the skipped backward would be the plain
            // `tape-lora` row under another name.
            if self.variant.full_dw {
                let held = held_by.iter().filter(|held| **held).count();
                let want = match &self.base {
                    Base::Dense(base) => linear_leaf_count(base),
                    Base::Packed(_) => {
                        return Err(StepFault {
                            phase: "full dW",
                            error: "a packed base has no dense linear leaves".to_string(),
                        })
                    }
                };
                if held != want {
                    return Err(StepFault {
                        phase: "full dW",
                        error: format!("{held} base gradients held, {want} linear leaves bound"),
                    });
                }
            }
            loss = tape
                .value(l)
                .and_then(|v| v.to_host(host_budget))
                .and_then(|v| v.to_f32_vec())
                .map_err(at("loss"))?[0];
            grads = fwd
                .sites()
                .sites()
                .iter()
                .flat_map(|site| std::iter::once(&site.a).chain(&site.b))
                .map(|v| {
                    tape.take_grad(*v)
                        .map_err(at("adapter gradient"))?
                        .present()
                        .ok_or_else(|| StepFault {
                            phase: "adapter gradient",
                            error: "an adapter leaf has no gradient".to_string(),
                        })
                })
                .collect::<Result<_, _>>()?;
        }
        // The tape is gone, so each adapter is uniquely owned again.
        let params = adapter_tensors(&mut self.adapters);
        if params.len() != grads.len() || params.len() != self.moments.len() {
            return Err(StepFault {
                phase: "adamw",
                error: format!(
                    "{} adapter tensors, {} gradients, {} moment pairs",
                    params.len(),
                    grads.len(),
                    self.moments.len()
                ),
            });
        }
        for ((p, g), (m1, m2)) in params.into_iter().zip(&grads).zip(&mut self.moments) {
            self.backend
                .adamw_step(p, g, m1, m2, self.steps, self.adamw)
                .map_err(at("adamw_step"))?;
        }
        self.backend.sync().map_err(at("sync adamw"))?;
        self.steps += 1;
        Ok(loss)
    }
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn tape_lora(snap: &Snapshot, ids: &[u32], mut r: Row, variant: StepVariant) -> Row {
    let cfg = snap.config.clone();
    let phases = match std::env::var("QWEN35_MEM_PHASES").as_deref() {
        Ok("on") => true,
        Ok("off") | Err(std::env::VarError::NotPresent) => false,
        other => panic!("QWEN35_MEM_PHASES is on or off, got {other:?}"),
    };
    r.text(
        "base_scan",
        if variant.freeze_checked {
            "once"
        } else {
            "per_use"
        },
    );
    r.text(
        "linear_dw",
        if variant.full_dw {
            "computed"
        } else {
            "skipped"
        },
    );
    r.text("phases", if phases { "on" } else { "off" });
    r.text("base_form", variant.form.name());
    if variant.form != BaseForm::Bf16 {
        r.text(
            "label",
            "bench: synthetic tokens, random-A zero-B adapters, no checkpoint",
        );
    }
    let dequant_loop = match std::env::var("QWEN35_MEM_DEQUANT_LOOP").as_deref() {
        Ok("on") => true,
        Ok("off") | Err(std::env::VarError::NotPresent) => false,
        other => panic!("QWEN35_MEM_DEQUANT_LOOP is on or off, got {other:?}"),
    };
    let spec = cfg.tape_spec();
    let n = ids.len() - 1;
    let checkpoint = match std::env::var("QWEN35_MEM_CKPT").as_deref() {
        Ok("on") | Err(std::env::VarError::NotPresent) => ActivationCheckpoint::Blocks,
        Ok("off") => ActivationCheckpoint::Off,
        other => panic!("QWEN35_MEM_CKPT is on or off, got {other:?}"),
    };
    r.text(
        "checkpointing",
        if checkpoint == ActivationCheckpoint::Blocks {
            "on"
        } else {
            "off"
        },
    );
    r.num("positions", n as u64);
    r.num("lora_rank", LORA_RANK as u64);
    r.num("device_budget_bytes", LORA_DEVICE_BUDGET);
    let m = match MetalBackend::new(Budget::new(LORA_DEVICE_BUDGET)) {
        Ok(m) => m,
        Err(e) => refused(r, "MetalBackend::new", e),
    };
    let host_budget = Budget::new(24 * GIB);
    let config = LoraConfig::new(LORA_RANK, LORA_ALPHA, 0.0).unwrap();
    let (base, adapters) = {
        let file = SafeTensors::open(&single_weights_file(&snap.weights_path)).unwrap();
        let host = match load_hf(
            &spec,
            &file,
            &cfg.tower_prefix,
            DType::Bf16,
            DType::Bf16,
            &host_budget,
        ) {
            Ok(h) => h,
            Err(e) => refused(r, "load_hf", e),
        };
        let targets = match lora_targets(&spec, &file, &cfg.tower_prefix, &LORA_KINDS) {
            Ok(t) => t,
            Err(e) => refused(r, "lora_targets", e),
        };
        let host_adapters =
            match Qwen35Lora::init(&spec, &targets, &config, LORA_SEED, &host_budget) {
                Ok(a) => a,
                Err(e) => refused(r, "lora init", e),
            };
        r.num("adapter_sites", targets.len() as u64);
        let base = match variant.form {
            BaseForm::Bf16 => match host.try_map(&mut |t| m.upload(t)) {
                Ok(d) => Base::Dense(d),
                Err(e) => refused(r, "upload", e),
            },
            BaseForm::Q8Resident | BaseForm::Q8Dense => {
                // Each wrapped weight is quantised from its bf16 source (MLX-exact q8, group
                // 64) and then placed packed or dequantised once to dense bf16, one at a time:
                // the host copy of the quantisation is gone when the next weight starts, and the
                // bf16 snapshot copy is dropped with `host` at the end of this block.
                let resident = variant.form == BaseForm::Q8Resident;
                let mapped = host.try_map_frozen(&mut |t| m.upload(t), &mut |t| {
                    let q = quantize_affine(t, AffineSpec::q8(), &host_budget)?;
                    if resident {
                        Ok(FrozenWeight::Quant(Box::new(q.place(&m)?)))
                    } else {
                        let dense = dequantize_affine_bf16(&q, &host_budget)?;
                        Ok(FrozenWeight::Dense(m.upload(&dense)?))
                    }
                });
                match mapped {
                    Ok(b) => Base::Packed(b),
                    Err(e) => refused(r, "quantise", e),
                }
            }
        };
        let adapters = match host_adapters.try_map(&mut |s| s.try_map(&mut |t| m.upload(t))) {
            Ok(d) => d,
            Err(e) => refused(r, "upload adapters", e),
        };
        (base, adapters)
    };
    if let Err(e) = m.sync() {
        refused(r, "sync weights", e);
    }
    if variant.freeze_checked {
        // The one scan of the frozen base, at load. A non-finite weight is
        // reported by the sync, as a refusal row.
        let t0 = Instant::now();
        for t in base.dense_tensors() {
            if let Err(e) = m.freeze_checked(t) {
                refused(r, "freeze_checked", e);
            }
        }
        if let Err(e) = m.sync() {
            refused(r, "sync freeze", e);
        }
        r.real("freeze_ms", ms(t0.elapsed()));
    }
    let resident = m.memory_and_reset_peak().unwrap();
    r.num("resident_bytes", resident.allocated);
    r.num("budget_resident_bytes", m.budget().live_bytes().unwrap());
    r.num("working_set_bytes", resident.recommended_working_set);
    let fp = footprint_or_refuse(&r);
    r.num("resident_footprint_bytes", fp.now);
    r.num("resident_footprint_max_bytes", fp.lifetime_max);
    r.phase("resident");
    let parts = base.packed();
    if variant.form != BaseForm::Bf16 {
        let bytes = |f: fn(&PlacedAffine) -> Result<usize, OjasError>| -> u64 {
            parts.iter().map(|q| f(q).unwrap() as u64).sum()
        };
        // The packed arm holds the parts; the dense arm quantised the same weights and holds none.
        r.num("packed_parts", parts.len() as u64);
        r.num("packed_bytes", bytes(PlacedAffine::nbytes));
        // What the same weights hold dense in bf16 (the quantity the packed form saves from).
        r.num(
            "wrapped_bf16_bytes",
            parts
                .iter()
                .map(|q| q.dequantised_bytes().unwrap() as u64)
                .sum(),
        );
        r.num(
            "largest_dequantised_bytes",
            parts
                .iter()
                .map(|q| q.dequantised_bytes().unwrap() as u64)
                .max()
                .unwrap_or(0),
        );
        let uses = if checkpoint == ActivationCheckpoint::Blocks {
            3
        } else {
            2
        };
        r.num(
            "expected_dequants_per_step",
            if variant.form == BaseForm::Q8Resident {
                (parts.len() * uses) as u64
            } else {
                0
            },
        );
    }
    let tables = Qwen35Tables::new(&spec, n, &host_budget)
        .unwrap()
        .upload(&m)
        .unwrap();
    let ids_t = Tensor::from_u32(&ids[..n], &[1, n], &host_budget).unwrap();
    let targets = Tensor::from_u32(&ids[1..], &[1, n], &host_budget).unwrap();
    let mut trainer = match LoraTrainer::new(
        m.clone(),
        spec,
        base,
        tables,
        adapters,
        config,
        checkpoint,
        &host_budget,
    ) {
        Ok(mut t) => {
            t.variant = variant;
            t.phases = phases;
            t
        }
        Err(f) => refused(r, f.phase, f.error),
    };
    let step = |trainer: &mut LoraTrainer, r: &Row| -> (f32, f64) {
        let t0 = Instant::now();
        match trainer.step(&ids_t, &targets, &host_budget) {
            Ok(loss) => (loss, ms(t0.elapsed())),
            Err(f) => refused(r.clone(), f.phase, f.error),
        }
    };
    // The warmup step is the first step: its wall includes shader compilation
    // and first-use allocation, which is what a run's first step costs.
    let (waits0, dispatches0) = (m.wait_counts(), m.dispatches());
    let (first_loss, first_ms) = step(&mut trainer, &r);
    let first = m.memory().unwrap();
    // The waits the warmup step forced, by trigger, and the settles the dequantisation fault-word
    // ring forced on their own (W2 ruling F2).
    let (first_waits, first_ring) = wait_delta(waits0, m.wait_counts());
    r.text("waits_first", &first_waits);
    r.num("fault_ring_first", first_ring);
    r.num("dispatches_first", m.dispatches() - dispatches0);
    r.real("first_step_ms", first_ms);
    r.num("first_step_peak_bytes", first.peak_allocated);
    r.text("first_step_loss", &format!("{first_loss:.6}"));
    r.text(
        "first_step_loss_bits",
        &format!("{:08x}", first_loss.to_bits()),
    );
    let fp = footprint_or_refuse(&r);
    r.num("first_step_footprint_max_bytes", fp.lifetime_max);
    r.phase("first step");
    let mut walls = Vec::with_capacity(TIMED_STEPS);
    let mut forwards = Vec::with_capacity(TIMED_STEPS);
    let mut backwards = Vec::with_capacity(TIMED_STEPS);
    let mut last_loss = first_loss;
    for i in 0..TIMED_STEPS {
        let (before, dispatches) = (m.wait_counts(), m.dispatches());
        let (loss, wall) = step(&mut trainer, &r);
        let (waits, ring) = wait_delta(before, m.wait_counts());
        r.text(["waits_step1", "waits_step2", "waits_step3"][i], &waits);
        r.num(
            ["fault_ring_step1", "fault_ring_step2", "fault_ring_step3"][i],
            ring,
        );
        r.num(
            ["dispatches_step1", "dispatches_step2", "dispatches_step3"][i],
            m.dispatches() - dispatches,
        );
        walls.push(wall);
        forwards.push(trainer.forward_ms);
        backwards.push(trainer.backward_ms);
        last_loss = loss;
    }
    let end = m.memory().unwrap();
    let mean_ms = walls.iter().sum::<f64>() / walls.len() as f64;
    for (k, w) in ["step1_ms", "step2_ms", "step3_ms"].into_iter().zip(&walls) {
        r.real(k, *w);
    }
    r.real("mean_step_ms", mean_ms);
    r.real(
        "min_step_ms",
        walls.iter().copied().fold(f64::INFINITY, f64::min),
    );
    if phases {
        let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        r.real("min_forward_ms", min(&forwards));
        r.real("min_backward_ms", min(&backwards));
    }
    r.real("tokens_per_s", n as f64 / (mean_ms / 1e3));
    r.num("step_peak_bytes", end.peak_allocated);
    r.num("end_allocated_bytes", end.allocated);
    r.text("last_loss", &format!("{last_loss:.6}"));
    let fp = footprint_or_refuse(&r);
    r.num("end_footprint_bytes", fp.now);
    r.num("footprint_max_bytes", fp.lifetime_max);
    if dequant_loop {
        // The share rule's secondary measure: one step's dequantisations (every packed part,
        // `uses` times) run back to back with one sync, five repetitions.
        if variant.form != BaseForm::Q8Resident {
            refused(
                r.clone(),
                "dequant loop",
                "only the tape-lora-q8 arm has packed parts",
            );
        }
        let uses = if checkpoint == ActivationCheckpoint::Blocks {
            3
        } else {
            2
        };
        let mut walls = Vec::new();
        for _ in 0..5 {
            if let Err(e) = m.sync() {
                refused(r.clone(), "dequant loop sync", e);
            }
            let t0 = Instant::now();
            for _ in 0..uses {
                for q in &parts {
                    if let Err(e) =
                        m.dequant_affine_bf16(q.packed(), q.scales(), q.biases(), q.spec())
                    {
                        refused(r.clone(), "dequant loop", e);
                    }
                }
            }
            if let Err(e) = m.sync() {
                refused(r.clone(), "dequant loop sync", e);
            }
            walls.push(ms(t0.elapsed()));
        }
        r.reals("dequant_loop_ms", &walls);
        r.real(
            "dequant_loop_min_ms",
            walls.iter().copied().fold(f64::INFINITY, f64::min),
        );
    }
    drop(trainer);
    r
}

/// The base's file name and sha256 for `TapeStepProvider`'s pinned load: a
/// Hugging Face cache blob is named by its sha256, so a link to one is read
/// (one `read_link`, not a hash of 4.5 GB); any other file is hashed.
/// `place_hf_pinned` (the provider's open) checks the claim against the file's bytes either way.
fn provider_base_identity(path: &std::path::Path) -> BaseIdentity {
    let blob = std::fs::read_link(path).ok().and_then(|l| {
        l.file_name()
            .and_then(|n| n.to_str())
            .filter(|n| n.len() == 64 && n.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
            .map(str::to_string)
    });
    let sha256 = blob.unwrap_or_else(|| open_sha256_hex(path).unwrap().1);
    BaseIdentity {
        file_name: path.file_name().unwrap().to_string_lossy().into_owned(),
        sha256,
        shards: Vec::new(),
        quantizer: None,
    }
}

/// One provider step's mean cross-entropy and its two phases' device-complete
/// walls in milliseconds.
struct ProviderStep {
    loss: f64,
    accumulate_ms: f64,
    adamw_ms: f64,
}

impl ProviderStep {
    fn ms(&self) -> f64 {
        self.accumulate_ms + self.adamw_ms
    }
}

/// One `tape-provider` step: `accumulate` of one sequence of `n` tokens with
/// every position a row at scale `1/n`, then `adamw_step` at `grad_scale`.
/// Each phase is synced before its clock stops, so the AdamW wall holds the
/// `scale_grad` pass a `grad_scale` other than 1 adds. The refusing phase on
/// an error.
fn provider_step(
    m: &MetalBackend,
    p: &mut TapeStepProvider<MetalBackend>,
    ids: &[u32],
    n: usize,
    entries: usize,
    grad_scale: f64,
) -> Result<ProviderStep, (&'static str, String)> {
    let started = Instant::now();
    let positions: Vec<u32> = (0..n as u32).collect();
    let job = lstep::SequenceJob {
        tokens: &ids[..n],
        rows: lstep::RowTargets {
            positions: &positions,
            targets: &ids[1..],
            scale: 1.0 / n as f32,
        },
        hidden_at: &[],
    };
    let sum = p
        .accumulate(&job, lstep::BankMode::Overwrite, None)
        .map_err(|e| ("accumulate", format!("{e:?}")))?;
    m.sync()
        .map_err(|e| ("sync accumulate", format!("{e:?}")))?;
    let accumulate_ms = ms(started.elapsed());
    let hyper = lstep::AdamWConfig {
        lr: LORA_LR,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        grad_scale,
        weight_decay: 0.0,
    };
    let next = p.step_count() + 1;
    let optimizer = Instant::now();
    p.adamw_step(&hyper, next, &vec![1.0; entries], &vec![0.0; entries])
        .map_err(|e| ("adamw_step", format!("{e:?}")))?;
    m.sync()
        .map_err(|e| ("sync adamw_step", format!("{e:?}")))?;
    Ok(ProviderStep {
        loss: sum / n as f64,
        accumulate_ms,
        adamw_ms: ms(optimizer.elapsed()),
    })
}

/// Rounds of `tape-provider-clip`: each runs one step at [`CLIP_SCALE`] and
/// one at 1, in an order that alternates by round.
const CLIP_ROUNDS: usize = 10;

/// The clipped arm's `grad_scale`: below 1, so `adamw_step` runs its
/// `scale_grad` pass over every adapter gradient.
const CLIP_SCALE: f64 = 0.5;

/// The `tape-provider` arm, and `tape-provider-clip` when `clip`: see the
/// file's header.
fn tape_provider(snap: &Snapshot, ids: &[u32], mut r: Row, clip: bool) -> Row {
    let cfg = snap.config.clone();
    let spec = cfg.tape_spec();
    let n = ids.len() - 1;
    let checkpoint = match std::env::var("QWEN35_MEM_CKPT").as_deref() {
        Ok("on") | Err(std::env::VarError::NotPresent) => ActivationCheckpoint::Blocks,
        Ok("off") => ActivationCheckpoint::Off,
        other => panic!("QWEN35_MEM_CKPT is on or off, got {other:?}"),
    };
    r.text(
        "checkpointing",
        if checkpoint == ActivationCheckpoint::Blocks {
            "on"
        } else {
            "off"
        },
    );
    r.num("positions", n as u64);
    r.num("lora_rank", LORA_RANK as u64);
    r.num("device_budget_bytes", LORA_DEVICE_BUDGET);
    if n < 2 {
        refused(
            r,
            "tokens",
            format!("{n} positions: the calibration needs two widths"),
        );
    }
    let m = match MetalBackend::new(Budget::new(LORA_DEVICE_BUDGET)) {
        Ok(m) => m,
        Err(e) => refused(r, "MetalBackend::new", e),
    };
    let host_budget = Budget::new(24 * GIB);
    let config = LoraConfig::new(LORA_RANK, LORA_ALPHA, 0.0).unwrap();
    let weights = single_weights_file(&snap.weights_path);
    let (targets, adapters) = {
        let file = SafeTensors::open(&weights).unwrap();
        let targets = match lora_targets(&spec, &file, &cfg.tower_prefix, &LORA_KINDS) {
            Ok(t) => t,
            Err(e) => refused(r, "lora_targets", e),
        };
        let adapters = match Qwen35Lora::init(&spec, &targets, &config, LORA_SEED, &host_budget) {
            Ok(a) => a,
            Err(e) => refused(r, "lora init", e),
        };
        (targets, adapters)
    };
    r.num("adapter_sites", targets.len() as u64);
    let open_cfg = OpenConfig {
        spec,
        prefix: cfg.tower_prefix.clone(),
        base_id: provider_base_identity(&weights),
        base_path: weights,
        base_file: None,
        linears: DType::Bf16,
        table: DType::Bf16,
        widest: n,
        chunk: DEFAULT_CE_CHUNK,
        activations: checkpoint,
    };
    let hooks = DeviceHooks {
        freeze: Some(Box::new(|b: &MetalBackend, t: &Tensor| b.freeze_checked(t))),
        rebind: Some(Box::new(|b: &MetalBackend, budget: Budget| {
            b.with_budget(budget)
        })),
    };
    let open_mark = crossing_mark(&m);
    let opened = Instant::now();
    let mut p = match TapeStepProvider::open_lora(
        m.clone(),
        hooks,
        open_cfg,
        LoraInit {
            config,
            targets,
            adapters,
        },
    ) {
        Ok(p) => p,
        Err(e) => refused(r, "open_lora", e),
    };
    if let Err(e) = m.sync() {
        refused(r, "sync open", e);
    }
    r.real("open_ms", ms(opened.elapsed()));
    crossings(
        &mut r,
        [
            "open_upload_copied_bytes",
            "open_upload_adopted_bytes",
            "open_upload_sourced_bytes",
            "open_id_snapshot_bytes",
            "open_readbacks",
            "open_readback_bytes",
            "open_lends",
            "open_lend_bytes",
        ],
        &m,
        open_mark,
    );
    let resident = m.memory_and_reset_peak().unwrap();
    r.num("resident_bytes", resident.allocated);
    r.num("budget_resident_bytes", m.budget().live_bytes().unwrap());
    r.num("working_set_bytes", resident.recommended_working_set);
    let fp = footprint_or_refuse(&r);
    r.num("resident_footprint_bytes", fp.now);
    r.num("resident_footprint_max_bytes", fp.lifetime_max);
    r.phase("resident");

    let calibration = match Calibration::from_points(
        "tape-provider nominal",
        resident.allocated,
        &[
            Point {
                tokens: (n / 2) as u64,
                peak_bytes: resident.allocated + GIB,
            },
            Point {
                tokens: n as u64,
                peak_bytes: resident.allocated + 2 * GIB,
            },
        ],
    ) {
        Ok(c) => c,
        Err(e) => refused(r, "calibration", e),
    };
    let pre = Instant::now();
    let plan = match p.preflight(&calibration, n, &[n as u64], LORA_DEVICE_BUDGET, 0) {
        Ok(plan) => plan,
        Err(e) => refused(r, "preflight", e),
    };
    r.real("preflight_ms", ms(pre.elapsed()));
    r.num("preflight_estimate_nominal_bytes", plan.estimated_bytes);
    r.num(
        "preflight_peak_bytes",
        m.memory_and_reset_peak().unwrap().peak_allocated,
    );
    r.phase("preflight");

    let trainable = p.parameters().iter().filter(|s| s.trainable);
    let entries = trainable.clone().count();
    let trainable_values: usize = trainable.map(|s| s.shape.iter().product::<usize>()).sum();
    r.num("trainable_entries", entries as u64);
    r.num("trainable_values", trainable_values as u64);
    // The first step is the warmup: its wall includes shader compilation and
    // first-use allocation, which is what a run's first step costs.
    let step_mark = crossing_mark(&m);
    let first = match provider_step(&m, &mut p, ids, n, entries, 1.0) {
        Ok(v) => v,
        Err((phase, e)) => refused(r, phase, e),
    };
    let first_loss = first.loss;
    crossings(
        &mut r,
        [
            "first_step_upload_copied_bytes",
            "first_step_upload_adopted_bytes",
            "first_step_upload_sourced_bytes",
            "first_step_id_snapshot_bytes",
            "first_step_readbacks",
            "first_step_readback_bytes",
            "first_step_lends",
            "first_step_lend_bytes",
        ],
        &m,
        step_mark,
    );
    r.real("first_step_ms", first.ms());
    r.num("first_step_peak_bytes", m.memory().unwrap().peak_allocated);
    r.text("first_step_loss", &format!("{first_loss:.6}"));
    let fp = footprint_or_refuse(&r);
    r.num("first_step_footprint_max_bytes", fp.lifetime_max);
    r.phase("first step");
    if clip {
        return provider_clip_rounds(&m, p, ids, n, entries, r);
    }
    let mut walls = Vec::with_capacity(TIMED_STEPS);
    let mut last_loss = first_loss;
    for i in 0..TIMED_STEPS {
        let dispatches = m.dispatches();
        let s = match provider_step(&m, &mut p, ids, n, entries, 1.0) {
            Ok(v) => v,
            Err((phase, e)) => refused(r, phase, e),
        };
        r.num(
            ["dispatches_step1", "dispatches_step2", "dispatches_step3"][i],
            m.dispatches() - dispatches,
        );
        walls.push(s.ms());
        last_loss = s.loss;
    }
    let end = m.memory().unwrap();
    let mean_ms = walls.iter().sum::<f64>() / walls.len() as f64;
    for (k, w) in ["step1_ms", "step2_ms", "step3_ms"].into_iter().zip(&walls) {
        r.real(k, *w);
    }
    r.real("mean_step_ms", mean_ms);
    r.real(
        "min_step_ms",
        walls.iter().copied().fold(f64::INFINITY, f64::min),
    );
    r.real("tokens_per_s", n as f64 / (mean_ms / 1e3));
    r.num("step_peak_bytes", end.peak_allocated);
    r.num("end_allocated_bytes", end.allocated);
    r.text("last_loss", &format!("{last_loss:.6}"));
    let fp = footprint_or_refuse(&r);
    r.num("end_footprint_bytes", fp.now);
    r.num("footprint_max_bytes", fp.lifetime_max);
    drop(p);
    r
}

/// `tape-provider-clip`'s timed loop: [`CLIP_ROUNDS`] rounds, each one step
/// at `grad_scale` [`CLIP_SCALE`] and one at 1 (which skips `scale_grad`),
/// alternating which goes first. Every step's accumulate and AdamW walls per
/// arm, and the losses, go in the row; the caller pairs them by round.
fn provider_clip_rounds(
    m: &MetalBackend,
    mut p: TapeStepProvider<MetalBackend>,
    ids: &[u32],
    n: usize,
    entries: usize,
    mut r: Row,
) -> Row {
    let mut acc = [Vec::new(), Vec::new()];
    let mut adamw = [Vec::new(), Vec::new()];
    let mut losses = [Vec::new(), Vec::new()];
    for round in 0..CLIP_ROUNDS {
        let order = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for arm in order {
            let scale = if arm == 0 { CLIP_SCALE } else { 1.0 };
            let s = match provider_step(m, &mut p, ids, n, entries, scale) {
                Ok(v) => v,
                Err((phase, e)) => refused(r, phase, e),
            };
            acc[arm].push(s.accumulate_ms);
            adamw[arm].push(s.adamw_ms);
            losses[arm].push(s.loss);
        }
    }
    r.real("clip_grad_scale", CLIP_SCALE);
    r.num("clip_rounds", CLIP_ROUNDS as u64);
    r.reals("scaled_accumulate_ms", &acc[0]);
    r.reals("scaled_adamw_ms", &adamw[0]);
    r.reals("scaled_losses", &losses[0]);
    r.reals("unscaled_accumulate_ms", &acc[1]);
    r.reals("unscaled_adamw_ms", &adamw[1]);
    r.reals("unscaled_losses", &losses[1]);
    let end = m.memory().unwrap();
    r.num("step_peak_bytes", end.peak_allocated);
    r.num("end_allocated_bytes", end.allocated);
    drop(p);
    r
}

/// The step of `tape-lora` on the tiny two-layer fixture (one gated delta
/// net layer, one attention layer, vocab 8,320): after two steps every
/// adapter tensor has moved (`B` at the first, `A` at the second, once `B`
/// is not zero), no base tensor has changed a bit, the loss is finite and
/// changes, and `LoraTrainer::step` itself refuses a gradient on a frozen
/// base parameter. Run it like the rows:
///
/// ```text
/// cargo test -p ojas-qwen35 --release --test gpu_memory_rows \
///     -- --ignored --test-threads=1 gpu_lora_step_trains_only_the_adapters
/// ```
#[test]
#[ignore = "opens a Metal runtime; run in the GPU window with --release -- --ignored --test-threads=1"]
fn gpu_lora_step_trains_only_the_adapters() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../ojas-model/tests/fixtures/qwen35_tiny");
    let snap = Snapshot::from_dir(&dir).unwrap();
    let cfg = snap.config.clone();
    let spec = cfg.tape_spec();
    let n = 69;
    let ids: Vec<u32> = (0..=n as u32).map(|i| (i * 7919 + 13) % 8000).collect();
    let m = MetalBackend::new(Budget::new(2 * GIB)).unwrap();
    let host_budget = Budget::new(GIB);
    let file = SafeTensors::open(&single_weights_file(&snap.weights_path)).unwrap();
    let host = load_hf(
        &spec,
        &file,
        &cfg.tower_prefix,
        DType::Bf16,
        DType::Bf16,
        &host_budget,
    )
    .unwrap();
    let targets = lora_targets(&spec, &file, &cfg.tower_prefix, &LORA_KINDS).unwrap();
    assert_eq!(targets.len(), 3 + 4 + 2 * 3, "ten kinds over two layers");
    let config = LoraConfig::new(LORA_RANK.min(4), LORA_ALPHA.min(4.0), 0.0).unwrap();
    let host_adapters =
        Qwen35Lora::init(&spec, &targets, &config, LORA_SEED, &host_budget).unwrap();
    let base = Base::Dense(host.try_map(&mut |t| m.upload(t)).unwrap());
    let adapters = host_adapters
        .try_map(&mut |s| s.try_map(&mut |t| m.upload(t)))
        .unwrap();
    let tables = Qwen35Tables::new(&spec, n, &host_budget)
        .unwrap()
        .upload(&m)
        .unwrap();
    let ids_t = Tensor::from_u32(&ids[..n], &[1, n], &host_budget).unwrap();
    let targets_t = Tensor::from_u32(&ids[1..], &[1, n], &host_budget).unwrap();
    let mut trainer = LoraTrainer::new(
        m.clone(),
        spec,
        base,
        tables,
        adapters,
        config,
        ActivationCheckpoint::Blocks,
        &host_budget,
    )
    .unwrap();
    // bf16 widens to f32 exactly, so equal widened values are equal bits.
    let read = |t: &Tensor| -> Vec<f32> {
        let wide = if t.dtype() == DType::Bf16 {
            m.to_f32(t).unwrap()
        } else {
            t.clone()
        };
        m.download(&wide).unwrap().to_f32_vec().unwrap()
    };
    let snapshot_base = |trainer: &LoraTrainer| -> Vec<Vec<f32>> {
        trainer
            .base
            .dense_tensors()
            .into_iter()
            .map(&read)
            .collect()
    };
    let snapshot_adapters = |trainer: &mut LoraTrainer| -> Vec<Vec<f32>> {
        adapter_tensors(&mut trainer.adapters)
            .into_iter()
            .map(|t| read(t))
            .collect()
    };
    let base_before = snapshot_base(&trainer);
    let a0 = snapshot_adapters(&mut trainer);
    let l1 = trainer.step(&ids_t, &targets_t, &host_budget).unwrap();
    let a1 = snapshot_adapters(&mut trainer);
    let l2 = trainer.step(&ids_t, &targets_t, &host_budget).unwrap();
    let a2 = snapshot_adapters(&mut trainer);
    assert!(l1.is_finite() && l2.is_finite(), "losses {l1} {l2}");
    assert_ne!(
        l1.to_bits(),
        l2.to_bits(),
        "the first update left the loss as it was"
    );
    // Adapter tensors come as (A, B part, ...) per site; B starts at zero.
    for (i, (before, after)) in a0.iter().zip(&a1).enumerate() {
        let is_b = before.iter().all(|&v| v == 0.0);
        if is_b {
            assert_ne!(before, after, "B tensor {i} did not move at step 1");
        }
    }
    for (i, (before, after)) in a1.iter().zip(&a2).enumerate() {
        assert_ne!(before, after, "adapter tensor {i} did not move at step 2");
    }
    assert!(
        a0.iter().zip(&a2).all(|(x, y)| x != y),
        "an adapter tensor is unchanged after two steps"
    );
    assert_eq!(
        base_before,
        snapshot_base(&trainer),
        "a frozen base tensor changed"
    );
}
