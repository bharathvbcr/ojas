//! Opcode handlers. Opcode 0 is not registered.
//!
//! | Op | Payload | Result |
//! | :--- | :--- | :--- |
//! | 1 LOAD | `{path, device?, threads?, budget?, numerics?}` | `id: u64, tensors: u32, budget: u64` |
//! | 2 | retired (the payload-only Step); not registered | |
//! | 3 GENERATE | `id: u64, mode: u32 = 1, n: u32, logits: [f32; n]` | `token: u32` |
//! | 4 FREE | `id: u64` | empty |
//! | 5 | retired (formerly test-only PANIC); not registered | |
//! | 6 NEW | spec fields, `seed`, placement fields | `id: u64, tensors: u32, budget: u64` |
//! | 7 TRAIN_OPEN | `id: u64`, train fields | empty |
//! | 8 TRAIN_STEP | `id: u64, mode: u32`, caller tokens for mode 1 | `crate::train::StepOut`, 40 bytes |
//! | 9 SAVE | `id: u64`, directory | empty |
//! | 10 RESUME | `{path}`, placement fields, train fields | `id: u64, tensors: u32, budget: u64` |
//! | 11 TOKENIZER | `id: u64, {vocab_json, merges_txt}` | empty |
//! | 12 TOKENIZE | `id: u64, mode: u32`, text (1 encode, 4 piece id) or ids (2 decode, 3 lossy decode) | ids, text, or one id |
//! | 13 SAMPLE | `id: u64, {temperature, top_k?, top_p?, seed, max_new_tokens, stop?, prompt}` | `[u32]` |
//! | 14 INSPECT | relative path | `tensors: u32` |
//! | 15 SET_MEMORY_CEILING | `bytes: u64` | empty |
//! | 16 SYSTEM_PROFILE | empty, `budget: u64`, or `budget: u64, flags: u32` | `crate::profile` record |
//! | 17 DECODER_OPEN | `id: u64, {capacity?, temperature?, top_k?, top_p?, seed?, stop?}` | `capacity: u32` |
//! | 18 DECODER_STEP | `id: u64, mode: u32, {prompt?, temperature?, top_k?, top_p?, seed?, stop?}` | `token: u32, is_stop: u8, kv_len: u32` (mode 0) or `kv_len: u32` (mode 1) |
//! | 19 DECODER_LEN | `id: u64` | `kv_len: u32` |
//! | 20 DECODER_TRUNCATE | `id: u64, len: u32` | empty |
//! | 21 DECODER_RESET | `id: u64` | empty |
//! | 22 DECODER_CLOSE | `id: u64` | empty |
//! | 23 CONTROL | `subcommand: u32`, path bytes (empty for clear) | empty |
//! | 24 DECISION_NEW | `{in_features, use_bias?, dropout_p?, weight_decay?, seed?, device?, threads?, budget?, numerics?}` | `id: u64, tensors: u32, budget: u64` |
//! | 25 DECISION_SCORE | `id: u64, {features}` | `n: u32, logits: [f32; n], probs: [f32; n]` |
//! | 26 DECISION_BCE_STEP | `id: u64, {features, labels_f32, sample_weights?, pos_weight?, lr?, weight_decay?}` | `step: u64, loss: f32` |
//! | 27 CALIBRATE_FIT | `{calibrator_kind, logits, labels_u32, ...}` | JSON string |
//! | 28 CALIBRATE_APPLY | `{calibrator_json, logits}` | `[f32]` probabilities |
//! | 29 CALIBRATE_REPORT | `{probs, labels_u32, num_bins?, binning?}` | report record |
//! | 30 THRESHOLD_SOLVE | `{probs, labels_u32, max_selective_risk?, min_coverage?, fp_cost?, fn_cost?, abstain_cost?, max_candidates?}` | `t_low: f32, t_high: f32, coverage: f64, selective_risk: f64, expected_cost: f64` |
//! | 31 THRESHOLD_EVAL | `{probs, labels_u32, t_low, t_high, fp_cost?, fn_cost?, abstain_cost?}` | evaluation metrics record |
//! | 32 DPO_OPEN | `id: u64, {lora_enabled?, lora_rank?, lora_alpha?, lora_dropout?, lora_targets?, dpo_beta?, lr?, weight_decay?, seed?}` | empty |
//! | 33 DPO_STEP | `id: u64, {chosen, rejected, prompt_len}` | `DpoStepMetrics` (64 bytes) |
//!
//! A new session's `budget` is the bytes its budget allows: the caller's
//! `budget` (or the default), or less when the device plan cut it to the
//! device's room (`crate::model::open`).
//!
//! `{...}` is a `crate::wire::Fields` option record. Each handler polls the
//! job's cancel flag before it starts, and a model op polls it before every
//! device op that cannot commit (`crate::gate`).

use gusset::{JobContext, JobOutput};

#[cfg(test)]
use std::sync::{atomic::AtomicBool, Arc};

#[cfg(test)]
use gusset::CallHeader;

use std::sync::Mutex;

use crate::gate::Check;
use crate::generate::{self, GEN_LOGITS};
use crate::{load, session, tokenize, train};

/// Constant `OP_LOAD`.
pub const OP_LOAD: u32 = 1;
/// Retired with the payload-only Step that computed a loss of the caller's
/// logits without a model. Not registered; the number is not reused.
pub const OP_STEP_RETIRED: u32 = 2;
/// Constant `OP_GENERATE`.
pub const OP_GENERATE: u32 = 3;
/// Constant `OP_FREE`.
pub const OP_FREE: u32 = 4;
// Opcode 5 (formerly test-only PANIC) is retired and not registered; tests
// trigger panics through gusset's opt-in diagnostic engine instead.
/// Constant `OP_NEW`.
pub const OP_NEW: u32 = 6;
/// Constant `OP_TRAIN_OPEN`.
pub const OP_TRAIN_OPEN: u32 = 7;
/// Constant `OP_TRAIN_STEP`.
pub const OP_TRAIN_STEP: u32 = 8;
/// Constant `OP_SAVE`.
pub const OP_SAVE: u32 = 9;
/// Constant `OP_RESUME`.
pub const OP_RESUME: u32 = 10;
/// Constant `OP_TOKENIZER`.
pub const OP_TOKENIZER: u32 = 11;
/// Constant `OP_TOKENIZE`.
pub const OP_TOKENIZE: u32 = 12;
/// Constant `OP_SAMPLE`.
pub const OP_SAMPLE: u32 = 13;
/// Constant `OP_INSPECT`.
pub const OP_INSPECT: u32 = 14;
/// Replace the process-wide memory ceiling every session budget draws from
/// ([`session::set_memory_ceiling`]). Refused for 0 and while any model is
/// open.
pub const OP_SET_MEMORY_CEILING: u32 = 15;
/// Read the host profile and the plan for a caller budget
/// (`crate::profile::profile_request`). Reads only.
pub const OP_SYSTEM_PROFILE: u32 = 16;
/// Open a persistent [`ojas_infer::DeviceDecoder`] on a session.
pub const OP_DECODER_OPEN: u32 = 17;
/// Advance or prefill a session's open decoder by one step.
pub const OP_DECODER_STEP: u32 = 18;
/// Query the current KV-cache length of a session's open decoder.
pub const OP_DECODER_LEN: u32 = 19;
/// Truncate a session's open decoder KV cache to a shorter length.
pub const OP_DECODER_TRUNCATE: u32 = 20;
/// Reset a session's open decoder KV cache to length 0 while keeping buffers.
pub const OP_DECODER_RESET: u32 = 21;
/// Close a session's open decoder and release its KV-cache memory.
pub const OP_DECODER_CLOSE: u32 = 22;
/// Execute a process-wide control-plane mutation (`set_model_root`,
/// `set_plugin_root`, `set_cuda_plugin`, `clear_cuda_plugin`) through the
/// gusset worker pool.
pub const OP_CONTROL: u32 = 23;
/// Initialize a new binary decision head session (`ojas_nn::BinaryDecisionHead`).
pub const OP_DECISION_NEW: u32 = 24;
/// Forward-score a feature batch through a binary decision session.
pub const OP_DECISION_SCORE: u32 = 25;
/// Run one exact BCE-with-logits + AdamW optimizer step on a binary decision session.
pub const OP_DECISION_BCE_STEP: u32 = 26;
/// Fit a post-hoc probability calibrator (temperature, Platt, or isotonic).
pub const OP_CALIBRATE_FIT: u32 = 27;
/// Apply a serialized post-hoc calibrator to logits.
pub const OP_CALIBRATE_APPLY: u32 = 28;
/// Compute ECE, MCE, Brier score, log-loss, and reliability bins.
pub const OP_CALIBRATE_REPORT: u32 = 29;
/// Solve an optimal dual-threshold selective-classification policy.
pub const OP_THRESHOLD_SOLVE: u32 = 30;
/// Evaluate a dual-threshold selective-classification policy.
pub const OP_THRESHOLD_EVAL: u32 = 31;
/// Open a DPO alignment trainer on an existing language-model session with
/// optional LoRA adapters.
pub const OP_DPO_OPEN: u32 = 32;
/// Run one DPO preference-pair optimization step.
pub const OP_DPO_STEP: u32 = 33;

/// Authoritative list of every opcode installed by [`install_engine`].
pub const OPCODES: [u32; 31] = [
    OP_LOAD,
    OP_GENERATE,
    OP_FREE,
    OP_NEW,
    OP_TRAIN_OPEN,
    OP_TRAIN_STEP,
    OP_SAVE,
    OP_RESUME,
    OP_TOKENIZER,
    OP_TOKENIZE,
    OP_SAMPLE,
    OP_INSPECT,
    OP_SET_MEMORY_CEILING,
    OP_SYSTEM_PROFILE,
    OP_DECODER_OPEN,
    OP_DECODER_STEP,
    OP_DECODER_LEN,
    OP_DECODER_TRUNCATE,
    OP_DECODER_RESET,
    OP_DECODER_CLOSE,
    OP_CONTROL,
    OP_DECISION_NEW,
    OP_DECISION_SCORE,
    OP_DECISION_BCE_STEP,
    OP_CALIBRATE_FIT,
    OP_CALIBRATE_APPLY,
    OP_CALIBRATE_REPORT,
    OP_THRESHOLD_SOLVE,
    OP_THRESHOLD_EVAL,
    OP_DPO_OPEN,
    OP_DPO_STEP,
];

/// Executes or returns install engine.
pub fn install_engine() -> Result<(), String> {
    static INSTALLED: Mutex<bool> = Mutex::new(false);
    let mut installed = INSTALLED
        .lock()
        .map_err(|_| "engine install lock poisoned".to_string())?;
    if *installed {
        return Ok(());
    }
    for op in OPCODES {
        gusset::register_engine(op, dispatch)?;
    }
    *installed = true;
    Ok(())
}

/// Errors cross unchanged. A kind prefix, when there is one, was added where
/// the typed error was produced (`crate::ojas_error`, `crate::kinded`).
pub fn dispatch(ctx: &JobContext, input: &[u8]) -> Result<JobOutput, String> {
    dispatch_bytes(ctx, input).map(stage)
}

/// The job's cancel check, owned so a model op can hold it for the call.
/// The message is gusset's own (`"cancelled: Explicit"`), which its Go side
/// maps to `context.Canceled`.
pub(crate) fn cancel_check(ctx: &JobContext) -> Check {
    let ctx = ctx.clone();
    Box::new(move || {
        ctx.check()
            .map_err(|reason| format!("cancelled: {reason:?}"))
    })
}

/// LOAD, NEW and RESUME's reply: the id, the parameter tensors, and the
/// session budget, which a device plan may have cut below the caller's.
pub(crate) fn session_result(session: session::Session) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&session.id.to_le_bytes());
    out.extend_from_slice(&session.tensors.to_le_bytes());
    out.extend_from_slice(&session.budget_bytes.to_le_bytes());
    out
}

/// Calls that allocate model-sized memory. Under critical memory pressure
/// they are refused before any work; FREE, SAVE and the queries still run,
/// so a host can always release memory and checkpoint.
const ALLOCATING_OPS: [u32; 18] = [
    OP_LOAD,
    OP_NEW,
    OP_TRAIN_OPEN,
    OP_TRAIN_STEP,
    OP_RESUME,
    OP_SAMPLE,
    OP_GENERATE,
    OP_DECODER_OPEN,
    OP_DECISION_NEW,
    OP_DECISION_SCORE,
    OP_DECISION_BCE_STEP,
    OP_CALIBRATE_FIT,
    OP_CALIBRATE_APPLY,
    OP_CALIBRATE_REPORT,
    OP_THRESHOLD_SOLVE,
    OP_THRESHOLD_EVAL,
    OP_DPO_OPEN,
    OP_DPO_STEP,
];

/// Refuse `opcode` when it allocates and the kernel reports critical
/// pressure: a run started then is among the next the OS kills, and a
/// training step's partial work is lost with the process. The trainer and
/// every session are left as they were.
pub(crate) fn admit(opcode: u32, pressure: ojas_device::MemoryPressure) -> Result<(), String> {
    if pressure == ojas_device::MemoryPressure::Critical && ALLOCATING_OPS.contains(&opcode) {
        return Err(crate::kinded(
            crate::ErrorKind::Pressure,
            format!(
                "memory pressure: opcode {opcode} refused: the system reports critical memory \
                 pressure; retry once it eases (Save and Free still run)"
            ),
        ));
    }
    Ok(())
}

fn dispatch_bytes(ctx: &JobContext, input: &[u8]) -> Result<Vec<u8>, String> {
    ctx.check()
        .map_err(|reason| format!("cancelled: {reason:?}"))?;
    if ALLOCATING_OPS.contains(&ctx.opcode()) {
        admit(ctx.opcode(), ojas_device::probe_pressure())?;
    }
    let check = cancel_check(ctx);
    match ctx.opcode() {
        OP_LOAD => load::load_request(input, check).map(session_result),
        OP_GENERATE => op_generate(input),
        OP_FREE => op_free(input),
        OP_NEW => load::new_request(input, check).map(session_result),
        OP_TRAIN_OPEN => train::open_request(input, check).map(|()| Vec::new()),
        OP_TRAIN_STEP => train::step_request(input, check).map(train::StepOut::to_bytes),
        OP_SAVE => train::save_request(input, check).map(|()| Vec::new()),
        OP_RESUME => train::resume_request(input, check).map(session_result),
        OP_TOKENIZER => tokenize::load_request(input, check).map(|()| Vec::new()),
        OP_TOKENIZE => tokenize::tokenize_request(input, check),
        OP_SAMPLE => generate::sample_request(input, check)
            .map(|ids| ids.iter().flat_map(|id| id.to_le_bytes()).collect()),
        OP_INSPECT => {
            let path = std::str::from_utf8(input).map_err(|_| "inspect: path is not utf-8")?;
            load::inspect(path).map(|n| n.to_le_bytes().to_vec())
        }
        OP_SET_MEMORY_CEILING => op_set_memory_ceiling(input),
        OP_SYSTEM_PROFILE => crate::profile::profile_request(input, check),
        OP_DECODER_OPEN => {
            generate::decoder_open_request(input, check).map(|cap| cap.to_le_bytes().to_vec())
        }
        OP_DECODER_STEP => generate::decoder_step_request(input, check),
        OP_DECODER_LEN => {
            generate::decoder_len_request(input, check).map(|len| len.to_le_bytes().to_vec())
        }
        OP_DECODER_TRUNCATE => {
            generate::decoder_truncate_request(input, check).map(|()| Vec::new())
        }
        OP_DECODER_RESET => generate::decoder_reset_request(input, check).map(|()| Vec::new()),
        OP_DECODER_CLOSE => generate::decoder_close_request(input, check).map(|()| Vec::new()),
        OP_CONTROL => crate::control::control_request(input, check),
        OP_DECISION_NEW => crate::decision::new_request(input, check).map(session_result),
        OP_DECISION_SCORE => crate::decision::score_request(input, check),
        OP_DECISION_BCE_STEP => crate::decision::bce_step_request(input, check)
            .map(crate::decision::DecisionStepOut::to_bytes),
        OP_CALIBRATE_FIT => crate::calibrate::fit_request(input, check),
        OP_CALIBRATE_APPLY => crate::calibrate::apply_request(input, check),
        OP_CALIBRATE_REPORT => crate::calibrate::report_request(input, check),
        OP_THRESHOLD_SOLVE => crate::calibrate::threshold_solve_request(input, check),
        OP_THRESHOLD_EVAL => crate::calibrate::threshold_eval_request(input, check),
        OP_DPO_OPEN => crate::dpo::open_request(input, check).map(|()| Vec::new()),
        OP_DPO_STEP => crate::dpo::step_request(input, check),
        other => Err(format!("unknown opcode {other}")),
    }
}

/// Results under 4 KiB stay `JobOutput::Bytes`. At or above that size the
/// bytes are copied into `BufferAlloc` (the stable allocator API, Rust 1.100)
/// and returned as `JobOutput::Allocated`; if that reservation is refused the
/// plain `Bytes` result is returned instead.
pub fn stage(bytes: Vec<u8>) -> JobOutput {
    if bytes.len() >= 4096 {
        let mut out: Vec<u8, gusset::BufferAlloc> = Vec::new_in(gusset::BufferAlloc);
        if out.try_reserve_exact(bytes.len()).is_ok() {
            out.extend_from_slice(&bytes);
            return JobOutput::from(out);
        }
    }
    JobOutput::from(bytes)
}

#[cfg(test)]
pub(crate) fn bytes_of(out: JobOutput) -> Vec<u8> {
    match out {
        JobOutput::Bytes(bytes) => bytes,
        JobOutput::Allocated(bytes) => bytes.to_vec(),
        _ => Vec::new(),
    }
}

fn op_free(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() != 8 {
        return Err("free: shape: payload must be one u64 id".to_string());
    }
    let id = crate::wire::Reader::new(input).u64()?;
    session::try_free(id)?;
    Ok(Vec::new())
}

fn op_set_memory_ceiling(input: &[u8]) -> Result<Vec<u8>, String> {
    if input.len() != 8 {
        return Err("memory ceiling: shape: payload must be one u64 byte count".to_string());
    }
    let bytes = crate::wire::Reader::new(input).u64()?;
    session::set_memory_ceiling(bytes)?;
    Ok(Vec::new())
}

/// `id: u64, mode: u32, n: u32, logits: [f32; n]`. Mode [`GEN_LOGITS`] is
/// the only mode; the model is not read, but the id must be live.
fn op_generate(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut r = crate::wire::Reader::new(input);
    let id = r.u64()?;
    session::require(id)?;
    match r.u32()? {
        GEN_LOGITS => {
            let n = usize::try_from(r.u32()?).map_err(|_| "generate: shape: n".to_string())?;
            let logits = r.values(n, f32::from_le_bytes)?;
            r.finish()?;
            // Admission already ran in `dispatch_bytes`; the bench's probe=0 arm is this call.
            generate::generate_argmax(&logits, false).map(|t| t.to_le_bytes().to_vec())
        }
        other => Err(format!("generate: shape: unknown mode {other}")),
    }
}

/// Used by the cancel test to build a context without a live pool.
#[cfg(test)]
pub(crate) fn context_for(opcode: u32, cancelled: bool) -> JobContext {
    context_with(opcode, Arc::new(AtomicBool::new(cancelled)))
}

/// A context whose cancel flag the test keeps.
#[cfg(test)]
pub(crate) fn context_with(opcode: u32, flag: Arc<AtomicBool>) -> JobContext {
    let header = CallHeader {
        reserved: opcode,
        ..CallHeader::default()
    };
    JobContext::new(header, flag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_opcode_5_is_refused() {
        assert!(!OPCODES.contains(&5));
        let ctx = context_for(5, false);
        let err = dispatch(&ctx, &[]).expect_err("opcode 5 must fail closed");
        assert_eq!(err, "unknown opcode 5");
    }
}
