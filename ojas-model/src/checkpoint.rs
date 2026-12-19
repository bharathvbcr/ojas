//! The checkpoint directory (`docs/framework-design.md` §4).
//!
//! | File | Content |
//! | :--- | :--- |
//! | [`MODEL_FILE`] | `F32` weights with nanolab names, in [`param_table`] order. Metadata: `ojas.spec`, `ojas.step`, `ojas.run`. [`crate::load_model`] reads it. |
//! | [`OPTIM_FILE`] | `muon.<name>`, `adam_m.<name>`, `adam_v.<name>` for every trained parameter, in table order. Metadata: `ojas.step`, `ojas.run`. |
//! | [`STATE_FILE`] | Checkpoint v1 with empty tensor sections. `rng_state` is [`SamplerRngState`] v1: the sampler is a keyed permutation, so its whole random state is the permutation's generator tag and its key, the config's `data_seed`. `config` is the JSON object `{"format","run","spec","train"}`. |
//!
//! [`Trainer::save`] builds the three files in a staging directory and
//! swaps it in with [`ojas_io::replace_dir_with_if`], after checking the
//! staging filesystem has room for all three. An existing target is replaced
//! only when it is empty or an earlier checkpoint (Finder's `.DS_Store`
//! excepted) ([`check_save_target`], run
//! under the replace lock): anything else is refused with nothing touched. Each tensor is read back
//! with one download and written before the next is read, so the host
//! holds one tensor at a time. A device tensor is deliberately not read
//! back in pieces: `Backend` has no ranged download, and the one-tensor
//! peak is charged to the budget and refused before the file exists
//! (`docs/checkpoint-v1.md`, "Device Tensors Are Not Streamed in Pieces").
//!
//! [`Trainer::resume_from`] runs [`ojas_io::recover_replaced_dir`], reads
//! the state file, opens both safetensors files, checks that step and run
//! agree across the three, that the saved train config and tokenizer hash
//! equal the caller's, that `rng_state` decodes as [`SamplerRngState`] v1
//! with the caller's `data_seed` (an empty state, as written before that
//! layout, is refused), and that the tensor names, dtypes and shapes are
//! exactly the expected ones. Only then are tensors streamed in, one at a
//! time, and the trainer built. A refusal leaves nothing behind.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::BufWriter;
use std::path::Path;
use std::sync::Arc;

use ojas_core::{Backend, BackendId, CheckpointV1, DType, OjasError, OptimizerCheckpoint, Tensor};
use ojas_data::{SamplerRngState, TokenBin};
use ojas_io::{
    checkpoint_file_len, quote, read_checkpoint_from, recover_replaced_dir, replace_dir_with_if,
    safetensors_file_len, write_checkpoint, IoError, SafeTensors, SafeTensorsWriter, StDtype,
    TensorSpec,
};
use ojas_train::recipe::OptimGroup;
use ojas_train::trainer::{TrainConfig, Trainer};

use crate::json::flat_object;
use crate::names::{param_table, ParamInfo};
use crate::spec::{ModelSpec, SPEC_METADATA_KEY};
use crate::trainer::{GptProviderConfig, GptStepProvider, Moments, Slot};

/// Weights file of a checkpoint directory.
pub const MODEL_FILE: &str = "model.safetensors";
/// Optimizer-moment file of a checkpoint directory.
pub const OPTIM_FILE: &str = "optim.safetensors";
/// Checkpoint v1 state file of a checkpoint directory.
pub const STATE_FILE: &str = "state.ojck";
/// Safetensors metadata key holding the completed step count, in decimal.
pub const STEP_METADATA_KEY: &str = "ojas.step";
/// Safetensors metadata key holding the run id.
pub const RUN_METADATA_KEY: &str = "ojas.run";
/// `format` of the state file's config object.
pub const STATE_FORMAT: &str = "ojas-train-v1";
/// Keys of the state file's config object, all strings, all required.
const STATE_KEYS: [&str; 4] = ["format", "run", "spec", "train"];

/// The state file holds no tensors; anything larger is refused unread.
const MAX_STATE_BYTES: u64 = 1 << 20;
/// Bytes converted to little-endian per write.
const LE_CHUNK: usize = 64 * 1024;

fn refuse(detail: String) -> OjasError {
    OjasError::OutOfRange {
        op: "Trainer::resume_from",
        detail,
    }
}

fn layout_error(detail: String) -> OjasError {
    OjasError::Shape {
        op: "Trainer::resume_from",
        detail,
    }
}

fn save_error(detail: String) -> OjasError {
    OjasError::OutOfRange {
        op: "Trainer::save",
        detail,
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Why [`crate::GptTrainerExt::save_polled`] wrote nothing.
#[derive(Debug)]
pub enum SaveError {
    /// The target exists and is neither empty nor an earlier checkpoint
    /// ([`check_save_target`]). Nothing was touched.
    TargetRefused(String),
    /// The caller's poll returned this message between two tensors, or just
    /// before the swap. The old directory is intact and no stage is left.
    Cancelled(String),
    /// Any other refusal or failure, as [`crate::GptTrainerExt::save`] reports it.
    Failed(OjasError),
}

impl SaveError {
    /// The error as [`crate::GptTrainerExt::save`] returns it.
    pub fn into_ojas(self) -> OjasError {
        match self {
            SaveError::TargetRefused(detail) | SaveError::Cancelled(detail) => save_error(detail),
            SaveError::Failed(e) => e,
        }
    }
}

impl From<OjasError> for SaveError {
    fn from(e: OjasError) -> Self {
        SaveError::Failed(e)
    }
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::TargetRefused(detail) | SaveError::Cancelled(detail) => f.write_str(detail),
            SaveError::Failed(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SaveError {}

/// The poll [`crate::GptTrainerExt::save_polled`] makes between tensors: `Err` carries
/// the caller's cancel message.
pub type SavePoll<'a> = &'a mut dyn FnMut() -> Result<(), String>;

/// The file Finder drops into a directory it has opened. [`check_save_target`]
/// lets it ride along, as a regular file only.
const FINDER_FILE: &str = ".DS_Store";

/// May `dir`, an existing directory, be replaced by a checkpoint? Only an
/// empty one, or one that holds [`STATE_FILE`] and nothing outside
/// {[`MODEL_FILE`], [`OPTIM_FILE`], [`STATE_FILE`]}, each a regular file.
/// Entries are judged without following links, and by exact name: on a
/// case-insensitive filesystem `STATE.OJCK` is still not `state.ojck`. A
/// symbolic link, a nested directory or any special file refuses, and so
/// does a directory that cannot be listed. One exception: a `.DS_Store` that
/// is a regular file (not a link or directory) is allowed beside the
/// checkpoint files and in an otherwise empty directory, since Finder adds
/// one to any directory it opens; it goes with the old directory. A
/// directory holding only `.DS_Store` counts as empty. At most five entries
/// are read.
///
/// [`crate::GptTrainerExt::save`] runs this under the replace lock, so no writer that
/// takes that lock can change the directory between this check and the swap.
pub fn check_save_target(dir: &Path) -> Result<(), String> {
    check_target_dir(dir, &[MODEL_FILE, OPTIM_FILE, STATE_FILE], STATE_FILE)
}

/// [`check_save_target`] for any checkpoint layout: `files` are the names it
/// may hold and `marker` the one of them that proves a directory is a
/// checkpoint. The adapter checkpoint ([`crate::qwen35::adapters`]) shares it.
pub(crate) fn check_target_dir(dir: &Path, files: &[&str], marker: &str) -> Result<(), String> {
    let what = dir.display();
    let listed = files.join(", ");
    let refuse = |why: String| {
        Err(format!(
            "{what}: {why}; SAVE replaces only an absent path, an empty directory or an \
             earlier checkpoint ({listed}) and left it as it was"
        ))
    };
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => return refuse(format!("the directory cannot be listed ({e})")),
    };
    let mut held = 0usize;
    let mut has_state = false;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => return refuse(format!("the directory cannot be listed ({e})")),
        };
        let name = entry.file_name();
        if name == OsStr::new(FINDER_FILE) {
            match entry.file_type() {
                Ok(kind) if kind.is_file() => continue,
                _ => return refuse(format!("{FINDER_FILE} in it is not a regular file")),
            }
        }
        if !files.iter().any(|f| name == OsStr::new(f)) {
            return refuse(format!(
                "it is not a checkpoint directory: it holds {:?}",
                name.to_string_lossy()
            ));
        }
        match entry.file_type() {
            Ok(kind) if kind.is_file() => {}
            Ok(_) => {
                return refuse(format!(
                    "{:?} in it is not a regular file",
                    name.to_string_lossy()
                ))
            }
            Err(e) => return refuse(format!("{:?} cannot be inspected ({e})", name)),
        }
        has_state |= name == OsStr::new(marker);
        held += 1;
    }
    if held > 0 && !has_state {
        return refuse(format!(
            "it is not a checkpoint directory: it has no {marker}"
        ));
    }
    Ok(())
}

/// The optimizer tensors of one parameter, by its table row. The trainer
/// builds its moments from the same `(trains, group)` pair.
enum MomentNames {
    Frozen,
    Muon(String),
    AdamW(String, String),
}

impl MomentNames {
    fn of(info: &ParamInfo) -> Self {
        match (info.trains, info.group) {
            (false, _) => Self::Frozen,
            (true, OptimGroup::MuonMatrix) => Self::Muon(format!("muon.{}", info.name)),
            (true, OptimGroup::AdamEmbedding | OptimGroup::AdamVector) => Self::AdamW(
                format!("adam_m.{}", info.name),
                format!("adam_v.{}", info.name),
            ),
        }
    }

    fn names(&self) -> Vec<&str> {
        match self {
            Self::Frozen => Vec::new(),
            Self::Muon(n) => vec![n],
            Self::AdamW(m, v) => vec![m, v],
        }
    }
}

/// The state file's `config`: the run id, the spec and the train config.
fn state_config(
    run: &str,
    spec_json: &str,
    provider_cfg: &GptProviderConfig,
    train_cfg: &TrainConfig,
) -> String {
    format!(
        "{{\"format\":{},\"run\":{},\"spec\":{},\"train\":{}}}",
        quote(STATE_FORMAT),
        quote(run),
        quote(spec_json),
        quote(&provider_cfg.to_json(train_cfg))
    )
}

/// A parsed [`state_config`].
#[derive(Debug, PartialEq)]
struct SavedConfig {
    run: String,
    spec: String,
    train: String,
}

impl SavedConfig {
    /// Exactly the four string keys of [`state_config`], `format` equal to
    /// [`STATE_FORMAT`] and a well-formed run id.
    fn parse(bytes: &[u8]) -> Result<Self, OjasError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| refuse(format!("state config is not UTF-8: {e}")))?;
        let io = |e: IoError| refuse(format!("state config: {}", e.detail()));
        let root = flat_object(text, bytes.len(), &STATE_KEYS).map_err(io)?;
        let take = |key: &str| root.get_str(key).map(str::to_string).map_err(io);
        let format = take("format")?;
        let run = take("run")?;
        let spec = take("spec")?;
        let train = take("train")?;
        if format != STATE_FORMAT {
            return Err(refuse(format!(
                "state format {format:?}, expected {STATE_FORMAT:?}"
            )));
        }
        if !is_run_id(&run) {
            return Err(refuse(format!(
                "run id {run:?} is not 16 lowercase hex digits"
            )));
        }
        Ok(Self { run, spec, train })
    }
}

fn is_run_id(run: &str) -> bool {
    run.len() == 16 && run.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Open `path` read-only without following a final-component symlink
/// ([`ojas_io::open_nofollow`]: also refuses anything but a regular file).
fn open_nofollow(path: &Path) -> Result<File, OjasError> {
    ojas_io::open_nofollow(path).map_err(|e| refuse(e.detail().to_string()))
}

/// The state file, decoded, with every field the directory layout leaves
/// empty checked empty and `rng_state` decoded. The state cap is checked on
/// the open file's length before anything is read.
fn read_state(path: &Path) -> Result<(CheckpointV1, SamplerRngState), OjasError> {
    let what = path.display();
    let file = open_nofollow(path)?;
    let len = file
        .metadata()
        .map_err(|e| refuse(format!("{what}: {e}")))?
        .len();
    if len > MAX_STATE_BYTES {
        return Err(refuse(format!(
            "{what}: larger than the {MAX_STATE_BYTES}-byte state cap"
        )));
    }
    let state =
        read_checkpoint_from(file).map_err(|e| refuse(format!("{what}: {}", e.detail())))?;
    let opt = &state.optimizer;
    let sections = [
        ("weights", state.weights.len()),
        ("muon_momentum", opt.muon_momentum.len()),
        ("adamw_first_moment", opt.adamw_first_moment.len()),
        ("adamw_second_moment", opt.adamw_second_moment.len()),
    ];
    if let Some((name, n)) = sections.iter().find(|(_, n)| *n != 0) {
        return Err(refuse(format!(
            "{what}: {name} has {n} entries; the directory layout keeps it empty"
        )));
    }
    let rng = SamplerRngState::decode(&state.rng_state)
        .map_err(|e| refuse(format!("{what}: {}", e.detail())))?;
    Ok((state, rng))
}

fn open_tensors(path: &Path) -> Result<SafeTensors<'static>, OjasError> {
    let file = open_nofollow(path)?;
    SafeTensors::from_file(file).map_err(|e| refuse(format!("{}: {}", path.display(), e.detail())))
}

/// `file`'s metadata is exactly `expected`.
fn check_metadata(
    what: &str,
    file: &SafeTensors<'_>,
    expected: &[(&str, &str)],
) -> Result<(), OjasError> {
    let found = file.metadata();
    for (key, want) in expected {
        match found.get(*key) {
            Some(got) if got == want => {}
            Some(got) => {
                return Err(refuse(format!(
                    "{what}: {key} is {got:?}, the state file says {want:?}"
                )))
            }
            None => return Err(refuse(format!("{what}: no {key:?} in the metadata"))),
        }
    }
    if found.len() != expected.len() {
        let extra: Vec<&String> = found
            .keys()
            .filter(|k| !expected.iter().any(|(e, _)| e == k))
            .collect();
        return Err(refuse(format!("{what}: unexpected metadata {extra:?}")));
    }
    Ok(())
}

/// `file` holds exactly the tensors `expected`, each `F32` with its shape.
fn check_layout(
    what: &str,
    file: &SafeTensors<'_>,
    expected: &[(&str, &[usize])],
) -> Result<(), OjasError> {
    for (name, shape) in expected {
        let info = file
            .info(name)
            .map_err(|_| layout_error(format!("{what}: missing tensor {name:?}")))?;
        if info.dtype != StDtype::F32 {
            return Err(layout_error(format!(
                "{what}: {name} is {:?}, expected F32",
                info.dtype
            )));
        }
        let same = info.shape.len() == shape.len()
            && info
                .shape
                .iter()
                .zip(shape.iter())
                .all(|(&a, &b)| a == b as u64);
        if !same {
            return Err(layout_error(format!(
                "{what}: {name} has shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
    }
    let count = file.names().count();
    if count != expected.len() {
        let extra: Vec<&str> = file
            .names()
            .filter(|n| !expected.iter().any(|(e, _)| e == n))
            .collect();
        return Err(layout_error(format!(
            "{what}: unexpected tensors {extra:?}"
        )));
    }
    Ok(())
}

/// Each tensor's shape in `u64`, for [`f32_specs`].
fn shapes_of(tensors: &[(&str, &Tensor)]) -> Vec<Vec<u64>> {
    tensors
        .iter()
        .map(|(_, t)| t.shape().iter().map(|&d| d as u64).collect())
        .collect()
}

/// The `F32` safetensors declarations of `tensors`, shapes from [`shapes_of`].
fn f32_specs<'a>(tensors: &[(&'a str, &Tensor)], shapes: &'a [Vec<u64>]) -> Vec<TensorSpec<'a>> {
    tensors
        .iter()
        .zip(shapes)
        .map(|((name, _), shape)| TensorSpec {
            name,
            dtype: StDtype::F32,
            shape,
        })
        .collect()
}

/// Length of the file [`write_tensors`] writes for `tensors` and `metadata`.
fn tensors_file_len(
    tensors: &[(&str, &Tensor)],
    metadata: &[(&str, &str)],
) -> Result<u64, OjasError> {
    let shapes = shapes_of(tensors);
    safetensors_file_len(&f32_specs(tensors, &shapes), metadata)
        .map_err(|e| save_error(e.detail().to_string()))
}

/// Disk space allowed per checkpoint file on top of its length, for the
/// filesystem rounding it up to whole blocks and for its directory entry.
/// A mebibyte covers every block size in use.
const DISK_SLACK_PER_FILE: u64 = 1 << 20;

/// The directory [`replace_dir_with`] stages `dir` in: its parent, or `.`
/// for a bare name.
fn staging_parent(dir: &Path) -> &Path {
    match dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Fold for [`write_tensors`]: streams a lent `F32` window straight into the
/// safetensors writer in bounded `LE_CHUNK` byte pieces without staging the
/// whole tensor on the host.
struct WriteF32Tensor {
    writer: SafeTensorsWriter<BufWriter<File>>,
    le: Vec<u8>,
    name: String,
    what: String,
}

impl ojas_core::HostFold for WriteF32Tensor {
    fn fold(&mut self, _: usize, window: ojas_core::HostSlice<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSlice::F32(slice) = window else {
            return Err(OjasError::Dtype {
                op: "Trainer::save",
                expected: DType::F32,
                got: window.dtype(),
            });
        };
        for piece in slice.chunks(LE_CHUNK / 4) {
            self.le.clear();
            for x in piece {
                self.le.extend_from_slice(&x.to_le_bytes());
            }
            self.writer
                .write(&self.name, &self.le)
                .map_err(|e| save_error(format!("{}: {}", self.what, e.detail())))?;
        }
        Ok(())
    }
}

/// Source for [`Trainer::resume_from`]: streams one `F32` tensor from an open
/// safetensors file in bounded `LE_CHUNK` pieces, checks finiteness, and writes
/// straight into the backend's storage via [`ojas_core::upload_from`].
struct CheckpointF32Source {
    file: Arc<SafeTensors<'static>>,
    what: &'static str,
    name: String,
}

impl ojas_core::HostSource for CheckpointF32Source {
    fn write(&mut self, sink: &mut ojas_core::HostSink<'_>) -> Result<(), OjasError> {
        let ojas_core::HostSink::F32(s) = sink else {
            return Err(OjasError::Dtype {
                op: "Trainer::resume_from",
                expected: DType::F32,
                got: sink.dtype(),
            });
        };
        let total_bytes = s
            .capacity()
            .checked_mul(4)
            .ok_or_else(|| OjasError::OutOfRange {
                op: "Trainer::resume_from",
                detail: "tensor byte length overflows".to_string(),
            })?;
        let mut buf = vec![0u8; LE_CHUNK.min(total_bytes)];
        let mut offset = 0usize;
        while offset < total_bytes {
            let n = buf.len().min(total_bytes - offset);
            self.file
                .read_into(&self.name, offset as u64, &mut buf[..n])
                .map_err(|e| refuse(format!("{}: {}", self.what, e.detail())))?;
            let (chunks, _) = buf[..n].as_chunks::<4>();
            if chunks.iter().any(|&b| !f32::from_le_bytes(b).is_finite()) {
                return Err(OjasError::NonFinite {
                    op: "Trainer::resume_from",
                });
            }
            s.extend(chunks.iter().map(|&b| f32::from_le_bytes(b)));
            offset += n;
        }
        Ok(())
    }
}

/// Write `tensors` as `F32` safetensors at `path`: each one lent via
/// [`ojas_core::lend`] (in place on CPU and Metal; checked download elsewhere)
/// and written in little-endian pieces of [`LE_CHUNK`] bytes.
fn write_tensors<B: Backend + ?Sized>(
    backend: &B,
    path: &Path,
    tensors: &[(&str, &Tensor)],
    metadata: &[(&str, &str)],
    poll: SavePoll<'_>,
) -> Result<(), SaveError> {
    let what = path.display();
    let io = |e: IoError| save_error(format!("{what}: {}", e.detail()));
    let shapes = shapes_of(tensors);
    let specs = f32_specs(tensors, &shapes);
    // Backends without in-place lend fall back to downloading one device tensor
    // at a time into charged host memory; refuse before the file is created
    // when the largest cannot fit.
    if !matches!(backend.id(), BackendId::Cpu | BackendId::Metal) {
        let mut largest = 0u64;
        for (_, tensor) in tensors.iter().filter(|(_, t)| t.device().is_some()) {
            let bytes = (tensor.num_elements()? as u64).saturating_mul(4);
            largest = largest.max(bytes);
        }
        backend.budget().check_room(largest)?;
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| save_error(format!("{what}: {e}")))?;
    let mut fold = WriteF32Tensor {
        writer: SafeTensorsWriter::new(BufWriter::new(file), &specs, metadata).map_err(io)?,
        le: Vec::with_capacity(LE_CHUNK),
        name: String::new(),
        what: what.to_string(),
    };
    for (name, tensor) in tensors {
        poll().map_err(SaveError::Cancelled)?;
        if tensor.dtype() != DType::F32 {
            return Err(OjasError::Dtype {
                op: "Trainer::save",
                expected: DType::F32,
                got: tensor.dtype(),
            }
            .into());
        }
        fold.name.clear();
        fold.name.push_str(name);
        let (returned, _) = ojas_core::lend(backend, &[tensor], fold)?;
        fold = returned;
    }
    fold.writer
        .finish()
        .map_err(io)?
        .into_inner()
        .map_err(|e| save_error(format!("{what}: {}", e.error())))?;
    Ok(())
}

/// Resume a unified [`Trainer<GptStepProvider<B>>`] from the Checkpoint v1
/// directory `dir` written by [`crate::GptTrainerExt::save`].
pub fn resume_gpt_trainer<B: Backend>(
    backend: B,
    dir: &Path,
    bin: TokenBin,
    provider_cfg: GptProviderConfig,
    train_cfg: TrainConfig,
) -> Result<Trainer<GptStepProvider<B>>, OjasError> {
    let provider = GptStepProvider::resume_from(backend, dir, bin, provider_cfg, &train_cfg)?;
    Ok(Trainer::new(provider, train_cfg))
}

impl<B: Backend> GptStepProvider<B> {
    /// Write the checkpoint directory `dir`, replacing an earlier one whole
    /// (see the module docs).
    pub fn save(&self, dir: &Path, cfg: &TrainConfig) -> Result<(), OjasError> {
        self.save_with_free_space(dir, cfg, ojas_device::available_disk_bytes)
    }

    /// [`Self::save`] that calls `poll` before each tensor is downloaded and
    /// once more before the swap.
    pub fn save_polled(
        &self,
        dir: &Path,
        cfg: &TrainConfig,
        poll: SavePoll<'_>,
    ) -> Result<(), SaveError> {
        self.save_inner(dir, cfg, ojas_device::available_disk_bytes, poll)
    }

    /// [`Self::save`] with the free-space probe passed in.
    fn save_with_free_space(
        &self,
        dir: &Path,
        cfg: &TrainConfig,
        free: impl FnOnce(&Path) -> std::io::Result<u64>,
    ) -> Result<(), OjasError> {
        self.save_inner(dir, cfg, free, &mut || Ok(()))
            .map_err(SaveError::into_ojas)
    }

    fn save_inner(
        &self,
        dir: &Path,
        cfg: &TrainConfig,
        free: impl FnOnce(&Path) -> std::io::Result<u64>,
        poll: SavePoll<'_>,
    ) -> Result<(), SaveError> {
        if self.lora.is_some() {
            return Err(SaveError::Failed(OjasError::Unsupported {
                op: "save_polled",
                detail: "dense checkpoint save on a LoRA trainer".into(),
            }));
        }
        self.ready_settled()?;
        let backend = self.tape.backend();
        let step = self.step.to_string();
        let spec_json = self.spec.to_json()?;
        let model: Vec<(&str, &Tensor)> = self
            .slots
            .iter()
            .map(|s| (s.info.name.as_str(), &s.value))
            .collect();
        let mut moment_names = Vec::new();
        for slot in &self.slots {
            moment_names.push(MomentNames::of(&slot.info));
        }
        let mut optim: Vec<(&str, &Tensor)> = Vec::new();
        for (slot, names) in self.slots.iter().zip(&moment_names) {
            let tensors: Vec<&Tensor> = match &slot.moments {
                Moments::Frozen => Vec::new(),
                Moments::Muon { momentum } => vec![momentum],
                Moments::AdamW { m, v } => vec![m, v],
            };
            let names = names.names();
            if names.len() != tensors.len() {
                return Err(save_error(format!(
                    "{}: optimizer state disagrees with its table row",
                    slot.info.name
                ))
                .into());
            }
            optim.extend(names.into_iter().zip(tensors));
        }
        let state = CheckpointV1 {
            config: state_config(&self.run, &spec_json, &self.provider_cfg, cfg).into_bytes(),
            tokenizer_hash: cfg.tokenizer_hash,
            git_sha: cfg.git_sha,
            weights: Vec::new(),
            optimizer: OptimizerCheckpoint::default(),
            step: self.step,
            rng_state: SamplerRngState { seed: cfg.seed }.encode().to_vec(),
            data_cursor: self.cursor,
            shard_digest: (!self.shard_digest.is_empty()).then(|| self.shard_digest.clone()),
        };
        let model_meta = [
            (SPEC_METADATA_KEY, spec_json.as_str()),
            (STEP_METADATA_KEY, step.as_str()),
            (RUN_METADATA_KEY, self.run.as_str()),
        ];
        let optim_meta = [
            (STEP_METADATA_KEY, step.as_str()),
            (RUN_METADATA_KEY, self.run.as_str()),
        ];
        let lens = [
            tensors_file_len(&model, &model_meta)?,
            tensors_file_len(&optim, &optim_meta)?,
            checkpoint_file_len(&state)
                .map_err(|e| save_error(format!("{STATE_FILE}: {}", e.detail())))?,
        ];
        let need = lens
            .iter()
            .try_fold(0u64, |n, &len| {
                n.checked_add(len)?.checked_add(DISK_SLACK_PER_FILE)
            })
            .ok_or_else(|| save_error("checkpoint size overflows u64".to_string()))?;
        let parent = staging_parent(dir);
        let have = free(parent).map_err(|e| {
            save_error(format!(
                "{}: free disk space could not be read ({e}); nothing was written",
                parent.display()
            ))
        })?;
        if have < need {
            return Err(save_error(format!(
                "{}: the checkpoint needs {need} bytes ({} + {} + {} plus \
                 {DISK_SLACK_PER_FILE} per file), {have} are free; nothing was written",
                parent.display(),
                lens[0],
                lens[1],
                lens[2]
            ))
            .into());
        }
        // `replace_dir_with_if` takes `IoError`s; the trainer's own error is
        // kept here and returned as it was.
        let failed: RefCell<Option<SaveError>> = RefCell::new(None);
        let keep = |e: SaveError| {
            let detail = e.to_string();
            *failed.borrow_mut() = Some(e);
            IoError::new(detail)
        };
        let poll = RefCell::new(poll);
        let swapped = replace_dir_with_if(
            dir,
            |existing| check_save_target(existing).map_err(|d| keep(SaveError::TargetRefused(d))),
            |stage| {
                let mut poll = poll.borrow_mut();
                let written = write_tensors(
                    backend,
                    &stage.join(MODEL_FILE),
                    &model,
                    &model_meta,
                    &mut **poll,
                )
                .and_then(|()| {
                    write_tensors(
                        backend,
                        &stage.join(OPTIM_FILE),
                        &optim,
                        &optim_meta,
                        &mut **poll,
                    )
                })
                .and_then(|()| {
                    write_checkpoint(&stage.join(STATE_FILE), &state)
                        .map_err(|e| save_error(format!("{STATE_FILE}: {}", e.detail())).into())
                })
                .and_then(|()| (**poll)().map_err(SaveError::Cancelled));
                written.map_err(keep)
            },
        );
        match (swapped, failed.into_inner()) {
            (Ok(()), _) => Ok(()),
            (Err(_), Some(err)) => Err(err),
            (Err(e), None) => Err(save_error(e.detail().to_string()).into()),
        }
    }

    /// A provider restored from the checkpoint directory `dir` written by
    /// [`Self::save`], continuing the same run on `backend` over `bin`.
    pub fn resume_from(
        backend: B,
        dir: &Path,
        bin: TokenBin,
        provider_cfg: GptProviderConfig,
        train_cfg: &TrainConfig,
    ) -> Result<Self, OjasError> {
        recover_replaced_dir(dir).map_err(|e| refuse(e.detail().to_string()))?;
        let (state, rng) = read_state(&dir.join(STATE_FILE))?;
        let saved = SavedConfig::parse(&state.config)?;
        let train = provider_cfg.to_json(train_cfg);
        if saved.train != train {
            return Err(refuse(format!(
                "the saved train config {} differs from the caller's {train}",
                saved.train
            )));
        }
        if rng.seed != train_cfg.seed {
            return Err(refuse(format!(
                "rng_state seed {} differs from the caller's data_seed {}",
                rng.seed, train_cfg.seed
            )));
        }
        if state.tokenizer_hash != train_cfg.tokenizer_hash {
            return Err(refuse(
                "the saved tokenizer hash differs from the caller's".to_string(),
            ));
        }
        let spec = ModelSpec::from_json(&saved.spec)?;
        let saved_digest = match state.shard_digest.as_deref() {
            Some(d) if !d.is_empty() => d,
            _ => {
                return Err(refuse(
                    "the saved checkpoint has no shard_digest; unverified resume refused"
                        .to_string(),
                ));
            }
        };
        let (sampler, actual_digest) =
            Self::check_setup(&spec, &provider_cfg, train_cfg, &bin, state.data_cursor)?;
        if !constant_time_eq(saved_digest.as_bytes(), actual_digest.as_bytes()) {
            return Err(refuse(format!(
                "the saved shard_digest {saved_digest} differs from the token bin's {actual_digest}"
            )));
        }
        let model = Arc::new(open_tensors(&dir.join(MODEL_FILE))?);
        let optim = Arc::new(open_tensors(&dir.join(OPTIM_FILE))?);
        let step = state.step.to_string();
        check_metadata(
            MODEL_FILE,
            &model,
            &[
                (SPEC_METADATA_KEY, &saved.spec),
                (STEP_METADATA_KEY, &step),
                (RUN_METADATA_KEY, &saved.run),
            ],
        )?;
        check_metadata(
            OPTIM_FILE,
            &optim,
            &[(STEP_METADATA_KEY, &step), (RUN_METADATA_KEY, &saved.run)],
        )?;
        let table = param_table(&spec)?;
        let moment_names: Vec<MomentNames> = table.iter().map(MomentNames::of).collect();
        let weights: Vec<(&str, &[usize])> = table
            .iter()
            .map(|i| (i.name.as_str(), i.shape.as_slice()))
            .collect();
        let moments: Vec<(&str, &[usize])> = table
            .iter()
            .zip(&moment_names)
            .flat_map(|(i, n)| n.names().into_iter().map(|n| (n, i.shape.as_slice())))
            .collect();
        check_layout(MODEL_FILE, &model, &weights)?;
        check_layout(OPTIM_FILE, &optim, &moments)?;

        let budget = backend.budget().clone();
        // Every tensor below is charged as it is read; refuse before the
        // first read when the whole state cannot fit.
        budget.check_room(crate::trainer::state_bytes(
            &table,
            &spec,
            provider_cfg.seq_len,
        )?)?;
        Self::preflight_backend(&backend, &spec)?;
        // Each tensor is streamed in bounded chunks straight into `backend`'s
        // storage via `ojas_core::upload_from` (`SourceRoute::Direct` on CPU
        // and Metal; staged fallback elsewhere) and scanned for finiteness
        // before any trainer exists (ft-9c13f472 D9).
        let read =
            |file: &Arc<SafeTensors<'static>>, what: &'static str, name: &str, shape: &[usize]| {
                let source = CheckpointF32Source {
                    file: Arc::clone(file),
                    what,
                    name: name.to_string(),
                };
                ojas_core::upload_from(&backend, shape, DType::F32, source).map(|(t, _)| t)
            };
        let mut slots = Vec::with_capacity(table.len());
        for (info, names) in table.into_iter().zip(moment_names) {
            let value = read(&model, MODEL_FILE, &info.name, &info.shape)?;
            let moments = match names {
                MomentNames::Frozen => Moments::Frozen,
                MomentNames::Muon(n) => Moments::Muon {
                    momentum: read(&optim, OPTIM_FILE, &n, &info.shape)?,
                },
                MomentNames::AdamW(m, v) => Moments::AdamW {
                    m: read(&optim, OPTIM_FILE, &m, &info.shape)?,
                    v: read(&optim, OPTIM_FILE, &v, &info.shape)?,
                },
            };
            slots.push(Slot::new(info, value, moments));
        }
        Self::assemble(
            backend,
            spec,
            provider_cfg,
            Some((bin, sampler, train_cfg.grad_accum as usize)),
            slots,
            state.step,
            state.data_cursor,
            saved.run,
            actual_digest,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::{gpt_train_config, gpt_trainer, GptTrainerExt};
    use ojas_train::recipe::OptimizerRecipe;
    use ojas_train::schedule::LrSchedule;

    fn cfgs() -> (GptProviderConfig, TrainConfig) {
        (
            GptProviderConfig::new(4, 16),
            gpt_train_config(2, 7, LrSchedule::wsd(2, 40, 0.2).unwrap()),
        )
    }

    #[test]
    fn the_train_config_is_flat_json_that_tells_every_field_apart() {
        let (base_p, base_t) = cfgs();
        let root = ojas_io::parse_json(&base_p.to_json(&base_t)).unwrap();
        let fields = root.as_object().unwrap();
        let keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "accum",
                "adam_lr",
                "batch",
                "chunk_cols",
                "chunk_rows",
                "data_seed",
                "decay_frac",
                "grad_clip",
                "ignore",
                "ignore_index",
                "matrix_lr",
                "on_nonfinite",
                "schedule",
                "seq_len",
                "total_steps",
                "warmup_steps"
            ]
        );
        let cosine = LrSchedule::cosine(2, 40).unwrap();
        let variants: Vec<(GptProviderConfig, TrainConfig)> = vec![
            (
                base_p,
                TrainConfig {
                    grad_accum: 3,
                    ..base_t.clone()
                },
            ),
            (
                base_p,
                TrainConfig {
                    optimizer: OptimizerRecipe::hybrid(
                        crate::NANOLAB_MATRIX_LR,
                        6.000000000000001e-4,
                    ),
                    ..base_t.clone()
                },
            ),
            (GptProviderConfig { batch: 5, ..base_p }, base_t.clone()),
            (
                GptProviderConfig {
                    chunk: ojas_core::CeChunk {
                        rows: 1024,
                        cols: 8191,
                    },
                    ..base_p
                },
                base_t.clone(),
            ),
            (
                GptProviderConfig {
                    chunk: ojas_core::CeChunk {
                        rows: 1023,
                        cols: 8192,
                    },
                    ..base_p
                },
                base_t.clone(),
            ),
            (
                base_p,
                TrainConfig {
                    seed: 8,
                    ..base_t.clone()
                },
            ),
            (
                base_p,
                TrainConfig {
                    schedule: LrSchedule::wsd(2, 40, 0.25).unwrap(),
                    ..base_t.clone()
                },
            ),
            (
                base_p,
                TrainConfig {
                    max_grad_norm: f64::from(0.1f32),
                    ..base_t.clone()
                },
            ),
            (
                GptProviderConfig {
                    ignore_index: Some(0),
                    ..base_p
                },
                base_t.clone(),
            ),
            (
                GptProviderConfig {
                    ignore_index: Some(1),
                    ..base_p
                },
                base_t.clone(),
            ),
            (
                base_p,
                TrainConfig {
                    optimizer: OptimizerRecipe::hybrid(0.02, crate::NANOLAB_ADAM_LR),
                    ..base_t.clone()
                },
            ),
            (
                base_p,
                TrainConfig {
                    on_nonfinite: crate::NonFinitePolicy::SkipBatch,
                    ..base_t.clone()
                },
            ),
            (
                base_p,
                TrainConfig {
                    schedule: cosine,
                    ..base_t.clone()
                },
            ),
            (
                GptProviderConfig {
                    seq_len: 8,
                    ..base_p
                },
                base_t.clone(),
            ),
            (
                base_p,
                TrainConfig {
                    schedule: LrSchedule::wsd(2, 41, 0.2).unwrap(),
                    ..base_t.clone()
                },
            ),
            (
                base_p,
                TrainConfig {
                    schedule: LrSchedule::wsd(3, 40, 0.2).unwrap(),
                    ..base_t.clone()
                },
            ),
            (
                GptProviderConfig {
                    autocast: ojas_core::AutocastMode::Bf16,
                    ..base_p
                },
                base_t.clone(),
            ),
        ];
        let bf16 = GptProviderConfig {
            autocast: ojas_core::AutocastMode::Bf16,
            ..base_p
        };
        assert!(
            bf16.to_json(&base_t)
                .contains("\"adam_lr\":0.0006,\"autocast\":\"bf16\",\"batch\":4,"),
            "{}",
            bf16.to_json(&base_t)
        );
        let mut texts = vec![base_p.to_json(&base_t)];
        for (vp, vt) in variants {
            let text = vp.to_json(&vt);
            ojas_io::parse_json(&text).unwrap();
            assert!(!texts.contains(&text), "{text}");
            texts.push(text);
        }
        let other = TrainConfig {
            tokenizer_hash: [1; 32],
            git_sha: [2; 20],
            ..base_t.clone()
        };
        assert_eq!(base_p.to_json(&other), base_p.to_json(&base_t));
        assert!(base_p
            .to_json(&TrainConfig {
                max_grad_norm: f64::from(0.1f32),
                ..base_t
            })
            .contains("\"grad_clip\":0.1,"));
    }

    #[test]
    fn the_state_config_round_trips_and_refuses_anything_else() {
        let (p, t) = cfgs();
        let spec = ModelSpec::tiny().to_json().unwrap();
        let text = state_config("0123456789abcdef", &spec, &p, &t);
        let saved = SavedConfig::parse(text.as_bytes()).unwrap();
        assert_eq!(
            saved,
            SavedConfig {
                run: "0123456789abcdef".to_string(),
                spec: spec.clone(),
                train: p.to_json(&t),
            }
        );
        let q = |s: &str| quote(s);
        let bad = [
            state_config("0123456789ABCDEF", &spec, &p, &t),
            state_config("0123456789abcde", &spec, &p, &t),
            state_config("0123456789abcdef0", &spec, &p, &t),
            state_config("0123456789abcdeg", &spec, &p, &t),
            text.replace(STATE_FORMAT, "ojas-train-v2"),
            format!(
                "{{\"format\":{},\"run\":{},\"spec\":{}}}",
                q(STATE_FORMAT),
                q("0123456789abcdef"),
                q(&spec)
            ),
            format!("{},\"extra\":\"x\"}}", &text[..text.len() - 1]),
            text.replace("\"format\"", "\"formats\""),
            format!(
                "{{\"format\":{},\"run\":{},\"spec\":{},\"train\":7}}",
                q(STATE_FORMAT),
                q("0123456789abcdef"),
                q(&spec)
            ),
        ];
        for b in bad {
            assert!(SavedConfig::parse(b.as_bytes()).is_err(), "{b}");
        }
        assert!(SavedConfig::parse(&[0xff, 0xfe]).is_err());
    }

    /// A scratch directory, removed with everything in it on drop.
    struct Root(std::path::PathBuf);

    impl Drop for Root {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Every entry under `root` (not following links) with its file bytes.
    fn listing(root: &Path) -> Vec<(std::path::PathBuf, Option<Vec<u8>>)> {
        let mut paths: Vec<_> = std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        paths.sort();
        let mut out = Vec::new();
        for path in paths {
            if std::fs::symlink_metadata(&path).unwrap().is_dir() {
                out.push((path.clone(), None));
                out.extend(listing(&path));
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.push((path, Some(bytes)));
            }
        }
        out
    }

    #[test]
    fn save_refuses_before_writing_when_the_disk_cannot_hold_it() {
        let root = Root(
            std::env::temp_dir().join(format!("ojas-model-free-space-{}", std::process::id())),
        );
        std::fs::create_dir_all(&root.0).unwrap();
        let tokens = root.0.join("tokens.bin");
        let bytes: Vec<u8> = (0..20_000u32)
            .flat_map(|i| ((i % 256) as u16).to_le_bytes())
            .collect();
        std::fs::write(&tokens, bytes).unwrap();
        let bin = TokenBin::open_headerless(&tokens).unwrap();
        let budget = ojas_core::Budget::new(1 << 30);
        let params = crate::init_params(&ModelSpec::tiny(), 5, &budget).unwrap();
        let backend = ojas_cpu::CpuBackend::new(budget);
        let (p, tc) = cfgs();
        let t = gpt_trainer(backend, ModelSpec::tiny(), &params, bin, p, tc.clone()).unwrap();

        // The exact lengths, from a save with room to spare.
        let ckpt = root.0.join("ckpt");
        t.provider()
            .save_with_free_space(&ckpt, &tc, |_| Ok(u64::MAX))
            .unwrap();
        let written: u64 = [MODEL_FILE, OPTIM_FILE, STATE_FILE]
            .iter()
            .map(|f| std::fs::metadata(ckpt.join(f)).unwrap().len())
            .sum();
        let need = written + 3 * DISK_SLACK_PER_FILE;
        let before = listing(&root.0);

        // One byte short: refused before a stage exists; the old checkpoint
        // is whole. The probe is asked about the directory that stages it.
        let mut asked = None;
        let err = t
            .provider()
            .save_with_free_space(&ckpt, &tc, |p| {
                asked = Some(p.to_path_buf());
                Ok(need - 1)
            })
            .unwrap_err();
        assert!(matches!(err, OjasError::OutOfRange { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&format!("needs {need} bytes")),
            "{err}"
        );
        assert_eq!(asked.as_deref(), Some(root.0.as_path()));
        assert!(listing(&root.0) == before, "a refused save wrote");

        // A probe that cannot answer refuses too; it never passes.
        let err = t
            .provider()
            .save_with_free_space(&ckpt, &tc, |_| Err(std::io::Error::other("probe down")))
            .unwrap_err();
        assert!(err.to_string().contains("probe down"), "{err}");
        assert!(listing(&root.0) == before, "a refused save wrote");

        // A first save under a new name leaves no directory behind.
        let fresh = root.0.join("fresh");
        assert!(t
            .provider()
            .save_with_free_space(&fresh, &tc, |_| Ok(need - 1))
            .is_err());
        assert!(!fresh.exists());
        assert!(listing(&root.0) == before, "a refused save wrote");

        // Exactly enough is enough, and the real probe passes a small save.
        t.provider()
            .save_with_free_space(&ckpt, &tc, |_| Ok(need))
            .unwrap();
        t.save(&root.0.join("real")).unwrap();
        assert!(root.0.join("real").join(STATE_FILE).is_file());
    }

    fn tiny_trainer(root: &Path) -> Trainer<GptStepProvider<ojas_cpu::CpuBackend>> {
        let tokens = root.join("tokens.bin");
        let bytes: Vec<u8> = (0..20_000u32)
            .flat_map(|i| ((i % 256) as u16).to_le_bytes())
            .collect();
        std::fs::write(&tokens, bytes).unwrap();
        let bin = TokenBin::open_headerless(&tokens).unwrap();
        let budget = ojas_core::Budget::new(1 << 30);
        let params = crate::init_params(&ModelSpec::tiny(), 5, &budget).unwrap();
        let backend = ojas_cpu::CpuBackend::new(budget);
        let (p, tc) = cfgs();
        gpt_trainer(backend, ModelSpec::tiny(), &params, bin, p, tc).unwrap()
    }

    fn scratch_root(tag: &str) -> Root {
        let root = Root(
            std::env::temp_dir().join(format!("ojas-model-save-{tag}-{}", std::process::id())),
        );
        std::fs::create_dir_all(&root.0).unwrap();
        root
    }

    #[test]
    fn the_save_target_policy_judges_entries_by_exact_name_and_kind() {
        let root = scratch_root("policy");
        let case = |name: &str, build: &dyn Fn(&Path)| {
            let dir = root.0.join(name);
            std::fs::create_dir(&dir).unwrap();
            build(&dir);
            check_save_target(&dir)
        };
        let file = |d: &Path, n: &str| std::fs::write(d.join(n), b"x").unwrap();
        assert!(case("empty", &|_| {}).is_ok());
        assert!(case("state-only", &|d| file(d, STATE_FILE)).is_ok());
        assert!(case("whole", &|d| {
            for f in [MODEL_FILE, OPTIM_FILE, STATE_FILE] {
                file(d, f);
            }
        })
        .is_ok());
        // Finder's file rides along only as a regular file.
        assert!(case("finder", &|d| {
            file(d, STATE_FILE);
            file(d, ".DS_Store");
        })
        .is_ok());
        assert!(case("finder-only", &|d| file(d, ".DS_Store")).is_ok());
        assert!(case("finder-dir", &|d| {
            std::fs::create_dir(d.join(".DS_Store")).unwrap()
        })
        .is_err());
        assert!(case("finder-link", &|d| {
            std::os::unix::fs::symlink("elsewhere", d.join(".DS_Store")).unwrap()
        })
        .is_err());
        assert!(case("finder-no-state", &|d| {
            file(d, MODEL_FILE);
            file(d, ".DS_Store");
        })
        .is_err());
        // Without state.ojck, even a checkpoint's own files are not a checkpoint.
        assert!(case("no-state", &|d| file(d, MODEL_FILE)).is_err());
        assert!(case("extra", &|d| {
            file(d, STATE_FILE);
            file(d, "notes.txt");
        })
        .is_err());
        assert!(case("nested", &|d| {
            file(d, STATE_FILE);
            std::fs::create_dir(d.join(MODEL_FILE)).unwrap();
        })
        .is_err());
        assert!(case("symlink", &|d| {
            file(d, STATE_FILE);
            std::fs::write(d.parent().unwrap().join("target"), b"y").unwrap();
            std::os::unix::fs::symlink("../target", d.join(MODEL_FILE)).unwrap();
        })
        .is_err());
        assert!(case("fifo", &|d| {
            file(d, STATE_FILE);
            let made = std::process::Command::new("mkfifo")
                .arg(d.join(OPTIM_FILE))
                .status()
                .unwrap();
            assert!(made.success());
        })
        .is_err());
        // The name is compared byte for byte, even where the filesystem is not.
        let err = case("upper", &|d| file(d, "STATE.OJCK")).unwrap_err();
        assert!(err.contains("STATE.OJCK"), "{err}");
        assert!(case("mixed", &|d| {
            file(d, STATE_FILE);
            file(d, "Model.safetensors");
        })
        .is_err());
        assert!(check_save_target(&root.0.join("absent")).is_err());
    }

    /// A save over a directory that is not a checkpoint is refused with every
    /// byte left as it was; over an empty directory, an earlier checkpoint
    /// and an absent path it writes.
    #[test]
    fn save_replaces_only_empty_or_checkpoint_directories() {
        let root = scratch_root("replace");
        let t = tiny_trainer(&root.0);
        let runs = root.0.join("runs");
        std::fs::create_dir_all(runs.join("a")).unwrap();
        std::fs::write(runs.join("a").join(STATE_FILE), b"another run").unwrap();
        std::fs::write(runs.join("log.txt"), b"keep me").unwrap();
        let before = listing(&root.0);
        let err = t.save(&runs).unwrap_err();
        assert!(
            err.to_string().contains("not a checkpoint directory"),
            "{err}"
        );
        assert!(
            listing(&root.0) == before,
            "a refused save changed the tree"
        );
        match t.save_polled(&runs, &mut || Ok(())).unwrap_err() {
            SaveError::TargetRefused(d) => assert!(d.contains("not a checkpoint directory"), "{d}"),
            other => panic!("{other:?}"),
        }
        assert!(
            listing(&root.0) == before,
            "a refused save changed the tree"
        );

        let empty = root.0.join("empty");
        std::fs::create_dir(&empty).unwrap();
        t.save(&empty).unwrap();
        t.save(&empty).unwrap();
        t.save(&root.0.join("absent")).unwrap();
        for dir in ["empty", "absent"] {
            let mut names: Vec<_> = std::fs::read_dir(root.0.join(dir))
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            assert_eq!(names, [MODEL_FILE, OPTIM_FILE, STATE_FILE], "{dir}");
        }
    }

    /// A poll that fails between tensors stops the save: the earlier
    /// checkpoint is byte-identical and no stage is left beside it. The poll
    /// is made once per tensor and once before the swap.
    #[test]
    fn a_cancelled_save_leaves_the_old_checkpoint_and_no_stage() {
        let root = scratch_root("cancel");
        let t = tiny_trainer(&root.0);
        let ckpt = root.0.join("ckpt");
        t.save(&ckpt).unwrap();
        let before = listing(&root.0);
        let mut polls = 0usize;
        t.save_polled(&ckpt, &mut || {
            polls += 1;
            Ok(())
        })
        .unwrap();
        assert!(polls > 3, "{polls}");
        for stop_at in [1, 2, polls / 2, polls] {
            let mut n = 0usize;
            let err = t
                .save_polled(&ckpt, &mut || {
                    n += 1;
                    if n == stop_at {
                        Err("cancelled: Explicit".to_string())
                    } else {
                        Ok(())
                    }
                })
                .unwrap_err();
            match err {
                SaveError::Cancelled(m) => assert_eq!(m, "cancelled: Explicit"),
                other => panic!("stop {stop_at}: {other:?}"),
            }
            assert_eq!(n, stop_at, "the save polled past the cancel");
            let names: Vec<_> = std::fs::read_dir(&root.0)
                .unwrap()
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            assert!(
                names.iter().all(|n| n == "ckpt" || n == "tokens.bin"),
                "{names:?}"
            );
            for (path, bytes) in listing(&ckpt) {
                let was = before.iter().find(|(p, _)| *p == path).unwrap();
                assert_eq!(was.1, bytes, "{}", path.display());
            }
        }
    }
}
