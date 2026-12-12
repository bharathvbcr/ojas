//! A resident quantised Qwen3.5-2B base against its dense twin at full scale (opt-in, local).
//!
//! The tiny-fixture tests (`qwen35_q4_tape.rs`, `qwen35_provider_resident.rs`) show that a packed
//! base and its dense twin give the same bits. This test asks the same of the real
//! Qwen3.5-2B-Base packed by `ojas-quant-base make` at 8 or 4 bits. The same token sequences go
//! through an eager forward (`Eval`) over the resident packed base, whose wrapped linears the
//! backend dequantises at each use, and over its twin (`dequant(Q(W))` held dense in bf16). Every
//! final hidden value and every logit of the tied readout (`hidden · embed^T` at every position)
//! must be equal bit for bit. Both arms hold bf16 linears and a bf16 table.
//!
//! - A counting backend sees the resident arm dequantise exactly once per wrapped linear per
//!   forward and the twin arm never, so the comparison cannot pass by both taking the dense path.
//! - Every compared value must be finite, and every sequence must have a non-zero value.
//! - Sequences: one per entry of [`LENGTHS`], ids drawn from splitmix64 seeded with [`SEED`],
//!   uniform over the vocabulary less its reserved ids; optionally the first rows of a token file.
//!
//! The artifacts are several GB each and are not in the repository. The test reads them from the
//! environment and skips with a counted line when `OJAS_QUANT_2B_BASE` is unset; any other
//! variable set without it, or it set without `OJAS_QUANT_2B_SPILL`, fails.
//!
//! - `OJAS_QUANT_2B_BASE`: a directory `ojas-quant-base make` wrote (`quant-base.json`,
//!   `packed/`, `twin/`).
//! - `OJAS_QUANT_2B_TWIN`: the `make` directory whose `twin/` is the dense arm (default
//!   `OJAS_QUANT_2B_BASE`). A twin of the other width loads, and must then fail the comparison.
//! - `OJAS_QUANT_2B_SPILL`: a directory for the twin arm's hidden rows and logits (about 1 MB per
//!   token); the resident arm reads them back.
//! - `OJAS_QUANT_2B_ARMS`: `twin`, `resident` or `both` (the default). `twin` writes the spill,
//!   `resident` compares with it, `both` runs the two in turn. Each arm holds one base, dropped
//!   before the next; separate processes give each arm its own peak memory.
//! - `OJAS_QUANT_2B_BACKEND`: `metal` (the default on macOS) or `cpu` (the default elsewhere).
//! - `OJAS_QUANT_2B_MAX_LEN`: leave out the synthetic sequences longer than this (each is named).
//! - `OJAS_QUANT_2B_EXTRA`: a directory with `tokens.u32` (little-endian u32 ids) and
//!   `offsets.npy` (a 1-D little-endian int64 NumPy array of row boundaries); its first
//!   `OJAS_QUANT_2B_EXTRA_ROWS` (default 4) rows are added as sequences.
//!
//! ```text
//! OJAS_QUANT_2B_BASE=<dir> OJAS_QUANT_2B_SPILL=<dir> cargo test -p ojas-model --release \
//!     --test qwen35_quant_base_2b -- --ignored --nocapture --test-threads=1
//! ```

mod common;
mod qwen35_common;
mod qwen35_q8_common;

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use ojas_core::{Backend, BackendCore, BackendId, Budget, DType, Tensor};
use ojas_io::parse_json;
use ojas_model::qwen35::adapters::{BaseIdentity, QuantStorage, QuantizerRecord};
use ojas_model::qwen35::pinned_2b::{qwen3_5_2b_spec, spec_from_hf_config};
use ojas_model::qwen35::quant_base::{
    QuantBaseManifest, CONFIG_FILE, PACKED_DIR, QUANT_BASE_FORMAT, QUANT_BASE_MANIFEST, TWIN_DIR,
};
use ojas_model::qwen35::{
    bind_frozen_base, forward_hidden_lora_base, load_hf_affine_pinned, place_hf_pinned,
    FrozenWeight, Qwen35Params, Qwen35Spec, Qwen35Tables,
};
use ojas_model::{ActivationCheckpoint, Eval, Graph};
use ojas_test_support::{skip, SplitMix64};

use common::Probe;
use qwen35_q8_common::{dequant_dispatches, wrapped_fields};

/// The tower's prefix in the pinned 2B snapshot.
const PREFIX_2B: &str = "model.language_model.";
/// The seed of the synthetic token stream.
const SEED: u64 = 0x2b5e_ed00_0000_0001;
/// Synthetic sequence lengths, in the order they run (the longest last).
const LENGTHS: [usize; 8] = [5, 32, 128, 512, 1024, 1536, 2048, 4096];
/// Positions per readout matmul: a `[512, vocab]` f32 block is about 0.5 GB.
const LOGIT_ROWS: usize = 512;
/// The backend's budget: the 2B twin is 4.5 GB, and a 4,096-token forward's transients a few more.
const BUDGET: u64 = 24 << 30;
/// The spill's index, written last by the twin arm.
const INDEX: &str = "index.txt";

const VARS: [&str; 7] = [
    "OJAS_QUANT_2B_TWIN",
    "OJAS_QUANT_2B_SPILL",
    "OJAS_QUANT_2B_ARMS",
    "OJAS_QUANT_2B_BACKEND",
    "OJAS_QUANT_2B_MAX_LEN",
    "OJAS_QUANT_2B_EXTRA",
    "OJAS_QUANT_2B_EXTRA_ROWS",
];

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn host_budget() -> Budget {
    Budget::new(u64::MAX)
}

/// A directory `ojas-quant-base make` wrote, with its manifest.
struct Made {
    dir: PathBuf,
    manifest: QuantBaseManifest,
}

impl Made {
    fn open(dir: PathBuf) -> Self {
        let path = dir.join(QUANT_BASE_MANIFEST);
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let manifest =
            QuantBaseManifest::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        Self { dir, manifest }
    }

    fn record(&self, storage: QuantStorage, bits: Option<u32>) -> QuantizerRecord {
        QuantizerRecord {
            format: QUANT_BASE_FORMAT.to_string(),
            group_size: self.manifest.group_size.to_string(),
            mlx_version: self.manifest.oracle_mlx_version.clone(),
            storage,
            bits,
        }
    }

    fn packed_path(&self) -> PathBuf {
        self.dir
            .join(PACKED_DIR)
            .join(&self.manifest.packed.file_name)
    }

    /// The packed file pinned to the sha256 the manifest records.
    fn packed_identity(&self) -> BaseIdentity {
        BaseIdentity {
            file_name: self.manifest.packed.file_name.clone(),
            sha256: self.manifest.packed.sha256.clone(),
            quantizer: Some(self.record(QuantStorage::ResidentPacked, Some(self.manifest.bits))),
            shards: Vec::new(),
        }
    }

    fn twin_path(&self) -> PathBuf {
        self.dir.join(TWIN_DIR).join(&self.manifest.twin.file_name)
    }

    /// The twin file pinned to the sha256 the manifest records.
    fn twin_identity(&self) -> BaseIdentity {
        BaseIdentity {
            file_name: self.manifest.twin.file_name.clone(),
            sha256: self.manifest.twin.sha256.clone(),
            quantizer: Some(self.record(QuantStorage::FakeQuantBf16, None)),
            shards: Vec::new(),
        }
    }
}

struct Seq {
    name: String,
    ids: Vec<u32>,
}

/// FNV-1a over the ids' little-endian bytes: names a sequence in the spill's index.
fn fnv(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for byte in ids.iter().flat_map(|x| x.to_le_bytes()) {
        h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The synthetic sequences, then the extra rows. Every length's ids are drawn whether or not the
/// length is left out, so a sequence's ids do not depend on `OJAS_QUANT_2B_MAX_LEN`.
fn sequences(spec: &Qwen35Spec) -> Vec<Seq> {
    let max_len = var("OJAS_QUANT_2B_MAX_LEN").map(|v| {
        v.parse::<usize>()
            .unwrap_or_else(|_| panic!("OJAS_QUANT_2B_MAX_LEN={v:?} is not a length"))
    });
    let mut rng = SplitMix64::new(SEED);
    let mut out = Vec::new();
    for len in LENGTHS {
        let ids: Vec<u32> = (0..len)
            .map(|_| loop {
                let id = u32::try_from(rng.below(spec.vocab)).unwrap();
                if !spec.reserved_token_ids.contains(&id) {
                    break id;
                }
            })
            .collect();
        if let Some(max) = max_len.filter(|&m| len > m) {
            eprintln!("LEFT OUT: synthetic-{len}, longer than OJAS_QUANT_2B_MAX_LEN={max}");
            continue;
        }
        out.push(Seq {
            name: format!("synthetic-{len}"),
            ids,
        });
    }
    if let Some(dir) = var("OJAS_QUANT_2B_EXTRA") {
        let rows = var("OJAS_QUANT_2B_EXTRA_ROWS").map_or(4, |v| {
            v.parse::<usize>()
                .unwrap_or_else(|_| panic!("OJAS_QUANT_2B_EXTRA_ROWS={v:?} is not a count"))
        });
        for (i, ids) in extra_rows(Path::new(&dir), rows, spec.vocab)
            .into_iter()
            .enumerate()
        {
            out.push(Seq {
                name: format!("extra-{i}"),
                ids,
            });
        }
    }
    out
}

/// A 1-D little-endian int64 `.npy` array.
fn read_npy_i64(path: &Path) -> Vec<i64> {
    let b = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(
        b.starts_with(b"\x93NUMPY"),
        "{}: not a .npy file",
        path.display()
    );
    let (len, start) = match b.get(6) {
        Some(1) => (usize::from(u16::from_le_bytes([b[8], b[9]])), 10),
        Some(2 | 3) => (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12),
        other => panic!("{}: .npy version {other:?}", path.display()),
    };
    let header = std::str::from_utf8(&b[start..start + len]).unwrap();
    assert!(
        header.contains("'descr': '<i8'") && header.contains("'fortran_order': False"),
        "{}: not a C-order little-endian int64 array: {header}",
        path.display()
    );
    let data = &b[start + len..];
    assert_eq!(data.len() % 8, 0, "{}", path.display());
    let n = data.len() / 8;
    assert!(
        header.contains(&format!("'shape': ({n},)")),
        "{}: header {header} does not describe {n} values",
        path.display()
    );
    data.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

/// The first `rows` rows of `dir`'s token file, each non-empty and inside the vocabulary.
fn extra_rows(dir: &Path, rows: usize, vocab: usize) -> Vec<Vec<u32>> {
    let path = dir.join("tokens.u32");
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{}", path.display());
    let tokens: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let offsets = read_npy_i64(&dir.join("offsets.npy"));
    assert_eq!(offsets.first(), Some(&0), "offsets start at 0");
    assert_eq!(
        offsets.last().map(|&o| o as usize),
        Some(tokens.len()),
        "offsets end at the token count"
    );
    assert!(offsets.windows(2).all(|w| w[0] < w[1]), "offsets ascend");
    let rows = rows.min(offsets.len() - 1);
    (0..rows)
        .map(|r| {
            let row = tokens[offsets[r] as usize..offsets[r + 1] as usize].to_vec();
            assert!(
                row.iter().all(|&id| (id as usize) < vocab),
                "extra row {r}: an id outside the vocabulary"
            );
            row
        })
        .collect()
}

/// `t` on the host: downloaded from a device (a fault point), or as it is.
fn to_host<B: Backend>(probe: &Probe<B>, t: &Tensor) -> Vec<f32> {
    let host = match t.device() {
        Some(_) => probe.download(t).unwrap(),
        None => t.clone(),
    };
    host.to_f32_vec().unwrap()
}

/// The values of one sequence an arm read out, and what it cost.
struct Out {
    hidden: Vec<f32>,
    forward_s: f64,
    dequants: usize,
}

/// One eager forward of `ids` to the final norm, timed through the readback of its hidden rows.
fn forward<B: Backend>(
    eval: &mut Eval<&Probe<B>>,
    spec: &Qwen35Spec,
    bound: &Qwen35Params<Tensor, FrozenWeight<Tensor>>,
    ids: &[u32],
) -> Out {
    let probe = *eval.backend();
    let tables = Qwen35Tables::new(spec, ids.len(), &host_budget())
        .unwrap()
        .upload(probe)
        .unwrap();
    let ids = Tensor::from_u32(ids, &[1, ids.len()], &host_budget()).unwrap();
    let before = dequant_dispatches(probe);
    let start = Instant::now();
    let h = forward_hidden_lora_base(
        eval,
        spec,
        bound,
        None,
        &ids,
        &tables,
        ActivationCheckpoint::Off,
    )
    .unwrap();
    let hidden = to_host(probe, &h);
    Out {
        hidden,
        forward_s: start.elapsed().as_secs_f64(),
        dequants: dequant_dispatches(probe) - before,
    }
}

/// The tied readout of `hidden` (`[rows, spec.hidden]`), `LOGIT_ROWS` positions at a time:
/// `each(first_row, logits)` gets each block row-major. Returns the dequantisations it caused.
fn readout<B: Backend>(
    eval: &mut Eval<&Probe<B>>,
    spec: &Qwen35Spec,
    embed: &Tensor,
    hidden: &[f32],
    mut each: impl FnMut(usize, &[f32]),
) -> usize {
    let probe = *eval.backend();
    let before = dequant_dispatches(probe);
    let rows = hidden.len() / spec.hidden;
    for first in (0..rows).step_by(LOGIT_ROWS) {
        let n = LOGIT_ROWS.min(rows - first);
        let block = &hidden[first * spec.hidden..(first + n) * spec.hidden];
        let x = Tensor::from_f32(block, &[n, spec.hidden], &host_budget()).unwrap();
        let x = eval.frozen(&x).unwrap();
        let logits = eval.linear(&x, embed).unwrap();
        assert_eq!(logits.shape(), &[n, spec.vocab]);
        each(first, &to_host(probe, &logits));
    }
    dequant_dispatches(probe) - before
}

fn check_values(what: &str, v: &[f32]) {
    if let Some(i) = v.iter().position(|x| !x.is_finite()) {
        panic!("{what}: element {i} is {}", v[i]);
    }
}

fn write_f32(w: &mut impl Write, v: &[f32]) {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&bytes).unwrap();
}

fn read_f32(r: &mut impl Read, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn spill_file(spill: &Path, i: usize, what: &str) -> PathBuf {
    spill.join(format!("seq{i:02}-{what}.f32"))
}

/// The first differing element and how many differ, between the twin's and the resident's bits.
#[derive(Default)]
struct Diff {
    first: Option<(usize, u32, u32)>,
    count: u64,
    total: u64,
}

impl Diff {
    fn add(&mut self, offset: usize, twin: &[f32], resident: &[f32]) {
        assert_eq!(twin.len(), resident.len());
        for (i, (t, r)) in twin.iter().zip(resident).enumerate() {
            if t.to_bits() != r.to_bits() {
                self.count += 1;
                if self.first.is_none() {
                    self.first = Some((offset + i, t.to_bits(), r.to_bits()));
                }
            }
        }
        self.total += twin.len() as u64;
    }

    fn verdict(&self, cols: usize) -> String {
        match self.first {
            None => format!("equal ({} values)", self.total),
            Some((i, t, r)) => format!(
                "DIFFER: {} of {} values; first at [{}, {}]: twin {t:#010x} ({}), resident {r:#010x} ({})",
                self.count,
                self.total,
                i / cols,
                i % cols,
                f32::from_bits(t),
                f32::from_bits(r)
            ),
        }
    }
}

/// The dense arm: the twin placed on the backend, every sequence's hidden rows and logits written
/// to the spill, then the index naming the twin and the sequences.
fn twin_arm<B: Backend + Clone>(
    backend: &B,
    label: &str,
    spec: &Qwen35Spec,
    twin: &Made,
    spill: &Path,
    seqs: &[Seq],
) {
    let start = Instant::now();
    let host = place_hf_pinned(
        backend,
        spec,
        &twin.twin_path(),
        &twin.twin_identity(),
        PREFIX_2B,
        DType::Bf16,
        DType::Bf16,
    )
    .unwrap();
    let base = host.frozen_view();
    drop(host);
    assert!(
        wrapped_fields(&base)
            .iter()
            .all(|(_, w)| matches!(w, FrozenWeight::Dense(_))),
        "the twin holds a packed weight"
    );
    eprintln!(
        "arm=twin backend={label} bits={} open_s={:.1}",
        twin.manifest.bits,
        start.elapsed().as_secs_f64()
    );
    let probe = Probe::new(backend.clone());
    let mut eval = Eval::new(&probe);
    let bound = bind_frozen_base(&mut eval, &base).unwrap();
    for (i, seq) in seqs.iter().enumerate() {
        let out = forward(&mut eval, spec, &bound, &seq.ids);
        assert_eq!(out.dequants, 0, "{}: the dense twin dequantised", seq.name);
        assert_eq!(out.hidden.len(), seq.ids.len() * spec.hidden);
        check_values(&format!("{} twin hidden", seq.name), &out.hidden);
        assert!(
            out.hidden.iter().any(|&x| x != 0.0),
            "{}: all zero",
            seq.name
        );
        let mut h = BufWriter::new(File::create(spill_file(spill, i, "hidden")).unwrap());
        write_f32(&mut h, &out.hidden);
        h.flush().unwrap();
        let mut l = BufWriter::new(File::create(spill_file(spill, i, "logits")).unwrap());
        let t0 = Instant::now();
        let mut nonzero = false;
        let readout_dequants = readout(&mut eval, spec, &bound.embed, &out.hidden, |_, v| {
            check_values(&format!("{} twin logits", seq.name), v);
            nonzero |= v.iter().any(|&x| x != 0.0);
            write_f32(&mut l, v);
        });
        l.flush().unwrap();
        assert_eq!(readout_dequants, 0, "{}: the readout dequantised", seq.name);
        assert!(nonzero, "{}: every logit is zero", seq.name);
        eprintln!(
            "arm=twin backend={label} seq={} len={} forward_s={:.3} readout_s={:.3} dequants={}",
            seq.name,
            seq.ids.len(),
            out.forward_s,
            t0.elapsed().as_secs_f64(),
            out.dequants
        );
    }
    let mut index = format!(
        "twin_sha256={}\nbits={}\nbackend={label}\n",
        twin.manifest.twin.sha256, twin.manifest.bits
    );
    for seq in seqs {
        index.push_str(&format!(
            "seq={} len={} fnv={:016x}\n",
            seq.name,
            seq.ids.len(),
            fnv(&seq.ids)
        ));
    }
    fs::write(spill.join(INDEX), index).unwrap();
}

/// The packed arm: the base loaded resident, every sequence compared with the twin's spill.
fn resident_arm<B: Backend + Clone>(
    backend: &B,
    label: &str,
    spec: &Qwen35Spec,
    base: &Made,
    twin: &Made,
    spill: &Path,
    seqs: &[Seq],
) {
    let index_path = spill.join(INDEX);
    let index = fs::read_to_string(&index_path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (run the twin arm into this spill first)",
            index_path.display()
        )
    });
    let mut want = format!(
        "twin_sha256={}\nbits={}\nbackend={label}\n",
        twin.manifest.twin.sha256, twin.manifest.bits
    );
    for seq in seqs {
        want.push_str(&format!(
            "seq={} len={} fnv={:016x}\n",
            seq.name,
            seq.ids.len(),
            fnv(&seq.ids)
        ));
    }
    assert_eq!(
        index, want,
        "the spill is of another twin, backend or set of sequences"
    );
    let config_path = base.dir.join(PACKED_DIR).join(CONFIG_FILE);
    let config_text = fs::read_to_string(&config_path).unwrap();
    let config = parse_json(&config_text).unwrap();
    let start = Instant::now();
    let host = load_hf_affine_pinned(
        spec,
        &base.packed_path(),
        &base.packed_identity(),
        &config,
        PREFIX_2B,
        DType::Bf16,
        DType::Bf16,
        backend.budget(),
        backend,
    )
    .unwrap();
    // The loader places the packed parts and leaves the dense tensors on the host: off the CPU,
    // each is uploaded once here and the host copy dropped, as the provider does.
    let packed = if backend.id() == BackendId::Cpu {
        host
    } else {
        let placed = host
            .try_map_base(&mut |t| backend.upload(t), &mut |q| Ok(q.clone()))
            .unwrap();
        drop(host);
        placed
    };
    let parts = wrapped_fields(&packed);
    assert_eq!(parts.len(), 8 * spec.layers.len(), "wrapped parts");
    for (name, w) in &parts {
        let FrozenWeight::Quant(q) = w else {
            panic!("{name} is not packed");
        };
        assert_eq!(q.spec().bits().bits(), base.manifest.bits, "{name}");
        assert_eq!(q.backend(), backend.id(), "{name}");
    }
    let per_forward = parts.len();
    eprintln!(
        "arm=resident backend={label} bits={} parts={per_forward} open_s={:.1}",
        base.manifest.bits,
        start.elapsed().as_secs_f64()
    );
    let probe = Probe::new(backend.clone());
    let mut eval = Eval::new(&probe);
    let bound = bind_frozen_base(&mut eval, &packed).unwrap();
    assert_eq!(dequant_dispatches(&probe), 0, "the bind dequantised");
    let mut failed = Vec::new();
    for (i, seq) in seqs.iter().enumerate() {
        let out = forward(&mut eval, spec, &bound, &seq.ids);
        assert_eq!(
            out.dequants, per_forward,
            "{}: dequantisations in one forward",
            seq.name
        );
        check_values(&format!("{} resident hidden", seq.name), &out.hidden);
        assert!(
            out.hidden.iter().any(|&x| x != 0.0),
            "{}: all zero",
            seq.name
        );
        let mut h = BufReader::new(File::open(spill_file(spill, i, "hidden")).unwrap());
        let mut hidden = Diff::default();
        hidden.add(0, &read_f32(&mut h, out.hidden.len()), &out.hidden);
        let mut l = BufReader::new(File::open(spill_file(spill, i, "logits")).unwrap());
        let mut logits = Diff::default();
        let t0 = Instant::now();
        let readout_dequants = readout(&mut eval, spec, &bound.embed, &out.hidden, |first, v| {
            check_values(&format!("{} resident logits", seq.name), v);
            logits.add(first * spec.vocab, &read_f32(&mut l, v.len()), v);
        });
        assert_eq!(readout_dequants, 0, "{}: the readout dequantised", seq.name);
        assert_eq!(
            l.read(&mut [0u8; 1]).unwrap(),
            0,
            "{}: the twin wrote more logits",
            seq.name
        );
        eprintln!(
            "arm=resident backend={label} seq={} len={} forward_s={:.3} readout_s={:.3} dequants={} hidden: {} logits: {}",
            seq.name,
            seq.ids.len(),
            out.forward_s,
            t0.elapsed().as_secs_f64(),
            out.dequants,
            hidden.verdict(spec.hidden),
            logits.verdict(spec.vocab)
        );
        if hidden.count != 0 || logits.count != 0 {
            failed.push(seq.name.clone());
        }
    }
    assert!(
        failed.is_empty(),
        "the resident {}-bit base differs from the twin on {failed:?}",
        base.manifest.bits
    );
}

fn run_arms<B: Backend + Clone>(backend: &B, label: &str) {
    let base = Made::open(PathBuf::from(var("OJAS_QUANT_2B_BASE").unwrap()));
    let twin =
        Made::open(var("OJAS_QUANT_2B_TWIN").map_or_else(|| base.dir.clone(), PathBuf::from));
    let spill = PathBuf::from(
        var("OJAS_QUANT_2B_SPILL")
            .unwrap_or_else(|| panic!("OJAS_QUANT_2B_BASE is set and OJAS_QUANT_2B_SPILL is not")),
    );
    fs::create_dir_all(&spill).unwrap();
    assert_eq!(
        base.manifest.source, twin.manifest.source,
        "the base and the twin were made from different sources"
    );
    if twin.dir != base.dir {
        eprintln!(
            "NOTE: the twin is {}-bit, from {}; the base is {}-bit",
            twin.manifest.bits,
            twin.dir.display(),
            base.manifest.bits
        );
    }
    let spec = qwen3_5_2b_spec();
    let config = fs::read_to_string(base.dir.join(PACKED_DIR).join(CONFIG_FILE)).unwrap();
    assert_eq!(
        spec_from_hf_config(&config).unwrap(),
        spec,
        "not the pinned 2B shape"
    );
    let seqs = sequences(&spec);
    eprintln!(
        "seed={SEED:#018x} sequences={} lengths={:?}",
        seqs.len(),
        seqs.iter().map(|s| s.ids.len()).collect::<Vec<_>>()
    );
    let arms = var("OJAS_QUANT_2B_ARMS").unwrap_or_else(|| "both".to_string());
    let (run_twin, run_resident) = match arms.as_str() {
        "twin" => (true, false),
        "resident" => (false, true),
        "both" => (true, true),
        other => panic!("OJAS_QUANT_2B_ARMS={other:?} is not twin, resident or both"),
    };
    if run_twin {
        let _ = fs::remove_file(spill.join(INDEX));
        twin_arm(backend, label, &spec, &twin, &spill, &seqs);
    }
    if run_resident {
        resident_arm(backend, label, &spec, &base, &twin, &spill, &seqs);
    }
}

#[test]
#[ignore = "needs the 2B q8 or q4 base ojas-quant-base makes (several GB, not in the repository) and about 10 GB of spill; set OJAS_QUANT_2B_BASE and OJAS_QUANT_2B_SPILL and run in release with --ignored --nocapture --test-threads=1"]
fn a_resident_2b_base_forward_equals_its_dense_twin_bitwise() {
    if var("OJAS_QUANT_2B_BASE").is_none() {
        let set: Vec<&str> = VARS.into_iter().filter(|v| var(v).is_some()).collect();
        assert!(set.is_empty(), "{set:?} set without OJAS_QUANT_2B_BASE");
        skip::skip(
            None,
            "qwen35_quant_base_2b",
            "OJAS_QUANT_2B_BASE is unset: no 2B quantised base to compare",
        );
        return;
    }
    let default = if cfg!(target_os = "macos") {
        "metal"
    } else {
        "cpu"
    };
    let label = var("OJAS_QUANT_2B_BACKEND").unwrap_or_else(|| default.to_string());
    match label.as_str() {
        "cpu" => {
            let cpu = ojas_cpu::CpuBackend::new(Budget::new(BUDGET))
                .with_numerics(ojas_core::Numerics::Exact);
            run_arms(&cpu, "cpu");
        }
        #[cfg(target_os = "macos")]
        "metal" => {
            let Some(m) = skip::open_or_skip(
                skip::Gpu::Metal,
                "MetalBackend::new",
                ojas_metal::MetalBackend::new(Budget::new(BUDGET)),
            ) else {
                return;
            };
            run_arms(&m, "metal");
        }
        other => panic!("OJAS_QUANT_2B_BACKEND={other:?} is not a backend this host runs"),
    }
}
