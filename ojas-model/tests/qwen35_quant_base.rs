//! The quantised-base writer (`qwen35::quant_base`) against mlx's own output and against itself.
//!
//! - **MLX equality.** On the tiny base (wrapped in-features 64, 128, 256, 512), the packed file is
//!   mlx 0.31.2's `qwen35_tiny_q8` / `qwen35_tiny_q4` tensor for tensor and then byte for byte, and
//!   the twin is `qwen35_tiny_fq8` / `qwen35_tiny_fq4` (`mx.dequantize` of the same call) likewise.
//!   The q4 pair comes from `ojas-oracle/python/qwen35_fakequant_base.py --bits 4 --packed-out`.
//! - **pack -> dequant == twin**, read back through the loader's own reader
//!   (`ojas_io::read_affine_quantized`), and the q8 output loads through `load_hf_q8_pinned`.
//! - **Determinism**: made twice, with two budgets, from a source in
//!   the fixture's order and from one in a scrambled order with an mtp decoy, every output file is
//!   byte-identical, and the packed file keeps the source's order.
//! - **verify** passes on what make wrote and refuses a flipped code, a flipped scale, a flipped
//!   twin value and an edited manifest, each naming the field.
//! - **make** refuses each input it cannot pack, leaving no output directory behind.
//! - **The quantiser id** is pinned with the content digests of the tiny q8 and q4 outputs,
//!   computed by an independent implementation of the digest (Python over the mlx files).

mod common;
mod qwen35_common;
mod qwen35_q8_common;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use ojas_core::{
    dequantize_affine_bf16, AffineSpec, Budget, AFFINE_ORACLE_MLX_VERSION, AFFINE_QUANTISER_ID,
};
use ojas_io::sha256::file_sha256_hex;
use ojas_io::{read_affine_quantized, write_safetensors, SafeTensors, StDtype, TensorOut};
use ojas_model::qwen35::quant_base::{
    content_digest, make_quant_base, verify_quant_base, PackRequest, QuantBaseError,
    QuantBaseManifest, CONFIG_FILE, MODEL_FILE, PACKED_DIR, QUANT_BASE_MANIFEST, TWIN_DIR,
};
use ojas_model::qwen35::{hf_tensors, HfKind};
use qwen35_common::{cpu, spec, PREFIX};
use qwen35_q8_common::{identity_of, load_q8_from, q8_record, Tmp};

/// Content digests (`qwen35::quant_base::content_digest`) of the mlx fixtures, computed by a Python
/// implementation of the same digest over the files mlx 0.31.2 wrote.
const MLX_Q8_DIGEST: &str = "c6f99623ed749a24eb72f142c63c458dd1bef36b10bef482eada7a5a0d74bff9";
const MLX_FQ8_DIGEST: &str = "d52d43c61f31940fdb45fbd1951b9d36193d664dae384ea30444e16f211260f1";
const MLX_Q4_DIGEST: &str = "08d6701931b4e594eba3f9e1797a62f961e3841aa39c6ca212d9c3064b105a9a";
const MLX_FQ4_DIGEST: &str = "e56958173926ab74a625c2f7863acc1ce9eb825adcc2171909d35c8df29cc1a9";
const TINY_DIGEST: &str = "41bb02b368c3636704f4e145a50a057a4708ac9f1847e37dbbc4ceb4e9115a88";

fn fixture(dir: &str, file: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(dir)
        .join(file)
}

fn source() -> PathBuf {
    fixture("qwen35_tiny", MODEL_FILE)
}

fn source_config() -> PathBuf {
    fixture("qwen35_tiny", CONFIG_FILE)
}

fn sha(path: &Path) -> String {
    file_sha256_hex(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn big() -> Budget {
    Budget::new(1 << 30)
}

/// `make_quant_base` of `src` (with its config) into `out`.
fn make_from(
    src: &Path,
    config: &Path,
    spec: AffineSpec,
    prefix: &str,
    out: &Path,
    budget: &Budget,
) -> Result<QuantBaseManifest, QuantBaseError> {
    let sha256 = sha(src);
    make_quant_base(
        &PackRequest {
            source: src,
            source_sha256: &sha256,
            source_config: config,
            spec,
            prefix,
            out_dir: out,
        },
        budget,
    )
}

fn make_tiny(spec: AffineSpec, out: &Path) -> QuantBaseManifest {
    make_from(&source(), &source_config(), spec, PREFIX, out, &big())
        .unwrap_or_else(|e| panic!("make {spec:?}: {e}"))
}

fn open(path: &Path) -> SafeTensors<'static> {
    SafeTensors::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Every tensor of `got` equals `want`'s, by name, dtype, shape and bytes, and the names agree.
fn same_tensors(got: &Path, want: &Path) {
    let (g, w) = (open(got), open(want));
    let gn: BTreeSet<&str> = g.names().collect();
    let wn: BTreeSet<&str> = w.names().collect();
    assert_eq!(
        gn,
        wn,
        "{} and {} name different tensors",
        got.display(),
        want.display()
    );
    for name in wn {
        let (gi, gb) = g.read_raw(name).unwrap();
        let (wi, wb) = w.read_raw(name).unwrap();
        assert_eq!(
            (gi.dtype, &gi.shape),
            (wi.dtype, &wi.shape),
            "{name}: dtype or shape"
        );
        assert!(gb == wb, "{name}: bytes differ from {}", want.display());
    }
}

/// The wrapped subset of the tiny tower's own tensor table: what the loader reads packed.
fn tower_wrapped() -> Vec<String> {
    let kinds = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    let mut out: Vec<String> = hf_tensors(&spec(), PREFIX)
        .into_iter()
        .filter(|t| t.kind == HfKind::Linear)
        .map(|t| t.name)
        .filter(|n| kinds.iter().any(|k| n.ends_with(&format!(".{k}.weight"))))
        .collect();
    out.sort();
    out
}

fn mlx_equality(spec: AffineSpec, q_dir: &str, fq_dir: &str, q_digest: &str, fq_digest: &str) {
    let tmp = Tmp::new("qb-mlx");
    let out = tmp.0.join("out");
    let m = make_tiny(spec, &out);
    let packed = out.join(PACKED_DIR).join(MODEL_FILE);
    let twin = out.join(TWIN_DIR).join(MODEL_FILE);
    same_tensors(&packed, &fixture(q_dir, MODEL_FILE));
    same_tensors(&twin, &fixture(fq_dir, MODEL_FILE));
    // Same tensors, same order, same header layout: the files are mlx's byte for byte.
    assert_eq!(
        sha(&packed),
        sha(&fixture(q_dir, MODEL_FILE)),
        "packed file vs {q_dir}"
    );
    assert_eq!(
        sha(&twin),
        sha(&fixture(fq_dir, MODEL_FILE)),
        "twin file vs {fq_dir}"
    );
    assert_eq!(m.packed.content_digest, q_digest);
    assert_eq!(m.twin.content_digest, fq_digest);
    // The twin's dtype map is the source's.
    let (src, tw) = (open(&source()), open(&twin));
    for name in src.names() {
        let (a, b) = (src.info(name).unwrap(), tw.info(name).unwrap());
        assert_eq!(
            (a.dtype, &a.shape),
            (b.dtype, &b.shape),
            "{name}: twin dtype map"
        );
    }
    assert_eq!(src.names().count(), tw.names().count());
    // The wrapped list is the tower's wrapped table, 13 tensors; everything else was copied.
    assert_eq!(m.wrapped, tower_wrapped());
    assert_eq!(m.wrapped.len(), 13);
    assert_eq!(m.dense_copied as usize, src.names().count() - 13);
    assert_eq!(m.bits, spec.bits().bits());
    assert_eq!(m.source.sha256, sha(&source()));
    assert_eq!(m.source.config_sha256, sha(&source_config()));
    // The packed config is the source's plus the block mlx_lm writes, read as this spec.
    let config_text = fs::read_to_string(out.join(PACKED_DIR).join(CONFIG_FILE)).unwrap();
    let config = ojas_io::parse_json(&config_text).unwrap();
    assert_eq!(
        ojas_io::affine_spec_from_config(&config).unwrap(),
        Some(spec)
    );
    let mut got: Vec<(String, String)> = config
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.render()))
        .collect();
    let mlx =
        ojas_io::parse_json(&fs::read_to_string(fixture(q_dir, CONFIG_FILE)).unwrap()).unwrap();
    let mut want: Vec<(String, String)> = mlx
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.render()))
        .collect();
    got.sort();
    want.sort();
    assert_eq!(
        got, want,
        "packed config.json vs {q_dir}'s, member by member"
    );
    assert_eq!(
        fs::read(out.join(TWIN_DIR).join(CONFIG_FILE)).unwrap(),
        fs::read(source_config()).unwrap(),
        "the twin's config is a byte copy"
    );
    // pack -> dequant == twin, through the loader's reader of the packed triple.
    let budget = big();
    let p = open(&packed);
    for name in &m.wrapped {
        let info = tw.info(name).unwrap();
        let (rows, cols) = (info.shape[0] as usize, info.shape[1] as usize);
        let stem = name.strip_suffix(".weight").unwrap();
        let q = read_affine_quantized(&p, stem, spec, rows, cols, &budget)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let deq = dequantize_affine_bf16(&q, &budget).unwrap();
        let (_, twin_bits) = tw.read_bf16_bits(name).unwrap();
        assert_eq!(
            deq.bf16_slice().unwrap(),
            &twin_bits[..],
            "{name}: pack -> dequant vs twin"
        );
        let (_, w) = src.read_bf16_bits(name).unwrap();
        assert_ne!(
            w, twin_bits,
            "{name}: quantisation changed nothing, the check is vacuous"
        );
    }
    verify_quant_base(&out.join(QUANT_BASE_MANIFEST), &source(), &budget)
        .unwrap_or_else(|e| panic!("verify {spec:?}: {e}"));
}

#[test]
fn q8_pack_and_twin_are_mlx_byte_for_byte() {
    mlx_equality(
        AffineSpec::q8(),
        "qwen35_tiny_q8",
        "qwen35_tiny_fq8",
        MLX_Q8_DIGEST,
        MLX_FQ8_DIGEST,
    );
}

#[test]
fn q4_pack_and_twin_are_mlx_byte_for_byte() {
    mlx_equality(
        AffineSpec::q4(),
        "qwen35_tiny_q4",
        "qwen35_tiny_fq4",
        MLX_Q4_DIGEST,
        MLX_FQ4_DIGEST,
    );
}

#[test]
fn the_quantiser_id_is_pinned_with_its_outputs_digests() {
    // A change to what quantize_affine / dequantize_affine_bf16 write moves these digests; the id
    // must move with them (and the golden constants above with it).
    assert_eq!(AFFINE_QUANTISER_ID, "ojas-core.quantize_affine.mlx-gpu.v1");
    assert_eq!(AFFINE_ORACLE_MLX_VERSION, "0.31.2");
    for dir in ["qwen35_tiny_q8", "qwen35_tiny_q4"] {
        let manifest = fs::read_to_string(fixture(dir, "manifest.json")).unwrap();
        let m = ojas_io::parse_json(&manifest).unwrap();
        assert_eq!(
            m.get_str("mlx_version").unwrap(),
            AFFINE_ORACLE_MLX_VERSION,
            "{dir}"
        );
    }
    let tmp = Tmp::new("qb-id");
    for (spec, packed, twin) in [
        (AffineSpec::q8(), MLX_Q8_DIGEST, MLX_FQ8_DIGEST),
        (AffineSpec::q4(), MLX_Q4_DIGEST, MLX_FQ4_DIGEST),
    ] {
        let out = tmp.0.join(format!("q{}", spec.bits().bits()));
        let m = make_tiny(spec, &out);
        assert_eq!(m.quantiser_id, AFFINE_QUANTISER_ID);
        assert_eq!(m.oracle_mlx_version, AFFINE_ORACLE_MLX_VERSION);
        assert_eq!(
            (
                m.packed.content_digest.as_str(),
                m.twin.content_digest.as_str()
            ),
            (packed, twin)
        );
    }
}

#[test]
fn the_q8_output_loads_through_the_resident_loader() {
    let tmp = Tmp::new("qb-load");
    let out = tmp.0.join("out");
    make_tiny(AffineSpec::q8(), &out);
    let packed = out.join(PACKED_DIR).join(MODEL_FILE);
    let config =
        ojas_io::parse_json(&fs::read_to_string(out.join(PACKED_DIR).join(CONFIG_FILE)).unwrap())
            .unwrap();
    let base = load_q8_from(
        &packed,
        &identity_of(&packed, Some(q8_record())),
        &config,
        &cpu(),
    );
    assert!(
        base.is_ok(),
        "load_hf_q8_pinned refused the writer's q8 base: {:?}",
        base.err()
    );
}

#[test]
fn content_digest_ignores_header_order_and_metadata_and_sees_every_byte() {
    assert_eq!(content_digest(&source()).unwrap(), TINY_DIGEST);
    let tmp = Tmp::new("qb-digest");
    let a: Vec<u8> = (0u8..16).collect();
    let b: Vec<u8> = (100u8..108).collect();
    let write = |path: &Path, order: &[usize], meta: &[(&str, &str)], last: u8| {
        let mut a2 = a.clone();
        a2[15] = last;
        let items = [
            TensorOut {
                name: "x.weight",
                dtype: StDtype::BF16,
                shape: &[2, 4],
                data: &a2,
            },
            TensorOut {
                name: "a.bias",
                dtype: StDtype::U32,
                shape: &[2],
                data: &b,
            },
        ];
        let ordered: Vec<TensorOut<'_>> = order
            .iter()
            .map(|&i| TensorOut {
                name: items[i].name,
                dtype: items[i].dtype,
                shape: items[i].shape,
                data: items[i].data,
            })
            .collect();
        write_safetensors(path, &ordered, meta).unwrap();
    };
    let (p1, p2, p3) = (
        tmp.0.join("1.safetensors"),
        tmp.0.join("2.safetensors"),
        tmp.0.join("3.safetensors"),
    );
    write(&p1, &[0, 1], &[], 15);
    write(&p2, &[1, 0], &[("format", "pt")], 15);
    write(&p3, &[0, 1], &[], 14);
    assert_ne!(sha(&p1), sha(&p2), "the two files differ as files");
    assert_eq!(content_digest(&p1).unwrap(), content_digest(&p2).unwrap());
    assert_ne!(content_digest(&p1).unwrap(), content_digest(&p3).unwrap());
}

/// The five output files of a made directory, by relative path.
fn outputs(dir: &Path) -> Vec<(String, Vec<u8>)> {
    [
        format!("{PACKED_DIR}/{MODEL_FILE}"),
        format!("{PACKED_DIR}/{CONFIG_FILE}"),
        format!("{TWIN_DIR}/{MODEL_FILE}"),
        format!("{TWIN_DIR}/{CONFIG_FILE}"),
        QUANT_BASE_MANIFEST.to_string(),
    ]
    .into_iter()
    .map(|rel| {
        let bytes = fs::read(dir.join(&rel)).unwrap_or_else(|e| panic!("{rel}: {e}"));
        (rel, bytes)
    })
    .collect()
}

/// The tiny base rewritten in reverse name order, plus an mtp tensor whose suffix is a wrapped
/// kind's: a source whose file order is not its sorted order.
fn scrambled_source(dir: &Path) -> (PathBuf, PathBuf) {
    let src = open(&source());
    let mut names: Vec<String> = src.names().map(str::to_string).collect();
    names.sort();
    names.reverse();
    let mut kept: Vec<(String, StDtype, Vec<u64>, Vec<u8>)> = names
        .iter()
        .map(|n| {
            let (info, bytes) = src.read_raw(n).unwrap();
            (n.clone(), info.dtype, info.shape, bytes)
        })
        .collect();
    let decoy: Vec<u8> = (0..64 * 64)
        .flat_map(|i: u32| ((i % 251) as u16 | 0x3c00).to_le_bytes())
        .collect();
    kept.insert(
        3,
        (
            "mtp.layers.0.self_attn.q_proj.weight".to_string(),
            StDtype::BF16,
            vec![64, 64],
            decoy,
        ),
    );
    let items: Vec<TensorOut<'_>> = kept
        .iter()
        .map(|(name, dtype, shape, data)| TensorOut {
            name,
            dtype: *dtype,
            shape,
            data,
        })
        .collect();
    let path = dir.join(MODEL_FILE);
    write_safetensors(&path, &items, &[]).unwrap();
    let config = dir.join(CONFIG_FILE);
    fs::copy(source_config(), &config).unwrap();
    (path, config)
}

#[test]
fn make_twice_writes_the_same_bytes_and_keeps_the_source_order() {
    let tmp = Tmp::new("qb-det");
    for spec in [AffineSpec::q8(), AffineSpec::q4()] {
        let bits = spec.bits().bits();
        let (a, b) = (
            tmp.0.join(format!("a{bits}")),
            tmp.0.join(format!("b{bits}")),
        );
        make_from(&source(), &source_config(), spec, PREFIX, &a, &big()).unwrap();
        make_from(
            &source(),
            &source_config(),
            spec,
            PREFIX,
            &b,
            &Budget::new(64 << 20),
        )
        .unwrap();
        assert_eq!(outputs(&a), outputs(&b), "q{bits}: two makes differ");
    }
    let src_dir = tmp.0.join("scrambled");
    fs::create_dir(&src_dir).unwrap();
    let (src, config) = scrambled_source(&src_dir);
    let (a, b) = (tmp.0.join("sa"), tmp.0.join("sb"));
    let m = make_from(&src, &config, AffineSpec::q8(), PREFIX, &a, &big()).unwrap();
    make_from(
        &src,
        &config,
        AffineSpec::q8(),
        PREFIX,
        &b,
        &Budget::new(64 << 20),
    )
    .unwrap();
    assert_eq!(
        outputs(&a),
        outputs(&b),
        "scrambled source: two makes differ"
    );
    assert!(
        !m.wrapped.iter().any(|n| n.starts_with("mtp.")),
        "the mtp decoy was quantised"
    );
    // The packed file's order is the source's, each wrapped weight followed by its scales and
    // biases; the twin's order is the source's.
    let order = |p: &Path| -> Vec<String> {
        let st = open(p);
        let mut v: Vec<(u64, String)> = st
            .names()
            .map(|n| (st.info(n).unwrap().begin, n.to_string()))
            .collect();
        v.sort();
        v.into_iter().map(|(_, n)| n).collect()
    };
    let src_order = order(&src);
    let mut want_packed = Vec::new();
    for n in &src_order {
        want_packed.push(n.clone());
        if m.wrapped.contains(n) {
            let stem = n.strip_suffix(".weight").unwrap();
            want_packed.push(format!("{stem}.scales"));
            want_packed.push(format!("{stem}.biases"));
        }
    }
    assert_eq!(order(&a.join(PACKED_DIR).join(MODEL_FILE)), want_packed);
    assert_eq!(order(&a.join(TWIN_DIR).join(MODEL_FILE)), src_order);
    let packed = open(&a.join(PACKED_DIR).join(MODEL_FILE));
    let decoy = "mtp.layers.0.self_attn.q_proj.weight";
    assert_eq!(packed.info(decoy).unwrap().dtype, StDtype::BF16);
    assert_eq!(
        packed.read_bytes(decoy).unwrap(),
        open(&src).read_bytes(decoy).unwrap()
    );
    verify_quant_base(&a.join(QUANT_BASE_MANIFEST), &src, &big()).unwrap();
}

/// A copy of a made directory, so a test can damage it.
fn copy_made(from: &Path, to: &Path) {
    for sub in [PACKED_DIR, TWIN_DIR] {
        fs::create_dir_all(to.join(sub)).unwrap();
    }
    for (rel, bytes) in outputs(from) {
        fs::write(to.join(rel), bytes).unwrap();
    }
}

/// Flip one bit of tensor `name`'s first data byte in `file`.
fn flip(file: &Path, name: &str) {
    let begin = {
        let st = open(file);
        st.info(name).unwrap().begin
    };
    let mut bytes = fs::read(file).unwrap();
    let header = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let at = (8 + header + begin) as usize;
    bytes[at] ^= 1;
    fs::write(file, bytes).unwrap();
}

fn mismatch_field(r: Result<QuantBaseManifest, QuantBaseError>) -> String {
    match r {
        Err(QuantBaseError::Mismatch { field, .. }) => field,
        other => panic!("expected a Mismatch, got {other:?}"),
    }
}

#[test]
fn verify_refuses_a_flipped_code_scale_twin_value_and_an_edited_manifest() {
    let tmp = Tmp::new("qb-verify");
    let made = tmp.0.join("made");
    let m = make_tiny(AffineSpec::q4(), &made);
    let w = &m.wrapped[0];
    let stem = w.strip_suffix(".weight").unwrap();
    let cases: [(&str, String, &str); 3] = [
        (PACKED_DIR, w.clone(), "packed file sha256"),
        (PACKED_DIR, format!("{stem}.scales"), "packed file sha256"),
        (TWIN_DIR, w.clone(), "twin file sha256"),
    ];
    for (i, (sub, name, field)) in cases.iter().enumerate() {
        let dir = tmp.0.join(format!("damaged{i}"));
        copy_made(&made, &dir);
        verify_quant_base(&dir.join(QUANT_BASE_MANIFEST), &source(), &big()).unwrap();
        flip(&dir.join(sub).join(MODEL_FILE), name);
        let got = mismatch_field(verify_quant_base(
            &dir.join(QUANT_BASE_MANIFEST),
            &source(),
            &big(),
        ));
        assert_eq!(&got, field, "{sub}/{name}");
    }
    let text = m.to_json();
    let edits: [(String, &str); 4] = [
        (
            text.replace("\"dense_copied\": ", "\"dense_copied\": 1"),
            "dense_copied",
        ),
        (text.replace(&m.twin.sha256, &"0".repeat(64)), "twin.sha256"),
        (
            text.replace(&m.packed.content_digest, &"f".repeat(64)),
            "packed.content_digest",
        ),
        (
            text.replace(AFFINE_QUANTISER_ID, "ojas-core.quantize_affine.mlx-gpu.v0"),
            "quantiser_id",
        ),
    ];
    for (i, (edited, field)) in edits.iter().enumerate() {
        assert_ne!(edited, &text, "edit {field} changed nothing");
        let dir = tmp.0.join(format!("edited{i}"));
        copy_made(&made, &dir);
        fs::write(dir.join(QUANT_BASE_MANIFEST), edited).unwrap();
        let got = mismatch_field(verify_quant_base(
            &dir.join(QUANT_BASE_MANIFEST),
            &source(),
            &big(),
        ));
        assert_eq!(&got, field);
    }
    // The manifest round-trips through its own parser.
    assert_eq!(QuantBaseManifest::parse(&text).unwrap(), m);
    // A source other than the recorded one is refused by its sha.
    let dir = tmp.0.join("other-source");
    copy_made(&made, &dir);
    let other = fixture("qwen35_tiny_fq8", MODEL_FILE);
    assert!(matches!(
        verify_quant_base(&dir.join(QUANT_BASE_MANIFEST), &other, &big()),
        Err(QuantBaseError::SourceSha { .. })
    ));
}

/// A small synthetic source: an embedding, one wrapped linear given by `(dtype, shape, data)` and
/// a norm, with a one-member config.
fn synthetic(dir: &Path, wrapped: (StDtype, Vec<u64>, Vec<u8>)) -> (PathBuf, PathBuf) {
    fs::create_dir_all(dir).unwrap();
    let embed: Vec<u8> = (0..4 * 64)
        .flat_map(|i: u32| ((i % 97) as u16 | 0x3c00).to_le_bytes())
        .collect();
    let norm: Vec<u8> = (0..64).flat_map(|_| 0x3f80u16.to_le_bytes()).collect();
    let (dtype, shape, data) = wrapped;
    let items = [
        TensorOut {
            name: "model.embed_tokens.weight",
            dtype: StDtype::BF16,
            shape: &[4, 64],
            data: &embed,
        },
        TensorOut {
            name: "model.layers.0.mlp.gate_proj.weight",
            dtype,
            shape: &shape,
            data: &data,
        },
        TensorOut {
            name: "model.norm.weight",
            dtype: StDtype::BF16,
            shape: &[64],
            data: &norm,
        },
    ];
    let path = dir.join(MODEL_FILE);
    write_safetensors(&path, &items, &[]).unwrap();
    let config = dir.join(CONFIG_FILE);
    fs::write(&config, "{\n \"model_type\": \"synthetic\"\n}").unwrap();
    (path, config)
}

fn bf16_bytes(n: usize, at: Option<(usize, u16)>) -> Vec<u8> {
    let mut v: Vec<u16> = (0..n).map(|i| 0x3c00 | (i % 113) as u16).collect();
    if let Some((i, bits)) = at {
        v[i] = bits;
    }
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn make_refuses_each_bad_request_and_leaves_no_output() {
    let tmp = Tmp::new("qb-refuse");
    let q8 = AffineSpec::q8();
    let out = |i: usize| tmp.0.join(format!("out{i}"));
    let check = |i: usize,
                 r: Result<QuantBaseManifest, QuantBaseError>,
                 ok: &dyn Fn(&QuantBaseError) -> bool| {
        match r {
            Err(e) if ok(&e) => {}
            other => panic!("case {i}: unexpected {other:?}"),
        }
        assert!(
            !out(i).exists(),
            "case {i}: the refused make left {}",
            out(i).display()
        );
    };

    // 0: the source is not the sha the caller pinned.
    let r = make_quant_base(
        &PackRequest {
            source: &source(),
            source_sha256: &"0".repeat(64),
            source_config: &source_config(),
            spec: q8,
            prefix: PREFIX,
            out_dir: &out(0),
        },
        &big(),
    );
    check(0, r, &|e| matches!(e, QuantBaseError::SourceSha { .. }));

    // 1: one shard of two.
    let shard_dir = tmp.0.join("shard");
    fs::create_dir(&shard_dir).unwrap();
    let shard = shard_dir.join("model-00001-of-00002.safetensors");
    fs::copy(source(), &shard).unwrap();
    check(
        1,
        make_from(&shard, &source_config(), q8, PREFIX, &out(1), &big()),
        &|e| matches!(e, QuantBaseError::ShardedSource { .. }),
    );

    // 2: an already-quantised source (mlx's own q8 file, with its scales and biases).
    check(
        2,
        make_from(
            &fixture("qwen35_tiny_q8", MODEL_FILE),
            &source_config(),
            q8,
            PREFIX,
            &out(2),
            &big(),
        ),
        &|e| matches!(e, QuantBaseError::AlreadyQuantised { .. }),
    );

    // 3: a config that already carries a quantization block.
    check(
        3,
        make_from(
            &source(),
            &fixture("qwen35_tiny_q8", CONFIG_FILE),
            q8,
            PREFIX,
            &out(3),
            &big(),
        ),
        &|e| matches!(e, QuantBaseError::AlreadyQuantised { .. }),
    );

    // 4: a wrong prefix finds no wrapped linear.
    check(
        4,
        make_from(
            &source(),
            &source_config(),
            q8,
            "model.language_model.",
            &out(4),
            &big(),
        ),
        &|e| matches!(e, QuantBaseError::NoWrapped { .. }),
    );

    // 5: a wrapped weight stored F32.
    let (src, config) = synthetic(
        &tmp.0.join("f32"),
        (StDtype::F32, vec![8, 64], vec![0u8; 8 * 64 * 4]),
    );
    check(
        5,
        make_from(&src, &config, q8, PREFIX, &out(5), &big()),
        &|e| matches!(e, QuantBaseError::BadWrapped { name, .. } if name == "model.layers.0.mlp.gate_proj.weight"),
    );

    // 6: in-features not a multiple of 64.
    let (src, config) = synthetic(
        &tmp.0.join("ragged"),
        (StDtype::BF16, vec![8, 32], bf16_bytes(8 * 32, None)),
    );
    check(
        6,
        make_from(&src, &config, q8, PREFIX, &out(6), &big()),
        &|e| matches!(e, QuantBaseError::BadWrapped { .. }),
    );

    // 7: a wrapped weight of rank 3.
    let (src, config) = synthetic(
        &tmp.0.join("rank3"),
        (StDtype::BF16, vec![2, 4, 64], bf16_bytes(2 * 4 * 64, None)),
    );
    check(
        7,
        make_from(&src, &config, q8, PREFIX, &out(7), &big()),
        &|e| matches!(e, QuantBaseError::BadWrapped { .. }),
    );

    // 8: an infinite weight.
    let (src, config) = synthetic(
        &tmp.0.join("inf"),
        (
            StDtype::BF16,
            vec![8, 64],
            bf16_bytes(8 * 64, Some((70, 0x7f80))),
        ),
    );
    check(
        8,
        make_from(&src, &config, q8, PREFIX, &out(8), &big()),
        &|e| matches!(e, QuantBaseError::NonFinite { name, .. } if name == "model.layers.0.mlp.gate_proj.weight"),
    );

    // 9: a group whose range overflows f32 (bf16::MAX beside -bf16::MAX): no finite scale.
    let (src, config) = synthetic(
        &tmp.0.join("range"),
        (StDtype::BF16, vec![8, 64], {
            let mut b = bf16_bytes(8 * 64, Some((0, 0x7f7f)));
            b[2..4].copy_from_slice(&0xff7fu16.to_le_bytes());
            b
        }),
    );
    check(
        9,
        make_from(&src, &config, q8, PREFIX, &out(9), &big()),
        &|e| matches!(e, QuantBaseError::NonFinite { .. }),
    );

    // 10: a budget too small for the largest wrapped weight: a typed core refusal, nothing left.
    check(
        10,
        make_from(
            &source(),
            &source_config(),
            q8,
            PREFIX,
            &out(10),
            &Budget::new(1 << 10),
        ),
        &|e| matches!(e, QuantBaseError::Core(_)),
    );

    // 11: a non-empty output directory is refused and left as it was.
    let busy = out(11);
    fs::create_dir(&busy).unwrap();
    fs::write(busy.join("keep.txt"), b"keep").unwrap();
    let r = make_from(&source(), &source_config(), q8, PREFIX, &busy, &big());
    assert!(
        matches!(r, Err(QuantBaseError::OutDirNotEmpty { .. })),
        "{r:?}"
    );
    assert_eq!(fs::read(busy.join("keep.txt")).unwrap(), b"keep");
    assert_eq!(fs::read_dir(&busy).unwrap().count(), 1);

    // An empty output directory is accepted.
    let empty = tmp.0.join("empty");
    fs::create_dir(&empty).unwrap();
    make_from(&source(), &source_config(), q8, PREFIX, &empty, &big()).unwrap();
    assert!(empty.join(QUANT_BASE_MANIFEST).is_file());
}
