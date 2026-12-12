//! `BackendModule::dequant_affine_bf16` on `WgpuBackend`: bit-equal to
//! `CpuBackend` and MLX's goldens, deferred `NonFinite` fault reporting under
//! `dequant_affine_bf16`, `linear_q_forward` / `linear_q_backward_input` parity,
//! and shape/dtype/placement refusals. Run with `--test-threads=1`.

mod common;
#[path = "../../ojas-core/tests/mlx_affine_common/mod.rs"]
#[allow(dead_code)]
mod mlx_affine_common;

use std::path::Path;

use common::{close, cpu, gpu, host as host_f32, up};
use ojas_core::{
    f32_to_bf16, quantize_affine, AffineSpec, BackendCore, BackendModule, Budget, DType, OjasError,
    Tensor,
};
use ojas_cpu::CpuBackend;
use ojas_wgpu::WgpuBackend;

const OP: &str = "dequant_affine_bf16";
const GIB: u64 = 1 << 30;

fn golden_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../ojas-core/tests/fixtures/mlx_affine")
}

fn host_budget() -> Budget {
    Budget::new(2 * GIB)
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn normal(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit() - 2.0) * 3f32.sqrt()
    }
}

struct Parts {
    packed: Tensor,
    scales: Tensor,
    biases: Tensor,
    spec: AffineSpec,
}

fn host_parts(
    spec: AffineSpec,
    rows: usize,
    groups: usize,
    p: &[u32],
    s: &[u16],
    b: &[u16],
) -> Parts {
    let words = groups * spec.words_per_group();
    let h = host_budget();
    Parts {
        packed: Tensor::from_u32(p, &[rows, words], &h).unwrap(),
        scales: Tensor::from_bf16_bits(s, &[rows, groups], &h).unwrap(),
        biases: Tensor::from_bf16_bits(b, &[rows, groups], &h).unwrap(),
        spec,
    }
}

impl Parts {
    fn up(&self, g: &WgpuBackend) -> Parts {
        Parts {
            packed: g.upload(&self.packed).unwrap(),
            scales: g.upload(&self.scales).unwrap(),
            biases: g.upload(&self.biases).unwrap(),
            spec: self.spec,
        }
    }

    fn cpu(&self, c: &CpuBackend) -> Vec<u16> {
        let out = c
            .dequant_affine_bf16(&self.packed, &self.scales, &self.biases, self.spec)
            .unwrap();
        out.bf16_slice().unwrap().to_vec()
    }

    fn run(&self, g: &WgpuBackend) -> Result<Tensor, OjasError> {
        g.dequant_affine_bf16(&self.packed, &self.scales, &self.biases, self.spec)
    }
}

fn bits_of(t: &Tensor) -> Vec<u16> {
    assert_eq!(t.dtype(), DType::Bf16);
    t.to_host(&host_budget())
        .unwrap()
        .bf16_slice()
        .unwrap()
        .to_vec()
}

fn expect_same(what: &str, got: &[u16], want: &[u16]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        let n = got.iter().zip(want).filter(|(g, w)| g != w).count();
        panic!(
            "{what}: {n} of {} differ, first at {i}: got {:#06x}, want {:#06x}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

fn assert_fault(g: &WgpuBackend, what: &str, op: &str) {
    match g.sync() {
        Err(OjasError::NonFinite { op: got }) => assert_eq!(got, op, "{what}"),
        other => panic!("{what}: expected NonFinite {{ {op} }}, got {other:?}"),
    }
    g.sync()
        .unwrap_or_else(|e| panic!("{what}: a fault is reported once: {e:?}"));
}

fn quantized_parts(spec: AffineSpec, rows: usize, cols: usize, seed: u64) -> Parts {
    let mut rng = SplitMix64(seed);
    let w: Vec<u16> = (0..rows * cols)
        .map(|_| f32_to_bf16(rng.normal() * 0.05))
        .collect();
    let weight = Tensor::from_bf16_bits(&w, &[rows, cols], &host_budget()).unwrap();
    let q = quantize_affine(&weight, spec, &host_budget()).unwrap();
    let (packed, scales, biases) = q.into_parts();
    Parts {
        packed,
        scales,
        biases,
        spec,
    }
}

#[test]
fn wgpu_equals_mlx_goldens_and_cpu() {
    let g = gpu();
    let c = cpu();
    let mut cases = mlx_affine_common::CASES.to_vec();
    cases.push("deq_params_w64");
    for case in cases {
        let golden = mlx_affine_common::load_from(&golden_dir(), case);
        for (bits, spec) in [(8u32, AffineSpec::q8()), (4, AffineSpec::q4())] {
            let tag = format!("{case} q{bits}");
            let (wq_shape, wq) = golden.u32s(&format!("q{bits}.wq"));
            let (sb_shape, scales) = golden.bf16(&format!("q{bits}.scales"));
            let (_, biases) = golden.bf16(&format!("q{bits}.biases"));
            let (_, want) = golden.bf16(&format!("q{bits}.deq"));
            let parts = host_parts(spec, wq_shape[0], sb_shape[1], wq, scales, biases);
            expect_same(&format!("{tag} cpu"), &parts.cpu(&c), want);
            let out = parts
                .up(g)
                .run(g)
                .unwrap_or_else(|e| panic!("{tag}: {e:?}"));
            g.sync().unwrap_or_else(|e| panic!("{tag}: sync {e:?}"));
            expect_same(&format!("{tag} wgpu"), &bits_of(&out), want);
        }
    }
}

/// scale 2^125, code 8, bias -bf16::MAX: the unfused product overflows f32,
/// while the fused multiply-add is finite (`0x7B80`).
#[test]
fn fused_overflow_edge_matches_cpu() {
    let g = gpu();
    let c = cpu();
    let s = vec![f32_to_bf16(2f32.powi(125)); 2];
    let parts = host_parts(AffineSpec::q8(), 2, 1, &[0x0808_0808; 32], &s, &[0xFF7F; 2]);
    let want = parts.cpu(&c);
    assert!(
        want.iter().all(|&x| x == 0x7B80),
        "the CPU reference moved: {want:#x?}"
    );
    let out = parts.up(g).run(g).unwrap();
    g.sync().expect("the fused result is finite, so no fault");
    expect_same("fused edge", &bits_of(&out), &want);
}

#[test]
fn subnormal_scales_and_biases_flush_to_signed_zero() {
    let g = gpu();
    let c = cpu();
    // 0x0040 is a positive bf16 subnormal; 0x8040 is a negative bf16 subnormal.
    let scales = [0x0040u16, 0x8040, 0x0001, 0x8001];
    let biases = [0x8001u16, 0x0001, 0x0040, 0x8040];
    for spec in [AffineSpec::q8(), AffineSpec::q4()] {
        let words = 4 * spec.words_per_group();
        let packed: Vec<u32> = (0..words as u32)
            .map(|i| i.wrapping_mul(0x0102_0304))
            .collect();
        let parts = host_parts(spec, 2, 2, &packed, &scales, &biases);
        let want = parts.cpu(&c);
        let out = parts.up(g).run(g).unwrap();
        g.sync().unwrap();
        expect_same(
            &format!("subnormal {:?}", spec.bits()),
            &bits_of(&out),
            &want,
        );
    }
}

#[test]
fn q4_and_q8_lanes_decode_in_order() {
    let g = gpu();
    let parts = host_parts(AffineSpec::q4(), 1, 1, &[0x7654_3210; 8], &[0x3F80], &[0]);
    let out = parts.up(g).run(g).unwrap();
    g.sync().unwrap();
    let want: Vec<u16> = (0..64).map(|i| f32_to_bf16((i % 8) as f32)).collect();
    expect_same("q4 lanes", &bits_of(&out), &want);

    let parts = host_parts(AffineSpec::q8(), 1, 1, &[0x0403_0201; 16], &[0x3F80], &[0]);
    let out = parts.up(g).run(g).unwrap();
    g.sync().unwrap();
    let want: Vec<u16> = (0..64).map(|i| f32_to_bf16((i % 4 + 1) as f32)).collect();
    expect_same("q8 lanes", &bits_of(&out), &want);
}

#[test]
fn nonfinite_result_and_operands_raise_fault_under_dequant_affine_bf16() {
    let g = gpu();
    for spec in [AffineSpec::q8(), AffineSpec::q4()] {
        // Finite operands whose dequantised bf16 overflows.
        let overflow = host_parts(
            spec,
            1,
            1,
            &vec![u32::MAX; spec.words_per_group()],
            &[0x7F7F],
            &[0x7F7F],
        );
        let _ = overflow.up(g).run(g).unwrap();
        assert_fault(g, &format!("overflow {:?}", spec.bits()), OP);

        // NaN scale.
        let nan_scale = host_parts(
            spec,
            1,
            1,
            &vec![0; spec.words_per_group()],
            &[0x7FC0],
            &[0x0000],
        );
        let _ = nan_scale.up(g).run(g).unwrap();
        assert_fault(g, &format!("nan scale {:?}", spec.bits()), OP);

        // Inf bias.
        let inf_bias = host_parts(
            spec,
            1,
            1,
            &vec![0; spec.words_per_group()],
            &[0x3F80],
            &[0x7F80],
        );
        let _ = inf_bias.up(g).run(g).unwrap();
        assert_fault(g, &format!("inf bias {:?}", spec.bits()), OP);
    }
}

#[test]
fn linear_q_forward_and_backward_input_match_cpu() {
    let g = gpu();
    let c = cpu();
    let rows = 16;
    let cols = 128;
    let hx = host_f32(11, &[3, cols]);
    let hdy = host_f32(12, &[3, rows]);
    let gx = up(&hx);
    let gdy = up(&hdy);

    for spec in [AffineSpec::q8(), AffineSpec::q4()] {
        let parts = quantized_parts(spec, rows, cols, 42);
        let dparts = parts.up(g);

        let cy = c
            .linear_q_forward(&hx, &parts.packed, &parts.scales, &parts.biases, spec)
            .unwrap();
        let gy = g
            .linear_q_forward(&gx, &dparts.packed, &dparts.scales, &dparts.biases, spec)
            .unwrap();
        g.sync().unwrap();
        close(&format!("linear_q_forward {:?}", spec.bits()), &gy, &cy);

        let cdx = c
            .linear_q_backward_input(&hx, &parts.packed, &parts.scales, &parts.biases, spec, &hdy)
            .unwrap();
        let gdx = g
            .linear_q_backward_input(
                &gx,
                &dparts.packed,
                &dparts.scales,
                &dparts.biases,
                spec,
                &gdy,
            )
            .unwrap();
        g.sync().unwrap();
        close(
            &format!("linear_q_backward_input {:?}", spec.bits()),
            &gdx,
            &cdx,
        );
    }
}

#[test]
fn placement_and_shape_refusals() {
    let g = gpu();
    let parts = host_parts(AffineSpec::q8(), 1, 1, &[0; 16], &[0x3F80], &[0]);
    // Host tensor refused as Placement.
    assert!(matches!(
        parts.run(g),
        Err(OjasError::Placement { op: OP, .. })
    ));
    // Shape mismatch refused as Shape.
    let bad_scales = Tensor::from_bf16_bits(&[0x3F80; 2], &[1, 2], &host_budget()).unwrap();
    let dparts = parts.up(g);
    let dbad = g.upload(&bad_scales).unwrap();
    assert!(matches!(
        g.dequant_affine_bf16(&dparts.packed, &dbad, &dparts.biases, AffineSpec::q8()),
        Err(OjasError::Shape { op: OP, .. })
    ));
}
