//! A Qwen3.5 linear-attention layer's ops on the tape, on wgpu: the causal
//! conv1d with SiLU in front of q, k and v, the gated delta rule, the gated
//! RMSNorm on its output, and partial RoPE with text-only MRoPE tables, with
//! the gate form (`sigmoid` for beta, `gdn_log_decay` for g) in a second
//! test. The forward and every leaf gradient must match the CPU tape;
//! modelled on `metal_hybrid_tape.rs` with the same fixture and the same
//! bound.
//!
//! wgpu's contract is a tolerance, not bits (module docs of
//! `ojas_wgpu::backend`): the CPU parity bound is the gated delta rule's
//! `BOUND` of `ojas-wgpu/tests/gdn.rs` (Metal's 2e-4), and a checkpointed
//! segment is compared with the direct recording at 1e-6 rather than for
//! equal bits (a replay on one device is deterministic, so this is expected
//! to hold exactly, but only the tolerance is claimed). The observed margins
//! are printed to stderr (run with `--nocapture`). This is the layer at test size, not the 2B model. A missing
//! adapter fails unless `OJAS_ALLOW_NO_GPU=1`.

use ojas_autograd::{Tape, Var};
use ojas_core::{mrope_text_tables, Backend, Budget, MropeSection, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};
use ojas_wgpu::WgpuBackend;

const B: usize = 1;
const T: usize = 70;
const H: usize = 2;
const DK: usize = 128;
const DV: usize = 16;
const K: usize = 4;
const R: usize = 8;
const EPS: f32 = 1e-6;
/// `max |wgpu - cpu| / max |cpu|` per tensor.
const BOUND: f32 = 2e-4;
/// A checkpointed replay against the direct recording on one device.
const REPLAY: f32 = 1e-6;

fn vals(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            lo + (hi - lo) * ((s >> 40) as f32 / (1u64 << 24) as f32)
        })
        .collect()
}

fn f(seed: u64, shape: &[usize], lo: f32, hi: f32) -> Tensor {
    let n = shape.iter().product();
    Tensor::from_f32(&vals(seed, n, lo, hi), shape, &Budget::new(1 << 30)).unwrap()
}

/// The conv leaves, in order: xq, wq, xk, wk, xv, wv, then the gate leaves.
/// Direct form: g, beta. Gate form: a, a_log, dt_bias, b. Then z and nw.
fn leaves(gates: bool) -> Vec<Tensor> {
    let (cq, cv) = (H * DK, H * DV);
    let mut v = vec![
        f(1, &[B, T, cq], -1.0, 1.0),
        f(2, &[cq, K], -0.5, 0.5),
        f(3, &[B, T, cq], -1.0, 1.0),
        f(4, &[cq, K], -0.5, 0.5),
        f(5, &[B, T, cv], -1.0, 1.0),
        f(6, &[cv, K], -0.5, 0.5),
    ];
    if gates {
        // Qwen's ranges: a around the softplus knee, a_log in [-1, 1],
        // dt_bias in [-7, -2).
        v.push(f(7, &[B, T, H], -2.0, 3.0));
        v.push(f(12, &[H], -1.0, 1.0));
        v.push(f(13, &[H], -7.0, -2.0));
        v.push(f(8, &[B, T, H], -3.0, 3.0));
    } else {
        v.push(f(7, &[B, T, H], -1.0, -0.05));
        v.push(f(8, &[B, T, H], 0.1, 0.9));
    }
    v.push(f(9, &[B, T, H, DV], -2.0, 2.0));
    v.push(f(10, &[DV], 0.5, 1.5));
    v
}

fn names(gates: bool) -> Vec<&'static str> {
    let mut n = vec!["y", "dxq", "dwq", "dxk", "dwk", "dxv", "dwv"];
    n.extend(if gates {
        vec!["da", "da_log", "ddt_bias", "db"]
    } else {
        vec!["dg", "dbeta"]
    });
    n.extend(["dz", "dnw"]);
    n
}

fn tables() -> (Tensor, Tensor) {
    let qwen = MropeSection {
        section: [2, 1, 1],
        interleaved: true,
    };
    mrope_text_tables(0, T, qwen, R, 1e7, &Budget::new(1 << 30)).unwrap()
}

fn layer<Bk: Backend>(t: &mut Tape<Bk>, v: &[Var], gates: bool) -> Result<Var, OjasError> {
    let q = t.causal_conv1d_silu(v[0], v[1])?;
    let q = t.reshape(q, &[B, T, H, DK])?;
    let k = t.causal_conv1d_silu(v[2], v[3])?;
    let k = t.reshape(k, &[B, T, H, DK])?;
    let vv = t.causal_conv1d_silu(v[4], v[5])?;
    let vv = t.reshape(vv, &[B, T, H, DV])?;
    let (g, beta, z, nw) = if gates {
        let g = t.gdn_log_decay(v[6], v[7], v[8])?;
        let beta = t.sigmoid(v[9])?;
        (g, beta, v[10], v[11])
    } else {
        (v[6], v[7], v[8], v[9])
    };
    let o = t.chunked_gdn(q, k, vv, g, beta)?;
    let o = t.gated_rms_norm(o, z, nw, EPS)?;
    let (cos, sin) = tables();
    t.rope_partial(o, cos, sin)
}

fn host<Bk: Backend>(t: &Tape<Bk>, x: &Tensor) -> Vec<f32> {
    if x.device().is_some() {
        t.backend().download(x).unwrap().to_f32_vec().unwrap()
    } else {
        x.to_f32_vec().unwrap()
    }
}

/// The forward and every leaf gradient, on the host.
fn run<Bk: Backend>(be: Bk, gates: bool, checkpoint: bool) -> Vec<Vec<f32>> {
    let mut t = Tape::new(be);
    let v: Vec<Var> = leaves(gates)
        .into_iter()
        .map(|x| {
            let x = if t.backend().id() == ojas_core::BackendId::Cpu {
                x
            } else {
                t.backend().upload(&x).unwrap()
            };
            t.leaf(x).unwrap()
        })
        .collect();
    let y = if checkpoint {
        t.checkpoint(|t| layer(t, &v, gates).map(|y| vec![y]))
            .unwrap()[0]
    } else {
        layer(&mut t, &v, gates).unwrap()
    };
    let r = f(11, &[B, T, H, DV], -1.0, 1.0);
    t.backward_with_grad(y, r).unwrap();
    let mut out = vec![host(&t, t.value(y).unwrap())];
    out.extend(
        v.iter()
            .map(|&v| host(&t, t.grad(v).unwrap().present().unwrap())),
    );
    out
}

fn wgpu() -> Option<WgpuBackend> {
    open_or_skip(
        Gpu::Wgpu,
        "WgpuBackend::open",
        WgpuBackend::open(Budget::new(2 << 30)),
    )
}

fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(1 << 30)).with_numerics(Numerics::Exact)
}

/// Peak-relative error of each tensor against its reference.
fn margins(names: &[&str], got: &[Vec<f32>], want: &[Vec<f32>]) -> Vec<f32> {
    assert_eq!(got.len(), want.len());
    names
        .iter()
        .zip(got)
        .zip(want)
        .map(|((name, g), w)| {
            let peak = w.iter().fold(0.0f32, |p, x| p.max(x.abs()));
            assert!(peak > 0.0, "{name}: an all-zero reference checks nothing");
            let worst = g
                .iter()
                .zip(w)
                .map(|(a, b)| {
                    assert!(a.is_finite(), "{name}: non-finite");
                    (a - b).abs()
                })
                .fold(0.0f32, f32::max);
            eprintln!("{name}: {:.3e} of peak {peak:.3e}", worst / peak);
            worst / peak
        })
        .collect()
}

fn matches_the_cpu_tape(gates: bool) {
    let Some(g) = wgpu() else { return };
    let want = run(cpu(), gates, false);
    let got = run(g, gates, false);
    let names = names(gates);
    for (name, m) in names.iter().zip(margins(&names, &got, &want)) {
        assert!(m <= BOUND, "{name}: {m:.3e} of peak");
    }
}

#[test]
fn the_layer_on_wgpu_matches_the_cpu_tape() {
    matches_the_cpu_tape(false);
}

/// The same layer with beta = sigmoid(b) and g = gdn_log_decay(a, a_log,
/// dt_bias), the form Qwen3.5's GatedDeltaNet records.
#[test]
fn the_gate_form_layer_on_wgpu_matches_the_cpu_tape() {
    matches_the_cpu_tape(true);
}

#[test]
fn a_checkpointed_layer_on_wgpu_matches_the_direct_recording() {
    let (Some(a), Some(b)) = (wgpu(), wgpu()) else {
        return;
    };
    let direct = run(a, false, false);
    let ckpt = run(b, false, true);
    let names = names(false);
    for (name, m) in names.iter().zip(margins(&names, &ckpt, &direct)) {
        assert!(
            m <= REPLAY,
            "{name}: checkpointing moved the values by {m:.3e}"
        );
    }
}
