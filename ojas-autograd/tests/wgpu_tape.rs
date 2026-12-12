//! `Tape<WgpuBackend>` against `Tape<CpuBackend>` on the same graph. A missing
//! adapter fails unless `OJAS_ALLOW_NO_GPU=1`. Counts readbacks on the wgpu
//! backend's own budget (`Budget::device_readbacks`), so parallel tests cannot
//! disturb it. The CPU reference runs `Numerics::Exact`.

mod common;

use common::{data, serial};
use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, BackendCore, BackendId, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_test_support::skip::{open_or_skip, open_or_skip_with, Gpu, ALLOW_NO_GPU};
use ojas_wgpu::WgpuBackend;

const TOL: f64 = 1e-4;
const VOCAB: usize = 11;
const DIM: usize = 8;
const ROWS: usize = 6;

struct Graph {
    params: [Var; 3],
    loss: Var,
    root: Var,
}

/// Embedding, linear, silu residual, two reshapes, output linear,
/// cross-entropy. With `doubled` the root is `loss + loss`.
fn record<B: Backend>(tape: &mut Tape<B>, doubled: bool) -> Result<Graph, OjasError> {
    let budget = Budget::new(1 << 20);
    let table = common::place_leaf(
        tape,
        Tensor::from_f32(&data(1, VOCAB * DIM), &[VOCAB, DIM], &budget)?,
    )?;
    let w1 = common::place_leaf(
        tape,
        Tensor::from_f32(&data(2, DIM * DIM), &[DIM, DIM], &budget)?,
    )?;
    let w2 = common::place_leaf(
        tape,
        Tensor::from_f32(&data(3, VOCAB * DIM), &[VOCAB, DIM], &budget)?,
    )?;
    let ids: Vec<u32> = (0..ROWS).map(|i| ((i * 5 + 1) % VOCAB) as u32).collect();
    let tgt: Vec<u32> = (0..ROWS).map(|i| ((i * 3) % VOCAB) as u32).collect();
    let e = tape.embedding(table, Tensor::from_u32(&ids, &[ROWS], &budget)?)?;
    let h = tape.linear(e, w1)?;
    let s = tape.silu(h)?;
    let r = tape.add(h, s)?;
    let r3 = tape.reshape(r, &[2, ROWS / 2, DIM])?;
    let r2 = tape.reshape(r3, &[ROWS, DIM])?;
    let logits = tape.linear(r2, w2)?;
    let loss = tape.cross_entropy(logits, Tensor::from_u32(&tgt, &[ROWS], &budget)?, None)?;
    let root = if doubled { tape.add(loss, loss)? } else { loss };
    Ok(Graph {
        params: [table, w1, w2],
        loss,
        root,
    })
}

fn close(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let scale = want.iter().fold(1.0f64, |m, v| m.max(f64::from(v.abs())));
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (f64::from(*g) - f64::from(*w)).abs();
        assert!(err <= TOL * scale, "{name}[{i}]: wgpu {g} cpu {w}");
    }
}

fn run(gpu: WgpuBackend, doubled: bool) {
    let mut cpu_tape =
        Tape::new(CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact));
    let cg = record(&mut cpu_tape, doubled).unwrap();
    cpu_tape.backward(cg.root).unwrap();

    let mut tape = Tape::new(gpu);
    let before = tape.backend().budget().device_readbacks();
    let g = record(&mut tape, doubled).expect("forward on wgpu");
    tape.backward(g.root).expect("backward on wgpu");
    assert_eq!(
        tape.backend().budget().device_readbacks(),
        before,
        "the tape read a tensor back"
    );

    let loss = tape
        .backend()
        .download(tape.value(g.loss).unwrap())
        .unwrap();
    assert_eq!(
        tape.backend().budget().device_readbacks().0,
        before.0 + 1,
        "the loss is the one readback"
    );
    let got = loss.to_f32_vec().unwrap()[0];
    let want = cpu_tape.value(cg.loss).unwrap().to_f32_vec().unwrap()[0];
    let rel =
        (f64::from(got) - f64::from(want)).abs() / f64::from(want.abs()).max(f64::MIN_POSITIVE);
    assert!(rel <= TOL, "loss: wgpu {got} cpu {want} rel {rel:.3e}");

    for (i, (var, cvar)) in g.params.iter().zip(&cg.params).enumerate() {
        let grad = tape.grad(*var).unwrap().present().expect("leaf gradient");
        assert_eq!(
            grad.device(),
            Some(BackendId::Wgpu),
            "param {i} grad left the device"
        );
        let got = tape.backend().download(grad).unwrap().to_f32_vec().unwrap();
        let want = cpu_tape
            .grad(*cvar)
            .unwrap()
            .present()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        close(&format!("param {i} grad"), &got, &want);
    }
}

fn open() -> Option<WgpuBackend> {
    open_or_skip(
        Gpu::Wgpu,
        "WgpuBackend::open",
        WgpuBackend::open(Budget::new(1 << 28)),
    )
}

/// An adapter that does not open fails the test unless `OJAS_ALLOW_NO_GPU` is exactly `1`.
#[test]
fn a_missing_adapter_fails_unless_explicitly_allowed() {
    let err = "no adapter";
    for refused in [None, Some(""), Some("0"), Some("true"), Some("yes")] {
        let allow = ojas_test_support::skip::allow_from(refused);
        let panicked = std::panic::catch_unwind(|| {
            open_or_skip_with::<(), _>(
                Gpu::Wgpu,
                "WgpuBackend::open",
                Err(err),
                allow,
                false,
                &mut |_| {},
            )
        })
        .expect_err("a missing adapter must fail");
        let text = panicked
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default();
        assert!(text.contains(ALLOW_NO_GPU), "{text}");
    }
    let mut lines = Vec::new();
    let allow = ojas_test_support::skip::allow_from(Some("1"));
    let got = open_or_skip_with::<(), _>(
        Gpu::Wgpu,
        "WgpuBackend::open",
        Err(err),
        allow,
        false,
        &mut |l| lines.push(l),
    );
    assert!(got.is_none());
    assert_eq!(lines.len(), 1, "{lines:?}");
}

/// Leaf gradient bits on `gpu` at `seed`, moved out with `take_grad`. The
/// seeded backward must not read anything back.
fn seeded_grads(gpu: &WgpuBackend, doubled: bool, seed: f32) -> Vec<Vec<u32>> {
    let mut tape = Tape::new(gpu);
    let g = record(&mut tape, doubled).expect("forward on wgpu");
    let before = tape.backend().budget().device_readbacks();
    tape.backward_seeded(g.root, seed)
        .expect("backward on wgpu");
    assert_eq!(
        tape.backend().budget().device_readbacks(),
        before,
        "seeded backward read a tensor back"
    );
    g.params
        .iter()
        .map(|p| {
            let mut grad = tape
                .take_grad(*p)
                .unwrap()
                .present()
                .expect("leaf gradient");
            assert_eq!(grad.device(), Some(BackendId::Wgpu));
            if let Err(e) = grad.device_buffer_mut() {
                panic!("the taken wgpu gradient is not uniquely owned: {e}");
            }
            let host = tape.backend().download(&grad).unwrap();
            host.to_f32_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

/// G6 on a real adapter: seed 0.5 gives exactly half the seed-1 gradients,
/// with the cross-entropy at the root (the root-CE shortcut) and below it.
/// Compared wgpu to wgpu, after checking that wgpu repeats its own bits.
#[test]
fn wgpu_half_seed_halves_gradients_bitwise() {
    let _serial = serial();
    let Some(gpu) = open() else {
        return;
    };
    for doubled in [false, true] {
        let one = seeded_grads(&gpu, doubled, 1.0);
        assert_eq!(
            seeded_grads(&gpu, doubled, 1.0),
            one,
            "doubled {doubled}: wgpu does not repeat its own bits"
        );
        let half = seeded_grads(&gpu, doubled, 0.5);
        for (i, (h, o)) in half.iter().zip(&one).enumerate() {
            let want: Vec<u32> = o
                .iter()
                .map(|b| (f32::from_bits(*b) * 0.5).to_bits())
                .collect();
            assert_eq!(h, &want, "doubled {doubled} param {i}");
        }
    }
}

#[test]
fn wgpu_tape_matches_cpu_and_reads_back_only_the_loss() {
    let _serial = serial();
    if let Some(gpu) = open() {
        run(gpu, false);
    }
}

#[test]
fn wgpu_tape_scales_a_non_root_cross_entropy_on_the_device() {
    let _serial = serial();
    if let Some(gpu) = open() {
        run(gpu, true);
    }
}
