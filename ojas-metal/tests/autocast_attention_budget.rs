//! `Autocast::attention_backward` on a bf16-tagged output recomputes the
//! saving form (`attention_forward_saving`) before it differentiates. Under a
//! budget with room for the recompute's outputs and the backward but not for
//! split-K's partials, that recompute must refuse with `CapacityExceeded`
//! (`NoRoom::Refuse`, ft-649b7419) and not finish on the scalar kernel, whose
//! sums round differently from the forward's: the gradients would then come
//! out on other bits than a roomy run's.
//!
//! Sweeping the headroom left after the forward from nothing to ample, every
//! run either refuses or equals the roomy run bit for bit, and none of them
//! dispatches the scalar forward `ojas_attn_gen_fwd`. A characterisation of
//! the current behaviour: it holds at the commit that added the refusal.
//!
//! Q, K and V at `[1, 1, 256 | 4096, 32]` plan 64 split-K ranges (557056
//! partial values, 2.1 MiB), more than the backward itself needs, so some
//! headroom in the sweep fits the backward and not the partials
//! (`ojas-autograd/tests/attention_general.rs`, the same squeeze through a
//! checkpointed `Tape`).
#![cfg(all(target_os = "macos", feature = "metal"))]

use ojas_core::{
    AttentionOpts, Autocast, AutocastMode, BackendCore, BackendFloat, BackendModule, Budget, DType,
    OjasError, Tensor,
};
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{allow_no_gpu, open_or_skip, skip, Gpu, ALLOW_NO_GPU};
use ojas_test_support::vals::vals;

const CAP: u64 = 64 << 20;
const STEP: u64 = 512 << 10;
const TQ: usize = 256;
const TK: usize = 4096;
const D: usize = 32;
/// The scalar general forward, the kernel a refused split-K call must never
/// fall to.
const SCALAR_FWD: &str = "ojas_attn_gen_fwd";

/// A Metal backend with `CAP` bytes of budget, or `None` (one counted skip
/// line) on a machine `OJAS_ALLOW_NO_GPU=1` lets skip: no device, or none
/// with TensorOps, which the attention backward needs.
fn open() -> Option<MetalBackend> {
    let gpu = open_or_skip(
        Gpu::Metal,
        "MetalBackend::new",
        MetalBackend::new(Budget::new(CAP)),
    )?;
    if gpu.has_tensorops() {
        Some(gpu)
    } else if allow_no_gpu() {
        skip(
            Some(Gpu::Metal),
            "autocast_attention_budget",
            "this device has no TensorOps",
        );
        None
    } else {
        panic!(
            "this device has no TensorOps, which Metal's attention backward needs; set \
             {ALLOW_NO_GPU}=1 to skip it explicitly"
        )
    }
}

fn bits(t: &Tensor, host: &Budget) -> Vec<u32> {
    t.to_host(host)
        .expect("read")
        .to_f32_vec()
        .expect("f32")
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The gradients (q, k, v, as bit patterns) of one bf16-region attention on
/// `m`, whose forward ran with the whole budget and whose backward ran with
/// `headroom` bytes of it left free (all of it when `None`).
fn grads_with_headroom(
    m: &MetalBackend,
    host: &Budget,
    headroom: Option<u64>,
) -> Result<[Vec<u32>; 3], OjasError> {
    let ac = Autocast::new(m.clone());
    let up = |seed: u64, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let host_t = Tensor::from_f32(&vals(seed, n, 0.8), shape, host).expect("host");
        m.upload(&host_t).expect("upload")
    };
    let q = up(70, &[1, 1, TQ, D]);
    let k = up(71, &[1, 1, TK, D]);
    let v = up(72, &[1, 1, TK, D]);
    let gy = up(73, &[1, 1, TQ, D]);
    let opts = AttentionOpts::default();
    if headroom.is_none() {
        let planned = m
            .attention_saving_kernel(&q, &k, &v, opts)
            .expect("planner");
        assert_eq!(planned, "splitk", "the shapes must plan the split-K kernel");
    }
    let _region = ac.autocast_region(AutocastMode::Bf16).expect("region");
    let (out, lse) = ac
        .attention_forward_saving(&q, &k, &v, opts)
        .expect("the forward has the whole budget");
    assert!(out.bf16_exact(), "the forward's output is bf16-tagged");
    let _held = headroom.map(|h| {
        let live = m.budget().live_bytes().expect("live bytes");
        let words = usize::try_from((CAP - live - h) / 4).expect("words");
        m.fill(&[words], DType::F32, 0.0)
            .expect("hold the headroom")
    });
    ac.attention_backward(&q, &k, &v, &out, &lse, &gy, opts, false)
        .map(|g| [g.q, g.k, g.v].map(|t| bits(&t, host)))
}

#[test]
fn an_autocast_bf16_recompute_under_a_tight_budget_refuses_rather_than_change_kernel() {
    let host = Budget::new(1 << 26);
    let Some(roomy) = open() else {
        return;
    };
    let want = grads_with_headroom(&roomy, &host, None).expect("the roomy run");
    roomy.sync().expect("sync");
    assert_eq!(
        roomy.kernel_dispatches(SCALAR_FWD),
        0,
        "the roomy run takes the split-K forward, not the scalar one"
    );
    let (mut refused, mut finished) = (0, 0);
    let mut largest_refused = 0u64;
    for step in 0..=48u64 {
        let headroom = step * STEP;
        let m = open().expect("a device opened once opens again");
        match grads_with_headroom(&m, &host, Some(headroom)) {
            Ok(got) => {
                finished += 1;
                assert_eq!(
                    got, want,
                    "headroom {headroom}: the recompute finished on other bits than the roomy run"
                );
            }
            Err(OjasError::CapacityExceeded { .. }) => {
                refused += 1;
                largest_refused = largest_refused.max(headroom);
            }
            Err(e) => panic!("headroom {headroom}: {e:?}"),
        }
        m.sync().expect("sync");
        assert_eq!(
            m.kernel_dispatches(SCALAR_FWD),
            0,
            "headroom {headroom}: the recompute fell to the scalar forward"
        );
    }
    // What the scalar forward would need beyond the live set: the rounded copies
    // of q, k, v and the output gradient, the output and the lse, with no
    // partials. A refusal at or above it is the fallback being refused, not
    // the budget being too small for anything.
    let scalar_need = 4 * (2 * TQ * D + 2 * TK * D + TQ * D + TQ) as u64;
    assert!(
        largest_refused >= scalar_need,
        "the sweep refused up to {largest_refused} bytes of headroom, below the {scalar_need} the \
         scalar forward needs: it never covered the fallback window"
    );
    assert!(
        refused > 0,
        "no headroom in the sweep refused the recompute"
    );
    assert!(
        finished > 0,
        "no headroom in the sweep let the recompute finish"
    );
}
