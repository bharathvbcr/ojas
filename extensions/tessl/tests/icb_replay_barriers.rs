//! A tape's `barrier_after` markers are what replay emits, and the last
//! command's pending hazard still orders the runtime's next dispatch.
//!
//! The barrier counter ([`tessl::infer_trace`]) is process-wide, so every test
//! here holds [`LOCK`] while it runs and this file owns its own process.

#![cfg(target_os = "macos")]

use std::sync::Mutex;

use tessl::runtime::mtl_size;
use tessl::{infer_trace, pipeline_icb, DecodeIcb, DecodeIcbBind, DecodeIcbCommand, GpuRuntime};

static LOCK: Mutex<()> = Mutex::new(());

const N: usize = 32;
const CMDS: usize = 4;

/// What `f` counted.
fn traced<T>(f: impl FnOnce() -> T) -> (T, infer_trace::Snapshot) {
    infer_trace::set_enabled(true);
    let s0 = infer_trace::snapshot();
    let out = f();
    let s1 = infer_trace::snapshot();
    infer_trace::set_enabled(false);
    (out, s1.since(&s0))
}

/// `CMDS` independent `copy_f32` commands (disjoint buffers, no RAW edge), with
/// the given `barrier_after` markers.
fn tape(rt: &GpuRuntime, markers: [bool; CMDS]) -> DecodeIcb {
    let pipe = pipeline_icb(rt, "copy_f32").expect("copy_f32 icb pipeline");
    let n_buf = rt.alloc_buffer_hot(4).unwrap();
    n_buf.write_u32(&[N as u32]);
    // One thread per group: the kernel only needs every element covered.
    let (tg, tptg) = (mtl_size(N, 1, 1), mtl_size(1, 1, 1));
    let bind = |index, buf: &tessl::tensor::GpuBuffer| DecodeIcbBind::Buf {
        index,
        buf: buf.clone(),
        byte_offset: 0,
        gpu_addr: 0,
    };
    let cmds = markers
        .iter()
        .map(|&barrier_after| {
            let src = rt.alloc_buffer_hot(N * 4).unwrap();
            let dst = rt.alloc_buffer_hot(N * 4).unwrap();
            DecodeIcbCommand {
                pipeline: pipe.clone(),
                threadgroups: tg,
                threads_per_tg: tptg,
                binds: vec![bind(0, &src), bind(1, &dst), bind(2, &n_buf)],
                tg_mem: None,
                barrier_after,
                incomplete_binds: 0,
            }
        })
        .collect();
    DecodeIcb::from_commands(rt, cmds).expect("tape")
}

fn replay_barriers(markers: [bool; CMDS]) -> u64 {
    let rt = GpuRuntime::new().expect("runtime");
    let mut dec = tape(&rt, markers);
    let (res, snap) = traced(|| dec.execute(&rt));
    res.expect("execute");
    rt.synchronize().unwrap();
    assert_eq!(snap.dispatches, CMDS as u64, "one dispatch per tape command");
    snap.barriers
}

/// Against the pre-fix code every scope's dispatch leaves `hazard_pending` set,
/// so replay emitted `CMDS - 1` barriers whatever the markers said.
#[test]
fn replay_emits_exactly_the_captured_barrier_markers() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        replay_barriers([false; CMDS]),
        0,
        "no marker, no barrier (before the fix: CMDS - 1)"
    );
    assert_eq!(replay_barriers([true, false, true, false]), 2);
    assert_eq!(replay_barriers([true, true, true, true]), 4);
}

/// The unmarked last command must still be ordered before whatever the runtime
/// encodes next: dropping its pending hazard would be a missing barrier.
///
/// Async encode is what keeps one encoder (and its pending hazard) across
/// scopes; the sync path commits each scope on its own. Buffers are prepared
/// before the tape runs, because a host write waits for the GPU and so
/// commits the open batch, which would clear the hazard under test.
#[test]
fn the_last_unmarked_command_still_orders_the_next_scope() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    type Prep = (
        std::sync::Arc<GpuRuntime>,
        tessl::tensor::GpuBuffer,
        tessl::tensor::GpuBuffer,
        tessl::tensor::GpuBuffer,
    );
    let prep = || -> Prep {
        let rt = GpuRuntime::new().unwrap();
        rt.set_async_encode(true).unwrap();
        let a = rt.alloc_buffer_hot(N * 4).unwrap();
        let b = rt.alloc_buffer_hot(N * 4).unwrap();
        let n = rt.alloc_buffer_hot(4).unwrap();
        n.write_u32(&[N as u32]);
        (rt, a, b, n)
    };
    let live = |(rt, a, b, n): &Prep| {
        let p = rt.pipeline("copy_f32").unwrap();
        let (res, snap) = traced(|| {
            tessl::dispatch::dispatch_1d(rt, &p, N, |bnd| {
                tessl::dispatch::set_gpu_buf(bnd, a, 0);
                tessl::dispatch::set_gpu_buf(bnd, b, 1);
                tessl::dispatch::set_gpu_buf(bnd, n, 2);
            })
        });
        res.unwrap();
        rt.synchronize().unwrap();
        snap.barriers
    };
    let baseline = live(&prep());

    let after = prep();
    let mut dec = tape(&after.0, [false; CMDS]);
    dec.execute(&after.0).unwrap();
    assert_eq!(
        live(&after),
        baseline + 1,
        "the tape's unbarriered last command must be ordered before the next dispatch"
    );
}

/// `[A write (barrier_after=false), Immediate, B (barrier_after=true), A read]`
/// keeps the barrier before the A read.
///
/// The Immediate bind gives the second command no known buffer set. Replay has
/// emitted the captured markers as they are since the barrier-elision pass was
/// removed (575923d); this pins that nothing between them drops the one `true`,
/// which is the only barrier between the write to A and its read.
#[test]
fn an_immediate_bind_keeps_the_barrier_before_the_later_read() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rt = GpuRuntime::new().expect("runtime");
    let pipe = pipeline_icb(&rt, "copy_f32").expect("copy_f32 icb pipeline");
    let n_buf = rt.alloc_buffer_hot(4).unwrap();
    n_buf.write_u32(&[N as u32]);
    let (tg, tptg) = (mtl_size(N, 1, 1), mtl_size(1, 1, 1));
    let bind = |index, buf: &tessl::tensor::GpuBuffer| DecodeIcbBind::Buf {
        index,
        buf: buf.clone(),
        byte_offset: 0,
        gpu_addr: 0,
    };
    let a = rt.alloc_buffer_hot(N * 4).unwrap();
    let b = rt.alloc_buffer_hot(N * 4).unwrap();
    let src = rt.alloc_buffer_hot(N * 4).unwrap();
    let dst = rt.alloc_buffer_hot(N * 4).unwrap();
    let cmd = |binds, barrier_after| DecodeIcbCommand {
        pipeline: pipe.clone(),
        threadgroups: tg,
        threads_per_tg: tptg,
        binds,
        tg_mem: None,
        barrier_after,
        incomplete_binds: 0,
    };
    let cmds = vec![
        cmd(vec![bind(0, &src), bind(1, &a), bind(2, &n_buf)], false),
        cmd(
            vec![
                bind(0, &src),
                bind(1, &dst),
                bind(2, &n_buf),
                DecodeIcbBind::Immediate {
                    index: 3,
                    bytes: 1u32.to_ne_bytes().to_vec(),
                },
            ],
            false,
        ),
        cmd(vec![bind(0, &src), bind(1, &b), bind(2, &n_buf)], true),
        cmd(vec![bind(0, &a), bind(1, &dst), bind(2, &n_buf)], false),
    ];
    let mut dec = DecodeIcb::from_commands(&rt, cmds).expect("tape");
    let (res, snap) = traced(|| dec.execute(&rt));
    res.expect("execute");
    rt.synchronize().unwrap();
    assert_eq!(snap.dispatches, 4, "one dispatch per tape command");
    assert_eq!(snap.barriers, 1, "the captured barrier before the A read must be kept");
}
