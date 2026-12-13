//! Slab-backed fault reporting for `dequant_affine_bf16` (replacing the retired 64-word fault
//! ring): >64 pending dequants fit in the 4096-slot status slab with zero `Wait::FaultRing`
//! stalls, raised slab words are reported once and cleared on scan, failure paths leave no stale
//! entry or clean mark, and clean marks propagate to widened copies and withdraw on fault.

use super::*;
use ojas_core::{AffineBits, Tensor};

const OP: &str = "dequant_affine_bf16";
const RETIRED_RING: usize = 64;

fn worker() -> Worker {
    Worker::open(Arc::new(Waits::default()), Budget::new(1 << 36)).expect("Metal device")
}

fn host() -> Budget {
    Budget::new(1 << 24)
}

fn upload(w: &mut Worker, src: Tensor, n: usize) -> Arg {
    match w.command(Cmd::Upload { src }) {
        Ok(Reply::Bufs(b)) if b.len() == 1 => Arg {
            id: b[0].id,
            off: 0,
            n,
        },
        other => panic!("upload: {other:?}"),
    }
}

/// One q8 group on the device.
struct Triple {
    packed: Arg,
    scales: Arg,
    biases: Arg,
}

fn triple(w: &mut Worker, word: u32, scale: u16, bias: u16) -> Triple {
    let h = host();
    Triple {
        packed: upload(w, Tensor::from_u32(&[word; 16], &[16], &h).unwrap(), 16),
        scales: upload(w, Tensor::from_bf16_bits(&[scale], &[1], &h).unwrap(), 1),
        biases: upload(w, Tensor::from_bf16_bits(&[bias], &[1], &h).unwrap(), 1),
    }
}

/// Codes 0, scale 1.0, bias 0.5: every value is 0.5.
fn good(w: &mut Worker) -> Triple {
    triple(w, 0, 0x3F80, 0x3F00)
}

/// Codes 255, scale and bias `bf16::MAX`: finite operands, an overflowing result.
fn overflowing(w: &mut Worker) -> Triple {
    triple(w, u32::MAX, 0x7F7F, 0x7F7F)
}

fn dequant(w: &mut Worker, t: &Triple) -> Res<Reply> {
    w.command(Cmd::DequantAffine {
        packed: t.packed,
        scales: t.scales,
        biases: t.biases,
        bits: AffineBits::Q8,
        rows: 1,
        cols: 64,
    })
}

fn arm(w: &mut Worker, at: DequantFail) {
    assert!(matches!(
        w.command(Cmd::FailNextDequant { at }),
        Ok(Reply::Done)
    ));
}

fn sync(w: &mut Worker) -> Res<Reply> {
    w.command(Cmd::Sync)
}

fn fault_ring_waits(w: &Worker) -> u64 {
    w.waits.snapshot().fault_ring
}

fn values_of(w: &mut Worker, reply: Reply) -> Vec<u16> {
    let Reply::Bufs(b) = reply else {
        panic!("not a buffer: {reply:?}")
    };
    match w.command(Cmd::Read {
        id: b[0].id,
        off: 0,
        len: 64 * 2,
    }) {
        Ok(Reply::Bytes(bytes)) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_ne_bytes(*c))
            .collect(),
        other => panic!("read: {other:?}"),
    }
}

#[track_caller]
fn assert_reports_once(w: &mut Worker, tag: &str) {
    match sync(w) {
        Err(OjasError::NonFinite { op }) => assert_eq!(op, OP, "{tag}"),
        other => panic!("{tag}: expected NonFinite {{ {OP} }}, got {other:?}"),
    }
    assert!(sync(w).is_ok(), "{tag}: a fault is reported once");
}

#[test]
fn over_sixty_four_pending_dequants_use_the_slab_with_zero_fault_ring_waits() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    let before = fault_ring_waits(&w);
    let mut last = None;
    for i in 0..(RETIRED_RING * 2 + 5) {
        last = Some(dequant(&mut w, &t).unwrap_or_else(|e| panic!("dequant {i}: {e:?}")));
    }
    assert_eq!(
        fault_ring_waits(&w),
        before,
        "slab-backed dequant never fires Wait::FaultRing"
    );
    assert_eq!(w.book.borrow().pending.len(), RETIRED_RING * 2 + 5);
    sync(&mut w).unwrap();
    assert_eq!(w.book.borrow().used, 0);
    assert!(w.book.borrow().pending.is_empty());
    assert!(values_of(&mut w, last.unwrap())
        .iter()
        .all(|&v| v == 0x3F00));
}

#[test]
fn a_failed_status_entry_leaves_no_pending_entry_or_mark() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    arm(&mut w, DequantFail::Status);
    let err = dequant(&mut w, &t).expect_err("the status entry was armed to fail");
    assert!(format!("{err:?}").contains("injected"), "{err:?}");
    assert!(w.book.borrow().pending.is_empty());
    for _ in 0..(RETIRED_RING + 8) {
        dequant(&mut w, &t).unwrap();
    }
    assert_eq!(fault_ring_waits(&w), 0);
    sync(&mut w).unwrap();
}

#[test]
fn a_failed_dispatch_drops_its_entry_and_reports_nothing() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    arm(&mut w, DequantFail::Dispatch);
    let err = dequant(&mut w, &t).expect_err("the dispatch was armed to fail");
    assert!(format!("{err:?}").contains("injected"), "{err:?}");
    assert!(w.book.borrow().pending.is_empty());
    sync(&mut w).expect("the slot was never raised, so nothing is reported");
}

#[test]
fn a_raised_slab_slot_is_reported_and_cleared_before_reuse() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    dequant(&mut w, &ok).unwrap();
    dequant(&mut w, &bad).unwrap();
    dequant(&mut w, &ok).unwrap();
    assert_reports_once(&mut w, "one bad dequant of three");
    assert_eq!(w.book.borrow().used, 0);
    for _ in 0..(RETIRED_RING + 8) {
        dequant(&mut w, &ok).unwrap();
    }
    sync(&mut w).expect("a cleared slab slot must not report a clean dequant");
}

#[test]
fn a_refused_output_allocation_recycles_cleanly() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    for _ in 0..8 {
        dequant(&mut w, &t).unwrap();
    }
    assert!(matches!(
        w.command(Cmd::Tune {
            overlap: None,
            ws_limit: None,
            fail_allocs: (0, 1),
        }),
        Ok(Reply::Done)
    ));
    let out = dequant(&mut w, &t).expect("the retry after the recycle succeeds");
    sync(&mut w).unwrap();
    assert_eq!(w.book.borrow().used, 0);
    assert!(values_of(&mut w, out).iter().all(|&v| v == 0x3F00));
}

#[test]
fn a_full_slab_settle_keeps_the_new_dequant_armed() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    dequant(&mut w, &ok).unwrap();
    w.book.borrow_mut().used = SLAB_SLOTS;
    dequant(&mut w, &bad).unwrap();
    assert_eq!(
        w.book.borrow().pending.len(),
        1,
        "only the new entry is pending; the first was drained"
    );
    assert_eq!(fault_ring_waits(&w), 0);
    assert_reports_once(&mut w, "the new entry's own fault survived the slab settle");
    assert_eq!(w.book.borrow().used, 0);
}

// --- the output's clean mark (card ft-bea6ef14) ---------------------------------------------------

/// The output of a dequant of `good`/`overflowing` (one row of 64 bf16 values).
fn out_arg(reply: &Reply) -> Arg {
    let Reply::Bufs(b) = reply else {
        panic!("not a buffer: {reply:?}")
    };
    Arg {
        id: b[0].id,
        off: 0,
        n: 64,
    }
}

fn marked(w: &Worker, a: Arg) -> bool {
    w.known_clean(a, 2)
}

#[test]
fn a_dequant_marks_its_output_clean_on_its_own_entry_and_a_clean_scan_keeps_it() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    let out = out_arg(&dequant(&mut w, &t).unwrap());
    assert!(w.known_clean(out, 2), "the output is marked at once");
    let entry_clears = w
        .book
        .borrow()
        .pending
        .iter()
        .filter(|e| e.clean_of == Some(out.id))
        .count();
    assert_eq!(entry_clears, 1, "the mark rests on the dequant's own entry");
    assert_eq!(w.book.borrow().clean[&out.id].from, Some(t.packed.id));
    sync(&mut w).unwrap();
    assert!(w.known_clean(out, 2), "a clear slab slot keeps the mark");
}

#[test]
fn a_raised_slab_slot_withdraws_the_output_mark_and_its_widened_copy() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    let (good_out, bad_out) = (
        out_arg(&dequant(&mut w, &ok).unwrap()),
        out_arg(&dequant(&mut w, &bad).unwrap()),
    );
    let widen = |w: &mut Worker, x: Arg| match w.command(Cmd::ToF32 { x }) {
        Ok(Reply::Bufs(b)) => Arg {
            id: b[0].id,
            off: 0,
            n: x.n,
        },
        other => panic!("to_f32: {other:?}"),
    };
    let (good_copy, bad_copy) = (widen(&mut w, good_out), widen(&mut w, bad_out));
    assert!(
        marked(&w, bad_out) && w.known_clean(bad_copy, 4),
        "marked until the scan reads the slot"
    );
    assert_reports_once(&mut w, "the overflowing dequant");
    assert!(
        !marked(&w, bad_out),
        "the faulted output is no longer known finite"
    );
    assert!(!w.known_clean(bad_copy, 4), "nor is its widened copy");
    assert!(
        w.known_clean(good_out, 2),
        "the other dequant in the same scan keeps its mark"
    );
    assert!(w.known_clean(good_copy, 4));
}

#[test]
fn a_write_to_the_output_withdraws_its_mark_and_is_not_refused() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    let out = out_arg(&dequant(&mut w, &t).unwrap());
    assert!(w.known_clean(out, 2));
    w.writable("test_write", out)
        .expect("a derived mark is withdrawn, not refused");
    assert!(!w.known_clean(out, 2));
    sync(&mut w).unwrap();
}

#[test]
fn a_dequant_that_fails_leaves_no_mark() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    let before = w.book.borrow().clean.len();
    arm(&mut w, DequantFail::Dispatch);
    dequant(&mut w, &t).expect_err("the dispatch was armed to fail");
    assert_eq!(
        w.book.borrow().clean.len(),
        before,
        "a failed dequant marked a buffer"
    );
    assert!(w.book.borrow().pending.iter().all(|e| e.clean_of.is_none()));
}

fn widen(w: &mut Worker, x: Arg, n: usize) -> Arg {
    match w.command(Cmd::ToF32 { x }) {
        Ok(Reply::Bufs(b)) => Arg {
            id: b[0].id,
            off: 0,
            n,
        },
        other => panic!("to_f32: {other:?}"),
    }
}

#[test]
fn a_widen_whose_allocation_recycles_does_not_inherit_a_mark_the_recycle_withdrew() {
    let mut w = worker();
    let bad = overflowing(&mut w);
    sync(&mut w).unwrap();
    let out = out_arg(&dequant(&mut w, &bad).unwrap());
    assert!(
        matches!(
            w.command(Cmd::Tune {
                overlap: None,
                ws_limit: None,
                fail_allocs: (0, 1),
            }),
            Ok(Reply::Done)
        ),
        "arming the refused allocation"
    );
    assert!(marked(&w, out), "still marked when the widen starts");
    let copy = widen(&mut w, out, 64);
    assert!(!marked(&w, out), "the retry's recycle read the raised slot");
    assert!(
        !w.known_clean(copy, 4),
        "the copy was marked from a mark the recycle had already withdrawn"
    );
    assert_reports_once(&mut w, "the faulted dequant");
}

#[test]
fn freezing_a_finite_window_of_a_widened_faulted_dequant_marks_only_that_window() {
    let mut w = worker();
    let h = host();
    // Row 0 is finite (every value 0.5), row 1 overflows to infinity.
    let packed: Vec<u32> = [[0u32; 16], [u32::MAX; 16]].concat();
    let t = Triple {
        packed: upload(&mut w, Tensor::from_u32(&packed, &[32], &h).unwrap(), 32),
        scales: upload(
            &mut w,
            Tensor::from_bf16_bits(&[0x3F80, 0x7F7F], &[2], &h).unwrap(),
            2,
        ),
        biases: upload(
            &mut w,
            Tensor::from_bf16_bits(&[0x3F00, 0x7F7F], &[2], &h).unwrap(),
            2,
        ),
    };
    sync(&mut w).unwrap();
    let out = match w.command(Cmd::DequantAffine {
        packed: t.packed,
        scales: t.scales,
        biases: t.biases,
        bits: AffineBits::Q8,
        rows: 2,
        cols: 64,
    }) {
        Ok(Reply::Bufs(b)) => Arg {
            id: b[0].id,
            off: 0,
            n: 128,
        },
        other => panic!("dequant: {other:?}"),
    };
    let copy = widen(&mut w, out, 128);
    let (first, rest) = (
        Arg { n: 64, ..copy },
        Arg {
            off: 64 * 4,
            n: 64,
            ..copy
        },
    );
    assert!(w.known_clean(rest, 4), "derived from the unread dequant");
    assert!(matches!(
        w.command(Cmd::Freeze {
            x: first,
            half: false
        }),
        Ok(Reply::Done)
    ));
    assert!(w.known_clean(first, 4), "the window the scan read");
    assert!(
        !w.known_clean(rest, 4),
        "the rest of the copy was never scanned and must not be known finite"
    );
    assert_reports_once(&mut w, "the faulted second row");
}
