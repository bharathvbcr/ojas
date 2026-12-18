//! The dequant fault ring (`DEQUANT_FAULT_WORDS`): its exhaustion is a named wait, a word is held by
//! exactly one pending dequant, and it returns to the ring, zeroed, on every path that ends the
//! dequant: a scan, and each failure after the word was taken.
//!
//! These tests drive the device thread's own `Worker`, so they read the ring's state directly. The
//! invariant behind every one of them ([`assert_ring_whole`]): each of the `DEQUANT_FAULT_WORDS`
//! words is either free or held by exactly one pending entry, never both and never neither, and
//! every free word reads zero. The error paths that cannot be reached from outside are armed with
//! `Cmd::FailNextDequant`.

use super::*;
use ojas_core::{AffineBits, Tensor};

const OP: &str = "dequant_affine_bf16";

fn worker() -> Worker {
    Worker::open(
        Arc::new(Waits::default()),
        Budget::new(1 << 36),
        Arc::new(crate::link::CancelState::default()),
    )
    .expect("Metal device")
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
        group_size: 64,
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

/// Words held by pending entries.
fn held(w: &Worker) -> Vec<usize> {
    w.book
        .borrow()
        .pending
        .iter()
        .filter_map(|e| e.fault_word)
        .collect()
}

fn free(w: &Worker) -> usize {
    w.book.borrow().free_words.len()
}

/// Every word is free, held by one pending entry or quarantined, exactly once, and every free
/// word is zero.
#[track_caller]
fn assert_ring_whole(w: &Worker, tag: &str) {
    let book = w.book.borrow();
    let mut seen = [0u8; DEQUANT_FAULT_WORDS];
    for &i in &book.free_words {
        seen[i] += 1;
        let word = w.fault_words[i].try_contents_u32().unwrap();
        assert_eq!(word[0], 0, "{tag}: free word {i} is not zero");
    }
    for e in &book.pending {
        if let Some(i) = e.fault_word {
            seen[i] += 1;
        }
    }
    for &i in &book.quarantine {
        seen[i] += 1;
    }
    for (i, &n) in seen.iter().enumerate() {
        assert_eq!(
            n, 1,
            "{tag}: ring word {i} is held {n} times (want exactly once)"
        );
    }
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
fn ring_exhaustion_is_a_named_wait_and_a_sync_frees_every_word() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS);
    let before = fault_ring_waits(&w);
    for i in 0..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &t).unwrap_or_else(|e| panic!("dequant {i}: {e:?}"));
    }
    assert_eq!(
        fault_ring_waits(&w),
        before,
        "{DEQUANT_FAULT_WORDS} dequants fit the ring"
    );
    assert_eq!((free(&w), held(&w).len()), (0, DEQUANT_FAULT_WORDS));
    assert_ring_whole(&w, "full");

    let last = dequant(&mut w, &t).unwrap();
    assert_eq!(
        fault_ring_waits(&w),
        before + 1,
        "the next dequant after {DEQUANT_FAULT_WORDS} forces one wait"
    );
    assert_eq!((free(&w), held(&w).len()), (DEQUANT_FAULT_WORDS - 1, 1));
    assert_ring_whole(&w, "after the forced settle");
    sync(&mut w).unwrap();
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS, "a sync scans every entry");
    assert_ring_whole(&w, "after sync");
    assert!(values_of(&mut w, last).iter().all(|&v| v == 0x3F00));
}

#[test]
fn a_word_comes_back_when_the_ring_settle_fails() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    for _ in 0..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &t).unwrap();
    }
    arm(&mut w, DequantFail::RingSettle);
    let err = dequant(&mut w, &t).expect_err("the ring settle was armed to fail");
    assert!(format!("{err:?}").contains("injected"), "{err:?}");
    // It took no word and settled nothing.
    assert_eq!((free(&w), held(&w).len()), (0, DEQUANT_FAULT_WORDS));
    assert_ring_whole(&w, "after a failed ring settle");
    // Unarmed, the same call forces the settle and succeeds.
    dequant(&mut w, &t).unwrap();
    assert_eq!(held(&w).len(), 1);
    assert_ring_whole(&w, "retried");
    sync(&mut w).unwrap();
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS);
}

#[test]
fn a_word_comes_back_when_the_status_entry_fails() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    arm(&mut w, DequantFail::Status);
    let err = dequant(&mut w, &t).expect_err("the status entry was armed to fail");
    assert!(format!("{err:?}").contains("injected"), "{err:?}");
    assert_eq!((free(&w), held(&w).len()), (DEQUANT_FAULT_WORDS, 0));
    assert_ring_whole(&w, "after a failed status entry");
    // And the ring serves a full ring afterwards.
    for _ in 0..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &t).unwrap();
    }
    assert_eq!(fault_ring_waits(&w), 0);
}

#[test]
fn a_word_comes_back_when_the_dispatch_fails_and_nothing_is_reported() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    arm(&mut w, DequantFail::Dispatch);
    let err = dequant(&mut w, &t).expect_err("the dispatch was armed to fail");
    assert!(format!("{err:?}").contains("injected"), "{err:?}");
    // `command` dropped the failed command's entry and gave its word back.
    assert_eq!((free(&w), held(&w).len()), (DEQUANT_FAULT_WORDS, 0));
    assert_ring_whole(&w, "after a failed dispatch");
    sync(&mut w).expect("the word was never raised, so nothing is reported");
}

#[test]
fn a_raised_word_is_reported_zeroed_and_freed() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    dequant(&mut w, &ok).unwrap();
    dequant(&mut w, &bad).unwrap();
    dequant(&mut w, &ok).unwrap();
    assert_reports_once(&mut w, "one bad dequant of three");
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS);
    assert_ring_whole(&w, "after the report");
    // The raised word was zeroed on the way back: every later dequant of a full ring reports nothing.
    for _ in 0..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &ok).unwrap();
    }
    sync(&mut w).expect("a stale fault word reported a clean dequant");
}

#[test]
fn the_dequant_that_forces_the_settle_can_itself_fault() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    for _ in 0..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &ok).unwrap();
    }
    dequant(&mut w, &bad).unwrap();
    assert_eq!(fault_ring_waits(&w), 1);
    assert_eq!(
        held(&w).len(),
        1,
        "the settle drained the full ring, not the next dequant"
    );
    assert_reports_once(&mut w, "the dequant that forced the settle");
}

#[test]
fn a_failed_dequant_on_a_full_ring_neither_leaks_nor_hides_an_earlier_fault() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    dequant(&mut w, &bad).unwrap();
    for _ in 1..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &ok).unwrap();
    }
    arm(&mut w, DequantFail::Dispatch);
    dequant(&mut w, &ok).expect_err("the dispatch was armed to fail");
    // Its forced settle drained the full ring first: the fault is held, the ring is whole and empty.
    assert_eq!((free(&w), held(&w).len()), (DEQUANT_FAULT_WORDS, 0));
    assert_ring_whole(&w, "after the failure");
    assert_reports_once(&mut w, "the earlier fault");
}

/// A recycle (`retrying` after a refused allocation) scans only entries before the current command;
/// a dequant whose output allocation is refused once still completes and leaves the ring whole.
#[test]
fn a_refused_output_allocation_recycles_without_losing_a_word() {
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
    assert_ring_whole(&w, "after a recycled allocation");
    sync(&mut w).unwrap();
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS);
    assert!(values_of(&mut w, out).iter().all(|&v| v == 0x3F00));
}

/// T2: `status_entry` settles `Scan::All` on a full slab while `dequant_affine` holds a word that
/// is in neither `free_words` nor a pending entry. The new entry's own fault must survive that
/// settle, the earlier clean dequant's word must come back, and the ring must stay whole.
#[test]
fn a_full_slab_settle_with_a_word_in_hand_keeps_the_ring_whole_and_the_new_entry_armed() {
    let mut w = worker();
    let (ok, bad) = (good(&mut w), overflowing(&mut w));
    sync(&mut w).unwrap();
    dequant(&mut w, &ok).unwrap();
    // Every status slot taken, as `Cmd::FillSlab` does (served outside `command`).
    w.book.borrow_mut().used = SLAB_SLOTS;
    dequant(&mut w, &bad).unwrap();
    assert_eq!(
        held(&w).len(),
        1,
        "only the new entry is pending; the first was drained"
    );
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS - 1);
    assert_ring_whole(&w, "after a slab settle with a word in hand");
    assert_reports_once(&mut w, "the new entry's own fault survived the slab settle");
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS);
}

/// W1: a drained word that cannot be zeroed is quarantined and retried, never lost, and nothing
/// is reported for it.
#[test]
fn a_word_that_could_not_be_zeroed_is_retried_not_lost() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    dequant(&mut w, &t).unwrap();
    arm(&mut w, DequantFail::Unzero);
    sync(&mut w).expect("a failed zeroing is not a fault of the op");
    assert_eq!(
        (free(&w), w.book.borrow().quarantine.len()),
        (DEQUANT_FAULT_WORDS - 1, 1)
    );
    assert_ring_whole(&w, "while quarantined");
    sync(&mut w).unwrap();
    assert_eq!(
        free(&w),
        DEQUANT_FAULT_WORDS,
        "a word was lost to a failed zeroing"
    );
    assert!(w.book.borrow().quarantine.is_empty());
    assert_ring_whole(&w, "after the retry");
}

/// W1 under pressure: with every other word pending, the quarantined word comes back through the
/// ring settle, so the ring never reports itself full while a word can be recovered.
#[test]
fn a_quarantined_word_is_recovered_by_the_ring_settle() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    dequant(&mut w, &t).unwrap();
    arm(&mut w, DequantFail::Unzero);
    sync(&mut w).unwrap();
    for i in 0..DEQUANT_FAULT_WORDS - 1 {
        dequant(&mut w, &t).unwrap_or_else(|e| panic!("dequant {i}: {e:?}"));
    }
    assert_eq!(fault_ring_waits(&w), 0);
    // All other words pending, one quarantined: the next dequant must settle and then find the word.
    dequant(&mut w, &t).expect("the ring is not lost");
    assert_ring_whole(&w, "after the settle");
}

/// T6: a ring settle that times out fails the dequant cleanly and the ring survives. Driven by
/// `Cmd::FailNextSettle`, so it does not depend on how fast the GPU is, and pinned to the exact
/// `Wait::FaultRing` trigger: a settle for another reason does not consume it.
#[test]
fn a_ring_settle_that_times_out_fails_the_dequant_and_keeps_the_ring_whole() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    for _ in 0..DEQUANT_FAULT_WORDS {
        dequant(&mut w, &t).unwrap();
    }
    assert!(matches!(
        w.command(Cmd::FailNextSettle {
            why: Wait::FaultRing
        }),
        Ok(Reply::Done)
    ));
    assert_eq!(held(&w).len(), DEQUANT_FAULT_WORDS);
    let err = dequant(&mut w, &t).expect_err("the ring settle was armed to time out");
    assert!(
        matches!(&err, OjasError::WaitTimeout { detail, .. } if detail.contains("FaultRing")),
        "{err:?}"
    );
    assert_eq!(fault_ring_waits(&w), 0, "it failed before it waited");
    assert_eq!((free(&w), held(&w).len()), (0, DEQUANT_FAULT_WORDS));
    assert_ring_whole(&w, "after a timed-out ring settle");
    // The hook was spent by the FaultRing settle; the retry waits and succeeds.
    dequant(&mut w, &t).expect("the retry settles and succeeds");
    assert_eq!(fault_ring_waits(&w), 1);
    assert_ring_whole(&w, "after the retry");
    sync(&mut w).unwrap();
    assert_eq!(free(&w), DEQUANT_FAULT_WORDS);
}

/// The hook is per reason: a settle for another trigger leaves it armed for the ring.
#[test]
fn a_settle_timeout_armed_for_the_ring_is_not_consumed_by_a_sync() {
    let mut w = worker();
    let t = good(&mut w);
    sync(&mut w).unwrap();
    assert!(matches!(
        w.command(Cmd::FailNextSettle {
            why: Wait::FaultRing
        }),
        Ok(Reply::Done)
    ));
    dequant(&mut w, &t).unwrap();
    sync(&mut w).expect("a Sync settle is not the ring's");
    assert_eq!(w.book.borrow().fail_settle, Some(Wait::FaultRing));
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
    assert!(w.known_clean(out, 2), "a clear ring word keeps the mark");
    assert_ring_whole(&w, "after a clean scan");
}

#[test]
fn a_raised_ring_word_withdraws_the_output_mark_and_its_widened_copy() {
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
        "marked until the scan reads the word"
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
    assert_ring_whole(&w, "after the withdrawal");
}

/// Nothing public writes a bf16 buffer (every in-place op takes f32), but the worker's own
/// `writable` is the guard, and for a derived mark it withdraws rather than refuses.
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
    assert_ring_whole(&w, "after the write");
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

/// `widen_bf16` reads the source's mark after it allocates: the allocation's retry recycles, whose
/// scan drains the faulted dequant and withdraws the mark, and the copy must not inherit a mark
/// nothing could ever withdraw from it.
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
    assert!(!marked(&w, out), "the retry's recycle read the raised word");
    assert!(
        !w.known_clean(copy, 4),
        "the copy was marked from a mark the recycle had already withdrawn"
    );
    assert_reports_once(&mut w, "the faulted dequant");
}

/// Freezing a finite window of a widened copy makes it a frozen root over what that scan read and
/// nothing more: the rest of the copy came from a dequant that may have faulted.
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
        group_size: 64,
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
