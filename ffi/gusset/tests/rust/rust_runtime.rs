//! Runtime hardening regression tests for the Gusset Rust crate.
//!
//! Every test here pins a defect found in the v0.0.1 audit. Each one fails against
//! the pre-fix code; the comment on each names the failure it reproduces.
//!
//! These run in one test binary and share process globals, so no test here touches
//! the shutdown flag or registers an engine handler. Those live in their own test
//! binaries (`rust_shutdown.rs`, and the adopter test in `crates/gusset-example`)
//! precisely because a global that one test mutates is a global every parallel test
//! in the same binary observes.

use gusset::ffi::guard::panic_location_count;
use gusset::ffi::log_event;
use gusset::header::{CallHeader, GUSSET_FLAG_DIAGNOSTIC_ENGINE};
use gusset::pool::{Handle, MAX_POOL_SIZE};
use std::time::{Duration, Instant};

mod common;
use common::{make_pipe, read_ticket_within, Must};

/// Reports whether a descriptor number is currently open in this process.
fn fd_is_open(fd: i32) -> bool {
    unsafe { libc::fcntl(fd, libc::F_GETFD) != -1 }
}

/// Pool size came straight from a caller argument with no ceiling. Each worker is an
/// OS thread with an 8 MiB stack, so `WithPoolSize(1 << 20)` was a request for a
/// million threads and 8 TiB of stack address space.
#[test]
fn open_rejects_pool_size_above_maximum() {
    let (r, w) = make_pipe();

    let over = (MAX_POOL_SIZE + 1) as u32;
    match Handle::open(over, w) {
        Ok(_) => panic!("pool size {} must be refused, not spawned", over),
        Err(e) => {
            assert!(
                e.contains("exceeds maximum"),
                "error should name the ceiling, got: {}",
                e
            );
        }
    }

    // The refusal must leave the caller's descriptors untouched.
    assert!(fd_is_open(w), "refused open must not close the write fd");
    assert!(fd_is_open(r), "refused open must not close the read fd");

    unsafe {
        libc::close(r);
        libc::close(w);
    }
}

/// `Handle` used to take the write descriptor at construction, so an `open` that
/// failed after the `Arc` existed ran `Drop` -> `close` -> `close(fd)` on a
/// descriptor the caller still owned and would close itself. Double-closing an fd
/// number shuts whatever unrelated file has since been handed that number.
///
/// The descriptor is now published only once `open` has fully succeeded, and `close`
/// takes it back with a swap, so it is released exactly once and only by the owner.
#[test]
fn descriptor_ownership_transfers_only_on_successful_open() {
    // A rejected open leaves the descriptor with the caller.
    let (r1, w1) = make_pipe();
    assert!(Handle::open((MAX_POOL_SIZE + 1) as u32, w1).is_err());
    assert!(
        fd_is_open(w1),
        "a handle that never opened must not close the caller's descriptor"
    );
    unsafe {
        libc::close(r1);
        libc::close(w1);
    }

    // A successful open takes ownership, and close releases it exactly once.
    let (r2, w2) = make_pipe();
    let handle = match Handle::open(2, w2) {
        Ok(h) => h,
        Err(e) => panic!("open failed: {}", e),
    };
    assert!(fd_is_open(w2), "an open handle owns a live descriptor");

    assert!(handle.close().is_ok());
    assert!(
        !fd_is_open(w2),
        "close must release the completion pipe descriptor"
    );

    // Second close, and the Drop that follows, must not close it again.
    assert!(handle.close().is_ok());
    drop(handle);
    assert!(
        !fd_is_open(w2),
        "descriptor must stay closed, not be closed twice"
    );

    unsafe {
        libc::close(r2);
    }
}

/// `CallHeader::flags` was read for nothing and unknown bits were silently ignored,
/// so a caller built against a newer header would believe a flag took effect against
/// an older library. Unknown bits are now refused.
#[test]
fn submit_rejects_unknown_header_flags() {
    let (r, w) = make_pipe();
    let handle = match Handle::open(2, w) {
        Ok(h) => h,
        Err(e) => panic!("open failed: {}", e),
    };

    // No such bit in this ABI version.
    let header = CallHeader {
        flags: 1 << 31,
        ..Default::default()
    };
    match handle.submit(header, &[0u8], 0) {
        Ok(_) => panic!("an unknown flag bit must be refused, not ignored"),
        Err(e) => assert!(
            e.contains("unknown CallHeader flag"),
            "error should name the offending bits, got: {}",
            e
        ),
    }

    // The known bit is accepted, so the check rejects the unknown rather than all.
    let known = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    match handle.submit(known, &[0u8], 0) {
        Ok(_) => {}
        Err(e) => panic!("known flag bit must be accepted: {}", e),
    }

    assert!(handle.close().is_ok());
    unsafe {
        libc::close(r);
    }
}

/// The log ring cleared its entire contents on overflow, throwing away every
/// diagnostic collected so far at exactly the moment they mattered, and a single
/// oversized line grew the buffer past its cap without limit.
#[test]
fn log_ring_evicts_oldest_and_stays_bounded() {
    const CAP: usize = 65536;

    fn drain() -> Vec<u8> {
        let mut out = vec![0u8; 1 << 21];
        let mut n = 0usize;
        unsafe {
            gusset::ffi::gusset_drain_logs(out.as_mut_ptr(), out.len(), &mut n);
        }
        out.truncate(n);
        out
    }

    // Part 1: a line larger than the whole ring is truncated, not stored whole.
    // Previously nothing capped a single line, so one oversized message grew the
    // buffer past its budget without limit.
    let _ = drain();
    log_event(&"X".repeat(500_000));
    let stored = drain();
    assert!(
        stored.len() <= CAP,
        "an oversized line must be truncated to the ring budget, stored {} bytes",
        stored.len()
    );

    // Part 2: overflow evicts the oldest lines and keeps the newest. The old
    // implementation called buf.clear() instead, discarding every diagnostic
    // collected so far at exactly the moment they were worth having.
    const LINES: usize = 20_000;
    for i in 0..LINES {
        log_event(&format!("line-{}", i));
    }

    let out = drain();
    assert!(
        out.len() <= CAP,
        "log ring must stay within its 64 KiB budget, drained {} bytes",
        out.len()
    );
    assert!(
        !out.is_empty(),
        "overflow must evict, not clear: the ring should still hold recent lines"
    );

    let text = String::from_utf8_lossy(&out);
    assert!(
        text.contains(&format!("line-{}", LINES - 1)),
        "the newest line must survive eviction"
    );
    assert!(
        !text.contains("line-0\n"),
        "the oldest lines must have been evicted"
    );

    // The ring is process-wide and this binary's other tests can log into it
    // (LOG_RING_DRAIN_LOCK is crate-internal, so it cannot be taken here), so
    // the drain may hold foreign lines between ours. Only this test's own
    // `line-N` lines are judged, and they are judged strictly:
    //  * each is whole, `line-` and digits only;
    //  * their numbers rise by exactly one, so eviction took the oldest first
    //    and never a line from the middle;
    //  * the first line is not the tail of the line evicted before ours (a
    //    half-evicted line would be left at the front of the ring).
    let mut previous: Option<usize> = None;
    for line in text.lines() {
        let Some(digits) = line.strip_prefix("line-") else {
            continue;
        };
        let n: usize = digits
            .parse()
            .unwrap_or_else(|_| panic!("a line-N line must be whole, found {line:?}"));
        if let Some(prev) = previous {
            assert_eq!(n, prev + 1, "lines must be evicted oldest first, in order");
        }
        previous = Some(n);
    }
    let Some(last) = previous else {
        panic!("no line-N line survived in {text:?}");
    };
    assert_eq!(
        last,
        LINES - 1,
        "the newest line must be the last one retained"
    );
    let first_ours = text
        .lines()
        .find_map(|l| {
            l.strip_prefix("line-")
                .and_then(|d| d.parse::<usize>().ok())
        })
        .unwrap_or_else(|| panic!("no line-N line survived"));
    // Scope of the front-fragment check: it catches only a cut of this test's
    // own `line-{first_ours - 1}` line (the line evicted just before our first
    // retained one), left at the front as a proper suffix. It cannot catch a
    // cut foreign line: a foreign line has no known text to compare with, and a
    // front line that does not start with `line-` is indistinguishable from a
    // whole foreign line logged by another test in this binary. It is skipped
    // when the front line is a `line-` line, which the loop above already
    // judges as a whole one, and when our first retained line is `line-0`.
    if let Some(front) = text.lines().next() {
        if !front.starts_with("line-") && first_ours > 0 {
            assert!(
                !format!("line-{}", first_ours - 1).ends_with(front),
                "eviction must drop whole lines, found fragment at the front: {front:?}"
            );
        }
    }
}

/// The panic-location map was an unbounded `Vec<(ThreadId, PanicLocation)>` that only
/// shrank when the panicking thread itself took its entry back. Panics on threads
/// that never take — adopter code, threads Gusset does not own — left entries
/// behind, and `ThreadId`s are never reused, so it grew forever and made every panic
/// an O(n) scan of it.
#[test]
fn panic_locations_stay_bounded_across_unclaimed_panics() {
    // Each thread panics and exits without anyone taking its recorded location,
    // which is exactly the leak shape.
    for _ in 0..600 {
        let t = std::thread::spawn(|| {
            let _ = std::panic::catch_unwind(|| panic!("unclaimed"));
        });
        let _ = t.join();
    }

    let count = panic_location_count();
    assert!(
        count <= 256,
        "panic location map must stay bounded, holds {} entries",
        count
    );
}

/// Reads until EOF or `deadline`, returning the bytes seen and whether EOF came.
fn read_until_eof(fd: i32, deadline: Duration) -> (Vec<u8>, bool) {
    let start = Instant::now();
    let mut bytes = Vec::new();
    while start.elapsed() < deadline {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        if unsafe { libc::poll(&mut pfd, 1, 200) } <= 0 {
            continue;
        }
        let mut buf = [0u8; 4096];
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n == 0 {
            return (bytes, true);
        }
        if n > 0 {
            bytes.extend_from_slice(&buf[..n as usize]);
        }
    }
    (bytes, false)
}

/// A worker publishing a completion upgrades its `Weak<Handle>`. If the caller
/// drops the last `Arc` in that window, the worker's upgrade is the last owner
/// and `Handle::drop` → `close` runs *on that worker*, which then joined its own
/// thread: EDEADLK, a std panic outside every firewall, the rest of the pool
/// detached and the completion pipe never closed. Now the worker skips itself,
/// the others are joined, and the pipe reaches EOF.
///
/// The window is widened deterministically: the pipe is filled first, so the
/// worker sits in its completion-write backoff holding the upgraded `Arc` while
/// the caller drops its own; draining the pipe then lets it finish.
#[test]
fn a_worker_holding_the_last_reference_closes_the_handle_cleanly() {
    let (r, w) = make_pipe();
    let h = match Handle::open(3, w) {
        Ok(h) => h,
        Err(e) => panic!("open: {e}"),
    };
    // open made the write end non-blocking; fill it until it refuses.
    let junk = [0xEEu8; 4096];
    let mut filled = 0usize;
    loop {
        let n = unsafe { libc::write(w, junk.as_ptr() as *const libc::c_void, junk.len()) };
        if n <= 0 {
            break;
        }
        filled += n as usize;
    }
    let header = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    // Mode 9, 2 units: sleeps 20 ms without checking, then echoes.
    let ticket = match h.submit(header, &[9, 2], 0) {
        Ok(t) => t,
        Err(e) => panic!("submit: {e}"),
    };
    // The job takes 20 ms; the worker must be inside its write backoff,
    // holding its upgraded Arc, before our drop. Generous for slow CI.
    std::thread::sleep(Duration::from_millis(1500));
    drop(h);
    let (bytes, eof) = read_until_eof(r, Duration::from_secs(8));
    unsafe { libc::close(r) };
    assert!(
        eof,
        "the completion pipe never closed: close deadlocked on its own worker"
    );
    assert_eq!(
        bytes.len(),
        filled + 8,
        "expected the filler plus exactly one ticket"
    );
    let t = &bytes[filled..];
    assert_eq!(
        u64::from_ne_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]),
        ticket,
        "the stalled completion must still be delivered"
    );
}

/// `gusset_submit` built its input slice before validating it. A length past
/// `isize::MAX` made `slice::from_raw_parts` undefined behaviour (an abort in
/// debug builds, before any firewall), and a null pointer with a length was
/// silently treated as empty input.
#[test]
fn submit_validates_inline_input_before_building_a_slice() {
    use gusset::ffi::status::{FfiStatus, FFI_BAD_ARG, FFI_OK};
    use gusset::ffi::{gusset_buf_alloc, gusset_buf_free, gusset_status_free, gusset_submit};

    let (r, w) = make_pipe();
    let h = match Handle::open(1, w) {
        Ok(h) => h,
        Err(e) => panic!("open: {e}"),
    };
    let raw = std::sync::Arc::as_ptr(&h) as *mut Handle;
    let header = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let mut ticket = 0u64;
    let mut st = FfiStatus::ok();

    let bogus = std::ptr::NonNull::<u8>::dangling().as_ptr();
    for (ptr, len, what) in [
        (std::ptr::null(), 16usize, "null pointer with a length"),
        (bogus as *const u8, usize::MAX, "length past isize::MAX"),
        (bogus as *const u8, 4097, "length past the inline limit"),
    ] {
        let rc = unsafe { gusset_submit(raw, &header, ptr, len, 0, &mut ticket, &mut st) };
        assert_eq!(rc, FFI_BAD_ARG, "{what} must be refused");
        unsafe { gusset_status_free(&mut st) };
    }

    // A buffer submission never reads the inline pair, however bogus it is.
    let mut id = 0u64;
    let mut p = std::ptr::null_mut();
    let rc = unsafe { gusset_buf_alloc(raw, 8, &mut id, &mut p, &mut st) };
    assert_eq!(rc, FFI_OK);
    unsafe { std::ptr::write_bytes(p, 0, 8) };
    let rc = unsafe { gusset_submit(raw, &header, bogus, usize::MAX, id, &mut ticket, &mut st) };
    assert_eq!(rc, FFI_OK, "buffer submission must ignore the inline pair");
    let mut b = [0u8; 8];
    let n = unsafe { libc::read(r, b.as_mut_ptr() as *mut libc::c_void, 8) };
    assert_eq!(n, 8);
    let _ = h.take(ticket);
    let rc = unsafe { gusset_buf_free(raw, id, &mut st) };
    assert_eq!(rc, FFI_OK);
    assert!(h.close().is_ok());
    unsafe { libc::close(r) };
}

/// Bounded concurrency only rules out a full completion pipe if the pipe holds
/// `pool_size` tickets. Linux hands out one-page pipes (512 tickets on 4 KiB
/// pages) under `pipe-user-pages-soft` pressure; open now grows the pipe to fit.
/// On 64 KiB pages (aarch64 kernels such as `-64k`) one page already holds 8192
/// tickets, more than `MAX_POOL_SIZE`, so no pipe is too small: the test then
/// opens the largest pool on a one-page pipe and checks it fits without growth.
#[cfg(target_os = "linux")]
#[test]
fn open_grows_a_one_page_completion_pipe_to_fit_the_pool() {
    let (r, w) = make_pipe();
    let page = unsafe { libc::fcntl(w, libc::F_SETPIPE_SZ, 4096) };
    assert!(page >= 4096, "could not shrink the test pipe");
    let pool = ((page as usize / 8) + 8).min(MAX_POOL_SIZE);
    if pool * 8 <= page as usize {
        eprintln!(
            "one {page}-byte pipe page already holds {} tickets, over MAX_POOL_SIZE \
             {MAX_POOL_SIZE}: the growth path is unreachable here, only the fit is checked",
            page / 8
        );
    }
    let h = match Handle::open(pool as u32, w) {
        Ok(h) => h,
        Err(e) => panic!("open: {e}"),
    };
    let now = unsafe { libc::fcntl(r, libc::F_GETPIPE_SZ) };
    assert!(
        now as usize >= pool * 8,
        "pipe holds {now} bytes, pool of {pool} needs {}",
        pool * 8
    );
    assert!(h.close().is_ok());
    unsafe { libc::close(r) };
}

/// Fills the (non-blocking) write end until it refuses; returns bytes written.
fn fill_pipe(w: i32) -> usize {
    let junk = [0xEEu8; 4096];
    let mut filled = 0usize;
    loop {
        let n = unsafe { libc::write(w, junk.as_ptr() as *const libc::c_void, junk.len()) };
        if n <= 0 {
            return filled;
        }
        filled += n as usize;
    }
}

/// Reads exactly `n` bytes, polling up to `deadline`.
fn read_exact_within(fd: i32, n: usize, deadline: Duration) -> Vec<u8> {
    let start = Instant::now();
    let mut out = Vec::with_capacity(n);
    while out.len() < n && start.elapsed() < deadline {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        if unsafe { libc::poll(&mut pfd, 1, 100) } <= 0 {
            continue;
        }
        let mut buf = vec![0u8; n - out.len()];
        let got = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if got > 0 {
            out.extend_from_slice(&buf[..got as usize]);
        }
    }
    out
}

/// Two defects on the completion path, pinned together because both need a
/// stalled reader:
///
/// 1. The unit left `in_flight()` before its completion was written, so
///    `gusset_shutdown` could report a clean drain while a worker still sat in
///    the up-to-10 s write backoff.
/// 2. A completion whose write timed out was logged and dropped. Its Go waiter
///    and pool permit were stranded forever; after `pool_size` of them every
///    Submit blocked. The worker now keeps retrying until the reader recovers
///    (or the handle closes), with no later submit needed to trigger it.
#[test]
fn a_stalled_completion_counts_as_in_flight_and_is_delivered_after_recovery() {
    let (r, w) = make_pipe();
    let h = match Handle::open(1, w) {
        Ok(h) => h,
        Err(e) => panic!("open: {e}"),
    };
    let filled = fill_pipe(w);
    let header = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let first = match h.submit(header, &[0, 1], 0) {
        Ok(t) => t,
        Err(e) => panic!("submit: {e}"),
    };
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(
        h.in_flight(),
        1,
        "a unit whose completion is not yet written is still in flight"
    );

    // Outlast the old 10 s write timeout, after which the ticket was dropped.
    std::thread::sleep(Duration::from_millis(10_700));
    assert_eq!(
        h.in_flight(),
        1,
        "the worker is still delivering; shutdown must not report a clean drain"
    );

    // The reader recovers. The stalled ticket must arrive with no further
    // submit or completion to trigger it: Go holds a permit per undelivered
    // ticket, so when all of them are stalled nothing else will ever come.
    let junk = read_exact_within(r, filled, Duration::from_secs(5));
    assert_eq!(junk.len(), filled, "could not drain the filler");
    let bytes = read_exact_within(r, 8, Duration::from_secs(5));
    assert_eq!(bytes.len(), 8, "the stalled completion was never delivered");
    assert_eq!(
        u64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]
        ]),
        first,
        "the stalled completion was dropped"
    );
    // The flag is removed just after the write returns; allow that instant.
    let t0 = Instant::now();
    while h.in_flight() != 0 && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        h.take(first).is_ok(),
        "the stalled result must still be collectable"
    );
    assert_eq!(h.in_flight(), 0);
    assert!(h.close().is_ok());
    unsafe { libc::close(r) };
}

/// Each worker's alternate signal stack is at least the documented floor and
/// sits above a guard page.
#[test]
fn workers_get_a_guard_paged_sigaltstack_of_at_least_the_floor() {
    use gusset::pool::sys::{install_sigaltstack, sigaltstack_size, SIGALTSTACK_MIN};
    assert!(sigaltstack_size() >= SIGALTSTACK_MIN);
    let res = std::thread::spawn(|| {
        let guard = install_sigaltstack();
        assert!(guard.is_some(), "install_sigaltstack failed");
        let mut cur: libc::stack_t = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::sigaltstack(std::ptr::null(), &mut cur) };
        assert_eq!(rc, 0);
        assert!(cur.ss_size >= SIGALTSTACK_MIN, "ss_size {}", cur.ss_size);
        // The page just below the stack must be mapped PROT_NONE.
        #[cfg(target_os = "linux")]
        {
            let below = cur.ss_sp as usize - 1;
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
            let perms = maps.lines().find_map(|l| {
                let mut it = l.split_whitespace();
                let range = it.next()?;
                let perms = it.next()?;
                let (lo, hi) = range.split_once('-')?;
                let lo = usize::from_str_radix(lo, 16).ok()?;
                let hi = usize::from_str_radix(hi, 16).ok()?;
                (lo <= below && below < hi).then(|| perms.to_string())
            });
            assert_eq!(
                perms.as_deref(),
                Some("---p"),
                "no guard page below the stack"
            );
        }
        drop(guard);
    })
    .join();
    assert!(res.is_ok());
}

/// The shared ticket reader is the one every Rust test binary waits on. Three of
/// its former copies read with no deadline, so a lost ticket hung the binary
/// until CI's job timeout instead of failing the test that lost it.
#[test]
fn shared_ticket_reader_gives_up_at_its_deadline() {
    let (r, w) = make_pipe();
    let start = Instant::now();
    assert_eq!(read_ticket_within(r, Duration::from_millis(100)), None);
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "a silent pipe held the reader for {:?}",
        start.elapsed()
    );
    unsafe {
        libc::close(r);
        libc::close(w);
    }
}

/// The interface allows a short read, so a ticket written in two halves must
/// still come back whole, and a pipe closed mid-ticket must not be taken for one.
#[test]
fn shared_ticket_reader_reassembles_a_split_ticket_and_refuses_a_torn_one() {
    let ticket: u64 = 0x0102_0304_0506_0708;
    let bytes = ticket.to_ne_bytes();
    let (r, w) = make_pipe();
    let writer = std::thread::spawn(move || {
        for half in bytes.chunks(4) {
            let n = unsafe { libc::write(w, half.as_ptr() as *const libc::c_void, half.len()) };
            assert_eq!(n, 4, "write of a ticket half failed");
            std::thread::sleep(Duration::from_millis(20));
        }
        // Half a ticket, then end-of-file.
        let n = unsafe { libc::write(w, bytes.as_ptr() as *const libc::c_void, 4) };
        assert_eq!(n, 4, "write of the torn half failed");
        unsafe { libc::close(w) };
    });
    assert_eq!(read_ticket_within(r, Duration::from_secs(5)), Some(ticket));
    assert!(writer.join().is_ok());
    assert_eq!(read_ticket_within(r, Duration::from_secs(5)), None);
    unsafe { libc::close(r) };
}

/// I3 with no help from Go: Go's context also sets the cancel flag when its
/// deadline fires, which masks a Rust deadline that does nothing. Here only
/// `timeout_ns` is set and the cancel flag is never touched, so the only thing
/// that can stop a multi-unit job early is `JobContext::check` reading the
/// deadline Rust derived from the header.
///
/// Diagnostic mode 5 checks once per 10 ms unit and runs `input[1]` units: 200
/// units is 2 s of work against a 60 ms deadline. The result must be
/// `Cancelled(DeadlineExceeded)`, not the `Ok` of a job that ran out.
///
/// This test asserts no upper bound on the elapsed time: a wall-clock margin is
/// a statement about the host, and a stall longer than it failed a correct
/// implementation. How promptly the deadline is noticed is judged by what the
/// engine ran, in `tests/rust/rust_deadline.rs`
/// (`a_deadline_stops_a_multi_unit_job_between_units`), which counts the units
/// a deadline lets start and so cannot be pushed over its bound by load.
#[test]
fn deadline_alone_cancels_a_multi_unit_job_with_deadline_exceeded() {
    use gusset::header::CancelReason;
    use gusset::pool::JobResult;

    const DEADLINE: Duration = Duration::from_millis(60);
    let (r, w) = make_pipe();
    let handle = Handle::open(1, w).must("open");
    let header = CallHeader {
        timeout_ns: DEADLINE.as_nanos() as u64,
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };

    let started = Instant::now();
    let ticket = handle.submit(header, &[5, 200], 0).must("submit");
    assert_eq!(read_ticket_within(r, Duration::from_secs(5)), Some(ticket));
    let elapsed = started.elapsed();

    match handle.take(ticket).must("take") {
        JobResult::Cancelled(CancelReason::DeadlineExceeded) => {}
        other => {
            panic!("want Cancelled(DeadlineExceeded) from the Rust deadline alone, got {other:?}")
        }
    }
    assert!(
        elapsed >= DEADLINE,
        "stopped after {elapsed:?}, before the {DEADLINE:?} deadline"
    );
    assert!(handle.close().is_ok());
    unsafe { libc::close(r) };
}

/// The same deadline path at its edges: a timeout that has already passed by
/// the time the worker starts is refused before any unit runs, and a timeout
/// too large to add to an `Instant` never fires early.
#[test]
fn deadline_edges_expire_at_once_or_never_early() {
    use gusset::header::CancelReason;
    use gusset::pool::JobResult;

    let (r, w) = make_pipe();
    let handle = Handle::open(1, w).must("open");

    let expired = CallHeader {
        timeout_ns: 1,
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    // Refused before any unit runs is judged by whether the engine was entered,
    // in `tests/rust/rust_deadline.rs` (`an_expired_deadline_never_enters_the_engine`),
    // not by an elapsed-time bound that a stalled host can exceed. The result
    // here is `Cancelled(DeadlineExceeded)` either way.
    let t1 = handle.submit(expired, &[5, 200], 0).must("submit expired");
    assert_eq!(read_ticket_within(r, Duration::from_secs(5)), Some(t1));
    assert!(matches!(
        handle.take(t1).must("take"),
        JobResult::Cancelled(CancelReason::DeadlineExceeded)
    ));

    let far = CallHeader {
        timeout_ns: u64::MAX,
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let t2 = handle.submit(far, &[5, 3], 0).must("submit far");
    assert_eq!(read_ticket_within(r, Duration::from_secs(5)), Some(t2));
    match handle.take(t2).must("take") {
        JobResult::Ok(out) => assert_eq!(out, vec![5, 0]),
        other => panic!("a u64::MAX timeout must not expire a 30 ms job, got {other:?}"),
    }
    assert!(handle.close().is_ok());
    unsafe { libc::close(r) };
}
