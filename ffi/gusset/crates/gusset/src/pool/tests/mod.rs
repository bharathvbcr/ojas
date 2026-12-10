//! Unit tests for the pool, split by concern. Shared fixtures and the
//! test-only injection points production code reaches as `tests::` live
//! here; `respawn_and_failed_open_release_threads_and_mappings` re-executes
//! itself as `pool::tests::...`, so it stays at this level too.

mod completion;
mod engine;
mod respawn;
mod submit;
pub(super) use respawn::{
    injected_delay, injected_delay_ms, DELAY_AFTER_EXIT, DELAY_BEFORE_CLEAR, DELAY_BEFORE_REMOVE,
    FAILING_WORKER_MS,
};

use super::*;
use crate::header::GUSSET_FLAG_DIAGNOSTIC_ENGINE;

// The helpers every Rust test binary shares; see that file for why it lives
// outside this crate's `src`.
#[path = "../../../../../tests/rust/common/mod.rs"]
mod common;
use common::{make_pipe, read_ticket, Must};

/// Number of further worker spawns to allow before failing, or -1 to disable.
///
/// Compiled only under `cfg(test)`, so the injection point in
/// `spawn_workers_locked` does not exist in a shipped `libgusset.a`.
static SPAWN_FAIL_COUNTDOWN: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);

/// The thread that armed the injector. Only its spawns are failed.
///
/// The countdown is process-global and `cargo test` runs unit tests on
/// parallel threads. `INJECT_LOCK` serialised the tests that *arm* it, but a
/// test that merely opens a handle took no lock, so its `open` could consume
/// the armed failure and fail with "injected spawn failure" (roughly one run
/// in three under `--release`). Scoping the injection to the arming thread
/// removes the cross-talk rather than asking every future test to lock.
static ARMED_BY: Mutex<Option<thread::ThreadId>> = Mutex::new(None);

/// Serialises the tests that arm the injector.
static INJECT_LOCK: Mutex<()> = Mutex::new(());

/// Serialises tests that install or clear the process-global engine registry.
///
/// `cargo test` runs this module's tests in parallel, and the registry is
/// one map for the process. A test that calls `clear_engine_handlers`
/// would otherwise delete an opcode another test is still dispatching.
static REGISTRY_TEST_LOCK: Mutex<()> = Mutex::new(());

fn arm_spawn_failure(after: i64) {
    *lock_recover(&ARMED_BY) = Some(thread::current().id());
    SPAWN_FAIL_COUNTDOWN.store(after, Ordering::Release);
}

fn disarm_spawn_failure() {
    SPAWN_FAIL_COUNTDOWN.store(-1, Ordering::Release);
    *lock_recover(&ARMED_BY) = None;
}

pub(super) fn spawn_should_fail() -> bool {
    if *lock_recover(&ARMED_BY) != Some(thread::current().id()) {
        return false;
    }
    let remaining = SPAWN_FAIL_COUNTDOWN.load(Ordering::Acquire);
    if remaining < 0 {
        return false;
    }
    if remaining == 0 {
        return true;
    }
    SPAWN_FAIL_COUNTDOWN.store(remaining - 1, Ordering::Release);
    false
}

/// True when `fd` is open *and still refers to the same pipe as `read_fd`*.
///
/// `fcntl(F_GETFD)` alone is not enough: a descriptor number that Gusset closed
/// can be handed straight back out by a later `open` in another thread, and the
/// check would then pass against exactly the bug it exists to catch. Writing a
/// sentinel and reading it off the far end tests identity, not just liveness.
fn still_the_same_pipe(write_fd: i32, read_fd: i32) -> bool {
    let out: [u8; 1] = [0xA5];
    // SAFETY: writing one byte from a valid stack buffer to a candidate fd.
    let n = unsafe { libc::write(write_fd, out.as_ptr() as *const libc::c_void, 1) };
    if n != 1 {
        return false;
    }
    let mut back = [0u8; 1];
    // SAFETY: reading one byte into a valid stack buffer.
    let n = unsafe { libc::read(read_fd, back.as_mut_ptr() as *mut libc::c_void, 1) };
    n == 1 && back[0] == 0xA5
}

/// An `open` that fails after the `Arc` exists must not close the caller's fd.
///
/// `Handle` used to take the write descriptor in its constructor, so the `Arc`
/// drop on a late failure path ran `close()` on a descriptor ownership had never
/// transferred for. The caller then closed it again, and in a process that had
/// meanwhile opened a file, the second close landed on an unrelated descriptor.
///
/// Miri cannot run pipe(2) or the worker threads, so this is skipped there; the
/// fd-ownership logic it covers is not the kind Miri checks for.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn failed_open_leaves_the_completion_fd_with_the_caller() {
    let _serialise = lock_recover(&INJECT_LOCK);
    let (r, w) = make_pipe();

    // Allow two workers, then fail: the failure has to land *after* the Arc and
    // its Drop exist, which is the only window in which the old code could
    // close a descriptor it did not own.
    arm_spawn_failure(2);
    let result = Handle::open(4, w);
    disarm_spawn_failure();

    match result {
        Ok(_) => panic!("injected spawn failure did not fail the open"),
        Err(e) => assert!(
            e.contains("injected spawn failure"),
            "open failed for an unexpected reason: {}",
            e
        ),
    }

    assert!(
        still_the_same_pipe(w, r),
        "open() failed but closed the caller's completion descriptor: ownership \
             must transfer only once the pool is fully up"
    );
    assert_fd_flags_untouched(w, "an open that failed spawning its workers");

    // SAFETY: both descriptors are still owned by this test.
    unsafe {
        libc::close(w);
        libc::close(r);
    }
}

/// The completion descriptor is closed by exactly one `close(2)`, however many
/// times release is asked for. The close is counted through the seam rather
/// than observed: a second close of one number is invisible (EBADF), or closes
/// another thread's file once the number is reused, which no deterministic
/// test can arrange.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn the_completion_descriptor_is_closed_by_exactly_one_close() {
    let (r, w) = make_pipe();
    let handle = Handle::open(1, w).must("open");

    let mut closes: Vec<i32> = Vec::new();
    for _ in 0..3 {
        handle.release_pipe_with(|fd| {
            sys::close_fd_with(fd, |f| {
                closes.push(f);
                // SAFETY: `f` is the descriptor this handle owns.
                unsafe { libc::close(f) }
            })
        });
    }
    assert_eq!(
        closes,
        vec![w],
        "three releases must close the descriptor once, and never the -1 left behind"
    );

    // The real close path finds nothing left to close.
    handle.close().must("close");
    // SAFETY: the read end belongs to this test.
    unsafe { libc::close(r) };
}

/// A release after the first reaches the real `close(2)` with -1, never with
/// the number the handle gave up: the descriptor is *taken* (`swap(-1)`), not
/// merely read.
///
/// The count test above sees a load in place of the swap through its closure.
/// This one sees it through the effect, with the real close. The first release
/// is given a close that does nothing, which stands in for "the number now
/// belongs to someone else": `w` stays open and is the only file at that
/// number. A second release that still held the number would close it, and the
/// write below would fail with EBADF.
///
/// The number is never freed and re-acquired (no `dup2` onto a released
/// number): `cargo test` runs the other tests of this module on parallel
/// threads, and one of them could be handed the freed number in between, so
/// the `dup2` would close that thread's file. A second `libc::close` inside
/// `close_fd` itself is out of scope here, as in the count test: it is accepted
/// by design (see `sys::close_fd`).
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn a_second_release_cannot_close_the_descriptor_it_gave_up() {
    let (r, w) = make_pipe();
    let handle = Handle::open(1, w).must("open");

    let mut handed_back = Vec::new();
    handle.release_pipe_with(|fd| handed_back.push(fd));
    assert_eq!(
        handed_back,
        vec![w],
        "the first release must hand back the descriptor the handle owned"
    );

    handle.release_pipe_with(sys::close_fd);
    assert!(
        still_the_same_pipe(w, r),
        "a second release closed the descriptor the first one gave up: the handle \
         must swap the number out for -1, not read it"
    );

    // SAFETY: `w` was never closed by the handle, so this test still owns it,
    // as it does the read end.
    unsafe {
        libc::close(w);
        libc::close(r);
    }
}

/// Fails if `fd` carries O_NONBLOCK, or (on Darwin) F_SETNOSIGPIPE: the two
/// flags `open` sets on a descriptor it takes ownership of.
fn assert_fd_flags_untouched(fd: i32, what: &str) {
    // SAFETY: F_GETFL on a descriptor the caller owns reads its status flags.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    assert!(flags >= 0, "F_GETFL failed on the caller's descriptor");
    assert_eq!(
        flags & libc::O_NONBLOCK,
        0,
        "{what} left the caller's descriptor O_NONBLOCK: a refused open must not \
             mutate a descriptor it never took"
    );
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "watchos",
        target_os = "tvos"
    ))]
    {
        // XNU's F_GETNOSIGPIPE (sys/fcntl.h); libc exports only SO_NOSIGPIPE.
        const F_GETNOSIGPIPE: libc::c_int = 74;
        // SAFETY: as above, a read of one descriptor flag.
        let nosigpipe = unsafe { libc::fcntl(fd, F_GETNOSIGPIPE) };
        assert_eq!(
            nosigpipe, 0,
            "{what} left the caller's descriptor NOSIGPIPE"
        );
    }
}

/// An `open` refused for its arguments leaves the caller's descriptor as it
/// was handed in.
///
/// `open` used to set O_NONBLOCK (and NOSIGPIPE on Darwin) before checking
/// the pool size, so a refused open still changed the blocking mode of a
/// descriptor whose ownership never transferred, and the caller went on
/// writing to it with EAGAIN it had not asked for.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn refused_open_does_not_mutate_the_callers_descriptor() {
    let (r, w) = make_pipe();

    let refused = Handle::open(MAX_POOL_SIZE as u32 + 1, w);
    match refused {
        Ok(_) => panic!("a pool above MAX_POOL_SIZE was accepted"),
        Err(e) => assert!(e.contains("exceeds maximum"), "unexpected refusal: {e}"),
    }
    assert_fd_flags_untouched(w, "an open refused for its pool size");
    assert!(
        still_the_same_pipe(w, r),
        "a refused open closed the caller's descriptor"
    );

    // SAFETY: both descriptors are still owned by this test.
    unsafe {
        libc::close(w);
        libc::close(r);
    }
}

/// A worker's stack is 8 MiB because Gusset asked for it (I5, R8).
///
/// Read back from the thread that actually ran the job, through the real pool.
/// A deep-recursion probe cannot distinguish this from the platform default on
/// glibc or darwin, which is why R8 previously had no gate outside a musl host.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn worker_stack_is_explicitly_sized_not_inherited() {
    let _serialise = lock_recover(&INJECT_LOCK);
    let (r, w) = make_pipe();
    // R3 forbids `expect`, in test code too since clippy gained --all-targets.
    let handle = match Handle::open(1, w) {
        Ok(h) => h,
        Err(e) => panic!("open failed: {}", e),
    };

    let header = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let ticket = match handle.submit(header, &[8], 0) {
        Ok(t) => t,
        Err(e) => panic!("submit failed: {}", e),
    };

    // Drain the completion ticket so the worker never blocks writing it.
    let mut buf = [0u8; 8];
    let mut got = 0usize;
    while got < buf.len() {
        // SAFETY: reading into a valid stack buffer from the pipe's read end.
        let n = unsafe {
            libc::read(
                r,
                buf.as_mut_ptr().add(got) as *mut libc::c_void,
                buf.len() - got,
            )
        };
        assert!(n > 0, "completion pipe read failed");
        got += n as usize;
    }
    assert_eq!(u64::from_ne_bytes(buf), ticket);

    let result = match handle.take(ticket) {
        Ok(r) => r,
        Err(e) => panic!("take failed: {}", e),
    };
    let reported = match result {
        JobResult::Ok(out) => {
            assert_eq!(out.len(), 8, "mode 8 returns a u64");
            let mut b = [0u8; 8];
            b.copy_from_slice(&out);
            u64::from_le_bytes(b) as usize
        }
        other => panic!("expected Ok from diagnostic mode 8, got {:?}", other),
    };

    assert_ne!(
        reported, 0,
        "the worker could not read its own stack size, so I5's 8 MiB guarantee \
             is unverified on this platform rather than confirmed"
    );
    assert!(
        reported >= WORKER_STACK_SIZE,
        "worker ran on a {} byte stack, below the {} bytes Gusset requests; on musl \
             the inherited default is 128 KiB (I5/R8)",
        reported,
        WORKER_STACK_SIZE
    );

    handle.close().must("close");
    // SAFETY: the read end is still owned by this test; close() took the write end.
    unsafe {
        libc::close(r);
    }
}

/// The thread whose `Handle::open` sizes the pipe for bare tickets only,
/// as when the pipe cannot grow to hold inline records. Scoped to one
/// thread like the spawn injector (R7 rules out `thread_local!`), so
/// concurrently running tests are unaffected.
static FORCE_TICKET_ONLY: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);

pub(super) fn force_ticket_only() -> bool {
    *lock_recover(&FORCE_TICKET_ONLY) == Some(std::thread::current().id())
}

/// True once the pipe has a completion to read, within `ms`.
fn completion_ready_within(read_fd: i32, ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd: read_fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd on the stack.
    let n = unsafe { libc::poll(&mut pfd, 1, ms) };
    n == 1 && pfd.revents & libc::POLLIN != 0
}

/// Trace id that makes the worker running the unit exit after completing
/// it. Compiled only under `cfg(test)`, like the spawn injection.
pub(super) const KILL_TRACE: [u8; 16] = *b"gusset:kill-unit";

/// Kills `n` distinct workers: each runs one marked job, delivers its
/// completion and exits. Returns once all `n` are joinable.
///
/// The jobs sleep 20 ms, so every submit lands before the first death:
/// a submit after a death would reap and respawn it, and the exits
/// counted here would no longer be the ones this call caused.
fn kill_workers(handle: &Handle, read_fd: i32, n: usize) {
    let header = CallHeader {
        trace_id: KILL_TRACE,
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let before = handle.exited.load(Ordering::Acquire);
    for _ in 0..n {
        if let Err(e) = handle.submit(header, &[9, 2], 0) {
            panic!("submit to kill a worker failed: {e}");
        }
    }
    for _ in 0..n {
        assert!(
            completion_ready_within(read_fd, 5_000),
            "kill job never completed"
        );
        read_ticket(read_fd);
    }
    let start = std::time::Instant::now();
    loop {
        // Counted and joinable: `exited` rises in the worker's last drop,
        // a moment before its JoinHandle reports finished, and a reap in
        // between would find nothing to reap yet.
        let (finished, len) = {
            let w = lock_recover(&handle.workers);
            (w.iter().filter(|h| h.is_finished()).count(), w.len())
        };
        let exited = handle.exited.load(Ordering::Acquire);
        if exited >= before + n && finished >= n {
            return;
        }
        if start.elapsed() > std::time::Duration::from_secs(5) {
            panic!(
                "marked workers never exited: exited {exited} (from {before}), \
                     {finished} of {len} finished, {n} expected"
            );
        }
        std::thread::yield_now();
    }
}

/// A respawn that fails must be retried by the next submit (I4, I5).
///
/// `ensure_workers` consumed the `exited` count before spawning the
/// replacements. When that spawn failed (the OS out of threads), the count
/// was already 0, so every later submit took the fast path and never
/// retried: the pool stayed shrunk for the handle's lifetime, and with no
/// worker left a submission was accepted, queued, and never run. Covers a
/// total failure (pool of 1) and a partial one (pool of 3, one of two
/// replacements spawned before the failure).
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn failed_respawn_is_retried_by_the_next_submit() {
    let _serialise = lock_recover(&INJECT_LOCK);
    let header = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    // (pool size, workers to kill, spawns allowed before the failure)
    for (pool, kill, allow) in [(1usize, 1usize, 0i64), (3, 2, 1)] {
        let (r, w) = make_pipe();
        let handle = match Handle::open(pool as u32, w) {
            Ok(h) => h,
            Err(e) => panic!("open failed: {e}"),
        };
        kill_workers(&handle, r, kill);

        arm_spawn_failure(allow);
        let refused = handle.submit(header, &[0, 1], 0);
        disarm_spawn_failure();
        match refused {
            Ok(_) => panic!("pool {pool}: injected respawn failure did not fail the submit"),
            Err(e) => assert!(
                e.contains("injected spawn failure"),
                "unexpected error: {e}"
            ),
        }

        // No further worker dies: the only thing that can bring the
        // pool back is the next submit retrying the respawn. Pool 1 has
        // no worker left at all, so its unit can only run on a retry.
        let alive = lock_recover(&handle.workers).len();
        assert_eq!(
            alive,
            pool - kill + allow as usize,
            "pool {pool}: survivors"
        );

        if let Err(e) = handle.submit(header, &[0, 1], 0) {
            panic!("pool {pool}: submit after the failed respawn refused: {e}");
        }
        assert!(
            completion_ready_within(r, 5_000),
            "pool {pool}: a submission after a failed respawn never ran; {} of {pool} \
                 workers alive",
            lock_recover(&handle.workers)
                .iter()
                .filter(|h| !h.is_finished())
                .count()
        );
        read_ticket(r);
        assert_eq!(
            lock_recover(&handle.workers).len(),
            pool,
            "pool {pool}: the retry must restore the full pool"
        );

        handle.close().must("close");
        // SAFETY: the read end is still owned by this test.
        unsafe {
            libc::close(r);
        }
    }
}

/// Respawns and failed opens release every thread, descriptor and mapping
/// they create (I4, I5): the dead worker's stack and `sigaltstack`, the
/// workers a partial open spawned, and nothing of the caller's pipe.
///
/// Needs the test-only kill hook and spawn injection, so it lives here,
/// but the counts are process-wide (`/proc/self`) and every other unit
/// test runs in parallel. It therefore re-executes this test binary for
/// itself alone and measures there.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn respawn_and_failed_open_release_threads_and_mappings() {
    const CHILD: &str = "GUSSET_RESPAWN_HYGIENE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let exe = match std::env::current_exe() {
            Ok(p) => p,
            Err(e) => panic!("current_exe: {e}"),
        };
        let out = std::process::Command::new(exe)
            .args([
                "--exact",
                "pool::tests::respawn_and_failed_open_release_threads_and_mappings",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            // glibc creates a malloc arena lazily, when a thread finds every
            // existing one locked, and never unmaps it: a 132 KiB heap and
            // the rest of its 64 MiB reservation, two lines of
            // /proc/self/maps. How many arenas exist after N lifetimes
            // depends on lock contention, up to 8 per CPU, so the count
            // drifted by exactly those two lines in some runs and not
            // others once Close gained its joiner thread. That is the
            // allocator's cache, not a pool resource. One arena keeps
            // malloc on the main heap, so every mmap left in the count is
            // one the pool made: thread stacks and sigaltstacks. musl
            // ignores the variable.
            .env("MALLOC_ARENA_MAX", "1")
            .output();
        let out = match out {
            Ok(o) => o,
            Err(e) => panic!("re-exec failed: {e}"),
        };
        let text = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        eprintln!("{text}");
        assert!(out.status.success(), "isolated run failed");
        assert!(
            text.contains("1 passed"),
            "isolated run did not run the test"
        );
        return;
    }

    use common::procfs::{baseline, maps, settled, usage};
    // Before any handle exists: the count the baseline waits to see again.
    let idle_threads = usage().threads;
    let header = CallHeader {
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let rounds: usize = std::env::var("GUSSET_HYGIENE_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(250);

    let lifetime = || {
        let (r, w) = make_pipe();
        let handle = match Handle::open(4, w) {
            Ok(h) => h,
            Err(e) => panic!("open failed: {e}"),
        };
        // Two workers die and are respawned by the next submit.
        kill_workers(&handle, r, 2);
        if let Err(e) = handle.submit(header, &[0, 1], 0) {
            panic!("submit failed: {e}");
        }
        assert!(completion_ready_within(r, 5_000));
        read_ticket(r);
        // One more dies; its respawn fails once, then succeeds.
        kill_workers(&handle, r, 1);
        arm_spawn_failure(0);
        assert!(handle.submit(header, &[0, 1], 0).is_err());
        disarm_spawn_failure();
        if let Err(e) = handle.submit(header, &[0, 1], 0) {
            panic!("submit after a failed respawn failed: {e}");
        }
        assert!(completion_ready_within(r, 5_000));
        read_ticket(r);
        assert_eq!(lock_recover(&handle.workers).len(), 4);
        handle.close().must("close");
        // SAFETY: the read end is still this test's.
        unsafe {
            libc::close(r);
        }
    };
    let failed_open = || {
        let (r, w) = make_pipe();
        arm_spawn_failure(2);
        let res = Handle::open(4, w);
        disarm_spawn_failure();
        assert!(res.is_err(), "injected spawn failure did not fail the open");
        assert!(
            still_the_same_pipe(w, r),
            "failed open closed the caller's fd"
        );
        // SAFETY: both ends are still this test's.
        unsafe {
            libc::close(w);
            libc::close(r);
        }
    };

    for _ in 0..50 {
        lifetime();
        failed_open();
    }
    let base = baseline(idle_threads);
    let base_maps = maps();
    for _ in 0..rounds {
        lifetime();
    }
    let after_respawns = settled(base);
    for _ in 0..rounds {
        failed_open();
    }
    let after_failed_opens = settled(base);
    // A count says that something leaked; the mapping says what. A thread
    // stack is a guard page and the stack below it, a sigaltstack the size
    // `sys::sigaltstack_size` reports.
    let new_maps: Vec<String> = maps()
        .into_iter()
        .filter(|line| !base_maps.contains(line))
        .collect();
    eprintln!(
        "respawn hygiene over {rounds} lifetimes (3 respawns each, 1 after a failed \
             spawn) and {rounds} partially spawned opens: baseline {base:?}, after respawns \
             {after_respawns:?}, after failed opens {after_failed_opens:?}; mappings not in the \
             baseline: {new_maps:#?}"
    );
    assert!(
        !after_respawns.leaked_since(base),
        "respawned workers leaked resources"
    );
    assert!(
        !after_failed_opens.leaked_since(base),
        "partial opens leaked resources"
    );
}

/// I4/I5: the completion descriptor must be the write end of a pipe. An open
/// descriptor of any other kind used to pass the old open-only check: a read-only end
/// made every completion write fail with EBADF after the pool was up, and a
/// regular file or socket took 8-byte tickets that no reader would ever poll.
/// Each is refused before a thread exists, and the caller's descriptor is
/// left as it was handed in.
///
/// Not under Miri: the refusal reads the descriptor with fcntl(F_GETFL), which
/// Miri does not support ("unsupported operation"), and the fd checks it covers
/// are not the kind Miri checks for. No nightly Miri run reached it before
/// 2026-10-23, because every run since 10-20 was cancelled earlier.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn open_refuses_a_descriptor_that_is_not_a_pipe_write_end() {
    let (r, w) = make_pipe();
    let res = Handle::open(1, r);
    assert!(res.is_err(), "the read end of a pipe was accepted");
    // SAFETY: both ends are still this test's.
    unsafe {
        libc::close(r);
        libc::close(w);
    }

    // A regular file opened for writing: open, writable, not a pipe.
    let path = std::env::temp_dir().join(format!("gusset-fdkind-{}", std::process::id()));
    let scratch = std::fs::File::create(&path).must("create a scratch file");
    let res = Handle::open(1, std::os::fd::AsRawFd::as_raw_fd(&scratch));
    drop(scratch);
    let _ = std::fs::remove_file(&path);
    assert!(res.is_err(), "a regular file was accepted");

    // A socket: writable, but not the pipe the reader polls.
    let mut sv = [0i32; 2];
    // SAFETY: sv is a valid two-element array.
    assert_eq!(
        unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, sv.as_mut_ptr()) },
        0
    );
    let res = Handle::open(1, sv[0]);
    // SAFETY: both ends are this test's.
    unsafe {
        libc::close(sv[0]);
        libc::close(sv[1]);
    }
    assert!(res.is_err(), "a socket was accepted");
}

/// Trace id that makes the worker panic after the engine returned, in the
/// code that stores and announces the result. Compiled only under `cfg(test)`.
pub(super) const POST_ENGINE_PANIC_TRACE: [u8; 16] = *b"gusset:post-pnic";

/// Trace id that makes `deliver` itself panic after both of its inner guards,
/// so only the worker loop's outer guard can catch it.
pub(super) const DELIVER_PANIC_TRACE: [u8; 16] = *b"gusset:deliv-pnc";

/// I2: a panic in `deliver` that no inner guard covers is caught by the loop's
/// outer guard, which poisons the handle and still takes the unit out of
/// flight. Before, the payload was dropped silently: the handle stayed
/// healthy and the cancel flag stayed registered, so a drain never finished.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn an_outer_guard_panic_poisons_the_handle_and_releases_the_unit() {
    let (r, w) = make_pipe();
    let handle = Handle::open(1, w).must("open");
    let header = CallHeader {
        trace_id: DELIVER_PANIC_TRACE,
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let ticket = handle.submit(header, &[9, 2], 0).must("submit");
    assert!(completion_ready_within(r, 5_000));
    assert_eq!(read_ticket(r), ticket);
    let start = std::time::Instant::now();
    while handle.in_flight() != 0 {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "the cancel flag was never removed"
        );
        std::thread::yield_now();
    }
    assert!(
        handle.is_poisoned(),
        "an unexplained worker fault must poison"
    );
    handle.close().must("close");
    // SAFETY: the read end is still this test's.
    unsafe {
        libc::close(r);
    }
}

/// Whether the next worker spawned by the arming thread must behave as if its
/// sigaltstack install failed. Scoped to the arming thread like
/// [`spawn_should_fail`], for the same cross-talk reason.
static ALTSTACK_FAIL_ARMED_BY: Mutex<Option<thread::ThreadId>> = Mutex::new(None);

fn arm_sigaltstack_failure() {
    *lock_recover(&ALTSTACK_FAIL_ARMED_BY) = Some(thread::current().id());
}

fn disarm_sigaltstack_failure() {
    *lock_recover(&ALTSTACK_FAIL_ARMED_BY) = None;
}

pub(super) fn sigaltstack_should_fail() -> bool {
    *lock_recover(&ALTSTACK_FAIL_ARMED_BY) == Some(thread::current().id())
}

/// I2: a panic after the engine call, in storing or announcing the result,
/// still completes the ticket. The worker comment promised this ("whatever
/// unwinds here, the ticket still gets a completion") but the result path ran
/// outside both guards: the worker died between dequeue and write, and its Go
/// waiter parked forever on a permit that never came back.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn a_panic_after_the_engine_still_completes_the_ticket() {
    let (r, w) = make_pipe();
    let handle = Handle::open(1, w).must("open");
    let header = CallHeader {
        trace_id: POST_ENGINE_PANIC_TRACE,
        flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
        ..Default::default()
    };
    let ticket = handle.submit(header, &[9, 2], 0).must("submit");
    assert!(
        completion_ready_within(r, 5_000),
        "a post-engine panic left the ticket without a completion"
    );
    assert_eq!(read_ticket(r), ticket);
    assert!(matches!(handle.take(ticket), Ok(JobResult::Panic { .. })));
    assert!(handle.is_poisoned(), "the panic must poison the handle");
    // The unit leaves flight: shutdown's drain must not wait on it. `deliver`
    // removes the cancel flag after the completion write, so poll.
    let start = std::time::Instant::now();
    while handle.in_flight() != 0 {
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "the unit never left flight"
        );
        std::thread::yield_now();
    }
    handle.close().must("close");
    // SAFETY: the read end is still this test's.
    unsafe {
        libc::close(r);
    }
}

/// I5/R8: a worker that cannot install its sigaltstack is a refused open and
/// a refused respawn, not a running pool that logs once and then aborts the
/// process on a stack-pressure signal.
#[test]
#[cfg_attr(
    miri,
    ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
)]
fn a_worker_without_sigaltstack_is_refused() {
    let _serialise = lock_recover(&INJECT_LOCK);
    let (r, w) = make_pipe();

    arm_sigaltstack_failure();
    let opened = Handle::open(2, w);
    disarm_sigaltstack_failure();
    match opened {
        Ok(h) => {
            let _ = h.close();
            panic!("open succeeded with workers that have no sigaltstack");
        }
        Err(e) => assert!(e.contains("sigaltstack"), "unhelpful error: {e}"),
    }
    assert!(
        still_the_same_pipe(w, r),
        "the refused open took the caller's fd"
    );

    // A respawn: kill the worker, make its replacement fail, and see the
    // submit report it instead of queueing behind a pool with no thread.
    let handle = Handle::open(1, w).must("open");
    kill_workers(&handle, r, 1);
    arm_sigaltstack_failure();
    let refused = handle.submit(
        CallHeader {
            flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
            ..Default::default()
        },
        &[1],
        0,
    );
    disarm_sigaltstack_failure();
    match refused {
        Ok(_) => panic!("a submit was accepted by a pool whose respawn failed"),
        Err(e) => assert!(e.contains("sigaltstack"), "unhelpful error: {e}"),
    }
    // The next submit retries the respawn and works.
    let t = handle
        .submit(
            CallHeader {
                flags: GUSSET_FLAG_DIAGNOSTIC_ENGINE,
                ..Default::default()
            },
            &[1],
            0,
        )
        .must("submit after recovery");
    assert!(completion_ready_within(r, 5_000));
    assert_eq!(read_ticket(r), t);
    handle.close().must("close");
    // SAFETY: the read end is still this test's.
    unsafe {
        libc::close(r);
    }
}
