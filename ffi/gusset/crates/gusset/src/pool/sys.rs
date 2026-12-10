//! Low-level system interfaces: sigaltstack, pipe writing, and buffer allocation (R8, R16).
#![allow(unsafe_code)]

use crate::alloc::BufferAlloc;
use crate::alloc::{count_buffer_alloc, count_buffer_dealloc, BUFFER_ALIGN};
use std::alloc::Layout;
use std::alloc::{GlobalAlloc, System};
use std::io::{Error, ErrorKind, Result};

/// Hard ceiling on a single Rust-owned buffer.
///
/// `NewBuffer` and take-side promotion feed a caller-controlled length into the
/// allocator. An unbounded length is an unbounded address-space request. 1 GiB
/// is well above the 200 MiB memlimit assertion and the 64 KiB egress benches;
/// anything larger belongs in Phase 4 isolation, not in-process.
pub const MAX_BUFFER_BYTES: usize = 1 << 30;

/// Refuses a zero or oversized buffer length without touching the allocator.
pub fn check_buffer_len(len: usize) -> std::result::Result<(), String> {
    if len == 0 {
        return Err("buffer length must be greater than zero".to_string());
    }
    if len > MAX_BUFFER_BYTES {
        return Err(format!(
            "buffer length {} exceeds maximum {} bytes",
            len, MAX_BUFFER_BYTES
        ));
    }
    Ok(())
}

/// Raw buffer allocated in Rust memory with 64-byte alignment (R16).
///
/// `len` is what Go sees; `layout.size()` is what was allocated. They differ only
/// for an adopted `BufferAlloc` vector, whose spare capacity is kept rather
/// than paid for with a shrinking realloc.
#[derive(Debug)]
pub struct RawBuffer {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    /// Allocates 64-byte aligned memory.
    ///
    /// Zero-filled. `NewBuffer` hands this memory to Go, and an engine may
    /// return a buffer it allocated without writing every byte; uninitialized
    /// memory there exposed whatever the process last freed at that address
    /// (a previous request's payload, a key) to a caller that never wrote it.
    /// Go's own `make` zeroes, so callers reasonably assumed this did too.
    pub fn allocate(len: usize) -> std::result::Result<Self, String> {
        Self::allocate_with(len, true)
    }

    fn allocate_with(len: usize, zeroed: bool) -> std::result::Result<Self, String> {
        check_buffer_len(len)?;
        let layout = Layout::from_size_align(len, BUFFER_ALIGN)
            .map_err(|e| format!("invalid layout: {}", e))?;
        // System, not the global allocator: buffer memory is counted by Gusset
        // alone (see count_buffer_alloc), so it must not also pass through an
        // installed Counting.
        let ptr = unsafe {
            if zeroed {
                System.alloc_zeroed(layout)
            } else {
                System.alloc(layout)
            }
        };
        if ptr.is_null() {
            return Err("allocation failed".to_string());
        }
        count_buffer_alloc(len);
        Ok(Self { ptr, len, layout })
    }

    /// Copies `src` into a newly allocated buffer.
    ///
    /// Used to promote a large `JobResult::Ok` onto a `Buffer` on the worker
    /// thread so `gusset_take` is a pointer return rather than a memcpy on the
    /// cgo thread (R16 egress).
    pub fn from_bytes(src: &[u8]) -> std::result::Result<Self, String> {
        // Every byte is overwritten below, so zeroing first would be waste.
        let buf = Self::allocate_with(src.len(), false)?;
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), buf.ptr, src.len());
        }
        Ok(buf)
    }

    /// Takes ownership of a `Vec<u8, BufferAlloc>` without copying its bytes.
    ///
    /// The vector's memory was allocated by `BufferAlloc` as
    /// `(capacity, BUFFER_ALIGN)` from `System` and counted once — exactly what
    /// [`RawBuffer::allocate`] does — so `Drop` below frees and uncounts it with
    /// the same layout and the accounting stays balanced.
    ///
    /// Hands the vector back when it cannot be adopted as-is: empty (possibly a
    /// dangling pointer), over [`MAX_BUFFER_BYTES`], or not 64-byte aligned.
    /// The last can only happen if unsafe engine code built the vector with
    /// `Vec::from_raw_parts_in` over foreign memory; refusing it keeps Go's
    /// alignment guarantee and keeps a mismatched layout away from `dealloc`.
    pub fn adopt(v: Vec<u8, BufferAlloc>) -> std::result::Result<Self, Vec<u8, BufferAlloc>> {
        // Capacity is capped as well as length: a 1-byte result in a 4 GiB
        // allocation would otherwise pin 4 GiB for as long as Go holds it.
        // Refused here, the caller copies the bytes out and frees the rest.
        if v.is_empty() || v.len() > MAX_BUFFER_BYTES || v.capacity() > MAX_BUFFER_BYTES {
            return Err(v);
        }
        if !(v.as_ptr() as usize).is_multiple_of(BUFFER_ALIGN) {
            return Err(v);
        }
        let layout = match Layout::from_size_align(v.capacity(), BUFFER_ALIGN) {
            Ok(l) => l,
            Err(_) => return Err(v),
        };
        // BufferAlloc is a zero-sized Copy type, so forgetting the vector forgets
        // nothing but the allocation this RawBuffer now owns.
        let mut v = std::mem::ManuallyDrop::new(v);
        Ok(Self {
            ptr: v.as_mut_ptr(),
            len: v.len(),
            layout,
        })
    }

    /// Returns the raw pointer.
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Returns a slice view of the buffer memory.
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Returns the byte length.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Checks if the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                System.dealloc(self.ptr, self.layout);
            }
            count_buffer_dealloc(self.layout.size());
        }
    }
}

/// Blocks SIGPIPE in the calling thread's signal mask. Returns false on failure.
///
/// Thread-scoped on purpose: the process-wide disposition belongs to the host
/// (Go's runtime owns it), and only writes from Gusset's own workers need the
/// EPIPE-instead-of-signal behaviour.
pub fn block_sigpipe_on_this_thread() -> bool {
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGPIPE);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) == 0
    }
}

/// RAII guard that disables sigaltstack and frees the allocated stack memory on thread exit (R8).
pub struct SigAltStackGuard {
    /// Base of the mapping, guard page included.
    map_base: *mut libc::c_void,
    /// Length of the mapping, guard page included.
    map_len: usize,
}

impl Drop for SigAltStackGuard {
    fn drop(&mut self) {
        if !self.map_base.is_null() {
            unsafe {
                // Read before touching anything: disabling first would clobber
                // an alternate stack something else installed over ours (an
                // adopter engine's stack-overflow handler), and a late signal
                // on this thread would then run on the normal stack. Disable
                // and unmap only a stack that is ours and still installed.
                // SS_DISABLE fails with EPERM while running on the alternate
                // stack, and unmapping then would leave the next signal on
                // unmapped memory. In every other case leaking is the safe side.
                let mut cur: libc::stack_t = std::mem::zeroed();
                if libc::sigaltstack(std::ptr::null(), &mut cur) != 0 {
                    return;
                }
                let base = self.map_base as usize;
                let sp = cur.ss_sp as usize;
                let ours = sp >= base && sp < base + self.map_len;
                if !ours || (cur.ss_flags & libc::SS_DISABLE) != 0 {
                    return;
                }
                // Keep ss_size: Darwin refuses SS_DISABLE (ENOMEM) when the
                // size is below MINSIGSTKSZ, even though it is unused.
                let mut off: libc::stack_t = std::mem::zeroed();
                off.ss_flags = libc::SS_DISABLE;
                off.ss_size = cur.ss_size;
                if libc::sigaltstack(&off, std::ptr::null_mut()) == 0 {
                    let _rc = libc::munmap(self.map_base, self.map_len);
                    #[cfg(test)]
                    if _rc == 0 {
                        unmapped_record::note(self.map_base as usize, self.map_len);
                    }
                }
            }
        }
    }
}

/// Test-only record of every `(base, len)` the guard's drop unmapped
/// successfully. A test takes its verdict from the guard's own `munmap`, not
/// from probing the freed address range afterwards, which a parallel test's
/// `mmap` can reuse.
#[cfg(test)]
mod unmapped_record {
    use std::sync::Mutex;

    static UNMAPPED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn lock() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        // A panicking test thread poisons the lock; the record stays valid.
        UNMAPPED.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn note(base: usize, len: usize) {
        lock().push((base, len));
    }

    /// Removes one matching entry and reports whether there was one.
    pub(super) fn take(base: usize, len: usize) -> bool {
        let mut v = lock();
        match v.iter().position(|&e| e == (base, len)) {
            Some(i) => {
                v.swap_remove(i);
                true
            }
            None => false,
        }
    }
}

/// Reports the calling OS thread's stack size, or `None` where the platform
/// cannot be asked.
///
/// I5/R8 claim a worker runs on an explicit 8 MiB stack rather than whatever it
/// would otherwise inherit. A `thread::Builder` without `stack_size` gets Rust's
/// std default of 2 MiB (overridable by `RUST_MIN_STACK`), not the platform's
/// pthread default — which is 128 KiB on musl, 512 KiB for secondary threads on
/// darwin, and on glibc whatever `RLIMIT_STACK` says (commonly 8 MiB, but 2 MiB
/// on most architectures when that limit is unlimited). A deep-recursion probe
/// that fits in 2 MiB therefore passes whether or not Gusset set the size.
/// Reading the size back off the thread distinguishes the two on every platform,
/// which is what makes R8 testable without a musl host.
pub fn current_thread_stack_size() -> Option<usize> {
    #[cfg(target_vendor = "apple")]
    unsafe {
        // Darwin has no pthread_getattr_np; this is the documented equivalent and
        // returns the usable stack size for the calling thread.
        let size = libc::pthread_get_stacksize_np(libc::pthread_self());
        if size == 0 {
            None
        } else {
            Some(size)
        }
    }

    #[cfg(all(unix, not(target_vendor = "apple")))]
    unsafe {
        // glibc and musl both provide pthread_getattr_np. The attr owns a cpuset
        // allocation on glibc, so it must be destroyed even on the success path.
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return None;
        }
        let mut size: libc::size_t = 0;
        let rc = libc::pthread_attr_getstacksize(&attr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        if rc != 0 || size == 0 {
            None
        } else {
            Some(size)
        }
    }
}

/// Floor for the alternate signal stack: twice Go's own 32 KiB gsignal stack.
pub const SIGALTSTACK_MIN: usize = 64 * 1024;

/// Size of each worker's alternate signal stack.
///
/// A fixed 64 KiB was chosen when signal frames were a few KiB. On arm64 with
/// SVE/SME and on x86-64 with AVX-512 plus AMX the kernel's frame can approach
/// or pass that, and a frame that does not fit is delivered as SIGSEGV — the
/// exact failure the alternate stack exists to prevent. Linux reports the real
/// minimum in `AT_MINSIGSTKSZ`; four times it (glibc's `sysconf(_SC_SIGSTKSZ)`
/// rule) leaves room for the handler itself.
///
/// What it buys: a signal delivered to a worker (Go's preemption and profiling
/// signals included) runs its handler on this stack rather than on a stack that
/// may be nearly exhausted, so Go's handler can run at all. It does not make a
/// Rust stack overflow survivable — Go re-raises a foreign thread's SIGSEGV with
/// the default action, so the process still exits.
pub fn sigaltstack_size() -> usize {
    #[cfg(target_os = "linux")]
    {
        let min = unsafe { libc::getauxval(libc::AT_MINSIGSTKSZ) } as usize;
        // The frame plus room for Go's handler, which needs ~32 KiB below it
        // (needm on a thread Go did not create).
        SIGALTSTACK_MIN
            .max(min.saturating_mul(4))
            .max(min.saturating_add(32 * 1024))
    }
    #[cfg(not(target_os = "linux"))]
    {
        SIGALTSTACK_MIN.max(libc::SIGSTKSZ)
    }
}

/// Installs an alternate signal stack (at least 64 KiB) on the current OS thread.
///
/// Go requires SA_ONSTACK handlers to have an alternate stack on threads it did
/// not create; see [`sigaltstack_size`] for what that does and does not buy.
pub fn install_sigaltstack() -> Option<SigAltStackGuard> {
    unsafe {
        let page = match libc::sysconf(libc::_SC_PAGESIZE) {
            p if p > 0 => p as usize,
            _ => 4096,
        };
        let stack_size = sigaltstack_size().div_ceil(page) * page;
        // One PROT_NONE page below the stack: a signal frame that overruns it
        // faults instead of silently corrupting whatever malloc put there.
        let map_len = stack_size + page;
        let map_base = libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if map_base == libc::MAP_FAILED {
            return None;
        }
        if libc::mprotect(map_base, page, libc::PROT_NONE) != 0 {
            libc::munmap(map_base, map_len);
            return None;
        }

        let mut ss: libc::stack_t = std::mem::zeroed();
        ss.ss_sp = (map_base as *mut u8).add(page) as *mut libc::c_void;
        ss.ss_size = stack_size;
        ss.ss_flags = 0;

        if libc::sigaltstack(&ss, std::ptr::null_mut()) != 0 {
            libc::munmap(map_base, map_len);
            None
        } else {
            Some(SigAltStackGuard { map_base, map_len })
        }
    }
}

/// How long a stalled completion write waits before `write_completion`
/// (pool/completion.rs) logs that the reader is stuck.
///
/// It is a log threshold, not a give-up: `write_completion` retries until the
/// write lands, the handle closes, or the pipe reports a hard error.
pub(crate) const WRITE_TICKET_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Upper bound on the backoff sleep between retries on a full pipe.
pub(crate) const WRITE_TICKET_MAX_BACKOFF: std::time::Duration =
    std::time::Duration::from_millis(8);

/// How long a short write may stay stuck, with no further byte accepted, before
/// the record is reported torn. Generous on purpose: it only decides when to
/// give up on a reader that has stopped, and a slow one must never qualify.
///
/// On a real pipe this is unreachable: records are at most 64 bytes, under
/// `PIPE_BUF`, so the kernel writes them whole or not at all, and `open` now
/// refuses any descriptor that is not a pipe. It stays for a descriptor that
/// is not (tests hand in a socketpair) so a stuck one cannot hang a worker.
pub(crate) const TORN_WRITE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(2);

/// One non-blocking attempt to write a whole completion record (a bare ticket,
/// or an inline-result record of at most 64 bytes). Records are far below
/// `PIPE_BUF`, so on a pipe the write is all-or-nothing; the short-write
/// handling below is for anything else the descriptor might be.
///
/// Returns [`ErrorKind::WouldBlock`] when the pipe is full and no byte of this
/// record has been committed, so the caller can sleep without holding the
/// exclusivity lock. A short write is finished inside this call: releasing the
/// lock between the two halves would let another record interleave and break
/// framing for every later completion.
pub fn write_record_attempt(fd: i32, bytes: &[u8]) -> Result<()> {
    if fd < 0 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "invalid file descriptor",
        ));
    }

    let mut remaining = bytes;
    let mut committed = false;
    let mut stalled_since: Option<std::time::Instant> = None;
    let mut backoff = std::time::Duration::ZERO;

    while !remaining.is_empty() {
        let n = unsafe {
            libc::write(
                fd,
                remaining.as_ptr() as *const libc::c_void,
                remaining.len(),
            )
        };

        if n < 0 {
            let err = Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(code) if code == libc::EAGAIN || code == libc::EWOULDBLOCK => {
                    if !committed {
                        return Err(Error::new(ErrorKind::WouldBlock, "completion pipe full"));
                    }
                    // Time-based, not a spin count: a live reader that is only
                    // slow (a loaded machine) must not be told it stalled. The
                    // clock restarts whenever a byte lands.
                    let stalled_since = *stalled_since.get_or_insert_with(std::time::Instant::now);
                    if stalled_since.elapsed() >= TORN_WRITE_DEADLINE {
                        return Err(Error::new(
                            ErrorKind::TimedOut,
                            "torn completion write; pipe stayed full after a short write",
                        ));
                    }
                    if backoff.is_zero() {
                        std::thread::yield_now();
                        backoff = std::time::Duration::from_micros(50);
                    } else {
                        std::thread::sleep(backoff);
                        backoff = (backoff * 2).min(WRITE_TICKET_MAX_BACKOFF);
                    }
                    continue;
                }
                _ => return Err(err),
            }
        } else if n == 0 {
            return Err(Error::new(ErrorKind::WriteZero, "pipe write zero bytes"));
        } else {
            committed = true;
            stalled_since = None;
            backoff = std::time::Duration::ZERO;
            remaining = &remaining[n as usize..];
        }
    }

    Ok(())
}

/// Makes sure the pipe behind `fd` can hold `bytes` unread bytes.
///
/// Linux only: the capacity is adjustable there and can be as small as one
/// page. macOS has no interface to query or grow a pipe; it normally grows
/// pipe buffers on demand (16–64 KiB), but under kernel memory pressure can
/// hand out 512 bytes, 64 tickets. A pool larger than that on macOS can then
/// see completion writes wait for the reader. They are delayed, never lost:
/// the worker retries until the reader drains or the handle closes, and Go's
/// reader keeps draining during Close. A descriptor that is not a pipe reports EBADF/EINVAL from
/// F_GETPIPE_SZ and is left alone — tests hand in other descriptor kinds, and
/// the ownership contract for those is checked elsewhere.
pub fn ensure_pipe_capacity(fd: i32, bytes: usize) -> std::result::Result<(), String> {
    #[cfg(target_os = "linux")]
    unsafe {
        let cur = libc::fcntl(fd, libc::F_GETPIPE_SZ);
        if cur < 0 || cur as usize >= bytes {
            return Ok(());
        }
        let want = match libc::c_int::try_from(bytes) {
            Ok(w) => w,
            Err(_) => {
                return Err(format!(
                    "completion pipe capacity {} is not representable",
                    bytes
                ))
            }
        };
        if libc::fcntl(fd, libc::F_SETPIPE_SZ, want) < 0 {
            return Err(format!(
                "completion pipe holds {} bytes but this pool needs {} for its unread tickets, \
                 and growing it failed: {} (lower the pool size or raise \
                 /proc/sys/fs/pipe-user-pages-soft)",
                cur,
                bytes,
                Error::last_os_error()
            ));
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (fd, bytes);
    Ok(())
}

/// Checks that `fd` is the write end of a pipe, without changing anything
/// about it.
///
/// `Handle::open` validates the completion descriptor with this before any
/// side effect, so a closed, read-only or non-pipe descriptor is refused
/// before a thread exists and a refused open leaves the caller's descriptor
/// exactly as it was. Open is not enough: a read-only end makes every
/// completion write fail with EBADF after the pool is up, and a regular file
/// or socket is not what the reader polls. Sockets are refused as well: the
/// contract and every caller is `pipe(2)`/`os.Pipe`, and
/// `ensure_pipe_capacity` sizes it with `F_SETPIPE_SZ`.
pub fn check_pipe_write_end(fd: i32) -> Result<()> {
    if fd < 0 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "invalid file descriptor",
        ));
    }
    // SAFETY: F_GETFL only reads the descriptor's status flags.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err(Error::last_os_error());
    }
    // SAFETY: `st` is a valid out-pointer and fstat only reads the descriptor.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err(Error::last_os_error());
    }
    if st.st_mode & libc::S_IFMT != libc::S_IFIFO {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "descriptor is not a pipe",
        ));
    }
    let access = flags & libc::O_ACCMODE;
    if access != libc::O_WRONLY && access != libc::O_RDWR {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "descriptor is not open for writing",
        ));
    }
    Ok(())
}

/// Sets the given file descriptor to non-blocking mode (`O_NONBLOCK`).
///
/// On Apple it then sets `F_SETNOSIGPIPE`. That second `fcntl` is compiled out
/// elsewhere. A failure of it restores the status flags captured before this
/// call, so a refused `open` leaves the caller's descriptor as it was handed in.
pub fn set_nonblocking(fd: i32) -> Result<()> {
    set_nonblocking_with(fd, libc_fcntl)
}

fn libc_fcntl(fd: i32, cmd: libc::c_int, arg: libc::c_int) -> libc::c_int {
    // SAFETY: the caller owns `fd` for this call. `F_GETFL` only reads;
    // `F_SETFL` and `F_SETNOSIGPIPE` only change that descriptor's flags.
    unsafe { libc::fcntl(fd, cmd, arg) }
}

/// [`set_nonblocking`] with the `fcntl` supplied, so a test can fail the call
/// after `O_NONBLOCK` is set without closing the descriptor. A negative return
/// is an error, as from `libc::fcntl`, and this reads `errno`.
pub(crate) fn set_nonblocking_with(
    fd: i32,
    mut fcntl: impl FnMut(i32, libc::c_int, libc::c_int) -> libc::c_int,
) -> Result<()> {
    if fd < 0 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "invalid file descriptor",
        ));
    }
    let flags = fcntl(fd, libc::F_GETFL, 0);
    if flags < 0 {
        return Err(Error::last_os_error());
    }
    if fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
        return Err(Error::last_os_error());
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "watchos",
        target_os = "tvos"
    ))]
    {
        // Blocking SIGPIPE in each worker's mask is not enough on Darwin:
        // the macOS "Unit & Pitfalls" job died of SIGPIPE in rust_sigpipe
        // at b6f5200 and passed once this landed (in merge 24cd387,
        // untested on Linux, where it compiles out). Asking the kernel
        // not to raise it for this descriptor turns a write to a closed
        // pipe into EPIPE whatever the thread's mask.
        if fcntl(fd, libc::F_SETNOSIGPIPE, 1) < 0 {
            let err = Error::last_os_error();
            // O_NONBLOCK is already on. A refusal must not leave it there:
            // open has not taken the descriptor yet.
            if fcntl(fd, libc::F_SETFL, flags) < 0 {
                return Err(Error::other(format!(
                    "F_SETNOSIGPIPE failed ({err}) and restoring status flags failed: {}",
                    Error::last_os_error()
                )));
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Closes a file descriptor.
///
/// Called once, never retried. On Linux the descriptor is released even when
/// close(2) reports EINTR, so a retry could close a number another thread had
/// just been given for an unrelated file — the double close the descriptor
/// ownership rules elsewhere exist to prevent. (POSIX leaves the state after
/// EINTR unspecified; not retrying can at worst leak one descriptor, which is
/// the safe side.)
pub fn close_fd(fd: i32) {
    close_fd_with(fd, |fd| {
        // SAFETY: closing a descriptor number the caller owns; see above for
        // why the result is not retried.
        unsafe { libc::close(fd) }
    });
}

/// [`close_fd`] with the close itself supplied, so a test can count the closes
/// a call makes. A second close of one number cannot be seen from outside: it
/// returns EBADF, or, once another thread has been handed the number, closes
/// that thread's file.
pub(crate) fn close_fd_with(fd: i32, close: impl FnOnce(i32) -> i32) {
    if fd >= 0 {
        close(fd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn install_or_panic() -> SigAltStackGuard {
        match install_sigaltstack() {
            Some(g) => g,
            None => panic!("could not install our sigaltstack"),
        }
    }

    fn current_altstack() -> libc::stack_t {
        // SAFETY: a null new stack only reads the thread's current one.
        unsafe {
            let mut cur: libc::stack_t = std::mem::zeroed();
            assert_eq!(libc::sigaltstack(std::ptr::null(), &mut cur), 0);
            cur
        }
    }

    /// An alternate stack someone else installed over ours must survive our
    /// guard's drop: disabling it would send a late signal on this thread back
    /// to the normal stack. Dedicated thread, so no other test's stack is read.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )] // sigaltstack(2) and mmap: not Miri-runnable
    fn guard_drop_leaves_a_foreign_sigaltstack_installed() {
        let outcome = std::thread::spawn(|| {
            let guard = install_or_panic();
            let mut foreign_mem = vec![0u8; SIGALTSTACK_MIN].into_boxed_slice();
            // SAFETY: `foreign_mem` outlives its installation, removed below.
            unsafe {
                let ss = libc::stack_t {
                    ss_sp: foreign_mem.as_mut_ptr().cast(),
                    ss_flags: 0,
                    ss_size: foreign_mem.len(),
                };
                assert_eq!(libc::sigaltstack(&ss, std::ptr::null_mut()), 0);
            }
            drop(guard);
            let cur = current_altstack();
            let kept = std::ptr::eq(cur.ss_sp.cast::<u8>(), foreign_mem.as_ptr())
                && cur.ss_flags & libc::SS_DISABLE == 0;
            // Remove the foreign stack before its memory goes away. The result
            // is not asserted: when the guard clobbered it already (the bug
            // under test) the stack is gone and `kept` carries the verdict.
            // SAFETY: not running on it.
            unsafe {
                let mut off: libc::stack_t = std::mem::zeroed();
                off.ss_flags = libc::SS_DISABLE;
                off.ss_size = foreign_mem.len();
                let _ = libc::sigaltstack(&off, std::ptr::null_mut());
            }
            kept
        })
        .join();
        let Ok(outcome) = outcome else {
            panic!("the sigaltstack thread panicked");
        };
        assert!(outcome, "the guard's drop clobbered a foreign sigaltstack");
    }

    /// The ordinary path still disables and unmaps what it installed.
    ///
    /// The verdict comes from the guard's own `munmap` (recorded under
    /// `cfg(test)` with its exact `(base, len)`), not from probing the freed
    /// range afterwards: a parallel test's `mmap` can land in that range, and
    /// every lib test that starts a pool installs an alt stack, so a probe of
    /// the address space false-fails (CI saw 5 of 9 and 2 of 17 pages "leaked").
    /// Parallel tests drop guards too, so the pair is matched, not a count.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )] // sigaltstack(2) and mmap: not Miri-runnable
    fn guard_drop_disables_and_unmaps_its_own_sigaltstack() {
        let result = std::thread::spawn(|| {
            let guard = install_or_panic();
            let (base, len) = (guard.map_base as usize, guard.map_len);
            // While our guard holds this range nobody else can unmap it, so
            // any entry for the pair now is stale (an earlier guard whose
            // mapping sat at the same address). Drain them so the match
            // after the drop can only be this drop's own munmap.
            while unmapped_record::take(base, len) {}
            drop(guard);
            let cur = current_altstack();
            (
                base,
                len,
                cur.ss_flags & libc::SS_DISABLE != 0,
                unmapped_record::take(base, len),
            )
        })
        .join();
        let Ok((base, len, disabled, unmapped)) = result else {
            panic!("the sigaltstack thread panicked");
        };
        assert!(disabled, "our stack was left installed");
        assert!(
            unmapped,
            "the guard's drop did not munmap exactly {len} bytes at {base:#x} on the normal path"
        );
    }

    #[test]
    fn check_buffer_len_refuses_zero_and_the_ceiling_without_allocating() {
        match check_buffer_len(0) {
            Ok(()) => panic!("zero length must be refused"),
            Err(e) => assert!(e.contains("greater than zero"), "got: {}", e),
        }
        match check_buffer_len(MAX_BUFFER_BYTES) {
            Ok(()) => {}
            Err(e) => panic!("exactly MAX_BUFFER_BYTES must be accepted, got: {}", e),
        }
        match check_buffer_len(MAX_BUFFER_BYTES.saturating_add(1)) {
            Ok(()) => panic!("MAX_BUFFER_BYTES + 1 must be refused without allocating"),
            Err(e) => assert!(e.contains("maximum"), "got: {}", e),
        }
    }

    /// The allocator and adoption paths in the lib, so the nightly Miri job
    /// (which runs `--lib` only) checks them for UB. No accounting assertions:
    /// unit tests run in parallel and share the process-global counters;
    /// exact accounting lives in the `rust_allocator_api` binary.
    #[test]
    fn buffer_alloc_growth_shrink_and_adoption_are_sound() {
        use crate::alloc::{BufferAlloc, Counting};
        use std::alloc::System;

        let mut v: Vec<u8, BufferAlloc> = Vec::new_in(BufferAlloc);
        for i in 0..300u32 {
            v.push(i as u8);
            assert_eq!(v.as_ptr() as usize % BUFFER_ALIGN, 0);
        }
        v.truncate(100);
        v.shrink_to_fit();
        assert_eq!(v.as_ptr() as usize % BUFFER_ALIGN, 0);
        let ptr = v.as_ptr();

        let buf = match RawBuffer::adopt(v) {
            Ok(b) => b,
            Err(_) => panic!("an aligned, non-empty BufferAlloc vector must be adopted"),
        };
        assert_eq!(buf.as_mut_ptr() as *const u8, ptr, "adoption must not copy");
        assert!(buf
            .as_slice()
            .iter()
            .copied()
            .eq((0..100u32).map(|i| i as u8)));
        drop(buf);

        // Spare capacity is adopted too, and freed with the full layout.
        let mut v: Vec<u8, BufferAlloc> = Vec::with_capacity_in(4096, BufferAlloc);
        v.extend_from_slice(b"abc");
        match RawBuffer::adopt(v) {
            Ok(b) => assert_eq!(b.as_slice(), b"abc"),
            Err(_) => panic!("a vector with spare capacity must be adopted"),
        }

        // Empty vectors are handed back, never adopted over a dangling pointer.
        let empty: Vec<u8, BufferAlloc> = Vec::with_capacity_in(64, BufferAlloc);
        assert!(RawBuffer::adopt(empty).is_err());
        assert!(RawBuffer::adopt(Vec::new_in(BufferAlloc)).is_err());

        // Counting over System and over BufferAlloc, through every resize path.
        let mut c: Vec<u64, Counting<System>> = Vec::new_in(Counting::new(System));
        c.extend(0..1000u64);
        c.truncate(3);
        c.shrink_to_fit();
        assert_eq!(c.as_slice(), &[0, 1, 2]);
        let mut d: Vec<u8, Counting<BufferAlloc>> = Vec::new_in(Counting::new(BufferAlloc));
        d.resize(5000, 7);
        d.shrink_to_fit();
        assert_eq!(d.as_ptr() as usize % BUFFER_ALIGN, 0);
    }

    #[test]
    fn allocate_refuses_above_maximum_without_touching_the_allocator() {
        match RawBuffer::allocate(MAX_BUFFER_BYTES.saturating_add(1)) {
            Ok(_) => panic!("allocate must refuse before posix_memalign"),
            Err(e) => assert!(e.contains("maximum"), "got: {}", e),
        }
    }

    fn pipe_ends() -> (i32, i32) {
        let mut fds = [0i32; 2];
        // SAFETY: fds is a valid two-element out array.
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        assert_eq!(rc, 0, "pipe: {}", Error::last_os_error());
        (fds[0], fds[1])
    }

    fn status_flags(fd: i32) -> i32 {
        // SAFETY: F_GETFL on a descriptor this test owns reads its status flags.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        assert!(flags >= 0, "F_GETFL: {}", Error::last_os_error());
        flags
    }

    fn close_pair(r: i32, w: i32) {
        // SAFETY: both ends belong to this test.
        unsafe {
            libc::close(r);
            libc::close(w);
        }
    }

    /// The fcntl that follows a successful `F_GETFL`. On Apple that is
    /// `F_SETNOSIGPIPE`, after `O_NONBLOCK` is already set. Elsewhere the
    /// Apple call is compiled out, so the flag-changing fcntl is `F_SETFL`.
    fn is_failing_second_call(cmd: libc::c_int) -> bool {
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        {
            cmd == libc::F_SETNOSIGPIPE
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        )))]
        {
            cmd == libc::F_SETFL
        }
    }

    /// Success still sets `O_NONBLOCK`, and on Apple `NOSIGPIPE`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn set_nonblocking_sets_nonblock_and_on_apple_nosigpipe() {
        let (r, w) = pipe_ends();
        let before = status_flags(w);
        assert_eq!(before & libc::O_NONBLOCK, 0, "a fresh pipe is blocking");
        match set_nonblocking(w) {
            Ok(()) => {}
            Err(e) => panic!("set_nonblocking: {e}"),
        }
        let after = status_flags(w);
        assert_eq!(
            after & libc::O_NONBLOCK,
            libc::O_NONBLOCK,
            "O_NONBLOCK must be set: before {before:#x}, after {after:#x}"
        );
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        {
            // SAFETY: F_GETNOSIGPIPE reads one flag on a descriptor this test owns.
            let nosig = unsafe { libc::fcntl(w, libc::F_GETNOSIGPIPE) };
            assert_eq!(nosig, 1, "NOSIGPIPE must be set");
        }
        close_pair(r, w);
    }

    /// Failing the call after `O_NONBLOCK` was requested leaves `F_GETFL` equal
    /// to the pre-call value. On Apple that call is `F_SETNOSIGPIPE`, so the
    /// status flags have to be rolled back; the assertion fails if they are not.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn set_nonblocking_leaves_flags_unchanged_when_the_second_call_fails() {
        let (r, w) = pipe_ends();
        let before = status_flags(w);
        assert_eq!(before & libc::O_NONBLOCK, 0, "a fresh pipe is blocking");
        let mut failed_second = false;
        let mut applied_nonblock = false;
        let result = set_nonblocking_with(w, |fd, cmd, arg| {
            if is_failing_second_call(cmd) {
                failed_second = true;
                return -1;
            }
            if cmd == libc::F_SETFL && (arg & libc::O_NONBLOCK) != 0 {
                applied_nonblock = true;
            }
            // SAFETY: fd is the write end this test owns; the command is one
            // set_nonblocking_with itself issues (F_GETFL or F_SETFL).
            unsafe { libc::fcntl(fd, cmd, arg) }
        });
        assert!(
            failed_second,
            "the seam never issued the second call, so this test checked nothing"
        );
        if let Ok(()) = result {
            panic!("a failed second fcntl was reported as success");
        }
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        {
            assert!(
                applied_nonblock,
                "O_NONBLOCK was never applied before the failing call, so equal \
                 flags would not prove a rollback"
            );
            // SAFETY: F_GETNOSIGPIPE reads one flag on a descriptor this test owns.
            let nosig = unsafe { libc::fcntl(w, libc::F_GETNOSIGPIPE) };
            assert_eq!(nosig, 0, "a failed F_SETNOSIGPIPE left NOSIGPIPE set");
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        )))]
        {
            assert!(
                !applied_nonblock,
                "on this target the failing call is F_SETFL, so O_NONBLOCK must not be applied"
            );
        }
        assert_eq!(
            status_flags(w),
            before,
            "second-call failure must leave status flags as they were"
        );
        close_pair(r, w);
    }

    fn write_errno(value: i32) {
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        unsafe {
            // SAFETY: `__error` is this thread's errno address.
            *libc::__error() = value;
        }
        #[cfg(target_os = "linux")]
        unsafe {
            // SAFETY: `__errno_location` is this thread's errno address.
            *libc::__errno_location() = value;
        }
        #[cfg(not(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        )))]
        {
            let _ = value;
        }
    }

    fn set_status(fd: i32, flags: i32) {
        // SAFETY: F_SETFL on a descriptor this test owns replaces its status flags.
        let rc = unsafe { libc::fcntl(fd, libc::F_SETFL, flags) };
        assert_eq!(rc, 0, "F_SETFL: {}", Error::last_os_error());
    }

    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "watchos",
        target_os = "tvos"
    ))]
    fn nosigpipe(fd: i32) -> i32 {
        // SAFETY: F_GETNOSIGPIPE reads one flag on a descriptor this test owns.
        unsafe { libc::fcntl(fd, libc::F_GETNOSIGPIPE) }
    }

    /// A pipe that already has `O_NONBLOCK` and `O_APPEND` must get those exact
    /// flags back when `F_SETNOSIGPIPE` fails. The failing call must not apply
    /// NOSIGPIPE, and the function must not report success.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "watchos",
        target_os = "tvos"
    ))]
    fn set_nonblocking_restores_preexisting_nonblock_and_append() {
        let (r, w) = pipe_ends();
        let base = status_flags(w);
        set_status(w, base | libc::O_NONBLOCK | libc::O_APPEND);
        let before = status_flags(w);
        assert_ne!(before & libc::O_NONBLOCK, 0, "O_NONBLOCK did not stick");
        assert_ne!(before & libc::O_APPEND, 0, "O_APPEND did not stick");
        assert_eq!(nosigpipe(w), 0, "a fresh pipe must not have NOSIGPIPE");
        let mut nosig_calls = 0;
        let result = set_nonblocking_with(w, |fd, cmd, arg| {
            if cmd == libc::F_SETNOSIGPIPE {
                nosig_calls += 1;
                write_errno(libc::EPERM);
                return -1;
            }
            // SAFETY: fd is the write end this test owns; the command is F_GETFL
            // or F_SETFL, which set_nonblocking_with itself issues.
            unsafe { libc::fcntl(fd, cmd, arg) }
        });
        assert_eq!(
            nosig_calls, 1,
            "F_SETNOSIGPIPE was not the call that failed"
        );
        match result {
            Err(_) => {}
            Ok(()) => panic!("a failed F_SETNOSIGPIPE was reported as success"),
        }
        assert_eq!(
            status_flags(w),
            before,
            "rollback must keep pre-existing O_NONBLOCK and O_APPEND"
        );
        assert_eq!(nosigpipe(w), 0, "a failed F_SETNOSIGPIPE applied NOSIGPIPE");
        close_pair(r, w);
    }

    /// `F_GETFL` failing is the whole call: nothing after it runs, the
    /// descriptor is untouched, and a stale errno of 0 is still an error.
    /// The test double does not set errno; production `libc::fcntl` does.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn set_nonblocking_stops_when_getfl_fails_without_touching_errno() {
        let (r, w) = pipe_ends();
        let before = status_flags(w);
        let mut calls = Vec::new();
        write_errno(0);
        let result = set_nonblocking_with(w, |_, cmd, arg| {
            calls.push((cmd, arg));
            -1
        });
        assert_eq!(
            calls,
            vec![(libc::F_GETFL, 0)],
            "a failed F_GETFL must be the only fcntl"
        );
        match result {
            Err(_) => {}
            Ok(()) => panic!("F_GETFL returning -1 was reported as success"),
        }
        assert_eq!(status_flags(w), before, "a failed F_GETFL changed flags");
        close_pair(r, w);
    }

    /// A real `fcntl` on a descriptor that is not open reports `EBADF`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn set_nonblocking_on_an_unopened_fd_reports_ebadf() {
        match set_nonblocking(i32::MAX) {
            Err(e) => assert_eq!(
                e.raw_os_error(),
                Some(libc::EBADF),
                "real F_GETFL failure must surface errno, got {e}"
            ),
            Ok(()) => panic!("set_nonblocking(i32::MAX) succeeded"),
        }
    }

    /// The `F_SETFL` that applies `O_NONBLOCK` failing stops the call.
    /// `F_SETNOSIGPIPE` must not run, and the flags stay as they were.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn set_nonblocking_does_not_continue_when_setting_nonblock_fails() {
        let (r, w) = pipe_ends();
        let base = status_flags(w);
        set_status(w, base | libc::O_APPEND);
        let before = status_flags(w);
        assert_ne!(before & libc::O_APPEND, 0, "O_APPEND did not stick");
        assert_eq!(before & libc::O_NONBLOCK, 0, "O_NONBLOCK was already set");
        let mut calls = Vec::new();
        let result = set_nonblocking_with(w, |_, cmd, arg| {
            calls.push(cmd);
            if cmd == libc::F_SETFL && (arg & libc::O_NONBLOCK) != 0 {
                write_errno(libc::EIO);
                return -1;
            }
            if cmd == libc::F_GETFL {
                return before;
            }
            panic!("unexpected fcntl cmd {cmd}");
        });
        assert_eq!(
            calls,
            vec![libc::F_GETFL, libc::F_SETFL],
            "F_SETNOSIGPIPE ran after F_SETFL failed: {calls:?}"
        );
        match result {
            Err(e) => assert_eq!(e.raw_os_error(), Some(libc::EIO), "{e}"),
            Ok(()) => panic!("a failed F_SETFL was reported as success"),
        }
        assert_eq!(status_flags(w), before, "a failed F_SETFL changed flags");
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        assert_eq!(nosigpipe(w), 0, "NOSIGPIPE was set without F_SETNOSIGPIPE");
        close_pair(r, w);
    }

    /// Both the NOSIGPIPE call and the restore fail. The error names both,
    /// and `O_NONBLOCK` is allowed to remain because the restore did not land.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "watchos",
        target_os = "tvos"
    ))]
    fn set_nonblocking_reports_both_failures_when_restore_fails() {
        let (r, w) = pipe_ends();
        let before = status_flags(w);
        assert_eq!(before & libc::O_NONBLOCK, 0, "a fresh pipe is blocking");
        let mut setfl = 0;
        let result = set_nonblocking_with(w, |fd, cmd, arg| {
            if cmd == libc::F_SETNOSIGPIPE {
                write_errno(libc::EPERM);
                return -1;
            }
            if cmd == libc::F_SETFL {
                setfl += 1;
                if setfl == 1 {
                    // SAFETY: apply O_NONBLOCK for real so a skipped restore is visible.
                    return unsafe { libc::fcntl(fd, cmd, arg) };
                }
                write_errno(libc::EIO);
                return -1;
            }
            // SAFETY: F_GETFL on the write end this test owns.
            unsafe { libc::fcntl(fd, cmd, arg) }
        });
        assert_eq!(
            setfl, 2,
            "restore F_SETFL did not go through the injected fcntl"
        );
        let msg = match result {
            Err(e) => e.to_string(),
            Ok(()) => panic!("a failed restore was reported as success"),
        };
        assert!(
            msg.contains("F_SETNOSIGPIPE failed"),
            "NOSIGPIPE failure dropped: {msg}"
        );
        assert!(
            msg.contains("restoring status flags failed"),
            "restore failure dropped: {msg}"
        );
        assert!(
            msg.contains(&format!("os error {}", libc::EPERM)),
            "saved NOSIGPIPE errno missing: {msg}"
        );
        assert!(
            msg.contains(&format!("os error {}", libc::EIO)),
            "restore errno missing: {msg}"
        );
        assert_ne!(
            status_flags(w) & libc::O_NONBLOCK,
            0,
            "a failed restore must not pretend O_NONBLOCK was rolled back"
        );
        assert_eq!(nosigpipe(w), 0, "a failed F_SETNOSIGPIPE applied NOSIGPIPE");
        close_pair(r, w);
    }

    /// Same double failure, but the test double leaves errno at 0. That is
    /// still an error: production `libc::fcntl` sets errno, and this must not
    /// teach the production path to invent one.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "watchos",
        target_os = "tvos"
    ))]
    fn set_nonblocking_still_errs_when_injected_failures_leave_errno_at_zero() {
        let (r, w) = pipe_ends();
        write_errno(0);
        let mut setfl = 0;
        let result = set_nonblocking_with(w, |fd, cmd, arg| {
            if cmd == libc::F_SETNOSIGPIPE || (cmd == libc::F_SETFL && setfl == 1) {
                return -1;
            }
            if cmd == libc::F_SETFL {
                setfl += 1;
                // SAFETY: apply O_NONBLOCK so the failed restore is the second F_SETFL.
                return unsafe { libc::fcntl(fd, cmd, arg) };
            }
            // SAFETY: F_GETFL on the write end this test owns.
            unsafe { libc::fcntl(fd, cmd, arg) }
        });
        match result {
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains("F_SETNOSIGPIPE failed"), "{msg}");
                assert!(msg.contains("restoring status flags failed"), "{msg}");
            }
            Ok(()) => panic!("errno 0 turned a failed fcntl into success"),
        }
        close_pair(r, w);
    }

    /// A negative descriptor is the caller's problem. No `fcntl` runs, so the
    /// number is not closed and not rewritten.
    #[test]
    fn set_nonblocking_rejects_a_negative_descriptor_without_fcntl() {
        for fd in [-1, i32::MIN] {
            let mut calls = 0;
            let result = set_nonblocking_with(fd, |_, _, _| {
                calls += 1;
                -1
            });
            assert_eq!(calls, 0, "fd {fd} issued fcntl");
            match result {
                Err(e) => assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}"),
                Ok(()) => panic!("negative fd {fd} was accepted"),
            }
        }
        match set_nonblocking(-1) {
            Err(e) => assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}"),
            Ok(()) => panic!("set_nonblocking(-1) was accepted"),
        }
    }

    /// Success on the real `fcntl` sets `O_NONBLOCK` (and NOSIGPIPE on Apple)
    /// without clearing a pre-set `O_APPEND`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn set_nonblocking_keeps_append_while_setting_nonblock() {
        let (r, w) = pipe_ends();
        let base = status_flags(w);
        set_status(w, base | libc::O_APPEND);
        let before = status_flags(w);
        assert_ne!(before & libc::O_APPEND, 0, "O_APPEND did not stick");
        assert_eq!(before & libc::O_NONBLOCK, 0, "O_NONBLOCK was already set");
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        assert_eq!(nosigpipe(w), 0, "NOSIGPIPE was already set");
        match set_nonblocking(w) {
            Ok(()) => {}
            Err(e) => panic!("set_nonblocking: {e}"),
        }
        let after = status_flags(w);
        assert_eq!(
            after & (libc::O_NONBLOCK | libc::O_APPEND),
            libc::O_NONBLOCK | libc::O_APPEND,
            "before {before:#x}, after {after:#x}"
        );
        assert_eq!(
            after & !libc::O_NONBLOCK,
            before & !libc::O_NONBLOCK,
            "success cleared a status bit other than adding O_NONBLOCK: before {before:#x}, after {after:#x}"
        );
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "watchos",
            target_os = "tvos"
        ))]
        assert_eq!(nosigpipe(w), 1, "NOSIGPIPE must be set");
        close_pair(r, w);
    }

    /// One call, one close(2), of that descriptor; a negative one is never
    /// closed (a handle that already released its pipe holds -1, and close(-1)
    /// is not harmless on every platform's wrappers).
    #[test]
    fn close_fd_makes_exactly_one_close_and_none_for_a_released_descriptor() {
        let mut calls: Vec<i32> = Vec::new();
        close_fd_with(7, |fd| {
            calls.push(fd);
            0
        });
        assert_eq!(calls, vec![7], "exactly one close of the descriptor");

        for released in [-1, i32::MIN] {
            close_fd_with(released, |fd| panic!("closed released descriptor {fd}"));
        }
    }

    /// A connected stream socketpair with a tiny send buffer. Not a pipe, so a
    /// write larger than the buffer is split by the kernel: the case
    /// `write_record_attempt`'s short-write handling exists for. `Handle::open`
    /// is deliberately not involved; this drives the function directly.
    fn tiny_socketpair() -> (i32, i32) {
        let mut fds = [0i32; 2];
        // SAFETY: fds is a valid two-element out array.
        let rc = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) };
        assert_eq!(rc, 0, "socketpair: {}", Error::last_os_error());
        let small: libc::c_int = 1024;
        for fd in fds {
            // SAFETY: valid fd, valid option pointer and length.
            unsafe {
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_SNDBUF,
                    &small as *const _ as *const libc::c_void,
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                );
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_RCVBUF,
                    &small as *const _ as *const libc::c_void,
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                );
            }
        }
        if let Err(e) = set_nonblocking(fds[0]) {
            panic!("writer end non-blocking: {e}");
        }
        (fds[0], fds[1])
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    /// Nothing committed and the buffer full: the caller is told to sleep, not
    /// that the record tore.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn write_record_attempt_reports_would_block_when_nothing_was_committed() {
        let (w, r) = tiny_socketpair();
        loop {
            let one = [0u8; 1];
            // SAFETY: one is a valid 1-byte buffer.
            let n = unsafe { libc::write(w, one.as_ptr() as *const libc::c_void, 1) };
            if n < 0 {
                break;
            }
        }
        let err =
            write_record_attempt(w, &[1u8; 16]).expect_err("a full socket cannot take a record");
        assert_eq!(err.kind(), ErrorKind::WouldBlock, "got {err}");
        close_fd(w);
        close_fd(r);
    }

    /// A record larger than the buffer is split by the kernel. With the reader
    /// draining slowly the writer must keep retrying the remainder inside the
    /// call (releasing the lock between halves would let another record
    /// interleave) and deliver every byte, in order.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn write_record_attempt_finishes_a_short_write_by_retrying() {
        let (w, r) = tiny_socketpair();
        let record = pattern(256 * 1024);
        let want = record.clone();
        let reader = std::thread::spawn(move || {
            let mut got = Vec::with_capacity(want.len());
            let mut chunk = [0u8; 1024];
            while got.len() < want.len() {
                // SAFETY: chunk is a valid 1 KiB buffer.
                let n =
                    unsafe { libc::read(r, chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
                if n > 0 {
                    got.extend_from_slice(&chunk[..n as usize]);
                    std::thread::sleep(std::time::Duration::from_micros(200));
                } else if n == 0 {
                    break;
                }
            }
            close_fd(r);
            got
        });
        let started = std::time::Instant::now();
        if let Err(e) = write_record_attempt(w, &record) {
            panic!("the retry path must finish the record: {e}");
        }
        let waited = started.elapsed();
        let got = match reader.join() {
            Ok(g) => g,
            Err(_) => panic!("reader thread panicked"),
        };
        close_fd(w);
        assert_eq!(got.len(), record.len(), "bytes lost or duplicated");
        assert!(got == record, "record bytes reordered or corrupted");
        // 256 reads at >=200us each: returning early (or never retrying)
        // cannot take this long, so this proves the call waited out the stall.
        assert!(
            waited >= std::time::Duration::from_millis(20),
            "finished in {waited:?}: the short-write retry never ran"
        );
    }

    /// Some bytes landed and the reader never drains: the record is torn on the
    /// wire, which must surface as TimedOut "torn completion write", not as
    /// WouldBlock (that would invite a retry that re-sends the first half).
    #[test]
    #[cfg_attr(
        miri,
        ignore = "not Miri-runnable (FFI/OS syscalls or concurrency stress)"
    )]
    fn write_record_attempt_times_out_on_a_torn_write() {
        let (w, r) = tiny_socketpair();
        let record = pattern(1 << 20);
        let err = write_record_attempt(w, &record)
            .expect_err("a stalled reader must not hang the writer");
        assert_eq!(err.kind(), ErrorKind::TimedOut, "got {err}");
        assert!(
            err.to_string().contains("torn completion write"),
            "message must say the record is torn, got: {err}"
        );
        // Prove a prefix really was committed: the peer holds unread bytes.
        let mut avail: libc::c_int = 0;
        // SAFETY: FIONREAD writes one c_int.
        unsafe { libc::ioctl(r, libc::FIONREAD, &mut avail) };
        assert!(
            avail > 0,
            "no bytes were committed, so this was not a torn write"
        );
        close_fd(w);
        close_fd(r);
    }
}

/// Sum of the squares of up to 4096 bytes, which fits in a `u32`
/// (4096 * 255^2 < 2^32), on the widest vector unit this CPU has.
///
/// Function multiversioning. The crate is built for the baseline target
/// (x86-64 means SSE2, 128-bit vectors), so LLVM vectorizes the plain loop
/// only that far, while Go's `simd` package picks AVX2 or AVX-512 at run
/// time. The same loop compiled under `#[target_feature]` and chosen by
/// `is_x86_feature_detected!` (one cached load per call) ran the diagnostic
/// kernel's 1 MiB case in 57 us instead of 148 us on an AVX-512 host: the
/// speed of a `-C target-cpu=native` build without giving up portability.
/// `docs/adoption.md` shows the pattern for an engine's own kernels.
pub fn sum_squares_chunk(chunk: &[u8]) -> u32 {
    debug_assert!(chunk.len() <= 4096);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: the CPU reports AVX-512BW (and so AVX-512F).
            return unsafe { sum_squares_avx512(chunk) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU reports AVX2.
            return unsafe { sum_squares_avx2(chunk) };
        }
    }
    sum_squares_portable(chunk)
}

#[inline(always)]
fn sum_squares_portable(chunk: &[u8]) -> u32 {
    chunk.iter().map(|&b| (b as u32) * (b as u32)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sum_squares_avx2(chunk: &[u8]) -> u32 {
    sum_squares_portable(chunk)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
fn sum_squares_avx512(chunk: &[u8]) -> u32 {
    sum_squares_portable(chunk)
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    #[test]
    fn every_variant_matches_the_portable_loop() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for len in [0usize, 1, 15, 16, 31, 32, 63, 64, 65, 127, 1000, 4095, 4096] {
            let data: Vec<u8> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect();
            let want = sum_squares_portable(&data);
            assert_eq!(sum_squares_chunk(&data), want, "dispatch, len {len}");
            #[cfg(target_arch = "x86_64")]
            {
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: guarded by the detection above.
                    assert_eq!(unsafe { sum_squares_avx2(&data) }, want, "avx2, len {len}");
                }
                if std::is_x86_feature_detected!("avx512bw") {
                    // SAFETY: guarded by the detection above.
                    assert_eq!(
                        unsafe { sum_squares_avx512(&data) },
                        want,
                        "avx512, len {len}"
                    );
                }
            }
        }
        // The u32 bound: 4096 bytes of 255.
        assert_eq!(sum_squares_chunk(&[255u8; 4096]), 4096 * 255 * 255);
    }
}
