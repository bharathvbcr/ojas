//! Scoped parallel loops for ops that read tensors in place or fill their
//! output buffers in place.
//!
//! [`crate::pool::Pool`] runs `'static` tasks on persistent workers, so a task
//! cannot borrow a tensor's bytes or write into a slice of one output buffer
//! (the crate forbids `unsafe`); every pool result is a separate vector that
//! the caller joins with a copy. Here the tasks borrow: they run on the
//! calling thread and on up to `exec.pool.threads() - 1` threads spawned with
//! [`std::thread::scope`] for this call (about 37 µs for five threads on an
//! M5 Pro), so they read [`ojas_core::Tensor::f32_slice`] in place and
//! [`fill`] writes each block of the output where it belongs.
//!
//! The partition is the caller's: task `i` always covers the same items, and
//! results come back in task order, so which thread ran a task changes no
//! bit. One task, or one thread, runs inline with no spawn. A task that panics
//! is [`OjasError::Backend`] after every thread has finished.
//!
//! A thread that cannot be spawned is not an error, unlike a pool worker
//! ([`crate::pool::Pool`] refuses every later batch): its share falls to the
//! threads that did start, the calling thread always among them, so every
//! task still runs exactly once and the result is the same. The in-place
//! optimizer and clip steps run passes after their first tensor write, and a
//! refusal there would leave the step half applied.
//!
//! The spawn stays, by decision (2026-10-08). Re-measured that day at 34-37
//! µs minimum and about 70 µs median for five threads under load 26
//! (`bench/results/2026-10-08-cpu-hot-paths/spawn.txt`), it is about the
//! gap that keeps the 0.1 ms mul and add forwards behind torch
//! (`docs/bench-cpu-vs-torch.md`). Removing it means persistent workers
//! writing into one borrowed output, which takes either `unsafe` (a lifetime
//! erased across the worker handoff) here, where the crate forbids it, or a
//! new dependency whose scope API does that soundly (for example rayon's
//! `scope`). (`ojas_simd::with_sgemm_tiles` is one such path, for GEMM
//! tiles only, behind that crate's audited `unsafe`.) Both need the owner's
//! approval, and neither has it, so every
//! split keeps paying this spawn and those two rows stay open. The two
//! std-only mitigations were measured on 2026-10-14
//! (`bench/results/2026-10-14-cpu-gdn-followups/`,
//! `docs/bench-cpu-vs-torch.md`). [`chunks_into_n`] runs a pass on the
//! calling thread when its outputs total at most 2 MiB: a 1.5 MiB triad
//! was 30.8 µs on one thread against 91.6 µs at six, and a 3 MiB triad was
//! faster with more than one thread (60.8 µs at two against 75.3 µs
//! serial), so a larger pass keeps the pool's width. Piece boundaries stay
//! the ones [`pieces`] already chose, so reduction order does not move.
//! That cut sizes a pass by its output, which is right for elementwise
//! passes and wrong for reductions (a row maximum over a vocabulary row, a
//! weight-gradient column summed over every row), whose small outputs hide
//! large inputs: [`reduce_into`] and [`reduce_into_n`] skip it and let the
//! caller's `min_chunk`, sized from the input, decide.
//! One scope around a whole optimizer or clip step was rejected. Five extra
//! threads on a trivial task cost 55.5 µs minimum against 28.7 µs for one
//! (median 75.9 against 39.2), and wrapping the parameter loop would edit
//! `trainer.rs` / `optim.rs`, which this cut does not.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use ojas_core::{BackendId, OjasError};

use super::{guarded, payload_text, ranges, task_panic, Exec, ROW_MIN_ELEMS, WORKER_STACK_BYTES};

fn backend(detail: String) -> OjasError {
    OjasError::Backend {
        id: BackendId::Cpu,
        detail,
    }
}

/// `task(i)` for `i` in `0..count`, results in index order; the first failure
/// in index order wins, whether it is an `Err` or a panic, at any thread
/// count.
pub(crate) fn map<T, F>(exec: Exec<'_>, count: usize, task: F) -> Result<Vec<T>, OjasError>
where
    T: Send,
    F: Fn(usize) -> Result<T, OjasError> + Sync,
{
    let threads = exec.pool.threads().min(count);
    if threads <= 1 {
        return guarded(|| (0..count).map(task).collect());
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                return done;
            }
            // A panic is this task's own failure, recorded at its index like
            // an `Err`, so the lowest failing index wins at any thread count.
            done.push((i, guarded(|| task(i))));
        }
    };
    let mut slots: Vec<Option<Result<T, OjasError>>> = (0..count).map(|_| None).collect();
    let mut panicked: Option<OjasError> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads - 1);
        for _ in 1..threads {
            match std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, work)
            {
                Ok(handle) => handles.push(handle),
                // The threads already started and this one take its share.
                Err(_) => break,
            }
        }
        let mut parts = vec![guarded(|| Ok(work()))];
        for handle in handles {
            parts.push(
                handle
                    .join()
                    .map_err(|payload| task_panic(&payload_text(payload))),
            );
        }
        for part in parts {
            match part {
                Ok(done) => {
                    for (i, result) in done {
                        slots[i] = Some(result);
                    }
                }
                // A thread that failed outside a task; the first one reports.
                Err(error) => {
                    panicked.get_or_insert(error);
                }
            }
        }
    });
    let mut out = Vec::with_capacity(count);
    for slot in slots {
        match slot {
            Some(result) => out.push(result?),
            // Only a thread that died outside any task leaves a slot empty.
            None => {
                return Err(panicked.unwrap_or_else(|| {
                    backend("scoped task finished without a result".to_string())
                }))
            }
        }
    }
    Ok(out)
}

/// `out` cut into consecutive blocks of `block` items (the last may be
/// shorter); `task(i, block_i)` fills block `i` in place. Each task's
/// result comes back in block order, as [`map`] returns them.
pub(crate) fn fill<T, R, F>(
    exec: Exec<'_>,
    out: &mut [T],
    block: usize,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    T: Send,
    R: Send,
    F: Fn(usize, &mut [T]) -> Result<R, OjasError> + Sync,
{
    fill_parts(exec, out.chunks_mut(block.max(1)).collect(), task)
}

/// `task(i, parts[i])` for every part, each filled in place; results in
/// part order. The caller cuts the parts (disjoint slices of the outputs, of
/// any lengths, or an array of slices of several outputs) and orders them:
/// tasks are claimed in part order, so a part listed first starts first.
pub(crate) fn fill_parts<P, R, F>(
    exec: Exec<'_>,
    parts: Vec<P>,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    P: Send,
    R: Send,
    F: Fn(usize, P) -> Result<R, OjasError> + Sync,
{
    let parts: Vec<Mutex<Option<P>>> = parts
        .into_iter()
        .map(|part| Mutex::new(Some(part)))
        .collect();
    map(exec, parts.len(), |i| {
        let part = parts[i]
            .lock()
            .map_err(|_| backend("fill part lock poisoned".to_string()))?
            .take()
            .ok_or_else(|| backend(format!("fill part {i} claimed twice")))?;
        task(i, part)
    })
}

/// Items `0..len` cut into contiguous pieces of at least `min_chunk` items,
/// at most two a thread so fast cores take over work from slow ones,
/// item `i` owning values `i * width..(i + 1) * width` of `out`, and
/// `task(range, part)` filling each piece's values. One piece, or one
/// thread, runs on the calling thread. Results come back in piece order;
/// the first error in piece order wins.
pub(crate) fn chunks_into<R, F>(
    exec: Exec<'_>,
    out: &mut [f32],
    len: usize,
    width: usize,
    min_chunk: usize,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    R: Send,
    F: Fn(Range<usize>, &mut [f32]) -> Result<R, OjasError> + Sync,
{
    chunks_into_n(exec, [out], len, [width], min_chunk, |range, [part]| {
        task(range, part)
    })
}

/// [`chunks_into`] over `N` outputs at once: item `i` owns values
/// `i * widths[j]..(i + 1) * widths[j]` of `outs[j]`, and each piece's task
/// gets its values of every output. The last item of an output may be
/// short (fixed-size blocks over a length that is not a multiple of them),
/// so `outs[j]` holds `len * widths[j]` values or fewer, but more than
/// `(len - 1) * widths[j]`.
pub(crate) fn chunks_into_n<const N: usize, R, F>(
    exec: Exec<'_>,
    outs: [&mut [f32]; N],
    len: usize,
    widths: [usize; N],
    min_chunk: usize,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    R: Send,
    F: Fn(Range<usize>, [&mut [f32]; N]) -> Result<R, OjasError> + Sync,
{
    split_into_n(exec, outs, len, widths, min_chunk, true, task)
}

/// [`chunks_into`] for a reduction: each item's values are sums over far
/// more input than they are output (a row maximum over a vocabulary row,
/// a weight gradient column over every row), so the 2 MiB small-output
/// cut, which keeps cheap elementwise passes on the calling thread, would
/// serialize work worth many spawns. `min_chunk` alone sets the piece
/// size, and the caller sizes it from the input each item reads. The
/// pieces are [`pieces`]'s, so the bits are [`chunks_into`]'s.
pub(crate) fn reduce_into<R, F>(
    exec: Exec<'_>,
    out: &mut [f32],
    len: usize,
    width: usize,
    min_chunk: usize,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    R: Send,
    F: Fn(Range<usize>, &mut [f32]) -> Result<R, OjasError> + Sync,
{
    reduce_into_n(exec, [out], len, [width], min_chunk, |range, [part]| {
        task(range, part)
    })
}

/// [`reduce_into`] over `N` outputs, cut as [`chunks_into_n`] cuts them.
pub(crate) fn reduce_into_n<const N: usize, R, F>(
    exec: Exec<'_>,
    outs: [&mut [f32]; N],
    len: usize,
    widths: [usize; N],
    min_chunk: usize,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    R: Send,
    F: Fn(Range<usize>, [&mut [f32]; N]) -> Result<R, OjasError> + Sync,
{
    split_into_n(exec, outs, len, widths, min_chunk, false, task)
}

/// The cut [`chunks_into_n`] and [`reduce_into_n`] share. `serial_when_small`
/// keeps outputs of at most 2 MiB on the calling thread.
fn split_into_n<const N: usize, R, F>(
    exec: Exec<'_>,
    outs: [&mut [f32]; N],
    len: usize,
    widths: [usize; N],
    min_chunk: usize,
    serial_when_small: bool,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    R: Send,
    F: Fn(Range<usize>, [&mut [f32]; N]) -> Result<R, OjasError> + Sync,
{
    for (out, &width) in outs.iter().zip(&widths) {
        let full = len.checked_mul(width);
        let fits = full.is_some_and(|full| {
            out.len() == full || (out.len() < full && out.len() > full - width)
        });
        if !fits {
            return Err(backend(format!(
                "chunks_into: {len} items of {width} != output {}",
                out.len()
            )));
        }
    }
    // Shape only: the same pieces, on the calling thread when the outputs
    // are at most 2 MiB (unless this is a reduction). An overflowing byte
    // sum is treated as large.
    let small = serial_when_small && output_bytes_within(&outs, 2 << 20);
    let parts = pieces(exec, len, min_chunk);
    let mut cuts = Vec::with_capacity(N);
    for (out, width) in outs.into_iter().zip(widths) {
        let end = out.len();
        let lens: Vec<usize> = parts
            .iter()
            .map(|r| (r.end * width).min(end) - (r.start * width).min(end))
            .collect();
        cuts.push(cut(out, &lens)?.into_iter());
    }
    let mut slices = Vec::with_capacity(parts.len());
    for _ in &parts {
        let piece: Vec<&mut [f32]> = cuts.iter_mut().filter_map(Iterator::next).collect();
        let piece: [&mut [f32]; N] = piece
            .try_into()
            .map_err(|_| backend("chunks_into: a piece lacks an output".to_string()))?;
        slices.push(piece);
    }
    if parts.len() == 1 || exec.pool.threads() <= 1 || small {
        return guarded(|| {
            parts
                .into_iter()
                .zip(slices)
                .map(|(range, part)| task(range, part))
                .collect()
        });
    }
    fill_parts(exec, slices, |i, part| task(parts[i].clone(), part))
}

/// `outs` together hold at most `max_bytes` f32 bytes. Overflow is not small.
fn output_bytes_within<const N: usize>(outs: &[&mut [f32]; N], max_bytes: usize) -> bool {
    let mut bytes = 0usize;
    for out in outs {
        match out.len().checked_mul(4).and_then(|n| bytes.checked_add(n)) {
            Some(sum) => bytes = sum,
            None => return false,
        }
    }
    bytes <= max_bytes
}

/// The pieces [`chunks_into_n`] cuts items `0..len` into: at least
/// `min_chunk` items each, at most two a thread, sizes differing by at most
/// one. A read-only pass over the same items uses this cut to match a later
/// write pass piece for piece.
pub(crate) fn pieces(exec: Exec<'_>, len: usize, min_chunk: usize) -> Vec<Range<usize>> {
    let count = (len / min_chunk.max(1)).clamp(1, exec.pool.threads().saturating_mul(2));
    ranges(len, count)
}

/// Rows `0..rows` of `out` (`[rows, width]`), each task filling a chunk of
/// whole rows in place: chunks of about [`ROW_MIN_ELEMS`] values
/// ([`chunks_into`]).
pub(crate) fn rows_into<R, F>(
    exec: Exec<'_>,
    out: &mut [f32],
    rows: usize,
    width: usize,
    task: F,
) -> Result<Vec<R>, OjasError>
where
    R: Send,
    F: Fn(Range<usize>, &mut [f32]) -> Result<R, OjasError> + Sync,
{
    chunks_into(exec, out, rows, width, min_rows(width), task)
}

/// Whole rows of `width` values per chunk of about [`ROW_MIN_ELEMS`]
/// values, at least one.
pub(crate) fn min_rows(width: usize) -> usize {
    (ROW_MIN_ELEMS / width.max(1)).max(1)
}

/// `out` cut into consecutive parts of `lens` items, in order. The lengths
/// must add up to `out.len()`, or this is [`OjasError::Backend`].
pub(crate) fn cut<'a, T>(out: &'a mut [T], lens: &[usize]) -> Result<Vec<&'a mut [T]>, OjasError> {
    let mut parts = Vec::with_capacity(lens.len());
    let mut rest = out;
    for &n in lens {
        if n > rest.len() {
            return Err(backend(format!("cut of {n} items past the output end")));
        }
        let (part, tail) = rest.split_at_mut(n);
        parts.push(part);
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(backend(format!("cut leaves {} items unfilled", rest.len())));
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ojas_core::Numerics;

    use super::*;
    use crate::pool::Pool;

    fn with<R>(threads: usize, f: impl FnOnce(Exec<'_>) -> R) -> R {
        let pool = Arc::new(Pool::new(threads).unwrap());
        f(Exec {
            pool: &pool,
            numerics: Numerics::Fast,
        })
    }

    #[test]
    fn map_returns_index_order_and_the_first_error() {
        for threads in [1usize, 2, 7, 18] {
            let got = with(threads, |e| map(e, 100, |i| Ok(i * i))).unwrap();
            assert_eq!(got, (0..100).map(|i| i * i).collect::<Vec<_>>());
            let err = with(threads, |e| {
                map(e, 50, |i| {
                    if i == 7 || i == 30 {
                        Err(OjasError::NonFinite {
                            op: if i == 7 { "seven" } else { "thirty" },
                        })
                    } else {
                        Ok(i)
                    }
                })
            })
            .unwrap_err();
            assert!(
                matches!(err, OjasError::NonFinite { op: "seven" }),
                "{err:?}"
            );
            assert!(with(threads, |e| map(e, 0, Ok)).unwrap().is_empty());
        }
    }

    #[test]
    fn fill_writes_every_block_in_place() {
        for threads in [1usize, 3, 18] {
            let mut out = vec![0usize; 1003];
            with(threads, |e| {
                fill(e, &mut out, 10, |b, chunk| {
                    for (k, v) in chunk.iter_mut().enumerate() {
                        *v = b * 10 + k;
                    }
                    Ok(())
                })
            })
            .unwrap();
            assert_eq!(out, (0..1003).collect::<Vec<_>>());
        }
    }

    /// A reduction with a small output still spreads its pieces over the
    /// pool, while `chunks_into` keeps the same small output on the calling
    /// thread; both cut the same pieces and write the same values.
    #[test]
    fn reduce_into_spreads_a_small_output_over_threads() {
        let (len, min_chunk) = (64usize, 4usize);
        let run = |reduce: bool| {
            let caller = std::thread::current().id();
            let mut out = vec![0.0f32; len];
            // Pieces are claimed dynamically, so a trivial piece could all
            // be taken by the caller before a spawned thread starts. In the
            // reduction run the caller's piece waits (bounded) until another
            // thread has run one, so the check below does not depend on
            // scheduling; the inline run never waits.
            let spawned_ran = std::sync::atomic::AtomicBool::new(false);
            let parts = with(4, |e| {
                let task = |range: Range<usize>, part: &mut [f32]| {
                    for (v, i) in part.iter_mut().zip(range.clone()) {
                        *v = i as f32;
                    }
                    let off = std::thread::current().id() != caller;
                    if off {
                        spawned_ran.store(true, Ordering::SeqCst);
                    } else if reduce {
                        let start = std::time::Instant::now();
                        while !spawned_ran.load(Ordering::SeqCst)
                            && start.elapsed() < std::time::Duration::from_secs(30)
                        {
                            std::thread::yield_now();
                        }
                    }
                    Ok((range, off))
                };
                if reduce {
                    reduce_into(e, &mut out, len, 1, min_chunk, task)
                } else {
                    chunks_into(e, &mut out, len, 1, min_chunk, task)
                }
            })
            .unwrap();
            assert_eq!(out, (0..len).map(|i| i as f32).collect::<Vec<_>>());
            let ranges: Vec<_> = parts.iter().map(|(r, _)| r.clone()).collect();
            let off_caller = parts.iter().filter(|(_, off)| *off).count();
            (ranges, off_caller)
        };
        let (inline_ranges, inline_off) = run(false);
        let (reduce_ranges, reduce_off) = run(true);
        assert_eq!(inline_ranges, reduce_ranges);
        assert_eq!(inline_ranges.len(), 8);
        assert_eq!(inline_off, 0, "a 256-byte pass stays on the caller");
        assert!(reduce_off > 0, "a reduction reaches spawned threads");
    }

    /// Two outputs of different widths, the second's last item short: every
    /// value is written once by the piece that owns its item, and the pieces
    /// cut as `ranges` cuts them.
    #[test]
    fn chunks_into_n_fills_each_output_by_item_with_a_short_last_item() {
        for threads in [1usize, 3, 18] {
            let (len, min_chunk) = (37usize, 4usize);
            let mut a = vec![0.0f32; len * 3];
            let mut b = vec![0.0f32; (len - 1) * 5 + 2];
            let pieces = with(threads, |e| {
                chunks_into_n(
                    e,
                    [&mut a, &mut b],
                    len,
                    [3, 5],
                    min_chunk,
                    |range, [pa, pb]| {
                        assert_eq!(pa.len(), range.len() * 3);
                        for (k, v) in pa.iter_mut().enumerate() {
                            *v = (range.start * 3 + k) as f32;
                        }
                        for (k, v) in pb.iter_mut().enumerate() {
                            *v = (range.start * 5 + k) as f32;
                        }
                        Ok(range)
                    },
                )
            })
            .unwrap();
            assert_eq!(a, Vec::from_fn(a.len(), |i| i as f32));
            assert_eq!(b, Vec::from_fn(b.len(), |i| i as f32));
            let pieces_wanted = (len / min_chunk).clamp(1, threads * 2);
            assert_eq!(pieces, ranges(len, pieces_wanted), "threads {threads}");
        }
    }

    #[test]
    fn chunks_into_n_refuses_an_output_of_the_wrong_length() {
        // 4 items of 3: 12 values, or a short last item of 1 or 2.
        for (len_b, ok) in [
            (12usize, true),
            (11, true),
            (10, true),
            (9, false),
            (13, false),
        ] {
            let mut a = vec![0.0f32; 4];
            let mut b = vec![0.0f32; len_b];
            let got = with(2, |e| {
                chunks_into_n(e, [&mut a, &mut b], 4, [1, 3], 1, |_, _| Ok(()))
            });
            assert_eq!(got.is_ok(), ok, "second output of {len_b} for 4 items of 3");
        }
    }

    /// Release A/B of pool widths on a bandwidth-bound `chunks_into` triad.
    /// The piece cut stays the production one; only the pool width changes.
    #[test]
    #[ignore = "release measurement; writes bench/results"]
    fn followup_bench_chunks_threads() {
        use std::time::Instant;

        const WARMUP: usize = 3;
        const REPS: usize = 24;
        let thread_counts = [1usize, 2, 4, 6];
        let lengths = [
            2 * ROW_MIN_ELEMS,
            6 * ROW_MIN_ELEMS,
            12 * ROW_MIN_ELEMS,
            24 * ROW_MIN_ELEMS,
            48 * ROW_MIN_ELEMS,
            64 * ROW_MIN_ELEMS,
            256 * ROW_MIN_ELEMS,
        ];
        let mut lines = vec![format!(
            "chunks_into triad thread A/B. warmup {WARMUP} reps {REPS} round-robin. ROW_MIN={ROW_MIN_ELEMS}. load {}",
            loadavg()
        )];
        for &n in &lengths {
            let a = vec![1.01f32; n];
            let b = vec![0.99f32; n];
            let pools: Vec<Arc<Pool>> = thread_counts
                .iter()
                .copied()
                .map(|t| Arc::new(Pool::new(t).unwrap()))
                .collect();
            let mut samples = vec![Vec::with_capacity(REPS); thread_counts.len()];
            let mut out = vec![0.0f32; n];
            let run = |pool: &Arc<Pool>, out: &mut [f32]| {
                let exec = Exec {
                    pool,
                    numerics: Numerics::Fast,
                };
                chunks_into(exec, out, n, 1, ROW_MIN_ELEMS, |range, part| {
                    for (o, (&x, &y)) in part.iter_mut().zip(a[range.clone()].iter().zip(&b[range]))
                    {
                        *o = x * y;
                    }
                    Ok(())
                })
                .unwrap();
            };
            for _ in 0..WARMUP {
                for pool in &pools {
                    run(pool, &mut out);
                }
            }
            for _ in 0..REPS {
                for (pool, bucket) in pools.iter().zip(samples.iter_mut()) {
                    let t = Instant::now();
                    run(pool, &mut out);
                    bucket.push(t.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box(out[0]);
                }
            }
            let mut parts = Vec::new();
            let mut mins = Vec::new();
            for (threads, bucket) in thread_counts.iter().zip(samples.iter_mut()) {
                let (mn, med) = min_median(bucket);
                mins.push(mn);
                parts.push(format!(
                    "t{threads}_min_us={mn:.1} t{threads}_med_us={med:.1}"
                ));
            }
            let best = mins
                .iter()
                .enumerate()
                .min_by(|p, q| p.1.partial_cmp(q.1).unwrap())
                .map(|(i, _)| thread_counts[i])
                .unwrap();
            lines.push(format!(
                "n={n} bytes={} best_threads={best} {}",
                n * 4,
                parts.join(" ")
            ));
            eprintln!("{}", lines.last().unwrap());
        }
        let dir = format!(
            "{}/../bench/results/2026-10-14-cpu-gdn-followups",
            env!("CARGO_MANIFEST_DIR")
        );
        std::fs::create_dir_all(&dir).unwrap();
        let tag = std::env::var("OJAS_FOLLOWUP_TAG").unwrap_or_default();
        let name = if tag.is_empty() {
            "chunks-threads.txt".to_string()
        } else {
            format!("chunks-threads-{tag}.txt")
        };
        let path = format!("{dir}/{name}");
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        eprintln!("wrote {path}");
    }

    fn min_median(samples: &mut [f64]) -> (f64, f64) {
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = samples.len() / 2;
        let median = if samples.len().is_multiple_of(2) {
            (samples[mid - 1] + samples[mid]) / 2.0
        } else {
            samples[mid]
        };
        (samples[0], median)
    }

    fn loadavg() -> String {
        std::process::Command::new("sysctl")
            .args(["-n", "vm.loadavg"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|| "unavailable".to_string())
    }
}
