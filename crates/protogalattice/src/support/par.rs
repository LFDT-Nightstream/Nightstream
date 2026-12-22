//! # Splitting a sum over threads
//!
//! The commitment's columns, the sum-check's positions and the claims' cells are sums of
//! independent terms. With `std`, [`split`] runs them on scoped threads; without it, as on
//! `wasm32v1-none`, on the calling thread. Field sums do not depend on their order, so the result
//! is the same either way. [`chunks`] writes a table in pieces on the same threads: the `eq`
//! tables, the sum-check's `M_l z` and its position tables when its coefficient rounds end, and
//! the next witness. Over a list of tables it takes each table as one piece: a position bit's
//! binds, and their wipes. The prover's kernels go through `support::backend::split` and
//! `support::backend::chunks`, which set DIT around each piece of work.

use core::ops::Range;

#[cfg(feature = "compress")]
mod workers;
#[cfg(feature = "compress")]
pub(crate) use workers::on_large_stacks;
#[cfg(all(feature = "compress", feature = "prover"))]
pub(crate) use workers::{Workers, run_without_stealing};

/// The threads to use: every core `std::thread::available_parallelism` reports, or 1 without
/// `std`.
pub(crate) fn threads() -> usize {
    #[cfg(feature = "std")]
    return std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(not(feature = "std"))]
    1
}

/// The threads worth starting for `n` items when a thread should take at least `grain` of them:
/// starting and joining a scoped thread costs about what `2^12` entries of an eq table do, or
/// `2^8` pairs of a position round (measured on the Apple M5 Pro, 2026-11-22). The position
/// rounds' late tables are a few entries.
pub(crate) fn threads_for(threads: usize, n: usize, grain: usize) -> usize {
    threads.min(n.div_ceil(grain)).max(1)
}

/// `work` over `0..n` on `threads` threads, then the threads' results added up with `add`. With one
/// thread or one index, or without `std`, it runs on the calling thread.
#[cfg_attr(not(feature = "std"), allow(unused_variables))]
pub(crate) fn split<R: Send>(
    threads: usize,
    n: usize,
    zero: impl Fn() -> R + Sync,
    work: impl Fn(&mut R, Range<usize>) + Sync,
    add: impl Fn(R, R) -> R,
) -> R {
    #[cfg(feature = "std")]
    if threads > 1 && n > 1 {
        return scoped(threads, n, zero, work, add);
    }
    let mut r = zero();
    work(&mut r, 0..n);
    r
}

/// `work` on consecutive pieces of `out`, each with the index of its first entry, on `threads`
/// threads, each taking the next piece when it finishes one, as [`split`]'s threads do. With one
/// thread or one entry, or without `std`, it runs on the calling thread.
#[cfg_attr(not(feature = "std"), allow(unused_variables))]
pub(crate) fn chunks<T: Send>(threads: usize, out: &mut [T], work: impl Fn(usize, &mut [T]) + Sync) {
    #[cfg(feature = "std")]
    if threads > 1 && out.len() > 1 {
        return scoped_chunks(threads, out, work);
    }
    work(0, out)
}

/// [`chunks`] on scoped threads.
#[cfg(feature = "std")]
fn scoped_chunks<T: Send>(threads: usize, out: &mut [T], work: impl Fn(usize, &mut [T]) + Sync) {
    let chunk = out.len().div_ceil(16 * threads);
    let workers = threads.min(out.len().div_ceil(chunk));
    use core::sync::atomic::{AtomicUsize, Ordering};
    let slots: alloc::vec::Vec<_> = out.chunks_mut(chunk).map(|piece| std::sync::Mutex::new(Some(piece))).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(i) else { return };
                    let piece = slot.lock().expect("a thread panicked").take().expect("unique chunk index");
                    work(i * chunk, piece);
                }
            });
        }
    });
}

/// Each thread takes the next chunk of indices when it finishes one, several chunks per thread, so
/// that the slower cores of a mixed CPU do not hold up the rest.
#[cfg(feature = "std")]
fn scoped<R: Send>(
    threads: usize,
    n: usize,
    zero: impl Fn() -> R + Sync,
    work: impl Fn(&mut R, Range<usize>) + Sync,
    add: impl Fn(R, R) -> R,
) -> R {
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicUsize, Ordering};
    let chunk = n.div_ceil(16 * threads);
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut r = zero();
                    loop {
                        let start = next.fetch_add(chunk, Ordering::Relaxed);
                        if start >= n {
                            return r;
                        }
                        work(&mut r, start..n.min(start + chunk));
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().expect("a thread panicked")).reduce(add).expect("one thread or more")
    })
}
