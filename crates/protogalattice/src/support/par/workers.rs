use alloc::sync::Arc;
use core::cell::Cell;
#[cfg(feature = "prover")]
use core::num::NonZeroUsize;
use std::sync::OnceLock;

use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

/// `crates/DESIGN.md`, "Threads".
#[derive(Clone)]
pub(crate) struct Workers(Option<Arc<ThreadPool>>);

std::thread_local! {
    static IS_WORKER: Cell<bool> = const { Cell::new(false) };
}

impl Workers {
    pub(crate) const MAX_SHARED_THREADS: usize = 16;

    pub(crate) fn shared() -> &'static Self {
        static SHARED: OnceLock<Workers> = OnceLock::new();
        SHARED.get_or_init(|| Self(Self::pool(super::threads().min(Self::MAX_SHARED_THREADS)).ok()))
    }

    #[cfg(feature = "prover")]
    pub(crate) fn new(count: Option<NonZeroUsize>) -> Result<Self, ThreadPoolBuildError> {
        match count {
            Some(count) => Self::pool(count.get()).map(|pool| Self(Some(pool))),
            None => Ok(Self::shared().clone()),
        }
    }

    fn pool(threads: usize) -> Result<Arc<ThreadPool>, ThreadPoolBuildError> {
        let builder = ThreadPoolBuilder::new()
            .stack_size(64 << 20)
            .num_threads(threads);
        builder
            .start_handler(|_| IS_WORKER.set(true))
            .build()
            .map(Arc::new)
    }

    pub(crate) fn run<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        match &self.0 {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }
}

/// `crates/DESIGN.md`, "Threads".
#[cfg(feature = "prover")]
pub(crate) fn run_without_stealing<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_none() {
        return work();
    }
    std::thread::scope(|scope| scope.spawn(work).join())
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// `crates/DESIGN.md`, "Threads".
pub(crate) fn on_large_stacks<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    if IS_WORKER.get() {
        work()
    } else {
        Workers::shared().run(work)
    }
}
