use std::sync::OnceLock;

use rayon::{ThreadPool, ThreadPoolBuilder};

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
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .stack_size(64 << 20)
            .num_threads(super::threads().min(16))
            .build()
            .ok()
    });
    match pool {
        Some(pool) if pool.current_thread_index().is_none() => pool.install(work),
        _ => work(),
    }
}
