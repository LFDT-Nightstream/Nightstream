//! `W` on the GPU that folded its runs, for the commitment and the opening to read there.

use super::CompressError;
use super::key::ProverKey;
use super::layout::Layout;
use super::prover::Source;

#[cfg_attr(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu"), path = "gpu_witness/cuda.rs")]
#[cfg_attr(not(all(feature = "cuda", target_os = "linux", target_arch = "x86_64", target_env = "gnu")), path = "gpu_witness/none.rs")]
mod cells;

pub(super) use cells::{GpuCopy, GpuWitness};

impl GpuWitness {
    /// The claims' witnesses in the layout's cells, or `None` unless the key proves on the GPU
    /// that holds a run's witness and that takes these cells.
    pub(super) fn of(key: &ProverKey, layout: &Layout, witnesses: &[Source<'_>]) -> Result<Option<Self>, CompressError> {
        let resident = witnesses.iter().any(|source| matches!(source, Source::Resident(..)));
        if resident && key.masked_committer().is_some() { Self::gather(layout, witnesses) } else { Ok(None) }
    }
}
