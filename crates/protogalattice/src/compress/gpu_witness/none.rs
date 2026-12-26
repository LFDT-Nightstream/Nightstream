//! A build whose GPU kernels keep no witness.

use alloc::sync::Arc;
use alloc::vec::Vec;

use super::{CompressError, Layout, Source};

pub(in crate::compress) enum GpuWitness {}

pub(in crate::compress) enum GpuCopy {}

impl GpuWitness {
    pub(super) fn gather(_: &Layout, _: &[Source<'_>]) -> Result<Option<Self>, CompressError> {
        Ok(None)
    }

    pub(in crate::compress) fn write(&self, _: &Layout, _: &mut [u64]) -> Result<(), CompressError> {
        match *self {}
    }

    pub(in crate::compress) fn into_copy(self, _: &Layout, _: &Arc<Vec<u64>>) -> Result<Option<GpuCopy>, CompressError> {
        match self {}
    }
}
